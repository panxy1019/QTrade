"""Shared-grid/purge/failure checks, with explicit optional native engineering tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.research import library_models as models
from qtrade.research.workflow import digest


@pytest.fixture
def sample(monkeypatch):
    days = pd.bdate_range("2020-01-02", periods=24).strftime("%Y-%m-%d").tolist()
    symbols = [f"SH60000{i}" for i in range(6)]
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(days), symbols], names=["datetime", "instrument"]
    )
    random = np.random.default_rng(12)
    features = pd.DataFrame(
        random.normal(size=(len(index), 158)), index=index, columns=[f"F{i}" for i in range(158)]
    )
    labels = pd.Series(
        features["F0"] * 0.002 + random.normal(0, 0.001, len(index)), index=index, name="label"
    )
    eligibility = pd.Series(True, index=index)
    eligibility.iloc[5] = False
    contract = {
        "benchmark_id": "b" * 64,
        "sessions": days,
        "instruments": symbols,
        "segments": [
            {"name": name, "start": days[start], "end": days[start + 7]}
            for name, start in (("train", 0), ("valid", 8), ("test", 16))
        ],
    }

    def purged(value, name):
        row = next(row for row in value["segments"] if row["name"] == name)
        return row["start"], days[days.index(row["end"]) - 1]

    api = SimpleNamespace(
        read_contract=lambda root: contract,
        load_features=lambda root: features.copy(deep=True),
        load_labels=lambda root: labels.copy(deep=True),
        load_eligibility=lambda root: eligibility.copy(deep=True),
        purged_range=purged,
    )
    monkeypatch.setattr(models, "_benchmark", lambda: api)
    return SimpleNamespace(
        api=api,
        features=features,
        labels=labels,
        eligibility=eligibility,
        contract=contract,
        days=days,
    )


def test_common_prediction_grid_does_not_use_future_label_availability(sample, tmp_path):
    sample.labels.iloc[-1] = np.nan
    contract, frame, mask = models._inputs(tmp_path, sample.contract["benchmark_id"])
    assert contract == sample.contract
    assert frame.index.equals(mask.index[mask])
    assert frame.index[-1] == sample.labels.index[-1]
    assert np.isnan(frame["label"].iloc[-1, 0])
    assert len(frame) == len(sample.features) - 1


def test_benchmark_id_or_common_grid_drift_rejects(sample, tmp_path):
    with pytest.raises(ValueError, match="BENCHMARK_ID"):
        models._inputs(tmp_path, "c" * 64)
    sample.api.load_labels = lambda root: sample.labels.iloc[:-1]
    with pytest.raises(ValueError, match="COMMON_FEATURE_LABEL_GRID"):
        models._inputs(tmp_path)


def test_constant_prediction_ic_is_unknown_and_every_segment_endpoint_is_purged(sample):
    scores = pd.Series(1.0, index=sample.features.index, name="score")
    report = models.diagnostics(scores, sample.labels, sample.contract)
    for name in ("train", "valid", "test"):
        assert report[name]["ic"] == {"mean": None, "valid_days": 0}
        assert report[name]["rank_ic"] == {"mean": None, "valid_days": 0}
        assert report[name]["days"][-1]["reason"] == "SEGMENT_ENDPOINT_PURGED"
        assert report[name]["days"][-1]["valid_pairs"] == 0
        assert report[name]["days"][0]["reason"] == "INSUFFICIENT_PAIRS"
        assert report[name]["minimum_pairs"] == 30
        assert report[name]["prediction"]["unique"] == 1


def test_test_values_do_not_change_train_valid_diagnostics(sample):
    scores = sample.features["F0"].rename("score")
    before = models.diagnostics(scores, sample.labels, sample.contract)
    scores.loc[slice(sample.days[16], None)] *= -100
    sample.labels.loc[slice(sample.days[16], None)] *= 1000
    after = models.diagnostics(scores, sample.labels, sample.contract)
    assert before["train"] == after["train"]
    assert before["valid"] == after["valid"]


@pytest.mark.parametrize("count", [29, 30])
def test_shared_ic_minimum_pairs_29_30_boundary(sample, count):
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(sample.days[:2]), [f"SH600{i:03d}" for i in range(count)]],
        names=["datetime", "instrument"],
    )
    scores = pd.Series(np.tile(np.arange(count, dtype=float), 2), index=index, name="score")
    labels = (scores * 0.001).rename("label")
    contract = {"segments": [{"name": "valid", "start": sample.days[0], "end": sample.days[1]}]}
    report = models.diagnostics(scores, labels, contract)["valid"]
    assert report["minimum_pairs"] == 30
    if count == 29:
        assert report["ic"]["mean"] is report["rank_ic"]["mean"] is None
        assert report["days"][0]["reason"] == "INSUFFICIENT_PAIRS"
    else:
        assert report["ic"]["mean"] == pytest.approx(1)
        assert report["rank_ic"]["mean"] == pytest.approx(1)
        assert report["days"][0]["reason"] is None
        constant = models.diagnostics(scores * 0, labels, contract)["valid"]
        assert constant["ic"]["mean"] is constant["rank_ic"]["mean"] is None
        assert constant["days"][0]["reason"] == "CONSTANT_PREDICTION"
    assert report["days"][-1]["reason"] == "SEGMENT_ENDPOINT_PURGED"


@pytest.mark.parametrize(
    "algorithm,dependency", [("xgboost", "xgboost"), ("catboost", "catboost"), ("mlp", "torch")]
)
def test_original_missing_dependency_exception_keeps_unknown_failed_attempt(
    sample,
    tmp_path,
    monkeypatch,
    algorithm,
    dependency,
):
    output = tmp_path / algorithm
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setattr(models, "_sources", lambda: {"fixture-only": "a" * 64})

    def missing(selected):
        assert selected == algorithm
        raise ModuleNotFoundError(f"No module named '{dependency}'", name=dependency)

    monkeypatch.setattr(models, "_runtime", missing)
    with pytest.raises(ModuleNotFoundError, match=dependency):
        models.run_model(
            benchmark_root=tmp_path / "input",
            algorithm_id=algorithm,
            output_root=output,
            source_revision="a" * 40,
            expected_benchmark_id=sample.contract["benchmark_id"],
        )
    failure = json.loads((output / "failure.json").read_bytes())
    assert failure["state"] == "FAILED" and failure["missing_dependency"] == dependency
    assert failure["metrics"] is failure["scores"] is failure["portfolio_performance"] is None
    assert failure["benchmark_id"] == sample.contract["benchmark_id"]
    assert "ModuleNotFoundError" in (output / "exception.txt").read_text()
    assert not (output / "scores.parquet").exists() and not (output / "manifest.json").exists()
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        models.run_model(
            benchmark_root=tmp_path / "input",
            algorithm_id=algorithm,
            output_root=output,
            source_revision="a" * 40,
        )


def test_fixed_algorithm_configuration_is_not_a_parameter_search():
    lgb = models.configuration("lightgbm")["parameters"]
    assert lgb["lambda_l1"] == 0 and lgb["lambda_l2"] == 1
    assert lgb["num_boost_round"] == 100 and lgb["early_stopping_rounds"] == 0
    assert lgb["min_data_in_leaf"] == 50 and lgb["num_leaves"] == 31
    assert models.configuration("elasticnet")["parameters"]["alpha"] == 0.0001
    assert all(
        models.configuration(name)["validation_in_fit"] is False for name in models.ALGORITHMS
    )
    assert all(
        models.configuration(name)["processor_joblib_backend"] == "sequential"
        for name in models.ALGORITHMS
    )


def test_numeric_state_decode_rejects_unbounded_or_wrong_members(tmp_path):
    path = tmp_path / "state.npz"
    np.savez(path, coefficients=np.zeros(158), intercept=0.0)
    restored = models._arrays(path, {"coefficients", "intercept"})
    assert restored["coefficients"].shape == (158,)
    with pytest.raises(ValueError, match="NUMERIC_STATE_BUDGET"):
        models._arrays(path, {"unbound"})
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as packed:
        packed.writestr("coefficients.npy", b"0" * 70000)
        packed.writestr("intercept.npy", b"0")
    with pytest.raises(ValueError, match="NUMERIC_STATE_BUDGET"):
        models._arrays(path, {"coefficients", "intercept"})


def test_restore_environment_requires_pinned_overlay_and_keeps_baseline_paths(
    tmp_path, monkeypatch
):
    from qtrade.research.data_versions import file_hash

    root = tmp_path / "dependencies"
    target = root / "site-packages"
    target.mkdir(parents=True)
    package = target / "optional.txt"
    package.write_bytes(b"original")
    manifest = root / "overlay-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "pythonpath_overlay": str(target),
                "physical_bytes": 8,
                "files": {"optional.txt": {"bytes": 8, "sha256": file_hash(package)}},
            }
        )
    )
    monkeypatch.setenv(models.OVERLAY_ROOT_ENV, str(root))
    monkeypatch.setenv(models.OVERLAY_PIN_ENV, file_hash(manifest))
    monkeypatch.setenv("PYTHONPATH", "UNTRUSTED_INHERITED_PATH")
    binding = models._dependency_overlay()
    baseline = models._restore_environment(tmp_path, {})
    assert baseline["PYTHONPATH"] == str(tmp_path / "src") + os.pathsep + str(tmp_path)
    assert models.OVERLAY_ROOT_ENV not in baseline
    child = models._restore_environment(tmp_path, {"dependency_overlay": binding})
    assert child["PYTHONPATH"] == str(target) + os.pathsep + baseline["PYTHONPATH"]
    assert child[models.OVERLAY_PIN_ENV] == file_hash(manifest)
    package.write_bytes(b"modified")
    with pytest.raises(ValueError, match="DEPENDENCY_OVERLAY_BYTES"):
        models._restore_environment(tmp_path, {"dependency_overlay": binding})


@pytest.mark.parametrize(
    "algorithm,dependency", [("xgboost", "xgboost"), ("catboost", "catboost"), ("mlp", "torch")]
)
def test_actual_native_optional_import_failure_is_original_failed_attempt(
    sample,
    tmp_path,
    monkeypatch,
    algorithm,
    dependency,
):
    pytest.importorskip("qlib", reason="real optional Qlib import requires research runtime")
    from importlib.util import find_spec

    if find_spec(dependency) is not None:
        pytest.skip("this negative test requires the dependency to actually be absent")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    output = tmp_path / "real-import-attempt"
    with pytest.raises(ModuleNotFoundError):
        models.run_model(
            benchmark_root=tmp_path / "input",
            algorithm_id=algorithm,
            output_root=output,
            source_revision="a" * 40,
            expected_benchmark_id=sample.contract["benchmark_id"],
        )
    failure = json.loads((output / "failure.json").read_bytes())
    assert failure["missing_dependency"] == dependency
    assert failure["metrics"] is failure["portfolio_performance"] is None
    assert not (output / "scores.parquet").exists()


@pytest.mark.parametrize("algorithm", ["ridge", "lightgbm", "elasticnet", "xgboost", "catboost"])
def test_actual_native_train_only_dataset_and_safe_state_restore(
    sample, tmp_path, monkeypatch, algorithm
):
    pytest.importorskip("qlib", reason="native DataHandlerLP/DatasetH requires research runtime")
    if algorithm == "lightgbm":
        pytest.importorskip("lightgbm")
    if algorithm in {"xgboost", "catboost"}:
        pytest.importorskip(algorithm)
    import qlib
    from joblib._parallel_backends import SequentialBackend
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.data.dataset.processor import ZScoreNorm
    from qlib.utils.paral import ParallelExt

    assert len({day[:7] for day in sample.days}) >= 2
    backends = []
    original_parallel_init = ParallelExt.__init__

    def checked_parallel_init(self, *args, **kwargs):
        original_parallel_init(self, *args, **kwargs)
        assert isinstance(self._backend, SequentialBackend)
        backends.append(type(self._backend).__name__)

    monkeypatch.setattr(ParallelExt, "__init__", checked_parallel_init)
    native_threads = []
    if algorithm == "xgboost":
        native = __import__("xgboost")
        original_matrix = native.DMatrix.__init__

        def checked_matrix(self, *args, **kwargs):
            assert kwargs["nthread"] == 2
            native_threads.append(kwargs["nthread"])
            original_matrix(self, *args, **kwargs)

        monkeypatch.setattr(native.DMatrix, "__init__", checked_matrix)
    elif algorithm == "catboost":
        native = __import__("catboost")
        original_predict = native.CatBoost.predict

        def checked_predict(self, *args, **kwargs):
            assert kwargs["thread_count"] == 2 and kwargs["task_type"] == "CPU"
            native_threads.append(kwargs["thread_count"])
            return original_predict(self, *args, **kwargs)

        monkeypatch.setattr(native.CatBoost, "predict", checked_predict)

    qlib.init(
        region="cn",
        kernels=1,
        joblib_backend="sequential",
        exp_manager={
            "class": "MLflowExpManager",
            "module_path": "qlib.workflow.expm",
            "kwargs": {
                "uri": (tmp_path / "tracking").as_uri(),
                "default_exp_name": "library-engineering",
            },
        },
    )
    original_raw = sample.features.copy(deep=True)
    _, inference, training, norm, fit, _ = models._dataset(tmp_path)
    fit_start, fit_end = sample.api.purged_range(sample.contract, "train")
    expected = sample.features.loc[slice(fit_start, fit_end)]
    expected = expected.loc[sample.eligibility.reindex(expected.index)]
    np.testing.assert_allclose(norm.mean_train, expected.mean().to_numpy())
    assert fit.index.max()[0] <= pd.Timestamp(fit_end)
    assert set(training.segments) == {"train"}
    model = models._model(algorithm)
    R = __import__("qlib.workflow", fromlist=["R"]).R
    with R.start(experiment_name="native-engineering-fixture"):
        models._fit(model, training, algorithm, {})
    scores = models._predict(model, inference)
    assert scores.dtype == "float64"
    output = tmp_path / "state"
    output.mkdir()
    structure = models._freeze(model, algorithm, norm, output)
    scores.to_frame().to_parquet(output / "engineering-score-dtype.parquet")
    assert pd.read_parquet(output / "engineering-score-dtype.parquet")["score"].dtype == "float64"
    assert structure["format"] in {
        "NATIVE_LIGHTGBM_TEXT",
        "NUMERIC_COEFFICIENTS_NO_PICKLE",
        "NATIVE_XGBOOST_JSON",
        "NATIVE_CATBOOST_CBM",
    }
    before = digest({"mean": norm.mean_train.tolist(), "scale": norm.std_train.tolist()})
    # Change holdout features to prove fitted training statistics remain untouched.
    sample.features.loc[slice(sample.days[8], None)] *= 10

    def forbidden(*args, **kwargs):
        raise RuntimeError("ENGINEERING_RESTORE_FIT_FORBIDDEN")

    monkeypatch.setattr(DataHandlerLP, "fit", forbidden)
    monkeypatch.setattr(DataHandlerLP, "fit_process_data", forbidden)
    monkeypatch.setattr(ZScoreNorm, "fit", forbidden)
    monkeypatch.setattr(type(model), "fit", forbidden)
    if algorithm == "xgboost":
        monkeypatch.setattr(__import__("xgboost"), "train", forbidden)
    if algorithm == "catboost":
        monkeypatch.setattr(__import__("catboost").CatBoost, "fit", forbidden)
    _, changed, _, loaded, _, _ = models._dataset(tmp_path, restored=output)
    assert before == digest(
        {"mean": loaded.mean_train.tolist(), "scale": loaded.std_train.tolist()}
    )
    sample.features.loc[:, :] = original_raw.to_numpy()
    _, restored, _, _, _, _ = models._dataset(tmp_path, restored=output)
    np.testing.assert_allclose(
        models._predict(models._load_model(output, algorithm), restored),
        scores,
        rtol=1e-12,
        atol=1e-12,
    )
    assert models._predict(models._load_model(output, algorithm), restored).dtype == "float64"
    assert changed.prepare("valid", col_set="feature").shape[1] == 158
    assert backends and set(backends) == {"SequentialBackend"}
    if algorithm in {"xgboost", "catboost"}:
        assert native_threads and set(native_threads) == {2}
        if models._dependency_overlay() is not None:
            _fresh_optional_restore(sample, output, algorithm, scores)


def _fresh_optional_restore(sample, output, algorithm, scores):
    sample.features.to_parquet(output / "engineering-features.parquet")
    sample.labels.to_frame().to_parquet(output / "engineering-labels.parquet")
    sample.eligibility.to_frame("eligible").to_parquet(output / "engineering-eligibility.parquet")
    (output / "engineering-contract.json").write_text(json.dumps(sample.contract))
    scores.to_frame().to_parquet(output / "engineering-reference.parquet")
    runtime = models._runtime(algorithm)
    repo = Path(__file__).resolve().parents[1]
    env = models._restore_environment(repo, runtime)
    # The small engineering release supplies only owned files; add the trusted
    # package root explicitly, never copy arbitrary inherited Python paths.
    import qtrade

    trusted_package = str(Path(qtrade.__file__).resolve().parents[1])
    env["PYTHONPATH"] += os.pathsep + trusted_package
    script = f"""
import json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,qlib,qtrade.research
qtrade.research.__path__.insert(0,{str(Path(models.__file__).parent)!r})
from qtrade.research import library_models as m
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.processor import ZScoreNorm
root=Path({str(output)!r}); algorithm={algorithm!r}
contract=json.loads((root/'engineering-contract.json').read_text())
def purged(value,name):
    row=next(x for x in value['segments'] if x['name']==name)
    return row['start'],value['sessions'][value['sessions'].index(row['end'])-1]
m._benchmark=lambda:SimpleNamespace(
    read_contract=lambda _:contract,
    load_features=lambda _:pd.read_parquet(root/'engineering-features.parquet'),
    load_labels=lambda _:pd.read_parquet(root/'engineering-labels.parquet').iloc[:,0],
    load_eligibility=lambda _:pd.read_parquet(root/'engineering-eligibility.parquet').iloc[:,0],
    purged_range=purged)
qlib.init(region='cn',kernels=1,joblib_backend='sequential')
def forbidden(*a,**kw):raise RuntimeError('FRESH_ENGINEERING_FIT_FORBIDDEN')
DataHandlerLP.fit=DataHandlerLP.fit_process_data=ZScoreNorm.fit=forbidden
m._fit=forbidden
native=__import__(algorithm)
if algorithm=='xgboost':native.train=forbidden
else:native.CatBoost.fit=forbidden
_,dataset,_,_,_,_=m._dataset(root,restored=root)
actual=m._predict(m._load_model(root,algorithm),dataset)
expected=pd.read_parquet(root/'engineering-reference.parquet')['score']
assert actual.dtype == expected.dtype == 'float64'
assert actual.index.equals(expected.index)
np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
assert m._runtime(algorithm)=={runtime!r}
print('FRESH_SUBPROCESS_OVERLAY_RESTORE_PARITY',len(actual))
"""
    child = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=env,
        cwd=output,
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    assert "FRESH_SUBPROCESS_OVERLAY_RESTORE_PARITY" in child.stdout
