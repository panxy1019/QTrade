"""Independent fixed model-library attempts over one physically verified benchmark.

Native StaticDataLoader/DataHandlerLP/DatasetH/processors, LinearModel and LGBModel
are reused. ElasticNet's only gap is the narrow Qlib Model interface. Safe native
text/numeric arrays replace executable pickle; each restore is a fresh no-fit child.
"""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import traceback
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import factor_feature_model as resources
from qtrade.research import factor_long_evaluation as archive
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_publication import verify_signed
from qtrade.research.workflow import digest

SCHEMA = "qtrade.library-model-run.v1"
ALGORITHMS = ("ridge", "lightgbm", "elasticnet", "xgboost", "catboost", "mlp")
SOURCE_FILES = (
    "src/qtrade/research/library_models.py",
    "src/qtrade/research/library_model_components.py",
    "src/qtrade/research/library_benchmark.py",
    "scripts/run_library_models.py",
)
LGB_PARAMS = {
    "loss": "mse",
    "lambda_l1": 0,
    "lambda_l2": 1,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "max_depth": 6,
    "learning_rate": 0.05,
    "num_threads": 2,
    "seed": 20261030,
    "deterministic": True,
    "force_col_wise": True,
    "device_type": "cpu",
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
}
MAX_SECONDS, MAX_BYTES, MAX_RSS = 900, 512 * 1024**2, 4 * 1024**3
IC_MINIMUM_PAIRS = 30
OVERLAY_ROOT_ENV = "QTRADE_RESEARCH_DEPENDENCY_ROOT"
OVERLAY_PIN_ENV = "QTRADE_RESEARCH_DEPENDENCY_MANIFEST_SHA256"


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("LIBRARY_MODEL_" + code)


def _benchmark() -> Any:
    return importlib.import_module("qtrade.research.library_benchmark")


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in SOURCE_FILES}


def _runtime(algorithm: str) -> dict[str, Any]:
    require(algorithm in ALGORITHMS, "ALGORITHM")
    overlay = _dependency_overlay() if algorithm in {"xgboost", "catboost"} else None
    optional = {
        "xgboost": "qlib.contrib.model.xgboost",
        "catboost": "qlib.contrib.model.catboost_model",
        "mlp": "qlib.contrib.model.pytorch_nn",
    }
    if algorithm in optional:
        # Preserve the native import's original missing dependency exception.
        importlib.import_module(optional[algorithm])
        require(algorithm != "mlp", "MLP_REQUIRES_SEPARATE_SAFE_TENSOR_CONTRACT")
    require(metadata.version("pyqlib") == "0.9.7", "AUDITED_QLIB_REQUIRED")
    modules = [
        "qlib.data.dataset",
        "qlib.data.dataset.handler",
        "qlib.data.dataset.loader",
        "qlib.data.dataset.processor",
        "qlib.utils.paral",
        "qlib.contrib.model.linear",
    ]
    if algorithm == "lightgbm":
        modules.append("qlib.contrib.model.gbdt")
    if algorithm in optional:
        modules.append(optional[algorithm])
    packages = ["pyqlib", "numpy", "pandas", "scikit-learn", "pyarrow", "mlflow", "joblib"]
    if algorithm == "lightgbm":
        packages.append("lightgbm")
    if algorithm == "xgboost":
        # Official CPU wheels import as xgboost, but have a distinct distribution.
        installed = []
        for name in ("xgboost", "xgboost-cpu"):
            try:
                metadata.version(name)
            except metadata.PackageNotFoundError:
                continue
            installed.append(name)
        require(len(installed) == 1, "UNAMBIGUOUS_XGBOOST_DISTRIBUTION")
        packages.extend(installed)
        modules.extend(("xgboost", "xgboost.core"))
    elif algorithm in {"catboost", "mlp"}:
        packages.append("torch" if algorithm == "mlp" else algorithm)
        if algorithm == "catboost":
            modules.extend(("catboost", "catboost.core"))
    result = {
        "packages": {name: metadata.version(name) for name in packages},
        "native_source_sha256": {
            name: file_hash(Path(inspect.getfile(importlib.import_module(name))))
            for name in modules
        },
    }
    if algorithm in {"xgboost", "catboost"}:
        module_path = Path(inspect.getfile(importlib.import_module(algorithm))).resolve()
        require(
            module_path.is_relative_to(Path(sys.prefix).resolve())
            if overlay is None
            else module_path.is_relative_to(Path(overlay["pythonpath"])),
            "OPTIONAL_DEPENDENCY_LOCATION",
        )
        if overlay is not None:
            result["dependency_overlay"] = overlay
    return result


def _dependency_overlay() -> dict[str, Any] | None:
    """Verify explicit operator-pinned dependency bytes before allowing child imports."""
    root_name, pin = os.environ.get(OVERLAY_ROOT_ENV), os.environ.get(OVERLAY_PIN_ENV)
    if root_name is None and pin is None:
        return None
    require(root_name is not None and pin is not None, "DEPENDENCY_OVERLAY_EXPLICIT_PIN")
    assert root_name is not None and pin is not None
    root = Path(root_name)
    require(
        root.is_absolute()
        and not any(p.is_symlink() for p in (root, *root.parents))
        and re.fullmatch(r"[a-f0-9]{64}", pin) is not None,
        "DEPENDENCY_OVERLAY_PATH_OR_PIN",
    )
    manifest = root / "overlay-manifest.json"
    require(
        manifest.is_file()
        and not manifest.is_symlink()
        and manifest.stat().st_size <= 4 * 1024**2
        and file_hash(manifest) == pin,
        "DEPENDENCY_OVERLAY_MANIFEST",
    )
    value = json.loads(manifest.read_bytes())
    target = root / "site-packages"
    require(
        value["pythonpath_overlay"] == str(target)
        and type(value["files"]) is dict
        and 1 <= len(value["files"]) <= 20000
        and not any(
            (target / name).exists()
            for name in ("numpy", "pandas", "scipy", "sklearn", "qlib", "lightgbm", "mlflow")
        ),
        "DEPENDENCY_OVERLAY_SCOPE",
    )
    total = 0
    for name, identity in value["files"].items():
        path = target / name
        require(
            path.resolve().is_relative_to(target.resolve())
            and not any(p.is_symlink() for p in (path, *path.parents))
            and path.is_file()
            and path.stat().st_size == identity["bytes"]
            and file_hash(path) == identity["sha256"],
            "DEPENDENCY_OVERLAY_BYTES",
        )
        total += identity["bytes"]
        require(total <= 512 * 1024**2, "DEPENDENCY_OVERLAY_BYTE_BOUND")
    require(
        total == value["physical_bytes"]
        and {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
        == set(value["files"])
        and file_hash(manifest) == pin,
        "DEPENDENCY_OVERLAY_INVENTORY",
    )
    return {
        "root": str(root),
        "pythonpath": str(target),
        "manifest_sha256": pin,
        "physical_bytes": total,
    }


def _restore_environment(repo: Path, runtime: dict[str, Any]) -> dict[str, str]:
    env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "LC_ALL") if key in os.environ}
    env.update(
        LIVE_TRADING_ENABLED="false",
        PYTHONHASHSEED="0",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(repo / "src") + os.pathsep + str(repo),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    overlay = runtime.get("dependency_overlay")
    if overlay is not None:
        require(_dependency_overlay() == overlay, "RESTORE_DEPENDENCY_OVERLAY_CHANGED")
        env["PYTHONPATH"] = overlay["pythonpath"] + os.pathsep + env["PYTHONPATH"]
        env[OVERLAY_ROOT_ENV], env[OVERLAY_PIN_ENV] = overlay["root"], overlay["manifest_sha256"]
    return env


def configuration(algorithm: str) -> dict[str, Any]:
    common = {
        "label": "RAW_CLOSE_RETURN_FLOAT64",
        "validation_in_fit": False,
        "seed": 20261030,
        "threads": 2,
        "search": False,
        "ic_minimum_pairs": IC_MINIMUM_PAIRS,
        "processor_joblib_backend": "sequential",
    }
    params: dict[str, Any] = {
        "ridge": {"alpha": 1.0, "fit_intercept": True, "include_valid": False},
        "lightgbm": {**LGB_PARAMS, "num_boost_round": 100, "early_stopping_rounds": 0},
        "elasticnet": {
            "alpha": 0.0001,
            "l1_ratio": 0.5,
            "max_iter": 5000,
            "tol": 1e-6,
            "fit_intercept": True,
            "selection": "cyclic",
        },
        "xgboost": {
            "objective": "reg:squarederror",
            "max_depth": 6,
            "eta": 0.05,
            "reg_alpha": 0,
            "reg_lambda": 1,
            "tree_method": "hist",
            "subsample": 1,
            "colsample_bytree": 1,
            "nthread": 2,
            "seed": 20261030,
            "num_boost_round": 100,
        },
        "catboost": {
            "loss_function": "RMSE",
            "depth": 6,
            "learning_rate": 0.05,
            "l2_leaf_reg": 1,
            "iterations": 100,
            "random_seed": 20261030,
            "thread_count": 2,
            "task_type": "CPU",
            "allow_writing_files": False,
        },
        "mlp": {
            "max_steps": 100,
            "early_stop_rounds": 0,
            "GPU": -1,
            "seed": 20261030,
            "pt_model_kwargs": {"input_dim": 158, "layers": [64]},
        },
    }
    require(algorithm in params, "ALGORITHM")
    return {**common, "parameters": params[algorithm]}


def _index_hash(index: Any) -> str:
    return digest([[str(day.date()), str(code)] for day, code in index])


def _guard(output: Path, started: float) -> None:
    require(monotonic() - started <= MAX_SECONDS, "TIME_BUDGET")
    require(resources._peak_rss() <= MAX_RSS, "RSS_BUDGET")
    require(shutil.disk_usage(output).free >= 2 * 1024**3, "LOCAL_DISK_RESERVE")


def _arrays(path: Path, expected: set[str]) -> dict[str, Any]:
    import numpy as np

    with zipfile.ZipFile(path) as packed:
        entries = packed.infolist()
        require(
            {entry.filename for entry in entries} == {name + ".npy" for name in expected}
            and len(entries) == len(expected)
            and sum(entry.file_size for entry in entries) <= 65536,
            "NUMERIC_STATE_BUDGET",
        )
    with np.load(path, allow_pickle=False) as state:
        return {name: state[name].copy() for name in expected}


def _candidate_rows(contract: dict[str, Any]) -> int:
    if contract.get("schema_version") == "qtrade.library-benchmark.v2":
        return int(_benchmark().scope_parameters(contract)["candidate_rows"])
    return 67800


def _scores(root: Path, *, max_rows: int = 67800) -> Any:
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    path = root / "scores.parquet"
    info = pq.ParquetFile(path).metadata
    require(
        max_rows in (67800, 135600)
        and info.num_rows <= max_rows
        and info.num_columns == 3
        and sum(info.row_group(i).total_byte_size for i in range(info.num_row_groups))
        <= 16 * 1024**2,
        "SCORE_DECODE_BUDGET",
    )
    return pq.read_table(path).to_pandas()


def _inputs(root: Path, expected: str | None = None) -> tuple[Any, ...]:
    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]

    api = _benchmark()
    contract = api.read_contract(root)
    require(expected is None or contract["benchmark_id"] == expected, "BENCHMARK_ID")
    features, labels, eligibility = (
        api.load_features(root),
        api.load_labels(root),
        api.load_eligibility(root),
    )
    require(
        features.index.equals(labels.index)
        and features.index.equals(eligibility.index)
        and features.index.is_unique
        and features.index.is_monotonic_increasing
        and features.index.names == ["datetime", "instrument"]
        and len(features.columns) == 158
        and features.columns.is_unique
        and len(features) <= _candidate_rows(contract)
        and features.shape[1] == 158,
        "COMMON_FEATURE_LABEL_GRID",
    )
    require(eligibility.dtype == bool and not eligibility.isna().any(), "ELIGIBILITY")
    wanted = pd.MultiIndex.from_product(
        [pd.to_datetime(contract["sessions"]), contract["instruments"]],
        names=["datetime", "instrument"],
    )
    require(features.index.equals(wanted), "CONTRACT_FULL_GRID")
    # Predict only by the common source/quality eligibility, never by future labels.
    selected = eligibility.to_numpy()
    features, labels = (
        features.loc[selected].astype("float64"),
        labels.loc[selected].astype("float64"),
    )
    require(not features.empty and np.isfinite(labels.dropna()).all(), "RAW_LABEL_VALUES")
    frame = pd.concat({"feature": features, "label": labels.to_frame("LABEL0")}, axis=1)
    return contract, frame, eligibility


def _dataset(
    root: Path, *, expected: str | None = None, restored: Path | None = None
) -> tuple[Any, ...]:
    import numpy as np

    Handler = importlib.import_module("qlib.data.dataset.handler").DataHandlerLP
    Loader = importlib.import_module("qlib.data.dataset.loader").StaticDataLoader
    Dataset = importlib.import_module("qlib.data.dataset").DatasetH
    processor = importlib.import_module("qlib.data.dataset.processor")
    contract, frame, eligibility = _inputs(root, expected)
    fit_start, fit_end = _benchmark().purged_range(contract, "train")
    norm = processor.ZScoreNorm(
        fit_start_time=fit_start, fit_end_time=fit_end, fields_group="feature"
    )
    handler = Handler(
        data_loader=Loader(frame),
        start_time=contract["sessions"][0],
        end_time=contract["sessions"][-1],
        init_data=False,
        infer_processors=[
            processor.ProcessInf(),
            norm,
            processor.Fillna(fields_group="feature", fill_value=0),
        ],
        learn_processors=[processor.DropnaLabel()],
    )
    if restored is not None:
        state = _arrays(restored / "processor-state.npz", {"mean", "scale", "ignore"})
        norm.mean_train, norm.std_train, norm.ignore = (
            state["mean"],
            state["scale"],
            state["ignore"],
        )
        require(
            norm.mean_train.shape == norm.std_train.shape == norm.ignore.shape == (158,),
            "PROCESSOR_DIMENSIONS",
        )
        norm.cols = frame["feature"].columns.map(lambda name: ("feature", name))
    # ProcessInf's datetime_groupby_apply uses ParallelExt(n_jobs=-1) without
    # consulting Qlib C.joblib_backend. Bind its native joblib backend directly
    # to avoid copying the complete frame into a worker process per CPU.
    with importlib.import_module("joblib").parallel_backend("sequential", n_jobs=1):
        handler.setup_data(init_type=Handler.IT_LS if restored is not None else Handler.IT_FIT_SEQ)
    ranges = {row["name"]: (row["start"], row["end"]) for row in contract["segments"]}
    inference = Dataset(handler=handler, segments=ranges)
    training = Dataset(handler=handler, segments={"train": (fit_start, fit_end)})
    fit_frame = training.prepare("train", col_set=["feature", "label"], data_key="learn")
    require(not fit_frame.empty and np.isfinite(fit_frame.to_numpy()).all(), "FINITE_TRAIN")
    require(
        str(fit_frame.index.get_level_values("datetime").max().date()) <= fit_end,
        "TRAIN_ENDPOINT_LEAK",
    )
    processed = inference.prepare(slice(None), col_set="feature", data_key="infer")
    require(
        processed.index.equals(frame.index) and np.isfinite(processed.to_numpy()).all(),
        "FINITE_INFERENCE",
    )
    return contract, inference, training, norm, fit_frame, eligibility


def _model(algorithm: str) -> Any:
    if algorithm == "ridge":
        return importlib.import_module("qlib.contrib.model.linear").LinearModel(
            estimator="ridge", alpha=1.0, fit_intercept=True, include_valid=False
        )
    if algorithm == "lightgbm":
        return importlib.import_module("qlib.contrib.model.gbdt").LGBModel(**LGB_PARAMS)
    if algorithm == "elasticnet":
        return importlib.import_module("qtrade.research.library_model_components").ElasticNetModel()
    if algorithm == "xgboost":
        params = dict(configuration(algorithm)["parameters"])
        params.pop("num_boost_round")
        return _optional_model(algorithm, params)
    if algorithm == "catboost":
        params = dict(configuration(algorithm)["parameters"])
        params.pop("loss_function")
        return _optional_model(algorithm, params)
    if algorithm == "mlp":
        params = dict(configuration(algorithm)["parameters"])
        return importlib.import_module("qlib.contrib.model.pytorch_nn").DNNModelPytorch(**params)
    raise ValueError("LIBRARY_MODEL_ALGORITHM_NOT_EXECUTABLE")


def _optional_model(algorithm: str, params: dict[str, Any]) -> Any:
    """Retain Qlib/native predictors while bounding native inference thread pools."""
    module = "xgboost" if algorithm == "xgboost" else "catboost_model"
    name = "XGBModel" if algorithm == "xgboost" else "CatBoostModel"
    base: Any = getattr(importlib.import_module("qlib.contrib.model." + module), name)

    class BoundedNativePredictor(base):  # type: ignore[misc]
        def predict(self, dataset: Any, segment: Any = "test") -> Any:
            import pandas as pd

            require(self.model is not None, "OPTIONAL_MODEL_NOT_FITTED")
            frame = dataset.prepare(segment, col_set="feature", data_key="infer")
            if algorithm == "xgboost":
                matrix = importlib.import_module("xgboost").DMatrix(frame, nthread=2)
                values = self.model.predict(matrix)
            else:
                values = self.model.predict(frame.to_numpy(), thread_count=2, task_type="CPU")
            return pd.Series(values, index=frame.index, dtype="float64")

    return BoundedNativePredictor(**params)


def _fit(model: Any, training: Any, algorithm: str, history: dict[str, Any]) -> None:
    """The optional native predictors need a narrow explicit train-only fitting gap."""
    if algorithm == "lightgbm":
        model.fit(
            training,
            num_boost_round=100,
            early_stopping_rounds=0,
            verbose_eval=0,
            evals_result=history,
        )
    elif algorithm in {"xgboost", "catboost"}:
        frame = training.prepare("train", col_set=["feature", "label"], data_key="learn")
        x, y = frame["feature"].to_numpy(), frame["label"].to_numpy().reshape(-1)
        if algorithm == "xgboost":
            native = importlib.import_module("xgboost")
            data = native.DMatrix(x, label=y, nthread=2)
            model.model = native.train(
                model._params,
                data,
                num_boost_round=100,
                evals=[(data, "train")],
                evals_result=history,
                verbose_eval=False,
            )
        else:
            native = importlib.import_module("catboost")
            params = configuration(algorithm)["parameters"]
            model.model = native.CatBoost(params)
            model.model.fit(native.Pool(x, label=y), use_best_model=False, verbose=False)
            history.update(model.model.get_evals_result())
    else:
        model.fit(training)


def _predict(model: Any, dataset: Any) -> Any:
    import numpy as np
    import pandas as pd

    parts = [
        model.predict(dataset, segment=name).rename("score") for name in ("train", "valid", "test")
    ]
    scores = pd.concat(parts).sort_index()
    require(
        scores.index.is_unique
        and scores.index.is_monotonic_increasing
        and np.isfinite(scores.to_numpy()).all(),
        "PREDICTION_GRID",
    )
    return scores


def _distribution(values: Any) -> dict[str, Any]:
    import numpy as np

    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    return {
        "rows": len(array),
        "finite_rows": len(finite),
        "unique": len(np.unique(finite)),
        "mean": float(finite.mean()) if len(finite) else None,
        "std_ddof0": float(finite.std()) if len(finite) else None,
        "minimum": float(finite.min()) if len(finite) else None,
        "maximum": float(finite.max()) if len(finite) else None,
    }


def diagnostics(scores: Any, labels: Any, contract: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    result: dict[str, dict[str, Any]] = {}
    for segment in contract["segments"]:
        name = segment["name"]
        start, end = _benchmark().purged_range(contract, name)
        selected = scores.loc[slice(segment["start"], segment["end"])]
        days = []
        for day, daily in selected.groupby(level="datetime", sort=True):
            paired = pd.concat([daily, labels.reindex(daily.index).rename("label")], axis=1)
            in_range = start <= str(day.date()) <= end
            finite = np.isfinite(paired.to_numpy()).all(axis=1)
            usable = paired.loc[finite] if in_range else paired.iloc[:0]
            reason = (
                "SEGMENT_ENDPOINT_PURGED"
                if not in_range
                else "INSUFFICIENT_PAIRS"
                if len(usable) < IC_MINIMUM_PAIRS
                else "CONSTANT_PREDICTION"
                if usable["score"].nunique() < 2
                else "CONSTANT_LABEL"
                if usable["label"].nunique() < 2
                else None
            )
            ic = float(usable["score"].corr(usable["label"])) if reason is None else None
            rank = (
                float(
                    usable["score"]
                    .rank(method="average")
                    .corr(usable["label"].rank(method="average"))
                )
                if reason is None
                else None
            )
            days.append(
                {
                    "session": str(day.date()),
                    "prediction_rows": len(daily),
                    "valid_pairs": len(usable),
                    "reason": reason,
                    "ic": ic,
                    "rank_ic": rank,
                }
            )
        result[name] = {
            "minimum_pairs": IC_MINIMUM_PAIRS,
            "prediction": _distribution(selected),
            "days": days,
            "ic": {
                "mean": _mean([row["ic"] for row in days]),
                "valid_days": sum(row["ic"] is not None for row in days),
            },
            "rank_ic": {
                "mean": _mean([row["rank_ic"] for row in days]),
                "valid_days": sum(row["rank_ic"] is not None for row in days),
            },
            "unseen_test_claim": False,
        }
    return result


def _mean(values: list[Any]) -> float | None:
    selected = [float(value) for value in values if value is not None and math.isfinite(value)]
    return sum(selected) / len(selected) if selected else None


def _freeze(model: Any, algorithm: str, norm: Any, root: Path) -> dict[str, Any]:
    import numpy as np

    np.savez(
        root / "processor-state.npz", mean=norm.mean_train, scale=norm.std_train, ignore=norm.ignore
    )
    if algorithm == "lightgbm":
        (root / "model.txt").write_text(model.model.model_to_string(), encoding="utf-8")
        return {
            "format": "NATIVE_LIGHTGBM_TEXT",
            "trees": model.model.num_trees(),
            "leaves": [tree["num_leaves"] for tree in model.model.dump_model()["tree_info"]],
            "splits": int(model.model.feature_importance("split").sum()),
        }
    if algorithm == "xgboost":
        model.model.save_model(root / "model.json")
        return {"format": "NATIVE_XGBOOST_JSON", "trees": len(model.model.get_dump())}
    if algorithm == "catboost":
        model.model.save_model(str(root / "model.cbm"))
        return {"format": "NATIVE_CATBOOST_CBM", "trees": int(model.model.tree_count_)}
    if algorithm == "mlp":
        raise ValueError("LIBRARY_MODEL_MLP_FREEZE_REQUIRES_SEPARATE_TENSOR_CONTRACT")
    np.savez(root / "model-state.npz", coefficients=model.coef_, intercept=model.intercept_)
    return {
        "format": "NUMERIC_COEFFICIENTS_NO_PICKLE",
        "nonzero_coefficients": int(np.count_nonzero(model.coef_)),
        "iterations": getattr(model, "n_iter_", None),
        "dual_gap": getattr(model, "dual_gap_", None),
    }


def _load_model(root: Path, algorithm: str) -> Any:

    model = _model(algorithm)
    if algorithm == "lightgbm":
        model.model = importlib.import_module("lightgbm").Booster(
            model_file=str(root / "model.txt")
        )
    elif algorithm == "xgboost":
        model.model = importlib.import_module("xgboost").Booster(params={"nthread": 2})
        model.model.load_model(root / "model.json")
    elif algorithm == "catboost":
        model.model = importlib.import_module("catboost").CatBoost()
        model.model.load_model(str(root / "model.cbm"))
    else:
        state = _arrays(root / "model-state.npz", {"coefficients", "intercept"})
        require(
            state["coefficients"].shape == (158,) and state["intercept"].shape == (),
            "MODEL_DIMENSIONS",
        )
        model.coef_, model.intercept_ = state["coefficients"], float(state["intercept"])
    return model


def _inventory(root: Path, excluded: set[str]) -> dict[str, dict[str, Any]]:
    require(not any(p.is_symlink() for p in (root, *root.parents)), "SYMLINK_ROOT")
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "SYMLINK_ARTIFACT")
        if path.is_file() and path.relative_to(root).as_posix() not in excluded:
            require(path.stat().st_nlink == 1, "LINKED_ARTIFACT")
            result[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
    require(sum(row["bytes"] for row in result.values()) <= MAX_BYTES, "OUTPUT_BUDGET")
    return result


def _read_frozen(root: Path) -> dict[str, Any]:
    require(not (root / "failure.json").exists(), "FAILED_ARCHIVE")
    frozen = archive._read_json(root / "frozen.json")
    verify_signed(frozen)
    require(
        frozen["schema_version"] == SCHEMA
        and frozen["algorithm_id"] in ALGORITHMS
        and frozen["state"] == "FROZEN_RESEARCH_ONLY"
        and re.fullmatch(r"[a-f0-9]{40}", frozen["source_revision"]) is not None
        and set(frozen["source_sha256"]) == set(SOURCE_FILES)
        and all(
            type(frozen.get(key)) is type(value) and frozen[key] == value
            for key, value in AUTHORITY.items()
        ),
        "FROZEN_HEADER",
    )
    required = {
        "scores.parquet",
        "processor.json",
        "processor-state.npz",
        "diagnostics.json",
        "training-history.json",
        "attempt.json",
    }
    model_file = {
        "lightgbm": "model.txt",
        "xgboost": "model.json",
        "catboost": "model.cbm",
        "ridge": "model-state.npz",
        "elasticnet": "model-state.npz",
    }
    require(frozen["algorithm_id"] in model_file, "MODEL_ARTIFACT_CONTRACT")
    required.add(model_file[frozen["algorithm_id"]])
    require(
        required <= set(frozen["files"])
        and frozen["configuration"] == configuration(frozen["algorithm_id"])
        and sum(row["bytes"] for row in frozen["files"].values()) <= MAX_BYTES,
        "FROZEN_CONTRACT",
    )
    for name, row in frozen["files"].items():
        path = root / name
        require(
            path.resolve().is_relative_to(root.resolve())
            and not any(p.is_symlink() for p in (path, *path.parents))
            and path.stat().st_nlink == 1
            and path.stat().st_size == row["bytes"]
            and file_hash(path) == row["sha256"],
            "FROZEN_FILE_CHANGED",
        )
    return dict(frozen)


def restore_model(root: Path, benchmark_root: Path, output: Path) -> dict[str, Any]:
    """Fresh-process restoration from bounded non-executable model/state files."""
    import numpy as np

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    frozen = _read_frozen(root)
    require(_sources() == frozen["source_sha256"], "RESTORE_SOURCE")
    require(_runtime(frozen["algorithm_id"]) == frozen["runtime"], "RESTORE_RUNTIME")
    importlib.import_module("qlib").init(
        region="cn",
        kernels=1,
        joblib_backend="sequential",
        expression_cache=None,
        dataset_cache=None,
    )

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("LIBRARY_MODEL_REFIT_FORBIDDEN")

    handler = importlib.import_module("qlib.data.dataset.handler").DataHandlerLP
    processors = importlib.import_module("qlib.data.dataset.processor")
    handler.fit = handler.fit_process_data = forbidden
    processors.Processor.fit = processors.ZScoreNorm.fit = forbidden
    importlib.import_module("qlib.contrib.model.linear").LinearModel.fit = forbidden
    importlib.import_module("sklearn.linear_model").Ridge.fit = forbidden
    importlib.import_module("sklearn.linear_model").ElasticNet.fit = forbidden
    if frozen["algorithm_id"] == "elasticnet":
        importlib.import_module(
            "qtrade.research.library_model_components"
        ).ElasticNetModel.fit = forbidden
    if frozen["algorithm_id"] == "lightgbm":
        importlib.import_module("qlib.contrib.model.gbdt").LGBModel.fit = forbidden
        lightgbm: Any = importlib.import_module("lightgbm")
        lightgbm.train = forbidden
    elif frozen["algorithm_id"] == "xgboost":
        importlib.import_module("qlib.contrib.model.xgboost").XGBModel.fit = forbidden
        xgboost: Any = importlib.import_module("xgboost")
        xgboost.train = forbidden
    elif frozen["algorithm_id"] == "catboost":
        importlib.import_module("qlib.contrib.model.catboost_model").CatBoostModel.fit = forbidden
        importlib.import_module("catboost").CatBoost.fit = forbidden
    contract, data, _, norm, _, _ = _dataset(
        benchmark_root, expected=frozen["benchmark_id"], restored=root
    )
    scores = _predict(_load_model(root, frozen["algorithm_id"]), data)
    original = _scores(root, max_rows=_candidate_rows(contract))["score"]
    require(
        scores.index.equals(original.index)
        and np.allclose(scores, original, rtol=1e-12, atol=1e-12),
        "RESTORE_PREDICTIONS",
    )
    with np.load(root / "processor-state.npz", allow_pickle=False) as state:
        require(
            np.array_equal(norm.mean_train, state["mean"], equal_nan=True)
            and np.array_equal(norm.std_train, state["scale"], equal_nan=True)
            and np.array_equal(norm.ignore, state["ignore"]),
            "RESTORE_PROCESSORS_CHANGED",
        )
    result = signed(
        {
            **AUTHORITY,
            "schema_version": SCHEMA,
            "state": "RESTORE_PARITY_VERIFIED",
            "run_id": frozen["run_id"],
            "benchmark_id": frozen["benchmark_id"],
            "algorithm_id": frozen["algorithm_id"],
            "frozen_sha256": frozen["evidence_sha256"],
            "rows": len(scores),
            "index_sha256": _index_hash(scores.index),
            "maximum_score_difference": float(np.max(np.abs(scores - original))),
            "fit_methods_forbidden": True,
            "pickle_loaded": False,
            "verified_at": datetime.now(UTC).isoformat(),
        }
    )
    require(not output.exists(), "RESTORE_OUTPUT_EXISTS")
    archive._write_json(output, result)
    return result


def run_model(
    *,
    benchmark_root: Path,
    algorithm_id: str,
    output_root: Path,
    source_revision: str,
    expected_benchmark_id: str | None = None,
) -> dict[str, Any]:
    """One create-only real attempt; failure preserves its original exception/unknown metrics."""
    require(
        algorithm_id in ALGORITHMS and re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None,
        "ALGORITHM_OR_REVISION",
    )
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(os.environ.get("PYTHONHASHSEED") == "0", "STARTUP_HASHSEED_ZERO")
    output = archive._isolated_output(
        output_root, (Path(__file__).resolve().parents[3], benchmark_root)
    )
    started, run_id = monotonic(), "library-model-" + uuid4().hex
    header: dict[str, Any] = {
        **AUTHORITY,
        "schema_version": SCHEMA,
        "run_id": run_id,
        "algorithm_id": algorithm_id,
        "benchmark_id": expected_benchmark_id,
        "source_revision": source_revision,
        "source_sha256": _sources(),
    }
    archive._write_json(
        output / "attempt.json",
        signed({**header, "state": "ATTEMPTED", "started_at": datetime.now(UTC).isoformat()}),
    )
    try:
        # Check contract identity even on failed dependency attempts; no fabricated score panel.
        contract = _benchmark().read_contract(benchmark_root)
        require(
            expected_benchmark_id is None or contract["benchmark_id"] == expected_benchmark_id,
            "BENCHMARK_ID",
        )
        header["benchmark_id"] = contract["benchmark_id"]
        runtime = _runtime(algorithm_id)
        _guard(output, started)
        qlib = importlib.import_module("qlib")
        qlib.init(
            region="cn",
            kernels=1,
            joblib_backend="sequential",
            expression_cache=None,
            dataset_cache=None,
            exp_manager={
                "class": "MLflowExpManager",
                "module_path": "qlib.workflow.expm",
                "kwargs": {
                    "uri": (output / "tracking").as_uri(),
                    "default_exp_name": "library-benchmark-20261030",
                },
            },
        )
        contract, inference, training, norm, fit, eligibility = _dataset(
            benchmark_root, expected=header["benchmark_id"]
        )
        model = _model(algorithm_id)
        history: dict[str, Any] = {}
        _guard(output, started)
        R = importlib.import_module("qlib.workflow").R
        with R.start(experiment_name="library-benchmark-20261030", recorder_name=run_id):
            R.log_params(
                benchmark_id=header["benchmark_id"],
                algorithm_id=algorithm_id,
                source_revision=source_revision,
                label="RAW_CLOSE_RETURN_FLOAT64",
                fit_index_sha256=_index_hash(fit.index),
                validation_in_fit=False,
            )
            _fit(model, training, algorithm_id, history)
            scores = _predict(model, inference)
            R.log_metrics(
                train_rows=len(fit),
                prediction_rows=len(scores),
                prediction_unique=int(scores.nunique()),
            )
        expected_index = eligibility.index[eligibility.to_numpy()]
        require(scores.index.equals(expected_index), "COMMON_ELIGIBLE_PREDICTION_GRID")
        _guard(output, started)
        scores.to_frame().to_parquet(output / "scores.parquet")
        structure = _freeze(model, algorithm_id, norm, output)
        raw_labels = _benchmark().load_labels(benchmark_root)
        report = diagnostics(scores, raw_labels, contract)
        processor = {
            "fit_range": list(_benchmark().purged_range(contract, "train")),
            "fit_rows": len(fit),
            "fit_index_sha256": _index_hash(fit.index),
            "feature_order": list(inference.prepare("train", col_set="feature").columns),
            "learning_label": "RAW_CLOSE_RETURN_FLOAT64",
            "fitting_includes_valid": False,
            "feature_zero_fill_is_not_price_fill": True,
            "raw_train_label": _distribution(fit["label"].to_numpy().reshape(-1)),
            "nonconstant_features": int((fit["feature"].nunique() > 1).sum()),
            "all_missing_feature_columns": [
                int(i) for i, value in enumerate(norm.mean_train) if not math.isfinite(float(value))
            ],
        }
        for name, value in (
            ("processor.json", processor),
            ("diagnostics.json", report),
            ("training-history.json", history),
        ):
            archive._write_json(output / name, value)
        frozen = signed(
            {
                **header,
                "state": "FROZEN_RESEARCH_ONLY",
                "runtime": runtime,
                "configuration": configuration(algorithm_id),
                "model_structure": structure,
                "files": _inventory(
                    output, {"frozen.json", "independent-restore.json", "independent-restore.log"}
                ),
            }
        )
        archive._write_json(output / "frozen.json", frozen)
        repo = Path(__file__).resolve().parents[3]
        env = _restore_environment(repo, runtime)
        with (output / "independent-restore.log").open("xb") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "scripts.run_library_models",
                    "restore",
                    "--model-root",
                    str(output),
                    "--benchmark-root",
                    str(benchmark_root),
                    "--output",
                    str(output / "independent-restore.json"),
                ],
                check=True,
                cwd=repo,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(1, int(MAX_SECONDS - (monotonic() - started))),
            )
        require(
            _benchmark().read_contract(benchmark_root) == contract
            and _sources() == header["source_sha256"]
            and _runtime(algorithm_id) == runtime,
            "INPUT_OR_SOURCE_CHANGED",
        )
        _guard(output, started)
        result = signed(
            {
                **header,
                "state": "COMPLETE_RESEARCH_MODEL",
                "runtime": runtime,
                "configuration": configuration(algorithm_id),
                "prediction_rows": len(scores),
                "prediction_index_sha256": _index_hash(scores.index),
                "model_structure": structure,
                "train_rows": len(fit),
                "metrics": report,
                "portfolio_performance": None,
                "new_model_admission": False,
                "completed_at": datetime.now(UTC).isoformat(),
                "elapsed_seconds": monotonic() - started,
                "process_peak_rss_bytes": resources._peak_rss(),
            }
        )
        archive._write_json(output / "result.json", result)
        manifest = signed(
            {
                **header,
                "state": "COMPLETE_RESEARCH_MODEL",
                "files": _inventory(output, {"manifest.json"}),
            }
        )
        archive._write_json(output / "manifest.json", manifest)
        verify_model_archive(output, benchmark_root=benchmark_root)
        return result
    except Exception as error:
        (output / "manifest.json").unlink(missing_ok=True)
        (output / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
        archive._write_json(
            output / "failure.json",
            signed(
                {
                    **header,
                    "state": "FAILED",
                    "error_type": type(error).__name__,
                    "error_message": str(error)[:1000],
                    "missing_dependency": getattr(error, "name", None),
                    "metrics": None,
                    "scores": None,
                    "portfolio_performance": None,
                    "failed_at": datetime.now(UTC).isoformat(),
                    "new_model_admission": False,
                }
            ),
        )
        raise


def verify_model_archive(root: Path, *, benchmark_root: Path) -> dict[str, Any]:
    import numpy as np

    frozen = _read_frozen(root)
    manifest, result, proof = (
        archive._read_json(root / name)
        for name in ("manifest.json", "result.json", "independent-restore.json")
    )
    for document in (manifest, result, proof):
        verify_signed(document)
        require(
            all(
                document[key] == frozen[key]
                for key in (*AUTHORITY, "schema_version", "run_id", "benchmark_id", "algorithm_id")
            ),
            "RUN_BINDING",
        )
    require(manifest["files"] == _inventory(root, {"manifest.json"}), "PHYSICAL_INVENTORY")
    contract, _, eligibility = _inputs(benchmark_root, frozen["benchmark_id"])
    scores = _scores(root, max_rows=_candidate_rows(contract))
    require(
        list(scores) == ["score"]
        and scores.index.equals(eligibility.index[eligibility.to_numpy()])
        and len(scores) == result["prediction_rows"]
        and np.isfinite(scores.to_numpy()).all()
        and _index_hash(scores.index) == result["prediction_index_sha256"],
        "SCORE_GRID",
    )
    require(
        result["state"] == manifest["state"] == "COMPLETE_RESEARCH_MODEL"
        and result["configuration"] == frozen["configuration"]
        and result["runtime"] == frozen["runtime"]
        and result["source_sha256"] == manifest["source_sha256"] == frozen["source_sha256"]
        and proof["state"] == "RESTORE_PARITY_VERIFIED"
        and proof["frozen_sha256"] == frozen["evidence_sha256"]
        and proof["fit_methods_forbidden"] is True
        and proof["pickle_loaded"] is False
        and proof["rows"] == len(scores)
        and proof["index_sha256"] == _index_hash(scores.index)
        and math.isfinite(proof["maximum_score_difference"])
        and 0 <= proof["maximum_score_difference"] <= 1e-10,
        "RESTORE_PROOF",
    )
    labels = _benchmark().load_labels(benchmark_root)
    replayed = diagnostics(scores["score"], labels, contract)
    require(
        result["metrics"] == archive._read_json(root / "diagnostics.json") == replayed,
        "DIAGNOSTICS_REPLAY",
    )
    return dict(result)
