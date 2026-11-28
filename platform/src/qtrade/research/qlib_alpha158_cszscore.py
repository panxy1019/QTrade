"""Independent predeclared Alpha158 CSZScore label-learning recipe.

The v1 model/archive verifier and execution source pins stay unchanged. Reuse
v1's bounded READY/native-source/resource/feature helpers and fitted-state proof;
this version owns its changed learning labels and strict read-only verifier.
"""

from __future__ import annotations

import inspect
import math
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Context, Decimal, localcontext
from importlib import import_module
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_feature_model as resources
from qtrade.research import factor_long_evaluation as archive
from qtrade.research import qlib_feature_model as legacy
from qtrade.research.data_versions import file_hash
from qtrade.research.strategy_contract import ready_dataset, supported_universe
from qtrade.research.workflow import digest

SCHEMA = "qtrade.qlib-alpha158-cszscore-model.v1"
KIND = legacy.KIND
RECIPE_ID = "alpha158-lgbm-close1-cszscore-20261029-v1"
BASELINE_ID = "qlib-feature-model-524d7c7985be429a9185a0b56f432a15"
BASELINE_SHA256 = "b8567b1af0cfbc267ffdaf3d23ee41b18237c104d630e12b293bf70f8496758d"
BASELINE_SCOPE_FIELDS = (
    "data_binding", "calendar", "instruments", "qualified_intervals", "segments", "purged_train",
    "feature_order", "sample_counts", "sample_index_sha256", "train_fit_index_sha256",
)
# Common immutable fields of the original b8567b1a specification; learning labels differ.
BASELINE_SCOPE_SHA256 = "690fa452ccc5842b2b88aeaecfff2998bac9c8ce420c9f947c3b84f82d27c5e8"
PREDECLARATION = {
    "path": "plans/research/2026-10-29-alpha158-next-round.md",
    "sha256": "cc8dd6116bea3abeb530f052a96d09b35c750dc2f13ab4edc678eea891e5afd0",
}
LABEL, MODEL, FIT = legacy.LABEL, dict(legacy.MODEL), dict(legacy.FIT)
OFFICIAL_RECIPE = legacy.OFFICIAL_RECIPE
ZSCORE_SOURCE_SHA256 = "f4f4df90a3fcf410df3225dec24cc2cbc8998c5b5c03c09b55f933f7668feb14"
OVERRIDES = {**legacy.OVERRIDES,
             "learn_processors": ["DropnaLabel", "CSZScoreNorm(label,train-only,zscore)"]}
LIMITATIONS = [*legacy.LIMITATIONS, "SCORES_ARE_CSZSCORE_LABEL_UNITS_NOT_RAW_RETURN",
               "PREVIOUSLY_OBSERVED_2026_TEST_NOT_UNSEEN",
               "SINGLE_PREDECLARED_RECIPE_NO_GRID_OR_TEST_SELECTION"]
_budgets, _plan = legacy._budgets, legacy._plan
_index_hash, _finite_values = legacy._index_hash, legacy._finite_values
_processor_state, _write_frame = legacy._processor_state, legacy._write_frame


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_ALPHA158_CSZSCORE_" + code)


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    names = {"src/qtrade/research/qlib_alpha158_cszscore.py",
             "src/qtrade/research/qlib_alpha158_label_processors.py",
             "src/qtrade/research/qlib_alpha158_cszscore_portfolio.py",
             "scripts/run_qlib_alpha158_cszscore.py",
             "scripts/run_qlib_alpha158_predeclared_round.py",
             "scripts/run_qlib_alpha158_cszscore_portfolio.py", PREDECLARATION["path"]}
    require(file_hash(root / PREDECLARATION["path"]) == PREDECLARATION["sha256"],
            "PREDECLARATION_CHANGED_REQUIRES_NEW_RECIPE")
    return {**legacy._sources(), **{name: file_hash(root / name) for name in sorted(names)}}


def _runtime() -> dict[str, Any]:
    runtime = legacy._runtime()
    source = file_hash(Path(inspect.getfile(import_module("qlib.utils.data"))))
    require(source == ZSCORE_SOURCE_SHA256, "OFFICIAL_NATIVE_ZSCORE_SOURCE_CHANGED")
    runtime["sources"] = {**runtime["sources"], "qlib.utils.data": source}
    return runtime


def load_baseline(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Admit exactly the already-observed original physical model, without unpickling."""
    manifest = legacy.verify_model_archive(root, specification_sha256=BASELINE_SHA256)
    spec = archive._read_json(root / "specification.json")
    require(spec["experiment_id"] == BASELINE_ID and manifest["experiment_id"] == BASELINE_ID
            and len(spec["instruments"]) == 100
            and spec["sample_counts"] == {"train": 3200, "valid": 1600, "test": 1600},
            "FIXED_100_BY_64_BASELINE_REQUIRED")
    return spec, manifest


def verify_learning_labels(frame: Any, train: dict[str, str]) -> None:
    """Replay the audited native zscore expression without importing Qlib/pickle."""
    import numpy as np

    selected = frame["session"].between(train["start"], train["end"])
    fitting = frame.loc[selected & frame["label"].notna()]
    # Qlib v0.9.7 utils.data.zscore uses pandas' sample std (ddof=1).
    expected = fitting.groupby("session", sort=False)["label"].transform(
        lambda values: (values - values.mean()) / values.std())
    require(not fitting.empty and np.isfinite(expected.to_numpy()).all()
            and np.allclose(fitting["learned_label"], expected, atol=1e-6, rtol=1e-6)
            and frame.loc[~frame.index.isin(fitting.index), "learned_label"].isna().all(),
            "TRAIN_ONLY_NATIVE_LABEL_REPLAY")


def _distribution(series: Any) -> dict[str, Any]:
    import numpy as np

    finite = series[np.isfinite(series)]
    return {"rows": len(series), "finite_rows": len(finite),
            "unique_values": int(finite.nunique()),
            "mean": float(finite.mean()) if len(finite) else None,
            "std_ddof0": float(finite.std(ddof=0)) if len(finite) else None,
            "minimum": float(finite.min()) if len(finite) else None,
            "maximum": float(finite.max()) if len(finite) else None}


def build_diagnostics(root: Path, segments: list[dict[str, str]],
                      train: dict[str, str]) -> dict[str, Any]:
    """Training-scale checks, followed by fixed five-group valid diagnostics.

    Raw close labels are endpoint-purged. These gross group labels are not an
    executable next-open portfolio. No test metric is used for recipe selection.
    """
    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]

    training = pd.read_parquet(root / "samples-train.parquet")
    fitting = training.loc[training["session"].between(train["start"], train["end"])]
    valid = pd.read_parquet(root / "samples-valid.parquet")
    days, previous = [], None
    # Reuse the original tie, correlation, group and turnover calculations under
    # an explicit context rather than inheriting an interactive Decimal context.
    with localcontext(Context(prec=28)):
        for session, frame in valid.groupby("session", sort=True):
            scores = {str(row.instrument): Decimal(str(row.prediction))
                      for row in frame.itertuples() if math.isfinite(row.prediction)}
            labels = {str(row.instrument): Decimal(str(row.label))
                      for row in frame.itertuples() if math.isfinite(row.label)}
            result = daily._daily_metrics(scores, labels, minimum=5, quantiles=5,
                                          previous_top=previous)
            previous = set(result["top_instruments"]) if result["top_instruments"] else None
            days.append({"session": session, "candidates": len(frame), **result,
                         "missing_label_rows": int((~np.isfinite(frame["label"])).sum()),
                         "label_reason": "SEGMENT_ENDPOINT_PURGED" if
                         (frame["label_exit_session"].isna()
                          | (frame["label_exit_session"] > segments[1]["end"])).all()
                         else "NONFINITE_RAW_CLOSE_LABEL" if len(labels) < len(frame) else None,
                         "constant_scores": frame["prediction"].nunique() <= 1})
        summary = daily._summarize(days)
    scores_by_session = training.groupby("session")["prediction"].nunique()
    index = pd.MultiIndex.from_arrays([pd.to_datetime(fitting["session"]),
                                      fitting["instrument"]])
    return {"schema_version": "qtrade.alpha158-cszscore-diagnostics.v1",
            "recipe_id": RECIPE_ID, "parameter_selection": False,
            "unseen_test_claim": False, "test_used_for_selection": False,
            "training": {"fit_start": train["start"], "fit_end": train["end"],
                         "fit_index_sha256": _index_hash(index),
                         "raw_close_label": _distribution(fitting["label"]),
                         "learned_label": _distribution(fitting["learned_label"]),
                         "prediction": _distribution(training["prediction"]),
                         "constant_prediction": training["prediction"].nunique() <= 1,
                         "cross_sectionally_distinct_sessions": int((scores_by_session > 1).sum()),
                         "learn_transform": "NATIVE_CSZScoreNorm_LABEL_TRAIN_DATES_ONLY",
                         "label_endpoint_max": train["label_endpoint_max"]},
            "valid": {"prediction": _distribution(valid["prediction"]),
                      "quantiles": 5, "minimum_pairs": 5, "days": days, "summary": summary,
                      "cost_policy": daily._cost_policy(),
                      "range_role": "VALID_ONLY_PREDECLARED_RECIPE_REPORT"},
            "limitations": ["RAW_CLOSE_GROUP_LABELS_NOT_NEXT_OPEN_NET_RETURNS",
                            "CURRENT_POOL_RETROSPECTIVE_NON_PIT",
                            "CONSTANT_SCORE_GROUPS_USE_CODE_TIES_NOT_MODEL_SELECTION"]}


def fit_qlib_model(
    *, version_root: Path, data_database: Path, baseline_root: Path,
    budgets: dict[str, Any], output_root: Path,
    source_revision: str,
) -> dict[str, Any]:
    """Fit one bounded new native archive; never invoke the old baseline backtest."""
    daily._disabled()
    require(os.environ.get("PYTHONHASHSEED") == "0", "HASH_SEED_ZERO_REQUIRED")
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    baseline, baseline_manifest = load_baseline(baseline_root)
    instruments, segments = baseline["instruments"], baseline["segments"]
    checked = _budgets(budgets)
    require(type(instruments) is list and instruments == sorted(set(instruments))
            and 1 <= len(instruments) <= 100, "PILOT_UNIVERSE")
    binding = ready_dataset(version_root, data_database)
    require(set(instruments) <= set(supported_universe(version_root)), "READY_UNIVERSE")
    calendar = (version_root / "provider/calendars/day.txt").read_text().splitlines()
    days, train = _plan(segments, calendar)
    require(binding == baseline["data_binding"] and calendar == baseline["calendar"]
            and train == baseline["purged_train"], "EXACT_BASELINE_DATA_AND_PURGE")
    require(days[-1] <= binding["actual_end"], "OBSERVED_DATA_REQUIRED")
    require(len(days) * len(instruments) * 158 <= checked["feature_cells"], "FEATURE_CELL_BUDGET")
    runtime, sources = _runtime(), _sources()
    output = archive._isolated_output(output_root, (Path(__file__).resolve().parents[3],
                                                   version_root, data_database))
    started = monotonic()

    def guard() -> None:
        require(monotonic() - started <= checked["total_seconds"], "TIME_BUDGET")
        require(resources._peak_rss() <= checked["max_peak_rss_bytes"], "RSS_BUDGET")
        archive._check_resources(output, checked, started)

    try:
        import numpy as np

        qlib = import_module("qlib")
        Alpha158 = import_module("qlib.contrib.data.handler").Alpha158
        LGBModel = import_module("qlib.contrib.model.gbdt").LGBModel
        D = import_module("qlib.data").D
        DatasetH = import_module("qlib.data.dataset").DatasetH
        R = import_module("qlib.workflow").R

        intervals: dict[str, list[tuple[str, str]]] = {s: [] for s in instruments}
        universe_path = version_root / "provider/instruments/workflow_supported.txt"
        for line in universe_path.read_text().splitlines():
            symbol, start, end = line.split("\t")
            if symbol in intervals:
                intervals[symbol].append((start, end))
        require({code: [list(span) for span in spans] for code, spans in intervals.items()}
                == baseline["qualified_intervals"], "BASELINE_INTERVALS")
        tracking = output / "training-tracking"
        qlib.init(provider_uri=str(version_root / "provider"), region="cn", kernels=1,
                  expression_cache=None, dataset_cache=None,
                  exp_manager={"class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
                               "kwargs": {"uri": tracking.as_uri(), "default_exp_name": KIND}})
        guard()
        handler = Alpha158(
            instruments=intervals, start_time=days[0], end_time=days[-1], label=[LABEL],
            fit_start_time=train["start"], fit_end_time=train["end"],
            infer_processors=[{"class": "ProcessInf"},
                              {"class": "ZScoreNorm", "kwargs": {"fields_group": "feature"}},
                              {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
                              {"class": "Float64Features",
                               "module_path": "qtrade.research.qlib_processors"}],
            learn_processors=[{"class": "DropnaLabel"},
                              {"class": "TrainOnlyCSZScoreNorm",
                               "module_path": "qtrade.research.qlib_alpha158_label_processors",
                               "kwargs": {"train_start": train["start"],
                                          "train_end": train["end"]}}],
        )
        ranges = {row["name"]: (row["start"], row["end"]) for row in segments}
        data = DatasetH(handler=handler, segments=ranges)
        only_train = DatasetH(handler=handler, segments={"train": (train["start"], train["end"])})
        raw = data.prepare(slice(days[0], days[-1]), col_set="feature", data_key="raw")
        require(len(raw.columns) == 158 and raw.columns.is_unique and raw.index.is_unique
                and raw.index.is_monotonic_increasing, "ALPHA158_FEATURE_ORDER_OR_INDEX")
        require(raw.size <= checked["feature_cells"]
                and int(raw.memory_usage(index=True, deep=True).sum()) <= checked["feature_bytes"],
                "FEATURE_BYTE_BUDGET")
        feature_order = [str(column) for column in raw.columns]
        require(feature_order == baseline["feature_order"], "BASELINE_FEATURE_ORDER")
        processor = _processor_state(data, raw, train)
        fitted = only_train.prepare("train", col_set=["feature", "label"], data_key="learn")
        require(len(fitted) >= 2 and np.isfinite(fitted["label"].to_numpy()).all(), "TRAIN_LABELS")
        require(str(fitted.index.get_level_values("datetime").max().date()) <= train["end"],
                "TRAIN_ENDPOINT_LEAK")
        guard()
        native_model = LGBModel(**MODEL)
        experiment_id = "qlib-alpha158-cszscore-" + uuid4().hex
        with R.start(experiment_name=KIND, recorder_name=experiment_id):
            native_model.fit(only_train, **FIT)
        guard()
        counts, grids, prediction = {}, {}, []
        closes = D.features(intervals, ["$close"], start_time=days[0], end_time=days[-1])
        closes = closes.swaplevel().sort_index().iloc[:, 0]
        for row in segments:
            name = row["name"]
            score = native_model.predict(data, segment=name).rename("prediction")
            features = data.prepare(name, col_set="feature", data_key="raw")
            processed = data.prepare(name, col_set="feature", data_key="infer")
            labels = data.prepare(name, col_set="label", data_key="raw").iloc[:, 0]
            require(score.index.equals(features.index) and score.index.equals(processed.index)
                    and score.index.equals(labels.index)
                    and list(processed.columns) == list(raw.columns)
                    and np.isfinite(score.to_numpy()).all(), "PREDICTION_FEATURE_INDEX_MISMATCH")
            frame = features.copy()
            frame.columns = [f"feature_{i:03d}" for i in range(158)]
            endpoints = [calendar[calendar.index(str(day.date())) + 1]
                         if calendar.index(str(day.date())) + 1 < len(calendar) else None
                         for day in frame.index.get_level_values("datetime")]
            eligible = [endpoint is not None and endpoint <= row["end"] for endpoint in endpoints]
            frame["label"] = labels.where(eligible)
            learned = data.prepare(name, col_set="label", data_key="learn").iloc[:, 0]
            frame["learned_label"] = (learned.reindex(frame.index).where(eligible)
                                      if name == "train" else np.nan)
            frame["label_exit_session"] = endpoints
            frame["signal_close"] = closes.reindex(score.index)
            frame["signal_eligible"] = (np.isfinite(frame["signal_close"])
                                        & (frame["signal_close"] > 0))
            frame["prediction"] = score
            frame = frame.reset_index().rename(columns={"datetime": "session"})
            frame["session"] = frame["session"].dt.strftime("%Y-%m-%d")
            _write_frame(output / ("samples-" + name + ".parquet"), frame)
            counts[name], grids[name] = len(score), _index_hash(score.index)
            prediction.append(score)
        require(_processor_state(data, raw, train) == processor, "PROCESSOR_MUTATED_BY_PREDICTION")
        from scripts.qlib_restore_bundle import freeze

        require(counts == baseline["sample_counts"]
                and grids == baseline["sample_index_sha256"]
                and _index_hash(fitted.index) == baseline["train_fit_index_sha256"],
                "BASELINE_SAMPLE_AND_FIT_GRIDS")
        for position, name in ((1, "valid"), (2, "test")):
            freeze(output / ("fitted-state" if name == "test" else "fitted-state-valid"),
                   dataset=data, model=native_model, prediction=prediction[position],
                   reference_segment=name, provider=version_root / "provider",
                   data_sha256=binding["manifest_sha256"], source_revision=source_revision,
                   source_snapshot_sha256=binding["source_snapshot_sha256"])
        guard()
        environment = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "LC_ALL")
                       if key in os.environ}
        repo = Path(__file__).resolve().parents[3]
        environment.update(LIVE_TRADING_ENABLED="false", PYTHONNOUSERSITE="1",
                           PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
                           PYTHONPATH=str(repo / "src") + os.pathsep + str(repo),
                           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        for name in ("valid", "test"):
            suffix = "" if name == "test" else "-valid"
            remaining = max(1, int(checked["total_seconds"] - (monotonic() - started)))
            with (output / ("independent-restore" + suffix + ".log")).open("xb") as log:
                subprocess.run([sys.executable, "-B", "-m", "scripts.qlib_restore_bundle",
                                "--bundle", str(output / ("fitted-state" + suffix)),
                                "--provider", str(version_root / "provider"),
                                "--output", str(output / (
                                    "independent-restore" + suffix + ".json"))],
                               check=True, cwd=repo, env=environment, stdout=log,
                               stderr=subprocess.STDOUT, timeout=remaining)
            guard()
        diagnostics = build_diagnostics(output, segments, train)
        archive._write_json(output / "diagnostics.json", diagnostics)
        spec = {**AUTHORITY, "schema_version": SCHEMA, "kind": KIND,
                "experiment_id": experiment_id, "created_at": datetime.now(UTC).isoformat(),
                "source_revision": source_revision, "source_sha256": sources, "runtime": runtime,
                "recipe_id": RECIPE_ID, "predeclaration": PREDECLARATION,
                "baseline_ref": {"experiment_id": BASELINE_ID,
                                 "specification_sha256": BASELINE_SHA256,
                                 "manifest_sha256": file_hash(baseline_root / "manifest.json")},
                "prediction_semantics": "CSZSCORE_LABEL_RANKING_SCORE_NOT_RAW_RETURN",
                "official_recipe": OFFICIAL_RECIPE, "recipe_overrides": OVERRIDES,
                "model": MODEL, "fit": FIT, "label": LABEL, "label_horizon_sessions": 1,
                "data_binding": binding, "calendar_sha256": digest(calendar), "calendar": calendar,
                "instruments": instruments, "qualified_intervals": intervals,
                "segments": segments, "purged_train": train, "feature_order": feature_order,
                "sample_counts": counts, "sample_index_sha256": grids,
                "train_fit_index_sha256": _index_hash(fitted.index),
                "budgets": checked, "limitations": LIMITATIONS,
                "model_activation": False, "paper_admission": False,
                "portfolio_execution_performed": False}
        archive._write_json(output / "specification.json", spec)
        archive._write_json(output / "processor.json", processor)
        guard()
        require(load_baseline(baseline_root) == (baseline, baseline_manifest), "BASELINE_CHANGED")
        require(ready_dataset(version_root, data_database) == binding and _sources() == sources
                and _runtime() == runtime, "INPUT_OR_SOURCE_CHANGED")
        entries = [archive._file_entry(path, output) for path in sorted(output.rglob("*"))
                   if path.is_file()]
        manifest = {**AUTHORITY, "schema_version": SCHEMA, "kind": KIND,
                    "state": "FITTED_RESEARCH_ONLY", "experiment_id": experiment_id,
                    "specification_sha256": digest(spec), "prediction_rows": sum(counts.values()),
                    "files": entries, "model_activation": False, "paper_admission": False,
                    "portfolio_execution_performed": False}
        verify_model_archive(output, specification_sha256=digest(spec), manifest=manifest)
        guard()
        archive._write_json(output / "manifest.json", manifest)
        return manifest
    except Exception as exc:
        archive._write_json(output / "failure.json", {"schema_version": SCHEMA, "kind": KIND,
                            "state": "FAILED", "error_type": type(exc).__name__,
                            "error_code": (str(exc) if re.fullmatch(r"[A-Z_0-9]+", str(exc))
                                           else None),
                            "model_activation": False, "paper_admission": False})
        raise


def verify_model_archive(
    root: Path, *, specification_sha256: str, manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read-only physical and train-stat replay; never deserialize supplied pickle."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    value = manifest or archive._read_json(root / "manifest.json")
    spec = archive._read_json(root / "specification.json")
    require(value["schema_version"] == SCHEMA and value["kind"] == KIND
            and value["state"] == "FITTED_RESEARCH_ONLY"
            and value["specification_sha256"] == specification_sha256 == digest(spec),
            "SPEC_IDENTITY")
    require(all(type(spec.get(k)) is type(v) and spec.get(k) == v
                and type(value.get(k)) is type(v) and value.get(k) == v
                for k, v in AUTHORITY.items())
            and all(spec[k] is False and value[k] is False for k in
                    ("model_activation", "paper_admission", "portfolio_execution_performed")),
            "NO_EXECUTION_AUTHORITY")
    require(spec["official_recipe"] == OFFICIAL_RECIPE and spec["recipe_overrides"] == OVERRIDES
            and spec["label"] == LABEL and spec["model"] == MODEL and spec["fit"] == FIT,
            "RECIPE_CHANGED")
    require(spec["runtime"]["sources"]
            == {**legacy.NATIVE_SOURCES, "qlib.utils.data": ZSCORE_SOURCE_SHA256},
            "NATIVE_RECIPE_SOURCE_PINS")
    require(spec["recipe_id"] == RECIPE_ID and spec["predeclaration"] == PREDECLARATION
            and spec["baseline_ref"]["experiment_id"] == BASELINE_ID
            and spec["baseline_ref"]["specification_sha256"] == BASELINE_SHA256
            and spec["prediction_semantics"] == "CSZSCORE_LABEL_RANKING_SCORE_NOT_RAW_RETURN",
            "PREDECLARED_BASELINE_RECIPE")
    require(value["experiment_id"] == spec["experiment_id"]
            and digest({key: spec[key] for key in BASELINE_SCOPE_FIELDS}) == BASELINE_SCOPE_SHA256,
            "FIXED_BASELINE_SCOPE")
    expected = {entry["path"]: entry for entry in value["files"]}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
              and p != root / "manifest.json"}
    require(len(expected) == len(value["files"]) and actual == set(expected), "FILE_INVENTORY")
    require({"specification.json", "processor.json", "independent-restore.json",
             "samples-train.parquet", "samples-valid.parquet", "samples-test.parquet",
             "fitted-state/manifest.json", "fitted-state/params.pkl", "fitted-state/dataset",
             "fitted-state/reference-features.parquet", "fitted-state/reference-scores.parquet",
             "fitted-state-valid/manifest.json", "fitted-state-valid/params.pkl",
             "fitted-state-valid/dataset", "fitted-state-valid/reference-features.parquet",
             "fitted-state-valid/reference-scores.parquet", "independent-restore-valid.json",
             "diagnostics.json"}
            <= set(expected), "FITTED_ARTIFACTS_REQUIRED")
    for name, entry in expected.items():
        path = root / name
        require(path.resolve().is_relative_to(root.resolve())
                and not any(p.is_symlink() for p in (path, *path.parents))
                and path.stat().st_nlink == 1 and archive._file_entry(path, root) == entry,
                "FILE_CHANGED")
    feature_order = spec["feature_order"]
    require(len(feature_order) == len(set(feature_order)) == 158, "FEATURE_ORDER")
    _budgets(spec["budgets"])
    require(sum(entry["bytes"] for entry in expected.values()) <= spec["budgets"]["output_bytes"],
            "ARCHIVE_BYTE_BUDGET")
    from qtrade.research.qlib_publication import verify_signed

    bundle = archive._read_json(root / "fitted-state/manifest.json")
    proof = archive._read_json(root / "independent-restore.json")
    verify_signed(bundle)
    verify_signed(proof)
    processor = archive._read_json(root / "processor.json")
    require(bundle["processor_sha256"] == processor["processor_sha256"]
            and bundle["feature_order"] == feature_order
            and bundle["data_sha256"] == spec["data_binding"]["manifest_sha256"]
            and proof["bundle_sha256"] == bundle["evidence_sha256"]
            and proof["model_activated"] is False
            and proof["fitted_processors_unchanged"] is True
            and proof["fit_methods_forbidden"] is True, "RESTORE_PROOF_IDENTITY")
    valid_bundle = archive._read_json(root / "fitted-state-valid/manifest.json")
    valid_proof = archive._read_json(root / "independent-restore-valid.json")
    verify_signed(valid_bundle)
    verify_signed(valid_proof)
    require(valid_bundle["processor_sha256"] == bundle["processor_sha256"]
            and valid_bundle["files"]["params.pkl"] == bundle["files"]["params.pkl"]
            and valid_bundle["files"]["dataset"] == bundle["files"]["dataset"]
            and valid_proof["bundle_sha256"] == valid_bundle["evidence_sha256"]
            and valid_proof["model_activated"] is False
            and valid_proof["fitted_processors_unchanged"] is True
            and valid_proof["fit_methods_forbidden"] is True, "VALID_RESTORE_PROOF_IDENTITY")
    days, train = _plan(spec["segments"], spec["calendar"])
    require(train == spec["purged_train"] and digest(spec["calendar"]) == spec["calendar_sha256"],
            "TRAIN_PURGE_CHANGED")
    rows, total, decoded = [], 0, 0
    feature_columns = [f"feature_{i:03d}" for i in range(158)]
    for segment in spec["segments"]:
        name = segment["name"]
        path = root / ("samples-" + name + ".parquet")
        metadata = pq.ParquetFile(path).metadata
        decoded += sum(metadata.row_group(i).total_byte_size
                       for i in range(metadata.num_row_groups))
        require(metadata.num_rows <= 6400 and metadata.num_columns == 166
                and decoded <= spec["budgets"]["feature_bytes"], "PARQUET_DECODE_BUDGET")
        frame = pq.read_table(path).to_pandas()
        require(frame.columns.tolist() == ["session", "instrument", *feature_columns, "label",
                                           "learned_label", "label_exit_session", "signal_close",
                                           "signal_eligible", "prediction"],
                "FEATURE_COLUMN_ORDER_CHANGED")
        require(len(frame) == spec["sample_counts"][name] and not frame.empty
                and frame["session"].between(segment["start"], segment["end"]).all(),
                "SEGMENT_GRID")
        index = pd.MultiIndex.from_arrays([pd.to_datetime(frame["session"]), frame["instrument"]],
                                         names=["datetime", "instrument"])
        require(index.is_unique and index.is_monotonic_increasing
                and _index_hash(index) == spec["sample_index_sha256"][name]
                and np.isfinite(frame["prediction"].to_numpy()).all(), "PREDICTION_INDEX")
        if name in {"valid", "test"}:
            frozen, restored = ((valid_bundle, valid_proof) if name == "valid"
                                else (bundle, proof))
            suffix = "-valid" if name == "valid" else ""
            bundle_root = root / ("fitted-state" + suffix)
            from scripts.qlib_restore_bundle import BUNDLE_FILES, PACKAGES

            require(frozen["schema_version"] == "qtrade.qlib-restore-bundle.v1"
                    and frozen["state"] == "AWAITING_INDEPENDENT_RESTORE"
                    and frozen["model_activated"] is False
                    and frozen["historical_pit_certified"] is False
                    and set(frozen["files"]) == BUNDLE_FILES
                    and all(file_hash(bundle_root / entry) == checksum
                            for entry, checksum in frozen["files"].items())
                    and frozen["feature_order"] == feature_order
                    and frozen["data_sha256"] == spec["data_binding"]["manifest_sha256"]
                    and frozen["source_snapshot_sha256"]
                    == spec["data_binding"]["source_snapshot_sha256"]
                    and frozen["code_revision"] == spec["source_revision"]
                    and frozen["packages"]
                    == {key: spec["runtime"]["packages"][key] for key in PACKAGES}
                    and all(type(doc.get(key)) is type(expected_value)
                            and doc[key] == expected_value for doc in (frozen, restored)
                            for key, expected_value in AUTHORITY.items()),
                    "RESTORE_BUNDLE_PHYSICAL_BINDING")
            require(restored["schema_version"] == "qtrade.qlib-independent-restore.v1"
                    and restored["state"] == "PARITY_VERIFIED_NOT_ACTIVATED"
                    and restored["feature_count"] == 158
                    and restored["official_loader"] == "qlib.workflow.online.update.RMDLoader"
                    and restored["handler_init_type"] == "DataHandlerLP.IT_LS"
                    and all(frozen[key] == restored[key] == expected_value
                            for key, expected_value in (
                                ("reference_start", segment["start"]),
                                ("reference_end", segment["end"]),
                                ("handler_start", days[0]), ("reference_rows", len(frame))))
                    and type(restored["max_absolute_score_difference"]) in {int, float}
                    and math.isfinite(restored["max_absolute_score_difference"])
                    and restored["max_absolute_score_difference"] >= 0,
                    "RESTORE_PROOF_RANGE")
            score_path = bundle_root / "reference-scores.parquet"
            score_metadata = pq.ParquetFile(score_path).metadata
            decoded += sum(score_metadata.row_group(i).total_byte_size
                           for i in range(score_metadata.num_row_groups))
            require(score_metadata.num_rows == len(frame) and score_metadata.num_columns == 3
                    and decoded <= spec["budgets"]["feature_bytes"], "RESTORE_SCORE_BUDGET")
            frozen_scores = pq.read_table(score_path).to_pandas()
            require(list(frozen_scores) == ["score"] and frozen_scores.index.equals(index)
                    and np.array_equal(frozen_scores["score"].to_numpy(),
                                       frame["prediction"].to_numpy())
                    and restored["max_absolute_score_difference"]
                    <= 1e-10 * (1 + float(np.abs(frozen_scores["score"]).max())),
                    "RESTORED_SAMPLE_PREDICTION_MISMATCH")
        for row in frame[["session", "label_exit_session", "label"]].to_dict("records"):
            pos = spec["calendar"].index(row["session"]) + 1
            endpoint = spec["calendar"][pos] if pos < len(spec["calendar"]) else None
            require(row["label_exit_session"] == endpoint
                    and (endpoint is not None and endpoint <= segment["end"]
                         or pd.isna(row["label"])), "LABEL_ENDPOINT_PURGE")
        eligible = np.isfinite(frame["signal_close"]) & (frame["signal_close"] > 0)
        require(eligible.equals(frame["signal_eligible"]), "LABEL_FREE_SIGNAL_GRID")
        total += len(frame)
        rows.append(frame)
    require(total == value["prediction_rows"] and total * 158 <= spec["budgets"]["feature_cells"],
            "PREDICTION_ROWS")
    merged = pd.concat(rows, ignore_index=True)
    raw = merged[feature_columns].copy()
    # Independently reproduce ProcessInf's per-session feature replacements.
    for _, indexes in merged.groupby("session").groups.items():
        values = raw.loc[indexes].to_numpy(copy=True)
        for column in range(158):
            vector = values[:, column]
            vector[np.isinf(vector)] = np.nanmean(vector[~np.isinf(vector)])
        raw.loc[indexes] = values
    fit = raw.loc[merged["session"].between(train["start"], train["end"])]
    with np.errstate(invalid="ignore"):
        mean, scale = np.nanmean(fit.to_numpy(), axis=0), np.nanstd(fit.to_numpy(), axis=0)
    ignore = scale == 0
    mean[ignore], scale[ignore] = 0, 1
    require(_finite_values(mean) == processor["mean"]
            and _finite_values(scale) == processor["scale"]
            and ignore.tolist() == processor["ignore"], "PROCESSOR_TRAIN_REPLAY_MISMATCH")
    selected = merged[merged["session"].between(train["start"], train["end"])]
    index = pd.MultiIndex.from_arrays([pd.to_datetime(selected["session"]), selected["instrument"]])
    require(len(fit) == processor["fit_rows"]
            and _index_hash(index) == processor["fit_index_sha256"],
            "PROCESSOR_FIT_INDEX_CHANGED")
    learned = selected.loc[selected["label"].notna()]
    index = pd.MultiIndex.from_arrays([pd.to_datetime(learned["session"]), learned["instrument"]])
    require(_index_hash(index) == spec["train_fit_index_sha256"], "TRAIN_LABEL_FIT_INDEX_CHANGED")
    verify_learning_labels(merged, train)
    require(archive._read_json(root / "diagnostics.json")
            == build_diagnostics(root, spec["segments"], train), "DIAGNOSTICS_REPLAY")
    return value
