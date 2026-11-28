"""Bounded Alpha158/native LightGBM training archive, without portfolio authority.

Native Alpha158, DatasetH, learned ZScoreNorm and LGBModel are reused. The
existing fitted-state freeze/RMDLoader proof owns independent no-refit restore.
This recipe deliberately overrides the official label, processors, thread count,
seed and training rounds. It is not FACTOR_RIDGE or the official benchmark result.
"""

from __future__ import annotations

import inspect
import math
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_feature_model as resources
from qtrade.research import factor_long_evaluation as archive
from qtrade.research.data_versions import file_hash
from qtrade.research.strategy_contract import ready_dataset, supported_universe
from qtrade.research.workflow import digest

SCHEMA = "qtrade.qlib-feature-model.v1"
KIND = "QLIB_ALPHA158_LGBM"
LABEL = "Ref($close,-1)/$close-1"
OFFICIAL_RECIPE = {
    "url": "https://github.com/microsoft/qlib/blob/v0.9.7/examples/benchmarks/LightGBM/"
           "workflow_config_lightgbm_Alpha158.yaml",
    "sha256": "0cbe1f729f43a2b8cd735759e6244c2e9f8db967555bfe24a7143fce4605d680",
}
NATIVE_SOURCES = {
    "qlib.contrib.data.handler": "b621481c6009c39066c67c71390fd2bea635f56daf9f2c4e38817eff268e3232",
    "qlib.contrib.data.loader": "814b7f7ab3d418ae3c87ce352220080b239eba2670eac9e38376b794be4075cb",
    "qlib.contrib.model.gbdt": "9ed0f79dcf1af5b4f081b1b09676ed3b23b64d353afe1419ea4d708fac8dc4a4",
    "qlib.data.dataset.processor":
        "424af44e81c99467171c2d0b7978fb9f95d3b4c8b743a535ff4fe45d708cf517",
}
MODEL = {
    "loss": "mse", "colsample_bytree": 0.8879, "learning_rate": 0.2,
    "subsample": 0.8789, "lambda_l1": 205.6999, "lambda_l2": 580.9768,
    "max_depth": 8, "num_leaves": 210, "num_threads": 2,
    "seed": 20261029, "deterministic": True, "force_col_wise": True,
}
FIT = {"num_boost_round": 300, "early_stopping_rounds": 0, "verbose_eval": 0}
OVERRIDES = {
    "label": LABEL, "num_threads": 2, "seed": 20261029,
    "fit": FIT, "validation_in_fit": False,
    "infer_processors": ["ProcessInf", "ZScoreNorm(feature,train-only)",
                         "Fillna(feature,0)", "Float64Features"],
    "learn_processors": ["DropnaLabel"],
    "portfolio_execution": False,
}
BUDGET_FIELDS = {"feature_cells", "feature_bytes", "max_peak_rss_bytes", "total_seconds",
                 "output_bytes", "minimum_free_bytes"}
LIMITATIONS = [
    "OFFICIAL_ALPHA158_LGBM_COMPONENTS_WITH_EXPLICIT_RECIPE_OVERRIDES",
    "CURRENT_QUALIFIED_UNIVERSE_RETROSPECTIVE_NOT_CERTIFIED_HISTORICAL_PIT",
    "CLOSE_TO_NEXT_CLOSE_LABEL_IS_NOT_NEXT_OPEN_EXECUTABLE_RETURN",
    "FEATURE_ZERO_IMPUTATION_IS_NOT_A_PRICE_FILL_OR_EXECUTION_MARK",
    "TRAIN_ONLY_FIXED_300_ROUNDS_NO_VALIDATION_OR_TEST_TUNING",
    "MAXIMUM_64_SESSION_100_INSTRUMENT_PILOT_NOT_LONG_HISTORY_ACCEPTANCE",
    "STAGE_BOUNDARY_RESOURCE_CHECKS_REQUIRE_EXTERNAL_HARD_PROCESS_SUPERVISOR",
    "NO_ACTIVE_DISCOVERY_REGISTRY_ROLLING_FORWARD_PAPER_OR_LIVE_AUTHORITY",
]


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_FEATURE_MODEL_" + code)


def _budgets(value: dict[str, Any]) -> dict[str, int]:
    require(type(value) is dict and set(value) == BUDGET_FIELDS
            and all(type(v) is int and v > 0 for v in value.values()), "EXPLICIT_BUDGETS")
    require(value["feature_cells"] <= 64 * 100 * 158
            and value["feature_bytes"] <= 64 * 1024**2
            and value["output_bytes"] <= 512 * 1024**2, "PILOT_BUDGET_CAP")
    return dict(value)


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    names = {
        *("src/qtrade/" + name for name in daily._source_snapshot()),
        *resources._source_snapshot(),
        "src/qtrade/research/qlib_feature_model.py", "scripts/run_qlib_feature_model.py",
        "src/qtrade/research/qlib_processors.py", "src/qtrade/research/feature_precision.py",
        "src/qtrade/research/strategy_contract.py", "src/qtrade/research/data_versions.py",
        "scripts/qlib_restore_bundle.py",
    }
    return {name: file_hash(root / name) for name in sorted(names)}


def _runtime() -> dict[str, Any]:
    require(version("pyqlib") == "0.9.7", "AUDITED_QLIB_REQUIRED")
    hashes = {name: file_hash(Path(inspect.getfile(import_module(name))))
              for name in NATIVE_SOURCES}
    require(hashes == NATIVE_SOURCES, "OFFICIAL_NATIVE_SOURCE_CHANGED")
    return {"sources": hashes, "packages": {name: version(name) for name in
            ("pyqlib", "lightgbm", "numpy", "pandas", "pyarrow", "mlflow")}}


def _plan(segments: list[dict[str, str]], calendar: list[str]) -> tuple[list[str], dict[str, str]]:
    require(type(segments) is list and len(segments) == 3
            and [row.get("name") for row in segments] == ["train", "valid", "test"], "SEGMENTS")
    for row in segments:
        require(set(row) == {"name", "start", "end"} and row["start"] in calendar
                and row["end"] in calendar and row["start"] <= row["end"], "SEGMENT_DATES")
        require(calendar.index(row["end"]) > calendar.index(row["start"]),
                "EACH_SEGMENT_REQUIRES_TWO_SESSIONS")
    days = calendar[calendar.index(segments[0]["start"]):calendar.index(segments[-1]["end"]) + 1]
    require(3 <= len(days) <= 64, "PILOT_SESSION_CAP")
    archive._segments(segments, days)
    train = segments[0]
    end = calendar.index(train["end"]) - 1
    require(calendar.index(train["start"]) < end, "PURGED_TRAIN_REQUIRES_TWO_SESSIONS")
    return days, {"start": train["start"], "end": calendar[end],
                  "label_endpoint_max": train["end"]}


def _index_hash(index: Any) -> str:
    return digest([[str(day.date()), str(code)] for day, code in index])


def _finite_values(values: Any) -> list[float | None]:
    return [float(v) if math.isfinite(float(v)) else None for v in values]


def _processor_state(dataset: Any, features: Any, train: dict[str, str]) -> dict[str, Any]:
    from scripts.qlib_restore_bundle import processor_hash

    norm = next(p for p in dataset.handler.infer_processors if type(p).__name__ == "ZScoreNorm")
    fit = features.loc[slice(train["start"], train["end"])]
    return {"kind": "QLIB_ZSCORE_TRAIN_ONLY", "fit_start": train["start"],
            "fit_end": train["end"], "fit_index_sha256": _index_hash(fit.index),
            "fit_rows": len(fit), "mean": _finite_values(norm.mean_train),
            "scale": _finite_values(norm.std_train), "ignore": norm.ignore.tolist(),
            "processor_sha256": processor_hash(dataset),
            "all_missing_columns": [int(i) for i, value in enumerate(norm.mean_train)
                                    if not math.isfinite(float(value))]}


def _write_frame(path: Path, frame: Any) -> None:
    import pyarrow as pa  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    require(not path.exists(), "CREATE_ONLY_FRAME")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    with path.open("xb") as handle:
        pq.write_table(table, handle, compression="zstd", row_group_size=1024)
        handle.flush()
        os.fsync(handle.fileno())


def fit_qlib_model(
    *, version_root: Path, data_database: Path, instruments: list[str],
    segments: list[dict[str, str]], budgets: dict[str, Any], output_root: Path,
    source_revision: str,
) -> dict[str, Any]:
    """Fit one bounded new native archive; never invoke the old baseline backtest."""
    daily._disabled()
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    checked = _budgets(budgets)
    require(type(instruments) is list and instruments == sorted(set(instruments))
            and 1 <= len(instruments) <= 100, "PILOT_UNIVERSE")
    binding = ready_dataset(version_root, data_database)
    require(set(instruments) <= set(supported_universe(version_root)), "READY_UNIVERSE")
    calendar = (version_root / "provider/calendars/day.txt").read_text().splitlines()
    days, train = _plan(segments, calendar)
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
            learn_processors=[{"class": "DropnaLabel"}],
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
        processor = _processor_state(data, raw, train)
        fitted = only_train.prepare("train", col_set=["feature", "label"], data_key="learn")
        require(len(fitted) >= 2 and np.isfinite(fitted["label"].to_numpy()).all(), "TRAIN_LABELS")
        require(str(fitted.index.get_level_values("datetime").max().date()) <= train["end"],
                "TRAIN_ENDPOINT_LEAK")
        guard()
        native_model = LGBModel(**MODEL)
        experiment_id = "qlib-feature-model-" + uuid4().hex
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

        freeze(output / "fitted-state", dataset=data, model=native_model, prediction=prediction[-1],
               reference_segment="test", provider=version_root / "provider",
               data_sha256=binding["manifest_sha256"], source_revision=source_revision,
               source_snapshot_sha256=binding["source_snapshot_sha256"])
        guard()
        remaining = max(1, int(checked["total_seconds"] - (monotonic() - started)))
        environment = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "LC_ALL")
                       if key in os.environ}
        repo = Path(__file__).resolve().parents[3]
        environment.update(LIVE_TRADING_ENABLED="false", PYTHONNOUSERSITE="1",
                           PYTHONDONTWRITEBYTECODE="1",
                           PYTHONPATH=str(repo / "src") + os.pathsep + str(repo),
                           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        with (output / "independent-restore.log").open("xb") as log:
            subprocess.run([sys.executable, "-B", "-m", "scripts.qlib_restore_bundle", "--bundle",
                            str(output / "fitted-state"), "--provider",
                            str(version_root / "provider"),
                            "--output", str(output / "independent-restore.json")], check=True,
                           cwd=repo, env=environment, stdout=log, stderr=subprocess.STDOUT,
                           timeout=remaining)
        proof = archive._read_json(output / "independent-restore.json")
        require(proof["fitted_processors_unchanged"] is True
                and proof["fit_methods_forbidden"] is True, "INDEPENDENT_RESTORE_REQUIRED")
        spec = {**AUTHORITY, "schema_version": SCHEMA, "kind": KIND,
                "experiment_id": experiment_id, "created_at": datetime.now(UTC).isoformat(),
                "source_revision": source_revision, "source_sha256": sources, "runtime": runtime,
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
    import pandas as pd  # type: ignore[import-untyped]
    import pyarrow.parquet as pq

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
    expected = {entry["path"]: entry for entry in value["files"]}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
              and p != root / "manifest.json"}
    require(len(expected) == len(value["files"]) and actual == set(expected), "FILE_INVENTORY")
    require({"specification.json", "processor.json", "independent-restore.json",
             "samples-train.parquet", "samples-valid.parquet", "samples-test.parquet",
             "fitted-state/manifest.json", "fitted-state/params.pkl", "fitted-state/dataset",
             "fitted-state/reference-features.parquet", "fitted-state/reference-scores.parquet"}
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
        require(metadata.num_rows <= 6400 and metadata.num_columns == 165
                and decoded <= spec["budgets"]["feature_bytes"], "PARQUET_DECODE_BUDGET")
        frame = pq.read_table(path).to_pandas()
        require(frame.columns.tolist() == ["session", "instrument", *feature_columns, "label",
                                           "label_exit_session", "signal_close", "signal_eligible",
                                           "prediction"], "FEATURE_COLUMN_ORDER_CHANGED")
        require(len(frame) == spec["sample_counts"][name] and not frame.empty
                and frame["session"].between(segment["start"], segment["end"]).all(),
                "SEGMENT_GRID")
        index = pd.MultiIndex.from_arrays([pd.to_datetime(frame["session"]), frame["instrument"]],
                                         names=["datetime", "instrument"])
        require(index.is_unique and index.is_monotonic_increasing
                and _index_hash(index) == spec["sample_index_sha256"][name]
                and np.isfinite(frame["prediction"].to_numpy()).all(), "PREDICTION_INDEX")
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
    return value
