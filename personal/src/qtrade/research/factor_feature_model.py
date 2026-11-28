"""Fixed native Qlib Ridge over exact registered-factor archive values.

Reuse audit: factor_long_evaluation verifies the immutable source scores/labels;
FactorRegistry and READY verify their existing identities. Qlib 0.9.7 LinearModel
owns fitting/prediction through its actual DatasetH.prepare protocol. This small
adapter adds train-only scaling, endpoint purge and a separate research artifact.
It neither extends the Alpha158 model registry nor grants execution authority.
Budgets are checked at stage boundaries; hard limits need a process supervisor.
"""

from __future__ import annotations

import ctypes
import gzip
import importlib.metadata
import inspect
import json
import math
import pickle
import re
import shutil
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_long_evaluation as parent
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import FactorRegistry, factor_ref
from qtrade.research.strategy_contract import ready_dataset
from qtrade.research.workflow import digest

SCHEMA = "qtrade.factor-feature-model.v1"
MODEL: dict[str, Any] = {
    "class": "LinearModel",
    "module_path": "qlib.contrib.model.linear",
    "kwargs": {"estimator": "ridge", "alpha": 1.0, "fit_intercept": False, "include_valid": False},
}
BUDGET_FIELDS = {
    "feature_rows",
    "score_rows",
    "input_bytes",
    "max_peak_rss_bytes",
    "total_seconds",
    "output_bytes",
    "minimum_free_bytes",
}
POLICIES = {
    "feature_policy": "ORDERED_EXACT_FACTOR_REFS_COMPLETE_FINITE_FEATURE_ROWS_NO_IMPUTATION",
    "processor_policy": "FLOAT64_POPULATION_ZSCORE_FIT_ONLY_PURGED_LABEL_VALID_TRAIN_ROWS",
    "label_policy": "RAW_CLOSE_RETURN_TRAIN_FIT_VALID_TEST_DIAGNOSTICS_ONLY",
    "purge_policy": "LABEL_ENDPOINT_MUST_BE_WITHIN_ITS_DECLARED_SEGMENT",
    "prediction_policy": "ALL_COMPLETE_FEATURE_ROWS_INCLUDING_MISSING_OR_PURGED_LABELS",
    "hyperparameter_policy": "FIXED_ALPHA_1_NO_VALIDATION_SELECTION_INCLUDE_VALID_FALSE",
    "resource_policy": "STAGE_BOUNDARY_CHECKS_EXTERNAL_SUPERVISOR_FOR_HARD_LIMITS",
    "failure_policy": "RETAIN_FAILED_DIRECTORY_NEW_OUTPUT_REQUIRED_NO_AUTOMATIC_RETRY",
    "unseen_test_claim": False,
    "model_activation": False,
    "paper_admission": False,
    "portfolio_execution_performed": False,
}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("FACTOR_FEATURE_MODEL_" + code)


def _budgets(value: dict[str, Any]) -> dict[str, int]:
    require(
        set(value) == BUDGET_FIELDS
        and all(type(item) is int and item > 0 for item in value.values()),
        "POSITIVE_EXPLICIT_BUDGETS_REQUIRED",
    )
    return dict(value)


def _peak_rss() -> int:
    if sys.platform != "win32":
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)

    class Memory(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t)
            for name in (
                "peak_working_set",
                "working_set",
                "peak_paged",
                "paged",
                "peak_nonpaged",
                "nonpaged",
                "pagefile",
                "peak_pagefile",
            )
        ]

    memory = Memory()
    memory.cb = ctypes.sizeof(memory)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    require(
        bool(query(kernel.GetCurrentProcess(), ctypes.byref(memory), memory.cb)),
        "RSS_MEASUREMENT_UNAVAILABLE",
    )
    return int(memory.peak_working_set)


def _resources(output: Path, budgets: dict[str, int], started: float) -> None:
    require(monotonic() - started <= budgets["total_seconds"], "WALL_TIME_BUDGET_EXCEEDED")
    require(_peak_rss() <= budgets["max_peak_rss_bytes"], "PEAK_RSS_BUDGET_EXCEEDED")
    require(
        parent._physical_usage(output) <= budgets["output_bytes"], "OUTPUT_BYTE_BUDGET_EXCEEDED"
    )
    require(
        shutil.disk_usage(output).free >= budgets["minimum_free_bytes"],
        "FREE_SPACE_RESERVE_EXCEEDED",
    )


def _segments(value: list[dict[str, str]], specification: dict[str, Any]) -> list[dict[str, str]]:
    require(
        isinstance(value, list)
        and [item.get("name") for item in value] == ["train", "valid", "test"],
        "CHRONOLOGICAL_TRAIN_VALID_TEST_REQUIRED",
    )
    return parent._segments(
        value, [item["session"] for item in specification["request"]["decisions"]]
    )


def _native_model() -> tuple[Any, dict[str, Any]]:
    require(sys.platform.startswith("linux"), "NATIVE_LINUX_RUNTIME_REQUIRED")
    import qlib  # type: ignore[import-not-found]
    from qlib.contrib.model.linear import LinearModel  # type: ignore[import-not-found]
    from sklearn.linear_model import Ridge  # type: ignore[import-not-found]

    require(qlib.__version__ == "0.9.7", "QLIB_0_9_7_REQUIRED")
    sources = {}
    for name, target in (
        ("qlib.contrib.model.linear", LinearModel),
        ("sklearn.linear_model.Ridge", Ridge),
    ):
        path = inspect.getsourcefile(target)
        require(path is not None, "MODEL_SOURCE_UNAVAILABLE")
        sources[name] = {"path": path, "sha256": file_hash(Path(str(path)))}
    versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "pandas", "scikit-learn", "pyarrow")
    }
    return LinearModel(**MODEL["kwargs"]), {
        "qlib": qlib.__version__,
        "packages": versions,
        "model_sources": sources,
        "python": sys.version,
        "platform": sys.platform,
    }


def _source_snapshot() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {
        name: file_hash(root / name)
        for name in (
            "src/qtrade/research/factor_feature_model.py",
            "scripts/run_factor_feature_model.py",
            "src/qtrade/research/factor_long_evaluation.py",
            "scripts/run_factor_long_evaluation.py",
        )
    }


def _preflight(root: Path, expected: str, budgets: dict[str, int]) -> dict[str, Any]:
    require(re.fullmatch(r"[a-f0-9]{64}", expected) is not None, "PARENT_HASH_REQUIRED")
    manifest = parent._read_json(root / "manifest.json")
    require(manifest["specification_sha256"] == expected, "PARENT_SPECIFICATION_MISMATCH")
    specification = parent._read_json(root / "specification.json")
    request = specification["request"]
    require(
        len(request["decisions"]) * len(request["instruments"]) <= budgets["feature_rows"],
        "FEATURE_ROW_BUDGET_EXCEEDED",
    )
    require(
        sum(chunk["score_rows"] for chunk in manifest["chunks"]) <= budgets["score_rows"],
        "SCORE_ROW_BUDGET_EXCEEDED",
    )
    require(
        sum(
            chunk["expanded_report_bytes"] + chunk["scores"]["bytes"]
            for chunk in manifest["chunks"]
        )
        <= budgets["input_bytes"],
        "INPUT_BYTE_BUDGET_EXCEEDED",
    )
    return dict(manifest)


def _unchanged_parent(root: Path, manifest: dict[str, Any]) -> None:
    require(
        parent._read_json(root / "manifest.json") == manifest
        and not (root / "failure.json").exists(),
        "PARENT_CHANGED_DURING_RUN",
    )
    entries = [manifest["specification"], manifest["aggregate"]]
    for chunk in manifest["chunks"]:
        entries.extend([chunk["report"], chunk["scores"]])
        require(
            parent._read_json(root / "chunks" / f"{chunk['ordinal']:04d}" / "chunk.json") == chunk,
            "PARENT_CHANGED_DURING_RUN",
        )
    for entry in entries:
        path = root / entry["path"]
        require(
            not any(p.is_symlink() for p in (path, *path.parents))
            and path.stat().st_size == entry["bytes"]
            and file_hash(path) == entry["sha256"],
            "PARENT_PHYSICAL_INPUT_CHANGED",
        )


def load_features(
    *,
    root: Path,
    manifest: dict[str, Any],
    specification: dict[str, Any],
    ordered_factor_refs: list[dict[str, str]],
    segments: list[dict[str, str]],
    guard: Callable[[], None],
) -> tuple[Any, Any, dict[str, Any]]:
    """Read verified decimal scores; labels never participate in feature admission."""
    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    refs = specification["request"]["ordered_factor_refs"]
    require(
        isinstance(ordered_factor_refs, list)
        and 1 <= len(ordered_factor_refs) <= 4
        and len({digest(ref) for ref in ordered_factor_refs}) == len(ordered_factor_refs)
        and all(ref in refs for ref in ordered_factor_refs),
        "EXACT_UNIQUE_FACTOR_REFS_REQUIRED",
    )
    selected = {refs.index(ref): index for index, ref in enumerate(ordered_factor_refs)}
    values: dict[tuple[str, str], list[float | None]] = {}
    raw_labels: dict[tuple[str, str], float | None] = {}
    for chunk in manifest["chunks"]:
        guard()
        parquet = pq.ParquetFile(root / chunk["scores"]["path"])
        for batch in parquet.iter_batches(batch_size=8192):
            for row in batch.to_pylist():
                if row["factor_index"] not in selected:
                    continue
                key = row["session"], row["instrument"]
                slot = selected[row["factor_index"]]
                vector = values.setdefault(key, [None] * len(selected))
                require(vector[slot] is None, "DUPLICATE_FACTOR_SAMPLE")
                value = float(row["factor_value"])
                require(math.isfinite(value), "NONFINITE_FLOAT64_FACTOR")
                vector[slot] = value
            guard()
        # Parent already validated the report and exact parquet replay. Keep one
        # original factor's raw labels, even when that factor has no feature.
        with gzip.open(root / chunk["report"]["path"], "rb") as handle:
            raw = handle.read(parent.MAX_REPORT_BYTES + 1)
        require(
            len(raw) == chunk["expanded_report_bytes"] <= parent.MAX_REPORT_BYTES,
            "REPORT_EXPANSION_BOUND",
        )
        report = json.loads(raw)
        del raw
        for row in report["documents"]["samples"]:
            if row["factor_index"] == refs.index(ordered_factor_refs[0]):
                key = row["session"], row["instrument"]
                require(key not in raw_labels, "DUPLICATE_LABEL_SAMPLE")
                label = None if row["raw_label"] is None else float(row["raw_label"])
                require(label is None or math.isfinite(label), "NONFINITE_FLOAT64_LABEL")
                raw_labels[key] = label
        del report
        guard()
    complete = sorted(key for key, vector in values.items() if None not in vector)
    require(bool(complete), "NO_COMPLETE_FEATURE_ROWS")
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(day), instrument) for day, instrument in complete],
        names=["datetime", "instrument"],
    )
    features = pd.DataFrame(
        [values[key] for key in complete],
        index=index,
        columns=[f"F{i:03d}" for i in range(len(selected))],
        dtype="float64",
    )
    del values
    calendar = specification["calendar"]
    offsets = {day: position for position, day in enumerate(calendar)}
    horizon = specification["request"]["label_horizon_sessions"]
    rows = []
    for day, instrument in complete:
        segment = next(item for item in segments if item["start"] <= day <= item["end"])
        offset = offsets[day] + horizon
        endpoint = calendar[offset] if offset < len(calendar) else None
        raw_label = raw_labels.get((day, instrument))
        purged = endpoint is None or endpoint > segment["end"]
        rows.append(
            {
                "segment": segment["name"],
                "raw_label": raw_label,
                "label_exit_session": endpoint,
                "diagnostic_eligible": not purged and raw_label is not None,
                "purge_reason": "LABEL_ENDPOINT_OUTSIDE_DECLARED_SEGMENT"
                if purged
                else "RAW_LABEL_MISSING"
                if raw_label is None
                else None,
            }
        )
    labels = pd.DataFrame(rows, index=index)
    labels["raw_label"] = labels["raw_label"].astype("float64")
    require(np.isfinite(features.to_numpy()).all(), "NONFINITE_FEATURE_MATRIX")
    counts = {
        name: {
            "prediction_rows": int((labels["segment"] == name).sum()),
            "label_admitted_rows": int(
                ((labels["segment"] == name) & labels["diagnostic_eligible"]).sum()
            ),
            "endpoint_purged_rows": int(
                (
                    (labels["segment"] == name)
                    & (labels["purge_reason"] == "LABEL_ENDPOINT_OUTSIDE_DECLARED_SEGMENT")
                ).sum()
            ),
            "missing_label_rows": int(
                ((labels["segment"] == name) & labels["raw_label"].isna()).sum()
            ),
        }
        for name in ("train", "valid", "test")
    }
    require(
        all(counts[name]["prediction_rows"] > 0 for name in counts),
        "EVERY_SEGMENT_NEEDS_COMPLETE_FEATURE_ROWS",
    )
    return features, labels, counts


class FeatureDataset:
    """The precise prepare protocol used by Qlib 0.9.7 LinearModel, with copies."""

    def __init__(self, features: Any, labels: Any):
        self.features, self.labels = features, labels

    def prepare(self, segment: str, col_set: Any = "feature", data_key: str = "infer") -> Any:
        import pandas as pd

        require(segment in {"train", "valid", "test"}, "DATASET_SEGMENT_INVALID")
        require(data_key in {"learn", "infer"}, "DATASET_DATA_KEY_INVALID")
        mask = self.labels["segment"] == segment
        if data_key == "learn":
            mask &= self.labels["diagnostic_eligible"]
        features = self.features.loc[mask].copy(deep=True)
        if col_set == "feature":
            return features
        require(col_set == ["feature", "label"], "DATASET_COLUMN_SET_INVALID")
        return pd.concat(
            {"feature": features, "label": self.labels.loc[mask, ["raw_label"]].copy()}, axis=1
        )


def fit_processor(features: Any, labels: Any) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    mask = (labels["segment"] == "train") & labels["diagnostic_eligible"]
    training = features.loc[mask]
    require(len(training) >= 2, "AT_LEAST_TWO_PURGED_LABEL_VALID_TRAIN_ROWS_REQUIRED")
    mean = training.mean(axis=0)
    deviation = training.std(axis=0, ddof=0)
    scale = deviation.where(deviation != 0, 1.0)
    transformed = (features - mean) / scale
    require(np.isfinite(transformed.to_numpy()).all(), "NONFINITE_SCALED_FEATURES")
    processor = {
        "class": "TrainOnlyPopulationZScore",
        "dtype": "float64",
        "ddof": 0,
        "missing_policy": "NO_IMPUTATION",
        "zero_variance_scale": 1.0,
        "columns": list(features.columns),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "fit_rows": len(training),
        "fit_start": training.index[0][0].date().isoformat(),
        "fit_end": training.index[-1][0].date().isoformat(),
    }
    return transformed, processor


def _write_frame(path: Path, frame: Any) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    flat = frame.reset_index().rename(columns={"datetime": "session"})
    flat["session"] = flat["session"].dt.strftime("%Y-%m-%d")
    with path.open("xb") as handle:
        pq.write_table(pa.Table.from_pandas(flat, preserve_index=False), handle, compression="zstd")


def _diagnostics(predictions: Any, labels: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("train", "valid", "test"):
        subset = labels.loc[(labels["segment"] == name) & labels["diagnostic_eligible"]]
        values = []
        for day, group in subset.groupby(level="datetime"):
            predicted = predictions.loc[group.index, "prediction"]
            observed = group["raw_label"]
            value = predicted.corr(observed) if len(group) >= 3 else float("nan")
            values.append(
                {
                    "session": day.date().isoformat(),
                    "pairs": len(group),
                    "ic": float(value) if math.isfinite(value) else None,
                }
            )
        valid = [row["ic"] for row in values if row["ic"] is not None]
        result[name] = {
            "raw_close_label_daily_ic": values,
            "valid_days": len(valid),
            "mean_ic": sum(valid) / len(valid) if valid else None,
        }
    return result


def fit_factor_model(
    *,
    parent_root: Path,
    parent_specification_sha256: str,
    version_root: Path,
    data_database: Path,
    registry: FactorRegistry,
    ordered_factor_refs: list[dict[str, str]],
    segments: list[dict[str, str]],
    budgets: dict[str, Any],
    output_root: Path,
    source_revision: str,
) -> dict[str, Any]:
    """Fit one fixed Ridge in a new directory; source databases remain read-only."""
    daily._disabled()
    require(registry.read_only, "READ_ONLY_FACTOR_REGISTRY_REQUIRED")
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION_REQUIRED")
    checked = _budgets(budgets)
    output = parent._isolated_output(
        output_root,
        (
            Path(__file__).resolve().parents[3],
            parent_root,
            version_root,
            data_database,
            registry.database,
        ),
    )
    started = monotonic()

    def guard() -> None:
        _resources(output, checked, started)

    try:
        guard()
        preliminary = _preflight(parent_root, parent_specification_sha256, checked)
        parent_manifest = parent.verify_long_archive(
            parent_root, specification_sha256=parent_specification_sha256
        )
        require(parent_manifest == preliminary, "PARENT_CHANGED_DURING_ADMISSION")
        guard()
        original = parent._read_json(parent_root / "specification.json")
        selected_segments = _segments(segments, original)
        require(
            ready_dataset(version_root, data_database) == original["data_binding"],
            "READY_DATA_BINDING_MISMATCH",
        )
        definitions = [registry.get(ref) for ref in ordered_factor_refs]
        require(
            all(
                definition in original["factor_definitions"] and factor_ref(definition) == ref
                for definition, ref in zip(definitions, ordered_factor_refs, strict=True)
            ),
            "REGISTERED_FACTOR_PARENT_DEFINITION_MISMATCH",
        )
        features, labels, counts = load_features(
            root=parent_root,
            manifest=parent_manifest,
            specification=original,
            ordered_factor_refs=ordered_factor_refs,
            segments=selected_segments,
            guard=guard,
        )
        guard()
        transformed, processor = fit_processor(features, labels)
        dataset = FeatureDataset(transformed, labels)
        model, runtime = _native_model()
        model.fit(dataset)
        guard()
        import numpy as np
        import pandas as pd

        predicted = pd.concat(
            [model.predict(dataset, segment=name) for name in ("train", "valid", "test")]
        ).sort_index()
        require(
            predicted.index.equals(features.index) and np.isfinite(predicted.to_numpy()).all(),
            "PREDICTION_SCOPE_OR_FINITE_MISMATCH",
        )
        # Only unpickle bytes created by this process. Read-only archive verify
        # never executes a supplied pickle; hashes are identities, not trust.
        binary = pickle.dumps(model, protocol=5)
        require(len(binary) <= checked["output_bytes"], "MODEL_BINARY_BYTE_BUDGET_EXCEEDED")
        restored = pickle.loads(binary)
        restored_processor = json.loads(json.dumps(processor, allow_nan=False))
        restored_features = (
            features - pd.Series(restored_processor["mean"], index=features.columns)
        ) / pd.Series(restored_processor["scale"], index=features.columns)
        restored_dataset = FeatureDataset(restored_features, labels)
        restored_predictions = pd.concat(
            [
                restored.predict(restored_dataset, segment=name)
                for name in ("train", "valid", "test")
            ]
        ).sort_index()
        require(
            restored_predictions.index.equals(predicted.index)
            and np.array_equal(restored_predictions.to_numpy(), predicted.to_numpy()),
            "SAME_PROCESS_RESTORE_PREDICTION_MISMATCH",
        )
        predictions = predicted.to_frame("prediction").assign(segment=labels["segment"])
        spec = {
            **AUTHORITY,
            **POLICIES,
            "schema_version": SCHEMA,
            "experiment_id": "factor-model-" + uuid4().hex,
            "created_at": datetime.now(UTC).isoformat(),
            "source_revision": source_revision,
            "source_sha256": _source_snapshot(),
            "runtime": runtime,
            "model": MODEL,
            "parent": {
                "root": str(parent_root.resolve()),
                "experiment_id": parent_manifest["experiment_id"],
                "specification_sha256": parent_specification_sha256,
                "manifest_sha256": file_hash(parent_root / "manifest.json"),
            },
            "data_binding": original["data_binding"],
            "ordered_factor_refs": ordered_factor_refs,
            "factor_definitions": definitions,
            "segments": selected_segments,
            "calendar_sha256": original["calendar_sha256"],
            "label_horizon_sessions": original["request"]["label_horizon_sessions"],
            "budgets": checked,
            "sample_counts": counts,
            "limitations": [
                "RETROSPECTIVE_RECONSTRUCTION_NOT_UNSEEN",
                "RAW_CLOSE_LABEL_NOT_EXECUTABLE_RETURN",
                "FEATURE_ARCHIVE_TRUTH_INHERITED_FROM_PARENT",
                "NO_VALIDATION_TUNING_NO_PORTFOLIO_OR_PAPER_EXECUTION",
                "STAGE_BOUNDARY_BUDGETS_ARE_NOT_HARD_PROCESS_LIMITS",
            ],
        }
        parent._write_json(output / "specification.json", spec)
        parent._write_json(output / "processor.json", processor)
        parent._write_json(
            output / "model.json",
            {
                "coefficient": np.asarray(model.coef_, dtype="float64").tolist(),
                "intercept": float(model.intercept_),
                "restore_same_process_exact": True,
                "restore_rows": len(predicted),
                "restore_max_abs_error": 0.0,
            },
        )
        with (output / "model.pkl").open("xb") as handle:
            handle.write(binary)
        _write_frame(output / "features.parquet", features)
        _write_frame(output / "labels.parquet", labels)
        _write_frame(output / "predictions.parquet", predictions)
        parent._write_json(output / "diagnostics.json", _diagnostics(predictions, labels))
        guard()
        _unchanged_parent(parent_root, parent_manifest)
        files = [parent._file_entry(path, output) for path in sorted(output.iterdir())]
        manifest = {
            **AUTHORITY,
            "schema_version": SCHEMA,
            "state": "FITTED_RESEARCH_ONLY",
            "experiment_id": spec["experiment_id"],
            "specification_sha256": digest(spec),
            "prediction_rows": len(predicted),
            "files": files,
            "elapsed_seconds": monotonic() - started,
            "peak_rss_bytes": _peak_rss(),
            "model_activation": False,
            "paper_admission": False,
            "portfolio_execution_performed": False,
        }
        parent._write_json(output / "manifest.json", manifest)
        guard()
        verify_model_archive(output, specification_sha256=manifest["specification_sha256"])
        guard()
        return manifest
    except Exception as exc:
        if (output / "manifest.json").exists():
            (output / "manifest.json").unlink()
        parent._write_json(
            output / "failure.json",
            {
                "schema_version": SCHEMA,
                "state": "FAILED",
                "error_type": type(exc).__name__,
                "error": str(exc)[:1000],
                "model_activation": False,
                "paper_admission": False,
            },
        )
        raise


def verify_model_archive(root: Path, *, specification_sha256: str) -> dict[str, Any]:
    """Verify physical/linear replay without unpickling untrusted archive content."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    require(not (root / "failure.json").exists(), "FAILED_ARCHIVE_NOT_ACCEPTABLE")
    manifest = parent._read_json(root / "manifest.json")
    spec = parent._read_json(root / "specification.json")
    require(
        manifest["schema_version"] == spec["schema_version"] == SCHEMA
        and manifest["state"] == "FITTED_RESEARCH_ONLY"
        and manifest["experiment_id"] == spec["experiment_id"]
        and manifest["specification_sha256"] == digest(spec) == specification_sha256
        and all(
            type(document.get(key)) is type(value) and document.get(key) == value
            for document in (spec, manifest)
            for key, value in AUTHORITY.items()
        )
        and spec["model"] == MODEL
        and all(
            type(spec.get(key)) is type(value) and spec.get(key) == value
            for key, value in POLICIES.items()
        )
        and all(
            manifest.get(key) is False
            for key in ("model_activation", "paper_admission", "portfolio_execution_performed")
        ),
        "ARCHIVE_IDENTITY_OR_POLICY_MISMATCH",
    )
    budgets = _budgets(spec["budgets"])
    expected = {
        "specification.json",
        "processor.json",
        "model.json",
        "model.pkl",
        "features.parquet",
        "labels.parquet",
        "predictions.parquet",
        "diagnostics.json",
    }
    require(
        len(manifest["files"]) == len(expected)
        and {entry["path"] for entry in manifest["files"]} == expected
        and {path.name for path in root.iterdir()} == expected | {"manifest.json"}
        and not any(path.is_symlink() for path in (root, *root.parents, *root.iterdir()))
        and parent._physical_usage(root) <= budgets["output_bytes"],
        "ARCHIVE_FILE_SET_OR_BYTE_BUDGET_MISMATCH",
    )
    for entry in manifest["files"]:
        require(
            parent._file_entry(root / entry["path"], root) == entry, "ARCHIVE_PHYSICAL_MISMATCH"
        )
    # Inspect every file before decoding any table. input_bytes also bounds the
    # three artifacts' total Parquet uncompressed page bytes (not a hard bound
    # on pandas' resident memory; callers still supervise RSS).
    require(1 <= len(spec["ordered_factor_refs"]) <= 4, "ARCHIVE_FEATURE_COUNT_INVALID")
    rows = manifest["prediction_rows"]
    require(
        type(rows) is int and 0 < rows <= budgets["feature_rows"], "PARQUET_ROW_BUDGET_EXCEEDED"
    )
    import pyarrow as pa

    strings = (pa.string(), pa.large_string())  # pandas 1.x and 3.x writer compatibility.
    shared = [("session", strings), ("instrument", strings)]
    schemas = {
        "features.parquet": shared
        + [(f"F{i:03d}", (pa.float64(),)) for i in range(len(spec["ordered_factor_refs"]))],
        "labels.parquet": shared
        + [
            ("segment", strings),
            ("raw_label", (pa.float64(),)),
            ("label_exit_session", strings),
            ("diagnostic_eligible", (pa.bool_(),)),
            ("purge_reason", strings),
        ],
        "predictions.parquet": shared + [("prediction", (pa.float64(),)), ("segment", strings)],
    }
    decoded = 0
    for name, columns in schemas.items():
        parquet = pq.ParquetFile(root / name)
        schema, metadata = parquet.schema_arrow, parquet.metadata
        require(
            schema.names == [column for column, _ in columns]
            and metadata.num_columns == len(columns)
            and all(
                field.type in types and field.nullable
                for field, (_, types) in zip(schema, columns, strict=True)
            ),
            "PARQUET_FULL_COLUMN_SCHEMA_MISMATCH",
        )
        require(metadata.num_rows == rows <= budgets["feature_rows"], "PARQUET_ROW_BUDGET_EXCEEDED")
        for group_index in range(metadata.num_row_groups):
            group = metadata.row_group(group_index)
            for column_index in range(metadata.num_columns):
                size = group.column(column_index).total_uncompressed_size
                require(type(size) is int and size >= 0, "PARQUET_BYTE_METADATA_INVALID")
                decoded += size
                require(
                    decoded <= budgets["input_bytes"], "PARQUET_UNCOMPRESSED_BYTE_BUDGET_EXCEEDED"
                )
    frames = [pq.read_table(root / name).to_pandas(ignore_metadata=True) for name in schemas]
    for frame in frames:
        require(not frame.duplicated(["session", "instrument"]).any(), "DUPLICATE_ARCHIVE_SAMPLE")
        frame["datetime"] = pd.to_datetime(frame.pop("session"))
        frame.set_index(["datetime", "instrument"], inplace=True)
    features, labels, predictions = frames
    require(
        features.index.equals(labels.index)
        and features.index.equals(predictions.index)
        and len(features) == manifest["prediction_rows"] <= budgets["feature_rows"]
        and list(features.columns) == [f"F{i:03d}" for i in range(len(spec["ordered_factor_refs"]))]
        and predictions["segment"].equals(labels["segment"]),
        "ARCHIVE_SAMPLE_SCOPE_MISMATCH",
    )
    transformed, processor = fit_processor(features, labels)
    require(
        processor == parent._read_json(root / "processor.json"), "PROCESSOR_TRAIN_REPLAY_MISMATCH"
    )
    model = parent._read_json(root / "model.json")
    rebuilt = transformed.to_numpy() @ np.asarray(model["coefficient"]) + model["intercept"]
    require(
        np.isfinite(rebuilt).all()
        and np.allclose(rebuilt, predictions["prediction"].to_numpy(), rtol=1e-13, atol=1e-15)
        and model["restore_same_process_exact"] is True
        and model["restore_rows"] == len(features)
        and model["restore_max_abs_error"] == 0.0,
        "LINEAR_PREDICTION_REPLAY_MISMATCH",
    )
    require(
        _diagnostics(predictions, labels) == parent._read_json(root / "diagnostics.json"),
        "DIAGNOSTIC_REPLAY_MISMATCH",
    )
    return dict(manifest)
