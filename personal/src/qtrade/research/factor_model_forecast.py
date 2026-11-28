"""Pure prediction from a candidate-pinned factor Ridge research artifact.

The caller admits daily features and their actual input clocks. This function
only validates the frozen archive and computes its saved linear transform. The
archive verifier replays archived processor/linear evidence read-only; no model
or new processor is fitted, no pickle is loaded, and no data head is consulted.
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.research.factor_feature_model import verify_model_archive
from qtrade.research.factor_long_evaluation import MAX_PARENT_BYTES

SCHEMA = "qtrade.factor-model-forecast.v1"


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("FACTOR_MODEL_FORECAST_" + code)


def _bound_json(path: Path, expected: str, expected_bytes: int | None = None) -> dict[str, Any]:
    require(
        path.is_file() and not any(part.is_symlink() for part in (path, *path.parents)),
        "REGULAR_ARTIFACT_FILE_REQUIRED",
    )
    with path.open("rb") as handle:
        raw = handle.read(MAX_PARENT_BYTES + 1)
    require(
        len(raw) <= MAX_PARENT_BYTES
        and (expected_bytes is None or len(raw) == expected_bytes)
        and sha256(raw).hexdigest() == expected,
        "PINNED_ARTIFACT_BYTES_CHANGED",
    )
    value = json.loads(raw)
    require(isinstance(value, dict), "ARTIFACT_OBJECT_REQUIRED")
    return dict(value)


def predict_frozen_ridge(
    *,
    model_root: Path,
    model_specification_sha256: str,
    model_manifest_sha256: str,
    ordered_factor_refs: list[dict[str, str]],
    features: Any,
) -> dict[str, Any]:
    """Return ``score`` Series and lineage; reject every incomplete feature row.

    features must use MultiIndex(datetime,instrument), timezone-naive Timestamp
    keys, exact ordered F000... columns and numpy float64. The caller owns data
    qualification, factor computation and decision-time knowledge checks. Empty
    or invalid inputs raise; the caller can record a separate no-signal event.
    The computation time is taken here and cannot be supplied or backdated.
    """
    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]

    require(
        all(
            isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)
            for value in (model_specification_sha256, model_manifest_sha256)
        ),
        "PINNED_MODEL_HASHES_REQUIRED",
    )
    # Pin the whole manifest before any archive replay. Its saved file hashes
    # bind coefficients/processor/predictions even if someone reseals an archive
    # under the unchanged specification identity.
    pinned_manifest = _bound_json(model_root / "manifest.json", model_manifest_sha256)
    verified = verify_model_archive(model_root, specification_sha256=model_specification_sha256)
    require(verified == pinned_manifest, "MANIFEST_CHANGED_DURING_VERIFICATION")
    entries = {entry["path"]: entry for entry in pinned_manifest["files"]}

    def document(name: str) -> dict[str, Any]:
        entry = entries[name]
        return _bound_json(model_root / name, entry["sha256"], entry["bytes"])

    spec, processor, model = (
        document(name) for name in ("specification.json", "processor.json", "model.json")
    )
    require(
        isinstance(ordered_factor_refs, list)
        and ordered_factor_refs == spec["ordered_factor_refs"],
        "ORDERED_FACTOR_REFS_MISMATCH",
    )
    columns = [f"F{i:03d}" for i in range(len(ordered_factor_refs))]
    require(
        isinstance(features, pd.DataFrame) and 0 < len(features) <= spec["budgets"]["feature_rows"],
        "NONEMPTY_BOUNDED_FEATURE_FRAME_REQUIRED",
    )
    require(
        list(features.columns) == processor["columns"] == columns,
        "FEATURE_COLUMNS_OR_ORDER_MISMATCH",
    )
    require(
        all(dtype == np.dtype("float64") for dtype in features.dtypes),
        "NUMPY_FLOAT64_FEATURES_REQUIRED",
    )
    require(
        isinstance(features.index, pd.MultiIndex)
        and list(features.index.names) == ["datetime", "instrument"]
        and not features.index.has_duplicates,
        "FEATURE_INDEX_INVALID",
    )
    dates = features.index.get_level_values("datetime")
    instruments = features.index.get_level_values("instrument")
    require(
        isinstance(dates, pd.DatetimeIndex)
        and dates.tz is None
        and not dates.hasnans
        and all(isinstance(value, str) and bool(value) for value in instruments),
        "FEATURE_INDEX_KEYS_INVALID",
    )
    matrix = features.to_numpy(dtype="float64", copy=True)
    require(np.isfinite(matrix).all(), "MISSING_OR_NONFINITE_FEATURES_FORBIDDEN")
    mean, scale = (np.asarray(processor[name], dtype="float64") for name in ("mean", "scale"))
    coefficient = np.asarray(model["coefficient"], dtype="float64")
    intercept = float(model["intercept"])
    require(
        bool(
            mean.shape == scale.shape == coefficient.shape == (len(columns),)
            and np.isfinite(mean).all()
            and np.isfinite(scale).all()
            and (scale > 0).all()
            and np.isfinite(coefficient).all()
            and np.isfinite(intercept)
        ),
        "FROZEN_LINEAR_PARAMETERS_INVALID",
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        values = ((matrix - mean) / scale) @ coefficient + intercept
    require(np.isfinite(values).all(), "NONFINITE_PREDICTION_FORBIDDEN")
    require(
        _bound_json(model_root / "manifest.json", model_manifest_sha256) == pinned_manifest,
        "MANIFEST_CHANGED_DURING_PREDICTION",
    )
    score = pd.Series(values, index=features.index.copy(), dtype="float64", name="score")
    return {
        "score": score,
        "lineage": {
            **AUTHORITY,
            "schema_version": SCHEMA,
            "model_id": spec["experiment_id"],
            "model_root": str(model_root.resolve()),
            "model_specification_sha256": model_specification_sha256,
            "model_manifest_sha256": model_manifest_sha256,
            "processor": dict(entries["processor.json"]),
            "model": {
                "linear_parameters": dict(entries["model.json"]),
                "binary_not_loaded": dict(entries["model.pkl"]),
            },
            "ordered_factor_refs": deepcopy(ordered_factor_refs),
            "runtime": deepcopy(spec["runtime"]),
            "feature_columns": columns,
            "prediction_rows": len(score),
            "computed_at": datetime.now(UTC).isoformat(),
            "feature_admission": (
                "CALLER_VALIDATES_DAILY_FACTORS_QUALIFICATION_AND_KNOWN_INPUT_CLOCKS"
            ),
            "archive_verification": "READ_ONLY_ARCHIVED_PROCESSOR_AND_LINEAR_REPLAY",
            "label_used_for_prediction": False,
            "model_fit_performed": False,
            "new_processor_fit_performed": False,
            "pickle_loaded": False,
            "model_activation": False,
            "paper_admission": False,
        },
    }
