"""Pure frozen forecasting; the reused archive fixture is explicitly nonnative."""

# ruff: noqa: F811 -- imported pytest fixtures intentionally match fixture parameters.
from __future__ import annotations

import json
import pickle
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from test_daily_factor_evaluation import setup  # noqa: F401
from test_factor_feature_model import (
    PrepareProtocolDouble,
    _fit,
    _reseal_archive,
    archive,  # noqa: F401
    protocol_double,  # noqa: F401
)

from qtrade.research import factor_model_forecast as forecast
from qtrade.research.data_versions import file_hash


@pytest.fixture
def frozen(archive, tmp_path, protocol_double):
    root = tmp_path / "frozen-model"
    manifest = _fit(archive, root)
    spec = json.loads((root / "specification.json").read_bytes())
    frame = pq.read_table(root / "features.parquet").to_pandas()
    frame["datetime"] = pd.to_datetime(frame.pop("session"))
    frame.set_index(["datetime", "instrument"], inplace=True)
    return root, manifest, spec, frame, file_hash(root / "manifest.json")


def _predict(frozen, *, features=None, refs=None, manifest_hash=None):
    root, manifest, spec, original, expected = frozen
    return forecast.predict_frozen_ridge(
        model_root=root,
        model_specification_sha256=manifest["specification_sha256"],
        model_manifest_sha256=manifest_hash if manifest_hash is not None else expected,
        ordered_factor_refs=refs if refs is not None else spec["ordered_factor_refs"],
        features=original if features is None else features,
    )


def test_saved_history_and_new_complete_features_use_frozen_linear_transform(frozen):
    root, _, spec, features, _ = frozen
    before = {path: path.read_bytes() for path in root.iterdir()}
    started = datetime.now(UTC)
    result = _predict(frozen)
    saved = pq.read_table(root / "predictions.parquet").to_pandas()
    assert np.allclose(result["score"], saved["prediction"], rtol=1e-13, atol=1e-15)
    assert result["score"].name == "score"
    assert result["score"].index.equals(features.index)
    assert started <= datetime.fromisoformat(result["lineage"]["computed_at"]) <= datetime.now(UTC)
    assert result["lineage"]["runtime"] == {"test_double": "NOT_NATIVE_QLIB_EVIDENCE"}
    assert result["lineage"]["model_id"] == spec["experiment_id"]
    assert result["lineage"]["processor"]["sha256"] == file_hash(root / "processor.json")
    assert result["lineage"]["model"]["linear_parameters"]["sha256"] == file_hash(
        root / "model.json"
    )
    assert result["lineage"]["model"]["binary_not_loaded"]["sha256"] == file_hash(
        root / "model.pkl"
    )
    future = features.iloc[:3].copy() * 1.3
    future.index = pd.MultiIndex.from_arrays(
        [[pd.Timestamp("2030-03-01")] * len(future), future.index.get_level_values("instrument")],
        names=["datetime", "instrument"],
    )
    predicted = _predict(frozen, features=future)["score"]
    processor = json.loads((root / "processor.json").read_bytes())
    parameters = json.loads((root / "model.json").read_bytes())
    expected = ((future.to_numpy() - processor["mean"]) / processor["scale"]) @ np.asarray(
        parameters["coefficient"]
    ) + parameters["intercept"]
    assert np.array_equal(predicted.to_numpy(), expected)
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize(
    "kind",
    [
        "refs",
        "columns",
        "missing_column",
        "label_column",
        "float32",
        "nullable",
        "missing",
        "infinite",
        "empty",
        "duplicate",
        "index_order",
        "timezone",
        "string_dates",
    ],
)
def test_incomplete_or_misordered_features_are_rejected(frozen, kind):
    features, refs = frozen[3].copy(), list(frozen[2]["ordered_factor_refs"])
    if kind == "refs":
        refs.reverse()
    elif kind == "columns":
        features = features[features.columns[::-1]]
    elif kind == "missing_column":
        features = features.drop(columns=["F000"])
    elif kind == "label_column":
        features["label"] = 0.0
    elif kind == "float32":
        features = features.astype("float32")
    elif kind == "nullable":
        features = features.astype("Float64")
    elif kind in {"missing", "infinite"}:
        features.iloc[0, 0] = np.nan if kind == "missing" else np.inf
    elif kind == "empty":
        features = features.iloc[:0]
    elif kind == "duplicate":
        features = pd.concat([features, features.iloc[:1]])
    elif kind == "index_order":
        features = features.swaplevel()
    elif kind == "timezone":
        features.index = features.index.set_levels(
            features.index.levels[0].tz_localize("UTC"), level=0
        )
    else:
        features.index = features.index.set_levels(features.index.levels[0].astype(str), level=0)
    with pytest.raises(ValueError, match="FACTOR_MODEL_FORECAST_"):
        _predict(frozen, features=features, refs=refs)


@pytest.mark.parametrize("file", ["manifest.json", "processor.json", "model.json"])
def test_pinned_artifact_tamper_is_rejected(frozen, file):
    path = frozen[0] / file
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ValueError):
        _predict(frozen)


def test_resealed_coefficient_and_predictions_cannot_keep_candidate_manifest_pin(frozen):
    root, manifest, _, _, _ = frozen
    parameters = json.loads((root / "model.json").read_bytes())
    parameters["coefficient"] = [0.0] * len(parameters["coefficient"])
    (root / "model.json").write_text(json.dumps(parameters))
    predictions = pq.read_table(root / "predictions.parquet").to_pandas()
    predictions["prediction"] = parameters["intercept"]
    import pyarrow as pa

    pq.write_table(
        pa.Table.from_pandas(predictions, preserve_index=False), root / "predictions.parquet"
    )
    _reseal_archive(root, manifest)
    with pytest.raises(ValueError, match="PINNED_ARTIFACT_BYTES_CHANGED"):
        _predict(frozen)


def test_prediction_never_loads_pickle_fits_a_model_or_prepares_training_data(frozen, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Frozen prediction must not load/fit a model")

    monkeypatch.setattr(pickle, "loads", forbidden)
    monkeypatch.setattr(PrepareProtocolDouble, "fit", forbidden)
    from qtrade.research import factor_feature_model

    monkeypatch.setattr(factor_feature_model, "_native_model", forbidden)
    monkeypatch.setattr(factor_feature_model.FeatureDataset, "prepare", forbidden)
    result = _predict(frozen)
    assert not result["lineage"]["pickle_loaded"]
    assert not result["lineage"]["model_fit_performed"]
    assert not result["lineage"]["new_processor_fit_performed"]
    assert not result["lineage"]["label_used_for_prediction"]


def test_manifest_pin_is_checked_before_archive_replay(frozen, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("An unpinned manifest must not enter archive replay")

    monkeypatch.setattr(forecast, "verify_model_archive", forbidden)
    with pytest.raises(ValueError, match="PINNED_ARTIFACT_BYTES_CHANGED"):
        _predict(frozen, manifest_hash="0" * 64)


def test_actual_native_qlib_saved_predictions_match_frozen_forecast(archive, tmp_path):
    if not sys.platform.startswith("linux"):
        pytest.skip("Actual Qlib 0.9.7 Linux parity; nonnative fixtures are separate")
    qlib = pytest.importorskip("qlib")
    if qlib.__version__ != "0.9.7":
        pytest.skip("Requires pinned Qlib 0.9.7")
    root = tmp_path / "native-frozen"
    manifest = _fit(archive, root)
    spec = json.loads((root / "specification.json").read_bytes())
    frame = pq.read_table(root / "features.parquet").to_pandas()
    frame["datetime"] = pd.to_datetime(frame.pop("session"))
    frame.set_index(["datetime", "instrument"], inplace=True)
    result = forecast.predict_frozen_ridge(
        model_root=root,
        model_specification_sha256=manifest["specification_sha256"],
        model_manifest_sha256=file_hash(root / "manifest.json"),
        ordered_factor_refs=spec["ordered_factor_refs"],
        features=frame,
    )
    saved = pq.read_table(root / "predictions.parquet").to_pandas()
    assert np.allclose(result["score"], saved["prediction"], rtol=1e-13, atol=1e-15)
    assert result["lineage"]["runtime"]["qlib"] == "0.9.7"
