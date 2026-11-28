"""Label causality/physical projections; fixtures are not market acceptance."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_execution as original
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import components
from qtrade.research.qlib_core import label_registry as labels


@pytest.fixture
def symbol():
    calendar = pd.bdate_range("2024-01-02", periods=15).strftime("%Y-%m-%d").tolist()
    rows = pd.DataFrame(
        {
            "date": calendar,
            "hfq_close": np.arange(15, dtype=float) + 100.123456789,
            "candidate": True,
            "adjustment_valid": True,
        }
    )
    return rows, calendar


def test_closed_descriptor_and_default_have_no_numerical_io(monkeypatch):
    bundle = {"labels": object(), "quotes": object(), "score_eligible": object()}
    monkeypatch.setattr(Path, "read_bytes", lambda *args: pytest.fail("default must not read"))
    assert labels.apply_bundle(bundle, {}, Path("not-read")) is bundle
    assert labels.apply_bundle(bundle, {"label_id": labels.DEFAULT}, Path("not-read")) is bundle
    assert labels.descriptor()["horizon_sessions"] == 1
    assert labels.descriptor(labels.FIVE)["horizon_sessions"] == 5
    assert labels.descriptor()["label_version"] != labels.descriptor(labels.FIVE)["label_version"]
    assert all(row["selectable"] is True for row in labels.catalog())


@pytest.mark.parametrize("value", [None, True, 5, {}, "arbitrary.Python", "hfq_close_0session_v1"])
def test_unknown_labels_fail_closed(value):
    with pytest.raises(ValueError, match="UNKNOWN_RECIPE"):
        labels.label_id({"label_id": value})


def test_common_calendar_includes_weekends_and_does_not_compress_missing_rows(symbol):
    rows, calendar = symbol
    projected = labels.project_symbol(rows, calendar, 5)
    assert projected.iloc[0]["label_endpoint"] == pd.Timestamp("2024-01-09")
    assert projected.iloc[0]["label"] == rows.iloc[5]["hfq_close"] / rows.iloc[0]["hfq_close"] - 1
    rows.loc[1, "hfq_close"] = np.nan
    missing = labels.project_symbol(rows, calendar, 5)
    assert missing.iloc[0]["label"] == projected.iloc[0]["label"]  # intermediate gap is disclosed
    rows.loc[5, "hfq_close"] = np.nan
    missing = labels.project_symbol(rows, calendar, 5)
    assert pd.isna(missing.iloc[0]["label"])
    assert missing.iloc[0]["label_endpoint"] == pd.Timestamp(calendar[5])
    assert missing.iloc[-5:]["label"].isna().all()
    assert missing.iloc[-5:]["label_endpoint"].isna().all()


@pytest.mark.parametrize(
    "column,value",
    [
        ("candidate", False),
        ("adjustment_valid", False),
        ("hfq_close", 0.0),
        ("hfq_close", -1.0),
        ("hfq_close", np.inf),
        ("hfq_close", np.nan),
    ],
)
def test_endpoint_prices_and_qualification_are_not_silently_filled(symbol, column, value):
    rows, calendar = symbol
    rows.loc[5, column] = value
    assert pd.isna(labels.project_symbol(rows, calendar, 5).iloc[0]["label"])


def test_only_exact_source_calendar_is_admitted_and_flags_are_boolean(symbol):
    rows, calendar = symbol
    with pytest.raises(ValueError, match="EXPLICIT_SOURCE_CALENDAR"):
        labels.project_symbol(rows.drop(index=3), calendar, 5)
    with pytest.raises(ValueError, match="EXPLICIT_SOURCE_CALENDAR"):
        labels.project_symbol(rows.iloc[::-1], calendar, 5)
    rows["candidate"] = rows["candidate"].astype(int)
    with pytest.raises(ValueError, match="SOURCE_FLAGS"):
        labels.project_symbol(rows, calendar, 5)


@pytest.fixture
def physical(tmp_path, symbol):
    rows, calendar = symbol
    source, preparation = tmp_path / "daily-source", tmp_path / "preparation"
    (source / "daily").mkdir(parents=True)
    (preparation / "inputs").mkdir(parents=True)
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(calendar), ["SH600000"]], names=["datetime", "instrument"]
    )
    fields = pd.DataFrame(
        {
            "label": np.arange(15, dtype=float),
            "label_endpoint": pd.to_datetime(calendar),
            "score_eligible": True,
            "train_eligible": True,
            "learning_eligible": True,
            "reference_train_eligible": True,
        },
        index=index,
    )
    fields.to_parquet(preparation / "inputs/eligibility-labels.parquet")
    rows.to_parquet(source / "daily/sh.600000.parquet", index=False)
    contract = {"dataset_id": "d" * 64, "sessions": calendar, "instruments": ["sh.600000"]}
    (source / "contract.json").write_text(json.dumps(contract))
    cp = file_hash(source / "contract.json")
    daily = source / "daily/sh.600000.parquet"
    manifest = {
        "dataset_id": contract["dataset_id"],
        "contract_sha256": cp,
        "files": {
            "daily/sh.600000.parquet": {"bytes": daily.stat().st_size, "sha256": file_hash(daily)}
        },
    }
    (source / "manifest.json").write_text(json.dumps(manifest))
    segments = {
        "train": [calendar[0], calendar[6]],
        "valid": [calendar[7], calendar[9]],
        "test": [calendar[10], calendar[-1]],
    }
    (preparation / "preparation.json").write_text(
        json.dumps(
            {
                "dataset": {"manifest_sha256": file_hash(source / "manifest.json")},
                "segments": segments,
            }
        )
    )
    bundle = {
        "preparation_root": preparation,
        "input_root": preparation / "inputs",
        "calendar": calendar,
        "instruments": ["SH600000"],
        "factors": pd.DataFrame({"signal": np.arange(15, dtype=float)}, index=index),
        "quotes": pd.DataFrame({"$close": np.ones(15, dtype="float32")}, index=index),
        "eligibility_labels_sha256": file_hash(preparation / "inputs/eligibility-labels.parquet"),
        "labels": fields["label"],
        "label_endpoints": fields["label_endpoint"],
        "score_eligible": fields["score_eligible"],
        "train_eligible": fields["train_eligible"],
        "learning_eligible": fields["learning_eligible"],
        "factor_refs": ["fixture-only"],
        "feature_values_sha256": "f" * 64,
        "execution_status_sha256": "e" * 64,
    }
    spec = {
        "label_id": labels.FIVE,
        "dataset_id": contract["dataset_id"],
        "dataset_contract_sha256": cp,
        "factor_ids": ["signal"],
        "model_id": "ridge",
        "segments": segments,
    }
    return source, preparation, bundle, spec, rows


def test_new_projection_uses_float64_source_not_provider_and_preserves_original_bytes(physical):
    source, preparation, bundle, spec, rows = physical
    before = {
        path: path.read_bytes()
        for root in (source, preparation)
        for path in root.rglob("*")
        if path.is_file()
    }
    projected = labels.apply_bundle(bundle, spec, source)
    assert projected is not bundle
    assert projected["labels"].iloc[0] == rows.iloc[5]["hfq_close"] / rows.iloc[0]["hfq_close"] - 1
    assert projected["labels"].iloc[0] != 0  # Provider rounded fixture would give zero
    assert projected["factors"] is bundle["factors"] and projected["quotes"] is bundle["quotes"]
    assert projected["score_eligible"] is bundle["score_eligible"]
    assert projected["label_binding"]["source_daily_files_count"] == 1
    assert projected["label_binding"]["finite_label_rows"] == 10
    assert (
        hashlib.sha256(projected["label_fields_bytes"]).hexdigest()
        == projected["eligibility_labels_sha256"]
    )
    assert (
        labels.apply_bundle(bundle, spec, source)["label_fields_bytes"]
        == projected["label_fields_bytes"]
    )
    assert all(path.read_bytes() == payload for path, payload in before.items())
    views = original.prepare_views(projected, spec)
    assert len(views["fit_frame"]) == 2  # endpoints t+5, t+6 mature; next one crosses train end
    assert len(views["score_index"]) == 15  # future tail availability cannot remove predictions


def test_physical_daily_change_and_manifest_change_are_rejected(physical):
    source, preparation, bundle, spec, _ = physical
    path = source / "daily/sh.600000.parquet"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="DAILY_PHYSICAL_CHANGED"):
        labels.apply_bundle(bundle, spec, source)
    manifest = source / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SOURCE_MANIFEST_PIN"):
        labels.apply_bundle(bundle, spec, source)


def test_future_mutation_cannot_change_earlier_features_or_score_masks(physical):
    source, _, bundle, spec, rows = physical
    first = labels.apply_bundle(bundle, spec, source)
    altered = rows.copy()
    altered.loc[10:, "hfq_close"] *= 2
    earlier = labels.project_symbol(rows, bundle["calendar"], 5)
    later = labels.project_symbol(altered, bundle["calendar"], 5)
    pd.testing.assert_frame_equal(earlier.iloc[:5], later.iloc[:5])
    assert first["factors"] is bundle["factors"]
    assert first["score_eligible"].equals(bundle["score_eligible"])


def test_model_identity_binds_label_but_not_portfolio_parameters(physical):
    source, _, bundle, spec, _ = physical
    projected = labels.apply_bundle(bundle, spec, source)
    views = original.prepare_views(projected, spec)
    source_pins = {"test": "fixture-only"}
    identity = components.model_identity(projected, spec, views, {}, source_pins, {})
    assert identity["label_id"] == labels.FIVE
    assert identity["label_binding"] == projected["label_binding"]
    changed = deepcopy(spec)
    changed["policy_parameters"] = {"topk_dropout": {"topk": 30}}
    assert components.model_identity(projected, changed, views, {}, source_pins, {}) == identity
