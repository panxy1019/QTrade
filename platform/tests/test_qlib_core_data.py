"""Preparation-contract software checks, not real4422/Alpha158 acceptance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_data
from qtrade.research.qlib_core import data, features
from qtrade.research.qlib_core.contract import SCHEMA, inventory, source_pins, write_once
from qtrade.research.workflow import digest


@pytest.fixture
def prepared(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    parent, root = tmp_path / "accepted-source-fixture", tmp_path / "preparation"
    parent.mkdir()
    root.mkdir()
    write_once(parent / "contract.json", {"dataset_id": "parent-fixture"})
    write_once(parent / "manifest.json", {"fixture": True})
    write_once(parent / "quality-acceptance.json", {"fixture": True})
    (root / "inputs/provider").mkdir(parents=True)
    (root / "features").mkdir()
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2025-01-02", "2026-01-05"]
    index = pd.MultiIndex.from_product([pd.to_datetime(days), ["SH600000"]],
                                      names=["datetime", "instrument"])
    factors = pd.DataFrame({"momentum20": [1., 2., 3., 4., 5.]}, index=index)
    factors.to_parquet(root / "features/legacy9.parquet")
    factors.to_parquet(root / "inputs/factors.parquet")
    fields = pd.DataFrame({"label": [.1, .2, .3, .4, np.nan],
                           "label_endpoint": ["2024-01-03", "2024-01-04", "2024-01-05",
                                              "2025-01-03", None],
                           "score_eligible": [True] * 5,
                           "train_eligible": [True, True, True, True, False],
                           "learning_eligible": [True, True, True, True, False]}, index=index)
    fields.to_parquet(root / "inputs/eligibility-labels.parquet")
    controls = pd.DataFrame({"candidate": [True] * 5, "list_state": ["LISTED"] * 5,
                             "tradestatus": ["1"] * 5, "is_st": ["0"] * 5}, index=index)
    controls.to_parquet(root / "inputs/execution-status.parquet")
    pd.DataFrame({"$close": [1., 2., 3., 4., 5.]}, index=index).to_parquet(root / "quotes.parquet")
    segments = {"train": [days[0], days[2]], "valid": [days[3], days[3]],
                "test": [days[4], days[4]]}
    body = {"schema_version": SCHEMA, "state": "PREPARED_RESEARCH_ONLY",
            "dataset_root": str(parent.resolve()), "dataset": data._data_pins(parent),
            "sources": source_pins(), "segments": segments,
            "scope": {"id": "subset200", "decision_sessions": days},
            "calendar": days, "instruments": ["SH600000"],
            "provider_path": "inputs/provider", "input_path": "inputs",
            "strategy_close_units": "NORMALIZED_HFQ_PRICE_NOT_RAW_CNY", "market_benchmark": None,
            "feature_sets": {"legacy9": {"path": "features/legacy9.parquet",
                                           "factor_ids": ["momentum20"],
                                           "factor_refs": [{"factor_id": "fixture"}]}},
            "live_trading_enabled": False, "paper_admission": False, "files": inventory(root)}
    write_once(root / "preparation.json", {**body, "preparation_id": digest(body)})
    spec = {"dataset_id": "parent-fixture",
            "dataset_contract_sha256": body["dataset"]["contract_sha256"],
            "factor_ids": ["momentum20"], "segments": segments}
    return parent, root, spec


def test_model_reads_reuse_physical_preparation_without_materializing(
        prepared: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    parent, root, spec = prepared

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("A model read attempted rematerialization")

    monkeypatch.setattr(combinatorial_data, "load_combinatorial_bundle", forbidden)
    first = data.load_bundle(parent, root, spec)
    second = data.load_bundle(parent, root / "inputs/provider", spec)
    pd.testing.assert_frame_equal(first["factors"], second["factors"])
    assert first["preparation_id"] == second["preparation_id"]
    assert first["score_eligible"].iloc[-1]  # Missing future labels do not block scoring.
    views = data.prepare_views(first, spec)
    assert len(views["score_index"]) == 5
    assert len(views["fit_frame"]) == 2  # Jan4's endpoint lies outside the train end.
    assert views["raw_labels"].isna().iloc[-1]


def test_preparation_tamper_cannot_be_used_by_next_model(
        prepared: tuple[Path, Path, dict[str, Any]]) -> None:
    parent, root, spec = prepared
    with (root / "quotes.parquet").open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="PREPARATION_PHYSICAL_CHANGED"):
        data.load_bundle(parent, root, spec)


def test_parent_document_change_invalidates_even_metadata_read(
        prepared: tuple[Path, Path, dict[str, Any]]) -> None:
    parent, root, _ = prepared
    (parent / "quality-acceptance.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="PREPARATION_DATA_BINDING"):
        data.verify_preparation(root, dataset_root=parent, verify_files=False)


def test_task_cannot_change_prepared_time_or_invent_feature_set(
        prepared: tuple[Path, Path, dict[str, Any]]) -> None:
    parent, root, spec = prepared
    changed = {**spec, "segments": {**spec["segments"], "test": ["2026-01-05", "2026-01-06"]}}
    with pytest.raises(ValueError, match="PREPARED_SEGMENTS"):
        data.load_bundle(parent, root, changed)
    with pytest.raises(ValueError, match="FEATURE_SET_NOT_PREPARED"):
        data.load_bundle(parent, root, {**spec, "feature_set_id": "alpha158"})


def test_preparation_reused_for_new_training_window_and_its_own_endpoint_purge(
        prepared: tuple[Path, Path, dict[str, Any]]) -> None:
    parent, root, spec = prepared
    shortened = {**spec, "segments": {**spec["segments"],
                                      "train": ["2024-01-02", "2024-01-03"]}}
    bundle = data.load_bundle(parent, root, shortened)
    views = data.prepare_views(bundle, shortened)
    assert len(views["fit_frame"]) == 1
    assert views["fit_frame"].index[0][0] == pd.Timestamp("2024-01-02")


def test_subset_membership_fixed_before_dynamic_qualification() -> None:
    symbols = [f"sh.{600000 + index}" for index in range(4422)]
    assert data.select_instruments(symbols, "subset200") == symbols[:200]
    assert data.select_instruments(symbols, "full") == symbols
    with pytest.raises(ValueError, match="SUBSET200_PARENT_COUNT"):
        data.select_instruments(symbols[:199], "subset200")


def test_native9_declares_new_float32_ddof1_identity() -> None:
    original, native = features.descriptor("legacy9"), features.descriptor("native9")
    assert original["factor_ids"] == native["factor_ids"]
    assert original["numeric_policy"] != native["numeric_policy"]
    assert native["legacy_semantic_change"] is True
    assert native["factor_refs"][2]["factor_id"] == "qtrade.qlib-core.native9.lowvol20"
    assert native["expressions"][2] == "0-Std($close/Ref($close,1)-1,20)"
    assert native["future_label_validity_used_for_score_mask"] is False


def test_alpha158_vwap_requires_genuine_source_units_and_observed_bounds() -> None:
    rows = pd.DataFrame({"volume": [100., np.nan], "amount": [1000., np.nan],
                         "low": [9., np.nan], "high": [11., np.nan],
                         "adjustment_valid": [True, False]})
    result = features.validate_vwap_source(rows)
    assert result["rows_checked"] == 1 and result["guessed_or_filled"] is False
    with pytest.raises(ValueError, match="ALPHA158_SOURCE_FIELDS"):
        features.validate_vwap_source(rows.drop(columns="amount"))
    rows.loc[0, "volume"] = 1  # Lot/share confusion cannot silently create a VWAP.
    rejected = features.validate_vwap_source(rows)
    assert rejected["valid_observed_rows"] == 0
    assert rejected["reasons"]["OUTSIDE_OBSERVED_RAW_BAR"] == 1


def test_invalid_vwap_is_missing_only_in_explicit_alpha_input(tmp_path: Path) -> None:
    calendar = ["2024-01-02", "2024-01-03", "2024-01-04"]
    rows = pd.DataFrame({"date": calendar, "instrument": ["sh.600000"] * 3,
                         "close": [10.] * 3, "open": [10.] * 3,
                         "high": [11.] * 3, "low": [9.] * 3,
                         "hfq_close": [100.] * 3, "hfq_open": [100.] * 3,
                         "hfq_high": [110.] * 3, "hfq_low": [90.] * 3,
                         "volume": [100.] * 3, "amount": [1000., 5000., 1000.],
                         "adjustment_valid": [True] * 3, "raw_valid": [True] * 3,
                         "buy_eligible": [True] * 3, "sell_eligible": [True] * 3})
    provider = tmp_path / "provider"
    original = combinatorial_data.normalize_quotes(rows, calendar)
    combinatorial_data._write_provider_symbol(provider, "SH600000", original)
    path = provider / "features/sh600000/vwap.day.bin"
    pinned = path.read_bytes()
    checked = features.write_alpha_vwap(provider, "SH600000", rows, calendar)
    alpha = np.fromfile(provider / "features/sh600000/alpha_vwap.day.bin", dtype="<f4")[1:]
    assert path.read_bytes() == pinned
    assert np.isnan(alpha[1]) and np.isfinite(alpha[[0, 2]]).all()
    assert checked["reasons"]["OUTSIDE_OBSERVED_RAW_BAR"] == 1
    assert checked["invalid_input_policy"] == "MISSING_ALPHA_VWAP_ONLY_NO_CAUSAL_SCORE_MASK_CHANGE"


def test_derived_scope_copies_dynamic_masks_and_labels_without_new_acceptance(
        tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "daily").mkdir()
    contract = {"instruments": ["sh.600000", "sh.600001"], "sessions": ["2024-01-02"],
                "schema_version": "qtrade.dynamic-pool.v1", "target_instruments": 2}
    write_once(parent / "contract.json", {**contract, "dataset_id": digest(contract)})
    write_once(parent / "quality-acceptance.json", {"fixture": True})
    rows = pd.DataFrame({"instrument": ["sh.600000"], "date": ["2024-01-02"],
                         "score_eligible": [True], "buy_eligible": [False], "label": [np.nan]})
    rows.to_parquet(parent / "daily/sh.600000.parquet")
    files = inventory(parent)
    write_once(parent / "manifest.json", {"files": files})
    derived, _ = data._derive_subset(parent, tmp_path / "derived", {
        "contract": contract, "manifest_files": files}, ["sh.600000"])
    loaded = data.dynamic_pool.load_general_dataset(derived)
    assert loaded["quality"]["large_run_allowed"] is False
    assert not (derived / "quality-acceptance.json").exists()
    copied = derived / "daily/sh.600000.parquet"
    assert copied.read_bytes() == (parent / "daily/sh.600000.parquet").read_bytes()
    assert copied.stat().st_nlink == 1
    pd.testing.assert_frame_equal(pd.read_parquet(copied), rows)


def test_feature_spec_expands_alpha158_only_from_verified_preparation() -> None:
    index = pd.MultiIndex.from_tuples([(pd.Timestamp("2024-01-02"), "SH600000")],
                                      names=["datetime", "instrument"])
    bundle = {"factors": pd.DataFrame([[1., 2.]], index=index, columns=["KMID", "KLEN"])}
    spec = {"feature_set_id": "alpha158", "factor_ids": ["Alpha158"],
            "segments": {"train": ["2024-01-02", "2024-12-31"],
                         "valid": ["2025-01-02", "2025-12-31"],
                         "test": ["2026-01-05", "2026-10-29"]}}
    assert data.feature_spec(spec, bundle)["factor_ids"] == ["KMID", "KLEN"]
    assert spec["factor_ids"] == ["Alpha158"]
    with pytest.raises(ValueError, match="SELECTED_FEATURES"):
        data.feature_spec({**spec, "factor_ids": ["KMID"]}, bundle)
