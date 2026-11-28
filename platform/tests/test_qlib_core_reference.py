"""Software contracts for explicit byte reuse; no fixture is real full-pool evidence."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_execution as legacy
from qtrade.research import library_factors
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import data, reference
from qtrade.research.qlib_core.contract import inventory, write_once
from qtrade.research.workflow import digest


@pytest.fixture
def reference_archive(tmp_path):
    dataset = tmp_path / "accepted-source"
    dataset.mkdir()
    (dataset / "daily").mkdir()
    days = pd.bdate_range("2024-01-02", periods=12).strftime("%Y-%m-%d").tolist()
    codes = ["sh.600000", "sh.600001"]
    contract = {"dataset_id": "synthetic-reference-fixture", "instruments": codes, "sessions": days}
    write_once(dataset / "contract.json", contract)
    write_once(dataset / "quality-acceptance.json", {"fixture": "NOT_REAL_ACCEPTANCE"})
    for code in codes:
        rows = pd.DataFrame(
            {
                "instrument": code,
                "date": days,
                "close": np.arange(12, dtype=float) + 10,
                "open": np.arange(12, dtype=float) + 10,
                "high": np.arange(12, dtype=float) + 11,
                "low": np.arange(12, dtype=float) + 9,
                "hfq_close": np.arange(12, dtype=float) + 10,
                "hfq_open": np.arange(12, dtype=float) + 10,
                "hfq_high": np.arange(12, dtype=float) + 11,
                "hfq_low": np.arange(12, dtype=float) + 9,
                "volume": 100000.0,
                "amount": 1000000.0,
                "adjustment_valid": True,
                "raw_valid": True,
                "buy_eligible": True,
                "sell_eligible": True,
            }
        )
        rows.to_parquet(dataset / f"daily/{code}.parquet")
    write_once(dataset / "manifest.json", {"files": inventory(dataset)})
    pins = data._data_pins(dataset)
    spec = {
        "dataset_id": contract["dataset_id"],
        "dataset_contract_sha256": pins["contract_sha256"],
        "acceptance_sha256": pins["acceptance_sha256"],
        "factor_ids": list(library_factors.ALIASES),
        "model_id": "ridge",
        "policy_ids": ["topk_dropout"],
        "segments": {"train": days[1:3], "valid": days[4:6], "test": days[7:9]},
        "portfolio_segments": ["valid", "test"],
        "costs": {"buy_cost_bps": 8, "sell_cost_bps": 13, "min_cost": 5},
        "model_mode": "FIT_NEW",
        "frozen_model_id": None,
        "wiring_only": False,
    }
    spec = legacy.validate_selection(spec)
    decisions = [day for day in days if any(a <= day <= z for a, z in spec["segments"].values())]
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(decisions), ["SH600000", "SH600001"]], names=["datetime", "instrument"]
    )
    archive = tmp_path / "old-run"
    (archive / "inputs/provider/calendars").mkdir(parents=True)
    (archive / "inputs/provider/features/sh600000").mkdir(parents=True)
    (archive / "inputs/provider/calendars/day.txt").write_text("\n".join(days) + "\n")
    (archive / "inputs/provider/features/sh600000/close.day.bin").write_bytes(
        b"pinned-original-bin"
    )
    factors = pd.DataFrame(
        np.arange(len(index) * 9, dtype=float).reshape(-1, 9),
        index=index,
        columns=spec["factor_ids"],
    )
    factors.to_parquet(archive / "inputs/factors.parquet")
    fields = pd.DataFrame(
        {
            "label": 0.01,
            "label_endpoint": index.get_level_values("datetime") + pd.Timedelta(days=1),
            "score_eligible": True,
            "train_eligible": True,
            "learning_eligible": True,
        },
        index=index,
    )
    fields.to_parquet(archive / "inputs/eligibility-labels.parquet")
    quote_days = days[: days.index(decisions[-1]) + 2]
    controls_index = pd.MultiIndex.from_product(
        [pd.to_datetime(quote_days), ["SH600000", "SH600001"]], names=["datetime", "instrument"]
    )
    pd.DataFrame(
        {"candidate": True, "list_state": "LISTED", "tradestatus": "1", "is_st": "0"},
        index=controls_index,
    ).to_parquet(archive / "inputs/execution-status.parquet")
    refs = [
        {"factor_id": f"test-{name}", "factor_version": "a" * 64, "definition_sha256": "b" * 64}
        for name in spec["factor_ids"]
    ]
    write_once(
        archive / "inputs/materialization.json",
        {
            "dataset_id": pins["dataset_id"],
            "contract_sha256": pins["contract_sha256"],
            "manifest_sha256": pins["manifest_sha256"],
            "factor_ids": spec["factor_ids"],
            "factor_refs": refs,
            "strategy_close_units": "NORMALIZED_HFQ_PRICE_NOT_RAW_CNY",
            "future_label_validity_used_for_score_mask": False,
            "provider_calendar": {
                "observed_sessions": len(days),
                "last_observed_session": days[-1],
            },
        },
    )
    (archive / "model").mkdir()
    write_once(
        archive / "model/frozen.json",
        {
            "identity": {
                "source_sha256": legacy._sources(),
                "factor_ids": spec["factor_ids"],
                "factor_refs": refs,
                "feature_values_sha256": file_hash(archive / "inputs/factors.parquet"),
                "eligibility_labels_sha256": file_hash(
                    archive / "inputs/eligibility-labels.parquet"
                ),
                "execution_status_sha256": file_hash(archive / "inputs/execution-status.parquet"),
            }
        },
    )
    write_once(archive / "spec.json", spec)
    write_once(
        archive / "attempt.json",
        {
            "run_id": "synthetic-original-run",
            "spec_sha256": digest(spec),
            "sources": legacy._sources(),
        },
    )
    result = {
        "schema_version": legacy.RESULT_SCHEMA,
        "state": "COMPLETE_WITH_REJECTIONS",
        "run_id": "synthetic-original-run",
        "spec_sha256": digest(spec),
        "live_trading_enabled": False,
        "portfolio_runs": [
            {
                "segment": name,
                "policy_id": "topk_dropout",
                "state": "REJECTED",
                "metrics": None,
                "accepted_nav": None,
            }
            for name in ("valid", "test")
        ],
        "files": legacy._inventory(archive, {"result.json"}),
    }
    write_once(archive / "result.json", {**result, "result_sha256": digest(result)})
    return dataset, archive, spec, {"sessions": days, "instruments": codes}, pins


def test_reference_reuses_every_input_byte_and_rebuilds_only_quotes(
    reference_archive, tmp_path, monkeypatch
):
    dataset, archive, spec, source, pins = reference_archive
    old_files = inventory(archive)
    output = tmp_path / "new-prep"
    output.mkdir()

    def forbidden(*args, **kwargs):
        raise AssertionError("legacy factor materialization was called")

    monkeypatch.setattr(data.combinatorial_data, "load_combinatorial_bundle", forbidden)
    bundle = reference.load_reference_bundle(
        dataset_root=dataset,
        data=source,
        pins=pins,
        spec=spec,
        reference_run=archive,
        expected_result_sha256=file_hash(archive / "result.json"),
        output=output,
    )
    assert inventory(output / "inputs") == inventory(archive / "inputs")
    assert all(
        path.stat().st_nlink == 1 for path in (output / "inputs").rglob("*") if path.is_file()
    )
    assert bundle["reference_reuse"]["mode"] == "INPUT_BYTES_REUSED_NO_FIT"
    assert bundle["quotes"].index.equals(bundle["valuation_controls"].index)
    assert len(bundle["factor_refs"]) == 9
    # New Alpha fields can be written only into the copied Provider.
    copied = output / "inputs/provider/features/sh600000/alpha_vwap.day.bin"
    copied.write_bytes(b"new-field")
    reference.verify_reference_unchanged(bundle["reference_reuse"])
    assert not (archive / "inputs/provider/features/sh600000/alpha_vwap.day.bin").exists()
    assert inventory(archive) == old_files


@pytest.mark.parametrize(
    "change,code",
    [
        ({"scope": "subset200"}, "REFERENCE_FULL_SCOPE_ONLY"),
        ({"pin": "0" * 64}, "REFERENCE_RESULT_PIN"),
        ({"pin": None}, "REFERENCE_RESULT_PIN_REQUIRED"),
        (
            {
                "segments": {
                    "train": ["2024-01-02", "2024-01-03"],
                    "valid": ["2024-01-08", "2024-01-09"],
                    "test": ["2024-01-11", "2024-01-12"],
                }
            },
            "REFERENCE_DECISION_SEGMENTS",
        ),
        ({"factors": ["momentum20"]}, "REFERENCE_ORDERED_NINE_FACTORS"),
        ({"manifest": "0" * 64}, "REFERENCE_DATASET_BINDING"),
    ],
)
def test_reference_rejects_unpinned_or_different_contract(reference_archive, change, code):
    _, archive, spec, _, pins = reference_archive
    modified = {
        **spec,
        "segments": change.get("segments", spec["segments"]),
        "factor_ids": change.get("factors", spec["factor_ids"]),
    }
    pins = {**pins, "manifest_sha256": change.get("manifest", pins["manifest_sha256"])}
    with pytest.raises(ValueError, match=code):
        reference.validate_reference(
            archive,
            change.get("pin", file_hash(archive / "result.json")),
            pins=pins,
            spec=modified,
            scope=change.get("scope", "full"),
        )


def test_reference_requires_current_shared_algorithm_source_bytes(reference_archive, monkeypatch):
    _, archive, spec, _, pins = reference_archive
    monkeypatch.setattr(legacy, "_sources", lambda: {"changed": "0" * 64})
    with pytest.raises(ValueError, match="REFERENCE_SHARED_ALGORITHM_SOURCE_PINS"):
        reference.validate_reference(
            archive, file_hash(archive / "result.json"), pins=pins, spec=spec, scope="full"
        )


def test_prepare_full_reference_never_invokes_legacy_factor_materializer(
    reference_archive, tmp_path, monkeypatch
):
    dataset, archive, spec, source, _ = reference_archive
    monkeypatch.setattr(data, "_runtime", lambda: {"python": "fixture", "qlib": "fixture"})
    monkeypatch.setattr(data, "_accepted_source", lambda root: source)

    def forbidden(*args, **kwargs):
        raise AssertionError("full legacy factors recalculated")

    monkeypatch.setattr(data.combinatorial_data, "load_combinatorial_bundle", forbidden)
    result = data.prepare_bundle(
        dataset_root=dataset,
        output=tmp_path / "reference-prep",
        spec=spec,
        source_revision="a" * 40,
        scope="full",
        feature_set="legacy9",
        reference_run=archive,
        reference_result_sha256=file_hash(archive / "result.json"),
    )
    assert result["reference_reuse"]["legacy_factor_computation_performed"] is False
    assert (tmp_path / "reference-prep/features/legacy9.parquet").read_bytes() == (
        archive / "inputs/factors.parquet"
    ).read_bytes()
    assert (
        data.verify_preparation(tmp_path / "reference-prep")["preparation_id"]
        == result["preparation_id"]
    )


def test_prepare_requires_reference_path_and_pin_together_before_runtime(tmp_path):
    with pytest.raises(ValueError, match="REFERENCE_PATH_AND_RESULT_PIN_REQUIRED_TOGETHER"):
        data.prepare_bundle(
            dataset_root=tmp_path,
            output=tmp_path / "new",
            spec={},
            source_revision="a" * 40,
            reference_run=tmp_path,
        )


def test_feature_parallelism_uses_public_preparation_only_init_without_numeric_env_changes(
    tmp_path,
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(data.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(library_factors, "NATIVE_SOURCES", {})
    monkeypatch.setattr(
        data, "import_module", lambda name: SimpleNamespace(init=lambda **kw: calls.append(kw))
    )
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "2")
    policy = data._initialize_feature_provider(tmp_path, ("legacy9", "native9", "alpha158"))
    assert len(calls) == 1
    assert calls[0] == {
        "provider_uri": str(tmp_path),
        "region": "cn",
        "kernels": 8,
        "expression_cache": None,
        "dataset_cache": None,
        "joblib_backend": "loky",
    }
    assert policy["scope"] == "FEATURE_PREPARATION_ONLY"
    assert policy["symbol_shard"] == 100 and policy["session_chunk"] == 64
    assert all(
        os.environ[name] == "2"
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    )
    data._initialize_feature_provider(tmp_path, ("legacy9",))
    assert len(calls) == 1


def test_reference_tampered_original_cannot_supply_copy(reference_archive, tmp_path):
    dataset, archive, spec, source, pins = reference_archive
    pin = file_hash(archive / "result.json")
    with (archive / "inputs/provider/features/sh600000/close.day.bin").open("ab") as stream:
        stream.write(b"changed")
    output = tmp_path / "new"
    output.mkdir()
    with pytest.raises(ValueError, match="RESULT_PHYSICAL_BYTES"):
        reference.load_reference_bundle(
            dataset_root=dataset,
            data=source,
            pins=pins,
            spec=spec,
            reference_run=archive,
            expected_result_sha256=pin,
            output=output,
        )
    assert not (output / "inputs").exists()


def test_reference_preparation_rejects_old_archive_destination_before_creating_directory(
    reference_archive,
    monkeypatch,
):
    dataset, archive, spec, _, _ = reference_archive
    monkeypatch.setattr(data, "_runtime", lambda: {"python": "fixture", "qlib": "fixture"})
    output = archive / "forbidden-preparation"
    with pytest.raises(ValueError, match="REFERENCE_DISJOINT_COPY"):
        data.prepare_bundle(
            dataset_root=dataset,
            output=output,
            spec=spec,
            source_revision="a" * 40,
            scope="full",
            feature_set="legacy9",
            reference_run=archive,
            reference_result_sha256=file_hash(archive / "result.json"),
        )
    assert not output.exists()
