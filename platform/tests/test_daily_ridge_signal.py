"""Real factor arithmetic with labelled model/READY protocol doubles; no account."""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pandas as pd
import pytest

from qtrade.research import daily_ridge_signal as bridge
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import builtin_definitions, evaluate_builtin, factor_ref
from qtrade.research.workflow import canonical, digest

_PINNED_MODEL = bridge._pinned_model


@pytest.fixture
def case(tmp_path, monkeypatch):
    """Frozen small scope and actual source-bound builtins; READY/model are doubles."""
    symbols = ["SH600000", "SH600010", "SH600011"]
    days = pd.bdate_range(end="2026-10-28", periods=21).strftime("%Y-%m-%d").tolist()
    definitions = list(builtin_definitions(
        source_revision="b" * 40, price_basis="SYNTHETIC_UNADJUSTED"))
    definitions = [definitions[1], definitions[3]]  # short reversal and cross-sectional composite.
    clocks = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    rows = {symbol: {day: {"close": str(10 + n + (i + 1) * (n + 1) / 100),
                           "available_at": clocks, "observed_at": clocks}
                    for i, day in enumerate(days)} for n, symbol in enumerate(symbols)}
    version, model, parent = (tmp_path / folder for folder in ("version", "model", "parent"))
    for path in (version, model, parent):
        path.mkdir()
    parent_spec = {"request": {"instruments": symbols}}
    (parent / "specification.json").write_bytes(canonical(parent_spec))
    parent_manifest = {"specification": {"sha256": file_hash(parent / "specification.json"),
                                         "bytes": (parent / "specification.json").stat().st_size}}
    (parent / "manifest.json").write_bytes(canonical(parent_manifest))
    (model / "manifest.json").write_bytes(b"MODEL_PROTOCOL_DOUBLE")
    spec = {"experiment_id": "frozen-protocol-double", "parent": {"root": str(parent),
        "manifest_sha256": file_hash(parent / "manifest.json"),
        "specification_sha256": digest(parent_spec)}, "factor_definitions": definitions,
        "ordered_factor_refs": [factor_ref(value) for value in definitions],
        "segments": [{"name": "train", "end": "2025-12-31"},
                     {"name": "valid", "end": "2026-08-31"},
                     {"name": "test", "end": "2026-10-23"}]}
    names = [f"stocks/{symbol[2:]}/daily.parquet" for symbol in symbols]
    names += ["provider/calendars/day.txt", "provider/instruments/workflow_supported.txt"]
    for name in names:
        path = version / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"READY_PROTOCOL_DOUBLE_PHYSICAL_INPUT")
    files = {name: file_hash(version / name) for name in names}
    binding = {"actual_end": days[-1], "data_version_id": "a" * 64}
    dataset = {"data_binding": binding, "calendar": days, "rows": rows,
        "intervals": {symbol: [(days[0], days[-1])] for symbol in symbols},
        "version_manifest": {"files": files}}
    calls, predictions = [], []

    def read(*args, **kwargs):
        calls.append((args, kwargs))
        return deepcopy(dataset)

    def predict(**kwargs):
        frame = kwargs["features"]
        predictions.append(kwargs)
        return {"score": pd.Series([0.25] * len(frame), index=frame.index),
                "lineage": {"scope": "PREDICTOR_PROTOCOL_DOUBLE_NOT_NATIVE_EVIDENCE",
                            "pickle_loaded": False, "model_fit_performed": False}}

    monkeypatch.setattr(bridge, "_pinned_model", lambda *args: ({}, deepcopy(spec)))
    monkeypatch.setattr(bridge, "ready_dataset", lambda *args: deepcopy(binding))
    monkeypatch.setattr(bridge, "_admission", lambda *args: {"version": {"admitted_at": clocks}})
    monkeypatch.setattr(bridge.daily, "_read_dataset", read)
    monkeypatch.setattr(bridge.forecast, "predict_frozen_ridge", predict)
    return SimpleNamespace(symbols=symbols, definitions=definitions, days=days, dataset=dataset,
        spec=spec, model=model, parent=parent, version=version, binding=binding,
        output=tmp_path / "receipt", database=tmp_path / "read-only.sqlite",
        calls=calls, predictions=predictions)


def run(case, **changes):
    return bridge.run_daily_ridge_signal(**{"model_root": case.model,
        "model_manifest_sha256": file_hash(case.model / "manifest.json"),
        "model_specification_sha256": "c" * 64, "version_root": case.version,
        "data_database": case.database, "output_root": case.output,
        "source_revision": "d" * 40, **changes})


def test_each_factor_retains_its_own_scope_before_join(case, monkeypatch):
    missing = case.symbols[-1]
    del case.dataset["rows"][missing][case.days[0]]
    seen = []

    def compute(definition, histories):
        seen.append((definition["alias"], sorted(histories)))
        return evaluate_builtin(definition, histories)

    monkeypatch.setattr(bridge, "evaluate_builtin", compute)
    frame, ledger, clocks = bridge.collect_features(case.dataset, case.definitions,
                                                   case.symbols, datetime.now(UTC))
    assert seen == [("reversal5", case.symbols), ("multifactor_equal_rank", case.symbols[:2])]
    assert frame.index.get_level_values("instrument").tolist() == case.symbols[:2]
    assert frame.dtypes.tolist() == ["float64", "float64"]
    assert ledger[0]["excluded"] == []
    assert ledger[1]["excluded"][0]["reason"] == "INCOMPLETE_POSITIVE_CLOSE_GRID"
    histories = {symbol: tuple(Decimal(case.dataset["rows"][symbol][day]["close"])
                              for day in case.days[-6:]) for symbol in case.symbols}
    expected = evaluate_builtin(case.definitions[0], histories)
    assert frame.iloc[0, 0] == float(expected[case.symbols[0]])
    assert clocks[missing][0]["observed_at"] is None


def test_receipt_uses_no_labels_and_frozen_predictor_no_account(case):
    before = (case.model / "manifest.json").read_bytes()
    result = run(case)
    assert result["state"] == "SCORED" and len(result["rows"]) == 3
    assert case.calls[0][1]["label_horizon"] == 0
    assert case.calls[0][0][2] == case.symbols
    assert case.predictions[0]["ordered_factor_refs"] == case.spec["ordered_factor_refs"]
    assert case.predictions[0]["model_manifest_sha256"] == file_hash(case.model / "manifest.json")
    assert result["paper_admission"] is False and result["portfolio_or_target_created"] is False
    assert result["new_model_or_processor_fit"] is False and result["new_labels_read"] is False
    assert result["session"] == "2026-10-28"
    assert "STALE_VERSION_NOT_FORWARD_ADMISSION" in result["limitations"][0]
    assert (case.model / "manifest.json").read_bytes() == before
    assert json.loads((case.output / "receipt.json").read_bytes()) == result
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        run(case)


@pytest.mark.parametrize("bad", [None, "2100-01-01T00:00:00+00:00"])
def test_unknown_or_late_clock_produces_no_signal_without_empty_predict(case, bad):
    for rows in case.dataset["rows"].values():
        rows[case.days[-1]]["observed_at"] = bad
    result = run(case)
    assert result["state"] == "NO_SIGNAL" and result["rows"] == []
    assert case.predictions == [] and result["forecast_lineage"] is None
    assert all(len(row["excluded"]) == 3 for row in result["factor_admission"])


def test_training_or_already_researched_day_rejected_before_data_read(case):
    case.spec["segments"][-1]["end"] = "2026-10-28"
    with pytest.raises(ValueError, match="NEW_POST_RESEARCH_SESSION_REQUIRED"):
        run(case)
    assert case.calls == [] and not case.output.exists()


def test_ready_not_known_at_actual_computation_is_rejected(case, monkeypatch):
    monkeypatch.setattr(bridge, "_admission", lambda *args: {
        "version": {"admitted_at": "2100-01-01T00:00:00+00:00"}})
    with pytest.raises(ValueError, match="READY_NOT_YET_KNOWN"):
        run(case)
    assert case.calls == []


def test_bound_parent_bytes_and_input_files_cannot_change(case):
    path = case.parent / "specification.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="PINNED_ARTIFACT_BYTES_CHANGED"):
        run(case)
    assert case.calls == []


def test_changed_physical_daily_input_refuses_receipt(case):
    (case.version / "stocks/600000/daily.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="INPUT_CHANGED"):
        run(case)
    assert not case.output.exists()


def test_insufficient_warmup_excludes_long_factors_without_filling(case):
    case.dataset["calendar"] = case.days[-6:]
    result = run(case)
    assert result["state"] == "NO_SIGNAL"
    assert case.predictions == []
    assert result["factor_admission"][0]["excluded"] == []
    assert {row["reason"] for row in result["factor_admission"][1]["excluded"]} == {
        "INSUFFICIENT_COMMON_CALENDAR_WARMUP"}


def test_no_clock_day_scope_override_in_public_signature():
    import inspect

    assert set(inspect.signature(bridge.run_daily_ridge_signal).parameters) == {
        "model_root", "model_specification_sha256", "model_manifest_sha256", "version_root",
        "data_database", "output_root", "source_revision", "knowledge_policy"}


def test_model_pin_is_checked_before_verifier_and_against_replayed_manifest(tmp_path, monkeypatch):
    root = tmp_path / "model"
    root.mkdir()
    spec = {"identity": "MODEL_PROTOCOL_DOUBLE"}
    (root / "specification.json").write_bytes(canonical(spec))
    entry = {"path": "specification.json", "sha256": file_hash(root / "specification.json"),
             "bytes": (root / "specification.json").stat().st_size}
    manifest = {"files": [entry]}
    (root / "manifest.json").write_bytes(canonical(manifest))
    calls = []

    def verify(path, **kwargs):
        calls.append((path, kwargs))
        return deepcopy(manifest)

    monkeypatch.setattr(bridge, "verify_model_archive", verify)
    with pytest.raises(ValueError, match="PINNED_ARTIFACT_BYTES_CHANGED"):
        _PINNED_MODEL(root, "c" * 64, "0" * 64)
    assert calls == []
    assert _PINNED_MODEL(root, "c" * 64, file_hash(root / "manifest.json")) == (manifest, spec)
    assert calls == [(root, {"specification_sha256": "c" * 64})]
    monkeypatch.setattr(bridge, "verify_model_archive", lambda *args, **kwargs: {"changed": True})
    with pytest.raises(ValueError, match="MODEL_CHANGED"):
        _PINNED_MODEL(root, "c" * 64, file_hash(root / "manifest.json"))


def system_observation(case, monkeypatch):
    case.binding.update(ready_event_id="e" * 64, manifest_sha256="f" * 64)
    case.dataset["data_binding"] = deepcopy(case.binding)
    admission = {"version": {"admitted_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
        "manifest_sha256": "f" * 64, "actual_end": "2026-10-28"},
        "event": {"event_id": "e" * 64}}
    monkeypatch.setattr(bridge, "_admission", lambda *args: deepcopy(admission))
    for rows in case.dataset["rows"].values():
        for row in rows.values():
            row.update(available_at=None, observed_at=None)
    return admission


def test_explicit_ready_observation_keeps_unknown_row_clocks_and_scores(case, monkeypatch):
    system_observation(case, monkeypatch)
    result = run(case, knowledge_policy=bridge.READY_OBSERVED)
    assert result["schema_version"] == "qtrade.daily-ridge-signal.v2"
    assert result["state"] == "SCORED" and len(result["rows"]) == 3
    assert result["knowledge_policy"] == bridge.READY_OBSERVED
    assert result["source_row_publication_clocks_certified"] is False
    assert all(row["available_at"] is None and row["observed_at"] is None
               for clocks in result["dependency_clocks"].values() for row in clocks)
    assert all(row["knowledge_evidence"] == bridge.READY_OBSERVED
               for row in result["factor_admission"])
    assert result["paper_admission"] is False


def test_ready_observation_rejects_declared_future_clock_even_with_unknown_other_rows(
    case, monkeypatch,
):
    system_observation(case, monkeypatch)
    for rows in case.dataset["rows"].values():
        rows[case.days[-1]]["observed_at"] = "2100-01-01T00:00:00+00:00"
    result = run(case, knowledge_policy=bridge.READY_OBSERVED)
    assert result["state"] == "NO_SIGNAL" and not case.predictions
    assert all({row["reason"] for row in ledger["excluded"]} == {
        "DEPENDENCY_NOT_KNOWN_AT_DECISION"} for ledger in result["factor_admission"])


@pytest.mark.parametrize("field", ["event_id", "manifest_sha256", "actual_end"])
def test_system_observation_requires_exact_ready_binding(case, monkeypatch, field):
    admission = system_observation(case, monkeypatch)
    admission["event" if field == "event_id" else "version"][field] = "different"
    with pytest.raises(ValueError, match="SYSTEM_KNOWLEDGE_READY_BINDING"):
        run(case, knowledge_policy=bridge.READY_OBSERVED)
    assert case.calls == []
