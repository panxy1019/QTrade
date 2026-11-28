"""Checkpoint scheduling software proofs; fixtures are never source acceptance."""

# ruff: noqa: F811 -- imported pytest fixture is injected by parameter name.
from __future__ import annotations

import copy
from datetime import timedelta

import pytest
from test_unified_daily_service import setup  # noqa: F401

from qtrade.research import dynamic_pool as pool
from scripts import run_unified_daily_service as scheduler


@pytest.fixture
def checkpoint_case(setup):
    instance, config_path, clock = setup
    target = "2026-10-30"
    root = instance.root / "versions" / target
    contract = pool.build_contract(
        master_sha256="a" * 64, calendar_sha256="b" * 64,
        instruments=["sh.600000", "sh.600001", "sh.600002", "sh.600003", "sh.600004"],
        sessions=["2026-10-29", target], start="2026-10-29", end=target)
    scheduler.write_json(root / "contract.json", contract)
    scheduler.write_json(root / "extension-plan.json", {"catalog": {}})
    return instance, config_path, clock, root, contract, target


def commit(case, code):
    """Synthetic source headers plus a checkpoint placeholder, not accepted prices."""
    instance, _, clock, root, contract, target = case
    for basis, flag in (("raw", "3"), ("hfq", "1")):
        scheduler.write_json(root / "raw" / code / (basis + ".json"), {
            "request": {"code": code, "fields": pool.FIELDS, "start_date": contract["start"],
                        "end_date": target, "frequency": "d", "adjustflag": flag},
            "sdk_error_code": "0", "body_complete": True, "rows": [],
            "historical_available_at": None, "historical_pit_certified": False,
            "query_started_at": clock[0].isoformat(), "observed_at": clock[0].isoformat(),
            "transport_diagnostics": ""})
    output = root / ("benchmark" if code == "sh.510300" else "daily") / (code + ".parquet")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"SYNTHETIC_CHECKPOINT_PLACEHOLDER_NOT_ACCEPTED_PARQUET")
    scheduler.write_json(root / "symbol-attempts" / code / "001.json", {
        "code": code, "attempt": 1, "state": "SUCCEEDED", "source_policy": "FULL_HISTORY_PAIR",
        "source_rows": {"raw": 0, "hfq": 0}, "finished_at": clock[0].isoformat()})


def result(case, status="RETRY_REQUIRED", **changes):
    instance, _, _, root, contract, target = case
    checkpoint = instance.collection_checkpoint(target)
    assert checkpoint is not None
    return {"status": status, "target_day": target, "data_end": target,
            "dataset_id": contract["dataset_id"], "dataset_root": str(root.resolve()),
            "error_code": "VENDOR_QUERY_FAILED", "progress": {
                "completed": len(checkpoint["completed"]), "total": checkpoint["total"],
                "failed": checkpoint["failed"], "phase": "IN_PROGRESS"}, **changes}


def advance(case):
    case[2][0] += timedelta(seconds=3)


def test_three_partially_completed_batches_keep_errors_and_cumulative_events(checkpoint_case,
                                                                            monkeypatch):
    instance, _, _, root, _, target = checkpoint_case
    codes = iter(["sh.510300", "sh.600000", "sh.600001"])
    originals = []

    def child(day, phase):
        assert day == target and phase == "COLLECT"
        commit(checkpoint_case, next(codes))
        number = len(originals) + 1
        path = root / "symbol-attempts" / "sh.600004" / f"{number:03d}.json"
        # Three separate failures remain present; total successes also grow.
        scheduler.write_json(path, {"code": "sh.600004", "attempt": number, "state": "FAILED"})
        originals.append((path, path.read_bytes()))
        return result(checkpoint_case)

    monkeypatch.setattr(instance, "child", child)
    for _ in range(3):
        actual = instance.cycle()
        assert actual["state"] == "RETRY_WAIT"
        assert actual["consecutive_failures"] == 0
        assert actual["last_error"]["code"] == "VENDOR_QUERY_FAILED"
        assert actual["last_error"]["physical_symbol_progress"] is True
        advance(checkpoint_case)
    record = instance.state["targets"][target]
    assert record["failure_events_since_progress_fix"] == 3
    assert record["partial_progress_events_since_progress_fix"] == 3
    assert record["failure_events_since_progress_fix_started_at"].startswith("2026-11-02T10:00:00")
    assert record["symbol_checkpoint"]["completed"] == 3
    assert all(path.read_bytes() == raw for path, raw in originals)
    assert instance.current is None
    assert not (instance.public / "current.json").exists()


def test_three_failures_without_new_success_still_block(checkpoint_case, monkeypatch):
    instance, _, _, _, _, target = checkpoint_case
    monkeypatch.setattr(instance, "child", lambda *args: result(checkpoint_case))
    for expected in (1, 2, 3):
        actual = instance.cycle()
        assert actual["consecutive_failures"] == expected
        advance(checkpoint_case)
    assert actual["state"] == "BLOCKED"
    assert instance.state["targets"][target]["failure_events_since_progress_fix"] == 3
    assert instance.state["targets"][target].get(
        "partial_progress_events_since_progress_fix") is None


@pytest.mark.parametrize("field,value", [
    ("completed", 1), ("total", 1000000), ("failed", -1), ("completed", True),
])
def test_child_numbers_cannot_invent_or_extend_progress(checkpoint_case, monkeypatch, field, value):
    instance = checkpoint_case[0]

    def child(*args):
        response = result(checkpoint_case)
        response["progress"][field] = value
        return response

    monkeypatch.setattr(instance, "child", child)
    actual = instance.cycle()
    assert actual["state"] == "RETRY_WAIT"
    assert actual["consecutive_failures"] == 1
    assert actual["last_error"]["code"] == "SERVICE_CHECKPOINT_CHILD_PROGRESS_MISMATCH"
    assert actual["last_error"]["physical_symbol_progress"] is False


@pytest.mark.parametrize("field", ["target_day", "data_end", "dataset_id", "dataset_root"])
def test_checkpoint_cannot_be_credited_to_another_target_or_dataset(checkpoint_case, monkeypatch,
                                                                 field):
    instance = checkpoint_case[0]

    def child(*args):
        commit(checkpoint_case, "sh.510300")
        return result(checkpoint_case, **{field: "OTHER_TARGET_OR_DATASET"})

    monkeypatch.setattr(instance, "child", child)
    actual = instance.cycle()
    assert actual["consecutive_failures"] == 1
    assert actual["last_error"]["code"] == "SERVICE_CHECKPOINT_CHILD_PROGRESS_MISMATCH"


@pytest.mark.parametrize("missing", ["raw", "hfq", "parquet"])
def test_receipt_without_physical_source_or_materialization_never_resets_failure(
    checkpoint_case, monkeypatch, missing,
):
    instance, _, _, root, _, _ = checkpoint_case

    def child(*args):
        commit(checkpoint_case, "sh.510300")
        path = (root / "benchmark/sh.510300.parquet" if missing == "parquet" else
                root / "raw/sh.510300" / (missing + ".json"))
        path.unlink()
        return result(checkpoint_case)

    monkeypatch.setattr(instance, "child", child)
    actual = instance.cycle()
    assert actual["consecutive_failures"] == 1
    assert actual["last_error"]["physical_symbol_progress"] is False


def test_success_removal_or_contract_change_during_batch_never_counts(checkpoint_case, monkeypatch):
    instance, _, _, root, _, _ = checkpoint_case
    commit(checkpoint_case, "sh.510300")

    def child(*args):
        (root / "symbol-attempts/sh.510300/001.json").unlink()
        commit(checkpoint_case, "sh.600000")
        commit(checkpoint_case, "sh.600001")
        return result(checkpoint_case)

    monkeypatch.setattr(instance, "child", child)
    actual = instance.cycle()
    assert actual["consecutive_failures"] == 1
    assert actual["last_error"]["code"] == "SERVICE_CHECKPOINT_SUCCESS_REMOVED_OR_CHANGED"


def test_contract_total_cannot_expand_between_batches(checkpoint_case, monkeypatch):
    instance, _, _, root, contract, _ = checkpoint_case

    def child(*args):
        changed = copy.deepcopy(contract)
        changed["instruments"].append("sh.600005")
        changed["dataset_id"] = pool.digest({key: value for key, value in changed.items()
                                           if key != "dataset_id"})
        scheduler.write_json(root / "contract.json", changed)
        return result(checkpoint_case)

    monkeypatch.setattr(instance, "child", child)
    actual = instance.cycle()
    assert actual["last_error"]["code"] == "SERVICE_CHECKPOINT_CONTRACT_CHANGED"
    assert actual["consecutive_failures"] == 1


def test_persisted_checkpoint_prevents_regression_before_a_new_child(checkpoint_case, monkeypatch):
    instance, _, _, root, _, target = checkpoint_case

    def child(*args):
        commit(checkpoint_case, "sh.510300")
        return result(checkpoint_case)

    monkeypatch.setattr(instance, "child", child)
    assert instance.cycle()["consecutive_failures"] == 0
    advance(checkpoint_case)
    path = root / "symbol-attempts/sh.510300/001.json"
    changed = scheduler.read_json(path)
    changed["finished_at"] = "2026-11-02T10:00:01+00:00"
    scheduler.write_json(path, changed)
    monkeypatch.setattr(instance, "child", lambda *args: pytest.fail("regressed child launched"))
    actual = instance.cycle()
    assert actual["last_error"]["code"] == "SERVICE_CHECKPOINT_PERSISTED_REGRESSION"
    assert actual["consecutive_failures"] == 1
    assert instance.state["targets"][target]["failure_events_since_progress_fix"] == 2


def test_restart_preserves_scoped_counts_and_progress_identity(checkpoint_case, monkeypatch):
    instance, _, clock, _, _, target = checkpoint_case

    def child(*args):
        commit(checkpoint_case, "sh.510300")
        return result(checkpoint_case)

    monkeypatch.setattr(instance, "child", child)
    instance.cycle()
    advance(checkpoint_case)
    resumed = scheduler.Service(instance.root, instance.runtime, instance.config,
                                clock=lambda: clock[0])
    monkeypatch.setattr(resumed, "child", lambda *args: result(checkpoint_case))
    actual = resumed.cycle()
    assert actual["consecutive_failures"] == 1
    assert actual["failure_events_since_progress_fix"] == 2
    assert resumed.state["targets"][target]["partial_progress_events_since_progress_fix"] == 1


def test_already_blocked_legacy_target_never_auto_unlocks_or_fabricates_old_total(
    checkpoint_case, monkeypatch,
):
    instance, _, _, _, _, target = checkpoint_case
    instance.state["targets"][target] = {"blocked": True, "failures": 3}
    monkeypatch.setattr(instance, "child", lambda *args: pytest.fail("blocked child launched"))
    actual = instance.cycle()
    assert actual["state"] == "BLOCKED"
    assert actual["consecutive_failures"] == 3
    assert actual["failure_events_since_progress_fix"] is None


@pytest.mark.parametrize("phase,status,error", [
    ("AUDIT", "RETRY_REQUIRED", "SERVICE_AUDITOR_DID_NOT_QUALIFY"),
    ("COLLECT", "BLOCKED", "VENDOR_QUERY_FAILED"),
])
def test_physical_growth_does_not_override_auditor_or_explicit_core_block(
    checkpoint_case, monkeypatch, phase, status, error,
):
    instance, _, _, _, _, target = checkpoint_case
    instance.state["targets"][target] = {"phase": phase}

    def child(*args):
        commit(checkpoint_case, "sh.510300")
        return result(checkpoint_case, status)

    monkeypatch.setattr(instance, "child", child)
    actual = instance.cycle()
    assert actual["consecutive_failures"] == 1
    assert actual["last_error"]["code"] == error
    assert actual["last_error"]["physical_symbol_progress"] is False
    assert instance.current is None


def test_count_changes_alone_never_publish_or_bypass_seal_and_audit(checkpoint_case, monkeypatch):
    instance, _, _, _, contract, _ = checkpoint_case

    def child(*args):
        for code in ["sh.510300", *contract["instruments"]]:
            commit(checkpoint_case, code)
        return result(checkpoint_case, "IN_PROGRESS")

    monkeypatch.setattr(instance, "child", child)
    actual = instance.cycle()
    assert actual["state"] == "RUNNING"
    assert actual["last_qualified_day"] is None
    assert instance.current is None
    assert not (instance.public / "current.json").exists()


def test_changing_display_phase_cannot_hide_a_stagnant_physical_checkpoint(checkpoint_case,
                                                                         monkeypatch):
    instance = checkpoint_case[0]
    phase = []

    def child(*args):
        response = result(checkpoint_case, "IN_PROGRESS")
        phase.append(len(phase))
        response["progress"]["phase"] = "UNTRUSTED_CHANGED_DISPLAY_" + str(len(phase))
        return response

    monkeypatch.setattr(instance, "child", child)
    for _ in range(4):
        actual = instance.cycle()
    assert actual["state"] == "BLOCKED"
    assert actual["last_error"]["code"] == "SERVICE_NO_PROGRESS_LIMIT"
