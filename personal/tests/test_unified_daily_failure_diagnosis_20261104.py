"""Synthetic failure evidence proves read-only diagnosis, not vendor recovery."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scripts import diagnose_unified_daily_failure_20261104 as diagnosis


def write(root: Path, name: str, value: dict) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    root = tmp_path / "daily-service"
    target, version = "2026-11-03", "versions/2026-11-03"
    config = {"max_attempts_per_symbol": 3, "max_consecutive_failures": 3}
    state = {"targets": {target: {"failures": 3, "attempts": 9, "blocked": True}},
             "active_attempt": None, "progress": {"completed": 1, "total": 2},
             "last_attempt_id": "c" * 32, "recovery_windows": [{"recovery_id": "old-v1"}]}
    write(root, "config.json", config)
    write(root, "schedule/state.json", state)
    write(root, "public/health.json", {"state": "BLOCKED", "target_day": target,
                                       "progress": state["progress"]})
    write(root, "public/current.json", {"data_end": "2026-11-02"})
    write(root, version + "/contract.json", {"instruments": ["sh.600001"], "end": target})
    write(root, version + "/symbol-attempts/sh.510300/001.json",
          {"code": "sh.510300", "attempt": 1, "state": "SUCCEEDED"})
    for number, (identifier, query_id) in enumerate(zip("abc", "def", strict=True), 1):
        failure = {"code": "sh.600001", "attempt": number, "state": "FAILED",
                   "error_code": "VENDOR_QUERY_FAILED", "error_type": "VendorQueryError"}
        write(root, f"{version}/symbol-attempts/sh.600001/{number:03d}.json", failure)
        prefix = f"{version}/candidates/sh.600001/{number:03d}/overlap/attempts/" + query_id * 32
        request = {"code": "sh.600001", "adjustflag": "1", "frequency": "d",
                   "start_date": "2026-01-01", "end_date": target, "fields": "date,code,close"}
        write(root, prefix + ".receipt.json", {"attempt_id": query_id * 32, "state": "FAILED",
              "request": request, "error_type": "VendorQueryError", "vendor_code": "10001001"})
        write(root, prefix + ".request.json", {"attempt_id": query_id * 32, "request": request})
        write(root, prefix + ".capture.json", {"attempt_id": query_id * 32, "request": request,
              "sdk_error_code": "10001001", "body_complete": False, "rows": [],
              "transport_diagnostics": "socket timeout password=NEVER_ECHO_TEST_SECRET"})
        folder = "attempts/" + identifier * 32
        write(root, folder + "/request.json", {"attempt_id": identifier * 32, "target_day": target,
              "phase": "COLLECT", "started_at": f"2026-11-04T07:0{number}:00+00:00"})
        write(root, folder + "/result.json", {"status": "RETRY_REQUIRED", "target_day": target,
              "error_code": "VENDOR_QUERY_FAILED", "batch_attempts": [failure],
              "progress": {"completed": 1, "total": 2}})
        write(root, folder + "/outcome.json", {"status": "COMPLETED", "returncode": 0})
    return root, target


def hashes(root):
    return {str(path.relative_to(root)): diagnosis.file_pin(path)
            for path in root.rglob("*.json")}


def test_three_actual_query_receipts_and_success_checkpoint_remain_immutable(case, monkeypatch):
    import socket
    import sqlite3

    root, target = case
    before = hashes(root)
    monkeypatch.setattr(socket, "socket", lambda *a, **k: pytest.fail("network opened"))
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: pytest.fail("SQLite opened"))
    actual = diagnosis.diagnose(root, target)
    assert hashes(root) == before
    assert actual["current_data_end"] == "2026-11-02"
    assert actual["checkpoint_counts"]["completed"] == 1
    assert actual["checkpoint_counts"]["failed"] == 1
    assert actual["checkpoint_counts"]["receipt_status"] == "BLOCKED"
    assert len(actual["last_three_failed_service_attempts"]) == 3
    assert actual["observed_sdk_error_codes"] == ["10001001"]
    assert actual["vendor_code_meaning"] is None
    assert actual["data_quality_accepted"] is False
    assert actual["financial_metrics"] is None
    assert actual["vendor_login_count"] == actual["vendor_query_count"] == 0
    assert actual["semantic_state_stable_during_read"] is True
    assert "NEVER_ECHO_TEST_SECRET" not in json.dumps(actual)
    assert actual["last_three_failed_service_attempts"][0]["symbol_failures"][0]["queries"][0][
        "transport"]["timeout_observed"] is True


@pytest.mark.parametrize("damage", ["capture_request", "missing_receipt", "native_failure"])
def test_mismatched_or_missing_failure_evidence_is_never_invented(case, damage):
    root, target = case
    prefix = "versions/2026-11-03/candidates/sh.600001/001/overlap/attempts/" + "d" * 32
    if damage == "missing_receipt":
        (root / (prefix + ".receipt.json")).unlink()
    elif damage == "capture_request":
        path = root / (prefix + ".capture.json")
        value = json.loads(path.read_bytes())
        value["request"]["code"] = "sh.600002"
        path.write_text(json.dumps(value))
    else:
        path = root / "attempts" / ("a" * 32) / "result.json"
        value = json.loads(path.read_bytes())
        value["batch_attempts"][0]["error_type"] = "OtherError"
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="BINDING|WITHOUT_ORIGINAL"):
        diagnosis.diagnose(root, target)


def test_scheduler_window_does_not_reset_per_symbol_attempt_budget(case):
    root, target = case
    path = root / "schedule/state.json"
    state = json.loads(path.read_bytes())
    state["targets"][target].update(blocked=False, failures=0)
    state["recovery_windows"].append({"recovery_id": "new-window-does-not-reset-symbol"})
    path.write_text(json.dumps(state))
    actual = diagnosis.diagnose(root, target)
    assert actual["target_state"]["blocked"] is False
    assert actual["checkpoint_counts"]["failed"] == 1
    assert actual["checkpoint_counts"]["pending"] == 0


def test_frozen_raw3_hfq1_contract_rejects_qfq2(case):
    root, target = case
    prefix = "versions/2026-11-03/candidates/sh.600001/001/overlap/attempts/" + "d" * 32
    for suffix in (".request.json", ".receipt.json", ".capture.json"):
        path = root / (prefix + suffix)
        value = json.loads(path.read_bytes())
        value["request"]["adjustflag"] = "2"
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="QUERY_SYMBOL_BASIS"):
        diagnosis.diagnose(root, target)


def test_cli_new_external_output_and_database_suffix_guard(case, tmp_path):
    root, target = case
    with pytest.raises(ValueError, match="FILE_KIND"):
        diagnosis.file_pin(root / "private.sqlite")
    before = copy.deepcopy(hashes(root))
    output = tmp_path / "new-diagnosis.json"
    args = ["--service-root", str(root), "--target-day", target, "--output", str(output)]
    assert diagnosis.main(args) == 0
    with pytest.raises(ValueError, match="NEW_EXTERNAL_OUTPUT"):
        diagnosis.main(args)
    with pytest.raises(ValueError, match="NEW_EXTERNAL_OUTPUT"):
        diagnosis.main([*args[:-1], str(root / "forbidden.json")])
    assert hashes(root) == before


def test_pid_start_binding_never_adopts_reused_pid(case, monkeypatch):
    root, target = case
    monkeypatch.setattr(diagnosis, "process_identity", lambda pid: {
        "pid": pid, "state": "S", "ppid": 1, "start": "different"})
    with pytest.raises(ValueError, match="EXACT_DATA_OWNER_CHANGED"):
        diagnosis.diagnose(root, target, owner_pid=2518866, owner_start="1080295445")
