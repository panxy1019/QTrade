import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

"""Owner admission failures must leave genuine terminal evidence before any DATA use."""

import copy
import hashlib
import json
import signal
import sys
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from scripts import recover_unified_daily_continuation_20261107 as recovery
from scripts import recover_unified_daily_nov6_20261106 as consumed

NOW = datetime(2026, 11, 7, 9, tzinfo=UTC)


def read(path):
    return json.loads(path.read_bytes())


def test_consumed_operator_reproduces_original_gap_without_remote_access(tmp_path, monkeypatch):
    monkeypatch.setattr(consumed, "CASE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["consumed-operator", "--owner", "a" * 64])
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setattr(consumed, "dependencies", lambda: (_ for _ in ()).throw(ImportError()))
    with pytest.raises(ImportError):
        consumed.main()
    assert not (tmp_path / "owner-result.json").exists()
    assert not (tmp_path / "owner-failure.json").exists()


@pytest.mark.parametrize(
    "error",
    [
        ImportError("private dependency detail"),
        ValueError("FROZEN_SOURCE_CHANGED"),
        KeyError("private configuration detail"),
    ],
)
def test_bootstrap_failure_has_terminal_without_dependency_or_data_writes(
    tmp_path, monkeypatch, error
):
    case = tmp_path / "new-case"
    monkeypatch.setattr(recovery, "CASE", case)
    monkeypatch.setattr(recovery, "load_runtime", lambda: (_ for _ in ()).throw(error))
    with pytest.raises(type(error)):
        recovery.main(["--owner", "a" * 64])
    assert read(case / "owner-result.json")["state"] == "OWNER_ADMISSION_FAILED"
    failure = read(case / "owner-failure.json")
    assert failure["type"] == type(error).__name__
    assert "private" not in (case / "owner-failure.json").read_text()
    assert not (case / "owner-admitted.json").exists()
    assert len(list((case / "owner-attempts").glob("*/result.json"))) == 1


def test_expired_owner_deadline_is_receipted_before_service_creation(tmp_path, monkeypatch):
    case = tmp_path / "new-case"
    case.mkdir()
    monkeypatch.setattr(recovery, "CASE", case)
    monkeypatch.setattr(recovery, "load_runtime", lambda: object())
    monkeypatch.setattr(recovery, "checked_plan", lambda *_: {"operator_sha256": "source-pin"})
    monkeypatch.setattr(recovery, "utcnow", lambda: NOW)
    (case / "window.json").write_text(
        json.dumps({"deadline_at": (NOW - timedelta(seconds=1)).isoformat()})
    )
    with pytest.raises(ValueError, match="DEADLINE_EXPIRED"):
        recovery.main(["--owner", "b" * 64])
    assert read(case / "owner-failure.json")["code"] == "DEADLINE_EXPIRED"
    assert read(case / "owner-result.json")["state"] == "OWNER_ADMISSION_FAILED"
    assert not (case / "owner-admitted.json").exists()


def test_invalid_owner_plan_is_inside_terminal_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "CASE", tmp_path)
    monkeypatch.setattr(recovery, "load_runtime", lambda: object())
    with pytest.raises(ValueError, match="EXACT_PLAN_REQUIRED"):
        recovery.main(["--owner", "not-a-pin"])
    assert read(tmp_path / "owner-failure.json")["code"] == "EXACT_PLAN_REQUIRED"


def test_owner_argument_parsing_failure_is_also_receipted(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "CASE", tmp_path)
    with pytest.raises(SystemExit):
        recovery.main(["--owner"])
    assert read(tmp_path / "owner-failure.json")["type"] == "SystemExit"
    assert read(tmp_path / "owner-result.json")["state"] == "OWNER_ADMISSION_FAILED"


def test_second_boot_preserves_first_terminal_and_keeps_own_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "CASE", tmp_path)
    monkeypatch.setattr(
        recovery, "load_runtime", lambda: (_ for _ in ()).throw(ImportError("first"))
    )
    with pytest.raises(ImportError):
        recovery.main(["--owner", "a" * 64])
    first_result = (tmp_path / "owner-result.json").read_bytes()
    first_failure = (tmp_path / "owner-failure.json").read_bytes()
    with pytest.raises(ValueError, match="OWNER_ALREADY_STARTED"):
        recovery.main(["--owner", "a" * 64])
    assert (tmp_path / "owner-result.json").read_bytes() == first_result
    assert (tmp_path / "owner-failure.json").read_bytes() == first_failure
    results = [read(p) for p in (tmp_path / "owner-attempts").glob("*/result.json")]
    assert len(results) == 2


def test_partial_transition_preserves_old_counters_windows_and_progress():
    state = {
        "attempt_total": 2465,
        "active_attempt": None,
        "progress": {"completed": 2674},
        "targets": {
            "2026-11-05": {"completed_at": "original"},
            recovery.TARGET: {
                "attempts": 378,
                "failures": 0,
                "blocked": False,
                "failure_events_since_progress_fix": 32,
                "symbol_checkpoint": {"completed": 2674},
            },
        },
        "recovery_windows": [{"recovery_id": "old-p03"}],
    }
    saved = copy.deepcopy(state)
    proof = {
        "completed_utc": NOW.isoformat(),
        "state": "SOURCE_AVAILABLE_ONE_EXACT_METADATA_QUERY",
        "data_state_unchanged": True,
        "recovery_started": False,
        "rows": [{"exit_code": 0, "sdk": {"query_code": "0", "exact_symbol": True}}],
    }
    result, window = recovery.transition(state, proof, NOW, "a" * 64)
    assert state == saved
    assert result["attempt_total"] == 2465 and result["progress"] == saved["progress"]
    assert result["targets"][recovery.TARGET]["attempts"] == 378
    assert result["targets"][recovery.TARGET]["failure_events_since_progress_fix"] == 32
    assert result["targets"]["2026-11-05"] == saved["targets"]["2026-11-05"]
    assert result["recovery_windows"][:-1] == saved["recovery_windows"]
    assert window["previous_target_state"] == saved["targets"][recovery.TARGET]
    assert window["maximum_runtime_seconds"] == 21600
    with pytest.raises(ValueError, match="ONE_SHOT_WINDOW_ALREADY_OPEN"):
        recovery.transition(result, proof, NOW, "a" * 64)


def test_unknown_active_or_changed_partial_cannot_open_window():
    for change in ({"active_attempt": {"unknown": True}}, {"attempt_total": 2466}):
        state = {"attempt_total": 2465, "active_attempt": None, "targets": {}, **change}
        with pytest.raises(ValueError, match="EXACT_STOPPED_PARTIAL_STATE_REQUIRED"):
            recovery.transition(state, {}, NOW, "a" * 64)


def test_deadline_reserves_full_collect_or_audit_and_never_switches_target():
    assert recovery.next_action("2026-11-05", {}, 630) == "DEADLINE_GUARD_STOP"
    assert recovery.next_action("2026-11-05", {"phase": "AUDIT"}, 3630) == "DEADLINE_GUARD_STOP"
    assert recovery.next_action("2026-11-06", {}, 20000) == "NOV6_QUALIFIED_PUBLISHED"
    with pytest.raises(ValueError, match="HEAD_OUTSIDE_APPROVED_WINDOW"):
        recovery.next_action("2026-11-09", {}, 20000)


def test_interrupt_before_admission_has_terminal(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "CASE", tmp_path)
    monkeypatch.setattr(
        recovery, "load_runtime", lambda: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    with pytest.raises(KeyboardInterrupt):
        recovery.main(["--owner", "a" * 64])
    assert read(tmp_path / "owner-failure.json")["type"] == "KeyboardInterrupt"
    assert read(tmp_path / "owner-result.json")["admitted"] is False


def test_successful_admitted_owner_has_terminal_without_failure(tmp_path):
    with recovery.owner_journal(tmp_path) as journal:
        journal.admitted = True
        journal.current_data_end = "2026-11-06"
        journal.state = "NOV6_QUALIFIED_PUBLISHED"
    result = read(tmp_path / "owner-result.json")
    assert result["state"] == "NOV6_QUALIFIED_PUBLISHED"
    assert result["current_data_end"] == "2026-11-06" and result["admitted"] is True
    assert result["automatic_restart"] is False and result["live_trading_enabled"] is False
    assert not (tmp_path / "owner-failure.json").exists()


def test_plan_guard_after_runtime_loading_is_receipted(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "CASE", tmp_path)
    monkeypatch.setattr(recovery, "load_runtime", lambda: object())
    monkeypatch.setattr(
        recovery, "checked_plan", lambda *_: (_ for _ in ()).throw(ValueError("SDK_BYTES_CHANGED"))
    )
    with pytest.raises(ValueError, match="SDK_BYTES_CHANGED"):
        recovery.main(["--owner", "c" * 64])
    assert read(tmp_path / "owner-failure.json")["code"] == "SDK_BYTES_CHANGED"
    assert read(tmp_path / "owner-result.json")["state"] == "OWNER_ADMISSION_FAILED"


def test_sigterm_during_dependency_loading_is_receipted_and_handler_restored(tmp_path, monkeypatch):
    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(recovery, "CASE", tmp_path)

    def interrupt():
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    monkeypatch.setattr(recovery, "load_runtime", interrupt)
    with pytest.raises(ValueError, match="OWNER_INTERRUPTED_DURING_ADMISSION"):
        recovery.main(["--owner", "a" * 64])
    assert read(tmp_path / "owner-failure.json")["code"] == "OWNER_INTERRUPTED_DURING_ADMISSION"
    assert read(tmp_path / "owner-result.json")["admitted"] is False
    assert signal.getsignal(signal.SIGTERM) is previous


def test_interrupt_after_boot_marker_commit_still_writes_primary_terminal(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "CASE", tmp_path)
    original_create = recovery.create

    def interrupted_create(path, value):
        original_create(path, value)
        if path == tmp_path / "owner-started.json":
            raise ValueError("INTERRUPTED_AFTER_ATOMIC_BOOT_COMMIT")

    monkeypatch.setattr(recovery, "create", interrupted_create)
    with pytest.raises(ValueError, match="INTERRUPTED_AFTER_ATOMIC_BOOT_COMMIT"):
        recovery.main(["--owner", "a" * 64])
    assert read(tmp_path / "owner-failure.json")["code"] == "INTERRUPTED_AFTER_ATOMIC_BOOT_COMMIT"
    assert read(tmp_path / "owner-result.json")["state"] == "OWNER_ADMISSION_FAILED"


def test_apply_cas_preserves_an_external_state_change_and_never_spawns(tmp_path, monkeypatch):
    data, case = tmp_path / "data", tmp_path / "case"
    (data / "schedule").mkdir(parents=True)
    (data / "public").mkdir()
    case.mkdir()
    state = {"attempt_total": 2465, "active_attempt": None, "targets": {}}
    state_path = data / "schedule/state.json"
    state_path.write_text(json.dumps(state))
    (data / "public/current.json").write_text("{}")
    (data / "public/catalog.json").write_text("{}")
    proof_path = tmp_path / "proof.json"
    proof_path.write_text("{}")
    monkeypatch.setattr(recovery, "D", data)
    monkeypatch.setattr(recovery, "CASE", case)
    monkeypatch.setattr(recovery, "PROOF", proof_path)
    monkeypatch.setattr(recovery, "utcnow", lambda: NOW)
    plan = {
        "created_at": NOW.isoformat(),
        "semantic_state_sha256": recovery.semantic(state),
        "current_sha256": recovery.sha(data / "public/current.json"),
        "catalog_sha256": recovery.sha(data / "public/catalog.json"),
        "partial_receipt_pins": {},
    }
    monkeypatch.setattr(recovery, "checked_plan", lambda *_: plan)
    monkeypatch.setattr(recovery, "stopped_previous", lambda *_: None)
    monkeypatch.setattr(recovery, "partial_pins", lambda: {})
    monkeypatch.setattr(
        recovery, "transition", lambda *_: ({"new": True}, {"deadline_at": "future"})
    )

    def mutate(*_):
        state_path.write_text(json.dumps({**state, "external_marker": "preserve"}))

    def cas(path, _payload, *, expected, create_only):
        assert create_only is False
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("CAS_CONFLICT")
        pytest.fail("Mutation between checked read and CAS must not be accepted")

    helper = SimpleNamespace(RUNTIME=tmp_path, lease=lambda *_: nullcontext(), write_bytes=cas)
    runtime = SimpleNamespace(
        helper=helper,
        baseline={},
        scheduler=SimpleNamespace(writer_lease=lambda *_: nullcontext()),
        legacy=SimpleNamespace(guards=mutate),
    )
    monkeypatch.setattr(
        recovery.subprocess, "Popen", lambda *_a, **_k: pytest.fail("No child may spawn")
    )
    with pytest.raises(ValueError, match="CAS_CONFLICT"):
        recovery.apply_window("a" * 64, runtime)
    assert read(state_path)["external_marker"] == "preserve"
    assert not (case / "owner.log").exists()


@pytest.mark.parametrize(
    "error,code",
    [
        (ValueError("SOURCE_CHANGED"), "SOURCE_CHANGED"),
        (RuntimeError("private diagnostic detail"), None),
    ],
)
def test_cli_keeps_static_reason_but_never_logs_arbitrary_error_text(
    monkeypatch, capsys, error, code
):
    monkeypatch.setattr(recovery, "main", lambda *_: (_ for _ in ()).throw(error))
    assert recovery.cli(["--plan"]) == 1
    output = capsys.readouterr().out
    assert json.loads(output)["code"] == code
    assert "private" not in output
