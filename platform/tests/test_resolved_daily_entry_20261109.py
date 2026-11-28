"""Owner admission boundary tests; no fixture authorizes a real DATA window."""

from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy
import signal
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from scripts import recover_unified_daily_resolutions_20261109 as entry
from scripts import step_saved_daily_resolution_20261109 as child_entry

NOW = datetime(2026, 11, 9, 3, tzinfo=UTC)
PIN = "a" * 64


def approval():
    return {
        "schema": "qtrade.explicit-resolved-data-window-approval.v1",
        "plan_sha256": PIN,
        "approved": True,
        "approved_at": NOW.isoformat(),
        "maximum_runtime_seconds": 16049,
        "current_instance_is_exclusive_data_writer": True,
        "previous_instance_no_longer_writes": True,
        "automatic_restart": False,
        "live_trading_enabled": False,
    }


def old_state():
    return {
        "attempt_total": 2494,
        "active_attempt": None,
        "recovery_windows": [{"recovery_id": "original-v3", "maximum_runtime_seconds": 21600}],
        "targets": {
            entry.TARGET: {
                "attempts": 407,
                "failures": 3,
                "blocked": True,
                "failure_events_since_progress_fix": 59,
                "stagnant_batches": 3,
                "retry_not_before": "2026-11-07T12:00:00+00:00",
                "symbol_checkpoint": {"completed": 2817},
            }
        },
    }


@pytest.fixture
def fixture_paths(tmp_path, monkeypatch):
    case, data = tmp_path / "case", tmp_path / "data"
    case.mkdir()
    (data / "schedule").mkdir(parents=True)
    monkeypatch.setattr(entry, "CASE", case)
    monkeypatch.setattr(entry, "D", data)
    monkeypatch.setattr(entry, "FENCE", data / "schedule/exclusive-data-owner")
    return case, data


def test_authorization_accepts_exact_explicit_scope_only():
    entry.validate_authorization(approval(), PIN, NOW)


@pytest.mark.parametrize(
    "field,value",
    [
        ("approved", False),
        ("plan_sha256", "b" * 64),
        ("maximum_runtime_seconds", 21600),
        ("current_instance_is_exclusive_data_writer", False),
        ("previous_instance_no_longer_writes", False),
        ("automatic_restart", True),
        ("live_trading_enabled", True),
        ("schema", "original-closed-window"),
    ],
)
def test_scope_or_exclusive_instance_confirmation_cannot_be_inferred(field, value):
    candidate = approval()
    candidate[field] = value
    with pytest.raises(ValueError, match="AUTHORIZATION_SCOPE_CHANGED"):
        entry.validate_authorization(candidate, PIN, NOW)


@pytest.mark.parametrize("seconds", [-1, 1801])
def test_future_or_stale_approval_is_refused(seconds):
    with pytest.raises(ValueError, match="AUTHORIZATION_EXPIRED"):
        entry.validate_authorization(approval(), PIN, NOW + timedelta(seconds=seconds))


def test_no_approval_stops_before_clock_dependencies_fence_or_data(fixture_paths, monkeypatch):
    case, data = fixture_paths
    monkeypatch.setattr(
        entry, "budget_clock", lambda *_: pytest.fail("must reject before budget/import")
    )
    with pytest.raises(ValueError, match="AUTHORIZATION_REQUIRED"):
        entry.cli(["--owner", PIN])
    result = entry.read(case / "owner-result.json")
    assert result["admitted"] is False and result["state"] == "OWNER_ADMISSION_FAILED"
    assert entry.read(case / "owner-failure.json")["code"] == "AUTHORIZATION_REQUIRED"
    assert list((data / "schedule").iterdir()) == []


def test_arbitrary_owner_argument_is_not_written_as_plan_pin(fixture_paths):
    case, _ = fixture_paths
    with pytest.raises(ValueError, match="AUTHORIZATION_REQUIRED"):
        entry.cli(["--owner", "SYNTHETIC_CANARY_NOT_A_HASH"])
    body = (case / "owner-result.json").read_text()
    assert "SYNTHETIC_CANARY" not in body
    assert entry.read(case / "owner-result.json")["plan_sha256"] is None


def test_new_window_preserves_all_old_events_and_consumes_only_new_bounded_identity():
    prior = old_state()
    frozen = copy.deepcopy(prior)
    state, window = entry.transition(prior, PIN, NOW)
    assert prior == frozen and state["attempt_total"] == 2494
    assert state["recovery_windows"][:-1] == prior["recovery_windows"]
    assert window["previous_target_state"] == prior["targets"][entry.TARGET]
    target = state["targets"][entry.TARGET]
    assert target["attempts"] == 407 and target["failure_events_since_progress_fix"] == 59
    assert target["symbol_checkpoint"]["completed"] == 2817
    assert target["failures"] == 0 and target["blocked"] is False
    assert datetime.fromisoformat(window["deadline_at"]) == NOW + timedelta(seconds=16049)
    assert window["automatic_restart"] is False
    with pytest.raises(ValueError):
        entry.transition(state, PIN, NOW)


@pytest.mark.parametrize(
    "field,value",
    [
        ("attempts", 408),
        ("failures", 0),
        ("failure_events_since_progress_fix", 0),
        ("blocked", False),
        ("phase", "AUDIT"),
    ],
)
def test_old_state_drift_cannot_be_cleared_by_new_window(field, value):
    state = old_state()
    state["targets"][entry.TARGET][field] = value
    with pytest.raises(ValueError, match="ORIGINAL_STATE_CHANGED"):
        entry.transition(state, PIN, NOW)


@pytest.mark.parametrize(
    "phase,seconds,expected",
    [
        ("COLLECT", 630, "DEADLINE_GUARD_STOP"),
        ("COLLECT", 631, "CYCLE"),
        ("AUDIT", 3630, "DEADLINE_GUARD_STOP"),
        ("AUDIT", 3631, "CYCLE"),
    ],
)
def test_full_phase_timeout_and_cleanup_must_fit_the_remaining_budget(phase, seconds, expected):
    assert entry.next_action("2026-11-05", {"phase": phase}, seconds) == expected


def test_published_head_and_blocked_target_never_start_another_cycle():
    assert entry.next_action(entry.TARGET, {}, -1) == "NOV6_QUALIFIED_PUBLISHED"
    assert entry.next_action("2026-11-05", {"blocked": True}, 16049) == "BLOCKED_REQUIRES_REVIEW"
    with pytest.raises(ValueError, match="HEAD_CHANGED"):
        entry.next_action("2026-11-09", {}, 16049)


def test_monotonic_budget_cannot_be_extended_by_a_backward_wall_clock(monkeypatch):
    budget = SimpleNamespace(deadline=NOW + timedelta(seconds=100), monotonic_deadline=10.0)
    monkeypatch.setattr(entry.time, "monotonic", lambda: 9.0)
    monkeypatch.setattr(entry, "now", lambda: NOW - timedelta(hours=1))
    assert entry.remaining(budget) == 1.0
    monkeypatch.setattr(entry, "now", lambda: NOW + timedelta(seconds=101))
    assert entry.remaining(budget) == -1.0


def test_global_fence_is_create_only_and_never_automatically_evicted(fixture_paths):
    case, data = fixture_paths
    value = entry.acquire_fence({"instance": {"synthetic": True}}, PIN)
    before = (entry.FENCE / "owner.json").read_bytes()
    with pytest.raises(ValueError, match="FENCE_CONFLICT"):
        entry.acquire_fence({"instance": {"synthetic": True}}, PIN)
    assert (entry.FENCE / "owner.json").read_bytes() == before
    assert value["automatic_stale_eviction"] is False
    entry.archive_fence(value, "SYNTHETIC_CLEAN_STOP", PIN)
    assert not entry.FENCE.exists()
    assert (case / "released-fence/owner.json").read_bytes() == before
    assert entry.read(case / "released-fence/released.json")["state"] == "SYNTHETIC_CLEAN_STOP"
    assert list((data / "schedule").iterdir()) == []


def test_changed_fence_cannot_be_archived_or_replaced(fixture_paths):
    value = entry.acquire_fence({"instance": {"synthetic": True}}, PIN)
    wrong = {**value, "plan_sha256": "b" * 64}
    with pytest.raises(ValueError, match="FENCE_CHANGED"):
        entry.archive_fence(wrong, "synthetic", PIN)
    assert entry.read(entry.FENCE / "owner.json") == value


@pytest.mark.parametrize("message", ["SYNTHETIC_CANARY_UPPERCASE", ["SYNTHETIC_NONSTRING_CANARY"]])
def test_dependency_exception_content_is_redacted_by_static_code_allowlist(fixture_paths, message):
    case, _ = fixture_paths
    with pytest.raises(ValueError), entry.owner_journal(case):
        raise ValueError(message)
    failure = entry.read(case / "owner-failure.json")
    assert failure["code"] == "OWNER_OPERATION_FAILED"
    assert "CANARY" not in (case / "owner-failure.json").read_text()


def test_duplicate_owner_never_overwrites_primary_terminal(fixture_paths):
    case, _ = fixture_paths
    with entry.owner_journal(case) as journal:
        journal.state = "SYNTHETIC_PRIMARY_STOP"
    before = (case / "owner-result.json").read_bytes()
    with pytest.raises(ValueError, match="OWNER_ALREADY_STARTED"), entry.owner_journal(case):
        pytest.fail("duplicate body must not run")
    assert (case / "owner-result.json").read_bytes() == before
    attempts = list((case / "owner-attempts").iterdir())
    assert len(attempts) == 2 and all((path / "result.json").exists() for path in attempts)


def test_synthetic_admission_signal_handler_always_records_terminal(fixture_paths):
    case, _ = fixture_paths
    with (
        pytest.raises(ValueError, match="OWNER_INTERRUPTED_DURING_ADMISSION"),
        entry.owner_journal(case),
    ):
        signal.getsignal(signal.SIGTERM)(None, None)
    assert entry.read(case / "owner-result.json")["admitted"] is False
    assert entry.read(case / "owner-failure.json")["code"] == "OWNER_INTERRUPTED_DURING_ADMISSION"


def test_abbreviated_owner_flag_is_rejected_without_creating_owner(fixture_paths):
    case, data = fixture_paths
    with pytest.raises(SystemExit) as error:
        entry.cli(["--own", PIN])
    assert error.value.code == 2 and not (case / "owner-started.json").exists()
    assert list((data / "schedule").iterdir()) == []


def test_explicit_child_argv_keeps_original_config_and_restores_after_exception(fixture_paths):
    case, _ = fixture_paths
    entry.create(case / "plan.json", {"synthetic": True})
    plan_pin = entry.sha(case / "plan.json")
    original = {
        "command_argv": ["original-collector"],
        "audit_argv": ["original-auditor"],
        "batch_size": 20,
    }
    captured = []

    def native(instance, target, phase):
        captured.append(copy.deepcopy(instance.config))
        raise ValueError("SYNTHETIC_NATIVE_CHILD_REFUSAL")

    class Native:
        child = native

    instance = Native()
    instance.config = original
    plan = {
        "derived_command_argv": ["bridge", "@ADMISSION_PLAN_SHA256@", "{target_day}"],
        "derived_audit_argv": ["audit-bridge", "@ADMISSION_PLAN_SHA256@"],
    }
    with (
        pytest.raises(ValueError, match="SYNTHETIC_NATIVE_CHILD_REFUSAL"),
        entry.child_commands(instance, plan),
    ):
        instance.child(entry.TARGET, "COLLECT")
    assert captured[0]["command_argv"] == ["bridge", plan_pin, "{target_day}"]
    assert captured[0]["audit_argv"] == ["audit-bridge", plan_pin]
    assert instance.config is original and original["command_argv"] == ["original-collector"]
    assert "child" not in vars(instance)


@pytest.mark.parametrize("bad_id,outside", [(True, False), (False, True)])
def test_child_result_path_and_attempt_identity_are_bound_to_native_request(
    fixture_paths, monkeypatch, bad_id, outside
):
    case, data = fixture_paths
    entry.create(case / "plan.json", {})
    monkeypatch.setattr(child_entry, "require_admitted_child", lambda *_: None)
    attempt = "g" * 32 if bad_id else "a" * 32
    result = case / "unapproved.json" if outside else data / "attempts" / attempt / "result.json"
    with pytest.raises(ValueError, match="TARGET_CHANGED"):
        child_entry.main(
            [
                "--phase",
                "COLLECT",
                "--plan-sha256",
                PIN,
                "--service-root",
                str(data),
                "--target-day",
                entry.TARGET,
                "--attempt-id",
                attempt,
                "--result",
                str(result),
            ]
        )
    assert not result.exists()


def test_child_phase_cannot_differ_from_original_active_attempt(fixture_paths, monkeypatch):
    case, data = fixture_paths
    entry.create(case / "plan.json", {})
    monkeypatch.setattr(child_entry, "require_admitted_child", lambda *_: None)
    attempt = "a" * 32
    request = {
        "attempt_id": attempt,
        "target_day": entry.TARGET,
        "phase": "AUDIT",
        "timeout_seconds": 3600,
    }
    entry.create(data / "attempts" / attempt / "request.json", request)
    entry.create(data / "schedule/state.json", {"active_attempt": request})
    result = data / "attempts" / attempt / "result.json"
    with pytest.raises(ValueError, match="ORIGINAL_STATE_CHANGED"):
        child_entry.main(
            [
                "--phase",
                "COLLECT",
                "--plan-sha256",
                PIN,
                "--service-root",
                str(data),
                "--target-day",
                entry.TARGET,
                "--attempt-id",
                attempt,
                "--result",
                str(result),
            ]
        )
    assert not result.exists()
