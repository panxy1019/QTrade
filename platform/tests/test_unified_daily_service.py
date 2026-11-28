"""Offline scheduling boundaries; fixture acceptance never represents vendor collection."""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from scripts import run_unified_daily_service as service

NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    root, runtime = tmp_path / "data", tmp_path / "local"
    calendar = tmp_path / "calendar.json"
    service.write_json(calendar, {
        "valid_from": "2026-10-01", "valid_through": "2026-12-31",
        "timezone": "Asia/Shanghai", "weekday_closures": ["2026-10-01", "2026-10-02"],
        "sources": ["https://www.sse.com.cn/disclosure/calendar-example"],
    })
    script = tmp_path / "step.py"
    script.write_text(
        "import json,sys,time\n"
        "from pathlib import Path\n"
        "target,result,mode=sys.argv[1:]\n"
        "if mode=='sleep': time.sleep(30)\n"
        "elif mode=='slow': time.sleep(1.2)\n"
        "if mode=='fail': raise SystemExit(7)\n"
        "Path(result).write_text(json.dumps({'status':'IN_PROGRESS','target_day':target,"
        "'progress':{'raw':{'succeeded':1,'failed':0,'pending':1}}}))\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "config.json"
    service.write_json(config_path, {
        "schema_version": service.PREFIX + "config.v1",
        "calendar_path": str(calendar.resolve()),
        "calendar_sha256": service.file_hash(calendar), "start_after": "2026-10-29",
        "command_argv": [sys.executable, str(script), "{target_day}", "{result_path}", "normal"],
        "audit_argv": [sys.executable, str(script), "{target_day}", "{result_path}", "fail"],
        "heartbeat_seconds": 1, "step_timeout_seconds": 5, "backoff_initial_seconds": 2,
        "backoff_max_seconds": 3,
    })
    config = service.load_config(config_path)
    clock = [NOW]
    instance = service.Service(root, runtime, config, clock=lambda: clock[0])
    return instance, config_path, clock


def accepted(instance, target="2026-10-30"):
    """Physical offline files to exercise pins and CAS, not a real acceptance."""
    folder = instance.root / "versions" / target
    service.write_json(folder / "contract.json", {"end": target})
    service.write_json(folder / "manifest.json", {"end": target, "fixture": True})
    contract_hash = service.file_hash(folder / "contract.json")
    manifest_hash = service.file_hash(folder / "manifest.json")
    service.write_json(folder / "quality-acceptance.json", {
        "state": "PASSED", "formal_experiments_allowed": True,
        "historical_pit_certified": False,
        "manifest_sha256": manifest_hash, "contract_sha256": contract_hash,
    })
    return {
        "status": "QUALIFIED", "target_day": target,
        "current": {
            "version_id": "version-" + target, "dataset_root": str(folder), "data_end": target,
            "universe_count": 2, "qualified_at": NOW.isoformat(),
            "contract_path": str(folder / "contract.json"), "contract_sha256": contract_hash,
            "manifest_path": str(folder / "manifest.json"), "manifest_sha256": manifest_hash,
            "acceptance_path": str(folder / "quality-acceptance.json"),
            "acceptance_sha256": service.file_hash(folder / "quality-acceptance.json"),
        },
        "catalog": {"universe_count": 2, "members_sha256": "a" * 64,
                    "sources": [{"id": "fixture", "count": 2}], "benchmark": {"count": 1}},
    }


@pytest.mark.parametrize(("now", "after", "expected"), [
    ("2026-10-30T08:29:59+00:00", "2026-10-29", None),
    ("2026-10-30T08:30:00+00:00", "2026-10-29", "2026-10-30"),
    ("2026-10-31T10:00:00+00:00", "2026-10-29", "2026-10-30"),
    ("2026-11-02T08:29:59+00:00", "2026-10-30", None),
    ("2026-11-02T08:30:00+00:00", "2026-10-30", "2026-11-02"),
    ("2026-11-02T10:00:00+00:00", "2026-10-29", "2026-10-30"),
])
def test_closed_session_cutoff_and_missed_order(setup, now, after, expected):
    instance, _, _ = setup
    assert service.next_missing(instance.calendar, after, datetime.fromisoformat(now)) == expected


def test_calendar_pin_sources_horizon_and_clock_fail_closed(setup):
    instance, config_path, clock = setup
    with pytest.raises(ValueError, match="OUTSIDE_VERIFIED"):
        service.next_missing(instance.calendar, "2026-10-29", datetime(2027, 1, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="AWARE_CLOCK"):
        service.next_missing(instance.calendar, "2026-10-29", datetime(2026, 11, 2))
    instance.health("WAITING")
    clock[0] -= timedelta(seconds=1)
    with pytest.raises(ValueError, match="CLOCK_REGRESSION"):
        instance.cycle()
    Path(instance.config["calendar_path"]).write_text("{}")
    with pytest.raises(ValueError, match="CALENDAR_PIN"):
        service.load_config(config_path)


def test_unverified_calendar_sources_rejected(setup):
    instance, config_path, _ = setup
    calendar_path = Path(instance.config["calendar_path"])
    calendar = service.read_json(calendar_path)
    calendar["sources"] = ["https://vendor.invalid/calendar"]
    service.write_json(calendar_path, calendar)
    config = service.read_json(config_path)
    config["calendar_sha256"] = service.file_hash(calendar_path)
    service.write_json(config_path, config)
    with pytest.raises(ValueError, match="EXCHANGE_CALENDAR_SOURCE"):
        service.load_config(config_path)


def test_repository_verified_calendar_loads_actual_sse_and_szse_sources(setup):
    _, config_path, _ = setup
    calendar = service.REPO / "configs/observer_calendar_2026.json"
    config = service.read_json(config_path)
    config.update(calendar_path=str(calendar.resolve()),
                  calendar_sha256=service.file_hash(calendar))
    service.write_json(config_path, config)
    assert service.load_config(config_path)["calendar_sha256"] == service.file_hash(calendar)


@pytest.mark.parametrize("hostname", [
    "sse.com.cn", "www.sse.com.cn", "szse.cn", "www.szse.cn",
])
def test_exchange_source_accepts_only_explicit_official_hosts(hostname):
    assert service.exchange_source("https://" + hostname + "/disclosure/calendar")


@pytest.mark.parametrize("source", [
    "https://www.szse.cn.evil.invalid/calendar",
    "https://www.sse.com.cn.evil.invalid/calendar",
    "https://fake-szse.cn/calendar",
    "https://www.szse.com.cn/calendar",
    "https://subdomain.sse.com.cn/calendar",
    "https://www.sse.com.cn@evil.invalid/calendar",
    "https://evil.invalid@www.szse.cn/calendar",
    "http://www.szse.cn/calendar",
    "https://www.szse.cn:444/calendar",
    "https://www.szse.cn:invalid/calendar",
])
def test_calendar_configuration_rejects_spoofed_source_hosts(setup, source):
    instance, config_path, _ = setup
    calendar_path = Path(instance.config["calendar_path"])
    calendar = service.read_json(calendar_path)
    calendar["sources"] = [source]
    service.write_json(calendar_path, calendar)
    config = service.read_json(config_path)
    config["calendar_sha256"] = service.file_hash(calendar_path)
    service.write_json(config_path, config)
    with pytest.raises(ValueError, match="EXCHANGE_CALENDAR_SOURCE"):
        service.load_config(config_path)


def test_real_child_batch_retains_evidence_and_reports_actual_attempt(setup):
    instance, _, _ = setup
    value = instance.cycle()
    assert value["state"] == "RUNNING"
    assert value["attempt_total"] == 1
    assert value["last_qualified_day"] is None
    assert value["operation"] == "RETROSPECTIVE_DATA_EXTENSION"
    folder = instance.root / "attempts" / value["last_attempt_id"]
    assert service.read_json(folder / "request.json")["target_day"] == "2026-10-30"
    assert service.read_json(folder / "outcome.json")["returncode"] == 0
    assert (folder / "output.log").is_file()
    assert not (instance.public / "current.json").exists()


def test_real_timeout_keeps_old_current_and_stops_child(setup):
    instance, _, _ = setup
    instance.publish(accepted(instance), "2026-10-30")
    original = (instance.public / "current.json").read_bytes()
    instance.config["command_argv"][-1] = "sleep"
    instance.config["step_timeout_seconds"] = 1
    value = instance.cycle()
    assert value["state"] == "RETRY_WAIT"
    assert value["last_error"]["code"] == "SERVICE_CHILD_TIMEOUT"
    assert (instance.public / "current.json").read_bytes() == original
    folder = instance.root / "attempts" / value["last_attempt_id"]
    outcome = service.read_json(folder / "outcome.json")
    assert outcome["status"] == "TIMEOUT"
    assert outcome["returncode"] is not None
    assert outcome["elapsed_monotonic_seconds"] < 12


def test_child_poll_writes_multiple_actual_heartbeats(setup, monkeypatch):
    instance, _, clock = setup
    instance.config["command_argv"][-1] = "slow"
    original = instance.health
    calls = []

    def record(*args, **kwargs):
        clock[0] += timedelta(milliseconds=1)
        value = original(*args, **kwargs)
        if kwargs.get("child_pid"):
            calls.append(value["heartbeat_at"])
        return value

    monkeypatch.setattr(instance, "health", record)
    instance.cycle()
    assert len(calls) >= 2
    assert len(set(calls)) == len(calls)


def test_retry_deadline_persists_restart_and_failure_cap(setup):
    instance, _, clock = setup
    instance.config["command_argv"][-1] = "fail"
    instance.state["config_sha256"] = service.identity(instance.config)
    first = instance.cycle()
    assert first["consecutive_failures"] == 1
    assert instance.cycle()["attempt_total"] == 1
    resumed = service.Service(instance.root, instance.runtime, instance.config,
                              clock=lambda: clock[0])
    assert resumed.cycle()["attempt_total"] == 1
    clock[0] += timedelta(seconds=2)
    assert resumed.cycle()["consecutive_failures"] == 2
    assert service.instant(resumed.state["targets"]["2026-10-30"]["retry_not_before"]) == (
        clock[0] + timedelta(seconds=3))
    clock[0] += timedelta(seconds=3)
    assert resumed.cycle()["state"] == "BLOCKED"
    attempts = resumed.state["attempt_total"]
    clock[0] += timedelta(days=1)
    assert resumed.cycle()["attempt_total"] == attempts


def test_stagnant_success_and_explicit_core_block_are_terminal(setup, monkeypatch):
    instance, _, _ = setup
    monkeypatch.setattr(instance, "child", lambda target, phase: {
        "target_day": target, "status": "IN_PROGRESS", "progress": {"completed": 0},
    })
    for _ in range(4):
        value = instance.cycle()
    assert value["state"] == "BLOCKED"
    assert value["last_error"]["code"] == "SERVICE_NO_PROGRESS_LIMIT"


def test_retry_required_preserves_original_code_and_bounded_backoff(setup, monkeypatch):
    instance, _, _ = setup
    monkeypatch.setattr(instance, "child", lambda target, phase: {
        "target_day": target, "status": "RETRY_REQUIRED", "error_code": "VENDOR_HTTP_429",
        "progress": {"completed": 1, "failed": 1},
    })
    value = instance.cycle()
    assert value["state"] == "RETRY_WAIT"
    assert value["last_error"]["code"] == "VENDOR_HTTP_429"
    assert value["progress"] == {"completed": 1, "failed": 1}
    assert instance.cycle()["target_attempts"] == 0  # Fixture child never spawned a process.


def test_only_auditor_can_advance_and_next_session_is_ordered(setup, monkeypatch):
    instance, _, _ = setup
    outcomes = []

    def fixture_child(target, phase):
        outcomes.append((target, phase))
        return ({"status": "READY_FOR_AUDIT", "target_day": target}
                if phase == "COLLECT" else accepted(instance, target))

    monkeypatch.setattr(instance, "child", fixture_child)
    instance.cycle()
    assert instance.current is None
    instance.cycle()
    assert instance.current["data_end"] == "2026-10-30"
    current = service.read_json(instance.public / "current.json")
    assert current["catalog_sha256"] == service.file_hash(instance.public / "catalog.json")
    instance.cycle()
    assert outcomes == [("2026-10-30", "COLLECT"), ("2026-10-30", "AUDIT"),
                        ("2026-11-02", "COLLECT")]


def test_physical_pin_tampering_and_changed_head_never_publish(setup):
    instance, _, _ = setup
    instance.publish(accepted(instance), "2026-10-30")
    original = (instance.public / "current.json").read_bytes()
    result = accepted(instance, "2026-11-02")
    Path(result["current"]["manifest_path"]).write_text("changed")
    with pytest.raises(ValueError, match="PHYSICAL_PIN"):
        instance.publish(result, "2026-11-02")
    assert (instance.public / "current.json").read_bytes() == original
    result = accepted(instance, "2026-11-02")
    service.write_json(instance.public / "current.json", {"external": "writer"})
    with pytest.raises(ValueError, match="CAS_FAILED"):
        instance.publish(result, "2026-11-02")


def test_restart_revalidates_retained_physical_pins(setup):
    instance, _, _ = setup
    instance.publish(accepted(instance), "2026-10-30")
    Path(instance.current["manifest_path"]).write_text("tampered after service exit")
    with pytest.raises(ValueError, match="PHYSICAL_PIN"):
        service.Service(instance.root, instance.runtime, instance.config, clock=lambda: NOW)


def test_collector_cannot_qualify_and_failed_audit_retains_old_head(setup, monkeypatch):
    instance, _, clock = setup
    instance.publish(accepted(instance), "2026-10-30")
    original = (instance.public / "current.json").read_bytes()
    monkeypatch.setattr(instance, "child", lambda target, phase: accepted(instance, target))
    assert instance.cycle()["last_error"]["code"] == "SERVICE_COLLECTOR_RESULT_INVALID"
    assert (instance.public / "current.json").read_bytes() == original
    clock[0] += timedelta(seconds=2)
    instance.state["targets"]["2026-11-02"]["phase"] = "AUDIT"
    monkeypatch.setattr(instance, "child", lambda target, phase: {
        "target_day": target, "status": "BLOCKED",
    })
    assert instance.cycle()["last_error"]["code"] == "SERVICE_AUDITOR_DID_NOT_QUALIFY"
    assert (instance.public / "current.json").read_bytes() == original


def test_publication_interruption_recovers_old_catalog(setup, monkeypatch):
    instance, _, _ = setup
    instance.publish(accepted(instance), "2026-10-30")
    old_current = (instance.public / "current.json").read_bytes()
    old_catalog = (instance.public / "catalog.json").read_bytes()
    original = service.write_json

    def fail_before_head(path, value):
        if path == instance.public / "current.json":
            raise OSError("simulated offline filesystem failure")
        original(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(service, "write_json", fail_before_head)
        with pytest.raises(OSError):
            instance.publish(accepted(instance, "2026-11-02"), "2026-11-02")
    recovered = service.Service(instance.root, instance.runtime, instance.config, clock=lambda: NOW)
    assert recovered.current["data_end"] == "2026-10-30"
    assert (instance.public / "current.json").read_bytes() == old_current
    assert (instance.public / "catalog.json").read_bytes() == old_catalog


def test_interrupted_unknown_outcome_is_not_replayed_immediately(setup):
    instance, _, _ = setup
    instance.state["active_attempt"] = {"attempt_id": "old-attempt", "target_day": "2026-10-30"}
    instance.save()
    instance.recover_interrupted()
    value = instance.cycle()
    assert value["state"] == "RETRY_WAIT"
    assert value["attempt_total"] == 0
    evidence = service.read_json(instance.root / "attempts/old-attempt/recovered.json")
    assert evidence["returncode"] is None
    assert evidence["status"] == "INTERRUPTED_OUTCOME_UNKNOWN"


def test_single_writer_and_live_false(setup, monkeypatch):
    instance, _, _ = setup
    lock = instance.runtime / "unified-daily.lock"
    with service.writer_lease(lock), pytest.raises(OSError), service.writer_lease(lock):
        pass
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_TRADING"):
        instance.cycle()
    with pytest.raises(ValueError, match="SEPARATE_LOCAL_RUNTIME"):
        service.Service(instance.root, instance.root / "bad", instance.config)


@pytest.mark.skipif(os.name == "nt", reason="Linux inherited flock and alarm contract")
def test_linux_orphan_child_retains_writer_lease_and_alarm(setup):
    import subprocess

    instance, _, _ = setup
    folder = instance.root / "attempts/orphan-test"
    request = folder / "request.json"
    service.write_json(request, {"timeout_seconds": 1,
                                "argv": [sys.executable, "-c", "import time;time.sleep(30)"]})
    lock = instance.runtime / "unified-daily.lock"
    with service.writer_lease(lock) as lease:
        child = subprocess.Popen([sys.executable, "-m", "scripts.run_unified_daily_service",
                                  "--bounded-exec", str(request)], cwd=service.REPO,
                                 env={**os.environ, "PYTHONPATH": str(service.REPO / "src")},
                                 pass_fds=(lease.fileno(),))
    try:
        with pytest.raises(OSError), service.writer_lease(lock):
            pass
        assert child.wait(timeout=5) == -signal_number("SIGALRM")
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    with service.writer_lease(lock):
        pass


def signal_number(name):
    import signal
    return int(getattr(signal, name))
