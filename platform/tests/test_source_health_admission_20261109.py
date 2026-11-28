"""Admission/source-capture boundaries; fixtures grant no production authority."""

from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from qtrade.research import dynamic_pool as pool
from scripts import probe_unified_daily_health_20261109 as probe
from scripts import recover_unified_daily_health_20261109 as entry

PIN = "a" * 64
NOW = datetime(2026, 11, 9, 9, tzinfo=UTC)


def old_state():
    return {
        "attempt_total": 2557,
        "active_attempt": None,
        "recovery_windows": [
            {"recovery_id": "old-one", "maximum_runtime_seconds": 21600},
            {"recovery_id": "old-two", "maximum_runtime_seconds": 16049},
        ],
        "targets": {
            entry.TARGET: {
                "attempts": 470,
                "blocked": True,
                "failures": 3,
                "failure_events_since_progress_fix": 76,
                "phase": "COLLECT",
                "symbol_checkpoint": {"completed": 3857, "receipts_sha256": "frozen-receipts"},
                "retry_not_before": "old-retry",
                "stagnant_batches": 2,
            }
        },
    }


def health_proof():
    return {
        "state": "PASSED_NATIVE_LOGIN_AND_COMPLETE_RAW_DAY",
        "plan_sha256": PIN,
        "result_sha256": "b" * 64,
        "source_sha256": "c" * 64,
        "code": "sh.600000",
        "day": entry.TARGET,
        "rows": 1,
        "vendor_queries": 1,
        "vendor_logins": 1,
        "body_complete": True,
        "sdk_error_code": "0",
        "live_trading_enabled": False,
    }


def approval():
    return {
        "schema": "qtrade.explicit-health-admitted-data-window-approval.v1",
        "plan_sha256": PIN,
        "approved": True,
        "approved_at": NOW.isoformat(),
        "maximum_runtime_seconds": 8219,
        "current_instance_is_exclusive_data_writer": True,
        "previous_instance_no_longer_writes": True,
        "automatic_restart": False,
        "live_trading_enabled": False,
    }


@pytest.fixture
def paths(tmp_path, monkeypatch):
    case, data, runtime = tmp_path / "case", tmp_path / "data", tmp_path / "runtime"
    case.mkdir()
    runtime.mkdir()
    (data / "schedule").mkdir(parents=True)
    (data / "public").mkdir()
    for name, value in (
        ("config.json", {}),
        ("schedule/state.json", old_state()),
        ("public/current.json", {"data_end": "2026-11-05"}),
        ("public/catalog.json", {"unchanged": True}),
        ("public/health.json", {"state": "STOPPED"}),
    ):
        entry.create(data / name, value)
    monkeypatch.setattr(entry, "CASE", case)
    monkeypatch.setattr(entry, "D", data)
    monkeypatch.setattr(entry, "RUNTIME", runtime)
    monkeypatch.setattr(entry, "FENCE", data / "schedule/exclusive-data-owner")
    return case, data, runtime


def test_only_new_explicit_window_scope_is_accepted():
    entry.validate_authorization(approval(), PIN, NOW)
    for key, value in (
        ("schema", "qtrade.explicit-resolved-data-window-approval.v1"),
        ("maximum_runtime_seconds", 16049),
        ("approved", False),
        ("automatic_restart", True),
        ("current_instance_is_exclusive_data_writer", False),
    ):
        changed = {**approval(), key: value}
        with pytest.raises(ValueError, match="AUTHORIZATION_SCOPE_CHANGED"):
            entry.validate_authorization(changed, PIN, NOW)


def test_no_authority_has_boot_terminal_before_budget_or_source_work(paths, monkeypatch):
    case, data, _ = paths
    before = {p: p.read_bytes() for p in data.rglob("*.json")}
    monkeypatch.setattr(entry, "budget_clock", lambda *_: pytest.fail("not authorized"))
    with pytest.raises(ValueError, match="AUTHORIZATION_REQUIRED"):
        entry.cli(["--owner", PIN])
    assert entry.read(case / "owner-result.json")["admitted"] is False
    assert entry.read(case / "owner-failure.json")["code"] == "AUTHORIZATION_REQUIRED"
    assert all(path.read_bytes() == raw for path, raw in before.items())
    assert not entry.FENCE.exists()


@pytest.mark.parametrize("seconds", [-1, 1801])
def test_expired_or_future_authority_is_rejected(seconds):
    with pytest.raises(ValueError, match="AUTHORIZATION_EXPIRED"):
        entry.validate_authorization(approval(), PIN, NOW + timedelta(seconds=seconds))


def test_native_probe_proof_precedes_window_and_all_history_is_preserved():
    old = old_state()
    before = copy.deepcopy(old)
    changed, window = entry.transition(old, PIN, NOW, health_proof())
    assert old == before and changed["recovery_windows"][:-1] == before["recovery_windows"]
    assert changed["attempt_total"] == 2557
    assert changed["targets"][entry.TARGET]["attempts"] == 470
    assert changed["targets"][entry.TARGET]["failure_events_since_progress_fix"] == 76
    assert (
        changed["targets"][entry.TARGET]["symbol_checkpoint"]
        == before["targets"][entry.TARGET]["symbol_checkpoint"]
    )
    assert window["source_health_probe"] == health_proof()
    assert window["previous_target_state"] == before["targets"][entry.TARGET]
    assert datetime.fromisoformat(window["deadline_at"]) == NOW + timedelta(seconds=8219)
    assert changed["targets"][entry.TARGET]["blocked"] is False
    with pytest.raises(ValueError):
        entry.transition(changed, PIN, NOW, health_proof())


@pytest.mark.parametrize(
    "field,value",
    [
        ("state", "TCP_CONNECTED"),
        ("sdk_error_code", "10002007"),
        ("rows", 0),
        ("rows", True),
        ("body_complete", False),
        ("code", "sz.000001"),
        ("day", "2026-11-09"),
        ("result_sha256", 123),
        ("source_sha256", "bad"),
        ("vendor_queries", 2),
        ("live_trading_enabled", True),
    ],
)
def test_transport_only_or_incomplete_proof_cannot_clear_old_stop(field, value):
    state = old_state()
    before = copy.deepcopy(state)
    proof = {**health_proof(), field: value}
    with pytest.raises(ValueError, match="SOURCE_HEALTH_REQUIRED"):
        entry.transition(state, PIN, NOW, proof)
    assert state == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("attempt_total", 2558),
        ("failures", 0),
        ("attempts", 471),
        ("failure_events_since_progress_fix", 0),
        ("phase", "AUDIT"),
    ],
)
def test_current_stop_drift_cannot_be_cleared(field, value):
    state = old_state()
    if field == "attempt_total":
        state[field] = value
    else:
        state["targets"][entry.TARGET][field] = value
    with pytest.raises(ValueError, match="ORIGINAL_STATE_CHANGED"):
        entry.transition(state, PIN, NOW, health_proof())


class NativeResultFixture:
    fields = pool.FIELDS.split(",")
    error_code = "0"
    per_page_count = "1000"

    def __init__(self, records):
        self.data = [[row[field] for field in self.fields] for row in records]
        self.values = iter(self.data)

    def next(self):
        self.current = next(self.values, None)
        return self.current is not None

    def get_row_data(self):
        return self.current


@pytest.fixture
def native_probe(paths, monkeypatch):
    case, data, runtime = paths
    if os.name == "nt":
        monkeypatch.setitem(
            sys.modules, "fcntl", SimpleNamespace(flock=lambda *_: None, LOCK_EX=1, LOCK_NB=4)
        )
    request = {"attempt_id": "d" * 32, "started_at": entry.now().isoformat()}
    entry.create(case / "plan.json", {"synthetic_test_only": True})
    monkeypatch.setattr(probe, "require_probe_parent", lambda *_: request)
    timeout_calls = []
    monkeypatch.setattr(probe.socket, "setdefaulttimeout", timeout_calls.append)
    row = {
        "date": entry.TARGET,
        "code": "sh.600000",
        "open": "10",
        "high": "11",
        "low": "9",
        "close": "10",
        "preclose": "10",
        "volume": "10000",
        "amount": "100000",
        "adjustflag": "3",
        "tradestatus": "1",
        "isST": "0",
    }
    vendor = SimpleNamespace(mode="valid", logins=0, queries=0, logouts=0)

    def login():
        vendor.logins += 1
        if os.name != "nt":
            assert entry.locks(runtime / "baostock-session.lock") == {os.getpid()}
        return SimpleNamespace(error_code="10002007" if vendor.mode == "login-fail" else "0")

    def query(**kwargs):
        vendor.queries += 1
        assert (
            kwargs["code"] == "sh.600000"
            and kwargs["start_date"] == kwargs["end_date"] == entry.TARGET
        )
        result = NativeResultFixture([] if vendor.mode == "empty" else [row])
        if vendor.mode == "incomplete":
            result.per_page_count = "1"
        return result

    vendor.login = login
    vendor.query_history_k_data_plus = query
    vendor.logout = lambda: setattr(vendor, "logouts", vendor.logouts + 1)
    original = probe.importlib.import_module
    monkeypatch.setattr(
        probe.importlib,
        "import_module",
        lambda name, *a, **k: vendor if name == "baostock" else original(name, *a, **k),
    )
    return case, data, vendor, request, timeout_calls


def test_native_complete_capture_is_physically_rechecked_before_proof(native_probe):
    case, data, vendor, request, timeouts = native_probe
    before = {p: p.read_bytes() for p in data.rglob("*.json")}
    probe.main(["--plan-sha256", PIN, "--result", str(case / "source-health/result.json")])
    proof = entry.verify_source_health({}, PIN, request)
    entry.validate_health_proof(proof, PIN)
    assert vendor.logins == vendor.queries == vendor.logouts == 1 and timeouts == [30]
    assert all(path.read_bytes() == raw for path, raw in before.items())
    fragment = case / "source-health/fragments/sh.600000/raw/2026.json"
    fragment.write_bytes(fragment.read_bytes() + b" ")
    with pytest.raises(ValueError):
        entry.verify_source_health({}, PIN, request)


@pytest.mark.parametrize("mode,query_count", [("login-fail", 0), ("incomplete", 1), ("empty", 1)])
def test_native_login_failure_partial_or_empty_response_never_produces_pass(
    native_probe, mode, query_count
):
    case, data, vendor, _, _ = native_probe
    vendor.mode = mode
    before = {p: p.read_bytes() for p in data.rglob("*.json")}
    with pytest.raises(ValueError):
        probe.main(["--plan-sha256", PIN, "--result", str(case / "source-health/result.json")])
    assert vendor.logins == 1 and vendor.queries == query_count
    assert not (case / "source-health/result.json").exists()
    assert all(path.read_bytes() == raw for path, raw in before.items())


def test_probe_is_one_shot_and_does_not_repeat_provider_calls(native_probe):
    case, _, vendor, _, _ = native_probe
    argv = ["--plan-sha256", PIN, "--result", str(case / "source-health/result.json")]
    probe.main(argv)
    with pytest.raises(ValueError, match="SOURCE_HEALTH_ALREADY_STARTED"):
        probe.main(argv)
    assert vendor.logins == vendor.queries == 1


@pytest.fixture
def owner_flow(paths, monkeypatch):
    """Exercise the actual new entry orchestration with isolated dependency seams."""
    from qtrade.research import saved_daily_resolution_20261109 as repair
    from scripts import run_unified_daily_service as scheduler

    case, data, runtime = paths
    source = case / "source"
    (source / "scripts").mkdir(parents=True)
    monkeypatch.setattr(
        entry, "__file__", str(source / "scripts/recover_unified_daily_health_20261109.py")
    )
    monkeypatch.setattr(scheduler, "__file__", str(source / "scripts/run_unified_daily_service.py"))
    monkeypatch.setattr(entry, "validate_plan", lambda *_: None)
    monkeypatch.setattr(
        entry,
        "guards",
        lambda plan, initial=False: (
            entry.compare(plan["data_pins"], "DATA_CAS_CHANGED") if initial else None
        ),
    )
    if os.name == "nt":
        monkeypatch.setattr(entry, "locks", lambda _: set())
    original_lease = scheduler.writer_lease
    held = set()

    @contextmanager
    def tracked_lease(path):
        with original_lease(path) as handle:
            held.add(path.name)
            try:
                yield handle
            finally:
                held.remove(path.name)

    monkeypatch.setattr(scheduler, "writer_lease", tracked_lease)

    def checked(handle, path, owner_pid=None):
        assert not handle.closed and path.name in held
        if os.name != "nt":
            assert entry.locks(path) == {os.getpid()}

    monkeypatch.setattr(entry, "checked_lease", checked)
    config = {
        "batch_size": 20,
        "step_timeout_seconds": 600,
        "audit_timeout_seconds": 3600,
        "max_consecutive_failures": 3,
        "max_attempts_per_symbol": 3,
        "vendor_lease_path": str(runtime / "baostock-session.lock"),
    }
    monkeypatch.setattr(scheduler, "load_config", lambda _: config)
    for name in (
        "unified-daily.lock",
        "unified-daily-recovery-operator.lock",
        "baostock-session.lock",
    ):
        (runtime / name).touch()
    monkeypatch.setattr(repair, "source_pins", lambda: {})
    monkeypatch.setattr(repair, "resolved_proofs", lambda *_: {"sz.002433": {}, "sz.002464": {}})
    monkeypatch.setattr(repair, "checkpoint_context", lambda *_: nullcontext())
    monkeypatch.setattr(repair, "prepare", lambda *_: pytest.fail("already committed proof"))
    monkeypatch.setattr(repair, "commit", lambda *_a, **_k: pytest.fail("must not commit again"))
    policy = data / "versions" / entry.TARGET / "saved-source-resolution-policy.json"
    entry.create(policy, {"synthetic_existing_policy": True})
    services = []

    class IsolatedService:
        def __init__(self, root, runtime, config, lease):
            self.root, self.runtime, self.config, self.lease = root, runtime, config, lease
            self.state = entry.read(root / "schedule/state.json")
            self.current = {"data_end": "2026-11-05"}
            self.stop = Event()
            self.stop.set()  # An isolated clean stop, never simulated QA/publication.
            services.append(self)

        def collection_checkpoint(self, target):
            return {"completed": dict.fromkeys(range(3857))}

        def child(self, target, phase):
            pytest.fail("this fixture may not collect, audit or publish")

        def health(self, state):
            assert "unified-daily.lock" in held and state == "STOPPED"

    monkeypatch.setattr(scheduler, "Service", IsolatedService)
    pins = {
        str(data / name): entry.sha(data / name)
        for name in (
            "config.json",
            "schedule/state.json",
            "public/current.json",
            "public/catalog.json",
            "public/health.json",
        )
    }
    plan = {
        "runtime_must_exist": True,
        "resolution_source_pins": {},
        "data_pins": pins,
        "instance": {"synthetic": True},
        "resolution_policy_sha256": entry.sha(policy),
        "derived_command_argv": ["unexecuted"],
        "derived_audit_argv": ["unexecuted"],
    }
    entry.create(case / "plan.json", plan)
    clock = entry.now()
    budget = SimpleNamespace(
        opened_at=clock,
        deadline=clock + timedelta(seconds=8219),
        monotonic_deadline=time.monotonic() + 8219,
    )
    return case, data, runtime, held, services, budget, pins


@pytest.mark.parametrize(
    "error", [ValueError("SOURCE_HEALTH_FAILED"), TimeoutError(), KeyboardInterrupt()]
)
def test_source_precheck_failure_leaves_all_data_and_old_counters_exact(
    owner_flow, monkeypatch, error
):
    case, data, _, held, services, budget, pins = owner_flow

    def fail(*_):
        assert not (case / "owner-admitted.json").exists()
        assert entry.read(data / "schedule/state.json")["targets"][entry.TARGET]["blocked"] is True
        raise error

    monkeypatch.setattr(entry, "source_preflight", fail)
    with pytest.raises(type(error)), entry.owner_journal(case) as journal:
        entry.run_approved(PIN, journal, budget)
    entry.compare(pins, "DATA_CAS_CHANGED")
    assert not services and not held
    assert not entry.FENCE.exists() and (case / "released-fence").is_dir()
    assert entry.read(case / "owner-result.json")["admitted"] is False
    assert not (case / "prepared-state.json").exists()


def test_source_precheck_unknown_child_outcome_retains_fence(owner_flow, monkeypatch):
    case, _, _, held, services, budget, pins = owner_flow

    def fail(plan, pin, budget, writer, scheduler, control):
        control.cleanup_confirmed = False
        raise ValueError("SOURCE_HEALTH_FAILED")

    monkeypatch.setattr(entry, "source_preflight", fail)
    with pytest.raises(ValueError), entry.owner_journal(case) as journal:
        entry.run_approved(PIN, journal, budget)
    entry.compare(pins, "DATA_CAS_CHANGED")
    assert not services and not held and entry.FENCE.exists()
    assert not (case / "released-fence").exists()


def test_healthy_probe_admits_once_preserving_counts_and_reuses_existing_proofs(
    owner_flow, monkeypatch
):
    case, data, _, held, services, budget, _ = owner_flow
    before = entry.read(data / "schedule/state.json")

    def healthy(*_):
        assert not (case / "owner-admitted.json").exists()
        assert entry.read(data / "schedule/state.json") == before
        return health_proof()

    monkeypatch.setattr(entry, "source_preflight", healthy)
    with entry.owner_journal(case) as journal:
        entry.run_approved(PIN, journal, budget)
    assert len(services) == 1 and not held and not entry.FENCE.exists()
    after = entry.read(data / "schedule/state.json")
    assert after["recovery_windows"][:-1] == before["recovery_windows"]
    assert after["targets"][entry.TARGET]["failure_events_since_progress_fix"] == 76
    assert after["attempt_total"] == 2557 and after["targets"][entry.TARGET]["attempts"] == 470
    assert entry.read(case / "owner-admitted.json")["source_health_probe"] == health_proof()
    result = entry.read(case / "owner-result.json")
    assert result["admitted"] is True and result["state"] == "STOP_REQUESTED_OR_DEADLINE"


def test_data_drift_during_probe_is_not_overwritten_or_rolled_back(owner_flow, monkeypatch):
    case, data, _, _, services, budget, _ = owner_flow

    def changed(*_):
        state = entry.read(data / "schedule/state.json")
        state["attempt_total"] += 1
        from scripts import run_unified_daily_service as scheduler

        scheduler.write_json(data / "schedule/state.json", state)
        return health_proof()

    monkeypatch.setattr(entry, "source_preflight", changed)
    with pytest.raises(ValueError, match="DATA_CAS_CHANGED"), entry.owner_journal(case) as journal:
        entry.run_approved(PIN, journal, budget)
    assert entry.read(data / "schedule/state.json")["attempt_total"] == 2558
    assert not services and entry.FENCE.exists() and not (case / "owner-admitted.json").exists()


@pytest.fixture
def process_source(owner_flow):
    """Original bounded_exec files in an isolated source fixture, never a DATA deployment."""
    case, _, _, _, _, _, _ = owner_flow
    actual = Path(__file__).resolve().parents[1]
    for name in (
        "run_unified_daily_service.py",
        "atomic_json.py",
        "recover_unified_daily_health_20261109.py",
        "probe_unified_daily_health_20261109.py",
    ):
        (case / "source/scripts" / name).write_bytes((actual / "scripts" / name).read_bytes())
    (case / "source/scripts/__init__.py").write_text("")
    (case / "source/src").symlink_to(actual / "src", target_is_directory=True)
    return owner_flow


FD_CODE = """
import fcntl,json,os,sys,time
from pathlib import Path
from scripts import recover_unified_daily_health_20261109 as check
root,runtime=Path(sys.argv[1]),Path(sys.argv[2])
writer=runtime/'unified-daily.lock';expected=writer.stat()
held=any((p.stat().st_dev,p.stat().st_ino)==(expected.st_dev,expected.st_ino)
         for p in Path('/proc/self/fd').iterdir() if p.exists())
assert held and check.locks(writer)=={os.getppid()}
with (runtime/'baostock-session.lock').open('rb') as vendor:
    fcntl.flock(vendor,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert check.locks(runtime/'baostock-session.lock')=={os.getpid()}
    (root/'fixture-child-fd.json').write_text(json.dumps({'pid':os.getpid(),
        'parent':os.getppid(),'writer_fd_inherited':held,'live':os.environ['LIVE_TRADING_ENABLED']}))
    if sys.argv[3]=='sleep':time.sleep(120)
"""


def fixture_probe_argv(case, runtime, mode="exit"):
    return [
        sys.executable,
        "-B",
        "-P",
        "-c",
        FD_CODE,
        str(case / "source-health"),
        str(runtime),
        mode,
    ]


@pytest.mark.skipif(sys.platform != "linux", reason="real /proc, flock and exec evidence")
def test_real_linux_preflight_keeps_writer_fd_through_original_bounded_exec(
    process_source, monkeypatch
):
    from scripts import run_unified_daily_service as scheduler

    case, _, runtime, _, _, budget, pins = process_source
    argv = fixture_probe_argv(case, runtime)
    monkeypatch.setattr(entry, "expected_health_argv", lambda: argv)
    monkeypatch.setattr(entry, "verify_source_health", lambda *_: health_proof())
    control = SimpleNamespace(child=None, cleanup_confirmed=True)
    with (
        scheduler.writer_lease(runtime / "unified-daily-recovery-operator.lock"),
        scheduler.writer_lease(runtime / "unified-daily.lock") as writer,
    ):
        proof = entry.source_preflight(
            {"health_probe_argv": argv}, PIN, budget, writer, scheduler, control
        )
        assert proof == health_proof() and control.cleanup_confirmed
        observation = entry.read(case / "source-health/fixture-child-fd.json")
        assert observation["writer_fd_inherited"] and observation["live"] == "false"
        assert observation["parent"] == os.getpid()
    entry.compare(pins, "DATA_CAS_CHANGED")
    assert entry.process(control.child.pid) is None
    assert all(
        not entry.locks(runtime / name)
        for name in (
            "unified-daily.lock",
            "unified-daily-recovery-operator.lock",
            "baostock-session.lock",
        )
    )


@pytest.mark.skipif(sys.platform != "linux", reason="real signal and process cleanup")
def test_real_linux_preflight_timeout_reaps_owned_child(process_source, monkeypatch):
    from scripts import run_unified_daily_service as scheduler

    case, _, runtime, _, _, budget, pins = process_source
    argv = fixture_probe_argv(case, runtime, "sleep")
    monkeypatch.setattr(entry, "expected_health_argv", lambda: argv)
    monkeypatch.setattr(entry, "HEALTH_TIMEOUT", 1)
    control = SimpleNamespace(child=None, cleanup_confirmed=True)
    with (
        scheduler.writer_lease(runtime / "unified-daily-recovery-operator.lock"),
        scheduler.writer_lease(runtime / "unified-daily.lock") as writer,
        pytest.raises(ValueError, match="SOURCE_HEALTH_FAILED"),
    ):
        entry.source_preflight({"health_probe_argv": argv}, PIN, budget, writer, scheduler, control)
    assert control.cleanup_confirmed and entry.process(control.child.pid) is None
    assert entry.read(case / "source-health/outcome.json")["returncode"] is not None
    entry.compare(pins, "DATA_CAS_CHANGED")


@pytest.mark.skipif(sys.platform != "linux", reason="real SIGTERM and fence cleanup")
def test_real_linux_sigterm_before_cas_cleans_child_and_preserves_stop(process_source, monkeypatch):
    from scripts import run_unified_daily_service as scheduler

    case, _, runtime, _, _, budget, pins = process_source
    argv = fixture_probe_argv(case, runtime, "sleep")
    monkeypatch.setattr(entry, "expected_health_argv", lambda: argv)
    plan = entry.read(case / "plan.json")
    plan["health_probe_argv"] = argv
    scheduler.write_json(case / "plan.json", plan)
    previous = signal.signal(signal.SIGALRM, lambda *_: os.kill(os.getpid(), signal.SIGTERM))
    try:
        with (
            pytest.raises(ValueError, match="OWNER_INTERRUPTED_DURING_ADMISSION"),
            entry.owner_journal(case) as journal,
        ):
            signal.setitimer(signal.ITIMER_REAL, 3)
            try:
                entry.run_approved(PIN, journal, budget)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
    finally:
        signal.signal(signal.SIGALRM, previous)
    outcome = entry.read(case / "source-health/outcome.json")
    assert outcome["cleanup_confirmed"] and entry.process(outcome["child_pid"]) is None
    assert not entry.FENCE.exists() and (case / "released-fence").is_dir()
    assert entry.read(case / "owner-result.json")["admitted"] is False
    entry.compare(pins, "DATA_CAS_CHANGED")


PARENT_CODE = """
import json,sys
from pathlib import Path
from scripts import recover_unified_daily_health_20261109 as e
from scripts import probe_unified_daily_health_20261109 as p
case,data,runtime=map(Path,sys.argv[1:4])
e.CASE,e.D,e.RUNTIME,e.FENCE=case,data,runtime,data/'schedule/exclusive-data-owner'
e.validate_plan=lambda *_:None
e.guards=lambda *_:None
e.instance_identity=lambda:{'fixture':True}
try:
    p.require_probe_parent({'instance':{'fixture':True},'data_pins':{}},'a'*64)
    print(json.dumps({'state':'INHERITED_FD_ACCEPTED'}))
except ValueError as error:
    print(json.dumps({'state':'REFUSED','code':error.args[0]}))
"""


@pytest.mark.skipif(sys.platform != "linux", reason="real inherited /proc FD validation")
@pytest.mark.parametrize("inherit", [True, False])
def test_real_linux_probe_parent_requires_inherited_writer_fd(process_source, inherit):
    import json

    from scripts import run_unified_daily_service as scheduler

    case, data, runtime, _, _, _, _ = process_source
    clock = entry.now()
    owner = entry.identity()
    entry.create(case / "owner-started.json", {"owner": owner})
    entry.create(
        case / "pre-admission-window.json",
        {
            "plan_sha256": PIN,
            "maximum_runtime_seconds": 8219,
            "opened_at": clock.isoformat(),
            "deadline_at": (clock + timedelta(seconds=8219)).isoformat(),
        },
    )
    entry.create(
        case / "source-health/request.json",
        {
            "plan_sha256": PIN,
            "phase": "SOURCE_HEALTH",
            "target_day": entry.TARGET,
            "timeout_seconds": 60,
            "attempt_id": "d" * 32,
            "started_at": clock.isoformat(),
            "owner": owner,
            "argv": [
                PIN if arg == "@ADMISSION_PLAN_SHA256@" else arg
                for arg in entry.expected_health_argv()
            ],
        },
    )
    entry.acquire_fence({"instance": {"fixture": True}}, PIN)
    with (
        scheduler.writer_lease(runtime / "unified-daily-recovery-operator.lock"),
        scheduler.writer_lease(runtime / "unified-daily.lock") as writer,
    ):
        completed = subprocess.run(
            [sys.executable, "-B", "-P", "-c", PARENT_CODE, str(case), str(data), str(runtime)],
            cwd=case / "source",
            env={
                **os.environ,
                "LIVE_TRADING_ENABLED": "false",
                "PYTHONPATH": os.pathsep.join((str(case / "source/src"), str(case / "source"))),
            },
            pass_fds=(writer.fileno(),) if inherit else (),
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    value = json.loads(completed.stdout)
    assert value == (
        {"state": "INHERITED_FD_ACCEPTED"}
        if inherit
        else {"state": "REFUSED", "code": "LEASE_FD_CHANGED"}
    )
