import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

"""Runtime rebuild and PAPER source regressions without supplier calls."""

from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts import run_continuous_daily_data_20261117 as entry


PIN = "a" * 64
EARLIEST = "2026-11-20"
TODAY = "2026-11-23"
BEFORE = datetime.fromisoformat(TODAY + "T16:29:59+08:00")
AFTER = datetime.fromisoformat(TODAY + "T16:30:01+08:00")


def test_rebuilt_instance_binding_keeps_original_plan_and_verifies_fence(tmp_path, monkeypatch):
    path = tmp_path / "runtime-binding.json"
    source = tmp_path / "source"
    old = {"boot_id": "boot", "pid_namespace": "pid", "mount_namespace": "mnt", "pid1_start": "1"}
    new = {**old, "pid1_start": "2"}
    fence = tmp_path / "owner.json"
    original = {"instance": old, "plan_sha256": PIN, "owner": {"pid": 321, "start": "1"}}
    entry.physical.create(fence, original)
    plan = {"instance": old, "case": str(tmp_path / "base"), "source_files": {"native.py": PIN}}
    entry.physical.create(path, {
        "schema": "qtrade.continuous-data-runtime-binding.v1", "authority": "USER_STANDING_DATA_RECOVERY",
        "live_trading_enabled": False, "original_plan_sha256": PIN, "source_root": str(source),
        "previous_instance": old, "instance": new, "schedule_sha256": PIN, "budget_sha256": PIN,
        "current_sha256": PIN, "old_fence_sha256": entry.physical.sha(fence),
        "source_files": {"scripts/run_continuous_daily_data_20261117.py": PIN},
    })
    monkeypatch.setenv("QTRADE_DATA_RUNTIME_BINDING_SHA256", entry.physical.sha(path))
    with patch.object(entry.physical, "instance_identity", return_value=new):
        effective = entry.bind_rebuilt_runtime(plan, PIN, source)
    assert plan["instance"] == old and effective["instance"] == new
    assert entry.execution_source(effective) == source
    assert effective["source_files"]["native.py"] == PIN
    entry.check_fence_binding(effective, PIN, fence, original)
    entry.native.write_json(fence, {**original, "changed": True})
    with pytest.raises(ValueError, match="FOREIGN_FENCE"):
        entry.check_fence_binding(effective, PIN, fence, original)
    with patch.object(entry.physical, "instance_identity", return_value={**new, "boot_id": "other"}):
        with pytest.raises(ValueError, match="RUNTIME_REBUILD_IDENTITY"):
            entry.bind_rebuilt_runtime(plan, PIN, source)


def test_namespace_replacement_binds_latest_owner_to_original_plan(tmp_path, monkeypatch):
    original = {"boot_id": "boot", "pid_namespace": "pid", "mount_namespace": "mnt", "pid1_start": "1"}
    prior = {**original, "pid1_start": "2"}
    new = {**prior, "pid_namespace": "pid-new", "mount_namespace": "mnt-new", "pid1_start": "3"}
    source = tmp_path / "source"
    plan = {"instance": original, "case": str(tmp_path / "base"), "source_files": {}}
    v1 = tmp_path / "previous.json"
    entry.physical.create(v1, {"schema": "qtrade.continuous-data-runtime-binding.v1",
        "previous_instance": original, "instance": prior, "original_plan_sha256": PIN})
    evidence = tmp_path / "replacement-evidence.json"
    pins = {"schedule_sha256": PIN, "old_fence_sha256": PIN, "old_supervisor_sha256": PIN}
    entry.physical.create(evidence, {**pins, "state": "AUTHENTICATED_REPLACEMENT_WITH_QUIET_PREDECESSOR",
        "previous_ssh_state": "CONNECTION_REFUSED", "previous_instance": prior, "current_instance": new})
    path = tmp_path / "runtime-binding.json"
    entry.physical.create(path, {**pins, "schema": "qtrade.continuous-data-runtime-binding.v2",
        "authority": "USER_STANDING_DATA_RECOVERY", "live_trading_enabled": False,
        "original_plan_sha256": PIN, "original_instance": original, "previous_instance": prior,
        "instance": new, "source_root": str(source), "source_files": {
            "scripts/run_continuous_daily_data_20261117.py": PIN},
        "current_sha256": PIN, "budget_sha256": PIN, "prior_runtime_binding": str(v1),
        "prior_runtime_binding_sha256": entry.physical.sha(v1),
        "replacement_evidence_sha256": entry.physical.sha(evidence)})
    monkeypatch.setenv("QTRADE_DATA_RUNTIME_BINDING_SHA256", entry.physical.sha(path))
    with patch.object(entry.physical, "instance_identity", return_value=new):
        effective = entry.bind_rebuilt_runtime(plan, PIN, source)
        assert effective["instance"] == new and effective["runtime_binding"]["previous_instance"] == prior
        entry.native.write_json(evidence, {**entry.physical.read(evidence), "previous_ssh_state": "OPEN"})
        with pytest.raises(ValueError, match="REPLACEMENT_EVIDENCE_PIN"):
            entry.bind_rebuilt_runtime(plan, PIN, source)


def test_latest_readiness_uses_real_cutoff_and_keeps_earlier_target(tmp_path):
    service = SimpleNamespace(now=Mock(return_value=BEFORE), state={"targets": {}},
                              calendar=SimpleNamespace(is_open=lambda value: value == date.fromisoformat(TODAY)))
    plan = {"case": str(tmp_path)}
    writer = object()
    with (patch.object(entry, "record_trigger") as trigger,
          patch.object(entry, "ensure_day") as ensure,
          patch.object(entry, "readiness") as probe):
        assert not entry.observe_closing_readiness(service, plan, PIN, EARLIEST, writer)
        probe.assert_not_called()
        service.now.return_value = AFTER
        assert entry.observe_closing_readiness(service, plan, PIN, EARLIEST, writer)
        trigger.assert_called_once_with(service, plan, PIN, date.fromisoformat(TODAY), AFTER)
        ensure.assert_called_once_with(service, plan, PIN, TODAY)
        probe.assert_called_once_with(service, plan, PIN, TODAY, writer, collecting=False)
        assert not entry.observe_closing_readiness(service, plan, PIN, TODAY, writer)
        service.state["targets"][TODAY] = {"blocked": True}
        assert entry.observe_closing_readiness(service, plan, PIN, TODAY, writer)


def test_readiness_waits_after_source_failure_and_leaves_backfill_counters(tmp_path):
    folder = tmp_path / "readiness" / TODAY / "000000"
    plan = {"case": str(tmp_path), "readiness_retry_seconds": 900}
    service = SimpleNamespace(fail=Mock())
    writer = object()

    def failure(*args):
        entry.physical.create(folder / "outcome.json", {"observed_at": AFTER.isoformat()})
        raise ValueError("SOURCE_UNAVAILABLE")

    with patch.object(entry, "probe", side_effect=failure) as probe, patch.object(entry, "now", return_value=AFTER):
        assert not entry.readiness(service, plan, PIN, TODAY, writer, collecting=False)
        assert not entry.readiness(service, plan, PIN, TODAY, writer, collecting=False)
        probe.assert_called_once()
        service.fail.assert_not_called()
    assert len(list((tmp_path / "readiness-errors").glob("*.json"))) == 1


@pytest.mark.parametrize("empty_checkpoint", [False, True])
def test_rebuild_retry_preserves_budget_and_is_idempotent(tmp_path, empty_checkpoint):
    case, root, release = (tmp_path / name for name in ("case", "service", "release"))
    release.mkdir()
    predecessor = case / "generations/previous"
    predecessor.mkdir(parents=True)
    state_path, budget_path = root / "schedule/state.json", case / "vendor-budget.json"
    current = root / "public/current.json"
    completed = {"sh.600000": {"path": "symbol-attempts/sh.600000/001.json", "sha256": PIN}}
    checkpoint = {"completed": 1, "receipts_sha256": entry.native.identity(completed)}
    record = {"blocked": True, "retry_not_before": BEFORE.isoformat(), "failures": 3}
    if empty_checkpoint:
        checkpoint = None
    else:
        record.update(symbol_checkpoint=checkpoint, attempts=84)
    state = {"active_attempt": None, "attempt_total": 500, "targets": {EARLIEST: record}}
    for path, value in ((state_path, state), (current, {"data_end": "2026-11-19"}),
                        (budget_path, {"stopped": False, "days": {}, "rpc_upper_bound_total": 165339})):
        entry.physical.create(path, value)
    plan = {"case": str(case), "service_root": str(root), "runtime_root": str(tmp_path / "runtime"),
            "runtime_binding_sha256": PIN, "runtime_binding": {
                "source_root": str(release / "source"), "previous_supervisor": {"pid": 321, "start": "1"},
                "current_sha256": entry.physical.sha(current), "budget_sha256": entry.physical.sha(budget_path),
                "schedule_sha256": entry.physical.sha(state_path), "retry_target": EARLIEST,
                "checkpoint": checkpoint, "schema": "qtrade.continuous-data-runtime-binding.v2"
                if empty_checkpoint else "qtrade.continuous-data-runtime-binding.v1"}}
    budget_before = budget_path.read_bytes()
    service = Mock()
    service.collection_checkpoint.return_value = None if empty_checkpoint else {"completed": completed, "failed": 0}
    def interrupt_receipt(*args):
        raise RuntimeError("interrupted after CAS")

    with (patch.object(entry.physical, "process", return_value=None),
          patch.object(entry, "now", return_value=AFTER),
          patch.object(entry, "meter", return_value=SimpleNamespace(_load=lambda: entry.physical.read(budget_path))),
          patch.object(entry, "policy_for", return_value=(release / "policy.json", PIN)),
          patch.object(entry.native, "load_config"), patch.object(entry.native, "Service", return_value=service),
          patch.object(entry.retired, "checkpoint_context")):
        with patch.object(entry.physical, "create", side_effect=interrupt_receipt):
            with pytest.raises(RuntimeError, match="after CAS"):
                entry.apply_rebuild_retry(plan, PIN, release, predecessor)
        assert entry.physical.read(state_path) == {**state, "targets": {EARLIEST: {**record, "blocked": False}}}
        entry.apply_rebuild_retry(plan, PIN, release, predecessor)
        assert (release / "rebuild-retry.json").is_file()
        entry.native.write_json(state_path, {**state, "targets": {EARLIEST: {**record, "failures": 4}}})
        entry.apply_rebuild_retry(plan, PIN, release, predecessor)
    assert entry.physical.read(state_path)["targets"][EARLIEST]["blocked"] is True
    assert budget_path.read_bytes() == budget_before
