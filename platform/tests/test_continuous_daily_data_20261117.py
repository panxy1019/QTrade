"""Continuous entry regressions with fake transports and zero vendor traffic."""

from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from qtrade.monitoring.data_freshness import Calendar
from qtrade.research import continuous_daily_data_20261117 as module
from scripts import run_continuous_daily_data_20261117 as entry
from scripts import step_continuous_daily_data_20261117 as step

PLAN, PRIOR, LEGACY = "a" * 64, "b" * 64, "c" * 64
NOW = datetime.fromisoformat("2026-11-17T12:00:00+08:00")


class ContinuousTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.case = self.root / "case"
        self.case.mkdir()
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, {"LIVE_TRADING_ENABLED": "false"}).start()
        for function in ("connect", "connect_ex"):
            patch.object(socket.socket, function, side_effect=AssertionError("ZERO_VENDOR_NETWORK")).start()
        patch.object(socket, "create_connection", side_effect=AssertionError("ZERO_VENDOR_NETWORK")).start()

    def budget(self, days=None):
        days = days or {"2026-11-10": {"calls": 20000, "rpc_upper_bound": 48000},
                        "2026-11-11": {"calls": 11041, "rpc_upper_bound": 11041}}
        legacy = {"schema": module.base.PRIOR_SCHEMA, "plan_sha256": LEGACY,
            "days": days, "calls_total": sum(item["calls"] for item in days.values()),
            "rpc_upper_bound_total": sum(item["rpc_upper_bound"] for item in days.values()),
            "daily_limit": 48000, "total_limit": 144000, "stopped": True,
            "live_trading_enabled": False, "last_observed_at": "2026-11-10T00:00:00+00:00"}
        raw = json.dumps(legacy).encode()
        old = module.base.carried_budget(raw, hashlib.sha256(raw).hexdigest(), PRIOR,
                                         expected_prior_plan_sha=LEGACY)
        snapshot = self.case / "predecessor-budget.json"
        entry.physical.create(snapshot, old)
        prior_sha = entry.physical.sha(snapshot)
        path = self.case / "vendor-budget.json"
        entry.physical.create(path, module.initial_budget(snapshot, prior_sha, PLAN, PRIOR))
        clock = {"now": NOW}
        guards = {"lease": True, "sdk": True}
        meter = module.ContinuousWireBudget(path, PLAN, prior_sha,
            lambda: guards["lease"], lambda: guards["sdk"], clock=lambda: clock["now"])
        sent, provider = [], {"code": "0"}
        transport = SimpleNamespace()

        def send(*args, **kwargs):
            saved = meter._load()
            sent.append((saved["wire_calls_total"], saved["rpc_upper_bound_total"]))

        transport.send_msg = send

        def login():
            transport.send_msg("FAKE_LOGIN")
            return SimpleNamespace(error_code=provider["code"])

        def query(**kwargs):
            transport.send_msg("FAKE_QUERY")
            result = SimpleNamespace(error_code=provider["code"], per_page_count=2000)
            result.next = lambda: transport.send_msg("FAKE_PAGE")
            return result

        vendor = SimpleNamespace(login=login, logout=login, query_stock_basic=query,
            query_trade_dates=query, query_history_k_data_plus=query, query_unapproved=query)
        return SimpleNamespace(meter=meter, clock=clock, sent=sent, path=path, snapshot=snapshot,
            prior_sha=prior_sha, transport=transport, vendor=vendor, provider=provider, guards=guards)

    def test_all_history_and_conservative_debt_carry_before_real_send(self):
        case = self.budget()
        before = case.snapshot.read_bytes()
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()
            case.vendor.logout()
        self.assertEqual(case.sent, [(1, 59042), (2, 59043)])
        self.assertEqual(case.snapshot.read_bytes(), before)
        saved = case.meter._load()
        self.assertEqual(saved["days"]["2026-11-10"]["carried_units"], 48000)
        self.assertEqual(saved["lineage"]["prior_window_total_limit"], 144000)
        self.assertIsNone(saved["lifetime_limit"])

    def test_lifetime_can_exceed_old_window_cap(self):
        days = {day: {"calls": 20000, "rpc_upper_bound": 48000}
                for day in ("2026-11-10", "2026-11-11", "2026-11-12")}
        case = self.budget(days)
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()
        self.assertEqual(case.sent, [(1, 144001)])

    def test_daily_last_unit_then_wait_and_next_shanghai_day_continue(self):
        case = self.budget({"2026-11-17": {"calls": 20000, "rpc_upper_bound": 47999}})
        with self.assertRaisesRegex(ValueError, "WIRE_DAILY_BUDGET_EXHAUSTED"):
            with case.meter.vendor_context(case.vendor, case.transport):
                case.vendor.login()
                case.vendor.logout()
        saved = case.meter._load()
        self.assertFalse(saved["stopped"])
        self.assertEqual(module.budget_state(saved, NOW), "WAITING_DAILY_BUDGET")
        self.assertEqual(case.sent, [(1, 48000)])
        case.clock["now"] = datetime.fromisoformat("2026-11-18T00:00:00+08:00")
        self.assertEqual(module.budget_state(saved, case.clock["now"]), "AVAILABLE")
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()
        self.assertEqual(case.sent[-1], (2, 48001))
        self.assertEqual(case.meter._load()["days"]["2026-11-17"]["rpc_upper_bound"], 48000)

    def test_provider_stop_stays_sticky_across_day_change(self):
        case = self.budget()
        case.provider["code"] = "10001011"
        with self.assertRaisesRegex(ValueError, "PROVIDER_DENIAL"):
            with case.meter.vendor_context(case.vendor, case.transport):
                case.vendor.login()
        case.clock["now"] = datetime.fromisoformat("2026-11-18T00:00:00+08:00")
        self.assertEqual(module.budget_state(case.meter._load(), case.clock["now"]),
                         "BLOCKED_PROVIDER_OR_TRANSPORT_STOP")
        with self.assertRaisesRegex(ValueError, "STICKY_STOP"):
            with case.meter.vendor_context(case.vendor, case.transport):
                case.vendor.login()
        self.assertEqual(len(case.sent), 1)

    def test_failed_transport_is_still_prepaid(self):
        case = self.budget()

        def failed(*args):
            self.assertEqual(case.meter._load()["wire_calls_total"], 1)
            raise OSError("FAKE_SEND_FAILURE")

        case.transport.send_msg = failed
        with self.assertRaises(OSError):
            with case.meter.vendor_context(case.vendor, case.transport):
                case.vendor.login()
        self.assertEqual(case.meter._load()["rpc_upper_bound_total"], 59042)

    def test_provider_retry_requires_explicit_bound_record_and_preserves_before(self):
        case = self.budget()
        value = case.meter._load()
        value.update(stopped=True, stop_code="WIRE_PROVIDER_DENIAL")
        entry.native.write_json(case.path, value)
        old_raw = case.path.read_bytes()
        request = {"action": "RETRY_PROVIDER_DENIAL", "basis": "EXPLICIT_OPERATOR_ACTION",
            "plan_sha256": PLAN, "budget_sha256": entry.physical.sha(case.path),
            "reason": "Synthetic operator reviewed supplier stop", "observed_at": NOW.isoformat()}
        entry.physical.create(self.case / "operator-retry-provider.json", request)
        plan = {"case": str(self.case), "predecessor": {"budget_sha256": case.prior_sha}}
        with patch.object(entry, "now", return_value=NOW):
            self.assertTrue(entry.operator_provider_retry(plan, PLAN))
            self.assertFalse(entry.operator_provider_retry(plan, PLAN))
        self.assertFalse(case.meter._load()["stopped"])
        self.assertEqual(case.meter._load()["wire_calls_total"], 0)
        archived = list((self.case / "operator-resolutions").glob("*/before-budget.json"))
        self.assertEqual(archived[0].read_bytes(), old_raw)
        self.assertEqual(case.sent, [])

    def test_operator_retry_cannot_clear_transport_integrity_stop(self):
        case = self.budget()
        value = case.meter._load()
        value.update(stopped=True, stop_code="WIRE_API_SCOPE_DENIED")
        entry.native.write_json(case.path, value)
        entry.physical.create(self.case / "operator-retry-provider.json", {
            "action": "RETRY_PROVIDER_DENIAL", "basis": "EXPLICIT_OPERATOR_ACTION",
            "plan_sha256": PLAN, "budget_sha256": entry.physical.sha(case.path),
            "reason": "Synthetic scope failure", "observed_at": NOW.isoformat()})
        with patch.object(entry, "now", return_value=NOW), self.assertRaisesRegex(ValueError, "RETRY_BINDING"):
            entry.operator_provider_retry({"case": str(self.case),
                "predecessor": {"budget_sha256": case.prior_sha}}, PLAN)
        self.assertTrue(case.meter._load()["stopped"])

    def test_operator_readiness_probes_closed_session_once_without_releasing_old_target(self):
        self.budget()
        observed = datetime.fromisoformat("2026-11-28T11:00:00+08:00")
        calendar = Calendar({"valid_from": "2026-08-01", "valid_through": "2026-12-31",
                             "weekday_closures": []})
        plan = {"base_case": str(self.case), "case": str(self.case / "generations/new"),
                "readiness_retry_seconds": 900}
        service = SimpleNamespace(now=lambda: observed, calendar=calendar,
            current={"data_end": "2026-11-20"}, state={"targets": {"2026-11-23": {"blocked": True}}})
        path = self.case / "operator-closed-day-readiness.json"
        entry.physical.create(path, {"schema": "qtrade.operator-closed-day-readiness.v1",
            "basis": "EXPLICIT_OPERATOR_ACTION", "plan_sha256": PLAN,
            "target_day": "2026-11-27", "observed_at": observed.isoformat()})
        old = self.case / "generations/old/readiness/2026-11-27/000000/outcome.json"
        entry.physical.create(old, {"observed_at": "2026-11-28T10:50:00+08:00"})
        writer = object()
        with patch.object(entry, "record_trigger"), patch.object(entry, "ensure_day") as ensure, \
                 patch.object(entry, "readiness", return_value=False) as probe:
            self.assertFalse(entry.operator_closed_day_readiness(service, plan, PLAN, writer))
            self.assertEqual(probe.call_count, 0)
            observed = datetime.fromisoformat("2026-11-28T11:05:00+08:00")
            self.assertTrue(entry.operator_closed_day_readiness(service, plan, PLAN, writer))
            self.assertFalse(entry.operator_closed_day_readiness(service, plan, PLAN, writer))
        probe.assert_called_once_with(service, plan, PLAN, "2026-11-27", writer, collecting=False)
        ensure.assert_called_once_with(service, plan, PLAN, "2026-11-27")
        result = self.case / "operator-readiness" / entry.physical.sha(path) / "result.json"
        self.assertEqual(entry.physical.read(result)["state"], "SOURCE_UNAVAILABLE")
        self.assertEqual(service.state["targets"], {"2026-11-23": {"blocked": True}})

    def test_operator_readiness_rejects_request_for_nontrading_day(self):
        observed = datetime.fromisoformat("2026-11-28T18:00:00+08:00")
        service = SimpleNamespace(now=lambda: observed, current={"data_end": "2026-11-20"},
            calendar=Calendar({"valid_from": "2026-08-01", "valid_through": "2026-12-31",
                               "weekday_closures": []}))
        path = self.case / "operator-closed-day-readiness.json"
        entry.physical.create(path, {"schema": "qtrade.operator-closed-day-readiness.v1",
            "basis": "EXPLICIT_OPERATOR_ACTION", "plan_sha256": PLAN,
            "target_day": "2026-11-28", "observed_at": observed.isoformat()})
        with patch.object(entry, "readiness") as probe:
            self.assertFalse(entry.operator_closed_day_readiness(
                service, {"base_case": str(self.case)}, PLAN, object()))
        probe.assert_not_called()
        result = self.case / "operator-readiness" / entry.physical.sha(path) / "result.json"
        self.assertEqual(entry.physical.read(result)["state"], "OPERATOR_READINESS_REJECTED")

    def test_changed_carry_fails_before_send(self):
        case = self.budget()
        saved = case.meter._load()
        saved["days"]["2026-11-10"]["carried_units"] -= 1
        entry.native.write_json(case.path, saved)
        with self.assertRaisesRegex(ValueError, "BUDGET_BALANCE"):
            with case.meter.vendor_context(case.vendor, case.transport):
                case.vendor.login()
        self.assertEqual(case.sent, [])

    def test_guards_and_clock_regression_fail_before_send(self):
        case = self.budget()
        case.guards["lease"] = False
        with self.assertRaisesRegex(ValueError, "CALLER_LEASE"):
            with case.meter.vendor_context(case.vendor, case.transport):
                case.vendor.login()
        case.guards["lease"] = True
        case.clock["now"] = datetime(2026, 11, 1, tzinfo=UTC)
        with self.assertRaisesRegex(ValueError, "CLOCK_REGRESSION"):
            with case.meter.vendor_context(case.vendor, case.transport):
                case.vendor.login()
        self.assertEqual(case.sent, [])

    def test_natural_and_late_backfill_remain_distinct(self):
        natural = module.trigger("2026-11-17", datetime.fromisoformat("2026-11-17T16:30:25+08:00"),
                                 "2026-11-16", "2026-11-16", None)
        late = module.trigger("2026-11-17", datetime.fromisoformat("2026-11-18T05:00:00+08:00"),
                              "2026-11-16", "2026-11-16", None)
        self.assertTrue(natural["natural_trigger_passed"])
        self.assertEqual(late["state"], "LATE_BACKFILL_TRIGGER")
        self.assertTrue(late["passed"])
        self.assertTrue(late["historical_backfill"])

    def test_calendar_boundary_is_real_wait(self):
        calendar = Calendar({"valid_from": "2026-08-01", "valid_through": "2026-12-31",
                             "weekday_closures": []})
        self.assertEqual(module.calendar_state(calendar, NOW), "AVAILABLE")
        self.assertEqual(module.calendar_state(calendar,
            datetime.fromisoformat("2027-01-01T00:00:00+08:00")), "WAITING_CALENDAR_VERSION")
        self.assertEqual(entry.native.next_missing(calendar, "2026-11-18",
            datetime.fromisoformat("2026-11-19T16:30:00+08:00")), "2026-11-19")

    def test_boundary_heartbeat_keeps_native_fields_and_unknown_expected_day(self):
        service = SimpleNamespace(now=lambda: NOW, public=self.root / "public",
            config={"start_after": "2026-11-06"}, save=lambda: None,
            current={"data_end": "2026-11-16", "version_id": "synthetic-version", "universe_count": 4423},
            state={"attempt_total": 624, "targets": {}, "progress": {"completed": 4423, "total": 4423}})
        plan = {"calendar": {"valid_through": "2026-11-16", "fixture": True},
                "retired_policy": {"refresh_year": 2026}}
        value = entry.boundary_health(service, "WAITING_CALENDAR_VERSION", plan, PLAN)
        self.assertEqual(value, entry.physical.read(service.public / "health.json"))
        self.assertIsNone(value["expected_complete_day"])
        self.assertIsNone(value["target_day"])
        self.assertEqual(value["attempt_total"], 624)
        self.assertEqual(value["target_attempts"], 0)
        self.assertEqual(value["consecutive_failures"], 0)
        self.assertEqual(value["qualification"], "QUALIFIED_CURRENT")
        self.assertIsNone(value["retry_not_before"])
        self.assertTrue(all(value[name] == expected for name, expected in entry.native.AUTHORITY.items()))

    def test_retired_policy_keeps_accepted_base_chain(self):
        template = {"refresh_year": 2026, "target_days": ["2026-11-09", "2026-11-10", "2026-11-11",
                    "2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18"]}
        original = copy.deepcopy(template)
        derived = module.derive_policy(template, "2026-11-20", "2026-11-19")
        self.assertTrue(set(template["target_days"]) <= set(derived["target_days"]))
        self.assertEqual(template, original)
        with self.assertRaisesRegex(ValueError, "POLICY_VERSION"):
            module.derive_policy(template, "2027-01-04", "2026-12-31")

    def test_probe_cost_uses_grant_clock(self):
        entry.queue.validate_probe_outcome({"state": "COMPLETED", "returncode": 0, "live_group": [],
            "vendor_grant_sha256": "a" * 64, "source_elapsed_seconds": 2,
            "queue_elapsed_seconds": 129, "elapsed_seconds": 132})
        with self.assertRaises(ValueError):
            entry.queue.validate_probe_outcome({"state": "COMPLETED", "returncode": 0, "live_group": [],
                "vendor_grant_sha256": "a" * 64, "source_elapsed_seconds": 66,
                "queue_elapsed_seconds": 0, "elapsed_seconds": 66})

    def test_new_grant_has_no_fictional_absolute_deadline(self):
        grant = {"schema": entry.GRANT_SCHEMA, "state": "VENDOR_LEASE_GRANTED", "plan_sha256": PLAN,
            "target_day": "2026-11-17", "phase": "READINESS", "child": {"pid": 11},
            "granted_monotonic_seconds": 129, "queue_elapsed_seconds": 128, "vendor_calls_before_grant": 0}
        entry.validate_grant(grant, plan={}, pin=PLAN, target="2026-11-17", child_pid=11, began=0, ended=132)

    def test_child_adapter_restores_all_original_bindings(self):
        original = step.queued.entry, step.queued.check_owner, step.queued.previous.validate_request
        with self.assertRaisesRegex(RuntimeError, "FIXTURE"):
            with step.adapter({"case": str(self.case), "base_case": str(self.case)}):
                self.assertIs(step.queued.check_owner, step.check_owner)
                raise RuntimeError("FIXTURE")
        self.assertEqual(original, (step.queued.entry, step.queued.check_owner,
                                    step.queued.previous.validate_request))

    def test_normal_entry_dispatches_only_supervisor(self):
        plan = {"case": str(self.case)}
        with patch.object(entry, "load", return_value=plan), patch.object(entry, "supervisor") as run:
            self.assertEqual(entry.main(["--plan", str(self.case / "plan.json"), "--plan-sha256", PLAN]), 0)
        run.assert_called_once_with(plan, PLAN)

    def test_interrupted_initial_budget_creation_finishes_same_handoff(self):
        case = self.budget()
        before = case.path.read_bytes()
        service = self.root / "service"
        state = {"active_attempt": None, "attempt_total": 620, "targets": {
            "2026-11-16": {"completed_at": NOW.isoformat(), "failures": 0,
                           "failure_events_since_progress_fix": 7}}}
        current = {"data_end": "2026-11-16", "version_id": "dataset", "acceptance_sha256": "d" * 64,
                   "contract_sha256": "e" * 64}
        entry.physical.create(service / "schedule/state.json", state)
        entry.physical.create(service / "public/current.json", current)
        old_fence = self.case / "old-fence.json"
        entry.physical.create(old_fence, {"original": True})
        entry.physical.create(self.case / "owner-result.json", {"state": "RESUME_STOP_REQUESTED"})
        plan = {"case": str(self.case), "service_root": str(service), "initial_data_end": "2026-11-16",
            "initial_dataset_id": "dataset", "retained_state": state, "carried_units": 59041,
            "predecessor": {"case": str(self.case), "budget_sha256": case.prior_sha,
                "plan_sha256": PRIOR, "released_fence_path": str(old_fence),
                "fence_sha256": entry.physical.sha(old_fence)}}
        with patch.object(entry.queue.acceptance, "verify_acceptance", return_value={
                "state": "PASSED", "dataset_id": "dataset"}):
            entry.initial_handoff(plan, PLAN)
        self.assertEqual(case.path.read_bytes(), before)
        self.assertEqual(entry.physical.read(self.case / "handoff.json")["state"], "HANDOFF_STOPPED")
        self.assertEqual(entry.physical.read(self.case / "handoff.json")["original_terminal_state"],
                         "RESUME_STOP_REQUESTED")

    def test_old_supervisor_replacement_retires_owner(self):
        admitted = {"owner": {"pid": 123, "start": "start"}, "instance": {"boot": "fixture"}}
        entry.physical.create(self.case / "supervisor.json", admitted)
        plan = {"case": str(self.case), "instance": admitted["instance"], "runtime_root": str(self.root),
                "supervisor": {"lease": "supervisor.lock"}}
        with patch.object(entry.physical, "process", return_value={"start": "start", "state": "S"}), \
             patch.object(entry.os, "getppid", return_value=999), self.assertRaisesRegex(ValueError, "SUPERVISOR_LOST"):
            entry.check_supervisor(plan)

    def test_new_supervisor_waits_for_live_owner_cleanup_tail_after_writers_release(self):
        service = self.root / "service"
        instance = {"boot": "fixture"}
        fence = service / "schedule/exclusive-data-owner/owner.json"
        entry.physical.create(fence, {"plan_sha256": PLAN, "instance": instance,
                                     "owner": {"pid": 123, "start": "old"}})
        plan = {"service_root": str(service), "instance": instance}
        with patch.object(entry.physical, "process", return_value={"start": "old", "state": "S"}):
            self.assertTrue(entry.previous_owner_running(plan, PLAN))
        with patch.object(entry.physical, "process", return_value={"start": "old", "state": "Z"}):
            self.assertFalse(entry.previous_owner_running(plan, PLAN))
        with patch.object(entry.physical, "process", return_value=None):
            self.assertFalse(entry.previous_owner_running(plan, PLAN))
        self.assertFalse((service / "owner-result.json").exists())
        self.assertFalse((service / "physical-cleanup.json").exists())
        fence.unlink()
        self.assertFalse(entry.previous_owner_running(plan, PLAN))

    def test_reconcile_dead_fence_preserves_publication_and_active_for_native_recovery(self):
        service_root = self.root / "service"
        session = self.case / "generations/new"
        old_session = self.case / "generations/old"
        old_session.mkdir(parents=True)
        session.mkdir()
        fence = service_root / "schedule/exclusive-data-owner"
        old = {"plan_sha256": PLAN, "instance": {"boot": "fixture"}, "case": str(old_session),
               "owner": {"pid": 123, "start": "old"}}
        entry.physical.create(fence / "owner.json", old)
        entry.physical.create(service_root / "schedule/publication.json", {"original": True})
        entry.physical.create(service_root / "schedule/state.json", {"active_attempt": {"id": "unknown"}})
        plan = {"case": str(self.case), "service_root": str(service_root), "instance": old["instance"]}
        with patch.object(entry.physical, "process", return_value=None), \
             patch.object(entry.physical, "identity", return_value={"pid": 456, "start": "new"}):
            result = entry.reconcile_generation(plan, PLAN, session)
        self.assertEqual(result["owner"]["pid"], 456)
        self.assertTrue((session / "retired-predecessor-fence/owner.json").exists())
        self.assertTrue((service_root / "schedule/publication.json").exists())
        self.assertEqual(entry.physical.read(service_root / "schedule/state.json")["active_attempt"], {"id": "unknown"})

    def test_native_publication_recovery_keeps_original_cas_logic(self):
        root = self.root / "service"
        entry.native.write_json(root / "public/current.json", {"new": True})
        entry.native.write_json(root / "schedule/publication.json", {
            "new_current_sha256": entry.physical.sha(root / "public/current.json"),
            "old_current_sha256": "f" * 64, "new_catalog": {"recovered": True}})
        service = SimpleNamespace(root=root, public=root / "public")
        entry.native.Service.recover_publication(service)
        self.assertEqual(entry.physical.read(root / "public/catalog.json"), {"recovered": True})
        self.assertFalse((root / "schedule/publication.json").exists())

    def test_native_unknown_child_outcome_stays_unknown(self):
        active = {"attempt_id": "old", "target_day": "2026-11-17"}
        failures = []
        service = SimpleNamespace(root=self.root, state={"active_attempt": active}, now=lambda: NOW,
                                  fail=lambda *args: failures.append(args))
        entry.native.Service.recover_interrupted(service)
        receipt = entry.physical.read(self.root / "attempts/old/recovered.json")
        self.assertEqual(receipt["status"], "INTERRUPTED_OUTCOME_UNKNOWN")
        self.assertIsNone(receipt["returncode"])
        self.assertEqual(failures[0][1], "INTERRUPTED_OUTCOME_UNKNOWN")

    @unittest.skipUnless(sys.platform == "linux", "Linux flock integration")
    def test_native_cleanup_tail_with_free_writers_still_waits_for_actual_pid_exit(self):
        import time

        runtime, service = self.root / "runtime", self.root / "service"
        runtime.mkdir()
        fence = service / "schedule/exclusive-data-owner/owner.json"
        fence.parent.mkdir(parents=True)
        code = """from pathlib import Path
import fcntl,json,os,sys,time
root=Path(sys.argv[1]);runtime=Path(sys.argv[2]);fence=Path(sys.argv[3])
handles=[(runtime/name).open('a+b') for name in sys.argv[4:]]
for handle in handles:fcntl.flock(handle,fcntl.LOCK_EX)
parts=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
fence.write_text(json.dumps({'plan_sha256':'a'*64,'instance':{'boot':'fixture'},'owner':{'pid':os.getpid(),'start':parts[19]}}))
for handle in handles:handle.close()
(root/'writers-released').write_text('ready')
while not (root/'finish-cleanup').exists():time.sleep(0.01)
(root/'physical-cleanup.json').write_text(json.dumps({'quiet':True}))
"""
        child = subprocess.Popen([sys.executable, "-c", code, str(self.root), str(runtime), str(fence),
                                  *entry.LOCKS[:2]])
        self.addCleanup(lambda: child.poll() is None and child.kill())
        until = time.monotonic() + 5
        while not (self.root / "writers-released").exists() and time.monotonic() < until:
            time.sleep(0.01)
        self.assertTrue((self.root / "writers-released").exists())
        self.assertTrue(all(not entry.physical.locks(runtime / name) for name in entry.LOCKS[:2]))
        plan = {"service_root": str(service), "instance": {"boot": "fixture"}}
        self.assertTrue(entry.previous_owner_running(plan, PLAN))
        self.assertFalse((self.root / "physical-cleanup.json").exists())
        (self.root / "finish-cleanup").write_text("continue")
        child.wait(timeout=5)
        self.assertEqual(child.returncode, 0)
        self.assertFalse(entry.previous_owner_running(plan, PLAN))
        self.assertTrue(entry.physical.read(self.root / "physical-cleanup.json")["quiet"])
        self.assertFalse((self.root / "owner-result.json").exists())

    @unittest.skipUnless(sys.platform == "linux", "Linux flock integration")
    def test_native_vendor_wait_has_no_debit_before_durable_grant(self):
        import fcntl
        import threading
        import time

        runtime, folder = self.root / "runtime", self.root / "readiness"
        runtime.mkdir()
        path = runtime / entry.LOCKS[2]
        handle = path.open("a+b")
        self.addCleanup(handle.close)
        # A separate process owns the conflicting flock, matching P3 contention.
        code = "import fcntl,sys,time; f=open(sys.argv[1],'a+b'); fcntl.flock(f,fcntl.LOCK_EX); print('held',flush=True); time.sleep(60)"
        blocker = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: blocker.poll() is None and blocker.kill())
        self.assertEqual(blocker.stdout.readline().strip(), "held")
        result = []
        plan = {"runtime_root": str(runtime), "vendor_queue": {"poll_seconds": 0.01}}
        args = SimpleNamespace(target_day="2026-11-17", phase="READINESS")
        with patch.object(step.queued, "check_owner", return_value={"pid": os.getpid()}):
            thread = threading.Thread(target=lambda: result.append(step.queued.acquire_vendor(
                handle, plan=plan, pin=PLAN, args=args, folder=folder, sequence=1)))
            thread.start()
            time.sleep(0.1)
            self.assertEqual(result, [])
            self.assertFalse((folder / "vendor-grants/001.json").exists())
            self.assertFalse((self.case / "vendor-budget.json").exists())
            blocker.terminate()
            blocker.wait(timeout=5)
            thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result[0]["vendor_calls_before_grant"], 0)
        self.assertTrue((folder / "vendor-grants/001.json").exists())
        fcntl.flock(handle, fcntl.LOCK_UN)


if __name__ == "__main__":
    unittest.main()
