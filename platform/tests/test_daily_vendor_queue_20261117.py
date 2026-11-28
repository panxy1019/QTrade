"""Real-lock and zero-vendor regressions for the DATA-only queue contract."""

from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy
import os
import sys
import threading
import time
import unittest
from contextlib import ExitStack
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from scripts import extend_dynamic_pool as extension
from scripts import run_daily_vendor_queue_20261117 as entry
from scripts import step_daily_vendor_queue_20261117 as step
from tests import test_daily_resume_20261116 as original


class VendorQueueTests(unittest.TestCase):
    def setUp(self):
        self.fixture = original.DailyResumeTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.case, self.root, self.runtime = (
            self.fixture.case,
            self.fixture.root,
            self.fixture.runtime,
        )
        self.plan = copy.deepcopy(self.fixture.plan)
        self.plan.update(
            schema="qtrade.daily-vendor-queue.v1",
            initial_data_end="2026-11-16",
            target_days=["2026-11-17", "2026-11-18"],
            future_days=["2026-11-17", "2026-11-18"],
            backlog_days=[],
            vendor_queue=entry.QUEUE_CONTRACT.copy(),
            qualified_nov16_pins={},
        )
        self.plan["predecessor"]["instance"] = self.plan["instance"]
        self.folder = self.case / "readiness/2026-11-17/000"
        self.args = SimpleNamespace(target_day="2026-11-17", phase="COLLECT")

    def test_load_accepts_only_remaining_two_future_sessions(self):
        path = self.case / "plan.json"
        entry.physical.create(path, self.plan)
        with patch.object(
            entry, "__file__", str(self.case / "source/scripts/run_daily_vendor_queue_20261117.py")
        ):
            self.assertEqual(entry.load(path, entry.physical.sha(path)), self.plan)

    def test_qualified_handoff_preserves_all_existing_counters(self):
        state = copy.deepcopy(self.fixture.state)
        state["targets"]["2026-11-16"] = {
            "completed_at": "2026-11-17T05:00:00+08:00",
            "blocked": False,
            "attempts": 620,
            "failures": 0,
            "failure_events_since_progress_fix": 7,
        }
        self.plan["retained_state"] = copy.deepcopy(state)
        current = {
            "data_end": "2026-11-16",
            "version_id": "e" * 64,
            "acceptance_sha256": "a" * 64,
            "contract_sha256": "b" * 64,
        }
        before = copy.deepcopy(state)
        with patch.object(
            entry.acceptance,
            "verify_acceptance",
            lambda *_: {"state": "PASSED", "dataset_id": "e" * 64},
        ):
            entry.validate_state(
                self.plan,
                state,
                current,
                self.fixture.config,
                datetime.fromisoformat("2026-11-17T08:00:00+08:00"),
            )
        self.assertEqual(state, before)

    def test_queue_checks_deadline_before_any_lock_or_sdk(self):
        entry.physical.create(
            self.case / "window.json",
            {"opened_at": "2026-11-17T05:00:00+08:00", "deadline_at": "2026-11-17T06:00:00+08:00"},
        )
        entry.physical.create(
            self.case / "owner-admitted.json", {"owner": {"pid": 123, "start": "fixture"}}
        )
        with (
            patch.object(entry, "now", lambda: datetime.fromisoformat("2026-11-17T07:00:00+08:00")),
            self.assertRaisesRegex(ValueError, "QUEUE_DEADLINE"),
        ):
            step.check_owner(self.plan, original.PIN)
        self.assertFalse((self.case / "vendor-budget.json").exists())

    def test_admission_wait_keeps_original_start_cutoff(self):
        with (
            patch.object(entry, "now", lambda: datetime.fromisoformat("2026-11-17T16:30:00+08:00")),
            patch.object(entry, "guards", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "START_EXPIRED"),
        ):
            entry.check_admission_vendor_wait(self.plan)
        self.assertFalse((self.case / "vendor-budget.json").exists())

    @unittest.skipUnless(sys.platform == "linux", "Actual flock contention requires Linux")
    def test_owner_queues_before_budget_and_fence_with_both_writers_retained(self):
        import fcntl

        path = self.runtime / entry.LOCKS[2]
        checks, failures = [], []

        def check(_plan):
            checks.append("owned-writer-check")
            self.assertFalse((self.case / "vendor-budget.json").exists())
            self.assertFalse((self.case / "owner-vendor-grant.json").exists())

        with path.open("a+b") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                time.sleep(0.3)
                if (self.case / "owner-vendor-grant.json").exists():
                    failures.append("grant while contended")
                fcntl.flock(holder, fcntl.LOCK_UN)

            thread = threading.Thread(target=release)
            thread.start()
            self.addCleanup(thread.join)
            with (
                patch.object(entry, "check_admission_vendor_wait", check),
                patch.object(entry, "migration_preflight") as preflight,
                entry.owner_vendor_lease(self.plan),
            ):
                grant = entry.physical.read(self.case / "owner-vendor-grant.json")
                self.assertEqual(grant["vendor_calls_before_grant"], 0)
                self.assertIs(grant["budget_created"], False)
                self.assertGreaterEqual(grant["queue_elapsed_seconds"], 0.3)
                preflight.assert_called_with(self.plan, owned=True, vendor_owned=True)
            thread.join()
        self.assertEqual(failures, [])
        self.assertGreaterEqual(len(checks), 3)
        self.assertFalse((self.case / "vendor-budget.json").exists())

    @unittest.skipUnless(sys.platform == "linux", "Actual flock contention requires Linux")
    def test_default_session_still_rejects_busy_lock_without_sdk(self):
        import fcntl

        lock = self.runtime / entry.LOCKS[2]
        calls = []
        vendor = SimpleNamespace(
            login=lambda: calls.append("login"), logout=lambda: calls.append("logout")
        )
        with lock.open("a") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (
                self.assertRaises(BlockingIOError),
                extension.data_vendor_session(vendor, root=self.folder, lease_path=lock),
            ):
                self.fail("busy default session entered")
        self.assertEqual(calls, [])

    @unittest.skipUnless(sys.platform == "linux", "Actual flock contention requires Linux")
    def test_real_queue_waits_zero_vendor_then_records_grant_before_login(self):
        import fcntl

        lock = self.runtime / entry.LOCKS[2]
        grant_path = self.folder / "vendor-grants/001.json"
        calls, failures = [], []

        def login():
            self.assertTrue(grant_path.exists())
            calls.append("login")
            return SimpleNamespace(error_code="0")

        vendor = SimpleNamespace(login=login, logout=lambda: calls.append("logout"))
        with lock.open("a") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                time.sleep(0.3)
                if calls:
                    failures.append("vendor called while waiting")
                fcntl.flock(holder, fcntl.LOCK_UN)

            thread = threading.Thread(target=release)
            thread.start()
            self.addCleanup(thread.join)

            def acquire(handle):
                step.acquire_vendor(
                    handle,
                    plan=self.plan,
                    pin=original.PIN,
                    args=self.args,
                    folder=self.folder,
                    sequence=1,
                )

            with (
                patch.object(
                    step, "check_owner", lambda *_: {"pid": os.getppid(), "start": "fixture"}
                ),
                extension.data_vendor_session(
                    vendor, root=self.folder, lease_path=lock, acquire=acquire
                ),
            ):
                self.assertEqual(calls, ["login"])
            thread.join()
        self.assertEqual(failures, [])
        self.assertEqual(calls, ["login", "logout"])
        grant = entry.physical.read(grant_path)
        self.assertGreaterEqual(grant["queue_elapsed_seconds"], 0.3)
        self.assertEqual(grant["vendor_calls_before_grant"], 0)
        self.assertFalse((self.case / "vendor-budget.json").exists())

    def test_readiness_queue_over_sixty_seconds_keeps_source_clock_separate(self):
        self.plan["absolute_deadline"] = "2026-11-19T08:00:00+08:00"
        (self.case / "source").mkdir()
        clock = {"value": 0.0}
        health = []
        folder = self.folder
        outer = self

        class Process:
            pid, returncode, polls = 424242, 0, 0

            def poll(self):
                self.polls += 1
                return None if self.polls <= 2 else 0

        process = Process()

        def spawn(*_args, **kwargs):
            outer.assertEqual(kwargs["pass_fds"], (99,))
            clock["value"] = 120.0
            return process

        class Stop:
            def is_set(self):
                return False

            def wait(self, _seconds):
                if clock["value"] == 120:
                    clock["value"] = 131.0
                    entry.physical.create(
                        folder / "vendor-grants/001.json",
                        {
                            "schema": entry.GRANT_SCHEMA,
                            "state": "VENDOR_LEASE_GRANTED",
                            "plan_sha256": original.PIN,
                            "target_day": "2026-11-17",
                            "phase": "READINESS",
                            "child": {"pid": process.pid, "start": "fixture"},
                            "granted_at": "2026-11-17T16:32:10+08:00",
                            "granted_monotonic_seconds": 130.0,
                            "queue_elapsed_seconds": 129.0,
                            "vendor_calls_before_grant": 0,
                        },
                    )
                    entry.physical.create(
                        folder / "result.json",
                        {
                            "state": "FRESH_TARGET_DAY_SOURCE_READY",
                            "target_day": "2026-11-17",
                            "plan_sha256": original.PIN,
                            "vendor_grant_sha256": entry.physical.sha(
                                folder / "vendor-grants/001.json"
                            ),
                        },
                    )
                else:
                    clock["value"] = 132.0

        service = SimpleNamespace(stop=Stop(), health=lambda state, **_: health.append(state))
        with ExitStack() as stack:
            stack.enter_context(patch.object(entry.time, "monotonic", lambda: clock["value"]))
            stack.enter_context(patch.object(entry.native.subprocess, "Popen", spawn))
            stack.enter_context(
                patch.object(entry.native, "terminate_child", side_effect=AssertionError)
            )
            stack.enter_context(patch.object(entry.physical, "live_process_group", lambda _: []))
            stack.enter_context(
                patch.object(
                    entry, "now", lambda: datetime.fromisoformat("2026-11-17T16:32:12+08:00")
                )
            )
            result = entry.probe(
                service,
                self.plan,
                original.PIN,
                "2026-11-17",
                0,
                SimpleNamespace(fileno=lambda: 99),
                datetime.fromisoformat("2026-11-19T08:00:00+08:00"),
            )
        self.assertEqual(result["state"], "FRESH_TARGET_DAY_SOURCE_READY")
        outcome = entry.physical.read(folder / "outcome.json")
        self.assertEqual(outcome["elapsed_seconds"], 132)
        self.assertEqual(outcome["queue_elapsed_seconds"], 129)
        self.assertEqual(outcome["source_elapsed_seconds"], 2)
        self.assertEqual(health, ["WAITING_VENDOR", "RUNNING"])

    def test_queue_outcome_rejects_long_source_execution(self):
        with self.assertRaisesRegex(ValueError, "READINESS_FAILED"):
            entry.validate_probe_outcome(
                {
                    "state": "COMPLETED",
                    "returncode": 0,
                    "live_group": [],
                    "elapsed_seconds": 200,
                    "queue_elapsed_seconds": 120,
                    "source_elapsed_seconds": 80,
                    "vendor_grant_sha256": "a" * 64,
                }
            )

    def test_owner_adapter_restores_scope_and_probe(self):
        old_probe, old_state = entry.resume.maintenance.probe, entry.resume.COMPLETED
        with entry.adapter():
            self.assertIs(entry.resume.maintenance.probe, entry.probe)
            self.assertEqual(entry.resume.COMPLETED, entry.COMPLETED)
        self.assertIs(entry.resume.maintenance.probe, old_probe)
        self.assertEqual(entry.resume.COMPLETED, old_state)


if __name__ == "__main__":
    unittest.main()
