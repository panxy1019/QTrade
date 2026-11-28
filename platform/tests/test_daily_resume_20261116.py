"""Specific regressions for instance migration, preserved debt and natural clocks."""

from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy
import hashlib
import json
import os
import unittest
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from qtrade.research import vendor_wire_budget_20261110 as old_wire
from scripts import run_daily_resume_20261116 as entry
from scripts import step_daily_resume_20261116 as step

PIN = "c" * 64
PRIOR_PIN = "b" * 64
OPENED = datetime.fromisoformat("2026-11-16T22:00:00+08:00")


class DailyResumeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name).resolve()
        self.case, self.root, self.runtime, prior = (
            base / name for name in ("case", "data", "runtime", "prior")
        )
        self.case.mkdir()
        self.runtime.mkdir()
        legacy = {
            "schema": old_wire.PRIOR_SCHEMA,
            "plan_sha256": "a" * 64,
            "days": {
                "2026-11-09": {"calls": 5481, "rpc_upper_bound": 11042},
                "2026-11-10": {"calls": 18200, "rpc_upper_bound": 47999},
            },
            "calls_total": 23681,
            "rpc_upper_bound_total": 59041,
            "daily_limit": 48000,
            "total_limit": 144000,
            "stopped": True,
            "live_trading_enabled": False,
            "last_observed_at": "2026-11-10T13:59:35+00:00",
        }
        raw = json.dumps(legacy).encode()
        budget = old_wire.carried_budget(
            raw, hashlib.sha256(raw).hexdigest(), PRIOR_PIN, expected_prior_plan_sha="a" * 64
        )
        budget["days"].update(
            {
                "2026-11-14": {"carried_units": 0, "wire_calls": 17839, "rpc_upper_bound": 17839},
                "2026-11-15": {"carried_units": 0, "wire_calls": 24781, "rpc_upper_bound": 24781},
            }
        )
        budget.update(
            wire_calls_total=42620,
            rpc_upper_bound_total=101661,
            last_observed_at="2026-11-15T02:10:41+00:00",
        )
        entry.physical.create(prior / "vendor-budget.json", budget)
        self.state = {
            "active_attempt": None,
            "attempt_total": 4231,
            "targets": {"2026-11-13": {"attempts": 224, "completed_at": "fixture"}},
        }
        self.current = {"data_end": "2026-11-13", "version_id": "e" * 64}
        entry.physical.create(self.root / "schedule/state.json", self.state)
        entry.physical.create(self.root / "public/current.json", self.current)
        self.old_instance = {
            "boot_id": "fixture",
            "pid_namespace": "pid:[old]",
            "mount_namespace": "mnt:[old]",
            "pid1_start": "old",
        }
        self.instance = {**self.old_instance, "pid_namespace": "pid:[new]"}
        owner = {"pid": 900000001, "start": "old-start", "state": "R"}
        fence = {
            "owner": owner,
            "plan_sha256": PRIOR_PIN,
            "case": str(prior),
            "instance": self.old_instance,
            "automatic_stale_eviction": False,
        }
        fence_path = self.root / "schedule/exclusive-data-owner/owner.json"
        entry.physical.create(fence_path, fence)
        calendar = base / "calendar.json"
        entry.physical.create(
            calendar,
            {
                "valid_from": "2026-01-01",
                "valid_through": "2026-12-31",
                "timezone": "Asia/Shanghai",
                "sources": [{"name": "SYNTHETIC_TEST_ONLY"}],
                "weekday_closures": [],
                "limitation": "SYNTHETIC_TEST_ONLY",
            },
        )
        self.config = {
            **entry.NATIVE_BOUNDS,
            "calendar_path": str(calendar),
            "calendar_sha256": entry.physical.sha(calendar),
        }
        self.plan = {
            "schema": entry.SCHEMA,
            "state": "FROZEN",
            "case": str(self.case),
            "service_root": str(self.root),
            "runtime_root": str(self.runtime),
            "instance": self.instance,
            "authority": {
                "basis": "USER_CONTINUOUS_DATA_SYNC_AND_P08_EXECUTION",
                "previous_instance_no_longer_writes": True,
                "fresh_hash_approval_claimed": False,
            },
            "target_days": ["2026-11-16", "2026-11-17", "2026-11-18"],
            "backlog_days": ["2026-11-16"],
            "future_days": ["2026-11-17", "2026-11-18"],
            "initial_data_end": "2026-11-13",
            "initial_dataset_id": "e" * 64,
            "start_not_after": "2026-11-17T12:00:00+08:00",
            "absolute_deadline": "2026-11-19T08:00:00+08:00",
            "maximum_runtime_seconds": 259200,
            "daily_limit": 48000,
            "total_limit": 144000,
            "calendar_sha256": self.config["calendar_sha256"],
            "capacity_forecast": {"carried_units": 101661, "new_wire_units": 33000},
            "predecessor": {
                "case": str(prior),
                "plan_sha256": PRIOR_PIN,
                "budget_sha256": entry.physical.sha(prior / "vendor-budget.json"),
                "owner": owner,
                "instance": self.old_instance,
                "fence": fence,
                "fence_sha256": entry.physical.sha(fence_path),
                "pins": {
                    str(prior / "vendor-budget.json"): entry.physical.sha(
                        prior / "vendor-budget.json"
                    )
                },
            },
            "policies": {day: {} for day in ("2026-11-16", "2026-11-17", "2026-11-18")},
            **{
                key: False
                for key in (
                    "live_trading_enabled",
                    "paper_authority",
                    "rolling_enabled",
                    "research_fit_allowed",
                    "automatic_restart",
                    "automatic_extension",
                )
            },
        }

    def preflight_context(self, *, owned=False):
        stack = ExitStack()
        stack.enter_context(
            patch.object(entry.physical, "instance_identity", lambda: self.instance)
        )
        stack.enter_context(patch.object(entry.physical, "process", lambda _: None))
        stack.enter_context(patch.object(entry, "namespace_members", lambda _: []))
        stack.enter_context(
            patch.object(entry, "lease_holders", lambda _: {os.getpid()} if owned else set())
        )
        return stack

    def test_load_requires_frozen_new_source_and_unchanged_scope(self):
        path = self.case / "plan.json"
        entry.physical.create(path, self.plan)
        with patch.object(
            entry, "__file__", str(self.case / "source/scripts/run_daily_resume_20261116.py")
        ):
            self.assertEqual(entry.load(path, entry.physical.sha(path)), self.plan)
            with self.assertRaisesRegex(ValueError, "PLAN_PIN"):
                entry.load(path, "f" * 64)

    def test_preflight_is_read_only_and_keeps_unfinished_old_identity(self):
        pins = {path: entry.physical.sha(path) for path in self.root.rglob("*.json")}
        with self.preflight_context():
            self.assertEqual(entry.migration_preflight(self.plan)["rpc_upper_bound_total"], 101661)
        self.assertEqual(
            pins, {path: entry.physical.sha(path) for path in self.root.rglob("*.json")}
        )
        self.assertFalse((Path(self.plan["predecessor"]["case"]) / "owner-result.json").exists())

    def test_live_owner_namespace_lease_and_publication_refuse_migration(self):
        with self.preflight_context():
            with (
                patch.object(
                    entry.physical, "process", lambda _: self.plan["predecessor"]["owner"]
                ),
                self.assertRaisesRegex(ValueError, "PREVIOUS_OWNER_ALIVE"),
            ):
                entry.migration_preflight(self.plan)
            with (
                patch.object(entry, "namespace_members", lambda _: [{"pid": 1}]),
                self.assertRaisesRegex(ValueError, "PREVIOUS_NAMESPACE_ALIVE"),
            ):
                entry.migration_preflight(self.plan)
            with (
                patch.object(entry, "lease_holders", lambda _: {1234}),
                self.assertRaisesRegex(ValueError, "LEASE_CONFLICT"),
            ):
                entry.migration_preflight(self.plan)
            entry.physical.create(self.root / "schedule/publication.json", {"active": True})
            with self.assertRaisesRegex(ValueError, "PUBLICATION_OR_ATTEMPT_ACTIVE"):
                entry.migration_preflight(self.plan)

    def test_fence_migration_requires_owned_leases_and_archives_exact_bytes(self):
        path = self.root / "schedule/exclusive-data-owner/owner.json"
        before = path.read_bytes()
        with self.preflight_context(), self.assertRaisesRegex(ValueError, "WRITER_LEASE_CONFLICT"):
            entry.install_fence(self.plan, PIN)
        with self.preflight_context(owned=True):
            fence = entry.install_fence(self.plan, PIN)
        self.assertEqual((self.case / "predecessor-fence-owner.json").read_bytes(), before)
        self.assertEqual((self.case / "predecessor-fence/owner.json").read_bytes(), before)
        self.assertEqual(entry.physical.read(path), fence)
        self.assertEqual(fence["plan_sha256"], PIN)

    def test_continued_meter_preserves_all_101661_units_and_original_59041_debt(self):
        source = Path(self.plan["predecessor"]["case"]) / "vendor-budget.json"
        snapshot = self.case / "predecessor-budget.json"
        entry.copy_exact(source, snapshot, self.plan["predecessor"]["budget_sha256"])
        budget = entry.wire.continued_budget(
            snapshot,
            entry.physical.sha(snapshot),
            PIN,
            expected_prior_plan_sha256=PRIOR_PIN,
            total_limit=144000,
        )
        path = self.case / "vendor-budget.json"
        entry.physical.create(path, budget)
        meter = entry.wire.ContinuationWireBudget(
            path,
            PIN,
            entry.physical.sha(snapshot),
            lambda: True,
            lambda: True,
            total_limit=144000,
            clock=lambda: OPENED,
        )
        meter._debit("login")
        value = entry.physical.read(path)
        self.assertEqual(value["rpc_upper_bound_total"], 101662)
        self.assertEqual(value["wire_calls_total"], 1)
        self.assertEqual(
            sum(value["days"][day]["carried_units"] for day in ("2026-11-09", "2026-11-10")), 59041
        )
        self.assertEqual(value["days"]["2026-11-15"]["carried_units"], 24781)
        self.assertEqual(entry.physical.sha(source), self.plan["predecessor"]["budget_sha256"])

    def test_backfill_admission_accepts_nov16_after_close_and_preserves_state(self):
        before = copy.deepcopy(self.state)
        entry.validate_state(self.plan, self.state, self.current, self.config, OPENED)
        self.assertEqual(before, self.state)
        with self.assertRaisesRegex(ValueError, "START_EXPIRED"):
            entry.validate_state(
                self.plan, self.state, self.current, self.config, entry.natural.cutoff("2026-11-17")
            )

    def test_backfill_is_explicit_and_future_days_require_actual_1630_clock(self):
        backfill = entry.trigger(self.plan, "2026-11-16", OPENED, "2026-11-13", None)
        self.assertTrue(backfill["historical_backfill"])
        self.assertFalse(backfill["natural_trigger_claimed"])
        for day, previous_day in (("2026-11-17", "2026-11-16"), ("2026-11-18", "2026-11-17")):
            observed = entry.natural.cutoff(day)
            result = entry.trigger(
                self.plan, day, observed + timedelta(seconds=10), previous_day, None
            )
            self.assertTrue(result["passed"])
            self.assertFalse(result["historical_backfill"])
            self.assertFalse(
                entry.trigger(self.plan, day, observed + timedelta(seconds=61), previous_day, None)[
                    "passed"
                ]
            )
            with self.assertRaisesRegex(ValueError, "TRIGGER_NOT_DUE"):
                entry.trigger(self.plan, day, observed - timedelta(seconds=1), previous_day, None)

    def test_child_adapter_binds_resume_entry_and_restores_after_failure(self):
        old_entry = step.previous.entry
        old_validate = step.previous.validate_request

        def original(*_):
            self.assertIs(step.previous.entry, entry)
            self.assertIs(step.previous.validate_request, step.validate_request)
            self.assertIs(step.previous.wire, entry.wire)
            raise ValueError("synthetic-error")

        with (
            patch.object(step.previous, "run", original),
            self.assertRaisesRegex(ValueError, "synthetic-error"),
        ):
            step.run(None, self.plan, PIN)
        self.assertIs(step.previous.entry, old_entry)
        self.assertIs(step.previous.validate_request, old_validate)

    def test_native_command_adapter_uses_new_child_and_restores_config(self):
        outer = self

        class Service:
            config = {"original": True}

            def child(self, target, phase):
                outer.assertEqual(self.config["command_argv"][3], entry.STEP_MODULE)
                raise ValueError("synthetic-error")

            def health(self, state, **kwargs):
                return {"state": state}

        service = Service()
        original = entry.maintenance.STEP_MODULE
        with (
            patch.object(entry.maintenance, "policy_for", lambda *_: None),
            entry.commands(service, self.plan, PIN, []),
            self.assertRaisesRegex(ValueError, "synthetic-error"),
        ):
            service.child("2026-11-16", "COLLECT")
        self.assertEqual(service.config, {"original": True})
        self.assertEqual(entry.maintenance.STEP_MODULE, original)

    def test_new_guards_check_current_source_and_local_runtime_without_old_instance_guard(self):
        source = self.case / "source/scripts/run_unified_daily_service.py"
        source.parent.mkdir(parents=True)
        source.write_text("# synthetic pinned source\n")
        config = self.root / "config.json"
        entry.physical.create(config, self.config)
        self.plan.update(
            source_files={"scripts/run_unified_daily_service.py": entry.physical.sha(source)},
            sdk_pins={str(source): entry.physical.sha(source)},
            protected_pins={},
            config_sha256=entry.physical.sha(config),
        )
        with ExitStack() as stack:
            stack.enter_context(patch.object(entry.sys, "platform", "linux"))
            stack.enter_context(
                patch.object(entry.physical, "instance_identity", lambda: self.instance)
            )
            old_guard = stack.enter_context(
                patch.object(entry.physical, "guards", side_effect=AssertionError)
            )
            local_guard = stack.enter_context(patch.object(entry.native, "require_local_lock_root"))
            stack.enter_context(patch.object(entry.native, "__file__", str(source)))
            stack.enter_context(patch.object(entry, "policy_for", lambda *_: None))
            entry.guards(self.plan)
            old_guard.assert_not_called()
            local_guard.assert_called_once_with(self.runtime)


if __name__ == "__main__":
    unittest.main()
