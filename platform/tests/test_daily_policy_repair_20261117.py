"""Policy-repair regressions preserving the exhausted numbered history."""

from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from qtrade.research import policy_repair_resolution_20261117 as resolution
from scripts import run_daily_policy_repair_20261117 as entry
from scripts import step_daily_policy_repair_20261117 as step
from tests import test_daily_resume_20261116 as original


class PolicyRepairTests(unittest.TestCase):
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
        prior = Path(self.plan["predecessor"]["case"])
        released = prior / "released-fence"
        (self.root / "schedule/exclusive-data-owner").rename(released)
        entry.physical.create(
            prior / "owner-result.json",
            {"state": "RESUME_STOP_REQUESTED", "admitted": True, "plan_sha256": original.PRIOR_PIN},
        )
        entry.physical.create(prior / "physical-cleanup.json", {"quiet": True, "groups": {}})
        budget_path = prior / "vendor-budget.json"
        budget = entry.physical.read(budget_path)
        budget["days"].update(
            {
                "2026-11-16": {"carried_units": 0, "wire_calls": 3523, "rpc_upper_bound": 3523},
                "2026-11-17": {"carried_units": 0, "wire_calls": 4990, "rpc_upper_bound": 4990},
            }
        )
        budget.update(
            wire_calls_total=51133,
            rpc_upper_bound_total=110174,
            last_observed_at="2026-11-16T17:01:23+00:00",
        )
        entry.native.write_json(budget_path, budget)
        self.plan["predecessor"].update(
            instance=self.fixture.instance,
            released_fence_path=str(released / "owner.json"),
            budget_sha256=entry.physical.sha(budget_path),
        )
        self.plan["predecessor"]["pins"] = {str(budget_path): entry.physical.sha(budget_path)}
        self.plan.update(
            schema="qtrade.daily-policy-repair.v1",
            recovery_kind="QUIET_SAME_INSTANCE_POLICY_REPAIR",
        )
        self.plan["capacity_forecast"]["carried_units"] = 110174
        self.version = self.root / "versions" / resolution.DAY
        refs = {
            "contract.json": {"dataset_id": "d" * 64, "end": resolution.DAY},
            "master.json": {"rows": []},
            "calendar.json": {},
            "extension-plan.json": {},
        }
        for name, value in refs.items():
            entry.physical.create(self.version / name, value)
        for number in range(1, 4):
            entry.physical.create(
                self.version / "symbol-attempts" / resolution.CODE / f"{number:03d}.json",
                {
                    "code": resolution.CODE,
                    "attempt": number,
                    "state": "FAILED",
                    "error_code": "RETIRED_FORWARD_BASE_ORDER",
                },
            )
        spec = {
            "dataset_root": str(self.version),
            "target_day": resolution.DAY,
            "code": resolution.CODE,
            "maximum_capture_attempts": 3,
            "references": {name: resolution.daily.pin(self.version / name) for name in refs},
            "failed_receipts": {
                path.relative_to(self.version).as_posix(): resolution.daily.pin(path)
                for path in resolution.daily._receipts(self.version, resolution.CODE)
            },
        }
        self.plan["resolution"] = spec

    def test_same_instance_quiet_preflight_keeps_budget_and_ignores_unrelated_namespace_processes(
        self,
    ):
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(entry.physical, "instance_identity", lambda: self.fixture.instance)
            )
            stack.enter_context(patch.object(entry.physical, "process", lambda _: None))
            stack.enter_context(patch.object(entry.resume, "lease_holders", lambda _: set()))
            namespace = stack.enter_context(
                patch.object(entry.resume, "namespace_members", side_effect=AssertionError)
            )
            self.assertEqual(entry.migration_preflight(self.plan)["rpc_upper_bound_total"], 110174)
            namespace.assert_not_called()

    def test_load_accepts_new_fixed_repair_identity(self):
        path = self.case / "plan.json"
        entry.physical.create(path, self.plan)
        with patch.object(
            entry, "__file__", str(self.case / "source/scripts/run_daily_policy_repair_20261117.py")
        ):
            self.assertEqual(entry.load(path, entry.physical.sha(path)), self.plan)

    def test_original_three_failures_remain_required_and_unchanged(self):
        pins = copy.deepcopy(self.plan["resolution"]["failed_receipts"])
        resolution.checked_inputs(self.version, self.plan["resolution"])
        self.assertEqual(pins, {name: resolution.daily.pin(self.version / name) for name in pins})
        first = self.version / next(iter(pins))
        entry.native.write_json(first, {"state": "SUCCEEDED"})
        with self.assertRaisesRegex(ValueError, "FAILED_RECEIPT_CHANGED"):
            resolution.checked_inputs(self.version, self.plan["resolution"])

    def test_unknown_capture_intents_consume_the_three_start_bound(self):
        case = self.case / "resolution-capture"
        with (
            patch.object(resolution.retired, "read_policy", lambda *_: {}),
            patch.object(resolution.retired, "eligible_base", lambda *_: {}),
        ):
            for number in range(1, 4):
                self.assertEqual(
                    resolution.begin_capture(
                        self.version,
                        case,
                        Path("fixture"),
                        "f" * 64,
                        self.plan["resolution"],
                        assert_admission=lambda: None,
                    ),
                    number,
                )
            with self.assertRaisesRegex(ValueError, "CAPTURE_ATTEMPTS_EXHAUSTED"):
                resolution.begin_capture(
                    self.version,
                    case,
                    Path("fixture"),
                    "f" * 64,
                    self.plan["resolution"],
                    assert_admission=lambda: None,
                )
        self.assertEqual(len(list((case / "intents").glob("*.json"))), 3)
        self.assertFalse((case / "attempts").exists())
        self.assertEqual(len(resolution.daily._receipts(self.version, resolution.CODE)), 3)

    def test_progress_accounts_for_explicit_proof_without_resetting_numbered_attempts(self):
        old = {
            "status": "IN_PROGRESS",
            "failed_symbols": [resolution.CODE],
            "pending_symbols": ["sh.600070"],
            "progress": {"completed": 44, "total": 4423, "failed": 1},
        }
        with (
            patch.object(resolution, "NATIVE_PROGRESS", lambda *_args, **_kwargs: old),
            patch.object(resolution, "verify", lambda *_: {"schema": resolution.SCHEMA}),
        ):
            result = resolution.progress(
                self.version, Path("fixture"), "a" * 64, self.plan["resolution"]
            )
        self.assertEqual(result["progress"]["completed"], 45)
        self.assertEqual(result["progress"]["failed"], 0)
        self.assertEqual(old["progress"]["completed"], 44)
        self.assertEqual(len(resolution.daily._receipts(self.version, resolution.CODE)), 3)

    def test_commit_is_zero_vendor_idempotent_and_preserves_failed_receipts(self):
        capture_case = self.case / "resolution-capture"
        candidate = capture_case / "candidate"
        name = "raw/" + resolution.CODE + "/raw.json"
        entry.physical.create(candidate / name, {"SYNTHETIC_TEST_ONLY": True})
        proof = {
            "schema": resolution.SCHEMA,
            "policy_sha256": "f" * 64,
            "failed_receipts": self.plan["resolution"]["failed_receipts"],
            "files": {name: resolution.daily.pin(candidate / name)},
        }
        entry.physical.create(candidate / resolution.PROOF, proof)
        before = {
            name: resolution.daily.pin(self.version / name)
            for name in self.plan["resolution"]["failed_receipts"]
        }
        with (
            patch.object(resolution, "verify", lambda *_: proof),
            patch.object(resolution, "verify_candidate", lambda *_: proof),
        ):
            for _ in range(2):
                resolution.commit(
                    self.version,
                    capture_case,
                    Path("fixture"),
                    "f" * 64,
                    self.plan["resolution"],
                    assert_admission=lambda: None,
                )
        self.assertEqual(
            before, {name: resolution.daily.pin(self.version / name) for name in before}
        )
        self.assertEqual(len(resolution.daily._receipts(self.version, resolution.CODE)), 3)

    def test_canonical_policy_cas_archives_exact_working_preimage(self):
        canonical = self.version / "retired-history-forward-policy.json"
        old = b'{"fixture":"old-working-policy"}\n'
        canonical.write_bytes(old)
        new_path = self.case / "corrected-policy.json"
        new = b'{"fixture":"new-policy-identity"}\n'
        new_path.write_bytes(new)
        self.plan["previous_version_policy_sha256"] = entry.physical.sha(canonical)
        self.plan["retained_completed_digest"] = "e" * 64
        state_before = (self.root / "schedule/state.json").read_bytes()
        with (
            patch.object(entry, "migration_preflight", lambda *_args, **_kwargs: None),
            patch.object(entry, "policy_for", lambda *_: (new_path, entry.physical.sha(new_path))),
        ):
            entry.install_fence(self.plan, original.PIN)
        self.assertEqual(canonical.read_bytes(), new)
        self.assertEqual((self.case / "previous-version-retired-policy.json").read_bytes(), old)
        self.assertEqual((self.root / "schedule/state.json").read_bytes(), state_before)
        transition = entry.physical.read(self.case / "canonical-policy-transition.json")
        self.assertEqual(transition["path"], str(canonical))
        self.assertEqual(
            transition["previous_bytes_archive"],
            str(self.case / "previous-version-retired-policy.json"),
        )

    def test_owner_and_child_process_bindings_restore_on_failure(self):
        original_guard = entry.resume.guards
        with self.assertRaisesRegex(ValueError, "fixture"), entry.adapter():
            self.assertIs(entry.resume.guards, entry.guards)
            raise ValueError("fixture")
        self.assertIs(entry.resume.guards, original_guard)
        old_entry, old_run_step = step.previous.entry, step.previous.original.run_step

        def failed(*_):
            self.assertIs(step.previous.entry, entry)
            raise ValueError("fixture")

        args = type("Args", (), {"target_day": resolution.DAY})()
        with (
            patch.object(entry, "policy_for", lambda *_: (Path("fixture"), "f" * 64)),
            patch.object(step.previous, "run", failed),
            self.assertRaisesRegex(ValueError, "fixture"),
        ):
            step.run(args, self.plan, original.PIN)
        self.assertIs(step.previous.entry, old_entry)
        self.assertIs(step.previous.original.run_step, old_run_step)


if __name__ == "__main__":
    unittest.main()
