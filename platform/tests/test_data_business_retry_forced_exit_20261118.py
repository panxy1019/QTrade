import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy
import json
import unittest

from scripts import audit_data_business_retry_20261118 as audit
from scripts import continue_data_business_retry_20261118 as resume
from scripts import prepare_data_business_retry_20261118 as prepare


class ForcedExitContinuationTest(unittest.TestCase):
    def setUp(self):
        self.time = "2026-11-18T20:03:00+08:00"
        self.record = dict(blocked=True, retry_not_before=audit.EXPECTED_RETRY, failures=3,
                           attempts=221, failure_events_since_progress_fix=8)
        self.state = dict(schema_version="qtrade.unified-daily.schedule.v1", active_attempt=None,
                          targets={audit.TARGET: self.record}, last_observed_at="2026-11-18T19:58:52+08:00")
        self.budget = dict(schema="qtrade.continuous-data-wire-budget.v1", plan_sha256=audit.PLAN_PIN,
                           live_trading_enabled=False, stopped=False, daily_limit=48000,
                           days={audit.TARGET: {"rpc_upper_bound": 6879}})
        self.raw, self.budget_raw = [json.dumps(value).encode() for value in (self.state, self.budget)]
        self.original = dict(retry_not_before=audit.EXPECTED_RETRY, budget_sha256=audit.digest(self.budget_raw),
                             metadata_manifest_sha256="metadata", provider_proof={"sha256": "provider"},
                             schedule_last_observed_at="2026-11-18T19:48:00+08:00",
                             stable_schedule_sha256=audit.stable_schedule(self.state), target_record=self.record)
        self.revision = dict(quiet_state_sha256=audit.digest(self.raw), retained_fence_sha256=resume.FENCE_PIN)
        self.physical = dict(actor_pid=7, writer_leases={name: [7] for name in prepare.WRITER_LEASES},
                             supervisor_lease=[], old_process_groups=[], old_supervisor_absent=True,
                             old_owner_absent=True, active_attempt=None, publication_pending=False,
                             retained_fence_sha256=resume.FENCE_PIN, clean_owner_exit=False, native_exit_code=-9,
                             metadata_manifest_sha256="metadata", provider_proof_sha256="provider")

    def test_same_blocked_field_with_truthful_forced_exit_and_retained_fence(self):
        expected = copy.deepcopy(self.state)
        expected["targets"][audit.TARGET]["blocked"] = False
        actual = resume.prepare_continuation(self.raw, self.budget_raw, self.original, self.revision,
                                             self.physical, self.time)
        self.assertEqual(json.loads(actual), expected)

    def test_disallows_live_groups_and_nonexclusive_writers(self):
        for change in ({"old_process_groups": [1]}, {"supervisor_lease": [2]},
                       {"writer_leases": {name: [7, 8] for name in prepare.WRITER_LEASES}},
                       {"publication_pending": True}, {"old_owner_absent": False}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "PHYSICAL_QUIESCENCE"):
                resume.prepare_continuation(self.raw, self.budget_raw, self.original, self.revision,
                                            self.physical | change, self.time)

    def test_disallows_cleanup_claim_and_changed_originals(self):
        for change in ({"clean_owner_exit": True}, {"native_exit_code": 0}, {"retained_fence_sha256": "foreign"},
                       {"metadata_manifest_sha256": "different"}, {"provider_proof_sha256": "different"}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "RECONCILIATION_OR_SOURCE"):
                resume.prepare_continuation(self.raw, self.budget_raw, self.original, self.revision,
                                            self.physical | change, self.time)
        with self.assertRaisesRegex(ValueError, "EXACT_STATE_AND_BUDGET"):
            resume.prepare_continuation(self.raw + b" ", self.budget_raw, self.original, self.revision,
                                        self.physical, self.time)

    def test_requires_native_worker_exit_strict_time_and_owner_identity(self):
        intent = dict(spec_sha256=resume.ORIGINAL_PIN, program=audit.PROGRAM, owner=audit.OLD_OWNER,
                      supervisor=audit.OLD_SUPERVISOR, observed_at="2026-11-18T19:58:59+08:00")
        stop = dict(returncode=0, stdout=f"{audit.PROGRAM}: stopped\n", stderr="")
        marker = dict(basis="ACTUAL_SUPERVISOR_SIGNAL", supervisor=audit.OLD_SUPERVISOR,
                      observed_at="2026-11-18T19:59:00+08:00")
        worker = dict(pid=audit.OLD_OWNER["pid"], physical=audit.OLD_OWNER, started_at="2026-11-17T21:21:55+08:00")
        exit = dict(returncode=-9, live_group=[], observed_at="2026-11-18T19:59:05+08:00")
        supervisor = dict(state="OPERATOR_STOPPED", owner=audit.OLD_SUPERVISOR,
                          observed_at="2026-11-18T19:59:06+08:00")
        identity = {"owner": audit.OLD_OWNER}
        args = (intent, stop, marker, worker, exit, supervisor, identity, identity)
        resume.validate_exit(*args, current_time=audit.clock(self.time))
        exit["returncode"] = 0
        with self.assertRaisesRegex(ValueError, "NATIVE_FORCED_OWNER_EXIT"):
            resume.validate_exit(*args, current_time=audit.clock(self.time))
        exit["returncode"] = -9
        marker["observed_at"] = "2026-11-18T19:59:06+08:00"
        with self.assertRaisesRegex(ValueError, "NATIVE_EXIT_CLOCK_ORDER"):
            resume.validate_exit(*args, current_time=audit.clock(self.time))
