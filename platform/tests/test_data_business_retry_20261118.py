import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy
from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest

from scripts import audit_data_business_retry_20261118 as audit
from scripts import prepare_data_business_retry_20261118 as prepare


class BusinessRetryTest(unittest.TestCase):
    def setUp(self):
        self.now = "2026-11-18T19:42:00+08:00"
        self.record = {"blocked": True, "failures": 3, "attempts": 221,
                       "failure_events_since_progress_fix": 8, "retry_not_before": audit.EXPECTED_RETRY}
        self.state = {"schema_version": "qtrade.unified-daily.schedule.v1", "active_attempt": None,
                      "targets": {audit.TARGET: self.record, audit.PRIOR: {"completed_at": "retained"}},
                      "last_observed_at": self.now, "last_error": {"at": audit.EXPECTED_FAILURE}}
        self.budget = {"schema": "qtrade.continuous-data-wire-budget.v1", "plan_sha256": audit.PLAN_PIN,
                       "live_trading_enabled": False, "stopped": False, "daily_limit": 48000,
                       "days": {audit.TARGET: {"rpc_upper_bound": 6879}}}
        self.budget_raw = json.dumps(self.budget).encode()
        self.spec = {"target_day": audit.TARGET, "plan_sha256": audit.PLAN_PIN,
                     "changed_field": f"targets.{audit.TARGET}.blocked", "retry_not_before": audit.EXPECTED_RETRY,
                     "budget_sha256": audit.digest(self.budget_raw), "target_record": copy.deepcopy(self.record),
                     "metadata_manifest_sha256": "metadata", "stable_schedule_sha256": audit.stable_schedule(self.state),
                     "schedule_last_observed_at": "2026-11-18T19:41:00+08:00"}
        self.metadata = {"accepted": 4286, "requested": 4423, "accepted_manifest_sha256": "metadata"}
        self.quiet = dict(old_supervisor_absent=True, old_owner_absent=True, supervisor_lease_empty=True,
                          fence_released=True, publication_pending=False, actor_pid=9, child_groups=[],
                          writer_leases={name: [9] for name in prepare.WRITER_LEASES})

    def transition(self, **overrides):
        state_raw = json.dumps(self.state).encode()
        inputs = dict(state_sha256=audit.digest(state_raw), specification=self.spec,
                      observed_at=self.now, metadata=self.metadata, quiet=self.quiet)
        return prepare.prepare_state(state_raw, self.budget_raw, **(inputs | overrides))

    def test_only_blocked_changes_without_price_checkpoint(self):
        expected = copy.deepcopy(self.state)
        expected["targets"][audit.TARGET]["blocked"] = False
        self.assertEqual(json.loads(self.transition()), expected)

    def test_exact_state_and_budget_bytes_required(self):
        with self.assertRaisesRegex(ValueError, "STATE_CAS_PIN"):
            self.transition(state_sha256="wrong")
        self.budget_raw += b" "
        with self.assertRaisesRegex(ValueError, "BUDGET_CAS_PIN"):
            self.transition()

    def test_retry_boundary_and_cache_date(self):
        with self.assertRaisesRegex(ValueError, "RETRY_TIME_PENDING"):
            self.transition(observed_at="2026-11-18T19:39:46.120375+08:00")
        self.assertEqual(json.loads(self.transition(observed_at=audit.EXPECTED_RETRY))["targets"][audit.TARGET]["blocked"], False)
        with self.assertRaisesRegex(ValueError, "EXACT_METADATA_CACHE_DAY_CHANGED"):
            self.transition(observed_at="2026-11-19T00:00:00+08:00")

    def test_stable_schedule_allows_only_forward_heartbeat(self):
        self.state["last_observed_at"] = "2026-11-18T19:41:59+08:00"
        self.transition()
        self.state["last_observed_at"] = "2026-11-18T19:40:59+08:00"
        with self.assertRaisesRegex(ValueError, "SCHEDULE_CHANGED"):
            self.transition()
        self.state["last_observed_at"] = self.now
        self.record["failure_events_since_progress_fix"] = 9
        with self.assertRaisesRegex(ValueError, "SCHEDULE_CHANGED"):
            self.transition()

    def test_exact_owner_dual_lease_and_physical_metadata(self):
        self.quiet["supervisor_lease_empty"] = False
        with self.assertRaisesRegex(ValueError, "DATA_NOT_QUIET"):
            self.transition()
        self.quiet["supervisor_lease_empty"] = True
        self.quiet["writer_leases"][prepare.WRITER_LEASES[1]] = [9, 10]
        with self.assertRaisesRegex(ValueError, "EXCLUSIVE_DUAL_WRITER"):
            self.transition()
        self.quiet["writer_leases"][prepare.WRITER_LEASES[1]] = [9]
        self.metadata["accepted_manifest_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "RETAINED_METADATA_CHANGED"):
            self.transition()

    def test_metadata_rejects_wrong_code_and_changed_original(self):
        code = "sz.002836"
        capture = {"source": "BaoStock query_stock_basic", "request": {"code": code},
                   "rows": [{"code": code}], "sdk_terminal_page_rows": 1, "sdk_page_size": 200,
                   "query_started_at": "2026-11-18T19:30:00+08:00", "system_available_at": "2026-11-18T19:30:01+08:00"}
        failed_at = datetime.fromisoformat(audit.EXPECTED_FAILURE)
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            accepted = cache / code / "accepted.json"
            original = cache / code / "attempts" / "uuid" / "query_stock_basic.json"
            original.parent.mkdir(parents=True)
            raw = json.dumps(capture).encode()
            original.write_bytes(raw)
            accepted.write_bytes(raw)
            validate = lambda value: self.assertEqual(value["source"], "BaoStock query_stock_basic")
            inventory = audit.metadata_inventory(cache, [code], validate, failed_at=failed_at)
            self.assertEqual(inventory[code]["sha256"], audit.digest(raw))
            original.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "METADATA_ORIGINAL_NOT_UNIQUE"):
                audit.metadata_inventory(cache, [code], validate, failed_at=failed_at)
            with self.assertRaisesRegex(ValueError, "METADATA_OUTSIDE_UNIVERSE"):
                audit.metadata_inventory(cache, ["sz.002837"], validate, failed_at=failed_at)

    def test_provider_requires_both_exact_same_day_rows_after_failure(self):
        code = "sz.002836"
        proof = {"instrument": code, "session": audit.TARGET, "state": "OBSERVED",
                 "observed_at": self.now, "observations": {}}
        for basis, adjust in (("raw", "3"), ("hfq", "1")):
            proof["observations"][basis] = {
                "sdk_error_code": "0", "body_complete": True, "observed_at": "2026-11-18T19:40:00+08:00",
                "request": {"code": code, "start_date": audit.TARGET, "end_date": audit.TARGET, "adjustflag": adjust},
                "rows": [{"date": audit.TARGET, "code": code}],
            }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"{code}.json"
            options = dict(failed_at=audit.clock(audit.EXPECTED_FAILURE), observed_at=audit.clock(self.now), pool_codes={code})
            path.write_text(json.dumps(proof))
            self.assertIsNotNone(audit.validate_provider(path, **options))
            proof["observations"]["hfq"]["observed_at"] = audit.EXPECTED_FAILURE
            path.write_text(json.dumps(proof))
            self.assertIsNone(audit.validate_provider(path, **options))
