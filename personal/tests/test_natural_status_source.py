"""Whole-module status reader/overlay tests; fixtures use system temporary storage.

No operator main/run, model, account, database or vendor call is invoked.
Synthetic sealed QA metadata only tests the reader contract; it is not a new
full-pool numerical QA. Source-preservation audit remains separate evidence.
"""

import argparse
import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research.forward_paper import ObservedSecurity, ObservedSession
from qtrade.research.natural_status_projection_core import FIELDS

from qtrade.research import forward_constraints as overlay
from qtrade.research import natural_status_reader as reader
from qtrade.research import research_dataset_acceptance
from scripts import run_qlib_core_forward_observer as observer

SCOPE = ["SH600000", "SH600004", "SH600008", "SH600009", "SH600010"]
DAY = date(2026, 11, 4)  # Frozen synthetic clocks, never future evidence.
NOW = datetime.fromisoformat("2026-11-04T18:30:00+08:00")


class FixtureCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="qtrade-natural-status-test-")
        self.addCleanup(temporary.cleanup)
        self.fixture_root = Path(temporary.name).resolve()
        for target in (
            "socket.socket.connect",
            "socket.socket.connect_ex",
            "socket.create_connection",
            "subprocess.Popen",
            "sqlite3.connect",
        ):
            guard = patch(
                target, side_effect=AssertionError("TEST_FORBIDS_NETWORK_PROCESS_DATABASE")
            )
            guard.start()
            self.addCleanup(guard.stop)
        environment = patch.dict("os.environ", {"LIVE_TRADING_ENABLED": "false"})
        environment.start()
        self.addCleanup(environment.stop)

    def make_case(self, **kwargs):
        return make_case(self.fixture_root, **kwargs)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def pin(blob):
    return {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


def write(path, value):
    assert path.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = encode(value)
    path.write_bytes(payload)
    return pin(payload)


def make_case(
    base_root,
    *,
    part_changes=None,
    row_changes=None,
    plan_changes=None,
    acceptance_changes=None,
    coverage_changes=None,
    quality_changes=None,
    manifest_changes=None,
):
    assert base_root.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
    base = base_root / uuid4().hex
    root = base / "natural-source"
    files = {}
    days = ["2026-11-02", "2026-11-03", "2026-11-04"]
    for code in SCOPE:
        vendor = code[:2].lower() + "." + code[2:]
        rows = [
            {
                "date": day,
                "code": vendor,
                "open": "10",
                "high": "10.2",
                "low": "9.9",
                "close": "10.1",
                "preclose": "10",
                "volume": "1000000",
                "amount": "10100000",
                "adjustflag": "3",
                "tradestatus": "1",
                "isST": "0",
            }
            for day in days
        ]
        if row_changes:
            row_changes(rows)
        part = {
            "schema_version": "qtrade.dynamic-pool-source.v1",
            "source": "BaoStock query_history_k_data_plus",
            "fields": FIELDS.split(","),
            "request": {
                "code": vendor,
                "fields": FIELDS,
                "start_date": days[0],
                "end_date": days[-1],
                "frequency": "d",
                "adjustflag": "3",
            },
            "rows": rows,
            "sdk_error_code": "0",
            "body_complete": True,
            "query_started_at": "2026-11-04T17:00:00+08:00",
            "observed_at": "2026-11-04T17:01:00+08:00",
            "system_available_at": "2026-11-04T17:01:00.004+08:00",
            "historical_available_at": None,
            "historical_pit_certified": False,
            "raw_transport_bytes_captured": False,
            "transport_diagnostics": "",
            "sdk_terminal_page_rows": len(rows),
            "sdk_page_size": 1000,
        }
        part.update(part_changes or {})
        name = f"fragments/{vendor}/raw/2026.json"
        files[name] = write(root / name, part)
        aggregate = {
            **part,
            "source": "BaoStock successful annual fragments",
            "assembly": "CONCATENATE_ALL_REQUESTED_ANNUAL_FRAGMENTS_NO_PRICE_FILL",
            "fragments": [
                {
                    "path": name,
                    **files[name],
                    "start": days[0],
                    "end": days[-1],
                    "body_complete": True,
                    "observed_at": part["observed_at"],
                }
            ],
        }
        name = f"raw/{vendor}/raw.json"
        files[name] = write(root / name, aggregate)
    instruments = [code[:2].lower() + "." + code[2:] for code in SCOPE]
    # Synthetic sealed acceptance fixture; no actual full-pool QA is represented.
    instruments += [f"SYNTHETIC_UNREAD_{i:04}" for i in range(4000 - len(instruments))]
    body = {
        "schema_version": "qtrade.dynamic-pool.v1",
        "start": days[0],
        "end": days[-1],
        "sessions": days,
        "instruments": instruments,
    }
    contract = {**body, "dataset_id": reader._digest(body)}
    contract_pin = write(root / "contract.json", contract)
    manifest = {
        "schema_version": "qtrade.dynamic-pool-manifest.v1",
        "dataset_id": contract["dataset_id"],
        "contract_sha256": contract_pin["sha256"],
        "files": files,
        "coverage": {
            key: len(instruments)
            for key in (
                "expected_instruments",
                "actual_raw_instruments",
                "actual_adjusted_instruments",
                "materialized_instruments",
            )
        },
        "state": "PHYSICAL_COMPLETE_PENDING_INDEPENDENT_ACCEPTANCE",
        "formal_experiments_allowed": False,
        "historical_pit_certified": False,
    }
    manifest["coverage"].update(coverage_changes or {})
    manifest.update(manifest_changes or {})
    manifest_pin = write(root / "manifest.json", manifest)
    verifier = hashlib.sha256(
        Path(research_dataset_acceptance.__file__).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    quality = {
        "target_day": days[-1],
        "candidate_count": 4000,
        "source_status_observed_count": 4000,
        "suspended_count": 0,
        "price_pair_or_confirmed_suspension_count": 4000,
        "source_status_observation_fraction": 1.0,
        "price_pair_or_suspension_fraction": 1.0,
        "minimum_fraction": 0.99,
        "missing_status_symbols": [],
        "missing_price_basis_symbols": [],
        "passed": True,
        "classification": "FULL_REQUEST_COVERAGE_WITH_EXPLICIT_DAY_LOCAL_EXCLUSIONS",
    }
    quality.update(quality_changes or {})
    acceptance = {
        "schema_version": "qtrade.dynamic-pool-acceptance.v1",
        "state": "PASSED",
        "formal_experiments_allowed": True,
        "dataset_id": contract["dataset_id"],
        "contract_sha256": contract_pin["sha256"],
        "manifest_sha256": manifest_pin["sha256"],
        "verifier_source_sha256": verifier,
        "account_action": False,
        "live_trading_enabled": False,
        "external_order_transmission": False,
        "historical_pit_certified": False,
        "instrument_count": 4000,
        "actual_covered_instruments": 4000,
        "reasons": {},
        "rows_checked": len(instruments) * len(days),
        "first_session": days[0],
        "last_session": days[-1],
        "daily_counts": [
            {
                "date": day,
                "candidate": 4000,
                "score_eligible": 5,
                "buy_eligible": 5,
                "sell_eligible": 5,
            }
            for day in days
        ],
        "current_session_quality": quality,
        "observed_at": "2026-11-04T17:30:00+08:00",
    }
    acceptance.update(acceptance_changes or {})
    acceptance["evidence_sha256"] = reader._digest(acceptance)
    write(root / "quality-acceptance.json", acceptance)
    calendar_path = base / "calendar.json"
    calendar = {
        "valid_from": "2026-08-01",
        "valid_through": "2026-12-31",
        "timezone": "Asia/Shanghai",
        "weekday_closures": [],
    }
    calendar_pin = write(calendar_path, calendar)
    plan = {
        "schema_version": reader.PLAN_SCHEMA,
        "status_mode": reader.MODE,
        "reference_schema": reader.REFERENCE_SCHEMA,
        "scope": SCOPE,
        "candidate_id": "b" * 64,
        "created_at": "2026-11-03T18:00:00+08:00",
        "live_trading_enabled": False,
        "automatic_retry": False,
        "automatic_recovery": False,
        "execution_admitted": False,
        "acceptance_verifier_source_sha256": verifier,
        "calendar": {"path": str(calendar_path), **calendar_pin},
        "account_root": str(base / "new-account-IDENTIFIER-ONLY"),
        "observer_root": str(base / "new-observer-IDENTIFIER-ONLY"),
        "sessions": [
            {
                "session": str(DAY),
                "input_deadline": "2026-11-04T22:00:00+08:00",
                "dataset_root": str(root),
            },
            {
                "session": "2026-11-05",
                "input_deadline": "2026-11-05T22:00:00+08:00",
                "dataset_root": str(base / "next-natural-source"),
            },
        ],
    }
    plan.update(plan_changes or {})
    path = base / "future-status-plan-SYNTHETIC.json"
    plan_pin = write(path, plan)
    return {
        "base": base,
        "root": root,
        "plan": plan,
        "path": path,
        "pin": plan_pin,
        "selection": {
            "candidate_id": plan["candidate_id"],
            "plan": {"path": str(path), **plan_pin},
        },
    }


def bind(case, now=NOW):
    return reader.bind_status_source(
        path=case["path"], expected=case["pin"], session=str(DAY), now=now
    )


def make_overlay_inputs(case, *, legacy=False, quote_change=None, action_change=None):
    root = case["base"] / "quote-action-fixtures"
    root.mkdir()
    receipts = []
    for code in SCOPE:
        values = {
            "quote": {
                "rc": 0,
                "data": {
                    "f57": code[2:],
                    "f59": 2,
                    "f86": int(datetime.combine(DAY, time(15), reader.SHANGHAI).timestamp()),
                    "f43": "10.1",
                    "f46": "10",
                    "f60": "10",
                    "f51": "11",
                    "f52": "9",
                },
            },
            **{
                kind: {
                    "resultcode": 200,
                    "resultmsg": "success",
                    "total": 0,
                    "count": 0,
                    "records": [],
                }
                for kind in ("dividend", "share_changes", "rights")
            },
        }
        if quote_change:
            quote_change(values["quote"]["data"])
        if action_change:
            action_change(values)
        for kind, (method, url) in overlay._requests(code, DAY, date(2026, 11, 3)).items():
            name = f"{code}-{kind}"
            body_pin = write(root / (name + ".body"), values[kind])
            receipt = {
                "instrument": code,
                "kind": kind,
                "method": method,
                "url": url,
                "http_status": 200,
                "error_type": None,
                "account_credentials_used": False,
                "requested_at": "2026-11-04T17:02:00+08:00",
                "observed_at": "2026-11-04T17:03:00+08:00",
                "body": {"path": name + ".body", **body_pin},
            }
            receipt_pin = write(root / (name + ".json"), receipt)
            receipts.append({"path": name + ".json", **receipt_pin})
    manifest = {
        **AUTHORITY,
        "schema_version": overlay.SCHEMA,
        "instruments": SCOPE,
        "session": str(DAY),
        "previous_session": "2026-11-03",
        "receipts": receipts,
        "account_started": False,
        "production_admission": False,
        "clock_policy": "EOD_VENUE_FACTS_NOT_PREOPEN_DECISION_KNOWLEDGE",
        "collected_at": "2026-11-04T17:04:00+08:00",
    }
    manifest_pin = write(root / "manifest.json", manifest)
    refs = bind(case)["status_references"]
    records = {}
    for code in SCOPE:
        if legacy:
            vendor = code[:2].lower() + "." + code[2:]
            row = json.loads((case["root"] / f"raw/{vendor}/raw.json").read_bytes())["rows"][-1]
            row = {key: value for key, value in row.items() if key != "adjustflag"}
            value = signed(
                {
                    **AUTHORITY,
                    "schema_version": "qtrade.recent-status-observation.v1",
                    "symbol": code[2:],
                    "source": "BaoStock raw daily status backfill",
                    "request": {"code": vendor, "fields": overlay.FIELDS, "adjustflag": "3"},
                    "sdk_fields": overlay.FIELDS.split(","),
                    "sdk_error_code": "0",
                    "raw_transport_bytes_captured": False,
                    "requested_days_complete": True,
                    "observed_at": "2026-11-04T17:01:00+08:00",
                    "system_available_at": "2026-11-04T17:01:00+08:00",
                    "query_started_at": "2026-11-04T17:00:00+08:00",
                    "historical_available_at": None,
                    "certified_at_decision": False,
                    "rows": [row],
                }
            )
        else:
            value = refs[code]
        path = case["base"] / (code + ("-legacy.json" if legacy else "-natural.json"))
        physical = write(path, value)
        records[code] = (path, physical["sha256"])
    raw = ObservedSession(
        DAY,
        date(2026, 11, 3),
        date(2026, 11, 5),
        datetime.combine(DAY, time(9, 30), reader.SHANGHAI),
        datetime.combine(DAY, time(15), reader.SHANGHAI),
        datetime.combine(DAY, time(15, 5), reader.SHANGHAI),
        "calendar-SYNTHETIC",
        "raw-SYNTHETIC",
        {
            code: ObservedSecurity(
                code,
                "SSE",
                Decimal("10"),
                Decimal("10.1"),
                1000000,
                100,
                Decimal("0.01"),
                None,
                None,
                None,
                None,
                None,
                "raw-row-SYNTHETIC",
                1000000,
            )
            for code in SCOPE
        },
    )
    return {
        "raw_session": raw,
        "constraint_root": root,
        "constraint_manifest_sha256": manifest_pin["sha256"],
        "pilot_instruments": SCOPE,
        "status_records": records,
        "now": NOW,
        "natural_status_selection": None if legacy else case["selection"],
    }


class TestNaturalStatusReader(FixtureCase):
    def test_legacy_manual_namespace_works_without_three_new_cli_attributes(self):
        args = argparse.Namespace(actor="synthetic-existing-caller", source_revision="a" * 40)
        self.assertFalse(hasattr(args, "status_source_mode"))
        self.assertEqual(observer._status_source_options(args), ("legacy", None, None))
        self.assertFalse(hasattr(args, "natural_status_plan"))
        self.assertFalse(hasattr(args, "natural_status_plan_sha256"))
        with self.assertRaisesRegex(ValueError, "EXPLICIT_STATUS_SOURCE_MODE"):
            observer._status_source_options(argparse.Namespace(status_source_mode="unknown"))

    def test_acceptance_requires_all_audited_grid_rows_and_terminal_session(self):
        for changes in (
            {"rows_checked": None},
            {"rows_checked": 11999},
            {"rows_checked": True},
            {"rows_checked": "12000"},
            {"first_session": "2026-11-03"},
            {"last_session": "2026-11-03"},
            {"daily_counts": []},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bind(self.make_case(acceptance_changes=changes))

    def test_current_session_quality_cannot_be_missing_stale_or_self_inconsistent(self):
        for changes in (
            {"current_session_quality": None},
            {"current_session_quality": {}},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bind(self.make_case(acceptance_changes=changes))
        for changes in (
            {"passed": False},
            {"target_day": "2026-11-03"},
            {"minimum_fraction": 0.98},
            {"source_status_observed_count": 3999},
            {"missing_status_symbols": ["sh.600000"]},
            {"candidate_count": True},
            {"source_status_observation_fraction": True},
            {"classification": "OTHER"},
            {"candidate_count": 3999},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bind(self.make_case(quality_changes=changes))

    def test_manifest_requires_complete_original_coverage_flags(self):
        for changes in (
            {"expected_instruments": 3999},
            {"actual_raw_instruments": 3999},
            {"actual_adjusted_instruments": 3999},
            {"materialized_instruments": True},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bind(self.make_case(coverage_changes=changes))
        for changes in (
            {"state": "INCOMPLETE"},
            {"formal_experiments_allowed": True},
            {"historical_pit_certified": True},
            {"coverage": {}},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bind(self.make_case(manifest_changes=changes))

    def test_original_99pct_policy_retains_explicit_exclusions_outside_selected_five(self):
        result = bind(
            self.make_case(
                quality_changes={
                    "source_status_observed_count": 3999,
                    "price_pair_or_confirmed_suspension_count": 3999,
                    "source_status_observation_fraction": 3999 / 4000,
                    "price_pair_or_suspension_fraction": 3999 / 4000,
                    "missing_status_symbols": ["SYNTHETIC_UNREAD_0000"],
                    "missing_price_basis_symbols": ["SYNTHETIC_UNREAD_0000"],
                }
            )
        )
        self.assertEqual(result["state"], "STATUS_SOURCE_CHECKS_PASSED_NOT_ACCOUNT_ADMISSION")

    def test_explicit_source_reference_preserves_clocks_and_no_account_authority(self):
        case = self.make_case()
        result = bind(case)
        self.assertEqual(result["state"], "STATUS_SOURCE_CHECKS_PASSED_NOT_ACCOUNT_ADMISSION")
        self.assertFalse(result["execution_admitted"])
        reference = result["status_references"][SCOPE[0]]
        facts = reader.read_reference(
            reference=reference,
            instrument=SCOPE[0],
            scope=SCOPE,
            session=DAY,
            close_at=datetime.combine(DAY, time(15), reader.SHANGHAI),
            now=NOW,
            selection=case["selection"],
        )
        self.assertEqual(
            facts["provenance"]["aggregate"]["system_available_at"], "2026-11-04T17:01:00.004+08:00"
        )
        self.assertFalse(Path(case["plan"]["account_root"]).exists())

    def test_missing_plan_or_qualified_source_waits_without_login_fallback(self):
        case = self.make_case()
        absent = case["base"] / "absent-plan.json"
        result = reader.bind_status_source(
            path=absent, expected=case["pin"], session=str(DAY), now=NOW
        )
        self.assertIn("WAITING", result["state"])
        (case["root"] / "quality-acceptance.json").rename(case["root"] / "retained-acceptance.json")
        self.assertIn("WAITING", bind(case)["state"])

    def test_deadline_wrong_day_scope_old_identity_and_bad_acceptance_reject(self):
        for kwargs in (
            {"plan_changes": {"scope": SCOPE[:-1]}},
            {"plan_changes": {"candidate_id": reader.OLD_CANDIDATE}},
            {"acceptance_changes": {"state": "BLOCKED"}},
            {"acceptance_changes": {"actual_covered_instruments": 3999}},
            {"acceptance_changes": {"verifier_source_sha256": "0" * 64}},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bind(self.make_case(**kwargs))
        case = self.make_case()
        for now in (NOW + timedelta(days=1), NOW.replace(hour=22, minute=1)):
            with self.subTest(now=now), self.assertRaises(ValueError):
                bind(case, now)

    def test_late_capture_missing_flag_missing_row_and_failed_transport_reject(self):
        cases = [
            dict(
                part_changes={
                    "query_started_at": "2026-11-03T17:00:00+08:00",
                    "observed_at": "2026-11-03T17:01:00+08:00",
                    "system_available_at": "2026-11-03T17:01:00.004+08:00",
                }
            ),
            dict(part_changes={"body_complete": False}),
            dict(row_changes=lambda rows: rows[-1].update(tradestatus="")),
            dict(row_changes=lambda rows: rows.pop(0)),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bind(self.make_case(**kwargs))

    def test_corrupted_source_and_reference_or_caller_candidate_mismatch_reject(self):
        case = self.make_case()
        reference = bind(case)["status_references"][SCOPE[0]]
        changed = deepcopy(reference)
        changed["selected_source_pins"][next(iter(changed["selected_source_pins"]))]["sha256"] = (
            "0" * 64
        )
        for value, selection in (
            (changed, case["selection"]),
            (reference, {**case["selection"], "candidate_id": "c" * 64}),
        ):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                reader.read_reference(
                    reference=value,
                    instrument=SCOPE[0],
                    scope=SCOPE,
                    session=DAY,
                    close_at=datetime.combine(DAY, time(15), reader.SHANGHAI),
                    now=NOW,
                    selection=selection,
                )
        path = case["root"] / "raw/sh.600000/raw.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "PHYSICAL_PIN_CHANGED"):
            bind(case)

    def test_accepted_source_missing_fragment_rejects_and_does_not_wait(self):
        case = self.make_case()
        path = case["root"] / "fragments/sh.600000/raw/2026.json"
        path.rename(path.with_suffix(".retained"))
        with self.assertRaisesRegex(ValueError, "ACCEPTED_FRAGMENT_MISSING"):
            bind(case)


class TestNaturalStatusOverlay(FixtureCase):
    def test_new_status_branch_reuses_real_overlay_quote_actions_raw_and_limits(self):
        args = make_overlay_inputs(self.make_case())
        result, evidence = overlay.overlay_constraints(**args)
        for code in SCOPE:
            security = result.securities[code]
            self.assertIsNone(security.block_reason())
            self.assertEqual(security.raw_open, Decimal("10"))
            self.assertEqual(security.upper_limit, Decimal("11"))
            self.assertEqual(security.previous_session_volume, 1000000)
            self.assertIn("status_provenance", evidence["facts"][code])
        self.assertFalse(evidence["account_started"])

    def test_legacy_path_retains_original_validation_and_no_natural_provenance(self):
        args = make_overlay_inputs(self.make_case(), legacy=True)
        result, evidence = overlay.overlay_constraints(**args)
        self.assertIsNone(result.securities[SCOPE[0]].block_reason())
        self.assertNotIn("status_provenance", evidence["facts"][SCOPE[0]])

    def test_no_selector_or_mixed_legacy_natural_branch_rejected(self):
        case = self.make_case()
        args = make_overlay_inputs(case)
        args["natural_status_selection"] = None
        with self.assertRaisesRegex(ValueError, "EXPLICIT_SELECTION"):
            overlay.overlay_constraints(**args)
        args = make_overlay_inputs(self.make_case(), legacy=True)
        args["natural_status_selection"] = case["selection"]
        with self.assertRaisesRegex(ValueError, "REFERENCE_SCHEMA_REQUIRED"):
            overlay.overlay_constraints(**args)

    def test_quote_preclose_conflict_action_risk_and_previous_volume_guards_remain(self):
        for key in ("f43", "f46", "f60", "f51"):
            with self.subTest(key=key):
                args = make_overlay_inputs(
                    self.make_case(), quote_change=lambda quote, key=key: quote.update({key: "2"})
                )
                with self.assertRaises(ValueError):
                    overlay.overlay_constraints(**args)
        args = make_overlay_inputs(
            self.make_case(),
            action_change=lambda values: values["rights"].update(
                total=1, count=1, records=[{"SECCODE": values["quote"]["data"]["f57"]}]
            ),
        )
        result, _ = overlay.overlay_constraints(**args)
        self.assertEqual(
            result.securities[SCOPE[0]].block_reason(), "CORPORATE_ACTION_REQUIRES_RECONCILIATION"
        )
        args = make_overlay_inputs(self.make_case())
        args["raw_session"] = replace(
            args["raw_session"],
            securities={
                code: replace(value, previous_session_volume=None)
                for code, value in args["raw_session"].securities.items()
            },
        )
        result, _ = overlay.overlay_constraints(**args)
        self.assertEqual(
            result.securities[SCOPE[0]].block_reason(), "UNKNOWN_PREVIOUS_SESSION_VOLUME"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
