"""Synthetic checks only. These feeds are deliberately outside all PAPER roots."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from validate_forward_pair import (
    CAPITAL, ENDPOINT_SCHEMA, LEDGER_SCHEMA, PROTOCOL_SCHEMA, ROLES, InvalidEvidence, validate_pair,
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def synthetic_calendar() -> list[str]:
    first = date(2025, 1, 3)
    days = [first + timedelta(days=offset) for offset in range(115)]
    return [day.isoformat() for day in days if day.weekday() < 5]


def synthetic_protocol(calendar: list[str]) -> dict:
    return {
        "schema_version": PROTOCOL_SCHEMA,
        "evidence_kind": "SYNTHETIC",
        "frozen_at": calendar[0] + "T14:00:00+08:00",
        "start_session": calendar[1],
        "max_positions": 3,
        "baseline_strategy_sha256": sha("synthetic-m4"),
        "candidate_strategy_sha256": sha("synthetic-candidate"),
        "matching_terms_sha256": sha("synthetic-shared-terms"),
        "account_ids": {role: f"synthetic-{role}" for role in ROLES},
    }


def ledger(protocol: dict, protocol_pin: str, calendar: list[str], role: str,
           values: list[Decimal]) -> dict:
    pressure = role.startswith("stress_")
    strategy = role.removeprefix("stress_")
    previous_nav = previous_cash = high = CAPITAL
    previous_stop = previous_halt = False
    rows = []
    for index, nav in enumerate(values):
        prior, day = calendar[index:index + 2]
        high = max(high, nav)
        drawdown = (high - nav) / high
        stop = previous_stop or drawdown >= Decimal("0.07")
        halt = previous_halt or drawdown >= Decimal("0.08")
        cash = Decimal(20000)
        rows.append({
            "session": day,
            "signal_session": prior,
            "decision_ready_at": prior + "T19:00:00+08:00",
            "intent_frozen_at": prior + "T20:00:00+08:00",
            "cohort_sealed_at": prior + "T21:00:00+08:00",
            "market_observed_at": day + "T17:00:00+08:00",
            "settled_at": day + "T18:00:00+08:00",
            "intent_sha256": sha(strategy + "intent" + day),
            "settlement_sha256": sha(role + "settlement" + day),
            "decision_snapshot_sha256": sha("decision" + prior),
            "joint_seal_sha256": sha("joint" + day),
            "market_snapshot_sha256": sha("market" + day),
            "reconciled": True,
            "mark_only": False,
            "opening_nav_cny": str(previous_nav),
            "opening_cash_cny": str(previous_cash),
            "nav_cny": str(nav),
            "cash_cny": str(cash),
            "stock_market_value_cny": str(nav - cash),
            "receivables_cny": "0",
            "external_cash_flow_cny": "0",
            "holdings_count": 1,
            "simulated_fill_count": int(index == 0),
            "buy_fill_count": int(index == 0),
            "transaction_fees_cny": "5.10" if index == 0 else "0",
            "slippage_cost_cny": ("10" if pressure else "5") if index == 0 else "0",
            "drawdown": str(drawdown),
            "risk_stop_new": stop,
            "risk_halted": halt,
            "risk_accepts_new_at_decision": not (previous_stop or previous_halt),
        })
        previous_nav, previous_cash = nav, cash
        previous_stop, previous_halt = stop, halt
    return {
        "schema_version": LEDGER_SCHEMA,
        "evidence_kind": "SYNTHETIC",
        "initial_cash_cny": "30000",
        "initial_holdings_count": 0,
        "protocol_sha256": protocol_pin,
        "matching_terms_sha256": protocol["matching_terms_sha256"],
        "strategy_sha256": protocol[f"{strategy}_strategy_sha256"],
        "account_id": protocol["account_ids"][role],
        "slippage_bps_per_side": 10 if pressure else 5,
        "rows": rows,
    }


def nav_path(*ends: int) -> list[Decimal]:
    values = []
    start = CAPITAL
    for end in ends:
        values.extend(start + (end - start) * day / 20 for day in range(1, 21))
        start = Decimal(end)
    return values


def endpoint_document(protocol, protocol_pin, calendar, ledgers, *, observed_sessions=None):
    end = calendar.index(protocol["start_session"]) + 59
    horizon = protocol.get("candidate_label_horizon_sessions", 5)
    observed = horizon if observed_sessions is None else observed_sessions
    evaluation = calendar[end + observed]
    accounts = {}
    for role in ROLES:
        lane = ledgers[role]
        terminal = lane["rows"][-1]
        label_horizon = horizon if role.endswith("candidate") else 5
        label_day = calendar[end + min(label_horizon, observed)]
        has_boundary_assets = terminal["holdings_count"] or Decimal(terminal["receivables_cny"])
        disposition_day = calendar[end + 1] if has_boundary_assets else terminal["session"]
        accounts[role] = {
            "account_id": lane["account_id"],
            "ledger_sha256": sha(json.dumps(lane)),
            "terminal_settlement_sha256": terminal["settlement_sha256"],
            "terminal_open_positions": terminal["holdings_count"],
            "terminal_receivables_cny": terminal["receivables_cny"],
            "labels": {"through_signal_session": calendar[end - 1],
                       "last_observed_endpoint_session": label_day, "complete": True,
                       "observed_at": label_day + "T18:00:00+08:00", "receipt_sha256": sha(role + "labels")},
            "terminal_disposition": {"settled_through_session": disposition_day, "reconciled": True,
                                     "unresolved_boundary_positions": 0, "unresolved_boundary_receivables_cny": "0",
                                     "observed_at": disposition_day + "T18:00:00+08:00",
                                     "settlement_sha256": sha(role + "tail") if has_boundary_assets
                                     else terminal["settlement_sha256"]},
        }
    return {
        "schema_version": ENDPOINT_SCHEMA, "evidence_kind": protocol["evidence_kind"],
        "protocol_sha256": protocol_pin, "window_sessions": calendar[end - 59:end + 1],
        "evaluation_through_session": evaluation, "evaluation_tail_sessions": calendar[end + 1:end + observed + 1],
        "evaluation_market_sha256": sha("market" + evaluation),
        "evaluation_market_observed_at": evaluation + "T17:00:00+08:00",
        "evaluated_at": evaluation + "T20:00:00+08:00", "accounts": accounts,
    }


def sealed(document):
    payload = json.dumps(document)
    return payload.encode(), sha(payload)


class SyntheticForwardPairTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2025, 7, 1, tzinfo=timezone.utc)
        self.configure_trial(synthetic_calendar())

    def configure_trial(self, calendar, horizon=5):
        self.calendar = calendar
        self.protocol = synthetic_protocol(self.calendar)
        if horizon != 5:
            self.protocol["candidate_label_horizon_sessions"] = horizon
        self.protocol_bytes = json.dumps(self.protocol).encode("utf-8")
        self.pin = hashlib.sha256(self.protocol_bytes).hexdigest()
        self.ledgers = {}
        self.replace("baseline", nav_path(30050, 30100, 30150))
        self.replace("candidate", nav_path(30100, 30200, 30200))
        self.replace("stress_baseline", nav_path(30040, 30090, 30140))
        self.replace("stress_candidate", nav_path(30090, 30190, 30190))

    def replace(self, role: str, path: list[Decimal]) -> None:
        self.ledgers[role] = ledger(self.protocol, self.pin, self.calendar, role, path)

    def endpoint(self, **kwargs):
        return endpoint_document(self.protocol, self.pin, self.calendar, self.ledgers, **kwargs)

    def cli_inputs(self, root, proof):
        files = {"protocol": self.protocol_bytes, "calendar": json.dumps(self.calendar).encode(),
                 "endpoint-proof": sealed(proof)[0]}
        files.update({role: json.dumps(value).encode() for role, value in self.ledgers.items()})
        arguments = [sys.executable, "-B", str(Path(__file__).with_name("validate_forward_pair.py"))]
        for key, content in files.items():
            path = root / (key + ".json")
            path.write_bytes(content)
            arguments.extend(("--" + key.replace("_", "-"), str(path)))
        arguments.extend(("--protocol-sha256", self.pin,
                          "--endpoint-proof-sha256", hashlib.sha256(files["endpoint-proof"]).hexdigest(),
                          "--calendar-sha256", hashlib.sha256(files["calendar"]).hexdigest()))
        return arguments, files

    def evaluate(self, proof=...) -> dict:
        if proof is ...:
            complete = all(len(self.ledgers.get(role, {}).get("rows", [])) == 60 for role in ROLES)
            proof = self.endpoint() if complete else None
        receipt = sealed(proof) if isinstance(proof, dict) else proof
        ledger_pins = {role: sha(json.dumps(lane)) for role, lane in self.ledgers.items()}
        return validate_pair(self.protocol, self.pin, self.calendar, self.ledgers,
                             endpoint_receipt=receipt, ledger_pins=ledger_pins, now=self.now)

    def test_exact_sixty_two_winning_blocks_and_reported_pressure(self):
        result = self.evaluate()
        self.assertEqual(result["state"], "PASS")
        self.assertEqual(result["evidence_kind"], "SYNTHETIC")
        self.assertEqual(result["endpoint_gate"]["state"], "MATURE")
        base = result["base_5bp_per_side"]
        self.assertEqual(base["candidate_beating_blocks"], 2)
        self.assertEqual(base["net_excess_cny"], Decimal(50))
        self.assertEqual(base["candidate"]["net_profit_cny"], Decimal(200))
        self.assertEqual(result["stress_10bp_per_side"]["candidate"]["slippage_cost_cny"], Decimal(10))
        self.assertEqual(base["candidate"]["pnl_concentration"]["net_pnl_excluding_best_positive_day_cny"],
                         Decimal(195))

    def test_fifty_nine_and_asymmetric_settlement_waits(self):
        self.ledgers["candidate"]["rows"].pop()
        self.ledgers["stress_candidate"]["rows"].pop()
        result = self.evaluate()
        self.assertEqual(result["state"], "WAITING")
        self.assertEqual(result["base_5bp_per_side"]["common_completed_sessions"], 59)

    def test_missing_endpoint_proof_waits_after_sixty_without_moving_economic_window(self):
        waiting, mature = self.evaluate(proof=None), self.evaluate()
        self.assertEqual(waiting["state"], "WAITING")
        self.assertIn("PINNED_ENDPOINT_PROOF_REQUIRED", waiting["waiting_reasons"])
        self.assertEqual(waiting["base_5bp_per_side"], mature["base_5bp_per_side"])
        self.assertEqual(waiting["stress_10bp_per_side"], mature["stress_10bp_per_side"])
        self.assertLess(mature["base_5bp_per_side"]["last_common_session"],
                        mature["endpoint_gate"]["evaluation_through_session"])

    def test_economic_reject_is_provisional_until_endpoints_mature(self):
        self.replace("candidate", nav_path(30050, 30100, 32000))
        waiting, mature = self.evaluate(proof=None), self.evaluate()
        self.assertEqual(waiting["state"], "WAITING")
        self.assertEqual(waiting["fixed_window_economic_flags"], mature["rejection_reasons"])
        self.assertEqual(mature["state"], "REJECT")

    def test_pending_label_position_and_receivable_are_independent_gates(self):
        last = self.ledgers["candidate"]["rows"][-1]
        last["receivables_cny"] = "12.50"
        last["stock_market_value_cny"] = str(Decimal(last["stock_market_value_cny"]) - Decimal("12.50"))
        proof = self.endpoint()
        target = proof["accounts"]["candidate"]
        target["labels"]["complete"] = False
        target["terminal_disposition"]["unresolved_boundary_positions"] = 1
        target["terminal_disposition"]["unresolved_boundary_receivables_cny"] = "12.50"
        report = self.evaluate(proof=proof)
        self.assertEqual(report["state"], "WAITING")
        self.assertIn("LABEL_ENDPOINTS_NOT_MATURE:candidate", report["waiting_reasons"])
        self.assertIn("TERMINAL_POSITIONS_OR_RECEIVABLES_PENDING:candidate", report["waiting_reasons"])
        target["labels"]["complete"] = True
        target["terminal_disposition"]["unresolved_boundary_positions"] = 0
        receivable_only = self.evaluate(proof)
        self.assertEqual(receivable_only["waiting_reasons"], ["TERMINAL_POSITIONS_OR_RECEIVABLES_PENDING:candidate"])
        target["terminal_disposition"]["unresolved_boundary_receivables_cny"] = "0"
        self.assertEqual(self.evaluate(proof)["state"], "PASS")

    def test_explicitly_unobserved_label_endpoint_remains_pending(self):
        proof = self.endpoint()
        proof["accounts"]["candidate"]["labels"].update(complete=False, last_observed_endpoint_session=None)
        report = self.evaluate(proof)
        self.assertEqual(report["state"], "WAITING")
        self.assertIn("LABEL_ENDPOINTS_NOT_MATURE:candidate", report["waiting_reasons"])
        proof["accounts"]["candidate"]["labels"]["complete"] = True
        self.assertIn("ENDPOINT_LABEL_CLOCK_OR_DATE:candidate", self.evaluate(proof)["waiting_reasons"])

    def test_day_sixty_cut_does_not_dispose_positions_already_in_its_ledger(self):
        proof = self.endpoint()
        candidate = proof["accounts"]["candidate"]
        day = proof["window_sessions"][-1]
        candidate["terminal_disposition"].update(settled_through_session=day, observed_at=day + "T19:00:00+08:00",
                                                 settlement_sha256=candidate["terminal_settlement_sha256"])
        self.assertIn("ENDPOINT_DISPOSITION_CHANGED_DAY_60:candidate", self.evaluate(proof)["waiting_reasons"])

    def test_flat_day_sixty_can_reuse_its_own_native_settlement(self):
        close = self.ledgers["candidate"]["rows"][-1]
        close.update(cash_cny=close["nav_cny"], stock_market_value_cny="0", holdings_count=0,
                     simulated_fill_count=1, transaction_fees_cny="5.10")
        proof = self.endpoint()
        tail = proof["accounts"]["candidate"]["terminal_disposition"]
        self.assertEqual(tail["settlement_sha256"], close["settlement_sha256"])
        self.assertEqual(self.evaluate(proof)["state"], "PASS")

    def test_wrong_proof_pin_wrong_window_ledger_drift_and_real_mode_mix_wait(self):
        encoded, _ = sealed(self.endpoint())
        self.assertIn("ENDPOINT_PROOF_PIN_MISMATCH", self.evaluate((encoded, sha("other")))["waiting_reasons"])
        proof = self.endpoint()
        proof["window_sessions"][-1] = self.calendar[61]
        self.assertIn("ENDPOINT_PROTOCOL_OR_WINDOW_MISMATCH", self.evaluate(proof)["waiting_reasons"])
        proof = self.endpoint()
        proof["evidence_kind"] = "REAL"
        self.assertIn("ENDPOINT_EVIDENCE_KIND_OR_SCHEMA", self.evaluate(proof)["waiting_reasons"])
        proof = self.endpoint()
        self.ledgers["candidate"]["rows"][0]["additional_note"] = "synthetic altered row"
        self.assertIn("ENDPOINT_TERMINAL_LEDGER_MISMATCH:candidate", self.evaluate(proof)["waiting_reasons"])

    def test_future_evaluation_clock_cannot_mature_existing_labels(self):
        proof = self.endpoint()
        proof["evaluated_at"] = "2025-08-04T15:30:00+08:00"
        result = self.evaluate(proof)
        self.assertEqual(result["state"], "WAITING")
        self.assertIn("ENDPOINT_EVALUATION_CLOCK", result["waiting_reasons"])

    def test_cross_year_h10_requires_approved_tail_and_ten_trading_sessions(self):
        days = [date(2026, 9, 1) + timedelta(days=offset) for offset in range(150)]
        old = [day.isoformat() for day in days if day.year == 2026 and day.weekday() < 5][-61:]
        appended = [day.isoformat() for day in days if day.year == 2027 and day.weekday() < 5 and day.day != 1]
        calendar = old + appended
        self.configure_trial(calendar, horizon=10)
        self.now = datetime(2027, 3, 1, tzinfo=timezone.utc)
        mature = self.endpoint()
        h5_only = self.endpoint(observed_sessions=5)
        self.calendar = old
        unapproved = self.evaluate(mature)
        self.assertEqual(unapproved["state"], "WAITING")
        self.assertIn("CALENDAR_COVERAGE_SHORT_OF_LABEL_ENDPOINTS", unapproved["waiting_reasons"])
        self.calendar = calendar
        insufficient = self.evaluate(h5_only)
        self.assertEqual(insufficient["state"], "WAITING")
        self.assertIn("LABEL_ENDPOINTS_NOT_MATURE:candidate", insufficient["waiting_reasons"])
        self.assertNotIn("LABEL_ENDPOINTS_NOT_MATURE:baseline", insufficient["waiting_reasons"])
        approved = self.evaluate(mature)
        self.assertEqual(approved["state"], "PASS")
        self.assertEqual(approved["base_5bp_per_side"]["last_common_session"], "2026-12-31")
        self.assertEqual(approved["endpoint_gate"]["required_label_endpoints"]["candidate"], appended[9])
        mature["evaluation_tail_sessions"].pop(2)
        self.assertIn("ENDPOINT_EVALUATION_CALENDAR_MISMATCH", self.evaluate(mature)["waiting_reasons"])

    def test_real_mode_waits_for_artifacts_and_rejects_synthetic_proof(self):
        # Deliberately mark these test inputs REAL only to verify the production rejection path.
        self.protocol["evidence_kind"] = "REAL"
        self.pin = sha(json.dumps(self.protocol))
        for lane in self.ledgers.values():
            lane.update(evidence_kind="REAL", protocol_sha256=self.pin)
        proof = self.endpoint()
        self.assertIn("ENDPOINT_ARTIFACT_ROOT_REQUIRED", self.evaluate(proof)["waiting_reasons"])
        proof["evidence_kind"] = "SYNTHETIC"
        self.assertIn("ENDPOINT_EVIDENCE_KIND_OR_SCHEMA", self.evaluate(proof)["waiting_reasons"])

    def test_empty_inputs_wait_when_verified_calendar_is_short(self):
        self.calendar = self.calendar[:30]
        for lane in self.ledgers.values():
            lane["rows"] = []
        result = self.evaluate()
        self.assertEqual(result["state"], "WAITING")
        self.assertIn("CALENDAR_COVERAGE_SHORT_OF_60_SESSIONS", result["waiting_reasons"])

    def test_no_pressure_pair_cannot_pass(self):
        del self.ledgers["stress_baseline"], self.ledgers["stress_candidate"]
        result = self.evaluate()
        self.assertEqual(result["state"], "WAITING")
        self.assertIn("PRESSURE_PAIR_SHORT_OF_60_SESSIONS", result["waiting_reasons"])

    def test_pressure_replays_the_original_frozen_intent(self):
        self.ledgers["stress_candidate"]["rows"][0]["intent_sha256"] = sha("recomputed-late")
        with self.assertRaisesRegex(InvalidEvidence, "PRESSURE_MUST_REUSE_FROZEN_INTENT"):
            self.evaluate()

    def test_only_primary_candidate_drawdown_can_veto_economics(self):
        self.replace("baseline", nav_path(30050, 25000, 30150))
        self.replace("candidate", nav_path(30100, 30200, 30300))
        self.replace("stress_candidate", nav_path(30090, 25000, 25000))
        report = self.evaluate()
        self.assertEqual(report["state"], "PASS")
        self.assertIsNotNone(report["first_drawdown_over_budget_by_account_role"]["baseline"])
        self.assertIsNotNone(report["first_drawdown_over_budget_by_account_role"]["stress_candidate"])
        self.assertIn("CANDIDATE_NET_NOT_POSITIVE", report["stress_10bp_per_side"]["economic_flags"])

    def test_positive_over_m4_in_only_one_block_rejects(self):
        self.replace("candidate", nav_path(30050, 30100, 32000))
        result = self.evaluate()
        self.assertEqual(result["state"], "REJECT")
        self.assertEqual(result["rejection_reasons"], ["CANDIDATE_FEWER_THAN_TWO_WINNING_BLOCKS"])

    def test_negative_or_tied_net_does_not_pass(self):
        self.replace("baseline", nav_path(29900, 29800, 29700))
        self.replace("candidate", nav_path(29950, 29900, 30000))
        self.assertIn("CANDIDATE_NET_NOT_POSITIVE", self.evaluate()["rejection_reasons"])
        self.replace("baseline", nav_path(30010, 30020, 30100))
        self.replace("candidate", nav_path(30020, 30040, 30100))
        self.assertIn("CANDIDATE_NO_NET_EXCESS_OVER_M4", self.evaluate()["rejection_reasons"])

    def test_block_compares_compounded_returns_from_own_nav(self):
        self.replace("baseline", nav_path(30400, 30500, 30600))
        self.replace("candidate", nav_path(30200, 30300, 30400))
        result = self.evaluate()
        self.assertEqual(result["base_5bp_per_side"]["candidate_beating_blocks"], 2)
        self.assertEqual(result["state"], "REJECT")

    def test_exact_ten_percent_is_numeric_boundary_with_latched_halt(self):
        self.replace("candidate", nav_path(31000, 27900, 31200))
        report = self.evaluate()
        self.assertEqual(report["state"], "PASS")
        self.assertEqual(report["base_5bp_per_side"]["candidate"]["max_drawdown"], Decimal("0.10"))

    def test_over_ten_percent_fails_before_window_completion(self):
        self.replace("candidate", nav_path(31000, 27899))
        del self.ledgers["stress_candidate"]["rows"][40:]
        report = self.evaluate()
        self.assertEqual(report["state"], "REJECT")
        self.assertTrue(report["rejection_reasons"][0].startswith("DRAWDOWN_EXCEEDS_10_PERCENT:candidate"))

    def test_new_risk_after_halt_rejects(self):
        self.replace("candidate", nav_path(31000, 27900, 31200))
        row = self.ledgers["candidate"]["rows"][41]
        row.update(buy_fill_count=1, simulated_fill_count=1, risk_accepts_new_at_decision=True)
        with self.assertRaisesRegex(InvalidEvidence, "RISK_STATE_OR_NEW_BUY"):
            self.evaluate()

    def test_missing_interior_session_rejects(self):
        self.ledgers["candidate"]["rows"].pop(3)
        with self.assertRaisesRegex(InvalidEvidence, "LEDGER_MUST_BE_COMMON_CALENDAR_PREFIX"):
            self.evaluate()

    def test_mismatched_cash_contract_source_or_late_clock_rejects(self):
        lane = self.ledgers["candidate"]
        row = lane["rows"][0]
        cases = [
            (lane, "initial_cash_cny", "29999", "LEDGER_INITIAL_CASH_OR_HOLDINGS"),
            (lane, "matching_terms_sha256", sha("unmatched"), "LEDGER_CONTRACT_BINDING"),
            (row, "market_snapshot_sha256", sha("unmatched"), "MISMATCHED_SHARED_SNAPSHOT_OR_CLOCK"),
            (row, "cohort_sealed_at", row["session"] + "T09:15:00+08:00", "DECISION_CLOCK"),
            (row, "signal_session", row["session"], "DECISION_CLOCK"),
            (row, "settled_at", "2026-01-06T15:30:00+08:00", "SETTLEMENT_CLOCK"),
            (row, "mark_only", True, "UNRECONCILED_OR_MARK_ONLY"),
            (row, "nav_cny", "40000", "CASH_NAV_CONTINUITY"),
            (row, "external_cash_flow_cny", "10", "CASH_NAV_CONTINUITY"),
            (row, "drawdown", "0.03", "DRAWDOWN_HIGH_WATER_MISMATCH"),
        ]
        for target, key, value, error in cases:
            with self.subTest(case=key):
                original, target[key] = target[key], value
                try:
                    with self.assertRaisesRegex(InvalidEvidence, error):
                        self.evaluate()
                finally:
                    target[key] = original

    def test_cli_reads_only_checks_actual_byte_pins_and_reports_synthetic(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            arguments, files = self.cli_inputs(root, self.endpoint())
            result = subprocess.run(arguments, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["evidence_kind"], "SYNTHETIC")
            self.assertEqual(json.loads(result.stdout)["state"], "PASS")
            self.assertEqual({path.stem: path.read_bytes() for path in root.iterdir()}, files)
            arguments[arguments.index("--endpoint-proof-sha256") + 1] = sha("bad-endpoint-proof")
            waiting = subprocess.run(arguments, capture_output=True, text=True, check=True)
            self.assertIn("ENDPOINT_PROOF_PIN_MISMATCH", json.loads(waiting.stdout)["waiting_reasons"])
            arguments[-1] = sha("bad-calendar")
            corrupted = subprocess.run(arguments, capture_output=True, text=True)
            self.assertEqual(corrupted.returncode, 2)
            self.assertEqual(json.loads(corrupted.stdout)["reason"], "CALENDAR_PIN_MISMATCH")

    def test_cli_verifies_market_label_and_settlement_receipt_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            proof = self.endpoint()
            receipts = root / "receipts"
            receipts.mkdir()

            def evidence(container, path_field, sha_field, name):
                path = receipts / f"{name}.json"
                payload = json.dumps({"evidence_kind": "SYNTHETIC", "artifact": name})
                path.write_bytes(payload.encode())
                container.update({path_field: path.relative_to(root).as_posix(), sha_field: sha(payload)})
                return path

            market = evidence(proof, "evaluation_market_path", "evaluation_market_sha256", "market")
            labels, settlements = {}, {}
            for role, entry in proof["accounts"].items():
                labels[role] = evidence(entry["labels"], "receipt_path", "receipt_sha256", f"labels-{role}")
                settlements[role] = evidence(entry["terminal_disposition"], "settlement_path", "settlement_sha256",
                                             f"settlement-{role}")
            arguments, _ = self.cli_inputs(root, proof)

            def run():
                result = subprocess.run(arguments, capture_output=True, text=True, check=True)
                return json.loads(result.stdout)

            accepted = run()
            self.assertEqual((accepted["state"], accepted["evidence_kind"]), ("PASS", "SYNTHETIC"))
            for path, label in ((market, "market"), (labels["candidate"], "labels:candidate"),
                                (settlements["stress_candidate"], "settlement:stress_candidate")):
                with self.subTest(label=label):
                    original = path.read_bytes()
                    path.write_bytes(original + b"tampered")
                    self.assertIn(f"ENDPOINT_ARTIFACT_PIN_MISMATCH:{label}", run()["waiting_reasons"])
                    path.unlink()
                    self.assertIn(f"ENDPOINT_ARTIFACT_UNAVAILABLE:{label}", run()["waiting_reasons"])
                    path.write_bytes(original)
            proof["evaluation_market_path"] = "../market.json"
            arguments, _ = self.cli_inputs(root, proof)
            self.assertIn("ENDPOINT_ARTIFACT_PATH:market", run()["waiting_reasons"])


if __name__ == "__main__":
    unittest.main()
