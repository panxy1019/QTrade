"""Synthetic P3-shaped signals and an isolated SQLite root only."""

from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from forward_pair_seal import DATABASE, SCHEMA, digest, read_seal, seal_decision
from validate_forward_pair import PROTOCOL_SCHEMA, ROLES, InvalidEvidence, local_time


def rehash(signal):
    signal["content_hash"] = digest({key: value for key, value in signal.items() if key != "content_hash"})
    return signal


def synthetic_days():
    first = date(2026, 9, 1)
    days = [first + timedelta(days=offset) for offset in range(150)]
    return [day.isoformat() for day in days if day.weekday() < 5 and day != date(2027, 1, 1)]


def synthetic_signal(days, execution, role):
    offset = days.index(execution)
    prior = days[offset - 1]
    archive_model = "M4" if role == "baseline" else "SYNTHETIC-CANDIDATE"
    source_pin = digest(["SYNTHETIC-SOURCE", prior])
    at = lambda hour: local_time(prior, hour).isoformat()
    key = {"model_id": archive_model, "data_pin": source_pin, "decision_session": execution,
           "policy_id": f"SYNTHETIC-{role}"}
    source = {"state": "READY/FRESH", "last_expected_close": prior, "ready_at": at(20),
              "data_pin": source_pin, "used_inputs": {"source/manifest.json": source_pin}}
    market = {"signal_session": prior, "available_at": at(19), "target_entry_exposure": "0.50",
              "closes": [{"session": day, "close": 5.14} for day in days[offset - 60:offset]],
              "used_inputs": {"source/benchmark.json": digest(["SYNTHETIC-BENCHMARK", prior])}}
    return rehash({
        "schema_version": "qtrade.personal-forward-signal.v1", "mode": "FORWARD_SIGNAL_ONLY",
        "state": "READY", "evidence_kind": "SYNTHETIC", "key": key, "signal_run_id": digest(key),
        "request_binding": digest(["SYNTHETIC-REQUEST", role, prior]), "effective_session": execution,
        "generated_at": at(21), "first_seen_at": at(21), "decision_available_at": at(21),
        "model": {"model_id": archive_model, "files": {"model.txt": digest(archive_model)}},
        "source": source, "feature_input": {"source_data_pin": source_pin, "sha256": digest([role, prior])},
        "candidate_input": {"sha256": digest(["SYNTHETIC-CANDIDATES", prior])},
        "predictions": [
            {"instrument": "SH600000", "session": prior, "raw_close": 10.1, "available_at": at(18),
             "state": "ELIGIBLE", "score": 0.1 if role == "baseline" else 0.8, "rank": 1, "reasons": []},
            {"instrument": "SZ000001", "session": prior, "raw_close": None, "available_at": at(18),
             "state": "UNKNOWN", "score": 0.2, "rank": None, "reasons": ["SYNTHETIC_MISSING"]},
        ],
        "market_filter_observation": market,
        "risk_observation": {"signal_session": prior, "available_at": at(20), "sha256": digest(["risk", prior])},
        "model_fit_count": 0, "processor_fit_count": 0, "pickle_loaded": False,
        "live_trading_enabled": False, "rolling_enabled": False, "paper_admission": False,
        "execution_admitted": False,
    })


class SyntheticJointSealTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "new-pair-only"
        self.days = synthetic_days()
        self.start = "2027-01-04"
        self.protocol = {"schema_version": PROTOCOL_SCHEMA, "evidence_kind": "SYNTHETIC",
                         "frozen_at": "2026-12-31T14:00:00+08:00", "start_session": self.start,
                         "max_positions": 3, "account_ids": {role: "synthetic-" + role for role in ROLES},
                         "baseline_strategy_sha256": digest("synthetic-base"),
                         "candidate_strategy_sha256": digest("synthetic-candidate"),
                         "matching_terms_sha256": digest("synthetic-common-terms")}
        self.pin = hashlib.sha256(json.dumps(self.protocol, indent=2).encode()).hexdigest()
        self.now = local_time(self.start, 9, 14)

    def inputs(self, execution=None):
        return [synthetic_signal(self.days, execution or self.start, role) for role in ("baseline", "candidate")]

    def seal(self, signals=None, *, now=None, calendar=None, checkpoints=None):
        first, second = self.inputs() if signals is None else signals
        return seal_decision(self.root, self.protocol, self.pin, self.days if calendar is None else calendar,
                             first, second, {"baseline": None, "candidate": None} if checkpoints is None else checkpoints,
                             now=self.now if now is None else now)

    def test_atomic_round_trip_and_idempotent_recovery_under_original_clock(self):
        self.assertIsNone(read_seal(self.root, self.start, protocol_pin=self.pin))
        self.assertFalse(self.root.exists())
        signals = self.inputs()
        receipt = self.seal(signals)
        db = self.root / DATABASE
        original_bytes = db.read_bytes()
        self.assertEqual(receipt["schema_version"], SCHEMA)
        self.assertEqual(receipt["signal_session"], "2026-12-31")
        self.assertEqual(receipt["cohort_sealed_at"], self.now.isoformat())
        self.assertEqual(receipt["signals"], dict(zip(("baseline", "candidate"), signals, strict=True)))
        self.assertEqual(receipt["joint_seal_sha256"], digest({k: v for k, v in receipt.items() if k != "joint_seal_sha256"}))
        self.assertEqual(receipt, read_seal(self.root, self.start, protocol_pin=self.pin))
        self.assertEqual(receipt, self.seal(signals, now=local_time(self.start, 10)))
        self.assertEqual(db.read_bytes(), original_bytes)

    def test_late_absent_seal_is_never_created_and_real_clock_override_is_rejected(self):
        with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_PAST_CUTOFF"):
            self.seal(now=local_time(self.start, 9, 15))
        self.assertFalse(self.root.exists())
        self.protocol["evidence_kind"] = "REAL"
        with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_CLOCK_OVERRIDE_FORBIDDEN"):
            self.seal()

    def test_missed_first_or_missing_adjacent_seal_cannot_be_bypassed(self):
        cp = {"baseline": digest("baseline-checkpoint"), "candidate": digest("candidate-checkpoint")}
        second, third = "2027-01-05", "2027-01-06"
        with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_MISSING_FIRST_SESSION"):
            self.seal(self.inputs(second), now=local_time(second, 8), checkpoints=cp)
        self.seal()
        with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_NONCONTIGUOUS_PREFIX"):
            self.seal(self.inputs(third), now=local_time(third, 8), checkpoints=cp)
        self.assertIsNone(read_seal(self.root, second))
        with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_CLOCK_OUTSIDE_PROSPECTIVE_WINDOW"):
            self.seal(self.inputs(second), now=local_time(second, 9, 15), checkpoints=cp)
        self.assertIsNone(read_seal(self.root, second))

    def test_same_day_change_cannot_replace_even_after_cutoff(self):
        receipt = self.seal()
        changed = self.inputs()
        changed[1]["predictions"][0]["score"] = 0.7
        rehash(changed[1])
        with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_EXISTING_INPUT_CONFLICT"):
            self.seal(changed, now=local_time(self.start, 10))
        self.assertEqual(read_seal(self.root, self.start), receipt)

    def test_shared_sources_qualification_market_risk_and_digest_are_strict(self):
        for case, reason in (("ready", "JOINT_SEAL_SHARED_SOURCE_PIN_OR_CLOCK_MISMATCH"),
                             ("qualification", "JOINT_SEAL_CANDIDATE_QUALIFICATION_MISMATCH"),
                             ("market", "JOINT_SEAL_MA60_MISMATCH"), ("risk", "JOINT_SEAL_RISK_MISMATCH"),
                             ("wrong_market_day", "JOINT_SEAL_MA60_WINDOW"),
                             ("off_mainboard", "JOINT_SEAL_MAINBOARD_PREDICTION"),
                             ("stale_close", "JOINT_SEAL_SIGNAL_SOURCE_BINDING"),
                             ("hash", "JOINT_SEAL_SIGNAL_DIGEST")):
            with self.subTest(case=case):
                signals = self.inputs()
                second = signals[1]
                match case:
                    case "ready":
                        second["source"]["ready_at"] = "2026-12-31T20:20:00+08:00"
                    case "qualification":
                        second["predictions"][0]["state"] = "INELIGIBLE"
                    case "market":
                        second["market_filter_observation"]["closes"][-1]["close"] = 4.90
                    case "risk":
                        second["risk_observation"]["sha256"] = digest("different risk context")
                    case "wrong_market_day":
                        second["market_filter_observation"]["closes"][0]["session"] = "2026-08-01"
                    case "off_mainboard":
                        second["predictions"][0]["instrument"] = "SZ300001"
                    case "stale_close":
                        second["source"]["last_expected_close"] = "2026-12-30"
                    case "hash":
                        second["predictions"][0]["score"] = 0.001
                if case != "hash":
                    rehash(second)
                with self.assertRaisesRegex(InvalidEvidence, reason):
                    self.seal(signals)
                self.assertFalse(self.root.exists())

    def test_adjacent_checkpoint_inputs_and_stable_models_are_bound(self):
        first = self.seal()
        second = "2027-01-05"
        signals = self.inputs(second)
        cp = {"baseline": digest("baseline-checkpoint"), "candidate": digest("candidate-checkpoint")}
        with self.assertRaises(InvalidEvidence):
            self.seal(signals, now=local_time(second, 8))
        changed = copy.deepcopy(signals)
        changed[1]["model"]["files"]["model.txt"] = digest("rolled-model")
        rehash(changed[1])
        with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_MODEL_OR_POLICY_CHANGED"):
            self.seal(changed, now=local_time(second, 8), checkpoints=cp)
        receipt = self.seal(signals, now=local_time(second, 8), checkpoints=cp)
        self.assertEqual(receipt["checkpoints"], cp)
        self.assertEqual(receipt["signal_session"], self.start)
        self.assertEqual(read_seal(self.root, self.start), first)

    def test_mature_calendar_may_append_future_sessions_without_rebinding_past_seal(self):
        short = self.days[:self.days.index(self.start) + 1]
        receipt = self.seal(calendar=short)
        self.assertEqual(self.seal(), receipt)
        changed = self.days[1:]
        with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_EXISTING_INPUT_CONFLICT"):
            self.seal(calendar=changed)

    def test_insert_is_rolled_back_if_clock_passes_cutoff_before_commit(self):
        first, second = self.inputs()
        with patch("forward_pair_seal.clock_now", side_effect=(self.now, self.now, local_time(self.start, 9, 15))):
            with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_PAST_CUTOFF_BEFORE_COMMIT"):
                seal_decision(self.root, self.protocol, self.pin, self.days, first, second,
                              {"baseline": None, "candidate": None})
        self.assertIsNone(read_seal(self.root, self.start))

    def test_concurrent_distinct_inputs_commit_exactly_one_pair(self):
        signals = self.inputs()
        contender = self.inputs()
        contender[1]["predictions"][0]["score"] = 0.5
        rehash(contender[1])

        def attempt(value):
            try:
                return self.seal(value)
            except InvalidEvidence as error:
                return str(error)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(attempt, (signals, contender)))
        self.assertIn("JOINT_SEAL_EXISTING_INPUT_CONFLICT", results)
        receipt = read_seal(self.root, self.start)
        self.assertIn(receipt, results)
        with closing(sqlite3.connect(self.root / DATABASE)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM joint_seals").fetchone(), (1,))

    def test_recovery_verifies_protocol_pin_and_detects_storage_tamper(self):
        self.seal()
        with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_PROTOCOL_MISMATCH"):
            read_seal(self.root, self.start, protocol_pin=digest("wrong protocol"))
        with closing(sqlite3.connect(self.root / DATABASE)) as db, db:
            payload = db.execute("SELECT body FROM joint_seals").fetchone()[0]
            released = json.loads(payload)
            released["checkpoints"]["baseline"] = digest("altered checkpoint")
            db.execute("UPDATE joint_seals SET body=?", (json.dumps(released),))
        with self.assertRaisesRegex(InvalidEvidence, "JOINT_SEAL_DATABASE_INTEGRITY"):
            read_seal(self.root, self.start)


if __name__ == "__main__":
    unittest.main()
