"""Check the accepted 2026 seed and isolated, explicitly synthetic append cases."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

from prove_forward_calendar import (
    APPROVAL_SCHEMA, BASE_FILE, PREFIX_FILE, PROOF_FILE, SEED_SHA256, SESSIONS_FILE,
    json_bytes, prove,
)
from validate_forward_pair import axis_for


SOURCE = Path(__file__).resolve().parents[4]
SEED = SOURCE / "docs" / "evidence" / "personal-p4-20261116" / "actual" / "observer-calendar-2026.json"
SCRIPT = Path(__file__).with_name("prove_forward_calendar.py")
NOW = datetime(2026, 11, 21, tzinfo=timezone.utc)
OLD_URLS = ("https://www.sse.com.cn/SYNTHETIC-OLD", "https://www.szse.cn/SYNTHETIC-OLD")
NEXT_URLS = ("https://www.sse.com.cn/SYNTHETIC-NEXT", "https://www.szse.cn/SYNTHETIC-NEXT")


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def parsed(path):
    return json.loads(path.read_bytes())


class ActualLegacyCalendarTest(unittest.TestCase):
    def test_cli_exports_actual_2026_seed_and_matches_native_calendar_day_for_day(self):
        before = pin(SEED)
        self.assertEqual(before, SEED_SHA256)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "verified"
            run = subprocess.run([sys.executable, "-B", str(SCRIPT), "--base", str(SEED),
                                  "--base-sha256", before, "--output", str(output)],
                                 capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(run.stdout)["evidence_kind"], "REAL")
            proof = parsed(output / PROOF_FILE)
            sessions = parsed(output / SESSIONS_FILE)
            self.assertEqual(proof["verified_through"], "2026-12-31")
            self.assertEqual((proof["calendar_days"], proof["trading_sessions"], proof["weekday_closures"],
                              proof["weekend_closures"]), (153, 103, 6, 44))
            self.assertEqual(proof["output_sha256"][BASE_FILE], before)
            self.assertEqual(proof["output_sha256"][SESSIONS_FILE], pin(output / SESSIONS_FILE))
            self.assertEqual(proof["output_sha256"][PREFIX_FILE], pin(output / PREFIX_FILE))
            prior, recent = axis_for(sessions, "2026-11-23")
            self.assertEqual((prior, len(recent), recent[-1]), ("2026-11-20", 29, "2026-12-31"))
            code = (
                "import json,sys; from datetime import date,timedelta; from pathlib import Path; "
                "sys.path.insert(0,sys.argv[1]); "
                "from qtrade.monitoring.data_freshness import Calendar; cal=Calendar(Path(sys.argv[2])); "
                "days=[cal.start+timedelta(days=i) for i in range((cal.end-cal.start).days+1)]; "
                "print(json.dumps([day.isoformat() for day in days if cal.is_open(day)]))"
            )
            oracle = subprocess.run([sys.executable, "-B", "-c", code, str(SOURCE / "src"), str(SEED)],
                                    check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(oracle.stdout), sessions)
        self.assertEqual(pin(SEED), before)


class SyntheticCalendarTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / "original" / "observer-calendar.json"
        self.extension = self.root / "proposed" / "observer-calendar.json"
        self.approval = self.root / "sealed" / "approval.json"
        self.output = self.root / "accepted"
        for path in (self.base, self.extension, self.approval):
            path.parent.mkdir()
        self.original = {"valid_from": "2026-12-23", "valid_through": "2026-12-31", "timezone": "Asia/Shanghai",
                         "sources": list(OLD_URLS), "weekday_closures": ["2026-12-25"], "limitation": "SYNTHETIC"}
        self.next = {**self.original, "valid_through": "2027-01-08", "sources": [*OLD_URLS, *NEXT_URLS],
                     "weekday_closures": ["2026-12-25", "2027-01-01"]}
        self.base.write_bytes(json_bytes(self.original))
        for exchange in ("SSE", "SZSE"):
            (self.approval.parent / f"{exchange}.txt").write_text(f"SYNTHETIC {exchange} evidence", encoding="utf-8")
        self.seal_approval()

    def seal_approval(self, **changes):
        self.extension.write_bytes(json_bytes(self.next))
        prior_end = date.fromisoformat(parsed(self.base)["valid_through"])
        value = {"schema_version": APPROVAL_SCHEMA, "evidence_kind": "SYNTHETIC", "state": "APPROVED",
                 "approval_id": "SYNTHETIC-CROSS-YEAR", "base_calendar_sha256": pin(self.base),
                 "extended_calendar_sha256": pin(self.extension),
                 "append_from": (prior_end + timedelta(days=1)).isoformat(), "append_through": self.next["valid_through"],
                 "approved_at": "2026-11-20T09:00:00+08:00", "official_notices": [
                     {"exchange": name, "url": url, "document": f"{name}.txt",
                      "sha256": pin(self.approval.parent / f"{name}.txt"), "observed_at": "2026-11-19T15:30:00+08:00"}
                     for name, url in zip(("SSE", "SZSE"), NEXT_URLS)]}
        value.update(changes)
        self.approval.write_bytes(json_bytes(value))

    def append(self, **options):
        args = {"extension": self.extension, "approval": self.approval, "approval_pin": pin(self.approval),
                "synthetic": True, "now": NOW}
        args.update(options)
        return prove(self.base, pin(self.base), self.output, **args)

    def test_cross_year_append_retains_every_date_and_extends_pair_axis(self):
        before = self.root / "old-proof"
        prove(self.base, pin(self.base), before, synthetic=True, now=NOW)
        self.next["valid_through"] = "2027-04-08"
        self.seal_approval()
        proof = self.append()
        old = parsed(before / PREFIX_FILE)
        later = parsed(self.output / PREFIX_FILE)
        self.assertEqual((proof["state"], proof["evidence_kind"]), ("APPROVED_APPEND", "SYNTHETIC"))
        self.assertEqual(old, later[:len(old)])
        self.assertEqual(proof["retained_base_terminal_prefix_sha256"], later[len(old) - 1]["prefix_sha256"])
        appended = {row["date"]: row for row in later[len(old):]}
        self.assertEqual(appended["2027-01-01"]["state"], "WEEKDAY_CLOSED")
        self.assertEqual(appended["2027-01-02"]["state"], "WEEKEND_CLOSED")
        self.assertEqual(appended["2027-01-04"]["previous_open_session"], "2026-12-31")
        prior, window = axis_for(parsed(self.output / SESSIONS_FILE), "2026-12-31")
        self.assertEqual(prior, "2026-12-30")
        self.assertEqual(window[:2], ["2026-12-31", "2027-01-04"])
        self.assertEqual(len(window), 60)

    def test_second_append_verifies_previous_proof_and_its_entire_prefix(self):
        self.append()
        first = self.output
        first_rows = parsed(first / PREFIX_FILE)
        self.base = first / BASE_FILE
        self.output = self.root / "accepted-next"
        self.next["valid_through"] = "2027-01-15"
        self.seal_approval()
        parent = first / PROOF_FILE
        proof = self.append(prior_proof=parent, prior_proof_pin=pin(parent))
        self.assertEqual(proof["parent_proof_sha256"], pin(parent))
        self.assertEqual(first_rows, parsed(self.output / PREFIX_FILE)[:len(first_rows)])
        self.assertEqual(proof["initial_seed_sha256"], pin(self.root / "original" / BASE_FILE))

    def test_cannot_reopen_old_closure_or_close_old_open_session(self):
        for old_closures in ([], ["2026-12-24", "2026-12-25"]):
            with self.subTest(old_closures=old_closures):
                self.next["weekday_closures"] = [*old_closures, "2027-01-01"]
                self.seal_approval()
                with self.assertRaisesRegex(ValueError, "CERTIFIED_SESSION_OR_CLOSURE_CHANGED"):
                    self.append()
                self.assertFalse(self.output.exists())

    def test_future_calendar_cannot_enter_real_mode_as_base_or_unapproved_append(self):
        with self.assertRaisesRegex(ValueError, "ACCEPTED_2026_SEED_OR_PINNED_PARENT_PROOF_REQUIRED"):
            prove(self.extension, pin(self.extension), self.output, now=NOW)
        with self.assertRaisesRegex(ValueError, "EXTENSION_REQUIRES_PINNED_APPROVAL"):
            self.append(approval=None)
        self.seal_approval(evidence_kind="REAL")
        with self.assertRaisesRegex(ValueError, "APPROVAL_CALENDAR_BINDING"):
            self.append()

    def test_approval_binds_candidate_bytes_and_unbroken_nominal_dates(self):
        self.next["limitation"] = "SYNTHETIC modified after seal"
        self.extension.write_bytes(json_bytes(self.next))
        with self.assertRaisesRegex(ValueError, "APPROVAL_CALENDAR_BINDING"):
            self.append()
        self.seal_approval(append_from="2027-01-04")
        with self.assertRaisesRegex(ValueError, "APPROVAL_CALENDAR_BINDING"):
            self.append()

    def test_approval_requires_both_verified_official_notice_bytes(self):
        (self.approval.parent / "SSE.txt").write_bytes(b"SYNTHETIC changed evidence")
        with self.assertRaisesRegex(ValueError, "OFFICIAL_NOTICE_SHA256_MISMATCH"):
            self.append()
        notices = parsed(self.approval)["official_notices"][1:]
        self.seal_approval(official_notices=notices)
        with self.assertRaisesRegex(ValueError, "BOTH_EXCHANGES_AND_SOURCE_HISTORY_REQUIRED"):
            self.append()

    def test_approval_has_to_precede_first_appended_auction(self):
        self.seal_approval(approved_at="2027-01-04T09:15:00+08:00")
        now = datetime(2027, 1, 4, tzinfo=timezone.utc) + timedelta(hours=3)
        with self.assertRaisesRegex(ValueError, "APPROVAL_AFTER_FIRST_APPENDED_OPENING_CUTOFF"):
            self.append(now=now)

    def test_proof_cannot_be_written_inside_accepted_source_tree(self):
        self.output = self.base.parent / "proof"
        with self.assertRaisesRegex(ValueError, "FRESH_DISJOINT_PROOF_OUTPUT_REQUIRED"):
            self.append()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
