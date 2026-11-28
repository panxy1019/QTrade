import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import capture_persistence as cap
import persistence_intake as intake
from test_persistence_intake import CAL, LAG, FIRST, publication, store


class CaptureTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name).resolve() / "probe"
        self.root.mkdir()
        self.daily = self.root.parent / "p4"
        self.daily.mkdir()
        self.moment = cap.stamp("2026-11-22T18:00:00+08:00")
        self.calls = []
        self.slots = cap.schedule(self.cli("preview", None))
        self.names = ("SZ000001", "SZ000002", "SH600001")
        self.today = ("SZ000002", "SH600001", "SH600002")
        self.add(LAG, self.names)

    def add(self, day, names, decision=True):
        req, signal = publication(day, names)
        store(self.daily, day, signal, req=req, original=True, decision=decision)

    def cli(self, mode, day):
        self.calls.append((mode, day))
        return intake.run(mode, CAL, self.daily, day, clock=lambda: self.moment)

    def cycle(self, wall=None):
        return cap.cycle(self.root, self.slots, self.cli, clock=wall or (lambda: self.moment))

    def position(self, day, time):
        self.moment = cap.stamp(day + "T" + time + "+08:00")

    def seal(self, day):
        return self.root / "seals" / (day + ".json")

    def test_real_cli_preview_lag_and_wait_no_sources_written(self):
        before = {p: p.read_bytes() for p in self.daily.rglob("*.json")}
        self.assertEqual(len(cap.schedule(cap.invoke(CAL, self.daily, "preview"))), 20)
        self.assertEqual(cap.invoke(CAL, self.daily, "lag")["state"], "LAG_VERIFIED")
        self.assertEqual(before, {p: p.read_bytes() for p in self.daily.rglob("*.json")})

    def test_seal_and_reentry_do_not_rewrite(self):
        self.assertTrue(self.cycle()["enrolled"])
        self.add(FIRST, self.today)
        self.position(FIRST, "17:00:00")
        health = self.cycle()
        self.assertEqual(health["sealed_dates"], [FIRST])
        p = self.seal(FIRST)
        first = p.read_bytes(), p.stat().st_mtime_ns
        outer = cap.read(p)
        key = outer.pop("seal_sha256")
        encoded = json.dumps(outer, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        self.assertEqual(key, hashlib.sha256(encoded.encode("utf-8")).hexdigest())
        self.assertEqual(outer["kept"], list(self.today[:2]))
        self.assertEqual(outer["source_record"]["state"], "READY_TO_SEAL")
        self.calls.clear()
        self.assertEqual(self.cycle()["sealed_dates"], [FIRST])
        self.assertEqual(self.calls, [])
        self.assertEqual(first, (p.read_bytes(), p.stat().st_mtime_ns))

    def test_close_and_cutoff_no_retroactive_seal(self):
        self.cycle()
        self.position(FIRST, "14:59:59")
        self.cycle()
        self.assertNotIn(("observe", FIRST), self.calls)
        self.position(FIRST, "15:00:00")
        self.cycle()
        self.assertIn(("observe", FIRST), self.calls)
        self.add(FIRST, self.today)
        self.position(self.slots[0]["entry_session"], "09:30:00")
        self.calls.clear()
        self.assertEqual(self.cycle()["missing_dates"], [FIRST])
        self.assertEqual(self.calls, [])
        self.assertFalse(self.seal(FIRST).exists())
        # Wall-clock correction cannot re-open a missed session.
        self.position(FIRST, "17:00:00")
        self.assertEqual(self.cycle()["missing_dates"], [FIRST])
        self.assertEqual(self.calls, [])

    def test_clock_crosses_deadline_while_staging(self):
        self.cycle()
        self.add(FIRST, self.today)
        end = cap.stamp(self.slots[0]["deadline_at"])
        self.moment = end - cap.timedelta(microseconds=1)
        publish = cap.publish
        def crossed(path, record, **kwargs):
            if path == self.seal(FIRST):
                self.moment = end
            return publish(path, record, **kwargs)
        with patch.object(cap, "publish", side_effect=crossed):
            self.assertEqual(self.cycle()["missing_dates"], [FIRST])
        self.assertFalse(self.seal(FIRST).exists())

    def test_missing_day_can_be_followed_by_a_timely_observation(self):
        self.cycle()
        self.add(FIRST, self.today)
        second = self.slots[1]["signal_session"]
        self.add(second, self.names)
        self.position(second, "17:15:00")
        health = self.cycle()
        self.assertEqual((health["missing_dates"], health["sealed_dates"]), ([FIRST], [second]))
        self.assertFalse(self.seal(FIRST).exists())

    def test_incomplete_sample_closes_without_reading_retrospective_sources(self):
        self.position("2026-12-30", "16:00:00")
        self.calls.clear()
        h = self.cycle()
        self.assertEqual((h["state"], len(h["missing_dates"]), h["sealed_dates"]), ("SAMPLE_CLOSED", 20, []))
        self.assertEqual(self.calls, [])
        self.assertFalse((self.root / "enrollment.json").exists())

    def test_initial_lag_cannot_be_replaced(self):
        self.cycle()
        enrollment_path = self.root / "enrollment.json"
        initial = enrollment_path.read_bytes()
        req, signal = publication(LAG, self.today, source_digit="3")
        # Retire only a temporary test fixture, simulating a publisher's changed historical content.
        for p in (self.daily / "signal-requests" / LAG).glob("*.json"):
            p.unlink()
        store(self.daily, LAG, signal, req=req, original=True)
        self.add(FIRST, self.today)
        self.position(FIRST, "17:15:00")
        with self.assertRaisesRegex(ValueError, "frozen_previous_head_changed"):
            self.cycle()
        self.assertEqual(initial, enrollment_path.read_bytes())
        self.assertFalse(self.seal(FIRST).exists())

    def test_tamper_and_concurrent_writer_are_rejected(self):
        self.cycle()
        self.add(FIRST, self.today)
        self.position(FIRST, "17:00:00")
        self.cycle()
        record = cap.read(self.seal(FIRST))
        record["kept"] = []
        self.seal(FIRST).write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "record_digest"):
            self.cycle()
        with cap.single_writer(self.root), self.assertRaises(OSError), cap.single_writer(self.root):
            pass

    def test_no_clobber(self):
        path = self.root / "x.json"
        cap.publish(path, {"initial": 1})
        with self.assertRaises(FileExistsError):
            cap.publish(path, {"replacement": 2})
        self.assertEqual(cap.read(path), {"initial": 1})


if __name__ == "__main__":
    unittest.main()
