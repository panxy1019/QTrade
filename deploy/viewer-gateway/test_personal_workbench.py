"""Cover the sealed byte binding and the restored FIFO view."""

import hashlib
import unittest
from unittest.mock import patch

from personal_research_snapshot import holdings_by_session
from personal_workbench import PersonalWorkbench


class PersonalWorkbenchTests(unittest.TestCase):
    def test_sealed_export_must_match_original_name_size_and_hash(self):
        filename = "p1-daily-comparison.csv"
        raw = b"session,nav_cny\n2025-01-02,30000\n"
        pin = {"path": filename, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        workbench = PersonalWorkbench(None, 8134)
        manifest = {"downloads": {"p1_daily_comparison": pin}}
        with patch.object(workbench, "_manifest", return_value=manifest), patch(
            "personal_workbench.read_attachment", return_value=(200, raw, "text/csv", None)
        ) as source:
            self.assertEqual(workbench.sealed_download("p1_daily_comparison"), (filename, raw, pin["sha256"]))
            source.assert_called_once_with(8134, "/research-evidence/" + filename, len(raw))
            source.return_value = (200, raw.replace(b"30000", b"31000"), "text/csv", None)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                workbench.sealed_download("p1_daily_comparison")
            pin["path"] = "../other.csv"
            source.reset_mock()
            with self.assertRaisesRegex(ValueError, "Unexpected sealed attachment"):
                workbench.sealed_download("p1_daily_comparison")
            source.assert_not_called()

    def test_fifo_age_uses_session_index_and_requires_share_match(self):
        sessions = ["2025-01-02", "2025-01-03", "2025-01-06"]
        code = "SH600000"
        audit = {
            "closed": [{
                "instrument": code, "entry_session": sessions[0], "exit_session": sessions[2],
                "raw_shares": 100,
            }],
            "right_censored": [{"instrument": code, "entry_session": sessions[1], "raw_shares": 100}],
        }
        points = [{"holdings": {code: qty}, "close_prices": {code: "10.3"}} for qty in (100, 200, 200)]
        history = holdings_by_session({"holding_audit": audit, "points": points}, sessions)
        self.assertEqual(history[sessions[0]], [[code, 100, "10.3", [0, 0]]])
        self.assertEqual(history[sessions[1]], [[code, 200, "10.3", [0, 1]]])
        self.assertEqual(history[sessions[2]], [[code, 200, "10.3", None]])


if __name__ == "__main__":
    unittest.main()
