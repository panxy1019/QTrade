import unittest

import pandas as pd

from prepare_common_h10_ab import fold_coverage, joint_labels


class CommonMaturityTests(unittest.TestCase):
    def setUp(self):
        self.calendar = pd.bdate_range("2025-01-02", periods=15)
        self.index = pd.MultiIndex.from_arrays(
            [self.calendar[[0, 1, 5, 6, 10, 11]], ["SH600000"] * 6], names=["datetime", "instrument"]
        )
        self.h5 = pd.DataFrame(
            {"raw_label": [-0.2, 0.1, 0.15, 0.2, 0.4, 0.3],
             "label_endpoint": self.calendar[[1, 2, 6, 7, 11, 12]]},
            index=self.index,
        )
        self.h10 = pd.DataFrame(
            {"raw_label": [0.0, 0.05, -0.1, None, -0.4, 0.15],
             "label_endpoint": self.calendar[[2, 5, 7, 8, 12, 14]],
             "label_available_at": pd.NaT},
            index=self.index,
        )

    def test_same_scoring_grid_and_joint_later_date(self):
        joint = joint_labels(self.h5, self.h10, self.calendar)
        self.assertTrue(joint.index.equals(self.index))
        self.assertEqual(joint.at[self.index[0], "h10_label"], 0.0)
        self.assertEqual(joint.at[self.index[1], "joint_endpoint"], self.calendar[5])
        self.assertTrue(pd.isna(joint.at[self.index[3], "h5_label"]))
        self.assertTrue(pd.isna(joint.at[self.index[3], "joint_endpoint"]))

    def test_both_arms_purge_at_same_boundary_without_hiding_original_scores(self):
        joint = joint_labels(self.h5, self.h10, self.calendar)
        fold = {
            "id": "fixed",
            "segments": {name: [str(self.calendar[start].date()), str(self.calendar[end].date())]
                         for name, start, end in (("train", 0, 4), ("valid", 5, 9), ("test", 10, 14))},
        }
        states = pd.Series("KNOWN", index=self.index)
        receipt = fold_coverage(joint, states, fold, lambda idx: ",".join(str(x.date()) for x, _ in idx))
        self.assertEqual(receipt["segments"]["train"]["score_rows"], 2)
        self.assertEqual(receipt["segments"]["train"]["h5_mature_rows"], 2)
        self.assertEqual(receipt["segments"]["train"]["common_mature_rows"], 1)
        self.assertEqual(receipt["segments"]["valid"]["common_mature_rows"], 1)
        self.assertEqual(receipt["segments"]["test"]["common_mature_rows"], 2)

    def test_rejects_off_calendar_and_noncausal_maturity(self):
        self.h10.at[self.index[0], "label_endpoint"] = self.calendar[0]
        with self.assertRaisesRegex(ValueError, "invalid value or maturity"):
            joint_labels(self.h5, self.h10, self.calendar)

    def test_late_documented_availability_delays_both_arms(self):
        self.h10["label_available_at"] = pd.Series(pd.NaT, dtype="datetime64[ns, UTC]", index=self.index)
        self.h10.at[self.index[0], "label_available_at"] = self.calendar[5].tz_localize("UTC")
        joint = joint_labels(self.h5, self.h10, self.calendar)
        self.assertEqual(joint.at[self.index[0], "h10_endpoint"], self.calendar[2])
        self.assertEqual(joint.at[self.index[0], "joint_endpoint"], self.calendar[5])
