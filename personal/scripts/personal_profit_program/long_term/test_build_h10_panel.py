"""Targeted no-account checks for the H10 panel generator."""

from decimal import Decimal
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from build_h10_panel import (NAT, STATES, Fees, calendar_positions, evaluate_code,
                             load_cash_operator, new_buffers, prepare_events, projection)


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from qtrade.research.personal import fees as native_fees

CASH_SOURCE = HERE / "audit_economic_h10_rows.py"
FEE_SCENARIO = {
    "aggregation": "PER_EXECUTION_FILL",
    "rounding": "EACH_COMPONENT_HALF_UP_FEN",
    "historical_basis": "CURRENT_SCENARIO_REPLAY",
    "status": "RESEARCH_SCENARIO",
    "bands": [{
        "effective_from": "2024-01-01", "effective_until": "2026-11-02",
        "commission_includes_regulatory_fees": True,
        "commission_rate": "0.0005", "minimum_commission_cny": "5.00",
        "sell_stamp_rate": "0.0005", "transfer_rate": "0.00001",
        "additional_regulatory_rate": "0",
    }],
}


class H10PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.days = pd.bdate_range("2025-01-02", periods=14).strftime("%Y-%m-%d").tolist()
        cls.fees = Fees(FEE_SCENARIO, cls.days, native_fees)
        cls.cash = staticmethod(load_cash_operator(CASH_SOURCE))

    def source(self):
        n = len(self.days)
        result = {name: [8.0] * n for name in ("open", "high", "low", "close", "preclose",
                                                "hfq_open", "hfq_high", "hfq_low", "hfq_close")}
        result.update({name: [True] * n for name in ("raw_valid", "candidate", "score_eligible",
                                                   "adjustment_valid", "buy_eligible", "sell_eligible")})
        result.update(date=self.days, instrument=["sh.600000"] * n, list_state=["LISTED"] * n,
                      tradestatus=["1"] * n, is_st=["0"] * n, limit_up=[8.80] * n, limit_down=[7.20] * n,
                      volume=[100000.0] * n, amount=[800000.0] * n, factor=[1.0] * n,
                      historical_available_at=[None] * n, source_observed_at=["2026-11-03T00:00:00+00:00"] * n)
        return result

    def price(self, table, pos, p):
        for key in ("open", "high", "low", "close"):
            table[key][pos] = p
            table["hfq_" + key][pos] = p * table["factor"][pos]

    def change_factor(self, table, pos):
        for day in range(pos, len(self.days)):
            table["factor"][day] = 1.1
            self.price(table, day, table["open"][day])

    def calculate(self, source, events=(), refs=None, day=0):
        data = projection(source)
        mapped = prepare_events(events, refs or {}, self.days, {d: i for i, d in enumerate(self.days)}, source, data)
        buffer = new_buffers(1)
        evaluate_code([0], [day], self.days, data, self.fees, Decimal("0.10"), mapped, self.cash, buffer)
        result = {k: v[0] for k, v in buffer.items()}
        result["state"] = STATES[result["state"]]
        return result

    def check(self, source, state, **kwargs):
        actual = self.calculate(source, **kwargs)
        self.assertEqual(actual["state"], state)
        return actual

    def cash_event(self, source, pos, credit, action="CASH_DIVIDEND"):
        self.change_factor(source, pos)
        source["preclose"][pos] = source["close"][pos - 1] - 0.2
        event = SimpleNamespace(event_id="known-event", action_type=action,
                                record_session=self.days[pos - 1], ex_session=self.days[pos],
                                credit_session=self.days[credit], system_observed_at="2026-11-20T00:00:00Z",
                                gross_cash_per_raw_share="0.20", tax_per_raw_share_scenario="0.04")
        refs = {frozenset([event.event_id]): {"cash_per_total_issued_share": "0.20", "share_multiplier": "1"}}
        return [event], refs

    def test_clean_leg_and_index_roundtrip(self):
        answer = self.check(self.source(), "RAW_PRICE_AND_FEES_OBSERVED")
        self.assertEqual((answer["entry"], answer["exit"], answer["endpoint"]), (1, 11, 11))
        self.assertEqual(answer["entered_shares"], 300)
        self.assertEqual(answer["known_at"], NAT)
        self.assertEqual(pd.Timestamp(answer["observed_at"], tz="UTC"), pd.Timestamp("2026-11-03T00:00:00Z"))
        self.assertLess(answer["label"], 0)
        grid = pd.MultiIndex.from_arrays([pd.to_datetime(self.days[:1]), ["SH600000"]], names=["datetime", "instrument"])
        output = pd.DataFrame({"raw_label": [answer["label"]],
                               "label_endpoint": calendar_positions(np.array([answer["endpoint"]]),
                                                                    pd.to_datetime(self.days).to_numpy(dtype="datetime64[ns]")),
                               "state": pd.Categorical([answer["state"]], STATES)}, index=grid)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.parquet"
            output.to_parquet(path, compression="zstd")
            self.assertTrue(pd.read_parquet(path).equals(output))

    def test_known_prior_no_buy_and_end_boundary(self):
        source = self.source()
        self.price(source, 0, 30.0)
        source["raw_valid"][1] = False
        known = self.check(source, "KNOWN_UNAFFORDABLE_PREOPEN")
        self.assertEqual((known["label"], known["endpoint"], known["exit"]), (0.0, 11, -1))
        late = self.check(source, "OUTSIDE_OBSERVED_H10", day=3)
        self.assertTrue(np.isnan(late["label"]))

    def test_limit_confirmed_and_unknown(self):
        source = self.source()
        source["buy_eligible"][1] = False
        self.price(source, 1, 8.8)
        self.assertEqual(self.check(source, "KNOWN_ENTRY_BUY_LIMIT")["label"], 0)
        self.price(source, 1, 8.0)
        self.assertTrue(np.isnan(self.check(source, "ENTRY_SOURCE_OR_LIMIT_UNKNOWN")["label"]))

    def test_entry_capacity_and_exit_block(self):
        source = self.source()
        source["volume"][0] = 9900.0
        self.assertEqual(self.check(source, "KNOWN_ENTRY_CAPACITY_OR_CASH")["label"], 0)
        source["volume"][0] = 100000.0
        source["sell_eligible"][11] = False
        self.assertTrue(np.isnan(self.check(source, "KNOWN_H10_EXIT_CONSTRAINED")["label"]))

    def test_cash_record_rounding_and_paid_credit(self):
        source = self.source()
        events, refs = self.cash_event(source, 6, 6)
        with_cash = self.check(source, "RAW_PRICE_FEES_AND_CASH_OBSERVED", events=events, refs=refs)
        baseline = self.calculate(self.source())
        self.assertEqual((with_cash["endpoint"], with_cash["cash_entitlement"]), (11, 48.0))
        self.assertAlmostEqual(with_cash["label"] - baseline["label"], 48 / 2500)
        self.assertEqual(pd.Timestamp(with_cash["observed_at"], tz="UTC"), pd.Timestamp("2026-11-20T00:00:00Z"))

    def test_entry_ex_date_keeps_zero_entitlement(self):
        source = self.source()
        events, refs = self.cash_event(source, 1, 1)
        self.assertEqual(self.check(source, "RAW_PRICE_AND_FEES_OBSERVED", events=events, refs=refs)["cash_entitlement"], 0)

    def test_unpaid_dividend_retains_its_latest_date(self):
        source = self.source()
        events, refs = self.cash_event(source, 6, 12)
        answer = self.check(source, "DIVIDEND_CREDIT_REQUIRES_LATER_ENDPOINT", events=events, refs=refs)
        self.assertTrue(np.isnan(answer["label"]))
        self.assertEqual((answer["endpoint"], answer["exit"]), (12, 11))

    def test_missing_or_conflicting_references_and_bonus(self):
        source = self.source()
        events, refs = self.cash_event(source, 6, 6)
        self.check(source, "ACTION_EVIDENCE_REQUIRED")
        source["preclose"][6] = 7.79
        self.check(source, "ACTION_REFERENCE_CONFLICT", events=events, refs=refs)
        events[0].action_type = "BONUS_SHARES"
        self.check(source, "SHARE_ENTITLEMENT_REQUIRES_NATIVE_REPLAY", events=events, refs=refs)


if __name__ == "__main__":
    unittest.main()
