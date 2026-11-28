from decimal import Decimal
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from audit_economic_h10_rows import cash_entitlements
from audit_h10_reference_economics import OBSERVED, affordable, evaluate

from qtrade.research.personal.fees import FeeBand, FeeSchedule


def dividend(**fields):
    return SimpleNamespace(**{
        "event_id": "cash",
        "action_type": "CASH_DIVIDEND",
        "gross_cash_per_raw_share": "0.00495",
        "tax_per_raw_share_scenario": "0.00099",
        "record_session": "2025-05-27",
        "ex_session": "2025-05-28",
        "credit_session": "2025-05-28",
        **fields,
    })


class CashEntitlementTests(unittest.TestCase):
    def test_entry_record_and_exit_credit_include_separate_half_up_cash_and_tax(self):
        result = cash_entitlements([dividend()], ["2025-05-28"], "2025-05-27", "2025-05-28", 100)
        line, = result["cash_entitlements"]
        self.assertEqual((line["gross_cny"], line["tax_scenario_cny"], line["cash_net_cny"]),
                         ("0.50", "0.10", "0.40"))

    def test_entry_after_record_receives_nothing(self):
        result = cash_entitlements([dividend()], ["2025-05-28"], "2025-05-28", "2025-06-11", 100)
        self.assertEqual(result, {"cash_entitlements": []})

    def test_exit_at_record_open_receives_nothing(self):
        result = cash_entitlements([dividend()], [], "2025-05-15", "2025-05-27", 100)
        self.assertEqual(result, {"cash_entitlements": []})

    def test_missing_action_and_late_cash_are_not_mature_labels(self):
        unconfirmed = cash_entitlements([], ["2025-05-28"], "2025-05-15", "2025-05-28", 100)
        self.assertEqual(unconfirmed["state"], "ACTION_EVIDENCE_REQUIRED")
        uncredited = cash_entitlements([dividend(credit_session="2025-06-03")], ["2025-05-28"],
                                       "2025-05-15", "2025-05-28", 100)
        self.assertEqual(uncredited, {"state": "DIVIDEND_CREDIT_REQUIRES_LATER_ENDPOINT", "endpoint": "2025-06-03"})

    def test_share_credit_requires_real_raw_share_replay(self):
        event = dividend(action_type="BONUS_SHARES")
        result = cash_entitlements([event], ["2025-05-28"], "2025-05-15", "2025-05-28", 100)
        self.assertEqual(result["state"], "SHARE_ENTITLEMENT_REQUIRES_NATIVE_REPLAY")


class ReferenceEconomicsTests(unittest.TestCase):
    entry = "2025-05-27"
    exit = "2025-06-11"
    fees = FeeSchedule("RESEARCH_SCENARIO", "PER_EXECUTION_FILL", "EACH_COMPONENT_HALF_UP_FEN",
                       "CURRENT_SCENARIO_REPLAY", (FeeBand(entry, exit, ".0005", "5", True, "0", "0", ".0005"),))

    def test_one_lot_ceiling_includes_the_original_minimum_fee(self):
        mark = Decimal("24.95")
        self.assertEqual(affordable(mark, self.fees, self.entry), 0)
        self.assertEqual(affordable(mark, self.fees, self.entry, budget=Decimal("2510")), 100)
        self.assertEqual(affordable(mark, self.fees, self.entry, budget=Decimal("5005")), 200)

    def test_cash_eligibility_keeps_unavailable_economics_null(self):
        base = {"entry_session": self.entry, "frozen_rank": 1}
        review = {"prior_raw_close_cny": "25.00", "entry_raw_open_cny": "20.00"}
        zero = evaluate({**base, "state": "KNOWN_UNAFFORDABLE", "label": "0", "endpoint": self.entry},
                        review, self.fees, {}, self.exit)
        pending = evaluate({**base, "state": "ACTION_EVIDENCE_REQUIRED"}, review, self.fees, {}, self.exit)
        self.assertEqual(zero["native_slot_net_cny"], 0)
        self.assertTrue(zero["prior_close_unaffordable"])
        self.assertIsNone(pending["native_slot_net_cny"])

    def test_observed_price_gain_is_consumed_by_friction(self):
        row = {"entry_session": self.entry, "frozen_rank": 1, "state": OBSERVED, "endpoint": self.exit, "shares": 100,
               "raw_buy_cny": "10.00", "raw_sell_cny": "10.04", "cash_entitlements": [],
               "buy_fee_cny": "5.00", "sell_fee_cny": "5.50", "net_cny": "-7.502", "label": "-0.0030008"}
        review = {"prior_raw_close_cny": "10.00", "entry_raw_open_cny": "10.00"}
        value = evaluate(row, review, self.fees, {self.entry: "4.00", self.exit: "4.04"}, self.exit)
        self.assertEqual(value["category"], "GROSS_GAIN_CONSUMED_BY_FRICTION")
        self.assertEqual(value["incremental_fixed_share_cost_cny"], Decimal("1.002"))
        self.assertEqual(value["before_friction_less_raw_principal_etf_cny"], -6)
