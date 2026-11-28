from decimal import Decimal
import unittest

from audit_h10_native_pair import attribution_difference, comparison, historical_gate
from pressure_repricing import reprice_pressure
from test_attribute_native_s1 import CODE, DAYS, order


def economics(net, drawdown="0.08"):
    return {"net_profit_cny": net, "maximum_drawdown": drawdown}


class HistoricalEconomicsTests(unittest.TestCase):
    def test_same_source_m4_is_a_required_reference(self):
        references = {"h5": economics("200"), "archived_m4": economics("300"), "matched_m4": economics("601")}
        self.assertEqual(historical_gate(economics("600"), references), ["CANDIDATE_NET_NOT_ABOVE_MATCHED_M4"])

    def test_exact_drawdown_budget_is_allowed_and_tied_profit_is_rejected(self):
        references = {"h5": economics("499")}
        self.assertEqual(historical_gate(economics("500", "0.10"), references), [])
        self.assertEqual(historical_gate(economics("500", "0.1000001"), references),
                         ["CANDIDATE_DRAWDOWN_ABOVE_10_PERCENT"])
        self.assertEqual(historical_gate(economics("499"), references), ["CANDIDATE_NET_NOT_ABOVE_H5"])

    def test_candidate_must_itself_beat_cash(self):
        self.assertEqual(historical_gate(economics("0"), {"h5": economics("-9")}),
                         ["CANDIDATE_NET_NOT_ABOVE_CASH"])

    def test_relative_changes_reconcile_across_year_boundary(self):
        days = ("2025-12-30", "2025-12-31", "2026-01-05")

        def path(values):
            return {"rows": [{"session": day, "nav_cny": nav} for day, nav in zip(days, values, strict=True)]}

        b = path(("30011", "30112", "30095"))
        a = path(("30001", "30002", "30005"))
        actual = comparison(b, a)
        self.assertEqual(actual["calendar_year_relative_pnl_cny"], {"2025": "110", "2026": "-20"})
        self.assertEqual(actual["terminal_nav_difference_cny"], "90")
        self.assertEqual(actual["largest_relative_nav_change"], {"session": days[1], "cny": "100"})
        self.assertEqual(actual["relative_pnl_without_largest_change_cny"], "-10")

    def test_relative_etf_attribution_requires_two_complete_accounts(self):
        def attributed(net, active):
            return {"whole_account": {
                "native_net_cny": Decimal(net), "native_net_less_closed_etf_cny": active,
                "native_paid_dividend_cny": Decimal("12"), "native_brokerage_fee_cny": Decimal("7"),
                "native_slippage_as_recorded_cny": Decimal("3"),
            }}

        reference = attributed("35", Decimal("10"))
        matched = attribution_difference(attributed("57", Decimal("13")), reference)
        self.assertEqual(matched["native_net_difference_cny"], 22)
        self.assertEqual(matched["matched_etf_gross_difference_cny"], 19)
        self.assertEqual(matched["native_net_less_matched_etf_difference_cny"], 3)

        incomplete = attribution_difference(attributed("57", None), reference)
        self.assertEqual(incomplete["native_net_difference_cny"], 22)
        self.assertIsNone(incomplete["matched_etf_gross_difference_cny"])
        self.assertIsNone(incomplete["native_net_less_matched_etf_difference_cny"])

    def test_fixed_fill_repricing_and_replay_change_reconcile(self):
        terms = {"status": "RESEARCH_SCENARIO", "aggregation": "PER_EXECUTION_FILL",
                 "rounding": "EACH_COMPONENT_HALF_UP_FEN", "historical_basis": "CURRENT_SCENARIO_REPLAY",
                 "bands": [{"effective_from": DAYS[0], "effective_until": DAYS[-1], "commission_rate": "0.0005",
                            "minimum_commission_cny": "5", "commission_includes_regulatory_fees": True,
                            "additional_regulatory_rate": "0", "transfer_rate": "0", "sell_stamp_rate": "0.0005"}]}
        buy = {**order(DAYS[0], 1, 200, "10", "buy"), "slippage_bps_per_side": 5}
        sell = {**order(DAYS[1], 0, 200, "12", "sell"), "slippage_bps_per_side": 5, "fee": "6.20"}
        base = [buy, sell]
        pure_cost = reprice_pressure(base, base, terms, 5, 10, Decimal("-2.20"))
        self.assertEqual(pure_cost["fixed_fills"]["cash_effect_cny"], Decimal("-2.20"))
        self.assertEqual(pure_cost["fixed_fills"]["execution_path_and_interaction_cny"], 0)
        self.assertIsNone(pure_cost["first_fill_quantity_change_session"])
        changed = reprice_pressure(base, [{**buy, "raw_shares": 100}, sell], terms, 5, 10, Decimal("-5.20"))
        self.assertEqual(changed["first_session_changed_fills"], [
            {"instrument": CODE, "direction": 1, "base_raw_shares": 200, "pressure_raw_shares": 100}])
        self.assertEqual(changed["fixed_fills"]["execution_path_and_interaction_cny"], -3)

    def test_fixed_fill_open_gap_does_not_invent_a_residual(self):
        trade = {**order(DAYS[0], 1, 200, "10", "buy"), "raw_reference_open": None}
        pressure = reprice_pressure([trade], [], {}, 5, 10, "3.00")
        self.assertEqual(pressure["observed_native_net_change_cny"], 3)
        self.assertEqual(pressure["changed_fill_groups"], 1)
        self.assertEqual(pressure["fixed_fills"]["state"], "UNVERIFIED_RAW_OPEN")
        self.assertIsNone(pressure["fixed_fills"]["execution_path_and_interaction_cny"])
