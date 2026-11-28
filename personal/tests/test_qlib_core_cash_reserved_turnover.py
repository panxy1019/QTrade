"""Component constraints only; no Qlib/model/actual portfolio acceptance claim."""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import IntEnum
from types import SimpleNamespace
from unittest.mock import patch

from qtrade.research.qlib_core import cash_reserved_turnover as policy


class Direction(IntEnum):
    SELL = 0
    BUY = 1


@dataclass(frozen=True)
class Session:
    value: str

    def normalize(self):
        return self

    def date(self):
        return date.fromisoformat(self.value)


SIGNAL = Session("2026-04-15")


class ForbiddenExecutionTime:
    def __getattr__(self, name):
        raise AssertionError("execution-day time was queried: " + name)


class QuoteIndex:
    names = ["instrument", "datetime"]
    has_duplicates = False

    def __init__(self, quotes):
        self.quotes = quotes

    def __contains__(self, key):
        if key[1] != SIGNAL:
            raise AssertionError("quote lookup beyond signal session")
        return key[0] in self.quotes.values


class QuoteLoc:
    def __init__(self, quotes):
        self.quotes = quotes

    def __getitem__(self, item):
        (instrument, session), field = item
        if session != SIGNAL:
            raise AssertionError("execution-day quote used")
        self.quotes.reads.append((instrument, session.value, field))
        return self.quotes.values[instrument][field]


class Quotes:
    def __init__(self, values):
        self.values = values
        self.reads = []
        self.index = QuoteIndex(self)
        self.loc = QuoteLoc(self)


class NoExchange:
    def __getattr__(self, name):
        raise AssertionError("exchange API was called: " + name)


class Position:
    def __init__(self, cash):
        self.cash = cash
        self.reads = 0

    def get_cash(self):
        self.reads += 1
        return self.cash


class Delegate:
    def __init__(self, orders, audit, update=None):
        self.orders = orders
        self.audit = audit
        self.update = update or {}
        self.calls = []

    def generate_order_list_from_target_weight_position(self, *args):
        self.calls.append(args)
        self.audit[-1].update(self.update)
        return self.orders


def order(name, direction, amount):
    return SimpleNamespace(stock_id=name, direction=direction, amount=amount, marker=object())


class CashReservePolicyTests(unittest.TestCase):
    def run_wrapper(self, orders, cash, values, delegate_update=None, costs=None):
        audit = [
            {
                "session": "2026-04-16",
                "signal_session": SIGNAL.value,
                "parameters": {"id": policy.BASE_POLICY, "prior_close_l1_nav_target_budget": 0.1},
            }
        ]
        delegate = Delegate(orders, audit, delegate_update)
        quotes = Quotes(values)
        current = Position(cash)
        exchange = NoExchange()
        targets = {"base_target": 1.0}
        execution_time = ForbiddenExecutionTime()
        generator = policy.wrap_order_generator(
            delegate,
            quotes,
            costs or {"buy_cost_bps": 8, "sell_cost_bps": 13, "min_cost": 5},
            audit,
        )
        result = generator.generate_order_list_from_target_weight_position(
            current, exchange, targets, 0.8, SIGNAL, SIGNAL, execution_time, execution_time
        )
        self.assertEqual(
            delegate.calls,
            [(current, exchange, targets, 0.8, SIGNAL, SIGNAL, execution_time, execution_time)],
        )
        self.assertEqual(current.cash, cash)
        self.assertEqual(current.reads, 1)
        return result, audit[-1], quotes

    def test_new_identity_retains_exact_base_factory_and_separate_descriptor(self):
        args = (object(), object(), object(), [])
        sentinel = object()
        with patch.object(
            policy.adaptive_policies, "build_strategy", return_value=sentinel
        ) as build:
            self.assertIs(policy.build_strategy(policy.ID, *args), sentinel)
        build.assert_called_once_with(policy.BASE_POLICY, *args)
        descriptor = policy.specification()
        self.assertEqual(descriptor["id"], policy.ID)
        self.assertEqual(descriptor["base_policy_id"], policy.BASE_POLICY)
        self.assertEqual(descriptor["prior_close_l1_nav_target_budget"], 0.1)
        self.assertFalse(descriptor["unknown_next_open_affordability_guaranteed"])
        with self.assertRaisesRegex(ValueError, "POLICY_ID"):
            policy.specification(policy.BASE_POLICY)

    def test_post_delegate_cash_cap_preserves_sell_identity_order_and_original_buys(self):
        sell_a, sell_b = order("SELL_A", Direction.SELL, 1), order("SELL_B", Direction.SELL, 10)
        buy_a, buy_b = order("A", Direction.BUY, 100), order("B", Direction.BUY, 200)
        rows = [sell_a, buy_a, sell_b, buy_b]
        result, audit, quotes = self.run_wrapper(
            rows, 1000, {"A": {"$close": 10, "$factor": 1}, "B": {"$close": 10, "$factor": 1}}
        )
        self.assertIs(result[0], sell_a)
        self.assertIs(result[2], sell_b)
        self.assertIsNot(result[1], buy_a)
        self.assertIsNot(result[3], buy_b)
        self.assertIs(result[1].marker, buy_a.marker)
        self.assertEqual((buy_a.amount, buy_b.amount), (100, 200))
        outer = audit["cash_reserve_policy"]
        self.assertEqual(outer["opening_cash_cny"], 1000)
        self.assertEqual(outer["reserved_sell_partial_fill_fee_deficit_cny"], 10)
        self.assertEqual(outer["derived_buy_cash_budget_cny"], 990)
        self.assertEqual(outer["buy_reserve"]["prior_cash_cny"], 990)
        self.assertEqual(outer["buy_reserve"]["buy_notional_budget_cny"], 978)
        self.assertLessEqual(sum(Decimal(str(x.amount)) * 10 for x in [result[1], result[3]]), 978)
        self.assertAlmostEqual(result[3].amount / result[1].amount, 2)
        self.assertEqual(
            quotes.reads,
            [
                ("A", SIGNAL.value, "$close"),
                ("A", SIGNAL.value, "$factor"),
                ("B", SIGNAL.value, "$close"),
                ("B", SIGNAL.value, "$factor"),
            ],
        )

    def test_zeroed_buys_are_planned_suppression_and_sells_have_no_quote_requirement(self):
        sell = order("SELL_NO_SIGNAL_QUOTE", Direction.SELL, 100000)
        buy = order("BUY", Direction.BUY, 100)
        result, audit, _ = self.run_wrapper(
            [sell, buy], 5.01, {"BUY": {"$close": 10, "$factor": 1}}
        )
        self.assertEqual(result, [sell])
        outer = audit["cash_reserve_policy"]
        self.assertEqual(outer["planned_cash_suppression_count"], 1)
        self.assertEqual(outer["suppressed_buy_intents"][0]["instrument"], "BUY")
        self.assertFalse(outer["suppression_is_native_rejection"])
        self.assertFalse(outer["actual_native_fees_changed"])
        self.assertFalse(outer["native_exchange_changed"])

    def test_missing_bad_signal_factors_and_prices_fail_even_with_zero_buy_budget(self):
        for field in ("$close", "$factor"):
            for invalid in (None, 0, -1, math.nan, math.inf):
                values = {"A": {"$close": 10, "$factor": 1}}
                if invalid is None:
                    del values["A"][field]
                else:
                    values["A"][field] = invalid
                with (
                    self.subTest(field=field, invalid=invalid),
                    self.assertRaises((ValueError, KeyError)),
                ):
                    self.run_wrapper([order("A", Direction.BUY, 100)], 0, values)
        with self.assertRaisesRegex(ValueError, "SIGNAL_QUOTE_REQUIRED"):
            self.run_wrapper([order("A", Direction.BUY, 100)], 0, {})

    def test_delegate_age_halt_suppression_and_audit_survive_without_new_orders(self):
        result, audit, quotes = self.run_wrapper(
            [],
            1000,
            {},
            delegate_update={
                "halt_locked": ["HALT"],
                "underage_locked": ["YOUNG"],
                "targets": {"HALT": 123, "YOUNG": 456},
            },
        )
        self.assertEqual(result, [])
        self.assertEqual(audit["halt_locked"], ["HALT"])
        self.assertEqual(audit["underage_locked"], ["YOUNG"])
        self.assertEqual(audit["targets"], {"HALT": 123, "YOUNG": 456})
        self.assertEqual(quotes.reads, [])
        self.assertEqual(audit["parameters"]["id"], policy.BASE_POLICY)
        self.assertEqual(audit["cash_reserve_policy"]["parameters"]["id"], policy.ID)

    def test_sufficient_cash_reuses_unchanged_buy_and_zero_sell_is_not_reserved(self):
        buy, sell = order("A", Direction.BUY, 100), order("S", Direction.SELL, 0)
        result, audit, _ = self.run_wrapper(
            [sell, buy], 1000000, {"A": {"$close": 10, "$factor": 1}}
        )
        self.assertIs(result[0], sell)
        self.assertIs(result[1], buy)
        self.assertEqual(
            audit["cash_reserve_policy"]["reserved_sell_partial_fill_fee_deficit_cny"], 0
        )

    def test_exact_failure_arithmetic_and_disclosed_unchanged_price_precision_reserve(self):
        cash_after = -0.0007555669531029707
        cash_before = cash_after + 2218.0001172669718 + 5
        price, factor = 0.7285619974136353, 0.0656953975558281
        affordable = (cash_before - 5) / price
        rounded = (affordable * factor + 0.1) // 100 * 100 / factor
        self.assertEqual(cash_before - rounded * price - 5, cash_after)
        result, audit, _ = self.run_wrapper(
            [order("ARITHMETIC_ONLY", Direction.BUY, 3126.415217648146)],
            cash_before,
            {"ARITHMETIC_ONLY": {"$close": price, "$factor": factor}},
        )
        # These are controlled unchanged marks, not authenticated prior-day marks.
        amount = result[0].amount
        candidate_lot = (amount * factor + 0.1) // 100 * 100 / factor
        self.assertGreaterEqual(cash_before - candidate_lot * price - 5, 0)
        self.assertEqual(
            audit["cash_reserve_policy"]["buy_reserve"]["reserved_lot_precision_cny"], 1.11
        )

    def test_sell_partial_fill_deficit_bound_and_native_rejection_remain_separate(self):
        # Mathematical cases include almost-zero partial fills and the rate branch.
        for bps in (0, 13, 10000):
            for value in (0, 0.000011, 0.1, 4.99, 5, 100, 1000000):
                fee = max(value * bps / 10000, 5) if value > 1e-5 else 0
                self.assertLessEqual(fee - value, 5)
        # Native SELL guard source checks cash+value >=fee; too little cash clips.
        for cash, value, accepted in ((0, 0.1, False), (4.9, 0.1, True), (0, 5, True)):
            fee = max(value * 0.0013, 5)
            self.assertEqual(cash + value >= fee, accepted)
        sell, buy = order("S", Direction.SELL, 1000), order("A", Direction.BUY, 100)
        result, audit, _ = self.run_wrapper([sell, buy], 1000, {"A": {"$close": 10, "$factor": 1}})
        self.assertIs(result[0], sell)
        self.assertEqual(
            audit["cash_reserve_policy"]["reserved_sell_partial_fill_fee_deficit_cny"], 5
        )
        # Even complete disappearance of SELL proceeds cannot be borrowed here.
        self.assertEqual(audit["cash_reserve_policy"]["sell_proceeds_credited_cny"], 0)

    def test_next_open_gap_and_native_cash_clip_can_still_expose_the_rounding_boundary(self):
        result, audit, _ = self.run_wrapper(
            [order("A", Direction.BUY, 1000)], 1000, {"A": {"$close": 9, "$factor": 1}}
        )
        self.assertLessEqual(result[0].amount * 9 + 5, 1000)
        # Choose an unknown opening price just above the 100-share affordability
        # boundary: native cash clipping has 99.99raw, then +0.1 rounds back100.
        next_open = 995 / 99.99
        clipped = (1000 - 5) / next_open
        self.assertGreater(result[0].amount, clipped)
        self.assertLess(clipped, 100)
        rounded = (clipped + 0.1) // 100 * 100
        self.assertLess(1000 - rounded * next_open - 5, 0)
        self.assertFalse(audit["cash_reserve_policy"]["unknown_next_open_affordability_guaranteed"])
        self.assertTrue(
            audit["cash_reserve_policy"]["native_cash_and_accounting_acceptance_still_required"]
        )

    def test_unbounded_sell_rates_ambiguous_order_directions_and_bad_cash_fail_closed(self):
        for rate in (-1, 10001, math.nan, math.inf, True):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                self.run_wrapper(
                    [], 1000, {}, costs={"buy_cost_bps": 8, "sell_cost_bps": rate, "min_cost": 5}
                )
        for direction in (True, 1.0, "1", 2):
            with self.subTest(direction=direction), self.assertRaises(ValueError):
                self.run_wrapper([order("A", direction, 100)], 1000, {})
        for cash in (-1, math.nan, math.inf, True):
            with self.subTest(cash=cash), self.assertRaises(ValueError):
                self.run_wrapper([], cash, {})


if __name__ == "__main__":
    unittest.main()
