"""Budget counterexamples; these do not certify a new real portfolio result."""

from __future__ import annotations

import math
from copy import deepcopy

import pytest

from qtrade.research.qlib_core.prior_close_cash_reserve import BUY, SELL, scale_buy_intents


def reserve(rows, cash, prices, factors=None, **kwargs):
    return scale_buy_intents(
        rows,
        cash=cash,
        prior_closes=prices,
        prior_factors=factors if factors is not None else {name: 1.0 for name in prices},
        buy_cost_bps=8,
        min_cost=5,
        signal_session="2026-04-15",
        **kwargs,
    )


def test_minimum_fees_are_reserved_before_cash_is_distributed_proportionally():
    rows = [
        {"instrument": "A", "direction": BUY, "amount": 100.0},
        {"instrument": "B", "direction": BUY, "amount": 200.0},
    ]
    before = deepcopy(rows)
    result = reserve(rows, 1000.0, {"A": 10.0, "B": 10.0})
    assert rows == before
    assert result["audit"]["reserved_buy_fees_cny"] == 10.0
    assert result["audit"]["reserved_lot_precision_cny"] == 2.0
    assert result["audit"]["buy_notional_budget_cny"] == 988.0
    assert result["audit"]["proportional_buy_scale"] == pytest.approx(988 / 3000)
    assert result["intents"][1]["amount"] / result["intents"][0]["amount"] == pytest.approx(2)
    assert result["audit"]["adjusted_prior_close_buy_notional_cny"] <= 988.0


def test_sell_income_is_never_advanced_and_existing_sell_age_halt_quantities_are_unchanged():
    # The upstream generator has already emitted these legal age/halt-constrained
    # intents. A large SELL cannot finance the proposed BUY in this helper.
    rows = [
        {"instrument": "SELL_ALLOWED", "direction": SELL, "amount": 100000.0},
        {"instrument": "BUY_ALLOWED", "direction": BUY, "amount": 1000.0},
    ]
    result = reserve(rows, 4.99, {"BUY_ALLOWED": 10.0})
    assert result["intents"][0] == rows[0]
    assert result["intents"][1]["amount"] == 0.0
    assert result["audit"]["sell_proceeds_credited_cny"] == 0
    assert result["audit"]["sell_intents_changed"] is False
    assert result["audit"]["planned_age_or_halt_constraints_relaxed"] is False
    assert result["audit"]["sell_costs_reserved_or_cash_effect_certified"] is False


def test_cash_below_combined_buy_floors_zeros_buys_without_free_fee_assumption():
    rows = [{"instrument": f"S{i}", "direction": BUY, "amount": 100.0} for i in range(20)]
    result = reserve(rows, 99.99, {row["instrument"]: 1.0 for row in rows})
    assert all(row["amount"] == 0 for row in result["intents"])
    assert result["audit"]["reserved_buy_fees_cny"] == 100
    assert result["audit"]["zeroed_buy_intent_count"] == 20


def test_sufficient_cash_does_not_churn_unchanged_original_quantities():
    rows = [{"instrument": "A", "direction": BUY, "amount": 200.0}]
    assert reserve(rows, 1_000_000.0, {"A": 10.0})["intents"] == rows
    only_sell = [{"instrument": "HOLD", "direction": SELL, "amount": 91.0}]
    result = reserve(only_sell, 0.0, {})
    assert result["intents"] == only_sell
    assert result["audit"]["proportional_buy_scale"] == 1


def test_rate_fee_branch_and_upward_cents_reserve_are_planning_only():
    result = reserve(
        [{"instrument": "A", "direction": BUY, "amount": 1000.0}], 50_000.0, {"A": 10.012}
    )
    assert result["audit"]["original_estimated_buy_fees_cny"] == pytest.approx(8.0096)
    assert result["audit"]["reserved_buy_fees_cny"] == 8.01
    assert result["audit"]["actual_account_balance_modified"] is False


@pytest.mark.parametrize("price", [None, math.nan, math.inf, -1, 0])
def test_zero_cash_cannot_mask_an_unknown_or_invalid_source_price(price):
    values = {} if price is None else {"A": price}
    with pytest.raises(ValueError, match="SIGNAL_CLOSE_REQUIRED"):
        reserve([{"instrument": "A", "direction": BUY, "amount": 1.0}], 0.0, values)


@pytest.mark.parametrize("factor", [None, math.nan, math.inf, -1, 0])
def test_zero_budget_cannot_mask_an_unknown_or_invalid_signal_factor(factor):
    values = {} if factor is None else {"A": factor}
    with pytest.raises(ValueError, match="SIGNAL_FACTOR_REQUIRED"):
        reserve(
            [{"instrument": "A", "direction": BUY, "amount": 1.0}], 0.0, {"A": 1.0}, factors=values
        )


@pytest.mark.parametrize(
    "row",
    [
        {"instrument": "A", "direction": True, "amount": 1.0},
        {"instrument": "A", "direction": BUY, "amount": -1.0},
        {"instrument": "A", "direction": BUY, "amount": math.nan},
    ],
)
def test_invalid_intents_are_rejected(row):
    with pytest.raises(ValueError):
        reserve([row], 100.0, {"A": 1.0})


def test_actual_failure_fill_arithmetic_exposes_the_qlib_rounding_boundary():
    # Exact values from the preserved failed actual run, checked by arithmetic;
    # this is not another model/strategy/Exchange run or an accepted result.
    cash_after = -0.0007555669531029707
    cash_before = cash_after + 2218.0001172669718 + 5.0
    price, factor = 0.7285619974136353, 0.0656953975558281
    affordable_amount = (cash_before - 5) / price
    assert affordable_amount * factor == pytest.approx(199.99993186952992)
    native_rounded = (affordable_amount * factor + 0.1) // 100 * 100 / factor
    assert native_rounded * factor == 200
    assert cash_before - native_rounded * price - 5 == cash_after
    # A planning reserve can only make a prior-price budget. It cannot fix this
    # native execution behavior or claim all unknown next opens will be safe.
    proposed = reserve(
        [{"instrument": "A", "direction": BUY, "amount": 3126.415217648146}],
        cash_before,
        {"A": price},
        factors={"A": factor},
    )
    assert proposed["intents"][0]["amount"] < 3126.415217648146
    assert proposed["audit"]["reserved_lot_precision_cny"] == 1.11
    # Controlled unchanged-price/factor counterexample: fee-only capping above
    # still fails, while the new disclosed precision reserve leaves a safe lot.
    # The values are not asserted to be this instrument's real prior-day marks.
    amount = proposed["intents"][0]["amount"]
    proposed_native_round = (amount * factor + 0.1) // 100 * 100 / factor
    assert cash_before - proposed_native_round * price - 5 >= 0
    assert proposed["audit"]["unknown_next_open_affordability_guaranteed"] is False
    assert proposed["audit"]["native_cash_and_accounting_acceptance_still_required"] is True


def test_a_next_open_gap_is_an_explicit_counterexample_to_a_prior_close_guarantee():
    proposed = reserve(
        [{"instrument": "A", "direction": BUY, "amount": 100.0}], 1000.0, {"A": 10.0}
    )
    amount = proposed["intents"][0]["amount"]
    assert amount * 10 + 5 <= 1000.0
    assert amount * 11 + 5 > 1000.0  # Must still go through native execution/audits.
    assert proposed["audit"]["execution_day_prices_or_flags_used"] is False
