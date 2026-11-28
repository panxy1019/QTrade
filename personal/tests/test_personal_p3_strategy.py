"""P3 policy tests use real native Qlib accounts on labelled synthetic bars."""

import json
from dataclasses import replace
from decimal import Decimal

import pytest
from test_personal_contract import risk_scenario, software_contract
from test_personal_native_execution import market as market
from test_personal_native_execution import native as native

from qtrade.research.personal import portfolio as original_portfolio
from qtrade.research.personal.exchange import native_source_fingerprint
from qtrade.research.personal_p3_strategy import (
    P3Policy,
    market_target,
    p3_contract,
    run_p3_portfolio,
)


def execute(
    case, *, policy=None, name="p3", end=23, risk=None, mark_only=frozenset(), market_closes=None
):
    policy = policy or P3Policy()
    parent = software_contract(
        native_source_sha256=native_source_fingerprint(),
        risk=risk or risk_scenario(single_stock_cap="0.20"),
    )
    contract = p3_contract(parent, policy, unknown_bucket_cap="0.50")
    return run_p3_portfolio(
        policy=policy,
        provider_root=case.provider,
        calendar=case.sessions,
        execution_sessions=case.sessions[1 : end + 1],
        instruments=case.codes,
        quotes=case.quotes,
        scores=case.scores,
        eligibility=case.eligibility,
        themes={},
        contract=contract,
        output=case.root / name,
        theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED",
        mark_only_sessions=mark_only,
        market_closes=market_closes,
    )


def load(case, name, file):
    return json.loads((case.root / name / file).read_text())


@pytest.mark.parametrize("name,slots,interval", [("S0", 5, 10), ("S1", 3, 10), ("S2", 5, 20)])
def test_frozen_common_policy_contract_keeps_parent_unchanged(name, slots, interval):
    parent = software_contract(
        risk=risk_scenario(single_stock_cap="0.20", correlated_theme_cap="0.30")
    )
    original = parent.descriptor()
    policy = P3Policy(name)
    contract = p3_contract(parent, policy, unknown_bucket_cap="0.50")
    assert contract.topk == contract.max_positive_positions == slots
    assert contract.rebalance_sessions == interval
    assert contract.risk.correlated_theme_cap == contract.risk.gross_equity_cap == "0.50"
    assert parent.descriptor() == original
    assert policy.descriptor()["slippage_bps_per_side"] == 5
    assert contract.identity != parent.identity


def test_policy_rejects_unplanned_sweep_and_preserves_old_contract_boundary():
    with pytest.raises(ValueError, match="P3_POLICY"):
        P3Policy("S3")
    with pytest.raises(ValueError, match="P3_SLIPPAGE"):
        P3Policy(extra_slippage_bps_per_side=1)
    with pytest.raises(ValueError, match="H5_LABEL_POLICY"):
        replace(software_contract(), rebalance_sessions=10)
    with pytest.raises(ValueError, match="UNKNOWN_BUCKET"):
        p3_contract(software_contract(), P3Policy(), unknown_bucket_cap="0.70")


def test_reviews_every_ten_and_expiry_attempts_daily_without_same_day_rebuy(market):
    case = market({("SH600001", 21, "sell_block"): 1.0})
    builder = original_portfolio.build_strategy
    execute(case)
    assert original_portfolio.build_strategy is builder
    decisions = load(case, "p3", "decisions.json")["decisions"]
    assert [row["session"] for row in decisions if row["rebalance"]] == [
        case.sessions[index] for index in (1, 11, 21)
    ]
    orders = load(case, "p3", "execution-orders.json")["orders"]
    assert any(
        row["session"] == case.sessions[11] and row["exit_reason"] == "RANK_REPLACEMENT"
        for row in orders
    )
    failed = [
        row
        for row in orders
        if row["session"] == case.sessions[21]
        and row["instrument"] == "SH600001"
        and row["direction"] == 0
    ]
    assert failed and failed[0]["raw_shares"] == 0
    assert any(
        row["session"] == case.sessions[22]
        and row["instrument"] == "SH600001"
        and row["raw_shares"] > 0
        and row["minimum_holding_age"] == 20
        for row in orders
    )
    for day in case.sessions:
        sells = {
            row["instrument"] for row in orders if row["session"] == day and row["direction"] == 0
        }
        buys = {
            row["instrument"] for row in orders if row["session"] == day and row["direction"] == 1
        }
        assert not (sells & buys)


def test_three_slots_and_twenty_session_variant_are_independent_native_paths(market):
    case = market()
    execute(case, policy=P3Policy("S1"), name="s1")
    execute(case, policy=P3Policy("S2"), name="s2")
    positions = load(case, "s1", "positions.json")["positions"]
    assert max(len(row["holdings"]) for row in positions) == 3
    decisions = load(case, "s2", "decisions.json")["decisions"]
    assert [row["session"] for row in decisions if row["rebalance"]] == [
        case.sessions[1],
        case.sessions[21],
    ]
    assert all(row["cash"] >= 0 for row in positions)


@pytest.mark.parametrize("market_filter", [False, True])
def test_daily_risk_exit_bypasses_review_and_normal_minimum_age(market, market_filter):
    import pandas as pd

    overrides = {
        (code, day, field): 10.0
        for code in [f"SH60000{i}" for i in range(7)]
        for day in range(3, 25)
        for field in ("open", "high", "low", "close", "vwap")
    }
    case = market(overrides)
    closes = pd.Series(100.0, index=pd.bdate_range(end=case.days[-1], periods=100))
    execute(
        case,
        policy=P3Policy(market_filter=market_filter),
        market_closes=closes,
        risk=risk_scenario(
            single_stock_cap="0.20",
            warning_drawdown="0.05",
            stop_new_drawdown="0.07",
            halt_drawdown="0.08",
        ),
    )
    orders = load(case, "p3", "execution-orders.json")["orders"]
    exits = [row for row in orders if row["exit_reason"] == "RISK" and row["raw_shares"]]
    assert exits and all(row["session"] == case.sessions[4] for row in exits)
    assert all(row["minimum_holding_age"] == 1 for row in exits)
    assert not any(row["exit_reason"] == "MARKET_MA60_TARGET_REDUCTION" for row in orders)
    risk = load(case, "p3", "risk.json")["observations"]
    assert risk[-1]["halted"] is True
    assert not any(row["direction"] == 1 and row["session"] > case.sessions[3] for row in orders)


def test_optional_ma60_uses_only_prior_observations():
    import pandas as pd

    days = pd.bdate_range("2024-01-01", periods=62)
    prices = pd.Series([100.0] * 59 + [90.0, 1e6, 1e6], index=days)
    assert market_target(prices, str(days[59].date())) == Decimal("0.25")
    assert market_target(prices, str(days[60].date())) == Decimal("0.50")
    with pytest.raises(ValueError, match="MA60_PRIOR"):
        market_target(prices, str(days[58].date()))


def test_optional_ma60_reduction_has_actual_native_sales_and_fees(market):
    import pandas as pd

    case = market()
    days = pd.bdate_range(end=case.days[-1], periods=100)
    closes = pd.Series(100.0, index=days)
    closes.loc[case.days[5] :] = 90.0
    execute(case, policy=P3Policy(market_filter=True), market_closes=closes)
    decisions = load(case, "p3", "decisions.json")["decisions"]
    assert decisions[0]["target_entry_exposure"] == "0.50"
    assert decisions[10]["target_entry_exposure"] == "0.25"
    orders = load(case, "p3", "execution-orders.json")["orders"]
    reductions = [
        order for order in orders if order["exit_reason"] == "MARKET_MA60_TARGET_REDUCTION"
    ]
    assert reductions and all(order["trade_value"] > 0 and order["fee"] > 0 for order in reductions)


def ma60_case(market, *, price=15.6, blocked=False):
    import pandas as pd

    overrides = {
        (f"SH60000{i}", day, field): price
        for i in range(7)
        for day in range(5, 25)
        for field in ("open", "high", "low", "close", "vwap")
    }
    if blocked:
        overrides.update({(f"SH60000{i}", 11, "sell_block"): 1.0 for i in range(5)})
    case = market(overrides)
    closes = pd.Series(100.0, index=pd.bdate_range(end=case.days[-1], periods=100))
    closes.loc[case.days[5] :] = 90.0
    risk = risk_scenario(
        single_stock_cap="0.20",
        warning_drawdown="0.05",
        stop_new_drawdown="0.07",
        halt_drawdown="0.08",
    )
    return case, closes, risk


def test_ma60_target_reduction_executes_after_stop_new_without_new_buys(market):
    case, closes, risk = ma60_case(market)
    # The current session's index spike cannot replace the prior session's MA60.
    closes.loc[case.days[11]] = 1e6
    execute(case, policy=P3Policy(market_filter=True), market_closes=closes, risk=risk, end=12)
    decisions = load(case, "p3", "decisions.json")["decisions"]
    review = decisions[10]
    assert review["rebalance"] and review["risk_accepts_new"] is False
    assert review["signal_session"] == case.sessions[10]
    assert review["target_entry_exposure"] == "0.25"
    orders = load(case, "p3", "execution-orders.json")["orders"]
    reductions = [row for row in orders if row["exit_reason"] == "MARKET_MA60_TARGET_REDUCTION"]
    assert len(reductions) == 4
    assert all(
        row["session"] == case.sessions[11]
        and row["raw_shares"] == 100
        and row["trade_value"] > 0
        and row["fee"] > 0
        and row["minimum_holding_age"] == 5
        for row in reductions
    )
    assert not any(row["direction"] == 1 and row["session"] > case.sessions[1] for row in orders)
    observations = load(case, "p3", "risk.json")["observations"]
    assert observations[4]["stop_new"] is True
    assert all(row["stop_new"] and not row["halted"] for row in observations[4:])
    assert all(Decimal(row["high_water"]) == 30000 for row in observations)
    assert load(case, "p3", "accounting.json")["cash_shares_nav_cost_turnover_reconciled"]


@pytest.mark.parametrize("market_filter,end", [(False, 12), (True, 10)])
def test_ma60_stop_new_reduction_requires_filter_and_scheduled_review(market, market_filter, end):
    case, closes, risk = ma60_case(market)
    execute(
        case,
        policy=P3Policy(market_filter=market_filter),
        market_closes=closes,
        risk=risk,
        end=end,
    )
    orders = load(case, "p3", "execution-orders.json")["orders"]
    assert not any(row["exit_reason"] == "MARKET_MA60_TARGET_REDUCTION" for row in orders)
    assert not any(row["direction"] == 1 and row["session"] > case.sessions[1] for row in orders)
    observations = load(case, "p3", "risk.json")["observations"]
    assert observations[-1]["stop_new"] and not observations[-1]["halted"]
    decisions = load(case, "p3", "decisions.json")["decisions"]
    if not market_filter:
        assert "target_entry_exposure" not in decisions[10]
        assert [row["exit_reason"] for row in orders if row["direction"] == 0] == [
            "RANK_REPLACEMENT"
        ]
    else:
        assert not any(row["direction"] == 0 for row in orders)
        assert all(not row["rebalance"] for row in decisions[1:])


@pytest.mark.parametrize("price,stop_new", [(15.6, True), (20.0, False)])
def test_blocked_ma60_sales_keep_cash_fifo_and_occupied_names(market, price, stop_new):
    case, closes, risk = ma60_case(market, price=price, blocked=True)
    execute(case, policy=P3Policy(market_filter=True), market_closes=closes, risk=risk, end=12)
    orders = load(case, "p3", "execution-orders.json")["orders"]
    failed = [row for row in orders if row["session"] == case.sessions[11]]
    reductions = [row for row in failed if row["exit_reason"] == "MARKET_MA60_TARGET_REDUCTION"]
    assert len(reductions) == 4 and len(failed) == 5
    assert all(row["raw_shares"] == row["trade_value"] == row["fee"] == 0 for row in failed)
    positions = load(case, "p3", "positions.json")["positions"]
    assert positions[9]["cash"] == positions[10]["cash"] == positions[11]["cash"]
    assert positions[9]["holdings"] == positions[10]["holdings"] == positions[11]["holdings"]
    assert len(positions[10]["holdings"]) == 5
    assert not load(case, "p3", "fifo.json")["closed"]
    observations = load(case, "p3", "risk.json")["observations"]
    assert observations[-1]["stop_new"] is stop_new
    assert not any(row["direction"] == 1 and row["session"] > case.sessions[1] for row in orders)
    if not stop_new:
        decisions = load(case, "p3", "decisions.json")["decisions"]
        assert {"instrument": case.codes[5], "reason": "HELD_OR_RESERVED_NAME_LIMIT"} in decisions[
            10
        ]["exclusions"]
