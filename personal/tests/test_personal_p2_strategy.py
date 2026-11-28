"""P2 planning changes execute through the original Qlib native account."""

import json
from collections import deque
from decimal import Decimal
from types import SimpleNamespace

import pytest
from test_personal_contract import fee_scenario, risk_scenario, software_contract
from test_personal_native_execution import exchange_for
from test_personal_native_execution import market as market
from test_personal_native_execution import native as native

from qtrade.research.personal import portfolio as original_portfolio
from qtrade.research.personal.exchange import RawLot, native_source_fingerprint
from qtrade.research.personal_p2_strategy import (
    P2Policy,
    build_strategy,
    cost_gate,
    run_p2_portfolio,
)


def execute(case, policy, *, name="p2", risk=None, end=23):
    return run_p2_portfolio(
        policy=policy,
        provider_root=case.provider,
        calendar=case.sessions,
        execution_sessions=case.sessions[1 : end + 1],
        instruments=case.codes,
        quotes=case.quotes,
        scores=case.scores,
        eligibility=case.eligibility,
        themes=case.themes,
        contract=software_contract(
            native_source_sha256=native_source_fingerprint(), risk=risk or risk_scenario()
        ),
        output=case.root / name,
    )


def load(case, name, file):
    return json.loads((case.root / name / file).read_text())


def test_cost_gate_uses_exact_existing_components_and_frozen_parameters():
    policy = P2Policy("COST_GATE_ONLY", cost_gate=True)
    fees = fee_scenario()
    rejected = cost_gate(fees, Decimal("1800"), "2026-01-05", policy)
    accepted = cost_gate(fees, Decimal("2000"), "2026-01-05", policy)
    assert rejected["accepted"] is False
    assert accepted["accepted"] is True
    assert accepted["roundtrip_cost_cny"] == "11.04"
    assert accepted["roundtrip_cost_fraction"] == "0.00552"
    assert rejected["buy_fee_components"]["total"] == "5.02"
    assert rejected["sell_fee_components"]["stamp"] == "0.90"
    with pytest.raises(ValueError, match="FROZEN_PARAMETERS"):
        P2Policy("COST_GATE_ONLY", cost_gate=True, maximum_roundtrip_cost_fraction="0.007")


def test_parent_policy_keeps_original_native_output_bytes(market):
    case = market()
    execute(case, P2Policy("PARENT_C0"), name="parent")
    original_portfolio.run_personal_portfolio(
        provider_root=case.provider,
        calendar=case.sessions,
        execution_sessions=case.sessions[1:24],
        instruments=case.codes,
        quotes=case.quotes,
        scores=case.scores,
        eligibility=case.eligibility,
        themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),
        output=case.root / "original",
    )
    for name in (
        "execution-orders.json",
        "positions.json",
        "risk.json",
        "fifo.json",
        "decisions.json",
        "accounting.json",
        "report.parquet",
    ):
        assert (case.root / "parent" / name).read_bytes() == (
            case.root / "original" / name
        ).read_bytes()


def test_buffer_retains_rank7_but_expires_at_twenty_and_never_changes_global_builder(market):
    case = market()
    original_builder = original_portfolio.build_strategy
    execute(case, P2Policy("BUFFER_ONLY", holding_buffer=True))
    assert original_portfolio.build_strategy is original_builder
    orders = load(case, "p2", "execution-orders.json")["orders"]
    decisions = load(case, "p2", "decisions.json")["decisions"]
    code = case.codes[0]
    assert code in decisions[5]["buffer_retained_names"]
    exits = [row for row in orders if row["instrument"] == code and row["direction"] == 0]
    assert len(exits) == 1
    assert exits[0]["session"] == case.sessions[21]
    assert exits[0]["exit_reason"] == "NORMAL_MAX_HOLDING_AGE"
    assert exits[0]["minimum_holding_age"] == 20
    assert all(row["sessions"] <= 20 for row in load(case, "p2", "fifo.json")["closed"])
    positions = load(case, "p2", "positions.json")["positions"]
    assert max(len(row["holdings"]) for row in positions) <= 5


@pytest.mark.parametrize("risk_exit", [False, True])
def test_cost_rejects_optional_buy_without_blocking_expiry_or_risk(market, risk_exit):
    overrides = {
        ("SH600005", offset, field): 32.0
        for offset in range(25)
        for field in ("open", "high", "low", "close", "vwap")
    }
    if risk_exit:
        overrides.update(
            {
                (f"SH60000{i}", offset, field): 12.0
                for i in range(5)
                for offset in range(13, 25)
                for field in ("open", "high", "low", "close", "vwap")
            }
        )
    case = market(overrides)
    risk = risk_scenario(
        gross_equity_cap="0.50",
        single_stock_cap="0.20",
        warning_drawdown="0.05",
        stop_new_drawdown="0.07",
        halt_drawdown="0.08",
    )
    execute(case, P2Policy("COST_GATE_ONLY", cost_gate=True), risk=risk)
    decisions = load(case, "p2", "decisions.json")["decisions"]
    rejected = [
        entry
        for decision in decisions
        for entry in decision["p2_planning"]
        if not entry["gate"]["accepted"]
    ]
    assert rejected
    assert all(entry["instrument"] == "SH600005" for entry in rejected)
    assert all(entry["planned_notional_cny"] == "1600.0" for entry in rejected)
    assert all("SH600005" not in decision["reserved_names"] for decision in decisions)
    orders = load(case, "p2", "execution-orders.json")["orders"]
    assert not any(row["instrument"] == "SH600005" and row["direction"] == 1 for row in orders)
    expected_exit = "RISK" if risk_exit else "NORMAL_MAX_HOLDING_AGE"
    assert any(row["exit_reason"] == expected_exit and row["raw_shares"] > 0 for row in orders)
    positions = load(case, "p2", "positions.json")["positions"]
    assert all(row["cash"] >= 0 and len(row["holdings"]) <= 5 for row in positions)


def test_combined_buffer_does_not_bypass_blocked_expiry_or_its_retry(market):
    case = market({("SH600000", 21, "sell_block"): 1.0})
    execute(case, P2Policy("BUFFER_PLUS_COST", holding_buffer=True, cost_gate=True))
    orders = load(case, "p2", "execution-orders.json")["orders"]
    failed = [
        row
        for row in orders
        if row["instrument"] == case.codes[0]
        and row["direction"] == 0
        and row["session"] == case.sessions[21]
    ]
    retry = [
        row
        for row in orders
        if row["instrument"] == case.codes[0]
        and row["direction"] == 0
        and row["session"] == case.sessions[22]
    ]
    assert failed[0]["raw_shares"] == 0
    assert retry[0]["raw_shares"] > 0
    assert retry[0]["exit_reason"] == "NORMAL_MAX_HOLDING_AGE"


def test_buffer_expiry_sells_only_old_fifo_batch_and_preserves_younger_lot(market, native):
    import pandas as pd
    from qlib.backtest.position import Position

    case = market()
    exchange, _, contract = exchange_for(case, native)
    code = case.codes[0]
    exchange.ledger.lots[code] = deque(
        [
            RawLot(case.sessions[0], 100),
            RawLot(case.sessions[15], 100),
        ]
    )
    exchange.ledger.factors[code] = 2.0
    position = Position(cash=28000, position_dict={code: dict(amount=100, price=20)})
    strategy = build_strategy(
        policy=P2Policy("BUFFER_ONLY", holding_buffer=True),
        contract=contract,
        scores=case.scores,
        quotes=case.quotes,
        eligibility=case.eligibility,
        themes=case.themes,
        exchange=exchange,
        decisions=[],
    )

    def step_time(*args, shift=0):
        day = case.days[20 - shift]
        return day, day + pd.Timedelta(hours=23)

    strategy.level_infra = dict(
        trade_calendar=SimpleNamespace(
            get_trade_step=lambda: 20,
            get_step_time=step_time,
        )
    )
    strategy.common_infra = dict(trade_account=SimpleNamespace(current_position=position))
    decision = strategy.generate_trade_decision()
    sells = [order for order in decision.get_decision() if order.direction == 0]
    assert len(sells) == 1
    assert sells[0].personal_raw_shares == 100
    assert sells[0].personal_minimum_age == 20
    assert exchange.deal_order(sells[0], position=position)[0] == 1000
    assert exchange.ledger.quantity(code) == 100
    assert exchange.ledger.lots[code][0].entry_session == case.sessions[15]


def test_variant_executes_native_cash_action_branch(market, tmp_path):
    from test_personal_corporate_actions import bundle, cash_event

    from qtrade.research.data_versions import file_hash
    from qtrade.research.personal.corporate_actions import ActionEvidence

    codes = [f"SH60000{i}" for i in range(7)]
    overrides = {(code, offset, "factor"): 1.0 for code in codes for offset in range(25)}
    overrides.update(
        {
            ("SH600000", offset, field): 19.0
            for offset in range(3, 25)
            for field in ("open", "high", "low", "close", "vwap")
        }
    )
    case = market(overrides)
    source = tmp_path / "action-source"
    source.mkdir()
    book = bundle(source, [cash_event()])
    document = json.loads(book.evidence.path.read_text())
    document["events"] = [
        cash_event(
            record_session=case.sessions[2],
            ex_session=case.sessions[3],
            credit_session=case.sessions[5],
            gross_cash_per_raw_share="1.0",
            tax_per_raw_share_scenario="0.2",
            first_public_at="2024-01-02T10:00:00+08:00",
            vendor_published_at="2024-01-02T10:01:00+08:00",
            system_observed_at="2024-01-02T10:02:00+08:00",
        )
    ]
    book.evidence.path.write_text(json.dumps(document))
    evidence = ActionEvidence(
        book.evidence.path.parent, file_hash(book.evidence.path), case.sessions
    )
    result = run_p2_portfolio(
        policy=P2Policy("COST_GATE_ONLY", cost_gate=True),
        provider_root=case.provider,
        calendar=case.sessions,
        execution_sessions=case.sessions[1:13],
        instruments=case.codes,
        quotes=case.quotes,
        scores=case.scores,
        eligibility=case.eligibility,
        themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),
        output=case.root / "actions",
        action_evidence=evidence,
    )
    assert result["cash_action_native_position_and_account_integrated"] is True
    assert result["cash_shares_nav_cost_turnover_reconciled"] is True
    accounting = load(case, "actions", "accounting.json")
    assert Decimal(accounting["total_cash_dividend_credits"]) > 0
    assert result["live_trading_enabled"] is False
