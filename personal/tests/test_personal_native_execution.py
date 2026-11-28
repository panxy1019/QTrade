"""Actual Qlib 0.9.7 integration on labelled synthetic files, never alpha evidence.

No train/predict, remote input, service or account admission occurs. Missing Qlib
is an explicit skip. Exchange, SimulatorExecutor, Account and Position are real.
"""

from collections import deque
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from test_personal_contract import risk_scenario, software_contract

from qtrade.research.personal.exchange import (
    FifoLedger, RawLot, build_exchange_class, native_source_fingerprint, personal_order,
)
from qtrade.research.personal.portfolio import run_personal_portfolio
from qtrade.research.personal.risk import RiskState


@pytest.fixture
def native():
    qlib = pytest.importorskip("qlib", reason="real Qlib0.9.7 required; no simulated execution fallback")
    assert qlib.__version__ == "0.9.7"
    return qlib


@pytest.fixture
def market(tmp_path, native):
    import numpy as np
    import pandas as pd

    def create(overrides=None):
        overrides = overrides or {}
        provider = tmp_path / "synthetic-provider"
        (provider / "calendars").mkdir(parents=True)
        (provider / "instruments").mkdir()
        days = pd.bdate_range("2024-01-02", periods=25)
        sessions = [str(day.date()) for day in days]
        codes = [f"SH60000{i}" for i in range(7)]
        for name in ("day.txt", "day_future.txt"):
            (provider / "calendars" / name).write_text("\n".join(sessions) + "\n")
        for name in ("all.txt", "workflow_supported.txt"):
            (provider / "instruments" / name).write_text(
                "".join(f"{code}\t{sessions[0]}\t{sessions[-1]}\n" for code in codes))
        rows = []
        for code in codes:
            fields = {field: np.full(25, 20.0) for field in ("open", "high", "low", "close", "vwap")}
            fields.update({field: np.full(25, value) for field, value in (
                ("volume", 1e7), ("amount", 2e8), ("factor", 2.0), ("capacity", 2500.0),
                ("buy_block", 0), ("sell_block", 0), ("change", 0))})
            for (symbol, offset, field), value in overrides.items():
                if symbol == code:
                    fields[field][offset] = value
            folder = provider / "features" / code.lower()
            folder.mkdir(parents=True)
            for field, values in fields.items():
                np.array([0.0, *values], dtype="<f4").tofile(folder / f"{field}.day.bin")
            for offset in range(25):
                rows.append({"instrument": code, "datetime": days[offset],
                             **{"$" + field: float(values.astype("float32")[offset]) for field, values in fields.items()}})
        quotes = pd.DataFrame(rows).set_index(["instrument", "datetime"]).sort_index()
        index = pd.MultiIndex.from_product([days, codes], names=["datetime", "instrument"])
        scores = pd.Series([float(20 - int(code[-1]) + (30 if offset >= 5 and code == codes[5] else 0)
                                  - (50 if offset >= 5 and code == codes[0] else 0))
                            for offset in range(25) for code in codes], index=index)
        eligibility = {(session, code): dict(board="MAIN_BOARD", list_state="LISTED", risk_warning=False,
                                              initial_listing=False, eligible=True, asof_session=session)
                       for session in sessions for code in codes}
        themes = {(session, code): dict(asof_session=session, labels=["SYNTHETIC_THEME_" + code])
                  for session in sessions for code in codes}
        return SimpleNamespace(provider=provider, days=days, sessions=sessions, codes=codes, quotes=quotes,
                               scores=scores, eligibility=eligibility, themes=themes, root=tmp_path)
    return create


def exchange_for(case, native, *, risk=None):
    native.init(provider_uri=str(case.provider), region="cn", kernels=1,
                expression_cache=None, dataset_cache=None)
    from qtrade.research.factor_strategy_backtest import QUOTE_FIELDS
    from qlib.backtest.position import Position

    contract = software_contract(native_source_sha256=native_source_fingerprint(), risk=risk or risk_scenario())
    ledger = FifoLedger(case.sessions)
    state = RiskState(contract.risk, contract.initial_cash_cny)
    exchange = build_exchange_class(contract)(
        ledger=ledger, risk_state=state, start_time=case.sessions[0], end_time=case.sessions[-1],
        codes=case.codes, subscribe_fields=QUOTE_FIELDS, freq="day", deal_price="open", trade_unit=100,
        limit_threshold=("$buy_block", "$sell_block"), volume_threshold=("cum", "$capacity"),
        open_cost=0.0, close_cost=0.0, min_cost=0.0, impact_cost=0.0)
    return exchange, Position(cash=30000), contract


def order(case, *, offset, code=None, raw=100, direction=1, budget=30000, maximum=100):
    return personal_order(order_id=f"{offset}:{direction}:{code or case.codes[0]}:{raw}",
                          code=code or case.codes[0], raw_shares=raw, prior_factor=2.0, direction=direction,
                          start=case.days[offset], end=case.days[offset] + __import__("pandas").Timedelta(hours=23),
                          cash_budget=budget, max_raw_buy_price=maximum)


def start(exchange, case, position, offset, *, shared_theme=False):
    exchange.begin_session(case.sessions[offset], position)
    held_values = {code: float(position.get_stock_amount(code)) * float(position.get_stock_price(code))
                   for code in position.get_stock_list()}
    exchange.configure_buy_limits(prior_nav=float(position.get_cash()) + sum(held_values.values()),
                                  prior_held_values=held_values,
                                  theme_labels={code: (("SHARED",) if shared_theme else (code,)) for code in case.codes})


def test_native_6000_buy_sell_fee_and_raw_share_mapping_enter_cash_and_accounting(market, native):
    case = market()
    exchange, position, _ = exchange_for(case, native)
    start(exchange, case, position, 1)
    buy = order(case, offset=1, raw=600)
    value, fee, price = exchange.deal_order(buy, position=position)
    assert (value, fee, price, buy.deal_amount) == (6000, 5.06, 20, 300)
    assert position.get_cash() == pytest.approx(23994.94)
    assert exchange.ledger.quantity(case.codes[0]) == 600
    same_day = order(case, offset=1, raw=100, direction=0)
    assert exchange.deal_order(same_day, position=position)[:2] == (0, 0)
    start(exchange, case, position, 2)
    sell = order(case, offset=2, raw=600, direction=0)
    assert exchange.deal_order(sell, position=position)[:2] == (6000, 8.06)
    assert position.get_cash() == pytest.approx(29986.88)
    assert exchange.ledger.closed[0]["sessions"] == 1
    assert not exchange.ledger.names()


def test_native_partial_capacity_split_orders_and_gap_cash_clipping_have_exact_actual_fees(market, native):
    case = market({("SH600000", 1, "capacity"): 75.0})  # 150 RAW shares before legal lot clipping.
    exchange, position, _ = exchange_for(case, native)
    start(exchange, case, position, 1)
    buy = order(case, offset=1, raw=200)
    assert exchange.deal_order(buy, position=position)[:2] == (1000, 5.01)
    assert buy.deal_amount == 50 and exchange.events[-1]["raw_shares"] == 100
    # Another independently executed fill incurs its own declared minimum.
    other = order(case, offset=1, code=case.codes[1], raw=100)
    assert exchange.deal_order(other, position=position)[:2] == (1000, 5.01)
    assert sum(row["fee"] for row in exchange.events) == pytest.approx(10.02)
    unaffordable = order(case, offset=1, code=case.codes[2], raw=100, budget=1000)
    assert exchange.deal_order(unaffordable, position=position)[:2] == (0, 0)
    assert position.get_cash() >= 0


def test_native_max_names_counts_failed_sell_odd_lot_and_pending_buys(market, native):
    from qlib.backtest.position import Position

    case = market({("SH600000", 2, "sell_block"): 1})
    exchange, position, _ = exchange_for(case, native)
    start(exchange, case, position, 1)
    for code in case.codes[:5]:
        assert exchange.deal_order(order(case, offset=1, code=code), position=position)[0] == 1000
    start(exchange, case, position, 2)
    assert exchange.deal_order(order(case, offset=2, direction=0), position=position)[:2] == (0, 0)
    sixth = exchange.deal_order(order(case, offset=2, code=case.codes[5]), position=position)
    assert sixth[:2] == (0, 0)
    assert exchange.events[-1]["rejection"] == "MAX_FIVE_HELD_OR_RESERVED_NAMES"
    assert len(position.get_stock_list()) == 5

    # A separate native Position fixture with a genuine 33-share residual.
    other, _, _ = exchange_for(case, native)
    position = Position(cash=1000, position_dict={case.codes[0]: {"amount": 16.5, "price": 20}})
    other.ledger.lots[case.codes[0]] = deque([RawLot(case.sessions[0], 33)])
    other.ledger.factors[case.codes[0]] = 2.0
    start(other, case, position, 1)
    for code in case.codes[1:5]:
        assert other.reserve_buy("pending:" + code, code)
    assert not other.reserve_buy("sixth", case.codes[5])
    assert other.deal_order(order(case, offset=1, raw=33, direction=0), position=position)[0] == 330
    assert not other.ledger.names()
    assert other.reserve_buy("sixth", case.codes[5])


def test_native_halted_guard_gap_price_guard_and_source_pin_are_effective(market, native):
    case = market()
    exchange, position, contract = exchange_for(case, native)
    start(exchange, case, position, 1)
    state = exchange.risk_state
    state.halt("EXPLICIT_SOFTWARE_TEST_HALT")
    assert exchange.deal_order(order(case, offset=1), position=position)[:2] == (0, 0)
    assert exchange.events[-1]["rejection"] == "HALTED_OR_STOP_NEW"
    state.recover(human_action=True, reconciliation_succeeded=True)
    assert exchange.deal_order(order(case, offset=1, maximum=9.99), position=position)[:2] == (0, 0)
    assert exchange.events[-1]["rejection"] == "EXECUTION_GAP_ABOVE_PREDECLARED_PRICE"
    pins = {**contract.native_source_sha256, "qlib.backtest.exchange": "f" * 64}
    with pytest.raises(ValueError, match="SOURCE_PIN_MISMATCH"):
        build_exchange_class(replace(contract, native_source_sha256=pins))
    assert position.get_cash() == 30000


def test_native_shared_theme_budget_counts_actual_gapped_fills_across_orders(market, native):
    overrides = {(code, 1, field): 22.0 for code in [f"SH60000{i}" for i in range(7)]
                 for field in ("open", "high", "low", "close", "vwap")}
    case = market(overrides)
    exchange, position, _ = exchange_for(case, native, risk=risk_scenario(correlated_theme_cap="0.30"))
    start(exchange, case, position, 1, shared_theme=True)
    for code in case.codes[:4]:
        exchange.deal_order(order(case, offset=1, code=code, raw=300, budget=4000), position=position)
    values = [row["trade_value"] for row in exchange.events]
    assert values == [3300, 3300, 2200, 0]
    assert sum(values) == 8800 and sum(values) <= 30000 * 0.30
    with pytest.raises(ValueError, match="BUDGET_RESET_FORBIDDEN"):
        exchange.configure_buy_limits(prior_nav=40000, prior_held_values={},
                                      theme_labels={code: ("SHARED",) for code in case.codes})


def run_case(case, *, risk=None, end=22):
    contract = software_contract(native_source_sha256=native_source_fingerprint(), risk=risk or risk_scenario())
    return run_personal_portfolio(provider_root=case.provider, calendar=case.sessions,
                                  execution_sessions=case.sessions[1:end + 1], instruments=case.codes,
                                  quotes=case.quotes, scores=case.scores, eligibility=case.eligibility,
                                  themes=case.themes, contract=contract, output=case.root / "native-output")


def test_actual_native_driver_single_30k_account_fee_nav_fifo_and_conservative_replacement(market):
    case = market()
    result = run_case(case)
    root = case.root / "native-output"
    events = json.loads((root / "execution-orders.json").read_text())["orders"]
    positions = json.loads((root / "positions.json").read_text())["positions"]
    audit = json.loads((root / "accounting.json").read_text())
    assert result["state"] == "COMPLETE_SOFTWARE_VALIDATION_ONLY"
    assert result["initial_cash"] == 30000 and result["engine_account_initializations"] == 1
    assert result["personal_economic_admission"] is False and result["trained_or_predicted"] is False
    assert all(row["cash"] >= 0 and len(row["holdings"]) <= 5 for row in positions)
    assert all(event["cash_after"] >= 0 for event in events)
    assert all(event["raw_shares"] % 100 == 0 for event in events if event["direction"] == 1)
    assert result["final_nav"] == pytest.approx(30000 - sum(event["fee"] for event in events))
    assert audit["cash_shares_nav_cost_turnover_reconciled"] is True
    buys = [event for event in events if event["direction"] == 1 and event["raw_shares"]]
    assert len([event for event in buys if event["session"] == case.sessions[1]]) == 5
    sixth = [event for event in buys if event["instrument"] == case.codes[5]]
    assert [event["session"] for event in sixth] == [case.sessions[11]]
    fifo = json.loads((root / "fifo.json").read_text())
    assert fifo["closed"][0]["sessions"] == 5 and fifo["right_censored"]


def test_actual_native_driver_failed_old_sell_never_opens_sixth_name(market):
    case = market({("SH600000", offset, "sell_block"): 1 for offset in range(6, 25)})
    run_case(case)
    root = case.root / "native-output"
    events = json.loads((root / "execution-orders.json").read_text())["orders"]
    assert not any(event["instrument"] == case.codes[5] and event["direction"] == 1 for event in events)
    positions = json.loads((root / "positions.json").read_text())["positions"]
    assert all(case.codes[0] in row["holdings"] and len(row["holdings"]) <= 5 for row in positions)
    assert all(len(row["holdings"]) == 5 for row in positions[:20])
    assert any(event["direction"] == 0 and event["trade_value"] == event["fee"] == 0 for event in events)


def test_actual_native_driver_risk_halt_exits_on_nonrebalance_day_after_t1(market):
    overrides = {(code, offset, field): 8.0 for code in [f"SH60000{i}" for i in range(7)]
                 for offset in range(2, 25) for field in ("open", "high", "low", "close", "vwap")}
    case = market(overrides)
    run_case(case, end=7)
    root = case.root / "native-output"
    risk = json.loads((root / "risk.json").read_text())["observations"]
    events = json.loads((root / "execution-orders.json").read_text())["orders"]
    assert risk[1]["budget_breached"] and risk[1]["halted"]
    assert len([event for event in events if event["session"] == case.sessions[3] and event["direction"] == 0]) == 5
    assert not any(event["direction"] == 1 and event["session"] > case.sessions[2] for event in events)
    assert all(row["halted"] for row in risk[1:])


def test_actual_native_missing_terminal_mark_returns_null_and_factor_change_refuses(market):
    import math

    overrides = {("SH600000", 2, field): math.nan for field in ("open", "high", "low", "close", "vwap")}
    overrides.update({("SH600000", 2, field): value for field, value in
                      (("buy_block", 1), ("sell_block", 1), ("capacity", 0))})
    case = market(overrides)
    result = run_case(case, end=2)
    assert result["state"] == "REJECTED" and result["reason"] == "HELD_MARK_UNAVAILABLE"
    assert result["accepted_nav"] is result["metrics"] is None
    assert not (case.root / "native-output" / "summary.json").exists()


def test_actual_native_factor_change_cannot_be_reinterpreted_as_real_shares(market):
    case = market({("SH600000", 2, "factor"): 3})
    with pytest.raises(ValueError, match="CORPORATE_ACTION_LEDGER"):
        run_case(case, end=2)
    assert not (case.root / "native-output" / "summary.json").exists()


def test_actual_native_explicit_exposure_theme_policy_is_called_by_the_driver(market):
    case = market()
    for row in case.themes.values():
        row["labels"] = ["SYNTHETIC_SHARED_THEME", "SYNTHETIC_SHARED_THEME"]
    result = run_case(case, risk=risk_scenario(gross_equity_cap="0.50", single_stock_cap="0.20",
                                              correlated_theme_cap="0.30"), end=1)
    positions = json.loads((case.root / "native-output" / "positions.json").read_text())["positions"]
    row = positions[0]
    assert row["market_value"] <= 9000  # One shared theme, deduplicated per stock.
    assert row["market_value"] <= 15000 and len(row["holdings"]) <= 5
    assert all(amount * 20 <= 6000 for amount in row["holdings"].values())
    assert result["personal_economic_admission"] is False  # These numbers are explicit fixture choices.
