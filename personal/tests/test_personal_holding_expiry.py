"""Actual native expiry attempts use FIFO age, never inferred liquidation."""

import json

import pytest

from qtrade.research.personal.exchange import FifoLedger, native_source_fingerprint
from qtrade.research.personal.portfolio import run_personal_portfolio
from test_personal_contract import software_contract
from test_personal_native_execution import market as market, native as native


def execute(case,*,end=23):
    return run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
        execution_sessions=case.sessions[1:end+1],instruments=case.codes,quotes=case.quotes,scores=case.scores,
        eligibility=case.eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),output=case.root/"native-output")


def freeze_scores(case):
    for code in case.codes:
        case.scores.loc[(slice(None),code)] = 10-int(code[-1])


def test_stable_top_stocks_exit_at_age20_without_same_session_rebuy(market):
    case = market()
    freeze_scores(case)
    result = execute(case)
    root = case.root/"native-output"
    orders = json.loads((root/"execution-orders.json").read_text())["orders"]
    fifo = json.loads((root/"fifo.json").read_text())
    exits = [o for o in orders if o["direction"] == 0 and o["raw_shares"]]
    assert len(exits) == 5 and all(o["session"] == case.sessions[21] for o in exits)
    assert all(o["exit_reason"] == "NORMAL_MAX_HOLDING_AGE" and o["minimum_holding_age"] == 20 for o in exits)
    assert len(fifo["closed"]) == 5 and all(row["sessions"] == 20 for row in fifo["closed"])
    assert not fifo["right_censored"]
    assert not any(o["direction"] == 1 and o["session"] >= case.sessions[21] for o in orders)
    assert result["daily_expiry_retry_implemented"] is True


@pytest.mark.parametrize("signal_missing",[False,True])
def test_blocked_expiry_retains_slot_then_retries_on_nonrebalance_day_even_without_signal(market,signal_missing):
    case = market({("SH600000",21,"sell_block"):1.0})
    freeze_scores(case)
    if signal_missing:
        case.scores = case.scores.drop(case.days[21],level="datetime")
    execute(case)
    root = case.root/"native-output"
    orders = json.loads((root/"execution-orders.json").read_text())["orders"]
    positions = json.loads((root/"positions.json").read_text())["positions"]
    assert case.codes[0] in positions[20]["holdings"]
    assert case.codes[0] not in positions[21]["holdings"]
    failed = [o for o in orders if o["instrument"] == case.codes[0] and o["session"] == case.sessions[21] and o["direction"] == 0]
    assert len(failed) == 1 and failed[0]["raw_shares"] == 0
    retry = [o for o in orders if o["instrument"] == case.codes[0] and o["session"] == case.sessions[22] and o["direction"] == 0]
    assert len(retry) == 1 and retry[0]["raw_shares"] > 0
    decisions = json.loads((root/"decisions.json").read_text())["decisions"]
    assert decisions[21]["rebalance"] is False and decisions[21]["normal_max_exit_due_raw"]
    assert all(len(row["holdings"]) <= 5 for row in positions)


def test_expired_fill_preserves_younger_raw_fifo_batch_and_locked_bonus():
    import pandas as pd

    sessions = pd.bdate_range("2024-01-02",periods=30).strftime("%Y-%m-%d").tolist()
    ledger = FifoLedger(sessions)
    ledger.fill("SH600000",1,100,sessions[0],1.0)
    old = list(ledger.lots["SH600000"])
    ledger.credit_bonus(event_id="bonus",code="SH600000",record_lots=old,numerator=3,denominator=2,
                        credit_session=sessions[2],tradable_session=sessions[25])
    ledger.fill("SH600000",1,100,sessions[15],1.0)
    assert ledger.sellable("SH600000",sessions[20],20) == 100
    ledger.fill("SH600000",0,100,sessions[20],1.0,minimum_age=20)
    assert ledger.quantity("SH600000") == 150
    assert ledger.sellable("SH600000",sessions[21],20) == 0
    assert ledger.sellable("SH600000",sessions[25],20) == 50
