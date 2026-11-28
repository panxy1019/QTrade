"""Focused attribution regressions against actual-fill and account invariants."""

import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest
from test_personal_native_comparison import native_path

from qtrade.research.personal_execution_attribution import (
    DETAIL_FILES,
    account_bridge,
    analyze_execution,
    fifo_tables,
    primary_reason,
    stop_kind,
)


def test_primary_reason_overlap_is_mutually_exclusive():
    primary, reasons = primary_reason(
        [
            "NATIVE_TRADABILITY_BLOCK",
            "RISK_STOP",
            "RISK_STOP",
            "HELD_OR_RESERVED_NAME_LIMIT",
        ]
    )
    assert primary == "RISK_STOP"
    assert reasons == ["RISK_STOP", "HELD_OR_RESERVED_NAME_LIMIT", "NATIVE_TRADABILITY_BLOCK"]
    assert primary_reason([]) == ("UNKNOWN", [])
    assert (
        primary_reason(["NEW_UNRECOGNIZED_OBSERVED_REASON"])[0]
        == "NEW_UNRECOGNIZED_OBSERVED_REASON"
    )


def test_two_stop_types_and_unknown_reason():
    policy = dict(stop_new_drawdown="0.07")
    assert (
        stop_kind(
            dict(
                reason="STALE_HELD_MARK_REQUIRES_HUMAN_RECONCILIATION",
                drawdown="0.0056",
                halted=False,
            ),
            policy,
        )
        == "VALUATION_DATA_STOP"
    )
    assert stop_kind(dict(reason=None, drawdown="0.0735478", halted=False), policy) == "RISK_STOP"
    assert stop_kind(dict(reason=None, drawdown="0.01", halted=False), policy) == "UNKNOWN_STOP"


def test_fifo_partial_sale_retains_actual_entry_age():
    sessions = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    code = "SH600001"
    orders = [
        dict(
            session=sessions[0],
            order_id="b1",
            instrument=code,
            direction=1,
            raw_shares=200,
            factor=1,
            price="10",
            fee="5",
        ),
        dict(
            session=sessions[1],
            order_id="b2",
            instrument=code,
            direction=1,
            raw_shares=100,
            factor=1,
            price="11",
            fee="5",
        ),
        dict(
            session=sessions[2],
            order_id="s1",
            instrument=code,
            direction=0,
            raw_shares=150,
            factor=1,
            price="12",
            fee="5",
            minimum_holding_age=1,
            exit_reason="RANK_REPLACEMENT",
        ),
    ]
    recorded = dict(
        closed=[
            dict(
                instrument=code,
                entry_session=sessions[0],
                exit_session=sessions[2],
                raw_shares=150,
                sessions=2,
            )
        ],
        right_censored=[
            dict(
                instrument=code,
                entry_session=sessions[0],
                raw_shares=50,
                observed_sessions=3,
                right_censored=True,
            ),
            dict(
                instrument=code,
                entry_session=sessions[1],
                raw_shares=100,
                observed_sessions=2,
                right_censored=True,
            ),
        ],
        action_credits=[],
    )
    lots, exits = fifo_tables(sessions, orders, [dict(bonus_share_credits={})] * 4, recorded)
    last = [row for row in lots if row["session"] == sessions[-1]]
    assert [(row["lot_id"], row["raw_shares"], row["age_sessions"]) for row in last] == [
        ("b1", 50, 3),
        ("b2", 100, 2),
    ]
    assert exits[0]["exit_reason"] == "RANK_REPLACEMENT"
    assert last[0]["cost_basis"] == Decimal("500")
    assert last[0]["allocated_entry_fee"] == Decimal("1.25")


def test_cash_bridge_keeps_each_credit_and_fee_separate():
    previous = dict(cash="1000", market_value="100", receivables="20", nav="1120")
    snapshot = dict(
        cash="1143",
        market_value="0",
        bonus_receivable_value_cny="0",
        dividend_receivable_cny="0",
        settlement_receivable_cny="0",
        net_asset_value="1143",
    )
    accounting = dict(cash_credit_cny="20", settlement_cash_credit_cny="30")
    order = dict(
        direction=0,
        trade_value="100",
        fee_components=dict(commission="5", regulatory="0", transfer="1", stamp="1", total="7"),
    )
    bridge = account_bridge(previous, snapshot, accounting, [order])
    assert bridge["cash_end"] == Decimal("1143")
    assert bridge["asset_revaluation_including_actions"] == Decimal("30")
    assert bridge["commission_fee"] == Decimal("5")
    assert bridge["cash_reconcile_diff"] == bridge["nav_reconcile_diff"] == 0
    bad = deepcopy(snapshot)
    bad["cash"] = "1144"
    with pytest.raises(ValueError, match="LEDGER_MISMATCH"):
        account_bridge(previous, bad, accounting, [order])


def attribution_fixture(root: Path):
    parent = root / "parent"
    native_path(parent, 100, "5")
    for segment in ("valid", "test"):
        folder = parent / segment

        positions = json.loads((folder / "positions.json").read_text())["positions"]
        orders = json.loads((folder / "execution-orders.json").read_text())["orders"]
        sessions = [row["session"] for row in positions]
        for order in orders:
            order.update(
                requested_raw_shares=100,
                rejection=None,
                factor=1,
                exit_reason="RANK_REPLACEMENT" if order["direction"] == 0 else None,
            )
        decisions = [
            dict(
                session=session,
                signal_session=session,
                held_names=[] if i == 0 else ["SH600001"],
                exclusions=[],
                orders=[o["order_id"] for o in orders if o["session"] == session],
                normal_max_exit_due_raw={},
                risk_accepts_new=True,
                rebalance=i != 1,
                score_selected_before_affordability=["SH600001"] if i == 0 else [],
                regulatory_ranked_mainboard_candidates=["SH600001"] if i != 1 else [],
            )
            for i, session in enumerate(sessions)
        ]
        contract = dict(
            live_trading_enabled=False,
            initial_cash_cny="30000",
            risk=dict(stop_new_drawdown="0.07"),
            fees=dict(
                status="RESEARCH_SCENARIO",
                aggregation="PER_EXECUTION_FILL",
                rounding="EACH_COMPONENT_HALF_UP_FEN",
                historical_basis="CURRENT_SCENARIO_REPLAY",
                bands=[
                    dict(
                        effective_from="2024-01-01",
                        effective_until="2027-01-01",
                        commission_rate="0.0005",
                        minimum_commission_cny="5",
                        commission_includes_regulatory_fees=True,
                        additional_regulatory_rate="0",
                        transfer_rate="0",
                        sell_stamp_rate="0",
                    )
                ],
            ),
        )
        documents = {
            "execution-orders.json": dict(orders=orders),
            "contract.json": contract,
            "decisions.json": dict(decisions=decisions),
            "fifo.json": dict(
                action_credits=[],
                closed=[
                    dict(
                        instrument="SH600001",
                        entry_session=sessions[0],
                        exit_session=sessions[-1],
                        raw_shares=100,
                        sessions=2,
                    )
                ],
                right_censored=[],
            ),
            "source-control-audit.json": dict(
                sessions=[dict(session=day, checks=[]) for day in sessions]
            ),
        }
        for name in DETAIL_FILES:
            documents.setdefault(name, {})
        for name, doc in documents.items():
            (folder / name).write_text(json.dumps(doc), encoding="utf-8")
    return parent


def test_normal_entry_writes_tables_and_rejects_reuse(tmp_path):
    parent = attribution_fixture(tmp_path)
    output = tmp_path / "attribution"
    result = analyze_execution(parent, parent, output)
    assert result["state"] == "VERIFIED"
    assert result["segments"]["valid"]["fills"] == 2
    assert result["tables"]["daily_account_bridge"]["rows"] == 6
    assert result["tables"]["order_audit"]["rows"] == 4
    assert (output / "candidate_decisions.parquet").is_file()
    assert result["paper_admission"] is result["live_trading_enabled"] is False
    with pytest.raises(ValueError, match="FRESH_OUTPUT_REQUIRED"):
        analyze_execution(parent, parent, output)


@pytest.mark.parametrize("valuation", [True, False])
def test_stop_event_timing_and_overlapping_candidate_reasons(tmp_path, valuation):
    parent = attribution_fixture(tmp_path)
    for segment in ("valid", "test"):
        folder = parent / segment
        risk = json.loads((folder / "risk.json").read_text())
        decisions = json.loads((folder / "decisions.json").read_text())
        contract = json.loads((folder / "contract.json").read_text())
        for observation in risk["observations"][1:]:
            observation["stop_new"] = True
            observation["reason"] = (
                "STALE_HELD_MARK_REQUIRES_HUMAN_RECONCILIATION" if valuation else None
            )
        if not valuation:
            contract["risk"]["stop_new_drawdown"] = "0.0001"
        gate_index = 1 if valuation else 2
        for decision in decisions["decisions"][gate_index:]:
            decision["risk_accepts_new"] = False
        decision = decisions["decisions"][gate_index]
        decision["score_selected_before_affordability"] = ["SH600002"]
        decision["regulatory_ranked_mainboard_candidates"] = ["SH600002"]
        decision["exclusions"] = [dict(instrument="SH600002", reason="HELD_OR_RESERVED_NAME_LIMIT")]
        for name, document in (
            ("risk.json", risk),
            ("decisions.json", decisions),
            ("contract.json", contract),
        ):
            (folder / name).write_text(json.dumps(document), encoding="utf-8")
    output = tmp_path / "stop-attribution"
    analyze_execution(parent, parent, output)
    import pandas as pd

    events = pd.read_parquet(output / "daily_state_events.parquet")
    valid = events[events["segment"] == "valid"]
    close_event = valid[valid["observation_phase"] == "RECORDED_CLOSE"].iloc[0]
    gate_event = valid[valid["observation_phase"] == "RECORDED_DECISION"].iloc[0]
    assert close_event["event_type"] == ("VALUATION_DATA_STOP" if valuation else "RISK_STOP")
    assert close_event["effective_at"] == gate_event["session"]
    assert (close_event["session"] == gate_event["session"]) == valuation
    candidates = pd.read_parquet(output / "candidate_decisions.parquet")
    blocked = candidates[
        (candidates["segment"] == "valid") & (candidates["instrument"] == "SH600002")
    ]
    assert len(blocked) == 1
    assert blocked.iloc[0]["primary_reason"] == close_event["event_type"]
    assert json.loads(blocked.iloc[0]["all_reasons"]) == [
        close_event["event_type"],
        "HELD_OR_RESERVED_NAME_LIMIT",
    ]
