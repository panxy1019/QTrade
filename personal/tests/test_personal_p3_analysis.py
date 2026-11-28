"""Deterministic P3 selection and continuous-account economic summaries."""

import json
from decimal import Decimal

import pytest
from test_personal_native_execution import market as market
from test_personal_native_execution import native as native
from test_personal_p3_strategy import execute

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.exchange import FifoLedger, integer_raw_shares
from qtrade.research.personal_p3_analysis import (
    analyze_runs,
    closed_contributions,
    period_metrics,
    select_candidates,
)


def metric(model_id, *, profit="100", drawdown="0.05", quarter="-0.02", fees="25"):
    return dict(
        model_id=model_id,
        policy_id="S0",
        period="valid",
        net_profit_cny=profit,
        total_return=str(Decimal(profit) / 30000),
        maximum_drawdown=drawdown,
        worst_quarter_return=quarter,
        transaction_fees_cny=fees,
    )


def test_selection_separates_bounded_research_resources_and_provisional_qualification():
    rows = [
        metric("M1", profit="100"),
        metric("M2", profit="300", drawdown="0.11"),
        metric("M3", profit="200"),
        metric("M4", profit="400", drawdown="0.13"),
    ]
    selected = select_candidates(
        rows, {"M1": "ridge", "M2": "ridge", "M3": "lightgbm", "M4": "lightgbm"}
    )
    assert selected["ranked_models"] == ["M4", "M2", "M3", "M1"]
    assert selected["research_finalists"] == ["M3", "M1"]
    assert selected["qualified_candidate"] == "M3"
    assert selected["first_round_candidate_provisional"]
    assert selected["profit_certified"] is False


def test_no_positive_budget_candidate_still_has_research_controls_and_m1_rolling_control():
    rows = [
        metric("M1", profit="-300"),
        metric("M2", profit="-100"),
        metric("M3", profit="1000", drawdown="0.15"),
        metric("M4", profit="-200"),
    ]
    selected = select_candidates(rows, {})
    assert selected["research_finalists"] == ["M2", "M4"]
    assert selected["qualified_candidate"] is None
    assert selected["selection_state"] == "NO_QUALIFIED_MAIN_CANDIDATE"
    assert selected["rolling_control_models"] == ["M1"]
    assert selected["paper_control_continues"]


def test_all_over_budget_retains_only_bounded_ineligible_controls():
    selected = select_candidates(
        [metric("M1", drawdown="0.11"), metric("M2", profit="200", drawdown="0.12")], {}
    )
    assert selected["research_finalists"] == ["M2", "M1"]
    assert selected["qualified_candidate"] is None
    assert all(row["budget_ineligible"] for row in selected["research_finalist_roles"].values())


def test_all_failed_runs_leave_economic_conclusion_pending(tmp_path):
    result = analyze_runs(
        [dict(model_id="M1", state="FAILED", reason="ENTRY_CONSTRUCTOR_FAILURE")],
        tmp_path / "failed-analysis",
    )
    selection = result["selection"]
    assert selection["selection_state"] == "NO_COMPLETE_ECONOMIC_PATH"
    assert selection["complete_validation_s0_paths"] == 0
    assert selection["conclusion"] == "经济执行未完成，候选结论待实际账本"
    assert selection["qualified_candidate"] is None
    assert selection["research_finalists"] == []


@pytest.mark.parametrize(
    "field,left,right",
    [("drawdown", "0.03", "0.04"), ("quarter", "-0.01", "-0.02"), ("fees", "10", "11")],
)
def test_fixed_numeric_tie_breakers(field, left, right):
    first, second = metric("M3", **{field: left}), metric("M2", **{field: right})
    selected = select_candidates([second, first], {"M3": "lightgbm", "M2": "ridge"})
    assert selected["ranked_models"][0] == "M3"


def test_model_complexity_then_model_id_break_exact_economic_ties():
    rows = [metric("M4"), metric("M3"), metric("M2"), metric("M1")]
    selected = select_candidates(
        rows, {"M1": "ridge", "M2": "ridge", "M3": "lightgbm", "M4": "lightgbm"}
    )
    assert selected["ranked_models"] == ["M1", "M2", "M3", "M4"]
    assert select_candidates([metric("M1", drawdown="0.10")], {})["qualified_candidate"] == "M1"


def test_test_period_keeps_prior_close_capital_and_continuous_drawdown():
    rows = [
        dict(
            session="2026-01-02",
            nav_cny="29700",
            drawdown="0.10",
            stock_exposure_fraction="0.4",
            cash_fraction="0.6",
            stop_new=True,
            halted=False,
        ),
        dict(
            session="2026-01-05",
            nav_cny="30000",
            drawdown="0.090909090909",
            stock_exposure_fraction="0.4",
            cash_fraction="0.6",
            stop_new=True,
            halted=False,
        ),
    ]
    result = period_metrics(rows, [], [], opening_nav=Decimal("33000"))
    assert result["opening_nav_cny"] == "33000"
    assert Decimal(result["net_profit_cny"]) == -3000
    assert Decimal(result["maximum_drawdown"]) == Decimal("0.10")
    assert Decimal(result["quarterly_returns"]["2026-Q1"]["return_fraction"]) < 0
    assert result["risk_stop_new_sessions"] == 2


def contribution_case():
    sessions = ["2025-01-02", "2025-01-03", "2025-01-06"]
    orders = [
        dict(
            session=sessions[0],
            order_id="b",
            instrument="SH600000",
            direction=1,
            raw_shares=200,
            factor=2.0,
            price=20,
            trade_value=2000,
            fee=5,
        ),
        dict(
            session=sessions[1],
            order_id="s1",
            instrument="SH600000",
            direction=0,
            raw_shares=100,
            factor=2.0,
            price=22,
            trade_value=1100,
            fee=5,
            minimum_holding_age=1,
        ),
        dict(
            session=sessions[2],
            order_id="s2",
            instrument="SH600000",
            direction=0,
            raw_shares=100,
            factor=2.0,
            price=18,
            trade_value=900,
            fee=5,
            minimum_holding_age=1,
        ),
    ]
    ledger = FifoLedger(sessions)
    for order in orders:
        ledger.fill(
            order["instrument"],
            order["direction"],
            order["raw_shares"],
            order["session"],
            order["factor"],
        )
    fifo = dict(
        closed=ledger.closed, right_censored=ledger.terminal(sessions[-1]), action_credits=[]
    )
    return sessions, orders, [dict(session=day, bonus_share_credits={}) for day in sessions], fifo


def test_closed_fifo_uses_raw_fill_notional_and_allocates_fees_for_partial_sales():
    sessions, orders, accounting, fifo = contribution_case()
    result = closed_contributions(sessions, orders, accounting, fifo)
    assert result["state"] == "QUANTIFIED"
    assert Decimal(result["rows"][0]["net_price_fee_pnl_cny"]) == Decimal("92.5")
    assert Decimal(result["rows"][1]["net_price_fee_pnl_cny"]) == Decimal("-107.5")
    assert Decimal(result["total_closed_price_fee_pnl_cny"]) == -15
    assert result["top_positive_batches"][0]["lot_exit_id"] == "s1:0"


def test_cash_distributions_leave_total_lot_pnl_unknown_and_bonus_is_explicitly_unquantified():
    sessions, orders, accounting, fifo = contribution_case()
    accounting[1]["cash_credit_cny"] = "80"
    result = closed_contributions(sessions, orders, accounting, fifo)
    assert result["state"] == "PARTIAL_CASH_DISTRIBUTIONS_UNALLOCATED"
    assert result["rows"][0]["total_economic_pnl_cny"] is None
    assert result["rows"][0]["net_price_fee_pnl_cny"] is not None
    fifo["action_credits"] = [{"event_id": "synthetic-bonus"}]
    result = closed_contributions(sessions, orders, accounting, fifo)
    assert result["state"] == "UNAVAILABLE" and result["total_closed_price_fee_pnl_cny"] is None


def test_actual_native_output_aggregation_does_not_reset_the_second_period(market, tmp_path):
    case = market({(f"SH60000{i}", day, "factor"): 1.0 for i in range(7) for day in range(25)})
    execute(case, name="native/S0")
    root = case.root / "native"
    # The fixture lacks the accepted-source RAW adapter, whose output boundary
    # normally verifies and publishes these integral native quantities as int.
    positions_path = root / "S0" / "positions.json"
    positions = json.loads(positions_path.read_text())
    for row in positions["positions"]:
        row["holdings"] = {
            code: integer_raw_shares(quantity, 1.0) for code, quantity in row["holdings"].items()
        }
    positions_path.write_text(json.dumps(positions))
    model = dict(
        model_id="M1",
        algorithm="ridge",
        feature_set_id="native9",
        model_fit_count=1,
        fit_seconds=1.2,
        elapsed_seconds=2.5,
        live_trading_enabled=False,
        predictions_sha256="a" * 64,
        safe_restore_predictions_match=True,
        last_fit_label_endpoint="2023-12-20",
    )
    model_path = tmp_path / "synthetic-model-result.json"
    model_path.write_text(json.dumps(model))
    names = [
        "positions.json",
        "execution-orders.json",
        "risk.json",
        "report.parquet",
        "accounting.json",
        "fifo.json",
        "decisions.json",
        "contract.json",
    ]
    accepted = dict(
        state="COMPLETED",
        model_id="M1",
        continuous_account=True,
        engine_account_initializations_per_path=1,
        live_trading_enabled=False,
        prediction_sha256=model["predictions_sha256"],
        policies=dict(
            S0=dict(
                recorder=dict(
                    artifact_sha256={name: file_hash(root / "S0" / name) for name in names}
                )
            )
        ),
    )
    accepted["result_id"] = digest(accepted)
    (root / "acceptance.json").write_text(json.dumps(accepted))
    result = analyze_runs(
        [
            dict(model_id="M1", portfolio_root=str(root), model_result_path=str(model_path)),
            dict(model_id="M2", state="FAILED", reason="SYNTHETIC_TRAINING_FAILURE"),
        ],
        tmp_path / "analysis",
        valid_start=case.sessions[1],
        valid_end=case.sessions[10],
    )
    valid = next(row for row in result["metrics"] if row["period"] == "valid")
    test = next(row for row in result["metrics"] if row["period"] == "test")
    assert valid["final_nav_cny"] == test["opening_nav_cny"]
    assert test["opening_nav_cny"] != "30000"
    assert result["runs"][1]["state"] == "FAILED"
    for name in [
        "p3_metrics.csv",
        "p3_daily.csv",
        "p3_trades.csv",
        "p3_runs.csv",
        "selection.json",
    ]:
        assert (tmp_path / "analysis" / name).is_file()
    model["last_fit_label_endpoint"] = case.sessions[1]
    model_path.write_text(json.dumps(model))
    args = [dict(model_id="M1", portfolio_root=str(root), model_result_path=str(model_path))]
    with pytest.raises(ValueError, match="FUTURE_LABEL"):
        analyze_runs(
            args,
            tmp_path / "future-rejected",
            valid_start=case.sessions[1],
            valid_end=case.sessions[10],
        )
    model["last_fit_label_endpoint"] = "2023-12-20"
    model_path.write_text(json.dumps(model))
    positions["positions"][0]["cash"] += 1
    positions_path.write_text(json.dumps(positions))
    with pytest.raises(ValueError, match="RECORDER_INPUT_PIN"):
        analyze_runs(
            args,
            tmp_path / "tamper-rejected",
            valid_start=case.sessions[1],
            valid_end=case.sessions[10],
        )
