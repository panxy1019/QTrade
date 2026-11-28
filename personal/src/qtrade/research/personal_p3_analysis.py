"""Aggregate P3 native ledgers and select bounded historical research finalists.

The native comparison reader supplies cash/holdings/NAV/fee reconciliation.
Existing FIFO attribution supplies the closed-lot linkage. This module only
summarizes those records and applies the predeclared validation ranking.
"""

from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import require
from qtrade.research.personal_execution_attribution import fifo_tables
from qtrade.research.personal_native_comparison import FILES, _pin, _segment
from qtrade.research.personal_p3_execution import path_metrics
from qtrade.research.qlib_core.contract import read_json, write_once

SCHEMA = "qtrade.personal-p3-analysis.v1"
ZERO = Decimal(0)
CAPITAL = Decimal("30000")
MODEL_IDS = {"M1", "M2", "M3", "M4"}


def _decimal(value: Any) -> Decimal:
    result = Decimal(str(value))
    require(result.is_finite(), "P3_ANALYSIS_FINITE_NUMBER")
    return result


def period_metrics(
    rows: list[dict[str, Any]],
    orders: list[dict[str, Any]],
    closed: list[dict[str, Any]],
    *,
    opening_nav: Decimal,
) -> dict[str, Any]:
    """Retain the actual opening capital and investment drawdown state of a slice."""
    require(bool(rows) and opening_nav > 0, "P3_ANALYSIS_PERIOD")
    days = {row["session"] for row in rows}
    fills = [order for order in orders if order["session"] in days]
    exits = [lot for lot in closed if lot["exit_session"] in days]
    monthly: dict[str, dict] = {}
    quarterly: dict[str, dict] = {}
    previous = opening_nav
    for row in rows:
        nav = _decimal(row["nav_cny"])
        month = row["session"][:7]
        quarter = row["session"][:4] + "-Q" + str((int(row["session"][5:7]) - 1) // 3 + 1)
        for groups, key in ((monthly, month), (quarterly, quarter)):
            groups.setdefault(key, {"opening_nav_cny": str(previous)})
            groups[key].update(
                closing_nav_cny=str(nav),
                return_fraction=str(nav / _decimal(groups[key]["opening_nav_cny"]) - 1),
            )
        previous = nav
    shares = sum(lot["raw_shares"] for lot in exits)
    return dict(
        first_session=rows[0]["session"],
        last_session=rows[-1]["session"],
        completed_closes=len(rows),
        opening_nav_cny=str(opening_nav),
        final_nav_cny=str(previous),
        net_profit_cny=str(previous - opening_nav),
        total_return=str(previous / opening_nav - 1),
        maximum_drawdown=str(max(_decimal(row["drawdown"]) for row in rows)),
        drawdown_basis="CONTINUOUS_NATIVE_HIGH_WATER_RETAINED",
        transaction_fees_cny=str(sum((_decimal(row["fee"]) for row in fills), ZERO)),
        slippage_cost_cny=str(
            sum((_decimal(row.get("slippage_cost_cny", 0)) for row in fills), ZERO)
        ),
        turnover_notional_cny=str(sum((_decimal(row["trade_value"]) for row in fills), ZERO)),
        mean_stock_exposure=str(
            sum((_decimal(row["stock_exposure_fraction"]) for row in rows), ZERO) / len(rows)
        ),
        mean_cash_fraction=str(
            sum((_decimal(row["cash_fraction"]) for row in rows), ZERO) / len(rows)
        ),
        fills=sum(row["raw_shares"] > 0 for row in fills),
        zero_fill_rejections=sum(row["raw_shares"] == 0 for row in fills),
        closed_fifo_batches=len(exits),
        share_weighted_closed_holding_sessions=None
        if not shares
        else sum(lot["sessions"] * lot["raw_shares"] for lot in exits) / shares,
        risk_stop_new_sessions=sum(row["stop_new"] for row in rows),
        risk_halted_sessions=sum(row["halted"] for row in rows),
        data_pause_sessions=sum(row.get("data_pause", False) for row in rows),
        monthly_returns=monthly,
        quarterly_returns=quarterly,
        worst_quarter_return=min(
            (group["return_fraction"] for group in quarterly.values()), key=Decimal
        ),
    )


def select_candidates(metrics: list[dict[str, Any]], algorithms: dict[str, str]) -> dict[str, Any]:
    """Ranking determines research resources. Qualification is a separate field."""
    valid = [
        row
        for row in metrics
        if row["period"] == "valid" and row["policy_id"] == "S0" and row["model_id"] in MODEL_IDS
    ]
    require(len({row["model_id"] for row in valid}) == len(valid), "P3_ANALYSIS_DUPLICATE_S0_MODEL")
    ranked = sorted(
        valid,
        key=lambda row: (
            -_decimal(row["total_return"]),
            _decimal(row["maximum_drawdown"]),
            -_decimal(row["worst_quarter_return"]),
            _decimal(row["transaction_fees_cny"]),
            0 if algorithms.get(row["model_id"], "").lower() == "ridge" else 1,
            row["model_id"],
        ),
    )
    within_budget = [row for row in ranked if _decimal(row["maximum_drawdown"]) <= Decimal("0.10")]
    resource_order = within_budget + [row for row in ranked if row not in within_budget]
    finalists = [row["model_id"] for row in resource_order[:2]]
    qualified = [
        row
        for row in ranked
        if _decimal(row["maximum_drawdown"]) <= Decimal("0.10")
        and _decimal(row["net_profit_cny"]) > 0
        and row["model_id"] in finalists
    ]
    if not ranked:
        selection_state = "NO_COMPLETE_ECONOMIC_PATH"
        conclusion = "经济执行未完成，候选结论待实际账本"
    elif qualified:
        selection_state = "QUALIFIED_HISTORICAL_CANDIDATE"
        conclusion = "历史验证存在预算内费后正收益候选"
    else:
        selection_state = "NO_QUALIFIED_MAIN_CANDIDATE"
        conclusion = "本轮未找到更优候选"
    return dict(
        schema_version=SCHEMA,
        ranking_period="2025_VALIDATION_PREFIX_OF_CONTINUOUS_ACCOUNT",
        ranking_order=[
            "VALID_NET_RETURN_DESC",
            "VALID_MAX_DRAWDOWN_ASC",
            "VALID_WORST_QUARTER_RETURN_DESC",
            "VALID_FEES_ASC",
            "RIDGE_FIRST",
            "MODEL_ID_ASC",
        ],
        ranked_models=[row["model_id"] for row in ranked],
        research_finalists=finalists,
        research_finalist_roles={
            row["model_id"]: {
                "budget_ineligible": _decimal(row["maximum_drawdown"]) > Decimal("0.10"),
                "role": "WITHIN_BUDGET_RESEARCH"
                if row in within_budget
                else "BUDGET_INELIGIBLE_CONTROL",
            }
            for row in resource_order[:2]
        },
        resource_allocation="WITHIN_BUDGET_FIRST_THEN_RANKED_RESEARCH_CONTROLS_UP_TO_TWO",
        qualified_candidate=None if not qualified else qualified[0]["model_id"],
        first_round_candidate_provisional=True,
        final_candidate_requires="QUARTERLY_AND_COST_STRESS_EVIDENCE_THEN_ROOT_DECISION",
        qualified_candidate_scope="HISTORICAL_VALIDATION_RESEARCH_CANDIDATE",
        selection_state=selection_state,
        conclusion=conclusion,
        complete_validation_s0_paths=len(ranked),
        budget_breached_models=[
            row["model_id"] for row in ranked if _decimal(row["maximum_drawdown"]) > Decimal("0.10")
        ],
        rolling_control_models=["M1"] if finalists and "M1" not in finalists else [],
        next_stage_policy_ids=["S0", "S1", "S2"],
        paper_control_continues=True,
        profit_certified=False,
        history_previously_observed=True,
        live_trading_enabled=False,
        broker_orders_enabled=False,
    )


def closed_contributions(
    sessions: list[str],
    orders: list[dict[str, Any]],
    accounting: list[dict[str, Any]],
    fifo: dict[str, Any],
) -> dict[str, Any]:
    """Use actual fill turnover for allocated cost, including adjusted-share paths."""
    if fifo.get("action_credits") or any(row.get("bonus_share_credits") for row in accounting):
        return dict(
            state="UNAVAILABLE",
            reason="BONUS_SOURCE_LOT_COST_ALLOCATION_REQUIRED",
            rows=[],
            top_positive_batches=[],
            total_closed_price_fee_pnl_cny=None,
        )
    if any(
        lot.get("exit_reason") == "FINAL_CASH_CANCELLATION_NOT_EXCHANGE_SALE"
        for lot in fifo["closed"]
    ):
        return dict(
            state="UNAVAILABLE",
            reason="FINAL_SETTLEMENT_LOT_ALLOCATION_REQUIRED",
            rows=[],
            top_positive_batches=[],
            total_closed_price_fee_pnl_cny=None,
        )
    normalized_accounting = [
        {**row, "bonus_share_credits": row.get("bonus_share_credits", {})} for row in accounting
    ]
    _, exits = fifo_tables(sessions, orders, normalized_accounting, fifo)
    entry_fills: dict[tuple[str, str], list[dict]] = {}
    by_id = {order["order_id"]: order for order in orders}
    for order in orders:
        if order["direction"] == 1 and order["raw_shares"]:
            entry_fills.setdefault((order["instrument"], order["session"]), []).append(order)
    distributions_unallocated = any(
        _decimal(row.get("cash_credit_cny", 0)) != 0
        or _decimal(row.get("settlement_cash_credit_cny", 0)) != 0
        or _decimal(row.get("dividend_receivable_cny", 0)) != 0
        or _decimal(row.get("settlement_receivable_cny", 0)) != 0
        for row in accounting
    )
    result = []
    for lot in exits:
        entry = entry_fills.get((lot["instrument"], lot["entry_session"]), [])
        row = {
            key: lot[key]
            for key in (
                "lot_exit_id",
                "instrument",
                "entry_session",
                "exit_session",
                "raw_shares",
                "sessions",
            )
        }
        if len(entry) != 1:
            result.append(
                {
                    **row,
                    "state": "UNAVAILABLE",
                    "net_price_fee_pnl_cny": None,
                    "total_economic_pnl_cny": None,
                    "reason": "ENTRY_FILL_ALLOCATION_UNKNOWN",
                }
            )
            continue
        buy, sell = entry[0], by_id[lot["order_id"]]
        bought_fraction = Decimal(lot["raw_shares"]) / buy["raw_shares"]
        sold_fraction = Decimal(lot["raw_shares"]) / sell["raw_shares"]
        cost = _decimal(buy["trade_value"]) * bought_fraction
        proceeds = _decimal(sell["trade_value"]) * sold_fraction
        fees = _decimal(buy["fee"]) * bought_fraction + _decimal(sell["fee"]) * sold_fraction
        pnl = proceeds - cost - fees
        result.append(
            {
                **row,
                "state": "PRICE_AND_FEES_QUANTIFIED",
                "entry_cost_cny": str(cost),
                "exit_proceeds_cny": str(proceeds),
                "allocated_transaction_fees_cny": str(fees),
                "net_price_fee_pnl_cny": str(pnl),
                "total_economic_pnl_cny": None if distributions_unallocated else str(pnl),
                "distribution_allocation": "UNAVAILABLE"
                if distributions_unallocated
                else "NO_CASH_CREDITS",
                "slippage_already_in_execution_prices": True,
            }
        )
    quantified = [row for row in result if row["net_price_fee_pnl_cny"] is not None]
    top = sorted(
        quantified, key=lambda row: (-_decimal(row["net_price_fee_pnl_cny"]), row["lot_exit_id"])
    )[:5]
    return dict(
        state="PARTIAL_CASH_DISTRIBUTIONS_UNALLOCATED"
        if distributions_unallocated
        else "QUANTIFIED",
        rows=result,
        top_positive_batches=[row for row in top if _decimal(row["net_price_fee_pnl_cny"]) > 0],
        quantified_closed_price_fee_subtotal_cny=str(
            sum((_decimal(row["net_price_fee_pnl_cny"]) for row in quantified), ZERO)
        ),
        total_closed_price_fee_pnl_cny=str(
            sum((_decimal(row["net_price_fee_pnl_cny"]) for row in quantified), ZERO)
        )
        if len(quantified) == len(result)
        else None,
        complete_economic_pnl_available=not distributions_unallocated
        and len(quantified) == len(result),
        limitation=(
            "Cash-distribution receipts are aggregated by account. "
            "Individual-lot cash distributions remain unallocated."
        )
        if distributions_unallocated
        else None,
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import json

    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(
            {
                key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                if isinstance(value, (dict, list))
                else value
                for key, value in row.items()
            }
            for row in rows
        )


def analyze_runs(
    runs: list[dict[str, Any]],
    output: Path,
    *,
    valid_start: str = "2025-01-02",
    valid_end: str = "2025-12-31",
) -> dict[str, Any]:
    """Read completed execution outputs without invoking models or market audits."""
    require(bool(runs) and not output.exists(), "P3_ANALYSIS_FRESH_OUTPUT_AND_RUNS")
    metrics, daily, trades, run_rows, contributions = [], [], [], [], {}
    algorithms, pins, seen, economic_contracts = {}, {}, set(), {}
    common_sessions = None
    for item in runs:
        model_id = item["model_id"]
        if item.get("state", "COMPLETED") != "COMPLETED":
            run_rows.append(
                dict(
                    model_id=model_id,
                    state=item["state"],
                    reason=item.get("reason"),
                    model_fit_count=item.get("model_fit_count"),
                    algorithm=item.get("algorithm"),
                    model_result_path=item.get("model_result_path"),
                    portfolio_root=item.get("portfolio_root"),
                )
            )
            continue
        model_path = Path(item["model_result_path"])
        model = read_json(model_path)
        pins[str(model_path.resolve())] = file_hash(model_path)
        require(
            model.get("model_id") == model_id and model.get("live_trading_enabled") is False,
            "P3_ANALYSIS_MODEL_IDENTITY",
        )
        if "training_id" in model:
            require(
                model["training_id"]
                == digest({key: value for key, value in model.items() if key != "training_id"}),
                "P3_ANALYSIS_TRAINING_ID",
            )
        algorithms[model_id] = model.get("algorithm", "unknown")
        run_row = dict(
            model_id=model_id,
            algorithm=algorithms[model_id],
            feature_set_id=model.get("feature_set_id"),
            model_fit_count=model.get("model_fit_count"),
            fit_seconds=model.get("fit_seconds"),
            elapsed_seconds=model.get("elapsed_seconds"),
            training_id=model.get("training_id"),
            fit_rows=model.get("fit_rows"),
            prediction_rows=model.get("prediction_rows"),
            feature_missing=model.get("feature_missing"),
            feature_preparation_id=model.get("feature_preparation_id"),
            configuration=model.get("configuration"),
            state=item.get("state", "COMPLETED"),
            reason=item.get("reason"),
            portfolio_root=item.get("portfolio_root"),
        )
        run_rows.append(run_row)
        if run_row["state"] != "COMPLETED":
            continue
        root = Path(item["portfolio_root"])
        accepted = read_json(root / "acceptance.json")
        pins[str((root / "acceptance.json").resolve())] = file_hash(root / "acceptance.json")
        require(
            accepted["result_id"]
            == digest({key: value for key, value in accepted.items() if key != "result_id"})
            and accepted["state"] == "COMPLETED"
            and accepted["model_id"] == model_id
            and accepted["continuous_account"] is True
            and accepted["engine_account_initializations_per_path"] == 1
            and accepted["live_trading_enabled"] is False
            and accepted["prediction_sha256"] == model["predictions_sha256"],
            "P3_ANALYSIS_EXECUTION_MODEL_BINDING",
        )
        for policy_id, detail in accepted["policies"].items():
            require((model_id, policy_id) not in seen, "P3_ANALYSIS_DUPLICATE_MODEL_POLICY")
            seen.add((model_id, policy_id))
            path = root / policy_id
            recorder_pins = detail["recorder"]["artifact_sha256"]
            for name in (*FILES, "fifo.json", "decisions.json", "contract.json"):
                require(
                    file_hash(path / name) == recorder_pins[name], "P3_ANALYSIS_RECORDER_INPUT_PIN"
                )
                pins[str((path / name).resolve())] = recorder_pins[name]
            contract = read_json(path / "contract.json")
            first_decision = read_json(path / "decisions.json")["decisions"][0]
            economic_identity = {
                key: contract[key]
                for key in (
                    "fees",
                    "risk",
                    "topk",
                    "max_positive_positions",
                    "rebalance_sessions",
                    "initial_cash_cny",
                    "normal_min_holding_sessions",
                    "normal_max_holding_sessions",
                    "max_buy_gap_fraction",
                    "data_pause_policy",
                )
            }
            economic_identity["policy"] = first_decision["p3_policy"]
            economic_contracts.setdefault(policy_id, economic_identity)
            require(
                economic_contracts[policy_id] == economic_identity,
                "P3_ANALYSIS_COMMON_ECONOMIC_CONTRACT",
            )
            checked = _segment(
                root,
                policy_id,
                {policy_id + "/" + name: _pin(path / name) for name in FILES},
                role="parent",
            )
            snapshots = read_json(path / "positions.json")["positions"]
            risks = read_json(path / "risk.json")["observations"]
            sessions = [row["session"] for row in checked["rows"]]
            require(
                sessions[0] == valid_start and sessions[-1] > valid_end,
                "P3_ANALYSIS_CONTINUOUS_VALIDATION_PREFIX",
            )
            if common_sessions is None:
                common_sessions = sessions
            require(sessions == common_sessions, "P3_ANALYSIS_COMMON_EXECUTION_SESSIONS")
            require(
                model.get("safe_restore_predictions_match") is True
                and model["last_fit_label_endpoint"] < sessions[0],
                "P3_ANALYSIS_FUTURE_LABEL_OR_MODEL",
            )
            for row, snapshot, risk in zip(checked["rows"], snapshots, risks, strict=True):
                row["stock_exposure_fraction"] = str(
                    (
                        _decimal(row["market_value_cny"])
                        + _decimal(snapshot.get("bonus_receivable_value_cny", 0))
                    )
                    / _decimal(row["nav_cny"])
                )
                row["data_pause"] = risk.get("data_pause", False)
                daily.append(
                    dict(
                        model_id=model_id,
                        policy_id=policy_id,
                        **{
                            key: value
                            for key, value in row.items()
                            if key not in {"holdings", "pending_share_rights"}
                        },
                    )
                )
            orders = read_json(path / "execution-orders.json")["orders"]
            fifo = read_json(path / "fifo.json")
            accounting = read_json(path / "accounting.json")["daily"]
            for order in orders:
                trades.append(dict(model_id=model_id, policy_id=policy_id, **order))
            contribution = closed_contributions(sessions, orders, accounting, fifo)
            contributions[model_id + ":" + policy_id] = contribution
            for period, subset in (
                ("continuous", checked["rows"]),
                ("valid", [row for row in checked["rows"] if row["session"] <= valid_end]),
                ("test", [row for row in checked["rows"] if row["session"] > valid_end]),
            ):
                opening = (
                    CAPITAL
                    if period != "test"
                    else _decimal(
                        next(
                            row["nav_cny"]
                            for row in reversed(checked["rows"])
                            if row["session"] <= valid_end
                        )
                    )
                )
                summary = period_metrics(subset, orders, fifo["closed"], opening_nav=opening)
                if period == "continuous":
                    summary.update(path_metrics(path, checked))
                metrics.append(
                    dict(
                        model_id=model_id,
                        policy_id=policy_id,
                        period=period,
                        algorithm=algorithms[model_id],
                        feature_set_id=model.get("feature_set_id"),
                        **summary,
                    )
                )
    selection = select_candidates(metrics, algorithms)
    require(
        all(file_hash(Path(path)) == pin for path, pin in pins.items()), "P3_ANALYSIS_INPUT_CHANGED"
    )
    output.mkdir(parents=True)
    for filename, rows in (
        ("p3_metrics.csv", metrics),
        ("p3_daily.csv", daily),
        ("p3_trades.csv", trades),
        ("p3_runs.csv", run_rows),
    ):
        _write_csv(output / filename, rows)
    write_once(output / "closed-fifo-contributions.json", contributions)
    selection.update(valid_start=valid_start, valid_end=valid_end)
    write_once(output / "selection.json", selection)
    result = dict(
        schema_version=SCHEMA,
        state="COMPLETED",
        selection=selection,
        runs=run_rows,
        metrics=metrics,
        input_sha256=pins,
        source_sha256={str(Path(__file__).resolve()): file_hash(Path(__file__))},
        closed_contributions="closed-fifo-contributions.json",
        live_trading_enabled=False,
    )
    result["analysis_id"] = digest(result)
    write_once(output / "result.json", result)
    return result
