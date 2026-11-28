"""Read-only execution attribution of persisted personal native accounts.

The native comparison reader provides Decimal cash/NAV/share reconciliation.
The original FIFO ledger provides age and partial-sale allocation. No model,
portfolio execution, gateway, or inferred historical order is created here.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

from qtrade.research.personal.exchange import FifoLedger
from qtrade.research.personal.fees import FeeBand, FeeSchedule, require
from qtrade.research.personal_native_comparison import (
    FEE_COMPONENTS,
    FILES,
    INITIAL_CASH,
    MONEY_TOLERANCE,
    SEGMENTS,
    _close,
    _decimal,
    _json,
    _pin,
    _segment,
)

SCHEMA = "qtrade.personal-execution-attribution.v1"
DETAIL_FILES = (
    "decisions.json",
    "fifo.json",
    "summary.json",
    "action-transitions.json",
    "valuation-audit.json",
    "source-control-audit.json",
)
EARLY_EXCLUSIONS = {
    "REGULATORY_RISK_NEW_BUY",
    "FINAL_CASH_CANCELLED_SECURITY",
    "MAINBOARD_ASOF_PERMISSION",
    "THEME_ASOF_UNKNOWN",
}
# Strategy stage order, followed by the exchange's recorded rejection.
REASON_ORDER = (
    "REGULATORY_RISK_NEW_BUY",
    "FINAL_CASH_CANCELLED_SECURITY",
    "MAINBOARD_ASOF_PERMISSION",
    "THEME_ASOF_UNKNOWN",
    "VALUATION_DATA_STOP",
    "RISK_STOP",
    "UNKNOWN_STOP",
    "HELD_OR_RESERVED_NAME_LIMIT",
    "MAX_FIVE_HELD_OR_RESERVED_NAMES",
    "PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE",
    "NATIVE_TRADABILITY_BLOCK",
    "CASH_LOT_CAPACITY_OR_T_PLUS_ONE",
)
EXIT_REASONS = {
    "RANK_REPLACEMENT": "RANK_REPLACEMENT",
    "NORMAL_MAX_HOLDING_AGE": "HOLDING_EXPIRY",
    "RISK": "RISK_EXIT",
    "FINAL_CASH_CANCELLATION_NOT_EXCHANGE_SALE": "CORPORATE_ACTION",
}


def primary_reason(reasons: list[str], *, fallback: str = "UNKNOWN") -> tuple[str, list[str]]:
    """Return one mutually exclusive cause and retain every recorded cause."""
    unique = list(dict.fromkeys(reason for reason in reasons if reason))
    ordered = [reason for reason in REASON_ORDER if reason in unique]
    ordered.extend(reason for reason in unique if reason not in ordered)
    return (ordered[0] if ordered else fallback), ordered


def stop_kind(risk: dict[str, Any], policy: dict[str, Any]) -> str:
    reason = str(risk.get("reason") or "")
    if "STALE" in reason or "VALUATION" in reason:
        return "VALUATION_DATA_STOP"
    threshold = policy.get("stop_new_drawdown")
    if risk.get("halted") or (
        threshold is not None and _decimal(risk["drawdown"]) >= _decimal(threshold)
    ):
        return "RISK_STOP"
    return "UNKNOWN_STOP"


def account_bridge(
    previous: dict[str, Any],
    snapshot: dict[str, Any],
    accounting: dict[str, Any],
    orders: list[dict[str, Any]],
) -> dict[str, Any]:
    buys = sum((_decimal(o["trade_value"]) for o in orders if o["direction"] == 1), Decimal(0))
    sells = sum((_decimal(o["trade_value"]) for o in orders if o["direction"] == 0), Decimal(0))
    fees = {
        key: sum((_decimal(o["fee_components"][key]) for o in orders), Decimal(0))
        for key in FEE_COMPONENTS
    }
    credits = _decimal(accounting["cash_credit_cny"])
    settlements = _decimal(accounting["settlement_cash_credit_cny"])
    cash_begin = _decimal(previous["cash"])
    cash_end = cash_begin + credits + settlements + sells - buys - fees["total"]
    _close(cash_end, snapshot["cash"])
    receivables = sum(
        (
            _decimal(snapshot[key])
            for key in (
                "bonus_receivable_value_cny",
                "dividend_receivable_cny",
                "settlement_receivable_cny",
            )
        ),
        Decimal(0),
    )
    nav_end = cash_end + _decimal(snapshot["market_value"]) + receivables
    _close(nav_end, snapshot["net_asset_value"])
    market_change = _decimal(snapshot["market_value"]) - _decimal(previous["market_value"])
    receivable_change = receivables - _decimal(previous["receivables"])
    asset_revaluation = market_change - buys + sells + receivable_change + credits + settlements
    nav_begin = _decimal(previous["nav"])
    _close(nav_begin + asset_revaluation - fees["total"], nav_end)
    return dict(
        cash_begin=cash_begin,
        cash_end=cash_end,
        cash_dividend_credit=credits,
        cash_settlement_credit=settlements,
        buy_notional=buys,
        sell_notional=sells,
        **{key + "_fee": amount for key, amount in fees.items()},
        market_value_begin=_decimal(previous["market_value"]),
        market_value_end=_decimal(snapshot["market_value"]),
        receivables_begin=_decimal(previous["receivables"]),
        receivables_end=receivables,
        nav_begin=nav_begin,
        nav_end=nav_end,
        asset_revaluation_including_actions=asset_revaluation,
        cash_reconcile_diff=cash_end - _decimal(snapshot["cash"]),
        nav_reconcile_diff=nav_end - _decimal(snapshot["net_asset_value"]),
        attribution_level="REPLAYED",
        source_status="OBSERVED",
    )


def fifo_tables(
    sessions: list[str],
    orders: list[dict[str, Any]],
    accounting: list[dict[str, Any]],
    recorded: dict[str, Any],
) -> tuple[list, list]:
    """Reapply actual fills with the existing FIFO rules and match recorded lots."""
    require(
        not recorded.get("action_credits")
        and all(not row["bonus_share_credits"] for row in accounting),
        "ATTRIBUTION_BONUS_LOT_SOURCE_TERMS_REQUIRED",
    )
    ledger = FifoLedger(sessions)
    by_session = defaultdict(list)
    for order in orders:
        by_session[order["session"]].append(order)
    details, exits = [], []
    origins: dict[int, dict[str, Any]] = {}
    for session in sessions:
        sold = Counter()
        for order in by_session[session]:
            quantity = order["raw_shares"]
            if not quantity:
                continue
            before = len(ledger.closed)
            ledger.fill(
                order["instrument"],
                order["direction"],
                quantity,
                session,
                float(order["factor"]),
                minimum_age=order.get("minimum_holding_age") or 1,
            )
            if order["direction"] == 1:
                lot = ledger.lots[order["instrument"]][-1]
                origins[id(lot)] = dict(
                    order_id=order["order_id"],
                    price=order["price"],
                    original_shares=quantity,
                    entry_fee=order["fee"],
                )
            else:
                for offset, closed in enumerate(ledger.closed[before:]):
                    sold[(closed["instrument"], closed["entry_session"])] += closed["raw_shares"]
                    exits.append(
                        dict(
                            lot_exit_id=order["order_id"] + ":" + str(offset),
                            order_id=order["order_id"],
                            **closed,
                            intended_exit_reason=order.get("exit_reason"),
                            exit_reason=EXIT_REASONS.get(order.get("exit_reason"), "UNKNOWN"),
                            attribution_level="REPLAYED",
                            source_status="OBSERVED",
                        )
                    )
        for code in sorted(ledger.names()):
            for lot in ledger.lots[code]:
                origin = origins[id(lot)]
                age = ledger.offsets[session] - ledger.offsets[lot.entry_session]
                details.append(
                    dict(
                        session=session,
                        instrument=code,
                        lot_id=origin["order_id"],
                        open_date=lot.entry_session,
                        age_sessions=age,
                        raw_shares=lot.quantity,
                        qty_available=lot.quantity if age >= 1 else 0,
                        qty_frozen=lot.quantity if age == 0 else 0,
                        qty_sold_same_entry_session=sold[(code, lot.entry_session)],
                        cost_basis=_decimal(origin["price"]) * lot.quantity,
                        allocated_entry_fee=_decimal(origin["entry_fee"])
                        * lot.quantity
                        / origin["original_shares"],
                        expiry_overdue_sessions=max(age - 20, 0),
                        attribution_level="REPLAYED",
                        source_status="OBSERVED",
                    )
                )
    require(ledger.closed == recorded["closed"], "ATTRIBUTION_FIFO_CLOSED_MISMATCH")
    require(
        ledger.terminal(sessions[-1]) == recorded["right_censored"],
        "ATTRIBUTION_FIFO_TERMINAL_MISMATCH",
    )
    return details, exits


def _write_table(output: Path, name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    import pandas as pd

    fields = list(dict.fromkeys(key for row in rows for key in row))
    serialized = [
        {
            key: (
                json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
                if isinstance(value, (list, dict))
                else str(value)
                if isinstance(value, Decimal)
                else value
            )
            for key, value in row.items()
        }
        for row in rows
    ]
    with (output / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(serialized)
    pd.DataFrame(serialized, columns=fields).to_parquet(output / (name + ".parquet"), index=False)
    return dict(rows=len(rows), columns=fields)


def _ranked(decision: dict[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    ranked = decision.get("regulatory_ranked_mainboard_candidates", [])
    removed = {
        row.get("instrument") for row in decision["exclusions"] if row["reason"] in EARLY_EXCLUSIONS
    }
    eligible = [code for code in ranked if code not in removed]
    return (
        {code: i + 1 for i, code in enumerate(ranked)},
        {code: i + 1 for i, code in enumerate(eligible)},
    )


def _segment_tables(
    run_id: str, segment: str, documents: dict[str, Any], reconciled: dict[str, Any]
) -> tuple[dict[str, list], dict[str, Any]]:
    positions = documents["positions.json"]["positions"]
    decisions = documents["decisions.json"]["decisions"]
    risks = documents["risk.json"]["observations"]
    orders = documents["execution-orders.json"]["orders"]
    accounting = documents["accounting.json"]["daily"]
    contract = documents["contract.json"]
    sessions = [row["session"] for row in positions]
    require([row["session"] for row in decisions] == sessions, "ATTRIBUTION_DECISION_GRID")
    require(
        contract["live_trading_enabled"] is False and contract["initial_cash_cny"] == "30000",
        "ATTRIBUTION_RESEARCH_CONTRACT",
    )
    if "contract_id" in contract:
        require(
            all(row.get("contract_id") == contract["contract_id"] for row in decisions),
            "ATTRIBUTION_DECISION_CONTRACT_BINDING",
        )
        summary = documents["summary.json"]
        require(
            summary.get("contract_id") == contract["contract_id"]
            and summary["orders"] == len(orders),
            "ATTRIBUTION_SUMMARY_BINDING",
        )
        _close(summary["final_nav"], reconciled["summary"]["final_nav_cny"])
        _close(summary["fees_cny"], reconciled["summary"]["transaction_fees_cny"])
        for name, key in (
            ("valuation-audit.json", "days"),
            ("action-transitions.json", "transitions"),
            ("source-control-audit.json", "sessions"),
        ):
            require(
                [row["session"] for row in documents[name][key]] == sessions,
                "ATTRIBUTION_DETAIL_GRID",
            )
    fee_fields = dict(contract["fees"])
    fee_fields["bands"] = tuple(FeeBand(**band) for band in fee_fields["bands"])
    schedule = FeeSchedule(**fee_fields)
    by_session = defaultdict(list)
    for order in orders:
        expected = schedule.calculate(
            str(order["trade_value"]), order["direction"], order["session"]
        )
        require(
            expected == {key: _decimal(amount) for key, amount in order["fee_components"].items()},
            "ATTRIBUTION_FEE_SCHEDULE_MISMATCH",
        )
        by_session[order["session"]].append(order)
    lots, exits = fifo_tables(sessions, orders, accounting, documents["fifo.json"])
    tables = dict(
        candidate_decisions=[],
        order_audit=[],
        position_lots=lots,
        lot_exits=exits,
        daily_account_bridge=[],
        daily_state_events=[],
        daily_reasons_summary=[],
        daily_funnel=[],
        daily_held_constraints=[],
        stop_period_summary=[],
        buffer_opportunities=[],
    )
    previous = dict(cash=INITIAL_CASH, market_value=0, receivables=0, nav=INITIAL_CASH)
    previous_risk = dict(stop_new=False, halted=False, drawdown="0", reason=None)
    previous_accepts = True
    stop_at = next((row["session"] for row in risks if row["stop_new"]), None)
    stop_type = next((stop_kind(row, contract["risk"]) for row in risks if row["stop_new"]), None)
    source_days = {
        row["session"]: row for row in documents["source-control-audit.json"]["sessions"]
    }
    period_rows = defaultdict(list)
    ages_by_session = defaultdict(list)
    for lot in lots:
        ages_by_session[(lot["session"], lot["instrument"])].append(lot["age_sessions"])
    failed_exit: dict[str, dict[str, Any]] = {}
    for index, (snapshot, decision, risk, ledger, verified) in enumerate(
        zip(positions, decisions, risks, accounting, reconciled["rows"], strict=True)
    ):
        session = snapshot["session"]
        daily_orders = by_session[session]
        for order in daily_orders:
            if order["direction"] == 0 and not order["raw_shares"]:
                failed_exit.setdefault(
                    order["instrument"],
                    dict(
                        first_session=session,
                        first_offset=index,
                    ),
                )
                failed_exit[order["instrument"]]["latest_reason"] = order["rejection"]
        for code in list(failed_exit):
            if code not in snapshot["holdings"]:
                failed_exit.pop(code)
        for code, quantity in snapshot["holdings"].items():
            failure = failed_exit.get(code, {})
            ages = ages_by_session[(session, code)]
            tables["daily_held_constraints"].append(
                dict(
                    session=session,
                    instrument=code,
                    raw_shares=quantity,
                    minimum_lot_age=min(ages),
                    maximum_lot_age=max(ages),
                    normal_expiry_due_at_decision=decision["normal_max_exit_due_raw"].get(code, 0),
                    first_failed_exit_session=failure.get("first_session"),
                    latest_failed_exit_reason=failure.get("latest_reason"),
                    failed_exit_occupied=bool(failure),
                    occupied_sessions_since_failed_exit=index - failure["first_offset"] + 1
                    if failure
                    else 0,
                    attribution_level="REPLAYED",
                    source_status="OBSERVED",
                )
            )
        require(
            set(decision["orders"]) == {row["order_id"] for row in daily_orders},
            "ATTRIBUTION_DECISION_ORDER_LINK",
        )
        bridge = account_bridge(previous, snapshot, ledger, daily_orders)
        bridge.update(
            session=session,
            cash_fraction=verified["cash_fraction"],
            positive_names=verified["positive_names"],
            close_stop_new=risk["stop_new"],
            decision_accepts_new=decision["risk_accepts_new"],
            close_drawdown=risk["drawdown"],
            high_water=risk["high_water"],
        )
        tables["daily_account_bridge"].append(bridge)
        active_risk = risk if risk.get("reason") else previous_risk
        active_type = stop_type or stop_kind(active_risk, contract["risk"])
        if risk["stop_new"] and not previous_risk["stop_new"]:
            tables["daily_state_events"].append(
                dict(
                    session=session,
                    event_id=session + ":CLOSE_STOP",
                    event_type=stop_kind(risk, contract["risk"]),
                    observation_phase="RECORDED_CLOSE",
                    effective_at=(
                        session
                        if not decision["risk_accepts_new"]
                        else sessions[index + 1]
                        if index + 1 < len(sessions)
                        else None
                    ),
                    state_before=False,
                    state_after=True,
                    trigger=risk["reason"],
                    high_water=risk["high_water"],
                    nav=risk["nav"],
                    drawdown=risk["drawdown"],
                    stop_threshold=contract["risk"]["stop_new_drawdown"],
                    first_seen_at=None,
                    first_seen_status="UNAVAILABLE",
                    human_recovery_required=True,
                    recovery_observed=False,
                    affected_holdings=decision["held_names"],
                    source_checks=source_days.get(session, {}).get("checks", []),
                    attribution_level="OBSERVED",
                    source_ref="risk.json;source-control-audit.json",
                )
            )
        if previous_accepts and not decision["risk_accepts_new"]:
            tables["daily_state_events"].append(
                dict(
                    session=session,
                    event_id=session + ":DECISION_STOP",
                    event_type=active_type,
                    observation_phase="RECORDED_DECISION",
                    effective_at=session,
                    state_before=True,
                    state_after=False,
                    trigger=active_risk.get("reason"),
                    high_water=active_risk.get("high_water"),
                    nav=active_risk.get("nav"),
                    drawdown=active_risk["drawdown"],
                    stop_threshold=contract["risk"]["stop_new_drawdown"],
                    first_seen_at=None,
                    first_seen_status="UNAVAILABLE",
                    human_recovery_required=True,
                    recovery_observed=False,
                    affected_holdings=decision["held_names"],
                    source_checks=source_days.get(session, {}).get("checks", []),
                    attribution_level="OBSERVED",
                    source_ref="decisions.json;prior/current risk.json",
                )
            )
        require(
            previous_accepts or not decision["risk_accepts_new"], "ATTRIBUTION_UNRECORDED_RECOVERY"
        )
        pre_rank, eligible_rank = _ranked(decision)
        selected = set(decision.get("score_selected_before_affordability", []))
        if pre_rank and "topk" in contract:
            require(
                {code for code, rank in eligible_rank.items() if rank <= contract["topk"]}
                == selected,
                "ATTRIBUTION_RECORDED_TARGET_RANK_MISMATCH",
            )
        held = set(decision["held_names"])
        excluded = defaultdict(list)
        for row in decision["exclusions"]:
            excluded[row.get("instrument")].append(row["reason"])
        order_by_code = defaultdict(list)
        for row in daily_orders:
            order_by_code[row["instrument"]].append(row)
            reasons = [row.get("rejection")]
            reason, all_reasons = primary_reason(
                reasons,
                fallback=(
                    "PARTIAL_FILL"
                    if 0 < row["raw_shares"] < row["requested_raw_shares"]
                    else "FILLED"
                    if row["raw_shares"]
                    else "UNKNOWN"
                ),
            )
            tables["order_audit"].append(
                dict(
                    session=session,
                    order_id=row["order_id"],
                    parent_intent_id=row["order_id"],
                    instrument=row["instrument"],
                    side="BUY" if row["direction"] else "SELL",
                    proposed_shares=row["requested_raw_shares"],
                    fill_shares=row["raw_shares"],
                    unfilled_shares=row["requested_raw_shares"] - row["raw_shares"],
                    fill_price=_decimal(row["price"]) if row["price"] is not None else None,
                    filled_notional=_decimal(row["trade_value"]),
                    commission=row["fee_components"]["commission"],
                    regulatory_fee=row["fee_components"]["regulatory"],
                    transfer_fee=row["fee_components"]["transfer"],
                    stamp_fee=row["fee_components"]["stamp"],
                    total_fee=_decimal(row["fee"]),
                    cash_after=_decimal(row["cash_after"]),
                    lot_size=100,
                    primary_reason=reason,
                    all_reasons=all_reasons,
                    intended_exit_reason=row.get("exit_reason"),
                    exit_reason=EXIT_REASONS.get(row.get("exit_reason"), "UNKNOWN")
                    if not row["direction"]
                    else None,
                    minimum_holding_age=row.get("minimum_holding_age"),
                    nominal_commission=(_decimal(row["trade_value"]) * Decimal("0.0005")).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    ),
                    minimum_commission_increment=max(
                        _decimal(row["fee_components"]["commission"])
                        - (_decimal(row["trade_value"]) * Decimal("0.0005")).quantize(
                            Decimal("0.01"), rounding=ROUND_HALF_UP
                        ),
                        Decimal(0),
                    ),
                    attribution_level="OBSERVED",
                    planning_amount_status="UNAVAILABLE",
                    source_ref="execution-orders.json#" + row["order_id"],
                )
            )
            if row["direction"] == 0 and row.get("exit_reason") == "RANK_REPLACEMENT":
                rank = eligible_rank.get(row["instrument"])
                tables["buffer_opportunities"].append(
                    dict(
                        session=session,
                        order_id=row["order_id"],
                        instrument=row["instrument"],
                        eligible_rank=rank,
                        original_exit_reason=row["exit_reason"],
                        expiry_also_due=row["instrument"] in decision["normal_max_exit_due_raw"],
                        buffer_5_to_8_optional=(
                            rank is not None
                            and 5 < rank <= 8
                            and row["instrument"] not in decision["normal_max_exit_due_raw"]
                        ),
                        fill_shares=row["raw_shares"],
                        attribution_level="REPLAYED",
                    )
                )
        candidate_rows = []
        for code in sorted(set(pre_rank) | held | selected | (set(excluded) - {None})):
            relevant_orders = order_by_code[code]
            reasons = list(excluded[code])
            if code in selected - held and not decision["risk_accepts_new"]:
                reasons.append(active_type)
            reasons.extend(row["rejection"] for row in relevant_orders if row.get("rejection"))
            fallback = (
                "ORDER_SUBMITTED"
                if relevant_orders
                else "HELD"
                if code in held
                else "OUTSIDE_TOPK"
                if code not in selected
                else "UNKNOWN"
            )
            reason, all_reasons = primary_reason(reasons, fallback=fallback)
            decision_ages = (
                [age + 1 for age in ages_by_session[(sessions[index - 1], code)]] if index else []
            )
            candidate_rows.append(
                dict(
                    session=session,
                    signal_session=decision["signal_session"],
                    instrument=code,
                    pre_rank=pre_rank.get(code),
                    eligible_rank=eligible_rank.get(code),
                    original_target=code in selected,
                    held_at_decision=code in held,
                    rebalance=decision["rebalance"],
                    decision_accepts_new=decision["risk_accepts_new"],
                    slot_occupied=code in held,
                    minimum_held_lot_age=min(decision_ages) if decision_ages else None,
                    maximum_held_lot_age=max(decision_ages) if decision_ages else None,
                    normal_expiry_due_raw=decision["normal_max_exit_due_raw"].get(code, 0),
                    available_cash=decision.get("prior_cash"),
                    submitted_order_ids=[row["order_id"] for row in relevant_orders],
                    primary_reason=reason,
                    all_reasons=all_reasons,
                    desired_notional=None,
                    risk_allowed_notional=None,
                    slot_allowed_notional=None,
                    lot_cash_allowed_notional=None,
                    stage_amount_status="UNAVAILABLE_NOT_PERSISTED",
                    attribution_level="OBSERVED" if all_reasons else "REPLAYED",
                    source_ref="decisions.json#" + session,
                )
            )
        tables["candidate_decisions"].extend(candidate_rows)
        counter = Counter(row["primary_reason"] for row in candidate_rows)
        for reason, count in sorted(counter.items()):
            tables["daily_reasons_summary"].append(
                dict(
                    session=session,
                    stage="CANDIDATE",
                    primary_reason=reason,
                    count=count,
                    blocked_notional=None,
                    amount_status="UNAVAILABLE_NOT_PERSISTED",
                    attribution_level="REPLAYED",
                )
            )
        for row in daily_orders:
            reason, _ = primary_reason(
                [row.get("rejection")], fallback="FILLED" if row["raw_shares"] else "UNKNOWN"
            )
            tables["daily_reasons_summary"].append(
                dict(
                    session=session,
                    stage="ORDER",
                    primary_reason=reason,
                    count=1,
                    filled_notional=row["trade_value"],
                    order_id=row["order_id"],
                    attribution_level="OBSERVED",
                )
            )
        blocked_targets = sum(
            row["primary_reason"] in {"RISK_STOP", "VALUATION_DATA_STOP", "UNKNOWN_STOP"}
            for row in candidate_rows
            if row["original_target"] and not row["held_at_decision"]
        )
        funnel = dict(
            session=session,
            rebalance=decision["rebalance"],
            recorded_ranked_candidates=len(pre_rank),
            eligible_candidates=len(eligible_rank),
            recorded_selected_targets=len(selected),
            target_new_names=len(selected - held),
            target_new_names_blocked_by_stop=blocked_targets,
            submitted_orders=len(daily_orders),
            fills=sum(row["raw_shares"] > 0 for row in daily_orders),
            buy_fills=sum(row["raw_shares"] > 0 and row["direction"] == 1 for row in daily_orders),
            sell_fills=sum(row["raw_shares"] > 0 and row["direction"] == 0 for row in daily_orders),
            filled_buy_notional=bridge["buy_notional"],
            filled_sell_notional=bridge["sell_notional"],
            rank_status="OBSERVED" if pre_rank else "UNAVAILABLE_OR_NOT_EVALUATED",
            attribution_level="REPLAYED",
        )
        tables["daily_funnel"].append(funnel)
        period_rows[
            "BEFORE_STOP" if stop_at is None or session < stop_at else "FROM_FIRST_STOP_CLOSE"
        ].append(
            dict(
                **funnel,
                cash_fraction=_decimal(verified["cash_fraction"]),
                positive_names=verified["positive_names"],
                nav=bridge["nav_end"],
                nav_begin=bridge["nav_begin"],
                revaluation=bridge["asset_revaluation_including_actions"],
                fees=bridge["total_fee"],
                gate_blocked=not decision["risk_accepts_new"],
            )
        )
        previous = dict(
            cash=bridge["cash_end"],
            market_value=bridge["market_value_end"],
            receivables=bridge["receivables_end"],
            nav=bridge["nav_end"],
        )
        previous_risk, previous_accepts = risk, decision["risk_accepts_new"]
    for period, rows in period_rows.items():
        tables["stop_period_summary"].append(
            dict(
                period=period,
                stop_type=stop_type,
                first_stop_close=stop_at,
                first_session=rows[0]["session"],
                last_session=rows[-1]["session"],
                sessions=len(rows),
                mean_cash_fraction=sum((row["cash_fraction"] for row in rows), Decimal(0))
                / len(rows),
                all_cash_sessions=sum(row["positive_names"] == 0 for row in rows),
                decision_stop_sessions=sum(row["gate_blocked"] for row in rows),
                fills=sum(row["fills"] for row in rows),
                buy_fills=sum(row["buy_fills"] for row in rows),
                sell_fills=sum(row["sell_fills"] for row in rows),
                recorded_new_targets_blocked=sum(
                    row["target_new_names_blocked_by_stop"] for row in rows
                ),
                nav_change=rows[-1]["nav"] - rows[0]["nav_begin"],
                asset_revaluation_including_actions=sum(
                    (row["revaluation"] for row in rows), Decimal(0)
                ),
                fees=sum((row["fees"] for row in rows), Decimal(0)),
                attribution_level="REPLAYED",
            )
        )
    for rows in tables.values():
        for row in rows:
            row.update(run_id=run_id, segment=segment)
    summary = dict(
        reconciled["summary"],
        first_stop_type=stop_type,
        rank_replacement_orders=len(tables["buffer_opportunities"]),
        buffer_5_to_8_optional_orders=sum(
            row["buffer_5_to_8_optional"] for row in tables["buffer_opportunities"]
        ),
        stage_notional_attribution="UNAVAILABLE_NOT_PERSISTED",
        source_status="OBSERVED",
        fifo_status="REPLAYED_AND_MATCHED_ORIGINAL",
        failed_exit_occupied_name_sessions=sum(
            row["failed_exit_occupied"] for row in tables["daily_held_constraints"]
        ),
    )
    buy_values = sorted(
        _decimal(row["trade_value"])
        for row in orders
        if row["direction"] == 1 and row["raw_shares"]
    )
    if buy_values:
        count = len(buy_values)
        summary["filled_buy_notional_distribution"] = dict(
            count=count,
            minimum=str(buy_values[0]),
            median=str((buy_values[(count - 1) // 2] + buy_values[count // 2]) / 2),
            maximum=str(buy_values[-1]),
            counts_below={
                str(threshold): sum(value < threshold for value in buy_values)
                for threshold in (1000, 1500, 2000, 2500)
            },
        )
    return tables, summary


def analyze_execution(parent_root: Path, detail_root: Path, output: Path) -> dict[str, Any]:
    """Attribute two fixed parent segments into a new local research directory."""
    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "ATTRIBUTION_LIVE_FALSE"
    )
    parent_root, detail_root, output = (
        path.resolve() for path in (parent_root, detail_root, output)
    )
    require(
        all(
            output != source and source not in output.parents and output not in source.parents
            for source in (parent_root, detail_root)
        ),
        "ATTRIBUTION_OUTPUT_ISOLATION",
    )
    require(not output.exists(), "ATTRIBUTION_FRESH_OUTPUT_REQUIRED")
    pins, inputs = {}, {}
    for segment in SEGMENTS:
        for name in (*FILES, "contract.json", *DETAIL_FILES):
            path = (
                (parent_root if name in (*FILES, "contract.json") else detail_root) / segment / name
            )
            pins[segment + "/" + name] = _pin(path)
            inputs[segment + "/" + name] = path
    metadata = {}
    for name in ("task.json", "result.json"):
        path = parent_root / name
        if path.is_file():
            pins[name] = _pin(path)
            inputs[name] = path
            metadata[name] = _json(path.read_bytes())
    run_id = "parent-" + sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()[:16]
    merged = defaultdict(list)
    summaries = {}
    for segment in SEGMENTS:
        core_pins = {key: value for key, value in pins.items() if key.endswith(FILES)}
        reconciled = _segment(parent_root, segment, core_pins, role="parent")
        documents = {
            name: _json(inputs[segment + "/" + name].read_bytes())
            for name in (*FILES, "contract.json", *DETAIL_FILES)
            if name.endswith(".json")
        }
        tables, summaries[segment] = _segment_tables(run_id, segment, documents, reconciled)
        for name, rows in tables.items():
            merged[name].extend(rows)
        original = metadata.get("result.json", {})
        contract = documents["contract.json"]
        merged["run_identity"].append(
            dict(
                run_id=run_id,
                segment=segment,
                parent_run_id=original.get("task_id"),
                code_sha=original.get("source_sha256"),
                data_pin=original.get("dataset_id"),
                preparation_id=original.get("preparation_id"),
                model_id=original.get("model_id"),
                feature_id=original.get("feature_set_id"),
                strategy_contract=contract.get("contract_id"),
                cost_contract=contract["fees"],
                first_session=summaries[segment]["first_session"],
                last_session=summaries[segment]["last_session"],
                timezone="Asia/Shanghai",
                source_status="OBSERVED" if original else "UNAVAILABLE",
            )
        )
    require(all(_pin(inputs[key]) == pin for key, pin in pins.items()), "ATTRIBUTION_INPUT_CHANGED")
    output.mkdir(parents=True)
    table_schema = {name: _write_table(output, name, rows) for name, rows in merged.items()}
    for name, keys in {
        "daily_account_bridge": ("run_id", "segment", "session"),
        "candidate_decisions": ("run_id", "segment", "session", "instrument"),
        "order_audit": ("run_id", "segment", "order_id"),
        "position_lots": ("run_id", "segment", "session", "lot_id"),
        "lot_exits": ("run_id", "segment", "lot_exit_id"),
        "daily_state_events": ("run_id", "segment", "event_id"),
    }.items():
        require(
            len({tuple(row[key] for key in keys) for row in merged[name]}) == len(merged[name]),
            "ATTRIBUTION_TABLE_UNIQUE_KEY",
        )
        table_schema[name]["primary_key"] = keys
    result = dict(
        schema_version=SCHEMA,
        state="VERIFIED",
        run_id=run_id,
        parent_root=str(parent_root),
        detail_root=str(detail_root),
        input_pins=pins,
        segments=summaries,
        tables=table_schema,
        live_trading_enabled=False,
        paper_admission=False,
        money_tolerance_cny=str(MONEY_TOLERANCE),
        limitations=[
            "Stage target notionals and desired shares were not persisted and remain unavailable.",
            "Candidate observations cover recorded strategy evaluation sessions. "
            "Non-rebalance rankings are not inferred.",
            "Original source pricing and corporate-action coverage retain "
            "the sealed baseline limitations.",
            "First public observation clocks are unavailable in these execution artifacts.",
            "FIFO bonus-share credits require source-lot terms. "
            "This reader admits the parent paths with zero such credits.",
        ],
    )
    (output / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    schema = dict(
        schema_version=SCHEMA,
        tables=table_schema,
        levels=dict(
            OBSERVED="Persisted native decision, execution, state or account field.",
            REPLAYED="Deterministic arithmetic or FIFO allocation of persisted observations.",
            UNAVAILABLE="The baseline did not persist the required fact.",
        ),
        money="CNY decimal strings. FIFO cost_basis excludes fees. "
        "allocated_entry_fee records their allocation.",
        ages="Trading-session offset since actual entry, zero on entry day.",
        reasons="primary_reason is mutually exclusive within each table/stage. "
        "all_reasons retains overlap.",
        unavailable_amounts="Null stage amounts cannot be summed or treated as zero.",
        bridge="cash_end=cash_begin+dividend+settlement+sells-buys-fees. "
        "NAV=cash+stocks+receivables.",
        state_timing="Close trigger and decision gate are separate events. "
        "effective_at is a session, first_seen_at is unavailable.",
        candidates="Rank observations use the persisted mainboard ranking "
        "before eligibility and its filtered eligible rank.",
        target_stop_count="Recorded selected new names suppressed by the decision gate. "
        "This is an intention count, monetary opportunity is unavailable.",
    )
    (output / "schema.json").write_text(
        json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result
