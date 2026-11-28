"""Separate frozen planning facts from committed execution and valuation."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from math import fsum, isclose
from typing import Any

from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import FeeBand, FeeSchedule
from qtrade.research.personal_forward_signals import session_time, timestamp

LOT = 100
AFFORDABLE = "AFFORDABLE_AT_SLOT_CEILING"
UNAFFORDABLE = "UNAFFORDABLE_AT_SLOT_CEILING"
UNKNOWN = "UNKNOWN"


def _decimal(value: Any) -> Decimal | None:
    if type(value) not in (int, float, str):
        return None
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def _clock(value: Any) -> Any:
    try:
        return timestamp(value) if isinstance(value, str) else None
    except ValueError:
        return None


def _fee_schedule(contract: dict[str, Any]) -> FeeSchedule | None:
    try:
        values = dict(contract["fees"])
        bands = tuple(FeeBand(**band) for band in values.pop("bands"))
        return FeeSchedule(**values, bands=bands)
    except (KeyError, TypeError, ValueError):
        return None


def _first_settlements(settlements: dict[str, Any], completed: list[str]) -> dict[str, Any]:
    """Associate each close with the first committed receipt that actually covers it."""
    covered = 0
    result = {}
    for end, day in enumerate(completed, 1):
        receipt = settlements.get(day)
        if receipt is not None and receipt.get("execution_sessions") == completed[:end]:
            result.update(dict.fromkeys(completed[covered:end], receipt))
            covered = end
    return result


def _planning_clock(intent: dict[str, Any], prior: str | None) -> str:
    if prior is None or intent.get("signal_session") != prior:
        return "FROZEN_SIGNAL_DATE_IS_NOT_EXECUTION_PRIOR_SESSION"
    ready, generated, frozen = (_clock(intent.get(key)) for key in (
        "data_ready_at", "signal_generated_at", "frozen_at"))
    if (None in (ready, generated, frozen)
            or not session_time(prior, 15) <= ready <= generated <= frozen
            < session_time(intent["execution_session"], 9, 30)):
        return "FROZEN_SIGNAL_CLOCK_UNVERIFIED"
    return "FROZEN_SIGNAL_CLOCK_VERIFIED"


def _budget(config: dict[str, Any], config_id: str, start: str | None, prior: str | None,
            intent: dict[str, Any], previous: dict[str, Any] | None,
            receipt: dict[str, Any] | None, clock_state: str) -> dict[str, Any]:
    """Public slot ceiling uses pre-open proof, independently of trading-day caps."""
    result = {"status": clock_state, "slot_ceiling_cny": None, "target_gross_cny": None}
    if clock_state != "FROZEN_SIGNAL_CLOCK_VERIFIED":
        return result
    result["status"] = "FROZEN_ACCOUNT_POLICY_UNVERIFIED"
    policy = config.get("policy", {})
    contract = config.get("execution_contract", {})
    if intent.get("account_config_id") != config_id or intent.get("policy") != policy:
        return result
    slots = policy.get("slots")
    if type(slots) is not int or slots not in (3, 5) or contract.get("topk") != slots:
        return result
    result["slots"] = slots
    frozen, ready = _clock(intent["frozen_at"]), _clock(intent["data_ready_at"])
    if policy.get("market_filter") is True:
        market = intent.get("market_filter_observation") or {}
        target = _decimal(market.get("target_entry_exposure"))
        available = _clock(market.get("available_at"))
        if (market.get("signal_session") != prior or available is None
                or not session_time(prior, 15) <= available <= ready):
            return result
    elif policy.get("market_filter") is False:
        target = _decimal(policy.get("target_entry_exposure"))
    else:
        return result
    if target not in (Decimal("0.25"), Decimal("0.50")):
        return result
    result.update(target_exposure=float(target), status="PRIOR_NAV_AVAILABILITY_UNVERIFIED")
    if intent["execution_session"] == start:
        created = _clock(config.get("created_at"))
        if (previous is not None or intent.get("prior_checkpoint_id") is not None
                or created is None or created > frozen):
            return result
        nav = cash = _decimal(contract.get("initial_cash_cny"))
        basis = "FROZEN_INITIAL_CASH"
        known_at = created.isoformat()
    else:
        if previous is None or receipt is None:
            return result
        observed = _clock(receipt.get("market_observed_at"))
        committed = _clock(receipt.get("ledger_calculated_at"))
        checkpoint = receipt.get("checkpoint_id")
        if (None in (observed, committed) or not session_time(prior, 15) <= observed <= committed
                <= frozen or receipt["execution_sessions"][-1] != prior
                or not checkpoint or intent.get("prior_checkpoint_id") != checkpoint):
            return result
        nav = _decimal(previous.get("net_asset_value"))
        cash = _decimal(previous.get("cash"))
        basis = "PRIOR_CLOSE_SETTLEMENT_BEFORE_INTENT_FREEZE"
        known_at = committed.isoformat()
        result["prior_checkpoint_id"] = checkpoint
    if nav is None or nav <= 0:
        return result
    ceiling = target * nav / slots
    result.update(status="REFERENCE_SLOT_CEILING_AVAILABLE", basis=basis, nav_cny=float(nav),
                  nav_known_at=known_at, prior_cash_cny=None if cash is None else float(cash),
                  target_gross_cny=float(target * nav), slot_ceiling_cny=float(ceiling),
                  slot_ceiling_cny_exact=str(ceiling))
    return result


def _one_lot(prediction: dict[str, Any], intent: dict[str, Any], budget: dict[str, Any],
             fees: FeeSchedule | None, slippage: Any, clock_state: str) -> dict[str, Any]:
    result = {"status": UNKNOWN, "reason": clock_state, "prior_raw_close_cny": None,
              "one_lot_cost_cny": None}
    if clock_state != "FROZEN_SIGNAL_CLOCK_VERIFIED":
        return result
    prior = intent["signal_session"]
    available = _clock(prediction.get("available_at"))
    close = _decimal(prediction.get("raw_close"))
    if (prediction.get("session") != prior or available is None or close is None or close <= 0
            or not session_time(prior, 15) <= available <= _clock(intent["data_ready_at"])):
        result["reason"] = "FROZEN_RAW_CLOSE_OR_CLOCK_UNVERIFIED"
        return result
    result.update(prior_raw_close_cny=float(close), prior_raw_close_session=prior,
                  prior_raw_close_available_at=prediction["available_at"],
                  prior_raw_close_basis="FROZEN_INTENT_PREDICTION")
    if fees is None or type(slippage) is not int or slippage < 0:
        result["reason"] = "FROZEN_FEE_OR_SLIPPAGE_UNAVAILABLE"
        return result
    notional = close * LOT * (1 + Decimal(slippage) / 10000)
    try:
        fee = fees.calculate(notional, 1, intent["execution_session"])["total"]
    except ValueError:
        result["reason"] = "FROZEN_FEE_DATE_UNCOVERED"
        return result
    total = notional + fee
    result.update(one_lot_cost_cny=float(total), one_lot_fee_cny=float(fee),
                  one_lot_notional_with_slippage_cny=float(notional))
    if budget.get("status") != "REFERENCE_SLOT_CEILING_AVAILABLE":
        result["reason"] = budget["status"]
        return result
    result.update(status=AFFORDABLE if total <= Decimal(budget["slot_ceiling_cny_exact"])
                  else UNAFFORDABLE, reason=None)
    return result


def _mark_change(day: dict[str, Any], previous: dict[str, Any] | None,
                 current: dict[str, Any], fills: int | None, raw_shares: bool) -> dict[str, Any]:
    """Revalue unchanged holdings by their confirmed close marks on a zero-fill day."""
    if fills != 0:
        return {"state": "NOT_ZERO_FILLS" if fills is not None else "FILL_COUNT_UNAVAILABLE"}
    if previous is None:
        return {"state": "PRIOR_CONFIRMED_CLOSE_UNAVAILABLE"}
    holdings = previous.get("holdings")
    if not isinstance(holdings, dict) or holdings != current.get("holdings"):
        return {"state": "HOLDINGS_CHANGED_OR_UNAVAILABLE"}
    rows = []
    before, after = previous.get("close_prices") or {}, current.get("close_prices") or {}
    for instrument, amount in sorted(holdings.items()):
        quantity, first, last = map(_decimal, (
            amount, before.get(instrument), after.get(instrument)))
        if None in (quantity, first, last) or quantity <= 0 or first <= 0 or last <= 0:
            return {"state": "CONFIRMED_CLOSE_MARK_UNAVAILABLE"}
        rows.append({"instrument": instrument, "quantity": float(quantity),
                     "quantity_basis": "RAW_SHARES" if raw_shares else "NATIVE_POSITION_UNITS",
                     "prior_session": previous["session"], "session": current["session"],
                     "prior_close_mark_cny": float(first), "close_mark_cny": float(last),
                     "mark_change_cny": float(quantity * (last - first))})
    change = fsum(row["mark_change_cny"] for row in rows)
    first_value = _decimal(previous.get("market_value"))
    last_value = _decimal(current.get("market_value"))
    first_nav, last_nav = map(_decimal, (day.get("opening_nav_cny"), day.get("nav_cny")))
    if (None in (first_value, last_value)
            or not isclose(change, float(last_value - first_value), rel_tol=0, abs_tol=1e-6)):
        return {"state": "MARK_COMPONENTS_DO_NOT_RECONCILE"}
    nav_change = None if None in (first_nav, last_nav) else float(last_nav - first_nav)
    prior_cash, cash = map(_decimal, (previous.get("cash"), current.get("cash")))
    return {"state": "RECONCILED_MARK_CHANGE", "mark_change_cny": change,
            "nav_change_cny": nav_change, "non_mark_nav_change_cny": (
                None if nav_change is None else nav_change - change), "positions": rows,
            "cash_change_cny": None if None in (prior_cash, cash) else float(cash - prior_cash),
            "mark_basis": "CONFIRMED_NATIVE_MARK_ACTUAL_CLOSE_OR_AUDITED_SUSPENSION_CARRY"}


def _orders(checkpoint: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    by_day = defaultdict(list)
    fields = ("order_id", "instrument", "direction", "requested_raw_shares", "raw_shares",
              "price", "trade_value", "fee", "rejection", "exit_reason")
    for order in checkpoint.get("orders", []):
        by_day[order["session"]].append({key: order.get(key) for key in fields})
    return by_day


def _execution_counts(orders: list[dict[str, Any]], *, buys_only: bool = False
                      ) -> dict[str, int | None]:
    if buys_only and any(order["direction"] not in (0, 1) for order in orders):
        return {"order_count": None, "filled_order_count": None}
    chosen = [order for order in orders if order["direction"] == 1] if buys_only else orders
    shares = [_decimal(order["raw_shares"]) for order in chosen]
    return {"order_count": len(chosen), "filled_order_count": (
        None if None in shares else sum(quantity > 0 for quantity in shares))}


def execution_rows(snapshot: dict[str, Any], daily: list[dict[str, Any]],
                   settlements: dict[str, Any], days: list[str]) -> list[dict[str, Any]]:
    config, state = snapshot["config"], snapshot["state"]
    config_id = digest(config)
    calendar = config["calendar"]
    preceding = dict(zip(calendar[1:], calendar[:-1], strict=True))
    pinned_closes = _first_settlements(settlements, state["completed_sessions"])
    fees = _fee_schedule(config.get("execution_contract", {}))
    policy = config.get("policy", {})
    checkpoint = state.get("checkpoint") or {}
    raw_shares = bool(checkpoint.get("summary", {}).get("source_raw_share_mapping_id"))
    positions = {row["session"]: row for row in checkpoint.get("positions", [])}
    decisions = {row["session"]: row for row in checkpoint.get("decisions", [])}
    intents = {row["execution_session"]: row for row in snapshot["intents"]}
    by_day = {row["session"]: row for row in daily}
    orders = _orders(checkpoint)
    result = []
    for day in sorted(set(days) | set(intents)):
        intent, current, decision = intents.get(day), by_day.get(day), decisions.get(day)
        prior = preceding.get(day)
        previous = positions.get(prior)
        day_orders = orders[day] if current is not None else None
        budget, head = {"status": "NO_FROZEN_INTENT", "slot_ceiling_cny": None}, None
        slot_count, affordable, unaffordable, unknown = None, None, None, None
        exclusions = decision.get("exclusions") if decision else None
        if intent is not None:
            clock_state = _planning_clock(intent, prior)
            budget = _budget(config, config_id, state.get("start_session"), prior,
                             intent, previous, pinned_closes.get(prior), clock_state)
            head = []
            selected = decision.get("score_selected_before_affordability") if decision else None
            predictions = {row["instrument"]: row for row in intent["predictions"]}
            bound = intent.get("account_config_id") == config_id and intent.get("policy") == policy
            slots = policy.get("slots") if bound else None
            frozen_fees = fees if bound else None
            slippage = policy.get("slippage_bps_per_side") if bound else None
            for rank, instrument in enumerate(intent["ranked_eligible_instruments"][:5], 1):
                stock_orders = ([row for row in day_orders if row["instrument"] == instrument]
                                if day_orders is not None else None)
                head.append({
                    "rank": rank, "instrument": instrument,
                    "in_slot_head": rank <= slots if slots in (3, 5) else None,
                    "affordability": _one_lot(predictions[instrument], intent, budget, frozen_fees,
                                              slippage, clock_state),
                    "native_selected_before_affordability": (
                        instrument in selected if selected is not None else None),
                    "native_exclusions": None if exclusions is None else [
                        row["reason"] for row in exclusions if row.get("instrument") == instrument],
                    "buy": _execution_counts(stock_orders, buys_only=True)
                    if stock_orders is not None else None,
                })
            if slots in (3, 5):
                bucket = Counter(row["affordability"]["status"] for row in head[:slots])
                slot_count = min(len(head), slots)
                affordable = bucket[AFFORDABLE]
                unaffordable = bucket[UNAFFORDABLE]
                unknown = bucket[UNKNOWN]
        counts = _execution_counts(day_orders) if day_orders is not None else None
        result.append({
            "account_id": config["account_id"], "session": day,
            "signal_session": intent["signal_session"] if intent else None,
            "intent_id": intent["intent_id"] if intent else None,
            "frozen_at": intent["frozen_at"] if intent else None,
            "settlement_state": "SETTLED" if current is not None else "UNCONFIRMED",
            "budget": budget, "head": head, "frozen_slot_head_stocks": slot_count,
            "affordable_slot_head_stocks": affordable,
            "unaffordable_slot_head_stocks": unaffordable,
            "unknown_slot_head_stocks": unknown,
            "native_rebalance": decision.get("rebalance") if decision else None,
            "native_target_exposure": decision.get("target_entry_exposure") if decision else None,
            "native_planned_order_ids": decision.get("orders") if decision else None,
            "native_selected_before_affordability": (
                decision.get("score_selected_before_affordability") if decision else None),
            "native_exclusion_counts": dict(Counter(row["reason"] for row in exclusions))
            if exclusions is not None else None,
            "orders": day_orders, "counts": counts,
            "closing_cash_cny": current["cash_cny"] if current is not None else None,
            "closing_holdings": positions[day].get("holdings") if current is not None else None,
            "closing_nav_cny": current["nav_cny"] if current is not None else None,
            "no_fill_valuation": _mark_change(current, previous, positions[day],
                                              counts["filled_order_count"], raw_shares)
            if current is not None else {"state": "UNCONFIRMED"},
        })
    return result


def affordability_h5(heads: list[dict[str, Any]],
                     execution: list[dict[str, Any]]) -> list[dict[str, Any]]:
    status_by_member = {
        (day["account_id"], day["intent_id"], stock["instrument"]): stock["affordability"]["status"]
        for day in execution for stock in day["head"] or []
    }
    groups = defaultdict(list)
    risks = {True: "ACCEPTS_NEW_RISK", False: "BLOCKS_NEW_RISK", None: "DECISION_UNOBSERVED"}
    for row in heads:
        member = (row["account_id"], row["intent_id"], row["instrument"])
        status = status_by_member.get(member, UNKNOWN)
        risk = risks[row["risk_accepts_new_at_decision"]]
        groups[(row["account_id"], row["top_n"], status, risk)].append(row)
    result = []
    for (account, top_n, status, risk), group in sorted(groups.items()):
        days, excess = defaultdict(list), defaultdict(list)
        maturity = Counter(row["maturity"] for row in group)
        for row in group:
            if row["maturity"] == "MATURE":
                days[row["signal_session"]].append(row["gross_h5_return"])
            if (value := row["head_minus_benchmark_gross_h5"]) is not None:
                excess[row["signal_session"]].append(value)
        means = [fsum(values) / len(values) for values in days.values()]
        excess_means = [fsum(values) / len(values) for values in excess.values()]
        result.append({"account_id": account, "top_n": top_n, "affordability": status,
                       "risk_group": risk,
                       "frozen_stock_signals": len(group),
                       "mature_stock_signals": maturity["MATURE"],
                       "pending_stock_signals": maturity["NOT_MATURE"],
                       "unavailable_stock_signals": maturity["UNAVAILABLE"],
                       "mature_signal_days": len(means),
                       "mean_daily_gross_h5": fsum(means) / len(means) if means else None,
                       "matched_etf_signal_days": len(excess_means),
                       "matched_etf_stock_signals": sum(map(len, excess.values())),
                       "mean_daily_gross_excess_h5": (
                           fsum(excess_means) / len(excess_means) if excess_means else None)})
    return result
