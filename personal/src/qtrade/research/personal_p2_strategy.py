"""Call-local personal P2 strategy adaptation over the original native executor.

The planning body is adapted from personal.portfolio.build_strategy. Original
personal sources and native fee/Exchange/FIFO/risk/account implementations are
reused byte-for-byte. Policies only affect optional rank exits and new buys.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from decimal import Decimal
from functools import partial
from importlib import import_module
from types import FunctionType
from typing import Any

from qtrade.research.personal import portfolio as original_portfolio
from qtrade.research.personal.contract import PersonalContract, mainboard_code
from qtrade.research.personal.exchange import personal_order
from qtrade.research.personal.fees import FeeSchedule, affordable_raw_shares, require
from qtrade.research.personal.portfolio import _theme_labels, mainboard_eligible


@dataclass(frozen=True)
class P2Policy:
    policy_id: str
    holding_buffer: bool = False
    cost_gate: bool = False
    retain_topk: int = 8
    maximum_roundtrip_cost_fraction: str = "0.006"

    def __post_init__(self) -> None:
        require(
            self.policy_id in {"PARENT_C0", "BUFFER_ONLY", "COST_GATE_ONLY", "BUFFER_PLUS_COST"},
            "P2_POLICY_ID",
        )
        expected = {
            "PARENT_C0": (False, False),
            "BUFFER_ONLY": (True, False),
            "COST_GATE_ONLY": (False, True),
            "BUFFER_PLUS_COST": (True, True),
        }
        require(
            (self.holding_buffer, self.cost_gate) == expected[self.policy_id], "P2_POLICY_FLAGS"
        )
        require(
            self.retain_topk == 8 and self.maximum_roundtrip_cost_fraction == "0.006",
            "P2_FROZEN_PARAMETERS",
        )

    def descriptor(self) -> dict[str, Any]:
        return asdict(self)


def cost_gate(fees: FeeSchedule, value: Decimal, session: str, policy: P2Policy) -> dict[str, Any]:
    require(value > 0, "P2_COST_GATE_NOTIONAL")
    buy = fees.calculate(value, 1, session)
    sell = fees.calculate(value, 0, session)
    total = buy["total"] + sell["total"]
    fraction = total / value
    return dict(
        accepted=not policy.cost_gate
        or total <= value * Decimal(policy.maximum_roundtrip_cost_fraction),
        enabled=policy.cost_gate,
        roundtrip_cost_cny=str(total),
        roundtrip_cost_fraction=str(fraction),
        maximum_roundtrip_cost_fraction=policy.maximum_roundtrip_cost_fraction,
        buy_fee_components={key: str(amount) for key, amount in buy.items()},
        sell_fee_components={key: str(amount) for key, amount in sell.items()},
        sell_price_assumption="SAME_DECISION_KNOWN_NOTIONAL_RESEARCH_COST_GATE",
    )


def build_strategy(
    *,
    policy: P2Policy,
    contract: PersonalContract,
    scores: Any,
    quotes: Any,
    eligibility: dict[tuple[str, str], dict[str, Any]],
    themes: dict[tuple[str, str], dict[str, Any]],
    exchange: Any,
    decisions: list[dict[str, Any]],
    valuation: Any = None,
    theme_budget_mode: str = "STRICT_ASOF_THEME_EVIDENCE",
    action_evidence: Any = None,
    settlement_evidence: Any = None,
    source_audit: Any = None,
    holding_policy: Any = None,
    regulatory_guard: Any = None,
) -> Any:
    Base = import_module("qlib.contrib.strategy.signal_strategy").BaseSignalStrategy
    TradeDecisionWO = import_module("qlib.backtest.decision").TradeDecisionWO

    class PersonalFiveStockStrategy(Base):
        def generate_trade_decision(self, execute_result: Any = None) -> Any:
            step = self.trade_calendar.get_trade_step()
            start, end = self.trade_calendar.get_step_time(step)
            prior, _ = self.trade_calendar.get_step_time(step, shift=1)
            session, signal_session = str(start.date()), str(prior.date())
            current = self.trade_position
            if source_audit is not None:
                held_halt = source_audit.before_session(
                    session,
                    current,
                    action_evidence,
                    getattr(exchange, "action_bridge", None),
                    holding_policy,
                )
                if held_halt:
                    exchange.risk_state.stop_new = True
                    if not exchange.risk_state.halted:
                        exchange.risk_state.reason = "STALE_HELD_MARK_REQUIRES_HUMAN_RECONCILIATION"
            if settlement_evidence is not None:
                from qtrade.research.personal.delisting import NativeSettlementBridge

                if getattr(exchange, "settlement_bridge", None) is None:
                    exchange.settlement_bridge = NativeSettlementBridge(
                        current,
                        exchange.ledger,
                        settlement_evidence,
                        contract.native_source_sha256,
                        list(exchange.ledger.offsets),
                    )
                exchange.settlement_bridge.begin_session(session)
            if action_evidence is not None:
                from qtrade.research.personal.corporate_actions import EntitlementBook
                from qtrade.research.personal.native_actions import NativeActionBridge

                if getattr(exchange, "action_bridge", None) is None:
                    exchange.action_bridge = NativeActionBridge(
                        current,
                        EntitlementBook(
                            action_evidence,
                            list(exchange.ledger.offsets),
                            price_basis="RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES",
                        ),
                        contract.native_source_sha256,
                        quote_basis="RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES",
                        ledger=exchange.ledger,
                    )
                exchange.action_bridge.begin_session(session)
            exchange.begin_session(session, current)
            held = exchange.ledger.names()
            expired = {
                code: sum(
                    lot.quantity
                    for lot in exchange.ledger.lots[code]
                    if exchange.ledger.offsets[session] - exchange.ledger.offsets[lot.entry_session]
                    >= contract.normal_max_holding_sessions
                )
                for code in held
            }
            expired = {code: qty for code, qty in expired.items() if qty}
            row: dict[str, Any] = {
                "session": session,
                "signal_session": signal_session,
                "contract_id": contract.identity,
                "held_names": sorted(held),
                "cash_basis": "PRIOR_CONFIRMED_CASH_NO_PLANNED_SELL_PROCEEDS",
                "risk_accepts_new": exchange.risk_state.accepts_new_risk,
                "rebalance": step % contract.rebalance_sessions == 0,
                "reserved_names": sorted(set(exchange.reservations.values())),
                "normal_max_exit_due_raw": expired,
                "orders": [],
                "exclusions": [],
                "p2_policy": policy.descriptor(),
                "p2_planning": [],
                "buffer_retained_names": [],
            }
            if regulatory_guard is not None:
                require(
                    exchange.regulatory_guard is regulatory_guard,
                    "REGULATORY_STRATEGY_EXCHANGE_BINDING",
                )
                row.update(
                    regulatory_guard_id=regulatory_guard.identity,
                    regulatory_checks=[],
                    regulatory_ranked_mainboard_candidates=[],
                )
            decisions.append(row)
            # Risk exits are evaluated every daily session, including non-rebalance
            # days, and bypass the normal five-day minimum while retaining T+1.
            risk_exit = exchange.risk_state.halted
            if not risk_exit and not row["rebalance"] and not expired:
                return TradeDecisionWO([], self)
            try:
                prior_scores = scores.xs(prior.normalize(), level="datetime")
            except KeyError:
                prior_scores = None
            if prior_scores is None and not risk_exit and not expired:
                row["exclusions"].append({"reason": "NO_PRIOR_SIGNAL"})
                return TradeDecisionWO([], self)
            regular_rebalance = row["rebalance"] and prior_scores is not None and not risk_exit
            ranked = (
                []
                if not regular_rebalance
                else sorted(
                    [
                        (str(code), float(score))
                        for code, score in prior_scores.items()
                        if math.isfinite(float(score))
                    ],
                    key=lambda pair: (-pair[1], pair[0]),
                )
            )
            regulatory_blocked = set()
            if regulatory_guard is not None:
                candidates = [code for code, _ in ranked if mainboard_code(code)]
                row["regulatory_ranked_mainboard_candidates"] = candidates
                row["regulatory_checks"] = regulatory_guard.candidates(candidates, session)
                regulatory_blocked = {
                    r["instrument"] for r in row["regulatory_checks"] if r["blocked"]
                }
            eligible: list[str] = []
            labels: dict[str, tuple[str, ...]] = {}
            for code, _ in ranked:
                # A warning prevents new exposure. It does not create an exit or
                # remove an existing holding's RAW FIFO, age or occupied slot.
                if code in regulatory_blocked and code not in held:
                    row["exclusions"].append(
                        {"instrument": code, "reason": "REGULATORY_RISK_NEW_BUY"}
                    )
                    continue
                if (
                    getattr(exchange, "settlement_bridge", None) is not None
                    and code in exchange.settlement_bridge.converted_names
                ):
                    row["exclusions"].append(
                        {"instrument": code, "reason": "FINAL_CASH_CANCELLED_SECURITY"}
                    )
                    continue
                if not mainboard_eligible(
                    code, signal_session, eligibility.get((signal_session, code))
                ):
                    row["exclusions"].append(
                        {"instrument": code, "reason": "MAINBOARD_ASOF_PERMISSION"}
                    )
                    continue
                try:
                    labels[code] = _theme_labels(
                        themes.get((signal_session, code)), signal_session, theme_budget_mode
                    )
                except ValueError:
                    row["exclusions"].append({"instrument": code, "reason": "THEME_ASOF_UNKNOWN"})
                    continue
                eligible.append(code)
            entry_desired = set(eligible[: contract.topk]) if regular_rebalance else held
            retained = (
                held & set(eligible[: policy.retain_topk]) - set(expired)
                if policy.holding_buffer and regular_rebalance
                else set()
            )
            desired = entry_desired | retained
            row["buffer_retained_names"] = sorted(retained - entry_desired)
            row["effective_desired_names"] = sorted(desired)
            row["score_selected_before_affordability"] = (
                sorted(entry_desired) if regular_rebalance else []
            )
            prior_marks: dict[str, tuple[float, float]] = {}
            planning_marks, planning_stale = (
                ({}, [])
                if valuation is None
                else valuation.planning_marks(current, prior.normalize(), held | desired)
            )
            stale_codes = {item["instrument"] for item in planning_stale}
            if planning_stale:
                row["confirmed_halt_planning_marks"] = planning_stale
            for code in held | (desired if exchange.risk_state.accepts_new_risk else set()):
                mark, factor = (
                    float(quotes.loc[(code, prior.normalize()), field])
                    for field in ("$close", "$factor")
                )
                if action_evidence is not None and code in held:
                    # An ex-date reference adjustment is an explicit action
                    # calculation, not an observed quote or new buying power.
                    mark = float(current.get_stock_price(code))
                if code in stale_codes:
                    mark = float(planning_marks[code])
                    if not math.isfinite(factor) or factor <= 0:
                        factor = exchange.ledger.factors[code]
                require(
                    math.isfinite(mark) and mark > 0 and math.isfinite(factor) and factor > 0,
                    "PRIOR_DECISION_MARK_REQUIRED",
                )
                prior_marks[code] = (mark, factor)
            orders = []
            exit_names = held if risk_exit else (held - desired) | set(expired)
            for code in sorted(exit_names):
                age = (
                    1
                    if risk_exit
                    else (
                        contract.normal_max_holding_sessions
                        if policy.holding_buffer and code in expired
                        else contract.normal_min_holding_sessions
                        if code not in desired
                        else contract.normal_max_holding_sessions
                    )
                )
                amount = exchange.ledger.sellable(code, session, age)
                if not amount:
                    continue
                factor = prior_marks[code][1]
                order = personal_order(
                    order_id=f"{session}:SELL:{code}",
                    code=code,
                    raw_shares=amount,
                    prior_factor=factor,
                    direction=0,
                    start=start,
                    end=end,
                    cash_budget=0.0,
                    max_raw_buy_price=0.0,
                )
                order.personal_minimum_age = age
                order.personal_exit_reason = (
                    "RISK"
                    if risk_exit
                    else ("NORMAL_MAX_HOLDING_AGE" if age == 20 else "RANK_REPLACEMENT")
                )
                orders.append(order)
            if not exchange.risk_state.accepts_new_risk or not regular_rebalance:
                row["orders"] = [order.personal_id for order in orders]
                return TradeDecisionWO(orders, self)
            held_values = {
                code: float(current.get_stock_amount(code)) * prior_marks[code][0] for code in held
            }
            bonus_values = dict(getattr(current, "bonus_receivable_values", lambda: {})())
            dividend_receivable = float(getattr(current, "dividend_receivable_cny", 0))
            settlement_receivable = float(getattr(current, "settlement_receivable_cny", 0))
            total_equity_values = {
                code: held_values.get(code, 0) + bonus_values.get(code, 0)
                for code in set(held_values) | set(bonus_values)
            }
            cash = float(current.get_cash())
            nav = (
                cash
                + math.fsum(total_equity_values.values())
                + dividend_receivable
                + settlement_receivable
            )
            gross_room = max(
                float(Decimal(contract.risk.gross_equity_cap)) * nav
                - math.fsum(total_equity_values.values()),
                0.0,
            )
            slot_budget = float(Decimal(contract.risk.gross_equity_cap)) * nav / contract.topk
            theme_values: dict[str, float] = {}
            for code, value in total_equity_values.items():
                labels[code] = _theme_labels(
                    themes.get((signal_session, code)), signal_session, theme_budget_mode
                )
                for label in labels[code]:
                    theme_values[label] = theme_values.get(label, 0.0) + value
            exchange.configure_buy_limits(
                prior_nav=nav,
                prior_held_values=held_values,
                theme_labels=labels,
                bonus_receivable_values=bonus_values,
                dividend_receivable_cny=dividend_receivable,
                settlement_receivable_cny=settlement_receivable,
            )
            # Planned sells release neither cash, exposure nor names. A successful
            # sell can create a slot for a later decision; a failed sell never does.
            for code in eligible[: contract.topk]:
                if code in regulatory_blocked or code in held or code in bonus_values:
                    continue
                order_id = f"{session}:BUY:{code}"
                if not exchange.reserve_buy(order_id, code):
                    row["exclusions"].append(
                        {"instrument": code, "reason": "HELD_OR_RESERVED_NAME_LIMIT"}
                    )
                    continue
                mark, factor = prior_marks[code]
                theme_room = min(
                    max(
                        float(Decimal(contract.risk.correlated_theme_cap)) * nav
                        - theme_values.get(label, 0.0),
                        0.0,
                    )
                    for label in labels[code]
                )
                budget = min(
                    cash,
                    gross_room,
                    slot_budget,
                    float(Decimal(contract.risk.single_stock_cap)) * nav,
                    theme_room,
                )
                raw_limit = max(0, math.floor(budget / (mark / factor)))
                raw = (
                    exchange.raw_price_view.affordable(
                        code,
                        prior,
                        raw_limit=raw_limit,
                        cash_limit=budget,
                        fees=contract.fees,
                        fee_session=session,
                        field="$close",
                    )
                    if exchange.raw_price_view is not None
                    else affordable_raw_shares(
                        raw_limit=raw_limit,
                        factor=factor,
                        normalized_price=mark,
                        cash_limit=budget,
                        fees=contract.fees,
                        session=session,
                    )
                )
                if not raw:
                    exchange.cancel_buy(order_id)
                    row["exclusions"].append(
                        {"instrument": code, "reason": "PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE"}
                    )
                    continue
                planned_notional = (
                    exchange.raw_price_view.notional(code, prior, raw, field="$close")
                    if exchange.raw_price_view is not None
                    else Decimal(str(raw / factor * mark))
                )
                planned_value = float(planned_notional)
                planned_fee = float(contract.fees.calculate(planned_notional, 1, session)["total"])
                gate = cost_gate(contract.fees, planned_notional, session, policy)
                row["p2_planning"].append(
                    dict(
                        instrument=code,
                        order_id=order_id,
                        prior_signal_session=signal_session,
                        planned_raw_shares=raw,
                        planned_notional_cny=str(planned_notional),
                        prior_raw_close_cny=str(Decimal(str(mark)) / Decimal(str(factor))),
                        cash_budget_cny=str(budget),
                        gate=gate,
                        amount_basis="DECISION_KNOWN_PRIOR_CLOSE_PLANNED_RAW_LOT",
                    )
                )
                if not gate["accepted"]:
                    exchange.cancel_buy(order_id)
                    row["exclusions"].append(
                        {
                            "instrument": code,
                            "reason": "P2_ROUNDTRIP_COST_GATE",
                            "order_id": order_id,
                        }
                    )
                    continue
                orders.append(
                    personal_order(
                        order_id=order_id,
                        code=code,
                        raw_shares=raw,
                        prior_factor=factor,
                        direction=1,
                        start=start,
                        end=end,
                        cash_budget=budget,
                        max_raw_buy_price=mark
                        / factor
                        * (1 + float(Decimal(contract.max_buy_gap_fraction))),
                    )
                )
                cash -= planned_value + planned_fee
                gross_room -= planned_value
                for label in labels[code]:
                    theme_values[label] = theme_values.get(label, 0.0) + planned_value
            row.update(
                prior_nav=nav,
                prior_cash=float(current.get_cash()),
                orders=[order.personal_id for order in orders],
            )
            return TradeDecisionWO(orders, self)

    return PersonalFiveStockStrategy(
        signal=scores, risk_degree=float(Decimal(contract.risk.gross_equity_cap))
    )


def run_p2_portfolio(*, policy: P2Policy, **kwargs: Any) -> dict[str, Any]:
    """Use the original executor with a private per-call strategy dependency."""
    require(type(policy) is P2Policy, "P2_POLICY_REQUIRED")
    if policy.policy_id == "PARENT_C0":
        return original_portfolio.run_personal_portfolio(**kwargs)
    original = original_portfolio.run_personal_portfolio
    local_globals = dict(original.__globals__)
    local_globals["build_strategy"] = partial(build_strategy, policy=policy)
    runner = FunctionType(
        original.__code__,
        local_globals,
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    runner.__kwdefaults__ = original.__kwdefaults__
    return runner(**kwargs)
