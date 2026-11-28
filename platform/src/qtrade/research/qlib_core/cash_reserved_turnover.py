"""Independent prior-session cash constraint over the frozen turnover targets.

This is a new policy identity. The reviewed delegate still owns targets and
age/halt floors. Native Qlib alone applies next-open eligibility, capacity, lots,
fees and fills; the original cash/accounting rejection remains mandatory.
"""

from __future__ import annotations

import copy
import math
from decimal import Decimal
from numbers import Integral, Real
from typing import Any

from . import adaptive_policies
from .prior_close_cash_reserve import BUY, SCHEMA, SELL, scale_buy_intents

ID = "turnover_target_10pct_cash_reserve_v1"
IDENTITY = ID
BASE_POLICY = "turnover_target_10pct"


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("TURNOVER_CASH_RESERVE_" + code)


def specification(identity: str = ID) -> dict[str, Any]:
    _require(identity == IDENTITY, "POLICY_ID")
    return {
        **adaptive_policies.specification(BASE_POLICY),
        "id": IDENTITY,
        "base_policy_id": BASE_POLICY,
        "target_logic": "EXACT_FROZEN_BASE_POLICY_TARGETS",
        "order_constraint_schema": SCHEMA,
        "order_constraint": "POST_AGE_HALT_SELL_FEE_RESERVE_THEN_BUY_CASH_CAP",
        "sell_fee_reserve": "NONZERO_PERMITTED_SELL_COUNT_TIMES_MIN_COST",
        "sell_fee_bound_requires_rate_range": [0.0, 1.0],
        "sell_proceeds_credited_cny": 0,
        "sell_quantities_changed": False,
        "native_cash_and_accounting_acceptance_still_required": True,
        "unknown_next_open_affordability_guaranteed": False,
        "execution_day_prices_or_flags_used": False,
    }


def build_strategy(
    identity: str,
    prediction: Any,
    quotes: Any,
    raw_closes: Any,
    decision_audit: list[dict[str, Any]],
) -> Any:
    """Reuse base targets; the portfolio driver installs the final wrapper.

    The wrapper must be installed after the confirmed-halt generator has replaced
    the base generator. Factory installation here would be overwritten there.
    """
    specification(identity)
    return adaptive_policies.build_strategy(
        BASE_POLICY, prediction, quotes, raw_closes, decision_audit
    )


def wrap_order_generator(
    delegate: Any,
    quotes: Any,
    costs: dict[str, Any],
    decision_audit: list[dict[str, Any]],
) -> Any:
    """Constrain only BUY intents from the reviewed age/halt-aware delegate."""
    _require(
        callable(getattr(delegate, "generate_order_list_from_target_weight_position", None)),
        "DELEGATE",
    )
    _require(
        tuple(quotes.index.names) == ("instrument", "datetime") and not quotes.index.has_duplicates,
        "QUOTE_INDEX",
    )
    _require(type(costs) is dict, "COSTS")
    for name in ("buy_cost_bps", "sell_cost_bps", "min_cost"):
        _require(
            type(costs.get(name)) in {int, float}
            and math.isfinite(costs[name])
            and costs[name] >= 0,
            "COSTS",
        )
    _require(costs["sell_cost_bps"] <= 10000, "SELL_RATE_BOUND")
    buy_bps, sell_bps, min_cost = (costs["buy_cost_bps"], costs["sell_cost_bps"], costs["min_cost"])

    class PriorCloseCashReserveGenerator:
        def generate_order_list_from_target_weight_position(
            self,
            current: Any,
            trade_exchange: Any,
            target_weight_position: Any,
            risk_degree: float,
            pred_start_time: Any,
            pred_end_time: Any,
            trade_start_time: Any,
            trade_end_time: Any,
        ) -> list[Any]:
            original = delegate.generate_order_list_from_target_weight_position(
                current,
                trade_exchange,
                target_weight_position,
                risk_degree,
                pred_start_time,
                pred_end_time,
                trade_start_time,
                trade_end_time,
            )
            _require(type(original) is list, "DELEGATE_ORDERS")
            _require(
                bool(decision_audit) and type(decision_audit[-1]) is dict,
                "DECISION_AUDIT",
            )
            signal_day = pred_start_time.normalize()
            signal_session = signal_day.date().isoformat()
            _require(
                decision_audit[-1].get("signal_session") == signal_session,
                "SIGNAL_SESSION_BINDING",
            )
            raw_cash = current.get_cash()
            _require(
                isinstance(raw_cash, Real)
                and not isinstance(raw_cash, bool)
                and math.isfinite(raw_cash)
                and raw_cash >= 0,
                "OPENING_CASH",
            )
            opening_cash = float(raw_cash)
            intents: list[dict[str, Any]] = []
            closes: dict[str, float] = {}
            factors: dict[str, float] = {}
            sell_count = 0
            for order in original:
                _require(
                    isinstance(order.amount, Real)
                    and not isinstance(order.amount, bool)
                    and math.isfinite(order.amount)
                    and order.amount >= 0
                    and isinstance(order.direction, Integral)
                    and not isinstance(order.direction, bool)
                    and order.direction in {BUY, SELL},
                    "DELEGATE_ORDER",
                )
                intents.append(
                    {
                        "instrument": order.stock_id,
                        "direction": int(order.direction),
                        "amount": float(order.amount),
                    }
                )
                if order.direction == SELL and order.amount > 0:
                    sell_count += 1
                if order.direction == BUY and order.amount > 0:
                    key = (order.stock_id, signal_day)
                    _require(key in quotes.index, "SIGNAL_QUOTE_REQUIRED")
                    # The only quote cells this constraint reads are these two
                    # authenticated signal-session cells. No stale mark fallback.
                    closes[order.stock_id] = float(quotes.loc[key, "$close"])
                    factors[order.stock_id] = float(quotes.loc[key, "$factor"])
            # For 0 <= sell_rate <= 1 and any actual nonnegative partial notional
            # v: max(v*sell_rate, min_cost)-v <= min_cost. Zero fills cost zero.
            # Reserve the whole bound without advancing any planned SELL income.
            sell_reserve = Decimal(sell_count) * Decimal(str(min_cost))
            buy_cash = max(Decimal(str(opening_cash)) - sell_reserve, Decimal(0))
            derived_cash = float(buy_cash)
            if Decimal(str(derived_cash)) > buy_cash:
                derived_cash = math.nextafter(derived_cash, 0.0)
            constrained = scale_buy_intents(
                intents,
                cash=derived_cash,
                prior_closes=closes,
                prior_factors=factors,
                buy_cost_bps=buy_bps,
                min_cost=min_cost,
                signal_session=signal_session,
            )
            emitted, suppressed = [], []
            for old, before, after in zip(original, intents, constrained["intents"], strict=True):
                if before["direction"] == SELL:
                    _require(after == before, "SELL_CHANGED")
                    emitted.append(old)
                elif before["amount"] > 0 and after["amount"] == 0:
                    suppressed.append(dict(before))
                elif after["amount"] != before["amount"]:
                    revised = copy.copy(old)
                    revised.amount = after["amount"]
                    emitted.append(revised)
                else:
                    emitted.append(old)
            decision_audit[-1]["cash_reserve_policy"] = {
                "parameters": specification(),
                "base_target_audit_parameters": decision_audit[-1].get("parameters"),
                "signal_session": signal_session,
                "opening_cash_cny": opening_cash,
                "nonzero_permitted_sell_intent_count": sell_count,
                "sell_cost_bps": sell_bps,
                "reserved_sell_partial_fill_fee_deficit_cny": float(sell_reserve),
                "derived_buy_cash_budget_cny": derived_cash,
                "helper_prior_cash_is_derived_budget_not_ledger_cash": True,
                "sell_proceeds_credited_cny": 0,
                "sell_orders_and_ordering_preserved": True,
                "actual_native_fees_changed": False,
                "native_exchange_changed": False,
                "native_sell_cash_rejection_still_required": True,
                "suppressed_buy_intents": suppressed,
                "planned_cash_suppression_count": len(suppressed),
                "suppression_is_native_rejection": False,
                "emitted_order_count": len(emitted),
                "buy_reserve": constrained["audit"],
                "account_cash_mutated": False,
                "execution_day_prices_or_flags_used": False,
                "unknown_next_open_affordability_guaranteed": False,
                "native_cash_and_accounting_acceptance_still_required": True,
            }
            return emitted

    return PriorCloseCashReserveGenerator()
