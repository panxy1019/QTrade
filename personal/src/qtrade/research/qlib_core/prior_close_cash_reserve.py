"""Proposed buy-budget constraint, deliberately not wired to an existing policy.

Apply only AFTER the existing reviewed generator has enforced age/halt rules.
Amounts and prices use the same adjusted units, so their product is CNY.
This helper reserves estimated BUY fees against existing cash and scales only
BUY intents. It never borrows planned SELL proceeds or changes SELL quantities.
The new proposal also reserves the CNY equivalent of native Qlib's 0.1 raw-share
rounding allowance, using prior closes/factors only, rounded upward to cents.

Estimates use verified signal-day closes, not execution-day prices. They cannot
guarantee affordability at an unknown next open, nor certify SELL-side cash
effects. Native Exchange and the original cash/position/accounting guards must
still accept every actual result. This is not a ledger or Exchange repair.
"""

from __future__ import annotations

import math
from datetime import date
from decimal import ROUND_CEILING, Decimal, localcontext
from typing import Any

SCHEMA = "qtrade.qlib-core-prior-close-buy-cash-reserve.v1"
BUY, SELL = 1, 0
NATIVE_RAW_SHARE_ROUNDING_ALLOWANCE = Decimal("0.1")


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("PRIOR_CLOSE_CASH_RESERVE_" + code)


def _number(value: Any, code: str) -> Decimal:
    require(type(value) in {int, float} and math.isfinite(value) and value >= 0, code)
    return Decimal(str(value))


def scale_buy_intents(
    intents: list[dict[str, Any]],
    *,
    cash: float,
    prior_closes: dict[str, float],
    prior_factors: dict[str, float],
    buy_cost_bps: float,
    min_cost: float,
    signal_session: str,
) -> dict[str, Any]:
    """Pure proposal: preserve input order/SELLs, return separately audited BUYs.

    Caller must authenticate source, units and signal_session, and must supply
    post-age/halt generator intents. This mathematical function cannot attest
    provenance. A zero budget does not bypass missing-price validation.
    """
    require(
        type(signal_session) is str
        and date.fromisoformat(signal_session).isoformat() == signal_session,
        "SIGNAL_SESSION",
    )
    require(
        type(intents) is list and type(prior_closes) is dict and type(prior_factors) is dict,
        "INPUT_TYPES",
    )
    available = _number(cash, "CASH")
    rate = _number(buy_cost_bps, "BUY_COST_BPS") / Decimal(10000)
    floor = _number(min_cost, "MIN_COST")
    copied, buys, seen = [], [], set()
    with localcontext() as context:
        context.prec = 60
        for row in intents:
            require(
                type(row) is dict and set(row) == {"instrument", "direction", "amount"},
                "INTENT_FIELDS",
            )
            code, direction = row["instrument"], row["direction"]
            require(type(code) is str and bool(code) and code not in seen, "INSTRUMENT")
            require(type(direction) is int and direction in {BUY, SELL}, "DIRECTION")
            quantity = _number(row["amount"], "AMOUNT")
            seen.add(code)
            copied.append(dict(row))
            if direction == BUY and quantity > 0:
                require(code in prior_closes, "SIGNAL_CLOSE_REQUIRED")
                price = _number(prior_closes[code], "SIGNAL_CLOSE_REQUIRED")
                require(price > 0, "SIGNAL_CLOSE_REQUIRED")
                require(code in prior_factors, "SIGNAL_FACTOR_REQUIRED")
                factor = _number(prior_factors[code], "SIGNAL_FACTOR_REQUIRED")
                require(factor > 0, "SIGNAL_FACTOR_REQUIRED")
                notional = quantity * price
                require(math.isfinite(float(notional)), "NOTIONAL_RANGE")
                precision = (NATIVE_RAW_SHARE_ROUNDING_ALLOWANCE * price / factor).quantize(
                    Decimal("0.01"), rounding=ROUND_CEILING
                )
                buys.append(
                    (
                        len(copied) - 1,
                        quantity,
                        price,
                        notional,
                        max(floor, notional * rate),
                        precision,
                    )
                )
        original_notional = sum((row[3] for row in buys), Decimal(0))
        estimated_fees = sum((row[4] for row in buys), Decimal(0))
        # Upward cents rounding is a planning reserve only. Actual Qlib fees
        # remain the original native max(rate*actual_value, min_cost), unrounded.
        reserved_fees = estimated_fees.quantize(Decimal("0.01"), rounding=ROUND_CEILING)
        reserved_precision = sum((row[5] for row in buys), Decimal(0))
        total_reserve = reserved_fees + reserved_precision
        budget = max(available - total_reserve, Decimal(0))
        scale = min(Decimal(1), budget / original_notional) if buys else Decimal(1)
        if scale < 1:
            for offset, quantity, *_ in buys:
                amount = float(quantity * scale)
                copied[offset]["amount"] = math.nextafter(amount, 0.0) if amount > 0 else 0.0
        after_notional = sum(
            (Decimal(str(copied[offset]["amount"])) * price for offset, _, price, *_ in buys),
            Decimal(0),
        )
        require(after_notional <= budget or scale == 1, "ROUNDED_BUDGET")
        reduced = sum(copied[offset]["amount"] < intents[offset]["amount"] for offset, *_ in buys)
        audit = {
            "schema_version": SCHEMA,
            "constraint": "BUY_FEE_AND_PRIOR_CLOSE_LOT_PRECISION_RESERVE_THEN_BUY_CASH_CAP",
            "signal_session": signal_session,
            "price_basis": "CALLER_VERIFIED_SIGNAL_DAY_CLOSE_NO_EXECUTION_PRICE",
            "requires_post_age_halt_generator_intents": True,
            "prior_cash_cny": cash,
            "buy_cost_bps": buy_cost_bps,
            "min_cost_cny": min_cost,
            "buy_intent_count": len(buys),
            "sell_intent_count": sum(row["direction"] == SELL for row in intents),
            "original_buy_notional_cny": float(original_notional),
            "original_estimated_buy_fees_cny": float(estimated_fees),
            "reserved_buy_fees_cny": float(reserved_fees),
            "native_raw_share_rounding_allowance": str(NATIVE_RAW_SHARE_ROUNDING_ALLOWANCE),
            "precision_reserve_basis": (
                "PRIOR_CLOSE_DIV_PRIOR_FACTOR_TIMES_0_1_RAW_SHARE_CEIL_CENT_EACH_BUY"
            ),
            "precision_reserve_by_instrument_cny": {
                copied[row[0]]["instrument"]: float(row[5]) for row in buys
            },
            "reserved_lot_precision_cny": float(reserved_precision),
            "reserved_total_cny": float(total_reserve),
            "buy_notional_budget_cny": float(budget),
            "proportional_buy_scale": float(scale),
            "adjusted_prior_close_buy_notional_cny": float(after_notional),
            "reduced_buy_intent_count": reduced,
            "zeroed_buy_intent_count": sum(copied[offset]["amount"] == 0 for offset, *_ in buys),
            "sell_proceeds_credited_cny": 0,
            "sell_intents_changed": False,
            "sell_costs_reserved_or_cash_effect_certified": False,
            "planned_age_or_halt_constraints_relaxed": False,
            "native_lot_rounding_changed": False,
            "execution_day_prices_or_flags_used": False,
            "unknown_next_open_affordability_guaranteed": False,
            "native_cash_and_accounting_acceptance_still_required": True,
            "actual_account_balance_modified": False,
        }
    return {"intents": copied, "audit": audit}
