"""Separate the cost of repricing fixed fills from the observed pressure replay."""

from collections import Counter
from decimal import Decimal

from attribute_native_s1 import ZERO, close, number, open_mark, require

from qtrade.research.personal.fees import FeeBand, FeeSchedule


def fill_quantities(orders):
    groups = Counter()
    for order in orders:
        shares, direction = order["raw_shares"], order["direction"]
        require(type(shares) is int and shares >= 0 and type(direction) is int and direction in (0, 1),
                "Invalid native fill quantity or side")
        if shares:
            groups[order["session"], order["instrument"], direction] += shares
    return groups


def reprice_pressure(base_orders, pressure_orders, fee_terms, base_bps, pressure_bps, observed_net_change):
    """Reprice the original fills without moving trade dates, amounts, or marks."""
    require(type(base_bps) is int and type(pressure_bps) is int and 0 <= base_bps < pressure_bps < 10000,
            "Expected an adverse pressure increment")
    base, stress = (fill_quantities(orders) for orders in (base_orders, pressure_orders))
    changed = sorted(key for key in base.keys() | stress.keys() if base[key] != stress[key])
    first = changed[0][0] if changed else None
    report = {
        "base_slippage_bps_per_side": base_bps,
        "pressure_slippage_bps_per_side": pressure_bps,
        "observed_native_net_change_cny": number(observed_net_change),
        "fill_group_basis": "SESSION_INSTRUMENT_SIDE_AGGREGATE_RAW_SHARES",
        "changed_fill_groups": len(changed),
        "first_fill_quantity_change_session": first,
        "first_session_changed_fills": [
            {"instrument": code, "direction": direction, "base_raw_shares": base[day, code, direction],
             "pressure_raw_shares": stress[day, code, direction]}
            for day, code, direction in changed if day == first
        ],
    }
    fixed = {"state": "UNVERIFIED_RAW_OPEN", "additional_slippage_cny": None,
             "brokerage_fee_change_cny": None, "cash_effect_cny": None,
             "execution_path_and_interaction_cny": None}
    fills = [order for order in base_orders if order["raw_shares"]]
    marks = [open_mark(order) for order in fills]
    missing = [{"session": order["session"], "instrument": order["instrument"], "order_id": order["order_id"]}
               for order, mark in zip(fills, marks, strict=True) if mark is None]
    if missing:
        return {**report, "fixed_fills": {**fixed, "unverified_raw_opens": missing}}

    fees = FeeSchedule(**{**fee_terms, "bands": tuple(FeeBand(**row) for row in fee_terms["bands"])})
    base_rate, stress_rate = (Decimal(bps) / 10000 for bps in (base_bps, pressure_bps))
    slip_change, fee_change = ZERO, ZERO
    for order, mark in zip(fills, marks, strict=True):
        direction, day = order["direction"], order["session"]
        raw = mark * order["raw_shares"]
        sign = 1 if direction == 1 else -1
        base_value = raw * (1 + sign * base_rate)
        stress_value = raw * (1 + sign * stress_rate)
        require(order["slippage_bps_per_side"] == base_bps, "Fixed fill slippage basis differs")
        close(base_value, order["trade_value"], "Fixed fill RAW notional differs")
        close(fees.calculate(str(order["trade_value"]), direction, day)["total"], order["fee"],
              "Fixed fill native fee differs")
        slip_change += raw * (stress_rate - base_rate)
        # Native P3 converts its notional to a float before applying FeeSchedule.
        fee_change += fees.calculate(str(float(stress_value)), direction, day)["total"] - number(order["fee"])
    effect = -slip_change - fee_change
    return {
        **report,
        "fixed_fills": {
            "state": "REPRICED",
            "base_fills_repriced": len(fills),
            "additional_slippage_cny": slip_change,
            "brokerage_fee_change_cny": fee_change,
            "cash_effect_cny": effect,
            "execution_path_and_interaction_cny": report["observed_native_net_change_cny"] - effect,
        },
    }
