"""Explain fully cash archived M4 closes using the recorded prior-close risk state."""

import argparse
from collections import Counter
from decimal import Decimal
from itertools import groupby
import json
from pathlib import Path

from attribute_native_s1 import benchmark_window, close, load_etf, number, read, require


RECEIPT = "7c2c5279a2d6d8733d3b21d303f44c25d6c238f5f20dac0ce7a32c74457c01ae"
ETF = "96452fc881faf592af9d47b94f6afe0694b3242b9de1fd54f11bd234255a3db3"


def audit(native, receipt, benchmark):
    pins = {}
    known = read(receipt, pins, RECEIPT)["verified_artifacts_sha256"]

    def rows(name, field):
        return read(native / name, pins, known[name])[field]

    positions = rows("positions.json", "positions")
    decisions = rows("decisions.json", "decisions")
    risks = rows("risk.json", "observations")
    etf = load_etf(benchmark, ETF, pins)
    days = [p["session"] for p in positions]
    require(len(days) == 440 and sorted(set(days)) == days, "Invalid archived M4 calendar")
    counts = Counter()
    states = []
    triggers = []
    allow = True
    for p, decision, risk in zip(positions, decisions, risks, strict=True):
        require(p["session"] == decision["session"] == risk["session"], "Calendar mismatch")
        require(decision["risk_accepts_new"] is allow, "Decision differs from prior closing risk")
        close(p["net_asset_value"], risk["nav"], "Closing risk NAV differs from portfolio")
        flat = not p["holdings"] and all(number(p[key]) == 0 for key in (
            "market_value", "bonus_receivable_value_cny", "dividend_receivable_cny",
            "settlement_receivable_cny"))
        if flat:
            close(p["cash"], risk["nav"], "Unexplained value in cash-only portfolio")
        state = ("allowed" if allow else "blocked") + ("_cash" if flat else "_invested_or_receivable")
        states.append(state)
        counts[state] += 1
        if risk["stop_new"] and allow:
            triggers.append({k: risk[k] for k in ("session", "high_water", "nav", "drawdown", "halted")})
        allow = not (risk["stop_new"] or risk["halted"])

    spells = []
    for state, grouped in groupby(range(len(days)), key=states.__getitem__):
        if not state.endswith("_cash"):
            continue
        indices = list(grouped)
        start, end = indices[0], indices[-1]
        # Cash status is observed at the close. Measure only subsequent observable openings.
        entry = days[start + 1] if start + 1 < len(days) else None
        exit_day = days[min(end + 1, len(days) - 1)]
        change = None
        if entry and entry < exit_day:
            delta, reason = benchmark_window(etf, entry, exit_day, Decimal(1))
            require(delta is not None, reason)
            change = str(delta)
        review = decisions[start]
        order_sides = Counter(order.split(":")[1] for order in review["orders"])
        exclusions = Counter(row["reason"] for row in review["exclusions"])
        spells.append({"state": state, "first_close": days[start], "last_close": days[end],
                       "first_day_scheduled_review": review["rebalance"],
                       "first_day_order_sides": dict(order_sides),
                       "first_day_exclusions": dict(exclusions),
                       "closes": len(indices), "entry_open": entry, "exit_open": exit_day,
                       "etf_gross_return": change, "terminal_censored": end == len(days) - 1,
                       "first_cash_cny": positions[start]["cash"], "last_cash_cny": positions[end]["cash"]})
    return {"scope": "ARCHIVED_M4_CLOSE_STATE_AND_SUBSEQUENT_HFQ_OPEN_BENCHMARK",
            "input_sha256": {Path(k).name: v for k, v in pins.items()}, "sessions": len(days),
            "closing_state_counts": dict(sorted(counts.items())), "stop_new_triggers": triggers,
            "cash_spells": spells, "halted_closes": sum(r["halted"] for r in risks),
            "last_drawdown": risks[-1]["drawdown"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("native", "receipt", "benchmark", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.native, args.receipt, args.benchmark)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
