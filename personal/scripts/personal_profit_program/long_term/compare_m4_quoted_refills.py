"""Compare the quoted, one-lot-affordable subset with its same-window ETF."""

import argparse
import json
from decimal import Decimal
from pathlib import Path
from statistics import mean

from attribute_native_s1 import pin, require


def compare(capacity_path, window_path):
    with capacity_path.open(encoding="utf-8") as stream:
        capacity = json.load(stream)["events"]
    with window_path.open(encoding="utf-8") as stream:
        windows = json.load(stream)["events"]
    require(len(capacity) == len(windows) == 20, "Full original event set required")
    result = []
    for cap, window in zip(capacity, windows, strict=True):
        require(
            (cap["review"], cap["next_session"]) == (window["review"], window["entry_session"]),
            "Review or refreshed-signal date changed",
        )
        names = cap["candidates"]
        same_names = [r["instrument"] for r in names]
        require(
            same_names == [r["instrument"] for r in window["stock_windows"]]
            and len(set(same_names)) == len(same_names),
            "Candidate names or precedence differ",
        )
        gross = []
        matched = []
        for row, mark in zip(names, window["stock_windows"], strict=True):
            if (
                row["one_lot_passes_cost_and_quote_checks"] is True
                and mark["gross_return"] is not None
            ):
                gross.append(Decimal(str(mark["gross_return"])))
                matched.append(row["instrument"])
        benchmark = Decimal(str(window["etf_gross_return"]))
        result.append(
            {
                "review": cap["review"],
                "matched": matched,
                "mean_stock_gross": str(mean(gross)) if gross else None,
                "etf_gross": str(benchmark),
                "gross_excess": str(mean(gross) - benchmark) if gross else None,
            }
        )
    included = [e for e in result if e["matched"]]
    excess = [Decimal(e["gross_excess"]) for e in included]
    return {
        "scope": "OBSERVED_ONE_LOT_CAPACITY_AND_QUOTED_ENDPOINTS_NO_PORTFOLIO",
        "sha256": {p.name: pin(p) for p in (capacity_path, window_path)},
        "observations": sum(len(e["matched"]) for e in included),
        "covered_events": len(included),
        "total_events": len(result),
        "positive_excess_events": sum(r > 0 for r in excess),
        "event_equal_weight_stock_gross": str(
            mean(Decimal(e["mean_stock_gross"]) for e in included)
        ),
        "event_equal_weight_etf_gross": str(mean(Decimal(e["etf_gross"]) for e in included)),
        "event_equal_weight_gross_excess": str(mean(excess)),
        "events": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capacity", "windows", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    report = compare(args.capacity, args.windows)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
