"""Compare H5 signal heads on the same eligible decisions of the original account."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean


def load_heads(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["cohort"] == "PRIOR_ELIGIBLE" and row["top_n"] == "3"]
    heads = {row["session"]: row for row in rows}
    if len(heads) != len(rows) or len(rows) != 440:
        raise ValueError("Expected 440 original top-three daily decision rows")
    return heads


def summarize(baseline, overlay):
    groups = defaultdict(list)
    opportunities = defaultdict(int)
    for session, first in baseline.items():
        second = overlay[session]
        for key in ("signal_session", "evaluation_asof", "period", "risk_accepts_new"):
            if first[key] != second[key]:
                raise ValueError(f"Different frozen decision context on {session}")
        year = session[:4]
        for label in (year, year + ("_open_to_new" if first["risk_accepts_new"] == "True" else "_new_risk_blocked")):
            opportunities[label] += 1
            if first["head_evaluated"] == second["head_evaluated"] == "3":
                groups[label].append((float(first["head_mean_gross_h5"]), float(second["head_mean_gross_h5"])))
    return {
        label: {
            "decisions": count,
            "common_full_top3_h5_days": len(groups[label]),
            "original_gross": mean(a for a, _ in groups[label]) if groups[label] else None,
            "low_vol_gross": mean(b for _, b in groups[label]) if groups[label] else None,
            "mean_difference": mean(b - a for a, b in groups[label]) if groups[label] else None,
            "low_vol_higher_days": sum(b > a for a, b in groups[label]),
        }
        for label, count in sorted(opportunities.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "overlay", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    baseline, overlay = load_heads(args.baseline), load_heads(args.overlay)
    if baseline.keys() != overlay.keys():
        raise ValueError("Different session clocks")
    result = {
        "scope": "COMMON_FULL_PRIOR_ELIGIBLE_TOP3_H5_ON_FROZEN_M4_DECISIONS",
        "baseline": str(args.baseline), "overlay": str(args.overlay),
        "gross_uncompounded_no_execution_fees_or_order_receipts": True,
        "periods": summarize(baseline, overlay),
    }
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
