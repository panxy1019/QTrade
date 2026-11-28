"""Test one fixed M4 rank-boundary screen using the reconciled historical entry cohorts."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median


def pin(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def score_margins(path):
    dates = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            dates[row["session"]].append(row)
    eligible = {}
    if len(dates) != 44:
        raise ValueError("Expected original 44 scheduled reviews")
    for day, rows in dates.items():
        rows.sort(key=lambda row: int(row["rank"]))
        if [row["rank"] for row in rows] != ["1", "2", "3", "4", "5"]:
            raise ValueError(f"Invalid score head on {day}")
        if len({row["signal"] for row in rows}) != 1 or rows[0]["signal"] >= day:
            raise ValueError(f"Signal clock is invalid on {day}")
        risk = {row["risk_accepts_new"] for row in rows}
        if risk == {"False"}:
            continue
        if risk != {"True"}:
            raise ValueError(f"Risk clock differs within {day}")
        scores = [Decimal(row["score"]) for row in rows]
        if any(not x.is_finite() for x in scores) or scores != sorted(scores, reverse=True):
            raise ValueError(f"Frozen ranks are incompatible with scores on {day}")
        spread = scores[0] - scores[-1]
        eligible[day] = (scores[2] - scores[3]) / spread if spread else Decimal(0)
    return eligible


def screen(review, attribution, protocol):
    margins = score_margins(review)
    training = [value for day, value in margins.items() if day.startswith("2025")]
    if len(training) != 25 or len(margins) != 33:
        raise ValueError("Original eligible review scope is required")
    threshold = median(training)
    by_day = json.loads(attribution.read_bytes())["by_entry_date_ex_dividends"]
    if not set(by_day) <= margins.keys():
        raise ValueError("Filled day outside risk-eligible frozen decisions")
    decisions, summary = {}, {}
    for year in ("2025", "2026"):
        cohorts = {"retained": [], "cash": []}
        for day, margin in sorted(margins.items()):
            if day.startswith(year):
                kind = "retained" if margin >= threshold else "cash"
                decisions[day] = {"score_margin": str(margin), "screen": kind, "filled": day in by_day}
                cohorts[kind].append(day)
        for kind, days in cohorts.items():
            filled = [by_day[key] for key in days if key in by_day]
            net = sum((Decimal(r["stock_net_ex_dividends"]) for r in filled), Decimal(0))
            active = sum((Decimal(r["stock_net_less_etf_ex_dividends"]) for r in filled), Decimal(0))
            cohorts[kind] = {"risk_eligible_review_days": len(days), "entry_days": len(filled),
                             "net_ex_dividends": str(net), "net_less_etf_ex_dividends": str(active)}
        summary[year] = cohorts
    y25, y26 = summary["2025"], summary["2026"]
    gates = {
        "at_least_two_entry_days_in_each_group_and_year": all(
            group["entry_days"] >= 2 for year in summary.values() for group in year.values()),
        "retained_stock_net_positive_both_years": all(
            Decimal(year["retained"]["net_ex_dividends"]) > 0 for year in summary.values()),
        "retained_2026_net_above_matching_etf": Decimal(y26["retained"]["net_less_etf_ex_dividends"]) > 0,
        "cash_group_confirmed_loss_2026_and_combined": Decimal(y26["cash"]["net_ex_dividends"]) < 0
        and Decimal(y25["cash"]["net_ex_dividends"]) + Decimal(y26["cash"]["net_ex_dividends"]) < 0,
    }
    return {
        "state": "QUALIFIED_FOR_NATIVE_COUNTERFACTUAL" if all(gates.values()) else "REJECT_HISTORICAL_SCREEN",
        "threshold_from_prior_2025_scores_only": str(threshold), "periods": summary, "gates": gates,
        "decisions": decisions, "prior_history_already_observed": True,
        "inputs_sha256": {str(path): pin(path) for path in (review, attribution, protocol)},
        "scope": "FIXED_ORIGINAL_FILLS_DIAGNOSTIC_FULL_COUNTERFACTUAL_PATH_NOT_RUN",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("review", "attribution", "protocol", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    result = screen(args.review, args.attribution, args.protocol)
    with args.output.open("x", encoding="utf8") as target:
        json.dump(result, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
