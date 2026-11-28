"""Trace changes in the sign of matched M4 review outcomes across horizons and costs."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from attribute_native_s1 import number, require
from audit_economic_h10_rows import BUDGET, SLIPPAGE, read, verify
from audit_h10_regime_affordability import PINS

REFERENCE = "74c95f84496fb9f2a156244a4ce38f10e73a94c8c9bd57bd9e78948e87980206"


def review_leaders(daily):
    summary = Counter()
    observations = []
    for day, rows in sorted(daily.items()):
        require(sorted(r[0] for r in rows) == list(range(1, 6)), "Incomplete five-name review")
        leaders = []
        for column in range(1, 5):
            best = max(row[column] for row in rows)
            leaders.append(sorted(row[0] for row in rows if row[column] == best))
        for label, first, last in (
            ("horizon_changed", 0, 1),
            ("slot_economics_changed", 1, 2),
            ("friction_changed", 2, 3),
            ("h5_to_h10_net_changed", 0, 3),
        ):
            summary[label] += set(leaders[first]).isdisjoint(leaders[last])
        observations.append({"entry": day, "leader_ranks_by_stage": leaders})
    return {
        "complete_five_name_reviews": len(observations),
        "disjoint_leader_sets": dict(summary),
        "reviews": observations,
    }


def audit(reference, review):
    original = read(verify(reference, REFERENCE))
    with verify(review, PINS["review-candidates.csv"]).open(
        encoding="utf-8-sig", newline=""
    ) as src:
        eligible = {
            (r["session"], r["instrument"]): r
            for r in csv.DictReader(src)
            if r["risk_accepts_new"] == "True"
        }
    paths = Counter()
    cash = Counter()
    outside = []
    days = set()
    daily = defaultdict(list)
    friction_flips = 0
    for row in original["rows"]:
        key = row["entry_session"], row["instrument"]
        r = eligible.pop(key)
        days.add(key[0])
        require(
            r["signal"] == row["signal_session"] and int(r["rank"]) == row["frozen_rank"],
            "Signal clock or native review rank differs",
        )
        filled = row["state"] == "RAW_PRICE_AND_FEES_OBSERVED"
        require(filled or row["state"] == "KNOWN_UNAFFORDABLE", "Unexpected slot outcome")
        net = number(row["label"]) * BUDGET
        if filled:
            qty = number(row["shares"])
            opened, closed = number(row["raw_buy_cny"]), number(row["raw_sell_cny"])
            dividends = sum(number(a["cash_net_cny"]) for a in row["cash_entitlements"])
            gross = qty * (closed - opened) + dividends
            charges = (
                qty * (opened + closed) * SLIPPAGE
                + number(row["buy_fee_cny"])
                + number(row["sell_fee_cny"])
            )
            require(
                net == number(row["net_cny"]) == gross - charges, "Native slot economics differ"
            )
            friction_flips += gross > 0 >= net
        else:
            require(net == 0, "Known unaffordable slot must retain its zero label")
            gross = net
        if r["h5_status"] == r["h10_status"] == "OUTSIDE_REPORT_WINDOW":
            outside.append({"entry": key[0], "instrument": key[1], "state": row["state"]})
            continue
        require(
            r["h5_status"] == r["h10_status"] == "VALID"
            and key[0] < r["h5_endpoint"] < r["h10_endpoint"],
            "Unmatched horizon endpoints",
        )
        h5 = number(r["h5_gross"])
        stages = (h5, number(r["h10_gross"]), gross, net)
        daily[key[0]].append((row["frozen_rank"], *stages))
        if filled:
            require(r["h10_endpoint"] == row["endpoint"], "Native H10 endpoint differs")
            paths["".join("+" if value > 0 else "0" for value in stages)] += 1
        else:
            cash["positive_h5" if h5 > 0 else "nonpositive_h5"] += 1
    require(not eligible and len(original["rows"]) == 165, "Reference cohort coverage differs")
    return {
        "input_sha256": {reference.name: REFERENCE, review.name: PINS["review-candidates.csv"]},
        "scope": "ARCHIVED_FROZEN_M4_REVIEW_SLOTS_NOT_PAIRED_MODEL_PERFORMANCE",
        "reference_rows": len(original["rows"]),
        "review_sessions": len(days),
        "stage_order": [
            "h5_hfq_open_gross",
            "h10_hfq_open_gross",
            "h10_raw_price_with_net_dividends_before_friction",
            "h10_net_per_slot",
        ],
        "sign_convention": "+ is positive; 0 includes zero and negative",
        "filled_common_horizon_rows": sum(paths.values()),
        "paths": dict(sorted(paths.items())),
        "known_cash_with_comparable_h5": dict(cash),
        "ex_post_within_review_leaders": review_leaders(daily),
        "outside_original_review_report": outside,
        "original_full_filled_comparison": original["match_to_saved_h5"]["sample_counts"],
        "all_filled_positive_to_nonpositive_from_h10_friction": friction_flips,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "review", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.reference, args.review)
    with args.output.open("x", encoding="utf-8", newline="\n") as dst:
        json.dump(report, dst, ensure_ascii=False, indent=2, allow_nan=False)
        dst.write("\n")
