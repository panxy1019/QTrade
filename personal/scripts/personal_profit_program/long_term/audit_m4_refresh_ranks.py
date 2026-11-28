"""Check all capacity exclusions against confirmed M4 sales and next-session signal ranks."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from attribute_native_s1 import pin, read, require
from audit_m4_cash_spells import RECEIPT

from qtrade.research.personal.contract import mainboard_code
from qtrade.research.personal_p3_strategy import market_target

SCORES = "2aeaab15c978718423b229d8d9c90cae537bfb4be6a9b9dde4373951a729ff67"
MARKET = "e13daa4c946e7d8cd9349878d048e4aaca238ee2c5e17d7dfec280c875559763"


def ranks(scores, day):
    series = scores.xs(pd.Timestamp(day), level="datetime")
    finite = [
        (code, float(value))
        for code, value in series.items()
        if mainboard_code(code) and math.isfinite(value)
    ]
    return [code for code, value in sorted(finite, key=lambda pair: (-pair[1], pair[0]))]


def audit(native, receipt, predictions, market):
    known = read(receipt, {}, RECEIPT)["verified_artifacts_sha256"]
    sources = {}

    def rows(name, field):
        return read(native / name, sources, known[name])[field]

    decisions = rows("decisions.json", "decisions")
    positions = rows("positions.json", "positions")
    orders = rows("execution-orders.json", "orders")
    by_id = {o["order_id"]: o for o in orders}
    require(len(by_id) == len(orders), "Duplicate execution ID")
    require(pin(predictions) == SCORES, "Original M4 scores required")
    require(pin(market) == MARKET, "Original MA60 market closes required")
    closes = pd.read_parquet(market)["close"]
    scores = pd.read_parquet(predictions)["score"]
    require(scores.index.is_unique, "Ambiguous frozen scores")
    dates = [p["session"] for p in positions]
    require(
        len(dates) == 440 and sorted(set(dates)) == dates == [d["session"] for d in decisions],
        "Unmatched M4 sessions",
    )
    events = []
    for i, d in enumerate(decisions):
        excluded = [
            x["instrument"] for x in d["exclusions"] if x["reason"] == "HELD_OR_RESERVED_NAME_LIMIT"
        ]
        if not excluded:
            continue
        require(d["rebalance"] and i + 1 < len(dates), "Unexpected capacity exclusion")
        pos, following = positions[i], decisions[i + 1]
        require(
            following["signal_session"] == d["session"] and d["signal_session"] < d["session"],
            "Invalid next-open signal clock",
        )
        old = ranks(scores, d["signal_session"])
        require(old == d["regulatory_ranked_mainboard_candidates"], "Native rank order differs")
        fresh = ranks(scores, following["signal_session"])
        order_fills = [by_id[key] for key in d["orders"]]
        sold_out = sorted(
            o["instrument"]
            for o in order_fills
            if o["direction"] == 0
            and o["raw_shares"] > 0
            and o["instrument"] in d["held_names"]
            and o["instrument"] not in pos["holdings"]
        )
        slots = d["p3_policy"]["slots"]
        require(
            slots == 3 and sorted(pos["holdings"]) == sorted(following["held_names"]),
            "Opening holdings or slot contract differs",
        )
        require(
            float(market_target(closes, d["signal_session"])) == float(d["target_entry_exposure"]),
            "Original MA60 target differs",
        )
        target = float(market_target(closes, following["signal_session"]))
        # Bound before corporate actions, individual and theme caps, lot costs and fills.
        gross_room = max(
            target * pos["net_asset_value"]
            - pos["market_value"]
            - pos["bonus_receivable_value_cny"],
            0,
        )
        bound = min(pos["cash"], gross_room, target * pos["net_asset_value"] / slots)
        events.append(
            {
                "review": d["session"],
                "next_session": following["session"],
                "signal_used_for_next_session": following["signal_session"],
                "confirmed_full_exits": sold_out,
                "closing_names": sorted(pos["holdings"]),
                "closing_cash_cny": pos["cash"],
                "unoccupied_slots": slots - len(pos["holdings"]),
                "next_risk_accepts_new": following["risk_accepts_new"],
                "review_target": float(d["target_entry_exposure"]),
                "next_target": target,
                "closing_book_one_slot_ceiling_before_name_checks_cny": round(bound, 4),
                "next_mainboard_top3_before_eligibility": fresh[:slots],
                "blocked_names": [
                    {
                        "name": code,
                        "old_rank": old.index(code) + 1,
                        "next_rank": fresh.index(code) + 1 if code in fresh else None,
                    }
                    for code in excluded
                ],
            }
        )
    total = sum(len(e["blocked_names"]) for e in events)
    retained = sum(
        r["next_rank"] is not None and r["next_rank"] <= 3
        for e in events
        for r in e["blocked_names"]
    )
    return {
        "scope": "ARCHIVED_M4_SIGNAL_AND_EXECUTION_DIAGNOSTIC_BEFORE_NEXT_DAY_ELIGIBILITY",
        "input_sha256": {
            **{Path(p).name: v for p, v in sources.items()},
            receipt.name: RECEIPT,
            predictions.name: SCORES,
            market.name: MARKET,
        },
        "sessions": len(dates),
        "reviews": sum(d["rebalance"] for d in decisions),
        "capacity_exclusion_reviews": len(events),
        "blocked_name_observations": total,
        "still_raw_top3": retained,
        "events": events,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("native", "receipt", "predictions", "market", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.native, args.receipt, args.predictions, args.market)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
