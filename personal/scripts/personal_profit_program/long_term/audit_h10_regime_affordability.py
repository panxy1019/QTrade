"""Compare two prespecified lot budgets over every archived M4 review day."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

from audit_economic_h10_rows import read, verify
from audit_h10_reference_economics import affordable
from attribute_native_s1 import number, require
from qtrade.research.personal.fees import FeeBand, FeeSchedule


PINS = {
    "review-candidates.csv": "13b76f21e39c04eed654ebd23987da489ca39a1e007b756b1ef4fd97630a6348",
    "review-days.csv": "3f35e81f104d152ac578022761fbc65274348842834fb2aa228e50e853e97021",
    "contract.json": "f074072944621b94eb83a28af76755562ba4bbf8083eb63bb3f34aa8e110b1a0",
}


def csv_rows(path):
    with verify(path, PINS[path.name]).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(review, contract_path):
    contract = read(verify(contract_path, PINS["contract.json"]))
    terms = contract["fees"]
    fees = FeeSchedule(**{**terms, "bands": tuple(FeeBand(**row) for row in terms["bands"])})
    days = csv_rows(review / "review-days.csv")
    day_map = {r["session"]: r for r in days}
    candidates = csv_rows(review / "review-candidates.csv")
    require(len(day_map) == len(days) == 44 and len(candidates) == 220, "Original M4 review axis required")
    ranks = set()
    groups = {}
    additions = []
    for row in candidates:
        session = row["session"]
        day = day_map[session]
        key = session, int(row["rank"])
        require(key not in ranks and 1 <= key[1] <= 5 and day["signal"] == row["signal"]
                and day["risk_accepts_new"] == row["risk_accepts_new"], "Review membership differs")
        ranks.add(key)
        target = number(day["target"])
        require(target in (Decimal(".25"), Decimal(".50")), "Expected the original two MA60 levels")
        budget = number(contract["initial_cash_cny"]) * target / contract["max_positive_positions"]
        require(budget in (2500, 5000), "Expected frozen three-slot terms")
        mark = number(row["prior_raw_close_cny"])
        fixed = affordable(mark, fees, session) > 0
        sized = affordable(mark, fees, session, budget=budget) > 0
        require(fixed == (number(row["one_lot_cost_cny"]) <= 2500)
                and sized == (number(row["one_lot_cost_cny"]) <= budget), "One-lot affordability disagrees")
        allowed = day["risk_accepts_new"] == "True"
        filled = int(row["native_filled_raw_shares"] or 0)
        require(allowed or (row["selection"] == "RISK_STOP" and not filled), "Risk-stop fill conflict")
        group = groups.setdefault(("allowed" if allowed else "stopped", int(budget)), {
            "sessions": set(), "slots": 0, "fixed_affords": 0, "regime_affords": 0,
            "newly_affordable": 0, "original_buys_in_additions": 0,
            "mature_added_h10": 0, "added_h10_beating_etf_gross": 0,
        })
        group["sessions"].add(session)
        group["slots"] += 1
        group["fixed_affords"] += fixed
        group["regime_affords"] += sized
        if sized and not fixed:
            mature = row["h10_status"] == "VALID"
            excess = number(row["h10_gross"]) - number(row["h10_etf"]) if mature else None
            group["newly_affordable"] += 1
            group["original_buys_in_additions"] += filled > 0
            group["mature_added_h10"] += mature
            group["added_h10_beating_etf_gross"] += excess is not None and excess > 0
            additions.append({"session": session, "instrument": row["instrument"], "rank": key[1],
                              "risk_accepts_new": allowed, "original_fill_raw_shares": filled,
                              "one_lot_debit_cny": row["one_lot_cost_cny"], "h10_status": row["h10_status"],
                              "h10_adjusted_open_gross_less_etf": str(excess) if mature else None})
    result = [{"risk": risk, "budget_cny": budget, **group, "sessions": len(group["sessions"])}
              for (risk, budget), group in sorted(groups.items())]
    return {"scope": "OBSERVED_ARCHIVED_M4_TOP5_PREOPEN_AFFORDABILITY", "input_sha256": PINS,
            "groups": result, "added_slots": additions, "real_forward_sessions": 0,
            "new_native_replays": 0, "new_model_fits": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("review", "contract", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.review, args.contract)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
