"""Compare the fixed H10 label budget with the observed S1 position sizing."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
from pathlib import Path

from attribute_native_s1 import number, require
from audit_economic_h10_rows import BUDGET, read, verify
from audit_h10_reference_economics import OBSERVED, affordable
from qtrade.research.personal.fees import FeeBand, FeeSchedule


def summarize(rows):
    filled = [row for row in rows if row["native_buy"] is not None]
    return {
        "sessions": len({row["entry_session"] for row in rows}),
        "reference_slots": len(rows),
        "fixed_prior_close_affordable": sum(row["fixed_planned_raw_shares"] > 0 for row in rows),
        "ceiling_prior_close_affordable": sum(row["ceiling_planned_raw_shares"] > 0 for row in rows),
        "fixed_cash_affordable_at_s1_ceiling": sum(
            row["fixed_planned_raw_shares"] == 0 < row["ceiling_planned_raw_shares"] for row in rows
        ),
        "fixed_affordable_unaffordable_at_s1_ceiling": sum(
            row["ceiling_planned_raw_shares"] == 0 < row["fixed_planned_raw_shares"] for row in rows
        ),
        "native_buys": len(filled),
        "native_buys_in_fixed_cash_slots": sum(row["reference_raw_shares"] == 0 for row in filled),
        "native_planning_budget_above_fixed": sum(row["native_buy"]["planning_budget_cny"] > BUDGET for row in filled),
        "native_debit_above_fixed": sum(row["native_buy"]["entry_debit_cny"] > BUDGET for row in filled),
        "native_quantity_vs_reference": dict(Counter(
            "larger" if row["native_buy"]["raw_shares"] > row["reference_raw_shares"] else
            "smaller" if row["native_buy"]["raw_shares"] < row["reference_raw_shares"] else "same"
            for row in filled
        )),
    }


def filled_buy(order, review, decision, cap, fees):
    shares, requested = order["raw_shares"], order["requested_raw_shares"]
    price = number(review["prior_raw_close_cny"])
    budget = number(review["available_budget_cny"])
    require(order["order_id"] == review["native_order_id"] and order["order_id"] in decision["orders"]
            and number(order["raw_reference_open"]) == number(review["entry_raw_open_cny"])
            and 0 < shares == int(review["native_filled_raw_shares"]) <= requested
            and budget <= cap + Decimal("0.000001")
            and affordable(price, fees, order["session"], budget=budget) == requested,
            "Native order identity, RAW opening or recorded planning budget differs")
    debit = number(order["trade_value"]) + number(order["fee"])
    require(debit <= budget + Decimal("0.000001"), "Native fill exceeds the recorded buy budget")
    return {"order_id": order["order_id"], "raw_shares": shares, "requested_raw_shares": requested,
            "planning_budget_cny": budget, "entry_debit_cny": debit}


def audit(reference_file, reference_pin, review_file, native_root, receipt_file, receipt_pin):
    reference = read(verify(reference_file, reference_pin))
    receipt = read(verify(receipt_file, receipt_pin))
    archived_pins = receipt["verified_artifacts_sha256"]
    names = ("contract.json", "decisions.json", "execution-orders.json")
    proofs = {native_root / name: archived_pins[name] for name in names}
    contract, decisions, executions = (read(verify(path, expected)) for path, expected in proofs.items())
    terms = contract["fees"]
    fees = FeeSchedule(**{**terms, "bands": tuple(FeeBand(**row) for row in terms["bands"])})
    slots = contract["max_positive_positions"]
    require(reference["scope"] == "ARCHIVED_M4_REVIEW_COHORT_PRICE_AND_FEES_FEASIBILITY_ONLY"
            and reference["full_pit_certified"] is False
            and number(reference["fixed_cash_budget_cny"]) == BUDGET and reference["holds_sessions"] == 10
            and contract["live_trading_enabled"] is False and number(contract["initial_cash_cny"]) == 30000
            and slots == 3 and receipt["summary"]["completed_closes"] == 440,
            "Expected the accepted observed-history M4/S1 and H10 reference artifacts")
    review_pin = reference["inputs_sha256"]["review"]
    with verify(review_file, review_pin).open(encoding="utf-8-sig", newline="") as stream:
        review_rows = [row for row in csv.DictReader(stream) if row["risk_accepts_new"] == "True"]
    members = {(row["session"], row["instrument"]): row for row in review_rows}
    daily = {row["session"]: row for row in decisions["decisions"]}
    fills = [row for row in executions["orders"] if row["direction"] == 1 and row["raw_shares"] > 0]
    buys = {(row["session"], row["instrument"]): row for row in fills}
    require(len(members) == len(review_rows) == reference["sample_rows"] == 165
            and len(daily) == len(decisions["decisions"]) == 440
            and len(buys) == len(fills) == 46 and buys.keys() <= members.keys(), "Frozen cohort or original buy tape differs")

    by_target = defaultdict(list)
    for row in reference["rows"]:
        day, code = row["entry_session"], row["instrument"]
        review = members.pop((day, code))
        decision = daily[day]
        policy, target = decision["p3_policy"], decision["target_entry_exposure"]
        require(decision["rebalance"] is True and decision["risk_accepts_new"] is True
                and decision["contract_id"] == contract["contract_id"]
                and decision["signal_session"] == review["signal"] == row["signal_session"]
                and policy["policy_id"] == "S1" and policy["slots"] == slots
                and policy["market_filter"] is True and policy["slippage_bps_per_side"] == 5
                and target in {"0.25", "0.50"} and int(review["rank"]) == row["frozen_rank"],
                "Original decision, risk window or candidate identity differs")
        cap = number(decision["prior_nav"]) * number(target) / slots
        prior = number(review["prior_raw_close_cny"])
        fixed, ceiling = (affordable(prior, fees, day, budget=budget) for budget in (BUDGET, cap))
        require((fixed == 0 and row["state"] == "KNOWN_UNAFFORDABLE") or
                (fixed > 0 and row["state"] == OBSERVED and 0 < row["shares"] <= fixed),
                "Expected fixed-slot cash due to previous close or a verified H10 fill")
        order = buys.get((day, code))
        by_target[target].append({
            "entry_session": day, "instrument": code, "frozen_rank": row["frozen_rank"],
            "prior_raw_close_cny": prior, "prior_nav_cny": number(decision["prior_nav"]),
            "s1_single_slot_ceiling_cny": cap, "fixed_planned_raw_shares": fixed,
            "ceiling_planned_raw_shares": ceiling, "reference_raw_shares": row.get("shares", 0),
            "native_buy": filled_buy(order, review, decision, cap, fees) if order is not None else None,
        })
    rows = [row for group in by_target.values() for row in group]
    ranks = defaultdict(list)
    for row in rows:
        ranks[row["entry_session"]].append(row["frozen_rank"])
    require(not members and len(ranks) == 33 and all(sorted(day) == list(range(1, 6)) for day in ranks.values()),
            "Expected all five original ranks on every accepted review date")
    proofs.update({reference_file: reference_pin, review_file: review_pin, receipt_file: receipt_pin})
    for path, expected in proofs.items():
        verify(path, expected)
    return {
        "schema_version": "qtrade.personal-h10-budget-alignment.v1",
        "scope": "OBSERVED_HISTORY_M4_TOP5_REFERENCE_AND_ORIGINAL_S1_FILLS",
        "fixed_label_budget_cny": BUDGET,
        "s1_slot_ceiling_rule": "PRIOR_NAV_TIMES_PRIOR_MA60_TARGET_DIVIDED_BY_THREE",
        "total": summarize(rows),
        "by_target_exposure": {target: summarize(group) for target, group in sorted(by_target.items())},
        "affected_candidates": [row for row in sorted(rows, key=lambda item: (item["entry_session"], item["frozen_rank"]))
                                if (row["fixed_planned_raw_shares"] == 0) != (row["ceiling_planned_raw_shares"] == 0)
                                or row["native_buy"] is not None],
        "inputs_sha256": {str(path): expected for path, expected in proofs.items()},
        "s1_ceiling_excludes_cash_position_reservations_and_theme_limits": True,
        "full_historical_pit_certified": False, "new_model_fits": 0, "new_native_replays": 0,
        "real_forward_sessions": 0, "live_trading_enabled": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "review", "native-root", "receipt", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    args = parser.parse_args()
    result = audit(args.reference, args.reference_sha256, args.review, args.native_root, args.receipt, args.receipt_sha256)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, default=str, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
