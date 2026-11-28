"""Check post-sale M4 refill budgets against retrospective, unadjusted daily quotes."""

import argparse
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
from statistics import median

from attribute_native_s1 import number, read, require
from audit_economic_h10_rows import SLIPPAGE
from audit_h10_reference_economics import affordable, trade
from qtrade.research import dynamic_pool
from qtrade.research.personal.contract import mainboard_code
from qtrade.research.personal.fees import FeeBand, FeeSchedule


RANK_SCOPE = "ARCHIVED_M4_SIGNAL_AND_EXECUTION_DIAGNOSTIC_BEFORE_NEXT_DAY_ELIGIBILITY"
CONTRACT_SHA256 = "f074072944621b94eb83a28af76755562ba4bbf8083eb63bb3f34aa8e110b1a0"
LOT = 100


def load_raw(root, instrument, sources):
    vendor = instrument[:2].lower() + "." + instrument[2:]
    relative = Path(vendor) / "raw.json"
    path = root / relative
    pins = {}
    try:
        payload = read(path, pins)
    except FileNotFoundError:
        return None
    require(payload["schema_version"] == "qtrade.dynamic-pool-source.v1"
            and payload["source"] == "BaoStock successful annual fragments", f"Unexpected RAW capture {path}")
    request = payload["request"]
    bars = dynamic_pool._source_rows(payload, code=vendor, start=request["start_date"],
                                    end=request["end_date"], adjustflag="3")
    sources[instrument] = {"path": relative.as_posix(), "sha256": pins[str(path)],
                           "observed_at": payload["observed_at"]}
    return bars


def traded_mark(bar, field):
    if bar.get("tradestatus") == "1" and dynamic_pool.valid_bar(bar):
        return number(bar[field])
    return None


def assess(instrument, rank, bars, review, entry, budget, fees, max_gap):
    prior = (bars or {}).get(review, {})
    following = (bars or {}).get(entry, {})
    close = traded_mark(prior, "close")
    opening = traded_mark(following, "open")
    volume = dynamic_pool._number(following.get("volume"))
    status = following.get("tradestatus")
    gap = opening / close - 1 if opening is not None and close is not None else None
    passes_gap = opening <= close * (1 + max_gap) if gap is not None else None
    close_shares = affordable(close, fees, entry, SLIPPAGE, budget=budget) if close is not None else None
    open_shares = affordable(opening, fees, entry, SLIPPAGE, budget=budget) if opening is not None else None
    comparable_sizes = close_shares is not None and open_shares is not None
    capped_shares = min(close_shares, open_shares) if comparable_sizes else None
    quote_checks = ({"0": False, "1": True}.get(status),
                    volume >= LOT if volume is not None else None, passes_gap)
    checks = (close_shares >= LOT if close_shares is not None else None,
              open_shares >= LOT if open_shares is not None else None, *quote_checks)
    passes = None if None in checks and False not in checks else all(checks)

    round_trip_cny = round_trip_fraction = None
    if passes:
        principal = opening * LOT
        debit, credit, _, _ = trade(principal, principal, SLIPPAGE, fees, entry, entry)
        round_trip_cny = str(debit - credit)
        round_trip_fraction = str((debit - credit) / principal)

    return {
        "instrument": instrument,
        "raw_mainboard_rank": rank,
        "raw_file_present": bars is not None,
        "review_raw_row_present": bool(prior),
        "next_raw_row_present": bool(following),
        "review_raw_tradestatus": prior.get("tradestatus"),
        "review_raw_close_cny": str(close) if close is not None else None,
        "review_raw_volume_shares": prior.get("volume"),
        "next_raw_open_cny": str(opening) if opening is not None else None,
        "next_raw_tradestatus": status,
        "next_raw_volume_shares": following.get("volume"),
        "next_raw_daily_volume_at_least_one_lot": quote_checks[1],
        "next_raw_open_gap_fraction_vs_review_close": str(gap) if gap is not None else None,
        "next_raw_open_passes_contract_gap": passes_gap,
        "review_close_max_raw_shares_at_slot_ceiling": close_shares,
        "next_open_max_raw_shares_at_slot_ceiling": open_shares,
        "next_open_max_raw_shares_capped_at_review_close_plan": capped_shares,
        "one_lot_passes_cost_and_quote_checks": passes,
        "round_trip_cost_cny_at_same_open": round_trip_cny,
        "round_trip_cost_fraction_at_same_open": round_trip_fraction,
    }


def summarize(events):
    rows = [row for event in events for row in event["candidates"]]
    close_key = "review_close_max_raw_shares_at_slot_ceiling"
    open_key = "next_open_max_raw_shares_at_slot_ceiling"
    capped_key = "next_open_max_raw_shares_capped_at_review_close_plan"
    pass_key = "one_lot_passes_cost_and_quote_checks"
    pairs = [row for row in rows if row[capped_key] is not None]
    costs = [number(row["round_trip_cost_fraction_at_same_open"]) for row in rows if row[pass_key] is True]

    def lot_counts(key):
        observed = [row[key] for row in rows if row[key] is not None]
        return {"affordable": sum(value >= LOT for value in observed), "unaffordable": observed.count(0),
                "unknown": len(rows) - len(observed)}

    return {
        "events": len(events),
        "unoccupied_slots": sum(event["unoccupied_slots"] for event in events),
        "ranked_candidates_examined": len(rows),
        "events_with_next_risk_accepting_new_on_archived_path": sum(event["next_risk_accepts_new"] for event in events),
        "events_with_any_observed_close_open_pair": sum(
            any(row[capped_key] is not None for row in event["candidates"]) for event in events),
        "events_with_all_ranked_close_open_pairs_observed": sum(
            bool(event["candidates"]) and all(row[capped_key] is not None for row in event["candidates"]) for event in events),
        "observed_close_open_pairs": len(pairs),
        "candidates_without_raw_file": sum(not row["raw_file_present"] for row in rows),
        "next_raw_status_trading": sum(row["next_raw_tradestatus"] == "1" for row in rows),
        "next_raw_daily_volume_at_least_one_lot": sum(row["next_raw_daily_volume_at_least_one_lot"] is True for row in rows),
        "next_raw_open_within_contract_gap": sum(row["next_raw_open_passes_contract_gap"] is True for row in rows),
        "next_raw_open_above_contract_gap": sum(row["next_raw_open_passes_contract_gap"] is False for row in rows),
        "one_lot_at_review_close": lot_counts(close_key),
        "one_lot_at_next_open": lot_counts(open_key),
        "one_lot_passes_cost_and_quote_checks": sum(row[pass_key] is True for row in rows),
        "one_lot_fails_cost_or_quote_checks": sum(row[pass_key] is False for row in rows),
        "one_lot_cost_and_quote_checks_unknown": sum(row[pass_key] is None for row in rows),
        "events_with_at_least_one_candidate_passing": sum(
            any(row[pass_key] is True for row in event["candidates"]) for event in events),
        "budget_sizing_over_independent_observations": {
            "observations_with_both_prices": len(pairs),
            "review_close_max_raw_shares_sum": sum(row[close_key] for row in pairs),
            "next_open_max_raw_shares_sum_before_capping_at_plan": sum(row[open_key] for row in pairs),
            "next_open_max_raw_shares_sum_capped_at_plan": sum(row[capped_key] for row in pairs),
            "observations_with_fewer_affordable_shares_at_open": sum(row[open_key] < row[close_key] for row in pairs),
            "observations_with_more_affordable_shares_at_open": sum(row[open_key] > row[close_key] for row in pairs),
        },
        "round_trip_cost_fraction_at_same_open": {
            "observations": len(costs), "min": str(min(costs)) if costs else None,
            "median": str(median(costs)) if costs else None, "max": str(max(costs)) if costs else None,
        },
    }


def audit(ranks_path, contract_path, raw_root):
    pins = {}
    ranks = read(ranks_path, pins)
    contract = read(contract_path, pins, CONTRACT_SHA256)
    archive = ranks["events"]
    reviews = [event["review"] for event in archive]
    slots = contract["max_positive_positions"]
    require(ranks["scope"] == RANK_SCOPE and ranks["sessions"] == 440
            and len(archive) == ranks["capacity_exclusion_reviews"] and reviews == sorted(set(reviews))
            and slots == contract["topk"] == 3 and contract["live_trading_enabled"] is False,
            "Expected the archived capacity-exclusion reviews and native three-slot S1 contract")
    terms = contract["fees"]
    fees = FeeSchedule(**{**terms, "bands": tuple(FeeBand(**band) for band in terms["bands"])})
    max_gap = number(contract["max_buy_gap_fraction"])
    raw_cache, sources, events = {}, {}, []

    for event in archive:
        review, entry = event["review"], event["next_session"]
        top = event["next_mainboard_top3_before_eligibility"]
        held = event["closing_names"]
        vacant = event["unoccupied_slots"]
        budget = number(event["closing_book_one_slot_ceiling_before_name_checks_cny"])
        require(date.fromisoformat(review) < date.fromisoformat(entry) and event["signal_used_for_next_session"] == review
                and type(event["next_risk_accepts_new"]) is bool and len(top) == len(set(top)) == slots
                and all(mainboard_code(code) for code in top + held) and len(held) == len(set(held))
                and 0 <= vacant == slots - len(held) and 0 <= budget <= number(event["closing_cash_cny"]),
                f"Inconsistent archived refill event {review}")
        picks = [(rank, code) for rank, code in enumerate(top, 1) if code not in held][:vacant]
        candidates = []
        for rank, code in picks:
            if code not in raw_cache:
                raw_cache[code] = load_raw(raw_root, code, sources)
            candidates.append(assess(code, rank, raw_cache[code], review, entry, budget, fees, max_gap))
        events.append({"review": review, "next_session": entry, "closing_names": held,
                       "next_mainboard_top3_before_eligibility": top, "unoccupied_slots": vacant,
                       "closing_book_one_slot_ceiling_cny": str(budget),
                       "next_risk_accepts_new": event["next_risk_accepts_new"], "candidates": candidates})

    return {
        "scope": "ARCHIVED_M4_POST_SALE_REFILL_COST_AND_QUOTE_DIAGNOSTIC",
        "input_sha256": {"next_session_ranks": pins[str(ranks_path)], "native_s1_contract": pins[str(contract_path)]},
        "raw_quote_adjustflag": "3",
        "historical_pit_certified": False,
        "raw_quote_sources": sources,
        "cost_terms": {"raw_lot_shares": LOT, "slippage_per_side_fraction": str(SLIPPAGE),
                       "max_buy_gap_fraction": str(max_gap), "fees": terms},
        "summary": summarize(events),
        "events": events,
        "interpretation": [
            "The frozen next-session mainboard top three is filtered for retained holdings, then truncated to vacant slots before checking data and price.",
            "BaoStock daily quotes were collected retrospectively. Their original availability and equality to the frozen native provider remain unverified.",
            "The archived closing-book ceiling applies independently to each candidate. Shared opening cash and exposure, single-stock and theme limits, and name reservations or receivables can lower usable capacity.",
            "Opening and closing budgets include 5 bp adverse slippage and the next session's contract buy fees. Opening size is capped at prior-close planned size. The 10% gap check uses unslipped prices.",
            "Daily trading status and total volume are quote checks. Original issuer, regulatory and market evidence is needed for listing eligibility, price limits, the native prior-volume participation cap, and opening execution.",
            "Same-price cost measures fees and both sides of slippage for 100 shares using the next session's fee band. Divide by the unslipped opening price times 100. Actual sale timing, T+1, holding rules, later prices, and portfolio results require separate evidence.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ranks", "contract", "raw-root", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.ranks, args.contract, args.raw_root)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
