"""Measure gross opening moves for the preselected names in archived M4 capacity events."""

import argparse
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, time
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from statistics import mean

import pyarrow as pa
import pyarrow.parquet as pq
from attribute_native_s1 import ZERO, benchmark_window, read, require

from qtrade.research import dynamic_pool
from qtrade.research.personal.contract import mainboard_code

RANKS_SHA256 = "64a426fd79f77c324986b3518dd834820a69dba936c7e78ae9233f4334938a12"
DECISIONS_SHA256 = "0d0ed099bc7bfbd5748a235cb3cf220905a1a8e865d67557c6df4be304f42523"
ETF_SHA256 = "96452fc881faf592af9d47b94f6afe0694b3242b9de1fd54f11bd234255a3db3"
POOL_SHA256 = "0c4e88e995afe52be87cf999750fa8a22e7b6cb99f8b41ec4386a300befe0c57"
CAPACITY_REASON = "HELD_OR_RESERVED_NAME_LIMIT"
BASES = {"raw": "3", "hfq": "1"}


def select_windows(rank_receipt, decisions):
    sessions = [row["session"] for row in decisions]
    require(
        sessions == sorted(set(sessions)) and len(sessions) == rank_receipt["sessions"] == 440,
        "Archived M4 session calendar differs",
    )
    review_indices = [index for index, row in enumerate(decisions) if row["rebalance"]]
    capacity_events = []
    for index, decision in enumerate(decisions):
        excluded = [
            row["instrument"] for row in decision["exclusions"] if row["reason"] == CAPACITY_REASON
        ]
        if excluded:
            require(
                decision["rebalance"], f"Capacity exclusion outside review at {sessions[index]}"
            )
            capacity_events.append((index, excluded))
    ranked = rank_receipt["events"]
    require(
        rank_receipt["input_sha256"]["decisions.json"] == DECISIONS_SHA256
        and len(review_indices) == rank_receipt["reviews"] == 44
        and len(ranked) == len(capacity_events) == rank_receipt["capacity_exclusion_reviews"] == 20,
        "Rank receipt and archived M4 decisions describe different review cohorts",
    )

    windows = []
    for event, (index, excluded) in zip(ranked, capacity_events, strict=True):
        review = decisions[index]
        day = review["session"]
        next_review = bisect_right(review_indices, index)
        require(next_review < len(review_indices), f"Next scheduled review is absent after {day}")
        end_index = review_indices[next_review]
        entry = decisions[index + 1]
        require(
            index + 1 < end_index
            and event["review"] == day
            and event["next_session"] == entry["session"]
            and event["signal_used_for_next_session"] == entry["signal_session"] == day
            and event["next_risk_accepts_new"] is entry["risk_accepts_new"]
            and event["closing_names"] == sorted(entry["held_names"])
            and [row["name"] for row in event["blocked_names"]] == excluded,
            f"Rank receipt and archived decisions disagree at {day}",
        )
        slots = event["unoccupied_slots"]
        top = event["next_mainboard_top3_before_eligibility"]
        require(
            slots == review["p3_policy"]["slots"] - len(event["closing_names"])
            and 0 <= slots <= 3
            and len(set(top)) == len(top) <= 3
            and all(mainboard_code(code) for code in top),
            f"Invalid slot or ranking evidence at {day}",
        )
        picks = [
            {
                "instrument": code,
                "rank_before_eligibility": rank,
                "local_symbol": code[:2].lower() + "." + code[2:],
            }
            for rank, code in enumerate(top, 1)
            if code not in event["closing_names"]
        ][:slots]
        windows.append(
            {
                "review": event["review"],
                "entry_session": entry["session"],
                "exit_session": sessions[end_index],
                "opening_session_steps": end_index - index - 1,
                "signal_session": entry["signal_session"],
                "next_risk_accepts_new": entry["risk_accepts_new"],
                "closing_names": event["closing_names"],
                "unoccupied_slots": slots,
                "stock_windows": picks,
            }
        )
    return windows


def load_local_rows(raw_root, code, basis, days, contract, pins, missing_files):
    path = raw_root / code / f"{basis}.json"
    if not path.is_file():
        missing_files.add(path.as_posix())
        return None
    aggregate = read(path, pins)
    start, end, adjustflag = contract["start"], contract["end"], BASES[basis]
    aggregate_rows = dynamic_pool._source_rows(
        aggregate, code=code, start=start, end=end, adjustflag=adjustflag
    )
    require(
        aggregate["assembly"] == "CONCATENATE_ALL_REQUESTED_ANNUAL_FRAGMENTS_NO_PRICE_FILL"
        and aggregate["source"] == "BaoStock successful annual fragments",
        f"Local aggregate lacks annual fragment provenance at {path}",
    )
    by_path = {item["path"]: item for item in aggregate["fragments"]}
    require(len(by_path) == len(aggregate["fragments"]), f"Duplicate fragment refs at {path}")
    for year in sorted({day[:4] for day in days}):
        relative = f"fragments/{code}/{basis}/{year}.json"
        reference = by_path[relative]
        fragment_path = raw_root.parent / relative
        first, last = max(start, f"{year}-01-01"), min(end, f"{year}-12-31")
        require(
            fragment_path.is_file()
            and fragment_path.stat().st_size == reference["bytes"]
            and reference["start"] == first
            and reference["end"] == last
            and reference["body_complete"] is True,
            f"Local annual fragment inventory differs at {fragment_path}",
        )
        fragment = read(fragment_path, pins, reference["sha256"])
        fragment_rows = dynamic_pool._source_rows(
            fragment, code=code, start=first, end=last, adjustflag=adjustflag
        )
        within_year = {day: row for day, row in aggregate_rows.items() if first <= day <= last}
        require(
            fragment["observed_at"] == reference["observed_at"]
            and fragment["source"] == "BaoStock query_history_k_data_plus"
            and within_year == fragment_rows,
            f"Local aggregate differs from annual vendor response at {fragment_path}",
        )
    return {day: aggregate_rows[day] for day in days if day in aggregate_rows}


def load_etf_openings(path, pins):
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    require(digest == ETF_SHA256, "Frozen SH510300 HFQ opening file differs")
    pins[str(path)] = digest
    rows = pq.read_table(pa.BufferReader(payload), columns=["datetime", "open"]).to_pylist()
    times = [row["datetime"] for row in rows]
    require(
        bool(times)
        and all(t.tzinfo is None and t == datetime.combine(t.date(), time.min) for t in times)
        and times == sorted(set(times)),
        "ETF opening calendar is ambiguous",
    )
    return {t.date().isoformat(): row["open"] for t, row in zip(times, rows, strict=True)}


def positive(value):
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return False
    return amount.is_finite() and amount > 0


def stock_endpoint(day, raw_rows, hfq_rows):
    raw, hfq = (None if rows is None else rows.get(day) for rows in (raw_rows, hfq_rows))
    raw_open = raw["open"] if raw is not None else None
    raw_status = raw["tradestatus"] if raw is not None else None
    raw_volume = raw["volume"] if raw is not None else None
    hfq_open = hfq["open"] if hfq is not None else None
    reasons = []
    if raw_rows is None:
        reasons.append("RAW_SOURCE_FILE_ABSENT")
    elif raw is None:
        reasons.append("RAW_SESSION_ABSENT")
    else:
        if not positive(raw_open):
            reasons.append("RAW_OPEN_UNAVAILABLE")
        if raw_status != "1":
            reasons.append("RAW_SUSPENDED" if raw_status == "0" else "RAW_STATUS_UNKNOWN")
        if not positive(raw_volume):
            reasons.append("RAW_POSITIVE_VOLUME_UNAVAILABLE")
    if hfq_rows is None:
        reasons.append("HFQ_SOURCE_FILE_ABSENT")
    elif hfq is None:
        reasons.append("HFQ_SESSION_ABSENT")
    else:
        if hfq["adjustflag"] != BASES["hfq"]:
            reasons.append("HFQ_ROW_BASIS_UNAVAILABLE")
        if not positive(hfq_open):
            reasons.append("HFQ_OPEN_UNAVAILABLE")
    return {
        "session": day,
        "raw_open": raw_open,
        "raw_trade_status": raw_status,
        "raw_volume": raw_volume,
        "hfq_open": hfq_open,
        "reasons": reasons,
    }


def measure_event(event, prices, etf, pool_codes):
    entry, exit_ = event["entry_session"], event["exit_session"]
    etf_return, etf_status = benchmark_window(etf, entry, exit_, Decimal(1))
    event["etf_openings"] = {
        leg: str(etf[day]) if etf.get(day) is not None else None
        for leg, day in (("entry", entry), ("exit", exit_))
    }
    event["etf_window_status"] = etf_status
    event["etf_gross_return"] = etf_return
    covered = []
    for stock in event["stock_windows"]:
        symbol = stock["local_symbol"]
        raw_rows, hfq_rows = prices[symbol]["raw"], prices[symbol]["hfq"]
        open_, close = (stock_endpoint(day, raw_rows, hfq_rows) for day in (entry, exit_))
        stock["in_local_4000_pool"] = symbol in pool_codes
        stock["endpoints"] = {"entry": open_, "exit": close}
        gross = None
        if not open_["reasons"] and not close["reasons"]:
            gross = Decimal(close["hfq_open"]) / Decimal(open_["hfq_open"]) - 1
            covered.append(gross)
        stock["gross_return"] = gross
        stock["excess_return"] = (
            gross - etf_return if gross is not None and etf_return is not None else None
        )
    event["covered_stock_slots"] = len(covered)
    event["stock_gross_return"] = mean(covered) if covered else None
    event["excess_return"] = (
        event["stock_gross_return"] - etf_return if covered and etf_return is not None else None
    )


def event_summary(events):
    return {
        "events": len(events),
        "stock_gross_return": mean(row["stock_gross_return"] for row in events) if events else None,
        "etf_gross_return": mean(row["etf_gross_return"] for row in events) if events else None,
        "excess_return": mean(row["excess_return"] for row in events) if events else None,
        "positive_excess_events": sum(row["excess_return"] > 0 for row in events),
    }


def missing_slot_sensitivity(events):
    if any(event["etf_gross_return"] is None or not event["unoccupied_slots"] for event in events):
        return {"status": "MISSING_ETF_WINDOW_OR_ZERO_PLANNED_SLOTS"}
    known, missing = [], []
    for event in events:
        slots = event["unoccupied_slots"]
        excesses = [
            row["excess_return"]
            for row in event["stock_windows"]
            if row["excess_return"] is not None
        ]
        known.append(sum(excesses, ZERO) / slots)
        missing.append(Decimal(slots - len(excesses)) / slots)
    known_contribution, missing_weight = mean(known), mean(missing)
    return {
        "events": len(events),
        "known_contribution_to_equal_event_excess": known_contribution,
        "missing_slots_equal_event_weight": missing_weight,
        "break_even_missing_slot_weighted_mean_excess": (
            -known_contribution / missing_weight if missing_weight else None
        ),
    }


def summarize(events):
    paired = [event for event in events if event["excess_return"] is not None]
    full = [event for event in paired if event["covered_stock_slots"] == event["unoccupied_slots"]]
    worst = min(paired, key=lambda event: event["excess_return"], default=None)
    contributions = sorted((abs(event["excess_return"]) for event in paired), reverse=True)
    total = sum(contributions, ZERO)
    names, covered_names, missing = Counter(), Counter(), Counter()
    reasons = Counter()
    for event in events:
        for row in event["stock_windows"]:
            code = row["instrument"]
            names[code] += 1
            if row["gross_return"] is not None:
                covered_names[code] += 1
            else:
                missing[code] += 1
                reasons.update(
                    {
                        reason
                        for endpoint in row["endpoints"].values()
                        for reason in endpoint["reasons"]
                    }
                )
    return {
        "coverage": {
            "events": len(events),
            "events_with_stock_measurements": sum(bool(e["covered_stock_slots"]) for e in events),
            "events_with_etf_measurements": sum(e["etf_gross_return"] is not None for e in events),
            "paired_events": len(paired),
            "fully_covered_planned_events": len(full),
            "planned_slots": sum(e["unoccupied_slots"] for e in events),
            "ranked_slots": names.total(),
            "covered_stock_slots": covered_names.total(),
            "missing_stock_windows_by_instrument": dict(sorted(missing.items())),
            "missing_stock_windows_by_reason": dict(sorted(reasons.items())),
        },
        "equal_weight_paired_events": event_summary(paired),
        "equal_weight_fully_covered_events": event_summary(full),
        "equal_weight_without_worst_excess_event": {
            "omitted_review": worst["review"] if worst is not None else None,
            "omitted_excess_return": worst["excess_return"] if worst is not None else None,
            **event_summary([event for event in paired if event is not worst]),
        },
        "concentration": {
            "selected_unique_instruments": len(names),
            "covered_unique_instruments": len(covered_names),
            "maximum_covered_windows_per_instrument": max(covered_names.values(), default=0),
            "largest_absolute_event_excess_share": contributions[0] / total if total else None,
            "top_three_absolute_event_excess_share": (
                sum(contributions[:3], ZERO) / total if total else None
            ),
        },
        "missing_slot_sensitivity": missing_slot_sensitivity(events),
    }


def audit(ranks, decisions, local_root, benchmark):
    raw_root = local_root / "payload" / "raw"
    require(raw_root.is_dir(), f"Local market backup directory missing at {raw_root}")
    pins, missing_files = {}, set()
    rank_receipt = read(ranks, pins, RANKS_SHA256)
    native = read(decisions, pins, DECISIONS_SHA256)
    events = select_windows(rank_receipt, native["decisions"])
    contract = read(local_root / "reference" / "contract.json", pins, POOL_SHA256)
    pool_codes = set(contract["instruments"])
    require(
        len(pool_codes) == 4000
        and contract["historical_pit_certified"] is False
        and all(contract["price_basis"][basis] == flag for basis, flag in BASES.items()),
        "Local stock pool contract differs",
    )
    etf = load_etf_openings(benchmark, pins)
    needed_days = defaultdict(set)
    for event in events:
        for row in event["stock_windows"]:
            needed_days[row["local_symbol"]].update((event["entry_session"], event["exit_session"]))
    prices = {
        code: {
            basis: load_local_rows(raw_root, code, basis, days, contract, pins, missing_files)
            for basis in BASES
        }
        for code, days in sorted(needed_days.items())
    }
    for event in events:
        measure_event(event, prices, etf, pool_codes)
    return {
        "scope": "ARCHIVED_M4_CAPACITY_EVENTS_LOCAL_OPENING_MOVES",
        "method": {
            "selection": "Take the top three main-board names, skip closing holdings, "
            "then cap at planned slots.",
            "market_gaps": "Keep each selected slot and record any missing endpoint.",
            "window": "Next archived session open through next scheduled review open.",
            "returns": "Both stock endpoints require a positive RAW open, RAW traded status and "
            "positive volume, and a positive HFQ open. Gross return uses the ratio of HFQ opens.",
            "event_weighting": "Average covered stocks within each event, then weight paired "
            "events equally. Also report the subset with every planned slot covered.",
            "missing_slot_sensitivity": "Use each planned slot's 1/k share within its event. "
            "The break-even value describes the average excess the missing weight would need.",
            "return_units": "ratio",
            "account_simulation": False,
            "order_or_admission_evidence": False,
        },
        "inputs": {
            "local_market_root": raw_root.as_posix(),
            "local_market_source": "BaoStock retrospective RAW and HFQ daily responses",
            "local_stock_quote_role": "Historical diagnostic backup",
            "local_pool_reference_dataset_id": contract["dataset_id"],
            "local_market_coverage_dates": [contract["start"], contract["end"]],
            "local_market_historical_pit_certified": contract["historical_pit_certified"],
            "local_aggregate_pins": "SHA-256 of the aggregate bytes read for this diagnostic.",
            "local_annual_fragment_pins": "Read and verified against the aggregate manifest "
            "for each endpoint year, including row equality within those years.",
            "benchmark_instrument": "SH510300",
            "benchmark_basis": "FROZEN_HFQ_OPEN",
            "file_sha256": {Path(path).as_posix(): digest for path, digest in sorted(pins.items())},
            "absent_local_aggregate_files": sorted(missing_files),
        },
        "summary": summarize(events),
        "events": events,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ranks", "decisions", "local-root", "benchmark", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        args.ranks.resolve(),
        args.decisions.resolve(),
        args.local_root.resolve(),
        args.benchmark.resolve(),
    )
    payload = json.dumps(result, ensure_ascii=False, indent=2, default=float, allow_nan=False)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload + "\n")
