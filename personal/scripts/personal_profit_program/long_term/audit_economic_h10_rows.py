"""Audit fixed-slot H10 labels on the archived M4 review cohort before any fitting."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import file_digest
import json
import math
from pathlib import Path
import re


BUDGET = Decimal("2500")
SLIPPAGE = Decimal("0.0005")
ZERO = Decimal(0)
CENT = Decimal("0.01")


def pin(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify(path, expected):
    if pin(path) != expected:
        raise ValueError(f"Input pin has changed: {path}")
    return path


def native_mark(quote, frozen, name):
    v = quote["$" + name]
    original = frozen[name]
    if not (frozen["raw_valid"] and math.isfinite(v) and math.isfinite(original) and v > 0 and original > 0):
        raise ValueError("A valid original RAW mark is required")
    value = Decimal(str(original))
    if value != value.quantize(CENT) or not math.isclose(v, original, rel_tol=0, abs_tol=1e-5):
        raise ValueError("RAW mark does not match the original cent price")
    return value


def cash_entitlements(events, changed_sessions, entry_day, exit_day, shares):
    """Evaluate confirmed cash events on RAW holdings at record-date close."""
    by_ex = {event.ex_session for event in events}
    missing = [session for session in changed_sessions if session not in by_ex]
    if missing:
        return {"state": "ACTION_EVIDENCE_REQUIRED", "endpoint": exit_day, "factor_changed_sessions": missing}
    earned = [event for event in events if entry_day <= event.record_session < exit_day]
    if any(event.action_type != "CASH_DIVIDEND" for event in earned):
        return {"state": "SHARE_ENTITLEMENT_REQUIRES_NATIVE_REPLAY", "endpoint": exit_day}
    if any(event.credit_session > exit_day for event in earned):
        return {"state": "DIVIDEND_CREDIT_REQUIRES_LATER_ENDPOINT",
                "endpoint": max(event.credit_session for event in earned)}
    lines = []
    for event in earned:
        gross = (shares * Decimal(event.gross_cash_per_raw_share)).quantize(CENT, rounding=ROUND_HALF_UP)
        tax = (shares * Decimal(event.tax_per_raw_share_scenario)).quantize(CENT, rounding=ROUND_HALF_UP)
        lines.append({"event_id": event.event_id, "record_session": event.record_session,
                      "ex_session": event.ex_session, "credit_session": event.credit_session,
                      "gross_cny": str(gross), "tax_scenario_cny": str(tax), "cash_net_cny": str(gross - tax)})
    return {"cash_entitlements": lines}


def outcome(row, calendar, offsets, raw, original, fees, max_gap, events=None):
    from qtrade.research.personal.fees import affordable_raw_shares

    signal_day, entry_day = row["signal"], row["session"]
    if offsets[entry_day] != offsets[signal_day] + 1:
        raise ValueError("Entry must follow its signal without a gap in the accepted calendar")
    start = offsets[entry_day]
    if start + 10 >= len(calendar):
        return {"state": "ENDPOINT_OUTSIDE_ARCHIVE"}
    exit_day = calendar[start + 10]
    prior, entry, exit_ = (raw.get(day) for day in (signal_day, entry_day, exit_day))
    if any(x is None for x in (prior, entry, exit_)) or any(
        day not in original for day in (signal_day, entry_day, exit_day)
    ):
        return {"state": "MISSING_SESSION", "endpoint": exit_day}
    if not all(math.isfinite(value) for value in (entry["$buy_block"], entry["$capacity"])):
        return {"state": "UNKNOWN_ENTRY_EXECUTION", "endpoint": exit_day}
    if entry["$buy_block"] != 0 or entry["$capacity"] < 100:
        return {"state": "KNOWN_ENTRY_BLOCKED", "label": "0", "endpoint": entry_day}
    try:
        prior_close = native_mark(prior, original[signal_day], "close")
        raw_buy = native_mark(entry, original[entry_day], "open")
    except (TypeError, ValueError):
        return {"state": "MISSING_ENTRY_PRICE", "endpoint": exit_day}
    if raw_buy > prior_close * (1 + max_gap):
        return {"state": "KNOWN_ENTRY_GAP", "label": "0", "endpoint": entry_day}
    planned = affordable_raw_shares(raw_limit=int(BUDGET / prior_close), factor=1.0,
                                    normalized_price=float(prior_close * (1 + SLIPPAGE)),
                                    cash_limit=float(BUDGET), fees=fees, session=entry_day)
    buy = raw_buy * (1 + SLIPPAGE)
    shares = affordable_raw_shares(raw_limit=min(planned, int(entry["$capacity"])), factor=1.0,
                                    normalized_price=float(buy), cash_limit=float(BUDGET),
                                    fees=fees, session=entry_day)
    if not shares:
        return {"state": "KNOWN_UNAFFORDABLE", "label": "0", "endpoint": entry_day}
    held_days = calendar[start - 1:start + 11]
    factors = [original.get(day, {}).get("factor") for day in held_days]
    if any(n is None or not math.isfinite(n) or n <= 0 for n in factors):
        return {"state": "UNKNOWN_HOLDING_FACTOR", "endpoint": exit_day}
    changes = [day for day, before, after in zip(held_days[1:], factors[:-1], factors[1:], strict=True)
               if not math.isclose(before, after, rel_tol=1e-8, abs_tol=1e-10)]
    if changes and events is None:
        return {"state": "ACTION_EVIDENCE_REQUIRED", "endpoint": exit_day, "factor_changed_sessions": changes}
    entitlement = cash_entitlements(events, changes, entry_day, exit_day, shares) if events is not None else {}
    if "state" in entitlement:
        return entitlement
    if not all(math.isfinite(value) for value in (exit_["$sell_block"], exit_["$capacity"])):
        return {"state": "UNKNOWN_EXIT_EXECUTION", "endpoint": exit_day}
    if exit_["$sell_block"] != 0 or exit_["$capacity"] < shares:
        return {"state": "H10_EXIT_CONSTRAINED", "endpoint": exit_day}
    try:
        raw_sell = native_mark(exit_, original[exit_day], "open")
    except (TypeError, ValueError):
        return {"state": "MISSING_EXIT_PRICE", "endpoint": exit_day}
    spent = buy * shares
    received = raw_sell * (1 - SLIPPAGE) * shares
    buy_fee = fees.calculate(spent, 1, entry_day)["total"]
    sell_fee = fees.calculate(received, 0, exit_day)["total"]
    cash = sum((Decimal(line["cash_net_cny"]) for line in entitlement.get("cash_entitlements", ())), ZERO)
    net = received - sell_fee - spent - buy_fee + cash
    return {"state": "RAW_PRICE_AND_FEES_OBSERVED", "label": str(net / BUDGET), "endpoint": exit_day,
            "shares": shares, "raw_buy_cny": str(raw_buy), "raw_sell_cny": str(raw_sell),
            "buy_fee_cny": str(buy_fee), "sell_fee_cny": str(sell_fee), "net_cny": str(net), **entitlement}


def compare_saved_h5(rows, feature_root, calendar, offsets):
    import pandas as pd

    receipt = read(feature_root / "features.json")
    path = verify(feature_root / "labels.parquet", receipt["files"]["labels.parquet"])
    labels = pd.read_parquet(path, columns=["raw_label", "label_endpoint"])
    if not labels.index.is_unique:
        raise ValueError("Expected unique saved H5 labels")
    actual = Counter()
    for row in rows:
        if row["state"] != "RAW_PRICE_AND_FEES_OBSERVED":
            continue
        key = (pd.Timestamp(row["signal_session"]), row["instrument"])
        if key not in labels.index or pd.isna(labels.at[key, "raw_label"]):
            actual["saved_h5_unavailable"] += 1
            continue
        endpoint = pd.Timestamp(labels.at[key, "label_endpoint"]).date().isoformat()
        if endpoint != calendar[offsets[row["entry_session"]] + 5]:
            raise ValueError("Archived H5 label disagrees with the common session clock")
        h5_positive = labels.at[key, "raw_label"] > 0
        h10_positive = Decimal(row["label"]) > 0
        actual["paired"] += 1
        actual["h5_gross_positive_h10_fee_net_nonpositive"] += int(h5_positive and not h10_positive)
        actual["h5_gross_nonpositive_h10_fee_net_positive"] += int(not h5_positive and h10_positive)
    return {"saved_h5_sha256": pin(path), "sample_counts": dict(actual)}


def audit(root, review, feature_root, action_descriptor=None):
    import pandas as pd
    import pyarrow.parquet as pq
    from qtrade.research.personal.fees import FeeBand, FeeSchedule

    original_request = root / "request.json"
    request = read(original_request)
    if read(root / "acceptance.json")["state"] != "COMPLETED" or request["model_id"] != "M4":
        raise ValueError("Expected the accepted original M4 history")
    preparation = Path(request["preparation_root"])
    manifest_path = verify(preparation / "market-preparation.json", request["preparation_sha256"])
    manifest = read(manifest_path)
    calendar = manifest["calendar"]
    offsets = {day: i for i, day in enumerate(calendar)}
    if list(offsets) != sorted(set(calendar)):
        raise ValueError("Expected recorded original market sessions")
    actions = None
    by_code = defaultdict(list)
    if action_descriptor is not None:
        from qtrade.research.personal.corporate_actions import ActionEvidence

        ref = read(action_descriptor)
        if set(ref) != {"root", "sha256"}:
            raise ValueError("Expected a pinned action bundle descriptor")
        actions = ActionEvidence(Path(ref["root"]), ref["sha256"], calendar)
        for event in actions.events:
            by_code[event.instrument].append(event)
    contract = read(root / "S1/contract.json")
    fee = contract["fees"]
    fees = FeeSchedule(**{**fee, "bands": tuple(FeeBand(**band) for band in fee["bands"])})
    max_gap = Decimal(contract["max_buy_gap_fraction"])
    with review.open(encoding="utf-8-sig", newline="") as file:
        samples = [r for r in csv.DictReader(file) if r["risk_accepts_new"] == "True"]
    if len(samples) != 165 or any(re.fullmatch(r"(SH|SZ)\d{6}", r["instrument"]) is None for r in samples):
        raise ValueError("Expected the 33 risk-permitted review dates and their five frozen names")

    ready, pins = {}, {}
    source = Path(manifest["source_root"])
    for code in sorted({row["instrument"] for row in samples}):
        qp = f"raw-quotes/{code}.parquet"
        op = f"daily/{code[:2].lower()}.{code[2:]}.parquet"
        raw_pin, source_pin = manifest["files"][qp]["sha256"], manifest["source_original_pins"][op]["sha256"]
        prices = pd.read_parquet(verify(preparation / qp, raw_pin),
                                  columns=["$open", "$close", "$buy_block", "$sell_block", "$capacity"])
        prices.index = prices.index.strftime("%Y-%m-%d")
        if not prices.index.is_unique:
            raise ValueError(f"Ambiguous quote clock for {code}")
        src = pq.read_table(verify(source / op, source_pin),
                            columns=["date", "open", "close", "factor", "raw_valid"]).to_pylist()
        by_date = {row["date"]: row for row in src}
        if len(by_date) != len(src):
            raise ValueError(f"Ambiguous original source clock for {code}")
        ready[code] = (prices.to_dict(orient="index"), by_date)
        pins[code] = {"prepared_raw": raw_pin, "source_raw": source_pin}
    rows = []
    for row in samples:
        day, symbol = row["session"], row["instrument"]
        result = outcome(row, calendar, offsets, *ready[symbol], fees, max_gap,
                         None if actions is None else by_code[symbol])
        rows.append({"signal_session": row["signal"], "entry_session": day,
                     "instrument": symbol, "frozen_rank": int(row["rank"]), **result})
    result = {
        "scope": "ARCHIVED_M4_REVIEW_COHORT_PRICE_AND_FEES_FEASIBILITY_ONLY",
        "fixed_cash_budget_cny": str(BUDGET), "holds_sessions": 10, "actual_fit_count": 0,
        "source_factor_change_excluded_pending_action_resolution": actions is None,
        "full_pit_certified": False, "sample_rows": len(rows),
        "state_counts": dict(Counter(r["state"] for r in rows)),
        "counts_by_entry_year": {year: dict(Counter(r["state"] for r in rows
                                                    if r["entry_session"].startswith(year)))
                                 for year in ("2025", "2026")},
        "match_to_saved_h5": compare_saved_h5(rows, feature_root, calendar, offsets),
        "inputs_sha256": {"review": pin(review), "native_request": pin(original_request),
                          "market_preparation": pin(manifest_path), "quote_shards": pins},
        "rows": rows,
    }
    if actions is not None:
        actions.verify_unchanged()
        result["action_bundles"] = {"cash_tax_scope": "EXPLICIT_PER_EVENT_RESEARCH_SCENARIO",
                                    "descriptor_sha256": pin(action_descriptor),
                                    "actions_sha256": actions.expected_sha256}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("native-root", "review", "saved-h5-features", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--action-descriptor", type=Path)
    args = parser.parse_args()
    result = audit(args.native_root, args.review, args.saved_h5_features, args.action_descriptor)
    with args.output.open("x", encoding="utf8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(result["state_counts"])


if __name__ == "__main__":
    main()
