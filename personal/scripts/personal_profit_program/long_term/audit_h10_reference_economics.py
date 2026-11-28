"""Explain the frozen M4 ten-session reference slots from retained observations."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
from pathlib import Path

from attribute_native_s1 import benchmark_window, load_etf, number, require
from audit_economic_h10_rows import BUDGET, CENT, SLIPPAGE, ZERO, pin, read, verify

from qtrade.research.personal.fees import FeeBand, FeeSchedule, affordable_raw_shares


OBSERVED = "RAW_PRICE_AND_FEES_OBSERVED"
KNOWN_CASH = {"KNOWN_UNAFFORDABLE", "KNOWN_ENTRY_BLOCKED", "KNOWN_ENTRY_GAP"}
EXTRA_SLIPPAGE = Decimal("0.0005")


def trade(raw_buy, raw_sell, signed_slip, fees, entry, exit_):
    value_buy, value_sell = raw_buy * (1 + signed_slip), raw_sell * (1 - signed_slip)
    buy_fee = fees.calculate(value_buy, 1, entry)["total"]
    sell_fee = fees.calculate(value_sell, 0, exit_)["total"]
    return value_buy + buy_fee, value_sell - sell_fee, buy_fee, sell_fee


def affordable(raw_mark, fees, day, slip=SLIPPAGE, *, budget=BUDGET):
    require(raw_mark > ZERO, "Expected a positive frozen RAW mark")
    return affordable_raw_shares(raw_limit=int(budget / raw_mark), factor=1.0,
                                 normalized_price=float(raw_mark * (1 + slip)), cash_limit=float(budget),
                                 fees=fees, session=day)


def evaluate(row, review, fees, etf, nominal_exit):
    state, entry = row["state"], row["entry_session"]
    result = {"entry_session": entry, "frozen_rank": row["frozen_rank"], "source_state": state,
              "stock_price_and_cash_before_friction_cny": None, "native_slot_net_cny": None,
              "incremental_fixed_share_cost_cny": None, "fixed_share_pressure_net_cny": None,
              "matched_debit_etf_cny": None, "net_less_matched_debit_etf_cny": None, "pressure_buy_debit_over_slot": None,
              "before_friction_less_raw_principal_etf_cny": None, "pressure_net_less_matched_debit_etf_cny": None,
              "prior_close_unaffordable": None}
    if state in KNOWN_CASH:
        require(number(row["label"]) == ZERO and row["endpoint"] == entry, "Fixed reference cash label differs")
        prior_unaffordable = None
        if state == "KNOWN_UNAFFORDABLE":
            prior_unaffordable = affordable(number(review["prior_raw_close_cny"]), fees, entry) == 0
            require(prior_unaffordable or affordable(number(review["entry_raw_open_cny"]), fees, entry) == 0,
                    "Original known cash row does not meet its lot budget constraint")
        return {**result, "category": "KNOWN_ZERO_FILL_CASH", "native_slot_net_cny": ZERO,
                "fixed_share_pressure_net_cny": ZERO, "matched_debit_etf_cny": ZERO, "net_less_matched_debit_etf_cny": ZERO,
                "pressure_net_less_matched_debit_etf_cny": ZERO,
                "prior_close_unaffordable": prior_unaffordable}
    if state != OBSERVED:
        require(row.get("label") is None, "Unresolved reference outcome contains a label")
        return {**result, "category": "UNRESOLVED_REFERENCE_SLOT"}

    shares = row["shares"]
    buy_mark, sell_mark = (number(row[key]) for key in ("raw_buy_cny", "raw_sell_cny"))
    require(type(shares) is int and shares > 0 and shares % 100 == 0 and row["endpoint"] == nominal_exit
            and buy_mark == number(review["entry_raw_open_cny"])
            and all(price > 0 and price == price.quantize(CENT) for price in (buy_mark, sell_mark)),
            "Observed reference slot does not bind to original cents, lot size and nominal exit")
    require(shares <= min(affordable(number(review["prior_raw_close_cny"]), fees, entry), affordable(buy_mark, fees, entry)),
            "Observed fixed shares exceed the original affordability calculation")
    cash = sum((number(item["cash_net_cny"]) for item in row["cash_entitlements"]), ZERO)
    raw_buy, raw_sell = buy_mark * shares, sell_mark * shares
    debit, credit, buy_fee, sell_fee = trade(raw_buy, raw_sell, SLIPPAGE, fees, entry, nominal_exit)
    before = raw_sell - raw_buy + cash
    net = credit - debit + cash
    require((buy_fee, sell_fee, net, net / BUDGET) == tuple(number(row[key]) for key in
            ("buy_fee_cny", "sell_fee_cny", "net_cny", "label")) and debit <= BUDGET,
            "Original fee, cash and label do not reconcile")
    pressure_debit, pressure_credit, _, _ = trade(raw_buy, raw_sell, SLIPPAGE + EXTRA_SLIPPAGE, fees, entry, nominal_exit)
    pressure_net = pressure_credit - pressure_debit + cash
    matched, benchmark_state = benchmark_window(etf, entry, nominal_exit, debit)
    raw_principal_match, _ = benchmark_window(etf, entry, nominal_exit, raw_buy)
    pressure_match, _ = benchmark_window(etf, entry, nominal_exit, pressure_debit)
    active = net - matched if matched is not None else None
    if before <= ZERO:
        category = "NONPOSITIVE_BEFORE_FRICTION"
    elif net <= ZERO:
        category = "GROSS_GAIN_CONSUMED_BY_FRICTION"
    elif active is None:
        category = "POSITIVE_NET_ETF_UNVERIFIED"
    elif active <= ZERO:
        category = "POSITIVE_NET_NOT_ABOVE_MATCHED_ETF"
    else:
        category = "POSITIVE_NET_AND_ABOVE_MATCHED_ETF"
    return {**result, "category": category, "stock_price_and_cash_before_friction_cny": before,
            "native_slot_net_cny": net, "incremental_fixed_share_cost_cny": net - pressure_net,
            "fixed_share_pressure_net_cny": pressure_net, "matched_debit_etf_cny": matched,
            "net_less_matched_debit_etf_cny": active, "benchmark_state": benchmark_state,
            "before_friction_less_raw_principal_etf_cny": None if raw_principal_match is None else before - raw_principal_match,
            "pressure_net_less_matched_debit_etf_cny": None if pressure_match is None else pressure_net - pressure_match,
            "pressure_buy_debit_over_slot": pressure_debit > BUDGET}


def complete_mean(values):
    return None if not values or any(value is None for value in values) else sum(values, ZERO) / len(values)


def summarize(rows):
    result = {"rows": len(rows), "state_counts": dict(Counter(row["source_state"] for row in rows)),
              "category_counts": dict(Counter(row["category"] for row in rows))}
    result["prior_close_unaffordable_rows"] = sum(row["prior_close_unaffordable"] is True for row in rows)
    for field in ("native_slot_net_cny", "fixed_share_pressure_net_cny", "net_less_matched_debit_etf_cny",
                  "stock_price_and_cash_before_friction_cny", "incremental_fixed_share_cost_cny",
                  "before_friction_less_raw_principal_etf_cny", "pressure_net_less_matched_debit_etf_cny"):
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = {"known": len(values), "positive": sum(value > ZERO for value in values),
                         "mean_for_known_rows": complete_mean(values), "sum_for_known_rows": sum(values, ZERO) if values else None}
    result["all_filled_rows_under_additional_cost"] = {
        "fixed_share_buy_debit_over_slot": sum(row["pressure_buy_debit_over_slot"] is True for row in rows),
        "positive_net_flipped_nonpositive": sum(
            row["source_state"] == OBSERVED and row["native_slot_net_cny"] > ZERO >= row["fixed_share_pressure_net_cny"]
            for row in rows),
    }
    return result


def audit(reference_path, reference_sha256, review_path, contract_path, contract_sha256, preparation_path, etf_path, etf_sha256):
    reference = read(verify(reference_path, reference_sha256))
    require(reference["scope"] == "ARCHIVED_M4_REVIEW_COHORT_PRICE_AND_FEES_FEASIBILITY_ONLY"
            and reference["full_pit_certified"] is False and reference["actual_fit_count"] == 0
            and number(reference["fixed_cash_budget_cny"]) == BUDGET and reference["holds_sessions"] == 10,
            "Expected the frozen observed-history M4 reference audit")
    contract = read(verify(contract_path, contract_sha256))
    require(contract["live_trading_enabled"] is False and number(contract["initial_cash_cny"]) == 30000,
            "Expected the frozen personal S1 fee contract")
    terms = contract["fees"]
    fees = FeeSchedule(**{**terms, "bands": tuple(FeeBand(**row) for row in terms["bands"])})
    prep_pin = reference["inputs_sha256"]["market_preparation"]
    calendar = read(verify(preparation_path, prep_pin))["calendar"]
    require(calendar == sorted(set(calendar)), "Expected original ordered preparation calendar")
    offsets = {day: index for index, day in enumerate(calendar)}
    etf = load_etf(etf_path, etf_sha256, {})
    review_pin = reference["inputs_sha256"]["review"]
    with verify(review_path, review_pin).open(encoding="utf-8-sig", newline="") as stream:
        review_rows = [row for row in csv.DictReader(stream) if row["risk_accepts_new"] == "True"]
    members = {(row["session"], row["instrument"]): row for row in review_rows}
    require(len(members) == len(review_rows) == reference["sample_rows"] == 165, "Frozen review cohort membership differs")

    entries = defaultdict(list)
    for row in reference["rows"]:
        entry = row["entry_session"]
        offset = offsets[entry]
        review = members.pop((entry, row["instrument"]))
        require(offset > 0 and offset + 10 < len(calendar)
                and calendar[offset - 1] == row["signal_session"] == review["signal"]
                and row["frozen_rank"] == int(review["rank"]), "Frozen reference membership or endpoint clock differs")
        entries[entry].append(evaluate(row, review, fees, etf, calendar[offset + 10]))
    require(not members and len(entries) == 33 and all(len(rows) == 5 and
                sorted(row["frozen_rank"] for row in rows) == [1, 2, 3, 4, 5] for rows in entries.values()),
            "Expected 33 distinct frozen Top5 review dates")
    rows = [value for day in sorted(entries) for value in entries[day]]
    require(len(rows) == reference["sample_rows"] and dict(Counter(row["source_state"] for row in rows))
            == reference["state_counts"], "Frozen reference row counts differ")

    daily = []
    for day, outcomes in sorted(entries.items()):
        net = complete_mean([row["native_slot_net_cny"] for row in outcomes])
        active = complete_mean([row["net_less_matched_debit_etf_cny"] for row in outcomes])
        full_slot, etf_state = benchmark_window(etf, day, calendar[offsets[day] + 10], BUDGET)
        daily.append({"entry_session": day, "nominal_exit_session": calendar[offsets[day] + 10],
                      "mean_stock_choices_net_cny": net, "mean_choices_net_less_matched_debit_etf_cny": active,
                      "fully_invested_slot_etf_gross_cny": full_slot, "fully_invested_etf_source_state": etf_state,
                      "mean_choices_net_less_full_slot_etf_cny": None if net is None or full_slot is None else net - full_slot,
                      "known_cash_rows": sum(row["source_state"] in KNOWN_CASH for row in outcomes)})
    actual_match = [row["mean_choices_net_less_matched_debit_etf_cny"] for row in daily]
    full_slot = [row["mean_choices_net_less_full_slot_etf_cny"] for row in daily]
    held_days = {"ref_with_active_evidence": sum(value is not None for value in actual_match),
                 "ref_positive_vs_matched_debit_etf": sum(value is not None and value > ZERO for value in actual_match),
                 "ref_positive_vs_fully_invested_slot_etf": sum(value is not None and value > ZERO for value in full_slot),
                 "mean_choices_net_cny": complete_mean([row["mean_stock_choices_net_cny"] for row in daily]),
                 "mean_fully_invested_slot_etf_gross_cny": complete_mean([row["fully_invested_slot_etf_gross_cny"] for row in daily]),
                 "mean_net_less_matched_debit_etf_cny": complete_mean(actual_match),
                 "mean_net_less_fully_invested_slot_etf_cny": complete_mean(full_slot)}
    pins = {reference_path: reference_sha256, review_path: review_pin, contract_path: contract_sha256,
            preparation_path: prep_pin, etf_path: etf_sha256}
    require(all(pin(path) == expected for path, expected in pins.items()), "Pinned reference inputs changed during read")
    return {"schema_version": "qtrade.personal-h10-reference-slot-economics.v1",
            "scope": "M4_FROZEN_RISK_PERMITTED_TOP5_ARCHIVED_OBSERVED_HISTORY",
            "reference_entry_sessions": len(entries), "fixed_reference_budget_cny": BUDGET, "hold_sessions": 10,
            "by_row": summarize(rows), "filled_rows": summarize([row for row in rows if row["source_state"] == OBSERVED]),
            "by_entry_year": {year: summarize([row for row in rows if row["entry_session"].startswith(year)]) for year in ("2025", "2026")},
            "by_frozen_rank": {rank: summarize([row for row in rows if row["frozen_rank"] == rank]) for rank in range(1, 6)},
            "entry_day_economics": held_days, "daily_observations": daily,
            "inputs_sha256": {str(path): expected for path, expected in pins.items()},
            "full_historical_pit_certified": False, "new_model_fits": 0, "new_native_replays": 0, "real_forward_sessions": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "review", "contract", "preparation", "benchmark-hfq", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("reference", "contract", "benchmark"):
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    result = audit(args.reference.resolve(), args.reference_sha256, args.review.resolve(), args.contract.resolve(), args.contract_sha256,
                   args.preparation.resolve(), args.benchmark_hfq.resolve(), args.benchmark_sha256)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, default=str, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
