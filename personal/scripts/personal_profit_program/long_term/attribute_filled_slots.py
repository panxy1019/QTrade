"""Reconcile the accepted closed M4 book and attribute returns by entry day and native rank."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path


ZERO = Decimal(0)
CAPITAL = Decimal("30000")
EPSILON = Decimal("0.000001")
MONEY = Decimal("0.0001")


def read(path):
    return json.loads(path.read_bytes())


def pin(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def number(value):
    amount = Decimal(str(value))
    if not amount.is_finite():
        raise ValueError("Attribution requires finite observed figures")
    return amount


def agree(actual, expected, field):
    if abs(number(actual) - number(expected)) > EPSILON:
        raise ValueError(f"Native reconciliation failed for {field}")


def totals(lots):
    values = {key: sum((row[key] for row in lots), ZERO)
              for key in ("entry_debit", "price_pnl", "fees", "slippage", "etf_price_pnl")}
    net = values["price_pnl"] - values["fees"] - values["slippage"]
    return {**values, "stock_net_ex_dividends": net,
            "stock_gross_less_etf": values["price_pnl"] - values["etf_price_pnl"],
            "stock_net_less_etf_ex_dividends": net - values["etf_price_pnl"]}


def report(lots):
    return {"lots": len(lots), "entry_days": len({row["entry"] for row in lots}),
            **{key: str(value.quantize(MONEY)) for key, value in totals(lots).items()}}


def run(root, closed_csv, review_csv, benchmark):
    from pandas import read_parquet

    native = root / "S1"
    accepted, request = read(root / "acceptance.json"), read(root / "request.json")
    checkpoint = read(native / "checkpoint.json")
    dates = checkpoint["completed_sessions"]
    if not (accepted["state"] == "COMPLETED" and request["model_id"] == "M4"
            and request["policy_ids"] == ["S1"] and request["market_filter"] is True
            and dates == request["execution_sessions"] and len(dates) == 440
            and dates[0] == "2025-01-02" and dates[-1] == "2026-10-29"
            and checkpoint["live_trading_enabled"] is checkpoint["broker_orders_enabled"] is False
            and number(read(native / "contract.json")["initial_cash_cny"]) == CAPITAL):
        raise ValueError("The accepted continuous M4/S1/MA60 baseline is required")
    for name in ("execution-orders.json", "positions.json", "fifo.json", "decisions.json", "risk.json"):
        if pin(native / name) != checkpoint["native_artifact_pins"][name]:
            raise ValueError(f"Accepted native artifact changed: {name}")
    positions = read(native / "positions.json")["positions"]
    if [row["session"] for row in positions] != dates or positions[-1]["holdings"]:
        raise ValueError("A fully marked and flat closing book is required")
    orders = read(native / "execution-orders.json")["orders"]
    decisions = {row["session"]: row for row in read(native / "decisions.json")["decisions"]}
    fills = {(row["session"], row["instrument"], row["direction"]): row for row in orders
             if row["raw_shares"] > 0}
    if len(fills) != len(orders):
        raise ValueError("Unexpected duplicate or unfilled native baseline order")
    fifo = read(native / "fifo.json")
    fifo_keys = {(r["entry_session"], r["exit_session"], r["instrument"], r["raw_shares"])
                 for r in fifo["closed"]}
    if fifo["right_censored"] or len(fifo_keys) != len(fifo["closed"]):
        raise ValueError("Confirmed unique closed batches required")
    ranked = {(r["session"], r["instrument"]): r for r in csv_rows(review_csv)
              if int(r["native_filled_raw_shares"] or "0") > 0}
    etf = read_parquet(benchmark)["open"]
    etf.index = etf.index.strftime("%Y-%m-%d")
    if not etf.index.is_unique or not etf.index.is_monotonic_increasing:
        raise ValueError("Unambiguous benchmark open clock required")
    lots, matched = [], set()
    for row in csv_rows(closed_csv):
        entry, exit_, symbol, shares = row["entry_session"], row["exit_session"], row["instrument"], int(row["raw_shares"])
        key = (entry, exit_, symbol, shares)
        if key not in fifo_keys or key in matched or not entry < exit_ or shares <= 0:
            raise ValueError("Closed lot does not uniquely match the native FIFO book")
        matched.add(key)
        buy, sell = fills[entry, symbol, 1], fills[exit_, symbol, 0]
        rank = ranked[entry, symbol]
        if not (buy["raw_shares"] == sell["raw_shares"] == int(rank["native_filled_raw_shares"]) == shares
                and rank["native_order_id"] == buy["order_id"] and rank["risk_accepts_new"] == "True"
                and rank["rank"] in {"1", "2", "3"}):
            raise ValueError("Frozen review rank does not match a risk-admitted filled order")
        entry_debit = number(buy["trade_value"]) + number(buy["fee"])
        price_pnl = shares * (number(sell["raw_reference_open"]) - number(buy["raw_reference_open"]))
        fees = number(buy["fee"]) + number(sell["fee"])
        slip = number(buy["slippage_cost_cny"]) + number(sell["slippage_cost_cny"])
        for field, value in (("entry_cost_cny", entry_debit), ("gross_price_cny", price_pnl),
                             ("fees_cny", fees), ("slippage_cny", slip)):
            agree(row[field], value, field)
        open_, close_ = number(etf[entry]), number(etf[exit_])
        if min(open_, close_) <= 0:
            raise ValueError("Positive matched ETF prices required")
        etf_return = close_ / open_ - 1
        agree(etf_return, row["etf_gross_return_same_window"], "matched ETF open return")
        target = decisions[entry]["target_entry_exposure"]
        if target not in {"0.25", "0.50"} or not decisions[entry]["rebalance"]:
            raise ValueError("Unexpected frozen market exposure at filled review")
        lots.append({"entry": entry, "rank": int(rank["rank"]), "target": target, "entry_debit": entry_debit,
                     "price_pnl": price_pnl, "fees": fees, "slippage": slip,
                     "etf_price_pnl": entry_debit * etf_return})
    if fifo_keys != matched or len(lots) * 2 != len(fills) or len(ranked) != len(lots):
        raise ValueError("Closed lots do not cover the entire native filled archive")

    accounting = read(native / "accounting.json")
    dividend = sum((number(r["cash_credit_cny"]) for r in accounting["daily"]), ZERO)
    agree(dividend, accounting["total_cash_dividend_credits"], "cash dividend")
    agree(accounting["total_final_settlement_cash_credits"], ZERO, "other settlement cash")
    total = totals(lots)
    net = total["stock_net_ex_dividends"] + dividend
    primary = read(native / "p3-summary.json")
    agree(net, number(positions[-1]["net_asset_value"]) - CAPITAL, "end NAV")
    agree(net, primary["net_profit_cny"], "reported net profit")
    agree(total["fees"], primary["transaction_fees_cny"], "reported fees")

    cohorts = defaultdict(list)
    for row in lots:
        cohorts[row["entry"]].append(row)
    field = "stock_net_less_etf_ex_dividends"
    best_day = max(cohorts, key=lambda day: totals(cohorts[day])[field])
    active = net - total["etf_price_pnl"]
    best_contribution = totals(cohorts[best_day])[field]
    return {
        "accepted_baseline_id": accepted["result_id"], "prior_history_already_observed": True,
        "sessions": len(dates), "cash_baseline_pnl_cny": "0.0000",
        "all_cash_closes": primary["all_cash_closes"], "native_maximum_drawdown": primary["maximum_drawdown"],
        "whole_account": {**report(lots), "credited_dividend": str(dividend.quantize(MONEY)),
                          "native_net": str(net.quantize(MONEY)),
                          "net_less_matched_etf": str(active.quantize(MONEY))},
        "by_year_and_entry_rank_ex_dividends": {
            year: {str(r): report([x for x in lots if x["entry"].startswith(year) and x["rank"] == r])
                   for r in (1, 2, 3)}
            for year in ("2025", "2026")
        },
        "by_year_and_entry_target_ex_dividends": {
            year: {target: report([x for x in lots if x["entry"].startswith(year) and x["target"] == target])
                   for target in ("0.25", "0.50")}
            for year in ("2025", "2026")
        },
        "by_entry_date_ex_dividends": {day: report(items) for day, items in sorted(cohorts.items())},
        "remove_best_entry_day_even_if_all_dividends_retained": {
            "entry_day": best_day, "day_net_less_matched_etf_ex_dividends": str(best_contribution.quantize(MONEY)),
            "remaining_active_pnl_upper_bound_cny": str((active - best_contribution).quantize(MONEY)),
        },
        "fee_scenario": "NATIVE_RESEARCH_FEES_AND_SLIPPAGE",
        "etf_counterfactual": "SAME_TOTAL_BUY_DEBIT_SAME_OPEN_TIMES_GROSS_FRACTIONAL_REFERENCE",
        "scope": "REALIZED_LOT_ATTRIBUTION_WITH_FIXED_OBSERVED_EXECUTIONS",
        "inputs_sha256": {str(p): pin(p) for p in (root / "acceptance.json", native / "accounting.json",
                                                  closed_csv, review_csv, benchmark)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("native-root", "closed-lots", "review-candidates", "benchmark-hfq", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    result = run(args.native_root, args.closed_lots, args.review_candidates, args.benchmark_hfq)
    with args.output.open("x", encoding="utf8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
