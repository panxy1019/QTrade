"""Attribute pinned native S1 fills, terminal positions and actual cash receipts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys


ZERO = Decimal(0)
CENT = Decimal("0.01")
DISPLAY = Decimal("0.0001")
TOL = Decimal("0.000001")
POLICY = "S1"
DOCUMENTS = ("accounting.json", "checkpoint.json", "contract.json", "decisions.json",
             "execution-orders.json", "fifo.json", "p3-summary.json", "positions.json", "summary.json")
OPEN_BASES = {"RAW_OPEN_ADVERSE_RESEARCH_SLIPPAGE", "RAW_OPEN"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    amount = Decimal(str(value))
    require(amount.is_finite(), "Nonfinite observed amount")
    return amount


def close(actual, expected, message):
    require(abs(number(actual) - number(expected)) <= TOL, message)


def pin(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path, pins, expected=None):
    buffer = path.read_bytes()
    observed = sha256(buffer).hexdigest()
    require(expected is None or expected == observed, f"Native file pin differs {path}")
    pins[str(path)] = observed
    return json.loads(buffer)


def total(rows, key, default=ZERO):
    values = [row[key] for row in rows if row[key] is not None]
    return sum(values, ZERO) if values else default


def load_native(root, pins):
    accepted = read(root / "acceptance.json", pins)
    request = read(root / "request.json", pins)
    require(accepted["state"] == "COMPLETED" and accepted["continuous_account"] is True and
            accepted["engine_account_initializations_per_path"] == 1 and
            accepted["live_trading_enabled"] is accepted["broker_orders_enabled"] is False and
            accepted["model_id"] == request["model_id"] and
            accepted["prediction_sha256"] == request["prediction_sha256"] and POLICY in request["policy_ids"],
            "Expected a completed offline native S1 path")
    policy = accepted["policies"][POLICY]
    recorder = policy["recorder"]
    require(recorder["native_recorder_roundtrip_verified"] is True, "Insufficient native Recorder binding")
    docs = {name.split(".")[0]: read(root / POLICY / name, pins, recorder["artifact_sha256"][name]) for name in DOCUMENTS}
    checkpoint = docs["checkpoint"]
    for name in ("positions.json", "execution-orders.json", "decisions.json", "fifo.json"):
        require(checkpoint["native_artifact_pins"][name] == recorder["artifact_sha256"][name],
                f"Checkpoint and Recorder pin disagree {name}")
    dates = checkpoint["completed_sessions"]
    require(bool(dates) and dates == sorted(set(dates)) == request["execution_sessions"] and
            checkpoint["live_trading_enabled"] is checkpoint["broker_orders_enabled"] is False and
            docs["contract"]["live_trading_enabled"] is False and
            checkpoint["position"] == docs["positions"]["positions"][-1] and
            checkpoint["fifo"] == docs["fifo"] and
            checkpoint["order_count"] == len(docs["execution-orders"]["orders"]), "Native scope or terminal mismatch")
    for rows in (docs["positions"]["positions"], docs["decisions"]["decisions"], docs["accounting"]["daily"]):
        require([row["session"] for row in rows] == dates, "Native artifacts disagree on confirmed sessions")
    require(docs["p3-summary"] == policy["summary"], "Native path summary differs from accepted Recorder")
    return docs, dates, accepted, request


def load_etf(path, expected, pins):
    import pandas as pd

    actual = pin(path)
    require(actual == expected, "ETF original file SHA-256 differs")
    pins[str(path)] = actual
    opened = pd.read_parquet(path, columns=["open"])["open"]
    require(isinstance(opened.index, pd.DatetimeIndex) and opened.index.tz is None and
            opened.index.equals(opened.index.normalize()) and opened.index.is_monotonic_increasing and
            opened.index.is_unique, "Expected unambiguous ETF session openings")
    return {date.date().isoformat(): value for date, value in opened.items()}


def open_mark(order):
    if order.get("execution_price_basis") not in OPEN_BASES or order.get("raw_reference_open") is None:
        return None
    price = number(order["raw_reference_open"])
    require(price > 0, "Invalid recorded RAW reference opening")
    raw_notional = price * int(order["raw_shares"])
    executed = number(order["trade_value"])
    slip = (executed - raw_notional) * (1 if order["direction"] == 1 else -1)
    close(slip, order["slippage_cost_cny"], "RAW reference and actual adverse slippage disagree")
    require(slip >= 0, "Expected non-negative research slippage")
    return price


def benchmark_window(etf, entry, exit_, entry_debit):
    missing = []
    endpoints = []
    for day, leg in ((entry, "ENTRY"), (exit_, "EXIT")):
        value = etf.get(day)
        if value is None:
            missing.append(f"ETF_{leg}_SESSION_ABSENT")
            continue
        amount = Decimal(str(value))
        if not amount.is_finite() or amount <= 0:
            missing.append(f"ETF_{leg}_PRICE_UNAVAILABLE")
        else:
            endpoints.append(amount)
    if missing:
        return None, "+".join(missing)
    return entry_debit * (endpoints[1] / endpoints[0] - 1), "MATCHED_HFQ_OPEN_WINDOW"


def split_flow(order, shares):
    ratio = Decimal(shares) / order["raw_shares"]
    return number(order["trade_value"]) * ratio, number(order["fee"]) * ratio


def lot_row(item, buy, sell, terminal_price, ranks, target, etf, blocked_by=None):
    shares = int(item["raw_shares"])
    entry, exit_, code = item["entry_session"], item.get("exit_session"), item["instrument"]
    result = {"lot_id": item["lot_exit_id"], "instrument": code, "entry_session": entry, "exit_session": exit_,
              "raw_shares": shares, "holding_sessions": item.get("sessions", item.get("observed_sessions")),
              "entry_eligible_rank": ranks.get((entry, code)), "entry_target_exposure": target.get(entry),
              "buy_order_id": buy["order_id"] if buy else None, "sell_order_id": sell["order_id"] if sell else None,
              "entry_debit_cny": None, "sale_credit_cny": None, "terminal_mark_value_cny": None,
              "raw_price_pnl_cny": None, "fee_cny": None, "slippage_cny": None, "stock_net_ex_paid_dividend_cny": None,
              "allocated_paid_dividend_cny": ZERO, "etf_market_pnl_cny": None, "gross_price_less_etf_cny": None,
              "stock_net_less_etf_ex_paid_dividend_cny": None}
    if sell:
        sale_notional, sale_fee = split_flow(sell, shares)
        result["sale_credit_cny"] = sale_notional - sale_fee
    if blocked_by or buy is None:
        return {**result, "state": blocked_by or "ENTRY_FILL_ALLOCATION_UNKNOWN", "benchmark_state": "STOCK_BASIS_UNALLOCATED"}
    buy_value, buy_fee = split_flow(buy, shares)
    debit = buy_value + buy_fee
    result["entry_debit_cny"] = debit
    buy_mark = open_mark(buy)
    if sell:
        terminal = result["sale_credit_cny"]
        end_mark = open_mark(sell)
        fees = buy_fee + sale_fee
        state = "CLOSED_EXCHANGE_FILL"
    else:
        terminal = shares * number(terminal_price) if terminal_price is not None else None
        result["terminal_mark_value_cny"] = terminal
        end_mark = number(terminal_price) if terminal_price is not None else None
        fees = buy_fee
        state = "RIGHT_CENSORED_TERMINAL_POSITION"
    net = terminal - debit if terminal is not None else None
    gross = shares * (end_mark - buy_mark) if buy_mark is not None and end_mark is not None else None
    slip = gross - net - fees if gross is not None and net is not None else None
    if slip is not None:
        require(slip >= -TOL, "Lot gross/net bridge implies favorable research slippage")
    market = None
    if sell is None:
        benchmark_state = "UNMATCHED_RIGHT_CENSORED_NO_EXIT_OPEN"
    elif gross is None:
        benchmark_state = "UNVERIFIED_NATIVE_OPEN_BASIS"
    else:
        market, benchmark_state = benchmark_window(etf, entry, exit_, debit)
    return {**result, "state": state, "benchmark_state": benchmark_state, "raw_price_pnl_cny": gross,
            "fee_cny": fees, "slippage_cny": slip, "stock_net_ex_paid_dividend_cny": net,
            "etf_market_pnl_cny": market, "gross_price_less_etf_cny": gross - market if market is not None else None,
            "stock_net_less_etf_ex_paid_dividend_cny": net - market if market is not None else None}


def classify_fifo(dates, orders, accounting, fifo, last_prices, ranks, target, etf, fifo_tables):
    affected = {item["instrument"]: "BONUS_LOT_SOURCE_TERMS_REQUIRED" for item in fifo.get("action_credits", [])}
    for day in accounting:
        affected.update({code: "BONUS_LOT_SOURCE_TERMS_REQUIRED" for code in day.get("bonus_share_credits", {})})
    for lot in fifo["closed"]:
        if lot.get("exit_reason") == "FINAL_CASH_CANCELLATION_NOT_EXCHANGE_SALE":
            affected[lot["instrument"]] = "FINAL_CASH_SETTLEMENT_LOT_UNALLOCATED"
    use_orders = [row for row in orders if row["instrument"] not in affected]
    use_daily = [{**row, "bonus_share_credits": {}} for row in accounting]
    recorded = {key: [item for item in fifo[key] if item["instrument"] not in affected] for key in ("closed", "right_censored")}
    active, exits = fifo_tables(dates, use_orders, use_daily, recorded)
    buys = defaultdict(list)
    by_id = {order["order_id"]: order for order in use_orders}
    for order in use_orders:
        if order["direction"] == 1 and order["raw_shares"]:
            buys[(order["session"], order["instrument"])].append(order)
    rows = []
    for item in exits:
        buy = buys[(item["entry_session"], item["instrument"])]
        sell = by_id[item["order_id"]]
        rows.append(lot_row(item, buy[0] if len(buy) == 1 else None, sell, None, ranks, target, etf))
    for item in active:
        if item["session"] != dates[-1]:
            continue
        data = {**item, "entry_session": item["open_date"], "lot_exit_id": item["lot_id"] + ":TERMINAL",
                "observed_sessions": item["age_sessions"]}
        rows.append(lot_row(data, by_id[item["lot_id"]], None, last_prices.get(item["instrument"]), ranks, target, etf))
    for key in ("closed", "right_censored"):
        for offset, item in enumerate(fifo[key]):
            code = item["instrument"]
            if code in affected:
                row = lot_row({**item, "lot_exit_id": f"NATIVE:{key}:{offset}"}, None, None, None, ranks, target, etf, affected[code])
                if key == "right_censored" and code in last_prices:
                    row["terminal_mark_value_cny"] = number(last_prices[code]) * item["raw_shares"]
                rows.append(row)
    return rows, affected


def cent(value):
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def allocate_dividends(action_path, action_sha, accepted_scope, positions, daily, lots, pins):
    credits = {r["session"]: number(r["cash_credit_cny"]) for r in daily if number(r["cash_credit_cny"]) != 0}
    if not action_path:
        return [{"credit_session": day, "account_paid_cny": actual, "allocated_cny": ZERO,
                 "state": "PINNED_ACTION_DETAIL_NOT_SUPPLIED"} for day, actual in credits.items()]
    require(action_sha and accepted_scope["original_document_sha256"] == action_sha, "Native action identity differs")
    events = read(action_path, pins, action_sha)["events"]
    by_credit = defaultdict(list)
    holdings = {row["session"]: row["holdings"] for row in positions}
    scoped = set(accepted_scope["included_event_ids"])
    require(scoped <= {e["event_id"] for e in events}, "Missing accepted company-action event")
    for event in events:
        if event["event_id"] not in scoped or event["action_type"] != "CASH_DIVIDEND":
            continue
        day, code = event["record_session"], event["instrument"]
        require(day in holdings, "Record-date holdings outside accepted native scope")
        qty = holdings[day].get(code, 0)
        if qty:
            gross = cent(number(event["gross_cash_per_raw_share"]) * qty)
            tax = cent(number(event["tax_per_raw_share_scenario"]) * qty)
            by_credit[event["credit_session"]].append((event, qty, gross - tax))
    result = []
    for day in sorted(set(credits) | set(by_credit)):
        cash_paid = credits.get(day, ZERO)
        items = by_credit[day]
        if day not in holdings:
            result.append({"credit_session": day, "account_paid_cny": ZERO, "allocated_cny": ZERO,
                           "state": "CREDIT_AFTER_CONFIRMED_WINDOW", "event_ids": [x[0]["event_id"] for x in items]})
            continue
        if sum((x[2] for x in items), ZERO) != cash_paid:
            result.append({"credit_session": day, "account_paid_cny": cash_paid, "allocated_cny": ZERO,
                           "state": "DISTRIBUTION_DAY_NOT_RECONCILED"})
            continue
        for event, qty, net in items:
            record, code = event["record_session"], event["instrument"]
            owners = [r for r in lots if r["stock_net_ex_paid_dividend_cny"] is not None and r["instrument"] == code
                      and r["entry_session"] <= record and (r["exit_session"] is None or record < r["exit_session"])]
            compatible = sum(r["raw_shares"] for r in owners) == qty
            if compatible:
                remaining = net
                for i, row in enumerate(owners):
                    share = net * row["raw_shares"] / qty if i < len(owners) - 1 else remaining
                    row["allocated_paid_dividend_cny"] += share
                    remaining -= share
            result.append({"credit_session": day, "record_session": record, "instrument": code, "event_id": event["event_id"],
                           "recorded_raw_shares": qty, "account_paid_cny": net, "allocated_cny": net if compatible else ZERO,
                           "state": "RECONCILED_LOT_ALLOCATION" if compatible else "RECORD_CLOSE_LOT_ALLOCATION_UNKNOWN"})
    return result


def concentration(rows, field):
    by_day = defaultdict(lambda: ZERO)
    for row in rows:
        if row[field] is not None:
            by_day[row["entry_session"]] += row[field]
    ranked = sorted(((day, value) for day, value in by_day.items() if value > 0), key=lambda pair: (-pair[1], pair[0]))
    net = sum(by_day.values(), ZERO)
    gain = sum((value for _, value in ranked), ZERO)
    return {"days_with_numeric_evidence": len(by_day), "entry_days_positive": len(ranked), "net_cny": net if by_day else None,
            "top_positive_entry_dates": [{"entry_session": day, "pnl_cny": value} for day, value in ranked[:3]],
            "top_three_share_of_positive_days_pnl": sum((value for _, value in ranked[:3]), ZERO) / gain if gain else None,
            "after_removing_best_positive_entry_day_cny": net - ranked[0][1] if ranked else None}


def json_default(value):
    if isinstance(value, Decimal):
        return str(value.quantize(DISPLAY))
    raise TypeError(type(value).__name__)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["state"]
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_default(value) if isinstance(value, Decimal) else
                             json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                             for key, value in row.items()})


def compute(native_root, benchmark_hfq, benchmark_sha256, actions=None):
    """Reconcile a pinned S1 path and return its report and detail tables."""
    import qtrade.research.personal_execution_attribution as existing

    workspace = native_root.resolve()
    pins = {str(Path(existing.__file__).resolve()): pin(Path(existing.__file__))}
    docs, dates, accepted, request = load_native(workspace, pins)
    positions = docs["positions"]["positions"]
    daily = docs["accounting"]["daily"]
    orders = docs["execution-orders"]["orders"]
    etf = load_etf(benchmark_hfq.resolve(), benchmark_sha256, pins)
    capital = number(docs["contract"]["initial_cash_cny"])
    day_orders = defaultdict(list)
    seen = set()
    for row in orders:
        require(row["order_id"] not in seen and row["session"] in dates, "Duplicate or unscoped native order ID")
        seen.add(row["order_id"])
        day_orders[row["session"]].append(row)
    previous = {"cash": capital, "market_value": ZERO, "receivables": ZERO, "nav": capital}
    bridge = []
    ranks, targets = {}, {}
    for snapshot, booked, decision in zip(positions, daily, docs["decisions"]["decisions"], strict=True):
        day = snapshot["session"]
        trade = day_orders[day]
        require(set(decision["orders"]) == {row["order_id"] for row in trade}, "Native decision and order IDs differ")
        view = existing.account_bridge(previous, snapshot, booked, trade)
        for left, right in ((view["cash_end"], booked["cash"]), (view["nav_end"], booked["nav"]),
                            (view["market_value_end"], booked["stock_value"]), (view["total_fee"], booked["fees"])):
            close(left, right, f"Cash bridge differs from booked result {day}")
        bridge.append({"session": day, **view})
        previous = {"cash": view["cash_end"], "market_value": view["market_value_end"],
                    "receivables": view["receivables_end"], "nav": view["nav_end"]}
        buys = [row for row in trade if row["direction"] == 1 and row["raw_shares"] > 0]
        if buys:
            _, eligible = existing._ranked(decision)
            ranks.update({(day, order["instrument"]): eligible.get(order["instrument"]) for order in buys})
            targets[day] = decision.get("target_entry_exposure")
    lots, affected = classify_fifo(dates, orders, daily, docs["fifo"], positions[-1]["close_prices"],
                                  ranks, targets, etf, existing.fifo_tables)
    dividend_rows = allocate_dividends(actions.resolve() if actions else None,
                                       (request.get("corporate_actions") or {}).get("sha256"),
                                       docs["summary"].get("corporate_action_scope", {}), positions, daily, lots, pins)
    for lot in lots:
        active = lot["stock_net_less_etf_ex_paid_dividend_cny"]
        net = lot["stock_net_ex_paid_dividend_cny"]
        paid = lot["allocated_paid_dividend_cny"]
        lot["stock_net_plus_allocated_paid_dividend_cny"] = net + paid if net is not None else None
        lot["stock_net_less_etf_plus_allocated_dividend_cny"] = active + paid if active is not None else None
    div = total(bridge, "cash_dividend_credit")
    settlements = total(bridge, "cash_settlement_credit")
    fees = total(bridge, "total_fee")
    buy_cash = total(bridge, "buy_notional") + sum((number(row["fee"]) for row in orders if row["direction"] == 1), ZERO)
    sell_cash = total(bridge, "sell_notional") - sum((number(row["fee"]) for row in orders if row["direction"] == 0), ZERO)
    stock_net = sell_cash - buy_cash + previous["market_value"]
    wealth = previous["nav"] - capital
    close(stock_net + div + settlements + previous["receivables"], wealth, "Stock, cash and receipt components do not close NAV")
    close(wealth, docs["p3-summary"]["net_profit_cny"], "Native P3 net profit differs")
    close(fees, docs["p3-summary"]["transaction_fees_cny"], "Native P3 brokerage charges differ")
    require(div == number(docs["accounting"]["total_cash_dividend_credits"]) and
            settlements == number(docs["accounting"]["total_final_settlement_cash_credits"]), "Cash credit totals differ")
    if all(lot["fee_cny"] is not None for lot in lots) and not affected:
        close(total(lots, "fee_cny"), fees, "Allocated closed and open brokerage charges differ")
    if all(lot["slippage_cny"] is not None for lot in lots) and not affected:
        close(total(lots, "slippage_cny"), docs["p3-summary"]["slippage_cost_cny"], "Allocated slippage differs")
    paid_to_lots = total(lots, "allocated_paid_dividend_cny")
    close(paid_to_lots, total(dividend_rows, "allocated_cny"), "Allocated native dividends differ")
    matched = [r for r in lots if r["etf_market_pnl_cny"] is not None]
    closed = [r for r in lots if r["exit_session"] is not None]
    unmatched = [r for r in closed if r["etf_market_pnl_cny"] is None]
    opened = [r for r in lots if r["exit_session"] is None]
    allocated_stock = total(lots, "stock_net_ex_paid_dividend_cny")
    active_metric = concentration(matched, "stock_net_less_etf_ex_paid_dividend_cny")
    eligible_whole = not opened and not unmatched and not affected and abs(stock_net - allocated_stock) <= TOL
    best = active_metric["top_positive_entry_dates"]
    etf_total = total(matched, "etf_market_pnl_cny")
    by_entry = defaultdict(list)
    for lot in lots:
        by_entry[lot["entry_session"]].append(lot)
    entry_days = []
    for day, cohort in sorted(by_entry.items()):
        entry_days.append({"entry_session": day, "batches": len(cohort),
                           "matched_etf_batches": sum(r["etf_market_pnl_cny"] is not None for r in cohort),
                           **{key: total(cohort, key, default=None) for key in (
                               "entry_debit_cny", "stock_net_ex_paid_dividend_cny", "allocated_paid_dividend_cny",
                               "etf_market_pnl_cny", "stock_net_less_etf_ex_paid_dividend_cny")}})
    result = {"state": "PINNED_NATIVE_CASH_AND_SECURITY_ATTRIBUTION", "native_result_id": accepted["result_id"],
              "model_id": accepted["model_id"], "policy_id": POLICY, "sessions": len(dates),
              "first_session": dates[0], "last_session": dates[-1], "account_paths_started": 0, "actual_fit_count": 0,
              "whole_account": {"starting_cash_cny": capital, "terminal_cash_cny": previous["cash"],
                                "total_buy_debit_cny": buy_cash, "total_sell_credit_cny": sell_cash,
                                "terminal_market_value_cny": previous["market_value"],
                                "terminal_receivables_cny": previous["receivables"], "native_net_cny": wealth,
                                "terminal_receivable_components_cny": {
                                    k: number(positions[-1][k]) for k in ("dividend_receivable_cny", "bonus_receivable_value_cny", "settlement_receivable_cny")},
                                "idle_cash_pnl_cny": ZERO, "native_brokerage_fee_cny": fees,
                                "native_slippage_as_recorded_cny": number(docs["p3-summary"]["slippage_cost_cny"]),
                                "all_raw_fill_and_terminal_mark_net_ex_credits_cny": stock_net,
                                "fifo_attributed_stock_net_cny": allocated_stock,
                                "stock_pnl_unallocated_to_fifo_cny": stock_net - allocated_stock,
                                "native_paid_dividend_cny": div, "paid_dividend_allocated_to_lots_cny": paid_to_lots,
                                "paid_dividend_unallocated_cny": div - paid_to_lots, "paid_settlement_cny": settlements,
                                "native_net_less_closed_etf_cny": wealth - etf_total if eligible_whole else None},
              "matched_closed": {"batches": len(matched), **{key: total(matched, key, default=None) for key in (
                  "entry_debit_cny", "raw_price_pnl_cny", "fee_cny", "slippage_cny", "etf_market_pnl_cny",
                  "gross_price_less_etf_cny", "stock_net_ex_paid_dividend_cny", "allocated_paid_dividend_cny",
                  "stock_net_less_etf_plus_allocated_dividend_cny")}},
              "not_benchmark_matched": {"closed_batches": len(unmatched), "closed_known_entry_debit_cny": total(unmatched, "entry_debit_cny"),
                                        "closed_known_stock_net_cny": total(unmatched, "stock_net_ex_paid_dividend_cny"),
                                        "closed_reason_counts": dict(Counter(row["benchmark_state"] for row in unmatched)),
                                        "open_batches": len(opened), "open_known_entry_debit_cny": total(opened, "entry_debit_cny"),
                                        "terminal_mark_cny": total(opened, "terminal_mark_value_cny"), "open_known_stock_net_cny": total(opened, "stock_net_ex_paid_dividend_cny"),
                                        "unallocated_action_codes": affected},
              "concentration": {"closed_stock_net_before_dividends": concentration(closed, "stock_net_ex_paid_dividend_cny"),
                                "matched_active_before_dividends": active_metric,
                                "matched_active_plus_allocated_paid_dividends": concentration(matched, "stock_net_less_etf_plus_allocated_dividend_cny"),
                                "whole_net_less_etf_after_best_pre_dividend_entry_removed_cny":
                                    wealth - etf_total - best[0]["pnl_cny"] if eligible_whole and best else None},
              "benchmark_basis": "SAME_OPEN_TIMES_MATCHED_HFQ_ETF_GROSS_ON_ACTUAL_BUY_DEBIT", "inputs_sha256": pins}
    for path, value in pins.items():
        require(pin(Path(path)) == value, f"Attribution original changed {path}")
    return result, {"lots": lots, "entry-days": entry_days, "cash-bridge": bridge, "paid-dividends": dividend_rows}


def run(args):
    output = args.output.resolve()
    require(not output.exists() and not output.is_relative_to(args.native_root.resolve()),
            "Expected a fresh independent attribution directory")
    result, tables = compute(args.native_root, args.benchmark_hfq, args.benchmark_sha256, args.actions)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    result["outputs_sha256"] = {path.name: pin(path) for path in sorted(output.glob("*.csv"))}
    with (output / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2, default=json_default)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("repo", "native-root", "benchmark-hfq", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--benchmark-sha256", required=True)
    parser.add_argument("--actions", type=Path)
    args = parser.parse_args()
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "Expected offline attribution")
    sys.path.insert(0, str(args.repo.resolve() / "src"))
    run(args)


if __name__ == "__main__":
    main()
