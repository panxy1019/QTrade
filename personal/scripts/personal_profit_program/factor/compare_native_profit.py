"""Read only the accepted native replays and quantify one-stage promotion evidence."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path

from qtrade.research.personal_p3_analysis import closed_contributions


ZERO = Decimal(0)
CAPITAL = Decimal(30000)


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def compare_path(path, dates, common_contract):
    native = path / "S1"
    if not (path / "acceptance.json").is_file():
        prefix = native / "completed-close-prefix.json"
        closes = read(prefix)["positions"] if prefix.is_file() else []
        if any(date != row["session"] for date, row in zip(dates, closes)):
            raise ValueError("Invalid completed-close prefix")
        return {"state":"UNRESOLVED", "completed_prefix":len(closes),
                "last_confirmed_close":closes[-1]["session"] if closes else None}

    accepted = read(path / "acceptance.json")
    if accepted["state"] != "COMPLETED" or read(native / "contract.json") != common_contract:
        raise ValueError("Native acceptance or execution contract differs")
    checkpoint = read(native / "checkpoint.json")
    if checkpoint["completed_sessions"] != dates:
        raise ValueError("Comparison requires the common 440-session clock")
    pins = checkpoint["native_artifact_pins"]
    for name in ("fifo.json", "execution-orders.json", "positions.json", "risk.json"):
        if hash_file(native / name) != pins[name]:
            raise ValueError(f"Native financial artifact changed: {name}")
    with (path / "p3_daily.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    positions = read(native / "positions.json")["positions"]
    if [row["session"] for row in rows] != dates or [
        row["session"] for row in positions
    ] != dates or any(abs(Decimal(row["nav_cny"]) - Decimal(str(pos["net_asset_value"]))) > Decimal("0.000001")
                      for row, pos in zip(rows, positions, strict=True)):
        raise ValueError("Replay output does not match the native valuation ledger")
    slippage_fills = read(native / "execution-orders.json")["orders"]
    daily_accounting = read(native / "accounting.json")["daily"]
    fifo = closed_contributions(dates, slippage_fills, daily_accounting, read(native / "fifo.json"))
    net = Decimal(rows[-1]["nav_cny"]) - CAPITAL
    periods = defaultdict(list)
    previous = CAPITAL
    for row in rows:
        day = row["session"]
        date_nav = Decimal(row["nav_cny"])
        periods[day[:4]].append((previous, date_nav, row))
        previous = date_nav
    yearly = {}
    for year, observations in periods.items():
        start, end = observations[0][0], observations[-1][1]
        daily = [row for _, _, row in observations]
        yearly[year] = {"net_cny":str(end-start), "return":str(end/start-1),
                        "maximum_preserved_drawdown":str(max(Decimal(row["drawdown"]) for row in daily)),
                        "mean_exposure":str(sum(Decimal(row["stock_exposure_fraction"]) for row in daily)/len(daily)),
                        "cash_closes":sum(Decimal(row["cash_fraction"]) == 1 for row in daily)}
    p3 = read(native / "p3-summary.json")
    best_lots = fifo["top_positive_batches"][:3]
    return {
        "state":"COMPLETED", "acceptance_id":accepted["result_id"], "sessions":len(rows), "yearly":yearly,
        "net_cny":str(net), "net_return":str(net/CAPITAL),
        "maximum_drawdown":str(max(Decimal(row["drawdown"]) for row in rows)),
        "fees_cny":str(sum(Decimal(row["transaction_fees_cny"]) for row in rows)),
        "slippage_cny":str(sum((Decimal(str(row["slippage_cost_cny"])) for row in slippage_fills), ZERO)),
        "mean_exposure":str(sum(Decimal(row["stock_exposure_fraction"]) for row in rows)/len(rows)),
        "cash_closes":sum(Decimal(row["cash_fraction"]) == 1 for row in rows),
        "stop_new_closes":sum(row["stop_new"] == "True" for row in rows),
        "filled_orders":sum(row["raw_shares"] > 0 for row in slippage_fills),
        "worst_quarter_return":p3["worst_quarter_return"],
        "loss_months":sum(Decimal(item["return_fraction"]) < 0 for item in p3["monthly_returns"].values()),
        "contribution_scope":fifo["state"], "largest_positive_lots":best_lots,
        "top_3_price_fee_pnl_cny":str(sum((Decimal(row["net_price_fee_pnl_cny"]) for row in best_lots), ZERO))
        if fifo["state"] != "UNAVAILABLE" else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p4", required=True, type=Path)
    parser.add_argument("--candidate", action="append", nargs=2, metavar=("NAME", "PATH"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    index = read(args.p4 / "research/reversal-repair-v3/summary-base/result.json")
    original, = [run for run in index["runs"] if run["model_id"] == "M4"]
    base_path = Path(original["portfolio_root"])
    dates = read(base_path / "request.json")["execution_sessions"]
    contract = read(base_path / "S1/contract.json")
    baseline = compare_path(base_path, dates, contract)
    if baseline["acceptance_id"] != original["acceptance_id"]:
        raise ValueError("Original M4 acceptance ID has changed")
    results = {}
    for name, path in args.candidate:
        candidate = compare_path(Path(path), dates, contract)
        if candidate["state"] == "COMPLETED":
            candidate["validation"] = {
                "whole_sample_net_improved":Decimal(candidate["net_cny"]) > Decimal(baseline["net_cny"]),
                "2026_net_no_worse":Decimal(candidate["yearly"]["2026"]["net_cny"])
                >= Decimal(baseline["yearly"]["2026"]["net_cny"]),
                "drawdown_budget_and_baseline":Decimal(candidate["maximum_drawdown"]) < Decimal("0.10")
                and Decimal(candidate["maximum_drawdown"]) <= Decimal(baseline["maximum_drawdown"]),
            }
            candidate["conclusion"] = ("ELIGIBLE_FOR_FORWARD_RESEARCH" if all(candidate["validation"].values())
                                       else "DO_NOT_PROMOTE")
            candidate["net_change_cny"] = str(Decimal(candidate["net_cny"])-Decimal(baseline["net_cny"]))
        results[name] = candidate
    with args.output.open("x", encoding="utf8") as target:
        json.dump({"baseline":baseline, "results":results, "historically_observed_sample":True,
                   "live_trading_enabled":False,"broker_orders_enabled":False,"model_fit_count":0},
                  target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
