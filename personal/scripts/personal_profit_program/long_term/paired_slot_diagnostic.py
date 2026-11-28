"""Pair one frozen M4 entry slot with a conservative archived alternative."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
CSV_PINS = {
    "review-days.csv": "3f35e81f104d152ac578022761fbc65274348842834fb2aa228e50e853e97021",
    "review-candidates.csv": "13b76f21e39c04eed654ebd23987da489ca39a1e007b756b1ef4fd97630a6348",
    "result.json": "3e009b31012646dea2f84e0783bc2cbbd7eb3684da033868e854eace865a7d29",
}
PROTOCOL_PIN = "c571461eeb96d0ebdb1d5987821c48ff02b6858d8bbe3a7dc834b144de283ade"
FEE_MODULE_PIN = "3ced8b2c5d6b1c871a2c6b4970e08b7cd93377ec8f1cd539c3a0c44e0447f73f"
CONTROL_STATES = {"CANDIDATE_ONLY", "NO_FREE_SLOT", "REPLACEMENT"}
EPSILON = Decimal("0.000001")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path, expected, inputs):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    require(actual == expected, f"Unexpected input bytes for {path}")
    inputs[str(path)] = actual
    return path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_bytes())


def lot(shares):
    return shares >= 100 and shares % 100 == 0


def opening_observed(candidate):
    return candidate["entry_open_diagnostic"] == "NO_OBSERVED_OPEN_BLOCK" and lot(
        int(candidate["opening_proxy_raw_shares"] or 0)
    )


def window_terms(candidate, shares, cap, fees, slip):
    notional = Decimal(candidate["entry_raw_open_cny"]) * shares
    gross_return = Decimal(candidate["h10_gross"])
    benchmark_return = Decimal(candidate["h10_etf"])
    gross_exit = notional * (1 + gross_return)
    buy_slip, sell_slip = notional * slip, gross_exit * slip
    buy_fee = fees.calculate(notional + buy_slip, 1, candidate["session"])["total"]
    sell_fee = fees.calculate(gross_exit - sell_slip, 0, candidate["h10_endpoint"])["total"]
    spend = notional + buy_slip + buy_fee
    friction = buy_slip + sell_slip + buy_fee + sell_fee
    net = gross_exit - notional - friction
    require(spend <= Decimal(candidate["available_budget_cny"]) + EPSILON and spend <= cap + EPSILON,
            "Archived opening size exceeds its spending cap")
    require(abs(net / spend - Decimal(candidate["h10_cost_proxy"])) < EPSILON,
            "Archived H10 cost proxy does not reconcile")
    return {
        "stock_notional_cny": notional,
        "buy_slippage_cny": buy_slip,
        "buy_fee_cny": buy_fee,
        "idle_cny": cap - spend,
        "gross_return": gross_return,
        "market_cny": notional * benchmark_return,
        "above_etf_gross_cny": notional * (gross_return - benchmark_return),
        "friction_cny": friction,
        "net_cny": net,
    }


def evaluate_review(day, decision, candidates, buy_by_id, fees):
    session = day["session"]
    signal = day["signal"]
    accepts = decision["risk_accepts_new"]
    require(day["risk_accepts_new"] == str(accepts) and decision["signal_session"] == signal,
            f"Native decision clock differs at {session}")
    top = sorted(candidates, key=lambda row: int(row["rank"]))
    require([int(row["rank"]) for row in top] == list(range(1, 6)) and
            all(row["signal"] == signal and row["risk_accepts_new"] == str(accepts) for row in top),
            f"Archived review ranks or clock differ at {session}")
    planned = [row for row in top[:3] if row["native_order_id"]]
    require(len(planned) == int(day["original_planned_buys"]), "Unreconciled baseline plan count")
    base = planned[-1] if planned else None
    result = {"session": session, "signal": signal, "risk_allows": accepts,
              "native_buy_planned": base is not None, "base_filled": False, "alternative_preopen": False,
              "alternative_opening_proxy": False, "status": "RISK_STOP"}
    if not accepts:
        require(base is None, "Risk-stop date reported a planned buy")
        return result
    result["status"] = "NO_BASE_PLAN"
    if base is None:
        return result
    order = buy_by_id[base["native_order_id"]]
    base_shares = order["raw_shares"]
    require(base_shares == int(base["native_filled_raw_shares"]) and order["session"] == session and
            order["instrument"] == base["instrument"] and order["requested_raw_shares"] ==
            int(base["affordable_raw_shares"]), "Mismatched baseline buy")
    cap = Decimal(base["available_budget_cny"])
    result.update({"base_code": base["instrument"], "base_rank": int(base["rank"]),
                   "base_raw_shares": base_shares, "slot_cap_cny": cap, "status": "BASE_UNFILLED"})
    if not lot(base_shares):
        return result
    result["base_filled"] = True
    result["status"] = "BASE_OPEN_PROXY_MISMATCH"
    if not opening_observed(base) or base_shares != int(base["opening_proxy_raw_shares"]):
        return result

    alternative = next((row for row in top[3:] if row["selection"] in CONTROL_STATES
                        and lot(int(row["affordable_raw_shares"] or 0))), None)
    result["status"] = "NO_PREOPEN_ALTERNATIVE"
    if alternative is None:
        return result
    code = alternative["instrument"]
    require(code in decision["regulatory_ranked_mainboard_candidates"] and
            code not in decision["held_names"] and code not in decision["reserved_names"] and
            code not in decision["normal_max_exit_due_raw"], "Alternative conflicts with native eligibility")
    require(not any(row.get("instrument") == code and row["reason"] in {
        "REGULATORY_RISK_NEW_BUY", "FINAL_CASH_CANCELLED_SECURITY", "MAINBOARD_ASOF_PERMISSION",
        "THEME_ASOF_UNKNOWN"} for row in decision["exclusions"]), "Alternative was gated before ranking")
    require(Decimal(alternative["available_budget_cny"]) <= cap + EPSILON,
            "Alternative's residual budget exceeds original slot cap")
    result.update({"alternative_code": code, "alternative_rank": int(alternative["rank"]),
                   "alternative_preopen": True, "alt_budget_cny": Decimal(alternative["available_budget_cny"]),
                   "alt_affordable_raw_shares": int(alternative["affordable_raw_shares"]),
                   "alt_entry_open_diagnostic": alternative["entry_open_diagnostic"],
                   "h10_endpoint": base["h10_endpoint"], "status": "ALTERNATIVE_OPEN_UNVERIFIED"})
    if not opening_observed(alternative):
        return result
    alternative_shares = int(alternative["opening_proxy_raw_shares"])
    result.update({"alternative_opening_proxy": True, "alt_raw_shares": alternative_shares,
                   "status": "H10_NOT_MATCHED", "base_h10_status": base["h10_status"],
                   "alt_h10_status": alternative["h10_status"]})
    if base["h10_status"] != "VALID" or alternative["h10_status"] != "VALID":
        return result
    require(base["h10_endpoint"] == alternative["h10_endpoint"] and base["h10_etf"] == alternative["h10_etf"],
            "Different H10 window for same-slot controls")
    slippage_bps = decision["p3_policy"]["slippage_bps_per_side"]
    require(order["slippage_bps_per_side"] == slippage_bps, "Different slippage rule on native fill")
    slip = Decimal(slippage_bps) / 10_000
    first = window_terms(base, base_shares, cap, fees, slip)
    second = window_terms(alternative, alternative_shares, cap, fees, slip)
    require(abs(first["stock_notional_cny"] - Decimal(str(order["raw_reference_open"])) * base_shares) < EPSILON and
            first["buy_fee_cny"] == Decimal(str(order["fee"])) and
            abs(first["buy_slippage_cny"] - Decimal(str(order["slippage_cost_cny"]))) < EPSILON,
            "Native entry and H10's cost basis differ")
    result.update({f"base_{name}": value for name, value in first.items()})
    result.update({f"alt_{name}": value for name, value in second.items()})
    for name in ("market_cny", "above_etf_gross_cny", "friction_cny", "net_cny", "idle_cny"):
        result[f"delta_{name}"] = first[name] - second[name]
    require(abs(result["delta_net_cny"] - (result["delta_market_cny"] + result["delta_above_etf_gross_cny"]
                                            - result["delta_friction_cny"])) < EPSILON,
            "Pair attribution does not sum")
    result.update({"etf_gross_return": Decimal(base["h10_etf"]), "slippage_bps_each_side": slippage_bps,
                   "delta_net_on_slot": result["delta_net_cny"] / cap, "status": "PAIRED"})
    return result


def aggregate(rows):
    counts = {"review_days": len(rows)}
    for name in ("risk_allows", "native_buy_planned", "base_filled", "alternative_preopen", "alternative_opening_proxy"):
        counts[name] = sum(row[name] for row in rows)
    pairs = [row for row in rows if row["status"] == "PAIRED"]
    counts["paired"] = len(pairs)
    aggregate = {"counts": counts, "status_counts": dict(sorted(Counter(row["status"] for row in rows).items()))}
    if not pairs:
        return aggregate
    money_fields = [key for key in pairs[0] if key.endswith("_cny") and key.startswith(("base_", "alt_", "delta_"))]
    totals = {key: sum(row[key] for row in pairs) for key in money_fields}
    by_delta = sorted(pairs, key=lambda row: row["delta_net_cny"])
    max_abs = max(pairs, key=lambda row: abs(row["delta_net_cny"]))
    delta = [row["delta_net_cny"] for row in pairs]
    aggregate.update({"totals": totals, "matched_slot_cap_cny": sum(row["slot_cap_cny"] for row in pairs),
                      "positive_days": sum(x > 0 for x in delta), "negative_days": sum(x < 0 for x in delta),
                      "equal_days": sum(x == 0 for x in delta),
                      "mean_delta_net_on_same_slot": sum(row["delta_net_on_slot"] for row in pairs) / len(pairs),
                      "largest_absolute_delta_day": max_abs["session"],
                      "largest_absolute_delta_cny_signed": max_abs["delta_net_cny"],
                      "delta_net_without_largest_absolute_day_cny": sum(delta) - max_abs["delta_net_cny"],
                      "delta_net_without_best_day_cny": sum(delta) - by_delta[-1]["delta_net_cny"]})
    return aggregate


def inspect(repo, native, output):
    files = {}
    pin(ROOT / "PAIRED_SLOT_PROTOCOL.md", PROTOCOL_PIN, files)
    public = repo / "docs/evidence/personal-return-diagnostic-20261119"
    for name, expected in CSV_PINS.items():
        pin(public / name, expected, files)
    old_pins = read_json(public / "result.json")["input_sha256"]

    def native_doc(name):
        expected, = (digest for path, digest in old_pins.items()
                     if path.endswith("/final-ma60-v2/paths/ma60/" + name))
        return read_json(pin(native / name, expected, files))

    request = native_doc("request.json")
    acceptance = native_doc("acceptance.json")
    checkpoint = native_doc("S1/checkpoint.json")
    contract = native_doc("S1/contract.json")
    decisions = native_doc("S1/decisions.json")["decisions"]
    orders = native_doc("S1/execution-orders.json")["orders"]
    execution = request["execution_sessions"]
    require(len(execution) == 440 and execution[0] == "2025-01-02" and execution[-1] == "2026-10-29" and
            execution == checkpoint["completed_sessions"] == [row["session"] for row in decisions],
            "Original completed market clock changed")
    require(acceptance["state"] == "COMPLETED" and acceptance["model_id"] == "M4" and not
            acceptance["live_trading_enabled"] and not acceptance["broker_orders_enabled"], "Wrong research acceptance")
    for name in ("decisions.json", "execution-orders.json"):
        require(checkpoint["native_artifact_pins"][name] == files[str(native / "S1" / name)], "Native checkpoint differs")

    fee_module = repo / "src/qtrade/research/personal/fees.py"
    pin(fee_module, FEE_MODULE_PIN, files)
    sys.path.insert(0, str(repo / "src"))
    from qtrade.research.personal.fees import FeeBand, FeeSchedule

    descriptor = contract["fees"]
    fees = FeeSchedule(**{**descriptor, "bands": tuple(FeeBand(**band) for band in descriptor["bands"])})
    days = read_csv(public / "review-days.csv")
    candidates = read_csv(public / "review-candidates.csv")
    reviews = {row["session"]: row for row in decisions if row["rebalance"]}
    require(list(reviews) == execution[::10] == [day["session"] for day in days] and len(candidates) == 220,
            "Review sample changed")
    buy_by_id = {row["order_id"]: row for row in orders if row["direction"] == 1}
    require(len(buy_by_id) == 46 and set(buy_by_id) == {row["native_order_id"] for row in candidates
                                                     if row["native_order_id"]}, "Original buy orders differ")
    rows = [evaluate_review(day, reviews[day["session"]], [row for row in candidates if row["session"] == day["session"]],
                            buy_by_id, fees) for day in days]
    summary = {"execution_sessions": len(execution), "historical_start": execution[0], "historical_end": execution[-1],
               "periods": {period: aggregate([row for row in rows if row["session"].startswith(period)])
                           for period in ("2025", "2026", "")},
               "fee_spec": descriptor, "base_slippage_bps_per_side": sorted({row["p3_policy"]["slippage_bps_per_side"]
                                                                               for row in reviews.values()}),
               "native_result_id": acceptance["result_id"], "prediction_sha256": acceptance["prediction_sha256"],
               "historical_fit_count": 0, "new_portfolio_paths": 0, "input_sha256": files}
    summary["periods"]["all"] = summary["periods"].pop("")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "review-slots.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(name for row in rows for name in row)))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, default=float, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary["periods"], default=float, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inspect(args.repo.resolve(), args.native.resolve(), args.output.resolve())
