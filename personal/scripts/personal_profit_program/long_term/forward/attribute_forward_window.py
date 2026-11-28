"""Explain the first 60 native paired closes at their original economic cutoff."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parents[1]
if (STUDY / "attribute_native_s1.py").is_file():
    sys.path.insert(0, str(STUDY))

from attribute_native_s1 import ZERO, allocate_dividends, classify_fifo, close, number, open_mark, total
from export_forward_pair_ledgers import RECEIVABLE_FIELDS, base_lane, control_records, pinned_json, read_only_book
from forward_attribution_benchmark import benchmark_openings
from forward_pair_seal import require_research
from pressure_repricing import reprice_pressure
from prove_terminal_disposition import WINDOW_PRESSURE, base_view, committed_request, file_pin, pressure_views, read_closed_events, verify_economic_export
from terminal_fifo import reconcile_native_rights
from validate_forward_pair import (
    BASE_ROLES, CAPITAL, PRESSURE_ROLES, ROLES, SESSIONS, WINDOW_ATTRIBUTION_SCHEMA as SCHEMA, require, seal,
)

from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest
from qtrade.research.personal_execution_attribution import _ranked, account_bridge, fifo_tables


ACCOUNT_SCHEMA = "qtrade.personal-forward-window-attribution-account.v1"


def evidence_bytes(value):
    def decimal_string(item):
        if isinstance(item, Decimal) and item.is_finite():
            return str(item)
        raise TypeError(type(item).__name__)

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      default=decimal_string, allow_nan=False).encode()


def concentration(lots, field, group):
    values = defaultdict(lambda: ZERO)
    for lot in lots:
        if lot[field] is not None:
            values[lot[group]] += lot[field]
    ordered = sorted(values.items(), key=lambda item: (-item[1], item[0]))
    positive = [item for item in ordered if item[1] > ZERO]
    total_positive = sum((value for _, value in positive), ZERO)
    known = sum(values.values(), ZERO) if values else None
    best = positive[0] if positive else None
    return {"groups": [{group: name, "pnl_cny": value} for name, value in ordered],
            "group_count": len(values), "unmeasured_batches": sum(lot[field] is None for lot in lots),
            "net_attributed_cny": known, "best_positive_group": None if best is None else {group: best[0], "pnl_cny": best[1]},
            "top_3_share_of_positive_group_profit": sum((value for _, value in positive[:3]), ZERO) / total_positive if total_positive else None,
            "after_removing_best_positive_group_cny": known - best[1] if best else None}


def daily_attribution(native, ledger, days):
    orders = defaultdict(list)
    seen = set()
    for row in native["orders"]:
        require(row["order_id"] not in seen and row["session"] in days, "FORWARD_ATTRIBUTION_NATIVE_ORDER_ID")
        seen.add(row["order_id"])
        orders[row["session"]].append(row)
    prior = dict(cash=CAPITAL, market_value=ZERO, receivables=ZERO, nav=CAPITAL)
    ranks, targets, daily = {}, {}, []
    for position, booked, decision, projection in zip(native["positions"], native["accounting"]["daily"],
                                                       native["decisions"], ledger["rows"], strict=True):
        day = position["session"]
        day_orders = orders[day]
        require(day == booked["session"] == decision["session"] == projection["session"]
                and set(decision["orders"]) == {row["order_id"] for row in day_orders},
                "FORWARD_ATTRIBUTION_NATIVE_DECISION_ORDERS")
        view = account_bridge(prior, position, booked, day_orders)
        for label, actual, expected in (("NAV", view["nav_end"], projection["nav_cny"]),
                                        ("cash", view["cash_end"], projection["cash_cny"]),
                                        ("stock mark", view["market_value_end"], projection["stock_market_value_cny"]),
                                        ("rights", view["receivables_end"], projection["receivables_cny"]),
                                        ("fees", view["total_fee"], projection["transaction_fees_cny"])):
            close(actual, expected, f"Forward day cash bridge differs {label} on {day}")
        fills = [row for row in day_orders if row["raw_shares"] > 0]
        buy_fills = [row for row in fills if row["direction"] == 1]
        if buy_fills:
            _, eligible = _ranked(decision)
            ranks.update({(day, row["instrument"]): eligible.get(row["instrument"]) for row in buy_fills})
            targets[day] = decision.get("target_entry_exposure")
        marks_known = sum(open_mark(row) is not None for row in fills)
        equity, nav = view["market_value_end"], view["nav_end"]
        daily.append({"session": day, **view,
                      "available_cash_at_close_fraction": view["cash_end"] / nav if nav else None,
                      "stock_exposure_at_close_fraction": equity / nav if nav else None,
                      "available_cash_interest_cny": ZERO,
                      "native_slippage_cny": number(projection["slippage_cost_cny"]),
                      "filled_orders": len(fills), "filled_orders_with_verified_raw_open": marks_known,
                      "closed_holdings_count": projection["holdings_count"], "intent_sha256": projection["intent_sha256"],
                      "settlement_sha256": projection["settlement_sha256"]})
        prior = dict(cash=view["cash_end"], market_value=equity, receivables=view["receivables_end"], nav=nav)
    return daily, ranks, targets


def batch_summary(rows, fields):
    return {"batches": len(rows), "raw_shares": sum(row["raw_shares"] for row in rows),
            **{field: total(rows, field, default=None if rows else ZERO) for field in fields}}


def lane_attribution(native, ledger, days, etf, benchmark, request):
    actions, action_pin = read_closed_events(request, native, days)
    final_cash, cancellation_pin = read_closed_events(request, native, days, cancellation=True)
    _, cancellation_claims = reconcile_native_rights(native, actions, final_cash)
    positions, accounting, orders = native["positions"], native["accounting"]["daily"], native["orders"]
    daily, ranks, targets = daily_attribution(native, ledger, days)
    end = positions[-1]
    fifo = {**native["fifo"], "action_credits": [row for row in native["fifo"].get("action_credits", []) if row["raw_shares"] > 0]}
    share_credits = [{**row, "bonus_share_credits": {code: shares for code, shares in row["bonus_share_credits"].items() if shares}}
                     for row in accounting]
    lots, affected = classify_fifo(days, orders, share_credits, fifo, end["close_prices"], ranks, targets, etf, fifo_tables)
    action_path = Path(request["native_request"]["corporate_actions"]["root"]) / "corporate-actions.json"
    accepted_scope = {"original_document_sha256": action_pin, "included_event_ids": sorted(actions)}
    action_inputs = {}
    dividends = allocate_dividends(action_path, action_pin, accepted_scope, positions, accounting, lots, action_inputs)
    for row in lots:
        stock_net, relative_net, paid = (row[field] for field in ("stock_net_ex_paid_dividend_cny",
            "stock_net_less_etf_ex_paid_dividend_cny", "allocated_paid_dividend_cny"))
        row["stock_net_plus_allocated_paid_dividend_cny"] = stock_net + paid if stock_net is not None else None
        row["stock_net_less_etf_plus_allocated_dividend_cny"] = relative_net + paid if relative_net is not None else None
        row["benchmark_capture_reasons"] = {leg: benchmark["sessions"][day]["reason"] for leg, day in
            (("entry", row["entry_session"]), ("exit", row["exit_session"]))
            if day is not None and benchmark["sessions"][day]["state"] != "OBSERVED"}
    terminal = ledger["rows"][-1]
    paid_dividends, paid_settlements = total(daily, "cash_dividend_credit"), total(daily, "cash_settlement_credit")
    fees, slippage = total(daily, "total_fee"), total(daily, "native_slippage_cny")
    buy_flow, sell_flow = total(daily, "buy_notional"), total(daily, "sell_notional")
    buy_fees = sum((number(row["fee"]) for row in orders if row["direction"] == 1), ZERO)
    sell_fees = fees - buy_fees
    terminal_equity, terminal_nav = number(terminal["stock_market_value_cny"]), number(terminal["nav_cny"])
    rights = {field: number(end[field]) for field in RECEIVABLE_FIELDS}
    terminal_receivables = sum(rights.values(), ZERO)
    stock_ex_credits = sell_flow - buy_flow + terminal_equity - fees
    before_friction = stock_ex_credits + fees + slippage
    net = terminal_nav - CAPITAL
    close(before_friction - fees - slippage + paid_dividends + paid_settlements + terminal_receivables, net,
          "Forward stock, receipts and costs do not reconcile to day-60 NAV")
    close(paid_dividends, native["accounting"]["total_cash_dividend_credits"], "Forward native paid dividend total")
    close(paid_settlements, native["accounting"]["total_final_settlement_cash_credits"], "Forward native paid settlement total")
    attributed_paid = total(lots, "allocated_paid_dividend_cny")
    close(attributed_paid, total(dividends, "allocated_cny"), "Forward dividend batch allocation differs")
    allocated_stock = total(lots, "stock_net_ex_paid_dividend_cny")
    if not affected and not any(row["stock_net_ex_paid_dividend_cny"] is None for row in lots):
        close(allocated_stock, stock_ex_credits, "Forward closed/open FIFO bridge differs")
        close(total(lots, "fee_cny"), fees, "Forward allocated brokerage differs")
        if sum(row["filled_orders"] for row in daily) == sum(row["filled_orders_with_verified_raw_open"] for row in daily):
            close(total(lots, "slippage_cny"), slippage, "Forward allocated slippage differs")
    closed = [row for row in lots if row["exit_session"] is not None]
    opened = [row for row in lots if row["exit_session"] is None]
    matched = [row for row in closed if row["etf_market_pnl_cny"] is not None]
    unmatched = [row for row in closed if row["etf_market_pnl_cny"] is None]
    known_closed_debit = total(closed, "entry_debit_cny")
    matched_debit = total(matched, "entry_debit_cny")
    gross_fields = ("entry_debit_cny", "raw_price_pnl_cny", "fee_cny", "slippage_cny", "etf_market_pnl_cny",
                    "gross_price_less_etf_cny", "stock_net_ex_paid_dividend_cny", "allocated_paid_dividend_cny",
                    "stock_net_less_etf_plus_allocated_dividend_cny")
    matched_summary = batch_summary(matched, gross_fields)
    if not matched:
        matched_summary.update({field: None for field in ("etf_market_pnl_cny", "gross_price_less_etf_cny",
                                                          "stock_net_less_etf_plus_allocated_dividend_cny")})
    match_complete = not opened and not unmatched and not affected and abs(allocated_stock - stock_ex_credits) <= Decimal(".000001")
    match_state = ("NO_CLOSED_BATCHES" if not closed else "NONE" if not matched else "PARTIAL" if unmatched else "COMPLETE")
    role_result = {"whole_account": {"starting_cash_cny": CAPITAL, "cash_counterfactual_terminal_cny": CAPITAL,
            "cash_counterfactual_net_cny": ZERO, "terminal_nav_cny": terminal_nav, "native_net_cny": net,
            "terminal_available_cash_cny": number(terminal["cash_cny"]), "terminal_stock_market_value_cny": terminal_equity,
            "terminal_receivables_cny": terminal_receivables, "terminal_receivable_components_cny": rights,
            "deployed_buy_debit_cny": buy_flow + buy_fees, "sell_credit_net_of_fees_cny": sell_flow - sell_fees,
            "brokerage_fees_cny": fees, "slippage_cny": slippage, "paid_dividends_cny": paid_dividends,
            "paid_final_cash_cny": paid_settlements, "paid_dividends_attributed_cny": attributed_paid,
            "paid_dividends_unallocated_cny": paid_dividends - attributed_paid, "stock_cash_and_mark_net_ex_rights_cny": stock_ex_credits,
            "stock_and_mark_pnl_before_friction_cny": before_friction, "verified_fifo_gross_stock_price_pnl_cny": total(lots, "raw_price_pnl_cny", default=None),
            "fifo_stock_pnl_unallocated_cny": stock_ex_credits - allocated_stock,
            "net_less_etf_gross_if_all_stock_batches_matched_cny": net - total(matched, "etf_market_pnl_cny") if match_complete else None},
        "idle_cash_and_exposure": {"idle_cash_opportunity_pnl_cny": ZERO, "cash_basis": "AVAILABLE_CASH_AT_EACH_NATIVE_CLOSE_ZERO_YIELD",
            "mean_available_cash_cny": total(daily, "cash_end") / len(days),
            "mean_available_cash_fraction": total(daily, "available_cash_at_close_fraction") / len(days),
            "mean_stock_exposure_fraction": total(daily, "stock_exposure_at_close_fraction") / len(days)},
        "matched_closed": {**matched_summary, "all_closed_batches": len(closed), "coverage_state": match_state,
            "known_closed_entry_debit_cny": known_closed_debit, "closed_batches_missing_entry_debit": sum(row["entry_debit_cny"] is None for row in closed),
            "matched_fraction_of_known_closed_entry_debit": matched_debit / known_closed_debit if known_closed_debit else None,
            "matched_fraction_of_all_account_buy_debits": matched_debit / (buy_flow + buy_fees) if buy_flow + buy_fees else None},
        "unmatched_closed": {**batch_summary(unmatched, ("entry_debit_cny", "raw_price_pnl_cny", "stock_net_ex_paid_dividend_cny")),
            "reason_counts": dict(Counter(row["benchmark_state"] for row in unmatched))},
        "open_exposure": {**batch_summary(opened, ("entry_debit_cny", "terminal_mark_value_cny", "stock_net_ex_paid_dividend_cny")),
            "native_stock_mark_cny": terminal_equity, "benchmark_state": "RIGHT_CENSORED_NO_ACTUAL_EXIT_OPEN" if opened else "NO_OPEN_BATCHES"},
        "concentration": {state: {name: concentration(subset, field, group) for name, group in
            (("by_security", "instrument"), ("by_entry_session", "entry_session"))} for state, subset, field in (
                ("stock_net_plus_allocated_paid_dividends", lots, "stock_net_plus_allocated_paid_dividend_cny"),
                ("matched_closed_net_less_etf_plus_allocated_paid_dividends", matched, "stock_net_less_etf_plus_allocated_dividend_cny"))},
        "rights_and_unallocated_lots": {"corporate_action_source_sha256": action_pin, "final_cash_source_sha256": cancellation_pin,
            "unallocated_security_reasons": affected, "paid_dividend_allocation_states": dict(Counter(row["state"] for row in dividends)),
            "final_cash_event_state": "EVENT_SOURCE_UNAVAILABLE" if cancellation_claims is None else "NATIVE_EVENT_TOTALS_RECONCILED",
            "terminal_rights_state": "UNREALIZED_RIGHTS_MARK_IN_DAY60_NAV" if terminal_receivables else "NO_TERMINAL_RIGHTS_MARK"}}
    return role_result, {"batches": lots, "cash_and_exposure_daily": daily, "paid_dividend_events": dividends}


def pair_delta(first, latter):
    baseline, candidate = (row["whole_account"] for row in (first, latter))
    source_fields = {"stock_and_mark_pnl_before_friction_cny": 1, "brokerage_fees_cny": -1, "slippage_cny": -1,
                     "paid_dividends_cny": 1, "paid_final_cash_cny": 1, "terminal_receivables_cny": 1}
    bridge = {field: sign * (candidate[field] - baseline[field]) for field, sign in source_fields.items()}
    net = candidate["native_net_cny"] - baseline["native_net_cny"]
    close(sum(bridge.values(), ZERO), net, "Forward candidate minus benchmark components do not reconcile")
    first_match, latter_match = (row["matched_closed"] for row in (first, latter))
    matched = {field: latter_match[field] - first_match[field] if first_match["batches"] and latter_match["batches"]
               and first_match[field] is not None and latter_match[field] is not None else None for field in (
                   "entry_debit_cny", "raw_price_pnl_cny", "etf_market_pnl_cny", "gross_price_less_etf_cny",
                   "stock_net_less_etf_plus_allocated_dividend_cny")}
    return {"native_net_candidate_less_baseline_cny": net, "contributions_to_native_net_difference_cny": bridge,
            "matched_closed_diagnostics_candidate_less_baseline": {"basis": "EACH_LANE_OWN_VERIFIED_CLOSED_FILLS",
                "baseline_batches": first_match["batches"], "candidate_batches": latter_match["batches"], **matched}}


def build_forward_attribution(pair_root, economic_export, economic_export_sha256, economic_pressure_manifest,
                              economic_pressure_sha256, window_request, benchmark_source, benchmark_sha256):
    """Recompute pinned first-60 attribution bytes without writing an account or report."""
    require_research()
    root, export, pressure_path, request_path = (Path(path).resolve() for path in
        (pair_root, economic_export, economic_pressure_manifest, window_request))
    now = datetime.now(timezone.utc)
    pressure = pinned_json(pressure_path, economic_pressure_sha256)
    days = pressure["execution_sessions"]
    require(pressure["schema_version"] == WINDOW_PRESSURE and pressure["slippage_bps_per_side"] == 10
            and len(days) == SESSIONS and set(pressure["roles"]) == set(PRESSURE_ROLES),
            "FORWARD_ATTRIBUTION_FIXED_60_AND_ORIGINAL_PRESSURE_REQUIRED")
    registration, calendar, joint, seals = control_records(root, pressure, now)
    protocol, protocol_pin = registration["protocol"], registration["protocol_sha256"]
    boundary = days[-1]
    request = committed_request(request_path, days, joint[boundary])
    bases = {role: base_lane(root / role, registration, role, days, calendar, joint, seals) for role in BASE_ROLES}
    require(all(lane[boundary]["receipt"]["paired_calendar"] == calendar for lane in bases.values()),
            "FORWARD_ATTRIBUTION_NATIVE_CALENDAR_BINDING")
    pressures = pressure_views(pressure_path, pressure, days, protocol, bases)
    ledgers, pins, _ = verify_economic_export(export, economic_export_sha256, protocol, protocol_pin, calendar, days, pressure,
                                              economic_pressure_sha256, bases, pressures, joint, seals, now)
    with read_only_book(root / "baseline") as connection:
        contract = paper._configuration(connection)["execution_contract"]
    require(digest(contract) == protocol["matching_terms_sha256"], "FORWARD_ATTRIBUTION_FROZEN_FEE_TERMS")
    etf, benchmark, sources = benchmark_openings(benchmark_source, benchmark_sha256, registration, calendar, days, request, joint[boundary], now)
    accounts, orders, files = {}, {}, {"benchmark-receipt.json": evidence_bytes(benchmark)}
    for role in ROLES:
        native = pressures[role][0] if role in PRESSURE_ROLES else base_view(root, role, bases[role][boundary])
        orders[role] = native["orders"]
        result, detail = lane_attribution(native, ledgers[role], days, etf, benchmark, request)
        terminal = ledgers[role]["rows"][-1]
        binding = {"account_id": protocol["account_ids"][role], "ledger_sha256": pins[role],
                   "terminal_settlement_sha256": terminal["settlement_sha256"], "last_intent_sha256": terminal["intent_sha256"],
                   "slippage_bps_per_side": ledgers[role]["slippage_bps_per_side"]}
        relative = f"receipts/attribution/{role}.json"
        files[relative] = evidence_bytes({"schema_version": ACCOUNT_SCHEMA, "protocol_sha256": protocol_pin,
            "evidence_kind": protocol["evidence_kind"], "role": role, "window_sessions": days, "native_window_sha256": digest(native),
            "benchmark_receipt_sha256": file_pin(files["benchmark-receipt.json"]), **binding, **detail})
        accounts[role] = {**binding, **result, "receipt_path": relative, "receipt_sha256": file_pin(files[relative])}
    sources.verify()
    repricing = {role: reprice_pressure(
        orders[role], orders[stress_role], contract["fees"], ledgers[role]["slippage_bps_per_side"],
        ledgers[stress_role]["slippage_bps_per_side"],
        accounts[stress_role]["whole_account"]["native_net_cny"] - accounts[role]["whole_account"]["native_net_cny"],
    ) for role, stress_role in zip(BASE_ROLES, PRESSURE_ROLES, strict=True)}
    coverage = "NONE" if not etf else "COMPLETE" if len(etf) == len(days) else "PARTIAL"
    report = {"schema_version": SCHEMA, "state": "ATTRIBUTED", "accounting_bridge_reconciled": True,
              "evidence_kind": protocol["evidence_kind"],
              "protocol_sha256": protocol_pin, "economic_export_sha256": economic_export_sha256,
              "economic_pressure_sha256": economic_pressure_sha256, "source_request_sha256": joint[boundary]["settlement_request_sha256"],
              "window_sessions": days, "economic_cutoff_session": boundary, "native_market_observed_at": joint[boundary]["market_observed_at"],
              "benchmark_source_sha256": benchmark_sha256, "benchmark_receipt_path": "benchmark-receipt.json",
              "benchmark_basis": "SH510300_HFQ_GROSS_OPEN_TO_OPEN_ON_ACTUAL_STOCK_ENTRY_DEBIT",
              "benchmark_coverage_state": coverage, "benchmark_observed_sessions": len(etf),
              "benchmark_session_reasons": dict(Counter(row["reason"] for row in benchmark["sessions"].values() if "reason" in row)),
              "accounts": accounts, "paired_differences": {"base": pair_delta(accounts["baseline"], accounts["candidate"]),
                  "stress": pair_delta(accounts["stress_baseline"], accounts["stress_candidate"])},
              "cost_pressure_repricing": repricing,
              "files_sha256": {name: file_pin(data) for name, data in files.items()}}
    files["forward-attribution.json"] = evidence_bytes(report)
    return json.loads(files["forward-attribution.json"]), files


def attribute_forward_window(pair_root, economic_export, economic_export_sha256, economic_pressure_manifest,
                              economic_pressure_sha256, window_request, benchmark_source, benchmark_sha256, output):
    """Write only a fresh forward attribution directory."""
    destination = Path(output).absolute()
    roots = [Path(pair_root), Path(economic_export), Path(economic_pressure_manifest).parent, Path(benchmark_source).parent]
    require(destination.resolve() == destination and not destination.exists()
            and not any((parent / "account.sqlite3").is_file() for parent in destination.parents)
            and all(not destination.is_relative_to(root.resolve()) and not root.resolve().is_relative_to(destination) for root in roots),
            "FORWARD_ATTRIBUTION_FRESH_OUTPUT_REQUIRED")
    report, files = build_forward_attribution(pair_root, economic_export, economic_export_sha256, economic_pressure_manifest,
                                              economic_pressure_sha256, window_request, benchmark_source, benchmark_sha256)
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pair-root", "economic-export", "economic-pressure-manifest", "window-request", "benchmark-source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("economic-export-sha256", "economic-pressure-sha256", "benchmark-sha256"):
        parser.add_argument(f"--{name}", required=True)
    report = attribute_forward_window(**vars(parser.parse_args()))
    print(json.dumps({key: report[key] for key in ("state", "evidence_kind", "economic_cutoff_session", "benchmark_observed_sessions")}, sort_keys=True))


if __name__ == "__main__":
    main()
