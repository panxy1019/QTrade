"""Project a pinned pressure replay and its matching P3 closes into four verifier ledgers.

Use the pressure replay of the 60th committed request for the full evaluation.
An earlier replay produces interim ledgers for that same committed prefix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from forward_pair_seal import read_seal, require_research
from run_forward_pair import require_first_signals
from validate_forward_pair import (
    BASE_ROLES, CAPITAL, CNY_TOLERANCE, LEDGER_SCHEMA, PRESSURE_ROLES, PROTOCOL_SCHEMA,
    amount, axis_for, flag, instant, local_time, require, seal, validate_pair,
)

from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest


PRESSURE_SCHEMA = "qtrade.personal-forward-pressure.v1"
PRESSURE_SETTLEMENT_SCHEMA = "qtrade.personal-forward-pressure-settlement.v1"
ACCOUNTING_SCHEMA = "qtrade.personal-native-action-accounting.v2"
RECEIVABLE_FIELDS = ("dividend_receivable_cny", "bonus_receivable_value_cny", "settlement_receivable_cny")


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def pinned_json(path, expected):
    require(path.resolve() == path and path.is_file() and path.stat().st_nlink == 1,
            "FORWARD_EXPORT_ARTIFACT_PATH")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == seal(expected), "FORWARD_EXPORT_ARTIFACT_BYTES_CHANGED")
    return json.loads(data.decode("utf-8-sig"))


@contextmanager
def read_only_book(root):
    database = root / "account.sqlite3"
    require(root.resolve() == root and database.resolve() == database and database.is_file()
            and database.stat().st_nlink == 1, "FORWARD_EXPORT_SQLITE_PATH")
    with paper._read_transaction(root) as connection:
        connection.execute("PRAGMA query_only=ON")
        yield connection


def control_records(root, pressure, now):
    days = pressure["execution_sessions"]
    require(type(days) is list and bool(days), "FORWARD_EXPORT_EXECUTION_SESSIONS")
    with read_only_book(root / "control") as connection:
        registration = paper._document(connection, "pair", "registration")
        require(registration is not None, "FORWARD_EXPORT_REGISTER_FIRST")
        protocol = registration["protocol"]
        protocol_pin = seal(registration["protocol_sha256"])
        require(protocol["schema_version"] == PROTOCOL_SCHEMA
                and protocol["evidence_kind"] == pressure["evidence_kind"]
                and protocol_pin == pressure["protocol_sha256"], "FORWARD_EXPORT_PROTOCOL_BINDING")
        calendars = [registration["initial_calendar"]]
        for (key,) in connection.execute("SELECT key FROM documents WHERE kind='calendar-append' ORDER BY key"):
            expanded = paper._document(connection, "calendar-append", key)
            previous = calendars[-1]["sessions"]
            require(len(expanded["sessions"]) > len(previous) and expanded["sessions"][:len(previous)] == previous,
                    "FORWARD_EXPORT_CALENDAR_PREFIX_CHANGED")
            calendars.append(expanded)
        proof_pin = seal(pressure["calendar_proof_sha256"])
        matches = [entry["sessions"] for entry in calendars if entry["calendar_sha256"] == proof_pin]
        require(len(matches) == 1, "FORWARD_EXPORT_APPROVED_CALENDAR_PROOF_REQUIRED")
        calendar = matches[0]
        _, axis = axis_for(calendar, protocol["start_session"])
        require(days == axis[:len(days)], "FORWARD_EXPORT_MUST_USE_FIXED_EXECUTION_PREFIX")
        settle_records, seals = {}, {}
        replay_time = instant(pressure["replayed_at"])
        for index, day in enumerate(days, 1):
            settlement = paper._document(connection, "joint-settlement", day)
            reservation = paper._document(connection, "settlement-request", day)
            require(settlement is not None and reservation is not None
                    and settlement["state"] == "SETTLED" and settlement["evidence_kind"] == protocol["evidence_kind"]
                    and settlement["completed_sessions"] == reservation["execution_sessions"] == days[:index]
                    and all(settlement[name] == reservation[name] for name in
                            ("settlement_request_sha256", "market_snapshot_sha256", "market_observed_at")),
                    f"FORWARD_EXPORT_JOINT_SETTLEMENT_MISSING_OR_CHANGED:{day}")
            latest = read_seal(root / "seals", day, protocol_pin=protocol_pin)
            require(latest is not None and latest["evidence_kind"] == protocol["evidence_kind"]
                    and latest["joint_seal_sha256"] == seal(settlement["joint_seal_sha256"]),
                    f"FORWARD_EXPORT_JOINT_SEAL_BINDING:{day}")
            require_first_signals(registration, day, latest["signals"])
            seals[day] = latest
            require(reservation["joint_seal_ids"] == {session: value["joint_seal_sha256"] for session, value in seals.items()},
                    f"FORWARD_EXPORT_REQUEST_SEAL_PREFIX:{day}")
            require(set(settlement["native_settlement_sha256"]) == set(BASE_ROLES)
                    and local_time(day, 15) <= instant(settlement["market_observed_at"])
                    <= instant(settlement["committed_at"]) <= replay_time <= now,
                    f"FORWARD_EXPORT_MARKET_OR_REPLAY_CLOCK:{day}")
            settle_records[day] = settlement
    require(seal(pressure["source_request_sha256"]) == settle_records[days[-1]]["settlement_request_sha256"],
            "FORWARD_EXPORT_PRESSURE_SOURCE_REQUEST")
    return registration, calendar, settle_records, seals


def native_documents(path, pins):
    require(path.resolve() == path and set(pins) == set(paper.NATIVE_FILES), "FORWARD_EXPORT_NATIVE_FILE_SET")
    values = {name: pinned_json(path / name, checksum) for name, checksum in pins.items()}
    return {"positions": values["positions.json"]["positions"], "orders": values["execution-orders.json"]["orders"],
            "risk": values["risk.json"]["observations"], "fifo": values["fifo.json"],
            "decisions": values["decisions.json"]["decisions"], "accounting": values["accounting.json"],
            "summary": values["summary.json"]}


def currency(value, field):
    return amount(str(value), field)


def native_economics(native, days, matching_terms, slippage):
    summary, accounting = native["summary"], native["accounting"]
    require(summary["state"] == "COMPLETE_SOFTWARE_VALIDATION_ONLY"
            and summary["live_trading_enabled"] is False and summary["trained_or_predicted"] is False
            and summary["account_or_live_authority"] is False
            and summary["contract_id"] == matching_terms and currency(summary["initial_cash"], "initial_cash") == CAPITAL
            and accounting["schema_version"] == ACCOUNTING_SCHEMA
            and summary["cash_shares_nav_cost_turnover_reconciled"] is True
            and accounting["cash_shares_nav_cost_turnover_reconciled"] is True,
            "FORWARD_EXPORT_NATIVE_RECONCILIATION_REQUIRED")
    grids = (native["positions"], native["risk"], native["decisions"], accounting["daily"])
    require(all([row["session"] for row in grid] == days for grid in grids), "FORWARD_EXPORT_NATIVE_DAILY_GRID")
    orders = defaultdict(list)
    seen_orders = set()
    for order in native["orders"]:
        key = (order["session"], order["order_id"])
        require(order["session"] in days and key not in seen_orders and type(order["direction"]) is int
                and order["direction"] in (0, 1) and order["slippage_bps_per_side"] == slippage,
                "FORWARD_EXPORT_NATIVE_ORDER_SCOPE")
        orders[order["session"]].append(order)
        seen_orders.add(key)
    output, opening_cash, opening_nav = {}, CAPITAL, CAPITAL
    for position, risk, decision, account in zip(*grids, strict=True):
        day = position["session"]
        policy = decision["p3_policy"]
        require(policy["policy_id"] == "S1" and policy["market_filter"] is True and policy["slippage_bps_per_side"] == slippage
                and policy["extra_slippage_bps_per_side"] == slippage - 5 and decision["contract_id"] == matching_terms,
                "FORWARD_EXPORT_NATIVE_POLICY_BINDING")
        cash = currency(position["cash"], "cash")
        nav = currency(position["net_asset_value"], "nav")
        stock = currency(position["market_value"], "market_value")
        rights = {field: currency(position[field], field) for field in RECEIVABLE_FIELDS}
        fees = sum((currency(row["fee"], "fee") for row in orders[day]), Decimal(0))
        slip = sum((currency(row["slippage_cost_cny"], "slippage") for row in orders[day]), Decimal(0))
        checks = [(cash, account["cash"]), (nav, account["nav"]), (nav, risk["nav"]),
                  (stock, account["stock_value"]), (fees, account["fees"])]
        checks.extend((value, account[field]) for field, value in rights.items())
        require(all(abs(lhs - currency(rhs, "native_accounting_amount")) <= CNY_TOLERANCE for lhs, rhs in checks),
                f"FORWARD_EXPORT_NATIVE_CASH_FEES_OR_RIGHTS_MISMATCH:{day}")
        filled = [row for row in orders[day] if currency(row["raw_shares"], "raw_shares") > 0]
        output[day] = {"opening_nav_cny": str(opening_nav), "opening_cash_cny": str(opening_cash),
                       "nav_cny": str(nav), "cash_cny": str(cash), "stock_market_value_cny": str(stock),
                       "receivables_cny": str(sum(rights.values(), Decimal(0))), "external_cash_flow_cny": "0",
                       "holdings_count": sum(currency(value, "holding_shares") > 0 for value in position["holdings"].values()),
                       "simulated_fill_count": len(filled), "buy_fill_count": sum(row["direction"] == 1 for row in filled),
                       "transaction_fees_cny": str(fees), "slippage_cost_cny": str(slip),
                       "drawdown": str(currency(risk["drawdown"], "drawdown")), "reconciled": True,
                       "risk_halted": flag(risk["halted"], "halted"), "risk_stop_new": flag(risk["stop_new"], "stop_new"),
                       "risk_accepts_new_at_decision": flag(decision["risk_accepts_new"], "risk_accepts_new"),
                       "mark_only": flag(decision.get("mark_only", False), "mark_only")}
        opening_cash, opening_nav = cash, nav
    return output


def base_lane(root, registration, role, days, calendar, joint, seals):
    protocol, protocol_pin = registration["protocol"], registration["protocol_sha256"]
    account = protocol["account_ids"][role]
    terms = protocol["matching_terms_sha256"]
    with read_only_book(root) as connection:
        state = paper._state(connection)
        config = paper._configuration(connection, state)
        require(config is not None and state["completed_sessions"][:len(days)] == days
                and not set(state["mark_only_sessions"]).intersection(days)
                and config["account_id"] == account and config["model"] == registration["models"][role]
                and digest(config["execution_contract"]) == terms
                and config["paired_research"] == {"protocol_sha256": protocol_pin, "role": role,
                                                   "evidence_kind": protocol["evidence_kind"],
                                                   "start_session": protocol["start_session"]}
                and all(config[field] is False for field in
                        ("live_trading_enabled", "broker_orders_enabled", "online_auto_retraining")),
                "FORWARD_EXPORT_BASE_LANE_BINDING")
        records, input_ids, prior_checkpoint = {}, {}, None
        for index, day in enumerate(days, 1):
            native_receipt = paper._document(connection, "settlement", day)
            intent = paper._intent(connection, day, state)
            daily_input = paper._document(connection, "input", day)
            require(daily_input is not None, f"FORWARD_EXPORT_INPUT_RECEIPT:{role}:{day}")
            input_ids[day] = seal(daily_input["input_id"])
            journal, saved = joint[day], seals[day]
            require(native_receipt is not None and digest(native_receipt) == journal["native_settlement_sha256"][role]
                    and native_receipt["execution_sessions"] == days[:index]
                    and native_receipt["input_ids"] == input_ids
                    and native_receipt["paired_calendar"] == calendar[:len(native_receipt["paired_calendar"])]
                    and instant(native_receipt["market_observed_at"]) == instant(journal["market_observed_at"])
                    <= instant(native_receipt["ledger_calculated_at"]) <= instant(journal["committed_at"]),
                    f"FORWARD_EXPORT_BASE_SETTLEMENT_MISMATCH:{role}:{day}")
            check_intent(intent, saved, role, account, prior_checkpoint)
            prior_checkpoint = seal(native_receipt["checkpoint_id"])
            path = root / native_receipt["native_output_relative"]
            require(path.is_relative_to(root / "native") and path.resolve() == path,
                    "FORWARD_EXPORT_NATIVE_OUTPUT_PATH")
            native = native_documents(path, native_receipt["native_file_pins"])
            require(digest(native) == native_receipt.get("native_checkpoint_id", prior_checkpoint),
                    "FORWARD_EXPORT_NATIVE_CHECKPOINT_MISMATCH")
            today = native_economics(native, days[:index], terms, 5)[day]
            records[day] = {"economics": today, "receipt": native_receipt, "intent": intent, "input_id": input_ids[day]}
        if state["completed_sessions"] == days:
            require(state["checkpoint_id"] == prior_checkpoint, "FORWARD_EXPORT_BASE_FINAL_CHECKPOINT_MISMATCH")
    return records


def check_intent(intent, saved, role, account, prior_checkpoint):
    signal = saved["signals"][role]
    require(intent is not None and saved["account_ids"][role] == account == intent["account_id"]
            and intent["intent_id"] == digest({key: value for key, value in intent.items() if key != "intent_id"})
            and intent["execution_session"] == saved["execution_session"] == intent["nominal_execution_session"]
            and intent["reschedule_reason"] is None and intent["signal_session"] == saved["signal_session"]
            and intent["signal_content_hash"] == signal["content_hash"]
            and intent["signal_run_id"] == signal["signal_run_id"]
            and intent["data_pin"] == saved["source_data_pin"]
            and instant(intent["data_ready_at"]) == instant(saved["source_ready_at"])
            and instant(intent["frozen_at"]) == instant(saved["cohort_sealed_at"])
            and intent["joint_seal_sha256"] == saved["joint_seal_sha256"]
            and intent["prior_checkpoint_id"] == saved["checkpoints"][role] == prior_checkpoint,
            f"FORWARD_EXPORT_NATIVE_INTENT_BINDING:{role}:{saved['execution_session']}")


def pressure_lane(manifest_path, pressure, role, source_role, account, records, days, terms):
    line = pressure["roles"][role]
    require(line["source_role"] == source_role and line["account_id"] == account
            and line["native_output_relative"] == role
            and line["original_intent_ids"] == {day: item["intent"]["intent_id"] for day, item in records.items()}
            and line["base_settlement_sha256"] == {day: digest(item["receipt"]) for day, item in records.items()}
            and line["native_input_ids"] == {day: item["input_id"] for day, item in records.items()},
            f"FORWARD_EXPORT_PRESSURE_ORIGIN_MISMATCH:{role}")
    native = native_documents(manifest_path.parent / role, line["native_file_sha256"])
    return line, native_economics(native, days, terms, 10)


def export_ledgers(pair_root, pressure_manifest, pressure_sha256, output):
    """Read committed source books and write only a new standalone projection directory."""
    require_research()
    pair = Path(pair_root).resolve()
    manifest_path = Path(pressure_manifest).resolve()
    destination = Path(output).absolute()
    require(destination.resolve() == destination and not destination.exists()
            and not any((parent / "account.sqlite3").is_file() for parent in destination.parents)
            and all(not destination.is_relative_to(root) and not root.is_relative_to(destination)
                    for root in (pair, manifest_path.parent)), "FORWARD_EXPORT_FRESH_DISJOINT_OUTPUT")
    pressure = pinned_json(manifest_path, pressure_sha256)
    require(pressure["schema_version"] == PRESSURE_SCHEMA and pressure["slippage_bps_per_side"] == 10
            and set(pressure["roles"]) == set(PRESSURE_ROLES),
            "FORWARD_EXPORT_PRESSURE_SCHEMA")
    now = datetime.now(timezone.utc)
    registration, calendar, joint, seals = control_records(pair, pressure, now)
    protocol, protocol_pin = registration["protocol"], registration["protocol_sha256"]
    terms, days = protocol["matching_terms_sha256"], pressure["execution_sessions"]
    base = {role: base_lane(pair / role, registration, role, days, calendar, joint, seals) for role in BASE_ROLES}
    readiness = {
        day: max(instant(saved["source_ready_at"]),
                 *(instant(signal["decision_available_at"]) for signal in saved["signals"].values()),
                 *(instant(signal["risk_observation"]["available_at"]) for signal in saved["signals"].values())).isoformat()
        for day, saved in seals.items()
    }
    files, ledgers = {}, {}
    for source_role, stress_role in zip(BASE_ROLES, PRESSURE_ROLES, strict=True):
        origin = base[source_role]
        stress, replay = pressure_lane(manifest_path, pressure, stress_role, source_role,
                                       protocol["account_ids"][stress_role], origin, days, terms)
        for role in (source_role, stress_role):
            rows = []
            for day in days:
                item, journal, saved = origin[day], joint[day], seals[day]
                intent, receipt = item["intent"], item["receipt"]
                if role == source_role:
                    economics = item["economics"]
                    calculation_clock = receipt["ledger_calculated_at"]
                else:
                    economics = replay[day]
                    calculation_clock = pressure["replayed_at"]
                    receipt = {"schema_version": PRESSURE_SETTLEMENT_SCHEMA, "evidence_kind": protocol["evidence_kind"],
                               "account_id": protocol["account_ids"][role], "source_role": source_role,
                               "execution_session": day, "protocol_sha256": protocol_pin,
                               "calendar_proof_sha256": pressure["calendar_proof_sha256"],
                               "pressure_manifest_sha256": pressure_sha256, "replayed_at": calculation_clock,
                               "source_request_sha256": pressure["source_request_sha256"],
                               "original_intent_id": intent["intent_id"], "native_input_id": item["input_id"],
                               "base_settlement_sha256": digest(item["receipt"]), "joint_seal_sha256": saved["joint_seal_sha256"],
                               "market_snapshot_sha256": journal["market_snapshot_sha256"],
                               "market_observed_at": journal["market_observed_at"], "native_file_sha256": stress["native_file_sha256"]}
                relative = f"settlements/{role}/{day}.json"
                files[relative] = canonical_bytes(receipt)
                rows.append({**economics, "session": day, "signal_session": saved["signal_session"],
                             "decision_ready_at": readiness[day], "source_ready_at": saved["source_ready_at"],
                             "decision_snapshot_sha256": saved["source_data_pin"],
                             "intent_frozen_at": intent["frozen_at"], "intent_sha256": intent["intent_id"],
                             "cohort_sealed_at": saved["cohort_sealed_at"], "joint_seal_sha256": saved["joint_seal_sha256"],
                             "market_observed_at": journal["market_observed_at"], "market_snapshot_sha256": journal["market_snapshot_sha256"],
                             "settled_at": calculation_clock, "settlement_sha256": digest(receipt), "settlement_receipt_relative": relative})
            ledgers[role] = {"schema_version": LEDGER_SCHEMA, "evidence_kind": protocol["evidence_kind"],
                             "protocol_sha256": protocol_pin, "matching_terms_sha256": terms,
                             "account_id": protocol["account_ids"][role], "strategy_sha256": protocol[f"{source_role}_strategy_sha256"],
                             "initial_cash_cny": str(CAPITAL), "initial_holdings_count": 0, "rows": rows,
                             "slippage_bps_per_side": 5 if role == source_role else 10}
            files[f"{role}.json"] = canonical_bytes(ledgers[role])
    verifier = validate_pair(protocol, protocol_pin, calendar, ledgers, now=now)
    export = {"state": "PROJECTED", "evidence_kind": protocol["evidence_kind"], "protocol_sha256": protocol_pin,
              "calendar_proof_sha256": pressure["calendar_proof_sha256"], "pressure_manifest_sha256": pressure_sha256,
              "execution_sessions": days, "verifier_state_without_endpoints": verifier["state"],
              "files_sha256": {path: hashlib.sha256(data).hexdigest() for path, data in files.items()}}
    destination.mkdir(exist_ok=False)
    for relative, data in {**files, "export.json": canonical_bytes(export)}.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    return export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--pressure-manifest", type=Path, required=True)
    parser.add_argument("--pressure-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export_ledgers(args.pair_root, args.pressure_manifest, args.pressure_sha256, args.output)
    print(json.dumps({key: result[key] for key in ("state", "evidence_kind", "execution_sessions",
                                                   "verifier_state_without_endpoints")}, sort_keys=True))


if __name__ == "__main__":
    main()
