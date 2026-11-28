"""Replay one committed forward prefix through the native engine at 10bp/side."""

from __future__ import annotations

import argparse
import json
from hashlib import file_digest
from pathlib import Path

from forward_day_input_pins import load_calendar_proof, paired_frozen_inputs
from forward_pair_seal import read_seal
from forward_regulatory_schedule import bind_regulatory_schedule
from run_forward_pair import POLICY, ROLES, _calendar_entry, _clock, _context, _control, _lane, _settlement_pin
from validate_forward_pair import SESSIONS, read_json, seal

from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import require
from qtrade.research.personal.regulatory_risk import RegulatoryGuard
from qtrade.research.personal_forward_signals import timestamp
from qtrade.research.personal_p3_strategy import P3Policy, run_p3_portfolio


SCHEMA = "qtrade.personal-forward-pressure.v1"
TAIL_SCHEMA = "qtrade.personal-forward-pressure-tail.v1"
STRESS_POLICY = P3Policy("S1", extra_slippage_bps_per_side=5, market_filter=True)


def _file_pin(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _read_lane(root, role, registration, days, proof, seals, joint):
    lane = _lane(root, role)
    with paper._read_transaction(lane) as connection:
        state = paper._state(connection)
        config = paper._configuration(connection, state)
        protocol = registration["protocol"]
        require(config.get("paired_research") == _context(registration, role)
                and config["account_id"] == protocol["account_ids"][role]
                and config["model"] == registration["models"][role]
                and config["policy"] == POLICY.descriptor()
                and digest(config["execution_contract"]) == protocol["matching_terms_sha256"]
                and state["completed_sessions"][:len(days)] == days,
                "FORWARD_PRESSURE_BASE_ACCOUNT_OR_WINDOW")
        intents, native_inputs, receipts, calendars = [], {}, {}, {}
        for offset, day in enumerate(days, 1):
            intent = paper._intent(connection, day, state)
            receipt = paper._document(connection, "settlement", day)
            recorded_input = paper._document(connection, "input", day)
            require(intent is not None and receipt is not None and recorded_input is not None
                    and seal(intent["intent_id"]) == digest({k: v for k, v in intent.items() if k != "intent_id"})
                    and intent["joint_seal_sha256"] == seals[day]["joint_seal_sha256"]
                    and intent["signal_content_hash"] == seals[day]["signals"][role]["content_hash"]
                    and intent["prior_checkpoint_id"] == seals[day]["checkpoints"][role]
                    and receipt["execution_sessions"] == days[:offset]
                    and receipt["input_ids"][day] == recorded_input["input_id"]
                    and timestamp(receipt["market_observed_at"]) == timestamp(joint[day]["market_observed_at"]),
                    "FORWARD_PRESSURE_BASE_INTENT_OR_CLOSE")
            native_inputs[day] = seal(recorded_input["input_id"])
            receipts[day] = _settlement_pin(lane, {"settlement": receipt})
            calendars[day] = receipt["paired_calendar"]
            require(receipts[day] == joint[day]["native_settlement_sha256"][role],
                    "FORWARD_PRESSURE_JOINED_CLOSE_CHANGED")
            intents.append(intent)
        require(receipt["paired_calendar"] == list(proof.sessions),
                "FORWARD_PRESSURE_ORIGINAL_SETTLEMENT_CALENDAR")
    return {"intents": intents, "pins": native_inputs, "receipts": receipts, "calendars": calendars}


def _window_native(path, pins):
    require(path.resolve() == path and set(pins) == set(paper.NATIVE_FILES),
            "FORWARD_PRESSURE_TAIL_WINDOW_NATIVE_PATH")
    for name, expected in pins.items():
        source = path / name
        require(source.resolve() == source and source.stat().st_nlink == 1
                and _file_pin(source) == seal(expected), "FORWARD_PRESSURE_TAIL_WINDOW_NATIVE_CHANGED")
    return paper._native_documents(path)


def _window_data(path, pin, protocol, protocol_pin, days, lanes, joint, registered, moment, target):
    origin = path.absolute()
    require(origin.resolve() == origin and origin.stat().st_nlink == 1
            and not target.is_relative_to(origin.parent) and not origin.parent.is_relative_to(target),
            "FORWARD_PRESSURE_TAIL_DISJOINT_WINDOW_REQUIRED")
    window, observed_pin = read_json(origin)
    fixed = days[:SESSIONS]
    last = fixed[-1]
    require(observed_pin == seal(pin) and window["schema_version"] == SCHEMA
            and window["evidence_kind"] == protocol["evidence_kind"] and window["protocol_sha256"] == protocol_pin
            and window["execution_sessions"] == fixed and window["slippage_bps_per_side"] == 10
            and window["source_request_sha256"] == joint[last]["settlement_request_sha256"]
            and timestamp(joint[last]["committed_at"]) <= timestamp(window["replayed_at"]) <= moment
            and set(window["roles"]) == {"stress_" + role for role in ROLES},
            "FORWARD_PRESSURE_TAIL_FIXED_WINDOW_REQUIRED")
    calendar = lanes["baseline"]["calendars"][last]
    require(registered.get(tuple(calendar)) == window["calendar_proof_sha256"]
            and all(lane["calendars"][last] == calendar for lane in lanes.values()),
            "FORWARD_PRESSURE_TAIL_FIXED_CALENDAR_REQUIRED")
    documents = {}
    for role, lane in lanes.items():
        pressure_role = "stress_" + role
        line = window["roles"][pressure_role]
        require(line["native_output_relative"] == pressure_role and line["source_role"] == role
                and line["account_id"] == protocol["account_ids"][pressure_role]
                and line["original_intent_ids"] == {
                    intent["execution_session"]: intent["intent_id"] for intent in lane["intents"][:SESSIONS]
                }
                and line["base_settlement_sha256"] == {day: lane["receipts"][day] for day in fixed}
                and line["native_input_ids"] == {day: lane["pins"][day] for day in fixed},
                "FORWARD_PRESSURE_TAIL_FIXED_ORIGIN_CHANGED")
        documents[pressure_role] = _window_native(origin.parent / pressure_role, line["native_file_sha256"])
    return calendar, documents


def _verify_window_native(previous, continuous, calendar, arguments):
    days = arguments["execution_sessions"]
    window = days[:SESSIONS]
    last = window[-1]
    require([row["session"] for row in previous["positions"]] == window
            and calendar == arguments["calendar"][:len(calendar)]
            and previous["summary"]["cash_shares_nav_cost_turnover_reconciled"] is True,
            "FORWARD_PRESSURE_TAIL_WINDOW_POSITION_SCOPE")
    evidence = arguments.get("regulatory_evidence")
    controls = None
    if evidence is not None:
        old = RegulatoryGuard(evidence, calendar, window)
        new = RegulatoryGuard(evidence, arguments["calendar"], days)
        for document, guard in ((previous, old), (continuous, new)):
            summary = document["summary"]
            require(summary["regulatory_guard_id"] == guard.identity
                    and summary["regulatory_evidence_id"] == guard.evidence.identity
                    and summary["regulatory_evidence_sha256"] == guard.evidence.expected_sha256
                    and summary["regulatory_checks_reconciled"] is True,
                    "FORWARD_PRESSURE_TAIL_REGULATORY_PREFIX_CHANGED")
        controls = (dict.fromkeys(window, old.identity), new.identity)
    paper._check_prefix(previous, continuous, last, controls)
    require(previous["fifo"].get("action_credits", []) == [
        row for row in continuous["fifo"].get("action_credits", []) if row["credit_session"] <= last
    ], "FORWARD_PRESSURE_TAIL_CREDIT_PREFIX_CHANGED")


def replay_pressure(root, proof, request, output, *, now=None, window_manifest=None, window_sha256=None):
    """Read each base receipt, then calculate two fresh continuous pressure books."""
    require((window_manifest is None) == (window_sha256 is None), "FORWARD_PRESSURE_TAIL_WINDOW_AND_PIN_REQUIRED")
    target = output.absolute()
    require(target.resolve() == target and not target.exists()
            and not any((parent / "account.sqlite3").is_file() for parent in target.parents),
            "FORWARD_PRESSURE_FRESH_OUTPUT_REQUIRED")
    with _control(root, read_only=True) as (absolute, connection):
        require(not target.is_relative_to(absolute) and not absolute.is_relative_to(target),
                "FORWARD_PRESSURE_OUTPUT_MUST_BE_DISJOINT")
        registration = paper._document(connection, "pair", "registration")
        require(registration is not None, "FORWARD_PRESSURE_REGISTERED_PAIR_REQUIRED")
        protocol = registration["protocol"]
        protocol_pin = registration["protocol_sha256"]
        moment = _clock(protocol, now)
        registered_calendar = _calendar_entry(proof)
        require(registered_calendar == registration["initial_calendar"]
                or registered_calendar == paper._document(connection, "calendar-append", proof.sessions[-1]),
                "FORWARD_PRESSURE_APPROVED_CALENDAR_REQUIRED")
        source = request["native_request"]
        days = source["execution_sessions"]
        anchor = proof.sessions.index(protocol["start_session"])
        correct_length = 1 <= len(days) <= SESSIONS if window_manifest is None else len(days) > SESSIONS
        require(correct_length and days == list(proof.sessions[anchor:anchor + len(days)])
                and proof.evidence_kind == protocol["evidence_kind"]
                and request["schema_version"] == "qtrade.personal-p3-paper-settlement-request.v1"
                and source["kind"] == "DAILY_FORWARD_RAW", "FORWARD_PRESSURE_FROZEN_WINDOW")
        last = days[-1]
        accepted = paper._document(connection, "settlement-request", last)
        latest_pin = digest(request)
        require(accepted is not None and accepted["settlement_request_sha256"] == latest_pin
                and accepted["market_snapshot_sha256"] == source["source_manifest"]["sha256"]
                and timestamp(request["market_observed_at"]) <= moment,
                "FORWARD_PRESSURE_REQUEST_MUST_MATCH_ACCEPTED_CLOSE")
        seals = {day: read_seal(absolute / "seals", day, protocol_pin=protocol_pin) for day in days}
        joint = {}
        for offset, day in enumerate(days, 1):
            close = paper._document(connection, "joint-settlement", day)
            require(close is not None and seals[day] is not None and close["completed_sessions"] == days[:offset]
                    and close["evidence_kind"] == protocol["evidence_kind"]
                    and close["joint_seal_sha256"] == seals[day]["joint_seal_sha256"]
                    and timestamp(close["committed_at"]) <= moment,
                    "FORWARD_PRESSURE_BOTH_BASE_CLOSES_REQUIRED")
            joint[day] = close
        require(joint[last]["settlement_request_sha256"] == latest_pin, "FORWARD_PRESSURE_REQUEST_MISMATCH")
        lanes = {role: _read_lane(absolute, role, registration, days, proof, seals, joint) for role in ROLES}
        window = None
        if window_manifest is not None:
            registered = {tuple(registration["initial_calendar"]["sessions"]):
                          registration["initial_calendar"]["calendar_sha256"]}
            for (key,) in connection.execute("SELECT key FROM documents WHERE kind='calendar-append'"):
                entry = paper._document(connection, "calendar-append", key)
                registered[tuple(entry["sessions"])] = entry["calendar_sha256"]
            window = _window_data(window_manifest, window_sha256, protocol, protocol_pin, days, lanes,
                                  joint, registered, moment, target)
    arguments = paper._forward_native_request(_lane(absolute, "baseline"), source,
                                               request["market_observed_at"], paired_settlement_session=last)
    require(arguments["calendar"] == list(proof.sessions) and arguments["execution_sessions"] == days
            and digest(arguments["contract"].descriptor()) == protocol["matching_terms_sha256"],
            "FORWARD_PRESSURE_NATIVE_TERMS")
    arguments = bind_regulatory_schedule(arguments, seals, protocol["evidence_kind"])
    for lane in lanes.values():
        paired_frozen_inputs(arguments, lane["intents"], calendar_proof=proof, committed_pins=lane["pins"])

    target.mkdir(parents=True, exist_ok=False)
    roles = {}
    for role, lane in lanes.items():
        pressure_role = "stress_" + role
        output_lane = target / pressure_role
        result = run_p3_portfolio(policy=STRESS_POLICY, output=output_lane,
                                  **paper.frozen_native_decisions(arguments, lane["intents"]))
        native = paper._native_documents(output_lane)
        require(result["cash_shares_nav_cost_turnover_reconciled"] is True
                and result["account_or_live_authority"] is False
                and [row["session"] for row in native["positions"]] == days
                and all(float(row["slippage_bps_per_side"]) == 10
                        for row in native["orders"] if row["raw_shares"] > 0),
                "FORWARD_PRESSURE_UNRECONCILED_NATIVE_PATH")
        if window is not None:
            calendar, previous = window
            _verify_window_native(previous[pressure_role], native, calendar, arguments)
        roles[pressure_role] = {
            "source_role": role,
            "account_id": protocol["account_ids"][pressure_role],
            "native_output_relative": pressure_role,
            "native_file_sha256": {name: _file_pin(output_lane / name) for name in paper.NATIVE_FILES},
            "original_intent_ids": {intent["execution_session"]: intent["intent_id"] for intent in lane["intents"]},
            "base_settlement_sha256": lane["receipts"],
            "native_input_ids": lane["pins"],
        }
    manifest = {
        "schema_version": SCHEMA if window is None else TAIL_SCHEMA,
        "evidence_kind": protocol["evidence_kind"],
        "protocol_sha256": protocol_pin,
        "calendar_proof_sha256": proof.proof_sha256,
        "execution_sessions": days,
        "source_request_sha256": latest_pin,
        "replayed_at": _clock(protocol, now).isoformat(),
        "slippage_bps_per_side": 10,
        "roles": roles,
    }
    if window is not None:
        manifest.update(window_pressure_sha256=window_sha256, window_prefix_native_reconciled=True)
    with (target / "pressure-replay.json").open("x", encoding="utf8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "calendar-proof", "request", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--calendar-proof-sha256", required=True)
    parser.add_argument("--window-pressure-manifest", type=Path)
    parser.add_argument("--window-pressure-sha256")
    args = parser.parse_args()
    proof = load_calendar_proof(args.calendar_proof, args.calendar_proof_sha256)
    report = replay_pressure(args.root, proof, read_json(args.request)[0], args.output,
                             window_manifest=args.window_pressure_manifest, window_sha256=args.window_pressure_sha256)
    print(json.dumps({"state": "REPLAYED", "evidence_kind": report["evidence_kind"],
                      "sessions": len(report["execution_sessions"]),
                      "pressure_sha256": _file_pin(args.output / "pressure-replay.json")},
                     ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
