"""Prepare the next sealed paired close from a published shared RAW snapshot."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path

from forward_day_input_pins import load_calendar_proof, paired_frozen_inputs
from forward_pair_seal import read_seal
from forward_regulatory_schedule import bind_regulatory_schedule
from prove_forward_calendar import BASE_FILE
from run_forward_pair import ROLES, _calendar_entry, _clock, _context, _control, _lane, _latest
from validate_forward_pair import read_json, seal

from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import require
from qtrade.research.personal_forward_signals import session_time, timestamp
from qtrade.research.personal_p4_daily import candidate_source, shared_bundle
from qtrade.research.personal_source_observations import publish_once, safe_path


SCHEMA = "qtrade.personal-forward-close-preparation.v1"


def _paired_state(root, proof, now):
    with _control(root, read_only=True) as (absolute, connection):
        registration = paper._document(connection, "pair", "registration")
        require(registration is not None, "PAIRED_CLOSE_REGISTER_FIRST")
        protocol = registration["protocol"]
        active = _latest(connection, "calendar-append") or registration["initial_calendar"]
        require(active == _calendar_entry(proof) and proof.evidence_kind == protocol["evidence_kind"],
                "PAIRED_CLOSE_APPROVED_ACTIVE_CALENDAR")
        latest = _latest(connection, "joint-settlement")
        completed = [] if latest is None else latest["completed_sessions"]
        start = proof.sessions.index(protocol["start_session"])
        next_index = start + len(completed)
        require(completed == list(proof.sessions[start:next_index]), "PAIRED_CLOSE_COMPLETED_AXIS")
        day = proof.sessions[next_index] if next_index < len(proof.sessions) else None
        reserve = paper._document(connection, "settlement-request", day) if day is not None else None
        retained = paper._document(connection, "native-settlement-request", day) if day is not None else None
        previous = paper._document(connection, "native-settlement-request", completed[-1]) if completed else None
    return absolute, registration, _clock(protocol, now), completed, latest, day, reserve, retained, previous


def _request_pin(request, expected):
    require(digest(request) == expected, "PAIRED_CLOSE_RETAINED_REQUEST_CHANGED")
    return request


def _frozen_sources(arguments, root, registration, sealed, completed, day, proof):
    """Recheck candidate RAW marks and the old input identifiers before publishing."""
    source = arguments["source_controls"]
    roles = {}
    days = [*completed, day]
    for role in ROLES:
        with paper._read_transaction(_lane(root, role)) as connection:
            state = paper._state(connection)
            config = paper._configuration(connection, state)
            require(state["operational_block"] is None
                    and state["completed_sessions"] in (completed, days)
                    and config["paired_research"] == _context(registration, role)
                    and config["account_id"] == registration["protocol"]["account_ids"][role]
                    and config["model"] == registration["models"][role]
                    and digest(config["execution_contract"]) == registration["protocol"]["matching_terms_sha256"],
                    "PAIRED_CLOSE_LANE_RECONCILIATION_REQUIRED")
            intents = [paper._intent(connection, value, state) for value in days]
            require(all(intent is not None and intent["joint_seal_sha256"] == sealed[value]["joint_seal_sha256"]
                        for value, intent in zip(days, intents, strict=True)), "PAIRED_CLOSE_NATIVE_INTENT_REQUIRED")
            pins = {value: paper._document(connection, "input", value)["input_id"]
                    for value in state["completed_sessions"]}
        roles[role] = paired_frozen_inputs(arguments, intents, calendar_proof=proof, committed_pins=pins)
    prior = sealed[day]["signal_session"]
    for row in sealed[day]["signals"]["baseline"]["predictions"]:
        close = row["raw_close"]
        if close is None:
            continue
        actual = source.read_symbol(row["instrument"])[source.offsets[prior]]["close"]
        require(actual is not None and Decimal(str(close)) == Decimal(str(actual)),
                "PAIRED_CLOSE_FROZEN_PRIOR_RAW_MARK_CHANGED")
    return roles


def prepare_close(pair_root, proof, observer_calendar, shared_daily, benchmark_result,
                  corporate_actions, output, *, now=None):
    """Write unique source artifacts and a reusable close request, leaving ledgers read-only."""
    root, registration, moment, completed, latest, day, reserve, retained, previous = _paired_state(
        pair_root, proof, now)
    protocol = registration["protocol"]
    protocol_pin = registration["protocol_sha256"]
    kind = protocol["evidence_kind"]
    base = {"schema_version": SCHEMA, "evidence_kind": kind, "protocol_sha256": protocol_pin,
            "execution_session": day}
    if day is None or proof.sessions.index(day) == len(proof.sessions) - 1:
        return {**base, "state": "WAITING_NEXT_APPROVED_SESSION"}
    if moment < session_time(day, 15):
        return {**base, "state": "WAITING_SESSION_CLOSE"}
    sealed = {value: read_seal(root / "seals", value, protocol_pin=protocol_pin)
              for value in [*completed, day]}
    if sealed[day] is None:
        return {**base, "state": "WAITING_PROSPECTIVE_SEAL"}
    require(all(sealed.values()), "PAIRED_CLOSE_PAST_SEAL_MISSING")

    origin = safe_path(shared_daily)
    target = Path(output).absolute()
    protected = (root, origin, safe_path(Path(benchmark_result["path"])).parent,
                 safe_path(Path(corporate_actions["root"])))
    require(target.resolve() == target
            and not any((parent / "account.sqlite3").is_file() for parent in (target, *target.parents))
            and all(not target.is_relative_to(path) and not path.is_relative_to(target) for path in protected),
            "PAIRED_CLOSE_ISOLATED_OUTPUT")
    identity = {"schema_version": SCHEMA, "pair_root": str(root), "protocol_sha256": protocol_pin,
                "source_daily_root": str(origin), "live_trading_enabled": False}
    profile, path = target / "profile.json", target / "requests" / (day + ".json")
    require(profile.exists() or not target.exists() or not any(target.iterdir()), "PAIRED_CLOSE_FRESH_ROOT_REQUIRED")
    if profile.exists():
        require(read_json(profile)[0] == identity, "PAIRED_CLOSE_OUTPUT_IDENTITY")
    prepared = read_json(path)[0] if path.exists() else None
    if reserve is not None:
        if retained is None and prepared is None:
            return {**base, "state": "WAITING_ORIGINAL_RESERVED_REQUEST"}
        prepared = _request_pin(retained if retained is not None else prepared, reserve["settlement_request_sha256"])
    if prepared is None:
        state_path = origin / "state.json"
        available_day = read_json(state_path)[0].get("last_session") if state_path.is_file() else None
        if available_day is None or available_day < day:
            return {**base, "state": "WAITING_SHARED_CLOSE"}
        if available_day > day and not any((origin / "snapshots" / day).glob("*/bundle.json")):
            return {**base, "state": "WAITING_SHARED_CLOSE"}
        bundle = shared_bundle(origin, day)
        require(timestamp(bundle["observed_at"]) <= moment, "PAIRED_CLOSE_SHARED_SOURCE_CLOCK")
        bundle_manifest, bundle_pin = read_json(Path(bundle["root"]) / "manifest.json")
        require(bundle_pin == bundle["manifest_pin"] and bundle_manifest["sessions"][-1] == day
                and bundle_manifest["live_trading_enabled"] is False, "PAIRED_CLOSE_SHARED_RAW_SNAPSHOT")
        calendar_path = safe_path(observer_calendar)
        require(read_json(calendar_path)[1] == proof.observer_calendar_sha256,
                "PAIRED_CLOSE_OBSERVER_CALENDAR_PIN")
        source_state = {}
        if completed:
            if previous is None:
                legacy = target / "requests" / (completed[-1] + ".json")
                if not legacy.exists():
                    return {**base, "state": "WAITING_ORIGINAL_COMMITTED_REQUEST"}
                previous = read_json(legacy)[0]
            _request_pin(previous, latest["settlement_request_sha256"])
            previous_ref = previous["native_request"]
            previous_root = safe_path(Path(previous_ref["source_root"]))
            previous_pin = previous_ref["source_manifest"]
            require(previous_pin["path"] == "manifest.json"
                    and read_json(previous_root / "manifest.json")[1] == seal(previous_pin["sha256"]),
                    "PAIRED_CLOSE_PREVIOUS_RAW_PREFIX_CHANGED")
            source_state["native_source_root"] = str(previous_root)
        config = {"source_daily_root": str(origin), "runtime_root": str(target), "sessions": list(proof.sessions),
                  "calendar": {"path": str(calendar_path), "sha256": proof.observer_calendar_sha256},
                  "benchmark_result": benchmark_result, "corporate_actions": corporate_actions}
        risk = sealed[day]["signals"]["baseline"]["risk_observation"]
        if "source_path" in risk:
            config["regulatory_risk"] = {"root": str(Path(risk["source_path"]).parent), "sha256": risk["sha256"]}
        require(publish_once(profile, identity) == identity, "PAIRED_CLOSE_OUTPUT_IDENTITY")
        prepared = candidate_source(config, bundle, day, source_state, {"state": {
            "start_session": protocol["start_session"],
        }})
    native = prepared["native_request"]
    require(native["execution_sessions"] == [*completed, day] and native["corporate_actions"] == corporate_actions,
            "PAIRED_CLOSE_PREPARED_REQUEST_SCOPE")
    arguments = paper._forward_native_request(_lane(root, "baseline"), native, prepared["market_observed_at"],
                                               read_only=True)
    arguments = bind_regulatory_schedule(arguments, sealed, kind)
    pins = _frozen_sources(arguments, root, registration, sealed, completed, day, proof)
    require(publish_once(profile, identity) == identity, "PAIRED_CLOSE_OUTPUT_IDENTITY")
    saved = publish_once(path, prepared)
    require(saved == prepared, "PAIRED_CLOSE_CONCURRENT_REQUEST_CONFLICT")
    return {**base, "state": "READY", "request_path": str(path), "request_sha256": read_json(path)[1],
            "request_content_sha256": digest(saved), "market_observed_at": saved["market_observed_at"],
            "frozen_input_ids": {role: pins[role][day] for role in ROLES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "calendar-proof", "shared-daily", "benchmark-result", "actions-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("calendar-proof", "benchmark-result", "actions"):
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    proof_path = args.calendar_proof
    proof = load_calendar_proof(proof_path, args.calendar_proof_sha256)
    report = prepare_close(args.root, proof, proof_path.parent / BASE_FILE, args.shared_daily,
                           {"path": str(args.benchmark_result), "sha256": args.benchmark_result_sha256},
                           {"root": str(args.actions_root), "sha256": args.actions_sha256}, args.output)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
