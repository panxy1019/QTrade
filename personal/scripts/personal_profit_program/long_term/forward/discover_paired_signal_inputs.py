"""Find the actual shared close and originally published M4 decision for one open."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forward_day_input_pins import load_calendar_proof
from forward_pair_seal import read_seal, require_research
from prepare_pair import next_window
from run_forward_pair import _calendar_entry, _clock, _control, _latest
from validate_forward_pair import seal

from qtrade.research import personal_p3_paper as paper
from qtrade.research import personal_p4_daily as p4_daily
from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import require
from qtrade.research.personal_forward_signals import SCHEMA, calendar_sessions, session_time, timestamp
from qtrade.research.personal_p4_forward import POLICY_ID, TRAINING_ID
from qtrade.research.personal_source_observations import read_pinned, safe_path


RESULT_SCHEMA = "qtrade.personal-forward-signal-intake.v1"


def running_window(pair_root, proof, moment):
    """Use the start and actually joined prefix for an already registered pair."""
    with _control(pair_root, read_only=True) as (root, connection):
        registration = paper._document(connection, "pair", "registration")
        require(registration is not None
                and registration["protocol"]["evidence_kind"] == proof.evidence_kind,
                "SIGNAL_INTAKE_REGISTERED_PAIR_REQUIRED")
        active = _latest(connection, "calendar-append") or registration["initial_calendar"]
        proposed = _calendar_entry(proof)
        old = active["sessions"]
        require(active == proposed or (proof.parent_proof_sha256 == active["calendar_sha256"]
                    and proposed["sessions"][:len(old)] == old and len(proposed["sessions"]) > len(old)),
                "SIGNAL_INTAKE_APPROVED_CALENDAR_PREFIX")
        index = proof.sessions.index(registration["protocol"]["start_session"])
        prior = _latest(connection, "joint-settlement")
        completed = [] if prior is None else prior["completed_sessions"]
        offset = index + len(completed)
        require(list(proof.sessions[index:offset]) == completed, "SIGNAL_INTAKE_COMMITTED_AXIS")
        if offset >= len(proof.sessions) - 1:
            return {"state": "WAITING_NEXT_APPROVED_SESSION"}
        day, signal = proof.sessions[offset], proof.sessions[offset - 1]
        frozen = read_seal(root / "seals", day, protocol_pin=registration["protocol_sha256"])
        details = {"execution_session": day, "signal_session": signal,
                   "seal_deadline_at": session_time(day, 9, 15).isoformat()}
        if frozen is not None:
            return {**details, "state": "EXISTING_JOINT_SEAL", "joint_seal_sha256": frozen["joint_seal_sha256"]}
        if moment >= session_time(day, 9, 15):
            return {**details, "state": "MISSED_JOINT_CUTOFF"}
        if moment < session_time(signal, 15):
            return {**details, "state": "WAITING_PREVIOUS_CLOSE"}
        return {**details, "state": "WINDOW_OPEN"}


def _published_candidate(document, signal, execution):
    if document.get("schema_version") != SCHEMA or document.get("state") != "READY":
        return False
    if document.get("effective_session") != execution or document.get("key", {}).get("policy_id") != POLICY_ID:
        return False
    if document.get("model", {}).get("training_id") != TRAINING_ID:
        return False
    return document["source"]["last_expected_close"] == signal


def _shared_close(data, snapshots, signal, moment):
    file = data / "bundle.json"
    require(data.parent == snapshots, "SIGNAL_INTAKE_SHARED_ARCHIVE_SCOPE")
    bundle, bundle_pin = read_pinned(file)
    source_pin = seal(bundle["manifest_pin"])
    market, _ = read_pinned(data / "manifest.json", source_pin)
    require(safe_path(Path(bundle["root"])) == data
            and market["schema_version"] == "qtrade.personal-p3-forward-raw-inputs.v1"
            and market["sessions"][-1] == signal and market["live_trading_enabled"] is False
            and market["observed_at"] == bundle["observed_at"]
            and session_time(signal, 15) <= timestamp(bundle["observed_at"]) <= moment,
            "SIGNAL_INTAKE_SHARED_PRIOR_BINDING")
    return {"shared_close_bundle": {"path": str(file), "sha256": bundle_pin},
            "source_manifest_sha256": source_pin, "market_observed_at": bundle["observed_at"]}


def _verify_publication(document, close, signal, moment):
    source = document["source"]
    require(source["state"] == "READY/FRESH" and source["data_pin"] == close["source_manifest_sha256"],
            "SIGNAL_INTAKE_M4_SOURCE_BINDING")
    require(all(document.get(key) is None for key in ("evidence_kind", "risk_observation", "paired_baseline_source"))
            and document["market_filter_observation"]["signal_session"] == signal
            and all(document[key] is False for key in ("live_trading_enabled", "rolling_enabled", "paper_admission",
                                                        "execution_admitted", "pickle_loaded")),
            "SIGNAL_INTAKE_ORIGINAL_M4_DECISION_REQUIRED")
    require(document["model_fit_count"] == document["processor_fit_count"] == 0
            and timestamp(close["market_observed_at"]) <= timestamp(source["ready_at"])
            <= timestamp(document["generated_at"]) <= timestamp(document["decision_available_at"]) <= moment,
            "SIGNAL_INTAKE_M4_CLOCKS")
    require(document["content_hash"] == digest({key: item for key, item in document.items() if key != "content_hash"}),
            "SIGNAL_INTAKE_M4_CONTENT_DIGEST")


def _p4_intent_content_hash(account_path, execution, signal):
    if account_path is None or not (account_path / "account.sqlite3").is_file():
        return None
    database = safe_path(account_path / "account.sqlite3")
    require(database.stat().st_nlink == 1, "SIGNAL_INTAKE_P4_LEDGER_PATH")
    with paper._read_transaction(database.parent) as connection:
        state = paper._state(connection)
        require(paper._configuration(connection, state)["account_id"] == paper.CANDIDATE_ACCOUNT_ID,
                "SIGNAL_INTAKE_ORIGINAL_P4_ACCOUNT_REQUIRED")
        intent = paper._intent(connection, execution, state)
        if intent is not None:
            require(intent["signal_session"] == signal, "SIGNAL_INTAKE_P4_INTENT_SESSION")
            return seal(intent["signal_content_hash"])
    return None


def discover(proof, shared_daily, p4_daily_root, *, pair_root=None, p4_account=None, now=None):
    require_research()
    moment = _clock({"evidence_kind": proof.evidence_kind}, now)
    pair_root = safe_path(pair_root) if pair_root is not None else None
    if pair_root is not None and (pair_root / "control" / "account.sqlite3").is_file():
        window = running_window(pair_root, proof, moment)
    else:
        require(pair_root is None or not pair_root.exists() or not any(pair_root.iterdir()),
                "SIGNAL_INTAKE_UNRECOGNIZED_PAIR_ROOT")
        window = next_window(proof.sessions, moment)
    result = {"schema_version": RESULT_SCHEMA, "evidence_kind": proof.evidence_kind,
              "calendar_proof_sha256": proof.proof_sha256, **window}
    if window["state"] != "WINDOW_OPEN":
        return result
    signal, execution = window["signal_session"], window["execution_session"]
    shared = safe_path(shared_daily)
    p4_root = safe_path(p4_daily_root)
    state_path = shared / "state.json"
    available = read_pinned(state_path)[0].get("last_session") if state_path.is_file() else None
    if available is None or available < signal:
        return {**result, "state": "WAITING_SHARED_PRIOR_CLOSE"}
    snapshots = shared / "snapshots" / signal
    if not any(snapshots.glob("*/bundle.json")):
        return {**result, "state": "WAITING_SHARED_PRIOR_CLOSE"}
    bundle = p4_daily.shared_bundle(shared, signal)
    current = safe_path(Path(bundle["root"]))
    close = _shared_close(current, snapshots, signal, moment)
    require(bundle["manifest_pin"] == close["source_manifest_sha256"], "SIGNAL_INTAKE_CURRENT_RELEASE_CHANGED")
    source_cache = {current: close}
    published = p4_root / "signal-requests" / signal
    matches = {}
    for path in sorted(published.glob("*-decision.json")):
        decision, pin = read_pinned(path)
        if not _published_candidate(decision, signal, execution):
            continue
        data = safe_path(Path(decision["source"]["data_root"]))
        if data.parent != snapshots or not (data / "bundle.json").is_file():
            continue
        if data not in source_cache:
            source_cache[data] = _shared_close(data, snapshots, signal, moment)
        accepted = source_cache[data]
        _verify_publication(decision, accepted, signal, moment)
        calendar = decision["calendar_input"]
        actual_calendar = calendar_sessions(read_pinned(Path(calendar["path"]), calendar["sha256"])[0])
        require(actual_calendar == list(proof.sessions[:len(actual_calendar)]) and execution in actual_calendar,
                "SIGNAL_INTAKE_M4_CALENDAR_PREFIX")
        checksum = seal(decision["content_hash"])
        require(path.name == checksum + "-decision.json", "SIGNAL_INTAKE_PUBLISHED_M4_FILE_ID")
        matches[checksum] = {**accepted, "p4_decision": {"path": str(path), "sha256": pin},
                             "p4_decision_content_sha256": checksum, "decision_available_at": decision["decision_available_at"]}
    if not matches:
        return {**result, **close, "state": "WAITING_P4_DECISION"}
    anchored = _p4_intent_content_hash(p4_account, execution, signal)
    if anchored is not None:
        if anchored not in matches:
            return {**result, **close, "state": "WAITING_ORIGINAL_P4_INTENT_DECISION",
                    "original_p4_intent_content_sha256": anchored}
        match = matches[anchored]
    elif len(matches) == 1:
        match, = matches.values()
    else:
        return {**result, **close, "state": "WAITING_UNIQUE_P4_DECISION", "matching_content_sha256": sorted(matches)}
    return {**result, **match, "state": "ORIGINAL_INPUTS_LOCATED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calendar-proof", "shared-daily", "p4-daily-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("pair-root", "p4-account"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--calendar-proof-sha256", required=True)
    args = parser.parse_args()
    proof = load_calendar_proof(args.calendar_proof, args.calendar_proof_sha256)
    report = discover(proof, args.shared_daily, args.p4_daily_root, pair_root=args.pair_root, p4_account=args.p4_account)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
