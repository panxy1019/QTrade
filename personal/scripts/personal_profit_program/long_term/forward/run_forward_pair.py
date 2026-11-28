"""Run an isolated S1/MA60 comparison with an immutable joint decision journal."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from decimal import Decimal
from functools import partial
from hashlib import file_digest
from pathlib import Path

import prepare_pair as preflight
from forward_day_input_pins import load_calendar_proof, paired_frozen_inputs
from forward_pair_seal import read_seal, seal_decision
from forward_regulatory_schedule import bind_regulatory_schedule, regulatory_schedule
from validate_forward_pair import FORMAL_LABEL_SCOPE_SHA256, HALT, PROTOCOL_SCHEMA, STOP_NEW, read_json, seal

from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import require
from qtrade.research.personal_forward_signals import session_time, timestamp
from qtrade.research.personal_p3_strategy import P3Policy


ROLES = ("baseline", "candidate")
POLICY = P3Policy("S1", market_filter=True)


def _clock(protocol, now):
    if now is not None:
        require(protocol["evidence_kind"] == "SYNTHETIC", "FORWARD_PAIR_INJECTED_TEST_CLOCK_ONLY")
    return now or paper.clock_now()


def _lane(root, role):
    path = root / role
    database = path / "account.sqlite3"
    require(path.resolve() == path and not database.is_symlink()
            and (not database.exists() or database.stat().st_nlink == 1)
            and not (path / "status.json").is_symlink(), "FORWARD_PAIR_LANE_MUST_BE_INDEPENDENT")
    return path


def _empty_registration_root(root):
    if not root.is_dir():
        return False
    entries = set(root.iterdir())
    control = root / "control"
    return not entries or (entries == {control} and control.is_dir() and control.resolve() == control
                           and not any(control.iterdir()))


@contextmanager
def _control(location, *, create=False, read_only=False):
    root = location.absolute()
    require(root.resolve() == root and not any((parent / "account.sqlite3").is_file()
                                               for parent in (root, *root.parents)),
            "FORWARD_PAIR_CANNOT_REUSE_ACCOUNT_ROOT")
    control = root / "control"
    database = control / "account.sqlite3"
    require(control.resolve() == control and not database.is_symlink()
            and (not database.exists() or database.stat().st_nlink == 1)
            and (root / "seals").resolve() == root / "seals", "FORWARD_PAIR_CONTROL_PATH")
    if not (control / "account.sqlite3").is_file():
        require(create and (not root.exists() or _empty_registration_root(root)),
                "FORWARD_PAIR_FRESH_ROOT_REQUIRED")
    transaction = paper._read_transaction if read_only else paper._transaction
    with transaction(control) as connection:
        yield root, connection


def _retain(connection, kind, key, value):
    paper._put_document(connection, kind, key, value)
    connection.commit()
    connection.execute("BEGIN IMMEDIATE")


def _latest(connection, kind):
    row = connection.execute("SELECT key FROM documents WHERE kind=? ORDER BY key DESC LIMIT 1", (kind,)).fetchone()
    return None if row is None else paper._document(connection, kind, row[0])


def _context(registration, role):
    protocol = registration["protocol"]
    return {"protocol_sha256": registration["protocol_sha256"], "role": role,
            "start_session": protocol["start_session"], "evidence_kind": protocol["evidence_kind"]}


def _snapshot(root, registration, role, day=None):
    status = paper.paired_account_snapshot(_lane(root, role), day)
    require(status["registration"] == _context(registration, role)
            and status["account_id"] == registration["protocol"]["account_ids"][role]
            and status["model"] == registration["models"][role]
            and digest(status["execution_contract"]) == registration["protocol"]["matching_terms_sha256"],
            "FORWARD_PAIR_ACCOUNT_BINDING")
    return status


def _calendar_entry(proof):
    return {"calendar_sha256": proof.proof_sha256, "sessions": list(proof.sessions)}


def _require_admission(protocol, models, admission, admission_pin):
    if protocol["evidence_kind"] == "SYNTHETIC":
        return
    training_id = models["candidate"].get("training_id")
    require(admission is not None and admission_pin == protocol.get("historical_economics_sha256")
            and admission.get("schema_version") == "qtrade.personal-h10-historical-economics.v1"
            and admission.get("state") == "HISTORICAL_PASS_PRESSURE_MEASURED_PENDING_FORWARD"
            and admission.get("sessions") == 440 and admission.get("reasons") == []
            and admission.get("pressure", {}).get("slippage_bps_per_side") == 10
            and protocol.get("candidate_label_horizon_sessions") == 10
            and training_id is not None and admission.get("candidate_training_id") == seal(training_id),
            "FORWARD_PAIR_REQUIRES_MATCHING_HISTORICAL_ADMISSION")


def require_frozen_real_drawdown(risk):
    """Keep real account triggers aligned with the frozen run and verifier."""
    thresholds = {"warning_drawdown": Decimal("0.05"), "stop_new_drawdown": STOP_NEW, "halt_drawdown": HALT}
    require(all(risk[name] is not None and Decimal(risk[name]) == threshold for name, threshold in thresholds.items()),
            "FORWARD_PAIR_FROZEN_REAL_RISK_TRIGGERS")


def initialize_pair(root, protocol, protocol_pin, proof, signals, execution_contract, *,
                    admission=None, admission_pin=None, now=None):
    """Register an isolated software test pair."""
    require(protocol["evidence_kind"] == proof.evidence_kind == "SYNTHETIC",
            "FORWARD_PAIR_REAL_PREFLIGHT_REQUIRED")
    return _initialize_pair(root, protocol, protocol_pin, proof, signals, execution_contract,
                            admission=admission, admission_pin=admission_pin, now=now)


def _existing_registration(root):
    database = root / "control/account.sqlite3"
    if not database.is_file():
        return None, root if _empty_registration_root(root) else None
    with _control(root, read_only=True) as (_, connection):
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        old = paper._document(connection, "pair", "registration") if "documents" in tables else None
        if old is not None:
            return old, None
        require(tables <= {"documents", "state"}
                and all(connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is None
                        for table in ("documents", "state") if table in tables)
                and set(root.iterdir()) == {database.parent} and set(database.parent.iterdir()) == {database},
                "FORWARD_PAIR_FRESH_ROOT_REQUIRED")
        # A crash can leave only the empty control schema before registration commits.
        return None, root


def initialize_real_pair(root, proof, request_path, request_pin):
    """Register only the fully verified REAL request, or recover its durable registration."""
    preflight.activate_repo(Path(__file__).resolve().parents[4])
    root = preflight.path_of(root)
    request = preflight.read_ref({"path": str(request_path), "sha256": request_pin})
    require(request.get("schema_version") == preflight.SCHEMA
            and preflight.path_of(request["pair_root"]) == root
            and proof.evidence_kind == "REAL" and request["calendar_proof"]["sha256"] == proof.proof_sha256,
            "FORWARD_PAIR_PREFLIGHT_ROOT_OR_CALENDAR")
    old, reserved_root = _existing_registration(root)
    if old is None:
        report, checked = preflight.inspect_request(request, request_pin, reserved_root=reserved_root)
        require(checked is not None and report["state"] == "PREFLIGHT_PASS",
                f"FORWARD_PAIR_PREFLIGHT_NOT_READY:{report['state']}")
        require(checked["proof"] == proof, "FORWARD_PAIR_PREFLIGHT_ROOT_OR_CALENDAR")
    else:
        require(old.get("verified_startup", {}).get("request_sha256") == request_pin
                and old["initial_calendar"] == _calendar_entry(proof), "FORWARD_PAIR_PREFLIGHT_REQUEST_CONFLICT")
        # The request byte pin protects these references across retries.
        checked = {
            "protocol": preflight.read_ref(request["protocol"]),
            "parent": preflight.read_ref(request["parent_contract"]),
            "admission": preflight.read_ref(request["historical_economics"]),
            "signals": {role: preflight.read_ref(request[f"{role}_signal"]) for role in ROLES},
        }
    signals = checked["signals"]
    startup = {
        "pair_root": str(root), "request_sha256": request_pin,
        "verified_at": report["verified_at"] if old is None else old["verified_startup"]["verified_at"],
        "first_signal_files": {role: request[f"{role}_signal"] for role in ROLES},
        "first_signal_sha256": {role: digest(signals[role]) for role in ROLES},
    }
    return _initialize_pair(
        root, checked["protocol"], request["protocol"]["sha256"], proof, signals,
        paper.make_execution_contract(checked["parent"], policy=POLICY), admission=checked["admission"],
        admission_pin=request["historical_economics"]["sha256"], startup=startup,
    )


def _initialize_pair(root, protocol, protocol_pin, proof, signals, execution_contract, *,
                     admission=None, admission_pin=None, startup=None, now=None):
    real = protocol["evidence_kind"] == "REAL"
    require(real == (startup is not None), "FORWARD_PAIR_REAL_PREFLIGHT_REQUIRED")
    context = {"protocol": protocol, "protocol_sha256": protocol_pin,
               "initial_calendar": _calendar_entry(proof)}
    models = {role: paper._public_model(signals[role]) for role in ROLES}
    terms = execution_contract.descriptor()
    require(protocol["schema_version"] == PROTOCOL_SCHEMA and proof.evidence_kind == protocol["evidence_kind"]
            and protocol["start_session"] in proof.sessions[1:]
            and set(protocol["account_ids"]) == {*ROLES, "stress_baseline", "stress_candidate"}
            and len(set(protocol["account_ids"].values())) == 4
            and protocol["max_positions"] == POLICY.slots
            and protocol["matching_terms_sha256"] == digest(terms)
            and terms["risk"]["drawdown_budget"] == "0.10",
            "FORWARD_PAIR_FROZEN_REGISTRATION")
    if real:
        require_frozen_real_drawdown(terms["risk"])
    for role, model in models.items():
        require(protocol[f"{role}_strategy_sha256"] == digest({"model": model, "policy": POLICY.descriptor()}),
                "FORWARD_PAIR_STRATEGY_IDENTITY")
    require(models["baseline"] != models["candidate"], "FORWARD_PAIR_MODELS_MUST_DIFFER")
    _require_admission(protocol, models, admission, admission_pin)
    require(protocol["evidence_kind"] == "SYNTHETIC" or protocol.get("label_scope_sha256") == FORMAL_LABEL_SCOPE_SHA256,
            "FORWARD_PAIR_FROZEN_LABEL_SCOPE_REQUIRED")
    context.update(models=models, historical_economics_sha256=admission_pin)
    deadline = session_time(protocol["start_session"], 9, 15)
    earliest = timestamp(protocol["frozen_at"])
    if real:
        context["verified_startup"] = startup
        earliest = max(earliest, timestamp(startup["verified_at"]))
        if not (root / "control/account.sqlite3").is_file():
            require(earliest <= _clock(protocol, now) < deadline, "FORWARD_PAIR_REGISTER_BEFORE_OPEN")
    with _control(root, create=True) as (absolute, connection):
        moment = _clock(protocol, now)
        old = paper._document(connection, "pair", "registration")
        if old is None:
            require(earliest <= moment < deadline, "FORWARD_PAIR_REGISTER_BEFORE_OPEN")
            registration = {**context, "registered_at": moment.isoformat()}
            _retain(connection, "pair", "registration", registration)
        else:
            if real and "verified_startup" in old:
                # Concurrent successful preflights share an identity and keep the first commit's clock.
                context["verified_startup"] = {**startup, "verified_at": old["verified_startup"]["verified_at"]}
            require({k: v for k, v in old.items() if k != "registered_at"} == context,
                    "FORWARD_PAIR_REGISTRATION_CONFLICT")
            registration = old
        for role in ROLES:
            lane = _lane(absolute, role)
            if (lane / "account.sqlite3").is_file():
                try:
                    _snapshot(absolute, registration, role)
                except ValueError as error:
                    if str(error) != "PERSONAL_P3_PAPER_INITIALIZE_FIRST":
                        raise
                else:
                    continue
            created = _clock(protocol, now) if real else timestamp(registration["registered_at"])
            require(created < deadline, "FORWARD_PAIR_REGISTER_BEFORE_OPEN")
            paper.initialize(lane, calendar=list(proof.sessions), signal=signals[role],
                             execution_contract=execution_contract, now=created,
                             account_id=protocol["account_ids"][role], policy=POLICY,
                             paired_research=_context(registration, role))
        return {"state": "REGISTERED", "evidence_kind": protocol["evidence_kind"],
                "account_ids": {role: protocol["account_ids"][role] for role in ROLES},
                "protocol_sha256": protocol_pin}


def _authorized(root, connection, proof):
    registration = paper._document(connection, "pair", "registration")
    require(registration is not None and proof.evidence_kind == registration["protocol"]["evidence_kind"],
            "FORWARD_PAIR_REGISTER_FIRST")
    if proof.evidence_kind == "REAL":
        require(registration.get("verified_startup", {}).get("pair_root") == str(root),
                "FORWARD_PAIR_REAL_PREFLIGHT_REQUIRED")
    active = _latest(connection, "calendar-append") or registration["initial_calendar"]
    proposed = _calendar_entry(proof)
    if proposed != active:
        old = active["sessions"]
        require(proof.parent_proof_sha256 == active["calendar_sha256"]
                and proposed["sessions"][:len(old)] == old and len(proposed["sessions"]) > len(old),
                "FORWARD_PAIR_CALENDAR_MUST_APPEND_PINNED_PARENT")
        _retain(connection, "calendar-append", proposed["sessions"][-1], proposed)
    for role in ROLES:
        lane = _snapshot(root, registration, role)
        if lane["calendar"] != proposed["sessions"]:
            paper.extend_paired_calendar(_lane(root, role), proposed["sessions"], proof.proof_sha256)
        else:
            pin = lane["calendar_proof_sha256"] or registration["initial_calendar"]["calendar_sha256"]
            require(pin == proof.proof_sha256, "FORWARD_PAIR_ACTIVE_CALENDAR_PROOF_CHANGED")
    return registration


def require_first_signals(registration, day, signals):
    protocol = registration["protocol"]
    if protocol["evidence_kind"] == "REAL" and day == protocol["start_session"]:
        expected = registration.get("verified_startup", {}).get("first_signal_sha256")
        require(expected == {role: digest(signals[role]) for role in ROLES},
                "FORWARD_PAIR_FIRST_SIGNALS_DO_NOT_MATCH_PREFLIGHT")


def freeze_pair(root, proof, signals=None, *, resume_session=None, now=None):
    """Seal both decisions or finish the intents from an existing joint seal."""
    require((signals is None) != (resume_session is None), "FORWARD_PAIR_FREEZE_SIGNALS_OR_RESUME")
    with _control(root) as (absolute, connection):
        registration = _authorized(absolute, connection, proof)
        protocol = registration["protocol"]
        moment = _clock(protocol, now)
        day = resume_session if signals is None else signals["baseline"]["effective_session"]
        existing = read_seal(absolute / "seals", day, protocol_pin=registration["protocol_sha256"])
        if signals is None:
            require(existing is not None, "FORWARD_PAIR_MISSING_PROSPECTIVE_SEAL")
            signals = existing["signals"]
        require_first_signals(registration, day, signals)
        require(all(paper._public_model(signals[role]) == registration["models"][role] for role in ROLES),
                "FORWARD_PAIR_MODEL_CHANGED")
        if existing is None:
            regulatory_schedule({day: signals["baseline"]["risk_observation"]}, protocol["evidence_kind"])
            positions = {role: _snapshot(absolute, registration, role) for role in ROLES}
            latest = _latest(connection, "joint-settlement")
            settled = [] if latest is None else latest["completed_sessions"]
            start = proof.sessions.index(protocol["start_session"])
            require(proof.sessions[start + len(settled):start + len(settled) + 1] == (day,)
                    and all(lane["completed_sessions"] == settled and lane["operational_block"] is None
                            for lane in positions.values()),
                    "FORWARD_PAIR_PREVIOUS_CLOSE_MUST_RECONCILE")
            frozen = seal_decision(
                absolute / "seals", protocol, registration["protocol_sha256"], list(proof.sessions),
                signals["baseline"], signals["candidate"],
                {role: lane["checkpoint_id"] for role, lane in positions.items()},
                now=moment if protocol["evidence_kind"] == "SYNTHETIC" else None,
            )
        else:
            require(existing["signals"] == signals, "FORWARD_PAIR_EXISTING_SIGNAL_CHANGED")
            frozen = existing
        intents = {role: paper.freeze_intent(_lane(absolute, role), frozen["signals"][role],
                                             now=timestamp(frozen["cohort_sealed_at"]), paired_seal=frozen)
                   for role in ROLES}
        return {"state": "SEALED", "evidence_kind": protocol["evidence_kind"], "execution_session": day,
                "joint_seal_sha256": frozen["joint_seal_sha256"],
                "intent_ids": {role: value["intent_id"] for role, value in intents.items()}}


def _settlement_pin(root, status):
    receipt = status["settlement"]
    require(receipt is not None, "FORWARD_PAIR_NATIVE_RECEIPT_MISSING")
    path = (root / receipt["native_output_relative"]).resolve()
    require(path.is_relative_to(root / "native") and set(receipt["native_file_pins"]) == set(paper.NATIVE_FILES),
            "FORWARD_PAIR_NATIVE_ARTIFACT_PATH")
    for name, expected in receipt["native_file_pins"].items():
        artifact = path / name
        require(artifact.resolve() == artifact and artifact.stat().st_nlink == 1,
                "FORWARD_PAIR_NATIVE_ARTIFACT_PATH")
        with artifact.open("rb") as file:
            require(file_digest(file, "sha256").hexdigest() == expected, "FORWARD_PAIR_NATIVE_ARTIFACT_CHANGED")
    return digest(receipt)


def settle_pair(root, proof, request, *, now=None, synthetic_arguments=None, synthetic_runner=None):
    """Settle one new matched close and resume partial native commits by identity."""
    with _control(root) as (absolute, connection):
        registration = _authorized(absolute, connection, proof)
        protocol = registration["protocol"]
        moment = _clock(protocol, now)
        require((synthetic_arguments is None and synthetic_runner is None)
                or protocol["evidence_kind"] == "SYNTHETIC", "FORWARD_PAIR_SYNTHETIC_INPUT_ONLY")
        side_request = request["native_request"]
        require(request["schema_version"] == "qtrade.personal-p3-paper-settlement-request.v1"
                and side_request["kind"] == "DAILY_FORWARD_RAW", "FORWARD_PAIR_REQUIRES_NATIVE_RAW_SOURCE")
        days = side_request["execution_sessions"]
        start = proof.sessions.index(protocol["start_session"])
        require(bool(days) and list(proof.sessions[start:start + len(days)]) == days,
                "FORWARD_PAIR_EXECUTION_MUST_BE_CONTIGUOUS")
        day = days[-1]
        observed = request["market_observed_at"]
        require(session_time(day, 15) <= timestamp(observed) <= moment, "FORWARD_PAIR_MARKET_CLOSE_CLOCK")
        if start + len(days) >= len(proof.sessions):
            return {"state": "WAITING_NEXT_APPROVED_SESSION", "execution_session": day,
                    "evidence_kind": protocol["evidence_kind"]}
        require(protocol["evidence_kind"] == "SYNTHETIC" or side_request.get("regulatory_risk") is not None,
                "FORWARD_PAIR_REQUIRES_REGULATORY_EVIDENCE")
        seals = {date: read_seal(absolute / "seals", date, protocol_pin=registration["protocol_sha256"])
                 for date in days}
        require(all(seals.values()), "FORWARD_PAIR_MISSING_PROSPECTIVE_SEAL")
        require_first_signals(registration, days[0], seals[days[0]]["signals"])
        seal_ids = {date: value["joint_seal_sha256"] for date, value in seals.items()}
        reservation = {"execution_sessions": days, "joint_seal_ids": seal_ids,
                       "settlement_request_sha256": digest(request),
                       "market_snapshot_sha256": seal(side_request["source_manifest"]["sha256"]),
                       "market_observed_at": observed}
        prior = paper._document(connection, "settlement-request", day)
        require(prior is None or prior == reservation, "FORWARD_PAIR_CANNOT_CHANGE_SETTLEMENT_REQUEST")
        retained_request = paper._document(connection, "native-settlement-request", day)
        require(retained_request is None or retained_request == request, "FORWARD_PAIR_RETAINED_REQUEST_CHANGED")
        statuses = {role: _snapshot(absolute, registration, role, day) for role in ROLES}
        finished = paper._document(connection, "joint-settlement", day)
        if finished is not None:
            require(finished["native_settlement_sha256"] == {
                role: _settlement_pin(_lane(absolute, role), lane) for role, lane in statuses.items()
            }, "FORWARD_PAIR_COMMITTED_SETTLEMENT_CHANGED")
            return finished
        latest = _latest(connection, "joint-settlement")
        require(days[:-1] == ([] if latest is None else latest["completed_sessions"]),
                "FORWARD_PAIR_SETTLE_ONE_CLOSE_AT_A_TIME")
        for role, lane in statuses.items():
            require(lane["completed_sessions"] in (days[:-1], days)
                    and lane["intent"] is not None and lane["intent"]["joint_seal_sha256"] == seal_ids[day],
                    "FORWARD_PAIR_NATIVE_PREFIX_OR_INTENT_MISMATCH")
            if lane["operational_block"] is not None:
                return {"state": "RECONCILIATION_REQUIRED", "execution_session": day, "role": role,
                        "evidence_kind": protocol["evidence_kind"], "block": lane["operational_block"]}
        arguments = (synthetic_arguments if synthetic_arguments is not None
                     else paper._forward_native_request(_lane(absolute, "baseline"), side_request, observed))
        require(arguments["execution_sessions"] == days, "FORWARD_PAIR_NATIVE_REQUEST_AXIS")
        arguments = bind_regulatory_schedule(arguments, seals, protocol["evidence_kind"])
        if prior is None:
            paper._put_document(connection, "native-settlement-request", day, request)
            _retain(connection, "settlement-request", day, reservation)
            completed = paper._document(connection, "joint-settlement", day)
            if completed is not None:
                require(completed["native_settlement_sha256"] == {
                    role: _settlement_pin(_lane(absolute, role), _snapshot(absolute, registration, role, day))
                    for role in ROLES
                }, "FORWARD_PAIR_COMMITTED_SETTLEMENT_CHANGED")
                return completed
        pins = partial(paired_frozen_inputs, calendar_proof=proof)
        for role in ROLES:
            output = paper.settle_account(_lane(absolute, role), native_arguments=arguments,
                                          market_observed_at=observed, native_runner=synthetic_runner,
                                          now=moment, paired_seal_ids=seal_ids, paired_input_pins=pins)
            if output["operational_block"] is not None:
                return {"state": "RECONCILIATION_REQUIRED", "execution_session": day, "role": role,
                        "evidence_kind": protocol["evidence_kind"], "block": output["operational_block"]}
            statuses[role] = _snapshot(absolute, registration, role, day)
        result = {"state": "SETTLED", "evidence_kind": protocol["evidence_kind"], "completed_sessions": days,
                  "settlement_request_sha256": reservation["settlement_request_sha256"],
                  "market_snapshot_sha256": reservation["market_snapshot_sha256"],
                  "market_observed_at": reservation["market_observed_at"],
                  "joint_seal_sha256": seal_ids[day],
                  "native_settlement_sha256": {
                      role: _settlement_pin(_lane(absolute, role), lane) for role, lane in statuses.items()
                  },
                  "committed_at": (_clock(protocol, now) if now is not None else paper.clock_now()).isoformat()}
        _retain(connection, "joint-settlement", day, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--calendar-proof", required=True, type=Path)
    parser.add_argument("--calendar-proof-sha256", required=True)
    stages = parser.add_subparsers(dest="operation", required=True)
    register = stages.add_parser("initialize")
    register.add_argument("--preflight-request", type=Path, required=True)
    register.add_argument("--preflight-request-sha256", required=True)
    freeze = stages.add_parser("freeze")
    freeze.add_argument("--resume-session")
    for role in ROLES:
        freeze.add_argument(f"--{role}-signal", type=Path)
    settle = stages.add_parser("settle")
    settle.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    proof = load_calendar_proof(args.calendar_proof, args.calendar_proof_sha256)
    if args.operation == "settle":
        output = settle_pair(args.root, proof, read_json(args.request)[0])
    elif args.operation == "freeze":
        paths = {role: getattr(args, f"{role}_signal") for role in ROLES}
        if args.resume_session is not None and not any(paths.values()):
            output = freeze_pair(args.root, proof, resume_session=args.resume_session)
        elif args.resume_session is None and all(paths.values()):
            output = freeze_pair(args.root, proof, {role: read_json(path)[0] for role, path in paths.items()})
        else:
            freeze.error("supply both signal files or --resume-session")
    else:
        output = initialize_real_pair(args.root, proof, args.preflight_request, args.preflight_request_sha256)
    print(json.dumps(output, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
