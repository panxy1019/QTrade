"""Durably bind both prospective signals before a joint native replay decision."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from validate_forward_pair import (
    BASE_ROLES, PROTOCOL_SCHEMA, ROLES, axis_for, canonical_date, instant, integer, local_time, require, seal,
)


SCHEMA = "qtrade.personal-profit-forward.joint-seal.v1"
SIGNAL_SCHEMA = "qtrade.personal-forward-signal.v1"
DATABASE = "pair-seals.sqlite3"
MAINBOARD = re.compile(r"(?:SH60[0135]|SZ00[0123])\d{3}")
MODEL_FIELDS = ("model_id", "files", "parent_task_id", "algorithm", "feature_set_id",
                "training_id", "last_fit_label_endpoint")
TABLE = """CREATE TABLE IF NOT EXISTS joint_seals (
    execution_session TEXT PRIMARY KEY,
    joint_seal_sha256 TEXT NOT NULL,
    body TEXT NOT NULL
)"""


def json_text(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    """The canonical hash used by P3 native signal and checkpoint dictionaries."""
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def clock_now() -> datetime:
    return datetime.now(timezone.utc)


def require_research() -> None:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "JOINT_SEAL_LIVE_FALSE_REQUIRED")


def persisted_row(connection: sqlite3.Connection, session: str | None) -> dict | None:
    if session is None:
        row = connection.execute("SELECT execution_session,joint_seal_sha256,body FROM joint_seals "
                                 "ORDER BY execution_session DESC LIMIT 1").fetchone()
    else:
        row = connection.execute("SELECT execution_session,joint_seal_sha256,body FROM joint_seals "
                                 "WHERE execution_session=?", (session,)).fetchone()
    if row is None:
        return None
    day, checksum, payload = row
    body = json.loads(payload)
    require(body["schema_version"] == SCHEMA and body["execution_session"] == day
            and digest(body) == seal(checksum), "JOINT_SEAL_DATABASE_INTEGRITY")
    return {**body, "joint_seal_sha256": checksum}


def read_seal(root: Path, execution_session: str, *, protocol_pin: str | None = None) -> dict | None:
    """Recover an existing seal, including after cutoff, with a read-only SQLite connection."""
    require_research()
    canonical_date(execution_session)
    if protocol_pin is not None:
        seal(protocol_pin)
    database = Path(root).resolve() / DATABASE
    require(not database.is_symlink(), "JOINT_SEAL_DATABASE_PATH")
    if not database.exists():
        return None
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=15)) as connection:
        connection.execute("PRAGMA query_only=ON")
        if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='joint_seals'").fetchone() is None:
            return None
        record = persisted_row(connection, execution_session)
    if record is not None and protocol_pin is not None:
        require(record["protocol_sha256"] == protocol_pin, "JOINT_SEAL_PROTOCOL_MISMATCH")
    return record


def validate_predictions(signal: dict, prior: str, generated: datetime) -> str:
    rows = signal["predictions"]
    require(type(rows) is list and bool(rows), "JOINT_SEAL_SIGNAL_PREDICTIONS")
    candidates = {}
    for row in rows:
        code, state = row["instrument"], row["state"]
        score = row["score"]
        require(isinstance(code, str) and MAINBOARD.fullmatch(code) is not None and code not in candidates
                and state in {"ELIGIBLE", "INELIGIBLE", "UNKNOWN"}
                and type(score) in (int, float) and math.isfinite(score), "JOINT_SEAL_MAINBOARD_PREDICTION")
        require(row["session"] == prior
                and local_time(prior, 15) <= instant(row["available_at"]) <= generated,
                "JOINT_SEAL_CANDIDATE_CLOCK")
        if state == "ELIGIBLE":
            price = row["raw_close"]
            require(type(price) in (int, float, str) and math.isfinite(float(price)) and float(price) > 0,
                    "JOINT_SEAL_CANDIDATE_PRICE")
        candidates[code] = {key: value for key, value in row.items() if key not in {"score", "rank"}}
    return digest(candidates)


def model_identity(signal: dict) -> str:
    model = signal["model"]
    return digest({"model": {field: model[field] for field in MODEL_FIELDS if field in model},
                   "policy_id": signal["key"]["policy_id"]})


def validate_signal(signal: dict, prior: str, execution: str, expected_market_days: list[str], kind: str) -> dict:
    require(signal["schema_version"] == SIGNAL_SCHEMA and signal["state"] == "READY"
            and signal["mode"] == "FORWARD_SIGNAL_ONLY" and signal.get("evidence_kind", kind) == kind
            and all(signal[field] is False for field in ("live_trading_enabled", "rolling_enabled",
                                                        "paper_admission", "execution_admitted", "pickle_loaded"))
            and all(type(signal[field]) is int and signal[field] == 0
                    for field in ("model_fit_count", "processor_fit_count")), "JOINT_SEAL_SIGNAL_NOT_FROZEN_RESEARCH")
    content = seal(signal["content_hash"])
    require(content == digest({key: value for key, value in signal.items() if key != "content_hash"}),
            "JOINT_SEAL_SIGNAL_DIGEST")
    source, key = signal["source"], signal["key"]
    data_pin, ready = seal(source["data_pin"]), instant(source["ready_at"])
    generated = instant(signal["generated_at"])
    require(signal["effective_session"] == key["decision_session"] == execution
            and source["last_expected_close"] == prior and source["state"] == "READY/FRESH"
            and key["data_pin"] == data_pin and key["model_id"] == signal["model"]["model_id"]
            and seal(signal["signal_run_id"]) == digest(key), "JOINT_SEAL_SIGNAL_SOURCE_BINDING")
    seal(signal["request_binding"])
    model_files = signal["model"]["files"]
    require(type(model_files) is dict and bool(model_files), "JOINT_SEAL_FROZEN_MODEL_PINS")
    for pin in model_files.values():
        seal(pin)
    require(type(source["used_inputs"]) is dict and bool(source["used_inputs"]), "JOINT_SEAL_SOURCE_INPUT_PINS")
    for pin in source["used_inputs"].values():
        seal(pin)
    require(local_time(prior, 15) <= ready <= generated <= instant(signal["decision_available_at"])
            and instant(signal["first_seen_at"]) == generated, "JOINT_SEAL_SIGNAL_CLOCK_CHAIN")
    require(signal["feature_input"]["source_data_pin"] == data_pin, "JOINT_SEAL_FEATURE_SOURCE_BINDING")
    seal(signal["feature_input"]["sha256"])

    market = signal["market_filter_observation"]
    require(market["signal_session"] == prior and type(market["closes"]) is list
            and len(expected_market_days) == 60
            and [row["session"] for row in market["closes"]] == expected_market_days
            and market["target_entry_exposure"] in {"0.25", "0.50"}, "JOINT_SEAL_MA60_WINDOW")
    require(all(type(row["close"]) in (int, float, str) and math.isfinite(float(row["close"]))
                and float(row["close"]) > 0 for row in market["closes"]), "JOINT_SEAL_MA60_PRICE")
    require(local_time(prior, 15) <= instant(market["available_at"]) <= ready,
            "JOINT_SEAL_MA60_CLOCK")
    require(type(market["used_inputs"]) is dict and bool(market["used_inputs"]), "JOINT_SEAL_MA60_INPUT_PINS")
    for pin in market["used_inputs"].values():
        seal(pin)
    risk = signal["risk_observation"]
    require(risk["signal_session"] == prior, "JOINT_SEAL_RISK_SOURCE_SESSION")
    risk_pin = seal(risk["sha256"])
    return {
        "data_pin": data_pin, "ready_at": ready, "decision_available_at": instant(signal["decision_available_at"]),
        "candidate_input_sha256": seal(signal["candidate_input"]["sha256"]),
        "eligibility_sha256": validate_predictions(signal, prior, generated),
        "market_sha256": digest(market), "risk_context_sha256": digest(risk),
        "risk_source_sha256": risk_pin, "risk_available_at": instant(risk["available_at"]),
    }


def seal_decision(root: Path, protocol: dict, protocol_pin: str, calendar: list[str], baseline_signal: dict,
                  candidate_signal: dict, checkpoints: dict, *, now: datetime | None = None) -> dict:
    """Seal both signals in one transaction, or return an identical existing record."""
    require_research()
    kind = protocol["evidence_kind"]
    require(protocol["schema_version"] == PROTOCOL_SCHEMA and kind in {"REAL", "SYNTHETIC"}, "JOINT_SEAL_PROTOCOL")
    require(now is None or (kind == "SYNTHETIC" and now.utcoffset() is not None), "JOINT_SEAL_CLOCK_OVERRIDE_FORBIDDEN")
    seal(protocol_pin)
    accounts = protocol["account_ids"]
    require(isinstance(accounts, dict) and set(accounts) == set(ROLES)
            and all(isinstance(value, str) and bool(value.strip()) for value in accounts.values())
            and len(set(accounts.values())) == len(ROLES), "JOINT_SEAL_PROTOCOL_ACCOUNT_IDENTITIES")
    require(seal(protocol["baseline_strategy_sha256"]) != seal(protocol["candidate_strategy_sha256"]),
            "JOINT_SEAL_PROTOCOL_STRATEGIES")
    seal(protocol["matching_terms_sha256"])
    require(1 <= integer(protocol["max_positions"], "max_positions") <= 5, "JOINT_SEAL_PROTOCOL_MAX_POSITIONS")
    start = protocol["start_session"]
    axis_for(calendar, start)
    epoch = instant(protocol["frozen_at"])
    require(epoch < local_time(start, 9, 15), "JOINT_SEAL_PROTOCOL_CLOCK")

    baseline, candidate = (json.loads(json_text(value)) for value in (baseline_signal, candidate_signal))
    execution = baseline["effective_session"]
    require(execution in calendar and execution >= start, "JOINT_SEAL_EXECUTION_SESSION")
    offset = calendar.index(execution)
    prior = calendar[offset - 1]
    market_days = calendar[max(0, offset - 60):offset]
    first = validate_signal(baseline, prior, execution, market_days, kind)
    second = validate_signal(candidate, prior, execution, market_days, kind)
    require(first["data_pin"] == second["data_pin"] and first["ready_at"] == second["ready_at"],
            "JOINT_SEAL_SHARED_SOURCE_PIN_OR_CLOCK_MISMATCH")
    require(first["candidate_input_sha256"] == second["candidate_input_sha256"]
            and first["eligibility_sha256"] == second["eligibility_sha256"], "JOINT_SEAL_CANDIDATE_QUALIFICATION_MISMATCH")
    require(first["market_sha256"] == second["market_sha256"], "JOINT_SEAL_MA60_MISMATCH")
    require(first["risk_context_sha256"] == second["risk_context_sha256"], "JOINT_SEAL_RISK_MISMATCH")
    require(type(checkpoints) is dict and set(checkpoints) == set(BASE_ROLES), "JOINT_SEAL_CHECKPOINT_ROLES")
    if execution == start:
        require(all(value is None for value in checkpoints.values()), "JOINT_SEAL_FIRST_CHECKPOINTS_MUST_BE_FLAT")
    else:
        for value in checkpoints.values():
            seal(value)

    inputs = {
        "schema_version": SCHEMA, "evidence_kind": kind, "protocol_sha256": protocol_pin,
        "protocol_content_sha256": digest(protocol), "account_ids": {role: accounts[role] for role in BASE_ROLES},
        "execution_session": execution, "signal_session": prior, "calendar_prefix_sha256": digest(calendar[:offset + 1]),
        "source_data_pin": first["data_pin"], "source_ready_at": baseline["source"]["ready_at"],
        "candidate_input_sha256": first["candidate_input_sha256"], "candidate_qualification_sha256": first["eligibility_sha256"],
        "market_filter_observation_sha256": first["market_sha256"], "risk_observation_sha256": first["risk_context_sha256"],
        "risk_source_sha256": first["risk_source_sha256"], "checkpoints": dict(checkpoints),
        "signals": dict(zip(BASE_ROLES, (baseline, candidate), strict=True)), "live_trading_enabled": False,
    }
    input_pin = digest(inputs)
    deadline = local_time(execution, 9, 15)
    def current_clock() -> datetime:
        return now if now is not None else clock_now()

    database = Path(root).resolve() / DATABASE
    require(not database.is_symlink(), "JOINT_SEAL_DATABASE_PATH")
    if not database.exists():
        require(current_clock() < deadline, "JOINT_SEAL_PAST_CUTOFF")
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database, timeout=15)) as connection, connection:
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(TABLE)
        old = persisted_row(connection, execution)
        if old is not None:
            require(old["input_sha256"] == input_pin, "JOINT_SEAL_EXISTING_INPUT_CONFLICT")
            return old
        previous = persisted_row(connection, None)
        if previous is None:
            require(execution == start, "JOINT_SEAL_MISSING_FIRST_SESSION")
        else:
            require(previous["protocol_sha256"] == protocol_pin
                    and previous["protocol_content_sha256"] == inputs["protocol_content_sha256"],
                    "JOINT_SEAL_PROTOCOL_MISMATCH")
            require(previous["execution_session"] == prior
                    and previous["calendar_prefix_sha256"] == digest(calendar[:offset]), "JOINT_SEAL_NONCONTIGUOUS_PREFIX")
            require(all(model_identity(previous["signals"][role]) == model_identity(inputs["signals"][role])
                        for role in BASE_ROLES), "JOINT_SEAL_MODEL_OR_POLICY_CHANGED")
        locked_at = current_clock()
        require(max(epoch, first["decision_available_at"], second["decision_available_at"], first["risk_available_at"])
                <= locked_at < deadline, "JOINT_SEAL_CLOCK_OUTSIDE_PROSPECTIVE_WINDOW")
        body = {**inputs, "input_sha256": input_pin, "cohort_sealed_at": locked_at.isoformat()}
        checksum = digest(body)
        connection.execute("INSERT INTO joint_seals VALUES (?,?,?)", (execution, checksum, json_text(body)))
        require(current_clock() < deadline, "JOINT_SEAL_PAST_CUTOFF_BEFORE_COMMIT")
        return {**body, "joint_seal_sha256": checksum}
