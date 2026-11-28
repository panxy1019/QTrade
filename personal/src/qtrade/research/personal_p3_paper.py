"""Durable daily-forward PAPER adapter over the shared personal P3 native engine.

Reuse audit: research.paper_accounts is a read-only projection. forward_paper
owns the general runtime ledger, whose fee and execution contract differs from
the personal RAW/FIFO engine. This adapter retains that personal engine for all
matching, fees, rights, FIFO and risk. SQLite stores prospective intents and
committed native prefixes. A restart replays the same continuous native account
and verifies its committed prefix before publishing any additional session.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from bisect import bisect_left
from contextlib import closing, contextmanager
from dataclasses import fields, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import MethodType
from typing import Any
from uuid import uuid4

from qtrade.research.personal.contract import PersonalContract, digest, mainboard_code
from qtrade.research.personal.fees import FeeBand, FeeSchedule, require
from qtrade.research.personal.risk import RiskPolicy
from qtrade.research.personal_forward_signals import calendar_sessions, session_time, timestamp

SCHEMA = "qtrade.personal-p3-paper-status.v1"
ACCOUNT_ID = "personal-p3-c0-signal-s0"
CANDIDATE_ACCOUNT_ID = "personal-p4-m4-s1-ma60"
NATIVE_FILES = (
    "positions.json",
    "execution-orders.json",
    "risk.json",
    "fifo.json",
    "decisions.json",
    "accounting.json",
    "summary.json",
)


def clock_now() -> datetime:
    return datetime.now(UTC)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _live_false() -> None:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")


@contextmanager
def _transaction(root: Path):
    _live_false()
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(root / "account.sqlite3", timeout=120)
    connection.execute("PRAGMA journal_mode=DELETE")
    connection.execute("PRAGMA synchronous=EXTRA")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS documents ("
        "kind TEXT NOT NULL, key TEXT NOT NULL, body TEXT NOT NULL, "
        "sha256 TEXT NOT NULL, PRIMARY KEY(kind,key))"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, body TEXT NOT NULL)"
    )
    connection.commit()
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


@contextmanager
def _read_transaction(root: Path):
    _live_false()
    uri = (root / "account.sqlite3").absolute().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=120)) as connection:
        connection.execute("BEGIN")
        yield connection


def _document(connection: Any, kind: str, key: str) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT body,sha256 FROM documents WHERE kind=? AND key=?", (kind, key)
    ).fetchone()
    if row is None:
        return None
    value = json.loads(row[0])
    require(digest(value) == row[1], "P3_PAPER_DOCUMENT_INTEGRITY")
    return value


def _put_document(connection: Any, kind: str, key: str, value: dict[str, Any]) -> None:
    old = _document(connection, kind, key)
    require(old is None or old == value, "P3_PAPER_IMMUTABLE_CONFLICT")
    if old is None:
        connection.execute(
            "INSERT INTO documents VALUES (?,?,?,?)", (kind, key, _json(value), digest(value))
        )


def _state(connection: Any) -> dict[str, Any]:
    row = connection.execute("SELECT body FROM state WHERE key='account'").fetchone()
    require(row is not None, "P3_PAPER_INITIALIZE_FIRST")
    value = json.loads(row[0])
    if value.get("checkpoint") is not None:
        require(
            digest(value["checkpoint"]) == value["checkpoint_id"], "P3_PAPER_CHECKPOINT_INTEGRITY"
        )
    return value


def _save(connection: Any, state: dict[str, Any]) -> None:
    connection.execute("INSERT OR REPLACE INTO state VALUES ('account',?)", (_json(state),))


def _configuration(connection: Any, state: dict[str, Any] | None = None) -> dict[str, Any]:
    state = _state(connection) if state is None else state
    return _document(connection, "config", state.get("active_config_key", "account"))


def _account_calendar(connection: Any, config: dict[str, Any], state: dict[str, Any]) -> list[str]:
    active = state.get("paired_calendar_proof_sha256")
    if active is None:
        return config["calendar"]
    return _document(connection, "paired-calendar", active)["sessions"]


def _intent(connection: Any, day: str, state: dict[str, Any]) -> dict[str, Any] | None:
    amended = state.get("active_intent_revisions", {}).get(day)
    return (
        _document(connection, "amended-intent", amended)
        if amended
        else _document(connection, "intent", day)
    )


def _active_intents(connection: Any, state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        _intent(connection, day, state)
        for (day,) in connection.execute(
            "SELECT key FROM documents WHERE kind='intent' ORDER BY key"
        )
    ]


def _public(connection: Any, state: dict[str, Any]) -> dict[str, Any]:
    config = _configuration(connection, state)
    intents = _active_intents(connection, state)
    pending = [
        row for row in intents if row["execution_session"] not in state["completed_sessions"]
    ]
    latest = intents[-1] if intents else None
    checkpoint = state.get("checkpoint")
    snapshot = (
        checkpoint["positions"][-1]
        if checkpoint
        else {"cash": 30000.0, "holdings": {}, "market_value": 0.0, "net_asset_value": 30000.0}
    )
    risk = (
        checkpoint["risk"][-1]
        if checkpoint
        else {"high_water": "30000", "drawdown": "0", "halted": False, "stop_new": False}
    )
    orders = checkpoint["orders"] if checkpoint else []
    nav = None if state.get("valuation_uncertain") else snapshot["net_asset_value"]
    return {
        "schema_version": SCHEMA,
        "account_id": config["account_id"],
        "account_config_id": digest(config),
        "mode": "DAILY_DELAYED_SETTLEMENT_SIMULATION",
        "strategy_label": config.get("strategy_label", "C0信号＋P3组合 S0"),
        "paper_enabled": True,
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "online_auto_retraining": False,
        "created_at": config["created_at"],
        "updated_at": state["updated_at"],
        "start_session": state.get("start_session"),
        "last_processed_session": state["completed_sessions"][-1]
        if state["completed_sessions"]
        else None,
        "completed_real_sessions": len(state["completed_sessions"]),
        "frozen_intent_count": len(intents),
        "superseded_intent_count": len(state.get("active_intent_revisions", {})),
        "config_amendment_id": state.get("config_amendment_id"),
        "native_order_count": len(orders),
        "mark_only_session_count": len(state.get("mark_only_sessions", [])),
        "simulated_fill_count": sum(row.get("raw_shares", 0) > 0 for row in orders),
        "cash_cny": snapshot["cash"],
        "holdings": snapshot["holdings"],
        "fifo": checkpoint["fifo"] if checkpoint else {"closed": [], "right_censored": []},
        "nav_cny": nav,
        "last_confirmed_nav_cny": snapshot["net_asset_value"],
        "net_profit_cny": None if nav is None else nav - 30000,
        "net_return": None if nav is None else nav / 30000 - 1,
        "stock_market_value_cny": snapshot["market_value"],
        "stock_exposure": (
            None if nav is None else snapshot["market_value"] / snapshot["net_asset_value"]
        ),
        "transaction_fees_cny": checkpoint["accounting"].get("total_fees", 0)
        if checkpoint else 0,
        "high_water_cny": risk["high_water"],
        "max_drawdown": max([float(row["drawdown"]) for row in checkpoint["risk"]], default=0)
        if checkpoint
        else 0,
        "risk": risk,
        "valuation_uncertain": state.get("valuation_uncertain", False),
        "operational_block": state.get("operational_block"),
        "latest_valid_market_session": state.get("latest_valid_market_session")
        or (latest["signal_session"] if latest else None),
        "latest_signal_generated_at": latest["signal_generated_at"] if latest else None,
        "model": config["model"],
        "policy": config["policy"],
        "fee_scenario": config["execution_contract"]["fees"],
        "risk_scenario": config["execution_contract"]["risk"],
        "next_action": {
            "state": "WAITING_SESSION_MARKET_DATA" if pending else "WAITING_PROSPECTIVE_INTENT",
            "session": pending[0]["execution_session"] if pending else None,
            "intent_id": pending[0]["intent_id"] if pending else None,
            "intent_generated_at": pending[0]["frozen_at"] if pending else None,
            "source_signal_session": pending[0]["signal_session"] if pending else None,
            "source_data_ready_at": pending[0]["data_ready_at"] if pending else None,
            "nominal_signal_session": pending[0]["nominal_execution_session"] if pending else None,
            "reason": pending[0]["reschedule_reason"] if pending else None,
        },
        "latest_execution_rejections": [
            {key: row.get(key) for key in ("session", "instrument", "order_id", "rejection")}
            for row in orders
            if row.get("rejection")
        ][-20:],
        "limitations": [
            "RESEARCH_FEE_AND_SLIPPAGE_SCENARIOS_BROKER_TERMS_UNVERIFIED",
            "DAILY_OPEN_PROXY_WITH_DELAYED_SETTLEMENT",
            "INCOMPLETE_HISTORICAL_PIT_AND_THEME_COVERAGE",
            "FORWARD_OBSERVATION_NOT_PROFIT_CERTIFICATION",
        ],
    }


def _publish(root: Path, connection: Any, state: dict[str, Any]) -> dict[str, Any]:
    # Commit the authority before exposing its projection. Reacquire the writer
    # lock and reread in case another process committed in the short interval.
    connection.commit()
    connection.execute("BEGIN IMMEDIATE")
    state = _state(connection)
    result = _public(connection, state)
    temporary = Path(root) / (".status-" + uuid4().hex + ".json")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(_json(result))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, Path(root) / "status.json")
    return result


def _public_model(signal: dict[str, Any]) -> dict[str, Any]:
    model = signal["model"]
    return {
        key: model[key]
        for key in (
            "model_id", "files", "parent_task_id", "algorithm", "feature_set_id",
            "training_id", "last_fit_label_endpoint",
        )
        if key in model
    }


def _policy(config: dict[str, Any]) -> Any:
    from qtrade.research.personal_p3_strategy import P3Policy

    value = config["policy"]
    policy = P3Policy(**{field.name: value[field.name] for field in fields(P3Policy)})
    require(policy.descriptor() == value, "P3_PAPER_POLICY_BINDING")
    return policy


def make_execution_contract(parent: dict[str, Any], *, policy: Any = None) -> Any:
    """Freeze inherited terms for future PAPER dates, using the common P3 adapter."""
    from qtrade.research.personal_p3_strategy import P3Policy, p3_contract

    fee_value = dict(parent["fees"])
    bands = [FeeBand(**row) for row in fee_value.pop("bands")]
    require(bands[-1].effective_until < "2027-12-31", "P3_PAPER_FEE_EXTENSION_HORIZON")
    bands[-1] = replace(bands[-1], effective_until="2027-12-31")
    values = {field.name: parent[field.name] for field in fields(PersonalContract)}
    values.update(
        purpose="SOFTWARE_VALIDATION_ONLY",
        fees=FeeSchedule(**fee_value, bands=tuple(bands)),
        risk=RiskPolicy(**parent["risk"]),
    )
    policy = P3Policy("S0") if policy is None else policy
    return p3_contract(PersonalContract(**values), policy, unknown_bucket_cap="0.50")


def initialize(
    root: Path,
    *,
    calendar: Any,
    signal: dict[str, Any],
    execution_contract: Any,
    now: datetime | None = None,
    account_id: str = ACCOUNT_ID,
    policy: Any = None,
    paired_research: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from qtrade.research.personal_p3_strategy import P3Policy

    now = now or clock_now()
    require(now.tzinfo is not None, "P3_PAPER_AWARE_CLOCK")
    policy = P3Policy("S0") if policy is None else policy
    sessions = calendar_sessions(calendar)
    if paired_research is None:
        require(account_id in {ACCOUNT_ID, CANDIDATE_ACCOUNT_ID}, "P3_PAPER_ACCOUNT_ID")
        require(
            (account_id == ACCOUNT_ID and policy == P3Policy("S0"))
            or (account_id == CANDIDATE_ACCOUNT_ID and policy == P3Policy("S1", market_filter=True)),
            "P3_PAPER_ACCOUNT_POLICY",
        )
    else:
        require(
            re.fullmatch(r"personal-long-term-[a-z0-9-]{4,68}", account_id) is not None
            and policy == P3Policy("S1", market_filter=True)
            and set(paired_research) == {"protocol_sha256", "role", "start_session", "evidence_kind"}
            and re.fullmatch(r"[0-9a-f]{64}", paired_research["protocol_sha256"]) is not None
            and paired_research["role"] in {"baseline", "candidate"}
            and paired_research["evidence_kind"] in {"REAL", "SYNTHETIC"}
            and paired_research["start_session"] in sessions[1:]
            and now < session_time(paired_research["start_session"], 9, 15),
            "P3_PAIRED_RESEARCH_REGISTRATION",
        )
    config = {
        "account_id": account_id,
        "calendar": sessions,
        "model": _public_model(signal),
        "policy": policy.descriptor(),
        "execution_contract": execution_contract.descriptor(),
        "fee_extension": "INHERITED_RESEARCH_TERMS_THROUGH_2027_12_31",
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "online_auto_retraining": False,
    }
    if account_id == CANDIDATE_ACCOUNT_ID:
        config["strategy_label"] = "M4季度模型＋S1三股＋MA60"
    if paired_research is not None:
        config["paired_research"] = paired_research
        config["strategy_label"] = "独立长期配对研究 " + paired_research["role"]
    require(config["execution_contract"]["initial_cash_cny"] == "30000", "P3_PAPER_CAPITAL")
    require(
        config["execution_contract"]["max_positive_positions"] == policy.slots
        and config["execution_contract"]["rebalance_sessions"] == policy.review_interval_sessions,
        "P3_PAPER_EXECUTION_POLICY",
    )
    with _transaction(root) as connection:
        old = _document(connection, "config", "account")
        if old is not None:
            old = _configuration(connection)
            require(
                digest({k: v for k, v in old.items() if k != "created_at"}) == digest(config),
                "P3_PAPER_ACCOUNT_CONFIG_CONFLICT",
            )
            return _publish(root, connection, _state(connection))
        config["created_at"] = now.isoformat()
        _put_document(connection, "config", "account", config)
        state = {
            "completed_sessions": [],
            "updated_at": now.isoformat(),
            "checkpoint": None,
            "valuation_uncertain": False,
            "operational_block": None,
        }
        _save(connection, state)
        return _publish(root, connection, state)


def freeze_intent(
    root: Path, signal: dict[str, Any], *, now: datetime | None = None,
    paired_seal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze candidates and a deterministic native budget rule before the open."""
    now = now or clock_now()
    require(now.tzinfo is not None, "P3_PAPER_AWARE_CLOCK")
    require(
        signal.get("state") == "READY"
        and signal.get("schema_version") == "qtrade.personal-forward-signal.v1",
        "P3_PAPER_SIGNAL_READY",
    )
    require(
        signal.get("content_hash")
        == digest({k: v for k, v in signal.items() if k != "content_hash"}),
        "P3_PAPER_SIGNAL_HASH",
    )
    require(timestamp(signal["generated_at"]) <= now, "P3_PAPER_SIGNAL_FUTURE_CLOCK")
    require(timestamp(signal["source"]["ready_at"]) <= now, "P3_PAPER_DATA_FUTURE_CLOCK")
    with _transaction(root) as connection:
        state = _state(connection)
        config = _configuration(connection, state)
        require(_public_model(signal) == config["model"], "P3_PAPER_FROZEN_MODEL")
        sessions = _account_calendar(connection, config, state)
        nominal = signal["effective_session"]
        context = config.get("paired_research")
        require((context is None) == (paired_seal is None), "P3_PAIRED_INTENT_REQUIRES_SEAL")
        seal_id = None
        if context is not None:
            role = context["role"]
            seal_id = paired_seal["joint_seal_sha256"]
            require(
                seal_id == digest({k: v for k, v in paired_seal.items() if k != "joint_seal_sha256"})
                and paired_seal["protocol_sha256"] == context["protocol_sha256"]
                and paired_seal["account_ids"][role] == config["account_id"]
                and paired_seal["signals"][role] == signal
                and paired_seal["execution_session"] == nominal
                and timestamp(paired_seal["cohort_sealed_at"]) == now < session_time(nominal, 9, 15),
                "P3_PAIRED_SEAL_BINDING",
            )
        # An already frozen identity is returned even after the opening clock.
        for old in _active_intents(connection, state):
            if old["signal_content_hash"] == signal["content_hash"]:
                require(old.get("joint_seal_sha256") == seal_id, "P3_PAIRED_PRIOR_SEAL_CHANGED")
                _publish(root, connection, state)
                return old
        if context is not None:
            require(state.get("operational_block") is None, "P3_PAIRED_RECONCILIATION_REQUIRED")
            previous = state["completed_sessions"]
            offset = (sessions.index(previous[-1]) + 1 if previous
                      else sessions.index(context["start_session"]))
            require(
                sessions[offset:offset + 1] == [nominal]
                and state.get("checkpoint_id") == paired_seal["checkpoints"][role],
                "P3_PAIRED_PREVIOUS_CHECKPOINT",
            )
        future = [
            day
            for day in sessions
            if day >= nominal
            and now < session_time(day, 9, 30)
            and (not state["completed_sessions"] or day > state["completed_sessions"][-1])
        ]
        require(bool(future), "P3_PAPER_NO_FUTURE_CALENDAR_SESSION")
        execution = future[0]
        require(
            _document(connection, "intent", execution) is None, "P3_PAPER_SESSION_ALREADY_FROZEN"
        )
        source_session = signal["source"]["last_expected_close"]
        require(source_session < execution, "P3_PAPER_SIGNAL_MUST_PRECEDE_EXECUTION")
        if config["account_id"] == CANDIDATE_ACCOUNT_ID or context is not None:
            require(
                execution == nominal and sessions.index(execution) > 0
                and sessions[sessions.index(execution) - 1] == source_session,
                "P4_PAPER_CURRENT_SOURCE_REQUIRED",
            )
        predictions = signal["predictions"]
        require(
            bool(predictions) and len({r["instrument"] for r in predictions}) == len(predictions),
            "P3_PAPER_UNIQUE_SCORES",
        )
        require(
            all(
                math.isfinite(float(row["score"]))
                and row["state"] in {"ELIGIBLE", "INELIGIBLE", "UNKNOWN"}
                for row in predictions
            ),
            "P3_PAPER_SCORES",
        )
        ranked = sorted(
            (
                row
                for row in predictions
                if row["state"] == "ELIGIBLE" and mainboard_code(row["instrument"])
            ),
            key=lambda row: (-float(row["score"]), row["instrument"]),
        )
        body = {
            "schema_version": "qtrade.personal-p3-paper-intent.v1",
            "account_id": config["account_id"],
            "execution_session": execution,
            "nominal_execution_session": nominal,
            "reschedule_reason": None if nominal == execution else "DECISION_OPEN_ALREADY_PASSED",
            "signal_session": source_session,
            "signal_generated_at": signal["generated_at"],
            "signal_content_hash": signal["content_hash"],
            "signal_run_id": signal["signal_run_id"],
            "data_ready_at": signal["source"]["ready_at"],
            "data_pin": signal["source"]["data_pin"],
            "frozen_at": now.isoformat(),
            "account_config_id": digest(config),
            "prior_checkpoint_id": state.get("checkpoint_id"),
            "model": config["model"],
            "policy": config["policy"],
            "predictions": predictions,
            "ranked_eligible_instruments": [row["instrument"] for row in ranked],
            "budget_rule": {
                "slot_budget": "PRIOR_CONFIRMED_NAV_TIMES_0.50_DIVIDED_BY_5",
                "selection": "FROZEN_SCORE_ORDER_WITH_FROZEN_ELIGIBILITY_AND_NATIVE_RISK",
                "sizing": "PRIOR_RAW_CLOSE_100_SHARE_LOTS_WITH_FEES_RESERVED",
                "execution": "NATIVE_OPEN_AFFORDABILITY_VOLUME_LIMITS_GAPS_AND_T_PLUS_1",
                "replacement": "NO_OPEN_PRICE_RERANK_OR_UNSCHEDULED_REPLACEMENT",
                "planned_sell_proceeds_available": False,
            },
            "live_trading_enabled": False,
        }
        if context is not None:
            body["joint_seal_sha256"] = seal_id
        policy = _policy(config)
        if policy.market_filter:
            market = signal.get("market_filter_observation")
            require(isinstance(market, dict), "P4_PAPER_FROZEN_MARKET_REQUIRED")
            closes = market.get("closes")
            require(
                market.get("signal_session") == source_session
                and isinstance(closes, list) and len(closes) == 60,
                "P4_PAPER_FROZEN_MARKET_WINDOW",
            )
            require(
                [row["session"] for row in closes]
                == sessions[sessions.index(source_session) - 59:sessions.index(source_session) + 1]
                and all(math.isfinite(float(row["close"])) and float(row["close"]) > 0
                        for row in closes),
                "P4_PAPER_FROZEN_MARKET_CLOCK",
            )
            require(
                session_time(source_session, 15)
                <= timestamp(market["available_at"])
                <= timestamp(signal["source"]["ready_at"])
                <= timestamp(signal["generated_at"]),
                "P4_PAPER_MARKET_AVAILABLE_BEFORE_SIGNAL",
            )
            body["market_filter_observation"] = market
            body["budget_rule"]["slot_budget"] = (
                "PRIOR_CONFIRMED_NAV_TIMES_FROZEN_MA60_TARGET_DIVIDED_BY_3"
            )
        body["intent_id"] = digest(body)
        _put_document(connection, "intent", execution, body)
        state.setdefault("start_session", execution)
        state["updated_at"] = now.isoformat()
        _save(connection, state)
        _publish(root, connection, state)
        return body


def status(root: Path) -> dict[str, Any]:
    with _transaction(root) as connection:
        return _publish(root, connection, _state(connection))


def account_config(root: Path) -> dict[str, Any]:
    with _transaction(root) as connection:
        return _configuration(connection)


def paired_account_snapshot(root: Path, session: str | None = None) -> dict[str, Any]:
    """Read the native authority for one lane of an isolated pair."""
    require((root / "account.sqlite3").is_file(), "P3_PAIRED_UNINITIALIZED_ACCOUNT")
    with _transaction(root) as connection:
        state = _state(connection)
        config = _configuration(connection, state)
        require(config.get("paired_research") is not None, "P3_PAIRED_ACCOUNT_REQUIRED")
        return {
            "registration": config["paired_research"],
            "account_id": config["account_id"],
            "model": config["model"],
            "execution_contract": config["execution_contract"],
            "calendar": _account_calendar(connection, config, state),
            "calendar_proof_sha256": state.get("paired_calendar_proof_sha256"),
            "completed_sessions": state["completed_sessions"],
            "checkpoint_id": state.get("checkpoint_id"),
            "operational_block": state.get("operational_block"),
            "intent": _intent(connection, session, state) if session is not None else None,
            "settlement": _document(connection, "settlement", session) if session is not None else None,
        }


def extend_paired_calendar(root: Path, sessions: list[str], proof_sha256: str) -> None:
    """Install an independently verified calendar append without remaking any intent."""
    normalized = calendar_sessions(sessions)
    require(re.fullmatch(r"[0-9a-f]{64}", proof_sha256) is not None, "P3_PAIRED_CALENDAR_PROOF_PIN")
    with _transaction(root) as connection:
        state = _state(connection)
        config = _configuration(connection, state)
        require(config.get("paired_research") is not None, "P3_PAIRED_ACCOUNT_REQUIRED")
        old = _account_calendar(connection, config, state)
        if normalized == old:
            require(state.get("paired_calendar_proof_sha256") == proof_sha256, "P3_PAIRED_CALENDAR_CONFLICT")
            return
        require(len(normalized) > len(old) and normalized[:len(old)] == old, "P3_PAIRED_CALENDAR_PREFIX_CHANGED")
        _put_document(connection, "paired-calendar", proof_sha256, {
            "sessions": normalized, "previous_proof_sha256": state.get("paired_calendar_proof_sha256"),
        })
        state["paired_calendar_proof_sha256"] = proof_sha256
        _save(connection, state)


def _restore_contract(value: dict[str, Any]) -> Any:
    from qtrade.research.personal_p3_strategy import P3Contract

    arguments = {field.name: value[field.name] for field in fields(PersonalContract)}
    arguments["fees"] = FeeSchedule(
        **{**value["fees"], "bands": tuple(FeeBand(**band) for band in value["fees"]["bands"])}
    )
    arguments["risk"] = RiskPolicy(**value["risk"])
    return P3Contract(**arguments)


def account_contract(root: Path) -> Any:
    """Restore the exact frozen native contract without its original file paths."""
    return _restore_contract(account_config(root)["execution_contract"])


def amend_unstarted_data_policy(root: Path, *, now: datetime | None = None) -> dict[str, Any]:
    """One authorized pre-open correction, retaining the first real intent.

    The November 15 P3 authorization permits this single amendment before the
    first session. It changes data-pause semantics with no cash or lot reset.
    """
    now = now or clock_now()
    revised_descriptor = account_contract(root).descriptor()
    with _transaction(root) as connection:
        state = _state(connection)
        config = _configuration(connection, state)
        require(config.get("paired_research") is None, "P3_PAIRED_NO_LEGACY_AMENDMENT")
        if state.get("config_amendment_id"):
            require(
                digest(config["execution_contract"]) == digest(revised_descriptor),
                "P3_PAPER_AMENDMENT_ALREADY_USED",
            )
            return _publish(root, connection, state)
        require(
            not state["completed_sessions"] and state["checkpoint"] is None,
            "P3_PAPER_AMENDMENT_UNSTARTED_ONLY",
        )
        intents = _active_intents(connection, state)
        require(
            len(intents) == 1 and now < session_time(intents[0]["execution_session"], 9, 30),
            "P3_PAPER_AMENDMENT_BEFORE_FIRST_OPEN",
        )
        require(
            digest(config["execution_contract"]) != digest(revised_descriptor),
            "P3_PAPER_AMENDMENT_REQUIRES_CHANGED_POLICY",
        )
        revised_config = {**config, "execution_contract": revised_descriptor}
        source_root = Path(__file__).parent
        source_pins = {
            name: sha256((source_root / name).read_bytes()).hexdigest()
            for name in (
                "personal_p3_paper.py",
                "personal_p3_strategy.py",
                "personal_p3_execution.py",
            )
        }
        amendment = {
            "schema_version": "qtrade.personal-p3-paper-preopen-amendment.v1",
            "account_id": config["account_id"],
            "generated_at": now.isoformat(),
            "effective_session": intents[0]["execution_session"],
            "reason": "DATA_PAUSE_DISTINCT_FROM_STICKY_INVESTMENT_RISK",
            "previous_account_config_id": digest(config),
            "account_config_id": digest(revised_config),
            "superseded_intent_id": intents[0]["intent_id"],
            "source_pins": source_pins,
            "cash_reset": False,
            "initial_cash_cny": "30000",
            "completed_sessions": 0,
        }
        amendment_id = digest(amendment)
        _put_document(connection, "amendment", amendment_id, amendment)
        config_key = "revision-" + digest(revised_config)
        _put_document(connection, "config", config_key, revised_config)
        revised_intent = {key: value for key, value in intents[0].items() if key != "intent_id"}
        revised_intent.update(
            frozen_at=now.isoformat(),
            account_config_id=digest(revised_config),
            supersedes_intent_id=intents[0]["intent_id"],
            amendment_id=amendment_id,
        )
        revised_intent["intent_id"] = digest(revised_intent)
        _put_document(connection, "amended-intent", revised_intent["intent_id"], revised_intent)
        state.update(
            active_config_key=config_key,
            config_amendment_id=amendment_id,
            active_intent_revisions={
                revised_intent["execution_session"]: revised_intent["intent_id"]
            },
            updated_at=now.isoformat(),
        )
        _save(connection, state)
        return _publish(root, connection, state)


def forward_source_descriptor(manifest: dict[str, Any]) -> dict[str, Any]:
    """Retain the source identity committed in a forward native checkpoint."""
    return {
        "schema_version": "qtrade.personal-p3-forward-source-context.v1",
        "source_kind": "DAILY_FORWARD_RAW_ACCEPTED_SNAPSHOT",
        "manifest": manifest,
        "historical_pit_certified": False,
        "old_readiness_reused": False,
    }


def _forward_native_request(
    root: Path, request: dict[str, Any], observed_at: str, *, paired_settlement_session: str | None = None,
    read_only: bool = False,
) -> dict[str, Any]:
    """Bind a new accepted RAW snapshot to the retained source/FIFO audits.

    FixedSourceControls' exact class is required by the retained RAW-price view.
    This new call-local instance supplies its forward-only descriptor and pinned
    reader. It carries no old preparation, readiness or historical H5 admission.
    """
    import numpy as np
    import pandas as pd

    from qtrade.research.personal.data_audit import _valid_basis
    from qtrade.research.personal.holdings import HoldingPolicy, valuation_source_pin
    from qtrade.research.personal.preparation import frame_pin
    from qtrade.research.personal.source_controls import (
        FixedSourceControls,
        SourceControlAudit,
        raw_quote_shard,
    )

    transaction = _read_transaction if read_only or paired_settlement_session is not None else _transaction
    with transaction(root) as connection:
        state = _state(connection)
        config = _configuration(connection, state)
        calendar = _account_calendar(connection, config, state)
        if paired_settlement_session is not None:
            require(config.get("paired_research") is not None, "P3_PAIRED_ACCOUNT_REQUIRED")
            prior = _document(connection, "settlement", paired_settlement_session)
            require(prior is not None and prior["execution_sessions"] == request["execution_sessions"]
                    and prior["execution_sessions"][-1] == paired_settlement_session,
                    "P3_PAIRED_REPLAY_SETTLEMENT_SCOPE")
            calendar = prior["paired_calendar"]
    source_root = Path(request["source_root"]).resolve()
    reference = request["source_manifest"]
    manifest_path = (source_root / reference["path"]).resolve()
    require(manifest_path.is_relative_to(source_root), "P3_FORWARD_MANIFEST_PATH")
    require(
        sha256(manifest_path.read_bytes()).hexdigest() == reference["sha256"],
        "P3_FORWARD_MANIFEST_PIN",
    )
    manifest = _read(manifest_path)
    require(
        manifest["schema_version"] == "qtrade.personal-p3-forward-raw-inputs.v1",
        "P3_FORWARD_INPUT_SCHEMA",
    )
    require(
        timestamp(manifest["observed_at"]) <= timestamp(observed_at) <= clock_now(),
        "P3_FORWARD_OBSERVATION_CLOCK",
    )
    days, codes = manifest["sessions"], manifest["instruments"]
    execution = request["execution_sessions"]
    require(bool(execution) and execution == sorted(set(execution)), "P3_FORWARD_EXECUTION")
    first = calendar.index(execution[0])
    last = calendar.index(execution[-1])
    require(first > 0 and days == calendar[first - 1 : last + 1], "P3_FORWARD_OBSERVED_SESSIONS")
    require(execution == calendar[first : last + 1], "P3_FORWARD_CONTIGUOUS_EXECUTION")
    require(
        timestamp(manifest["observed_at"]) >= session_time(days[-1], 15),
        "P3_FORWARD_CLOSED_DATA_ONLY",
    )
    require(
        codes == sorted(set(codes)) and bool(codes) and all(mainboard_code(c) for c in codes),
        "P3_FORWARD_MAINBOARD_SCOPE",
    )
    market_closes = None
    validation_calendar = None
    validation_pins = {}
    context = manifest.get("action_validation_calendar")
    if _policy(config).market_filter or context is not None:
        market = request["market_closes"]
        market_path = Path(market["path"])
        require(
            sha256(market_path.read_bytes()).hexdigest() == market["sha256"],
            "P4_PAPER_MARKET_CLOSES_PIN",
        )
        market_closes = pd.read_parquet(market_path)["close"]
    if context is not None:
        require(type(context) is dict and
                set(context) == {"market_closes", "observer_calendar", "history_source_pins"} and
                context["market_closes"] == request["market_closes"] and
                request.get("corporate_actions") is not None,
                "P4_PAPER_ACTION_CALENDAR_CONTEXT")
        observer = context["observer_calendar"]
        observer_path = Path(observer["path"])
        require(sha256(observer_path.read_bytes()).hexdigest() == observer["sha256"],
                "P4_PAPER_ACTION_CALENDAR_PIN")
        require(calendar_sessions(_read(observer_path)) == calendar,
                "P4_PAPER_ACTION_NATIVE_CALENDAR")
        index = market_closes.index
        require(isinstance(index, pd.DatetimeIndex) and len(index) > 0 and
                index.tz is None and index.is_unique and index.is_monotonic_increasing and
                index.equals(index.normalize()) and index[-1] <= pd.Timestamp(days[-1]),
                "P4_PAPER_ACTION_HISTORY_CALENDAR")
        validation_calendar = sorted(set(calendar) | set(index.strftime("%Y-%m-%d")))
        require(type(context["history_source_pins"]) is dict and
                bool(context["history_source_pins"]), "P4_PAPER_ACTION_HISTORY_PINS")
        validation_pins = {
            **context["history_source_pins"], str(market_path): market["sha256"],
            str(observer_path): observer["sha256"],
        }
        for path, expected in validation_pins.items():
            require(sha256(Path(path).read_bytes()).hexdigest() == expected,
                    "P4_PAPER_ACTION_CALENDAR_PIN")
    pins = manifest["files"]
    signatures = {}

    def pinned(name: str) -> Path:
        path = (source_root / name).resolve()
        require(
            path.is_relative_to(source_root) and path.is_file() and not path.is_symlink(),
            "P3_FORWARD_INPUT_PATH",
        )
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if name not in signatures:
            expected = pins[name]
            require(
                stat.st_size == expected["bytes"]
                and sha256(path.read_bytes()).hexdigest() == expected["sha256"],
                "P3_FORWARD_SOURCE_PIN",
            )
            signatures[name] = signature
        require(signatures[name] == signature, "P3_FORWARD_SOURCE_CHANGED")
        return path

    for name in pins:
        pinned(name)
    source = FixedSourceControls.__new__(FixedSourceControls)
    source.root, source.calendar, source.instruments = source_root, days, codes
    source.offsets = {day: offset for offset, day in enumerate(days)}
    source.parent_instruments = codes
    source.master, source.pins = manifest["master"], pins
    if validation_calendar is not None:
        source.action_validation_input = {
            "calendar_id": digest(validation_calendar),
            "observer_calendar_sha256": context["observer_calendar"]["sha256"],
            "original_document_sha256": request["corporate_actions"]["sha256"],
        }
    cache, parts, eligibility = {}, {}, {}

    def read_symbol(self: Any, code: str) -> list[dict[str, Any]]:
        path = pinned(manifest["daily_files"][code])
        if code not in cache:
            rows = (
                pd.read_parquet(path).to_dict("records")
                if path.suffix == ".parquet"
                else _read(path)
            )
            require([row["date"] for row in rows] == days, "P3_FORWARD_SYMBOL_SESSIONS")
            require(
                all(str(row["instrument"]).replace(".", "").upper() == code for row in rows),
                "P3_FORWARD_SYMBOL_IDENTITY",
            )
            cache[code] = rows
        return cache[code]

    def eligibility_at(
        self: Any, rows: list[dict[str, Any]], code: str, day: str
    ) -> dict[str, Any]:
        row = rows[self.offsets[day]]
        ipo = self.master.get(code, {}).get("ipoDate")
        initial = None
        if type(ipo) is str and ipo and ipo <= day:
            initial = ipo >= calendar[0] and calendar.index(day) - bisect_left(calendar, ipo) < 5
        clean = (
            row.get("candidate") is True
            and row.get("list_state") == "LISTED"
            and row.get("tradestatus") == "1"
            and row.get("is_st") == "0"
            and row.get("score_eligible") is True
            and _valid_basis(row)
            and initial is False
        )
        return dict(
            board="MAIN_BOARD",
            list_state=row.get("list_state"),
            risk_warning=row.get("is_st") != "0",
            initial_listing=initial,
            eligible=clean,
            asof_session=day,
        )

    source.read_symbol = MethodType(read_symbol, source)
    source.eligibility_at = MethodType(eligibility_at, source)
    transitions = []
    for code in codes:
        rows = source.read_symbol(code)
        parts[code] = raw_quote_shard(rows, days)
        eligibility.update({(day, code): source.eligibility_at(rows, code, day) for day in days})
        for previous, current in zip(rows, rows[1:], strict=False):
            if (
                _valid_basis(previous)
                and _valid_basis(current)
                and abs(float(previous["factor"]) - float(current["factor"])) > 1e-8
            ):
                transitions.append({"instrument": code, "session": current["date"]})
    quotes = pd.concat(parts, names=["instrument"]).sort_index()
    quote_pin = frame_pin(quotes)
    source.readiness = {"dataset_id": digest(manifest), "factor_transition_requests": transitions}

    def descriptor(self: Any) -> dict[str, Any]:
        return forward_source_descriptor(manifest)

    source.descriptor = MethodType(descriptor, source)
    source.identity = digest(source.descriptor())

    def verify(self: Any) -> None:
        require(self.identity == digest(self.descriptor()), "P3_FORWARD_CONTEXT_CHANGED")
        require(
            sha256(manifest_path.read_bytes()).hexdigest() == reference["sha256"],
            "P3_FORWARD_MANIFEST_CHANGED",
        )
        for name in pins:
            pinned(name)
        for path, expected in validation_pins.items():
            require(sha256(Path(path).read_bytes()).hexdigest() == expected,
                    "P4_PAPER_ACTION_CALENDAR_CHANGED")

    def bind(
        self: Any,
        actual_calendar: Any,
        instruments: Any,
        actual_quotes: Any,
        actual_eligibility: Any,
        execution_sessions: Any,
    ) -> Any:
        self.verify_unchanged()
        require(
            actual_calendar == calendar
            and instruments == codes
            and execution_sessions == execution
            and frame_pin(actual_quotes) == quote_pin,
            "P3_FORWARD_NATIVE_QUOTE_BINDING",
        )
        # Frozen UNKNOWN candidates may further restrict a source-eligible name.
        for key, expected in eligibility.items():
            actual = actual_eligibility.get(key)
            require(
                actual == expected or (actual == {**expected, "eligible": False}),
                "P3_FORWARD_NATIVE_ELIGIBILITY_BINDING",
            )
        return SourceControlAudit(self, execution_sessions)

    source.verify_unchanged = MethodType(verify, source)
    source.bind = MethodType(bind, source)
    policy = HoldingPolicy(
        purpose="SOFTWARE_VALIDATION_ONLY",
        valuation_policy="CONFIRMED_SUSPENSION_LAST_MARK",
        maximum_stale_sessions=1,
        maximum_stale_nav_fraction="0.20",
        stale_new_risk="BLOCK_UNTIL_HUMAN_RECONCILIATION",
        delisting_policy="REJECT_WITHOUT_VERIFIED_SETTLEMENT",
        corporate_action_policy="REJECT_UNCERTIFIED_HELD_FACTOR_CHANGE",
        native_valuation_source_sha256=valuation_source_pin(),
    )
    actions = request.get("corporate_actions")
    if actions is not None:
        from qtrade.research.personal.account_scope import flat_account_view
        from qtrade.research.personal.corporate_actions import ActionEvidence

        actions = ActionEvidence(Path(actions["root"]), actions["sha256"],
                                 calendar if validation_calendar is None else validation_calendar)
        if validation_calendar is not None:
            actions = flat_account_view(actions, calendar, execution,
                                        validation_calendar=validation_calendar,
                                        validation_source_pins=validation_pins)
    regulatory = request.get("regulatory_risk")
    if regulatory is not None:
        from qtrade.research.personal.regulatory_risk import RegulatoryEvidence

        regulatory = RegulatoryEvidence(Path(regulatory["root"]), regulatory["sha256"])
    require(np.isfinite(quotes["$capacity"]).all(), "P3_FORWARD_NATIVE_CAPACITY")
    arguments = dict(
        provider_root=Path(request["provider_root"]),
        calendar=calendar,
        execution_sessions=execution,
        instruments=codes,
        quotes=quotes,
        eligibility=eligibility,
        themes={},
        contract=_restore_contract(config["execution_contract"]),
        source_controls=source,
        holding_policy=policy,
        action_evidence=actions,
        regulatory_evidence=regulatory,
        theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED",
    )
    if _policy(config).market_filter:
        arguments["market_closes"] = market_closes
    return arguments


def _native_documents(output: Path) -> dict[str, Any]:
    return {
        "positions": _read(output / "positions.json")["positions"],
        "orders": _read(output / "execution-orders.json")["orders"],
        "risk": _read(output / "risk.json")["observations"],
        "fifo": _read(output / "fifo.json"),
        "decisions": _read(output / "decisions.json")["decisions"],
        "accounting": _read(output / "accounting.json"),
        "summary": _read(output / "summary.json"),
    }


def _regulatory_prefix_guards(
    connection: Any, old: dict[str, Any], new: dict[str, Any], days: list[str],
    calendar: list[str], evidence: Any, *, paired: bool = False,
) -> tuple[dict[str, str], str] | None:
    """Rebuild run-scoped guard identities from the immutable settlement windows."""
    has_guard = any("regulatory_guard_id" in item["summary"] for item in (old, new))
    if evidence is None and not has_guard:
        return None
    from qtrade.research.personal.regulatory_risk import RegulatoryGuard

    completed = [row["session"] for row in old["positions"]]
    def receipt_calendar(receipt):
        if not paired:
            return calendar
        saved = receipt["paired_calendar"]
        require(saved == calendar[:len(saved)], "P3_PAIRED_REGULATORY_CALENDAR_CHANGED")
        return saved

    previous_receipt = _document(connection, "settlement", completed[-1]) if paired else None
    previous = RegulatoryGuard(evidence, receipt_calendar(previous_receipt), completed)
    current = RegulatoryGuard(evidence, calendar, days)
    evidence.verify_unchanged()
    for checkpoint, guard in ((old, previous), (new, current)):
        descriptor = guard.descriptor()
        summary = checkpoint["summary"]
        require(summary.get("regulatory_guard_id") == guard.identity
                and summary.get("regulatory_evidence_id") == descriptor["evidence_id"]
                and summary.get("regulatory_evidence_sha256") == descriptor["evidence_sha256"]
                and summary.get("regulatory_research_spec_sha256")
                == descriptor["research_spec_sha256"]
                and summary.get("regulatory_checks_reconciled") is True,
                "P3_PAPER_NATIVE_REGULATORY_GUARD_BINDING")
    by_session = {}
    covered = 0
    for end, session in enumerate(completed, 1):
        receipt = _document(connection, "settlement", session)
        if receipt is not None:
            window = completed[:end]
            require(receipt["execution_sessions"] == window, "P3_PAPER_REGULATORY_WINDOW_BINDING")
            if end == len(completed):
                require(receipt["checkpoint_id"] == digest(old),
                        "P3_PAPER_REGULATORY_WINDOW_BINDING")
            guard_id = RegulatoryGuard(evidence, receipt_calendar(receipt), window).identity
            by_session.update(dict.fromkeys(window[covered:], guard_id))
            covered = end
    require(covered == len(completed), "P3_PAPER_REGULATORY_WINDOW_BINDING")
    return by_session, current.identity


def _prior_regulatory_guard(row: dict[str, Any], key: str, expected: str,
                            previous: str) -> dict[str, Any]:
    """Translate only checked run IDs to the window in which the row was committed."""
    if key == "orders":
        if "regulatory_check" not in row:
            return row
        check = row["regulatory_check"]
        require(check["guard_id"] == expected, "P3_PAPER_NATIVE_REGULATORY_CHECK_GUARD")
        return {**row, "regulatory_check": {**check, "guard_id": previous}}
    require(row["regulatory_guard_id"] == expected
            and all(check["guard_id"] == expected for check in row["regulatory_checks"]),
            "P3_PAPER_NATIVE_REGULATORY_CHECK_GUARD")
    return {**row, "regulatory_guard_id": previous,
            "regulatory_checks": [{**check, "guard_id": previous}
                                  for check in row["regulatory_checks"]]}


def _check_prefix(old: dict[str, Any], new: dict[str, Any], last: str,
                  regulatory_guards: tuple[dict[str, str], str] | None = None) -> None:
    for key in ("positions", "orders", "risk", "decisions"):
        rows = [row for row in new[key] if row["session"] <= last]
        if regulatory_guards is not None and key in ("orders", "decisions"):
            previous, current = regulatory_guards
            rows = [_prior_regulatory_guard(row, key, current, previous[row["session"]])
                    for row in rows]
        require(rows == old[key], "P3_PAPER_NATIVE_PREFIX_CHANGED_" + key.upper())
    if "daily" in old["accounting"]:
        daily = [row for row in new["accounting"].get("daily", []) if row["session"] <= last]
        require(daily == old["accounting"]["daily"], "P3_PAPER_NATIVE_PREFIX_CHANGED_ACCOUNTING")
    closed = [row for row in new["fifo"]["closed"] if row["exit_session"] <= last]
    require(closed == old["fifo"]["closed"], "P3_PAPER_CLOSED_FIFO_PREFIX_CHANGED")
    for flag in ("halted", "stop_new"):
        require(
            not old["risk"][-1].get(flag) or new["risk"][-1].get(flag),
            "P3_PAPER_STICKY_RISK_" + flag.upper(),
        )
    require(
        float(new["risk"][-1]["high_water"]) >= float(old["risk"][-1]["high_water"]),
        "P3_PAPER_HIGH_WATER_CANNOT_RESET",
    )


def _frozen_inputs(arguments: dict[str, Any], intents: list[dict[str, Any]]) -> dict[str, str]:
    """Bind exact quote bytes and eligibility, including prior planning marks."""
    import pandas as pd

    from qtrade.research.personal.preparation import frame_pin

    def source_value(value):
        if isinstance(value, dict):
            return {key: source_value(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [source_value(item) for item in value]
        if hasattr(value, "tolist"):
            return source_value(value.tolist())
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    pins = {}
    for intent in intents:
        day = intent["execution_session"]
        offset = arguments["calendar"].index(day)
        prior = arguments["calendar"][offset - 1]
        market = intent.get("market_filter_observation")
        if market is not None:
            series = arguments.get("market_closes")
            require(series is not None, "P4_PAPER_MARKET_INPUT_REQUIRED")
            for row in market["closes"]:
                require(
                    float(series.loc[pd.Timestamp(row["session"])]) == float(row["close"]),
                    "P4_PAPER_FROZEN_MARKET_CHANGED",
                )
        frame = arguments["quotes"].loc[(slice(None), [pd.Timestamp(prior), pd.Timestamp(day)]), :]
        controls = sorted(
            (list(key), value)
            for key, value in arguments["eligibility"].items()
            if key[0] in {prior, day}
        )
        source = arguments.get("source_controls")
        source_rows = {}
        if source is not None:
            for code in source.instruments:
                rows = source.read_symbol(code)
                selected = [rows[source.offsets[session]] for session in (prior, day)]
                source_rows[code] = digest(source_value(selected))
        body = {
            "quotes": frame_pin(frame),
            "eligibility": controls,
            "source_row_pins": source_rows,
            "intent_id": intent["intent_id"],
        }
        if source is not None and hasattr(source, "action_validation_input"):
            body["action_validation_calendar"] = source.action_validation_input
        pins[day] = digest(body)
    return pins


def frozen_native_decisions(native_arguments, intents, *, mark_only_sessions=frozenset()):
    """Translate retained intents to the existing native score and eligibility inputs."""
    import pandas as pd

    calendar = native_arguments["calendar"]
    rows = []
    eligibility = dict(native_arguments["eligibility"])
    for intent in intents:
        execution = intent["execution_session"]
        prior = calendar[calendar.index(execution) - 1]
        for row in intent["predictions"]:
            rows.append((pd.Timestamp(prior), row["instrument"], float(row["score"])))
            key = (prior, row["instrument"])
            if row["state"] != "ELIGIBLE" and key in eligibility:
                eligibility[key] = {**eligibility[key], "eligible": False}
    scores = (
        pd.DataFrame(rows, columns=["datetime", "instrument", "score"])
        .set_index(["datetime", "instrument"])["score"]
        .sort_index()
    )
    return {**native_arguments, "scores": scores, "eligibility": eligibility,
            "mark_only_sessions": mark_only_sessions}


def settle_account(
    root: Path,
    *,
    native_arguments: dict[str, Any],
    market_observed_at: str,
    native_runner: Any = None,
    now: datetime | None = None,
    paired_seal_ids: dict[str, str] | None = None,
    paired_input_pins: Any = None,
) -> dict[str, Any]:
    """Settle cumulative real sessions with one continuous shared native account.

    native_arguments uses run_p3_portfolio's normal keywords, excluding policy,
    scores and output. It must include every session from the actual account
    start through the newest closed session, with immutable prior quote bytes.
    """
    now = now or clock_now()
    root = Path(root).resolve()
    observed = timestamp(market_observed_at)
    require(now.tzinfo is not None and observed <= now, "P3_PAPER_MARKET_OBSERVATION_CLOCK")
    with _transaction(root) as connection:
        state = _state(connection)
        config = _configuration(connection, state)
        calendar = _account_calendar(connection, config, state)
        context = config.get("paired_research")
        require(
            (context is None and paired_seal_ids is None and paired_input_pins is None)
            or (context is not None and paired_seal_ids is not None and callable(paired_input_pins)),
            "P3_PAIRED_SETTLEMENT_REQUIRES_JOINT_INPUTS",
        )
        days = native_arguments["execution_sessions"]
        require(bool(days) and days == sorted(set(days)), "P3_PAPER_EXECUTION_SESSIONS")
        require(days[0] == state.get("start_session"), "P3_PAPER_START_CANNOT_RESET")
        require(native_arguments["calendar"] == calendar, "P3_PAPER_CALENDAR_BINDING")
        require(
            digest(native_arguments["contract"].descriptor())
            == digest(config["execution_contract"]),
            "P3_PAPER_CONTRACT_BINDING",
        )
        require(observed >= session_time(days[-1], 15), "P3_PAPER_DATA_AFTER_SESSION_CLOSE")
        require(
            days[: len(state["completed_sessions"])] == state["completed_sessions"],
            "P3_PAPER_CONTINUOUS_PREFIX",
        )
        accepted = [_intent(connection, day, state) for day in days]
        if context is not None:
            begin = calendar.index(days[0])
            require(
                state.get("operational_block") is None
                and days == calendar[begin:begin + len(days)] and set(paired_seal_ids) == set(days)
                and all(intent is not None and intent.get("joint_seal_sha256") == paired_seal_ids[day]
                        for day, intent in zip(days, accepted, strict=True)),
                "P3_PAIRED_SETTLEMENT_OR_RECONCILIATION",
            )
        intents = [intent for intent in accepted if intent is not None]
        mark_only = frozenset(
            day for day, intent in zip(days, accepted, strict=True) if intent is None
        )
        require(
            all(
                timestamp(intent["frozen_at"]) < session_time(day, 9, 30)
                for intent, day in zip(accepted, days, strict=True)
                if intent is not None
            ),
            "P3_PAPER_INTENT_BEFORE_OPEN",
        )
        bindings = [
            intent
            if intent is not None
            else {"execution_session": day,
                  "intent_id": digest([config["account_id"], day, "MARK_ONLY"])}
            for day, intent in zip(days, accepted, strict=True)
        ]
        pins = (paired_input_pins or _frozen_inputs)(native_arguments, bindings)
        if context is not None:
            require(set(pins) == set(days) and all(re.fullmatch(r"[0-9a-f]{64}", value) for value in pins.values()),
                    "P3_PAIRED_INPUT_PINS")
        for day in state["completed_sessions"]:
            require(
                _document(connection, "input", day)["input_id"] == pins[day],
                "P3_PAPER_COMMITTED_INPUT_CHANGED",
            )
        if days == state["completed_sessions"]:
            return _publish(root, connection, state)
        arguments = frozen_native_decisions(native_arguments, intents, mark_only_sessions=mark_only)
        output = Path(root) / "native" / (days[-1] + "-" + uuid4().hex)
        if native_runner is None:
            from qtrade.research.personal_p3_strategy import run_p3_portfolio

            native_runner = run_p3_portfolio
        connection.execute("SAVEPOINT native_settlement")
        try:
            result = native_runner(policy=_policy(config), output=output, **arguments)
            require(
                result.get("cash_shares_nav_cost_turnover_reconciled") is True,
                "P3_PAPER_NATIVE_RECONCILIATION",
            )
            checkpoint = _native_documents(output)
            require(
                [row["session"] for row in checkpoint["positions"]] == days,
                "P3_PAPER_COMPLETE_NATIVE_CLOSES",
            )
            require(
                all(row["session"] not in mark_only for row in checkpoint["orders"]),
                "P3_PAPER_NO_RETROACTIVE_ORDERS",
            )
            native_checkpoint_id = digest(checkpoint)
            checkpoint_id = native_checkpoint_id
            if state["checkpoint"] is not None:
                prior = state["checkpoint"]
                last = state["completed_sessions"][-1]
                guards = _regulatory_prefix_guards(connection, prior, checkpoint, days,
                                                   calendar,
                                                   arguments.get("regulatory_evidence"), paired=context is not None)
                _check_prefix(prior, checkpoint, last, guards)
                if guards is not None:
                    for key in ("orders", "decisions"):
                        checkpoint[key] = prior[key] + [row for row in checkpoint[key]
                                                       if row["session"] > last]
                    checkpoint_id = digest(checkpoint)
            for day in days:
                _put_document(connection, "input", day, {"input_id": pins[day]})
            receipt = {
                "execution_sessions": days,
                "market_observed_at": observed.isoformat(),
                "ledger_calculated_at": now.isoformat(),
                "checkpoint_id": checkpoint_id,
                "input_ids": pins,
                "native_output_relative": output.relative_to(root).as_posix(),
                "native_file_pins": {
                    name: sha256((output / name).read_bytes()).hexdigest() for name in NATIVE_FILES
                },
            }
            if native_checkpoint_id != checkpoint_id:
                receipt["native_checkpoint_id"] = native_checkpoint_id
            if context is not None:
                receipt["paired_calendar"] = calendar
            _put_document(connection, "settlement", days[-1], receipt)
            state.update(
                checkpoint=checkpoint,
                checkpoint_id=checkpoint_id,
                completed_sessions=days,
                updated_at=now.isoformat(),
                latest_valid_market_session=days[-1],
                valuation_uncertain=False,
                operational_block=None,
                mark_only_sessions=sorted(mark_only),
            )
            connection.execute("RELEASE native_settlement")
        except Exception as error:
            connection.execute("ROLLBACK TO native_settlement")
            connection.execute("RELEASE native_settlement")
            # Native work is isolated. Preserve the last confirmed holdings/cash
            # and flag current valuation uncertainty instead of publishing zeros.
            reason = str(error)
            public_reason = reason if re.fullmatch(r"[A-Z0-9_]+", reason) else type(error).__name__
            state.update(
                updated_at=now.isoformat(),
                valuation_uncertain=bool(
                    state["checkpoint"] and state["checkpoint"]["positions"][-1]["holdings"]
                ),
                operational_block={
                    "state": "SETTLEMENT_REQUIRES_RECONCILIATION",
                    "error_type": type(error).__name__,
                    "reason": public_reason,
                    "session": days[-1],
                },
            )
            _save(connection, state)
            return _publish(root, connection, state)
        _save(connection, state)
        return _publish(root, connection, state)


def settle_request(root: Path, request: dict[str, Any]) -> dict[str, Any]:
    """CLI bridge to the shared native request loader, using frozen PAPER scores."""
    from qtrade.research.personal_p3_execution import load_native_request

    require(
        request["schema_version"] == "qtrade.personal-p3-paper-settlement-request.v1",
        "P3_PAPER_REQUEST_SCHEMA",
    )
    native_request = request["native_request"]
    if native_request.get("kind") == "DAILY_FORWARD_RAW":
        arguments = _forward_native_request(root, native_request, request["market_observed_at"])
    else:
        arguments = load_native_request(native_request)
        arguments.pop("scores", None)
        arguments.pop("_source_reuse_receipt", None)
        arguments["contract"] = make_execution_contract(
            arguments["contract"].descriptor(), policy=_policy(account_config(root))
        )
    return settle_account(
        root, native_arguments=arguments, market_observed_at=request["market_observed_at"]
    )


def export_snapshot(root: Path, destination: Path) -> dict[str, Any]:
    """Portable SQLite backup, preserving real clocks and every account identity."""
    _live_false()
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    require(not (destination / "account.sqlite3").exists(), "P3_PAPER_EXPORT_MUST_BE_NEW")
    with (
        sqlite3.connect(Path(root) / "account.sqlite3") as source,
        sqlite3.connect(destination / "account.sqlite3") as target,
    ):
        source.backup(target)
    with _transaction(destination) as connection:
        config = _configuration(connection)
        (destination / "calendar.json").write_text(_json(config["calendar"]), encoding="utf-8")
        (destination / "config.json").write_text(_json(config), encoding="utf-8")
        (destination / "intents").mkdir(exist_ok=True)
        for day, raw in connection.execute("SELECT key,body FROM documents WHERE kind='intent'"):
            (destination / "intents" / (day + ".json")).write_text(raw, encoding="utf-8")
        for kind, key, raw in connection.execute(
            "SELECT kind,key,body FROM documents WHERE kind IN ('amendment','amended-intent')"
        ):
            folder = destination / kind
            folder.mkdir(exist_ok=True)
            (folder / (key + ".json")).write_text(raw, encoding="utf-8")
        result = _publish(destination, connection, _state(connection))
    return result
