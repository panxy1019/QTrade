"""Consume shared real-close snapshots for the fixed P4 candidate account.

Reuse audit: P3 owns anonymous collection and immutable RAW/HFQ observations.
The P4 forward adapter owns saved Alpha158/LightGBM inference. The persistent
P3 PAPER adapter owns native execution, FIFO, fees and continuous risk state.
This consumer prepares its own cumulative RAW prefix and prospective intents.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import require
from qtrade.research.personal_forward_signals import calendar_sessions, session_time, timestamp
from qtrade.research.personal_p3_daily import _pin, _read, _safe_error, _write, last_closed
from qtrade.research.personal_p3_paper import (
    CANDIDATE_ACCOUNT_ID,
    forward_source_descriptor,
    freeze_intent,
    initialize,
    make_execution_contract,
    settle_request,
)
from qtrade.research.personal_p3_strategy import P3Policy, market_target
from qtrade.research.personal_p4_forward import archive_forward, prepare_bundle_features
from qtrade.research.personal_p4_observation import account_read_only, publish_observation
from qtrade.research.personal_source_observations import publish_once

SCHEMA = "qtrade.personal-p4-daily-config.v1"


def clock_now() -> datetime:
    return datetime.now(UTC)


def _pinned(reference: dict[str, Any]) -> Path:
    path = Path(reference["path"]).resolve()
    require(path.is_file() and not path.is_symlink(), "P4_DAILY_INPUT_PATH")
    require(sha256(path.read_bytes()).hexdigest() == reference["sha256"], "P4_DAILY_INPUT_PIN")
    return path


def load_config(path: Path) -> dict[str, Any]:
    config = _read(path)
    require(config["schema_version"] == SCHEMA, "P4_DAILY_CONFIG_SCHEMA")
    require(all(config.get(key) is False for key in (
        "live_trading_enabled", "broker_orders_enabled", "online_auto_retraining",
    )), "P4_DAILY_CONTROL_FLAGS")
    root = Path(config["p4_root"]).resolve()
    source = Path(config["source_daily_root"]).resolve()
    require(not root.is_relative_to(source) and not source.is_relative_to(root),
            "P4_DAILY_SOURCE_DISJOINT")
    require(Path(config["paper_root"]).resolve() == root / "paper", "P4_DAILY_ACCOUNT_ROOT")
    require(Path(config["runtime_root"]).resolve() == root / "daily", "P4_DAILY_RUNTIME_ROOT")
    config["sessions"] = calendar_sessions(_read(_pinned(config["calendar"])))
    config["parent_contract_value"] = _read(_pinned(config["parent_contract"]))
    _pinned(config["benchmark_result"])
    return config


def shared_bundle(source: Path, day: str) -> dict[str, Any]:
    """Select an actually published immutable source bundle for this close."""
    source = source.resolve()
    state = _read(source / "state.json")
    if state["last_session"] == day:
        sample = Path(next(iter(state["history_files"].values()))).resolve()
        folder = sample.parent.parent
        require(folder.is_relative_to(source / "snapshots" / day), "P4_SHARED_SNAPSHOT_PATH")
        path = folder / "bundle.json"
    else:
        choices = list((source / "snapshots" / day).glob("*/bundle.json"))
        require(bool(choices), "P4_SHARED_CLOSED_SNAPSHOT_UNAVAILABLE")
        path = max(choices, key=lambda item: timestamp(_read(item)["observed_at"]))
    bundle = _read(path)
    manifest = Path(bundle["root"]) / "manifest.json"
    require(_pin(manifest)["sha256"] == bundle["manifest_pin"], "P4_SHARED_MANIFEST_PIN")
    require(_read(manifest)["sessions"][-1] == day, "P4_SHARED_CLOSED_SESSION")
    require(session_time(day, 15) <= timestamp(bundle["observed_at"]) <= clock_now(),
            "P4_SHARED_OBSERVATION_CLOCK")
    return bundle


def market_history(config: dict[str, Any], day: str):
    """Append already captured ETF observations to the fixed bootstrap window."""
    import pandas as pd

    result_path = _pinned(config["benchmark_result"])
    result = _read(result_path)
    path = result_path.parent / "market-closes.parquet"
    require(_pin(path)["sha256"] == result["projection_sha256"][path.name],
            "P4_BENCHMARK_BOOTSTRAP_PIN")
    closes = pd.read_parquet(path)["close"]
    require(result["last_session"] <= day, "P4_BENCHMARK_BOOTSTRAP_FUTURE")
    available_at = result["completed_at"]
    used = {str(path): _pin(path)["sha256"], str(result_path): _pin(result_path)["sha256"]}
    source = Path(config["source_daily_root"])
    days = [session for session in config["sessions"] if result["last_session"] < session <= day]
    for session in days:
        observation_path = source / "collection" / session / "sh.510300.json"
        observation = _read(observation_path)
        require(observation.get("state") == "OBSERVED", "P4_BENCHMARK_CURRENT_UNKNOWN")
        raw = observation["observations"]["raw"]
        rows = [row for row in raw["rows"] if row["date"] == session]
        require(len(rows) == 1 and rows[0]["tradestatus"] == "1",
                "P4_BENCHMARK_CURRENT_ROW")
        closes.loc[pd.Timestamp(session)] = float(rows[0]["close"])
        available_at = max(available_at, observation["observed_at"], key=timestamp)
        used[str(observation_path)] = _pin(observation_path)["sha256"]
    closes = closes.sort_index()
    window = closes.loc[:pd.Timestamp(day)].tail(60)
    target = market_target(closes, day)
    observation = {
        "signal_session": day,
        "available_at": available_at,
        "target_entry_exposure": str(target),
        "closes": [{"session": str(index.date()), "close": float(value)}
                   for index, value in window.items()],
        "used_inputs": used,
    }
    return closes, observation


def _prepare_signal(config: dict[str, Any], bundle: dict[str, Any], day: str,
                    state: dict[str, Any]) -> dict[str, Any]:
    root = Path(config["runtime_root"])
    sessions = config["sessions"]
    following = sessions[sessions.index(day) + 1:]
    if not following or clock_now() >= session_time(following[0], 9, 30):
        return {"state": "WAITING_CURRENT_CLOSE", "reason": "CURRENT_SOURCE_INTENT_WINDOW_PASSED"}
    paper_root = Path(config["paper_root"])
    if (paper_root / "account.sqlite3").is_file():
        account = account_read_only(paper_root)
        existing = [intent for intent in account["intents"]
                    if intent["execution_session"] == following[0]]
        if existing:
            return {"state": "ALREADY_FROZEN", "intent_id": existing[0]["intent_id"],
                    "execution_session": following[0]}
    _, market = market_history(config, day)
    paths = state.setdefault("feature_preparations", {})
    if day in paths:
        feature_root = Path(paths[day])
        preparation = _read(feature_root / "preparation.json")
        require(preparation["source_data_pin"] == bundle["manifest_pin"],
                "P4_DAILY_PREPARED_SOURCE_CHANGED")
    else:
        feature_root = root / "features" / day / uuid4().hex
        preparation = prepare_bundle_features(bundle, day, feature_root)
        paths[day] = str(feature_root)
        _write(root / "state.json", state)
    ready_at = max(bundle["observed_at"], market["available_at"], key=timestamp)
    request = {
        "schema_version": "qtrade.personal-forward-signal.v1",
        "policy_id": "P4_M4_S1_MA60",
        "decision_session": following[0],
        "calendar": config["calendar"],
        "model": config["model"],
        "features": {"path": str(feature_root / "features.parquet"),
                     "sha256": preparation["files"]["features.parquet"],
                     "source_data_pin": bundle["manifest_pin"]},
        "candidates": {"path": str(feature_root / "candidates.json"),
                       "sha256": preparation["files"]["candidates.json"]},
        "source": {
            "data_root": bundle["root"], "data_pin": bundle["manifest_pin"],
            "last_expected_close": day, "ready_at": ready_at, "state": "READY/FRESH",
            "used_inputs": {**preparation["used_inputs"], **market["used_inputs"]},
        },
    }
    request_root = root / "signal-requests" / day
    request_root.mkdir(parents=True, exist_ok=True)
    request_path = request_root / (digest(request) + ".json")
    publish_once(request_path, request)
    signal = archive_forward(request, root / "signals")
    if signal.get("state") != "READY":
        return {"state": signal.get("state"), "reasons": signal.get("reasons")}
    if not (paper_root / "account.sqlite3").exists():
        policy = P3Policy("S1", market_filter=True)
        initialize(paper_root, calendar=sessions, signal=signal,
                   execution_contract=make_execution_contract(
                       config["parent_contract_value"], policy=policy),
                   account_id=CANDIDATE_ACCOUNT_ID, policy=policy)
    account = account_read_only(paper_root)
    if account["state"].get("operational_block"):
        return {"state": "SIGNAL_SAVED_ACCOUNT_RECONCILIATION_REQUIRED",
                "signal_run_id": signal["signal_run_id"]}
    decision = {key: value for key, value in signal.items() if key != "content_hash"}
    decision["market_filter_observation"] = market
    decision["content_hash"] = digest(decision)
    publish_once(request_root / (decision["content_hash"] + "-decision.json"), decision)
    intent = freeze_intent(paper_root, decision)
    return {"state": "FROZEN", "signal_run_id": signal["signal_run_id"],
            "intent_id": intent["intent_id"], "execution_session": intent["execution_session"]}


def _committed_source_root(config: dict[str, Any], account: dict[str, Any],
                           previous_root: str | None) -> Path:
    """Recover the RAW prefix using the source identity already committed in SQLite."""
    account_state = account["state"]
    last = account_state["completed_sessions"][-1]
    expected = account_state["checkpoint"]["summary"].get("source_controls_id")
    require(isinstance(expected, str) and len(expected) == 64, "P4_DAILY_COMMITTED_SOURCE_ID")
    snapshots = Path(config["runtime_root"]).resolve() / "snapshots" / last
    choices = [Path(previous_root).resolve() / "manifest.json"] if previous_root else []
    choices.extend(sorted(snapshots.glob("*/manifest.json")))
    for path in dict.fromkeys(choices):
        if (not path.is_file() or path.is_symlink()
                or path.resolve().parent.parent != snapshots):
            continue
        try:
            manifest = _read(path)
            matches = (manifest["sessions"][-1] == last
                       and digest(forward_source_descriptor(manifest)) == expected)
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
        if matches:
            return path.parent
    raise ValueError("PERSONAL_P4_DAILY_COMMITTED_SOURCE_UNAVAILABLE")


def candidate_source(config: dict[str, Any], bundle: dict[str, Any], day: str,
                     state: dict[str, Any], account: dict[str, Any]) -> dict[str, Any]:
    """Keep committed bars from the candidate prefix, append this captured close."""
    import pandas as pd

    from qtrade.research.combinatorial_data import _write_provider_calendars, _write_provider_symbol
    from qtrade.research.personal.source_controls import raw_quote_shard

    sessions = config["sessions"]
    first = account["state"]["start_session"]
    execution = [session for session in sessions if first <= session <= day]
    days = [sessions[sessions.index(first) - 1], *execution]
    output = Path(config["runtime_root"]) / "snapshots" / day / uuid4().hex
    output.mkdir(parents=True)
    original = _read(Path(bundle["root"]) / "manifest.json")
    previous_root = Path(state["native_source_root"]) if state.get("native_source_root") else None
    previous = _read(previous_root / "manifest.json") if previous_root else None
    provider = output / "raw-provider"
    _write_provider_calendars(
        provider, days, [session for session in sessions if session > day][:3])
    (provider / "instruments").mkdir()
    (provider / "instruments/all.txt").write_text(
        "".join(f"{code}\t{days[0]}\t{day}\n" for code in original["instruments"]),
        encoding="ascii")
    pins, files = {}, {}
    for code in original["instruments"]:
        source_path = Path(bundle["root"]) / original["daily_files"][code]
        require(_pin(source_path) == original["files"][original["daily_files"][code]],
                "P4_DAILY_RAW_SOURCE_PIN")
        current = pd.read_parquet(source_path)
        if previous:
            prior_path = previous_root / previous["daily_files"][code]
            require(_pin(prior_path) == previous["files"][previous["daily_files"][code]],
                    "P4_DAILY_COMMITTED_SOURCE_PIN")
            prior = pd.read_parquet(prior_path)
            current = pd.concat([
                prior.loc[prior["date"] < day], current.loc[current["date"] == day]])
        current = current.loc[current["date"].isin(days)].sort_values("date")
        require(current["date"].tolist() == days, "P4_DAILY_RAW_CONTINUOUS_PREFIX")
        name = f"daily/{code}.parquet"
        path = output / name
        path.parent.mkdir(exist_ok=True)
        current.to_parquet(path, index=False)
        pins[name], files[code] = _pin(path), name
        _write_provider_symbol(provider, code, raw_quote_shard(current.to_dict("records"), days))
    closes, market = market_history(config, day)
    market_path = output / "market-closes.parquet"
    closes.to_frame("close").to_parquet(market_path)
    market_reference = {"path": str(market_path), "sha256": _pin(market_path)["sha256"]}
    manifest = {
        **original, "sessions": days, "files": pins, "daily_files": files,
        "observed_at": bundle["observed_at"],
        "parent_source_manifest_sha256": bundle["manifest_pin"],
    }
    if config.get("corporate_actions") is not None:
        manifest["action_validation_calendar"] = {
            "market_closes": market_reference, "observer_calendar": config["calendar"],
            "history_source_pins": market["used_inputs"],
        }
    publish_once(output / "manifest.json", manifest)
    return {
        "schema_version": "qtrade.personal-p3-paper-settlement-request.v1",
        "market_observed_at": bundle["observed_at"],
        "native_request": {
            "kind": "DAILY_FORWARD_RAW", "source_root": str(output),
            "source_manifest": {
                "path": "manifest.json", "sha256": _pin(output / "manifest.json")["sha256"]},
            "provider_root": str(provider), "execution_sessions": execution,
            "market_closes": market_reference,
            **{key: config[key] for key in ("corporate_actions", "regulatory_risk")
               if key in config},
        },
    }


def tick(config: dict[str, Any]) -> dict[str, Any]:
    """Settle one real captured close and freeze the latest prospective signal."""
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    root = Path(config["runtime_root"])
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "state.json"
    state = _read(state_path) if state_path.exists() else {"processed_sessions": []}
    now = clock_now()
    public = {
        "schema_version": "qtrade.personal-p3-daily-status.v1",
        "observed_at": now.isoformat(), "state": "WAITING_REAL_CLOSE",
        "target_closed_session": last_closed(config["sessions"], now),
        "last_source_session": state.get("last_source_session"),
        "live_trading_enabled": False, "broker_orders_enabled": False,
        "online_auto_retraining": False, "model_fit_count": 0, "processor_fit_count": 0,
    }
    try:
        source_state = _read(Path(config["source_daily_root"]) / "state.json")
        day = source_state["last_session"]
        bundle = shared_bundle(Path(config["source_daily_root"]), day)
        paper_root = Path(config["paper_root"])
        if not (paper_root / "account.sqlite3").exists():
            policy = P3Policy("S1", market_filter=True)
            initialize(paper_root, calendar=config["sessions"], signal={"model": config["model"]},
                       execution_contract=make_execution_contract(
                           config["parent_contract_value"], policy=policy),
                       account_id=CANDIDATE_ACCOUNT_ID, policy=policy)
        if (paper_root / "account.sqlite3").exists():
            account = account_read_only(paper_root)
            start = account["state"].get("start_session")
            completed = account["state"]["completed_sessions"]
            if completed:
                state["native_source_root"] = str(_committed_source_root(
                    config, account, state.get("native_source_root")))
                state["processed_sessions"] = completed
            pending = [session for session in config["sessions"]
                       if start and start <= session <= day and session not in completed]
            if pending:
                settle_day = pending[0]
                actual = shared_bundle(Path(config["source_daily_root"]), settle_day)
                request = candidate_source(config, actual, settle_day, state, account)
                settled = settle_request(paper_root, request)
                if settled["operational_block"] is None:
                    state["native_source_root"] = request["native_request"]["source_root"]
                    state["processed_sessions"] = (
                        account_read_only(paper_root)["state"]["completed_sessions"])
                    _write(state_path, state)
                    public["state"] = "SESSION_COMPLETE"
                else:
                    public.update(state="ACCOUNT_RECONCILIATION_REQUIRED",
                                  account_block=settled["operational_block"])
        signal = _prepare_signal(config, bundle, day, state)
        state["last_source_session"] = day
        _write(state_path, state)
        observation = publish_observation(
            Path(config["p4_root"]), Path(config["control_paper_root"]), paper_root,
            history_files=bundle["history_files"], history_sessions=config["sessions"],
            as_of_session=day)
        manifest = _read(Path(bundle["root"]) / "manifest.json")
        following = [session for session in config["sessions"] if session > day]
        public.update(
            last_source_session=day, signal=signal,
            observed_symbols=manifest["actual_observed_symbols"],
            attempted_symbols=manifest["expected_symbols"],
            total_symbols=manifest["expected_symbols"],
            last_completed_coverage={
                "session": day,
                "actual_observed_symbols": manifest["actual_observed_symbols"],
                "expected_symbols": manifest["expected_symbols"],
                "observed_at": bundle["observed_at"],
            },
            next_collection_at=(
                session_time(following[0], 16, 30).isoformat() if following else None),
            next_session=following[0] if following else None,
            paper_completed_sessions=next(row["completed_real_sessions"]
                                          for row in observation["accounts"]
                                          if row["account_id"] == CANDIDATE_ACCOUNT_ID),
        )
    except Exception as error:
        public.update(state="RETRYING_DATA_OR_ACCOUNT", error_type=type(error).__name__,
                      reason=_safe_error(error))
    public["observed_at"] = clock_now().isoformat()
    _write(root / "status.json", public)
    return public
