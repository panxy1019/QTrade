"""Read-only status of the single daily-data publisher; never a research selector."""

from __future__ import annotations

import json
import math
import os
import re
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Response

router = APIRouter(prefix="/data-service")
PUBLIC_ROOT_ENV = "QTRADE_UNIFIED_DAILY_PUBLIC_ROOT"
LIMIT = 4_000_000
CALENDAR_BOUNDARY_STATES = {"WAITING_CALENDAR_VERSION", "WAITING_RETIRED_POLICY_VERSION"}
STATES = {"INITIALIZING", "WAITING", "RUNNING", "RETRY_WAIT", "BLOCKED", "STOPPED",
          "WAITING_VENDOR", "WAITING_SOURCE", "WAITING_DAILY_BUDGET",
          "BLOCKED_PROVIDER_OR_TRANSPORT_STOP", *CALENDAR_BOUNDARY_STATES}
AUTHORITY = {"mode": "data_only", "live_trading_enabled": False,
             "historical_pit_certified": False, "external_order_transmission": False,
             "paper_authority": False}


def _clock(value: Any, now: datetime) -> datetime:
    if not isinstance(value, str):
        raise ValueError("INVALID_CLOCK")
    result = datetime.fromisoformat(value)
    if result.tzinfo is None or result > now:
        raise ValueError("INVALID_CLOCK")
    return result


def _day(value: Any, *, optional: bool = False) -> None:
    if value is None and optional:
        return
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("INVALID_DAY")


def _count(value: Any) -> None:
    if type(value) is not int or not 0 <= value <= 100_000_000:
        raise ValueError("INVALID_COUNT")


def _hash(value: Any) -> None:
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("INVALID_HASH")


def _session_quality(value: Any, universe_count: int, data_end: str) -> dict[str, Any] | None:
    if value is None:
        return None
    classification = "FULL_REQUEST_COVERAGE_WITH_EXPLICIT_DAY_LOCAL_EXCLUSIONS"
    if (not isinstance(value, dict) or value.get("passed") is not True
            or value.get("classification") != classification
            or value.get("target_day", data_end) != data_end):
        raise ValueError("INVALID_SESSION_QUALITY")
    keys = ("candidate_count", "source_status_observed_count", "suspended_count",
            "price_pair_or_confirmed_suspension_count")
    result = {key: value[key] for key in keys}
    for count in result.values():
        _count(count)
    candidates = result["candidate_count"]
    observed, resolved = (result[key] for key in ("source_status_observed_count",
                         "price_pair_or_confirmed_suspension_count"))
    if not (0 < candidates <= universe_count and observed <= candidates and resolved <= candidates
            and result["suspended_count"] <= min(observed, resolved)):
        raise ValueError("INVALID_SESSION_COUNTS")
    for key in ("source_status_observation_fraction", "price_pair_or_suspension_fraction",
                "minimum_fraction"):
        rate = value[key]
        if type(rate) not in (float, int) or not math.isfinite(rate) or not 0 <= rate <= 1:
            raise ValueError("INVALID_SESSION_RATE")
        result[key] = rate
    if (result["minimum_fraction"] != 0.99
            or min(result["source_status_observation_fraction"],
                   result["price_pair_or_suspension_fraction"]) < 0.99
            or not math.isclose(result["source_status_observation_fraction"],
                                observed / candidates, rel_tol=0, abs_tol=1e-12)
            or not math.isclose(result["price_pair_or_suspension_fraction"],
                                resolved / candidates, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("INCONSISTENT_SESSION_RATE")
    for key, count in (("missing_status", observed), ("missing_price_basis", resolved)):
        symbols = value[key + "_symbols"]
        if (not isinstance(symbols, list) or any(not isinstance(s, str) for s in symbols)
                or len(set(symbols)) != len(symbols) or len(symbols) != candidates - count):
            raise ValueError("INCONSISTENT_SESSION_EXCLUSIONS")
        result[key + "_count"] = len(symbols)
    return {**result, "passed": True, "classification": classification}


def _validate(value: dict[str, Any], name: str, now: datetime) -> dict[str, Any]:
    if value.get("schema_version") != f"qtrade.unified-daily.{name}.v1":
        raise ValueError("INVALID_SCHEMA")
    if any(type(value.get(key)) is not type(expected) or value.get(key) != expected
           for key, expected in AUTHORITY.items()):
        raise ValueError("INVALID_AUTHORITY")
    if name == "health":
        if value.get("service") != "unified-stock-daily" or value.get("state") not in STATES:
            raise ValueError("INVALID_SERVICE_STATE")
        _clock(value["generated_at"], now)
        _clock(value["heartbeat_at"], now)
        _count(value["heartbeat_ttl_seconds"])
        if not 1 <= value["heartbeat_ttl_seconds"] <= 3600:
            raise ValueError("INVALID_TTL")
        _day(value["target_day"], optional=True)
        _day(value["last_qualified_day"], optional=True)
        _day(value["expected_complete_day"], optional=value["state"] in CALENDAR_BOUNDARY_STATES)
        for key in ("attempt_total", "consecutive_failures", "target_attempts"):
            _count(value[key])
        keys = ("state", "generated_at", "heartbeat_at", "heartbeat_ttl_seconds", "target_day",
                "last_qualified_day", "current_version_id", "attempt_total", "consecutive_failures",
                "target_attempts", "qualification", "retry_not_before", "expected_complete_day")
        result: dict[str, Any] = {key: value.get(key) for key in keys}
        progress = value.get("progress", {})
        if not isinstance(progress, dict):
            raise ValueError("INVALID_PROGRESS")
        result["progress"] = {key: progress[key] for key in ("completed", "total", "failed",
                              "planned_stock_count", "directory_stock_count", "benchmark_count")
                              if key in progress}
        for count in result["progress"].values():
            _count(count)
        if "completed" in progress and "total" in progress and progress["completed"] > progress[
            "total"
        ]:
            raise ValueError("INVALID_PROGRESS_COUNTS")
        if progress.get("phase") is not None and not isinstance(progress["phase"], str):
            raise ValueError("INVALID_PROGRESS_PHASE")
        result["progress"]["phase"] = progress.get("phase")
        _day(value.get("progress_target_day"), optional=True)
        result["progress_target_day"] = value.get("progress_target_day")
        error = value.get("last_error")
        if error is not None:
            if not isinstance(error, dict) or not isinstance(error.get("code"), str):
                raise ValueError("INVALID_ERROR")
            _clock(error["at"], now)
        result["last_error"] = {key: error[key] for key in ("code", "at")} if error else None
        return result
    if name == "current":
        _day(value["data_end"])
        _clock(value["qualified_at"], now)
        _count(value["universe_count"])
        if not value["universe_count"]:
            raise ValueError("EMPTY_UNIVERSE")
        for key in ("manifest_sha256", "acceptance_sha256", "contract_sha256", "catalog_sha256"):
            _hash(value[key])
        if not isinstance(value["version_id"], str) or not value["version_id"]:
            raise ValueError("INVALID_VERSION")
        result = {key: value[key] for key in ("version_id", "data_end", "qualified_at",
                "universe_count", "manifest_sha256", "acceptance_sha256", "contract_sha256",
                "catalog_sha256")}
        counts = value.get("daily_counts", {})
        if not isinstance(counts, dict):
            raise ValueError("INVALID_DAILY_COUNTS")
        result["daily_counts"] = {key: counts[key] for key in (
            "candidates", "score_eligible", "buy_eligible", "sell_eligible") if key in counts}
        if "candidate" in counts:
            _count(counts["candidate"])
            if "candidates" in counts and counts["candidate"] != counts["candidates"]:
                raise ValueError("INCONSISTENT_CANDIDATE_COUNT")
            result["daily_counts"]["candidates"] = counts["candidate"]
        for count in result["daily_counts"].values():
            _count(count)
        result["current_session_quality"] = _session_quality(
            value.get("current_session_quality"), value["universe_count"], value["data_end"])
        if result["current_session_quality"] and "candidates" in result["daily_counts"] and (
            result["current_session_quality"]["candidate_count"]
            != result["daily_counts"]["candidates"]
        ):
            raise ValueError("SESSION_CANDIDATE_COUNT_MISMATCH")
        return result
    _count(value["universe_count"])
    if not value["universe_count"]:
        raise ValueError("EMPTY_UNIVERSE")
    _hash(value["members_sha256"])
    if value.get("generated_at") is not None:
        _clock(value["generated_at"], now)
    if not isinstance(value["sources"], list):
        raise ValueError("INVALID_SOURCES")
    sources = []
    for source in value["sources"]:
        if not isinstance(source, dict) or not isinstance(source.get("id"), str):
            raise ValueError("INVALID_SOURCE")
        _count(source["count"])
        sources.append({"id": source["id"], "count": source["count"]})
    for key in ("directory_count", "planned_count"):
        if value.get(key) is not None:
            _count(value[key])
    result = {key: value.get(key) for key in ("universe_count", "directory_count", "planned_count",
            "sources", "qualification", "generated_at", "version_id", "data_end",
            "members_sha256", "legacy_prices_imported")}
    return {**result, "sources": sources}


def progress_view(health: dict[str, Any] | None) -> dict[str, Any]:
    """A current target does not date progress inherited from an earlier day."""
    health = health or {}
    target, reported = health.get("target_day"), health.get("progress_target_day")
    progress = health.get("progress", {})
    bound = bool(target and reported == target)
    return {"target_day": target, "reported_day": reported,
            "binding": "CURRENT_TARGET" if bound else "OTHER_DAY" if reported else "UNBOUND",
            "current": progress if bound else None,
            "last_reported": health.get("progress_last_reported", progress),
            "last_reported_day": health.get("progress_last_reported_day", reported)}


def _checkpoint_progress(root: Path, health: dict[str, Any] | None, now: datetime) -> None:
    """Read dated physical-commit counts from the existing single-writer checkpoint."""
    if (not health or not health["target_day"]
            or health["progress_target_day"] == health["target_day"]):
        return
    path = root.parent / "schedule" / "state.json"
    try:
        if path.resolve() != path or not path.is_file():
            return
        with path.open("rb") as stream:
            raw = stream.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError("FILE_TOO_LARGE")
        state = json.loads(raw)
        if state["schema_version"] != "qtrade.unified-daily.schedule.v1":
            raise ValueError("INVALID_SCHEDULE_SCHEMA")
        _clock(state["last_observed_at"], now)
        target = health["target_day"]
        checkpoint = state["targets"][target]["symbol_checkpoint"]
        _day(checkpoint["target_day"])
        if checkpoint["target_day"] != target:
            raise ValueError("CHECKPOINT_TARGET_MISMATCH")
        for key in ("dataset_id", "contract_sha256", "receipts_sha256"):
            _hash(checkpoint[key])
        for key in ("completed", "total"):
            _count(checkpoint[key])
        if not 0 <= checkpoint["completed"] <= checkpoint["total"] or not checkpoint["total"]:
            raise ValueError("INVALID_CHECKPOINT_COUNTS")
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return
    health["progress_last_reported"] = health["progress"]
    health["progress_last_reported_day"] = health["progress_target_day"]
    health["progress"] = {"completed": checkpoint["completed"], "total": checkpoint["total"],
                          "phase": None}
    health["progress_target_day"] = checkpoint["target_day"]
    health["progress_source"] = "SCHEDULE_SYMBOL_CHECKPOINT"
    health["progress_source_sha256"] = sha256(raw).hexdigest()


def _load(root: Path, name: str, now: datetime) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    try:
        path = root / f"{name}.json"
        if path.resolve().parent != root or not path.is_file():
            raise FileNotFoundError
        with path.open("rb") as stream:
            raw = stream.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError("FILE_TOO_LARGE")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("INVALID_OBJECT")
        result = _validate(value, name, now)
        return result, {"state": "AVAILABLE", "sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
    except FileNotFoundError:
        return None, {"state": "MISSING", "error_code": "FILE_MISSING"}
    except OSError:
        return None, {"state": "UNAVAILABLE", "error_code": "FILE_UNREADABLE"}
    except (ValueError, KeyError, TypeError, OverflowError):
        return None, {"state": "INVALID", "error_code": "INVALID_PUBLIC_DOCUMENT"}


def snapshot(root: Path | None, *, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    result: dict[str, Any] = {
        "schema_version": "qtrade.unified-daily-status.v1", "checked_at": now.isoformat(),
        "read_only": True, **AUTHORITY, "heartbeat": {"state": "UNKNOWN", "age_seconds": None,
        "ttl_seconds": None}, "data_state": "UNVERIFIED", "health": None, "current": None,
        "catalog": None, "files": {}, "issues": [], "progress_view": progress_view(None),
    }
    if root is None or not root.is_absolute():
        result["issues"] = ["PUBLIC_ROOT_UNCONFIGURED"]
        return result
    root = root.resolve()
    for name in ("health", "current", "catalog"):
        result[name], result["files"][name] = _load(root, name, now)
        if result[name] is None:
            result["issues"].append(f"{name.upper()}_{result['files'][name]['state']}")
    health, current, catalog = (result[name] for name in ("health", "current", "catalog"))
    _checkpoint_progress(root, health, now)
    result["progress_view"] = progress_view(health)
    if health:
        age = (now - _clock(health["heartbeat_at"], now)).total_seconds()
        ttl = health["heartbeat_ttl_seconds"]
        result["heartbeat"] = {"state": "FRESH" if age <= ttl else "STALE",
                               "age_seconds": age, "ttl_seconds": ttl}
    if current and catalog:
        if current["catalog_sha256"] != result["files"]["catalog"]["sha256"] or (
            current["universe_count"] != catalog["universe_count"]
            or current["version_id"] != catalog["version_id"]
            or current["data_end"] != catalog["data_end"]
        ):
            result["issues"].append("CURRENT_CATALOG_MISMATCH")
        elif not health or health["current_version_id"] != current["version_id"] or (
            health["last_qualified_day"] != current["data_end"]
        ):
            result["issues"].append("CURRENT_HEALTH_MISMATCH")
        elif health["expected_complete_day"] is None:
            result["data_state"] = "CALENDAR_UNAVAILABLE"
        elif current["data_end"] > health["expected_complete_day"]:
            result["issues"].append("CURRENT_AHEAD_OF_CALENDAR")
        else:
            result["data_state"] = "CURRENT" if current["data_end"] == health[
                "expected_complete_day"] else "BEHIND_TARGET"
    elif current is None and result["files"]["current"]["state"] == "MISSING":
        result["data_state"] = "NO_QUALIFIED_CURRENT"
    return result


@router.get("")
def status(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    configured = os.environ.get(PUBLIC_ROOT_ENV)
    return snapshot(Path(configured) if configured else None)
