"""Read-only P3 research and virtual-account views beside the retained personal API."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

MATRIX = {
    "M1": ("native9", "ridge"),
    "M2": ("alpha158", "ridge"),
    "M3": ("native9", "lightgbm"),
    "M4": ("alpha158", "lightgbm"),
}
DOWNLOADS = {
    "metrics.csv": "p3_metrics.csv",
    "daily.csv": "p3_daily.csv",
    "trades.csv": "p3_trades.csv",
}
CONTROL_ACCOUNT = "personal-p3-c0-signal-s0"
CANDIDATE_ACCOUNT = "personal-p4-m4-s1-ma60"
ACCOUNT_DOWNLOADS = {"daily.csv", "trades.csv", "signals.csv"}
SOURCE_WAIT_REASONS = {
    "DATA_FRESH_TARGET_DAY_ACCEPTANCE_PENDING",
    "P3_CURRENT_DAY_RAW_HFQ_OBSERVATIONS_PENDING",
    "UNIFIED_DAILY_ANONYMOUS_VENDOR_LOGIN_FAILED",
    "BlockingIOError",
}
METRIC_FIELDS = (
    "model_id", "policy_id", "evaluation_kind", "net_profit_cny", "net_return",
    "maximum_drawdown", "mean_stock_exposure", "transaction_fees_cny", "fills", "status",
)


def read_document(path: Path, maximum_bytes: int = 8 * 1024 * 1024) -> dict[str, Any] | None:
    if not path.exists():
        return None
    if not path.is_file() or path.is_symlink() or path.stat().st_size > maximum_bytes:
        raise ValueError("P3_PUBLIC_DOCUMENT_PATH_OR_SIZE")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("P3_PUBLIC_DOCUMENT_OBJECT")
    return value


def last_completed_coverage(daily_root: Path) -> dict[str, Any] | None:
    """Read the completed snapshot selected by the daily writer's current state."""
    try:
        state = read_document(daily_root / "state.json")
        if state is None:
            return None
        session, history = state.get("last_session"), state.get("history_files")
        if not isinstance(session, str) or date.fromisoformat(session).isoformat() != session:
            return None
        if not isinstance(history, dict) or not history:
            return None
        session_root = daily_root.resolve() / "snapshots" / session
        raw = next(iter(history.values()))
        if not isinstance(raw, str) or not Path(raw).is_absolute():
            return None
        path = Path(raw).resolve()
        snapshot = path.parent.parent
        if path.parent.name != "history" or snapshot.parent != session_root:
            return None
        manifest = read_document(snapshot / "manifest.json")
        if manifest is None or manifest.get("schema_version") != (
            "qtrade.personal-p3-forward-raw-inputs.v1"
        ):
            return None
        sessions = manifest.get("sessions")
        observed = manifest.get("actual_observed_symbols")
        expected = manifest.get("expected_symbols")
        observed_at = manifest.get("observed_at")
        if not isinstance(sessions, list) or not sessions or sessions[-1] != session:
            return None
        if type(observed) is not int or type(expected) is not int or not 0 <= observed <= expected:
            return None
        if expected == 0 or not isinstance(observed_at, str) or (
            datetime.fromisoformat(observed_at).utcoffset() is None
        ):
            return None
        return {
            "session": session,
            "actual_observed_symbols": observed,
            "expected_symbols": expected,
            "observed_at": observed_at,
        }
    except (OSError, ValueError, TypeError):
        return None


def daily_status(root: Path) -> dict[str, Any] | None:
    """Project the daily writer's public receipt without opening the account."""
    value = read_document(root / "daily/status.json")
    if value is None:
        return None
    if value.get("schema_version") != "qtrade.personal-p3-daily-status.v1":
        raise ValueError("P3_DAILY_STATUS_SCHEMA")
    for key in ("live_trading_enabled", "broker_orders_enabled", "online_auto_retraining"):
        if value.get(key) is not False:
            raise ValueError("P3_DAILY_CONTROL_FLAGS")
    observed_at = value.get("observed_at")
    if not isinstance(observed_at, str) or datetime.fromisoformat(observed_at).utcoffset() is None:
        raise ValueError("P3_DAILY_OBSERVED_AT")
    states = {
        "WAITING_REAL_CLOSE", "COLLECTING_ACTUAL_DAILY_DATA", "SESSION_COMPLETE",
        "ACCOUNT_RECONCILIATION_REQUIRED", "RETRYING_DATA_OR_ACCOUNT", "WAITING_SOURCE",
    }
    result = {
        "schema_version": value["schema_version"],
        "observed_at": observed_at,
        "state": value.get("state") if value.get("state") in states else "UNKNOWN",
    }
    reason = value.get("reason")
    if (
        result["state"] in {"WAITING_SOURCE", "RETRYING_DATA_OR_ACCOUNT"}
        and isinstance(reason, str) and reason in SOURCE_WAIT_REASONS
    ):
        result["reason"] = reason
    for key in ("last_source_session", "target_closed_session", "session", "next_session"):
        item = value.get(key)
        if item is not None and (
            not isinstance(item, str) or date.fromisoformat(item).isoformat() != item
        ):
            raise ValueError("P3_DAILY_SESSION")
        result[key] = item
    next_collection = value.get("next_collection_at")
    if next_collection is not None and (
        not isinstance(next_collection, str)
        or datetime.fromisoformat(next_collection).utcoffset() is None
    ):
        raise ValueError("P3_DAILY_NEXT_COLLECTION")
    result["next_collection_at"] = next_collection
    for key in ("attempted_symbols", "observed_symbols", "total_symbols"):
        if key in value:
            if type(value[key]) is not int or value[key] < 0:
                raise ValueError("P3_DAILY_SYMBOL_COUNT")
            result[key] = value[key]
    attempted = result.get("attempted_symbols")
    observed = result.get("observed_symbols")
    total = result.get("total_symbols")
    if (attempted is not None and total is not None and attempted > total) or (
        observed is not None and attempted is not None and observed > attempted
    ) or (observed is not None and total is not None and observed > total):
        raise ValueError("P3_DAILY_SYMBOL_COUNT_ORDER")
    completed = value.get("last_completed_coverage")
    if completed is None:
        result["last_completed_coverage"] = last_completed_coverage(root / "daily")
    else:
        if not isinstance(completed, dict):
            raise ValueError("P4_DAILY_COMPLETED_COVERAGE")
        session = completed.get("session")
        observed = completed.get("actual_observed_symbols")
        expected = completed.get("expected_symbols")
        observed_at = completed.get("observed_at")
        if (
            not isinstance(session, str) or date.fromisoformat(session).isoformat() != session
            or type(observed) is not int or type(expected) is not int
            or not 0 <= observed <= expected or expected == 0
            or not isinstance(observed_at, str)
            or datetime.fromisoformat(observed_at).utcoffset() is None
            or (result["last_source_session"] is not None
                and session > result["last_source_session"])
        ):
            raise ValueError("P4_DAILY_COMPLETED_COVERAGE")
        result["last_completed_coverage"] = {
            "session": session, "actual_observed_symbols": observed,
            "expected_symbols": expected, "observed_at": observed_at,
        }
    return result


def research_progress(root: Path) -> dict[str, Any]:
    progress = read_document(root / "initial-model-status.json") or {}
    jobs = progress.get("jobs", {})
    runs = []
    for name, (feature, algorithm) in MATRIX.items():
        job = jobs.get("train-" + name, {})
        result = read_document(root / "models" / name / "result.json")
        completed = result is not None and result.get("model_fit_count") == 1
        state = job.get("state", "WAITING")
        if completed:
            state = "COMPLETED"
        elif state == "COMPLETED":
            state = "OUTPUT_UNAVAILABLE"
        runs.append(
            {
                "model_id": name,
                "feature_set": feature,
                "algorithm": algorithm,
                "state": state,
                "fit_count": 1 if completed else 0,
                "started_at": job.get("started_at"),
                "completed_at": job.get("completed_at"),
                "failure_reason": "TRAIN_PROCESS_FAILED" if job.get("state") == "FAILED" else None,
            }
        )
    comparison = read_document(root / "research-view.json") or {}
    return {
        "stage": comparison.get("stage", progress.get("phase", "PREPARING")),
        "trained_model_count": sum(run["state"] == "COMPLETED" for run in runs),
        "fit_count": comparison.get("fit_count", sum(run["fit_count"] for run in runs)),
        "runs": runs,
        "metrics": comparison.get("metrics", []),
        "candidate_decision": comparison.get("candidate_decision"),
        "updated_at": comparison.get("updated_at", progress.get("updated_at")),
    }


def paper_status(root: Path, account_id: str) -> dict[str, Any] | None:
    if (root / "paper").resolve() != root / "paper":
        raise ValueError("P4_PAPER_ROOT_SYMLINK")
    paper = read_document(root / "paper/status.json")
    if paper is not None:
        if paper.get("schema_version") != "qtrade.personal-p3-paper-status.v1":
            raise ValueError("P3_PAPER_STATUS_SCHEMA")
        for key in ("live_trading_enabled", "broker_orders_enabled", "online_auto_retraining"):
            if paper.get(key) is not False:
                raise ValueError("P3_PAPER_CONTROL_FLAGS")
        default_id = CONTROL_ACCOUNT if account_id == CONTROL_ACCOUNT else None
        if paper.get("account_id", default_id) != account_id:
            raise ValueError("P4_PAPER_ACCOUNT_ID")
        for key in (
            "cash_cny", "nav_cny", "net_profit_cny", "net_return", "max_drawdown",
            "stock_exposure", "mean_stock_exposure", "transaction_fees_cny",
        ):
            value = paper.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError("P3_PAPER_NONFINITE_METRIC")
    return paper


def comparison_status(root: Path) -> dict[str, Any] | None:
    value = read_document(root / "comparison.json")
    if value is None:
        return None
    if value.get("schema_version") != "qtrade.personal-p4-comparison.v1" or value.get(
        "state"
    ) not in {"WAITING_COMMON_SESSIONS", "COMPLETED"}:
        raise ValueError("P4_COMPARISON_SCHEMA")
    count = value.get("common_sessions")
    if type(count) is not int or count < 0:
        raise ValueError("P4_COMPARISON_SESSIONS")
    result = {key: value.get(key) for key in (
        "schema_version", "state", "start_session", "end_session", "common_sessions",
        "initial_holdings_note",
    )}
    if not isinstance(result["initial_holdings_note"], str):
        raise ValueError("P4_COMPARISON_INITIAL_HOLDINGS")
    for key in ("start_session", "end_session"):
        item = result[key]
        if item is not None and (
            not isinstance(item, str) or date.fromisoformat(item).isoformat() != item
        ):
            raise ValueError("P4_COMPARISON_DATE")
    accounts = value.get("accounts")
    if not isinstance(accounts, list):
        raise ValueError("P4_COMPARISON_ACCOUNTS")
    result["accounts"] = []
    seen = set()
    for account in accounts:
        if not isinstance(account, dict) or account.get("account_id") not in {
            CONTROL_ACCOUNT, CANDIDATE_ACCOUNT,
        } or account["account_id"] in seen:
            raise ValueError("P4_COMPARISON_ACCOUNT_ID")
        seen.add(account["account_id"])
        row = {"account_id": account["account_id"]}
        for key in (
            "opening_nav_cny", "opening_stock_market_value_cny", "closing_nav_cny",
            "net_profit_cny", "net_return", "common_max_drawdown", "account_max_drawdown",
            "mean_stock_exposure", "transaction_fees_cny",
        ):
            item = account.get(key)
            if item is not None and (type(item) not in (int, float) or not math.isfinite(item)):
                raise ValueError("P4_COMPARISON_METRIC")
            row[key] = item
        result["accounts"].append(row)
    if value["state"] == "COMPLETED" and (
        count == 0 or seen != {CONTROL_ACCOUNT, CANDIDATE_ACCOUNT}
        or result["start_session"] is None or result["end_session"] is None
        or result["start_session"] > result["end_session"]
    ):
        raise ValueError("P4_COMPARISON_INCOMPLETE")
    return result


def p4_research_status(root: Path) -> dict[str, Any] | None:
    value = read_document(root / "research-view.json")
    if value is None:
        return None
    metrics = value.get("metrics", [])
    if not isinstance(metrics, list) or any(not isinstance(row, dict) for row in metrics):
        raise ValueError("P4_RESEARCH_METRICS")
    if not isinstance(value.get("stage", "PREPARING"), str) or (
        value.get("candidate_decision") is not None
        and not isinstance(value["candidate_decision"], str)
    ):
        raise ValueError("P4_RESEARCH_STATE")
    for row in metrics:
        for key in ("model_id", "policy_id", "evaluation_kind", "status"):
            if not isinstance(row.get(key), str):
                raise ValueError("P4_RESEARCH_METRIC_IDENTITY")
        for key in (
            "net_profit_cny", "net_return", "maximum_drawdown", "mean_stock_exposure",
            "transaction_fees_cny",
        ):
            item = row.get(key)
            if item is not None and (
                type(item) not in (int, float, str) or not math.isfinite(float(item))
            ):
                raise ValueError("P4_RESEARCH_NONFINITE_METRIC")
        fills = row.get("fills")
        if fills is not None and (type(fills) is not int or fills < 0):
            raise ValueError("P4_RESEARCH_FILLS")
    return {
        "stage": value.get("stage", "PREPARING"),
        "metrics": [{key: row.get(key) for key in METRIC_FIELDS} for row in metrics],
        "candidate_decision": value.get("candidate_decision"),
        "updated_at": value.get("updated_at"),
    }


def supplement_account_metrics(root: Path, accounts: list[dict[str, Any]]) -> None:
    """Use the published metrics and CSV receipt only for the same confirmed prefix."""
    value = read_document(root / "observation.json")
    if value is None or value.get("schema_version") != "qtrade.personal-p4-observation.v1":
        return
    if any(value.get(key) is not False for key in (
        "live_trading_enabled", "broker_orders_enabled", "online_auto_retraining",
    )) or not isinstance(value.get("accounts"), list):
        return
    for account in accounts:
        matches = [row for row in value["accounts"] if isinstance(row, dict)
                   and row.get("account_id") == account["account_id"]]
        if len(matches) != 1:
            continue
        summary = matches[0]
        config_id = account.get("account_config_id")
        count = account.get("completed_real_sessions")
        if (
            account["account_id"] not in {CONTROL_ACCOUNT, CANDIDATE_ACCOUNT}
            or not isinstance(config_id, str) or re.fullmatch(r"[a-f0-9]{64}", config_id) is None
            or summary.get("account_config_id") != config_id
            or type(count) is not int or count < 0
            or type(summary.get("completed_real_sessions")) is not int
            or summary["completed_real_sessions"] != count
            or "last_confirmed_session" not in summary
            or summary["last_confirmed_session"] != account.get("last_processed_session")
            or (count > 0 and not isinstance(account.get("last_processed_session"), str))
            or (count == 0 and summary["last_confirmed_session"] is not None)
        ):
            continue
        csv_rows = summary.get("csv_rows")
        csv_daily_rows = csv_rows.get("daily") if isinstance(csv_rows, dict) else None
        if type(csv_daily_rows) is int and csv_daily_rows == count:
            account["csv_through_session"] = summary["last_confirmed_session"]
        for key in ("transaction_fees_cny", "mean_stock_exposure"):
            metric = summary.get(key)
            if account.get(key) is None and (metric is None or (
                type(metric) in (int, float) and math.isfinite(metric) and metric >= 0
            )):
                account[key] = metric


def public_status(root: Path, p4_root: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    paper = paper_status(root, CONTROL_ACCOUNT)
    accounts = [{**paper, "account_id": CONTROL_ACCOUNT}] if paper is not None else []
    candidate_daily = comparison = p4_research = None
    if p4_root is not None:
        p4_root = p4_root.resolve()
        if p4_root == root:
            raise ValueError("P4_ACCOUNT_ROOT_ISOLATION")
        candidate = paper_status(p4_root, CANDIDATE_ACCOUNT)
        if candidate is not None:
            accounts.append({**candidate, "account_id": CANDIDATE_ACCOUNT})
        candidate_daily = daily_status(p4_root)
        comparison = comparison_status(p4_root)
        p4_research = p4_research_status(p4_root)
        supplement_account_metrics(p4_root, accounts)
    return {
        "schema_version": "qtrade.personal-p3-view.v1",
        "observed_at": datetime.now(UTC).isoformat(),
        "paper": paper,
        "accounts": accounts,
        "candidate_daily": candidate_daily,
        "comparison": comparison,
        "p4_research": p4_research,
        "daily": daily_status(root),
        "research": research_progress(root),
        "flags": {
            "live_trading_enabled": False,
            "broker_orders_enabled": False,
            "online_auto_retraining": False,
        },
    }


def install_routes(
    app: Any, root: Path, *, authorize: Callable[..., str], p4_root: Path | None = None,
) -> None:
    """Add bounded reads alongside the retained authentication and queue routes."""
    from fastapi import Depends, HTTPException
    from fastapi.responses import FileResponse, JSONResponse, Response

    root = root.resolve()
    account_roots = {CONTROL_ACCOUNT: root / "paper"}
    if p4_root is not None:
        p4_root = p4_root.resolve()
        if p4_root == root:
            raise ValueError("P4_ACCOUNT_ROOT_ISOLATION")
        account_roots[CONTROL_ACCOUNT] = p4_root / "control"
        account_roots[CANDIDATE_ACCOUNT] = p4_root / "paper"

    @app.get("/api/personal-p3/status", dependencies=[Depends(authorize)])
    def status():
        try:
            body = public_status(root, p4_root)
        except (OSError, ValueError, TypeError):
            raise HTTPException(status_code=503, detail="P3_STATUS_UNAVAILABLE") from None
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    @app.get("/api/personal-p3/accounts/{account_id}/{name}", dependencies=[Depends(authorize)])
    def account_download(account_id: str, name: str):
        if account_id not in account_roots or name not in ACCOUNT_DOWNLOADS:
            raise HTTPException(status_code=404, detail="P4_ACCOUNT_DOWNLOAD_UNKNOWN")
        account_root = account_roots[account_id]
        path = account_root / name
        if not path.is_file() or path.is_symlink() or path.resolve() != path:
            raise HTTPException(status_code=404, detail="P4_ACCOUNT_DOWNLOAD_NOT_READY")
        return Response(
            content=path.read_bytes(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": f'attachment; filename="{account_id}-{name}"',
            },
        )

    @app.get("/api/personal-p3/{name}", dependencies=[Depends(authorize)])
    def download(name: str):
        if name not in DOWNLOADS:
            raise HTTPException(status_code=404, detail="P3_DOWNLOAD_UNKNOWN")
        path = root / DOWNLOADS[name]
        if not path.is_file() or path.is_symlink():
            raise HTTPException(status_code=404, detail="P3_DOWNLOAD_NOT_READY")
        return FileResponse(
            path,
            media_type="text/csv; charset=utf-8",
            filename=path.name,
            headers={"Cache-Control": "no-store"},
        )

    # StaticFiles('/') is the retained app's catch-all. Keep these exact routes
    # ahead of it so an HTML fallback cannot masquerade as a JSON status or CSV.
    selected = [
        route
        for route in app.router.routes
        if getattr(route, "path", "").startswith("/api/personal-p3/")
    ]
    app.router.routes[:] = selected + [
        route for route in app.router.routes if route not in selected
    ]
