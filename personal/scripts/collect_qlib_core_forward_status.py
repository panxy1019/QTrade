"""Capture one real EOD status window for a new, explicit 1-5 stock scope.

Reuse audit: window_scope/rows/status_quality/verified_recent own the existing
decoded-status contract. data_vendor_session owns the original global data
lease and one anonymous login/logout. The old collector pass, worker lock,
queue, READY protocol and account lifecycle are not used. Run in the existing
API/data Python 3.14 + BaoStock 0.9.3 environment, with a NEW NFS output root.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata
import io
import json
import os
import re
import signal
import socket
import sys
from datetime import UTC, datetime, time
from pathlib import Path
from typing import Any

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_constraints import _pilot
from qtrade.research.pit_quality import status_quality
from qtrade.research.qlib_core.contract import inventory, plain_path, write_once
from qtrade.research.qlib_core.forward import _new_root
from qtrade.research.workflow import digest
from scripts.collect_dynamic_pool import RecordedResult
from scripts.collect_pit_evidence import FIELDS, rows
from scripts.collect_recent_status import verified_recent, window_scope
from scripts.extend_dynamic_pool import data_vendor_session

REPO = Path(__file__).resolve().parents[1]
GLOBAL_LEASE = Path("runtime/data/baostock-session.lock")
SCHEMA = "qtrade.qlib-core-independent-forward-status.v1"
SOURCES = (
    "scripts/collect_qlib_core_forward_status.py",
    "scripts/collect_recent_status.py",
    "scripts/collect_pit_evidence.py",
    "scripts/collect_dynamic_pool.py",
    "scripts/extend_dynamic_pool.py",
    "src/qtrade/research/dynamic_pool.py",
    "src/qtrade/research/unified_daily_data.py",
    "src/qtrade/research/pit_quality.py",
    "src/qtrade/research/forward_constraints.py",
    "src/qtrade/research/data_versions.py",
    "src/qtrade/research/workflow.py",
    "src/qtrade/market_data/akshare.py",
    "src/qtrade/monitoring/data_freshness.py",
    "src/qtrade/research/qlib_core/contract.py",
    "src/qtrade/research/qlib_core/forward.py",
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_CORE_FORWARD_STATUS_" + code)


def _clock() -> datetime:
    return datetime.now(UTC)


def _error(error: Exception) -> dict[str, str]:
    text = str(error)
    return {"error_type": type(error).__name__, "error_code":
            text if re.fullmatch(r"[A-Z_0-9]{1,120}", text) else type(error).__name__}


def _sdk() -> tuple[Any, dict[str, Any]]:
    require(sys.version_info[:2] == (3, 14), "EXISTING_API_DATA_PYTHON_314_REQUIRED")
    version = importlib.metadata.version("baostock")
    require(version == "0.9.3", "EXISTING_UNMODIFIED_BAOSTOCK_093_REQUIRED")
    vendor = importlib.import_module("baostock")
    package = plain_path(Path(vendor.__file__).parent)
    pins = {str(path): file_hash(plain_path(path)) for path in sorted(package.rglob("*.py"))}
    require(bool(pins), "SDK_PHYSICAL_SOURCE_PINS_REQUIRED")
    executable = Path(sys.executable).resolve()
    return vendor, {"version": version, "python": sys.version,
                    "python_executable": {"path": sys.executable, "resolved": str(executable),
                                          "sha256": file_hash(executable)}, "files": pins}


def _capture(vendor: Any, request: dict[str, str], path: Path) -> dict[str, Any]:
    started, diagnostics = _clock(), io.StringIO()
    response, values, partial, error = None, [], [], None
    try:
        with contextlib.redirect_stdout(diagnostics):
            response = vendor.query_history_k_data_plus(**request)
            # Reject a full/oversized first page BEFORE rows.next can send a
            # hidden pagination query. This three-day request needs <=3 rows.
            require(isinstance(response.data, list) and len(response.data) <= 3
                    and 0 <= len(response.data) < int(response.per_page_count),
                    "FIRST_PAGE_INCOMPLETE_OR_OVERSIZED_NO_PAGINATION")
            values = rows(RecordedResult(response, partial))
            require(response.fields == FIELDS.split(","), "ACTUAL_SDK_FIELDS_MISMATCH")
            require(not diagnostics.getvalue(), "SDK_TRANSPORT_DIAGNOSTICS_PRESENT")
    except Exception as caught:
        error = caught
    observed = _clock()
    record = {
        "source": "BaoStock query_history_k_data_plus", "request": request,
        "query_started_at": started.isoformat(), "observed_at": observed.isoformat(),
        "system_available_at": observed.isoformat(), "historical_available_at": None,
        "raw_transport_bytes_captured": False, "historical_pit_certified": False,
        "sdk_fields": getattr(response, "fields", None),
        "sdk_error_code": getattr(response, "error_code", None),
        "sdk_terminal_page_data": getattr(response, "data", None),
        "sdk_page_size": getattr(response, "per_page_count", None),
        "decoded_rows": values, "decoded_partial_row_values": partial,
        "transport_diagnostics": diagnostics.getvalue(), "body_complete": error is None,
        "error": _error(error) if error else None,
    }
    write_once(path, record)  # Preserve the actual response, including failures.
    if error:
        raise error
    return record


def collect_once(*, instruments: list[str], calendar_path: Path, source_revision: str,
                 lease_path: Path, output_root: Path) -> dict[str, Any]:
    """One login; <=5 history calls; no pagination, retry, READY or book operation."""
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    _pilot(instruments)
    require(instruments == sorted(instruments), "SORTED_PREDECLARED_SCOPE")
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    calendar_path, lease_path = plain_path(calendar_path), plain_path(lease_path)
    require(lease_path == GLOBAL_LEASE.resolve() and lease_path.is_file()
            and lease_path.stat().st_nlink == 1, "EXISTING_ORIGINAL_GLOBAL_DATA_LEASE_REQUIRED")
    calendar, started = Calendar(calendar_path), _clock()
    require(started.tzinfo is not None, "ACTUAL_AWARE_CLOCK")
    day = started.astimezone(SHANGHAI).date()
    require(calendar.is_open(day) and started >= datetime.combine(day, time(16, 30), SHANGHAI),
            "ACTUAL_TODAY_COMPLETED_SESSION_REQUIRED")
    dataset = {"stocks": [{"symbol": code[2:]} for code in instruments],
               "scope_policy": "EXPLICIT_NEW_MAIN_BOARD_NOT_AN_ACCOUNT_GRANT"}
    scope = window_scope(dataset, calendar, started)
    require(scope["end"] == str(day), "NO_HISTORY_OR_FUTURE_SESSION")
    root = _new_root(output_root, (calendar_path, lease_path.parent))
    require(not any(part.casefold() in {
        "qtrade", "qtrade-local", "qtrade-data-runtime", "qtrade-unified-daily", "lake",
        "provider", "versions", "paper", "accounts", "forward-paper", "production",
        "prod", "active", "services",
    } for part in root.parts), "INDEPENDENT_NONPRODUCTION_OUTPUT_REQUIRED")
    root.mkdir()
    for name in ("requests", "responses", "status"):
        (root / name).mkdir()
    request = {
        **AUTHORITY, "schema_version": SCHEMA, "instruments": list(instruments),
        "day": str(day), "scope": scope, "window_sha256": digest(scope),
        "started_at": started.isoformat(), "source_revision": source_revision,
        "calendar_path": str(calendar_path), "calendar_sha256": file_hash(calendar_path),
        "lease_path": str(lease_path), "lease_sha256_before": file_hash(lease_path),
        "sources": {name: file_hash(REPO / name) for name in SOURCES},
        "query_budget": {"history_calls": len(instruments), "login": 1, "logout": 1,
                         "pagination": 0, "retry": 0},
        "account_started": False, "automatic_retry": False,
    }
    write_once(root / "request.json", request)
    status_records, flag_checks, sdk, failure, calls = {}, {}, None, None, 0
    previous_timeout = socket.getdefaulttimeout()
    try:
        vendor, sdk = _sdk()
        write_once(root / "sdk.json", sdk)
        socket.setdefaulttimeout(30)
        with data_vendor_session(vendor, root=root, lease_path=lease_path):
            for code in instruments:
                before = _clock()
                require(before.tzinfo is not None and before >= started
                        and before.astimezone(SHANGHAI).date() == day, "ACTUAL_CAPTURE_DAY_CHANGED")
                query = {"code": ("sh." if code.startswith("SH") else "sz.") + code[2:],
                         "fields": FIELDS, "start_date": scope["start"], "end_date": scope["end"],
                         "frequency": "d", "adjustflag": "3"}
                write_once(root / "requests" / (code + ".json"),
                           {"request": query, "requested_at": before.isoformat()})
                calls += 1
                capture_path = root / "responses" / (code + ".json")
                captured = _capture(vendor, query, capture_path)
                observed = datetime.fromisoformat(captured["observed_at"])
                require(started <= datetime.fromisoformat(captured["query_started_at"])
                        <= observed <= _clock() and observed.astimezone(SHANGHAI).date() == day,
                        "ACTUAL_CAPTURE_CLOCK_INVALID")
                record = {
                    **AUTHORITY, "schema_version": "qtrade.recent-status-observation.v1",
                    "source": "BaoStock raw daily status backfill", "symbol": code[2:],
                    "window_sha256": digest(scope), "request": query,
                    **{key: captured[key] for key in (
                        "query_started_at", "sdk_fields", "sdk_error_code", "observed_at",
                        "system_available_at", "historical_available_at", "historical_pit_certified",
                        "raw_transport_bytes_captured")},
                    "rows": captured["decoded_rows"], "certified_at_decision": False,
                    "requested_days_complete": [row.get("date") for row in captured["decoded_rows"]]
                    == scope["expected_days"], "source_revision": source_revision,
                    "vendor_sdk_version": sdk["version"],
                    "collector_source": "scripts/collect_qlib_core_forward_status.py",
                    "collector_sources": request["sources"],
                    "capture_ref": {"path": str(capture_path), "sha256": file_hash(capture_path)},
                }
                record["quality"] = status_quality(record, code[2:], observed,
                                                   start=scope["start"], end=scope["end"])
                require(record["requested_days_complete"], "THREE_COMPLETED_SESSIONS_MISSING")
                path = root / "status" / (code + ".json")
                write_once(path, signed(record))
                verified_recent(path, scope, _clock())
                status_records[code] = {"path": str(path), "sha256": file_hash(path)}
                today = record["rows"][-1]
                flag_checks[code] = all(today.get(key) in {"0", "1"}
                                       for key in ("tradestatus", "isST"))
        finished = _clock()
        require(finished.tzinfo is not None and finished >= started
                and finished.astimezone(SHANGHAI).date() == day, "ACTUAL_CAPTURE_DAY_CHANGED")
        require(file_hash(calendar_path) == request["calendar_sha256"], "CALENDAR_CHANGED")
        require(all(file_hash(REPO / name) == pin for name, pin in request["sources"].items()),
                "COLLECTOR_SOURCE_CHANGED")
        require(all(file_hash(plain_path(Path(name))) == pin for name, pin in sdk["files"].items()),
                "SDK_SOURCE_CHANGED")
        require(file_hash(lease_path) == request["lease_sha256_before"], "GLOBAL_LEASE_BYTES_CHANGED")
    except Exception as caught:
        failure = _error(caught)
    finally:
        socket.setdefaulttimeout(previous_timeout)
    complete = failure is None and set(status_records) == set(instruments)
    body = {
        **request, "finished_at": _clock().isoformat(), "sdk": sdk, "error": failure,
        "state": "STATUS_INPUTS_ONLY_AVAILABLE" if complete and all(flag_checks.values())
        else "INCOMPLETE_STATUS_RETAINED_REQUIRES_REVIEW",
        "history_calls_attempted": calls, "status_records": status_records,
        "full_scope_reader_usable": complete, "same_day_flags_explicit": flag_checks,
        "lease_sha256_after": file_hash(lease_path) if lease_path.is_file() else None,
        "files": inventory(root),
        "accepted_data_ready": False, "constraints_complete": False,
        "future_session_accepted": False,
        "limitations": ["DECODED_SDK_OBSERVATIONS_NOT_WIRE_BYTES_OR_HISTORICAL_PIT",
                        "EXISTING_RAW_PRICE_ACTION_LIMIT_AND_PREVIOUS_VOLUME_GATES_STILL_REQUIRED",
                        "NO_READY_NO_OWNER_NO_OLD_ACCOUNT_OR_CURRENT_CHANGE_NO_RETRY"],
    }
    report = {**body, "report_id": digest(body)}
    write_once(root / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instrument", action="append", required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--lease-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    def timeout(*_: Any) -> None:
        signal.alarm(5)  # Also bound a stuck SDK logout while unwinding.
        raise TimeoutError("QLIB_CORE_FORWARD_STATUS_SINGLE_PASS_DEADLINE")

    previous_handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(240)
    try:
        result = collect_once(instruments=args.instrument, calendar_path=args.calendar,
                              source_revision=args.source_revision, lease_path=args.lease_path,
                              output_root=args.output_root)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
    print(json.dumps({key: result[key] for key in (
        "state", "day", "history_calls_attempted", "status_records", "error",
        "full_scope_reader_usable", "same_day_flags_explicit", "future_session_accepted",
    )}, sort_keys=True))
    raise SystemExit(0 if result["state"] == "STATUS_INPUTS_ONLY_AVAILABLE" else 2)


if __name__ == "__main__":
    main()
