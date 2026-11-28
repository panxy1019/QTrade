"""One real five-stock raw/HFQ signal capture, with a separately sealed identity.

Existing API/data Python 3.14 and BaoStock 0.9.3 only. Exactly one original
global lease/session, at most ten history calls, no metadata calls/pagination/
retry/owner/publisher. Each --metadata-ref is CODE=ABSOLUTE_PATH=PHYSICAL_SHA256
from an independently pinned same-day exact-code metadata receipt. Alternatively
--collect-metadata adds at most five exact-code queries in the SAME session.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import signal
import socket
from datetime import UTC, datetime, time
from pathlib import Path
from typing import Any

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import Calendar
from qtrade.research import dynamic_pool as pool
from qtrade.research import unified_daily_data as daily
from qtrade.research.qlib_core import forward_scope_data as scope_data
from qtrade.research.qlib_core.contract import inventory, plain_path, write_once
from qtrade.research.qlib_core.forward import _new_root
from scripts.collect_dynamic_pool import RecordedResult
from scripts.collect_pit_evidence import rows
from scripts.collect_qlib_core_forward_status import GLOBAL_LEASE, _error, _sdk
from scripts.extend_dynamic_pool import data_vendor_session


def _clock() -> datetime:
    return datetime.now(UTC)


def metadata_refs(values: list[str]) -> dict[str, dict[str, Any]]:
    result = {}
    for value in values:
        code, separator, remainder = value.partition("=")
        path, separator2, identity = remainder.rpartition("=")
        scope_data.require(
            bool(separator and separator2)
            and code not in result
            and re.fullmatch(r"[a-f0-9]{64}", identity) is not None,
            "EXPLICIT_METADATA_REFERENCE",
        )
        source = plain_path(Path(path))
        result[code] = {"path": str(source), "bytes": source.stat().st_size, "sha256": identity}
    return result


def _capture(vendor: Any, request: dict[str, str], path: Path, *, metadata: bool = False) -> None:
    started, diagnostics = _clock(), io.StringIO()
    response, partial, values, failure = None, [], [], None
    try:
        with contextlib.redirect_stdout(diagnostics):
            operation = "query_stock_basic" if metadata else "query_history_k_data_plus"
            response = getattr(vendor, operation)(**request)
            scope_data.require(
                isinstance(response.data, list)
                and len(response.data) <= (1 if metadata else 61)
                and len(response.data) < int(response.per_page_count),
                "FIRST_PAGE_INCOMPLETE_OR_OVERSIZED_NO_PAGINATION",
            )
            values = rows(RecordedResult(response, partial))
            expected_fields = (
                ["code", "code_name", "ipoDate", "outDate", "type", "status"]
                if metadata
                else pool.FIELDS.split(",")
            )
            scope_data.require(
                response.fields == expected_fields and not diagnostics.getvalue(),
                "ACTUAL_FIELDS_OR_TRANSPORT",
            )
            if metadata:
                scope_data.require(
                    len(values) == 1
                    and values[0].get("code") == request["code"]
                    and values[0].get("type") == "1",
                    "EXACT_CODE_METADATA_ROW_REQUIRED",
                )
    except Exception as caught:
        failure = caught
    observed = _clock()
    record = {
        "schema_version": "qtrade.dynamic-pool-source.v1",
        "source": "BaoStock " + ("query_stock_basic" if metadata else "query_history_k_data_plus"),
        "request": request,
        "fields": getattr(response, "fields", None),
        "rows": values,
        "decoded_partial_row_values": partial,
        "sdk_terminal_page_data": getattr(response, "data", None),
        "sdk_error_code": getattr(response, "error_code", None),
        "sdk_terminal_page_rows": len(response.data) if response is not None else None,
        "sdk_page_size": int(response.per_page_count) if response is not None else None,
        "query_started_at": started.isoformat(),
        "observed_at": observed.isoformat(),
        "system_available_at": observed.isoformat(),
        "historical_available_at": None,
        "historical_pit_certified": False,
        "raw_transport_bytes_captured": False,
        "body_complete": failure is None,
        "transport_diagnostics": diagnostics.getvalue(),
        "error": _error(failure) if failure else None,
        "vendor_sdk_version": "0.9.3",
    }
    write_once(path, record)
    if failure:
        raise failure


def collect_once(
    *,
    instruments: list[str],
    base_root: Path,
    metadata: dict[str, dict[str, Any]] | None,
    calendar_path: Path,
    source_revision: str,
    lease_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    scope_data.require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED"
    )
    scope_data._scope(instruments)
    scope_data.require(
        re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION"
    )
    base_root, calendar_path, lease_path = (
        plain_path(path) for path in (base_root, calendar_path, lease_path)
    )
    scope_data.require(
        lease_path == GLOBAL_LEASE.resolve()
        and lease_path.is_file()
        and lease_path.stat().st_nlink == 1,
        "ORIGINAL_EXISTING_GLOBAL_LEASE",
    )
    root = _new_root(output_root, (base_root, calendar_path, lease_path.parent))
    scope_data.require(
        not any(
            part.casefold()
            in {
                "qtrade",
                "qtrade-local",
                "qtrade-data-runtime",
                "qtrade-unified-daily",
                "lake",
                "provider",
                "versions",
                "paper",
                "accounts",
                "production",
                "active",
                "services",
            }
            for part in root.parts
        ),
        "INDEPENDENT_OUTPUT_ROOT",
    )
    root.mkdir()
    calls, metadata_calls, previous_timeout = 0, 0, socket.getdefaulttimeout()
    try:
        calendar, started = Calendar(calendar_path), _clock()
        scope_data.require(started.tzinfo is not None, "ACTUAL_AWARE_CLOCK")
        today = started.astimezone(SHANGHAI).date()
        scope_data.require(
            calendar.is_open(today) and started >= datetime.combine(today, time(16, 30), SHANGHAI),
            "ACTUAL_TODAY_COMPLETED_SESSION",
        )
        calendar_pin, lease_pin = daily.pin(calendar_path), daily.pin(lease_path)
        plan = None
        if metadata is not None:
            plan = scope_data.prepare_inputs(
                root=root,
                base_root=base_root,
                scope=instruments,
                metadata_refs=metadata,
                calendar=calendar,
                now=started,
                source_revision=source_revision,
            )
        vendor, sdk = _sdk()
        write_once(root / "sdk.json", sdk)
        socket.setdefaulttimeout(30)
        with data_vendor_session(vendor, root=root, lease_path=lease_path):
            if metadata is None:
                metadata = {}
                for code in instruments:
                    vendor_code = code[:2].lower() + "." + code[2:]
                    path = root / "metadata-captures" / (vendor_code + ".json")
                    path.parent.mkdir(exist_ok=True)
                    metadata_calls += 1
                    _capture(vendor, {"code": vendor_code}, path, metadata=True)
                    metadata[code] = {"path": str(path), **daily.pin(path)}
                plan = scope_data.prepare_inputs(
                    root=root,
                    base_root=base_root,
                    scope=instruments,
                    metadata_refs=metadata,
                    calendar=calendar,
                    now=_clock(),
                    source_revision=source_revision,
                )
            for vendor_code in plan["instruments"]:
                for kind, flag in (("raw", "3"), ("hfq", "1")):
                    current = _clock()
                    scope_data.require(
                        current >= started
                        and current.astimezone(SHANGHAI).date().isoformat()
                        == plan["signal_session"],
                        "ACTUAL_COLLECTION_DAY_CHANGED",
                    )
                    request = {
                        "code": vendor_code,
                        "fields": pool.FIELDS,
                        "start_date": plan["recent_sessions"][0],
                        "end_date": plan["signal_session"],
                        "frequency": "d",
                        "adjustflag": flag,
                    }
                    directory = root / "fresh" / vendor_code
                    directory.mkdir(parents=True, exist_ok=True)
                    write_once(
                        directory / (kind + ".request.json"),
                        {"request": request, "requested_at": current.isoformat()},
                    )
                    calls += 1
                    _capture(vendor, request, directory / (kind + ".json"))
        scope_data.require(
            daily.pin(calendar_path) == calendar_pin and daily.pin(lease_path) == lease_pin,
            "CALENDAR_OR_LEASE_CHANGED",
        )
        scope_data.require(
            all(daily.pin(Path(path))["sha256"] == pin for path, pin in sdk["files"].items()),
            "SDK_SOURCE_CHANGED",
        )
        write_once(
            root / "collection.json",
            {
                "history_calls_attempted": calls,
                "history_call_limit": 10,
                "metadata_calls_attempted": metadata_calls,
                "metadata_call_limit": 5,
                "login_session_count": 1,
                "pagination": 0,
                "retry": 0,
                "finished_at": _clock().isoformat(),
                "lease_path": str(lease_path),
                "lease_before": lease_pin,
                "lease_after": daily.pin(lease_path),
                "calendar_path": str(calendar_path),
                "calendar_pin": calendar_pin,
            },
        )
        receipt = scope_data.seal_source(root, now=_clock())
        scope_data.load_source(root, instruments, plan["training_data"], calendar, _clock())
        return {
            "state": "SCOPE_SIGNAL_ONLY_AVAILABLE",
            "root": str(root),
            "dataset_id": receipt["dataset_id"],
            "scope": instruments,
            "history_calls_attempted": calls,
            "qualification": receipt["qualification"],
            "metadata_calls_attempted": metadata_calls,
            "full_market_accepted": False,
            "future_session_accepted": False,
        }
    except Exception as caught:
        write_once(
            root / "failure.json",
            {
                "state": "FAILED_SCOPE_SIGNAL_RETAINED_REQUIRES_REVIEW",
                **_error(caught),
                "observed_at": _clock().isoformat(),
                "history_calls_attempted": calls,
                "metadata_calls_attempted": metadata_calls,
                "automatic_retry": False,
                "files": inventory(root),
                "full_market_accepted": False,
                "future_session_accepted": False,
            },
        )
        raise
    finally:
        socket.setdefaulttimeout(previous_timeout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instrument", action="append", required=True)
    parser.add_argument("--base-root", type=Path, required=True)
    metadata = parser.add_mutually_exclusive_group(required=True)
    metadata.add_argument("--metadata-ref", action="append")
    metadata.add_argument("--collect-metadata", action="store_true")
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--lease-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    def timeout(*_: Any) -> None:
        signal.alarm(5)
        raise TimeoutError("QLIB_CORE_SCOPE_DATA_SINGLE_PASS_DEADLINE")

    previous_handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(600)
    try:
        result = collect_once(
            instruments=args.instrument,
            base_root=args.base_root,
            metadata=None if args.collect_metadata else metadata_refs(args.metadata_ref),
            calendar_path=args.calendar,
            source_revision=args.source_revision,
            lease_path=args.lease_path,
            output_root=args.output_root,
        )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
