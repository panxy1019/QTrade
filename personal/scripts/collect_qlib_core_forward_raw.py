"""Collect one actual closed day's raw baseline for an explicit new 1-5 stock scope.

Reuse audit: collect_batch owns bounded Sina transport/capture/parsing; the
UnifiedBatchStore and observed_session own physical verification and raw replay.
This wrapper only freezes the independent scope, actual day and create-only
output. It uses no master, queue/database, BaoStock login, owner or PAPER book.
Use a NEW NFS output directory. No historical day/clock override is supported.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import UTC, datetime, time
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_constraints import _pilot
from qtrade.research.qlib_core.contract import inventory, plain_path, write_once
from qtrade.research.qlib_core.forward import _new_root
from qtrade.research.workflow import digest
from scripts import collect_unified_data as collector
from scripts.qlib_forward_paper_adapter import observed_session
from scripts.unified_store import UnifiedBatchStore

REPO = Path(__file__).resolve().parents[1]
SCHEMA = "qtrade.qlib-core-independent-forward-raw.v1"
SOURCES = (
    "scripts/collect_qlib_core_forward_raw.py",
    "scripts/collect_unified_data.py",
    "scripts/unified_store.py",
    "scripts/qlib_forward_paper_adapter.py",
    "src/qtrade/market_data/sina_incremental.py",
    "src/qtrade/monitoring/data_freshness.py",
    "src/qtrade/research/qlib_core/forward.py",
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_CORE_FORWARD_RAW_" + code)


def _clock() -> datetime:
    return datetime.now(UTC)


def collect_once(
    *, instruments: list[str], calendar_path: Path, source_revision: str, output_root: Path
) -> dict[str, Any]:
    """One quote request plus one day-K request per stock, without retry or admission."""
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(
        os.environ.get("QTRADE_AKSHARE_NONCOMMERCIAL_ACK", "").lower() == "true",
        "NONCOMMERCIAL_ACK_REQUIRED",
    )
    _pilot(instruments)
    require(instruments == sorted(instruments), "SORTED_PREDECLARED_SCOPE")
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    calendar_path = plain_path(calendar_path)
    calendar_sha = file_hash(calendar_path)
    calendar = Calendar(calendar_path)
    started = _clock()
    require(started.tzinfo is not None, "ACTUAL_AWARE_CLOCK")
    day = started.astimezone(SHANGHAI).date()
    close_at = datetime.combine(day, time(15), SHANGHAI)
    require(calendar.is_open(day) and started >= close_at, "ACTUAL_TODAY_CLOSED_SESSION_REQUIRED")
    root = _new_root(output_root, (calendar_path,))
    require(
        not any(
            part.casefold() in {
                "qtrade", "qtrade-local", "qtrade-data-runtime", "qtrade-unified-daily",
                "lake", "provider", "versions", "paper", "accounts", "forward-paper",
                "production", "prod", "active", "services",
            }
            for part in root.parts
        ),
        "INDEPENDENT_NONPRODUCTION_OUTPUT_REQUIRED",
    )
    root.mkdir()  # Exclusive claim; an existing output is never resumed or overwritten.
    scope = {
        "instruments": instruments,
        "scope_policy": "EXPLICIT_NEW_MAIN_BOARD_ONE_TO_FIVE_NOT_AN_ACCOUNT_GRANT",
    }
    request = {
        **AUTHORITY,
        "schema_version": SCHEMA,
        "scope": scope,
        "scope_id": digest(scope),
        "day": str(day),
        "started_at": started.isoformat(),
        "calendar_sha256": calendar_sha,
        "calendar_path": str(calendar_path),
        "source_revision": source_revision,
        "sources": {name: file_hash(REPO / name) for name in SOURCES},
        "request_budget": {"quote": 1, "daily_kline": len(instruments), "retries": 0},
        "frequency": "day",
        "account_started": False,
    }
    write_once(root / "request.json", request)
    batch_id = uuid4().hex
    batch = {
        "batch_id": batch_id,
        "spec": {
            "frequency": "day",
            "target_end": close_at.isoformat(),
            "universe_version": request["scope_id"],
            "symbols": [code[2:] for code in instruments],
            "code_revision": source_revision,
            "after_by_symbol": {code[2:]: None for code in instruments},
        },
        "security_types": {code[2:]: "STOCK" for code in instruments},
    }
    try:
        store = UnifiedBatchStore(root / "store")
        manifest = collector.collect_batch(
            store, batch, calendar, source=collector.fetch, workers=4
        )
        require(store.load(batch_id) == manifest, "PHYSICAL_BATCH_VERIFICATION")
        captures = store.read_captures(manifest["raw"])
        finished = _clock()
        require(
            finished.tzinfo is not None
            and finished >= started
            and finished.astimezone(SHANGHAI).date() == day
            and all(
                started <= datetime.fromisoformat(item["received_at"]) <= finished
                for item in captures
            ),
            "ACTUAL_CAPTURE_WINDOW_CHANGED",
        )
        require(file_hash(calendar_path) == calendar_sha, "CALENDAR_CHANGED")
        require(
            all(file_hash(REPO / name) == pin for name, pin in request["sources"].items()),
            "COLLECTION_SOURCE_CHANGED",
        )
        reader, reader_error, usable = None, None, False
        try:
            session, reader = observed_session(
                store.root, [batch_id], day=day, instruments=instruments,
                calendar=calendar, now=finished,
            )
            usable = set(session.securities) == set(instruments) and all(
                item["state"] == "SUCCEEDED" for item in manifest["outcomes"].values()
            )
        except (ValueError, OSError) as error:
            reader_error = collector.error_code(error)
        body = {
            **request,
            "state": "FULL_SCOPE_RAW_BASELINE_AVAILABLE" if usable else "INCOMPLETE_RAW_RETAINED",
            "finished_at": finished.isoformat(),
            "store_root": str(store.root),
            "batch_id": batch_id,
            "batch_manifest_sha256": file_hash(store.batch_path(batch_id)),
            "batch_outcomes": manifest["outcomes"],
            "raw_capture_count": len(captures),
            "raw_replay": reader,
            "reader_error": reader_error,
            "full_scope_reader_usable": usable,
            "previous_batch_ids_candidate": [batch_id] if usable else [],
            "files": inventory(root),
            "accepted_data_ready": False,
            "constraints_complete": False,
            "future_session_accepted": False,
            "limitations": [
                "RAW_BASELINE_ONLY_NOT_ACCEPTED_DATA_OR_STATUS_CONSTRAINT_OR_ACCOUNT_ADMISSION",
                "PREVIOUS_VOLUME_USABLE_ONLY_IF_ACTUALLY_CAPTURED_BEFORE_FUTURE_EXECUTION_OPEN",
                "SINA_NATIVE_ADJUSTMENT_UNCERTIFIED_SAME_VENDOR_ENDPOINT_RECONCILIATION_ONLY",
                "EXISTING_DAILY_PARSER_RETAINS_1630_SHANGHAI_COMPLETENESS_CUTOFF",
                "NO_HISTORICAL_BACKFILL_NO_RETRY_NO_OWNER_NO_OLD_ACCOUNT_CHANGE",
            ],
        }
        report = {**body, "report_id": digest(body)}
        write_once(root / "report.json", report)
        return report
    except Exception as error:
        write_once(root / "failure.json", {
            **AUTHORITY,
            "schema_version": SCHEMA,
            "state": "FAILED_RAW_RETAINED_REQUIRES_REVIEW",
            "batch_id": batch_id,
            "error_code": collector.error_code(error),
            "files": inventory(root),
            "automatic_retry": False,
            "future_session_accepted": False,
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instrument", action="append", required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = collect_once(
        instruments=args.instrument, calendar_path=args.calendar,
        source_revision=args.source_revision, output_root=args.output_root,
    )
    print(json.dumps({key: result[key] for key in (
        "state", "day", "store_root", "batch_id", "full_scope_reader_usable",
        "previous_batch_ids_candidate", "reader_error", "future_session_accepted",
    )}, sort_keys=True))
    raise SystemExit(0 if result["full_scope_reader_usable"] else 2)


if __name__ == "__main__":
    main()
