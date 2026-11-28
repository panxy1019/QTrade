"""Join frozen receipts for an already-running isolated candidate, without recovery.

Reuse audit: CandidatePaper owns admission/targets/accounting; the raw adapter
owns raw replay and pre-open previous-volume evidence; the existing constraint
overlay owns venue/status/vendor clocks. This wrapper supplies only full pilot
scope, a create-only operator report and an in-process lifecycle boundary.

Owners should call observe_pilot with their existing running Book. This CLI
refuses before opening any Book, so it cannot interfere with another owner.
It is not a start/recover command, collector or historical replay.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research import factor_long_evaluation as archive
from qtrade.research.candidate_forward import CandidatePaper, _write, validate_candidate
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_constraints import MAX_BODY, _bound, _pilot, overlay_constraints
from qtrade.research.workflow import digest
from scripts.qlib_forward_paper_adapter import observed_session

SOURCE_FILES = (
    "scripts/run_pilot_candidate_observe.py",
    "scripts/qlib_forward_paper_adapter.py",
    "scripts/unified_store.py",
    "src/qtrade/research/forward_constraints.py",
    "src/qtrade/market_data/sina_incremental.py",
    "src/qtrade/market_data/sina_minute.py",
    "src/qtrade/monitoring/data_freshness.py",
    "scripts/collect_pit_evidence.py",
    "src/qtrade/research/pit_quality.py",
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("PILOT_OBSERVE_" + code)


def _clock() -> datetime:
    return datetime.now(UTC)


def _sources() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[1]
    return {name: file_hash(repo / name) for name in SOURCE_FILES}


def _path(path: Path, *, directory: bool = False) -> Path:
    require(
        path.is_absolute() and not any(p.is_symlink() for p in (path, *path.parents)),
        "ABSOLUTE_UNALIASED_PATH_REQUIRED",
    )
    require(path.is_dir() if directory else path.is_file(), "INPUT_PATH_MISSING")
    if not directory:
        require(path.stat().st_nlink == 1, "HARDLINK_INPUT_FORBIDDEN")
    return path.resolve()


def _hash(value: Any) -> bool:
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _status_records(path: Path, identity: str) -> dict[str, tuple[Path, str]]:
    _path(path)
    require(_hash(identity) and file_hash(path) == identity, "STATUS_MAP_CHANGED")
    value = archive._read_json(path, 16_000)
    require(type(value) is dict and 1 <= len(value) <= 5, "STATUS_MAP_FIELDS")
    result = {}
    for code, row in value.items():
        require(
            type(row) is dict
            and set(row) == {"path", "sha256"}
            and type(row["path"]) is str
            and _hash(row["sha256"]),
            "STATUS_MAP_FIELDS",
        )
        result[code] = (_path(Path(row["path"])), row["sha256"])
    require(file_hash(path) == identity, "STATUS_MAP_CHANGED")
    return result


def _constraint_clocks(
    root: Path, identity: str, statuses: dict[str, tuple[Path, str]]
) -> dict[str, Any]:
    """Project only clocks already admitted by the overlay, retaining file hashes."""
    manifest = json.loads(_bound(root / "manifest.json", identity, archive.MAX_PARENT_BYTES))
    receipts = []
    for entry in manifest["receipts"]:
        receipt = json.loads(_bound(root / entry["path"], entry["sha256"], MAX_BODY))
        clock = {key: receipt[key] for key in ("instrument", "kind", "requested_at", "observed_at")}
        clock["receipt_sha256"] = entry["sha256"]
        clock["body_sha256"] = receipt["body"]["sha256"]
        if receipt["kind"] == "quote":
            body = receipt["body"]
            quote = json.loads(_bound(root / body["path"], body["sha256"], MAX_BODY))
            clock["quote_provider_at"] = datetime.fromtimestamp(
                quote["data"]["f86"], UTC
            ).isoformat()
        receipts.append(clock)
    status_clocks = {}
    for code, (path, expected) in statuses.items():
        status = json.loads(_bound(path, expected, MAX_BODY))
        status_clocks[code] = {
            key: status[key] for key in ("query_started_at", "observed_at", "system_available_at")
        }
        status_clocks[code]["physical_sha256"] = expected
    return {
        "constraint_collected_at": manifest["collected_at"],
        "vendor_receipts": receipts,
        "status_records": status_clocks,
    }


def observe_pilot(
    book: CandidatePaper,
    *,
    day: date,
    calendar_path: Path,
    raw_store: Path,
    batch_ids: list[str],
    previous_batch_ids: list[str],
    constraint_root: Path,
    constraint_manifest_sha256: str,
    status_records: dict[str, tuple[Path, str]],
    output_root: Path,
) -> dict[str, Any]:
    """Consume explicit existing inputs on the actual EOD, using the live owner Book.

    No clock override, account creation, start, recovery, collection or candidate
    selection is exposed. A failed input on a running Book records an incident
    and leaves it halted. The caller must keep this same Book alive for future
    freeze/observe steps; a restarted Book stays unstarted and requires human reconciliation.
    """
    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED_REQUIRED"
    )
    require(isinstance(book, CandidatePaper), "EXISTING_CANDIDATE_BOOK_REQUIRED")
    pilot = book.candidate["instruments"]
    _pilot(pilot)
    calendar_path = _path(calendar_path)
    raw_store = _path(raw_store, directory=True)
    constraint_root = _path(constraint_root, directory=True)
    require(
        type(status_records) is dict
        and all(
            type(item) is tuple and len(item) == 2 and isinstance(item[0], Path) and _hash(item[1])
            for item in status_records.values()
        ),
        "STATUS_RECORDS_REQUIRED",
    )
    protected = (
        Path(__file__).resolve().parents[1],
        book.root,
        raw_store,
        calendar_path,
        constraint_root,
        *(item[0] for item in status_records.values()),
    )
    output = archive._isolated_output(output_root, protected)
    sources = _sources()
    started = _clock()
    was_running = book.book.bundle.runtime.status.running
    report: dict[str, Any] = {
        **AUTHORITY,
        "schema_version": "qtrade.pilot-candidate-observation-report.v1",
        "candidate_id": book.candidate["candidate_id"],
        "day": day.isoformat(),
        "instruments": pilot,
        "instruments_sha256": digest(pilot),
        "started_at": started.isoformat(),
        "book_was_running": was_running,
        "account_creation_action": False,
        "account_start_action": False,
        "account_recovery_action": False,
        "automatic_retry": False,
        "implementation_sources": sources,
        "candidate_implementation_sources": book.candidate["implementation_sources"],
        "candidate_source_revision": book.candidate["source_revision"],
        "inputs": {
            "book_root": str(book.root),
            "calendar_path": str(calendar_path),
            "calendar_file_sha256": file_hash(calendar_path),
            "raw_store": str(raw_store),
            "batch_ids": batch_ids,
            "previous_batch_ids": previous_batch_ids,
            "constraint_root": str(constraint_root),
            "constraint_manifest_sha256": constraint_manifest_sha256,
            "status_records": {
                code: {"path": str(path), "sha256": identity}
                for code, (path, identity) in status_records.items()
            },
        },
        "limitations": [
            "SAME_DAY_EOD_OPEN_PRICE_SIMULATION_NOT_REALTIME_EXECUTION",
            "FULL_FIXED_PILOT_NOT_VALIDATION_OF_A_BROADER_RESEARCH_UNIVERSE",
            "VENDOR_ACTION_QUERY_SCOPE_NOT_GLOBAL_OR_PIT_CERTIFICATION",
            "CLI_REFUSES_BEFORE_OPEN_USE_EXISTING_IN_PROCESS_OWNER",
        ],
    }
    _write(output / "intent.json", signed(report))
    observed = False
    try:
        require(
            was_running and book.book.bundle.risk.state.value != "HALTED",
            "RUNNING_BOOK_REQUIRED_NO_AUTOMATIC_RECOVERY",
        )
        validate_candidate(book.candidate)
        book._unchanged()
        book._started()
        require(
            started.tzinfo is not None and started.utcoffset() is not None, "AWARE_CLOCK_REQUIRED"
        )
        calendar = Calendar(calendar_path)
        close_at = datetime.combine(day, time(15), SHANGHAI)
        require(
            day == started.astimezone(SHANGHAI).date()
            and calendar.is_open(day)
            and started >= close_at,
            "ACTUAL_SAME_DAY_EOD_REQUIRED",
        )
        require(set(status_records) == set(pilot), "FULL_PILOT_STATUS_SCOPE_REQUIRED")
        require(_hash(constraint_manifest_sha256), "CONSTRAINT_MANIFEST_HASH_REQUIRED")
        for values in (batch_ids, previous_batch_ids):
            require(
                type(values) is list
                and 1 <= len(values) <= 300
                and len(set(values)) == len(values)
                and all(
                    type(item) is str and re.fullmatch(r"[a-f0-9]{32}", item) is not None
                    for item in values
                ),
                "EXPLICIT_CURRENT_AND_PREVIOUS_BATCHES",
            )
        packet = book.load_target(day.isoformat())
        execution = datetime.fromisoformat(packet["execution_at"])
        frozen = book.book.db.execute(
            "SELECT frozen_at FROM targets WHERE id=?", (packet["target_id"],)
        ).fetchone()
        require(
            frozen is not None
            and datetime.fromisoformat(frozen[0]).tzinfo is not None
            and datetime.fromisoformat(frozen[0]) < execution
            and datetime.fromisoformat(packet["generated_at"]) < execution
            and packet["calendar_sha256"] == signed(calendar.document)["evidence_sha256"],
            "PRIOR_OPEN_TARGET_AND_CALENDAR_REQUIRED",
        )
        require(
            set(
                symbol
                for symbol, row in book.book.bundle.ledger.account.positions.items()
                if row.quantity
            )
            <= set(pilot),
            "HOLDINGS_OUTSIDE_FIXED_PILOT",
        )
        report["target"] = {
            "target_id": packet["target_id"],
            "packet_sha256": digest(packet),
            "generated_at": packet["generated_at"],
            "execution_at": packet["execution_at"],
            "frozen_at": frozen[0],
            "calendar_sha256": packet["calendar_sha256"],
            "data_binding": packet["data_binding"],
        }
        raw, raw_evidence = observed_session(
            raw_store,
            batch_ids,
            day=day,
            instruments=pilot,
            calendar=calendar,
            now=started,
            previous_batch_ids=previous_batch_ids,
        )
        require(set(raw.securities) == set(pilot), "FULL_PILOT_RAW_SCOPE_REQUIRED")
        market, overlay = overlay_constraints(
            raw_session=raw,
            constraint_root=constraint_root,
            constraint_manifest_sha256=constraint_manifest_sha256,
            pilot_instruments=pilot,
            status_records=status_records,
            now=started,
        )
        require(
            set(market.securities) == set(pilot) and set(overlay["facts"]) == set(pilot),
            "FULL_PILOT_CONSTRAINT_SCOPE_REQUIRED",
        )
        require(
            all(
                row.suspended is not None
                and row.st is not None
                and row.corporate_action_clear is True
                and row.upper_limit is not None
                and row.lower_limit is not None
                and row.previous_session_volume is not None
                and row.previous_session_volume > 0
                and bool(row.evidence_id)
                for row in market.securities.values()
            ),
            "UNKNOWN_OR_UNCLEARED_PILOT_CONSTRAINTS",
        )
        report["raw_evidence"] = raw_evidence
        report["constraint_overlay"] = overlay
        report["constraint_clocks"] = _constraint_clocks(
            constraint_root, constraint_manifest_sha256, status_records
        )
        report["market_observed_at"] = market.observed_at.isoformat()
        require(
            file_hash(calendar_path) == report["inputs"]["calendar_file_sha256"]
            and file_hash(constraint_root / "manifest.json") == constraint_manifest_sha256
            and all(
                file_hash(_path(path)) == identity for path, identity in status_records.values()
            )
            and _sources() == sources,
            "INPUT_OR_IMPLEMENTATION_CHANGED",
        )
        observation = book.observe(market, now=_clock())
        observed = True
        report["observation"] = observation
        require(_sources() == sources, "IMPLEMENTATION_CHANGED_AFTER_OBSERVATION")
        state = observation["observation"]["status"]
        report["state"] = (
            "OBSERVED"
            if state in {"PAPER_OBSERVED", "PAPER_MARK_ONLY"}
            and book.book.bundle.runtime.status.running
            and book.book.bundle.risk.state.value != "HALTED"
            else "HALTED_OR_BLOCKED"
        )
        report["observation_status"] = state
        report["completed_at"] = _clock().isoformat()
        result = signed(report)
        _write(output / "operator-report.json", result)
        return result
    except Exception as error:
        if was_running:
            book.book.bundle.report_incident(
                "isolated pilot observation input or execution blocked"
            )
        report.update(
            state="BLOCKED_REQUIRES_HUMAN_RECONCILIATION",
            error_class=type(error).__name__,
            error_code=str(error) if re.fullmatch(r"[A-Z_0-9]+", str(error)) else None,
            accounting_observation_may_have_completed=observed,
            completed_at=_clock().isoformat(),
        )
        _write(output / "operator-report.json", signed(report))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "root",
        "calendar",
        "raw-store",
        "constraint-root",
        "status-records",
        "output-root",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--day", type=date.fromisoformat, required=True)
    parser.add_argument("--batch-id", action="append", required=True)
    parser.add_argument("--previous-batch-id", action="append", required=True)
    parser.add_argument("--constraint-manifest-sha256", required=True)
    parser.add_argument("--status-records-sha256", required=True)
    parser.parse_args()
    # Merely constructing CandidatePaper opens writable databases. A standalone
    # process cannot prove ownership of an in-memory running Book, so never open
    # a store here, including for status/error reporting.
    print(
        json.dumps(
            {
                "state": "BLOCKED",
                "error_code": "PILOT_OBSERVE_IN_PROCESS_OWNER_REQUIRED",
                "account_creation_action": False,
                "account_start_action": False,
                "account_recovery_action": False,
                "store_opened": False,
            },
            sort_keys=True,
        )
    )
    raise SystemExit(1)


if __name__ == "__main__":
    main()
