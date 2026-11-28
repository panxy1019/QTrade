"""Append-only operational source observations over already accepted evidence.

The accepted Nov13 CSV/lifecycle witness is reused without re-fetching notices or
re-auditing the historical dataset. A CURRENT read is captured once and can be
bound to a task. This module never publishes to the shared CURRENT path.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_OBSERVATION_" + code)


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def clock_now() -> datetime:
    return datetime.now(UTC)


def safe_path(path: Path) -> Path:
    require(not any(part.is_symlink() for part in (path, *path.parents)), "PATH_SYMLINK")
    return path.resolve()


def read_pinned(path: Path, expected: str | None = None) -> tuple[Any, str]:
    path = safe_path(path)
    require(path.is_file() and path.stat().st_size <= 64 * 1024**2, "INPUT_FILE")
    raw = path.read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    require(expected is None or expected == pin, "INPUT_PIN")
    return json.loads(raw), pin


def publish_once(path: Path, value: Any) -> Any:
    """Publish one complete JSON atomically, with create-only crash-safe linking.

    A crash before linking leaves an inert temporary file. A crash after linking
    leaves the complete final file available for retry/restart. Concurrent losers
    read the first committed record. Callers check the record's logical binding.
    """
    path = safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".pending-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        with suppress(FileExistsError):
            os.link(temporary, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        result, _ = read_pinned(path)
        return result
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def resolve_source_pin(current: Path) -> dict[str, Any]:
    """Read/parse a mutable pointer once. Later task work uses this snapshot."""
    value, pin = read_pinned(current)
    require(isinstance(value, dict), "CURRENT_OBJECT")
    body = dict(
        current_path=str(current.resolve()),
        current_sha256=pin,
        value=value,
        observed_at=clock_now().isoformat(),
        writer_id=value.get("writer_id") or "UNKNOWN",
    )
    return {**body, "snapshot_id": digest(body)}


def observe_pointer(current: Path, output: Path, previous: Path | None = None) -> dict[str, Any]:
    snapshot = resolve_source_pin(current)
    old = read_pinned(previous)[0] if previous is not None else None
    new_pin = snapshot["current_sha256"]
    old_pin = old["new_pin"] if old is not None else None
    unknown_writer = snapshot["writer_id"] == "UNKNOWN"
    body = dict(
        schema_version="qtrade.personal-source-pointer-observation.v1",
        observed_at=snapshot["observed_at"],
        previous_pin=old_pin,
        new_pin=new_pin,
        writer_id=snapshot["writer_id"],
        published_at=snapshot["value"].get("published_at"),
        validation_hash=snapshot["value"].get("validation_hash"),
        reason="UNATTRIBUTED_POINTER_OBSERVED" if unknown_writer else "POINTER_OBSERVED",
        rollback_ref=snapshot["value"].get("rollback_ref"),
        snapshot=snapshot,
        transition="FIRST_OBSERVATION"
        if old is None
        else "UNCHANGED"
        if old_pin == new_pin
        else "CHANGED",
        automatic_upgrade_admitted=False,
        shared_current_modified=False,
        live_trading_enabled=False,
    )
    record = {**body, "observation_id": digest(body)}
    return publish_once(output / (record["observation_id"] + ".json"), record)


def _positive(value: str | None) -> bool:
    try:
        number = float(value or "nan")
        return math.isfinite(number) and number > 0
    except ValueError:
        return False


def classify_member(
    row: dict[str, str], exclusions: dict[tuple[str, str], dict[str, Any]], available_at: str
) -> dict[str, Any]:
    code, session = row["instrument"], row["session"]
    event = exclusions.get((code, session))
    reasons: list[str] = []
    state = "UNKNOWN"
    if event is not None:
        state, reasons = "INELIGIBLE", [event["reason_code"]]
    elif row.get("ipo_date") and row["ipo_date"] > session:
        state, reasons = "INELIGIBLE", ["BEFORE_LISTING"]
    elif row.get("out_date") and row["out_date"] <= session:
        state, reasons = "INELIGIBLE", ["DELISTED_IN_ACCEPTED_MASTER"]
    elif row.get("raw_tradestatus_lexeme") == "0":
        state, reasons = "INELIGIBLE", ["SOURCE_CONFIRMED_SUSPENSION"]
    elif row.get("raw_isST_lexeme") == "1":
        state, reasons = "INELIGIBLE", ["SOURCE_CONFIRMED_ST"]
    elif (
        row.get("raw_source_present") == "True"
        and row.get("raw_tradestatus_lexeme") == "1"
        and row.get("raw_isST_lexeme") == "0"
        and row.get("panel_buy_eligible") == "True"
        and all(
            _positive(row.get("raw_" + field + "_lexeme"))
            for field in ("open", "high", "low", "close")
        )
    ):
        state = "ELIGIBLE"
    else:
        reasons = ["SOURCE_OR_ELIGIBILITY_UNRESOLVED"]
    return dict(
        instrument=code,
        session=session,
        state=state,
        reasons=reasons,
        scope="OBSERVED_CLOSE_BUY_ELIGIBILITY_NEXT_SESSION_STATUS_UNKNOWN",
        raw_price_valid=row.get("panel_raw_valid") == "True",
        tradestatus=row.get("raw_tradestatus_lexeme") or None,
        published_at=None,
        effective_at=session,
        first_seen_at=row.get("raw_source_observed_at") or None,
        available_at=available_at,
        corrected_at=available_at if event is not None else None,
        evidence_ref="ACCEPTED_LIFECYCLE_WITNESS" if event else "ACCEPTED_LATEST_CSV_ROW",
        historical_system_availability_proved=False,
    )


def observe_lifecycle(latest_csv: Path, lifecycle: Path, output: Path) -> dict[str, Any]:
    """Retain original/current coverage denominators and all fixed-pool states."""
    now = clock_now().isoformat()
    witness, witness_pin = read_pinned(lifecycle)
    csv_raw = safe_path(latest_csv).read_bytes()
    rows = list(csv.DictReader(csv_raw.decode("utf-8-sig").splitlines()))
    require(
        bool(rows) and len({(r["session"], r["instrument"]) for r in rows}) == len(rows),
        "LATEST_CSV_GRID",
    )
    require(len({row["session"] for row in rows}) == 1, "LATEST_CSV_ONE_SESSION")
    exclusions = {(r["instrument"], r["session"]): r for r in witness["excluded_candidate_rows"]}
    members = [classify_member(row, exclusions, now) for row in rows]
    require(len(rows) == witness["fixed_mainboard_members"], "FIXED_POOL_COUNT")
    body = dict(
        schema_version="qtrade.personal-lifecycle-observation.v1",
        observed_at=now,
        session=rows[0]["session"],
        fixed_mainboard_members=len(rows),
        effective_members=witness["current_snapshot_daily_coverage"][rows[0]["session"]][
            "expected"
        ],
        state_counts=dict(Counter(row["state"] for row in members)),
        members=members,
        frozen_master_counts=witness["frozen_master_counts"],
        frozen_master_expected_active_member_sessions=witness[
            "frozen_master_expected_active_member_sessions"
        ],
        current_snapshot_counts=witness["current_snapshot_counts"],
        current_snapshot_expected_active_member_sessions=witness[
            "current_snapshot_expected_active_member_sessions"
        ],
        original_excluded_candidate_rows=witness["excluded_candidate_rows"],
        input_pins={"latest_csv": hashlib.sha256(csv_raw).hexdigest(), "lifecycle": witness_pin},
        gaps=[
            "HISTORICAL_FIRST_PUBLIC_AND_SYSTEM_AVAILABLE_CLOCKS_UNKNOWN",
            "FIXED_POOL_OUTSIDE_AND_NEW_LISTING_COVERAGE_UNCERTIFIED",
            "COMPLETE_ACTION_AND_POST_DELISTING_VALUATION_COVERAGE_UNCERTIFIED",
            "THEME_PIT_MEMBERS_ZERO_CERTIFIED_FALSE",
        ],
        historical_pit_certified=False,
        theme_pit_certified=False,
        live_trading_enabled=False,
        paper_admission=False,
    )
    record = {**body, "observation_id": digest(body)}
    return publish_once(output / (record["observation_id"] + ".json"), record)
