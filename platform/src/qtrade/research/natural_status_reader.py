"""Read-only, explicitly planned natural-DATA status branch; no account authority.

Only immutable references are returned. No file is created and no vendor,
operator, model, database or account module is imported or invoked.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import stat
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from qtrade.research.natural_status_projection_core import FIELDS, project_status

PLAN_SCHEMA = "qtrade.qlib-core-natural-status-plan.v1"
REFERENCE_SCHEMA = "qtrade.qlib-core-natural-status-reference.v1"
MODE = "NATURAL_QUALIFIED_DATASET_STATUS_ONLY"
SCOPE = ["SH600000", "SH600004", "SH600008", "SH600009", "SH600010"]
OLD_CANDIDATE = "9655591fc558311bccf0e17bb4cec64583743f83c8d52441a832dd7a9fb9955a"
SHANGHAI = timezone(timedelta(hours=8))
MAX_FILE = 256 * 1024**2
MAX_TOTAL = 512 * 1024**2
MAX_FILES = 128


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("NATURAL_STATUS_" + code)


def _clock(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None and result.utcoffset() is not None, "AWARE_CLOCK")
    return result


def _digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def _pin(blob: bytes) -> dict:
    return {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


def _pairs(items: list[tuple]) -> dict:
    result = {}
    for key, value in items:
        require(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _decode(blob: bytes) -> dict:
    value = json.loads(
        blob,
        object_pairs_hook=_pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")),
    )
    require(type(value) is dict, "JSON_OBJECT")
    return value


class _Read:
    def __init__(self):
        self.total = 0
        self.pins = {}

    def bytes(self, path: Path, expected: dict | None = None) -> bytes:
        path = Path(path)
        require(
            path.is_absolute()
            and ".." not in path.parts
            and not str(path).startswith(("//", "\\\\"))
            and "://" not in str(path),
            "ABSOLUTE_LOCAL_PATH",
        )
        require(
            not any(
                "privateconnector" in item.casefold()
                or item.casefold() in {"credentials", "secrets"}
                for item in path.parts
            )
            and path.suffix.lower() not in {".db", ".sqlite", ".sqlite3", ".pem", ".key"},
            "PUBLIC_SOURCE_ONLY",
        )
        for item in (path, *path.parents):
            require(
                not item.is_symlink() and not (hasattr(item, "is_junction") and item.is_junction()),
                "NO_LINK_OR_JUNCTION",
            )
        before = path.stat()  # FileNotFoundError is the sole WAIT condition.
        require(
            stat.S_ISREG(before.st_mode)
            and before.st_nlink == 1
            and before.st_size <= MAX_FILE
            and self.total + before.st_size <= MAX_TOTAL,
            "PHYSICAL_FILE_OR_BYTE_BOUND",
        )
        blob = path.read_bytes()
        after = path.stat()
        require(
            (before.st_ino, before.st_size, before.st_mtime_ns)
            == (after.st_ino, after.st_size, after.st_mtime_ns),
            "FILE_CHANGED_DURING_READ",
        )
        actual = _pin(blob)
        require(expected is None or actual == expected, "PHYSICAL_PIN_CHANGED")
        key = str(path)
        require(key not in self.pins or actual == self.pins[key], "SOURCE_CHANGED_DURING_READ")
        self.pins[key] = actual
        self.total += len(blob)
        require(len(self.pins) <= MAX_FILES, "FILE_COUNT_BOUND")
        return blob

    def rehash(self) -> None:
        for name, pin in list(self.pins.items()):
            self.bytes(Path(name), pin)


def _is_open(day: date, calendar: dict) -> bool:
    require(
        date.fromisoformat(calendar["valid_from"])
        <= day
        <= date.fromisoformat(calendar["valid_through"]),
        "CALENDAR_HORIZON",
    )
    return day.weekday() < 5 and str(day) not in calendar["weekday_closures"]


def _previous(day: date, calendar: dict) -> date:
    for _ in range(32):
        if _is_open(day, calendar):
            return day
        day -= timedelta(days=1)
    raise ValueError("NATURAL_STATUS_CALENDAR_SEARCH_BOUND")


def _plan(reader: _Read, path: Path, expected: dict, now: datetime) -> tuple[dict, dict]:
    require(now.tzinfo is not None, "AWARE_NOW")
    plan = _decode(reader.bytes(path, expected))
    require(
        plan.get("schema_version") == PLAN_SCHEMA
        and plan.get("status_mode") == MODE
        and plan.get("reference_schema") == REFERENCE_SCHEMA
        and plan.get("scope") == SCOPE
        and re.fullmatch(r"[a-f0-9]{64}", plan.get("candidate_id", "")) is not None
        and plan["candidate_id"] != OLD_CANDIDATE
        and plan.get("live_trading_enabled") is False
        and plan.get("automatic_retry") is False
        and plan.get("automatic_recovery") is False
        and plan.get("execution_admitted") is False,
        "EXPLICIT_NEW_PLAN_SCOPE_OR_AUTHORITY",
    )
    require(
        re.fullmatch(r"[a-f0-9]{64}", plan.get("acceptance_verifier_source_sha256", ""))
        is not None,
        "PINNED_ACCEPTANCE_VERIFIER_REQUIRED",
    )
    created = _clock(plan["created_at"])
    require(created <= now, "PLAN_NOT_YET_KNOWN")
    calendar_ref = plan["calendar"]
    try:
        calendar = _decode(
            reader.bytes(
                Path(calendar_ref["path"]), {key: calendar_ref[key] for key in ("bytes", "sha256")}
            )
        )
    except FileNotFoundError:
        raise ValueError("NATURAL_STATUS_PINNED_CALENDAR_MISSING") from None
    require(calendar.get("timezone") == "Asia/Shanghai", "CALENDAR_TIMEZONE")
    sessions = plan.get("sessions")
    require(
        type(sessions) is list
        and len(sessions) == 2
        and [item["session"] for item in sessions]
        == sorted({item["session"] for item in sessions}),
        "TWO_EXPLICIT_FUTURE_SESSIONS",
    )
    days = [date.fromisoformat(item["session"]) for item in sessions]
    require(
        all(
            _is_open(day, calendar) and created < datetime.combine(day, time(9, 30), SHANGHAI)
            for day in days
        )
        and _previous(days[1] - timedelta(days=1), calendar) == days[0],
        "PROSPECTIVE_CONSECUTIVE_CALENDAR_SESSIONS",
    )
    require(len({item["dataset_root"] for item in sessions}) == 2, "DISTINCT_SESSION_DATASET_ROOTS")
    for item, day in zip(sessions, days, strict=True):
        deadline = _clock(item["input_deadline"])
        require(
            datetime.combine(day, time(16, 35), SHANGHAI)
            < deadline
            < datetime.combine(day + timedelta(days=1), time(), SHANGHAI),
            "FINITE_SAME_DAY_DEADLINE",
        )
        require(Path(item["dataset_root"]).is_absolute(), "EXPLICIT_DATASET_ROOT")
    require(
        plan["account_root"] != plan["observer_root"]
        and all(
            Path(plan[key]).is_absolute()
            and not any(
                old in plan[key]
                for old in ("independent-native-pilot-account-v1", "independent-native-observer-v1")
            )
            for key in ("account_root", "observer_root")
        ),
        "NEW_DISJOINT_IDENTITY_REQUIRED",
    )
    return plan, calendar


def validate_plan(
    *,
    path: Path,
    expected: dict,
    now: datetime,
    candidate_id: str,
    scope: list[str],
    days: list[str],
    account_root: Path,
    observer_root: Path,
) -> dict:
    reader = _Read()
    plan, _ = _plan(reader, path, expected, now)
    require(
        plan["candidate_id"] == candidate_id
        and plan["scope"] == scope
        and [item["session"] for item in plan["sessions"]] == days
        and plan["account_root"] == str(account_root)
        and plan["observer_root"] == str(observer_root),
        "OBSERVER_PLAN_CONTEXT_MISMATCH",
    )
    reader.rehash()
    return plan


def _quality_coverage(contract: dict, manifest: dict, acceptance: dict, session: str) -> None:
    """Bind original sealed QA metadata; never recompute the full-pool numerics.

    Original data._accepted_source requires the complete N*T audited grid.
    Natural-DATA's final wrapper additionally requires current-session coverage.
    A standalone strict-result PASSED receipt does not satisfy this branch.
    """
    instruments, sessions = contract.get("instruments"), contract.get("sessions")
    require(
        type(instruments) is list
        and instruments
        and all(type(code) is str for code in instruments)
        and len(instruments) == len(set(instruments))
        and type(sessions) is list
        and sessions
        and sessions == sorted(set(sessions))
        and all(type(day) is str and str(date.fromisoformat(day)) == day for day in sessions),
        "ACCEPTED_GRID_IDENTITY",
    )
    count = len(instruments)
    require(
        all(
            type(acceptance.get(key)) is int
            for key in ("instrument_count", "actual_covered_instruments", "rows_checked")
        )
        and acceptance["instrument_count"] == acceptance["actual_covered_instruments"] == count
        and acceptance["rows_checked"] == count * len(sessions)
        and acceptance.get("first_session") == sessions[0]
        and acceptance.get("last_session") == sessions[-1] == session,
        "ACCEPTED_FULL_GRID_COVERAGE",
    )
    coverage = manifest.get("coverage")
    require(
        type(coverage) is dict
        and all(
            type(coverage.get(key)) is int and coverage[key] == count
            for key in (
                "expected_instruments",
                "actual_raw_instruments",
                "actual_adjusted_instruments",
                "materialized_instruments",
            )
        )
        and manifest.get("state") == "PHYSICAL_COMPLETE_PENDING_INDEPENDENT_ACCEPTANCE"
        and manifest.get("formal_experiments_allowed") is False
        and manifest.get("historical_pit_certified") is False,
        "MANIFEST_FULL_PHYSICAL_COVERAGE",
    )
    quality = acceptance.get("current_session_quality")
    require(
        type(quality) is dict
        and quality.get("passed") is True
        and quality.get("target_day") == session
        and quality.get("classification")
        == "FULL_REQUEST_COVERAGE_WITH_EXPLICIT_DAY_LOCAL_EXCLUSIONS",
        "NATURAL_CURRENT_SESSION_QUALITY_REQUIRED",
    )
    keys = (
        "candidate_count",
        "source_status_observed_count",
        "suspended_count",
        "price_pair_or_confirmed_suspension_count",
    )
    require(all(type(quality.get(key)) is int for key in keys), "CURRENT_SESSION_COUNT_TYPES")
    candidates, observed, suspended, resolved = (quality[key] for key in keys)
    require(
        0 < candidates <= count
        and 0 <= observed <= candidates
        and 0 <= resolved <= candidates
        and 0 <= suspended <= min(observed, resolved),
        "CURRENT_SESSION_COUNTS",
    )
    rates = (
        "source_status_observation_fraction",
        "price_pair_or_suspension_fraction",
        "minimum_fraction",
    )
    require(
        all(
            type(quality.get(key)) in (float, int)
            and math.isfinite(quality[key])
            and 0 <= quality[key] <= 1
            for key in rates
        ),
        "CURRENT_SESSION_RATE_TYPES",
    )
    minimum = quality["minimum_fraction"]
    require(
        0.99 <= minimum <= 1
        and quality["source_status_observation_fraction"] >= minimum
        and quality["price_pair_or_suspension_fraction"] >= minimum
        and math.isclose(
            quality["source_status_observation_fraction"],
            observed / candidates,
            rel_tol=0,
            abs_tol=1e-12,
        )
        and math.isclose(
            quality["price_pair_or_suspension_fraction"],
            resolved / candidates,
            rel_tol=0,
            abs_tol=1e-12,
        ),
        "CURRENT_SESSION_COVERAGE_THRESHOLD_OR_ARITHMETIC",
    )
    for key, covered in (
        ("missing_status_symbols", observed),
        ("missing_price_basis_symbols", resolved),
    ):
        symbols = quality.get(key)
        require(
            type(symbols) is list
            and all(type(code) is str for code in symbols)
            and len(symbols) == len(set(symbols)) == candidates - covered
            and set(symbols) <= set(instruments),
            "CURRENT_SESSION_EXCLUSION_BINDING",
        )
    daily_counts = acceptance.get("daily_counts")
    require(
        type(daily_counts) is list
        and all(type(row) is dict for row in daily_counts)
        and [row.get("date") for row in daily_counts] == sessions
        and type(daily_counts[-1].get("candidate")) is int
        and daily_counts[-1].get("candidate") == candidates
        and all(
            type(daily_counts[-1].get(key)) is int and 0 <= daily_counts[-1][key] <= candidates
            for key in ("score_eligible", "buy_eligible", "sell_eligible")
        )
        and daily_counts[-1]["score_eligible"] >= 1,
        "CURRENT_SESSION_DAILY_COUNTS_BINDING",
    )


def _bind(
    reader: _Read, path: Path, expected: dict, session: str, now: datetime
) -> tuple[dict, dict]:
    plan, calendar = _plan(reader, path, expected, now)
    entries = [item for item in plan["sessions"] if item["session"] == session]
    require(len(entries) == 1, "SESSION_NOT_PREDECLARED")
    entry = entries[0]
    day = date.fromisoformat(session)
    deadline = _clock(entry["input_deadline"])
    require(
        now.astimezone(SHANGHAI).date() == day
        and datetime.combine(day, time(16, 35), SHANGHAI) <= now <= deadline,
        "WRONG_DAY_OR_INPUT_DEADLINE_PASSED",
    )
    root = Path(entry["dataset_root"])
    blobs = {
        name: reader.bytes(root / name)
        for name in ("contract.json", "manifest.json", "quality-acceptance.json")
    }
    contract, manifest, acceptance = (
        _decode(blobs[name])
        for name in ("contract.json", "manifest.json", "quality-acceptance.json")
    )
    pins = {name: _pin(blob) for name, blob in blobs.items()}
    require(
        contract.get("schema_version") == "qtrade.dynamic-pool.v1"
        and contract.get("dataset_id")
        == _digest({k: v for k, v in contract.items() if k != "dataset_id"})
        and contract.get("end") == session
        and contract.get("sessions", [])[-1:] == [session]
        and set(code[:2].lower() + "." + code[2:] for code in SCOPE)
        <= set(contract["instruments"]),
        "EXACT_ACCEPTED_SESSION_OR_SCOPE",
    )
    require(
        manifest.get("schema_version") == "qtrade.dynamic-pool-manifest.v1"
        and manifest.get("dataset_id") == contract["dataset_id"]
        and manifest.get("contract_sha256") == pins["contract.json"]["sha256"],
        "MANIFEST_BINDING",
    )
    unsigned = {k: v for k, v in acceptance.items() if k != "evidence_sha256"}
    require(
        acceptance.get("schema_version") == "qtrade.dynamic-pool-acceptance.v1"
        and acceptance.get("evidence_sha256") == _digest(unsigned)
        and acceptance.get("state") == "PASSED"
        and acceptance.get("formal_experiments_allowed") is True
        and acceptance.get("dataset_id") == contract["dataset_id"]
        and acceptance.get("contract_sha256") == pins["contract.json"]["sha256"]
        and acceptance.get("manifest_sha256") == pins["manifest.json"]["sha256"]
        and acceptance.get("verifier_source_sha256") == plan["acceptance_verifier_source_sha256"]
        and acceptance.get("account_action") is False
        and acceptance.get("live_trading_enabled") is False
        and acceptance.get("external_order_transmission") is False
        and acceptance.get("historical_pit_certified") is False
        and acceptance.get("actual_covered_instruments")
        == acceptance.get("instrument_count")
        == len(contract["instruments"])
        >= 4000
        and acceptance.get("reasons") == {},
        "ORIGINAL_INDEPENDENT_FULL_DATASET_ACCEPTANCE_REQUIRED",
    )
    _quality_coverage(contract, manifest, acceptance, session)
    accepted = _clock(acceptance["observed_at"])
    require(
        datetime.combine(day, time(15), SHANGHAI) <= accepted <= min(now, deadline),
        "ACCEPTANCE_CLOCK_OR_DEADLINE",
    )
    previous = _previous(day - timedelta(days=1), calendar)
    first = _previous(previous - timedelta(days=1), calendar)
    days = [str(first), str(previous), session]
    refs, facts = {}, {}
    for code in SCOPE:
        vendor = code[:2].lower() + "." + code[2:]
        name = f"raw/{vendor}/raw.json"
        try:
            source_bytes = reader.bytes(root / name, manifest["files"][name])
        except FileNotFoundError:
            raise ValueError("NATURAL_STATUS_ACCEPTED_RAW_SOURCE_MISSING") from None
        source = _decode(source_bytes)
        require(
            source.get("schema_version") == "qtrade.dynamic-pool-source.v1"
            and source.get("source") == "BaoStock successful annual fragments"
            and source.get("fields") == FIELDS.split(","),
            "ORIGINAL_AGGREGATE_SCHEMA",
        )
        names = [item["path"] for item in source["fragments"]]
        request = source["request"]
        years = range(int(request["start_date"][:4]), int(request["end_date"][:4]) + 1)
        require(
            len(names) <= 30 and names == [f"fragments/{vendor}/raw/{year}.json" for year in years],
            "EXACT_ANNUAL_FRAGMENT_PATHS",
        )
        try:
            fragments = {item: reader.bytes(root / item, manifest["files"][item]) for item in names}
        except FileNotFoundError:
            raise ValueError("NATURAL_STATUS_ACCEPTED_FRAGMENT_MISSING") from None
        for blob in fragments.values():
            part = _decode(blob)
            require(
                part.get("schema_version") == "qtrade.dynamic-pool-source.v1"
                and part.get("source") == "BaoStock query_history_k_data_plus"
                and part.get("fields") == FIELDS.split(","),
                "ORIGINAL_FRAGMENT_SCHEMA",
            )
        selected = {item: manifest["files"][item] for item in [name, *names]}
        projection = project_status(
            aggregate_bytes=source_bytes,
            fragment_blobs=fragments,
            manifest_pins=manifest["files"],
            aggregate_name=name,
            expected_code=vendor,
            expected_days=days,
            accepted_at=acceptance["observed_at"],
            deadline=min(now, deadline).isoformat(),
            expected_selected_pins=selected,
        )
        require(
            projection["same_day_eod_clock_condition"] is True, "LATE_OR_PRE_CLOSE_STATUS_SOURCE"
        )
        reference = {
            "schema_version": REFERENCE_SCHEMA,
            "status_mode": MODE,
            "plan": {"path": str(path), **expected},
            "instrument": code,
            "session": session,
            "dataset_root": str(root),
            "dataset_pins": pins,
            "selected_source_pins": selected,
            "input_deadline": entry["input_deadline"],
            "execution_admitted": False,
        }
        refs[code] = reference
        selected_parts = [
            item
            for item in projection["original_fragments"].values()
            if item["original_request"]["start_date"]
            <= session
            <= item["original_request"]["end_date"]
        ]
        facts[code] = {
            "row": projection["rows"][-1],
            "observed_at": max(_clock(item["observed_at"]) for item in selected_parts),
            "available_at": max(_clock(item["system_available_at"]) for item in selected_parts),
            "accepted_at": accepted,
            "provenance": {
                "reference_schema": REFERENCE_SCHEMA,
                "plan": reference["plan"],
                "dataset_pins": pins,
                "selected_source_pins": selected,
                "aggregate": projection["original_aggregate"],
                "fragments": projection["original_fragments"],
                "historical_available_at": None,
                "historical_pit_certified": False,
            },
        }
    return refs, facts


def bind_status_source(*, path: Path, expected: dict, session: str, now: datetime) -> dict:
    """Missing immutable source -> WAIT; every malformed/late source -> exception."""
    reader = _Read()
    try:
        references, _ = _bind(reader, path, expected, session, now)
        reader.rehash()
    except FileNotFoundError:
        return {
            "state": "WAITING_FOR_PREDECLARED_NATURAL_QUALIFIED_SOURCE",
            "status_references": {},
            "execution_admitted": False,
        }
    return {
        "state": "STATUS_SOURCE_CHECKS_PASSED_NOT_ACCOUNT_ADMISSION",
        "status_references": references,
        "execution_admitted": False,
    }


def read_reference(
    *,
    reference: dict,
    instrument: str,
    scope: list[str],
    session: date,
    close_at: datetime,
    now: datetime,
    selection: dict,
) -> dict:
    """Overlay reader: physically replay all pinned source bytes on every use."""
    require(
        scope == SCOPE
        and instrument in SCOPE
        and close_at == datetime.combine(session, time(15), SHANGHAI),
        "OVERLAY_CONTEXT",
    )
    reader = _Read()
    plan_ref = reference["plan"]
    require(
        type(selection) is dict
        and set(selection) == {"candidate_id", "plan"}
        and selection["plan"] == plan_ref,
        "EXPLICIT_CALLER_SELECTION_REQUIRED",
    )
    expected = {key: plan_ref[key] for key in ("bytes", "sha256")}
    plan, _ = _plan(reader, Path(plan_ref["path"]), expected, now)
    require(plan["candidate_id"] == selection["candidate_id"], "ACTUAL_CANDIDATE_PLAN_MISMATCH")
    references, facts = _bind(reader, Path(plan_ref["path"]), expected, str(session), now)
    require(reference == references[instrument], "REFERENCE_OR_PLAN_SOURCE_PIN_CHANGED")
    reader.rehash()
    return facts[instrument]
