"""Independent physical and temporal acceptance of dynamic research datasets.

This reader never changes a data head, account or source file. Historical vendor
observations remain retrospective; an acceptance is not certified historical PIT.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from qtrade.research.data_versions import file_hash

ACCEPTANCE_FILE = "quality-acceptance.json"
SCHEMA = "qtrade.dynamic-pool-acceptance.v1"


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        _require(key not in value, "DATASET_DUPLICATE_JSON_KEY")
        value[key] = item
    return value


def _read(path: Path) -> dict[str, Any]:
    _require(path.is_file() and not path.is_symlink(), "DATASET_DOCUMENT_MISSING_OR_SYMLINK")
    value = json.loads(path.read_bytes(), object_pairs_hook=_object)
    _require(isinstance(value, dict), "DATASET_DOCUMENT_NOT_OBJECT")
    return cast(dict[str, Any], value)


def _digest(value: dict[str, Any]) -> str:
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def _clock(value: Any, now: datetime) -> None:
    _require(isinstance(value, str), "SOURCE_OBSERVATION_CLOCK_MISSING")
    parsed = datetime.fromisoformat(value)
    _require(parsed.tzinfo is not None and parsed <= now, "SOURCE_OBSERVATION_CLOCK_INVALID")


def _dates(value: dict[str, Any]) -> list[str]:
    rows = value.get("rows", [])
    _require(isinstance(rows, list) and bool(rows), "SOURCE_CALENDAR_EMPTY")
    days = [
        str(row.get("calendar_date", row.get("date"))) if isinstance(row, dict) else str(row)
        for row in rows
        if not isinstance(row, dict) or str(row.get("is_trading_day", "1")) == "1"
    ]
    _require(days == sorted(set(days)), "SOURCE_CALENDAR_DUPLICATE_OR_UNSORTED")
    for day in days:
        _require(str(date.fromisoformat(day)) == day, "SOURCE_CALENDAR_DATE_INVALID")
    return days


def _source_rows(root: Path, code: str, kind: str, now: datetime) -> dict[str, dict[str, Any]]:
    document = _read(root / "raw" / code / f"{kind}.json")
    _clock(document.get("observed_at"), now)
    _require(
        document.get("historical_available_at") is None,
        "SOURCE_HISTORICAL_CLOCK_MUST_NOT_BE_INVENTED",
    )
    request = document.get("request", {})
    _require(
        request.get("code") == code
        and request.get("adjustflag") == ("3" if kind == "raw" else "1")
        and document.get("sdk_error_code") == "0"
        and document.get("body_complete") is True,
        "SOURCE_QUERY_NOT_COMPLETED",
    )
    rows = document.get("rows", [])
    _require(isinstance(rows, list), "SOURCE_ROWS_INVALID")
    _require(
        document.get("assembly") == "CONCATENATE_ALL_REQUESTED_ANNUAL_FRAGMENTS_NO_PRICE_FILL",
        "SOURCE_ANNUAL_TRANSPORT_PROOF_REQUIRED",
    )
    fragments = document.get("fragments", [])
    _require(isinstance(fragments, list) and bool(fragments), "SOURCE_FRAGMENTS_MISSING")
    start, end = request["start_date"], request["end_date"]
    expected_windows = [
        (max(start, f"{year}-01-01"), min(end, f"{year}-12-31"))
        for year in range(int(start[:4]), int(end[:4]) + 1)
    ]
    _require(
        [(part.get("start"), part.get("end")) for part in fragments] == expected_windows,
        "SOURCE_FRAGMENT_GAPS_OR_OVERLAPS",
    )
    combined = []
    for part in fragments:
        name = part.get("path", "")
        expected_name = f"fragments/{code}/{kind}/{part['start'][:4]}.json"
        _require(name == expected_name, "SOURCE_FRAGMENT_IDENTITY_INVALID")
        path = root / name
        _require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == part.get("bytes")
            and file_hash(path) == part.get("sha256"),
            "SOURCE_FRAGMENT_PHYSICAL_PIN_INVALID",
        )
        capture = _read(path)
        _clock(capture.get("observed_at"), now)
        _require(
            capture.get("request")
            == {**request, "start_date": part["start"], "end_date": part["end"]}
            and capture.get("body_complete") is True
            and part.get("body_complete") is True
            and capture.get("sdk_error_code") == "0"
            and capture.get("transport_diagnostics") == ""
            and type(capture.get("sdk_terminal_page_rows")) is int
            and type(capture.get("sdk_page_size")) is int
            and 0 <= capture["sdk_terminal_page_rows"] < capture["sdk_page_size"],
            "SOURCE_FRAGMENT_TRANSPORT_INCOMPLETE",
        )
        _require(
            capture.get("historical_available_at") is None, "FRAGMENT_HISTORICAL_CLOCK_INVENTED"
        )
        combined.extend(capture["rows"])
    _require(combined == rows, "SOURCE_ASSEMBLY_ADDED_DROPPED_OR_CHANGED_ROWS")
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        _require(isinstance(row, dict) and row.get("code") == code, "SOURCE_SYMBOL_MISMATCH")
        _require(
            row.get("adjustflag") in ({"3"} if kind == "raw" else {"1", "3"}),
            "SOURCE_RETURNED_ADJUSTMENT_FLAG_INVALID",
        )
        day = row.get("date")
        _require(isinstance(day, str) and day not in indexed, "SOURCE_DATE_DUPLICATE")
        date.fromisoformat(day)
        _require(start <= day <= end, "SOURCE_ROW_OUTSIDE_REQUESTED_WINDOW")
        indexed[day] = row
    _require(list(indexed) == sorted(indexed), "SOURCE_ROWS_NOT_CHRONOLOGICAL")
    return indexed


def _bar_valid(row: dict[str, Any] | None) -> bool:
    if not row:
        return False
    values = [_number(row.get(k)) for k in ("open", "high", "low", "close", "volume", "amount")]
    if any(value is None or value <= 0 for value in values):
        return False
    opening, high, low, close = [float(value) for value in values[:4] if value is not None]
    return bool(low <= min(opening, close) <= max(opening, close) <= high)


def _pair_valid(raw: dict[str, Any] | None, adjusted: dict[str, Any] | None) -> bool:
    if not _bar_valid(raw) or not _bar_valid(adjusted):
        return False
    assert raw is not None and adjusted is not None
    if adjusted.get("adjustflag") != "1":
        return False
    factor = float(adjusted["close"]) / float(raw["close"])
    return all(
        abs(float(adjusted[key]) - float(raw[key]) * factor)
        <= max(0.001, abs(float(adjusted[key])) * 0.0002)
        for key in ("open", "high", "low", "close")
    )


def _materialized_prices(
    row: dict[str, Any], source: dict[str, Any] | None, adjusted: dict[str, Any] | None,
) -> None:
    """Bind every consumed price field to source bytes, including explicit nulls."""
    for name in ("open", "high", "low", "close", "preclose", "volume", "amount"):
        actual = _number(row.get(name))
        expected = _number(source.get(name)) if source and row["raw_valid"] else None
        _require(
            (actual is None and expected is None and row.get(name) is None)
            or (actual is not None and expected is not None
                and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10)),
            "RAW_PRICE_OR_VOLUME_WAS_CHANGED_OR_FILLED",
        )
    for name in ("open", "high", "low", "close"):
        actual = _number(row.get("hfq_" + name))
        expected = _number(adjusted.get(name)) if adjusted and row["adjustment_valid"] else None
        _require(
            (actual is None and expected is None and row.get("hfq_" + name) is None)
            or (actual is not None and expected is not None
                and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10)),
            "ADJUSTED_PRICE_WAS_CHANGED_OR_FILLED",
        )
    if row["adjustment_valid"]:
        assert source is not None and adjusted is not None
        factor = _number(row.get("factor"))
        _require(factor is not None and factor > 0
                 and math.isclose(factor, float(adjusted["close"]) / float(source["close"]),
                                  rel_tol=1e-10),
                 "ADJUSTMENT_FACTOR_NOT_BOUND_TO_RAW_AND_HFQ")
    else:
        _require(row.get("factor") is None, "INVALID_ADJUSTMENT_FACTOR_WAS_FILLED")


def _benchmark_audit(root: Path, days: list[str], now: datetime) -> dict[str, Any]:
    """Independent ETF-source reconstruction, separate from stock coverage."""
    pq = import_module("pyarrow.parquet")
    code = "sh.510300"
    raw, adjusted = (_source_rows(root, code, kind, now) for kind in ("raw", "hfq"))
    _require(not (set(raw) | set(adjusted)) - set(days), "BENCHMARK_SOURCE_OUTSIDE_CALENDAR")
    rows = pq.read_table(root / "benchmark/sh.510300.parquet").to_pylist()
    _require([row["date"] for row in rows] == days, "BENCHMARK_DAILY_GRID_INVALID")
    valid_days = 0
    tradable_days = 0
    for row in rows:
        source, adj = raw.get(row["date"]), adjusted.get(row["date"])
        valid = bool(source and source.get("tradestatus") == "1" and _bar_valid(source))
        adjusted_valid = valid and _pair_valid(source, adj)
        _require(row["instrument"] == code and row["raw_valid"] is valid
                 and row["adjustment_valid"] is adjusted_valid,
                 "BENCHMARK_SOURCE_VALIDITY_DRIFT")
        _materialized_prices(row, source, adj)
        _require(row["isST_applicable"] is False and row["t_plus_one"] is True,
                 "BENCHMARK_INSTRUMENT_RULE_DRIFT")
        reference = _number(source.get("preclose")) if source else None
        up, down = None, None
        if reference is not None and reference > 0:
            up, down = [float((Decimal(str(reference)) * rate).quantize(
                Decimal("0.001"), rounding=ROUND_HALF_UP))
                for rate in (Decimal("1.10"), Decimal("0.90"))]
        _require(row["limit_up"] == up and row["limit_down"] == down,
                 "BENCHMARK_PRICE_LIMIT_DRIFT")
        buy = bool(valid and up and source and float(source["open"]) < up - 0.0005)
        sell = bool(valid and down and source and float(source["open"]) > down + 0.0005)
        _require(row["buy_eligible"] is buy and row["sell_eligible"] is sell,
                 "BENCHMARK_OPEN_EXECUTION_DRIFT")
        valid_days += adjusted_valid
        tradable_days += buy and sell
    return {"state": "SOURCE_RECONSTRUCTION_PASSED", "instrument": code,
            "rows_checked": len(rows), "valid_adjusted_rows": valid_days,
            "two_way_open_eligible_rows": tradable_days,
            "separate_from_stock_count": True, "historical_pit_certified": False}


def _independent_limits(
    code: str,
    day: str,
    source: dict[str, Any] | None,
    listing_age: int,
) -> tuple[float | None, float | None]:
    if not source or listing_age < 5 or source.get("isST") not in {"0", "1"}:
        return None, None
    reference = _number(source.get("preclose"))
    if reference is None or reference <= 0:
        return None, None
    rate = Decimal("0.10")
    if code.startswith("sh.68") or (code.startswith("sz.30") and day >= "2020-08-24"):
        rate = Decimal("0.20")
    elif source["isST"] == "1" and day < "2026-07-06":
        rate = Decimal("0.05")
    previous = Decimal(str(source["preclose"]))
    upper, lower = [
        float((previous * (1 + direction * rate)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        for direction in (1, -1)
    ]
    return upper, lower


def _verify_files(root: Path, manifest: dict[str, Any]) -> int:
    files = manifest.get("files", {})
    _require(isinstance(files, dict) and bool(files), "DATASET_FILE_INVENTORY_MISSING")
    total = 0
    for name, pin in files.items():
        _require(isinstance(name, str) and isinstance(pin, dict), "DATASET_FILE_PIN_INVALID")
        path = root / name
        _require(
            not Path(name).is_absolute()
            and path.resolve().is_relative_to(root.resolve())
            and not path.is_symlink()
            and path.is_file(),
            "DATASET_FILE_PATH_INVALID",
        )
        _require(
            path.stat().st_size == pin.get("bytes") and file_hash(path) == pin.get("sha256"),
            "DATASET_PHYSICAL_FILE_MISMATCH",
        )
        total += path.stat().st_size
    for name in ("contract.json", "master.json", "calendar.json", "universe.json"):
        _require(name in files, "DATASET_REQUIRED_FILE_NOT_PINNED")
    return total


def verify_acceptance(
    dataset_root: Path,
    expected_sha256: str | None = None,
    expected_contract_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify the operator-pinned acceptance and its physical data identities."""
    root = Path(dataset_root)
    path = root / ACCEPTANCE_FILE
    value = _read(path)
    unsigned = {key: item for key, item in value.items() if key != "evidence_sha256"}
    _require(
        value.get("schema_version") == SCHEMA and value.get("evidence_sha256") == _digest(unsigned),
        "ACCEPTANCE_SEAL_INVALID",
    )
    physical = file_hash(path)
    _require(
        expected_sha256 is None or physical == expected_sha256, "ACCEPTANCE_PHYSICAL_PIN_MISMATCH"
    )
    contract_hash = file_hash(root / "contract.json")
    _require(
        contract_hash == value.get("contract_sha256")
        and (expected_contract_sha256 is None or contract_hash == expected_contract_sha256),
        "ACCEPTANCE_CONTRACT_PHYSICAL_PIN_MISMATCH",
    )
    _require(
        file_hash(root / "manifest.json") == value.get("manifest_sha256"),
        "ACCEPTANCE_MANIFEST_PHYSICAL_PIN_MISMATCH",
    )
    _require(
        _read(root / "contract.json").get("dataset_id") == value.get("dataset_id"),
        "ACCEPTANCE_DATASET_ID_MISMATCH",
    )
    _require(
        value.get("live_trading_enabled") is False
        and value.get("account_action") is False
        and value.get("historical_pit_certified") is False,
        "ACCEPTANCE_AUTHORITY_INVALID",
    )
    return {**value, "acceptance_sha256": physical}


def require_acceptance(
    dataset_root: Path,
    acceptance_sha256: str,
    dataset_contract_sha256: str,
) -> dict[str, Any]:
    """Formal workers must also check all frozen data bytes before execution."""
    _require(bool(acceptance_sha256) and bool(dataset_contract_sha256), "FORMAL_DATA_PINS_REQUIRED")
    value = verify_acceptance(dataset_root, acceptance_sha256, dataset_contract_sha256)
    _require(
        value.get("formal_experiments_allowed") is True and value.get("state") == "PASSED",
        "FORMAL_DATASET_NOT_ACCEPTED",
    )
    _verify_files(Path(dataset_root), _read(Path(dataset_root) / "manifest.json"))
    return value


def audit_dataset(
    dataset_root: Path,
    output_path: Path | None = None,
    minimum_instruments: int = 4000,
    wiring_only: bool = False,
    *,
    allow_unified_extension: bool = False,
) -> dict[str, Any]:
    """Independently re-read source data and daily masks, then write a new receipt.

    Missing observations can exist only as explicitly ineligible rows with reasons.
    Source failures cannot count toward actual stock coverage. Formal acceptance
    requires the requested full candidate coverage; small wiring runs are named.
    """
    pq = import_module("pyarrow.parquet")

    root = Path(dataset_root)
    contract = _read(root / "contract.json")
    _require(contract.get("schema_version") == "qtrade.dynamic-pool.v1", "DATASET_SCHEMA_INVALID")
    _require(contract.get("historical_pit_certified") is False, "HISTORICAL_PIT_NOT_CERTIFIED")
    _require(
        contract.get("knowledge_mode") == "RETROSPECTIVE_RECONSTRUCTION", "KNOWLEDGE_MODE_INVALID"
    )
    _require(
        contract.get("dataset_id")
        == _digest({k: v for k, v in contract.items() if k != "dataset_id"}),
        "DATASET_IDENTITY_INVALID",
    )
    manifest = _read(root / "manifest.json")
    _require(
        manifest.get("dataset_id") == contract["dataset_id"]
        and manifest.get("contract_sha256") == file_hash(root / "contract.json"),
        "MANIFEST_CONTRACT_BINDING_INVALID",
    )
    bytes_verified = _verify_files(root, manifest)
    now = datetime.now(UTC)
    master = _read(root / "master.json")
    calendar = _read(root / "calendar.json")
    universe = _read(root / "universe.json")
    for document in (master, calendar):
        _clock(document.get("observed_at"), now)
        _require(document.get("historical_available_at") is None, "MASTER_CLOCK_NOT_HISTORICAL_PIT")
    selected = universe.get("instruments", [])
    _require(
        isinstance(selected, list) and bool(selected) and len(selected) == len(set(selected)),
        "DATASET_UNIVERSE_INVALID",
    )
    days = [day for day in _dates(calendar) if contract["start"] <= day <= contract["end"]]
    _require(bool(days), "DATASET_CALENDAR_WINDOW_EMPTY")
    records = {row["code"]: row for row in master["rows"]}
    _require(set(selected).issubset(records), "UNIVERSE_NOT_IN_MASTER")
    _require(
        selected == contract.get("instruments") and days == contract.get("sessions"),
        "CONTRACT_UNIVERSE_OR_CALENDAR_DRIFT",
    )
    selection = contract.get("selection", {})
    _require(
        selection.get("include_delisted") is True
        and selection.get("no_history_completeness_filter") is True,
        "SURVIVOR_SELECTION_FORBIDDEN",
    )
    master_candidates = [
        r["code"]
        for r in master["rows"]
        if r.get("type") == "1"
        and r["code"].startswith(("sh.60", "sh.68", "sz.00", "sz.30"))
        and r.get("ipoDate")
        and r["ipoDate"] <= contract["end"]
        and (not r.get("outDate") or r["outDate"] >= contract["start"])
    ]
    if selection.get("order") == "SORTED_UNION_FROZEN_MEMBERSHIP":
        _require(allow_unified_extension, "UNIFIED_EXTENSION_EXPLICIT_AUDIT_REQUIRED")
        from qtrade.research.unified_daily_data import validate_extension_membership

        expected_selection = validate_extension_membership(root)
        _require(selected == expected_selection, "UNIFIED_EXTENSION_MEMBERSHIP_DRIFT")
    else:
        expected_selection = sorted(
            master_candidates,
            key=lambda code: (sha256((selection["seed"] + "|" + code).encode()).hexdigest(), code),
        )[: len(selected)]
        _require(selected == expected_selection, "CANDIDATE_SELECTION_NOT_FROZEN_HASH_RULE")
    counters = {
        day: Counter(
            {
                "candidate": 0,
                "train_eligible": 0,
                "score_eligible": 0,
                "buy_eligible": 0,
                "sell_eligible": 0,
            }
        )
        for day in days
    }
    exclusions: dict[str, Counter[str]] = {day: Counter() for day in days}
    covered = 0
    rows_checked = 0
    findings: Counter[str] = Counter()
    for code in selected:
        _require(isinstance(code, str) and code.startswith(("sh.", "sz.")), "NON_A_SHARE_CANDIDATE")
        for name in (f"raw/{code}/raw.json", f"raw/{code}/hfq.json", f"daily/{code}.parquet"):
            _require(name in manifest["files"], "STOCK_SOURCE_OR_DAILY_NOT_PINNED")
        raw = _source_rows(root, code, "raw", now)
        adjusted = _source_rows(root, code, "hfq", now)
        _require(not (set(raw) | set(adjusted)) - set(days), "SOURCE_ROWS_OUTSIDE_TRADING_CALENDAR")
        rows = pq.read_table(root / "daily" / f"{code}.parquet").to_pylist()
        row_dates = [str(row["date"]) for row in rows]
        _require(row_dates == days, "DAILY_GRID_INCOMPLETE_OR_UNSORTED")
        basic = records[code]
        ipo, out = basic.get("ipoDate") or None, basic.get("outDate") or None
        candidates = [bool(ipo and ipo <= day and (not out or day < out)) for day in days]
        valid_raw = [
            bool(
                candidates[i]
                and raw.get(day, {}).get("tradestatus") == "1"
                and _bar_valid(raw.get(day))
            )
            for i, day in enumerate(days)
        ]
        valid_adjusted = [
            valid_raw[i] and _pair_valid(raw.get(day), adjusted.get(day))
            for i, day in enumerate(days)
        ]
        lookback = contract.get("feature_lookback_sessions", 0)
        _require(isinstance(lookback, int) and lookback >= 60, "FACTOR_HISTORY_BELOW_MOMENTUM60")
        train = next(s for s in contract.get("segments", []) if s.get("name") == "train")
        source_covered = False
        # The frozen calendar has no pre-window sessions. A recent pre-window
        # IPO therefore cannot certify five elapsed sessions. Retain the data
        # contract's conservative first-five quarantine unless it predates the
        # window by at least 30 calendar days; do not invent a prior session age.
        listing_age = 0
        if (ipo and ipo < days[0]
                and (date.fromisoformat(days[0]) - date.fromisoformat(ipo)).days >= 30):
            listing_age = 5
        for index, row in enumerate(rows):
            rows_checked += 1
            day = days[index]
            candidate = candidates[index]
            _require(row.get("instrument") == code, "DAILY_INSTRUMENT_MISMATCH")
            _require(row.get("candidate") is candidate, "DAILY_LIFECYCLE_LOOKAHEAD_OR_DRIFT")
            for field in counters[day]:
                _require(type(row.get(field)) is bool, "DAILY_ELIGIBILITY_MUST_BE_BOOLEAN")
                counters[day][field] += int(row[field])
            reasons = row.get("exclusion_reasons")
            _require(
                isinstance(reasons, list) and all(isinstance(reason, str) for reason in reasons),
                "DAILY_EXCLUSION_REASONS_INVALID",
            )
            exclusions[day].update(reasons)
            source = raw.get(day)
            adj = adjusted.get(day)
            _require(row.get("tradestatus") == (source.get("tradestatus") if source else None)
                     and row.get("is_st") == (source.get("isST") if source else None),
                     "SOURCE_STATUS_WAS_CHANGED_OR_INVENTED")
            if valid_adjusted[index]:
                source_covered = True
            _require(
                row.get("raw_valid") is valid_raw[index]
                and row.get("adjustment_valid") is valid_adjusted[index],
                "RAW_OR_ADJUSTMENT_VALIDITY_DRIFT",
            )
            _require(
                row.get("valuation_eligible") is valid_raw[index],
                "VALUATION_USES_STALE_OR_INVENTED_PRICE",
            )
            history_ok = index >= lookback and all(valid_adjusted[index - lookback : index + 1])
            expected_score = bool(
                history_ok
                and candidate
                and source
                and source.get("tradestatus") == "1"
                and source.get("isST") == "0"
            )
            _require(
                row.get("feature_valid") is history_ok, "FEATURE_HISTORY_LOOKAHEAD_OR_INSUFFICIENT"
            )
            _require(
                row["score_eligible"] is expected_score, "SCORE_MASK_USES_FUTURE_LABEL_OR_STATUS"
            )
            endpoint = days[index + 1] if index + 1 < len(days) else None
            label_valid = bool(endpoint and valid_adjusted[index] and valid_adjusted[index + 1])
            _require(
                row.get("label_endpoint") == endpoint and row.get("label_eligible") is label_valid,
                "LABEL_ENDPOINT_OR_MATURITY_DRIFT",
            )
            if label_valid:
                assert isinstance(endpoint, str)
                expected_label = (
                    float(adjusted[endpoint]["close"]) / float(adjusted[day]["close"]) - 1
                )
                _require(
                    _number(row.get("label")) is not None
                    and math.isclose(float(row["label"]), expected_label, abs_tol=1e-12),
                    "LABEL_NOT_REAL_NEXT_SESSION_ADJUSTED_RETURN",
                )
            else:
                _require(row.get("label") is None, "MISSING_LABEL_WAS_FILLED")
            expected_train = bool(
                expected_score
                and label_valid
                and endpoint is not None
                and train["start"] <= day <= train["end"]
                and endpoint <= train["end"]
            )
            _require(row["train_eligible"] is expected_train, "TRAIN_PURGE_OR_ELIGIBILITY_DRIFT")
            _materialized_prices(row, source, adj)
            if row["score_eligible"]:
                _require(
                    candidate
                    and row.get("raw_valid")
                    and row.get("adjustment_valid")
                    and row.get("feature_valid"),
                    "SCORE_MASK_UNSUPPORTED_BY_HISTORY",
                )
            if row["train_eligible"]:
                endpoint = row.get("label_endpoint")
                label = _number(row.get("label"))
                _require(
                    row["score_eligible"]
                    and isinstance(endpoint, str)
                    and endpoint > day
                    and label is not None,
                    "TRAIN_MASK_MISSING_MATURE_LABEL",
                )
                _require(
                    train is not None and train["start"] <= day < endpoint <= train["end"],
                    "TRAIN_LABEL_CROSSES_FROZEN_BOUNDARY",
                )
            if row["buy_eligible"] or row["sell_eligible"]:
                _require(
                    candidate
                    and row.get("raw_valid")
                    and source is not None
                    and str(source.get("tradestatus")) == "1"
                    and row.get("t_plus_one") is True
                    and bool(row.get("limit_rule")),
                    "TRADING_MASK_WITHOUT_STATUS_OR_RULE",
                )
            up, down = _independent_limits(code, day, source, listing_age)
            if candidate:
                listing_age += 1
            anomaly = bool(
                valid_raw[index]
                and up is not None
                and down is not None
                and source
                and (float(source["high"]) > up + 0.011 or float(source["low"]) < down - 0.011)
            )
            if anomaly:
                _require(
                    "SPECIAL_EVENT_OR_LIMIT_REFERENCE_UNKNOWN" in reasons,
                    "POSTHOC_PRICE_ANOMALY_NOT_DISCLOSED",
                )
                up, down = None, None
            _require(
                row.get("limit_up") == up and row.get("limit_down") == down,
                "HISTORICAL_PRICE_LIMIT_RULE_DRIFT",
            )
            expected_buy = bool(
                expected_score and up is not None and source and float(source["open"]) < up - 0.005
            )
            expected_sell = bool(
                candidate
                and valid_raw[index]
                and down is not None
                and source
                and source.get("isST") in {"0", "1"}
                and float(source["open"]) > down + 0.005
            )
            _require(
                row["buy_eligible"] is expected_buy and row["sell_eligible"] is expected_sell,
                "OPEN_EXECUTION_USES_FUTURE_INTRADAY_PRICES_OR_WRONG_RULE",
            )
            if not candidate:
                _require(
                    not any(
                        row[field]
                        for field in (
                            "score_eligible",
                            "train_eligible",
                            "buy_eligible",
                            "sell_eligible",
                        )
                    ),
                    "OUTSIDE_LISTING_INTERVAL_ELIGIBLE",
                )
            if not row["score_eligible"] or not row["buy_eligible"]:
                _require(bool(reasons), "MISSING_DATA_WITHOUT_EXCLUSION_REASON")
        covered += int(source_covered)
    target = contract.get("target_instruments", 0)
    _require(isinstance(target, int) and len(selected) == target, "CANDIDATE_TARGET_COUNT_MISMATCH")
    if len(selected) < minimum_instruments:
        findings["CANDIDATE_COUNT_BELOW_FORMAL_TARGET"] += 1
    if covered < target:
        findings["ACTUAL_COVERED_STOCKS_BELOW_CANDIDATES"] += target - covered
    benchmark = {"state": "UNAVAILABLE", "instrument": "sh.510300"}
    if (root / "benchmark/sh.510300.parquet").is_file():
        for name in ("benchmark/sh.510300.parquet", "raw/sh.510300/raw.json",
                     "raw/sh.510300/hfq.json"):
            _require(name in manifest["files"], "BENCHMARK_SOURCE_NOT_PINNED")
        benchmark = _benchmark_audit(root, days, now)
    state = "WIRING_ONLY" if wiring_only else "BLOCKED" if findings else "PASSED"
    value: dict[str, Any] = {
        "schema_version": SCHEMA,
        "state": state,
        "observed_at": now.isoformat(),
        "formal_experiments_allowed": state == "PASSED",
        "dataset_id": contract["dataset_id"],
        "contract_sha256": file_hash(root / "contract.json"),
        "manifest_sha256": file_hash(root / "manifest.json"),
        "verifier_source_sha256": file_hash(Path(__file__)),
        "instrument_count": len(selected),
        "actual_covered_instruments": covered,
        "first_session": days[0],
        "last_session": days[-1],
        "rows_checked": rows_checked,
        "bytes_verified": bytes_verified,
        "market_benchmark": benchmark,
        "reasons": dict(findings),
        "daily_counts": [
            {"date": day, **dict(counters[day]), "exclusion_reasons": dict(exclusions[day])}
            for day in days
        ],
        "historical_pit_certified": False,
        "live_trading_enabled": False,
        "account_action": False,
        "external_order_transmission": False,
        "limitations": [
            "RETROSPECTIVE_VENDOR_HISTORY_NOT_CERTIFIED_POINT_IN_TIME",
            "TRADE_ELIGIBILITY_IS_NOT_ACCOUNT_OR_POSITION_SELLABILITY",
        ],
    }
    value["evidence_sha256"] = _digest(value)
    path = output_path or root / ACCEPTANCE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    return {**value, "acceptance_sha256": file_hash(path)}
