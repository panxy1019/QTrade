"""Pure in-memory status projection design; not accepted by any current operator.

The caller must separately pass original independent full-dataset acceptance.
This function proves only selected raw-byte lineage and a bounded three-day
projection. It does not reissue a recent-status receipt or validate the whole
pool, HFQ, prices, actions, limits, targets, accounts, or risk.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import PurePosixPath

SCHEMA = "qtrade.qlib-core-forward-status-projection-DRAFT.v1"
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,adjustflag,tradestatus,isST"
SHANGHAI = timezone(timedelta(hours=8))


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError(code)


def _pairs(items: list[tuple]) -> dict:
    result = {}
    for key, value in items:
        require(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _decode(blob: bytes) -> dict:
    require(
        type(blob) is bytes and len(blob) <= 32 * 1024 * 1024, "BOUNDED_ORIGINAL_BYTES_REQUIRED"
    )
    value = json.loads(blob, object_pairs_hook=_pairs)
    require(type(value) is dict, "JSON_OBJECT_REQUIRED")
    return value


def _pin(blob: bytes) -> dict:
    return {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


def _clock(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo is not None and stamp.utcoffset() is not None, "AWARE_CLOCK_REQUIRED")
    return stamp


def _capture(record: dict, request: dict, deadline: datetime) -> None:
    require(
        record.get("request") == request
        and record.get("sdk_error_code") == "0"
        and record.get("body_complete") is True
        and record.get("historical_available_at") is None
        and record.get("historical_pit_certified") is False
        and record.get("raw_transport_bytes_captured") is False,
        "ORIGINAL_RAW_CAPTURE_REQUIRED",
    )
    require(
        _clock(record["query_started_at"])
        <= _clock(record["observed_at"])
        <= _clock(record["system_available_at"])
        <= deadline,
        "ORIGINAL_CLOCK_ORDER_OR_DEADLINE",
    )
    rows = record.get("rows")
    require(type(rows) is list and rows, "SOURCE_ROWS_REQUIRED")
    days = []
    for row in rows:
        require(
            type(row) is dict
            and set(row) == set(FIELDS.split(","))
            and row["code"] == request["code"]
            and row["adjustflag"] == "3",
            "RAW_ROW_IDENTITY",
        )
        require(
            str(date.fromisoformat(row["date"])) == row["date"]
            and request["start_date"] <= row["date"] <= request["end_date"],
            "SOURCE_DATE_RANGE",
        )
        days.append(row["date"])
    require(days == sorted(set(days)), "DUPLICATE_OR_UNSORTED_SOURCE_DAYS")


def project_status(
    *,
    aggregate_bytes: bytes,
    fragment_blobs: dict[str, bytes],
    manifest_pins: dict[str, dict],
    aggregate_name: str,
    expected_code: str,
    expected_days: list[str],
    accepted_at: str,
    deadline: str,
    expected_selected_pins: dict[str, dict],
) -> dict:
    """No I/O. Preserve original requests/clocks and select exactly three rows.

    deadline is the separately frozen input deadline, not datetime.now(). For an
    existing same-day EOD reader, compatibility remains false for late captures.
    expected_days must come from the pinned exchange calendar in the future plan.
    """
    require(
        re.fullmatch(r"(?:sh\.60[0135]|sz\.00[0123])\d{3}", expected_code) is not None,
        "EXPLICIT_MAIN_BOARD_CODE_REQUIRED",
    )
    require(
        len(expected_days) == 3
        and expected_days == sorted(set(expected_days))
        and all(str(date.fromisoformat(day)) == day for day in expected_days),
        "EXACT_THREE_PREDECLARED_CALENDAR_SESSIONS",
    )
    require(aggregate_name == f"raw/{expected_code}/raw.json", "EXACT_RAW_AGGREGATE_PATH")
    require(
        _pin(aggregate_bytes)
        == manifest_pins.get(aggregate_name)
        == expected_selected_pins.get(aggregate_name),
        "AGGREGATE_PHYSICAL_PIN",
    )
    boundary, accepted = _clock(deadline), _clock(accepted_at)
    require(accepted <= boundary, "ACCEPTANCE_AFTER_INPUT_DEADLINE")
    source = _decode(aggregate_bytes)
    request = source["request"]
    require(
        request
        == {
            "code": expected_code,
            "fields": FIELDS,
            "start_date": request["start_date"],
            "end_date": expected_days[-1],
            "frequency": "d",
            "adjustflag": "3",
        },
        "ORIGINAL_REQUEST_REQUIRED",
    )
    _capture(source, request, accepted)
    require(
        source.get("assembly") == "CONCATENATE_ALL_REQUESTED_ANNUAL_FRAGMENTS_NO_PRICE_FILL",
        "ORIGINAL_ANNUAL_ASSEMBLY_REQUIRED",
    )
    years = range(int(request["start_date"][:4]), int(request["end_date"][:4]) + 1)
    refs = source.get("fragments", [])
    require(len(refs) == len(years) <= 30, "ANNUAL_FRAGMENT_COUNT")
    combined, lineage, clocks = [], {}, []
    selected_clock_records = []
    for year, ref in zip(years, refs, strict=True):
        start = max(request["start_date"], f"{year}-01-01")
        end = min(request["end_date"], f"{year}-12-31")
        name = ref["path"]
        require(
            name == f"fragments/{expected_code}/raw/{year}.json"
            and PurePosixPath(name).as_posix() == name
            and (ref["start"], ref["end"]) == (start, end),
            "FRAGMENT_EXACT_PATH_OR_WINDOW",
        )
        blob = fragment_blobs[name]
        pin = _pin(blob)
        require(
            pin
            == {"bytes": ref["bytes"], "sha256": ref["sha256"]}
            == manifest_pins.get(name)
            == expected_selected_pins.get(name),
            "FRAGMENT_PHYSICAL_PIN",
        )
        part = _decode(blob)
        _capture(part, {**request, "start_date": start, "end_date": end}, accepted)
        require(
            ref.get("body_complete") is True
            and part.get("transport_diagnostics") == ""
            and type(part.get("sdk_terminal_page_rows")) is int
            and type(part.get("sdk_page_size")) is int
            and 0 <= part["sdk_terminal_page_rows"] < part["sdk_page_size"]
            and ref["observed_at"] == part["observed_at"],
            "FRAGMENT_INCOMPLETE_OR_CLOCK_CHANGED",
        )
        combined.extend(part["rows"])
        lineage[name] = {
            **pin,
            "original_request": deepcopy(part["request"]),
            **{
                key: part[key] for key in ("query_started_at", "observed_at", "system_available_at")
            },
        }
        clocks.append(_clock(part["observed_at"]))
        if any(row["date"] in expected_days for row in part["rows"]):
            selected_clock_records.append(part)
    require(
        combined == source["rows"] and max(clocks) == _clock(source["observed_at"]),
        "ASSEMBLY_DRIFT",
    )
    selected = [row for row in combined if row["date"] in expected_days]
    require([row["date"] for row in selected] == expected_days, "THREE_DAY_COVERAGE_INCOMPLETE")
    for row in selected:
        require(
            all(row[key] in {"0", "1"} for key in ("tradestatus", "isST")),
            "EXPLICIT_FLAGS_REQUIRED",
        )
        values = {}
        for key in ("open", "high", "low", "close", "preclose", "volume", "amount"):
            try:
                values[key] = Decimal(row[key])
            except (InvalidOperation, TypeError):
                raise ValueError("ORIGINAL_STATUS_NUMBER_INVALID") from None
            require(values[key].is_finite() and values[key] >= 0, "ORIGINAL_STATUS_NUMBER_INVALID")
        require(
            values["low"]
            <= min(values["open"], values["close"])
            <= max(values["open"], values["close"])
            <= values["high"],
            "OHLC_RELATION",
        )
        require(
            row["tradestatus"] != "1"
            or all(values[k] > 0 for k in ("open", "high", "low", "close")),
            "TRADING_PRICE_INVALID",
        )
    today = date.fromisoformat(expected_days[-1])
    close = datetime.combine(today, time(15), SHANGHAI)
    same_day = all(
        close <= _clock(item["query_started_at"])
        and _clock(item["observed_at"]).astimezone(SHANGHAI).date() == today
        for item in selected_clock_records
    )
    return {
        "schema_version": SCHEMA,
        "original_aggregate": {
            "path": aggregate_name,
            **_pin(aggregate_bytes),
            "request": deepcopy(request),
            **{
                key: source[key]
                for key in ("query_started_at", "observed_at", "system_available_at")
            },
        },
        "original_fragments": lineage,
        "projected_days": list(expected_days),
        "rows": deepcopy(selected),
        "accepted_at": accepted_at,
        "input_deadline": deadline,
        "same_day_eod_clock_condition": same_day,
        "compatible_with_existing_recent_status_reader": False,
        "historical_available_at": None,
        "historical_pit_certified": False,
        "execution_admitted": False,
        "future_session_accepted": False,
        "full_dataset_acceptance_checked_by_this_function": False,
        "state": "PURE_PROJECTION_DRAFT_REQUIRES_REVIEWED_READER_AND_FULL_SOURCE_ACCEPTANCE",
    }
