"""Pure AKShare supplement review; BaoStock remains the primary source.

No network, SDK import, file write or dataset acceptance occurs here. A decoded
SDK-frame receipt is valid diagnostic evidence, but is not a raw HTTP receipt.
Explicit units are converted deterministically; ratios can reject a unit error,
never choose units or transform HFQ prices. Existing primary cells always win.
Candidates belong only to a separately identified dataset and remain subject to
physical source review, full-segment HFQ equality and explicit daily status.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

SCHEMA = "qtrade.akshare-supplement-review.v1"
SDK_VERSION = "1.18.84"
RAW_FIELDS = ("open", "high", "low", "close", "volume", "amount")
PRICE_FIELDS = RAW_FIELDS[:4]
SOURCES = {
    "AKSHARE_TENCENT": "stock_zh_a_hist_tx",
    "AKSHARE_SINA": "stock_zh_a_daily",
    "AKSHARE_EASTMONEY": "stock_zh_a_hist",
}
EM = dict(
    zip(
        ("date", *RAW_FIELDS),
        ("日期", "开盘", "最高", "最低", "收盘", "成交量", "成交额"),
        strict=True,
    )
)
SHANGHAI = timezone(timedelta(hours=8))


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("AKSHARE_SUPPLEMENT_" + code)


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _pin(value: Any) -> bool:
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _number(value: Any, *, positive: bool = False) -> Decimal:
    require(type(value) in {int, float, str}, "NUMERIC_TYPE")
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("AKSHARE_SUPPLEMENT_NUMERIC_VALUE") from error
    require(result.is_finite() and (result > 0 if positive else result >= 0), "NUMERIC_VALUE")
    return result


def _day(value: Any) -> str:
    require(type(value) is str, "SESSION")
    if len(value) > 10:
        require(
            re.fullmatch(r"\d{4}-\d{2}-\d{2}T00:00:00(?:\.000)?", value) is not None, "SESSION_TIME"
        )
        value = value[:10]
    require(date.fromisoformat(value).isoformat() == value, "SESSION")
    return value


def _sessions(values: Any) -> list[str]:
    require(type(values) is list and bool(values), "SESSIONS")
    result = [_day(value) for value in values]
    require(result == sorted(set(result)), "SESSION_ORDER_OR_DUPLICATE")
    return result


def _clock(value: Any) -> datetime:
    require(type(value) is str, "CLOCK")
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None and result.utcoffset() is not None, "CLOCK_TIMEZONE")
    return result


def _geometry(values: dict[str, str]) -> None:
    o, h, low, c = (_number(values[field], positive=True) for field in PRICE_FIELDS)
    require(low <= min(o, c) <= max(o, c) <= h, "OHLC_BOUNDS")


def normalize(
    capture: dict[str, Any], *, expected_symbol: str, expected_sessions: list[str], audit_now: str
) -> dict[str, Any]:
    """Normalize a captured SDK frame; raw_http bodies are optional diagnostics.

    Capture must supply source_id/function/sdk_version/sdk_sources/adjustment,
    instrument/units/observed_at/rows/frame_receipt_sha256/capture_receipt_sha256.
    frame_receipt_sha256 is the canonical JSON rows digest, not a claim to hash
    original HTTP/file bytes. capture_receipt_sha256 pins the retained external
    capture receipt, whose physical verification remains the caller's duty.
    raw_http, if supplied,
    consists of actual bytes plus body_sha256/request_sha256/received_at.
    SDK source pins must be physically verified by the later caller; this pure
    function verifies only their structure and equality to explicit permission.
    """
    source, adjustment = capture.get("source_id"), capture.get("adjustment")
    require(
        type(source) is str and source in SOURCES and capture.get("function") == SOURCES[source],
        "SOURCE_FUNCTION",
    )
    require(capture.get("sdk_version") == SDK_VERSION, "SDK_VERSION")
    require(adjustment in {"RAW", "HFQ"}, "ADJUSTMENT")
    require(
        type(expected_symbol) is str
        and re.fullmatch(r"(?:SH|SZ)\d{6}", expected_symbol) is not None
        and capture.get("instrument") == expected_symbol,
        "INSTRUMENT",
    )
    sessions = _sessions(expected_sessions)
    observed, now = _clock(capture["observed_at"]), _clock(audit_now)
    require(
        observed <= now and sessions[-1] <= observed.astimezone(SHANGHAI).date().isoformat(),
        "FUTURE_SOURCE_CLOCK_OR_SESSION",
    )
    pins = capture.get("sdk_sources")
    require(
        type(pins) is dict
        and bool(pins)
        and all(
            type(name) is str
            and name.startswith("akshare/")
            and name.endswith(".py")
            and ".." not in name.split("/")
            and "\\" not in name
            and _pin(pin)
            for name, pin in pins.items()
        ),
        "SDK_SOURCE_PINS",
    )
    units = capture.get("units")
    require(
        type(units) is dict
        and set(units) == {"price", "volume", "amount"}
        and units["price"] == "CNY"
        and units["volume"] in {"SHARES", "LOTS_100_SHARES"}
        and units["amount"] in {"CNY", "THOUSAND_CNY"},
        "EXPLICIT_UNITS_REQUIRED",
    )
    rows = capture.get("rows")
    require(
        type(rows) is list
        and _pin(capture.get("frame_receipt_sha256"))
        and _pin(capture.get("capture_receipt_sha256")),
        "FRAME_RECEIPT",
    )
    require(digest(rows) == capture["frame_receipt_sha256"], "FRAME_RECEIPT_CHANGED")
    raw_http = capture.get("raw_http", [])
    require(type(raw_http) is list, "RAW_HTTP_RECEIPT")
    bodies = []
    for body in raw_http:
        require(
            type(body) is dict
            and type(body.get("body")) is bytes
            and bool(body["body"])
            and _pin(body.get("body_sha256"))
            and _pin(body.get("request_sha256")),
            "RAW_HTTP_RECEIPT",
        )
        require(
            hashlib.sha256(body["body"]).hexdigest() == body["body_sha256"]
            and _clock(body["received_at"]) <= observed,
            "RAW_HTTP_BYTES_OR_CLOCK",
        )
        bodies.append(
            {key: body[key] for key in ("body_sha256", "request_sha256", "received_at")}
            | {"bytes": len(body["body"])}
        )
    column_map = EM if source == "AKSHARE_EASTMONEY" else {k: k for k in ("date", *RAW_FIELDS)}
    normalized, days = [], []
    for row in rows:
        require(
            type(row) is dict and all(name in row for name in column_map.values()),
            "REQUIRED_ROW_FIELDS",
        )
        if source == "AKSHARE_EASTMONEY" and "股票代码" in row:
            require(row["股票代码"] == expected_symbol[2:], "ROW_INSTRUMENT")
        day = _day(row[column_map["date"]])
        require(day in sessions, "ROW_OUTSIDE_REQUESTED_SESSIONS")
        values = {
            field: _number(row[column_map[field]], positive=field in PRICE_FIELDS)
            for field in RAW_FIELDS
        }
        if units["volume"] == "LOTS_100_SHARES":
            values["volume"] *= 100
        require(values["volume"] == values["volume"].to_integral_value(), "FRACTIONAL_RAW_SHARES")
        if units["amount"] == "THOUSAND_CNY":
            values["amount"] *= 1000
        canonical = {field: str(value) for field, value in values.items()}
        _geometry(canonical)
        normalized.append({"instrument": expected_symbol, "date": day, "values": canonical})
        days.append(day)
    require(days == sorted(set(days)), "ROW_ORDER_OR_DUPLICATE")
    field_lineage = {
        field: {
            "source_id": source,
            "function": SOURCES[source],
            "adjustment": adjustment if field in PRICE_FIELDS else "RAW",
            "unit": "SHARES" if field == "volume" else "CNY",
            "original_declared_unit": units["price" if field in PRICE_FIELDS else field],
            "sdk_version": SDK_VERSION,
            "sdk_sources": dict(pins),
            "frame_receipt_sha256": capture["frame_receipt_sha256"],
            "frame_receipt_digest_kind": "CANONICAL_SDK_FRAME_ROWS_NOT_HTTP_BYTES",
            "capture_receipt_sha256": capture["capture_receipt_sha256"],
            "raw_http": bodies,
            "observed_at": capture["observed_at"],
        }
        for field in RAW_FIELDS
    }
    result = {
        "schema_version": SCHEMA,
        "source_id": source,
        "adjustment": adjustment,
        "instrument": expected_symbol,
        "expected_sessions": sessions,
        "rows": normalized,
        "missing_sessions": sorted(set(sessions) - set(days)),
        "field_lineage": field_lineage,
        "raw_http_present_and_hash_checked": bool(bodies),
        "sdk_sources_physically_verified_here": False,
        "tencent_sz000_volume_branch_requires_symbol_unit_review": (
            source == "AKSHARE_TENCENT" and expected_symbol.startswith("SZ000")
        ),
        "unit_selection_inferred_from_ratio": False,
        "hfq_rebased_or_filled": False,
        "accepted_dataset": False,
    }
    return {**result, "packet_sha256": digest(result)}


def _packet(value: dict[str, Any]) -> None:
    require(
        value.get("schema_version") == SCHEMA
        and value.get("packet_sha256")
        == digest({k: v for k, v in value.items() if k != "packet_sha256"}),
        "PACKET_CHANGED",
    )


def _primary(rows: list[dict[str, Any]], symbol: str) -> dict[str, Any]:
    require(type(rows) is list, "PRIMARY_ROWS")
    result = {}
    for row in rows:
        require(
            type(row) is dict
            and row.get("instrument") == symbol
            and _pin(row.get("source_receipt_sha256")),
            "PRIMARY_LINEAGE",
        )
        day = _day(row["date"])
        require(day not in result, "PRIMARY_DUPLICATE")
        values = {}
        for key in (*RAW_FIELDS, *("hfq_" + field for field in PRICE_FIELDS)):
            value = row.get(key)
            values[key] = (
                None
                if value is None
                else str(_number(value, positive=key not in {"volume", "amount"}))
            )
        if all(values[field] is not None for field in PRICE_FIELDS):
            _geometry(values)
        result[day] = {"values": values, "source_receipt_sha256": row["source_receipt_sha256"]}
    return result


def compare(
    primary_rows: list[dict[str, Any]],
    packet: dict[str, Any],
    *,
    tolerances: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare only; tolerances must be declared before results are examined.

    Default EXACT for all fields. OHLC/HFQ price tolerances stay zero; explicit
    volume/amount tolerances may be at most100 shares/100 CNY. A near100x volume
    mismatch is always rejected, never corrected, even if a tolerance covers it.
    """
    _packet(packet)
    primary = _primary(primary_rows, packet["instrument"])
    supplied = {} if tolerances is None else tolerances
    require(type(supplied) is dict and set(supplied) <= set(RAW_FIELDS), "TOLERANCE_FIELDS")
    limits = {field: _number(supplied.get(field, 0)) for field in RAW_FIELDS}
    require(
        all(limits[f] == 0 for f in PRICE_FIELDS)
        and limits["volume"] <= 100
        and limits["amount"] <= 100,
        "TOLERANCE_BOUNDS",
    )
    cells, counts = [], {
        field: {
            "EXACT": 0,
            "WITHIN_DECLARED_TOLERANCE": 0,
            "DIFFERENT": 0,
            "PRIMARY_MISSING": 0,
            "SUPPLEMENT_MISSING": 0,
        }
        for field in RAW_FIELDS
    }
    supplementary = {row["date"]: row["values"] for row in packet["rows"]}
    for day in packet["expected_sessions"]:
        for field in RAW_FIELDS:
            key = (
                "hfq_" + field if packet["adjustment"] == "HFQ" and field in PRICE_FIELDS else field
            )
            left = primary.get(day, {}).get("values", {}).get(key)
            right = supplementary.get(day, {}).get(field)
            diagnostic = None
            if right is None:
                state = "SUPPLEMENT_MISSING"
            elif left is None:
                state = "PRIMARY_MISSING"
            else:
                a, b = Decimal(left), Decimal(right)
                ratio = b / a if a else None
                if (
                    field == "volume"
                    and ratio is not None
                    and (
                        Decimal("99") <= ratio <= Decimal("101")
                        or Decimal("0.0099") <= ratio <= Decimal("0.0101")
                    )
                ):
                    diagnostic = "POSSIBLE_100X_VOLUME_UNIT_MISMATCH_NO_AUTOCORRECTION"
                state = (
                    "EXACT"
                    if a == b
                    else (
                        "WITHIN_DECLARED_TOLERANCE"
                        if abs(a - b) <= limits[field] and diagnostic is None
                        else "DIFFERENT"
                    )
                )
            counts[field][state] += 1
            cells.append(
                {
                    "instrument": packet["instrument"],
                    "date": day,
                    "field": field,
                    "adjustment": packet["field_lineage"][field]["adjustment"],
                    "primary": left,
                    "supplement": right,
                    "state": state,
                    "diagnostic": diagnostic,
                }
            )
    result = {
        "schema_version": SCHEMA,
        "packet_sha256": packet["packet_sha256"],
        "primary_rows_sha256": digest(primary_rows),
        "counts": counts,
        "cells": cells,
        "tolerances": {k: str(v) for k, v in limits.items()},
        "ratio_used_to_choose_units_or_rebase_hfq": False,
        "accepted_dataset": False,
    }
    return {**result, "comparison_sha256": digest(result)}


def candidate(
    primary_rows: list[dict[str, Any]],
    packet: dict[str, Any],
    *,
    permission: dict[str, Any],
    primary_dataset_id: str,
    new_dataset_id: str,
    required_hfq_sessions: list[str],
    hfq_packet: dict[str, Any] | None = None,
    statuses: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Propose raw gaps only. No candidate is an accepted dataset or trade grant.

    Permission binds source/function/symbol/SDK source pins/explicit input units,
    fields, tolerance and minimum overlap. Raw HTTP must exist for a review-ready
    proposal. Full HFQ scope is declared independently; six recent overlap rows
    must never substitute for an entire model/preparation segment.
    """
    _packet(packet)
    require(packet["adjustment"] == "RAW", "RAW_CANDIDATES_ONLY")
    require(
        type(primary_dataset_id) is str
        and type(new_dataset_id) is str
        and bool(primary_dataset_id)
        and bool(new_dataset_id)
        and new_dataset_id != primary_dataset_id,
        "NEW_DATASET_VERSION_REQUIRED",
    )
    lineage = packet["field_lineage"]
    require(
        type(permission) is dict
        and permission.get("source_id") == packet["source_id"]
        and permission.get("instrument") == packet["instrument"]
        and permission.get("function") == SOURCES[packet["source_id"]]
        and permission.get("sdk_version") == SDK_VERSION
        and permission.get("sdk_sources") == lineage["close"]["sdk_sources"]
        and permission.get("input_units")
        == {
            "price": lineage["close"]["original_declared_unit"],
            "volume": lineage["volume"]["original_declared_unit"],
            "amount": lineage["amount"]["original_declared_unit"],
        }
        and _pin(permission.get("authorization_receipt_sha256")),
        "EXPLICIT_SOURCE_PERMISSION",
    )
    allowed = permission.get("fields")
    overlap = permission.get("minimum_overlap_sessions")
    require(
        type(allowed) is list
        and bool(allowed)
        and len(allowed) == len(set(allowed))
        and all(field in RAW_FIELDS for field in allowed),
        "PERMITTED_FIELDS",
    )
    require(type(overlap) is int and 3 <= overlap <= 61, "MINIMUM_OVERLAP")
    report = compare(primary_rows, packet, tolerances=permission.get("tolerances"))
    field_ok = {
        field: report["counts"][field]["DIFFERENT"] == 0
        and report["counts"][field]["SUPPLEMENT_MISSING"] == 0
        and report["counts"][field]["EXACT"] + report["counts"][field]["WITHIN_DECLARED_TOLERANCE"]
        >= overlap
        for field in allowed
    }
    proposals = [
        {
            "instrument": cell["instrument"],
            "date": cell["date"],
            "field": cell["field"],
            "value": cell["supplement"],
            "lineage": lineage[cell["field"]],
        }
        for cell in report["cells"]
        if cell["field"] in allowed
        and field_ok[cell["field"]]
        and cell["state"] == "PRIMARY_MISSING"
    ]
    scope = _sessions(required_hfq_sessions)
    require(
        permission.get("primary_dataset_id") == primary_dataset_id
        and permission.get("new_dataset_id") == new_dataset_id
        and permission.get("required_hfq_sessions") == scope
        and set(row["date"] for row in proposals) <= set(scope),
        "PERMITTED_FULL_SEGMENT",
    )
    hfq_ok, hfq_report = False, None
    if hfq_packet is not None:
        _packet(hfq_packet)
        require(
            hfq_packet["source_id"] == packet["source_id"]
            and hfq_packet["instrument"] == packet["instrument"]
            and hfq_packet["adjustment"] == "HFQ"
            and hfq_packet["field_lineage"]["close"]["sdk_sources"]
            == lineage["close"]["sdk_sources"]
            and hfq_packet["expected_sessions"] == scope,
            "HFQ_FULL_SEGMENT_BINDING",
        )
        hfq_report = compare(primary_rows, hfq_packet)
        hfq_ok = all(hfq_report["counts"][field]["EXACT"] == len(scope) for field in PRICE_FIELDS)
    require(statuses is None or type(statuses) is dict, "STATUS_RECEIPTS")
    qualification, status_pins = {}, {}
    for day in sorted({row["date"] for row in proposals}):
        status = (statuses or {}).get(day, {})
        status = status if type(status) is dict else {}
        status_pins[day] = status.get("source_receipt_sha256")
        qualification[day] = (
            status.get("instrument") == packet["instrument"]
            and status.get("candidate") is True
            and status.get("list_state") == "LISTED"
            and status.get("tradestatus") == "1"
            and status.get("is_st") == "0"
            and _pin(status.get("source_receipt_sha256"))
        )
    primary = _primary(primary_rows, packet["instrument"])
    complete_bars = True
    for day in sorted({row["date"] for row in proposals}):
        merged = dict(primary.get(day, {}).get("values", {}))
        merged.update({row["field"]: row["value"] for row in proposals if row["date"] == day})
        try:
            require(all(merged.get(field) is not None for field in RAW_FIELDS), "MERGED_RAW_BAR")
            _geometry(merged)
        except ValueError:
            complete_bars = False
    gates = {
        "raw_http_present_and_hash_checked": packet["raw_http_present_and_hash_checked"],
        "hfq_raw_http_present_and_hash_checked": hfq_packet is not None
        and hfq_packet["raw_http_present_and_hash_checked"],
        "entire_declared_hfq_segment_exact_without_rebase": hfq_ok,
        "overlap_raw_price_context_exact": all(
            report["counts"][field]["DIFFERENT"] == 0
            and report["counts"][field]["EXACT"] >= overlap
            for field in PRICE_FIELDS
        ),
        "merged_raw_bar_complete_and_consistent": complete_bars,
        "explicit_daily_listing_st_and_trade_status": bool(proposals)
        and all(qualification.values()),
        "new_dataset_version_only": True,
        "explicit_source_permission": True,
    }
    result = {
        "schema_version": SCHEMA,
        "state": "SUPPLEMENT_CANDIDATE_REVIEW_ONLY",
        "primary_source": "BAOSTOCK",
        "primary_dataset_id": primary_dataset_id,
        "new_dataset_id": new_dataset_id,
        "packet_sha256": packet["packet_sha256"],
        "comparison": report,
        "permission_sha256": digest(permission),
        "raw_gap_proposals": proposals,
        "field_overlap_admission": field_ok,
        "gates": gates,
        "qualification_by_day": qualification,
        "status_inputs_sha256": digest(statuses or {}),
        "status_receipt_sha256_by_day": status_pins,
        "hfq_comparison": hfq_report,
        "required_hfq_sessions": scope,
        "ready_for_independent_dataset_review": bool(proposals) and all(gates.values()),
        "primary_cells_overwritten": 0,
        "primary_archive_write_performed": False,
        "sdk_source_physical_verification_still_required": True,
        "accepted_dataset": False,
        "paper_or_live_authority": False,
    }
    return {**result, "candidate_sha256": digest(result)}
