"""Synthetic counterexamples; no fixture is accepted vendor data or real coverage."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy

import pytest

from qtrade.market_data import akshare_supplement as admission

DAYS = ["2026-10-27", "2026-10-28", "2026-10-29", "2026-10-30"]
NOW = "2026-11-04T20:00:00+08:00"
PIN = "a" * 64


def capture(source="AKSHARE_SINA", adjustment="RAW", http=True, symbol="SH600000"):
    rows = [
        {
            "date": day,
            "open": "10.00",
            "high": "11.00",
            "low": "9.00",
            "close": "10.50",
            "volume": 123456,
            "amount": "1234567.89",
        }
        for day in DAYS
    ]
    if adjustment == "HFQ":
        for row in rows:
            for field in admission.PRICE_FIELDS:
                row[field] = str(admission.Decimal(row[field]) * 10)
    if source == "AKSHARE_EASTMONEY":
        rows = [{admission.EM[key]: value for key, value in row.items()} for row in rows]
    raw = b"ACTUAL_BYTES_FIXTURE_NOT_A_VENDOR_RESPONSE"
    result = {
        "source_id": source,
        "function": admission.SOURCES[source],
        "sdk_version": "1.18.84",
        "sdk_sources": {"akshare/stock/reviewed.py": PIN},
        "adjustment": adjustment,
        "instrument": symbol,
        "units": {"price": "CNY", "volume": "SHARES", "amount": "CNY"},
        "observed_at": NOW,
        "rows": rows,
        "capture_receipt_sha256": PIN,
        "frame_receipt_sha256": admission.digest(rows),
    }
    if http:
        result["raw_http"] = [
            {
                "body": raw,
                "body_sha256": hashlib.sha256(raw).hexdigest(),
                "request_sha256": PIN,
                "received_at": NOW,
            }
        ]
    return result


def normalized(value=None):
    value = capture() if value is None else value
    return admission.normalize(
        value, expected_symbol=value["instrument"], expected_sessions=DAYS, audit_now=NOW
    )


def primary():
    rows = deepcopy(capture()["rows"])
    for row in rows:
        row.update(instrument="SH600000", source_receipt_sha256=PIN)
        row.update(
            {
                "hfq_" + field: str(admission.Decimal(row[field]) * 10)
                for field in admission.PRICE_FIELDS
            }
        )
    return rows


def permission(packet, fields=None, tolerances=None):
    fields = ["volume", "amount"] if fields is None else fields
    return {
        "source_id": packet["source_id"],
        "function": admission.SOURCES[packet["source_id"]],
        "sdk_version": "1.18.84",
        "instrument": packet["instrument"],
        "sdk_sources": packet["field_lineage"]["close"]["sdk_sources"],
        "input_units": {"price": "CNY", "volume": "SHARES", "amount": "CNY"},
        "authorization_receipt_sha256": PIN,
        "fields": fields,
        "minimum_overlap_sessions": 3,
        "tolerances": tolerances or {},
        "primary_dataset_id": "baostock-original",
        "new_dataset_id": "supplement-new-v1",
        "required_hfq_sessions": DAYS,
    }


def candidate(rows, packet, **overrides):
    args = {
        "permission": permission(packet),
        "primary_dataset_id": "baostock-original",
        "new_dataset_id": "supplement-new-v1",
        "required_hfq_sessions": DAYS,
        "hfq_packet": normalized(capture(adjustment="HFQ")),
        "statuses": {
            day: {
                "instrument": "SH600000",
                "candidate": True,
                "list_state": "LISTED",
                "tradestatus": "1",
                "is_st": "0",
                "source_receipt_sha256": PIN,
            }
            for day in DAYS
        },
    }
    return admission.candidate(rows, packet, **(args | overrides))


def test_normalize_preserves_per_field_source_adjustment_sdk_frame_and_http_lineage():
    value = capture(adjustment="HFQ")
    packet = normalized(value)
    assert packet["rows"][0]["values"]["open"] == "100.00"
    assert packet["field_lineage"]["open"]["adjustment"] == "HFQ"
    assert packet["field_lineage"]["volume"]["adjustment"] == "RAW"
    assert packet["field_lineage"]["amount"]["unit"] == "CNY"
    assert packet["field_lineage"]["open"]["frame_receipt_sha256"] == value["frame_receipt_sha256"]
    assert packet["raw_http_present_and_hash_checked"] is True
    assert packet["sdk_sources_physically_verified_here"] is packet["accepted_dataset"] is False


def test_explicit_unit_conversion_has_no_ratio_driven_autocorrection():
    value = capture(source="AKSHARE_EASTMONEY")
    value["units"].update(volume="LOTS_100_SHARES", amount="THOUSAND_CNY")
    packet = normalized(value)
    assert packet["rows"][0]["values"]["volume"] == "12345600"
    assert packet["rows"][0]["values"]["amount"] == "1234567890.00"
    assert packet["unit_selection_inferred_from_ratio"] is False


def test_embedded_eastmoney_stock_code_cannot_contradict_requested_symbol():
    value = capture(source="AKSHARE_EASTMONEY")
    value["rows"][0]["股票代码"] = "600001"
    value["frame_receipt_sha256"] = admission.digest(value["rows"])
    with pytest.raises(ValueError, match="ROW_INSTRUMENT"):
        normalized(value)


def test_fractional_share_volume_and_empty_http_body_do_not_pass_as_source_evidence():
    value = capture()
    value["rows"][0]["volume"] = "1.5"
    value["frame_receipt_sha256"] = admission.digest(value["rows"])
    with pytest.raises(ValueError, match="FRACTIONAL_RAW_SHARES"):
        normalized(value)
    value = capture()
    value["raw_http"][0]["body"] = b""
    value["raw_http"][0]["body_sha256"] = hashlib.sha256(b"").hexdigest()
    with pytest.raises(ValueError, match="RAW_HTTP_RECEIPT"):
        normalized(value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("high", 9),
        ("low", 10.1),
        ("open", 0),
        ("volume", -1),
        ("amount", -1),
        ("close", math.nan),
        ("high", math.inf),
        ("volume", True),
    ],
)
def test_bad_ohlc_negative_quantity_nonfinite_and_boolean_values_are_rejected(field, value):
    record = capture()
    record["rows"][0][field] = value
    with pytest.raises(ValueError):
        record["frame_receipt_sha256"] = admission.digest(record["rows"])
        normalized(record)


@pytest.mark.parametrize(
    "change", ["duplicate", "date", "symbol", "frame", "http", "clock", "sdk", "units"]
)
def test_wrong_identity_date_duplicate_and_lineage_fail_closed(change):
    value = capture()
    if change == "duplicate":
        value["rows"].append(dict(value["rows"][0]))
    elif change == "date":
        value["rows"][0]["date"] = "2026-10-31"
    elif change == "symbol":
        value["instrument"] = "SZ000001"
    elif change == "frame":
        value["frame_receipt_sha256"] = "b" * 64
    elif change == "http":
        value["raw_http"][0]["body"] += b"tamper"
    elif change == "clock":
        value["observed_at"] = "2026-11-05T20:00:00+08:00"
    elif change == "sdk":
        value["sdk_version"] = "latest"
    else:
        value["units"]["volume"] = "auto"
    if change in {"duplicate", "date"}:
        value["frame_receipt_sha256"] = admission.digest(value["rows"])
    with pytest.raises(ValueError):
        admission.normalize(
            value, expected_symbol="SH600000", expected_sessions=DAYS, audit_now=NOW
        )


def test_sdk_frame_without_http_is_diagnostic_and_cannot_be_review_ready():
    packet = normalized(capture(http=False))
    rows = primary()
    rows[-1]["volume"] = None
    result = candidate(rows, packet)
    assert len(result["raw_gap_proposals"]) == 1
    assert result["gates"]["raw_http_present_and_hash_checked"] is False
    assert result["ready_for_independent_dataset_review"] is result["accepted_dataset"] is False


def test_missing_dates_remain_missing_and_do_not_acquire_forward_filled_values():
    value = capture()
    value["rows"].pop(1)
    value["frame_receipt_sha256"] = admission.digest(value["rows"])
    packet = normalized(value)
    assert packet["missing_sessions"] == [DAYS[1]]
    report = admission.compare(primary(), packet)
    assert report["counts"]["open"]["SUPPLEMENT_MISSING"] == 1


def test_narrow_summary_is_not_promoted_to_a_complete_sdk_frame():
    value = capture(http=False)
    for row in value["rows"]:
        del row["high"]
        del row["low"]
    value["frame_receipt_sha256"] = admission.digest(value["rows"])
    with pytest.raises(ValueError, match="REQUIRED_ROW_FIELDS"):
        normalized(value)


def test_candidate_requires_complete_raw_bar_and_enough_exact_price_overlap():
    rows = primary()
    rows[-1]["volume"] = None
    rows[-1]["amount"] = None
    packet = normalized()
    result = candidate(rows, packet, permission=permission(packet, fields=["volume"]))
    assert len(result["raw_gap_proposals"]) == 1
    assert result["gates"]["merged_raw_bar_complete_and_consistent"] is False
    assert result["ready_for_independent_dataset_review"] is False
    rows = primary()
    rows[-1]["volume"] = None
    rows[0]["high"] = None
    rows[1]["high"] = None
    result = candidate(rows, packet)
    assert result["gates"]["overlap_raw_price_context_exact"] is False
    assert result["ready_for_independent_dataset_review"] is False


def test_tencent_sz000_index_branch_100x_volume_error_is_rejected_not_repaired():
    value = capture(source="AKSHARE_TENCENT", symbol="SZ000001")
    for row in value["rows"]:
        row["volume"] = 1234
    value["frame_receipt_sha256"] = admission.digest(value["rows"])
    rows = primary()
    for row in rows:
        row["instrument"] = "SZ000001"
        row["volume"] = 123400
    packet = normalized(value)
    report = admission.compare(rows, packet)
    assert packet["tencent_sz000_volume_branch_requires_symbol_unit_review"] is True
    assert report["counts"]["volume"]["DIFFERENT"] == 4
    assert all("100X" in row["diagnostic"] for row in report["cells"] if row["field"] == "volume")
    assert report["ratio_used_to_choose_units_or_rebase_hfq"] is False
    assert packet["rows"][0]["values"]["volume"] == "1234"


def test_tolerances_are_explicit_bounded_and_do_not_make_prices_or_units_fungible():
    value = capture()
    value["rows"][0]["amount"] = "1234568.00"
    value["frame_receipt_sha256"] = admission.digest(value["rows"])
    packet = normalized(value)
    assert admission.compare(primary(), packet)["counts"]["amount"]["DIFFERENT"] == 1
    assert (
        admission.compare(primary(), packet, tolerances={"amount": ".50"})["counts"]["amount"][
            "WITHIN_DECLARED_TOLERANCE"
        ]
        == 1
    )
    for tolerances in ({"close": ".01"}, {"volume": 101}, {"amount": 101}, {"unknown": 0}):
        with pytest.raises(ValueError):
            admission.compare(primary(), packet, tolerances=tolerances)


@pytest.mark.parametrize("scales", [["1.03686", "1.02877", "1.02761", "1.01954"], ["1.3011"] * 4])
def test_nonproportional_or_even_constant_different_hfq_is_not_rebased(scales):
    value = capture(adjustment="HFQ")
    for row, scale in zip(value["rows"], scales, strict=True):
        for field in admission.PRICE_FIELDS:
            row[field] = str(admission.Decimal(row[field]) * admission.Decimal(scale))
    value["frame_receipt_sha256"] = admission.digest(value["rows"])
    rows = primary()
    rows[-1]["volume"] = None
    result = candidate(rows, normalized(), hfq_packet=normalized(value))
    assert result["gates"]["entire_declared_hfq_segment_exact_without_rebase"] is False
    assert result["ready_for_independent_dataset_review"] is False
    assert result["hfq_comparison"]["ratio_used_to_choose_units_or_rebase_hfq"] is False


@pytest.mark.parametrize(
    "status",
    [
        {},
        None,
        {"tradestatus": "1", "is_st": "0"},
        {
            "candidate": True,
            "list_state": "LISTED",
            "tradestatus": "1",
            "is_st": None,
            "instrument": "SH600000",
            "source_receipt_sha256": PIN,
        },
    ],
)
def test_status_absence_or_unknown_never_implies_a_tradable_non_st_security(status):
    rows = primary()
    rows[-1]["volume"] = None
    result = candidate(rows, normalized(), statuses={DAYS[-1]: status})
    assert result["gates"]["explicit_daily_listing_st_and_trade_status"] is False
    assert result["qualification_by_day"][DAYS[-1]] is False


def test_new_version_gap_proposal_keeps_primary_conflict_and_original_archive_bytes(tmp_path):
    rows = primary()
    rows[-1]["volume"] = None
    source = tmp_path / "original.json"
    source.write_text(json.dumps(rows), encoding="utf-8")
    before_bytes, before_rows = source.read_bytes(), deepcopy(rows)
    packet = normalized()
    result = candidate(rows, packet)
    assert result["ready_for_independent_dataset_review"] is True  # Only synthetic review gates.
    assert result["accepted_dataset"] is result["paper_or_live_authority"] is False
    assert result["status_receipt_sha256_by_day"] == {DAYS[-1]: PIN}
    assert result["primary_cells_overwritten"] == 0 and len(result["raw_gap_proposals"]) == 1
    assert result["raw_gap_proposals"][0]["field"] == "volume"
    assert source.read_bytes() == before_bytes and rows == before_rows
    conflict = deepcopy(rows)
    conflict[0]["volume"] = 999999
    blocked = candidate(conflict, packet)
    assert blocked["field_overlap_admission"]["volume"] is False
    assert blocked["raw_gap_proposals"] == []
    with pytest.raises(ValueError, match="NEW_DATASET_VERSION_REQUIRED"):
        candidate(rows, packet, new_dataset_id="baostock-original")


def test_permission_and_full_hfq_scope_cannot_be_silently_expanded_or_shortened():
    rows = primary()
    rows[-1]["volume"] = None
    packet = normalized()
    allowed = permission(packet)
    allowed["instrument"] = "SZ000001"
    with pytest.raises(ValueError, match="EXPLICIT_SOURCE_PERMISSION"):
        candidate(rows, packet, permission=allowed)
    allowed = permission(packet)
    allowed["required_hfq_sessions"] = DAYS[:3]
    with pytest.raises(ValueError, match="PERMITTED_FULL_SEGMENT"):
        candidate(rows, packet, permission=allowed)
    changed = deepcopy(packet)
    changed["rows"][0]["values"]["close"] = "100"
    with pytest.raises(ValueError, match="PACKET_CHANGED"):
        admission.compare(rows, changed)
