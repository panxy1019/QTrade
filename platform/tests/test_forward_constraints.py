"""Synthetic EOD receipt contracts, separate from the archived real HTTP probes."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research import forward_constraints as constraint
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_paper import ObservedSecurity, ObservedSession
from scripts.collect_pit_evidence import FIELDS

DAY = date(2026, 10, 30)
CLOCK = datetime.combine(DAY, time(16, 30), SHANGHAI)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setattr(constraint, "_now", lambda: CLOCK)
    calendar = Calendar(Path(__file__).resolve().parents[1] / "configs/observer_calendar_2026.json")
    row = {
        "date": str(DAY),
        "code": "sh.600000",
        "open": "10",
        "high": "10.2",
        "low": "9.9",
        "close": "10.1",
        "preclose": "10",
        "volume": "1000000",
        "amount": "10100000",
        "tradestatus": "1",
        "isST": "0",
    }
    status = signed(
        {
            **AUTHORITY,
            "schema_version": "qtrade.recent-status-observation.v1",
            "symbol": "600000",
            "source": "BaoStock raw daily status backfill",
            "request": {"code": "sh.600000", "fields": FIELDS, "adjustflag": "3"},
            "sdk_fields": FIELDS.split(","),
            "sdk_error_code": "0",
            "raw_transport_bytes_captured": False,
            "requested_days_complete": True,
            "observed_at": (CLOCK - timedelta(minutes=1)).isoformat(),
            "system_available_at": (CLOCK - timedelta(minutes=1)).isoformat(),
            "query_started_at": (CLOCK - timedelta(minutes=2)).isoformat(),
            "historical_available_at": None,
            "certified_at_decision": False,
            "rows": [row],
        }
    )
    path = tmp_path / "status.json"
    path.write_text(json.dumps(status))
    raw = ObservedSession(
        DAY,
        date(2026, 10, 29),
        date(2026, 11, 2),
        datetime.combine(DAY, time(9, 30), SHANGHAI),
        datetime.combine(DAY, time(15), SHANGHAI),
        datetime.combine(DAY, time(15, 5), SHANGHAI),
        "calendar",
        "raw-market",
        {
            "SH600000": ObservedSecurity(
                "SH600000",
                "SSE",
                Decimal("10"),
                Decimal("10.1"),
                1000000,
                100,
                Decimal("0.01"),
                None,
                None,
                None,
                None,
                None,
                "raw-row",
                1000000,
            )
        },
    )
    return calendar, path, status, raw


def _capture(inputs, tmp_path, monkeypatch, *, change=None, output=None):
    calendar, _, _, _ = inputs
    quote = {
        "rc": 0,
        "data": {
            "f57": "600000",
            "f59": 2,
            "f86": int(datetime.combine(DAY, time(15), SHANGHAI).timestamp()),
            "f43": 10.1,
            "f46": 10,
            "f60": 10,
            "f51": 11,
            "f52": 9,
        },
    }
    values = {
        "quote": quote,
        "dividend": {
            "resultcode": 200,
            "resultmsg": "success",
            "total": 1,
            "count": 1,
            "records": [
                {"F020D": "2026-07-16", "F018D": "2026-07-15", "F023D": "2026-07-16", "F025D": None}
            ],
        },
        **{
            kind: {"resultcode": 200, "resultmsg": "success", "total": 0, "count": 0, "records": []}
            for kind in ("share_changes", "rights")
        },
    }
    if change:
        change(values)
    requests = constraint._requests("SH600000", DAY, date(2026, 10, 29))

    def fake(method, url):
        kind = next(k for k, v in requests.items() if v == (method, url))
        return json.dumps(values[kind]).encode(), {
            "method": method,
            "url": url,
            "requested_at": CLOCK.isoformat(),
            "observed_at": CLOCK.isoformat(),
            "http_status": 200,
            "error_type": None,
            "account_credentials_used": False,
        }

    monkeypatch.setattr(constraint, "_fetch", fake)
    output = output or tmp_path / "constraints"
    manifest = constraint.collect_constraints(
        instruments=["SH600000"], session=DAY, calendar=calendar, output_root=output
    )
    return output, manifest


def _overlay(inputs, root, **kwargs):
    _, path, _, raw = inputs
    return constraint.overlay_constraints(
        raw_session=raw,
        constraint_root=root,
        constraint_manifest_sha256=file_hash(root / "manifest.json"),
        pilot_instruments=["SH600000"],
        status_records={"SH600000": (path, file_hash(path))},
        now=CLOCK,
        **kwargs,
    )


def test_complete_explicit_queries_join_same_day_flags_without_changing_prices(
    inputs, tmp_path, monkeypatch
):
    root, _ = _capture(inputs, tmp_path, monkeypatch)
    before = {path: path.read_bytes() for path in root.iterdir()}
    result, evidence = _overlay(inputs, root)
    security = result.securities["SH600000"]
    assert security.block_reason() is None
    assert security.suspended is False and security.st is False
    assert security.corporate_action_clear is True
    assert security.upper_limit == Decimal("11") and security.lower_limit == Decimal("9")
    assert security.raw_open == inputs[3].securities["SH600000"].raw_open
    assert security.raw_close == inputs[3].securities["SH600000"].raw_close
    assert security.previous_session_volume == 1000000
    assert result.observed_at == CLOCK > inputs[3].observed_at
    assert evidence["account_started"] is False
    assert "EOD_VENUE_FACTS" in evidence["clock_policy"]
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("kind", ["event", "rights"])
def test_event_or_ambiguous_rights_plan_keeps_existing_execution_block(
    inputs, tmp_path, monkeypatch, kind
):
    def change(values):
        if kind == "event":
            values["dividend"]["records"][0]["F020D"] = str(DAY)
        else:
            values["rights"].update(total=1, count=1, records=[{"SECCODE": "600000"}])

    root, _ = _capture(inputs, tmp_path, monkeypatch, change=change)
    result, _ = _overlay(inputs, root)
    assert result.securities["SH600000"].corporate_action_clear is False
    assert (
        result.securities["SH600000"].block_reason() == "CORPORATE_ACTION_REQUIRES_RECONCILIATION"
    )


@pytest.mark.parametrize(
    "kind",
    [
        "total",
        "pages",
        "missing_date",
        "quote_symbol",
        "quote_day",
        "price_conflict",
        "action_symbol",
    ],
)
def test_incomplete_ambiguous_or_conflicting_sources_never_clear(
    inputs, tmp_path, monkeypatch, kind
):
    def change(values):
        if kind == "total":
            values["dividend"]["total"] = 2
        elif kind == "pages":
            values["share_changes"]["pages"] = 2
        elif kind == "missing_date":
            values["dividend"]["records"][0]["F020D"] = None
        elif kind == "quote_symbol":
            values["quote"]["data"]["f57"] = "600001"
        elif kind == "quote_day":
            values["quote"]["data"]["f86"] -= 86400
        elif kind == "price_conflict":
            values["quote"]["data"]["f43"] = 10.5
        else:
            values["share_changes"].update(
                total=1, count=1, records=[{"SECCODE": "600001", "VARYDATE": str(DAY)}]
            )

    root, _ = _capture(inputs, tmp_path, monkeypatch, change=change)
    with pytest.raises(ValueError, match="FORWARD_CONSTRAINT_"):
        _overlay(inputs, root)


def test_previous_day_status_is_not_carried_forward(inputs, tmp_path, monkeypatch):
    root, _ = _capture(inputs, tmp_path, monkeypatch)
    _, path, status, _ = inputs
    status = {k: v for k, v in status.items() if k != "evidence_sha256"}
    status["rows"][0]["date"] = "2026-10-29"
    path.write_text(json.dumps(signed(status)))
    with pytest.raises(ValueError, match="EXPLICIT_SAME_DAY_FLAGS_REQUIRED"):
        _overlay(inputs, root)


def test_status_unknown_flag_cannot_become_false(inputs, tmp_path, monkeypatch):
    root, _ = _capture(inputs, tmp_path, monkeypatch)
    _, path, status, _ = inputs
    status = {k: v for k, v in status.items() if k != "evidence_sha256"}
    status["rows"][0]["isST"] = ""
    path.write_text(json.dumps(signed(status)))
    with pytest.raises(ValueError, match="EXPLICIT_SAME_DAY_FLAGS_REQUIRED"):
        _overlay(inputs, root)


@pytest.mark.parametrize("profile", ["intraday_snapshot", "query_crosses_close"])
def test_status_query_must_start_after_the_same_execution_day_close(
    inputs, tmp_path, monkeypatch, profile
):
    root, _ = _capture(inputs, tmp_path, monkeypatch)
    _, path, status, _ = inputs
    status = {key: value for key, value in status.items() if key != "evidence_sha256"}
    intraday = datetime.combine(DAY, time(14, 59), SHANGHAI)
    status["query_started_at"] = intraday.isoformat()
    if profile == "intraday_snapshot":
        status["observed_at"] = intraday.isoformat()
        status["system_available_at"] = intraday.isoformat()
    path.write_text(json.dumps(signed(status)))
    with pytest.raises(ValueError, match="STATUS_OBSERVATION_CLOCK_INVALID"):
        _overlay(inputs, root)


def test_receipt_tamper_and_existing_constraint_conflict_are_rejected(
    inputs, tmp_path, monkeypatch
):
    root, _ = _capture(inputs, tmp_path, monkeypatch)
    calendar, path, status, raw = inputs
    security = replace(raw.securities["SH600000"], st=True)
    with pytest.raises(ValueError, match="EXISTING_CONSTRAINT_SOURCE_CONFLICT"):
        _overlay((calendar, path, status, replace(raw, securities={"SH600000": security})), root)
    body = root / "SH600000-quote.body"
    body.write_bytes(body.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="PINNED_RECEIPT_BYTES_CHANGED"):
        _overlay(inputs, root)


def test_collection_refuses_preclose_historical_unsupported_and_overwrite(
    inputs, tmp_path, monkeypatch
):
    calendar = inputs[0]
    monkeypatch.setattr(constraint, "_now", lambda: CLOCK.replace(hour=14))
    with pytest.raises(ValueError, match="ACTUAL_SAME_DAY_EOD_REQUIRED"):
        constraint.collect_constraints(
            instruments=["SH600000"], session=DAY, calendar=calendar, output_root=tmp_path / "early"
        )
    monkeypatch.setattr(constraint, "_now", lambda: CLOCK)
    with pytest.raises(ValueError, match="ACTUAL_SAME_DAY_EOD_REQUIRED"):
        constraint.collect_constraints(
            instruments=["SH600000"],
            session=date(2026, 10, 29),
            calendar=calendar,
            output_root=tmp_path / "history",
        )
    with pytest.raises(ValueError, match="MAIN_BOARD_INSTRUMENTS_REQUIRED"):
        constraint.collect_constraints(
            instruments=["SH688001"],
            session=DAY,
            calendar=calendar,
            output_root=tmp_path / "unsupported",
        )
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "marker"
    marker.write_bytes(b"keep")
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        _capture(inputs, tmp_path, monkeypatch, output=output)
    assert marker.read_bytes() == b"keep"


def test_failed_http_receipts_are_preserved_and_cannot_enter_overlay(inputs, tmp_path, monkeypatch):
    def failed(method, url):
        return b"", {
            "method": method,
            "url": url,
            "requested_at": CLOCK.isoformat(),
            "observed_at": CLOCK.isoformat(),
            "http_status": None,
            "error_type": "URLError",
            "account_credentials_used": False,
        }

    monkeypatch.setattr(constraint, "_fetch", failed)
    root = tmp_path / "failed-source"
    manifest = constraint.collect_constraints(
        instruments=["SH600000"], session=DAY, calendar=inputs[0], output_root=root
    )
    assert len(manifest["receipts"]) == 4
    quote = json.loads((root / "SH600000-quote.json").read_bytes())
    assert quote["error_type"] == "URLError" and quote["http_status"] is None
    assert (root / "SH600000-quote.body").read_bytes() == b""
    with pytest.raises(ValueError, match="SOURCE_RECEIPT_REQUEST_STATUS_OR_CLOCK_INVALID"):
        _overlay(inputs, root)
