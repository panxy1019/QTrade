"""Synthetic trusted-base envelope plus real source replay; not market evidence."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qtrade.monitoring.data_freshness import Calendar
from qtrade.research import combinatorial_data
from qtrade.research import dynamic_pool as pool
from qtrade.research import research_dataset_acceptance as acceptance
from qtrade.research import unified_daily_data as daily
from qtrade.research.qlib_core import forward_scope_data as scope_data
from qtrade.research.qlib_core.contract import inventory

NOW = datetime.fromisoformat("2026-11-03T17:00:00+08:00")
BASE_NOW = datetime.fromisoformat("2026-11-02T17:00:00+08:00")
SCOPE = ["SH600000", "SH600004", "SH600008", "SH600009", "SH600010"]
CALENDAR = Path(__file__).resolve().parents[1] / "configs/observer_calendar_2026.json"


def source_record(vendor, days, all_days, flag, now):
    values = []
    for day in days:
        index = all_days.index(day)
        close = Decimal("10") + Decimal(index) / 100
        volume = 100000 + index * 13
        factor = Decimal(2 if flag == "1" else 1)
        row = {
            "date": day,
            "code": vendor,
            "open": str((close - Decimal(".05")) * factor),
            "high": str((close + Decimal(".2")) * factor),
            "low": str((close - Decimal(".2")) * factor),
            "close": str(close * factor),
            "preclose": str((close - Decimal(".01")) * factor),
            "volume": str(volume),
            "amount": str(close * volume),
            "adjustflag": flag,
            "tradestatus": "1",
            "isST": "0",
        }
        values.append(row)
    return {
        "schema_version": "qtrade.dynamic-pool-source.v1",
        "source": "BaoStock query_history_k_data_plus",
        "request": {
            "code": vendor,
            "fields": pool.FIELDS,
            "start_date": days[0],
            "end_date": days[-1],
            "frequency": "d",
            "adjustflag": flag,
        },
        "fields": pool.FIELDS.split(","),
        "rows": values,
        "decoded_partial_row_values": [
            [row[field] for field in pool.FIELDS.split(",")] for row in values
        ],
        "sdk_error_code": "0",
        "query_started_at": now.isoformat(),
        "observed_at": now.isoformat(),
        "system_available_at": now.isoformat(),
        "historical_available_at": None,
        "historical_pit_certified": False,
        "raw_transport_bytes_captured": False,
        "body_complete": True,
        "sdk_terminal_page_rows": len(values),
        "sdk_page_size": 2000,
        "transport_diagnostics": "",
    }


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setattr(scope_data, "_clock", lambda: NOW)
    calendar = Calendar(CALENDAR)
    # Pre-horizon rows simulate the already accepted base calendar; this test
    # does not extend the observer calendar's independent verified horizon.
    all_days, cursor = [], datetime.fromisoformat("2026-06-01").date()
    while cursor <= NOW.date():
        if cursor.weekday() < 5 if cursor < calendar.start else calendar.is_open(cursor):
            all_days.append(str(cursor))
        cursor += timedelta(days=1)
    old_days = all_days[:-1]
    base = tmp_path / "original-accepted"
    base.mkdir()
    vendors = [code[:2].lower() + "." + code[2:] for code in SCOPE]
    securities = {
        vendor: {
            "code": vendor,
            "code_name": "synthetic",
            "ipoDate": "1999-01-01",
            "outDate": "",
            "type": "1",
            "status": "1",
        }
        for vendor in vendors
    }
    pool.write_json(base / "master.json", {"rows": list(securities.values())})
    # Only these five selected shards are needed by this fixture. The envelope
    # simulates the already-trusted original 4422 acceptance; it is not an audit
    # of 4422 real stocks or a substitute for the original physical admission.
    members = vendors + [f"sh.{601000 + number}" for number in range(4417)]
    contract = pool.build_contract(
        master_sha256=pool.file_hash(base / "master.json"),
        calendar_sha256=pool.digest(calendar.document),
        instruments=members,
        sessions=old_days,
        start=old_days[0],
        end=old_days[-1],
    )
    pool.write_json(base / "contract.json", contract)
    originals, metadata = {}, {}
    for code, vendor in zip(SCOPE, vendors, strict=True):
        pair = {}
        for kind, flag in (("raw", "3"), ("hfq", "1")):
            record = source_record(vendor, old_days, all_days, flag, BASE_NOW)
            name = f"fragments/{vendor}/{kind}/2026.json"
            pool.write_json(base / name, record)
            aggregate = {
                **record,
                "assembly": "CONCATENATE_ALL_REQUESTED_ANNUAL_FRAGMENTS_NO_PRICE_FILL",
                "fragments": [
                    {
                        "path": name,
                        **daily.pin(base / name),
                        "start": old_days[0],
                        "end": old_days[-1],
                        "observed_at": BASE_NOW.isoformat(),
                        "body_complete": True,
                    }
                ],
            }
            pool.write_json(base / f"raw/{vendor}/{kind}.json", aggregate)
            pair[kind] = aggregate
        frame = pd.DataFrame(
            pool.build_daily(contract, securities[vendor], pair["raw"], pair["hfq"])
        )
        destination = base / f"daily/{vendor}.parquet"
        destination.parent.mkdir(exist_ok=True)
        frame.to_parquet(destination, index=False)
        originals[vendor] = frame
        record = {
            "source": "BaoStock query_stock_basic",
            "request": {"code": vendor},
            "rows": [securities[vendor]],
            "query_started_at": NOW.isoformat(),
            "observed_at": NOW.isoformat(),
            "system_available_at": NOW.isoformat(),
            "historical_available_at": None,
            "historical_pit_certified": False,
            "sdk_error_code": "0",
            "body_complete": True,
            "transport_diagnostics": "",
        }
        path = tmp_path / "actual-metadata-fixture" / (vendor + ".json")
        pool.write_json(path, record)
        metadata[code] = {"path": str(path), **daily.pin(path)}
    manifest = {
        "schema_version": "qtrade.dynamic-pool-manifest.v1",
        "dataset_id": contract["dataset_id"],
        "contract_sha256": pool.file_hash(base / "contract.json"),
        "files": inventory(base),
        "coverage": {"expected_instruments": 4422},
        "state": "COMPLETE",
    }
    pool.write_json(base / "manifest.json", manifest)
    proof = {
        "schema_version": acceptance.SCHEMA,
        "state": "PASSED",
        "formal_experiments_allowed": True,
        "observed_at": BASE_NOW.isoformat(),
        "dataset_id": contract["dataset_id"],
        "contract_sha256": pool.file_hash(base / "contract.json"),
        "manifest_sha256": pool.file_hash(base / "manifest.json"),
        "instrument_count": 4422,
        "actual_covered_instruments": 4422,
        "rows_checked": len(old_days) * 4422,
        "live_trading_enabled": False,
        "account_action": False,
        "historical_pit_certified": False,
    }
    pool.write_json(
        base / "quality-acceptance.json", {**proof, "evidence_sha256": pool.digest(proof)}
    )
    sdk_file = tmp_path / "synthetic-sdk.py"
    sdk_file.write_text("# fixture only\n")
    return {
        "base": base,
        "root": tmp_path / "new-scope",
        "metadata": metadata,
        "calendar": calendar,
        "all_days": all_days,
        "originals": originals,
        "sdk_file": sdk_file,
        "vendors": vendors,
    }


def prepare(case):
    case["root"].mkdir()
    return scope_data.prepare_inputs(
        root=case["root"],
        base_root=case["base"],
        scope=SCOPE,
        metadata_refs=case["metadata"],
        calendar=case["calendar"],
        now=NOW,
        source_revision="a" * 40,
    )


def captures(case, plan, change=None):
    pool.write_json(
        case["root"] / "sdk.json",
        {"version": "0.9.3", "files": {str(case["sdk_file"]): pool.file_hash(case["sdk_file"])}},
    )
    pool.write_json(
        case["root"] / "collection.json",
        {
            "history_calls_attempted": 10,
            "metadata_calls_attempted": 0,
            "login_session_count": 1,
            "pagination": 0,
            "retry": 0,
            "finished_at": NOW.isoformat(),
            "lease_before": {"sha256": "same"},
            "lease_after": {"sha256": "same"},
        },
    )
    for vendor in case["vendors"]:
        for kind, flag in (("raw", "3"), ("hfq", "1")):
            record = source_record(vendor, plan["recent_sessions"], case["all_days"], flag, NOW)
            if change:
                change(vendor, kind, record)
            pool.write_json(case["root"] / f"fresh/{vendor}/{kind}.json", record)


def test_real_replay_preserves_original_anchor_history_and_exposes_new_only_identity(case):
    original = inventory(case["base"])
    plan = prepare(case)
    captures(case, plan)
    receipt = scope_data.seal_source(case["root"], now=NOW)
    loaded = scope_data.load_source(
        case["root"], SCOPE, plan["training_data"], case["calendar"], NOW
    )
    assert receipt["state"] == "PASSED" and receipt["scope_signal_only_allowed"] is True
    assert receipt["formal_experiments_allowed"] is False and receipt["account_action"] is False
    assert loaded["instruments"] == case["vendors"] and loaded["sessions"] == case["all_days"]
    assert loaded["source_kind"] == scope_data.SOURCE_KIND
    assert inventory(case["base"]) == original
    for vendor, old in case["originals"].items():
        frame = pd.read_parquet(case["root"] / f"daily/{vendor}.parquet")
        assert pq.read_schema(case["root"] / f"daily/{vendor}.parquet").metadata is None
        actual = pq.read_table(case["root"] / f"daily/{vendor}.parquet")
        expected = pa.Table.from_pandas(
            old.loc[:, scope_data.FORWARD_COLUMNS], schema=actual.schema, preserve_index=False
        )
        assert actual.slice(0, len(old)).equals(expected, check_metadata=False)
        assert not {"label", "label_endpoint", "train_eligible"} & set(frame.columns)
        old_quote = combinatorial_data.normalize_quotes(old, plan["sessions"][:-1])
        new_quote = combinatorial_data.normalize_quotes(frame, plan["sessions"])
        np.testing.assert_equal(old_quote.to_numpy(), new_quote.iloc[:-1].to_numpy())
        truncated = combinatorial_data.normalize_quotes(frame.tail(61), plan["recent_sessions"])
        assert truncated["$volume"].iloc[-1] != new_quote["$volume"].iloc[-1]
    assert all(item["score_eligible"] for item in receipt["qualification"].values())
    assert len(receipt["dependency_clocks"]) == 15
    assert not list(case["root"].rglob("*.sqlite"))


def test_frozen_source_can_be_reverified_at_next_real_eod(case):
    plan = prepare(case)
    captures(case, plan)
    scope_data.seal_source(case["root"], now=NOW)
    loaded = scope_data.load_source(
        case["root"], SCOPE, plan["training_data"], case["calendar"], NOW + timedelta(days=1)
    )
    assert loaded["sessions"][-1] == "2026-11-03"


def test_acceptance_clock_is_sampled_after_daily_and_manifest_are_written(case, monkeypatch):
    plan = prepare(case)
    captures(case, plan)

    def completed():
        assert (case["root"] / "manifest.json").is_file()
        assert (case["root"] / "contract.json").is_file()
        assert all(
            (case["root"] / f"daily/{vendor}.parquet").is_file() for vendor in case["vendors"]
        )
        return NOW + timedelta(seconds=2)

    monkeypatch.setattr(scope_data, "_clock", completed)
    receipt = scope_data.seal_source(case["root"], now=NOW)
    assert receipt["observed_at"] == (NOW + timedelta(seconds=2)).isoformat()


@pytest.mark.parametrize(
    "kind",
    [
        "raw_revision",
        "hfq_revision",
        "missing_overlap",
        "future_clock",
        "wrong_fields",
        "terminal_page",
    ],
)
def test_complete_source_audit_rejects_revision_and_uncertain_capture_without_acceptance(
    case, kind
):
    plan = prepare(case)

    def change(vendor, basis, record):
        if vendor != case["vendors"][0]:
            return
        if kind in {"raw_revision", "hfq_revision"} and basis == kind.split("_")[0]:
            record["rows"][0]["close"] = "999"
            record["decoded_partial_row_values"][0][5] = "999"
        elif kind == "missing_overlap":
            record["rows"].pop(0)
        elif kind == "future_clock":
            record["system_available_at"] = (NOW + timedelta(seconds=1)).isoformat()
        elif kind == "wrong_fields":
            record["fields"] = ["guessed"]
        elif kind == "terminal_page":
            record["sdk_terminal_page_rows"] = record["sdk_page_size"]

    captures(case, plan, change)
    with pytest.raises(ValueError, match="OVERLAP|CLOCK|SOURCE_CAPTURE|TRANSPORT_INCOMPLETE"):
        scope_data.seal_source(case["root"], now=NOW)
    assert not (case["root"] / "quality-acceptance.json").exists()


@pytest.mark.parametrize("missing_kind", ["raw", "hfq"])
def test_missing_latest_day_is_source_incomplete_and_cannot_become_mark_only(case, missing_kind):
    plan = prepare(case)

    def missing(vendor, kind, record):
        if kind == missing_kind:
            record["rows"].pop()
            record["decoded_partial_row_values"].pop()
            record["sdk_terminal_page_rows"] -= 1

    captures(case, plan, missing)
    with pytest.raises(ValueError, match="ACTUAL_COMPLETE_SOURCE_CAPTURE"):
        scope_data.seal_source(case["root"], now=NOW)
    assert not (case["root"] / "quality-acceptance.json").exists()


def test_complete_source_with_explicit_st_rows_remains_audited_but_not_score_eligible(case):
    plan = prepare(case)

    def explicit_st(vendor, kind, record):
        record["rows"][-1]["isST"] = "1"
        record["decoded_partial_row_values"][-1][-1] = "1"

    captures(case, plan, explicit_st)
    receipt = scope_data.seal_source(case["root"], now=NOW)
    assert receipt["source_pairs_audited"] == 5
    assert all(not item["score_eligible"] for item in receipt["qualification"].values())
    assert all(
        "ST_EXCLUDED" in item["exclusion_reasons"] for item in receipt["qualification"].values()
    )
    for vendor in case["vendors"]:
        assert pd.notna(pd.read_parquet(case["root"] / f"daily/{vendor}.parquet")["close"].iloc[-1])


def test_new_raw_volume_units_cannot_silently_change_to_hands(case):
    plan = prepare(case)

    def changed(vendor, kind, record):
        if kind == "raw":
            row = record["rows"][-1]
            row["volume"] = str(Decimal(row["volume"]) / 100)
            record["decoded_partial_row_values"][-1][7] = row["volume"]

    captures(case, plan, changed)
    with pytest.raises(ValueError, match="RAW_AMOUNT_VOLUME_UNITS_UNCERTAIN"):
        scope_data.seal_source(case["root"], now=NOW)
    assert not (case["root"] / "quality-acceptance.json").exists()


@pytest.mark.parametrize("mutation", ["scope", "training", "bytes", "failed", "calendar"])
def test_loader_rejects_binding_or_physical_mutation(case, mutation):
    plan = prepare(case)
    captures(case, plan)
    scope_data.seal_source(case["root"], now=NOW)
    scope, training, calendar = SCOPE, dict(plan["training_data"]), case["calendar"]
    if mutation == "scope":
        scope = SCOPE[:4] + ["SZ000001"]
    elif mutation == "training":
        training["acceptance_sha256"] = "0" * 64
    elif mutation == "bytes":
        path = case["root"] / "daily/sh.600000.parquet"
        path.write_bytes(path.read_bytes() + b"changed")
    elif mutation == "failed":
        pool.write_json(case["root"] / "failure.json", {"failed": True})
    else:
        calendar = Calendar({**calendar.document, "valid_through": "2026-11-03"})
    with pytest.raises(ValueError):
        scope_data.load_source(case["root"], scope, training, calendar, NOW)
