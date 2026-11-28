"""Synthetic transport fixtures through real collection/store/replay; not vendor evidence."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest
from test_unified_store import store as platform_store

from qtrade.monitoring.data_freshness import Calendar
from scripts import collect_qlib_core_forward_raw as bridge
from scripts.qlib_forward_paper_adapter import observed_session
from scripts.unified_store import UnifiedBatchStore

NOW = datetime.fromisoformat("2026-11-03T17:00:00+08:00")
CALENDAR = Path(__file__).resolve().parents[1] / "configs/observer_calendar_2026.json"
SCOPE = ["SH600000", "SH600004", "SH600006", "SH600007", "SZ000001"]
store = platform_store


@pytest.fixture
def case(tmp_path, monkeypatch, store):
    # Reuse the existing Windows-only directory-fsync fixture. Linux uses real fsync.
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setenv("QTRADE_AKSHARE_NONCOMMERCIAL_ACK", "true")
    monkeypatch.setattr(bridge, "_clock", lambda: NOW)
    calls, bodies = [], {}

    def source(source_id, params):
        calls.append((source_id, dict(params)))
        if source_id == "sina_quote":
            lines = []
            for code in params["list"].split(","):
                fields = [""] * 34
                for index, value in {
                    0: "synthetic", 1: "10", 3: "10.5", 4: "11", 5: "9",
                    8: "1000000", 9: "10200000", 30: "2026-11-03", 31: "15:00:00",
                }.items():
                    fields[index] = value
                lines.append(f'var hq_str_{code}="' + ",".join(fields) + '";')
            body = "\n".join(lines).encode("gb18030")
        else:
            assert source_id == "sina_klines"
            assert params["scale"] == "240" and params["datalen"] == "2"
            body = json.dumps([{
                "day": "2026-11-03", "open": "10", "high": "11", "low": "9",
                "close": "10.5", "volume": "1000000",
            }]).encode()
        bodies[(source_id, str(params))] = body
        return {
            "source_id": source_id, "request": params, "received_at": NOW.isoformat(),
            "status_code": 200, "transport_error": None, "body": body, "body_complete": True,
        }

    monkeypatch.setattr(bridge.collector, "fetch", source)
    return {"root": tmp_path / "new-raw", "source": source, "calls": calls, "bodies": bodies}


def collect(case, **changes):
    kwargs = {
        "instruments": SCOPE, "calendar_path": CALENDAR,
        "source_revision": "a" * 40, "output_root": case["root"],
    }
    return bridge.collect_once(**{**kwargs, **changes})


def test_one_five_stock_day_batch_preserves_raw_and_replays_as_future_volume_baseline(case):
    report = collect(case)
    assert report["state"] == "FULL_SCOPE_RAW_BASELINE_AVAILABLE"
    assert report["full_scope_reader_usable"] is True
    assert report["previous_batch_ids_candidate"] == [report["batch_id"]]
    assert report["accepted_data_ready"] is report["constraints_complete"] is False
    assert report["future_session_accepted"] is report["account_started"] is False
    assert len(case["calls"]) == 6
    assert sum(source == "sina_quote" for source, _ in case["calls"]) == 1
    assert {params["symbol"] for source, params in case["calls"] if source == "sina_klines"} == {
        code.lower() for code in SCOPE
    }
    store = UnifiedBatchStore(Path(report["store_root"]))
    batch = store.load(report["batch_id"])
    captures = store.read_captures(batch["raw"])
    assert sorted(capture["body"] for capture in captures) == sorted(case["bodies"].values())
    assert batch["spec"]["frequency"] == "day" and batch["bar_count"] == 5
    assert batch["normalized"] is not None and batch["raw"]["suffix"] == ".jsonl.gz"
    market, evidence = observed_session(
        store.root, [report["batch_id"]], day=NOW.date(), instruments=SCOPE,
        calendar=Calendar(CALENDAR), now=NOW,
    )
    assert evidence["raw_replay_verified"] is True
    assert set(market.securities) == set(SCOPE)
    assert all(row.volume == 1_000_000 for row in market.securities.values())
    assert all(row.suspended is row.st is row.corporate_action_clear is None
               for row in market.securities.values())
    assert all(row.previous_session_volume is None for row in market.securities.values())
    assert not list(case["root"].rglob("*.sqlite"))
    assert json.loads((case["root"] / "report.json").read_bytes()) == report


@pytest.mark.parametrize("instruments", [
    [], SCOPE + ["SZ000002"], ["SH688001"], ["SZ300001"], ["SH510300"],
    ["SH600000", "SH600000"], ["SZ000001", "SH600000"], ["sh600000"],
])
def test_scope_is_explicit_sorted_main_board_one_to_five_before_any_request(case, instruments):
    with pytest.raises(ValueError, match="ONE_TO_FIVE_MAIN_BOARD|SORTED_PREDECLARED_SCOPE"):
        collect(case, instruments=instruments)
    assert not case["calls"] and not case["root"].exists()


@pytest.mark.parametrize("stamp", [
    "2026-11-03T14:59:59+08:00", "2026-11-07T17:00:00+08:00",
    "2027-01-04T17:00:00+08:00", "2026-11-03T17:00:00",
])
def test_only_actual_today_closed_verified_session_is_requested(case, monkeypatch, stamp):
    monkeypatch.setattr(bridge, "_clock", lambda: datetime.fromisoformat(stamp))
    with pytest.raises(ValueError, match="CLOSED_SESSION|HORIZON|AWARE_CLOCK"):
        collect(case)
    assert not case["calls"] and not case["root"].exists()


@pytest.mark.parametrize("kind", ["HTTP", "TRANSPORT", "STALE"])
def test_failed_real_parser_inputs_keep_all_received_bytes_without_baseline_selection(
    case, monkeypatch, kind
):
    def failed(source_id, params):
        value = case["source"](source_id, params)
        if source_id == "sina_quote":
            if kind == "HTTP":
                value.update(status_code=503, body=b"synthetic actual HTTP error response")
            elif kind == "TRANSPORT":
                value.update(status_code=None, transport_error="TimeoutError", body_complete=False,
                             body=b"synthetic partial received body")
            else:
                value["body"] = value["body"].replace(b"2026-11-03", b"2026-11-02")
        return value

    monkeypatch.setattr(bridge.collector, "fetch", failed)
    report = collect(case)
    assert report["state"] == "INCOMPLETE_RAW_RETAINED"
    assert report["full_scope_reader_usable"] is False
    assert report["previous_batch_ids_candidate"] == []
    store = UnifiedBatchStore(Path(report["store_root"]))
    batch = store.load(report["batch_id"])
    assert batch["normalized"] is None
    assert len(store.read_captures(batch["raw"])) == 6
    assert all(row["state"] == "FAILED" for row in batch["outcomes"].values())
    assert not (case["root"] / "failure.json").exists()  # Original batch owns source failures.


def test_partial_source_failure_retains_admitted_rows_but_never_selects_incomplete_scope(
    case, monkeypatch
):
    def partial(source_id, params):
        value = case["source"](source_id, params)
        if source_id == "sina_klines" and params["symbol"] == "sz000001":
            value["body"] = b"[]"
        return value

    monkeypatch.setattr(bridge.collector, "fetch", partial)
    report = collect(case)
    assert report["full_scope_reader_usable"] is False
    assert report["raw_replay"]["missing"] == ["SZ000001"]
    assert report["previous_batch_ids_candidate"] == []
    batch = UnifiedBatchStore(Path(report["store_root"])).load(report["batch_id"])
    assert batch["bar_count"] == 4 and batch["normalized"] is not None


def test_cutoff_1530_captures_raw_without_overriding_existing_1630_completion_rule(
    case, monkeypatch
):
    early = datetime.fromisoformat("2026-11-03T15:30:00+08:00")
    monkeypatch.setattr(bridge, "_clock", lambda: early)

    def source(source_id, params):
        return {**case["source"](source_id, params), "received_at": early.isoformat()}

    monkeypatch.setattr(bridge.collector, "fetch", source)
    report = collect(case)
    assert report["day"] == "2026-11-03" and report["raw_capture_count"] == 6
    assert report["full_scope_reader_usable"] is False
    assert report["previous_batch_ids_candidate"] == []


@pytest.mark.parametrize("kind", ["existing", "parent_missing", "reserved", "relative", "retained"])
def test_create_only_disjoint_output_guards_reject_before_network(case, kind):
    root = case["root"]
    if kind == "existing":
        root.mkdir()
        (root / "keep.txt").write_text("preserve")
    elif kind == "parent_missing":
        root = root / "nested"
    elif kind == "reserved":
        parent = root.parent / "accounts"
        parent.mkdir()
        root = parent / "new"
    elif kind == "relative":
        root = Path("relative-new-output")
    else:
        (root.parent / "owner.json").write_text('{"original":true}')
    with pytest.raises(
        ValueError, match="CREATE_ONLY_ROOT|NONPRODUCTION|ABSOLUTE_PATH|RETAINED_INPUT"
    ):
        collect(case, output_root=root)
    assert not case["calls"]
    if kind == "existing":
        assert (root / "keep.txt").read_text() == "preserve"


def test_repeated_run_cannot_overwrite_original_captured_files(case):
    first = collect(case)
    snapshot = bridge.inventory(case["root"])
    with pytest.raises(ValueError, match="CREATE_ONLY_ROOT"):
        collect(case)
    assert bridge.inventory(case["root"]) == snapshot
    assert first["batch_id"] and len(case["calls"]) == 6


def test_future_received_clock_is_retained_but_not_selectable(case, monkeypatch):
    def future(source_id, params):
        return {**case["source"](source_id, params),
                "received_at": "2026-11-03T17:01:00+08:00"}

    monkeypatch.setattr(bridge.collector, "fetch", future)
    with pytest.raises(ValueError, match="ACTUAL_CAPTURE_WINDOW_CHANGED"):
        collect(case)
    failure = json.loads((case["root"] / "failure.json").read_bytes())
    assert not (case["root"] / "report.json").exists()
    assert failure["future_session_accepted"] is False
    batch = UnifiedBatchStore(case["root"] / "store").load(failure["batch_id"])
    assert len(UnifiedBatchStore(case["root"] / "store").read_captures(batch["raw"])) == 6


@pytest.mark.parametrize("flag", ["--now", "--session", "--frequency", "--watch"])
def test_cli_has_no_historical_clock_frequency_or_owner_escape(case, monkeypatch, flag):
    monkeypatch.setattr(sys, "argv", [
        "collect_qlib_core_forward_raw", "--instrument", "SH600000", "--calendar", str(CALENDAR),
        "--source-revision", "a" * 40, "--output-root", str(case["root"]), flag, "x",
    ])
    with pytest.raises(SystemExit) as error:
        bridge.main()
    assert error.value.code == 2
    assert not case["calls"] and not case["root"].exists()


def test_live_flag_blocks_all_collection(case, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_DISABLED"):
        collect(case)
    assert not case["calls"] and not case["root"].exists()
