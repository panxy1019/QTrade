"""Synthetic SDK and flock; real immutable scope pipeline, no network evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_qlib_core_forward_scope_data import CALENDAR, NOW, SCOPE, source_record
from test_qlib_core_forward_scope_data import case as scope_fixture

from qtrade.research import dynamic_pool as pool
from qtrade.research import unified_daily_data as daily
from qtrade.research.qlib_core import forward_scope_data as scope_data
from qtrade.research.qlib_core.contract import read_json
from scripts import collect_qlib_core_forward_signal as collector

scope_case = scope_fixture


class Result:
    error_code = "0"
    per_page_count = "2000"

    def __init__(self, fields, values):
        self.fields, self.data, self.index, self.next_calls = fields, values, -1, 0

    def next(self):
        self.next_calls += 1
        self.index += 1
        return self.index < len(self.data)

    def get_row_data(self):
        return self.data[self.index]


@pytest.fixture
def case(scope_case, monkeypatch):
    case = scope_case
    monkeypatch.setattr(collector, "_clock", lambda: NOW)
    lease = case["root"].parent / "original-runtime" / "global.lock"
    lease.parent.mkdir()
    lease.write_bytes(b"original unchanged lease")
    monkeypatch.setattr(collector, "GLOBAL_LEASE", lease)
    calls, results = [], []
    monkeypatch.setitem(
        sys.modules, "fcntl", SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=lambda *_: None)
    )

    def query(**request):
        calls.append(("history", request))
        days = scope_data._recent(case["calendar"], str(NOW.date()))
        source = source_record(request["code"], days, case["all_days"], request["adjustflag"], NOW)
        result = Result(
            pool.FIELDS.split(","),
            [[row[field] for field in pool.FIELDS.split(",")] for row in source["rows"]],
        )
        results.append(result)
        return result

    def basic(**request):
        calls.append(("metadata", request))
        source = read_json(Path(case["metadata"][request["code"].replace(".", "").upper()]["path"]))
        fields = ["code", "code_name", "ipoDate", "outDate", "type", "status"]
        result = Result(fields, [[source["rows"][0][field] for field in fields]])
        results.append(result)
        return result

    def login():
        calls.append(("login", {}))
        return SimpleNamespace(error_code="0")

    def logout():
        calls.append(("logout", {}))

    vendor = SimpleNamespace(
        query_history_k_data_plus=query, query_stock_basic=basic, login=login, logout=logout
    )
    monkeypatch.setattr(
        collector,
        "_sdk",
        lambda: (
            vendor,
            {
                "version": "0.9.3",
                "files": {str(case["sdk_file"]): pool.file_hash(case["sdk_file"])},
            },
        ),
    )
    case.update(lease=lease, calls=calls, results=results, vendor=vendor, query=query, basic=basic)
    return case


def collect(case, **changes):
    return collector.collect_once(
        **{
            "instruments": SCOPE,
            "base_root": case["base"],
            "metadata": case["metadata"],
            "calendar_path": CALENDAR,
            "source_revision": "a" * 40,
            "lease_path": case["lease"],
            "output_root": case["root"],
            **changes,
        }
    )


@pytest.mark.parametrize("new_metadata", [False, True])
def test_exact_bounded_single_session_reuses_or_captures_current_metadata(case, new_metadata):
    base_before = scope_data.inventory(case["base"])
    report = collect(case, metadata=None if new_metadata else case["metadata"])
    kinds = [kind for kind, _ in case["calls"]]
    assert kinds == ["login"] + (["metadata"] * 5 if new_metadata else []) + ["history"] * 10 + [
        "logout"
    ]
    assert report["history_calls_attempted"] == 10
    assert report["metadata_calls_attempted"] == (5 if new_metadata else 0)
    assert report["state"] == "SCOPE_SIGNAL_ONLY_AVAILABLE"
    assert report["full_market_accepted"] is report["future_session_accepted"] is False
    assert case["lease"].read_bytes() == b"original unchanged lease"
    assert scope_data.inventory(case["base"]) == base_before
    plan = read_json(case["root"] / "contract.json")
    assert scope_data.load_source(case["root"], SCOPE, plan["training_data"], case["calendar"], NOW)
    assert not (case["root"] / "failure.json").exists()


@pytest.mark.parametrize("kind", ["login", "metadata", "query", "terminal_page", "partial_decode"])
def test_first_failure_stops_and_preserves_actual_receipt_without_retry(case, kind):
    if kind == "login":

        def login():
            case["calls"].append(("login", {}))
            return SimpleNamespace(error_code="10002007")

        case["vendor"].login = login
    elif kind == "metadata":

        def basic(**request):
            result = case["basic"](**request)
            result.error_code = "10002007"
            return result

        case["vendor"].query_stock_basic = basic
    else:

        def query(**request):
            result = case["query"](**request)
            if kind == "query":
                result.error_code = "10002007"
            elif kind == "terminal_page":
                result.per_page_count = "61"
            else:
                result.data[-1].pop()
            return result

        case["vendor"].query_history_k_data_plus = query
    with pytest.raises(ValueError):
        collect(case, metadata=None if kind == "metadata" else case["metadata"])
    failure = read_json(case["root"] / "failure.json")
    assert failure["automatic_retry"] is False and failure["future_session_accepted"] is False
    assert not (case["root"] / "quality-acceptance.json").exists()
    assert failure["history_calls_attempted"] <= 1 and failure["metadata_calls_attempted"] <= 1
    if kind in {"query", "terminal_page", "partial_decode"}:
        source = read_json(case["root"] / "fresh/sh.600000/raw.json")
        assert source["body_complete"] is False
        if kind == "query":
            assert source["sdk_error_code"] == "10002007"
        elif kind == "terminal_page":
            assert case["results"][0].next_calls == 0
        else:
            assert len(source["decoded_partial_row_values"]) == 61


def test_previous_day_metadata_is_not_renamed_current_and_no_sdk_call_is_spent(case):
    code = SCOPE[0]
    source = Path(case["metadata"][code]["path"])
    record = read_json(source)
    for field in ("query_started_at", "observed_at", "system_available_at"):
        record[field] = "2026-11-02T17:00:00+08:00"
    source.write_text(json.dumps(record))
    case["metadata"][code] = {"path": str(source), **daily.pin(source)}
    with pytest.raises(ValueError, match="SAME_DAY_EXACT_METADATA"):
        collect(case)
    assert not case["calls"]


def test_busy_global_lease_never_logs_in_or_automatically_retries(case, monkeypatch):
    def busy(*_):
        raise BlockingIOError

    monkeypatch.setattr(sys.modules["fcntl"], "flock", busy)
    with pytest.raises(BlockingIOError):
        collect(case)
    assert not case["calls"]
    assert read_json(case["root"] / "failure.json")["history_calls_attempted"] == 0


@pytest.mark.parametrize("metadata", [None, "cached"])
def test_no_before_close_network_even_in_explicit_metadata_capture_mode(
    case, monkeypatch, metadata
):
    monkeypatch.setattr(collector, "_clock", lambda: NOW.replace(hour=16, minute=29))
    with pytest.raises(ValueError, match="COMPLETED_SESSION"):
        collect(case, metadata=None if metadata is None else case["metadata"])
    assert not case["calls"]


def test_scope_and_existing_output_are_immutable(case):
    with pytest.raises(ValueError, match="EXACT_FIVE"):
        collect(case, instruments=SCOPE[:4])
    assert not case["root"].exists()
    collect(case)
    before = scope_data.inventory(case["root"])
    with pytest.raises(ValueError, match="CREATE_ONLY_ROOT"):
        collect(case)
    assert scope_data.inventory(case["root"]) == before


@pytest.mark.parametrize("flag", ["--now", "--session", "--watch", "--retry"])
def test_cli_has_no_replay_or_owner_escape(case, monkeypatch, flag):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_qlib_core_forward_signal",
            "--instrument",
            "SH600000",
            "--base-root",
            str(case["base"]),
            "--collect-metadata",
            "--calendar",
            str(CALENDAR),
            "--source-revision",
            "a" * 40,
            "--lease-path",
            str(case["lease"]),
            "--output-root",
            str(case["root"]),
            flag,
            "x",
        ],
    )
    with pytest.raises(SystemExit) as error:
        collector.main()
    assert error.value.code == 2 and not case["calls"]
