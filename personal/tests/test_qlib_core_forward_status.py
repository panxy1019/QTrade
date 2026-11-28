"""Synthetic SDK responses through real readers/overlay; no vendor evidence."""

from __future__ import annotations

import json
import sys
from datetime import datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import Calendar, signed
from qtrade.research import forward_constraints
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_paper import ObservedSecurity, ObservedSession
from scripts import collect_qlib_core_forward_status as bridge
from scripts.collect_recent_status import verified_recent

NOW = datetime.fromisoformat("2026-11-03T17:00:00+08:00")
CALENDAR = Path(__file__).resolve().parents[1] / "configs/observer_calendar_2026.json"
SCOPE = ["SH600000", "SH600004", "SH600006", "SH600007", "SZ000001"]
REAL_SDK_LOADER = bridge._sdk


class Result:
    error_code = "0"
    per_page_count = "2000"

    def __init__(self, code, days):
        self.fields = bridge.FIELDS.split(",")
        self.data = [[day, code, "10", "10.2", "9.9", "10.1", "10", "1000000",
                      "10100000", "1", "0"] for day in days]
        self.index, self.next_calls = -1, 0

    def next(self):
        self.next_calls += 1
        self.index += 1
        return self.index < len(self.data)

    def get_row_data(self):
        return self.data[self.index]


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setattr(bridge, "_clock", lambda: NOW)
    lease = tmp_path / "existing-runtime" / "baostock-session.lock"
    lease.parent.mkdir()
    lease.write_bytes(b"original global lease bytes")
    monkeypatch.setattr(bridge, "GLOBAL_LEASE", lease)
    sdk_file = tmp_path / "existing-sdk.py"
    sdk_file.write_text("# synthetic SDK fixture, never vendor evidence\n")
    sdk = {"version": "0.9.3", "python": sys.version, "files": {str(sdk_file): file_hash(sdk_file)}}
    calls, responses, locks = [], [], []

    def query(**request):
        calls.append(("history", request))
        value = Result(request["code"], ["2026-10-30", "2026-11-02", "2026-11-03"])
        responses.append(value)
        return value

    def login():
        calls.append(("login", None))
        return SimpleNamespace(error_code="0")

    def logout():
        calls.append(("logout", None))

    vendor = SimpleNamespace(query_history_k_data_plus=query, login=login, logout=logout)
    monkeypatch.setattr(bridge, "_sdk", lambda: (vendor, sdk))
    # The shared session context is real; only Linux flock and SDK are synthetic.
    # Local Windows tests cannot establish real cross-process Linux exclusion.
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(
        LOCK_EX=2, LOCK_NB=4, flock=lambda stream, flags: locks.append((stream.name, flags))))
    return {"root": tmp_path / "new-status", "lease": lease, "calls": calls,
            "responses": responses, "locks": locks, "vendor": vendor, "query": query,
            "sdk_file": sdk_file}


def collect(case, **changes):
    return bridge.collect_once(**{
        "instruments": SCOPE, "calendar_path": CALENDAR, "source_revision": "a" * 40,
        "lease_path": case["lease"], "output_root": case["root"], **changes})


def test_five_stock_single_session_captures_actual_fields_and_passes_existing_reader(case):
    before = case["lease"].read_bytes()
    report = collect(case)
    assert report["state"] == "STATUS_INPUTS_ONLY_AVAILABLE"
    assert report["full_scope_reader_usable"] is True
    assert report["history_calls_attempted"] == 5
    assert [kind for kind, _ in case["calls"]] == ["login"] + ["history"] * 5 + ["logout"]
    assert case["locks"] == [(str(case["lease"]), 6)]
    assert case["lease"].read_bytes() == before
    assert report["lease_sha256_before"] == report["lease_sha256_after"]
    assert len(list((case["root"] / "session-attempts").glob("*.json"))) == 1
    for code, ref in report["status_records"].items():
        path = Path(ref["path"])
        assert file_hash(path) == ref["sha256"]
        record = verified_recent(path, report["scope"], NOW)
        assert record["sdk_fields"] == bridge.FIELDS.split(",")
        assert record["vendor_sdk_version"] == "0.9.3"
        assert record["observed_at"] == record["system_available_at"] == NOW.isoformat()
        assert record["historical_available_at"] is None
        assert record["historical_pit_certified"] is record["certified_at_decision"] is False
        assert record["collector_source"] == "scripts/collect_qlib_core_forward_status.py"
        capture = json.loads(Path(record["capture_ref"]["path"]).read_bytes())
        assert file_hash(Path(record["capture_ref"]["path"])) == record["capture_ref"]["sha256"]
        assert capture["body_complete"] is True
        assert capture["decoded_partial_row_values"] == capture["sdk_terminal_page_data"]
        assert len(capture["decoded_rows"]) == 3
        assert report["same_day_flags_explicit"][code] is True
    assert report["account_started"] is report["accepted_data_ready"] is False
    assert report["constraints_complete"] is report["future_session_accepted"] is False
    assert not list(case["root"].rglob("*.sqlite"))
    assert json.loads((case["root"] / "report.json").read_bytes()) == report


@pytest.mark.parametrize("instruments", [
    [], SCOPE + ["SZ000002"], ["SH688001"], ["SZ300001"], ["SH510300"],
    ["SH600000", "SH600000"], ["SZ000001", "SH600000"], ["sh600000"],
])
def test_scope_rejected_before_session_or_directory_claim(case, instruments):
    with pytest.raises(ValueError, match="ONE_TO_FIVE_MAIN_BOARD|SORTED_PREDECLARED_SCOPE"):
        collect(case, instruments=instruments)
    assert not case["calls"] and not case["root"].exists()


@pytest.mark.parametrize("stamp", [
    "2026-11-03T16:29:59+08:00", "2026-11-07T17:00:00+08:00",
    "2027-01-04T17:00:00+08:00", "2026-11-03T17:00:00",
])
def test_real_today_completed_session_only_no_backfill(case, monkeypatch, stamp):
    monkeypatch.setattr(bridge, "_clock", lambda: datetime.fromisoformat(stamp))
    with pytest.raises(ValueError, match="COMPLETED_SESSION|HORIZON|AWARE_CLOCK"):
        collect(case)
    assert not case["calls"] and not case["root"].exists()


@pytest.mark.parametrize("kind", ["existing", "relative", "reserved", "retained", "parent_missing"])
def test_create_only_independent_root_before_any_login(case, kind):
    root = case["root"]
    if kind == "existing":
        root.mkdir()
        (root / "preserve").write_text("original")
    elif kind == "relative":
        root = Path("relative-status")
    elif kind == "reserved":
        parent = root.parent / "accounts"
        parent.mkdir()
        root = parent / "new"
    elif kind == "retained":
        (root.parent / "owner.json").write_text("{}")
    else:
        root = root / "nested"
    with pytest.raises(ValueError, match="CREATE_ONLY_ROOT|NONPRODUCTION|ABSOLUTE_PATH|RETAINED_INPUT"):
        collect(case, output_root=root)
    assert not case["calls"]
    if kind == "existing":
        assert (root / "preserve").read_text() == "original"


def test_original_global_lease_required_not_a_parallel_lock(case):
    other = case["lease"].with_name("parallel.lock")
    other.write_bytes(b"")
    with pytest.raises(ValueError, match="ORIGINAL_GLOBAL_DATA_LEASE_REQUIRED"):
        collect(case, lease_path=other)
    assert not case["calls"] and not case["root"].exists()


def test_missing_lease_never_creates_an_old_runtime_root(case):
    case["lease"].unlink()
    with pytest.raises(ValueError, match="PATH_MISSING"):
        collect(case)
    assert not case["calls"] and not case["lease"].exists()


def test_busy_original_lease_preserves_request_without_login_or_retry(case, monkeypatch):
    def busy(*_):
        raise BlockingIOError

    monkeypatch.setattr(sys.modules["fcntl"], "flock", busy)
    report = collect(case)
    assert report["history_calls_attempted"] == 0 and not case["calls"]
    assert report["error"]["error_type"] == "BlockingIOError"
    assert not report["full_scope_reader_usable"] and report["automatic_retry"] is False


def test_failed_login_retains_actual_sdk_code_no_query_and_no_retry(case):
    def failed():
        case["calls"].append(("login", None))
        return SimpleNamespace(error_code="10002007")

    case["vendor"].login = failed
    report = collect(case)
    assert case["calls"] == [("login", None)] and report["history_calls_attempted"] == 0
    receipt = next((case["root"] / "session-attempts").glob("*.json"))
    assert json.loads(receipt.read_bytes())["sdk_error_code"] == "10002007"
    assert not report["status_records"] and not report["full_scope_reader_usable"]


@pytest.mark.parametrize("kind", ["sdk_error", "missing_day", "fields", "terminal_page",
                                  "diagnostic", "partial_decode", "raised_query"])
def test_first_query_failure_retains_actual_response_and_stops_without_retry(case, kind):
    def query(**request):
        result = case["query"](**request)
        if kind == "sdk_error":
            result.error_code = "10002007"
        elif kind == "missing_day":
            result.data.pop(0)
        elif kind == "fields":
            result.fields[-1] = "unexpected_flag"
        elif kind == "terminal_page":
            result.per_page_count = "3"
        elif kind == "diagnostic":
            print("synthetic SDK incomplete transport diagnostic")
        elif kind == "partial_decode":
            result.data[-1].pop()
        else:
            raise TimeoutError("fixture only")
        return result

    case["vendor"].query_history_k_data_plus = query
    report = collect(case)
    assert [kind for kind, _ in case["calls"]] == ["login", "history", "logout"]
    assert report["history_calls_attempted"] == 1 and report["error"] is not None
    assert not report["status_records"] and not report["full_scope_reader_usable"]
    capture = json.loads((case["root"] / "responses/SH600000.json").read_bytes())
    if kind == "sdk_error":
        assert capture["sdk_error_code"] == "10002007"
    if kind == "partial_decode":
        assert len(capture["decoded_partial_row_values"]) == 3
        assert len(capture["decoded_partial_row_values"][-1]) == 10
    if kind == "terminal_page":
        assert case["responses"][0].next_calls == 0  # No implicit SDK pagination.
    if kind == "fields":
        assert capture["sdk_fields"][-1] == "unexpected_flag"
    if kind == "raised_query":
        assert capture["sdk_error_code"] is None and capture["error"]["error_type"] == "TimeoutError"


def test_partial_scope_retains_good_records_but_never_reports_complete(case):
    def query(**request):
        result = case["query"](**request)
        if request["code"] == "sh.600004":
            result.data = []
        return result

    case["vendor"].query_history_k_data_plus = query
    report = collect(case)
    assert report["history_calls_attempted"] == 2
    assert list(report["status_records"]) == ["SH600000"]
    assert report["full_scope_reader_usable"] is False
    assert verified_recent(Path(report["status_records"]["SH600000"]["path"]), report["scope"], NOW)


def test_unknown_flags_remain_unknown_without_claiming_execution_constraints(case):
    def query(**request):
        result = case["query"](**request)
        result.data[-1][-1] = ""
        return result

    case["vendor"].query_history_k_data_plus = query
    report = collect(case, instruments=["SH600000"])
    assert report["full_scope_reader_usable"] is True  # Existing decoded reader permits unknowns.
    assert report["same_day_flags_explicit"] == {"SH600000": False}
    assert report["state"] == "INCOMPLETE_STATUS_RETAINED_REQUIRES_REVIEW"
    assert report["constraints_complete"] is False
    record = verified_recent(Path(report["status_records"]["SH600000"]["path"]), report["scope"], NOW)
    assert record["rows"][-1]["isST"] == ""


@pytest.mark.parametrize("changed", ["sdk", "source", "midnight"])
def test_changed_source_or_actual_clock_prevents_completed_scope(case, monkeypatch, changed):
    def query(**request):
        result = case["query"](**request)
        if changed == "sdk":
            case["sdk_file"].write_text("# actual changed fixture bytes\n")
        elif changed == "source":
            original = bridge.file_hash
            monkeypatch.setattr(bridge, "file_hash", lambda path:
                                "0" * 64 if Path(path) == bridge.REPO / bridge.SOURCES[0]
                                else original(path))
        else:
            monkeypatch.setattr(bridge, "_clock", lambda: NOW + timedelta(days=1))
        return result

    case["vendor"].query_history_k_data_plus = query
    report = collect(case, instruments=["SH600000"])
    assert report["error"] is not None and report["full_scope_reader_usable"] is False
    assert (case["root"] / "responses/SH600000.json").is_file()


def test_no_dependency_install_or_environment_fallback_after_sdk_load_error(case, monkeypatch):
    def missing():
        raise ModuleNotFoundError("synthetic absent installed SDK")

    monkeypatch.setattr(bridge, "_sdk", missing)
    report = collect(case)
    assert report["error"]["error_type"] == "ModuleNotFoundError"
    assert not case["calls"] and report["history_calls_attempted"] == 0
    assert (case["root"] / "request.json").is_file()


def test_existing_constraint_overlay_accepts_new_status_schema_and_physical_pin(case, monkeypatch):
    report = collect(case, instruments=["SH600000"])
    calendar = Calendar(CALENDAR)
    day = NOW.date()
    previous = calendar.previous(day - timedelta(days=1))
    raw = ObservedSession(
        day, previous, day + timedelta(days=1),
        datetime.combine(day, time(9, 30), SHANGHAI), datetime.combine(day, time(15), SHANGHAI),
        datetime.combine(day, time(15, 5), SHANGHAI), "calendar", "synthetic-raw",
        {"SH600000": ObservedSecurity("SH600000", "SSE", Decimal("10"), Decimal("10.1"),
                                     1000000, 100, Decimal("0.01"), None, None, None,
                                     None, None, "synthetic-row", 1000000)})
    monkeypatch.setattr(forward_constraints, "_now", lambda: NOW)
    requests = forward_constraints._requests("SH600000", day, previous)
    values = {
        "quote": {"rc": 0, "data": {"f57": "600000", "f59": 2,
                   "f86": int(raw.close_at.timestamp()), "f43": 10.1, "f46": 10,
                   "f60": 10, "f51": 11, "f52": 9}},
        **{kind: {"resultcode": 200, "resultmsg": "success", "total": 0,
                  "count": 0, "records": []} for kind in ("dividend", "share_changes", "rights")},
    }

    def source(method, url):
        kind = next(key for key, request in requests.items() if request == (method, url))
        return json.dumps(values[kind]).encode(), {
            "method": method, "url": url, "requested_at": NOW.isoformat(),
            "observed_at": NOW.isoformat(), "http_status": 200, "error_type": None,
            "account_credentials_used": False}

    monkeypatch.setattr(forward_constraints, "_fetch", source)
    output = case["root"].parent / "new-constraints"
    forward_constraints.collect_constraints(instruments=["SH600000"], session=day,
                                           calendar=calendar, output_root=output)
    ref = report["status_records"]["SH600000"]
    result, evidence = forward_constraints.overlay_constraints(
        raw_session=raw, constraint_root=output,
        constraint_manifest_sha256=file_hash(output / "manifest.json"),
        pilot_instruments=["SH600000"],
        status_records={"SH600000": (Path(ref["path"]), ref["sha256"])}, now=NOW)
    assert result.securities["SH600000"].block_reason() is None
    assert result.securities["SH600000"].suspended is False
    assert evidence["account_started"] is False
    # A byte change cannot be passed to the unchanged overlay via the original pin.
    path = Path(ref["path"])
    value = json.loads(path.read_bytes())
    value["rows"][-1]["isST"] = "1"
    path.write_text(json.dumps(signed({key: val for key, val in value.items()
                                      if key != "evidence_sha256"})))
    with pytest.raises(ValueError, match="PINNED_RECEIPT_BYTES_CHANGED"):
        forward_constraints.overlay_constraints(
            raw_session=raw, constraint_root=output,
            constraint_manifest_sha256=file_hash(output / "manifest.json"),
            pilot_instruments=["SH600000"],
            status_records={"SH600000": (path, ref["sha256"])}, now=NOW)


@pytest.mark.parametrize("version", ["0.9.2", "0.9.4", "0.9.3-test"])
def test_original_sdk_version_required_before_import_or_login(case, monkeypatch, version):
    monkeypatch.setattr(bridge.importlib.metadata, "version", lambda _: version)
    monkeypatch.setattr(bridge, "_sdk", REAL_SDK_LOADER)
    report = collect(case)
    assert "BAOSTOCK" in report["error"]["error_code"] and not case["calls"]


def test_research_python_cannot_be_used_as_fallback_data_environment(case, monkeypatch):
    monkeypatch.setattr(bridge.sys, "version_info", (3, 11))
    monkeypatch.setattr(bridge, "_sdk", REAL_SDK_LOADER)
    report = collect(case)
    assert "API_DATA_PYTHON" in report["error"]["error_code"] and not case["calls"]


def test_output_cannot_be_resumed_or_overwritten(case):
    collect(case, instruments=["SH600000"])
    before = bridge.inventory(case["root"])
    with pytest.raises(ValueError, match="CREATE_ONLY_ROOT"):
        collect(case, instruments=["SH600000"])
    assert bridge.inventory(case["root"]) == before
    assert [kind for kind, _ in case["calls"]] == ["login", "history", "logout"]


@pytest.mark.parametrize("flag", ["--now", "--session", "--watch", "--retry", "--base"])
def test_cli_has_no_clock_backfill_retry_service_or_legacy_base_escape(case, monkeypatch, flag):
    monkeypatch.setattr(sys, "argv", [
        "collect_qlib_core_forward_status", "--instrument", "SH600000", "--calendar", str(CALENDAR),
        "--source-revision", "a" * 40, "--output-root", str(case["root"]),
        "--lease-path", str(case["lease"]), flag, "x"])
    with pytest.raises(SystemExit) as error:
        bridge.main()
    assert error.value.code == 2 and not case["calls"] and not case["root"].exists()


def test_live_flag_blocks_even_data_collection(case, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_DISABLED"):
        collect(case)
    assert not case["calls"] and not case["root"].exists()
