"""Frozen clocks and child/account stubs: component tests, never future evidence."""

# ruff: noqa: F811 -- imported software collection fixtures are injected by pytest.
from __future__ import annotations

import argparse
import builtins
import copy
import json
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_qlib_core_forward_raw import (  # noqa: F401
    case as raw_case,
)
from test_qlib_core_forward_raw import collect as collect_raw
from test_qlib_core_forward_raw import store  # noqa: F401

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import forward
from qtrade.research.qlib_core.contract import inventory, read_json, write_once
from qtrade.research.workflow import digest
from qtrade.risk import KillState
from scripts import collect_qlib_core_forward_raw as raw_collector
from scripts import run_qlib_core_forward_observer as observer
from scripts.qlib_forward_paper_adapter import observed_session

SCOPE = ["SH600000", "SH600004", "SH600006", "SH600007", "SZ000001"]


def raw_report(root, day, calendar_sha):
    root.mkdir()
    value = {"schema_version": observer.RAW_SCHEMA,
        "state": "FULL_SCOPE_RAW_BASELINE_AVAILABLE", "scope": {"instruments": SCOPE},
        "day": day, "finished_at": day + "T17:00:00+08:00", "calendar_sha256": calendar_sha,
        "full_scope_reader_usable": True, "store_root": str(root / "store"),
        "batch_id": day.replace("-", "").ljust(32, "0"), "files": inventory(root)}
    write_once(root / "report.json", {**value, "report_id": digest(value)})
    return root / "report.json"


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    clock = [datetime.fromisoformat("2026-11-03T17:15:00+08:00")]
    monkeypatch.setattr(observer, "_clock", lambda: clock[0])
    calendar = tmp_path / "calendar.json"
    write_once(calendar, {"valid_from": "2026-01-01", "valid_through": "2026-12-31",
                          "weekday_closures": []})
    candidate = tmp_path / "candidate.json"
    write_once(candidate, {"fixture": "component only"})
    lease = tmp_path / "original-lease.lock"
    lease.write_bytes(b"original lock bytes")
    base, initial = tmp_path / "base", tmp_path / "initial"
    for root in (base, initial):
        root.mkdir()
        for name in ("contract.json", "manifest.json", "quality-acceptance.json"):
            write_once(root / name, {"fixture": "component only"})
    baseline = raw_report(tmp_path / "baseline", "2026-11-03", file_hash(calendar))
    args = argparse.Namespace(candidate=candidate, candidate_sha256=file_hash(candidate),
        calendar=calendar, calendar_sha256=file_hash(calendar), initial_dataset_root=initial,
        base_root=base, baseline_report=baseline, baseline_report_sha256=file_hash(baseline),
        account_root=tmp_path / "new-account", output_root=tmp_path / "new-output",
        data_python=Path(sys.executable), qlib_python=Path(sys.executable), lease_path=lease,
        source_revision="a" * 40, expires_at="2026-11-05T23:00:00+08:00", actor="explicit-test")
    monkeypatch.setattr(forward, "read_candidate", lambda path: {"candidate_id": "f" * 64,
                                                             "scope": list(SCOPE)})
    monkeypatch.setattr(forward, "admission_readiness", lambda **kw: {
        "target_ready": True, "execution_at": "2026-11-04T09:30:00+08:00",
        "data": {"actual_end": "2026-11-03"}})
    monkeypatch.setattr(observer, "_sources", lambda: {"component-test": "1" * 64})
    events, instances, children = [], [], []
    control = {"constraints": "CONSTRAINT_INPUTS_COMPLETE", "child_failure": None,
               "check_details": {}, "observation_status": "PAPER_OBSERVED", "nav": "100000"}

    def create(**kwargs):
        kwargs["root"].mkdir()
        events.append("create")

    class Account:
        def __init__(self, root, candidate_path):
            instances.append(self)
            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE sessions(day TEXT PRIMARY KEY,status TEXT)")
            runtime = SimpleNamespace(status=SimpleNamespace(running=False))
            risk = SimpleNamespace(state=KillState.NORMAL)

            def stop(*, actor):
                runtime.status.running = False
                events.append("stop")

            def incident(reason):
                risk.state = KillState.HALTED
                events.append("incident")

            runtime.stop = stop
            self.book = SimpleNamespace(db=db, bundle=SimpleNamespace(
                runtime=runtime, risk=risk, report_incident=incident))

        def start_fresh(self, **kwargs):
            assert set(kwargs) == {"actor", "dataset_root", "calendar"}
            events.append("start")
            self.book.bundle.runtime.status.running = True

        def freeze_target(self, **kwargs):
            assert set(kwargs) == {"target_root", "calendar"}  # No reconcile_actor.
            events.append("freeze")

        def observe(self, **kwargs):
            assert set(kwargs) == {"request", "calendar"}
            day = kwargs["request"]["day"]
            assert kwargs["request"]["constraint_quote_source"] == "tencent"
            self.book.db.execute("INSERT INTO sessions VALUES (?, 'COMPLETE')", (day,))
            events.append("observe:" + day)
            return {"observation": {"status": control["observation_status"],
                                    "net_asset_value": control["nav"]}}

        def close(self):
            self.book.db.close()
            events.append("close")

    def child(config, name, interpreter, module, arguments, expiry):
        children.append((name, interpreter, module, arguments))
        if control["child_failure"] == name:
            raise RuntimeError("synthetic child source failure")
        flag = "--output" if "score" in name else "--output-root"
        output = Path(arguments[arguments.index(flag) + 1])
        if name.endswith("-raw"):
            raw_report(output, name[:10], file_hash(calendar))
        else:
            output.mkdir()
        if name.endswith("-status"):
            write_once(output / "report.json", {"status_records": {}})
        if name.endswith("-constraints"):
            assert arguments[-4:] == ["--quote-source", "tencent", "--http-attempts", "2"]
            write_once(output / "manifest.json", {"fixture": "component only"})

    def sleep(seconds):
        clock[0] = datetime.fromisoformat(
            "2026-11-04T16:35:00+08:00" if clock[0].day == 3 else "2026-11-05T16:35:00+08:00")

    monkeypatch.setattr(forward, "create_new_account", create)
    monkeypatch.setattr(forward, "NativeForwardAccount", Account)
    monkeypatch.setattr(forward, "check_observed_constraints",
                        lambda **kw: {"state": control["constraints"], **control["check_details"]})
    monkeypatch.setattr(observer, "_child", child)
    monkeypatch.setattr(observer, "_combined_store", lambda reports, output: output.mkdir())
    monkeypatch.setattr(observer.time, "sleep", sleep)
    return SimpleNamespace(args=args, events=events, instances=instances, children=children,
                           control=control, clock=clock)


def test_same_instance_fresh_start_once_two_sessions_and_no_third_target(case):
    value = observer.run(case.args)
    assert value["observed_sessions"] == ["2026-11-04", "2026-11-05"]
    assert value["future_session_accepted"] is False
    assert len(case.instances) == 1
    assert case.events == ["create", "start", "freeze", "observe:2026-11-04", "freeze",
                           "observe:2026-11-05", "stop", "close"]
    signal = [row for row in case.children if row[0].endswith("-signal")]
    assert len(signal) == 1 and "--collect-metadata" in signal[0][3]
    assert len([row for row in case.children if "score" in row[0]]) == 2
    assert read_json(case.args.output_root / "plan.json")["max_sessions"] == 2
    with pytest.raises(ValueError, match="CREATE_ONLY_ROOT"):
        observer.run(case.args)
    assert len(case.instances) == 1 and case.events.count("start") == 1


@pytest.mark.parametrize("kind", ["constraints", "raw", "status", "signal"])
def test_source_failure_stops_without_retry_or_next_risk(case, kind):
    case.control["child_failure"] = "2026-11-04-" + kind
    with pytest.raises(RuntimeError, match="synthetic child source failure"):
        observer.run(case.args)
    names = [row[0] for row in case.children]
    assert names.count(case.control["child_failure"]) == 1
    assert case.events.count("freeze") == 1
    assert "incident" in case.events and case.events[-2:] == ["stop", "close"]
    failure = read_json(case.args.output_root / "failure.json")
    assert failure["automatic_retry"] is failure["automatic_recovery"] is False
    assert "synthetic child source failure" in failure["traceback"]


def test_incomplete_constraints_never_become_mark_only_or_observe(case):
    case.control["constraints"] = "WAITING"
    with pytest.raises(ValueError, match="SOURCE_CONSTRAINTS_WAITING"):
        observer.run(case.args)
    assert not any(event.startswith("observe:") for event in case.events)
    assert not any(row[0].endswith("-signal") for row in case.children)
    assert case.events.count("freeze") == 1


def test_complete_facts_with_order_exclusions_reach_book_without_dropping_scope(case):
    case.control["constraints"] = "CONSTRAINT_INPUTS_COMPLETE_WITH_ORDER_EXCLUSIONS"
    exclusions = {SCOPE[0]: "ST_EXCLUDED", SCOPE[1]: "SUSPENDED",
                  SCOPE[2]: "CORPORATE_ACTION_REQUIRES_RECONCILIATION"}
    case.control["check_details"] = {"order_exclusions": exclusions,
        "security_block_reasons": {code: exclusions.get(code) for code in SCOPE},
        "input_block_reasons": {code: None for code in SCOPE}}
    result = observer.run(case.args)
    assert result["observed_sessions"] == ["2026-11-04", "2026-11-05"]
    assert len(case.instances) == 1 and case.events.count("start") == 1
    assert case.events.count("freeze") == 2
    for day in result["observed_sessions"]:
        checked = read_json(case.args.output_root / day / "constraint-check.json")
        assert checked["order_exclusions"] == exclusions
        assert set(checked["security_block_reasons"]) == set(SCOPE)
    for name, _, _, arguments in case.children:
        if name.endswith(("-raw", "-status", "-constraints", "-signal")):
            selected = [arguments[index + 1] for index, value in enumerate(arguments)
                        if value == "--instrument"]
            assert selected == SCOPE  # Only Book owns per-stock order rejection.


@pytest.mark.parametrize("reason", ["PREVIOUS_SESSION_VOLUME_UNKNOWN", "RAW_PRICE_INVALID",
                                   "UNKNOWN_ST_STATUS", "MISSING_OBSERVED_SECURITY"])
def test_order_exclusions_cannot_promote_incomplete_source_inputs(case, reason):
    case.control["constraints"] = "WAITING"
    case.control["check_details"] = {"order_exclusions": {SCOPE[0]: "ST_EXCLUDED"},
                                     "input_block_reasons": {SCOPE[0]: reason}}
    with pytest.raises(ValueError, match="SOURCE_CONSTRAINTS_WAITING"):
        observer.run(case.args)
    assert not any(event.startswith("observe:") for event in case.events)
    assert case.events.count("freeze") == 1
    assert not any(row[0].endswith("-signal") for row in case.children)


def test_order_exclusion_state_still_stops_on_unvalued_book_result(case):
    case.control["constraints"] = "CONSTRAINT_INPUTS_COMPLETE_WITH_ORDER_EXCLUSIONS"
    case.control["check_details"] = {"order_exclusions": {
        SCOPE[0]: "CORPORATE_ACTION_REQUIRES_RECONCILIATION"}}
    case.control["observation_status"], case.control["nav"] = "HALTED_UNVALUED", None
    with pytest.raises(ValueError, match="UNRESOLVED_SESSION"):
        observer.run(case.args)
    retained = read_json(case.args.output_root / "2026-11-04/observation.json")
    assert retained["observation"]["net_asset_value"] is None
    assert case.events.count("freeze") == 1 and "incident" in case.events
    assert not any(row[0].endswith("-signal") for row in case.children)


@pytest.mark.parametrize("change", ["expiry", "source", "configuration", "executable", "halt"])
def test_waiting_process_never_recovers_halt_or_ignores_drift(case, monkeypatch, change):
    def change_while_waiting(seconds):
        if change == "expiry":
            case.clock[0] = datetime.fromisoformat("2026-11-06T00:00:00+08:00")
        elif change == "source":
            monkeypatch.setattr(observer, "_sources", lambda: {"changed": "2" * 64})
        elif change == "configuration":
            (case.args.output_root / "plan.json").write_text("changed configuration")
        elif change == "executable":
            case.args.data_python = case.args.output_root / "another-python"
            case.args.data_python.write_bytes(b"component fixture executable switched")
        else:
            case.instances[0].book.bundle.risk.state = KillState.HALTED

    monkeypatch.setattr(observer.time, "sleep", change_while_waiting)
    with pytest.raises(ValueError, match="EXPIRED|CHANGED|NO_RECOVERY"):
        observer.run(case.args)
    assert case.events.count("start") == case.events.count("freeze") == 1
    assert not any(event.startswith("observe:") for event in case.events)
    assert len(case.children) == 1  # Initial scorer only, no retry/collector/reconcile.


@pytest.mark.parametrize("change", ["started_root", "expired", "candidate_pin", "past_open"])
def test_existing_root_or_invalid_admission_cannot_start_or_collect(case, change):
    if change == "started_root":
        case.args.account_root.mkdir()
        write_once(case.args.account_root / "started.json", {"old_grant": True})
    elif change == "expired":
        case.args.expires_at = "2026-11-03T17:00:00+08:00"
    elif change == "candidate_pin":
        case.args.candidate.write_text("changed")
    else:
        case.clock[0] = datetime.fromisoformat("2026-11-04T10:00:00+08:00")
    with pytest.raises(ValueError):
        observer.run(case.args)
    assert case.instances == case.children == case.events == []


def test_child_has_controlled_argv_bounded_timeout_and_no_http_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("QTRADE_GENERAL_RESEARCH_SECRET", "test-private-do-not-forward")
    monkeypatch.setenv("QTRADE_RESEARCH_PASSWORD_HASH", "test-private-do-not-forward")
    monkeypatch.setenv("QTRADE_AKSHARE_NONCOMMERCIAL_ACK", "true")
    (tmp_path / "children").mkdir()
    args = argparse.Namespace(output_root=tmp_path)
    now = datetime.fromisoformat("2026-11-04T17:00:00+08:00")
    monkeypatch.setattr(observer, "_clock", lambda: now)
    captured = []

    def run(argv, **kwargs):
        captured.append((argv, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(observer.subprocess, "run", run)
    observer._child(args, "raw", Path(sys.executable), "scripts.collect_qlib_core_forward_raw",
                    ["--output-root", str(tmp_path / "raw")], now.replace(hour=18))
    argv, kwargs = captured[0]
    assert argv[1:5] == ["-B", "-P", "-m", "scripts.collect_qlib_core_forward_raw"]
    assert kwargs["timeout"] == 1200 and "shell" not in kwargs
    assert not any("SECRET" in key or "PASSWORD" in key for key in kwargs["env"])
    assert kwargs["env"]["LIVE_TRADING_ENABLED"] == "false"
    with pytest.raises(FileExistsError):
        observer._child(args, "raw", Path(sys.executable), "scripts.collect_qlib_core_forward_raw",
                        [], now.replace(hour=18))
    assert len(captured) == 1


def test_real_store_copy_preserves_fixture_raw_bytes_and_original_clocks(raw_case, tmp_path):
    # Real collection/parser/store helper, synthetic transport; not vendor evidence.
    report = collect_raw(raw_case)
    path = raw_case["root"] / "report.json"
    before = {name: pin for name, pin in inventory(raw_case["root"]).items()}
    assert observer._raw_report(path, SCOPE) == report
    output = tmp_path / "combined"
    observer._combined_store([report], output)
    original = Path(report["store_root"])
    for path in original.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (output / path.relative_to(original)).read_bytes()
    assert inventory(raw_case["root"]) == before
    changed = copy.deepcopy(report)
    changed["scope"]["instruments"] = list(reversed(SCOPE))
    path = raw_case["root"] / "report.json"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="RAW_SCOPE_CHANGED"):
        observer._raw_report(path, SCOPE)


def test_combined_two_real_fixture_stores_supply_preopen_previous_volume(
    raw_case, tmp_path, monkeypatch,
):
    from qtrade.monitoring.data_freshness import Calendar

    first = collect_raw(raw_case)
    previous_bytes = inventory(raw_case["root"])
    day_two = datetime.fromisoformat("2026-11-04T17:00:00+08:00")
    original_source = raw_case["source"]

    def second_day_source(source_id, params):
        capture = original_source(source_id, params)
        return {**capture, "received_at": day_two.isoformat(),
                "body": capture["body"].replace(b"2026-11-03", b"2026-11-04")}

    monkeypatch.setattr(raw_collector, "_clock", lambda: day_two)
    monkeypatch.setattr(raw_collector.collector, "fetch", second_day_source)
    second = collect_raw({**raw_case, "root": tmp_path / "second-day-raw"})
    combined = tmp_path / "two-original-stores"
    observer._combined_store([first, second], combined)
    session, evidence = observed_session(
        combined, [second["batch_id"]], day=day_two.date(), instruments=SCOPE,
        calendar=Calendar(raw_collector.REPO / "configs/observer_calendar_2026.json"),
        previous_batch_ids=[first["batch_id"]], now=day_two,
    )
    assert all(row.previous_session_volume == 1_000_000 for row in session.securities.values())
    assert evidence["raw_replay_verified"] is True
    assert inventory(raw_case["root"]) == previous_bytes


def test_combination_rechecks_original_receipt_bytes_after_wait(raw_case, tmp_path):
    from scripts.unified_store import UnifiedBatchStore

    report = collect_raw(raw_case)
    store = UnifiedBatchStore(Path(report["store_root"]))
    batch = store.batch_path(report["batch_id"])
    batch.write_bytes(batch.read_bytes() + b"\n")
    assert store.load(report["batch_id"])["batch_id"] == report["batch_id"]
    with pytest.raises(ValueError, match="ORIGINAL_BATCH_MANIFEST_CHANGED"):
        observer._combined_store([report], tmp_path / "combined-tampered")


def test_child_timeout_keeps_create_only_intent_without_retry(tmp_path, monkeypatch):
    (tmp_path / "children").mkdir()
    now = datetime.fromisoformat("2026-11-04T17:00:00+08:00")
    monkeypatch.setattr(observer, "_clock", lambda: now)
    calls = []

    def timeout(argv, **kwargs):
        calls.append(argv)
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(observer.subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        observer._child(argparse.Namespace(output_root=tmp_path), "raw", Path(sys.executable),
                        "scripts.collect_qlib_core_forward_raw", [], now.replace(hour=18))
    assert len(calls) == 1 and (tmp_path / "children/raw.intent.json").is_file()
    assert not (tmp_path / "children/raw.exit.json").exists()


def test_source_inventory_matches_original_catalogs_without_importing_collectors_or_api(
    monkeypatch
):
    from scripts.collect_qlib_core_forward_status import SOURCES as status_sources

    expected = set(forward._sources()) | set(raw_collector.SOURCES) | set(status_sources) | {
        "scripts/run_qlib_core_forward_observer.py", "scripts/collect_forward_constraints.py",
    }
    original = builtins.__import__
    attempted = []

    def guarded(name, *args, **kwargs):
        if name.startswith("qtrade.api") or name in {
            "scripts.collect_qlib_core_forward_raw", "scripts.collect_qlib_core_forward_status",
            "scripts.collect_unified_data",
        }:
            attempted.append(name)
            raise AssertionError("Qlib parent imported API/data collector code")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    actual = observer._sources()
    assert actual == {name: file_hash(observer.REPO / name) for name in sorted(expected)}
    assert attempted == []


def test_literal_catalog_reads_metadata_without_executing_any_source(tmp_path, monkeypatch):
    monkeypatch.setattr(observer, "REPO", tmp_path)
    for name in ("first.py", "second.py"):
        (tmp_path / name).write_text('raise AssertionError("source must not execute")\n')
    (tmp_path / "catalog.py").write_text(
        'raise AssertionError("collector must not execute")\n'
        'SOURCES = ("first.py", "second.py")\n'
    )
    assert observer._literal_sources("catalog.py") == ("first.py", "second.py")


@pytest.mark.parametrize("catalog", [
    'SOURCES = tuple(("first.py",))',
    'SOURCES = (*OTHER, "first.py")',
    'SOURCES = ("first.py",)\nSOURCES += ("second.py",)',
    'SOURCES = ("first.py",)\nSOURCES = ("second.py",)',
    'SOURCES = ("first.py",)\nSOURCES.extend(("second.py",))',
    'SOURCES = ("first.py",)\nSOURCES[0] = "second.py"',
    'if True:\n SOURCES = ("first.py",)',
    'SOURCES = ("first.py", "first.py")',
    'SOURCES = ["first.py"]',
    'SOURCES = ()',
    'SOURCES = (42,)',
    'SOURCES = ("../outside.py",)',
    'SOURCES = ("/absolute.py",)',
    'SOURCES = ("C:/absolute.py",)',
    'SOURCES = ("nested\\\\escape.py",)',
    'SOURCES = ("./first.py",)',
    'SOURCES = ("nested//first.py",)',
    'SOURCES = ("config.json",)',
    'SOURCES = ("missing.py",)',
])
def test_dynamic_duplicate_or_unsafe_source_catalog_is_rejected(tmp_path, monkeypatch, catalog):
    monkeypatch.setattr(observer, "REPO", tmp_path)
    for name in ("first.py", "second.py", "config.json"):
        (tmp_path / name).write_text("not executable metadata\n")
    (tmp_path / "catalog.py").write_text(catalog + "\n")
    with pytest.raises(ValueError):
        observer._literal_sources("catalog.py")


def test_catalog_itself_cannot_escape_controlled_repository(tmp_path, monkeypatch):
    repository = tmp_path / "repository"
    repository.mkdir()
    monkeypatch.setattr(observer, "REPO", repository)
    (tmp_path / "outside.py").write_text('SOURCES = ("first.py",)\n')
    with pytest.raises(ValueError, match="SOURCE_CATALOG_PATH"):
        observer._literal_sources("../outside.py")
