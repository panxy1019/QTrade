"""Synthetic selected receipts through a same-process real durable Paper Book.

Historical native calculation/HTTP bytes share the declared observation fixture
doubles. Only filesystem free-space and the private clock are controlled here;
candidate start, daily freeze, raw replay, constraints, risk/OMS and fills are real.
No actual owner/account is created or started by this test outside pytest temp.
"""

# ruff: noqa: F811 -- shared pytest fixtures use injected parameter names.
from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import test_pilot_candidate_observe as inputs
from test_candidate_forward import daily_version, stamp
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_pilot_candidate_observe import case  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401
from test_unified_store import store as storage_env  # noqa: F401

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import candidate_forward as candidates
from qtrade.research.data_versions import file_hash
from qtrade.research.topk_forward import ALLOCATION
from qtrade.research.workflow import digest
from scripts import run_pilot_candidate_observe as observation
from scripts import run_pilot_candidate_owner as owner


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(signed(value)))


def selection(profile, kind, day, **extra):
    path = profile.selection_root / kind / (str(day) + ".json")
    write(
        path,
        {
            **AUTHORITY,
            "schema_version": owner.READY_SCHEMA if kind == "ready" else owner.EOD_SCHEMA,
            "candidate_id": profile.value["candidate_id"],
            "candidate_sha256": profile.value["candidate_sha256"],
            "instruments_sha256": profile.value["instruments_sha256"],
            "session": str(day),
            "selected_at": profile.clock[0].isoformat(),
            **extra,
        },
    )
    return path


def ready(profile, version, day):
    return selection(
        profile,
        "ready",
        day,
        version_id=version.name,
        version_manifest_file_sha256=file_hash(version / "version.json"),
    )


def eod(profile, day, root, statuses, current, previous):
    return selection(
        profile,
        "eod",
        day,
        batch_ids=[current],
        previous_batch_ids=[previous],
        constraint_root=str(root),
        constraint_manifest_sha256=file_hash(root / "manifest.json"),
        status_records={
            code: {"path": str(path), "sha256": sha} for code, (path, sha) in statuses.items()
        },
    )


@pytest.fixture
def profile(case, monkeypatch):
    clock = [stamp(2, 8, 30)]
    monkeypatch.setattr(owner, "_clock", lambda: clock[0])
    monkeypatch.setattr(observation, "_clock", lambda: clock[0])
    monkeypatch.setattr(owner.shutil, "disk_usage", lambda _: SimpleNamespace(free=200 * 1024**3))
    candidate_path = case.tmp / "frozen-candidate.json"
    candidate_path.write_text(json.dumps(case.frozen))
    roots = {
        name: case.tmp / name
        for name in ("local-locks", "selected-inputs", "constraint-inputs", "status-inputs")
    }
    for path in roots.values():
        path.mkdir()
    constraints = roots["constraint-inputs"] / "first-day"
    shutil.copytree(case.constraint_root, constraints)
    statuses = {}
    for code, (path, sha) in case.statuses.items():
        target = roots["status-inputs"] / path.name
        shutil.copyfile(path, target)
        statuses[code] = target, sha
    value = {
        **AUTHORITY,
        "schema_version": owner.PROFILE_SCHEMA,
        "candidate_path": str(candidate_path),
        "candidate_file_sha256": file_hash(candidate_path),
        "candidate_id": case.frozen["candidate_id"],
        "candidate_sha256": case.frozen["evidence_sha256"],
        "instruments": case.frozen["instruments"],
        "instruments_sha256": digest(case.frozen["instruments"]),
        "source_revision": "f" * 40,
        "implementation_sources": owner._sources(),
        "run_root": str(case.tmp / "fresh-owner"),
        "local_lock_root": str(roots["local-locks"]),
        "data_database": str(case.setup.data.database),
        "version_base": str(case.version.parent),
        "raw_store": str(case.store.root),
        "calendar_path": str(case.calendar_path),
        "calendar_file_sha256": file_hash(case.calendar_path),
        "selection_root": str(roots["selected-inputs"]),
        "constraint_base": str(roots["constraint-inputs"]),
        "status_base": str(roots["status-inputs"]),
        "actor": "synthetic explicit human start",
        "expires_at": stamp(5).isoformat(),
        "poll_seconds": 1,
        "ready_deadline_minutes_before_open": 30,
        "eod_deadline_local": "19:00:00",
    }
    path = case.tmp / "owner-profile.json"
    write(path, value)
    return SimpleNamespace(
        value=signed(value),
        path=path,
        sha=file_hash(path),
        clock=clock,
        selection_root=roots["selected-inputs"],
        constraints=constraints,
        statuses=statuses,
        case=case,
    )


def fresh(profile):
    return owner.PilotOwner(
        owner.load_profile(profile.path, profile.sha), profile.path, profile.sha
    )


@pytest.mark.parametrize("native_topk", [False, True], ids=["v1", "v2-native"])
def test_same_process_fresh_start_freeze_observe_and_next_session_continuity(
    profile, monkeypatch, native_topk
):
    p = profile
    if native_topk:
        pytest.importorskip(
            "qlib", reason="actual v2 two-session Topk execution requires Qlib 0.9.7"
        )
        frozen = candidates.candidate_from_archive(
            p.case.archive,
            name="synthetic-native-two-session-pilot",
            opening_cash=D("10000"),
            fees=candidates._fees(p.case.frozen["fees"]),
            topk=2,
            risk_degree=D("0.5"),
            source_revision="e" * 40,
            now=stamp(2, 8, 15),
            allocation_method=ALLOCATION,
        )
        p.case.frozen = frozen
        candidate_path = Path(p.value["candidate_path"])
        candidate_path.write_text(json.dumps(frozen))
        value = {key: item for key, item in p.value.items() if key != "evidence_sha256"}
        value.update(
            candidate_file_sha256=file_hash(candidate_path),
            candidate_id=frozen["candidate_id"],
            candidate_sha256=frozen["evidence_sha256"],
            instruments=frozen["instruments"],
            instruments_sha256=digest(frozen["instruments"]),
        )
        write(p.path, value)
        p.value, p.sha = signed(value), file_hash(p.path)
    engine = fresh(p)
    book = engine.book
    assert book is not None and book.status()["running"]
    try:
        assert engine.cycle()["state"] == "WAITING_NEXT_READY"
        journal = book.book.bundle.journal.path
        wait_snapshot = {str(p): p.read_bytes() for p in journal.parent.glob("operations.sqlite*")}
        assert engine.cycle()["state"] == "WAITING_NEXT_READY"
        assert {
            str(p): p.read_bytes() for p in journal.parent.glob("operations.sqlite*")
        } == wait_snapshot
        ready(p, p.case.version, inputs.DAY - timedelta(days=1))
        assert engine.cycle()["state"] == "TARGET_FROZEN_AWAIT_OPEN"
        p.clock[0] = stamp(3, 2)
        assert engine.cycle()["state"] == "AWAIT_ACTUAL_EOD"
        p.clock[0] = inputs.CLOCK
        assert engine.cycle()["state"] == "WAITING_EOD_INPUTS"
        eod(p, inputs.DAY, p.constraints, p.statuses, p.case.current, p.case.previous)
        assert engine.cycle()["state"] == "OBSERVED"
        first = book.status()
        assert first["sessions"] == 1 and len(first["holdings"]) == 2
        assert len(book.book.bundle.journal.applied_trade_payloads()) == 2
        first_counts = book.book.holding_counts()
        if native_topk:
            first_report = json.loads(
                (
                    engine.root / "observations" / str(inputs.DAY) / "operator-report.json"
                ).read_bytes()
            )
            decision = first_report["observation"]["observation"]["topk_decision"]
            assert decision["signal_session"] == "2026-11-02"
            assert decision["holding_counts"] == {}
            assert first_counts == {symbol: 1 for symbol in first["holdings"]}
        # Complete days never invoke accounting observe a second time.
        original = observation.observe_pilot
        monkeypatch.setattr(observation, "observe_pilot", lambda *a, **k: pytest.fail("replay"))
        assert engine.cycle()["state"] == "WAITING_NEXT_READY"
        monkeypatch.setattr(observation, "observe_pilot", original)
        version = daily_version(p.case.setup, inputs.DAY, "pilot-owner-second")
        ready(p, version, inputs.DAY)
        assert engine.cycle()["state"] == "TARGET_FROZEN_AWAIT_OPEN"
        tomorrow = inputs.DAY + timedelta(days=1)
        p.clock[0] = stamp(4, 9, 30)
        current = inputs.raw_batch(
            p.case.store, p.case.frozen["instruments"], tomorrow, p.case.calendar
        )
        monkeypatch.setattr(inputs, "DAY", tomorrow)
        monkeypatch.setattr(inputs, "CLOCK", p.clock[0])
        constraints = p.constraints.parent / "second-day"
        statuses = inputs.vendor_inputs(
            constraints, p.case.frozen["instruments"], p.case.calendar, monkeypatch
        )
        moved = {}
        for code, (path, sha) in statuses.items():
            target = p.statuses[code][0].parent / ("second-" + path.name)
            shutil.copyfile(path, target)
            moved[code] = target, sha
        eod(p, tomorrow, constraints, moved, current, p.case.current)
        assert engine.cycle()["state"] == "OBSERVED"
        assert engine.book is book
        assert book.status()["sessions"] == 2
        assert book.status()["last_observation"]["session"] == str(tomorrow)
        assert book.status()["holdings"] == first["holdings"]
        if native_topk:
            second_report = json.loads(
                (engine.root / "observations" / str(tomorrow) / "operator-report.json").read_bytes()
            )
            decision = second_report["observation"]["observation"]["topk_decision"]
            assert decision["signal_session"] == "2026-11-03"
            assert decision["holding_counts"] == first_counts
            assert book.book.holding_counts() == {symbol: 2 for symbol in first["holdings"]}
    finally:
        engine.close("SYNTHETIC_TEST_STOP")
    terminal = json.loads((engine.root / "owner-terminal.json").read_bytes())
    assert terminal["state"] == "HALTED" and not terminal["automatic_recovery"]
    assert not book.book.bundle.runtime.status.running
    assert book.book.bundle.risk.state.value == "HALTED"


@pytest.mark.parametrize("fault", ["future", "wrong_scope", "wrong_sha", "deadline", "source"])
def test_bad_selected_inputs_or_actual_clock_halt_before_fills(profile, monkeypatch, fault):
    p = profile
    ready_path = ready(p, p.case.version, inputs.DAY - timedelta(days=1))
    if fault in {"future", "wrong_scope", "wrong_sha"}:
        value = json.loads(ready_path.read_bytes())
        del value["evidence_sha256"]
        if fault == "future":
            value["selected_at"] = stamp(4).isoformat()
        elif fault == "wrong_scope":
            value["instruments_sha256"] = "0" * 64
        else:
            value["version_manifest_file_sha256"] = "0" * 64
        write(ready_path, value)
    engine = fresh(p)
    if fault == "deadline":
        p.clock[0] = stamp(3, 1, 15)  # 09:15 Shanghai, past 09:00 readiness deadline.
    elif fault == "source":
        monkeypatch.setattr(owner, "_sources", lambda: {})
    with pytest.raises(ValueError):
        engine.cycle()
    assert engine.book is not None
    assert not engine.book.book.bundle.journal.applied_trade_payloads()
    assert not engine.book.book.bundle.runtime.status.running
    assert engine.book.book.bundle.risk.state.value == "HALTED"
    assert (engine.root / "owner-terminal.json").is_file()


def test_existing_run_is_rejected_without_book_open_or_lease(profile, monkeypatch):
    root = profile.case.tmp / "fresh-owner"
    root.mkdir()
    journal = root / "retained-journal"
    journal.write_bytes(b"do not reopen or adopt")
    before = {str(p): p.read_bytes() for p in profile.case.tmp.rglob("*") if p.is_file()}
    monkeypatch.setattr(
        owner, "_lease", lambda *a: pytest.fail("existing run must fail before lease")
    )
    monkeypatch.setattr(
        owner.candidates.CandidatePaper,
        "create",
        lambda *a, **k: pytest.fail("must not create/adopt"),
    )
    with pytest.raises(ValueError, match="FRESH_RUN_REQUIRED"):
        owner.run_owner(profile.path, profile.sha, stop=Event())
    assert {str(p): p.read_bytes() for p in profile.case.tmp.rglob("*") if p.is_file()} == before


def test_reserve_is_enforced_before_any_store_creation(profile, monkeypatch):
    monkeypatch.setattr(
        owner.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * 1024**3 - 1)
    )
    with pytest.raises(ValueError, match="NFS_RESERVE_100_GIB_REQUIRED"):
        fresh(profile)
    assert not (profile.case.tmp / "fresh-owner").exists()


def test_candidate_uses_existing_large_document_bound_without_widening_operator_inputs(profile):
    # This is the exact signed candidate produced by the real fixture pipeline,
    # serialized with whitespace only; its shape/evidence remain unchanged.
    candidate_path = Path(profile.value["candidate_path"])
    candidate_path.write_text(json.dumps(profile.case.frozen, indent=32))
    assert candidate_path.stat().st_size > 64_000
    value = {key: item for key, item in profile.value.items() if key != "evidence_sha256"}
    value["candidate_file_sha256"] = file_hash(candidate_path)
    write(profile.path, value)
    sha = file_hash(profile.path)
    admitted = owner.load_profile(profile.path, sha)
    engine = owner.PilotOwner(admitted, profile.path, sha)
    engine.close("SYNTHETIC_LARGE_CANDIDATE_TEST")
    assert engine.closed
    selection_path = ready(profile, profile.case.version, inputs.DAY - timedelta(days=1))
    for path in (profile.path, selection_path):
        with path.open("a") as handle:
            handle.write(" " * 64_001)
        with pytest.raises(ValueError, match="OPERATOR_DOCUMENT_BOUND"):
            owner._document(path, file_hash(path))


def test_close_closes_database_even_when_status_report_write_fails(profile, monkeypatch):
    engine = fresh(profile)
    assert engine.book is not None
    db = engine.book.book.db
    monkeypatch.setattr(engine, "_state", lambda *a, **k: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError, match="full"):
        engine.close("SYNTHETIC_WRITE_FAILURE")
    assert engine.closed
    assert not engine.book.book.bundle.runtime.status.running
    assert engine.book.book.bundle.risk.state.value == "HALTED"
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        db.execute("SELECT 1")
    engine.close("IDEMPOTENT")


def test_linux_lease_is_exclusive_and_does_not_reopen_store(profile):
    pytest.importorskip("fcntl", reason="actual Linux flock required")
    with owner._lease(profile.value):  # noqa: SIM117 -- outer lease must remain held.
        with pytest.raises(BlockingIOError), owner._lease(profile.value):
            pytest.fail("second owner entered")
    with pytest.raises(RuntimeError), owner._lease(profile.value):
        raise RuntimeError("synthetic failure releases flock")
    with owner._lease(profile.value):
        pass
    assert not (profile.case.tmp / "fresh-owner").exists()


@pytest.mark.parametrize("termination", ["term", "kill"])
def test_linux_actual_process_exit_never_restarts_an_existing_store(profile, termination):
    pytest.importorskip("fcntl", reason="actual Linux process/lease lifecycle required")
    harness = """
import signal, sys
from datetime import datetime
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from scripts import run_pilot_candidate_owner as owner
# Declared synthetic clock and free-space controls, not a production CLI option.
owner._clock = lambda: datetime.fromisoformat(sys.argv[3])
owner.shutil.disk_usage = lambda _: SimpleNamespace(free=200 * 1024**3)
stop = Event()
signal.signal(signal.SIGTERM, lambda *_: stop.set())
owner.run_owner(Path(sys.argv[1]), sys.argv[2], stop=stop)
"""
    repo = Path(owner.__file__).resolve().parents[1]
    environment = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT") if key in os.environ}
    environment.update(
        PYTHONPATH=str(repo / "src") + os.pathsep + str(repo),
        PYTHONDONTWRITEBYTECODE="1",
        LIVE_TRADING_ENABLED="false",
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            harness,
            str(profile.path),
            profile.sha,
            profile.clock[0].isoformat(),
        ],
        cwd=repo,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    root = Path(profile.value["run_root"])
    try:
        deadline = time.monotonic() + 20
        while not list((root / "reports").glob("*-STARTED_FRESH.json")):
            if process.poll() is not None or time.monotonic() >= deadline:
                out, err = process.communicate(timeout=5)
                pytest.fail(f"synthetic owner did not start: {out!r} {err!r}")
            time.sleep(0.05)
        process.send_signal(signal.SIGTERM if termination == "term" else signal.SIGKILL)
        out, err = process.communicate(timeout=20)
        assert not out and not err
        assert process.returncode == (0 if termination == "term" else -signal.SIGKILL)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
    terminal = root / "owner-terminal.json"
    if termination == "term":
        assert json.loads(terminal.read_bytes())["state"] == "HALTED"
        halted = list((root / "reports").glob("*-HALTED.json"))
        assert halted and json.loads(halted[0].read_bytes())["running"] is False
    else:
        assert not terminal.exists()
    with owner._lease(profile.value):
        pass
    before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="FRESH_RUN_REQUIRED"):
        owner.run_owner(profile.path, profile.sha, stop=Event())
    assert {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
