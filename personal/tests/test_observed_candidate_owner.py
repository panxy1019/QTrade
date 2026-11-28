"""Synthetic raw/vendor/READY files through real readers and durable v3 Paper.

Only upstream HTTP, historical research execution and private clocks are fixture
doubles. No actual future market observation or account is claimed. Native/OS
tests skip explicitly when their real dependencies are unavailable.
"""

# ruff: noqa: F811 -- shared fixtures intentionally match injected parameter names.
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
import test_pilot_candidate_observe as fixtures
from test_candidate_forward import daily_version, stamp
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_pilot_candidate_observe import case as pilot_case  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401
from test_unified_store import store as storage_env  # noqa: F401

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import candidate_forward as legacy
from qtrade.research import observed_candidate as candidates
from qtrade.research.data_versions import file_hash
from qtrade.research.topk_forward import ALLOCATION
from qtrade.research.workflow import canonical, digest
from scripts import observed_candidate_inputs as inputs
from scripts import run_observed_candidate_owner as owner


@pytest.fixture
def profile(pilot_case, monkeypatch):
    case = pilot_case
    clock = [stamp(2, 8, 30)]
    for module in (owner, inputs, candidates):
        monkeypatch.setattr(module, "_clock", lambda: clock[0])
    monkeypatch.setattr(owner.shutil, "disk_usage", lambda _: SimpleNamespace(free=200 * 1024**3))
    frozen = candidates.freeze_candidate(
        case.frozen, source_revision="a" * 40, knowledge_policy=candidates.READY_OBSERVED
    )
    path = case.tmp / "v3-candidate.json"
    path.write_bytes(canonical(frozen))
    roots = {
        name: case.tmp / name for name in ("v3-lock", "v3-selection", "v3-status", "v3-inputs")
    }
    for root in roots.values():
        root.mkdir()
    constraints = roots["v3-inputs"] / "day-one"
    shutil.copytree(case.constraint_root, constraints)
    statuses = {}
    for code, (source, sha) in case.statuses.items():
        target = roots["v3-status"] / source.name
        shutil.copyfile(source, target)
        statuses[code] = target, sha
    value = {
        **AUTHORITY,
        "schema_version": owner.PROFILE_SCHEMA,
        "candidate_path": str(path),
        "candidate_file_sha256": file_hash(path),
        "candidate_id": frozen["candidate_id"],
        "candidate_sha256": frozen["evidence_sha256"],
        "instruments": case.frozen["instruments"],
        "instruments_sha256": digest(case.frozen["instruments"]),
        "source_revision": "a" * 40,
        "implementation_sources": owner._sources(),
        "run_root": str(case.tmp / "v3-owner"),
        "local_lock_root": str(roots["v3-lock"]),
        "data_database": str(case.setup.data.database),
        "version_base": str(case.version.parent),
        "raw_store": str(case.store.root),
        "calendar_path": str(case.calendar_path),
        "calendar_file_sha256": file_hash(case.calendar_path),
        "selection_root": str(roots["v3-selection"]),
        "constraint_base": str(roots["v3-inputs"]),
        "status_base": str(roots["v3-status"]),
        "actor": "synthetic explicit fresh owner",
        "expires_at": stamp(5).isoformat(),
        "poll_seconds": 1,
        "ready_deadline_minutes_before_open": 30,
        "eod_deadline_local": "19:00:00",
    }
    profile_path = case.tmp / "v3-profile.json"
    profile_path.write_bytes(canonical(signed(value)))
    return SimpleNamespace(
        case=case,
        clock=clock,
        frozen=frozen,
        value=signed(value),
        path=profile_path,
        sha=file_hash(profile_path),
        constraints=constraints,
        statuses=statuses,
    )


def fresh(p):
    return owner.ObservedOwner(owner.load_profile(p.path, p.sha), p.path, p.sha)


def ready(p, root, day):
    return owner.seal_selection(
        p.path,
        p.sha,
        kind="ready",
        session=day,
        fields={
            "version_id": root.name,
            "version_manifest_file_sha256": file_hash(root / "version.json"),
        },
    )


def eod(p, day, constraints=None, statuses=None, current=None, previous=None):
    return owner.seal_selection(
        p.path,
        p.sha,
        kind="eod",
        session=day,
        fields={
            "batch_ids": [current or p.case.current],
            "previous_batch_ids": [previous or p.case.previous],
            "constraint_root": str(constraints or p.constraints),
            "constraint_manifest_sha256": file_hash(
                (constraints or p.constraints) / "manifest.json"
            ),
            "status_records": {
                code: {"path": str(path), "sha256": sha}
                for code, (path, sha) in (statuses or p.statuses).items()
            },
        },
    )


@pytest.mark.parametrize("mode", ["ready-observed", "strict-mark-only", "native-topk"])
def test_two_day_owner_joins_real_readers_keeps_one_book_and_never_replays(
    profile, monkeypatch, mode
):
    p = profile
    if mode != "ready-observed":
        base = p.case.frozen
        if mode == "native-topk":
            pytest.importorskip(
                "qlib", reason="actual Qlib 0.9.7 is required for native owner acceptance"
            )
            base = legacy.candidate_from_archive(
                p.case.archive,
                name="v3-native-owner",
                opening_cash=D("10000"),
                fees=legacy._fees(base["fees"]),
                topk=2,
                risk_degree=D("0.5"),
                source_revision="e" * 40,
                allocation_method=ALLOCATION,
                now=stamp(2, 8, 15),
            )
        frozen = candidates.freeze_candidate(
            base,
            source_revision="a" * 40,
            knowledge_policy=candidates.ROW_CLOCKS
            if mode == "strict-mark-only"
            else candidates.READY_OBSERVED,
        )
        path = Path(p.value["candidate_path"])
        path.write_bytes(canonical(frozen))
        value = {
            **p.value,
            "candidate_id": frozen["candidate_id"],
            "candidate_sha256": frozen["evidence_sha256"],
            "candidate_file_sha256": file_hash(path),
        }
        p.path.write_bytes(
            canonical(signed({k: v for k, v in value.items() if k != "evidence_sha256"}))
        )
        p.value, p.sha = json.loads(p.path.read_bytes()), file_hash(p.path)
    engine = fresh(p)
    book = engine.book
    assert book is not None
    try:
        assert engine.cycle()["state"] == "WAITING_NEXT_READY"
        journal = book.book.bundle.journal.path
        before = {path: path.read_bytes() for path in journal.parent.glob("operations.sqlite*")}
        assert engine.cycle()["state"] == "WAITING_NEXT_READY"
        assert {
            path: path.read_bytes() for path in journal.parent.glob("operations.sqlite*")
        } == before
        ready(p, p.case.version, fixtures.DAY - timedelta(days=1))
        assert engine.cycle()["state"] == "TARGET_FROZEN_AWAIT_OPEN"
        p.clock[0] = stamp(3, 2)
        assert engine.cycle()["state"] == "AWAIT_ACTUAL_EOD"
        p.clock[0] = fixtures.CLOCK
        assert engine.cycle()["state"] == "WAITING_EOD_INPUTS"
        sealed = eod(p, fixtures.DAY)
        assert sealed["profile_sha256"] == p.sha
        assert engine.cycle()["state"] == "OBSERVED"
        first = book.status()
        assert first["sessions"] == 1 and len(first["holdings"]) == 2
        assert book.book.holding_counts() == {symbol: 1 for symbol in first["holdings"]}
        report = json.loads(
            (engine.root / "observations" / str(fixtures.DAY) / "operator-report.json").read_bytes()
        )
        proof = report["inputs"]
        assert proof["raw_evidence"]["raw_replay_verified"] is True
        assert proof["raw_evidence"]["previous_session_volume_evidence"]["day"] == "2026-11-02"
        assert (
            len(proof["constraint_overlay"]["facts"])
            == len(proof["constraint_clocks"]["status_records"])
            == 5
        )
        assert len(proof["constraint_clocks"]["vendor_receipts"]) == 20
        original = inputs.observe_day
        monkeypatch.setattr(
            inputs, "observe_day", lambda *a, **k: pytest.fail("completed day replayed")
        )
        assert engine.cycle()["state"] == "WAITING_NEXT_READY"
        monkeypatch.setattr(inputs, "observe_day", original)
        root = daily_version(
            p.case.setup, fixtures.DAY, "v3-owner-second", unknown=mode == "strict-mark-only"
        )
        ready(p, root, fixtures.DAY)
        assert engine.cycle()["state"] == "TARGET_FROZEN_AWAIT_OPEN"
        tomorrow = fixtures.DAY + timedelta(days=1)
        p.clock[0] = stamp(4, 9, 30)
        current = fixtures.raw_batch(
            p.case.store, p.case.frozen["instruments"], tomorrow, p.case.calendar
        )
        monkeypatch.setattr(fixtures, "DAY", tomorrow)
        monkeypatch.setattr(fixtures, "CLOCK", p.clock[0])
        constraint_root = p.constraints.parent / "day-two"
        statuses = fixtures.vendor_inputs(
            constraint_root, p.case.frozen["instruments"], p.case.calendar, monkeypatch
        )
        moved = {}
        for code, (path, sha) in statuses.items():
            target = Path(p.value["status_base"]) / ("second-" + path.name)
            shutil.copyfile(path, target)
            moved[code] = target, sha
        eod(p, tomorrow, constraint_root, moved, current, p.case.current)
        assert engine.cycle()["state"] == "OBSERVED"
        second = book.status()
        assert second["sessions"] == 2
        assert book.book.holding_counts() == {symbol: 2 for symbol in second["holdings"]}
        second_report = json.loads(
            (engine.root / "observations" / str(tomorrow) / "operator-report.json").read_bytes()
        )
        observed = second_report["observation"]["observation"]
        if mode in {"strict-mark-only", "native-topk"}:
            assert second["holdings"] == first["holdings"] and second["cash"] == first["cash"]
            assert observed["orders"] == observed["fills"] == []
        if mode == "strict-mark-only":
            assert observed["status"] == "PAPER_MARK_ONLY"
        if mode == "native-topk":
            assert observed["topk_decision"]["signal_session"] == "2026-11-03"
        assert D(observed["net_asset_value"]) == D(second["cash"]) + 10 * sum(
            second["holdings"].values()
        )
    finally:
        engine.close("synthetic test complete")
    assert (engine.root / "owner-terminal.json").is_file()
    assert book.book.bundle.risk.state.value == "HALTED"
    with pytest.raises(ValueError, match="FRESH_RUN_REQUIRED"):
        fresh(p)


@pytest.mark.parametrize(
    "fault", ["status_scope", "raw", "previous_raw", "constraints", "future_status"]
)
def test_manual_sealer_rejects_unverified_inputs_without_any_account_action(profile, fault):
    p = profile
    p.clock[0] = fixtures.CLOCK
    if fault == "status_scope":
        p.statuses.pop(next(iter(p.statuses)))
    elif fault == "raw":
        p.case.current = "0" * 32
    elif fault == "previous_raw":
        p.case.previous = p.case.current
    elif fault == "constraints":
        path = p.constraints / "manifest.json"
        path.write_text("{}")
    else:
        code = next(iter(p.statuses))
        path, _ = p.statuses[code]
        value = json.loads(path.read_bytes())
        value["observed_at"] = stamp(4).isoformat()
        path.write_bytes(
            canonical(signed({k: v for k, v in value.items() if k != "evidence_sha256"}))
        )
        p.statuses[code] = path, file_hash(path)
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        eod(p, fixtures.DAY)
    assert not Path(p.value["run_root"]).exists()
    assert not (Path(p.value["selection_root"]) / "eod" / (str(fixtures.DAY) + ".json")).exists()


@pytest.mark.parametrize(
    "fault", ["ready_deadline", "eod_deadline", "changed_status", "missed_day"]
)
def test_owner_waits_without_claim_then_halts_on_deadline_or_changed_join_inputs(profile, fault):
    p = profile
    engine = fresh(p)
    book = engine.book
    assert book is not None
    try:
        if fault != "ready_deadline":
            ready(p, p.case.version, fixtures.DAY - timedelta(days=1))
            engine.cycle()
        if fault == "ready_deadline":
            p.clock[0] = stamp(3, 1, 15)
        elif fault == "eod_deadline":
            p.clock[0] = stamp(3, 11)
        elif fault == "missed_day":
            p.clock[0] = stamp(4, 9)
        else:
            p.clock[0] = fixtures.CLOCK
            eod(p, fixtures.DAY)
            path, _ = next(iter(p.statuses.values()))
            path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(ValueError):
            engine.cycle()
        assert engine.closed and book.book.bundle.risk.state.value == "HALTED"
        assert not book.book.bundle.journal.applied_trade_payloads()
    finally:
        engine.close("test exit")


def test_existing_run_refused_before_lease_or_book_and_scope_cannot_adopt_legacy(
    profile, monkeypatch
):
    p = profile
    root = Path(p.value["run_root"])
    root.mkdir()
    (root / "retain-me").write_text("original bytes")
    monkeypatch.setattr(
        owner.helpers, "_lease", lambda *_: pytest.fail("existing run acquired lease")
    )
    with pytest.raises(ValueError, match="FRESH_RUN_REQUIRED"):
        owner.run_owner(p.path, p.sha, stop=Event())
    assert (root / "retain-me").read_text() == "original bytes"


def test_missing_held_raw_price_halts_without_today_nav_or_any_substituted_mark(
    profile, monkeypatch
):
    p = profile
    engine = fresh(p)
    book = engine.book
    assert book is not None
    try:
        ready(p, p.case.version, fixtures.DAY - timedelta(days=1))
        engine.cycle()
        p.clock[0] = fixtures.CLOCK
        eod(p, fixtures.DAY)
        engine.cycle()
        holdings = dict(book.status()["holdings"])
        cash = book.status()["cash"]
        fills = book.book.bundle.journal.applied_trade_payloads()
        root = daily_version(p.case.setup, fixtures.DAY, "owner-missing-held-next")
        ready(p, root, fixtures.DAY)
        engine.cycle()
        tomorrow = fixtures.DAY + timedelta(days=1)
        p.clock[0] = stamp(4, 9, 30)
        codes = [code for code in p.case.frozen["instruments"] if code != next(iter(holdings))]
        partial = fixtures.raw_batch(p.case.store, codes, tomorrow, p.case.calendar)
        monkeypatch.setattr(fixtures, "DAY", tomorrow)
        monkeypatch.setattr(fixtures, "CLOCK", p.clock[0])
        constraint_root = p.constraints.parent / "missing-held-day"
        statuses = fixtures.vendor_inputs(
            constraint_root, p.case.frozen["instruments"], p.case.calendar, monkeypatch
        )
        moved = {}
        for code, (path, sha) in statuses.items():
            target = Path(p.value["status_base"]) / ("missing-held-" + path.name)
            shutil.copyfile(path, target)
            moved[code] = target, sha
        # Re-signed operator metadata cannot substitute for the actual readers:
        # an incomplete four-name raw batch must never create a held mark.
        value = {
            **AUTHORITY,
            "schema_version": owner.EOD_SCHEMA,
            "profile_sha256": p.sha,
            "candidate_id": p.value["candidate_id"],
            "candidate_sha256": p.value["candidate_sha256"],
            "instruments_sha256": p.value["instruments_sha256"],
            "session": str(tomorrow),
            "selected_at": p.clock[0].isoformat(),
            "batch_ids": [partial],
            "previous_batch_ids": [p.case.current],
            "constraint_root": str(constraint_root),
            "constraint_manifest_sha256": file_hash(constraint_root / "manifest.json"),
            "status_records": {
                code: {"path": str(path), "sha256": sha} for code, (path, sha) in moved.items()
            },
        }
        path = Path(p.value["selection_root"]) / "eod" / (str(tomorrow) + ".json")
        path.write_bytes(canonical(signed(value)))
        with pytest.raises((ValueError, KeyError)):
            engine.cycle()
        assert book.book.bundle.risk.state.value == "HALTED"
        assert book.book.bundle.journal.applied_trade_payloads() == fills
        assert str(book.book.bundle.ledger.account.cash) == cash
        assert {
            s: row.quantity
            for s, row in book.book.bundle.ledger.account.positions.items()
            if row.quantity
        } == holdings
        database = engine.root / "book" / "paper" / "forward.sqlite"
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
            assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
            assert (
                db.execute("SELECT 1 FROM sessions WHERE day=?", (str(tomorrow),)).fetchone()
                is None
            )
    finally:
        engine.close("missing held test done")


@pytest.mark.skipif(os.name != "posix", reason="actual Linux local flock required")
def test_actual_owner_lock_excludes_a_second_claim(profile):
    with (
        owner.helpers._lease(profile.value),
        pytest.raises(BlockingIOError),
        owner.helpers._lease(profile.value),
    ):
        pytest.fail("second owner acquired the same flock")


def test_stop_before_dispatch_creates_no_account(profile):
    stop = Event()
    stop.set()
    owner.run_owner(profile.path, profile.sha, stop=stop)
    assert not Path(profile.value["run_root"]).exists()


@pytest.mark.skipif(os.name != "posix", reason="actual Linux process signals/flock required")
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL] if os.name == "posix" else [0])
def test_real_process_exit_never_restarts_or_replays_an_existing_store(profile, sig):
    p = profile
    # Private synthetic clocks/reserve only; the CLI, Linux flock, signals,
    # process, Book lifecycle, two SQLite stores and terminal writer are real.
    program = """
import sys
from types import SimpleNamespace
from test_candidate_forward import VirtualForwardClock, stamp
from qtrade.research import data_versions, factor_evaluation, strategy_contract
from qtrade.research import observed_candidate
from scripts import observed_candidate_inputs, run_observed_candidate_owner
for module in (data_versions, factor_evaluation, strategy_contract):
    module.datetime = VirtualForwardClock
for module in (observed_candidate, observed_candidate_inputs, run_observed_candidate_owner):
    module._clock = lambda: stamp(2, 8, 30)
run_observed_candidate_owner.shutil.disk_usage = lambda _: SimpleNamespace(free=200*1024**3)
sys.argv = ['owner', '--profile', sys.argv[1], '--profile-sha256', sys.argv[2],
            '--initialize-new-store']
run_observed_candidate_owner.main()
"""
    root = Path(p.value["run_root"])
    repo = Path(owner.__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONHASHSEED": "0",
        "LIVE_TRADING_ENABLED": "false",
        "PYTHONPATH": os.pathsep.join(
            dict.fromkeys(
                [
                    *(str(q) for q in (repo / "src", repo, repo / "tests")),
                    *(
                        entry
                        for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                        if entry
                    ),
                ]
            )
        ),
    }
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", program, str(p.path), p.sha],
        cwd=repo,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 30
        while not (root / "reports" / "00000001-STARTED_FRESH.json").exists():
            if process.poll() is not None:
                out, err = process.communicate(timeout=3)
                pytest.fail(f"synthetic child startup failed: {out[-1000:]!r} {err[-1000:]!r}")
            if time.monotonic() >= deadline:
                pytest.fail("synthetic child startup timed out")
            time.sleep(0.05)
        process.send_signal(sig)
        process.communicate(timeout=10)
        if sig == signal.SIGTERM:
            assert process.returncode == 0
            assert json.loads((root / "owner-terminal.json").read_bytes())["state"] == "HALTED"
        else:
            assert process.returncode == -signal.SIGKILL
            assert not (root / "owner-terminal.json").exists()
        database = root / "book" / "paper" / "forward.sqlite"
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
            assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
        before = {q: q.read_bytes() for q in root.rglob("*") if q.is_file()}
        with pytest.raises(ValueError, match="FRESH_RUN_REQUIRED"):
            owner.run_owner(p.path, p.sha, stop=Event())
        assert {q: q.read_bytes() for q in root.rglob("*") if q.is_file()} == before
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
