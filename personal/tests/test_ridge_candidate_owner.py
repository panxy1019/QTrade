"""Synthetic model/raw/vendor data through real Ridge, input readers and Book.

Native Topk and actual Linux signals/flock have explicit platform gates. Model
fit/historical portfolio and upstream HTTP are labelled fixture doubles; no
cluster, actual market observations or existing account is used.
"""

# ruff: noqa: F811 -- imported pytest fixtures intentionally match injected names.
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
import test_pilot_candidate_observe as raw_fixtures
from test_candidate_forward import daily_version, stamp
from test_ridge_candidate import (  # noqa: F401
    base_factor_data,
    factor_data,
    long_case,
    signal_case,
    strategy_data,
)
from test_ridge_candidate import case as ridge_case  # noqa: F401
from test_unified_store import store as storage_env  # noqa: F401

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import ridge_candidate as candidates
from qtrade.research import topk_forward
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical, digest
from scripts import ridge_candidate_inputs as inputs
from scripts import run_ridge_candidate_owner as owner
from scripts.unified_store import UnifiedBatchStore


@pytest.fixture
def profile(ridge_case, storage_env, monkeypatch):
    case, clock = ridge_case, ridge_case.clock
    clock[0] = stamp(2, 8, 30)
    for module in (owner, inputs):
        monkeypatch.setattr(module, "_clock", lambda: clock[0])
    monkeypatch.setattr(owner.shutil, "disk_usage", lambda _: SimpleNamespace(free=200 * 1024**3))
    roots = {
        name: case.tmp_path / name
        for name in ("ridge-lock", "ridge-selection", "ridge-status", "ridge-constraints")
    }
    for root in roots.values():
        root.mkdir()
    path = case.tmp_path / "ridge-candidate.json"
    path.write_bytes(canonical(case.frozen))
    calendar_path = case.tmp_path / "ridge-calendar.json"
    calendar_path.write_bytes(canonical(case.calendar.document))
    raw = UnifiedBatchStore(case.tmp_path / "ridge-raw")
    scope = case.frozen["model"]["instruments"]
    current = raw_fixtures.raw_batch(raw, scope, raw_fixtures.DAY, case.calendar)
    previous = raw_fixtures.raw_batch(
        raw, scope, raw_fixtures.DAY - timedelta(days=1), case.calendar
    )
    constraints = roots["ridge-constraints"] / "first"
    original = raw_fixtures.vendor_inputs(constraints, scope, case.calendar, monkeypatch)
    statuses = {}
    for code, (source, sha) in original.items():
        target = roots["ridge-status"] / source.name
        shutil.copyfile(source, target)
        statuses[code] = target, sha
    version = daily_version(case.setup, stamp(2).date(), "ridge-owner-first", unknown=True)
    value = {
        **AUTHORITY,
        "schema_version": owner.PROFILE_SCHEMA,
        "candidate_path": str(path),
        "candidate_file_sha256": file_hash(path),
        "candidate_id": case.frozen["candidate_id"],
        "candidate_sha256": case.frozen["evidence_sha256"],
        "instruments": scope,
        "instruments_sha256": digest(scope),
        "source_revision": "b" * 40,
        "implementation_sources": owner._sources(),
        "run_root": str(case.tmp_path / "ridge-owner"),
        "local_lock_root": str(roots["ridge-lock"]),
        "data_database": str(case.setup.data.database),
        "version_base": str(version.parent),
        "raw_store": str(raw.root),
        "calendar_path": str(calendar_path),
        "calendar_file_sha256": file_hash(calendar_path),
        "selection_root": str(roots["ridge-selection"]),
        "constraint_base": str(roots["ridge-constraints"]),
        "status_base": str(roots["ridge-status"]),
        "actor": "synthetic explicit Ridge owner",
        "expires_at": stamp(5).isoformat(),
        "poll_seconds": 1,
        "ready_deadline_minutes_before_open": 30,
        "eod_deadline_local": "19:00:00",
    }
    profile_path = case.tmp_path / "ridge-profile.json"
    profile_path.write_bytes(canonical(signed(value)))
    return SimpleNamespace(
        case=case,
        clock=clock,
        value=signed(value),
        path=profile_path,
        sha=file_hash(profile_path),
        constraints=constraints,
        statuses=statuses,
        current=current,
        previous=previous,
        version=version,
        raw=raw,
    )


def update(p, changes):
    p.value = signed({k: v for k, v in (p.value | changes).items() if k != "evidence_sha256"})
    p.path.write_bytes(canonical(p.value))
    p.sha = file_hash(p.path)


def choose_candidate(p, policy):
    frozen = candidates.candidate_from_archive(**(p.case.inputs | {"knowledge_policy": policy}))
    path = Path(p.value["candidate_path"])
    path.write_bytes(canonical(frozen))
    update(
        p,
        {
            "candidate_id": frozen["candidate_id"],
            "candidate_sha256": frozen["evidence_sha256"],
            "candidate_file_sha256": file_hash(path),
        },
    )


def fresh(p):
    return owner.RidgeOwner(owner.load_profile(p.path, p.sha), p.path, p.sha)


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


def eod_fields(p, *, current=None, previous=None, constraints=None, statuses=None):
    constraints = constraints or p.constraints
    return {
        "batch_ids": [current or p.current],
        "previous_batch_ids": [previous or p.previous],
        "constraint_root": str(constraints),
        "constraint_manifest_sha256": file_hash(constraints / "manifest.json"),
        "status_records": {
            code: {"path": str(path), "sha256": sha}
            for code, (path, sha) in (statuses or p.statuses).items()
        },
    }


def eod(p, day, **values):
    return owner.seal_selection(
        p.path, p.sha, kind="eod", session=day, fields=eod_fields(p, **values)
    )


@pytest.mark.parametrize(
    "mode", ["strict-no-signal", "native", "native-to-no-signal", "native-missing-held"]
)
def test_two_day_model_owner_real_inputs_original_exports_and_no_replay(profile, monkeypatch, mode):
    p = profile
    strict = mode in {"strict-no-signal", "native-to-no-signal"}
    if mode != "strict-no-signal":
        if not sys.platform.startswith("linux"):
            pytest.skip("actual audited Qlib Topk two-day execution requires Linux")
        pytest.importorskip("qlib")
        monkeypatch.setattr(candidates, "native_runtime", topk_forward.native_runtime)
    choose_candidate(p, candidates.daily.ROW_CLOCKS if strict else candidates.daily.READY_OBSERVED)
    if mode == "native-to-no-signal":
        p.version = daily_version(p.case.setup, stamp(2).date(), "known-first", unknown=False)
    engine = fresh(p)
    book = engine.book
    assert book is not None
    try:
        assert engine.cycle()["state"] == "WAITING_NEXT_READY"
        ready(p, p.version, stamp(2).date())
        with pytest.raises(ValueError, match="SELECTION_MUST_BE_NEW"):
            ready(p, p.version, stamp(2).date())
        assert engine.cycle()["state"] == "TARGET_FROZEN_AWAIT_OPEN"
        packet = book.load_target("2026-11-03")
        assert json.loads((engine.root / "targets/2026-11-03.json").read_bytes()) == packet
        assert engine.book is book
        p.clock[0] = raw_fixtures.CLOCK
        assert engine.cycle()["state"] == "WAITING_EOD_INPUTS"
        eod(p, raw_fixtures.DAY)
        assert engine.cycle()["state"] == "OBSERVED"
        first = book.status()
        report_root = engine.root / "observations" / str(raw_fixtures.DAY)
        report = json.loads((report_root / "operator-report.json").read_bytes())
        assert report["observation"] == json.loads(
            (report_root / "original-observation.json").read_bytes()
        )
        assert packet == json.loads((report_root / "original-target.json").read_bytes())
        proof = report["inputs"]
        assert proof["raw_evidence"]["raw_replay_verified"] is True
        assert proof["raw_evidence"]["previous_session_volume_evidence"]["day"] == "2026-11-02"
        assert len(proof["constraint_overlay"]["facts"]) == 5
        assert len(proof["constraint_clocks"]["vendor_receipts"]) == 20
        original = inputs.observe_day
        monkeypatch.setattr(
            inputs, "observe_day", lambda *a, **k: pytest.fail("completed observation replayed")
        )
        assert engine.cycle()["state"] == "WAITING_NEXT_READY"
        monkeypatch.setattr(inputs, "observe_day", original)
        root = daily_version(p.case.setup, raw_fixtures.DAY, "ridge-owner-second", unknown=strict)
        ready(p, root, raw_fixtures.DAY)
        assert engine.cycle()["state"] == "TARGET_FROZEN_AWAIT_OPEN"
        tomorrow = raw_fixtures.DAY + timedelta(days=1)
        p.clock[0] = stamp(4, 9, 30)
        scope = list(p.value["instruments"])
        if mode == "native-missing-held":
            assert first["holdings"]
            scope.remove(next(iter(first["holdings"])))
        current = raw_fixtures.raw_batch(p.raw, scope, tomorrow, p.case.calendar)
        monkeypatch.setattr(raw_fixtures, "DAY", tomorrow)
        monkeypatch.setattr(raw_fixtures, "CLOCK", p.clock[0])
        constraints = p.constraints.parent / "second"
        original_statuses = raw_fixtures.vendor_inputs(
            constraints, p.value["instruments"], p.case.calendar, monkeypatch
        )
        statuses = {}
        for code, (path, sha) in original_statuses.items():
            target = Path(p.value["status_base"]) / ("second-" + path.name)
            shutil.copyfile(path, target)
            statuses[code] = target, sha
        values = eod_fields(
            p, current=current, previous=p.current, constraints=constraints, statuses=statuses
        )
        if mode == "native-missing-held":
            fills = book.book.bundle.journal.applied_trade_payloads()
            with pytest.raises((ValueError, KeyError)):
                owner.seal_selection(p.path, p.sha, kind="eod", session=tomorrow, fields=values)
            # Even explicitly sealed metadata cannot bypass a missing raw held mark.
            selection = signed(
                {
                    **AUTHORITY,
                    "schema_version": owner.EOD_SCHEMA,
                    "profile_sha256": p.sha,
                    "candidate_id": p.value["candidate_id"],
                    "candidate_sha256": p.value["candidate_sha256"],
                    "instruments_sha256": p.value["instruments_sha256"],
                    "session": str(tomorrow),
                    "selected_at": p.clock[0].isoformat(),
                    **values,
                }
            )
            target = Path(p.value["selection_root"]) / "eod" / (str(tomorrow) + ".json")
            target.write_bytes(canonical(selection))
            with pytest.raises((ValueError, KeyError)):
                engine.cycle()
            assert engine.closed and book.book.bundle.risk.state.value == "HALTED"
            assert book.book.bundle.journal.applied_trade_payloads() == fills
            assert str(book.book.bundle.ledger.account.cash) == first["cash"]
            with sqlite3.connect(
                (engine.root / "book/paper/forward.sqlite").as_uri() + "?mode=ro", uri=True
            ) as db:
                assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
            return
        owner.seal_selection(p.path, p.sha, kind="eod", session=tomorrow, fields=values)
        assert engine.cycle()["state"] == "OBSERVED"
        second = book.status()
        assert engine.book is book and second["sessions"] == 2
        observed = json.loads(
            (
                engine.root / "observations" / str(tomorrow) / "original-observation.json"
            ).read_bytes()
        )["observation"]
        assert second["holdings"] == first["holdings"] and second["cash"] == first["cash"]
        assert observed["orders"] == observed["fills"] == []
        assert D(observed["net_asset_value"]) == D(second["cash"]) + 10 * sum(
            second["holdings"].values()
        )
        if strict:
            assert observed["status"] == "PAPER_MARK_ONLY"
        if mode != "strict-no-signal":
            assert first["holdings"]
            assert book.book.holding_counts() == {code: 2 for code in first["holdings"]}
            first_obs = report["observation"]["observation"]
            assert sum(D(row["fee"]) for row in first_obs["fills"]) > 0
    finally:
        engine.close("synthetic Ridge test complete")
    with pytest.raises(ValueError, match="FRESH_RUN_REQUIRED"):
        fresh(p)


@pytest.mark.parametrize("fault", ["scope", "candidate", "expired"])
def test_model_profile_refuses_wrong_scope_identity_or_expiry_without_account(profile, fault):
    p = profile
    if fault == "scope":
        scope = p.value["instruments"][:-1]
        update(p, {"instruments": scope, "instruments_sha256": digest(scope)})
    elif fault == "candidate":
        update(p, {"candidate_id": "0" * 64})
    else:
        p.clock[0] = stamp(6)
    with pytest.raises(ValueError):
        owner.load_profile(p.path, p.sha)
    assert not Path(p.value["run_root"]).exists()


@pytest.mark.parametrize("fault", ["preopen", "eod", "profile", "status"])
def test_owner_halts_on_actual_deadline_or_changed_pins(profile, fault):
    p = profile
    engine = fresh(p)
    book = engine.book
    assert book is not None
    try:
        if fault in {"eod", "status"}:
            ready(p, p.version, stamp(2).date())
            engine.cycle()
        if fault == "preopen":
            p.clock[0] = stamp(3, 1, 15)
        elif fault == "eod":
            p.clock[0] = stamp(3, 11)
        elif fault == "profile":
            p.path.write_bytes(p.path.read_bytes() + b" ")
        else:
            p.clock[0] = raw_fixtures.CLOCK
            eod(p, raw_fixtures.DAY)
            path, _ = next(iter(p.statuses.values()))
            path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(ValueError):
            engine.cycle()
        assert engine.closed and book.book.bundle.risk.state.value == "HALTED"
        assert not book.book.bundle.journal.applied_trade_payloads()
    finally:
        engine.close("test done")


def test_returned_original_observation_is_retained_when_completion_misses_deadline(
    profile, monkeypatch
):
    p = profile
    choose_candidate(p, candidates.daily.ROW_CLOCKS)
    engine = fresh(p)
    book = engine.book
    assert book is not None
    try:
        ready(p, p.version, stamp(2).date())
        engine.cycle()
        p.clock[0] = raw_fixtures.CLOCK
        eod(p, raw_fixtures.DAY)
        original = book.observe
        returned = []

        def crossing_deadline(market):
            result = original(market)  # Real mark-only accounting, then late completion.
            returned.append(result)
            p.clock[0] = stamp(3, 11)
            return result

        monkeypatch.setattr(book, "observe", crossing_deadline)
        with pytest.raises(ValueError, match="OBSERVATION_COMPLETION_DEADLINE"):
            engine.cycle()
        folder = engine.root / "observations" / str(raw_fixtures.DAY)
        assert json.loads((folder / "original-observation.json").read_bytes()) == returned[0]
        failure = json.loads((folder / "operator-report.json").read_bytes())
        assert failure["state"] == "BLOCKED_REQUIRES_HUMAN_RECONCILIATION"
        assert failure["accounting_observation_may_have_completed"] is True
        assert engine.closed and book.book.bundle.risk.state.value == "HALTED"
    finally:
        engine.close("test done")


def test_stopped_or_existing_run_dispatch_never_acquires_lease_or_starts_book(profile, monkeypatch):
    p = profile
    stop = Event()
    stop.set()
    owner.run_owner(p.path, p.sha, stop=stop)
    root = Path(p.value["run_root"])
    assert not root.exists()
    root.mkdir()
    (root / "retain").write_bytes(b"original")
    monkeypatch.setattr(
        owner.helpers, "_lease", lambda *_: pytest.fail("existing run acquired a lease")
    )
    with pytest.raises(ValueError, match="FRESH_RUN_REQUIRED"):
        owner.run_owner(p.path, p.sha, stop=Event())
    assert (root / "retain").read_bytes() == b"original"


@pytest.mark.skipif(os.name != "posix", reason="actual Linux local flock required")
def test_actual_ridge_profile_lock_excludes_second_owner(profile):
    with (
        owner.helpers._lease(profile.value),
        pytest.raises(BlockingIOError),
        owner.helpers._lease(profile.value),
    ):
        pytest.fail("second owner acquired flock")


@pytest.mark.skipif(os.name != "posix", reason="actual Linux process signals/flock required")
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL] if os.name == "posix" else [0])
def test_actual_process_signals_preserve_uncertainty_and_forbid_restart(profile, sig):
    p = profile
    program = """
import sys
from datetime import datetime
from types import SimpleNamespace
from test_candidate_forward import stamp
from qtrade.research import daily_ridge_signal, factor_model_forecast, data_versions
from qtrade.research import factor_evaluation, strategy_contract, ridge_candidate
from scripts import ridge_candidate_inputs, run_ridge_candidate_owner
class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        value = stamp(2, 8, 30)
        return value if tz is None else value.astimezone(tz)
for module in (daily_ridge_signal, factor_model_forecast, data_versions,
               factor_evaluation, strategy_contract):
    module.datetime = Clock
for module in (ridge_candidate, ridge_candidate_inputs, run_ridge_candidate_owner):
    module._clock = lambda: stamp(2, 8, 30)
ridge_candidate.native_runtime = lambda: {"test_double": "NOT_NATIVE_TOPK"}
run_ridge_candidate_owner.shutil.disk_usage = lambda _: SimpleNamespace(free=200*1024**3)
sys.argv = ['owner', '--profile', sys.argv[1], '--profile-sha256', sys.argv[2],
            '--initialize-new-store']
run_ridge_candidate_owner.main()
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
                    str(repo / "src"),
                    str(repo),
                    str(repo / "tests"),
                    *(v for v in os.environ.get("PYTHONPATH", "").split(os.pathsep) if v),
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
        while not (root / "reports/00000001-STARTED_FRESH.json").exists():
            if process.poll() is not None:
                out, err = process.communicate(timeout=3)
                pytest.fail(f"Ridge child startup failed: {out[-1000:]!r} {err[-1000:]!r}")
            if time.monotonic() >= deadline:
                pytest.fail("Ridge child startup timed out")
            time.sleep(0.05)
        process.send_signal(sig)
        process.communicate(timeout=10)
        if sig == signal.SIGTERM:
            assert process.returncode == 0
            assert json.loads((root / "owner-terminal.json").read_bytes())["state"] == "HALTED"
        else:
            assert process.returncode == -signal.SIGKILL
            assert not (root / "owner-terminal.json").exists()
        before = {q: q.read_bytes() for q in root.rglob("*") if q.is_file()}
        with pytest.raises(ValueError, match="FRESH_RUN_REQUIRED"):
            owner.run_owner(p.path, p.sha, stop=Event())
        assert {q: q.read_bytes() for q in root.rglob("*") if q.is_file()} == before
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
