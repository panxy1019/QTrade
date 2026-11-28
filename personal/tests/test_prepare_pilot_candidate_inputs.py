"""Select synthetic immutable inputs through real READY/raw/status/overlay readers.

No Book is opened by the preparation code. Historical calculation and upstream
bytes reuse the explicitly declared fixture doubles; durable capture/Parquet,
source replay, metadata admission and constraint validation remain real.
"""

# ruff: noqa: F811 -- shared pytest fixtures use injected parameter names.
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_candidate_forward import daily_version, reseal, stamp
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_pilot_candidate_observe import CLOCK, DAY, case  # noqa: F401
from test_pilot_candidate_owner import profile  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401
from test_unified_store import store as storage_env  # noqa: F401

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import candidate_forward as candidates
from qtrade.research import data_versions
from qtrade.research.data_versions import DataVersionCatalog, content_id, file_hash
from qtrade.research.pit_quality import status_quality
from qtrade.research.strategy_contract import _admission
from qtrade.research.workflow import digest
from scripts import prepare_pilot_candidate_inputs as preparation
from scripts.collect_recent_status import window_scope


def sealed_version(p, source, batch, *, nonce="first"):
    stage = p.case.tmp / ("selected-version-stage-" + uuid4().hex)
    shutil.copytree(source, stage)
    value = json.loads((stage / "version.json").read_bytes())
    manifest = p.case.store.load(batch)
    symbols = [code[2:] for code in p.case.frozen["instruments"]]
    request = signed(
        {
            **AUTHORITY,
            "day": value["actual_end"],
            "universe_version": "a" * 64,
            "batches": {symbol: batch for symbol in symbols},
            "batch_manifests": {batch: manifest["evidence_sha256"]},
            "excluded_current_inputs": {},
        }
    )
    (stage / "preparation-request.json").write_text(json.dumps(request))
    value["files"]["preparation-request.json"] = file_hash(stage / "preparation-request.json")
    value["bindings"].update(
        preparation_sha256=request["evidence_sha256"],
        observation_universe_version="a" * 64,
        fixture_nonce=nonce,
    )
    value["version_id"] = content_id(value["files"], value["bindings"])
    (stage / "version.json").write_text(json.dumps(reseal(value)))
    root = source.parent / value["version_id"]
    shutil.copytree(stage, root)
    # This setup alone writes an isolated synthetic catalog; the subject only
    # consumes read-only admissions from a separate selected snapshot below.
    DataVersionCatalog(p.case.setup.data.database, source.parents[1]).admit(
        root.name, now=stamp(int(value["actual_end"][-2:]), 8, 1)
    )
    return root


def insert_admission(database, admission):
    with sqlite3.connect(database) as c:
        c.executescript("""
            CREATE TABLE IF NOT EXISTS data_versions
              (version_id TEXT PRIMARY KEY, manifest_sha256 TEXT,
               actual_end TEXT, admitted_at TEXT);
            CREATE TABLE IF NOT EXISTS data_events
              (sequence INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE,
               version_id TEXT, kind TEXT, payload TEXT);
        """)
        v, e = admission["version"], admission["event"]
        c.execute(
            "INSERT INTO data_versions VALUES(?,?,?,?)",
            tuple(v[k] for k in ("version_id", "manifest_sha256", "actual_end", "admitted_at")),
        )
        c.execute(
            "INSERT INTO data_events(event_id,version_id,kind,payload) VALUES(?,?,?,?)",
            (e["event_id"], v["version_id"], "QLIB_DATA_READY", e["payload"]),
        )


@pytest.fixture
def prepared(profile, monkeypatch):
    p = profile
    p.clock[0] = CLOCK
    monkeypatch.setattr(preparation, "_clock", lambda: p.clock[0])
    previous = sealed_version(p, p.case.version, p.case.previous)
    current = daily_version(p.case.setup, DAY, "pilot-input-current")
    current = sealed_version(p, current, p.case.current)
    database = p.case.tmp / "read-only-selected-admissions.sqlite"
    for root in (current, previous):
        insert_admission(database, _admission(p.case.setup.data.database, root.name))
    value = {key: row for key, row in p.value.items() if key != "evidence_sha256"}
    value["data_database"] = str(database)
    p.value = signed(value)
    p.path.write_text(json.dumps(p.value))
    p.sha = file_hash(p.path)
    # The full synthetic 990-name source scope matches an existing watcher; the
    # selection requests only five status files without inventing a new window.
    dataset = signed({**AUTHORITY, "stocks": [{"symbol": str(600000 + i)} for i in range(990)]})
    dataset_path = p.case.tmp / "pinned-original-status-dataset.json"
    dataset_path.write_text(json.dumps(dataset))
    scope = window_scope(dataset, p.case.calendar, CLOCK)
    statuses = {}
    for code, (path, _) in p.statuses.items():
        record = json.loads(path.read_bytes())
        record.pop("evidence_sha256")
        row = record["rows"][0]
        record["rows"] = [{**row, "date": day} for day in scope["expected_days"]]
        record.update(
            window_sha256=digest(scope), source_revision="a" * 40, historical_pit_certified=False
        )
        record["request"].update(start_date=scope["start"], end_date=scope["end"], frequency="d")
        record["quality"] = status_quality(
            record, code[2:], CLOCK, start=scope["start"], end=scope["end"]
        )
        target = (
            Path(p.value["status_base"])
            / "windows"
            / digest(scope)
            / "status"
            / (code[2:] + ".json")
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(signed(record)))
        statuses[code] = target
    run = Path(p.value["run_root"])
    run.mkdir()
    (run / "existing-owner-marker").write_bytes(b"do not open or adopt this store")

    def forbidden(*args, **kwargs):
        pytest.fail("selection preparation must never construct a writer or Book")

    monkeypatch.setattr(candidates.CandidatePaper, "__init__", forbidden)
    monkeypatch.setattr(candidates.CandidatePaper, "create", forbidden)
    monkeypatch.setattr(DataVersionCatalog, "__init__", forbidden)
    monkeypatch.setattr(data_versions, "verify_version", forbidden)
    return SimpleNamespace(
        p=p,
        current=current,
        previous=previous,
        database=database,
        status_dataset=dataset_path,
        scope=scope,
        statuses=statuses,
    )


def eod_kwargs(f):
    return {
        "current_version_root": f.current,
        "previous_version_root": f.previous,
        "constraint_root": f.p.constraints,
        "constraint_manifest_sha256": file_hash(f.p.constraints / "manifest.json"),
        "status_dataset": f.status_dataset,
        "status_dataset_sha256": file_hash(f.status_dataset),
    }


def changed_preparation(f, source, change):
    stage = source.parent / ("selector-invalid-input-" + uuid4().hex)
    shutil.copytree(source, stage)
    version = json.loads((stage / "version.json").read_bytes())
    request = json.loads((stage / "preparation-request.json").read_bytes())
    request.pop("evidence_sha256")
    change(request)
    request = signed(request)
    (stage / "preparation-request.json").write_text(json.dumps(request))
    version["files"]["preparation-request.json"] = file_hash(stage / "preparation-request.json")
    version["bindings"].update(
        preparation_sha256=request["evidence_sha256"],
        observation_universe_version=request["universe_version"],
    )
    version["version_id"] = content_id(version["files"], version["bindings"])
    version = reseal(version)
    (stage / "version.json").write_text(json.dumps(version))
    target = source.parent / version["version_id"]
    stage.rename(target)
    admission = deepcopy(_admission(f.database, source.name))
    admission["version"].update(version_id=target.name, manifest_sha256=version["evidence_sha256"])
    event = json.loads(admission["event"]["payload"])
    event.pop("evidence_sha256")
    event.update(version_id=target.name, manifest_sha256=version["evidence_sha256"])
    event = signed(event)
    admission["event"].update(event_id=event["evidence_sha256"], payload=json.dumps(event))
    insert_admission(f.database, admission)
    return target


@pytest.mark.parametrize("explicit", [True, False], ids=["explicit-id", "unique-day"])
def test_seals_ready_and_actual_eod_with_real_replay_without_mutating_inputs(prepared, explicit):
    f, p = prepared, prepared.p
    protected = [
        p.path,
        Path(p.value["candidate_path"]),
        Path(p.value["calendar_path"]),
        f.database,
        f.status_dataset,
        *f.statuses.values(),
        *(
            root / name
            for root in (f.current, f.previous)
            for name in ("version.json", "preparation-request.json")
        ),
        Path(p.value["run_root"]) / "existing-owner-marker",
    ]
    before = {path: path.read_bytes() for path in protected}
    inputs = preparation.Inputs(p.path, p.sha)
    ready = inputs.ready(f.current.name if explicit else None)
    assert ready["state"] == "SEALED_SELECTION" and not ready["provider_files_verified"]
    ready_path = Path(ready["path"])
    ready_bytes = ready_path.read_bytes()
    with pytest.raises(ValueError, match="SELECTION_MUST_BE_NEW"):
        preparation.Inputs(p.path, p.sha).ready(f.current.name)
    assert ready_path.read_bytes() == ready_bytes
    result = preparation.Inputs(p.path, p.sha).eod(**eod_kwargs(f))
    value = json.loads(Path(result["path"]).read_bytes())
    assert value == signed({key: row for key, row in value.items() if key != "evidence_sha256"})
    assert value["batch_ids"] == [p.case.current] and value["previous_batch_ids"] == [
        p.case.previous
    ]
    assert set(value["status_records"]) == set(p.case.frozen["instruments"])
    for code, ref in value["status_records"].items():
        assert ref == {"path": str(f.statuses[code]), "sha256": file_hash(f.statuses[code])}
    assert {path: path.read_bytes() for path in protected} == before
    assert not (Path(p.value["run_root"]) / "book").exists()


def test_ambiguous_ready_requires_explicit_identity_without_latest(prepared):
    f = prepared
    # A second catalog candidate is enough for the automatic selector to stop;
    # it must not prefer a later timestamp or lexicographically larger ID.
    admission = deepcopy(_admission(f.database, f.current.name))
    admission["version"]["version_id"] = "f" * 64
    admission["event"]["event_id"] = "e" * 64
    insert_admission(f.database, admission)
    with pytest.raises(ValueError, match="UNIQUE_DAY_READY_REQUIRED_NO_LATEST"):
        preparation.Inputs(f.p.path, f.p.sha).ready()
    assert not (f.p.selection_root / "ready").exists()


def test_excluded_preparation_and_changed_previous_scope_never_seal(prepared):
    f = prepared
    first = f.p.value["instruments"][0][2:]
    excluded = changed_preparation(
        f, f.current, lambda request: request["excluded_current_inputs"].update({first: "blocked"})
    )
    kwargs = eod_kwargs(f)
    kwargs["current_version_root"] = excluded
    with pytest.raises(ValueError, match="FULL_PILOT_PREPARATION_REQUIRED"):
        preparation.Inputs(f.p.path, f.p.sha).eod(**kwargs)
    previous = changed_preparation(
        f, f.previous, lambda request: request.update(universe_version="b" * 64)
    )
    kwargs = eod_kwargs(f)
    kwargs["previous_version_root"] = previous
    with pytest.raises(ValueError, match="MATCHING_PREVIOUS_UNIVERSE_REQUIRED"):
        preparation.Inputs(f.p.path, f.p.sha).eod(**kwargs)
    assert not (f.p.selection_root / "eod").exists()


def test_invalid_owner_deadlines_never_create_selection(prepared):
    f = prepared
    for field, value, code in (
        ("ready_deadline_minutes_before_open", -1, "READY_DEADLINE_BOUND"),
        ("eod_deadline_local", "23:59:00", "SAME_DAY_EOD_DEADLINE_REQUIRED"),
        ("eod_deadline_local", "19:00:00+08:00", "SAME_DAY_EOD_DEADLINE_REQUIRED"),
    ):
        profile = {key: row for key, row in f.p.value.items() if key != "evidence_sha256"}
        profile[field] = value
        f.p.path.write_text(json.dumps(signed(profile)))
        with pytest.raises(ValueError, match=code):
            preparation.Inputs(f.p.path, file_hash(f.p.path))
    assert not (f.p.selection_root / "ready").exists()
    assert not (f.p.selection_root / "eod").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "missing_status",
        "unknown_flag",
        "wrong_manifest_sha",
        "wrong_version_day",
        "before_eod",
        "profile_sha",
    ],
)
def test_missing_conflicting_or_non_actual_inputs_never_seal_eod(prepared, fault):
    f = prepared
    kwargs = eod_kwargs(f)
    if fault == "missing_status":
        next(iter(f.statuses.values())).unlink()
    elif fault == "unknown_flag":
        path = next(iter(f.statuses.values()))
        value = json.loads(path.read_bytes())
        value.pop("evidence_sha256")
        value["rows"][-1]["isST"] = ""
        value["quality"] = status_quality(
            value, value["symbol"], CLOCK, start=f.scope["start"], end=f.scope["end"]
        )
        path.write_text(json.dumps(signed(value)))
    elif fault == "wrong_manifest_sha":
        kwargs["constraint_manifest_sha256"] = "0" * 64
    elif fault == "wrong_version_day":
        kwargs["current_version_root"] = f.previous
    elif fault == "before_eod":
        f.p.clock[0] = stamp(
            3, 7
        )  # Actual synthetic 15:00 Shanghai, before the 16:30 daily cutoff.
    with pytest.raises((ValueError, FileNotFoundError)):
        preparation.Inputs(f.p.path, "0" * 64 if fault == "profile_sha" else f.p.sha).eod(**kwargs)
    assert not (f.p.selection_root / "eod").exists()


def test_cli_reports_blocked_and_exposes_no_clock_override(prepared, monkeypatch, capsys):
    f = prepared
    argv = ["prepare", "--profile", str(f.p.path), "--profile-sha256", "0" * 64, "ready"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as result:
        preparation.main()
    assert result.value.code == 1
    assert json.loads(capsys.readouterr().out)["state"] == "BLOCKED"
    monkeypatch.setattr(sys, "argv", argv + ["--now", CLOCK.isoformat()])
    with pytest.raises(SystemExit) as result:
        preparation.main()
    assert result.value.code == 2
    assert not (f.p.selection_root / "ready").exists()
