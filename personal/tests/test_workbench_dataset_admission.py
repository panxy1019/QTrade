"""Immutable profile admission with real READY/archives and labelled native doubles.

Only synthetic historical job setup runs the in-process orchestration double.
The preparer itself never runs a job, takes a claim or writes the old queue/DB.
"""

# ruff: noqa: F811 -- imported pytest fixtures intentionally match injected names.
from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_signal_portfolio import portfolio_double
from test_step2_factor_contract_independent import contract as base_factor_data  # noqa: F401
from test_workbench_frozen_models import frozen_workbench  # noqa: F401
from test_workbench_jobs import SECRET, workbench_case  # noqa: F401

from qtrade.research import factor_strategy_backtest as native
from qtrade.research import research_experiment as experiment
from qtrade.research import workbench_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.strategy_contract import ready_dataset
from qtrade.research.workflow import canonical, digest
from qtrade.research.workflow_queue import seal, unseal
from scripts.prepare_research_workbench_dataset import prepare_profile


@pytest.fixture
def factor_data(base_factor_data):
    # Shrink and extend the synthetic provider before any archive/model is fitted.
    del base_factor_data.instruments[5:]
    day = datetime.fromisoformat(base_factor_data.days[-1]).date()
    while len(base_factor_data.days) < 60:
        day += timedelta(days=1)
        if day.weekday() < 5:
            base_factor_data.days.append(str(day))
    return base_factor_data


@pytest.fixture
def case(frozen_workbench, tmp_path):
    _, profile, body, original, _ = frozen_workbench
    profile = deepcopy(profile)
    profile["strategy_templates"] = [
        {
            "id": "original",
            "label": "Original synthetic settings",
            "reference_definition": profile["reference_definition"],
        }
    ]
    global_db = Path(profile["data_database"])
    snapshot = tmp_path / "historical-catalog.sqlite"
    with sqlite3.connect(global_db) as source, sqlite3.connect(snapshot) as target:
        source.backup(target)
    profile["data_database"] = str(snapshot)
    new_root, _ = original.setup.data.build(nonce="new-admitted-version")
    new = deepcopy(profile["datasets"][0])
    days = original.setup.data.days[-18:-2]
    new.update(
        id="new-five16",
        label="Synthetic newly admitted mature window",
        version_root=str(new_root),
        data_binding=ready_dataset(new_root, global_db),
        parent=None,
    )
    new["request"]["decisions"] = [
        {"session": day, "decision_at": day + "T08:00:00+00:00"} for day in days
    ]
    paths = {name: tmp_path / (name + ".json") for name in ("old-profile", "new-dataset")}
    paths["old-profile"].write_bytes(canonical(profile))
    paths["new-dataset"].write_bytes(canonical(new))
    service = jobs.Workbench(profile)
    body = deepcopy(body)
    body["catalog_sha256"] = service.catalog()["catalog_sha256"]
    body["spec"]["strategy_id"] = "original"
    # Historical setup is factor-only; the separately approved frozen model stays pinned.
    body["spec"].pop("frozen_model_id", None)
    body["spec"]["model_id"] = "factor-only"
    return service, profile, body, new, global_db, paths, tmp_path


def prepare(case, *, override=True, output="prepared"):
    _, profile, _, _, global_db, paths, tmp = case
    return prepare_profile(
        profile=paths["old-profile"],
        profile_sha256=file_hash(paths["old-profile"]),
        dataset=paths["new-dataset"],
        dataset_sha256=file_hash(paths["new-dataset"]),
        scope_source_data_id=profile["datasets"][0]["id"],
        output_root=tmp / output,
        secret=SECRET,
        data_database=global_db if override else None,
    )


def complete_synthetic_history(case, monkeypatch):
    service, _, body, _, _, _, _ = case
    service.submit(body, actor="synthetic historical fixture", secret=SECRET)
    monkeypatch.setattr(native, "execute_native", portfolio_double)

    def execute(command, **kwargs):
        def value(flag):
            return command[command.index(flag) + 1]

        experiment.run_research_experiment(
            version_root=Path(value("--version-root")),
            data_database=Path(value("--data-database")),
            factor_database=Path(value("--factor-database")),
            reference_definition=json.loads(Path(value("--reference-definition")).read_bytes()),
            selection=json.loads(Path(value("--selection")).read_bytes()),
            output_root=Path(value("--output-root")),
            source_revision=value("--source-revision"),
            maturity_at=datetime.fromisoformat(value("--maturity-at")),
            parent_root=Path(value("--parent-root")),
            parent_specification_sha256=value("--parent-specification-sha256"),
            command=command,
        )
        return {"returncode": 0, "error": None, "peak_rss_bytes": 1, "elapsed_seconds": 0.1}

    monkeypatch.setattr(jobs, "supervise", execute)
    result = jobs.worker_once(service, secret=SECRET)
    assert result["state"] == "COMPLETE", result


def test_explicit_catalog_override_preserves_every_old_field_job_result_and_terminal_skip(
    case, monkeypatch
):
    old, profile, body, appended, global_db, paths, tmp = case
    complete_synthetic_history(case, monkeypatch)
    before_job = old.job(body["job_id"], secret=SECRET)
    before_result = old.result(body["job_id"], secret=SECRET)
    before_files = {
        p: p.read_bytes()
        for root in (old.spool, old.output)
        for p in root.rglob("*")
        if p.is_file()
    }
    original_profile_bytes = paths["old-profile"].read_bytes()
    original_db_bytes = old.data_db.read_bytes()
    monkeypatch.setattr(jobs, "supervise", lambda *a, **k: pytest.fail("preparation ran a job"))
    receipt = prepare(case)
    new = jobs.load_profile(tmp / "prepared/operator-profile.json")
    assert new.profile["datasets"] == [*profile["datasets"], appended]
    assert new.profile["data_database"] == str(global_db)
    assert {k: v for k, v in new.profile.items() if k not in {"datasets", "data_database"}} == {
        k: v for k, v in profile.items() if k not in {"datasets", "data_database"}
    }
    assert new.profile["frozen_ridge_models"] == profile["frozen_ridge_models"]
    assert new.job(body["job_id"], secret=SECRET) == before_job
    assert new.result(body["job_id"], secret=SECRET) == before_result
    assert before_job["profile_sha256"] == old.profile_sha256 != new.profile_sha256
    assert receipt["data_database_override"]["changed"] is True
    assert not receipt["job_submitted"] and not receipt["worker_once_called"]
    assert receipt["window"]["last_label_session"] == appended["data_binding"]["actual_end"]
    assert (
        jobs.worker_once(new, secret=SECRET) is None
    )  # Original terminal bypasses profile mismatch.
    assert {p: p.read_bytes() for p in before_files} == before_files
    assert paths["old-profile"].read_bytes() == original_profile_bytes
    assert old.data_db.read_bytes() == original_db_bytes
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        prepare(case)
    spec = deepcopy(body["spec"])
    spec.update(
        data_id=appended["id"],
        model_id="factor-feature-ridge-alpha1",
        frozen_model_id="saved-ridge",
    )
    days = [row["session"] for row in appended["request"]["decisions"]]
    spec["segments"] = [
        {"name": name, "start": days[first], "end": days[last]}
        for name, first, last in (("train", 0, 7), ("valid", 8, 11), ("test", 12, 15))
    ]
    with pytest.raises(ValueError, match="FROZEN_MODEL_SELECTION_MISMATCH"):
        new.selection(spec)


def test_default_database_is_not_silently_replaced_and_old_ready_binding_drift_refuses(case):
    with pytest.raises(ValueError):
        prepare(case, override=False)
    _, _, _, _, global_db, _, tmp = case
    with sqlite3.connect(global_db) as db:
        db.execute("UPDATE data_versions SET admitted_at='2020-01-01T00:00:00+00:00'")
    with pytest.raises(ValueError):
        prepare(case)
    assert not (tmp / "prepared").exists()


@pytest.mark.parametrize("state", ["queued", "claimed", "lock"])
def test_nonterminal_queue_or_active_lock_refuses_without_new_profile(case, state):
    service, _, body, _, _, _, tmp = case
    service.submit(body, actor="synthetic pending fixture", secret=SECRET)
    root = service.spool / body["job_id"]
    if state == "claimed":
        request = unseal(jobs._read(root / "request.json"), SECRET)
        jobs._write(
            root / "claim.json",
            seal({"job_id": root.name, "request_sha256": digest(request)}, SECRET),
        )
    if state == "lock":
        jobs._write(service.spool / "worker-lock.json", {"synthetic": True})
    before = {p: p.read_bytes() for p in service.spool.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="QUEUE_"):
        prepare(case)
    assert not (tmp / "prepared").exists()
    assert {p: p.read_bytes() for p in before} == before


@pytest.mark.parametrize("fault", ["scope", "unmatured", "future_maturity", "budget", "binding"])
def test_new_window_uses_original_scope_mature_endpoint_and_full_existing_validators(case, fault):
    _, _, _, dataset, _, paths, tmp = case
    dataset = deepcopy(dataset)
    if fault == "scope":
        dataset["request"]["instruments"].pop()
        dataset["instruments_sha256"] = digest(dataset["request"]["instruments"])
    elif fault == "unmatured":
        day = dataset["data_binding"]["actual_end"]
        dataset["request"]["decisions"][-1] = {
            "session": day,
            "decision_at": day + "T08:00:00+00:00",
        }
    elif fault == "future_maturity":
        dataset["maturity_at"] = "2099-01-01T00:00:00+00:00"
    elif fault == "budget":
        profile = json.loads(paths["old-profile"].read_bytes())
        profile["budgets"]["evaluation"]["dependency_cells"] = 1
        paths["old-profile"].write_bytes(canonical(profile))
    else:
        dataset["data_binding"]["ready_event_id"] = "0" * 64
    paths["new-dataset"].write_bytes(canonical(dataset))
    with pytest.raises(ValueError):
        prepare(case)
    assert not (tmp / "prepared").exists()
