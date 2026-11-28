"""Frozen-model selection with real archives and labelled native doubles."""
# ruff: noqa: F811 -- imported fixtures match pytest injected parameters.
from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pytest
from test_factor_feature_model import PrepareProtocolDouble
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_research_experiment import selection
from test_signal_portfolio import portfolio_double
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401
from test_workbench_jobs import SECRET, workbench_case  # noqa: F401

from qtrade.monitoring.data_freshness import signed
from qtrade.research import factor_feature_model as model
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import research_experiment as experiment
from qtrade.research import workbench_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.workflow_queue import unseal


@pytest.fixture
def frozen_workbench(workbench_case, tmp_path, monkeypatch):
    _, profile, body, case = workbench_case
    profile = deepcopy(profile)
    chosen = selection(case, ridge=True)
    chosen["request"]["ordered_factor_refs"] = chosen["request"]["ordered_factor_refs"][:2]
    root = tmp_path / "original-frozen-ridge"
    monkeypatch.setattr(model, "_native_model", lambda: (
        PrepareProtocolDouble(), {"test_double": "NOT_NATIVE_QLIB_EVIDENCE"}))
    manifest = model.fit_factor_model(parent_root=case.archive,
        parent_specification_sha256=case.manifest["specification_sha256"],
        version_root=case.root, data_database=case.setup.data.database,
        registry=FactorRegistry(case.setup.data.registry.database, read_only=True),
        ordered_factor_refs=chosen["request"]["ordered_factor_refs"], segments=chosen["segments"],
        budgets=chosen["budgets"]["model"], output_root=root, source_revision="f" * 40)
    profile["frozen_ridge_models"] = [{"id": "saved-ridge", "label": "Synthetic frozen Ridge",
        "data_id": body["spec"]["data_id"], "root": str(root.resolve()),
        "specification_sha256": manifest["specification_sha256"],
        "manifest_sha256": file_hash(root / "manifest.json")}]
    service = jobs.Workbench(profile)
    body = {**body, "catalog_sha256": service.catalog()["catalog_sha256"],
        "spec": {**body["spec"], "model_id": "factor-feature-ridge-alpha1",
                 "frozen_model_id": "saved-ridge"}}
    return service, profile, body, case, root


def test_frozen_model_catalog_and_request_expose_identity_without_private_path(frozen_workbench):
    service, profile, body, _, root = frozen_workbench
    catalog = service.catalog()
    saved = catalog["frozen_ridge_models"][0]
    assert str(root) not in json.dumps(catalog)
    assert saved["id"] == "saved-ridge" and saved["model_id"].startswith("factor-model-")
    assert saved["manifest_sha256"] == profile["frozen_ridge_models"][0]["manifest_sha256"]
    job = service.submit(body, actor="operator", secret=SECRET)
    request = unseal(jobs._read(service.spool / body["job_id"] / "request.json"), SECRET)
    assert job["model_artifact"] == request["model_artifact"]["public"] == saved
    assert request["model_artifact"]["private"] == profile["frozen_ridge_models"][0]
    assert service.submit(body, actor="operator", secret=SECRET) == job
    with pytest.raises(ValueError, match="IDEMPOTENCY_CONFLICT"):
        service.submit({**body, "spec": {key: value for key, value in body["spec"].items()
                                         if key != "frozen_model_id"}},
                       actor="operator", secret=SECRET)


@pytest.mark.parametrize("change", [{"frozen_model_id": "unknown"}, {"model_id": "factor-only"},
    {"factor_ids": []}, {"factor_ids": ["0" * 64]}, {"data_id": "unknown"}])
def test_unapproved_or_incompatible_saved_model_choice_rejected(frozen_workbench, change):
    service, _, body, _, _ = frozen_workbench
    with pytest.raises(ValueError):
        service.selection({**body["spec"], **change})


def test_saved_model_cannot_change_split_or_factor_order(frozen_workbench):
    service, _, body, _, _ = frozen_workbench
    with pytest.raises(ValueError, match="FROZEN_MODEL_SELECTION_MISMATCH"):
        service.selection({**body["spec"], "factor_ids": body["spec"]["factor_ids"][::-1]})
    changed = deepcopy(body["spec"])
    changed["segments"][0]["end"] = changed["segments"][0]["start"]
    changed["segments"][1]["start"] = body["spec"]["segments"][0]["end"]
    with pytest.raises(ValueError, match="FROZEN_MODEL_SELECTION_MISMATCH"):
        service.selection(changed)


def test_mutated_frozen_manifest_refuses_profile(frozen_workbench):
    _, profile, _, _, root = frozen_workbench
    path = root / "manifest.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="PINNED_ARTIFACT_BYTES_CHANGED"):
        jobs.Workbench(profile)


def test_cli_level_frozen_scope_mismatch_cannot_fall_back_to_training(
    frozen_workbench, tmp_path, monkeypatch,
):
    service, _, body, _, root = frozen_workbench
    selected, row = service.selection(body["spec"])
    selected["request"]["ordered_factor_refs"].reverse()
    item = service.frozen_models["saved-ridge"]["private"]
    monkeypatch.setattr(model, "fit_factor_model", lambda **kwargs: pytest.fail("no fallback fit"))
    output = tmp_path / "invalid-frozen-selection"
    with pytest.raises(ValueError, match="FROZEN_MODEL_SCOPE_MISMATCH"):
        experiment.run_research_experiment(version_root=Path(row["version_root"]),
            data_database=service.data_db, factor_database=service.factor_db,
            reference_definition=service.reference, selection=selected, output_root=output,
            source_revision="d" * 40, parent_root=Path(row["parent"]["root"]),
            parent_specification_sha256=row["parent"]["specification_sha256"],
            frozen_model_root=root, frozen_model_specification_sha256=item["specification_sha256"],
            frozen_model_manifest_sha256=item["manifest_sha256"])
    assert not output.exists()


def test_frozen_ridge_real_orchestration_never_fits_and_keeps_original_model(
    frozen_workbench, monkeypatch,
):
    service, _, body, _, root = frozen_workbench
    before = {p.name: file_hash(p) for p in root.iterdir()}
    monkeypatch.setattr(model, "fit_factor_model", lambda **kwargs: pytest.fail("must reuse model"))
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    service.submit(body, actor="operator", secret=SECRET)
    commands = []

    def execute(command, **kwargs):
        commands.append(command)

        def value(flag):
            return command[command.index(flag) + 1]

        experiment.run_research_experiment(version_root=Path(value("--version-root")),
            data_database=Path(value("--data-database")),
            factor_database=Path(value("--factor-database")),
            reference_definition=json.loads(Path(value("--reference-definition")).read_bytes()),
            selection=json.loads(Path(value("--selection")).read_bytes()),
            output_root=Path(value("--output-root")), source_revision=value("--source-revision"),
            maturity_at=datetime.fromisoformat(value("--maturity-at")),
            parent_root=Path(value("--parent-root")),
            parent_specification_sha256=value("--parent-specification-sha256"), command=command,
            frozen_model_root=Path(value("--frozen-model-root")),
            frozen_model_specification_sha256=value("--frozen-model-specification-sha256"),
            frozen_model_manifest_sha256=value("--frozen-model-manifest-sha256"))
        return {"returncode": 0, "error": None, "peak_rss_bytes": 1, "elapsed_seconds": 0.1}

    monkeypatch.setattr(jobs, "supervise", execute)
    completed = jobs.worker_once(service, secret=SECRET)
    assert completed["state"] == "COMPLETE", completed["status"]
    result = service.result(body["job_id"], secret=SECRET)
    assert len(result["comparison"]["rows"]) == 3
    summary_path = service.output / body["job_id"] / "orchestration-summary.json"
    summary = json.loads(summary_path.read_bytes())
    assert summary["stages"][1]["outcome"] == "REUSED"
    assert summary["stages"][1]["root"] == str(root.resolve())
    assert not (service.output / body["job_id"] / "model").exists()
    assert before == {p.name: file_hash(p) for p in root.iterdir()}
    assert jobs.worker_once(service, secret=SECRET) is None and len(commands) == 1
    fixture = service.spool.parent / "frozen-model-ui-fixture.json"
    fixture.write_text(json.dumps({"scope": "SYNTHETIC_NATIVE_ACCOUNTING_DOUBLE",
        "catalog": signed(service.catalog()), "body": body,
        "job": signed(completed), "result": signed(result)}))
    print("FROZEN_MODEL_UI_FIXTURE=" + str(fixture))
