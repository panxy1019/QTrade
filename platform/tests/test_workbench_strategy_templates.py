"""Approved settings selection over existing workbench authentication and execution.

Fixtures freeze synthetic references; the pipeline test uses the existing explicit
native accounting double. It is not an actual market run or native acceptance.
"""

# ruff: noqa: F811 -- shared pytest fixtures are injected parameters.
from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pytest
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_research_workbench_api import login, workbench_client  # noqa: F401
from test_signal_portfolio import portfolio_double
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401
from test_workbench_jobs import SECRET, workbench_case  # noqa: F401

from qtrade.monitoring.data_freshness import signed
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import research_experiment as experiment
from qtrade.research import workbench_jobs as jobs
from qtrade.research.experiment_comparison import verify_comparison_archive
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal, unseal


@pytest.fixture
def strategy_workbench(workbench_case):
    _, profile, body, case = workbench_case
    profile = deepcopy(profile)
    changed = deepcopy(case.reference["spec"])
    changed["portfolio"].update(topk=2, n_drop=1, risk_degree="0.95")
    alternative = case.setup.freeze(changed, evidence=case.report)
    profile["strategy_templates"] = [
        {"id": "original", "label": "Synthetic original settings",
         "reference_definition": profile["reference_definition"]},
        {"id": "small", "label": "Synthetic Topk2 settings - no forward authority",
         "reference_definition": alternative},
    ]
    service = jobs.Workbench(profile)
    body = {**body, "catalog_sha256": service.catalog()["catalog_sha256"],
            "spec": {**body["spec"], "factor_ids": body["spec"]["factor_ids"][:1]}}
    return service, profile, body, alternative


def test_old_profiles_and_five_field_specs_keep_original_public_and_signed_shapes(workbench_case):
    service, _, body, _ = workbench_case
    catalog = service.catalog()
    assert "strategy_templates" not in catalog and "default_strategy_id" not in catalog
    job = service.submit(body, actor="operator", secret=SECRET)
    request = unseal(jobs._read(service.spool / body["job_id"] / "request.json"), SECRET)
    assert job["spec"] == request["spec"] == body["spec"]
    assert "strategy_template" not in job and "strategy_template" not in request
    with pytest.raises(ValueError, match="STRATEGY_TEMPLATES_NOT_CONFIGURED"):
        service.selection({**body["spec"], "strategy_id": "original"})


def test_legacy_profile_selection_keeps_topk_above_approved_universe(workbench_case):
    _, profile, body, _ = workbench_case
    profile = deepcopy(profile)
    dataset = profile["datasets"][0]
    instruments = dataset["request"]["instruments"][:1]
    dataset["request"]["instruments"] = instruments
    dataset["instruments_sha256"] = digest(instruments)
    service = jobs.Workbench(profile)
    assert service.reference["portfolio"]["topk"] > len(instruments)
    selected, approved = service.selection(body["spec"])
    assert selected["request"]["instruments"] == approved["request"]["instruments"] == instruments
    assert "strategy_id" not in body["spec"] and not service.strategy_templates


def test_catalog_discloses_settings_and_default_without_private_reference_contents(
    strategy_workbench
):
    service, profile, body, alternative = strategy_workbench
    catalog = service.catalog()
    assert catalog["default_strategy_id"] == "original"
    assert catalog["execution_profile"]["evidence_sha256"] == service.reference["evidence_sha256"]
    assert len(catalog["strategy_templates"]) == 2
    selected = catalog["strategy_templates"][1]
    assert selected == jobs._public_template(profile["strategy_templates"][1])
    assert selected["portfolio"]["topk"] == 2
    assert selected["portfolio"]["risk_degree"] == "0.95"
    assert selected["execution"] == alternative["execution"]
    assert set(selected) == {"id", "label", "strategy_id", "strategy_version",
                             "evidence_sha256", "portfolio", "execution"}
    assert "reference_definition" not in json.dumps(catalog)
    assert str(service.spool) not in json.dumps(catalog)
    original, _ = service.selection(body["spec"])
    changed, _ = service.selection({**body["spec"], "strategy_id": "small"})
    assert changed == original  # The existing orchestration interface stays exact.
    assert "strategy_id" not in body["spec"]


def test_operator_template_bounds_defaults_and_full_reference_validation_fail_closed(
    strategy_workbench
):
    _, profile, _, _ = strategy_workbench
    invalid = [[], None, profile["strategy_templates"] * 5,
               [profile["strategy_templates"][0]] * 2,
               [profile["strategy_templates"][1]],
               [profile["strategy_templates"][0],
                {**profile["strategy_templates"][0], "id": "duplicate-default"}],
               [*profile["strategy_templates"],
                {**profile["strategy_templates"][1], "id": "duplicate-alternative"}]]
    for templates in invalid:
        with pytest.raises(ValueError):
            jobs.Workbench({**profile, "strategy_templates": templates})
    malformed = deepcopy(profile)
    malformed["strategy_templates"][1]["reference_definition"]["portfolio"]["risk_degree"] = "0.4"
    with pytest.raises(ValueError, match="FACTOR_STRATEGY_DEFINITION_CHANGED"):
        jobs.Workbench(malformed)
    malformed = deepcopy(profile)
    malformed["strategy_templates"][1]["command"] = "UNAPPROVED_COMMAND"
    with pytest.raises(ValueError, match="STRATEGY_TEMPLATE_FIELDS"):
        jobs.Workbench(malformed)


def test_browser_cannot_supply_unapproved_id_costs_or_full_reference(strategy_workbench):
    service, _, body, alternative = strategy_workbench
    for fields in ({"strategy_id": "unknown"}, {"strategy_id": None}, {"strategy_id": True},
                   {"strategy_id": "../../private"}, {"strategy_id": alternative["strategy_id"]},
                   {"strategy_id": "small", "reference_definition": alternative},
                   {"strategy_id": "small", "buy_cost_bps": "0"},
                   {"strategy_id": "small", "portfolio": {"topk": 100}}):
        with pytest.raises(ValueError):
            service.submit({**body, "spec": {**body["spec"], **fields}},
                           actor="operator", secret=SECRET)
    assert not service.spool.exists()
    # No template truncates or expands an operator-approved dataset implicitly.
    service.datasets[body["spec"]["data_id"]]["request"]["instruments"] = ["SH600000"]
    with pytest.raises(ValueError, match="TOPK_EXCEEDS_APPROVED_UNIVERSE"):
        service.selection({**body["spec"], "strategy_id": "small"})


def test_signed_selection_freezes_full_reference_and_job_public_snapshot(strategy_workbench):
    service, profile, body, alternative = strategy_workbench
    default = service.submit(body, actor="operator", secret=SECRET)
    original = unseal(jobs._read(service.spool / body["job_id"] / "request.json"), SECRET)
    assert original["strategy_template"] == profile["strategy_templates"][0]
    assert "strategy_id" not in default["spec"]
    chosen = {**body, "job_id": "b" * 32, "spec": {**body["spec"], "strategy_id": "small"}}
    job = service.submit(chosen, actor="operator", secret=SECRET)
    request_path = service.spool / chosen["job_id"] / "request.json"
    frozen = request_path.read_bytes()
    request = unseal(json.loads(frozen), SECRET)
    assert request["strategy_template"]["reference_definition"] == alternative
    assert job["strategy_template"] == jobs._public_template(profile["strategy_templates"][1])
    assert "reference_definition" not in json.dumps(job)
    assert service.submit(chosen, actor="operator", secret=SECRET) == job
    assert request_path.read_bytes() == frozen
    with pytest.raises(ValueError, match="IDEMPOTENCY_CONFLICT"):
        service.submit({**chosen, "spec": {**chosen["spec"], "strategy_id": "original"}},
                       actor="operator", secret=SECRET)


def test_authenticated_nondefault_template_uses_existing_endpoint(
    strategy_workbench, workbench_client
):
    service, profile, body, _ = strategy_workbench
    client, _, _, _, profile_path = workbench_client
    profile_path.write_text(json.dumps(profile))
    login(workbench_client)
    chosen = {**body, "spec": {**body["spec"], "strategy_id": "small"}}
    response = client.post("/research/workbench/jobs", json=chosen)
    assert response.status_code == 202, response.text
    assert response.json() == signed(service.job(body["job_id"], secret=SECRET))
    assert response.json()["strategy_template"]["id"] == "small"
    forged = {**body, "job_id": "c" * 32,
              "spec": {**body["spec"], "strategy_id": "small", "min_cost": "0"}}
    assert client.post("/research/workbench/jobs", json=forged).status_code == 422
    assert not (service.spool / forged["job_id"]).exists()


def test_worker_rechecks_complete_template_before_creating_any_execution_input(
    strategy_workbench, monkeypatch
):
    service, profile, body, _ = strategy_workbench
    body = {**body, "spec": {**body["spec"], "strategy_id": "small"}}
    service.submit(body, actor="operator", secret=SECRET)
    path = service.spool / body["job_id"] / "request.json"
    request = unseal(jobs._read(path), SECRET)
    # Re-sealing is deliberate white-box tampering; browser clients never hold SECRET.
    request["strategy_template"] = profile["strategy_templates"][0]
    path.write_bytes(jobs.canonical(seal(request, SECRET)))
    monkeypatch.setattr(jobs, "supervise",
                        lambda *a, **k: pytest.fail("tampered template executed"))
    failed = jobs.worker_once(service, secret=SECRET)
    assert failed["state"] == "FAILED"
    assert failed["status"]["error_code"] == "WORKBENCH_STRATEGY_TEMPLATE_CHANGED"
    assert not (path.parent / "reference-definition.json").exists()
    assert jobs.worker_once(service, secret=SECRET) is None


def test_worker_rejects_summary_with_other_reference_even_after_successful_child(
    strategy_workbench, monkeypatch
):
    service, _, body, _ = strategy_workbench
    body = {**body, "spec": {**body["spec"], "strategy_id": "small"}}
    service.submit(body, actor="operator", secret=SECRET)

    def wrong_reference(command, **kwargs):
        output = kwargs["output"]
        output.mkdir()
        selection = jobs._read(service.spool / body["job_id"] / "selection.json")
        jobs._write(output / "orchestration-summary.json", {
            "outcome": "COMPLETE", "selection": selection,
            "source_revision": service.profile["source_revision"],
            "reference_settings_sha256": service.reference["evidence_sha256"]})
        return {"returncode": 0, "error": None}

    monkeypatch.setattr(jobs, "supervise", wrong_reference)
    failed = jobs.worker_once(service, secret=SECRET)
    assert failed["state"] == "FAILED"
    assert failed["status"]["error_code"] == "WORKBENCH_RESEARCH_SUMMARY_MISMATCH"
    with pytest.raises(ValueError, match="RESULT_NOT_COMPLETE"):
        service.result(body["job_id"], secret=SECRET)


def test_nondefault_template_flows_through_existing_pipeline_and_result_snapshot(
    strategy_workbench, monkeypatch, tmp_path
):
    service, profile, body, alternative = strategy_workbench
    body = {**body, "spec": {**body["spec"], "strategy_id": "small"}}
    service.submit(body, actor="operator", secret=SECRET)
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    calls = []

    def execute(command, **kwargs):
        calls.append(command)

        def value(flag):
            return command[command.index(flag) + 1]

        frozen = json.loads(Path(value("--reference-definition")).read_bytes())
        assert frozen == alternative
        experiment.run_research_experiment(
            version_root=Path(value("--version-root")),
            data_database=Path(value("--data-database")),
            factor_database=Path(value("--factor-database")), reference_definition=frozen,
            selection=json.loads(Path(value("--selection")).read_bytes()),
            output_root=Path(value("--output-root")), source_revision=value("--source-revision"),
            maturity_at=datetime.fromisoformat(value("--maturity-at")),
            parent_root=Path(value("--parent-root")),
            parent_specification_sha256=value("--parent-specification-sha256"), command=command)
        return {"returncode": 0, "error": None, "peak_rss_bytes": 1, "elapsed_seconds": 0.1}

    monkeypatch.setattr(jobs, "supervise", execute)
    completed = jobs.worker_once(service, secret=SECRET)
    assert completed["state"] == "COMPLETE", completed["status"]
    output = service.output / body["job_id"]
    assert jobs._read(output / "reference-definition.json") == alternative
    summary = jobs._read(output / "orchestration-summary.json")
    assert summary["reference_settings_sha256"] == alternative["evidence_sha256"]
    comparison = verify_comparison_archive(output / "comparison")
    assert comparison["rows"][0]["net_contract"]["portfolio"]["topk"] == 2
    assert comparison["rows"][0]["net_contract"]["portfolio"]["risk_degree"] == "0.95"
    result = service.result(body["job_id"], secret=SECRET)
    assert result["strategy_template"] == jobs._public_template(profile["strategy_templates"][1])
    assert result["spec"]["strategy_id"] == "small"
    assert result["paper_admission"] is result["model_activation"] is False
    assert str(service.output) not in json.dumps(result)
    assert jobs.worker_once(service, secret=SECRET) is None and len(calls) == 1
    fixture = tmp_path / "strategy-workbench-ui-boundary-fixture.json"
    fixture.write_text(json.dumps({"fixture_evidence": "SYNTHETIC_NATIVE_ACCOUNTING_DOUBLE",
                                  "catalog": signed(service.catalog()), "body": body,
                                  "job": signed(completed), "result": signed(result)}))
    print("STRATEGY_WORKBENCH_BOUNDARY_FIXTURE=" + str(fixture))
