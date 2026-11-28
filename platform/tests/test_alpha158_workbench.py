"""Explicit Alpha158 workbench approval and genuine native worker integration.

Projection fixtures and dispatch failures are boundary tests, never native
execution evidence. The Linux native test uses the actual supervised child.
"""

# ruff: noqa: F811 -- shared pytest fixture names are injected parameters.
from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from datetime import UTC, datetime

import pytest
from test_factor_long_backtest import budgets, long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_qlib_feature_model import budgets as model_budgets
from test_qlib_feature_model import segments
from test_research_workbench_api import login, workbench_client  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401
from test_workbench_jobs import SECRET, workbench_case  # noqa: F401

from qtrade.api import research_workbench as api
from qtrade.monitoring.data_freshness import signed
from qtrade.research import factor_long_evaluation as evaluation
from qtrade.research import qlib_feature_model as model
from qtrade.research import research_experiment as experiment
from qtrade.research import workbench_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal


@pytest.fixture
def alpha_workbench(workbench_case):
    _, profile, body, case = workbench_case
    profile = deepcopy(profile)
    approved = deepcopy(profile["datasets"][0])
    approved.update(id="alpha-small-ready", label="Synthetic approved Alpha158 small panel")
    days = case.setup.data.days[20:28]
    approved["request"]["decisions"] = [
        {"session": day, "decision_at": day + "T07:05:00+00:00"} for day in days]
    profile["datasets"].append(approved)
    profile["alpha158"] = {"dataset_ids": [approved["id"]],
                           "budgets": {"model": model_budgets(), "portfolio": budgets()}}
    service = jobs.Workbench(profile)
    body = {**body, "catalog_sha256": service.catalog()["catalog_sha256"],
            "spec": {"data_id": approved["id"], "factor_ids": [],
                     "model_id": jobs.ALPHA_MODEL_ID, "segments": segments(days),
                     "portfolio_segment": "test"}}
    return service, profile, body, case


def test_alpha_is_opt_in_with_its_own_scope_budget_label_and_no_factor_request(alpha_workbench):
    service, profile, body, _ = alpha_workbench
    catalog = service.catalog()
    assert len(catalog["models"]) == 3
    alpha = catalog["models"][-1]
    assert alpha["id"] == jobs.ALPHA_MODEL_ID and alpha["mode"] == model.KIND
    assert alpha["label"]["formula"] == model.LABEL and alpha["feature_count"] == 158
    assert alpha["budgets"] == profile["alpha158"]["budgets"]
    assert "feature_rows" not in alpha["budgets"]["model"]
    assert jobs.ALPHA_MODEL_ID not in catalog["datasets"][0]["model_ids"]
    assert jobs.ALPHA_MODEL_ID in catalog["datasets"][1]["model_ids"]
    selection, _ = service.selection(body["spec"])
    assert selection["mode"] == model.KIND and selection["budgets"]["evaluation"] is None
    assert set(selection["request"]) == {"instruments", "sessions"}
    assert len(selection["request"]["sessions"]) == 8
    before = service.submit(body, actor="operator", secret=SECRET)
    assert before["state"] == "QUEUED"
    assert service.submit(body, actor="operator", secret=SECRET) == before
    encoded = json.dumps(signed(catalog))
    assert str(service.spool) not in encoded and str(service.data_db) not in encoded


@pytest.mark.parametrize("change", ["unapproved", "factor", "train", "outside", "budget"])
def test_browser_cannot_change_alpha_approval_or_use_ridge_budget(alpha_workbench, change):
    service, profile, body, _ = alpha_workbench
    spec = deepcopy(body["spec"])
    if change == "unapproved":
        spec["data_id"] = profile["datasets"][0]["id"]
    elif change == "factor":
        spec["factor_ids"] = list(service.factors)[:1]
    elif change == "train":
        spec["portfolio_segment"] = "train"
    elif change == "outside":
        spec["segments"][2]["end"] = "2099-01-01"
    else:
        spec["budgets"] = profile["budgets"]
    with pytest.raises(ValueError):
        service.submit({**body, "spec": spec}, actor="operator", secret=SECRET)
    assert not service.spool.exists()


@pytest.mark.parametrize("change", ["ids", "ridge-budget", "extra", "null"])
def test_alpha_operator_fields_are_exact_and_old_profiles_still_have_two_models(
    workbench_case, change
):
    service, profile, _, _ = workbench_case
    assert len(service.catalog()["models"]) == 2
    changed = deepcopy(profile)
    changed["alpha158"] = {"dataset_ids": ["unapproved"],
                            "budgets": {"model": model_budgets(), "portfolio": budgets()}}
    if change == "ridge-budget":
        changed["alpha158"]["budgets"]["model"] = profile["budgets"]["model"]
    elif change == "extra":
        changed["alpha158"]["shell"] = "arbitrary module"
    elif change == "null":
        changed["alpha158"] = None
    with pytest.raises(ValueError):
        jobs.Workbench(changed)


@pytest.mark.parametrize("change", ["101-codes", "65-days", "gapped"])
def test_pilot_scope_never_truncates_an_oversized_or_gapped_operator_choice(change):
    days = [f"2020-{index // 28 + 1:02d}-{index % 28 + 1:02d}" for index in range(70)]
    request = {"instruments": ["SH600000"], "sessions": days[:8]}
    if change == "101-codes":
        request["instruments"] = [f"SH{i:06d}" for i in range(101)]
    elif change == "65-days":
        request["sessions"] = days[:65]
    else:
        request["sessions"] = days[:4] + days[5:9]
    with pytest.raises(ValueError, match="ALPHA_PILOT"):
        experiment.alpha_request(request, days, {"start": days[0], "actual_end": days[-1]})


def test_alpha_stage_dispatch_never_calls_factor_evaluation_or_fakes_native_fit(
    alpha_workbench, tmp_path, monkeypatch
):
    service, _, body, case = alpha_workbench
    selected, _ = service.selection(body["spec"])
    monkeypatch.setattr(evaluation, "evaluate_long", lambda **_: pytest.fail("no factor stage"))

    def deliberately_unavailable(**_):
        raise RuntimeError("NATIVE_MODEL_UNAVAILABLE_BOUNDARY_TEST")

    monkeypatch.setattr(model, "fit_qlib_model", deliberately_unavailable)
    output = tmp_path / "dispatch-boundary-not-native-evidence"
    with pytest.raises(RuntimeError, match="NATIVE_MODEL_UNAVAILABLE_BOUNDARY_TEST"):
        experiment.run_research_experiment(
            version_root=case.root, data_database=service.data_db,
            factor_database=service.factor_db,
            reference_definition=service.reference, selection=selected, output_root=output,
            source_revision="c" * 40, maturity_at=datetime.now(UTC))
    summary = json.loads((output / "orchestration-summary.json").read_bytes())
    assert summary["outcome"] == "FAILED" and summary["stages"][-1]["stage"] == "model"
    assert not (output / "evaluation").exists()


def test_alpha_worker_keeps_supervisor_and_never_passes_factor_parent(alpha_workbench, monkeypatch):
    service, _, body, _ = alpha_workbench
    service.submit(body, actor="operator", secret=SECRET)
    commands = []

    def reject_child(command, **kwargs):
        commands.append(command)
        return {"returncode": 1, "error": None}

    monkeypatch.setattr(jobs, "supervise", reject_child)
    result = jobs.worker_once(service, secret=SECRET)
    assert result["state"] == "FAILED" and len(commands) == 1
    assert "scripts.run_research_experiment" in commands[0] and "--parent-root" not in commands[0]
    assert jobs.worker_once(service, secret=SECRET) is None


def test_alpha_authenticated_submission_uses_existing_api_and_empty_factor_ids(
    workbench_client, alpha_workbench
):
    client, _, _, password, path = workbench_client
    service, profile, body, _ = alpha_workbench
    path.write_text(json.dumps(profile))
    api._loaded_profile.cache_clear()
    assert client.post("/research/workbench/jobs", json=body).status_code == 401
    catalog = client.get("/research/workbench").json()
    assert catalog == signed(service.catalog())
    login((client, service, body, password, path))
    submitted = client.post("/research/workbench/jobs", json=body)
    assert submitted.status_code == 202, submitted.text
    assert submitted.json()["spec"]["factor_ids"] == []
    assert client.post("/research/workbench/jobs", json=body).json() == submitted.json()


def test_result_projection_fixture_retains_alpha_provenance_without_private_paths(
    alpha_workbench, tmp_path, monkeypatch
):
    """Deliberate comparison-reader boundary double, not model/native acceptance."""
    service, _, body, _ = alpha_workbench
    service.submit(body, actor="operator", secret=SECRET)
    output = service.output / body["job_id"]
    (output / "comparison").mkdir(parents=True)
    summary = output / "orchestration-summary.json"
    manifest = output / "comparison/manifest.json"
    summary.write_text("EXPLICIT_BOUNDARY_FIXTURE_NOT_NATIVE_MODEL_EVIDENCE")
    manifest.write_text("EXPLICIT_BOUNDARY_FIXTURE_NOT_NATIVE_MODEL_EVIDENCE")
    sources = model._sources()
    spec = {"feature_order": [f"feature{i}" for i in range(158)],
            "runtime": {"sources": model.NATIVE_SOURCES}, "source_sha256": sources,
            "recipe_overrides": model.OVERRIDES}
    from qtrade.research.signal_portfolio import _qlib_feature_contract

    feature = _qlib_feature_contract(spec)
    reference = {"kind": model.KIND, "experiment_id": "SYNTHETIC_BOUNDARY_NOT_NATIVE_MODEL",
                 **{key: "a" * 64 for key in (
                     "specification_sha256", "manifest_sha256", "processor_sha256",
                     "fitted_processor_state_sha256", "binary_sha256")},
                 "feature_contract": feature,
                 "all_segment_index_sha256": {name: "b" * 64
                                               for name in ("train", "valid", "test")},
                 "training_label_endpoint_max": body["spec"]["segments"][0]["end"],
                 "model": model.MODEL, "fit": model.FIT, "label": model.LABEL,
                 "official_recipe": model.OFFICIAL_RECIPE, "recipe_overrides": model.OVERRIDES,
                 "source_sha256": sources, "runtime": {"sources": model.NATIVE_SOURCES}}
    net_contract = {"fixture": "NOT_NATIVE_EVIDENCE", "scope": "NET_BOUNDARY"}
    ic_contract = {"fixture": "NOT_NATIVE_EVIDENCE", "scope": "IC_BOUNDARY"}
    net_id, ic_id = "net-" + digest(net_contract), "ic-" + digest(ic_contract)
    row = {"row_id": "SYNTHETIC_BOUNDARY_NOT_NATIVE_MODEL", "archive_kind": "SIGNAL_PORTFOLIO",
           "state": "ACCEPTED_RESEARCH_RESULT", "signal_kind": model.KIND, "factor_ref": None,
           "metrics": {key: "0" for key in (
               "annual_return_net", "benchmark_return", "max_drawdown", "mean_daily_turnover",
               "sharpe_net", "total_return_net")},
           "ic": {"ic": None, "rank_ic": None}, "performance_rank": 1,
           "net_group_id": net_id, "ic_group_id": ic_id, "ic_sample_count": 8,
           "incompatibility_reasons": [], "failure_reason": None, "fees_cny": "5",
           "benchmark": "CASH_ZERO_REFERENCE", "feature_contract": feature,
           "model_ref": reference, "signal_diagnostics": {"prediction_unique_values": 1,
               "cross_sectionally_distinct_sessions": 0, "constant_score_tie_ranking": True}}
    comparison = {"comparison_id": "e" * 64, "rows": [row], "groups": [
        {"group_id": net_id, "kind": "NET_PORTFOLIO", "row_ids": [row["row_id"]],
         "ranked": True, "contract": net_contract},
        {"group_id": ic_id, "kind": "IC_DIAGNOSTIC", "row_ids": [row["row_id"]],
         "ranked": False, "contract": ic_contract}]}
    monkeypatch.setattr(jobs, "verify_comparison_archive", lambda _: comparison)
    request = jobs.unseal(jobs._read(service.spool / body["job_id"] / "request.json"), SECRET)
    jobs._write(service.spool / body["job_id"] / "terminal.json", seal({
        "state": "COMPLETE", "job_id": body["job_id"], "request_sha256": digest(request),
        "completed_at": datetime.now(UTC).isoformat(), "summary_sha256": file_hash(summary),
        "comparison_manifest_sha256": file_hash(manifest)}, SECRET))
    result = service.result(body["job_id"], secret=SECRET)
    assert result["comparison"]["rows"][0]["model_ref"] == reference
    assert str(service.output) not in json.dumps(result)
    fixture = tmp_path / "alpha-workbench-ui-boundary-fixture.json"
    fixture.write_text(json.dumps({"fixture_evidence": "SYNTHETIC_BOUNDARY_NOT_NATIVE_EXECUTION",
                                  "catalog": signed(service.catalog()), "body": body,
                                  "job": signed(service.job(body["job_id"], secret=SECRET)),
                                  "result": signed(result)}))
    print("ALPHA_WORKBENCH_BOUNDARY_FIXTURE=" + str(fixture))


@pytest.mark.skipif(not sys.platform.startswith("linux")
                    or importlib.util.find_spec("qlib") is None
                    or importlib.util.find_spec("lightgbm") is None,
                    reason="Genuine Linux supervised Qlib/LightGBM child required")
def test_real_native_supervised_alpha_fit_portfolio_verify_compare_and_result(alpha_workbench):
    service, _, body, _ = alpha_workbench
    service.submit(body, actor="operator", secret=SECRET)
    completed = jobs.worker_once(service, secret=SECRET)
    assert completed["state"] == "COMPLETE", completed["status"]
    result = service.result(body["job_id"], secret=SECRET)
    row = result["comparison"]["rows"][0]
    assert row["signal_kind"] == model.KIND and row["model_ref"]["kind"] == model.KIND
    assert row["execution_context_policy"] == jobs.execution_context.POLICY
    assert row["execution_context"]["environment"] == {"PYTHONHASHSEED": "0"}
    assert row["execution_context"]["hash_randomization"] == 0
    assert row["signal_diagnostics"]["constant_score_tie_ranking"] is True
    assert row["ic"]["ic"] is row["ic"]["rank_ic"] is None
    output = service.output / body["job_id"]
    summary = json.loads((output / "orchestration-summary.json").read_bytes())
    assert [item["stage"] for item in summary["stages"]] == ["model", "alpha158", "comparison"]
    assert not (output / "evaluation").exists()
    assert jobs.worker_once(service, secret=SECRET) is None
