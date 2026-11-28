from __future__ import annotations

from copy import deepcopy

import pytest
from test_platform_catalog import factor_source, workflow_source

from qtrade.monitoring.data_freshness import signed
from qtrade.research.experiment_plan import (
    build_factor_backtest_request,
    factor_registration_preview,
    freeze_experiment_plan,
    plan_identity,
    validate_plan_spec,
)
from qtrade.research.platform_catalog import build_platform_catalog
from qtrade.research.workflow import digest, validate_spec
from scripts.factor_research_contracts import registration_receipt


def model_case(*, calendar=True):
    catalog = build_platform_catalog(workflow_catalog=workflow_source(calendar=calendar))
    return catalog, deepcopy(catalog["plan_defaults"][0])


def factor_case():
    catalog = build_platform_catalog(factor_catalog=factor_source())
    return catalog, deepcopy(catalog["plan_defaults"][0])


def test_model_plan_reuses_existing_workflow_and_is_canonical_without_io(monkeypatch):
    catalog, spec = model_case()
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    # Pure freeze grants no execution; even the process environment is not changed.
    plan = freeze_experiment_plan(spec, catalog)
    assert plan["adapter"]["kind"] == "MODEL_WORKFLOW_REQUEST"
    workflow_spec = plan["adapter"]["workflow_spec"]
    assert validate_spec(workflow_spec) == workflow_spec
    assert workflow_spec["data_binding"] == catalog["datasets"][0]["data_binding"]
    assert workflow_spec["features"] == "Alpha158"
    assert plan["adapter"]["budget_enforced"] is False
    assert plan["checks"]["budget"] == "NOT_ENFORCED_BY_MODEL_WORKFLOW"
    assert plan["support"]["status"] == "LOCAL_ADAPTER_ONLY"
    assert plan["submission_ready"] is False
    assert plan["checks"]["warmup"] == "60_PRIOR_EXCHANGE_SESSIONS"
    assert freeze_experiment_plan(dict(reversed(list(spec.items()))), catalog) == plan
    assert plan["plan_sha256"] == plan_identity(plan)
    changed = deepcopy(spec)
    changed["execution"]["buy_cost_bps"] = "9"
    assert freeze_experiment_plan(changed, catalog)["plan_sha256"] != plan["plan_sha256"]


def test_factor_plan_uses_exact_saved_refs_and_generates_real_registration_preview():
    catalog, spec = factor_case()
    plan = freeze_experiment_plan(spec, catalog)
    assert plan["adapter"]["kind"] == "FACTOR_REGISTRATION_REQUEST"
    assert plan["support"]["modes"] == ["FACTOR_REGISTRATION"]
    assert plan["adapter"]["factor_spec"] == catalog["factor_templates"][0]["spec"]
    frozen = factor_registration_preview(plan, factor_source())
    assert frozen["strategy_version"] == plan["adapter"]["expected_strategy_version"]
    assert frozen["signal"]["adapter_implemented"] is False  # preserve archived metadata
    assert plan["checks"]["warmup"] == "EXACT_EXISTING_FACTOR_LOOKBACK"
    assert plan["required_fields"] == ["close"]


@pytest.mark.parametrize("mutate", [
    lambda spec: spec.update(module_path="os"),
    lambda spec: spec.update(path="C:/arbitrary/model.pkl"),
    lambda spec: spec.update(live_trading_enabled=True),
    lambda spec: spec.update(active_model_mutation=True),
    lambda spec: spec["signal"].update(feature_count=4),
    lambda spec: spec["signal"].update(feature_count=True),
    lambda spec: spec["signal"].update(feature_set="momentum20"),
    lambda spec: spec["signal"].update(model_id="custom.import"),
    lambda spec: spec["portfolio"].update(topk=True),
    lambda spec: spec["execution"].update(buy_cost_bps=8),
    lambda spec: spec["execution"].update(buy_cost_bps="8.0"),
    lambda spec: spec["execution"].update(slippage_bps="1"),
    lambda spec: spec["budget"].update(max_score_rows=100001),
    lambda spec: spec["budget"].update(max_runtime_seconds=3601),
    lambda spec: spec["segments"].update(test=["2020-01-01", "2030-01-01"]),
])
def test_strict_contract_rejects_unknown_code_model_features_budget_dates_and_permissions(mutate):
    catalog, spec = model_case()
    mutate(spec)
    with pytest.raises(ValueError):
        freeze_experiment_plan(spec, catalog)


def test_real_calendar_warmup_and_label_purge_are_checked():
    catalog, spec = model_case()
    sessions = catalog["datasets"][0]["calendar"]
    spec["segments"]["train"][0] = sessions[59]
    with pytest.raises(ValueError, match="MODEL_WARMUP_REQUIRED"):
        freeze_experiment_plan(spec, catalog)
    spec["segments"]["train"][0] = sessions[60]
    freeze_experiment_plan(spec, catalog)
    spec["segments"]["valid"][0] = sessions[92]
    with pytest.raises(ValueError, match="LABEL_PURGE_GAP"):
        freeze_experiment_plan(spec, catalog)


def test_missing_calendar_is_disclosed_not_invented_as_verified():
    catalog, spec = model_case(calendar=False)
    plan = freeze_experiment_plan(spec, catalog)
    assert plan["checks"]["calendar"] == "WORKER_REVALIDATION_REQUIRED"
    assert plan["checks"]["warmup"] == "WORKER_60_PRIOR_EXCHANGE_SESSIONS_REQUIRED"


def test_factor_exact_evaluation_and_row_budget_are_not_silently_expanded():
    catalog, spec = factor_case()
    spec["signal"]["evaluation_ref"]["report_manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="EXACT_FACTOR_EVALUATION_REQUIRED"):
        freeze_experiment_plan(spec, catalog)
    spec = deepcopy(catalog["plan_defaults"][0])
    spec["budget"]["max_score_rows"] = 1
    with pytest.raises(ValueError, match="SCORE_ROW_BUDGET"):
        freeze_experiment_plan(spec, catalog)


def test_equal_weight_and_free_compositions_can_be_frozen_but_have_no_executable_adapter():
    catalog, spec = factor_case()
    spec["portfolio"]["method"] = "EqualWeight"
    plan = freeze_experiment_plan(spec, catalog)
    assert plan["support"]["status"] == "PENDING"
    assert plan["adapter"] == {"kind": "UNSUPPORTED"}
    spec["portfolio"]["method"] = "TopkDropout"
    reference = spec["signal"]["factor_ref"]
    spec["signal"] = {"kind": "COMPOSITION", "factor_refs": [reference],
                      "model_id": "linear", "method": "EQUAL_RANK"}
    assert validate_plan_spec(spec) == spec
    plan = freeze_experiment_plan(spec, catalog)
    assert plan["support"]["status"] == "PENDING"
    assert plan["adapter"] == {"kind": "UNSUPPORTED"}
    assert all(plan[key] is False for key in ("live_trading_enabled",
        "external_order_transmission", "paper_admission", "model_activation",
        "active_model_mutation"))


def test_modified_catalog_cannot_be_used_and_old_factor_source_cannot_be_replaced():
    catalog, spec = factor_case()
    plan = freeze_experiment_plan(spec, catalog)
    catalog["catalog_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        freeze_experiment_plan(spec, catalog)
    source = factor_source()
    source["catalog_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="FACTOR_CATALOG_CHANGED"):
        factor_registration_preview(plan, source)
    forged = deepcopy(plan)
    forged["live_trading_enabled"] = True
    forged = signed({key: item for key, item in forged.items() if key != "evidence_sha256"})
    with pytest.raises(ValueError):
        factor_registration_preview(forged, factor_source())


def exact_registration(plan):
    definition = factor_registration_preview(plan, factor_source())
    adapter = plan["adapter"]
    request = {"schema_version": "qtrade.factor-strategy-register-request.v1",
        "kind": "FACTOR_STRATEGY_REGISTER_V1", "job_id": "1" * 32, "actor": "test-user",
        "factor_spec": adapter["factor_spec"],
        "factor_spec_sha256": digest(adapter["factor_spec"]),
        "expected_strategy_version": adapter["expected_strategy_version"],
        "expected_catalog_sha256": adapter["expected_catalog_sha256"],
        "source_revision": definition["source"]["revision"],
        "data_version_id": plan["spec"]["data_version_id"], "live_trading_enabled": False}
    return registration_receipt(request, definition, "2026-10-28T12:30:00+00:00")


def test_exact_registered_plan_produces_existing_isolated_backtest_request():
    catalog, spec = factor_case()
    plan = freeze_experiment_plan(spec, catalog)
    receipt = exact_registration(plan)
    request = build_factor_backtest_request(plan, receipt, job_id="2" * 32,
                                           actor="test-user", source_revision="f" * 40)
    assert request["kind"] == "FACTOR_STRATEGY_BACKTEST_V1"
    assert request["registration_job_id"] == receipt["job_id"]
    assert request["strategy_contract_sha256"] == receipt["contract_sha256"]
    assert request["data_version_id"] == plan["spec"]["data_version_id"]
    assert request["live_trading_enabled"] is False


@pytest.mark.parametrize("change", [
    {"status": "ACTIVE"}, {"role": "CHAMPION"}, {"model_activation": True},
    {"paper_admission": True}, {"contract_sha256": "0" * 64},
    {"factor_spec_sha256": "0" * 64}, {"data_version_id": "0" * 64},
])
def test_registration_receipt_does_not_grant_other_plan_or_activation_authority(change):
    catalog, spec = factor_case()
    plan = freeze_experiment_plan(spec, catalog)
    receipt = exact_registration(plan)
    receipt.update(change)
    receipt = signed({key: item for key, item in receipt.items() if key != "evidence_sha256"})
    with pytest.raises(ValueError):
        build_factor_backtest_request(plan, receipt, job_id="2" * 32,
                                      actor="test-user", source_revision="f" * 40)


def test_backtest_adapter_cannot_reuse_registration_job_or_enable_live(monkeypatch):
    catalog, spec = factor_case()
    plan = freeze_experiment_plan(spec, catalog)
    receipt = exact_registration(plan)
    with pytest.raises(ValueError, match="REQUEST_ASSOCIATION"):
        build_factor_backtest_request(plan, receipt, job_id=receipt["job_id"],
                                      actor="test-user", source_revision="f" * 40)
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_DISABLED_REQUIRED"):
        build_factor_backtest_request(plan, receipt, job_id="2" * 32,
                                      actor="test-user", source_revision="f" * 40)
