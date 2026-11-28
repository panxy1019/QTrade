"""Capability views over real existing contracts; synthetic bindings are labeled."""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from qtrade.monitoring.data_freshness import signed
from qtrade.research.platform_catalog import (
    build_platform_catalog,
    catalog_identity,
    validate_platform_catalog,
)
from qtrade.research.strategy_contract import FEATURE_SET_VERSION, freeze_strategy
from qtrade.research.workflow import catalog_envelope, default_spec


def factor_source():
    """Saved fixture has actual existing contract structure, synthetic market data."""
    return json.loads((Path(__file__).parent / "fixtures/factor_strategy_register_v1.json")
                      .read_text())["catalog"]


def workflow_source(*, calendar=True):
    start = date(2020, 1, 1)
    sessions = [(start + timedelta(days=index)).isoformat() for index in range(350)
                if (start + timedelta(days=index)).weekday() < 5]
    binding = deepcopy(factor_source()["datasets"][0]["data_binding"])
    binding.update(data_version_id="a" * 64, dataset_id="qlib-version-" + "a" * 64,
                   start=sessions[0], actual_end=sessions[-1], supported_symbols=120)
    binding = signed({key: item for key, item in binding.items() if key != "evidence_sha256"})
    specs = []
    for model in ("linear", "lightgbm"):
        spec = default_spec(model)
        spec.update(dataset_id=binding["dataset_id"], data_binding=binding,
            source_snapshot_sha256=binding["source_snapshot_sha256"],
            feature_set_version=FEATURE_SET_VERSION,
            segments={"train": [sessions[65], sessions[90]],
                      "valid": [sessions[100], sessions[120]],
                      "test": [sessions[130], sessions[180]]})
        specs.append(spec)
    source = catalog_envelope(published_at=datetime.now(UTC).isoformat(), experiments=[],
        worker={"heartbeat_at": datetime.now(UTC).isoformat(), "source_revision": "e" * 40})
    dataset = {"id": binding["dataset_id"], "data_binding": binding}
    if calendar:
        dataset["calendar"] = sessions
    return signed({**{key: item for key, item in source.items() if key != "evidence_sha256"},
        "datasets": [dataset], "strategy_versions": [freeze_strategy(spec, "e" * 40)
                                                     for spec in specs]})


def test_catalog_reuses_exact_factor_definitions_and_qualified_data_without_io(monkeypatch):
    source = factor_source()
    before = deepcopy(source)
    monkeypatch.setattr(Path, "read_bytes", lambda *_: pytest.fail("catalog must not read files"))
    catalog = build_platform_catalog(factor_catalog=source)
    assert source == before
    assert catalog["factor_templates"] == source["templates"]
    assert {row["id"] for row in catalog["factors"]} == {
        row["spec"]["factor_ref"]["factor_id"] for row in source["templates"]}
    assert next(row for row in catalog["factors"] if row["name"] == "momentum20")[
        "lookback_sessions"] == 20
    assert catalog["datasets"][0]["data_binding"] == source["datasets"][0]["data_binding"]
    assert catalog["plan_defaults"][0]["signal"]["kind"] == "FACTOR"
    assert catalog["catalog_sha256"] == catalog_identity(catalog)


def test_available_models_require_bound_published_workflow_and_fixed_alpha158():
    catalog = build_platform_catalog(workflow_catalog=workflow_source())
    assert {row["id"] for row in catalog["models"]} == {
        "linear", "lightgbm", "alpha158-lgbm-close1-pilot"}
    assert len(catalog["workflow_defaults"]) == len(catalog["plan_defaults"]) == 2
    assert all(row["feature_count"] == 158 and row["lookback_sessions"] == 60
               and "vwap" in row["required_fields"] for row in catalog["models"])
    assert catalog["datasets"][0]["model_modes"] == ["MODEL_TRAIN_BACKTEST"]


def test_clock_only_changes_preserve_content_identity_and_source_changes_do_not():
    workflow = workflow_source()
    first = build_platform_catalog(workflow_catalog=workflow)
    workflow["published_at"] = "2026-10-29T03:00:00+00:00"
    workflow["worker"]["heartbeat_at"] = "2026-10-29T02:59:00+00:00"
    workflow = signed({key: item for key, item in workflow.items() if key != "evidence_sha256"})
    workflow.update(worker_fresh=True, checked_at="anything", publication_available=True)
    assert build_platform_catalog(workflow_catalog=workflow) == first
    factor = factor_source()
    original = build_platform_catalog(factor_catalog=factor)
    factor["worker"]["heartbeat_at"] = "2026-10-29T02:59:00+00:00"
    factor = signed({key: item for key, item in factor.items() if key != "evidence_sha256"})
    assert build_platform_catalog(factor_catalog=factor) == original
    changed = workflow_source()
    changed["datasets"][0]["data_binding"]["supported_symbols"] = 119
    with pytest.raises(ValueError):
        build_platform_catalog(workflow_catalog=changed)


def test_missing_sources_are_explicit_and_no_equal_weight_or_composition_execution_claim():
    catalog = build_platform_catalog(workflow_catalog={"publication_available": False})
    assert catalog["datasets"] == catalog["plan_defaults"] == []
    assert all(row["support"]["status"] == "PENDING" for row in catalog["models"]
               if row["id"] != "alpha158-lgbm-close1-pilot")
    statuses = {row["id"]: row["support"]["status"] for row in catalog["strategy_templates"]}
    assert statuses["EqualWeight"] == "LEGACY_OUTPUT"
    assert statuses["FactorModelComposition"] == "PENDING"
    assert statuses["FactorBacktest"] == "LOCAL_ADAPTER_ONLY"
    assert all(catalog[key] is False for key in (
        "live_trading_enabled", "external_order_transmission", "model_activation",
        "paper_admission", "active_model_mutation"))


def test_one_model_default_does_not_advertise_the_other_model_as_supported():
    workflow = workflow_source()
    workflow["strategy_versions"] = workflow["strategy_versions"][:1]
    workflow = signed({key: item for key, item in workflow.items() if key != "evidence_sha256"})
    catalog = build_platform_catalog(workflow_catalog=workflow)
    models = {row["id"]: row["support"] for row in catalog["models"]}
    assert models["linear"]["status"] == "SUPPORTED"
    assert models["lightgbm"]["status"] == "PENDING"
    assert models["lightgbm"]["modes"] == []


def test_integral_float_sources_produce_valid_portable_plan_defaults():
    workflow = workflow_source()
    base = workflow["strategy_versions"][0]
    base["spec"].update(buy_cost_bps=8.0, min_cost=5.0, initial_cash=10000000.0)
    workflow["strategy_versions"][0] = freeze_strategy(base["spec"], "e" * 40)
    workflow = signed({key: item for key, item in workflow.items() if key != "evidence_sha256"})
    catalog = build_platform_catalog(workflow_catalog=workflow)
    assert catalog["plan_defaults"][0]["execution"]["min_cost"] == "5"
    assert type(catalog["workflow_defaults"][0]["min_cost"]) is int
    assert type(catalog["models"][0]["parameters"]["alpha"]) is int


def test_archived_registered_variants_do_not_replace_current_published_defaults():
    source = workflow_source()
    original = deepcopy(source["strategy_versions"])
    custom = deepcopy(original[0]["spec"])
    custom.update(name="archived-custom-run", topk=20)
    source["strategy_versions"].extend([
        freeze_strategy(custom, "e" * 40),
        freeze_strategy(original[1]["spec"], "f" * 40),
        deepcopy(original[0]),
    ])
    source = signed({key: item for key, item in source.items() if key != "evidence_sha256"})
    catalog = build_platform_catalog(workflow_catalog=source)
    assert len(catalog["workflow_defaults"]) == 2
    assert {row["name"] for row in catalog["workflow_defaults"]} == {
        "alpha158-linear", "alpha158-lightgbm"}
    assert all(row["topk"] == 50 for row in catalog["workflow_defaults"])


def test_multiple_custom_variants_without_a_default_do_not_guess_parameters():
    source = workflow_source()
    first = deepcopy(source["strategy_versions"][0]["spec"])
    first["name"] = "custom-first"
    second = {**deepcopy(first), "name": "custom-second", "topk": 20}
    source["strategy_versions"] = [freeze_strategy(spec, "e" * 40)
                                    for spec in (first, second)]
    source = signed({key: item for key, item in source.items() if key != "evidence_sha256"})
    catalog = build_platform_catalog(workflow_catalog=source)
    assert not catalog["workflow_defaults"]
    assert all(row["support"]["status"] == "PENDING" for row in catalog["models"]
               if row["id"] != "alpha158-lgbm-close1-pilot")
    assert "AMBIGUOUS_MODEL_STARTING_POINT_REQUIRES_EXPLICIT_EXISTING_FORM" in (
        catalog["datasets"][0]["limitations"])


@pytest.mark.parametrize("mutate", [
    lambda source: source.update(evidence_sha256="f" * 64),
    lambda source: source.update(live_trading_enabled=True),
    lambda source: source["strategy_versions"][0]["spec"].update(features="free-python"),
])
def test_invalid_existing_workflow_source_rejected(mutate):
    source = workflow_source()
    mutate(source)
    with pytest.raises(ValueError):
        build_platform_catalog(workflow_catalog=source)


def test_catalog_seal_and_authority_tampering_rejected():
    catalog = build_platform_catalog()
    catalog["active_model_mutation"] = True
    with pytest.raises(ValueError):
        validate_platform_catalog(catalog)


def test_close1_pilot_is_a_distinct_local_recipe_without_old_workflow_plan_or_activation():
    catalog = build_platform_catalog()
    row = next(item for item in catalog["models"] if item["id"] == "alpha158-lgbm-close1-pilot")
    assert row["support"] == {
        "status": "LOCAL_ADAPTER_ONLY", "modes": ["RESEARCH_WORKBENCH_PROFILE"],
        "reason": "EXPLICIT_APPROVED_ALPHA158_PROFILE_AND_PILOT_SCOPE_REQUIRED"}
    assert row["label"]["formula"] == "Ref($close,-1)/$close-1"
    assert row["recipe_overrides"]["validation_in_fit"] is False
    assert row["parameters"]["fit"]["early_stopping_rounds"] == 0
    assert catalog["workflow_defaults"] == catalog["plan_defaults"] == []
    assert catalog["model_activation"] is catalog["paper_admission"] is False
