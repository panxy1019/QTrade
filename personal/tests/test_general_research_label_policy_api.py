"""HTTP/compare metadata boundaries; not numerical or market acceptance."""

# ruff: noqa: F811 -- imported pytest fixtures are injected by parameter name.
from __future__ import annotations

import copy
import json

import pytest
from test_general_research_comparison import archives, job, native_archives  # noqa: F401
from test_general_research_feature_recipes_api import post, recipe_case  # noqa: F401
from test_general_research_jobs import general_case  # noqa: F401

from qtrade.research import general_research_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_comparison import archive_contracts, comparison_projection
from qtrade.research.native_archive_import import request_spec
from qtrade.research.qlib_core import label_registry, policy_parameters, runner
from qtrade.research.workflow import digest


def test_real_http_selection_keeps_label_and_explicit_parameters_frozen(recipe_case):
    service, body, _, _, _ = recipe_case
    body["spec"].update(
        label_id=label_registry.FIVE,
        policy_parameters={"topk_dropout": dict(policy_parameters.DEFAULTS)},
    )
    response = post(recipe_case)
    assert response.status_code == 202, response.text
    selected, _ = service.selection(body["spec"])
    assert selected["label_id"] == label_registry.FIVE
    assert selected["policy_parameters"] == {"topk_dropout": dict(policy_parameters.DEFAULTS)}
    from test_general_research_jobs import SECRET

    sealed = service.request(body["job_id"], SECRET)
    assert sealed["spec"]["policy_parameters"]["topk_dropout"]["risk_degree"] == 0.8
    assert response.json()["spec"]["policy_parameters"]["topk_dropout"]["risk_degree"] == "0.8"


@pytest.mark.parametrize(
    "change",
    [
        {"label_id": "user.Python"},
        {"label_id": True},
        {"policy_parameters": {"topk_dropout": {"n_drop": 0}}},
        {"policy_parameters": {"topk_dropout": {"topk": 10, "n_drop": 11}}},
        {"policy_parameters": {"topk_dropout": {"risk_degree": "0.8"}}},
        {"policy_parameters": {"topk_dropout": {"topk": True}}},
        {"policy_parameters": {"equal_daily": {"topk": 20}}},
        {"policy_parameters": {"topk_dropout": {"module_path": "/tmp/user.py"}}},
    ],
)
def test_http_rejects_uncontrolled_or_malformed_label_policy_before_queue(recipe_case, change):
    service, body, _, _, _ = recipe_case
    body["spec"].update(change)
    response = post(recipe_case)
    assert response.status_code == 422, response.text
    assert not (service.spool / body["job_id"]).exists()


def test_label_mismatch_rejected_before_queuing_or_loading_any_model(
    recipe_case, monkeypatch, tmp_path
):
    service, body, _, _, _ = recipe_case
    root = tmp_path / "frozen-fixture"
    root.mkdir()
    path = root / "frozen.json"
    path.write_text(json.dumps({"identity": {"label_id": label_registry.FIVE}}))
    identity = "d" * 64
    monkeypatch.setattr(
        jobs.GeneralResearch,
        "models",
        lambda *args: {
            identity: {"root": str(root), "frozen_sha256": file_hash(path)},
        },
    )
    body["spec"].update(model_mode="REUSE_FROZEN", frozen_model_id=identity)
    with pytest.raises(ValueError, match="FROZEN_MODEL_LABEL_MISMATCH"):
        service.selection(body["spec"])
    assert not service.spool.exists()


def test_operator_public_import_keeps_numeric_policy_parameters():
    spec = {
        "dataset_id": "d" * 64,
        "factor_ids": ["lowvol20"],
        "model_id": "ridge",
        "policy_ids": ["topk_dropout"],
        "portfolio_segments": ["test"],
        "segments": {
            name: [f"{year}-01-02", f"{year}-12-31"]
            for name, year in (("train", 2024), ("valid", 2025), ("test", 2026))
        },
        "costs": {"buy_cost_bps": 8.0, "sell_cost_bps": 13.0, "min_cost": 5.0},
        "model_mode": "FIT_NEW",
        "frozen_model_id": None,
        "label_id": label_registry.FIVE,
        "policy_parameters": {"topk_dropout": dict(policy_parameters.DEFAULTS)},
    }
    imported = request_spec(spec, "pool")
    assert imported["policy_parameters"]["topk_dropout"]["risk_degree"] == 0.8
    assert type(imported["policy_parameters"]["topk_dropout"]["risk_degree"]) is float
    policy_parameters.validate(imported)
    assert spec["costs"]["buy_cost_bps"] == 8.0


def test_policy_parameters_are_explicit_comparison_axes_under_same_contract(archives):
    root, spec, result = archives
    first = copy.deepcopy(result)
    first["comparison_contracts"] = archive_contracts(root, first, spec)
    second = copy.deepcopy(result)
    second["portfolio_runs"][0]["policy_parameter_binding"] = {
        "parameters": {"topk": 30},
        "parameter_version": "fixture-only",
    }
    second["comparison_contracts"] = archive_contracts(root, second, spec)
    groups = comparison_projection(
        [
            job(first),
            job(second, "1", policy_parameters={"topk_dropout": {"topk": 30}}),
        ]
    )["groups"]
    assert len(groups) == 1 and len(groups[0]["rows"]) == 2
    assert groups[0]["rows"][1]["policy_parameters"] == {"topk_dropout": {"topk": 30}}
    assert groups[0]["rows"][1]["policy_parameter_binding"]["parameters"] == {"topk": 30}
    assert all(row["rank"] is None for row in groups[0]["rows"])


def test_compilation_carries_closed_label_and_parameters_without_qlib_import(recipe_case):
    service, body, _, root, _ = recipe_case
    body["spec"].update(
        label_id=label_registry.FIVE,
        policy_parameters={"topk_dropout": dict(policy_parameters.DEFAULTS)},
    )
    selected, _ = service.selection(body["spec"])
    task = runner.compile_task(root, root, selected, root.parent / "new-native-output", "1" * 40)
    assert task["dataset"]["kwargs"]["spec"] == selected


def test_label_contracts_separate_and_projection_bytes_cannot_be_substituted(native_archives):
    root, spec, result, prepared = native_archives
    baseline = archive_contracts(root, result, spec)
    receipt_path = prepared / "preparation.json"
    receipt = json.loads(receipt_path.read_bytes())
    original = prepared / "inputs/eligibility-labels.parquet"
    original.write_bytes(b"original-fixture-label-bytes-not-market-data")
    receipt["files"]["inputs/eligibility-labels.parquet"] = {
        "bytes": original.stat().st_size,
        "sha256": file_hash(original),
    }
    receipt_body = {key: value for key, value in receipt.items() if key != "preparation_id"}
    receipt = {**receipt_body, "preparation_id": digest(receipt_body)}
    receipt_path.write_text(json.dumps(receipt))
    spec.update(label_id=label_registry.FIVE, preparation_sha256=file_hash(receipt_path))
    projected = root / "inputs/eligibility-labels.parquet"
    projected.write_bytes(b"new-fixture-five-session-label-bytes")
    recipe = label_registry.descriptor(label_registry.FIVE)
    binding = {
        "recipe": recipe,
        "source_contract_sha256": spec["dataset_contract_sha256"],
        "source_manifest_sha256": receipt["dataset"]["manifest_sha256"],
        "original_eligibility_labels_sha256": file_hash(original),
        "projection_sha256": file_hash(projected),
    }
    materialization_path = root / "inputs/materialization.json"
    materialization = json.loads(materialization_path.read_bytes())
    materialization.update(
        preparation_sha256=spec["preparation_sha256"],
        label_id=label_registry.FIVE,
        label_binding=binding,
        label_basis=recipe["label_basis"],
    )
    materialization_path.write_text(json.dumps(materialization))
    result.update(
        label_id=label_registry.FIVE,
        label_recipe=recipe,
        label_binding=binding,
        preparation_sha256=spec["preparation_sha256"],
        spec_sha256=digest(spec),
    )
    attempt_path = root / "attempt.json"
    attempt = json.loads(attempt_path.read_bytes())
    attempt["spec_sha256"] = digest(spec)
    attempt_path.write_text(json.dumps(attempt))
    five = archive_contracts(root, result, spec)
    assert five["valid/topk_dropout"]["group_id"] != baseline["valid/topk_dropout"]["group_id"]
    assert five["valid/topk_dropout"]["contract"]["label_recipe"] == recipe
    assert (
        five["valid/topk_dropout"]["contract"]["costs"]
        == baseline["valid/topk_dropout"]["contract"]["costs"]
    )
    projected.write_bytes(projected.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="NATIVE_LABEL_PROJECTION_PHYSICAL_PIN"):
        archive_contracts(root, result, spec)
