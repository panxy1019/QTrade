"""Synthetic HTTP admission checks; no real model state, fitting or market evidence."""

# ruff: noqa: F811 -- imported pytest fixtures are injected by parameter name.
from __future__ import annotations

import builtins
import copy
from pathlib import Path

import pandas as pd
import pytest
from test_general_research_feature_recipes_api import post, recipe_case  # noqa: F401
from test_general_research_jobs import SECRET, general_case  # noqa: F401

from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_features import prepared_binding
from qtrade.research.qlib_core import features, policy_parameters, processor_registry, runner
from qtrade.research.workflow import canonical, digest


@pytest.fixture(autouse=True)
def no_model_runtime_imports(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"qlib", "sklearn", "lightgbm", "xgboost", "catboost"}:
            pytest.fail("API_ADMISSION_MUST_NOT_IMPORT_MODEL_RUNTIME")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)


def frozen_selection(
    case, tmp_path, *, feature_set="composed_v1", robust=False, identity_change=None
):
    """Pinned metadata and real tiny parent parquets, explicitly no model arrays."""
    service, body, prepared, root, _ = case
    spec = body["spec"]
    if feature_set != "composed_v1":
        spec.pop("feature_recipe")
        spec["feature_set_id"] = feature_set
        spec["factor_ids"] = (
            ["Alpha158"] if feature_set == "alpha158" else ["lowvol20", "momentum20"]
        )
    if feature_set == "legacy9":
        definition = features.descriptor("legacy9")
        definition["factor_refs"] = [
            {
                "factor_id": "synthetic-legacy." + name,
                "factor_version": "fixture-v1",
                "definition_sha256": digest({"fixture": name}),
            }
            for name in definition["factor_ids"]
        ]
        definition["path"] = "features/legacy9.parquet"
        pd.read_parquet(root / "features/native9.parquet").to_parquet(root / definition["path"])
        prepared["feature_sets"][feature_set] = definition
        path = root / definition["path"]
        prepared["files"][definition["path"]] = {
            "bytes": path.stat().st_size,
            "sha256": file_hash(path),
        }
    if robust:
        spec["processor_recipe_id"] = processor_registry.ROBUST
    row = service.datasets[spec["dataset_id"]]
    identity = {
        "dataset_id": service.dataset(spec["dataset_id"])["dataset_id"],
        "dataset_contract_sha256": row["dataset_contract_sha256"],
        "preparation_sha256": row["preparation_sha256"],
        "feature_set_id": feature_set,
        "model_id": spec["model_id"],
        "segments": {item["name"]: [item["start"], item["end"]] for item in spec["segments"]},
        "processor": (
            processor_registry.identity(spec)
            if robust
            else "NATIVE_ZSCORE_PURGED_TRAIN_ONLY_ZERO_FILL_FEATURE_NAN_NOT_PRICE"
        ),
    }
    prepared["dataset"] = {
        "dataset_id": identity["dataset_id"],
        "contract_sha256": identity["dataset_contract_sha256"],
    }
    if feature_set == "composed_v1":
        definition, binding = prepared_binding(root, prepared, spec)
        identity.update(
            factor_ids=list(spec["factor_ids"]),
            factor_refs=definition["factor_refs"],
            feature_recipe=definition["feature_recipe"],
            feature_recipe_version=definition["feature_version"],
            feature_values_sha256=digest(binding),
            feature_values_digest_kind=binding["digest_kind"],
        )
    else:
        definition = prepared["feature_sets"][feature_set]
        names = definition["factor_ids"] if feature_set == "alpha158" else spec["factor_ids"]
        identity.update(
            factor_ids=copy.deepcopy(names),
            factor_refs=[
                definition["factor_refs"][definition["factor_ids"].index(name)] for name in names
            ],
            feature_values_sha256=prepared["files"][definition["path"]]["sha256"],
        )
    repository = Path(runner.__file__).resolve().parents[4]
    identity["source_sha256"] = {
        name: file_hash(repository / name)
        for name in (
            "src/qtrade/research/qlib_core/runner.py",
            "src/qtrade/research/qlib_core/task.py",
            "src/qtrade/research/qlib_core/records.py",
            "src/qtrade/research/qlib_core/feature_registry.py",
            "src/qtrade/research/qlib_core/processor_registry.py",
        )
    }
    if identity_change:
        identity_change(identity)
    document = {
        "schema_version": "qtrade.combinatorial-model.v1",
        "identity": identity,
        "structure": {"synthetic_metadata_only": True},
        "files": {},
    }
    model_id = digest(document)
    frozen = tmp_path / "frozen-metadata-only"
    frozen.mkdir()
    path = frozen / "frozen.json"
    path.write_bytes(canonical({**document, "model_id": model_id}))
    service.frozen_models[model_id] = {
        "id": model_id,
        "root": str(frozen),
        "frozen_sha256": file_hash(path),
    }
    spec.update(model_mode="REUSE_FROZEN", frozen_model_id=model_id)
    return identity, path


@pytest.mark.parametrize("feature_set", ["legacy9", "native9", "alpha158", "composed_v1"])
@pytest.mark.parametrize("robust", [False, True])
def test_compatible_reuse_is_queued_for_each_original_and_composed_interface(
    recipe_case,
    tmp_path,
    feature_set,
    robust,
):
    service, body, _, _, _ = recipe_case
    _, frozen = frozen_selection(recipe_case, tmp_path, feature_set=feature_set, robust=robust)
    original = frozen.read_bytes()
    response = post(recipe_case)
    assert response.status_code == 202, response.text
    selected = service.request(body["job_id"], SECRET)["selection"]
    assert selected["model_mode"] == "REUSE_FROZEN"
    assert selected["frozen_model_id"] == body["spec"]["frozen_model_id"]
    assert selected["factor_ids"] == body["spec"]["factor_ids"]
    assert frozen.read_bytes() == original
    assert list(frozen.parent.iterdir()) == [frozen]


@pytest.mark.parametrize("mismatch", ["order", "processor", "segments", "preparation", "model_id"])
def test_same_label_incompatible_reuse_is_rejected_before_any_spool(
    recipe_case,
    tmp_path,
    mismatch,
):
    service, body, _, _, _ = recipe_case
    change = (
        (lambda identity: identity.update(preparation_sha256="f" * 64))
        if mismatch == "preparation"
        else None
    )
    identity, frozen = frozen_selection(recipe_case, tmp_path, identity_change=change)
    original = frozen.read_bytes()
    spec = body["spec"]
    if mismatch == "order":
        spec["factor_ids"].reverse()
        spec["feature_recipe"].reverse()
    elif mismatch == "processor":
        spec["processor_recipe_id"] = processor_registry.ROBUST
    elif mismatch == "segments":
        spec["segments"][0]["end"] = spec["segments"][0]["start"]
    elif mismatch == "model_id":
        spec["model_id"] = "lightgbm"
    assert spec.get("label_id", "hfq_next_close_v1") == identity.get(
        "label_id", "hfq_next_close_v1"
    )
    response = post(recipe_case)
    assert response.status_code == 422, response.text
    assert not service.spool.exists()
    assert frozen.read_bytes() == original
    assert list(frozen.parent.iterdir()) == [frozen]


@pytest.mark.parametrize("feature_set", ["legacy9", "native9"])
def test_original_factor_subset_order_is_also_a_prequeue_boundary(
    recipe_case, tmp_path, feature_set
):
    service, body, _, _, _ = recipe_case
    frozen_selection(recipe_case, tmp_path, feature_set=feature_set)
    body["spec"]["factor_ids"].reverse()
    assert post(recipe_case).status_code == 422
    assert not service.spool.exists()


def test_full_alpha158_frozen_order_must_match_the_complete_prepared_descriptor(
    recipe_case, tmp_path
):
    service, _, _, _, _ = recipe_case

    def reverse(identity):
        identity["factor_ids"].reverse()
        identity["factor_refs"].reverse()

    frozen_selection(recipe_case, tmp_path, feature_set="alpha158", identity_change=reverse)
    assert post(recipe_case).status_code == 422
    assert not service.spool.exists()


@pytest.mark.parametrize("change", ["costs", "policies", "parameters"])
def test_compatible_reuse_still_allows_portfolio_only_changes(recipe_case, tmp_path, change):
    service, body, _, _, _ = recipe_case
    _, frozen = frozen_selection(recipe_case, tmp_path, robust=True)
    original = frozen.read_bytes()
    spec = body["spec"]
    if change == "costs":
        spec["costs"] = {"buy_cost_bps": 16, "sell_cost_bps": 26, "min_cost": 5}
    elif change == "policies":
        spec["policy_ids"] = ["equal_daily"]
    else:
        spec["policy_parameters"] = {
            "topk_dropout": {
                **policy_parameters.DEFAULTS,
                "topk": 15,
                "n_drop": 3,
                "risk_degree": 0.6,
            }
        }
    response = post(recipe_case)
    assert response.status_code == 202, response.text
    assert service.request(body["job_id"], SECRET)["selection"]["model_mode"] == "REUSE_FROZEN"
    assert frozen.read_bytes() == original


def test_reuse_parent_projection_is_not_scanned_twice(recipe_case, tmp_path, monkeypatch):
    from qtrade.research import general_research_features as feature_api

    service, body, _, _, _ = recipe_case
    frozen_selection(recipe_case, tmp_path)
    original = feature_api.prepared_binding
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(feature_api, "prepared_binding", counted)
    service.selection(body["spec"])
    assert calls == [True]
    assert not service.spool.exists()
