"""Pinned metadata fixtures only; no Qlib import, model registration or fitting."""

from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path

import pytest
from test_general_research_preparation import case as profile_fixture

from qtrade.research import general_research_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import features
from qtrade.research.workflow import canonical, digest

case = profile_fixture


def alpha_metadata_fixture():
    # A synthetic pinned descriptor exercises full-column identity projection.
    # These expressions are never evaluated or registered as an Alpha158 model.
    names = [
        "KMID",
        "KLEN",
        "KMID2",
        "KUP",
        "KUP2",
        "KLOW",
        "KLOW2",
        "KSFT",
        "KSFT2",
        "OPEN0",
        "HIGH0",
        "LOW0",
        "VWAP0",
    ]
    names += [
        f"{prefix}{window}"
        for prefix in (
            "ROC",
            "MA",
            "STD",
            "BETA",
            "RSQR",
            "RESI",
            "MAX",
            "MIN",
            "QTLU",
            "QTLD",
            "RANK",
            "RSV",
            "IMAX",
            "IMIN",
            "IMXD",
            "CORR",
            "CORD",
            "CNTP",
            "CNTN",
            "CNTD",
            "SUMP",
            "SUMN",
            "SUMD",
            "VMA",
            "VSTD",
            "WVMA",
            "VSUMP",
            "VSUMN",
            "VSUMD",
        )
        for window in (5, 10, 20, 30, 60)
    ]
    definition = {
        **{
            key: value
            for key, value in features.descriptor("native9").items()
            if key not in {"factor_refs", "feature_version"}
        },
        "id": "alpha158",
        "factor_ids": names,
        "expressions": ["$close"] * 158,
        "native_expressions_before_field_alias": ["$close"] * 158,
        "input_field_aliases": {"$vwap": "$alpha_vwap"},
        "legacy_semantic_change": False,
    }
    version = digest(definition)
    return {
        **definition,
        "feature_version": version,
        "factor_refs": [
            {
                "factor_id": "qtrade.qlib-core.alpha158." + name,
                "factor_version": version,
                "definition_sha256": digest(
                    {"definition": definition, "name": name, "expression": expression}
                ),
            }
            for name, expression in zip(names, definition["expressions"], strict=True)
        ],
    }


@pytest.fixture
def reuse_case(case, monkeypatch):
    monkeypatch.setattr(jobs, "runtime_source_sha256", lambda *args: "a" * 64)
    prepared = json.loads((case["preparation_root"] / "preparation.json").read_bytes())
    definitions = {"native9": features.descriptor("native9"), "alpha158": alpha_metadata_fixture()}
    for name, definition in definitions.items():
        path = case["preparation_root"] / "features" / (name + ".parquet")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"metadata software fixture only, not numerical data")
        definition.update(path=f"features/{name}.parquet")
    prepared.update(
        feature_sets=definitions,
        segments={
            "train": ["2024-01-02", "2024-01-03"],
            "valid": ["2025-01-02", "2025-01-02"],
            "test": ["2026-01-05", "2026-01-05"],
        },
    )
    prepared["scope"]["decision_sessions"] = [
        "2024-01-02",
        "2024-01-03",
        "2025-01-02",
        "2026-01-05",
    ]
    prepared["files"] = {
        f"features/{name}.parquet": {
            "bytes": (case["preparation_root"] / definition["path"]).stat().st_size,
            "sha256": file_hash(case["preparation_root"] / definition["path"]),
        }
        for name, definition in definitions.items()
    }
    prepared.pop("preparation_id")
    prepared = {**prepared, "preparation_id": digest(prepared)}
    (case["preparation_root"] / "preparation.json").write_bytes(canonical(prepared))
    pin = file_hash(case["preparation_root"] / "preparation.json")
    profile = {
        "schema_version": jobs.NATIVE_PROFILE_SCHEMA,
        "execution_backend": jobs.NATIVE_BACKEND,
        "source_revision": "a" * 40,
        "runtime_source_sha256": "a" * 64,
        "spool_root": str(case["spool_root"]),
        "output_root": str(case["output_root"]),
        "python": str(case["worker_python"]),
        "frozen_models": [],
        "datasets": [
            {
                "id": "pool-alias",
                "label": "software fixture",
                "root": str(case["dataset_root"]),
                "manifest_sha256": case["manifest_sha256"],
                "dataset_contract_sha256": case["dataset_contract_sha256"],
                "acceptance_sha256": case["acceptance_sha256"],
                "wiring_only": False,
                "preparation_root": str(case["preparation_root"]),
                "preparation_sha256": pin,
            }
        ],
    }
    return {**case, "service": jobs.GeneralResearch(profile), "prepared": prepared, "pin": pin}


def frozen_row(case, *, feature_set="native9", factors=None, changes=None):
    definition = case["prepared"]["feature_sets"][feature_set]
    names = factors or list(definition["factor_ids"])
    repository = Path(jobs.__file__).resolve().parents[3]
    identity = {
        "dataset_id": case["prepared"]["dataset"]["dataset_id"],
        "dataset_contract_sha256": case["dataset_contract_sha256"],
        "model_id": "ridge",
        "feature_set_id": feature_set,
        "factor_ids": names,
        "factor_refs": [
            definition["factor_refs"][definition["factor_ids"].index(name)] for name in names
        ],
        "segments": copy.deepcopy(case["prepared"]["segments"]),
        "preparation_sha256": case["pin"],
        "feature_values_sha256": case["prepared"]["files"][definition["path"]]["sha256"],
        "source_sha256": {
            name: file_hash(repository / name)
            for name in (
                "src/qtrade/research/qlib_core/runner.py",
                "src/qtrade/research/qlib_core/task.py",
                "src/qtrade/research/qlib_core/records.py",
            )
        },
    }
    if changes:
        changes(identity)
    body = {
        "schema_version": "qtrade.combinatorial-model.v1",
        "identity": identity,
        "files": {},
        "structure": {"software_fixture_only": True},
    }
    model_id = digest(body)
    root = case["output_root"].parent / model_id[:12]
    root.mkdir(exist_ok=True)
    path = root / "frozen.json"
    path.write_bytes(canonical({**body, "model_id": model_id}))
    return {"id": model_id, "root": str(root), "frozen_sha256": file_hash(path)}


def test_native_catalog_exposes_physical_dataset_full_segments_order_and_matching_preparation(
    reuse_case,
):
    row = frozen_row(reuse_case, factors=["reversal1", "momentum20"])
    service = reuse_case["service"]
    service.frozen_models[row["id"]] = row
    catalog = service.catalog()
    dataset, model = catalog["datasets"][0], catalog["frozen_models"][0]
    binding = model["reuse_binding"]
    assert binding == {
        "state": "CHECKABLE",
        "dataset_id": dataset["dataset_id"],
        "feature_set_id": "native9",
        "factor_ids": ["reversal1", "momentum20"],
        "segments": reuse_case["prepared"]["segments"],
        "preparation_sha256": dataset["preparation_sha256"],
        "model_id": "ridge",
        "engine": "QLIB_TRAINER_R",
    }
    assert dataset["id"] != binding["dataset_id"]  # Alias is not physical dataset identity.
    assert dataset["preparation_sha256"] == reuse_case["pin"]
    assert model["model_id"] == "ridge" and model["train_start"] == "2024-01-02"
    assert str(reuse_case["preparation_root"]) not in json.dumps(catalog)
    assert str(reuse_case["output_root"]) not in json.dumps(catalog)


def test_alpha158_business_sentinel_requires_all_actual_ordered_columns_without_qlib(
    reuse_case, monkeypatch
):
    row = frozen_row(reuse_case, feature_set="alpha158")
    original = importlib.import_module

    def no_numerical_import(name, *args, **kwargs):
        if name == "qlib" or name.startswith("qlib."):
            pytest.fail("API metadata must not import the separate Qlib environment")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", no_numerical_import)
    monkeypatch.setattr(features, "import_module", no_numerical_import)
    projected = reuse_case["service"].model_catalog_row(row)
    assert projected["reuse_binding"]["state"] == "CHECKABLE"
    assert projected["reuse_binding"]["factor_ids"] == ["Alpha158"]
    assert projected["reuse_binding"]["feature_set_id"] == "alpha158"


@pytest.mark.parametrize(
    "change",
    [
        lambda identity: identity.pop("preparation_sha256"),
        lambda identity: identity.update(preparation_sha256="0" * 64),
        lambda identity: identity.update(dataset_id="b" * 64),
        lambda identity: identity.update(dataset_contract_sha256="c" * 64),
        lambda identity: identity.update(feature_values_sha256="d" * 64),
        lambda identity: identity.pop("feature_set_id"),
        lambda identity: identity.update(feature_set_id="unknown"),
        lambda identity: identity.update(source_sha256={}),
        lambda identity: identity["factor_refs"].reverse(),
        lambda identity: identity["segments"].pop("test"),
        lambda identity: identity["segments"]["valid"].__setitem__(0, "2023-01-02"),
        lambda identity: identity.update(model_id="unregistered_algorithm"),
    ],
)
def test_incomplete_or_unbound_metadata_is_explicitly_undetermined(reuse_case, change):
    projected = reuse_case["service"].model_catalog_row(frozen_row(reuse_case, changes=change))
    assert projected["reuse_binding"]["state"] == "UNDETERMINED"
    assert projected["reuse_binding"]["reasons"]
    assert "factor_ids" not in projected["reuse_binding"]


@pytest.mark.parametrize(
    "change",
    [
        lambda identity: identity["factor_ids"].pop(),
        lambda identity: identity["factor_ids"].reverse(),
        lambda identity: identity.update(factor_ids=["Alpha158"]),
        lambda identity: identity["factor_refs"].reverse(),
    ],
)
def test_partial_permuted_or_sentinel_only_alpha_model_never_claims_matchable(reuse_case, change):
    row = frozen_row(reuse_case, feature_set="alpha158", changes=change)
    assert reuse_case["service"].model_catalog_row(row)["reuse_binding"]["state"] == "UNDETERMINED"


@pytest.mark.parametrize("kind", ["physical_pin", "content_digest", "preparation_bytes"])
def test_catalog_rechecks_physical_and_content_pins_before_projection(reuse_case, kind):
    row = frozen_row(reuse_case)
    path = Path(row["root"]) / "frozen.json"
    if kind == "physical_pin":
        path.write_bytes(path.read_bytes() + b" ")
    elif kind == "content_digest":
        document = json.loads(path.read_bytes())
        document["identity"]["factor_ids"].reverse()
        path.write_bytes(canonical(document))
        row["frozen_sha256"] = file_hash(path)
    else:
        prepared = reuse_case["preparation_root"] / "preparation.json"
        prepared.write_bytes(prepared.read_bytes() + b" ")
    assert reuse_case["service"].model_catalog_row(row)["reuse_binding"]["state"] == "UNDETERMINED"


def test_order_and_full_segments_distinguish_same_dataset_ridge_models_while_costs_policies_do_not(
    reuse_case,
):
    service = reuse_case["service"]
    left = service.model_catalog_row(frozen_row(reuse_case, factors=["momentum20", "reversal1"]))
    right = service.model_catalog_row(frozen_row(reuse_case, factors=["reversal1", "momentum20"]))
    later = service.model_catalog_row(
        frozen_row(
            reuse_case,
            changes=lambda identity: identity["segments"]["test"].__setitem__(1, "2026-01-06"),
        )
    )
    assert left["reuse_binding"]["factor_ids"] != right["reuse_binding"]["factor_ids"]
    assert later["reuse_binding"]["segments"]["test"] == ["2026-01-05", "2026-01-06"]
    assert all(row["reuse_binding"]["state"] == "CHECKABLE" for row in (left, right, later))
    assert not {"costs", "policy_ids", "portfolio_segments"} & set(left["reuse_binding"])


def test_same_dataset_ridge_native9_and_alpha158_stay_distinct_in_one_catalog(reuse_case):
    service = reuse_case["service"]
    for feature_set in ("native9", "alpha158"):
        row = frozen_row(reuse_case, feature_set=feature_set)
        service.frozen_models[row["id"]] = row
    catalog = service.catalog()
    bindings = {
        row["reuse_binding"]["feature_set_id"]: row["reuse_binding"]
        for row in catalog["frozen_models"]
    }
    assert set(bindings) == {"native9", "alpha158"}
    assert bindings["native9"]["model_id"] == bindings["alpha158"]["model_id"] == "ridge"
    assert bindings["native9"]["dataset_id"] == bindings["alpha158"]["dataset_id"]
    assert bindings["native9"]["factor_ids"] != bindings["alpha158"]["factor_ids"]


@pytest.mark.parametrize(
    "change",
    [
        lambda definition: definition.update(feature_version="0" * 64),
        lambda definition: definition["factor_refs"].reverse(),
        lambda definition: definition["expressions"].pop(),
    ],
)
def test_invalid_pinned_alpha_descriptor_cannot_become_a_business_sentinel(reuse_case, change):
    prepared = reuse_case["prepared"]
    change(prepared["feature_sets"]["alpha158"])
    prepared.pop("preparation_id")
    prepared["preparation_id"] = digest(prepared)
    path = reuse_case["preparation_root"] / "preparation.json"
    path.write_bytes(canonical(prepared))
    reuse_case["pin"] = file_hash(path)
    reuse_case["service"].datasets["pool-alias"]["preparation_sha256"] = reuse_case["pin"]
    row = frozen_row(reuse_case, feature_set="alpha158")
    assert reuse_case["service"].model_catalog_row(row)["reuse_binding"]["state"] == "UNDETERMINED"
