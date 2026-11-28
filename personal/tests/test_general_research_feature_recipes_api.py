"""HTTP admission/projection software proofs, never native fit or market evidence."""

# ruff: noqa: F811 -- imported pytest fixture is injected by parameter name.
from __future__ import annotations

import copy
import json

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_general_research_jobs import SECRET, general_case  # noqa: F401
from test_general_research_reuse_catalog import alpha_metadata_fixture

from qtrade.api import general_research as api
from qtrade.api import research_workflow as auth
from qtrade.research import general_research_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_features import prepared_binding
from qtrade.research.qlib_core import features, processor_registry, runner
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal


def test_catalog_parent_evidence_shares_full_checks_only_within_one_response(
    recipe_case, monkeypatch,
):
    from qtrade.research import general_research_features as feature_api

    _, body, receipt, root, _ = recipe_case
    original = feature_api._parent
    calls = []

    def counted(*args, **kwargs):
        calls.append((args[2], kwargs["index"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(feature_api, "_parent", counted)
    expected = feature_api.prepared_binding(root, receipt, body["spec"])
    calls.clear()
    evidence = feature_api.CatalogParentEvidence()
    feature_api.availability(root, receipt, parent_evidence=evidence)
    for _ in range(5):
        assert feature_api.prepared_binding(root, receipt, body["spec"],
                                            parent_evidence=evidence) == expected
    evidence.finish()
    assert calls == [("native9", True), ("alpha158", True)]
    fresh = feature_api.CatalogParentEvidence()
    feature_api.prepared_binding(root, receipt, body["spec"], parent_evidence=fresh)
    fresh.finish()
    assert len(calls) == 4
    # Admission retains the original, uncached full physical/grid checks.
    feature_api.prepared_binding(root, receipt, body["spec"])
    feature_api.prepared_binding(root, receipt, body["spec"])
    assert len(calls) == 8


def test_catalog_final_hash_detects_same_size_mutation(recipe_case):
    from qtrade.research import general_research_features as feature_api

    _, body, receipt, root, _ = recipe_case
    evidence = feature_api.CatalogParentEvidence()
    feature_api.prepared_binding(root, receipt, body["spec"], parent_evidence=evidence)
    path = root / "features/native9.parquet"
    changed = bytearray(path.read_bytes())
    changed[-5] ^= 1
    path.write_bytes(changed)
    with pytest.raises(ValueError, match="CATALOG_PARENT_CHANGED"):
        evidence.finish()
    with pytest.raises(ValueError, match="PARENT_TABLE_CHANGED"):
        feature_api.prepared_binding(root, receipt, body["spec"],
                                    parent_evidence=feature_api.CatalogParentEvidence())


def test_catalog_does_not_emit_a_report_if_final_evidence_fails(recipe_case, monkeypatch):
    from qtrade.research import general_research_features as feature_api

    service, _, _, _, _ = recipe_case

    def fail(self):
        raise ValueError("PARENT_CHANGED_AT_FINAL_CHECK")

    monkeypatch.setattr(feature_api.CatalogParentEvidence, "finish", fail)
    with pytest.raises(ValueError, match="PARENT_CHANGED_AT_FINAL_CHECK"):
        service.catalog()


@pytest.fixture
def recipe_case(general_case, monkeypatch):
    service, profile, body, evidence, adapter = general_case
    root = service.datasets["pool"]["preparation_root"]
    from pathlib import Path

    root = Path(root)
    definitions = {"native9": features.descriptor("native9"), "alpha158": alpha_metadata_fixture()}
    # This API-only descriptor is internally consistent and column-distinct.
    # It is never passed off as the runtime-pinned official Alpha158 formulas.
    alpha = definitions["alpha158"]
    alpha["expressions"] = [f"$close/Ref($close,{i + 1})" for i in range(158)]
    alpha["native_expressions_before_field_alias"] = list(alpha["expressions"])
    alpha["required_fields"] = ["close"]
    alpha_body = {
        key: value
        for key, value in alpha.items()
        if key not in {"feature_refs", "factor_refs", "feature_version"}
    }
    alpha["feature_version"] = digest(alpha_body)
    alpha["factor_refs"] = [
        {
            "factor_id": "qtrade.qlib-core.alpha158." + name,
            "factor_version": alpha["feature_version"],
            "definition_sha256": digest(
                {"definition": alpha_body, "name": name, "expression": expression}
            ),
        }
        for name, expression in zip(alpha["factor_ids"], alpha["expressions"], strict=True)
    ]
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(evidence["sessions"]), ["SH600000"]], names=["datetime", "instrument"]
    )
    pins = {}
    for parent, definition in definitions.items():
        name = "features/" + parent + ".parquet"
        path = root / name
        path.parent.mkdir(exist_ok=True)
        # Values and the Alpha descriptor are synthetic API fixtures, not evaluated Alpha158.
        pd.DataFrame(
            {column: [float(i)] * len(index) for i, column in enumerate(definition["factor_ids"])},
            index=index,
        ).to_parquet(path)
        definition["path"] = name
        pins[name] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
    prepared = {
        "feature_sets": definitions,
        "files": pins,
        "scope": {
            "instruments": evidence["instruments"],
            "decision_sessions": evidence["sessions"],
        },
        "segments": {row["name"]: [row["start"], row["end"]] for row in body["spec"]["segments"]},
    }
    monkeypatch.setattr(
        jobs.GeneralResearch,
        "preparation",
        lambda self, alias, *, verify_files: copy.deepcopy(prepared),
    )
    adapter.catalog = runner.catalog
    adapter.validate_selection = runner.validate_selection
    adapter.execute_job = lambda **kwargs: pytest.fail("API must not execute a model")
    recipe = [
        {"set": "native9", "name": "momentum20"},
        {"set": "alpha158", "name": "KMID"},
        {"set": "native9", "name": "lowvol20"},
    ]
    body["spec"].update(
        feature_set_id="composed_v1",
        feature_recipe=recipe,
        factor_ids=[row["set"] + "." + row["name"] for row in recipe],
        policy_ids=["topk_dropout"],
    )
    monkeypatch.setattr(api, "service", lambda: (service, SECRET))
    monkeypatch.setattr(auth, "actor", lambda request: "unit-test")
    monkeypatch.setattr(api.archive, "configured", lambda: False)
    monkeypatch.setenv("QTRADE_GENERAL_RESEARCH_PROFILE", "unit-test-only")
    monkeypatch.setenv("QTRADE_RESEARCH_ORIGIN", "https://unit-test.invalid")
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    with TestClient(app, base_url="https://unit-test.invalid") as client:
        client.headers["origin"] = "https://unit-test.invalid"
        yield service, body, prepared, root, client


def post(case):
    service, body, _, _, client = case
    body["catalog_sha256"] = service.catalog()["catalog_sha256"]
    return client.post("/api/research/general/jobs", json=body)


def test_actual_http_catalog_and_ordered_mixed_admission(recipe_case):
    service, body, _, root, client = recipe_case
    catalog = client.get("/api/research/general").json()
    assert len(catalog["algorithms"]["feature_registry"]["alpha158_fields"]) == 158
    assert len(catalog["algorithms"]["feature_registry"]["themes"]) == 8
    assert catalog["algorithms"]["processor_registry"]["default_recipe_id"] == "zscore_train_v1"
    assert (catalog["algorithms"]["label_options"][0]["selection_mode"]
            == "PINNED_PREPARATION_PASSTHROUGH")
    assert [row["id"] for row in catalog["algorithms"]["label_options"]] == [
        "hfq_next_close_v1", "hfq_close_5session_v1",
    ]
    assert all(row["selectable"] is True for row in catalog["algorithms"]["label_options"])
    assert str(root) not in json.dumps(catalog)
    assert catalog["datasets"][0]["feature_recipe_availability"]["ready_sets"] == [
        "native9",
        "alpha158",
    ]
    # HTTP numeric spelling and the nested catalog pin have the same canonical body.
    assert catalog["catalog_sha256"] == digest(
        {
            key: value
            for key, value in catalog.items()
            if key not in {"catalog_sha256", "evidence_sha256"}
        }
    )
    service.selection(body["spec"])
    response = post(recipe_case)
    assert response.status_code == 202, response.text
    assert response.json()["spec"]["feature_recipe"] == body["spec"]["feature_recipe"]
    request = service.request(body["job_id"], SECRET)
    assert request["selection"]["factor_ids"] == body["spec"]["factor_ids"]
    assert "processor_recipe_id" not in request["selection"]
    assert not (root / "features/composed_v1.parquet").exists()
    assert client.get("/api/research/general/jobs/" + body["job_id"] + "/result").status_code == 409


@pytest.mark.parametrize(
    "parent,names",
    [
        ("native9", ["lowvol20", "momentum20"]),
        ("alpha158", ["KMID"]),
    ],
)
def test_http_subsets_and_robust_processor_are_explicit(recipe_case, parent, names):
    service, body, _, _, _ = recipe_case
    body["spec"].update(
        feature_recipe=[{"set": parent, "name": name} for name in names],
        factor_ids=[parent + "." + name for name in names],
        processor_recipe_id=processor_registry.ROBUST,
    )
    response = post(recipe_case)
    assert response.status_code == 202, response.text
    assert (
        service.request(body["job_id"], SECRET)["selection"]["processor_recipe_id"]
        == processor_registry.ROBUST
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda spec: spec["factor_ids"].reverse(),
        lambda spec: spec["feature_recipe"][0].update(name="unknown"),
        lambda spec: spec["feature_recipe"][0].update(expression="$close"),
        lambda spec: spec.update(factor_ids=["native9.momentum20"] * 3),
        lambda spec: spec.update(processor_recipe_id="arbitrary_processor"),
        lambda spec: spec.update(feature_set_id="native9"),
        lambda spec: spec.update(label_horizon=5),
    ],
)
def test_http_rejects_uncontrolled_or_mismatched_recipes_before_queue(recipe_case, change):
    service, body, _, _, _ = recipe_case
    change(body["spec"])
    assert post(recipe_case).status_code == 422
    assert not service.spool.exists()


@pytest.mark.parametrize("damage", ["missing", "unprepared", "grid"])
def test_actual_parent_dependency_required_not_fictitious_composed_table(recipe_case, damage):
    service, _, receipt, root, client = recipe_case
    if damage == "unprepared":
        del receipt["feature_sets"]["alpha158"]
    elif damage == "missing":
        (root / "features/alpha158.parquet").unlink()
    else:
        path = root / "features/alpha158.parquet"
        table = pd.read_parquet(path).iloc[::-1]
        table.to_parquet(path)
        receipt["files"]["features/alpha158.parquet"] = {
            "bytes": path.stat().st_size,
            "sha256": file_hash(path),
        }
    # Parent admission reads the actual native9/Alpha158 files, not a composed alias.
    assert post(recipe_case).status_code == 422
    assert not service.spool.exists()
    if damage != "grid":
        availability = client.get("/api/research/general").json()["datasets"][0][
            "feature_recipe_availability"
        ]
        assert availability["ready_sets"] == ["native9"]


def test_result_download_projection_preserves_new_recipe_metadata_without_execution(recipe_case):
    service, body, receipt, root, client = recipe_case
    body["spec"]["processor_recipe_id"] = processor_registry.ROBUST
    assert post(recipe_case).status_code == 202
    definition, binding = prepared_binding(root, receipt, body["spec"])
    result = {
        "run_id": "software-projection-only",
        "state": "COMPLETE_RESEARCH_ONLY",
        "portfolio_runs": [],
        "diagnostics": {},
        "feature_recipe": definition["feature_recipe"],
        "feature_recipe_version": definition["feature_version"],
        "feature_binding": binding,
        "processor_recipe_id": processor_registry.ROBUST,
        "processor_recipe": processor_registry.descriptor(processor_registry.ROBUST),
    }
    # Seal an explicit software result; no worker, fitting, native run or model publication occurs.
    identity = body["job_id"]
    output = service.output / identity
    output.mkdir(parents=True)
    (output / "native.json").write_text(json.dumps(result))
    queue = service.spool / identity
    (queue / "queue-result.json").write_text(json.dumps(result))
    request = service.request(identity, SECRET)
    (queue / "terminal.json").write_text(
        json.dumps(
            seal(
                {
                    "job_id": identity,
                    "request_sha256": digest(request),
                    "state": "COMPLETE",
                    "result_sha256": digest(result),
                    "algorithm_run_id": result["run_id"],
                },
                SECRET,
            )
        )
    )
    reply = client.get("/api/research/general/jobs/" + identity + "/result")
    assert reply.status_code == 200, reply.text
    projected = reply.json()["result"]
    assert projected["feature_binding"] == binding
    assert projected["feature_recipe"] == body["spec"]["feature_recipe"]
    assert projected["processor_recipe_id"] == processor_registry.ROBUST
    assert projected["processor_recipe"]["normalizer"] == "RobustZScoreNorm"
    assert {
        "feature_recipe",
        "feature_recipe_version",
        "feature_binding",
        "processor_recipe_id",
        "processor_recipe",
    } <= set(jobs.PUBLIC_RESULT_FIELDS)


def test_cash_authority_failure_quarantines_only_new_turnover_policy(recipe_case, monkeypatch):
    service, body, *_ = recipe_case
    catalog = service.catalog()
    assert "turnover_target_10pct" not in catalog["algorithms"]["policy_ids"]
    assert catalog["algorithms"]["unavailable_policies"] == [
        {
            "id": "turnover_target_10pct",
            "state": "QUARANTINED",
            "reason": "NATIVE_CASH_AUTHORITY_VIOLATION",
        }
    ]

    def forbidden(*args, **kwargs):
        pytest.fail("QUARANTINED_POLICY_MUST_FAIL_BEFORE_DATA_ADMISSION")

    monkeypatch.setattr(service, "dataset", forbidden)
    with pytest.raises(ValueError, match="POLICY_QUARANTINED_NATIVE_CASH_AUTHORITY"):
        service.selection({**body["spec"], "policy_ids": ["turnover_target_10pct"]})


def test_public_parent_is_available_for_composition_without_becoming_a_direct_set(recipe_case):
    from qtrade.research.qlib_core import public_feature_bridge

    service, _, prepared, root, _ = recipe_case
    definition = public_feature_bridge.descriptor()
    reference = pd.read_parquet(root / "features/native9.parquet")
    path = root / "features/public10.parquet"
    pd.DataFrame(1.0, index=reference.index, columns=definition["factor_ids"]).to_parquet(path)
    prepared["feature_sets"]["public10"] = {**definition, "path": "features/public10.parquet"}
    prepared["files"]["features/public10.parquet"] = {
        "bytes": path.stat().st_size,
        "sha256": file_hash(path),
    }
    catalog = service.catalog()
    row = catalog["datasets"][0]
    assert "public10" in row["feature_recipe_availability"]["ready_sets"]
    assert "composed_v1" in row["feature_set_ids"]
    assert "public10" not in row["feature_set_ids"]
    assert set(row["feature_set_ids"]) <= {x["id"] for x in catalog["algorithms"]["feature_sets"]}
