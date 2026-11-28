"""Controller software tests only; no fixture certifies a real4000 experiment."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from qtrade.research import research_matrix as matrix
from qtrade.research.data_versions import file_hash

BASELINE = Path(__file__).resolve().parents[1] / (
    "plans/research/2026-10-30-dynamic4000-baseline-v2.json")
SECRET = "unit-test-controller-key-no-production-value" * 2


class QueueFixture:
    """Deterministic queue fixture. Never used in any run or completion report."""

    def __init__(self):
        self.profile_sha256 = "a" * 64
        self.profile = {"source_revision": "b" * 40, "runtime_source_sha256": "c" * 64}
        self.spool = Path(__file__).resolve().parents[1] / "fixture-queue-never-created"
        self.output = Path(__file__).resolve().parents[1] / "fixture-output-never-created"
        self.datasets = {"pool": {
            "id": "pool", "wiring_only": False, "manifest_sha256": "d" * 64,
            "dataset_contract_sha256": "e" * 64, "acceptance_sha256": "f" * 64,
            "root": str(Path(__file__).resolve().parents[1] / "fixture-data-never-created"),
        }}
        self.data = {"instruments": list(range(4000)), "dataset_id": "actual-dataset",
                     "acceptance": {"state": "PASSED", "formal_experiments_allowed": True},
                     "quality": {"large_run_allowed": True},
                     "sessions": ["2020-01-02", "2024-12-31", "2025-01-02", "2025-12-31",
                                  "2026-01-05", "2026-10-29"]}
        self.requests = {}
        self.states = {}
        self.catalog_calls = 0
        self.submission_ids = []

    def source(self):
        pass

    def dataset(self, identity):
        assert identity == "pool"
        return self.data

    def catalog(self):
        self.catalog_calls += 1
        return {"catalog_sha256": str(self.catalog_calls).zfill(64)}

    def submit(self, body, *, actor, secret):
        assert secret == SECRET
        identity = body["job_id"]
        if identity in self.requests:
            assert self.requests[identity] == (body, actor)
        else:
            self.requests[identity] = copy.deepcopy((body, actor))
            self.states[identity] = "QUEUED"
        self.submission_ids.append(identity)

    def job(self, identity, *, secret):
        assert secret == SECRET
        return {"state": self.states[identity], "status": {"fixture": True}}

    def result(self, identity, *, secret):
        assert secret == SECRET
        spec = self.requests[identity][0]["spec"]
        portfolios = [{"segment": segment, "policy_id": policy, "state": "COMPLETE_RESEARCH_ONLY"}
                      for segment in spec["portfolio_segments"] for policy in spec["policy_ids"]]
        return {"result": {"run_id": "fixture-run-" + identity, "model_ref": "1" * 64,
                           "train_rows": 2, "prediction_rows": 3,
                           "portfolio_runs": portfolios, "wiring_only": False}}

    def comparison(self, *, secret):
        assert secret == SECRET
        return {"groups": [{"group_id": "fixture", "rows": [
            *[{"job_id": identity} for identity in self.requests],
            {"job_id": "unrelated-web-job"}]}],
                "excluded": [{"job_id": "unrelated-failed-job", "metrics": None}]}


def test_declared_matrix_has34_base_cells11_fits2_no_fit_cost_jobs():
    tasks = matrix.matrix_tasks(json.loads(BASELINE.read_bytes()), "pool")
    fits = [row for row in tasks if row["kind"] == "BASE"]
    costs = [row for row in tasks if row["kind"] == "COST"]
    assert len(fits) == 11 and len(costs) == 2
    assert sum(len(row["spec"]["policy_ids"]) * len(row["spec"]["portfolio_segments"])
               for row in fits) == 34
    assert all(row["spec"]["model_mode"] == "REUSE_FROZEN" for row in costs)
    assert {row["parent"] for row in costs} == {"all9-ridge"}
    assert tasks[0]["spec"]["factor_ids"] == (
        json.loads(BASELINE.read_bytes())["factor_sets"]["all9"])
    assert all(type(value) is str for task in tasks for value in task["spec"]["costs"].values())


@pytest.mark.parametrize("failure", ["wiring", "too_few", "no_acceptance", "no_quality"])
def test_formal_plan_rejects_unaccepted_or_wiring_before_creating_output(tmp_path, failure):
    service = QueueFixture()
    if failure == "wiring":
        service.datasets["pool"]["wiring_only"] = True
    elif failure == "too_few":
        service.data["instruments"].pop()
    elif failure == "no_acceptance":
        service.data["acceptance"]["formal_experiments_allowed"] = False
    else:
        service.data["quality"]["large_run_allowed"] = False
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="WIRING_IS_NOT_FORMAL_4000|FULL_DATA_ACCEPTANCE_REQUIRED"):
        matrix.prepare_plan(service, BASELINE, "pool", output)
    assert not output.exists() and not service.requests


def test_continuation_keeps_original_ids_catalog_claims_and_no_fit_dependencies(tmp_path):
    service = QueueFixture()
    root = tmp_path / "plan"
    prepared = matrix.prepare_plan(service, BASELINE, "pool", root)

    def advance():
        return matrix.advance(service, root, prepared["plan_sha256"],
                              secret=SECRET, actor="fixture")

    first = advance()
    assert len(service.requests) == 11 and service.catalog_calls == 11
    assert [row["state"] for row in first["tasks"]].count("WAITING_PARENT") == 2
    original_ids = set(service.requests)
    for identity in original_ids:
        service.states[identity] = "CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED"
    second = advance()
    assert set(service.requests) == original_ids and service.catalog_calls == 11
    assert second["state"] == "RUNNING"
    for identity in original_ids:
        service.states[identity] = "COMPLETE"
    third = advance()
    assert len(service.requests) == 13
    costs = [body["spec"] for identity, (body, _) in service.requests.items()
             if identity not in original_ids]
    assert all(spec["frozen_model_id"] == "1" * 64
               and spec["model_mode"] == "REUSE_FROZEN" for spec in costs)
    for identity in service.requests:
        service.states[identity] = "COMPLETE"
    final = advance()
    assert final["state"] == "COMPLETE" and final["rank"] is None
    assert final["completed_native_portfolios"] == 36
    assert len(final["comparison"]["groups"][0]["rows"]) == 13
    assert final["comparison"]["excluded"] == []
    assert third["state"] == "RUNNING"
    assert len(set(service.requests)) == 13 and service.catalog_calls == 13


def test_failed_parent_preserves_failure_and_costs_null_not_fit(tmp_path):
    service = QueueFixture()
    root = tmp_path / "plan"
    prepared = matrix.prepare_plan(service, BASELINE, "pool", root)
    matrix.advance(service, root, prepared["plan_sha256"], secret=SECRET, actor="fixture")
    for identity in service.requests:
        service.states[identity] = "FAILED"
    result = matrix.advance(service, root, prepared["plan_sha256"], secret=SECRET, actor="fixture")
    blocked = [row for row in result["tasks"] if row["state"] == "BLOCKED_PARENT_FAILURE"]
    assert result["state"] == "FINISHED_WITH_FAILURES"
    assert len(blocked) == 2 and all(row["metrics"] is None for row in blocked)
    assert len(service.requests) == 11


def test_plan_tamper_and_wrong_actor_do_not_create_new_jobs(tmp_path):
    service = QueueFixture()
    root = tmp_path / "plan"
    prepared = matrix.prepare_plan(service, BASELINE, "pool", root)
    matrix.advance(service, root, prepared["plan_sha256"], secret=SECRET, actor="fixture")
    with pytest.raises(ValueError, match="INTENT_CHANGED"):
        matrix.advance(service, root, prepared["plan_sha256"], secret=SECRET, actor="different")
    (root / "plan.json").write_bytes((root / "plan.json").read_bytes() + b" ")
    assert file_hash(root / "plan.json") != prepared["plan_sha256"]
    with pytest.raises(ValueError, match="PLAN_CHANGED"):
        matrix.advance(service, root, prepared["plan_sha256"], secret=SECRET, actor="fixture")
    assert len(service.requests) == 11


def test_controller_cannot_write_inside_data_or_research_output(tmp_path):
    service = QueueFixture()
    service.datasets["pool"]["root"] = str(tmp_path / "immutable-data")
    with pytest.raises(ValueError, match="DISJOINT_CONTROLLER_STORAGE"):
        matrix.prepare_plan(service, BASELINE, "pool", tmp_path / "immutable-data" / "controller")
    assert not (tmp_path / "immutable-data").exists()


@pytest.mark.parametrize("field,value", [
    ("models", ["unimplemented-model"]),
    ("policies", ["synthetic-execution-policy"]),
    ("factors", ["factor-with-no-computation"]),
])
def test_native_selection_validation_precedes_formal_plan_creation(tmp_path, field, value):
    service = QueueFixture()
    document = json.loads(BASELINE.read_bytes())
    if field == "factors":
        document["factor_sets"]["all9"] = value
    elif field == "models":
        document["models"] = [value[0] if model == "ridge" else model
                              for model in document["models"]]
        for block in document["matrix"]:
            block["models"] = [value[0] if model == "ridge" else model
                               for model in block["models"]]
        document["cost_sensitivity"]["model"] = value[0]
    else:
        document["policies"] = [value[0] if policy == "topk_dropout" else policy
                                for policy in document["policies"]]
        for block in document["matrix"]:
            block["policies"] = [value[0] if policy == "topk_dropout" else policy
                                 for policy in block["policies"]]
        document["cost_sensitivity"]["policy"] = value[0]
    source = tmp_path / "invalid-matrix.json"
    source.write_text(json.dumps(document), encoding="utf-8")
    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="COMBINATORIAL_"):
        matrix.prepare_plan(service, source, "pool", output)
    assert not output.exists() and not service.requests


def test_catalog_race_preserves_stale_intent_and_same_job_without_replay(tmp_path, monkeypatch):
    service = QueueFixture()
    submit = service.submit
    calls = []

    def moved(body, *, actor, secret):
        calls.append(copy.deepcopy(body))
        if len(calls) == 1:
            raise ValueError("GENERAL_RESEARCH_STALE_CATALOG")
        return submit(body, actor=actor, secret=secret)

    monkeypatch.setattr(service, "submit", moved)
    root = tmp_path / "plan"
    prepared = matrix.prepare_plan(service, BASELINE, "pool", root)
    matrix.advance(service, root, prepared["plan_sha256"], secret=SECRET, actor="fixture")
    assert calls[0]["job_id"] == calls[1]["job_id"]
    assert calls[0]["spec"] == calls[1]["spec"]
    assert calls[0]["catalog_sha256"] != calls[1]["catalog_sha256"]
    assert len(service.requests) == 11
    assert len(list((root / "intents" / calls[0]["job_id"]).glob("*.json"))) == 2
