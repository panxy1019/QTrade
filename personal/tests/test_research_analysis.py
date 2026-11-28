"""Sidecar orchestration tests; fixtures do not certify model or data execution."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from qtrade.research import research_analysis as analysis
from qtrade.research import research_matrix
from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_jobs import write_once
from qtrade.research.workflow import digest

JOB = "1" * 32
RUN = "combinatorial-" + "2" * 32


class CompletedFixture:
    def __init__(self, base):
        self.spool = base / "queue"
        self.output = base / "native"
        self.profile_sha256 = "3" * 64
        self.datasets = {"pool": {"root": str(base / "data"), "wiring_only": False,
                         "id": "pool", "manifest_sha256": "a" * 64,
                         "dataset_contract_sha256": "b" * 64, "acceptance_sha256": "c" * 64}}
        self.frozen_models = {}
        self.result_calls = 0
        self.state = "COMPLETE"
        self.spec = {"dataset_id": "pool", "factor_ids": ["lowvol20"]}
        self.value = {"run_id": RUN, "train_rows": 2, "prediction_rows": 3,
                      "model_ref": "4" * 64}
        root = self.output / JOB
        root.mkdir(parents=True)
        write_once(root / "result.json", self.value)

    def source(self):
        pass

    def result(self, identity, *, secret):
        assert identity == JOB and secret == "test-only"
        if self.state == "FAILED":
            raise ValueError("GENERAL_RESEARCH_RESULT_NOT_COMPLETE")
        self.result_calls += 1
        return {"state": self.state, "spec": copy.deepcopy(self.spec),
                "result": copy.deepcopy(self.value)}

    def job(self, identity, *, secret):
        assert secret == "test-only"
        return {"state": self.state, "spec": copy.deepcopy(self.spec)}

    def dataset(self, identity):
        assert identity == "pool"
        return {"dataset_id": "data-id", "instruments": list(range(4000)),
                "acceptance": {"state": "PASSED", "formal_experiments_allowed": True},
                "quality": {"large_run_allowed": True}}


def install_analyzers(monkeypatch, fixture, *, bad_rows=False, fail_factor=False):
    def diagnostic(root, output, *, dataset_root, require_source_reasons):
        assert root == fixture.output / JOB
        assert dataset_root == Path(fixture.datasets["pool"]["root"])
        assert require_source_reasons is True
        output.mkdir()
        value = {"run_id": RUN, "fit_rows": 200 if bad_rows else 2, "prediction_rows": 3}
        write_once(output / "diagnostics.json", value)
        return value

    def factor(*, run_root, expected_result_sha256, expected_run_id, output_root):
        assert run_root == fixture.output / JOB and expected_run_id == RUN
        assert expected_result_sha256 == file_hash(run_root / "result.json")
        if fail_factor:
            raise ValueError("FACTOR_ANALYSIS_TEST_FAILURE")
        output_root.mkdir()
        value = {"source_run_id": RUN, "ordered_factor_ids": ["lowvol20"]}
        write_once(output_root / "factor-analysis.json", value)
        return value

    monkeypatch.setattr(analysis, "_analyzers", lambda: (diagnostic, factor))


def test_job_analysis_binds_original_and_never_writes_native(tmp_path, monkeypatch):
    service = CompletedFixture(tmp_path)
    install_analyzers(monkeypatch, service)
    original = (service.output / JOB / "result.json").read_bytes()
    target = tmp_path / "sidecars" / JOB
    report = analysis.analyze_job(service, JOB, target, secret="test-only")
    assert report["state"] == "COMPLETE_RESEARCH_ANALYSIS" and service.result_calls == 2
    assert report["model_fit_performed"] is report["portfolio_replay_performed"] is False
    assert report["prediction_rows"] == 3 and report["fit_rows"] == 2
    assert (service.output / JOB / "result.json").read_bytes() == original
    assert len(list((service.output / JOB).iterdir())) == 1
    assert (target / "analysis.json").exists()
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        analysis.analyze_job(service, JOB, target, secret="test-only")


@pytest.mark.parametrize("bad_rows,fail_factor", [(True, False), (False, True)])
def test_failed_analysis_retains_partial_reports_and_null_failure(tmp_path, monkeypatch,
                                                                bad_rows, fail_factor):
    service = CompletedFixture(tmp_path)
    install_analyzers(monkeypatch, service, bad_rows=bad_rows, fail_factor=fail_factor)
    target = tmp_path / "failed"
    with pytest.raises(ValueError):
        analysis.analyze_job(service, JOB, target, secret="test-only")
    failure = analysis.read_json(target / "analysis-failure.json")
    assert failure["metrics"] is None and failure["automatic_retry"] is False
    assert failure["source_run_id"] == RUN
    assert (target / "eligibility/diagnostics.json").exists()
    assert not (target / "analysis.json").exists()
    assert service.state == "COMPLETE" and service.value["prediction_rows"] == 3


@pytest.mark.parametrize("where", ["native", "queue", "data"])
def test_analysis_refuses_output_inside_protected_storage(tmp_path, monkeypatch, where):
    service = CompletedFixture(tmp_path)
    install_analyzers(monkeypatch, service)
    output = tmp_path / where / "must-not-create"
    with pytest.raises(ValueError, match="DISJOINT_OUTPUT"):
        analysis.analyze_job(service, JOB, output, secret="test-only")
    assert not output.exists()


def test_failed_native_never_creates_an_analysis(tmp_path):
    service = CompletedFixture(tmp_path)
    service.state = "FAILED"
    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="RESULT_NOT_COMPLETE"):
        analysis.analyze_job(service, JOB, output, secret="test-only")
    assert not output.exists()


@pytest.mark.parametrize("kind", ["source", "data", "archive", "model", "external_model"])
def test_retained_roots_rejected_before_first_binding_write(tmp_path, kind):
    service = CompletedFixture(tmp_path)
    old = tmp_path / "retained"
    old.mkdir()
    if kind == "source":
        (old / "pyproject.toml").touch()
        (old / "src/qtrade").mkdir(parents=True)
    elif kind == "data":
        (old / "contract.json").touch()
        (old / "manifest.json").touch()
    elif kind == "archive":
        (old / "attempt.json").touch()
        (old / "spec.json").touch()
    elif kind == "model":
        (old / "frozen.json").touch()
    else:
        service.frozen_models["external"] = {"root": str(old)}
    before = sorted(path.relative_to(old).as_posix() for path in old.rglob("*"))
    with pytest.raises(ValueError, match="RETAINED_INPUT_ROOT|DISJOINT_OUTPUT"):
        analysis.analyze_job(service, JOB, old / "never-create", secret="test-only")
    assert before == sorted(path.relative_to(old).as_posix() for path in old.rglob("*"))


def formal_plan(service, root):
    root.mkdir()
    document = json.loads((Path(__file__).resolve().parents[1]
        / "plans/research/2026-10-30-dynamic4000-baseline-v2.json").read_bytes())
    return {"schema_version": research_matrix.SCHEMA, "plan_id": "fixed-plan",
            "profile_sha256": service.profile_sha256,
            "controller_sha256": file_hash(Path(research_matrix.__file__)),
            "dataset": {key: service.datasets["pool"][key] for key in (
                "id", "manifest_sha256", "dataset_contract_sha256", "acceptance_sha256")},
            "dataset_id": "data-id", "matrix": document,
            "expected_base_portfolios": document["expected_base_portfolios"],
            "tasks": research_matrix.matrix_tasks(document, "pool")}


def test_formal_matrix_requires_terminal_native_before_any_analysis(tmp_path):
    service = CompletedFixture(tmp_path)
    service.state = "QUEUED"
    root = tmp_path / "controller"
    plan = formal_plan(service, root)
    write_once(root / "plan.json", plan)
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="NATIVE_MATRIX_NOT_TERMINAL"):
        analysis.analyze_matrix(service, root, file_hash(root / "plan.json"), output,
                                secret="test-only")
    assert not output.exists()


@pytest.mark.parametrize("mutation", ["different_dataset", "empty_tasks", "removed_task",
                                     "different_acceptance"])
def test_formal_analysis_refuses_substituted_or_incomplete_tasks(tmp_path, mutation):
    service = CompletedFixture(tmp_path)
    root = tmp_path / "controller"
    plan = formal_plan(service, root)
    if mutation == "different_dataset":
        plan["tasks"][0]["spec"]["dataset_id"] = "wiring10"
    elif mutation == "empty_tasks":
        plan["tasks"] = []
    elif mutation == "removed_task":
        plan["tasks"].pop()
    else:
        plan["dataset"]["acceptance_sha256"] = "d" * 64
    write_once(root / "plan.json", plan)
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="PLAN_TASKS_DIFFER|PLAN_DATASET_PINS"):
        analysis.analyze_matrix(service, root, file_hash(root / "plan.json"), output,
                                secret="test-only")
    assert not output.exists()


@pytest.mark.parametrize("field,value", [("wiring_only", True), ("dataset_id", "wrong"),
                                        ("acceptance_sha256", "d" * 64)])
def test_actual_native_archive_must_match_formal_accepted_data(tmp_path, monkeypatch,
                                                             field, value):
    service = CompletedFixture(tmp_path)
    root = tmp_path / "controller"
    plan = formal_plan(service, root)
    service.spec = plan["tasks"][0]["spec"]
    archive_spec = {"wiring_only": False, "dataset_id": "data-id",
                    "dataset_contract_sha256": "b" * 64, "acceptance_sha256": "c" * 64}
    archive_spec[field] = value
    from qtrade.research.workflow import digest

    identity = digest({"plan_id": plan["plan_id"], "case": plan["tasks"][0]["name"]})[:32]
    archive = service.output / identity
    archive.mkdir()
    write_once(archive / "spec.json", archive_spec)
    monkeypatch.setattr(service, "result", lambda *args, **kwargs: {
        "result": {**service.value, "wiring_only": False}})
    write_once(root / "plan.json", plan)
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="ACTUAL_ARCHIVE_DATASET_BINDING"):
        analysis.analyze_matrix(service, root, file_hash(root / "plan.json"), output,
                                secret="test-only")
    assert not output.exists()


def terminal_matrix_fixture(tmp_path, monkeypatch):
    """Terminal orchestration fixture; no actual 4000-data certification is claimed."""
    service = CompletedFixture(tmp_path)
    root = tmp_path / "controller"
    plan = formal_plan(service, root)
    checked, parents = {}, {}
    for task in plan["tasks"]:
        identity = digest({"plan_id": plan["plan_id"], "case": task["name"]})[:32]
        spec = copy.deepcopy(task["spec"])
        model = digest({"fixture_model": task["name"]})
        if task["parent"] is not None:
            spec["frozen_model_id"] = parents[task["parent"]]
            model = spec["frozen_model_id"]
        parents[task["name"]] = model
        result = {**service.value, "run_id": "combinatorial-" + identity,
                  "wiring_only": False, "model_ref": model}
        checked[identity] = {"job_id": identity, "state": "COMPLETE", "spec": spec,
                             "profile_sha256": service.profile_sha256,
                             "status": {"result_sha256": digest(result)}, "result": result}
        archive = service.output / identity
        archive.mkdir()
        write_once(archive / "result.json", result)
        write_once(archive / "spec.json", {"wiring_only": False, "dataset_id": "data-id",
            "dataset_contract_sha256": "b" * 64, "acceptance_sha256": "c" * 64})

    def completed(identity, *, secret):
        assert secret == "test-only"
        return copy.deepcopy(checked[identity])

    monkeypatch.setattr(service, "job", completed)
    monkeypatch.setattr(service, "result", completed)
    write_once(root / "plan.json", plan)
    return service, root, checked


@pytest.mark.parametrize("stored_state", ["COMPLETE_RESEARCH_ANALYSIS", "FAILED", "missing",
                                         "corrupt"])
def test_configured_matrix_reuses_verified_seals_and_never_falls_back_to_recompute(
    tmp_path, monkeypatch, stored_state,
):
    from qtrade.research import general_research_analysis as store
    from qtrade.research.general_research_jobs import ANALYSIS_ROOT_ENV

    service, root, checked = terminal_matrix_fixture(tmp_path, monkeypatch)
    store_root = tmp_path / "sealed-analysis"
    monkeypatch.setenv(ANALYSIS_ROOT_ENV, str(store_root))
    calls, references = [], {}

    def forbidden(*args, **kwargs):
        pytest.fail("configured matrix must reuse existing analysis without recomputing")

    def verified(instance, actual, configured, *, secret):
        assert instance is service and actual == checked[actual["job_id"]]
        assert configured == store_root and secret == "test-only"
        calls.append(actual["job_id"])
        if stored_state == "missing":
            return None
        if stored_state == "corrupt":
            raise ValueError("GENERAL_ANALYSIS_RECEIPT_BINDING")
        value = {"state": stored_state, "job_id": actual["job_id"],
                 "source_run_id": actual["result"]["run_id"],
                 "profile_sha256": service.profile_sha256,
                 "analysis_id": "d" * 64 if stored_state != "FAILED" else None,
                 "analysis_file_sha256": "e" * 64 if stored_state != "FAILED" else None,
                 "receipt_sha256": "f" * 64, "error_code": None,
                 "native_queue_result_sha256": digest(actual["result"]),
                 "native_result_file_sha256": file_hash(
                     service.output / actual["job_id"] / "result.json"), "reports": {}}
        references[actual["job_id"]] = value
        return value

    monkeypatch.setattr(analysis, "analyze_job", forbidden)
    monkeypatch.setattr(store, "verified_analysis_reference", verified)
    native = analysis._archive_snapshot(service.output)
    output = tmp_path / "matrix-analysis"
    value = analysis.analyze_matrix(service, root, file_hash(root / "plan.json"), output,
                                    secret="test-only")
    assert set(calls) == set(checked) and len(calls) == len(checked)
    assert analysis._archive_snapshot(service.output) == native
    assert [path.name for path in output.iterdir()] == ["matrix-analysis.json"]
    assert value["native_tasks_submitted"] is value["native_tasks_replayed"] is False
    assert value["rank"] is None
    if stored_state == "COMPLETE_RESEARCH_ANALYSIS":
        assert value["state"] == "COMPLETE"
        assert all(row["analysis_reference"] == references[row["job_id"]]
                   and row["analysis_file_sha256"] == "e" * 64 for row in value["tasks"])
    else:
        assert value["state"] == "FINISHED_WITH_FAILURES"
        assert all(row["state"] == "FAILED_ANALYSIS" and row["metrics"] is row["rank"] is None
                   for row in value["tasks"])
        if stored_state == "FAILED":
            assert all(row["analysis_reference"] == references[row["job_id"]]
                       for row in value["tasks"])


def test_unconfigured_matrix_preserves_original_analysis_path(tmp_path, monkeypatch):
    from qtrade.research import general_research_analysis as store
    from qtrade.research.general_research_jobs import ANALYSIS_ROOT_ENV

    service, root, checked = terminal_matrix_fixture(tmp_path, monkeypatch)
    monkeypatch.delenv(ANALYSIS_ROOT_ENV, raising=False)
    calls = []

    def original(instance, identity, target, *, secret):
        assert instance is service and secret == "test-only"
        calls.append(identity)
        target.mkdir()
        write_once(target / "analysis.json", {"unit_test_only": True})
        return {"state": "COMPLETE_RESEARCH_ANALYSIS"}

    def forbidden(*args, **kwargs):
        pytest.fail("unconfigured analysis keeps the original sidecar path")

    monkeypatch.setattr(analysis, "analyze_job", original)
    monkeypatch.setattr(store, "verified_analysis_reference", forbidden)
    output = tmp_path / "matrix-analysis"
    value = analysis.analyze_matrix(service, root, file_hash(root / "plan.json"), output,
                                    secret="test-only")
    assert set(calls) == set(checked) and len(calls) == len(checked)
    assert value["state"] == "COMPLETE"
    assert all("analysis_reference" not in row for row in value["tasks"])


def test_matrix_output_cannot_be_created_inside_configured_sealed_store(tmp_path, monkeypatch):
    from qtrade.research.general_research_jobs import ANALYSIS_ROOT_ENV

    service, root, _ = terminal_matrix_fixture(tmp_path, monkeypatch)
    store = tmp_path / "sealed-analysis"
    monkeypatch.setenv(ANALYSIS_ROOT_ENV, str(store))
    output = store / "must-not-create"
    with pytest.raises(ValueError, match="DISJOINT_OUTPUT"):
        analysis.analyze_matrix(service, root, file_hash(root / "plan.json"), output,
                                secret="test-only")
    assert not store.exists()
