"""Benchmark-controller software proofs; no fixture certifies a market/native run."""

# ruff: noqa: F811 -- shared queue fixture injected by pytest parameter name.
from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_general_research_jobs import SECRET, general_case  # noqa: F401

from qtrade.research import general_research_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.library_models import configuration
from qtrade.research.qlib_core import benchmark
from qtrade.research.qlib_core.runner import catalog, source_hashes
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal


@pytest.fixture
def case(general_case, tmp_path, monkeypatch):
    service, _, _, evidence, adapter = general_case
    monkeypatch.setenv("QTRADE_GENERAL_RESEARCH_SECRET", SECRET)
    evidence["instruments"] = [f"sh.{600000 + i:06d}" for i in range(4422)]
    algorithms = catalog()
    adapter.catalog = lambda: algorithms
    names = algorithms["feature_sets"][1]["factor_ids"]
    refs = [
        {"factor_id": "software." + name, "factor_version": "a" * 64, "definition_sha256": "b" * 64}
        for name in names
    ]
    native = {"factor_ids": names, "factor_refs": refs, "path": "native9.parquet"}
    alpha = {
        "factor_ids": ["TEST" + str(i) for i in range(158)],
        "factor_refs": refs * 17 + refs[:5],
    }
    prepared = {
        "scope": {
            "id": "full",
            "instruments": evidence["instruments"],
            "decision_sessions": evidence["sessions"],
        },
        "segments": {
            row["name"]: [row["start"], row["end"]] for row in evidence["contract"]["segments"]
        },
        "feature_sets": {"native9": native, "alpha158": alpha, "legacy9": native},
        "files": {
            name: {"sha256": "c" * 64}
            for name in (
                "native9.parquet",
                "inputs/eligibility-labels.parquet",
                "inputs/execution-status.parquet",
            )
        },
        "preparation_id": "d" * 64,
    }
    monkeypatch.setattr(
        jobs.GeneralResearch, "preparation", lambda self, identity, *, verify_files: prepared
    )
    plan_path = tmp_path / "plan.json"
    plan = benchmark.create_plan(
        service, dataset_alias="pool", nonce="unit-m2-20261103", output=plan_path
    )
    return SimpleNamespace(
        service=service,
        plan=plan,
        path=plan_path,
        prepared=prepared,
        adapter=adapter,
        tmp=tmp_path,
        monkeypatch=monkeypatch,
    )


def files(root):
    return {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def complete_fit(case, name="native9-ridge", *, change_identity=None):
    """Artifact-only result software fixture; it never invokes training."""
    task = benchmark._task(case.plan, name)
    benchmark.submit_task(case.service, case.plan, name, actor="unit")
    identity = task["job_id"]
    root = case.service.output / identity
    model = root / "model"
    model.mkdir(parents=True)
    base = case.plan["base"]
    feature = task["spec"]["feature_set_id"]
    model_kind = task["spec"]["model_id"]
    feature_definition = case.prepared["feature_sets"][feature]
    contract = {
        "dataset_id": base["dataset_id"],
        "dataset_contract_sha256": base["dataset_config"]["dataset_contract_sha256"],
        "preparation_sha256": base["dataset_config"]["preparation_sha256"],
        "feature_set_id": feature,
        "factor_ids": feature_definition["factor_ids"],
        "factor_refs": feature_definition["factor_refs"],
        "model_id": model_kind,
        "segments": {row["name"]: [row["start"], row["end"]] for row in base["segments"]},
        "feature_values_sha256": base["native9"]["feature_values_sha256"],
        **base["input_pins"],
        "source_sha256": source_hashes(),
        "processor": "NATIVE_ZSCORE_PURGED_TRAIN_ONLY_ZERO_FILL_FEATURE_NAN_NOT_PRICE",
        "configuration": configuration(model_kind),
    }
    if change_identity:
        contract.update(change_identity)
    frozen_body = {"identity": contract, "files": {}, "unit_test_only": True}
    model_id = digest(frozen_body)
    jobs.write_once(model / "frozen.json", {**frozen_body, "model_id": model_id})
    public = {
        "run_id": "qlib-core-" + identity,
        "state": "COMPLETE_WITH_REJECTIONS",
        "execution_engine": "QLIB_TRAINER_R",
        "execution_backend": "qlib_core",
        "feature_set_id": feature,
        "model_mode": "FIT_NEW",
        "model_ref": model_id,
        "train_rows": 12,
        "prediction_rows": 100,
        "diagnostics": {"unit_test_only": True},
        "recorder_id": "f" * 32,
        "market_benchmarks": {},
        "portfolio_runs": [
            {
                "segment": "valid",
                "policy_id": "topk_dropout",
                "state": "REJECTED",
                "metrics": None,
                "reason": "HELD_MARK_UNAVAILABLE",
            },
            {
                "segment": "test",
                "policy_id": "topk_dropout",
                "state": "COMPLETE_RESEARCH_ONLY",
                "metrics": {"total_return_net": "-0.42"},
                "cash_shares_nav_cost_turnover_reconciled": True,
            },
        ],
    }
    jobs.write_once(root / "result.json", public)
    case.adapter.verify_result = lambda path: jobs.read_json(path / "result.json")
    queue = case.service.spool / identity
    jobs.write_once(queue / "queue-result.json", public)
    request = case.service.request(identity, SECRET)
    jobs.write_once(
        queue / "terminal.json",
        seal(
            {
                "job_id": identity,
                "request_sha256": digest(request),
                "state": "COMPLETE_WITH_REJECTIONS",
                "result_sha256": digest(public),
                "algorithm_run_id": public["run_id"],
                "completed_at": "2026-11-03T00:00:00Z",
            },
            SECRET,
        ),
    )
    registry = case.service.spool / "frozen-models"
    registry.mkdir(exist_ok=True)
    jobs.write_once(
        registry / (model_id + ".json"),
        seal(
            {
                "id": model_id,
                "root": str(model),
                "frozen_sha256": file_hash(model / "frozen.json"),
                "job_id": identity,
                "profile_sha256": case.service.profile_sha256,
            },
            SECRET,
        ),
    )
    return model_id


def test_plan_declares_ten_fits_one_manual_reuse_and_32_slots_create_only(case):
    plan = case.plan
    assert len(plan["tasks"]) == 11
    assert len({row["job_id"] for row in plan["tasks"][:-1]}) == 10
    assert all(row["spec"]["model_mode"] == "FIT_NEW" for row in plan["tasks"][:-1])
    assert len([row for row in plan["tasks"] if row["spec"]["feature_set_id"] == "alpha158"]) == 5
    reuse = plan["tasks"][-1]
    assert reuse["submission_mode"] == "MANUAL_WEB_SUBMISSION" and reuse["job_id"] is None
    assert reuse["spec"]["frozen_model_id"] is None
    assert len(reuse["spec"]["policy_ids"]) == 6
    assert sum(len(row["spec"]["policy_ids"]) * 2 for row in plan["tasks"]) == 32
    assert not case.service.spool.exists() and not case.service.output.exists()
    with pytest.raises(ValueError, match="NEW_DOCUMENT_REQUIRED"):
        benchmark.create_plan(
            case.service, dataset_alias="pool", nonce="unit-m2-20261103", output=case.path
        )


def test_plan_pin_source_and_profile_remain_required(case):
    assert (
        benchmark.load_plan(case.path, expected_sha256=file_hash(case.path), service=case.service)
        == case.plan
    )
    with pytest.raises(ValueError, match="PLAN_PHYSICAL_PIN"):
        benchmark.load_plan(case.path, expected_sha256="0" * 64, service=case.service)
    case.monkeypatch.setattr(benchmark, "source_pins", lambda: {})
    with pytest.raises(ValueError, match="CONTROLLER_SOURCE_CHANGED"):
        benchmark.load_plan(case.path, expected_sha256=file_hash(case.path), service=case.service)


def test_each_submit_is_explicit_idempotent_and_manual_task_is_never_auto_submitted(case):
    first = benchmark.submit_task(case.service, case.plan, "native9-ridge", actor="unit")
    # A changing frozen-model catalogue must not change a retained request's seal.
    case.service.frozen_models["f" * 64] = {
        "id": "f" * 64,
        "root": str(case.tmp),
        "frozen_sha256": "1" * 64,
    }
    assert benchmark.submit_task(case.service, case.plan, "native9-ridge", actor="unit") == first
    assert len(case.service.jobs(secret=SECRET)) == 1
    with pytest.raises(ValueError, match="MANUAL_WEB_SUBMISSION_ONLY"):
        benchmark.submit_task(case.service, case.plan, benchmark.MANUAL_TASK, actor="unit")
    with pytest.raises(ValueError, match="NATIVE9_RIDGE_NOT_COMPLETE"):
        benchmark.reuse_spec(case.service, case.plan)


def test_reuse_resolves_only_completed_native9_ridge_exact_model_identity(case):
    with pytest.raises(ValueError, match="NATIVE9_RIDGE_NOT_COMPLETE"):
        benchmark.reuse_spec(case.service, case.plan)
    model_id = complete_fit(case)
    spec = benchmark.reuse_spec(case.service, case.plan)
    assert spec["frozen_model_id"] == model_id and spec["model_mode"] == "REUSE_FROZEN"
    assert spec["policy_ids"] == list(benchmark.POLICIES[1:])
    assert spec["factor_ids"] == case.plan["base"]["native9"]["factor_ids"]


@pytest.mark.parametrize(
    "change",
    [
        {"factor_ids": ["different"]},
        {"feature_set_id": "legacy9"},
        {"segments": {"train": ["2023-01-01", "2023-12-31"]}},
        {"dataset_id": "e" * 64},
        {"preparation_sha256": "0" * 64},
    ],
)
def test_reuse_never_substitutes_an_incompatible_model(case, change):
    complete_fit(case, change_identity=change)
    with pytest.raises(ValueError, match="FROZEN_FEATURE_TRAINING_IDENTITY"):
        benchmark.reuse_spec(case.service, case.plan)


def test_read_only_check_preserves_real_negative_return_rejection_and_pending_slots(case):
    complete_fit(case)
    before = files(case.tmp)
    report = benchmark.check_plan(case.service, case.plan)
    assert report["state"] == "PENDING" and not report["execution_complete"]
    assert report["completed_fit_count"] == 1 and report["completed_reuse_count"] == 0
    assert report["measurable_portfolios"] == report["rejected_portfolios"] == 1
    assert len(report["outcomes"]) == 32 and report["pending_or_failed_slots"] == 30
    assert report["outcomes"][0]["metrics"] is None
    assert report["outcomes"][1]["metrics"]["total_return_net"] == "-0.42"
    assert report["tasks"][-1]["state"] == "AWAITING_MANUAL_WEB_SUBMISSION"
    assert files(case.tmp) == before


def test_external_web_job_binding_only_reads_queue_and_detects_tampering(case):
    complete_fit(case)
    spec = benchmark.reuse_spec(case.service, case.plan)
    identity = "8" * 32
    case.service.submit(
        {
            "job_id": identity,
            "catalog_sha256": case.service.catalog()["catalog_sha256"],
            "spec": spec,
        },
        actor="unit-web",
        secret=SECRET,
    )
    before = files(case.service.spool)
    receipt = case.tmp / "external-web-receipt.json"
    binding = benchmark.bind_web_job(case.service, case.plan, identity, receipt)
    assert binding["task_submitted_by_binding"] is False
    assert files(case.service.spool) == before
    report = benchmark.check_plan(case.service, case.plan, external_receipt=receipt)
    assert report["tasks"][-1]["job_id"] == identity
    assert report["tasks"][-1]["state"] == "QUEUED"
    changed = jobs.read_json(receipt)
    changed["model_ref"] = "0" * 64
    receipt.write_bytes(__import__("json").dumps(changed).encode())
    with pytest.raises(ValueError):
        benchmark.check_plan(case.service, case.plan, external_receipt=receipt)


def test_partial_submission_is_uncertain_not_an_empty_success(case):
    identity = case.plan["tasks"][0]["job_id"]
    (case.service.spool / identity).mkdir(parents=True)
    report = benchmark.check_plan(case.service, case.plan)
    assert report["tasks"][0]["state"] == "INCOMPLETE_REQUIRES_RECONCILIATION"
    assert report["pending_or_failed_slots"] == 32 and not report["execution_complete"]


def test_benchmark_never_changes_frozen_native_runner_inventory():
    from qtrade.research.qlib_core.runner import SOURCE_FILES

    assert not set(benchmark.SOURCES) & set(SOURCE_FILES)


def test_complete_matrix_counts_ten_fits_one_reuse_and_preserves_all32_outcomes(case):
    for task in case.plan["tasks"][:-1]:
        complete_fit(case, task["name"])
    spec = benchmark.reuse_spec(case.service, case.plan)
    identity = "7" * 32
    case.service.submit(
        {
            "job_id": identity,
            "catalog_sha256": case.service.catalog()["catalog_sha256"],
            "spec": spec,
        },
        actor="unit-web",
        secret=SECRET,
    )
    receipt = case.tmp / "web.json"
    benchmark.bind_web_job(case.service, case.plan, identity, receipt)
    root = case.service.output / identity
    root.mkdir()
    public = {
        "run_id": "qlib-core-" + identity,
        "state": "COMPLETE_RESEARCH_ONLY",
        "execution_engine": "QLIB_TRAINER_R",
        "feature_set_id": "native9",
        "model_mode": "REUSE_FROZEN",
        "model_ref": spec["frozen_model_id"],
        "recorder_id": "6" * 32,
        "train_rows": 12,
        "prediction_rows": 100,
        "diagnostics": {"unit_test_only": True},
        "portfolio_runs": [
            {
                "segment": segment,
                "policy_id": policy,
                "state": "COMPLETE_RESEARCH_ONLY",
                "metrics": {"total_return_net": "-0.1"},
                "cash_shares_nav_cost_turnover_reconciled": True,
            }
            for segment in spec["portfolio_segments"]
            for policy in spec["policy_ids"]
        ],
    }
    jobs.write_once(root / "result.json", public)
    queue = case.service.spool / identity
    jobs.write_once(queue / "queue-result.json", public)
    jobs.write_once(
        queue / "terminal.json",
        seal(
            {
                "job_id": identity,
                "request_sha256": digest(case.service.request(identity, SECRET)),
                "state": "COMPLETE",
                "result_sha256": digest(public),
                "algorithm_run_id": public["run_id"],
            },
            SECRET,
        ),
    )
    before = files(case.tmp)
    report = benchmark.check_plan(case.service, case.plan, external_receipt=receipt)
    assert report["execution_complete"] and report["state"] == "COMPLETE_WITH_REJECTIONS"
    assert report["completed_fit_count"] == 10 and report["completed_reuse_count"] == 1
    assert report["measurable_portfolios"] == 22 and report["rejected_portfolios"] == 10
    assert len(report["outcomes"]) == 32 and report["pending_or_failed_slots"] == 0
    assert report["all_analyses_complete"] is False
    assert files(case.tmp) == before


def test_failed_parent_blocks_reuse_without_premature_terminal_matrix(case):
    job = benchmark.submit_task(case.service, case.plan, "native9-ridge", actor="unit")
    identity = job["job_id"]
    jobs.write_once(
        case.service.spool / identity / "terminal.json",
        seal(
            {
                "job_id": identity,
                "request_sha256": digest(case.service.request(identity, SECRET)),
                "state": "FAILED",
                "error_class": "ValueError",
                "error_code": "REAL_NATIVE_FAILURE",
            },
            SECRET,
        ),
    )
    report = benchmark.check_plan(case.service, case.plan)
    assert report["state"] == "PENDING_WITH_FAILURES"
    assert report["tasks"][0]["status"]["error_code"] == "REAL_NATIVE_FAILURE"
    assert report["tasks"][-1]["state"] == "BLOCKED_PARENT_FAILURE"
    assert all(row["metrics"] is None for row in report["outcomes"])


@pytest.mark.parametrize("change", ["subset200", "missing_alpha158"])
def test_subset_or_incomplete_feature_preparation_cannot_create_formal_benchmark(case, change):
    if change == "subset200":
        case.prepared["scope"]["id"] = "subset200"
    else:
        case.prepared["feature_sets"].pop("alpha158")
    target = case.tmp / "must-not-create.json"
    with pytest.raises(ValueError, match="ACCEPTED_FULL4422_REQUIRED|BOTH_FEATURE_SETS_PREPARED"):
        benchmark.create_plan(
            case.service, dataset_alias="pool", nonce="unit-another-nonce", output=target
        )
    assert not target.exists()
