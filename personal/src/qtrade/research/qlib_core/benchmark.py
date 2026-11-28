"""Predeclare and inspect the bounded M2 benchmark; never execute model work.

The existing native queue is the only submission/Recorder authority. This tool
owns a create-only experiment plan and an optional external web-job binding,
not a competing queue or a result store. It is deliberately outside the frozen
runner source inventory; its exact own bytes are pinned in every plan.
"""

from __future__ import annotations

import copy
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qtrade.research import general_research_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal, unseal

SCHEMA = "qtrade.qlib-core-benchmark-plan.v1"
MODELS = ("ridge", "lightgbm", "elasticnet", "xgboost", "catboost")
POLICIES = (
    "topk_dropout",
    "equal_daily",
    "score_daily",
    "inverse_vol_daily",
    "score_capped_daily",
    "equal_5session",
    "equal_20session",
)
MANUAL_TASK = "native9-ridge-other-six-policies"
SOURCES = ("src/qtrade/research/qlib_core/benchmark.py", "scripts/run_qlib_core_benchmark.py")
COMPLETE = {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_BENCHMARK_" + code)


def source_pins() -> dict[str, str]:
    root = Path(__file__).resolve().parents[4]
    return {name: file_hash(root / name) for name in SOURCES}


def queue_secret() -> str:
    secret = os.environ.get("QTRADE_GENERAL_RESEARCH_SECRET", "")
    require(len(secret) >= 32, "QUEUE_SECRET_ENV_REQUIRED")
    return secret


def _new_document(service: Any, path: Path) -> Path:
    path = jobs.plain_path(str(path), exists=False)
    protected = [Path(__file__).resolve().parents[4], service.spool, service.output]
    protected += [
        Path(row[key]) for row in service.datasets.values() for key in ("root", "preparation_root")
    ]
    require(not path.exists() and path.parent.is_dir(), "NEW_DOCUMENT_REQUIRED")
    require(
        all(not (path.is_relative_to(root) or root.is_relative_to(path)) for root in protected),
        "DISJOINT_DOCUMENT",
    )
    return path


def _templates(base: dict[str, Any]) -> list[dict[str, Any]]:
    common = {
        "dataset_id": base["dataset_alias"],
        "segments": base["segments"],
        "portfolio_segments": ["valid", "test"],
        "costs": base["costs"],
        "valuation_policy": base["valuation_policy"],
    }
    tasks = []
    for feature in ("native9", "alpha158"):
        for model in MODELS:
            spec = {
                **copy.deepcopy(common),
                "feature_set_id": feature,
                "factor_ids": base["native9"]["factor_ids"]
                if feature == "native9"
                else ["Alpha158"],
                "model_id": model,
                "policy_ids": [POLICIES[0]],
                "model_mode": "FIT_NEW",
                "frozen_model_id": None,
            }
            tasks.append(
                {
                    "name": feature + "-" + model,
                    "submission_mode": "EXPLICIT_CLI",
                    "model_source_task": None,
                    "spec": spec,
                    "spec_sha256": digest(spec),
                }
            )
    spec = {
        **copy.deepcopy(common),
        "feature_set_id": "native9",
        "factor_ids": base["native9"]["factor_ids"],
        "model_id": "ridge",
        "policy_ids": list(POLICIES[1:]),
        "model_mode": "REUSE_FROZEN",
        "frozen_model_id": None,
    }
    tasks.append(
        {
            "name": MANUAL_TASK,
            "submission_mode": "MANUAL_WEB_SUBMISSION",
            "model_source_task": "native9-ridge",
            "deferred_fields": ["frozen_model_id"],
            "spec": spec,
            "spec_sha256": digest(spec),
        }
    )
    return tasks


def _task_rows(base: dict[str, Any], nonce: str, profile_sha256: str) -> tuple[str, list[Any]]:
    tasks = _templates(base)
    seed = digest(
        {
            "schema_version": SCHEMA,
            "nonce": nonce,
            "profile_sha256": profile_sha256,
            "base": base,
            "tasks": tasks,
        }
    )
    for task in tasks:
        task["job_id"] = (
            digest({"seed": seed, "name": task["name"]})[:32]
            if task["submission_mode"] == "EXPLICIT_CLI"
            else None
        )
    return seed, tasks


def _validate_spec(service: Any, spec: dict[str, Any], base: dict[str, Any]) -> None:
    """Pure grammar validation after the plan's one full physical admission."""
    row = base["dataset_config"]
    selected = {
        **spec,
        "dataset_id": base["dataset_id"],
        "segments": {item["name"]: [item["start"], item["end"]] for item in spec["segments"]},
        "dataset_contract_sha256": row["dataset_contract_sha256"],
        "acceptance_sha256": row["acceptance_sha256"],
        "wiring_only": False,
        "preparation_root": row["preparation_root"],
        "preparation_sha256": row["preparation_sha256"],
    }
    service.algorithm().validate_selection(selected)


def create_plan(service: Any, *, dataset_alias: str, nonce: str, output: Path) -> dict[str, Any]:
    controller_sources = source_pins()
    service.source()
    service.require_write_backend()
    require(
        service.profile["schema_version"] == jobs.NATIVE_PROFILE_SCHEMA
        and service.execution_backend == jobs.NATIVE_BACKEND,
        "NATIVE_V2_PROFILE_REQUIRED",
    )
    require(
        type(nonce) is str and re.fullmatch(r"[A-Za-z0-9_-]{8,100}", nonce) is not None,
        "PUBLIC_NONCE",
    )
    require(dataset_alias in service.datasets, "DATASET_NOT_CONFIGURED")
    output = _new_document(service, output)
    catalog = service.catalog()
    data = service.dataset(dataset_alias, verify_files=True)
    prepared = service.preparation(dataset_alias, verify_files=True)
    require(
        prepared["scope"]["id"] == "full"
        and len(data["instruments"]) == 4422
        and prepared["scope"]["instruments"] == data["instruments"]
        and data["acceptance"]["formal_experiments_allowed"] is True
        and data["quality"]["large_run_allowed"] is True
        and service.datasets[dataset_alias]["wiring_only"] is False,
        "ACCEPTED_FULL4422_REQUIRED",
    )
    require({"native9", "alpha158"} <= set(prepared["feature_sets"]), "BOTH_FEATURE_SETS_PREPARED")
    algorithms = catalog["algorithms"]
    require(
        set(MODELS) <= set(algorithms["model_ids"])
        and set(POLICIES) <= set(algorithms["policy_ids"]),
        "DECLARED_COMPONENTS_REQUIRED",
    )
    segments = [
        {"name": name, "start": prepared["segments"][name][0], "end": prepared["segments"][name][1]}
        for name in ("train", "valid", "test")
    ]
    require(
        all(
            row["start"].startswith(str(year)) and row["end"].startswith(str(year))
            for row, year in zip(segments, (2024, 2025, 2026), strict=True)
        ),
        "FIXED2024_2025_OBSERVED2026_WINDOWS",
    )
    native9 = prepared["feature_sets"]["native9"]
    alpha = prepared["feature_sets"]["alpha158"]
    require(
        len(alpha["factor_ids"]) == len(set(alpha["factor_ids"])) == 158
        and len(alpha["factor_refs"]) == 158,
        "COMPLETE_ALPHA158",
    )
    require(len(native9["factor_ids"]) == len(set(native9["factor_ids"])) == 9, "COMPLETE_NATIVE9")
    base = {
        "dataset_alias": dataset_alias,
        "dataset_config": service.datasets[dataset_alias],
        "dataset_id": data["dataset_id"],
        "segments": segments,
        "costs": {"buy_cost_bps": "8", "sell_cost_bps": "13", "min_cost": "5"},
        "valuation_policy": "CONFIRMED_SUSPENSION_LAST_MARK",
        "native9": {
            **{key: native9[key] for key in ("factor_ids", "factor_refs")},
            "feature_values_sha256": prepared["files"][native9["path"]]["sha256"],
        },
        "input_pins": {
            key: prepared["files"]["inputs/" + name]["sha256"]
            for key, name in (
                ("eligibility_labels_sha256", "eligibility-labels.parquet"),
                ("execution_status_sha256", "execution-status.parquet"),
            )
        },
        "preparation_id": prepared["preparation_id"],
    }
    seed, tasks = _task_rows(base, nonce, service.profile_sha256)
    # Validate ten concrete FIT requests; the deferred reuse is never submitted.
    for task in tasks[:-1]:
        _validate_spec(service, task["spec"], base)
    body = {
        "schema_version": SCHEMA,
        "created_at": datetime.now(UTC).isoformat(),
        "nonce": nonce,
        "profile_sha256": service.profile_sha256,
        "runtime_source_sha256": service.profile["runtime_source_sha256"],
        "controller_sources": controller_sources,
        "capabilities_sha256": digest(algorithms),
        "base": base,
        "request_identity_seed": seed,
        "tasks": tasks,
        "expected_fit_count": 10,
        "expected_reuse_count": 1,
        "expected_portfolios": 32,
        "historical_classification": "OBSERVED2026_DEVELOPMENT_NOT_UNSEEN_OR_FORWARD",
        "parameter_search": False,
        "result_based_selection": False,
        "automatic_submission": False,
        "model_activation": False,
        "paper_admission": False,
        "live_trading_enabled": False,
    }
    plan = {**body, "plan_id": digest(body)}
    service.source()
    require(source_pins() == controller_sources, "CONTROLLER_SOURCE_CHANGED")
    jobs.write_once(output, plan)
    return plan


def load_plan(path: Path, *, expected_sha256: str, service: Any) -> dict[str, Any]:
    require(
        re.fullmatch(r"[a-f0-9]{64}", expected_sha256) is not None
        and file_hash(path) == expected_sha256,
        "PLAN_PHYSICAL_PIN",
    )
    plan = jobs.read_json(path, 16_000_000)
    body = {key: value for key, value in plan.items() if key != "plan_id"}
    require(plan["schema_version"] == SCHEMA and plan["plan_id"] == digest(body), "PLAN_IDENTITY")
    require(plan["controller_sources"] == source_pins(), "CONTROLLER_SOURCE_CHANGED")
    service.source()
    service.require_write_backend()
    require(
        plan["profile_sha256"] == service.profile_sha256
        and plan["runtime_source_sha256"] == service.profile["runtime_source_sha256"],
        "PROFILE_CHANGED",
    )
    require(
        service.datasets[plan["base"]["dataset_alias"]] == plan["base"]["dataset_config"],
        "DATASET_CONFIG_CHANGED",
    )
    seed, tasks = _task_rows(plan["base"], plan["nonce"], service.profile_sha256)
    require(
        seed == plan["request_identity_seed"]
        and tasks == plan["tasks"]
        and (plan["expected_fit_count"], plan["expected_reuse_count"], plan["expected_portfolios"])
        == (10, 1, 32),
        "DECLARED_TASKS_CHANGED",
    )
    return plan


def _task(plan: dict[str, Any], name: str) -> dict[str, Any]:
    rows = [row for row in plan["tasks"] if row["name"] == name]
    require(len(rows) == 1, "DECLARED_TASK_REQUIRED")
    return dict(rows[0])


def submit_task(service: Any, plan: dict[str, Any], name: str, *, actor: str) -> dict[str, Any]:
    task = _task(plan, name)
    require(task["submission_mode"] == "EXPLICIT_CLI", "MANUAL_WEB_SUBMISSION_ONLY")
    secret = queue_secret()
    catalog = service.catalog()
    require(digest(catalog["algorithms"]) == plan["capabilities_sha256"], "CAPABILITIES_CHANGED")
    identity = task["job_id"]
    if (service.spool / identity / "request.json").exists():
        original = service.request(identity, secret)
        require(
            original["spec"] == task["spec"]
            and original["profile_sha256"] == plan["profile_sha256"],
            "REQUEST_CONFLICT",
        )
        catalog_pin = original["catalog_sha256"]
    else:
        catalog_pin = catalog["catalog_sha256"]
    return dict(
        service.submit(
            {"job_id": identity, "catalog_sha256": catalog_pin, "spec": task["spec"]},
            actor=actor,
            secret=secret,
        )
    )


def reuse_spec(service: Any, plan: dict[str, Any]) -> dict[str, Any]:
    """Resolve only the predeclared native9 Ridge, after actual completion."""
    baseline = _task(plan, "native9-ridge")
    require(
        (service.spool / baseline["job_id"] / "request.json").is_file(),
        "NATIVE9_RIDGE_NOT_COMPLETE",
    )
    job = service.job(baseline["job_id"], secret=queue_secret())
    require(
        job["state"] in COMPLETE
        and job["spec"] == baseline["spec"]
        and job["profile_sha256"] == plan["profile_sha256"],
        "NATIVE9_RIDGE_NOT_COMPLETE",
    )
    checked = service.result(job["job_id"], secret=queue_secret())
    result = checked["result"]
    require(
        result["execution_engine"] == "QLIB_TRAINER_R"
        and result["model_mode"] == "FIT_NEW"
        and result["feature_set_id"] == "native9",
        "NATIVE9_RIDGE_AUTHORITY",
    )
    model_id = result["model_ref"]
    models = service.models()
    require(model_id in models, "EXACT_FROZEN_MODEL_NOT_REGISTERED")
    row = models[model_id]
    frozen_path = jobs.plain_path(str(Path(row["root"]) / "frozen.json"))
    require(file_hash(frozen_path) == row["frozen_sha256"], "FROZEN_MODEL_PIN")
    frozen = jobs.read_json(frozen_path)
    require(
        frozen["model_id"] == model_id
        and digest({key: value for key, value in frozen.items() if key != "model_id"}) == model_id,
        "FROZEN_MODEL_IDENTITY",
    )
    identity = frozen["identity"]
    base = plan["base"]
    expected = {
        "dataset_id": base["dataset_id"],
        "dataset_contract_sha256": base["dataset_config"]["dataset_contract_sha256"],
        "preparation_sha256": base["dataset_config"]["preparation_sha256"],
        "feature_set_id": "native9",
        "factor_ids": base["native9"]["factor_ids"],
        "factor_refs": base["native9"]["factor_refs"],
        "model_id": "ridge",
        "feature_values_sha256": base["native9"]["feature_values_sha256"],
        **base["input_pins"],
        "processor": "NATIVE_ZSCORE_PURGED_TRAIN_ONLY_ZERO_FILL_FEATURE_NAN_NOT_PRICE",
        "segments": {row["name"]: [row["start"], row["end"]] for row in base["segments"]},
    }
    require(
        all(identity.get(key) == value for key, value in expected.items()),
        "FROZEN_FEATURE_TRAINING_IDENTITY",
    )
    from qtrade.research.library_models import configuration
    from qtrade.research.qlib_core.runner import inventory, source_hashes

    require(identity["configuration"] == configuration("ridge"), "FROZEN_MODEL_CONFIGURATION")
    require(
        inventory(Path(row["root"]), {"frozen.json"}) == frozen["files"],
        "FROZEN_MODEL_PHYSICAL_BYTES",
    )
    require(identity["source_sha256"] == source_hashes(), "FROZEN_NATIVE_SOURCE_IDENTITY")
    spec = copy.deepcopy(_task(plan, MANUAL_TASK)["spec"])
    spec["frozen_model_id"] = model_id
    _validate_spec(service, spec, base)
    return spec


def bind_web_job(service: Any, plan: dict[str, Any], identity: str, output: Path) -> dict[str, Any]:
    output = _new_document(service, output)
    require(re.fullmatch(r"[a-f0-9]{32}", identity) is not None, "EXTERNAL_JOB_ID")
    expected = reuse_spec(service, plan)
    job = service.job(identity, secret=queue_secret())
    request = service.request(identity, queue_secret())
    require(
        job["spec"] == expected and job["profile_sha256"] == plan["profile_sha256"],
        "EXTERNAL_JOB_SELECTION",
    )
    receipt = {
        "schema_version": "qtrade.qlib-core-benchmark-external-job.v1",
        "plan_id": plan["plan_id"],
        "profile_sha256": plan["profile_sha256"],
        "task_name": MANUAL_TASK,
        "job_id": identity,
        "request_sha256": digest(request),
        "spec_sha256": digest(expected),
        "model_ref": expected["frozen_model_id"],
        "submission_mode": "MANUAL_WEB_SUBMISSION",
        "task_submitted_by_binding": False,
    }
    jobs.write_once(output, seal(receipt, queue_secret()))
    return receipt


def _external(service: Any, plan: dict[str, Any], path: Path) -> tuple[str, dict[str, Any]]:
    receipt = unseal(jobs.read_json(path), queue_secret())
    expected = reuse_spec(service, plan)
    require(
        receipt["schema_version"] == "qtrade.qlib-core-benchmark-external-job.v1"
        and receipt["plan_id"] == plan["plan_id"]
        and receipt["profile_sha256"] == plan["profile_sha256"]
        and receipt["task_name"] == MANUAL_TASK
        and receipt["spec_sha256"] == digest(expected)
        and receipt["model_ref"] == expected["frozen_model_id"]
        and receipt["task_submitted_by_binding"] is False,
        "EXTERNAL_RECEIPT_BINDING",
    )
    require(
        digest(service.request(receipt["job_id"], queue_secret())) == receipt["request_sha256"],
        "EXTERNAL_REQUEST_CHANGED",
    )
    return receipt["job_id"], expected


def check_plan(
    service: Any, plan: dict[str, Any], *, external_receipt: Path | None = None
) -> dict[str, Any]:
    """Read actual jobs and sealed diagnostics; missing/failed slots remain null."""
    secret = queue_secret()
    external = _external(service, plan, external_receipt) if external_receipt else None
    tasks, outcomes = [], []
    completed_fits = completed_reuses = measured = rejected = 0
    for task in plan["tasks"]:
        identity, expected = task["job_id"], task["spec"]
        if task["submission_mode"] == "MANUAL_WEB_SUBMISSION":
            if external is not None:
                identity, expected = external
            else:
                identity = None
        state, checked, analysis_state, status = "NOT_SUBMITTED", None, None, None
        analysis_reference = None
        if identity is None:
            parent = next(row for row in tasks if row["name"] == "native9-ridge")
            state = (
                "BLOCKED_PARENT_FAILURE"
                if parent["state"] == "FAILED"
                else "AWAITING_MANUAL_WEB_SUBMISSION"
                if parent["state"] in COMPLETE
                else "WAITING_FOR_NATIVE9_RIDGE"
            )
        elif (service.spool / identity / "request.json").exists():
            job = service.job(identity, secret=secret)
            require(
                job["spec"] == expected and job["profile_sha256"] == plan["profile_sha256"],
                "ACTUAL_JOB_SELECTION",
            )
            state, status = job["state"], job["status"]
            if state in COMPLETE:
                checked = service.result(identity, secret=secret)
                actual = checked["result"]
                require(
                    actual["execution_engine"] == "QLIB_TRAINER_R"
                    and actual["model_mode"] == expected["model_mode"]
                    and actual["feature_set_id"] == expected["feature_set_id"],
                    "ACTUAL_NATIVE_AUTHORITY",
                )
                completed_fits += expected["model_mode"] == "FIT_NEW"
                completed_reuses += expected["model_mode"] == "REUSE_FROZEN"
                from qtrade.research.general_research_analysis import read_job_analysis

                root = jobs.configured_analysis_root(service)
                view = read_job_analysis(service, checked, root, secret=secret)
                analysis_state = view["state"]
                analysis_reference = {
                    key: view.get(key)
                    for key in (
                        "state",
                        "analysis_id",
                        "analysis_file_sha256",
                        "receipt_sha256",
                        "error_code",
                    )
                }
                analysis_reference["factor_count"] = (
                    len(view["factor_summary"])
                    if analysis_state == "COMPLETE_RESEARCH_ANALYSIS"
                    else None
                )
                analysis_reference["train_correlation_pairs"] = (
                    len(view["train_correlations"])
                    if analysis_state == "COMPLETE_RESEARCH_ANALYSIS"
                    else None
                )
        elif (service.spool / identity).exists():
            state = "INCOMPLETE_REQUIRES_RECONCILIATION"
        row = {
            "name": task["name"],
            "job_id": identity,
            "state": state,
            "model_mode": expected["model_mode"],
            "analysis_state": analysis_state,
            "analysis_reference": analysis_reference,
            "status": status,
            "metrics": None,
            "rank": None,
        }
        if checked is not None:
            result = checked["result"]
            row.update(
                {
                    key: result[key]
                    for key in (
                        "run_id",
                        "recorder_id",
                        "model_ref",
                        "train_rows",
                        "prediction_rows",
                        "diagnostics",
                        "market_benchmarks",
                    )
                    if key in result
                }
            )
        tasks.append(row)
        actual_rows = (
            {}
            if checked is None
            else {
                (row["segment"], row["policy_id"]): row
                for row in checked["result"]["portfolio_runs"]
            }
        )
        expected_keys = {
            (segment, policy)
            for segment in expected["portfolio_segments"]
            for policy in expected["policy_ids"]
        }
        if checked is not None:
            require(
                set(actual_rows) == expected_keys
                and len(actual_rows) == len(checked["result"]["portfolio_runs"]),
                "COMPLETE_DISTINCT_PORTFOLIO_SLOTS",
            )
        for segment in expected["portfolio_segments"]:
            for policy in expected["policy_ids"]:
                actual = actual_rows.get((segment, policy))
                if actual is None:
                    value = {
                        "segment": segment,
                        "policy_id": policy,
                        "state": state,
                        "metrics": None,
                    }
                else:
                    value = copy.deepcopy(actual)
                    require(
                        value["state"] in {"COMPLETE_RESEARCH_ONLY", "REJECTED"},
                        "PORTFOLIO_OUTCOME_STATE",
                    )
                    if value["state"] == "REJECTED":
                        require(value["metrics"] is None, "REJECTION_MUST_REMAIN_NULL")
                        rejected += 1
                    else:
                        require(
                            type(value["metrics"]) is dict
                            and value["cash_shares_nav_cost_turnover_reconciled"] is True,
                            "ACTUAL_PORTFOLIO_ACCOUNTING",
                        )
                        measured += 1
                outcomes.append(
                    {"task_name": task["name"], "job_id": identity, **value, "rank": None}
                )
    complete = completed_fits == 10 and completed_reuses == 1 and measured + rejected == 32
    failed = any(row["state"] == "FAILED" for row in tasks)
    settled = all(row["state"] in COMPLETE | {"FAILED", "BLOCKED_PARENT_FAILURE"} for row in tasks)
    summary_state = "PENDING"
    if complete:
        summary_state = "COMPLETE_WITH_REJECTIONS" if rejected else "COMPLETE"
    elif failed:
        summary_state = "FINISHED_WITH_FAILURES" if settled else "PENDING_WITH_FAILURES"
    return {
        "schema_version": "qtrade.qlib-core-benchmark-check.v1",
        "plan_id": plan["plan_id"],
        "observed_at": datetime.now(UTC).isoformat(),
        "state": summary_state,
        "execution_complete": complete,
        "expected_fit_count": 10,
        "completed_fit_count": completed_fits,
        "expected_reuse_count": 1,
        "completed_reuse_count": completed_reuses,
        "expected_portfolios": 32,
        "measurable_portfolios": measured,
        "rejected_portfolios": rejected,
        "pending_or_failed_slots": 32 - measured - rejected,
        "tasks": tasks,
        "outcomes": outcomes,
        "all_analyses_complete": all(
            row["analysis_state"] == "COMPLETE_RESEARCH_ANALYSIS" for row in tasks
        ),
        "ranking": "NONE",
        "result_based_selection": False,
        "jobs_submitted_by_check": False,
        "live_trading_enabled": False,
        "paper_admission": False,
    }
