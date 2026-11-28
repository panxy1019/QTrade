"""Execute a preregistered research matrix through the existing immutable queue.

This controller never trains, trades, reclaims a worker claim or activates a
model. A physical plan pin and create-only submission intents make continuation
use the same jobs, including when a prior controller stopped after submission.
"""

from __future__ import annotations

import copy
import re
import uuid
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_jobs import (
    GeneralResearch,
    algorithm,
    plain_path,
    read_json,
    write_once,
)
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal, unseal

SCHEMA = "qtrade.research-matrix-plan.v1"


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("RESEARCH_MATRIX_" + code)


def matrix_tasks(matrix: dict[str, Any], dataset_id: str) -> list[dict[str, Any]]:
    """Expand declared axes; a cost base reference is not another experiment."""
    require(matrix["schema_version"] == "qtrade.dynamic4000-preregistered-matrix.v1",
            "MATRIX_SCHEMA")
    require(matrix["live_trading_enabled"] is False and matrix["paper_admission"] is False,
            "RESEARCH_ONLY")
    require(matrix["portfolio"] == {
        "initial_cash": 1000000, "risk_degree": 0.8, "topk": 20,
        "n_drop": 2, "hold_thresh": 2, "trade_unit": 100,
    }, "NATIVE_FIXED_PORTFOLIO")
    segments = [{"name": name, "start": matrix["segments"][name][0],
                 "end": matrix["segments"][name][1]} for name in ("train", "valid", "test")]
    tasks: list[dict[str, Any]] = []
    cells: set[tuple[str, str, str, str]] = set()
    for block in matrix["matrix"]:
        factor_set = block["factor_set"]
        require(factor_set in matrix["factor_sets"], "FACTOR_SET")
        for model in block["models"]:
            require(model in matrix["models"], "MODEL")
            spec = {
                "dataset_id": dataset_id, "factor_ids": matrix["factor_sets"][factor_set],
                "model_id": model, "policy_ids": block["policies"], "segments": segments,
                "portfolio_segments": matrix["portfolio_segments"],
                # Retain the same serialized selection contract as web jobs.
                # Numeric costs here would fail the Research page's decoder.
                "costs": {key: str(value) for key, value in matrix["costs"].items()},
                "model_mode": "FIT_NEW", "frozen_model_id": None,
                "valuation_policy": matrix.get("valuation_policy", "STRICT_OBSERVED"),
            }
            for policy in spec["policy_ids"]:
                require(policy in matrix["policies"], "POLICY")
                for segment in spec["portfolio_segments"]:
                    cell = factor_set, model, policy, segment
                    require(cell not in cells, "DUPLICATE_PORTFOLIO_CELL")
                    cells.add(cell)
            tasks.append({"name": factor_set + "-" + model, "kind": "BASE",
                          "parent": None, "spec": copy.deepcopy(spec)})
    names = [task["name"] for task in tasks]
    require(len(names) == len(set(names)), "DUPLICATE_TASK")
    require(len(cells) == matrix["expected_base_portfolios"], "DECLARED_PORTFOLIO_COUNT")
    costs = matrix["cost_sensitivity"]
    require(costs["reuse_frozen_scores_without_fit"] is True
            and costs["separate_cost_compatibility_groups"] is True, "COST_REUSE_CONTRACT")
    parent_name = costs["factor_set"] + "-" + costs["model"]
    parents = [task for task in tasks if task["name"] == parent_name]
    require(len(parents) == 1, "COST_PARENT")
    parent = parents[0]
    require(costs["policy"] in parent["spec"]["policy_ids"]
            and costs["segment"] in parent["spec"]["portfolio_segments"], "COST_BASE_REFERENCE")
    cost_names: set[str] = set()
    base_references = 0
    for case in costs["cases"]:
        require(case["name"] not in cost_names, "DUPLICATE_COST_CASE")
        cost_names.add(case["name"])
        selected = {key: case[key] for key in ("buy_cost_bps", "sell_cost_bps", "min_cost")}
        if selected == matrix["costs"]:
            base_references += 1
            continue
        spec = copy.deepcopy(parent["spec"])
        spec.update(costs={key: str(value) for key, value in selected.items()},
                    model_mode="REUSE_FROZEN", frozen_model_id=None,
                    policy_ids=[costs["policy"]], portfolio_segments=[costs["segment"]])
        tasks.append({"name": parent_name + "-cost-" + case["name"], "kind": "COST",
                      "parent": parent_name, "spec": spec})
    require(base_references == 1, "EXACTLY_ONE_COST_BASE_REFERENCE")
    return tasks


def prepare_plan(service: GeneralResearch, matrix_path: Path, dataset_id: str,
                 output: Path) -> dict[str, Any]:
    """Formal preparation fails closed on wiring data, before creating a plan."""
    service.source()
    output = plain_path(str(output), exists=False)
    protected = [Path(__file__).resolve().parents[3], service.spool, service.output,
                 *[Path(row["root"]) for row in service.datasets.values()]]
    require(not any(output.is_relative_to(path) or path.is_relative_to(output)
                    for path in protected), "DISJOINT_CONTROLLER_STORAGE")
    require(dataset_id in service.datasets, "DATASET_NOT_CONFIGURED")
    configured = service.datasets[dataset_id]
    require(configured["wiring_only"] is False, "WIRING_IS_NOT_FORMAL_4000")
    data = service.dataset(dataset_id)
    require(len(data["instruments"]) >= 4000
            and data["acceptance"]["state"] == "PASSED"
            and data["acceptance"]["formal_experiments_allowed"] is True
            and data["quality"]["large_run_allowed"] is True, "FULL_DATA_ACCEPTANCE_REQUIRED")
    matrix = read_json(matrix_path)
    tasks = matrix_tasks(matrix, dataset_id)
    sessions = set(data["sessions"])
    for task in tasks:
        spec = task["spec"]
        require(all(segment["start"] in sessions and segment["end"] in sessions
                    for segment in spec["segments"]), "ACTUAL_SEGMENT_BOUNDARIES")
        # Validate factor/model/policy/date/cost axes once against the native
        # adapter without repeatedly reading the entire accepted4000 dataset.
        # A cost child's actual frozen ID is resolved only from its parent job;
        # this static validation neither selects a model nor calls fit.
        algorithm().validate_selection({
            **spec, "dataset_id": data["dataset_id"],
            "segments": {row["name"]: [row["start"], row["end"]]
                         for row in spec["segments"]},
            "model_mode": "FIT_NEW", "frozen_model_id": None, "wiring_only": False,
            "dataset_contract_sha256": configured["dataset_contract_sha256"],
            "acceptance_sha256": configured["acceptance_sha256"],
        })
    plan = {
        "schema_version": SCHEMA, "plan_id": uuid.uuid4().hex,
        "matrix_sha256": file_hash(matrix_path), "matrix": matrix,
        "profile_sha256": service.profile_sha256,
        "source_revision": service.profile["source_revision"],
        "runtime_source_sha256": service.profile["runtime_source_sha256"],
        "controller_sha256": file_hash(Path(__file__)),
        "dataset": {key: configured[key] for key in (
            "id", "manifest_sha256", "dataset_contract_sha256", "acceptance_sha256")},
        "dataset_id": data["dataset_id"], "instrument_count": len(data["instruments"]),
        "tasks": tasks, "expected_base_portfolios": matrix["expected_base_portfolios"],
        "live_trading_enabled": False, "paper_admission": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_once(output / "plan.json", plan)
    return {"plan_id": plan["plan_id"], "plan_sha256": file_hash(output / "plan.json"),
            "tasks": len(tasks), "expected_base_portfolios": plan["expected_base_portfolios"]}


def _outcome(service: GeneralResearch, identity: str, secret: str) -> dict[str, Any]:
    job = service.job(identity, secret=secret)
    if job["state"] not in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}:
        return {"job_id": identity, "state": job["state"], "status": job["status"]}
    checked = service.result(identity, secret=secret)
    result = checked["result"]
    return {
        "job_id": identity, "state": job["state"], "status": job["status"],
        "run_id": result["run_id"], "model_ref": result["model_ref"],
        "train_rows": result["train_rows"], "prediction_rows": result["prediction_rows"],
        "portfolio_runs": result["portfolio_runs"], "wiring_only": result["wiring_only"],
    }


def _submit_intent(service: GeneralResearch, directory: Path, identity: str,
                   spec: dict[str, Any], actor: str, secret: str) -> None:
    directory.mkdir(exist_ok=True)
    paths = sorted(directory.glob("*.json"))
    if not paths:
        body = {"job_id": identity, "catalog_sha256": service.catalog()["catalog_sha256"],
                "spec": spec}
        paths = [directory / "000000.json"]
        write_once(paths[0], seal({"actor": actor, "body": body}, secret))
    for _ in range(3):
        intent = unseal(read_json(paths[-1]), secret)
        require(intent["actor"] == actor and intent["body"]["spec"] == spec
                and intent["body"]["job_id"] == identity, "INTENT_CHANGED")
        try:
            service.submit(intent["body"], actor=actor, secret=secret)
            return
        except ValueError as error:
            if str(error) != "GENERAL_RESEARCH_STALE_CATALOG":
                raise
            # A newly completed model can change the catalog between capture
            # and submit. Only refresh an unsubmitted intent; never alter an
            # existing job, actor, model selection or permanent worker claim.
            require(not (service.spool / identity).exists(), "AMBIGUOUS_SUBMISSION")
            current = service.catalog()["catalog_sha256"]
            require(current != intent["body"]["catalog_sha256"], "CATALOG_REFRESH_UNAVAILABLE")
            body = {**intent["body"], "catalog_sha256": current}
            path = directory / f"{len(paths):06d}.json"
            write_once(path, seal({"actor": actor, "body": body}, secret))
            paths.append(path)
    raise ValueError("RESEARCH_MATRIX_CATALOG_MOVED_DURING_SUBMISSION")


def advance(service: GeneralResearch, root: Path, expected_sha256: str, *, secret: str,
            actor: str) -> dict[str, Any]:
    """One bounded controller pass. Existing permanent claims are never replayed."""
    require(file_hash(root / "plan.json") == expected_sha256, "PLAN_CHANGED")
    plan = read_json(root / "plan.json")
    require(plan["schema_version"] == SCHEMA and plan["profile_sha256"] == service.profile_sha256,
            "PROFILE_CHANGED")
    require(plan["controller_sha256"] == file_hash(Path(__file__)), "CONTROLLER_CHANGED")
    service.source()
    intents, outcomes = root / "intents", root / "outcomes"
    intents.mkdir(exist_ok=True)
    outcomes.mkdir(exist_ok=True)
    rows = []
    seen: dict[str, dict[str, Any]] = {}
    for task in plan["tasks"]:
        name = task["name"]
        identity = digest({"plan_id": plan["plan_id"], "case": name})[:32]
        outcome_path = outcomes / (identity + ".json")
        intent_dir = intents / identity
        if outcome_path.exists():
            outcome = unseal(read_json(outcome_path, 16_000_000), secret)
        else:
            spec = copy.deepcopy(task["spec"])
            if task["parent"] is not None:
                parent = seen[task["parent"]]
                if parent["state"] in {"FAILED", "BLOCKED_PARENT_FAILURE"}:
                    outcome = {"job_id": None, "state": "BLOCKED_PARENT_FAILURE",
                               "parent": task["parent"], "metrics": None}
                    write_once(outcome_path, seal(outcome, secret))
                    seen[name] = outcome
                    rows.append({"name": name, **outcome})
                    continue
                if parent["state"] not in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}:
                    outcome = {"job_id": None, "state": "WAITING_PARENT"}
                    seen[name] = outcome
                    rows.append({"name": name, **outcome})
                    continue
                model = parent["model_ref"]
                require(type(model) is str and re.fullmatch(r"[a-f0-9]{64}", model) is not None,
                        "PARENT_FROZEN_ID")
                spec["frozen_model_id"] = model
            # Resubmission is the queue's exact-idempotency path: same identity,
            # original catalog, actor and spec. It cannot reclaim or replay work.
            _submit_intent(service, intent_dir, identity, spec, actor, secret)
            outcome = _outcome(service, identity, secret)
            if outcome["state"] in {"COMPLETE", "COMPLETE_WITH_REJECTIONS", "FAILED"}:
                write_once(outcome_path, seal(outcome, secret))
        require(outcome.get("wiring_only", False) is False, "FORMAL_RESULT_IS_WIRING")
        if outcome["state"] in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}:
            expected = [(segment, policy) for segment in task["spec"]["portfolio_segments"]
                        for policy in task["spec"]["policy_ids"]]
            actual = [(row["segment"], row["policy_id"]) for row in outcome["portfolio_runs"]]
            require(actual == expected, "ACTUAL_PORTFOLIO_COVERAGE")
        seen[name] = outcome
        rows.append({"name": name, **outcome})
    terminal = {"COMPLETE", "COMPLETE_WITH_REJECTIONS", "FAILED", "BLOCKED_PARENT_FAILURE"}
    done = all(row["state"] in terminal for row in rows)
    successful = done and all(row["state"] == "COMPLETE" for row in rows)
    comparison = None
    if done:
        comparison = service.comparison(secret=secret)
        own_ids = {row["job_id"] for row in rows if row["job_id"] is not None}
        groups = []
        for group in comparison["groups"]:
            selected = [row for row in group["rows"] if row["job_id"] in own_ids]
            if selected:
                groups.append({**group, "rows": selected})
        comparison = {**comparison, "groups": groups,
                      "excluded": [row for row in comparison["excluded"]
                                   if row["job_id"] in own_ids]}
    return {
        "plan_sha256": expected_sha256, "plan_id": plan["plan_id"],
        "state": "COMPLETE" if successful else "FINISHED_WITH_FAILURES" if done else "RUNNING",
        "tasks": rows, "automatic_replay": False, "rank": None,
        "completed_native_portfolios": sum(
            portfolio["state"] == "COMPLETE_RESEARCH_ONLY"
            for row in rows for portfolio in row.get("portfolio_runs", [])),
        "comparison": comparison,
        "live_trading_enabled": False, "paper_admission": False,
    }
