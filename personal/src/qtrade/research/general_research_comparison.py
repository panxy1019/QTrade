"""Compare sealed completed experiments only within actual execution contracts.

This is a projection of real native archives, not a second execution engine.
Factor/model/policy choices are comparison axes; observed coverage, data, labels,
time splits, costs and native execution semantics must match before comparison.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

SCHEMA = "qtrade.general-research-comparison.v1"
CONTRACT_SCHEMA = "qtrade.general-research-comparison-contract.v1"
NATIVE_EXECUTION_SOURCES = (
    "src/qtrade/research/qlib_core/runner.py",
    "src/qtrade/research/qlib_core/data.py",
    "src/qtrade/research/qlib_core/task.py",
    "src/qtrade/research/qlib_core/records.py",
)
NATIVE_COMPONENT_EXECUTION_SOURCES = (
    "src/qtrade/research/qlib_core/components.py",
    "src/qtrade/research/qlib_core/portfolio.py",
    "src/qtrade/research/qlib_core/selection.py",
)
NATIVE_RECIPE_EXECUTION_SOURCES = (
    "src/qtrade/research/qlib_core/feature_registry.py",
    "src/qtrade/research/qlib_core/processor_registry.py",
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("GENERAL_COMPARISON_" + code)


def display_numbers(value: Any) -> Any:
    """Keep float spelling exact across Python/JS signed display JSON.

    The original native archive and its numeric values are never rewritten.
    Browser JSON loses the distinction between 8.0 and 8 and uses different
    exponent spelling, so display floats are explicit decimal strings.
    """
    if type(value) is float:
        require(math.isfinite(value), "NONFINITE_NUMBER")
        return str(value)
    if type(value) is dict:
        return {key: display_numbers(item) for key, item in value.items()}
    if type(value) is list:
        return [display_numbers(item) for item in value]
    return value


def _native_inputs(materialization: dict[str, Any], result: dict[str, Any],
                   spec: dict[str, Any]) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Resolve the native shared Provider through its immutable preparation pin.

    The verified run deliberately projects selected factor/label/status files,
    rather than copying its Provider or changing the preparation's ownership.
    Only the calendar used here needs a new physical read after run verification.
    """
    from qtrade.research.qlib_core.contract import plain_path
    from qtrade.research.qlib_core.data import verify_preparation

    preparation = plain_path(Path(spec["preparation_root"]))
    receipt = verify_preparation(preparation, expected_sha256=spec["preparation_sha256"],
                                 verify_files=False)
    dataset = receipt["dataset"]
    require(materialization["schema_version"] == "qtrade.qlib-core-inputs.v1"
            and materialization["dataset_id"] == dataset["dataset_id"] == spec["dataset_id"]
            and materialization["contract_sha256"] == dataset["contract_sha256"]
            == spec["dataset_contract_sha256"]
            and dataset["acceptance_sha256"] == spec["acceptance_sha256"]
            and materialization["preparation_sha256"] == spec["preparation_sha256"]
            == result["preparation_sha256"]
            and materialization["feature_set_id"] == spec["feature_set_id"]
            == result["feature_set_id"]
            and result["spec_sha256"] == digest(spec), "NATIVE_INPUT_BINDING")
    require(receipt["provider_path"] == "inputs/provider", "NATIVE_PROVIDER_PATH")
    if spec.get("feature_set_id") == "composed_v1":
        from qtrade.research.qlib_core import feature_registry

        definition = feature_registry.resolve_prepared_metadata(spec, receipt["feature_sets"])
        parents = feature_registry.dependencies(spec)
        sources = {parent: {"path": receipt["feature_sets"][parent]["path"],
                            **receipt["files"][receipt["feature_sets"][parent]["path"]]}
                   for parent in parents}
        expected = {"schema_version": feature_registry.SCHEMA,
                    "feature_version": definition["feature_version"],
                    "factor_ids": definition["factor_ids"], "source_tables": sources,
                    "digest_kind": "ORDERED_RECIPE_AND_PHYSICAL_PARENT_TABLES_NOT_PARQUET_BYTES"}
        require(all(sources[parent]["path"] == "features/" + parent + ".parquet"
                    for parent in parents)
                and materialization["feature_binding"] == expected == result["feature_binding"]
                and materialization["factor_ids"] == definition["factor_ids"]
                and materialization["factor_refs"] == definition["factor_refs"]
                and result["feature_recipe"] == definition["feature_recipe"]
                and result["feature_recipe_version"] == definition["feature_version"],
                "NATIVE_COMPOSED_INPUT_BINDING")
    from qtrade.research.qlib_core import label_registry

    if label_registry.label_id(spec) != label_registry.DEFAULT:
        binding = materialization.get("label_binding", {})
        require(materialization.get("label_id") == result.get("label_id")
                == label_registry.label_id(spec)
                and binding == result.get("label_binding")
                and binding.get("recipe") == result.get("label_recipe")
                == label_registry.descriptor(label_registry.label_id(spec))
                and binding.get("source_contract_sha256") == dataset["contract_sha256"]
                and binding.get("source_manifest_sha256") == dataset["manifest_sha256"]
                and binding.get("original_eligibility_labels_sha256")
                == receipt["files"]["inputs/eligibility-labels.parquet"]["sha256"]
                and materialization["label_basis"] == binding["recipe"]["label_basis"],
                "NATIVE_LABEL_INPUT_BINDING")
    relative = "inputs/provider/calendars/day.txt"
    calendar_path = plain_path(preparation / relative)
    require(file_hash(calendar_path) == receipt["files"][relative]["sha256"],
            "CALENDAR_PHYSICAL_PIN")
    calendar = calendar_path.read_text().splitlines()
    require(calendar == receipt["calendar"] and calendar == sorted(set(calendar))
            and bool(calendar), "NATIVE_CALENDAR")
    return ({**materialization, "manifest_sha256": dataset["manifest_sha256"]}, calendar,
            {"execution_backend": "qlib_core", "input_schema": materialization["schema_version"],
             "preparation_label_basis": receipt["label_basis"]})


def archive_contracts(
    root: Path, result: dict[str, Any], spec: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Called once by the research worker after full native archive verification."""
    import pandas as pd  # type: ignore[import-untyped]

    materialization = json.loads((root / "inputs/materialization.json").read_bytes())
    attempt = json.loads((root / "attempt.json").read_bytes())
    native = result.get("execution_backend") == "qlib_core"
    context = {}
    if native:
        require(attempt["execution_backend"] == "qlib_core"
                and attempt["spec_sha256"] == digest(spec)
                and result["execution_engine"] == "QLIB_TRAINER_R", "NATIVE_AUTHORITY")
        materialization, calendar, context = _native_inputs(materialization, result, spec)
        if "label_binding" in materialization:
            require(file_hash(root / "inputs/eligibility-labels.parquet")
                    == materialization["label_binding"]["projection_sha256"],
                    "NATIVE_LABEL_PROJECTION_PHYSICAL_PIN")
    else:
        calendar = (root / "inputs/provider/calendars/day.txt").read_text().splitlines()
    scores = pd.read_parquet(root / "scores.parquet")
    require(scores.index.names == ["datetime", "instrument"] and scores.index.is_unique,
            "SCORE_GRID")
    sources = attempt["sources"]
    # Changing materialization, timing, strategy implementation or accounting is
    # conservative incompatibility. Model recipes and factor columns are axes.
    execution_sources = {name: value for name, value in sources.items() if name.endswith((
        "/combinatorial_execution.py", "/combinatorial_native.py", "/combinatorial_data.py",
        "/qlib_benchmark_strategies.py", "/factor_strategy_backtest.py",
        "/factor_long_backtest.py",
    ))}
    require(bool(execution_sources), "EXECUTION_SOURCES")
    if native:
        require(all(name in sources for name in NATIVE_EXECUTION_SOURCES),
                "NATIVE_EXECUTION_SOURCES")
        execution_sources.update({name: sources[name] for name in NATIVE_EXECUTION_SOURCES})
        needs_recipes = (spec.get("feature_set_id") == "composed_v1"
                         or spec.get("processor_recipe_id", "zscore_train_v1")
                         != "zscore_train_v1")
        if needs_recipes or any(name in sources for name in NATIVE_RECIPE_EXECUTION_SOURCES):
            require(all(name in sources for name in NATIVE_RECIPE_EXECUTION_SOURCES),
                    "NATIVE_RECIPE_EXECUTION_SOURCES")
            execution_sources.update({name: sources[name]
                                      for name in NATIVE_RECIPE_EXECUTION_SOURCES})
        if any(name in sources for name in NATIVE_COMPONENT_EXECUTION_SOURCES):
            from qtrade.research.qlib_core import components

            require(all(name in sources for name in NATIVE_COMPONENT_EXECUTION_SOURCES),
                    "NATIVE_COMPONENT_EXECUTION_SOURCES")
            names = list(NATIVE_COMPONENT_EXECUTION_SOURCES)
            # All registered policies share one comparison execution closure.
            # Include declared model files conservatively too: a directory or
            # component implementation change must never silently join old runs.
            for name in components.source_files():
                path = PurePosixPath(name)
                require(not path.is_absolute() and ".." not in path.parts
                        and path.as_posix() == name and path.suffix == ".py"
                        and "\\" not in name and ":" not in name, "COMPONENT_SOURCE_PATH")
                require(name in sources, "COMPONENT_SOURCE_PIN")
                names.append(name)
            execution_sources.update({name: sources[name] for name in names})
        label_source = "src/qtrade/research/qlib_core/label_registry.py"
        if label_source in sources:
            execution_sources[label_source] = sources[label_source]
        parameter_source = "src/qtrade/research/qlib_core/policy_parameters.py"
        if parameter_source in sources:
            execution_sources[parameter_source] = sources[parameter_source]
    contracts = {}
    for row in result["portfolio_runs"]:
        if row["state"] == "REJECTED":
            require(row["metrics"] is None and row["accepted_nav"] is None,
                    "REJECTION_HAS_NO_METRICS")
            continue
        segment = row["segment"]
        start, end = spec["segments"][segment]
        schedule = [{"signal": day, "execution": calendar[i + 1]}
                    for i, day in enumerate(calendar[:-1]) if start <= day <= end]
        signal_days = {item["signal"] for item in schedule}
        index = scores.index
        observed_index = [[str(day.date()), str(code)] for day, code in index
                          if str(day.date()) in signal_days]
        require(len(schedule) == row["sessions"] and bool(observed_index), "EXECUTION_COVERAGE")
        benchmark = result["market_benchmarks"][segment]
        contract = {
            "schema_version": CONTRACT_SCHEMA,
            **context,
            "dataset_id": materialization["dataset_id"],
            "dataset_contract_sha256": spec["dataset_contract_sha256"],
            "manifest_sha256": materialization["manifest_sha256"],
            "acceptance_sha256": spec["acceptance_sha256"],
            "wiring_only": spec["wiring_only"],
            "segments": spec["segments"], "evaluation_segment": segment,
            "observation_class": "OBSERVED_HISTORY_DEVELOPMENT_VALIDATION",
            "label_basis": materialization["label_basis"],
            "train_label_maturity": "ENDPOINT_AFTER_DECISION_AND_AT_OR_BEFORE_TRAIN_END",
            "score_index_sha256": digest(observed_index),
            "score_rows": len(observed_index),
            "execution_schedule_sha256": digest(schedule), "sessions": len(schedule),
            "initial_cash": row["initial_cash"], "costs": spec["costs"],
            "valuation_policy": spec.get("valuation_policy", "STRICT_OBSERVED"),
            "engine": "NATIVE_QLIB_0.9.7", "native_sources": row["native_sources"],
            "execution_sources": execution_sources,
            "quote_price_units": row["quote_price_units"],
            "position_amount_units": row["position_amount_units"],
            "market_benchmark": {key: benchmark.get(key) for key in (
                "state", "instrument", "source_sha256", "initial_cash_fraction", "policy_id",
            )},
        }
        key = segment + "/" + row["policy_id"]
        if native and "label_binding" in materialization:
            contract["label_recipe"] = materialization["label_binding"]["recipe"]
            contract["label_projection_sha256"] = materialization["label_binding"][
                "projection_sha256"
            ]
        require(key not in contracts, "DUPLICATE_PORTFOLIO")
        contract = display_numbers(copy.deepcopy(contract))
        contracts[key] = {"contract": contract, "group_id": digest(contract)}
    return contracts


def comparison_projection(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Input documents must already pass the queue's sealed-completion checks."""
    groups: dict[str, dict[str, Any]] = {}
    excluded = []
    for job in jobs:
        result = job.get("result")
        contracts = result.get("comparison_contracts") if isinstance(result, dict) else None
        if job["state"] not in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"} or contracts is None:
            excluded.append({"job_id": job["job_id"], "run_id": job["run_id"],
                             "state": job["state"], "status": job["status"],
                             "reason": "NO_VERIFIED_COMPARISON_CONTRACT", "metrics": None,
                             "rank": None})
            continue
        assert isinstance(result, dict)
        require(isinstance(contracts, dict), "CONTRACTS_OBJECT")
        for row in result["portfolio_runs"]:
            if row["state"] == "REJECTED":
                require(row["metrics"] is None and row["accepted_nav"] is None,
                        "REJECTION_HAS_NO_METRICS")
                excluded.append({"job_id": job["job_id"], "run_id": job["run_id"],
                                 "segment": row["segment"], "policy_id": row["policy_id"],
                                 "state": "REJECTED", "status": {
                                     "error_code": row["reason"],
                                     "rejection_session": row["rejection_session"],
                                 }, "metrics": None, "rank": None})
                continue
            key = row["segment"] + "/" + row["policy_id"]
            binding = contracts[key]
            group_id, contract = binding["group_id"], binding["contract"]
            require(group_id == digest(contract), "CONTRACT_DIGEST")
            group = groups.setdefault(group_id, {"group_id": group_id, "contract": contract,
                                                 "rows": []})
            require(group["contract"] == contract, "CONTRACT_COLLISION")
            group["rows"].append({
                "job_id": job["job_id"], "run_id": job["run_id"],
                "algorithm_run_id": result["run_id"], "model_ref": result["model_ref"],
                "factor_ids": job["spec"]["factor_ids"], "model_id": job["spec"]["model_id"],
                "model_mode": job["spec"]["model_mode"],
                **{key: job["spec"][key] for key in (
                    "feature_set_id", "feature_recipe", "processor_recipe_id", "label_id",
                    "policy_parameters"
                ) if key in job["spec"]},
                "segment": row["segment"], "policy_id": row["policy_id"],
                **({"policy_parameter_binding": row["policy_parameter_binding"]}
                   if "policy_parameter_binding" in row else {}),
                "metrics": row["metrics"], "annual_performance": row.get("annual_performance"),
                "execution_diagnostics": row.get("execution_diagnostics"),
                "valuation_diagnostics": row.get("valuation_diagnostics"),
                "market_excess_total_return_net": row.get("market_excess_total_return_net"),
                "market_benchmark_state": row.get("market_benchmark_state"),
                "diagnostics": result["diagnostics"].get(row["segment"]),
                "rank": None,
            })
    return {**AUTHORITY, "schema_version": SCHEMA, "groups": list(groups.values()),
            "excluded": excluded, "ranking": "NONE",
            "verification_mode": "SEALED_COMPLETION_PROJECTION",
            "model_activation": False, "paper_admission": False,
            "limitations": ["OBSERVED_HISTORY_NOT_UNSEEN_OR_PAPER_EVIDENCE",
                            "NO_RANKING_ACROSS_INCOMPATIBLE_GROUPS",
                            "FAILED_OR_MISSING_RESULTS_ARE_NEVER_ZERO"]}
