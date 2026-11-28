"""Strict frozen research plans and adapters to existing allowed request specs.

No registry, job submission, arbitrary imports, fitting, ACTIVE mutation or gateway
access. A pending composition can be recorded, but cannot produce a runnable
adapter. READY/source freshness and actual bytes remain worker admission gates.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Any, cast

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research.factor_strategy_backtest import (
    KIND as FACTOR_BACKTEST_KIND,
)
from qtrade.research.factor_strategy_backtest import (
    REQUEST_SCHEMA as FACTOR_BACKTEST_SCHEMA,
)
from qtrade.research.factor_strategy_backtest import validate_request as validate_backtest_request
from qtrade.research.factor_strategy_catalog import preview_from_catalog
from qtrade.research.factor_strategy_contract import preview_strategy
from qtrade.research.model_registry import checked_document
from qtrade.research.platform_catalog import (
    SPEC_SCHEMA,
    copy_json,
    portable_json,
    support,
    validate_platform_catalog,
)
from qtrade.research.workflow import digest, validate_spec

SCHEMA = "qtrade.experiment-plan.v1"
SPEC_FIELDS = {"schema_version", "name", "data_version_id", "signal", "portfolio", "execution",
               "segments", "label", "budget", "seed", "live_trading_enabled"}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("EXPERIMENT_PLAN_" + code)


def plan_identity(value: dict[str, Any]) -> str:
    return digest({key: item for key, item in value.items()
                   if key not in {"evidence_sha256", "plan_sha256"}})


def _decimal(value: Any, lower: str, upper: str) -> None:
    require(type(value) is str and re.fullmatch(
        r"(?:0|[1-9]\d{0,9})(?:\.\d{1,8})?", value) is not None, "DECIMAL_STRING")
    require(Decimal(lower) <= Decimal(value) <= Decimal(upper), "NUMBER_RANGE")
    require(value == format(Decimal(value).normalize(), "f"), "DECIMAL_CANONICAL")


def _reference(value: Any, *, evaluation: bool = False) -> None:
    names = ({"evaluation_id", "specification_sha256", "report_manifest_sha256"} if evaluation
             else {"factor_id", "factor_version", "definition_sha256"})
    require(type(value) is dict and set(value) == names, "REFERENCE_FIELDS")
    identity_key = "evaluation_id" if evaluation else "factor_id"
    require(type(value[identity_key]) is str and re.fullmatch(
        r"factor-eval-[a-f0-9]{32}" if evaluation else
        r"qtrade\.(?:price\.(?:momentum20|reversal5|lowvol20)|composite\.multifactor_equal_rank)",
        value[identity_key]) is not None, "REFERENCE_ID")
    require(all(type(value[key]) is str and re.fullmatch(r"[a-f0-9]{64}", value[key])
                for key in names - {identity_key}), "REFERENCE_HASH")


def validate_plan_spec(value: Any) -> dict[str, Any]:
    value = copy_json(value)
    require(type(value) is dict and set(value) == SPEC_FIELDS
            and value["schema_version"] == SPEC_SCHEMA, "SPEC_FIELDS")
    require(value["live_trading_enabled"] is False, "LIVE_DISABLED_REQUIRED")
    require(type(value["name"]) is str and re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,59}", value["name"]) is not None, "NAME")
    require(type(value["data_version_id"]) is str and re.fullmatch(
        r"[a-f0-9]{64}", value["data_version_id"]) is not None, "DATA_VERSION")
    require(type(value["seed"]) is int and 0 <= value["seed"] <= 2**31 - 1, "SEED")
    signal = value["signal"]
    require(type(signal) is dict, "SIGNAL")
    kind = signal.get("kind")
    if kind == "MODEL":
        require(set(signal) == {"kind", "model_id", "feature_set", "feature_count"}
                and signal["model_id"] in {"linear", "lightgbm"}
                and signal["feature_set"] == "Alpha158"
                and type(signal["feature_count"]) is int and signal["feature_count"] == 158,
                "MODEL_ALPHA158_ONLY")
    elif kind == "FACTOR":
        require(set(signal) == {"kind", "factor_ref", "evaluation_ref"}, "FACTOR_SIGNAL")
        _reference(signal["factor_ref"])
        _reference(signal["evaluation_ref"], evaluation=True)
    elif kind == "COMPOSITION":
        require(set(signal) == {"kind", "factor_refs", "model_id", "method"}
                and signal["method"] == "EQUAL_RANK" and signal["model_id"] in (
                    None, "linear", "lightgbm") and type(signal["factor_refs"]) is list
                and 1 <= len(signal["factor_refs"]) <= 4, "COMPOSITION")
        for reference in signal["factor_refs"]:
            _reference(reference)
        require(len({digest(row) for row in signal["factor_refs"]})
                == len(signal["factor_refs"]), "COMPOSITION_DUPLICATES")
    else:
        require(False, "SIGNAL_KIND")
    portfolio = value["portfolio"]
    require(type(portfolio) is dict and set(portfolio) == {
        "method", "topk", "n_drop", "hold_thresh", "risk_degree"}
        and portfolio["method"] in {"TopkDropout", "EqualWeight"}, "PORTFOLIO")
    for key, low, high in (("topk", 1, 100), ("n_drop", 1, 20), ("hold_thresh", 2, 20)):
        require(type(portfolio[key]) is int and low <= portfolio[key] <= high, "PORTFOLIO_RANGE")
    require(portfolio["n_drop"] <= portfolio["topk"], "PORTFOLIO_DROP")
    _decimal(portfolio["risk_degree"], "0.1", "0.95")
    execution = value["execution"]
    require(type(execution) is dict and set(execution) == {
        "buy_cost_bps", "sell_cost_bps", "min_cost", "initial_cash", "slippage_bps"}, "EXECUTION")
    for key, low_s, high_s in (("buy_cost_bps", "1", "100"), ("sell_cost_bps", "1", "100"),
        ("min_cost", "0", "100"), ("initial_cash", "100000", "100000000"),
        ("slippage_bps", "0", "0")):
        _decimal(execution[key], low_s, high_s)
    segments = value["segments"]
    require(type(segments) is dict and set(segments) == {"train", "valid", "test"}, "SEGMENTS")
    for pair in segments.values():
        require(type(pair) is list and len(pair) == 2 and all(type(day) is str
            and date.fromisoformat(day).isoformat() == day for day in pair)
            and pair[0] < pair[1], "SEGMENT_DATES")
    require(segments["train"][1] < segments["valid"][0]
            and segments["valid"][1] < segments["test"][0], "SEGMENT_OVERLAP")
    label = value["label"]
    require(type(label) is dict and set(label) == {"kind", "horizon_sessions"}
            and label["kind"] in {"OPEN_TO_OPEN", "RAW_CLOSE_TO_CLOSE"}
            and type(label["horizon_sessions"]) is int and 1 <= label["horizon_sessions"] <= 20,
            "LABEL")
    budget = value["budget"]
    require(type(budget) is dict and set(budget) == {"max_runtime_seconds", "max_score_rows"},
            "BUDGET")
    for key, high in (("max_runtime_seconds", 3600), ("max_score_rows", 100_000)):
        require(type(budget[key]) is int and 1 <= budget[key] <= high, "BUDGET_RANGE")
    return cast(dict[str, Any], value)


def freeze_experiment_plan(spec: Any, catalog: Any) -> dict[str, Any]:
    """Freeze a valid selection; unsupported combinations get no runnable adapter.

    Model plans adapt to the existing workflow specification. Factor plans adapt
    to exact published registration templates; independent portfolio execution
    still requires the saved registration/strategy refs, not guessed identities.
    """
    spec = validate_plan_spec(spec)
    catalog = validate_platform_catalog(catalog)
    choices = [row for row in catalog["datasets"]
               if row["data_version_id"] == spec["data_version_id"]]
    require(len(choices) == 1, "DATASET_NOT_PUBLISHED")
    dataset = choices[0]
    binding, calendar = dataset["data_binding"], dataset["calendar"]
    segments, label = spec["segments"], spec["label"]
    require(binding["start"] <= segments["train"][0]
            and segments["test"][1] <= binding["actual_end"], "DATA_DATE_RANGE")
    horizon = label["horizon_sessions"]
    if calendar is not None:
        require(all(day in calendar for pair in segments.values() for day in pair),
                "SPLIT_NOT_SESSION")
        for left, right in (("train", "valid"), ("valid", "test")):
            require(calendar.index(segments[left][1]) + horizon
                    < calendar.index(segments[right][0]), "LABEL_PURGE_GAP")
    checks: dict[str, Any] = {"data_binding": "PUBLISHED_QUALIFIED_METADATA",
        "actual_ready_files": "WORKER_REVALIDATION_REQUIRED",
        "calendar": "VERIFIED" if calendar is not None else "WORKER_REVALIDATION_REQUIRED",
        "warmup": "NOT_APPLICABLE", "budget": "NO_EXECUTABLE_ADAPTER"}
    adapter: dict[str, Any] = {"kind": "UNSUPPORTED"}
    capability = support("PENDING", [], "COMPOSITION_ADAPTER_NOT_IMPLEMENTED")
    required_fields: list[str] = []
    lookback = 0
    signal = spec["signal"]
    if signal["kind"] == "MODEL":
        require(label == {"kind": "OPEN_TO_OPEN", "horizon_sessions": 2}, "MODEL_LABEL_FIXED")
        bases = [row for row in catalog["workflow_defaults"] if row["model"] == signal["model_id"]
                 and row["data_binding"] == binding]
        require(len(bases) == 1, "MODEL_DATA_PATH_UNPUBLISHED")
        lookback = 60
        required_fields = ["open", "high", "low", "close", "volume", "vwap"]
        if calendar is not None:
            require(calendar.index(segments["train"][0]) >= lookback, "MODEL_WARMUP_REQUIRED")
            checks["warmup"] = "60_PRIOR_EXCHANGE_SESSIONS"
        else:
            checks["warmup"] = "WORKER_60_PRIOR_EXCHANGE_SESSIONS_REQUIRED"
        workflow_spec = copy_json(bases[0])
        workflow_spec.update(name=spec["name"], segments=segments, seed=spec["seed"])
        workflow_spec.update({key: value for key, value in spec["portfolio"].items()
                              if key != "method"})
        workflow_spec["risk_degree"] = float(spec["portfolio"]["risk_degree"])
        workflow_spec.update({key: float(value) for key, value in spec["execution"].items()
                              if key != "slippage_bps"})
        workflow_spec = validate_spec(workflow_spec)
        if spec["portfolio"]["method"] == "TopkDropout":
            adapter = {"kind": "MODEL_WORKFLOW_REQUEST", "workflow_spec": workflow_spec,
                       "budget_enforced": False}
            checks["budget"] = "NOT_ENFORCED_BY_MODEL_WORKFLOW"
            capability = support("LOCAL_ADAPTER_ONLY", ["MODEL_TRAIN_BACKTEST"],
                                 "IMPORT_EXISTING_MODEL_WORKFLOW_WITHOUT_PLAN_BUDGET_ENFORCEMENT")
    elif signal["kind"] == "FACTOR":
        templates = [row for row in catalog["factor_templates"]
            if row["spec"]["factor_ref"] == signal["factor_ref"]
            and row["spec"]["evaluation_ref"] == signal["evaluation_ref"]
            and row["evaluation_context"]["data_binding"] == binding]
        require(len(templates) == 1 and calendar is not None, "EXACT_FACTOR_EVALUATION_REQUIRED")
        template = templates[0]
        definition, context = template["factor_definition"], template["evaluation_context"]
        require(label == {"kind": "RAW_CLOSE_TO_CLOSE", "horizon_sessions":
                context["label"]["horizon_sessions"]}, "FACTOR_DIAGNOSTIC_LABEL_FIXED")
        lookback, required_fields = definition["required_closes"] - 1, definition["input_fields"]
        require(calendar.index(context["decision_scope"]["first_session"]) >= lookback,
                "FACTOR_WARMUP_REQUIRED")
        require(context["decision_scope"]["count"] * len(context["instruments"])
                <= spec["budget"]["max_score_rows"], "SCORE_ROW_BUDGET")
        checks["warmup"] = "EXACT_EXISTING_FACTOR_LOOKBACK"
        if spec["portfolio"]["method"] == "TopkDropout":
            factor_spec = {**template["spec"], "name": spec["name"], "segments": segments,
                           "portfolio": spec["portfolio"], "execution": spec["execution"]}
            frozen = preview_strategy(template, factor_spec, calendar=calendar)
            adapter = {"kind": "FACTOR_REGISTRATION_REQUEST", "factor_spec": factor_spec,
                "expected_strategy_version": frozen["strategy_version"],
                "expected_contract_sha256": frozen["evidence_sha256"],
                "expected_catalog_sha256": catalog["factor_catalog_sha256"],
                "budget_enforced": False}
            checks["budget"] = "SCORE_ROW_BOUND_VERIFIED_RUNTIME_NOT_ENFORCED_BY_REGISTRATION"
            capability = support("SUPPORTED", ["FACTOR_REGISTRATION"],
                                 "REGISTRATION_ONLY_NATIVE_BACKTEST_REQUIRES_EXACT_SAVED_REFS")
    else:
        published = {digest(row["reference"]) for row in catalog["factors"]}
        require(all(digest(row) in published for row in signal["factor_refs"]),
                "COMPOSITION_FACTOR_UNPUBLISHED")
        required_fields = ["close"]
    if spec["portfolio"]["method"] == "EqualWeight":
        capability = support("PENDING", [], "EQUAL_WEIGHT_UNIFIED_PLAN_ADAPTER_NOT_IMPLEMENTED")
    body = {**AUTHORITY, "schema_version": SCHEMA, "catalog_sha256": catalog["catalog_sha256"],
        "spec": spec, "support": capability, "adapter": adapter, "checks": checks,
        "required_fields": required_fields, "lookback_sessions": lookback,
        "execution_required_fields": ["open", "high", "low", "close", "volume", "vwap",
            "factor", "amount", "buy_block", "sell_block", "capacity", "change"],
        "limitations": [*catalog["limitations"], "PLAN_PREVIEW_IS_NOT_JOB_ACCEPTANCE",
            "FACTOR_DIAGNOSTIC_LABEL_DIFFERS_FROM_MODEL_LABEL",
            "RESOURCE_BUDGET_IS_A_DECLARATION_EXISTING_RUNNER_LIMITS_STILL_APPLY"],
        "submission_ready": False,
        "model_activation": False, "paper_admission": False, "active_model_mutation": False}
    body = portable_json(body)
    return signed({**body, "plan_sha256": plan_identity(body)})


def factor_registration_preview(plan: dict[str, Any],
                                factor_catalog: dict[str, Any]) -> dict[str, Any]:
    """Optional final adapter check against the original existing publication."""
    require(plan.get("schema_version") == SCHEMA and plan.get("plan_sha256") == plan_identity(plan),
            "PLAN_IDENTITY")
    require(plan["adapter"]["kind"] == "FACTOR_REGISTRATION_REQUEST", "FACTOR_ADAPTER_REQUIRED")
    require(factor_catalog.get("catalog_sha256") == plan["adapter"]["expected_catalog_sha256"],
            "FACTOR_CATALOG_CHANGED")
    return preview_from_catalog(factor_catalog, plan["adapter"]["factor_spec"])


def build_factor_backtest_request(plan: Any, registration_receipt: Any, *, job_id: str,
                                 actor: str, source_revision: str) -> dict[str, Any]:
    """Adapt exact saved registration refs for the existing isolated CLI only.

    The original runner still resolves StrategyRegistry/job association, archived
    report, source bytes and READY files. This signed receipt is evidence of an
    earlier registration, never a current lifecycle or worker-readiness grant.
    No queue submission occurs, and the old request schema remains unchanged.
    """
    plan, receipt = copy_json(plan), copy_json(registration_receipt)
    require(type(plan) is dict and type(receipt) is dict, "DOCUMENT_REQUIRED")
    checked_document(plan)
    checked_document(receipt)
    require(plan.get("schema_version") == SCHEMA and plan.get("plan_sha256") == plan_identity(plan)
            and all(type(plan.get(key)) is type(expected) and plan[key] == expected
                    for key, expected in AUTHORITY.items()), "PLAN_IDENTITY")
    adapter = plan.get("adapter", {})
    require(adapter.get("kind") == "FACTOR_REGISTRATION_REQUEST", "FACTOR_ADAPTER_REQUIRED")
    spec = adapter["factor_spec"]
    require(receipt.get("schema_version") == "qtrade.factor-strategy-registration.v1"
            and receipt.get("state") == "COMPLETE" and receipt.get("registration_only") is True
            and receipt.get("status") == "EXPERIMENT" and receipt.get("role") == "NONE"
            and receipt.get("paper_admission") is False
            and receipt.get("model_activation") is False,
            "REGISTRATION_RESEARCH_ONLY")
    require(receipt.get("strategy_version") == adapter["expected_strategy_version"]
            and receipt.get("contract_sha256") == adapter["expected_contract_sha256"]
            and receipt.get("factor_spec_sha256") == digest(spec)
            and receipt.get("data_version_id") == plan["spec"]["data_version_id"]
            and receipt.get("factor_ref") == spec["factor_ref"]
            and receipt.get("evaluation_ref") == spec["evaluation_ref"],
            "REGISTRATION_EXACT_PLAN_REQUIRED")
    return validate_backtest_request({"schema_version": FACTOR_BACKTEST_SCHEMA,
        "kind": FACTOR_BACKTEST_KIND, "job_id": job_id, "actor": actor,
        "strategy_id": receipt["strategy_id"], "strategy_version": receipt["strategy_version"],
        "strategy_contract_sha256": receipt["contract_sha256"],
        "registration_job_id": receipt["job_id"], "data_version_id": receipt["data_version_id"],
        "source_revision": source_revision, "live_trading_enabled": False})
