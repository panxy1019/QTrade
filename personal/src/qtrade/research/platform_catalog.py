"""Pure capability views over existing research identities, never another registry.

Reuse audit: FactorRegistry definitions/evaluation templates and qualified READY
bindings remain authoritative. The workflow allowlist owns Alpha158 models and
TopkDropout. Existing native factor execution is a local adapter; this view adds
no worker kind, import mechanism, activation, gateway or publication authority.
"""
from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal
from typing import Any, cast

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import qlib_feature_model as qlib_model
from qtrade.research.factor_strategy_catalog import validate_catalog as factor_catalog_check
from qtrade.research.model_registry import checked_document
from qtrade.research.strategy_contract import FEATURE_SET_VERSION, validate_data_binding
from qtrade.research.workflow import LIMITATIONS, canonical, capabilities, digest, validate_spec
from qtrade.research.workflow import SCHEMA as WORKFLOW_SCHEMA

SCHEMA = "qtrade.research-platform-catalog.v1"
SPEC_SCHEMA = "qtrade.experiment-plan-spec.v1"
MAX_BYTES = 2_000_000
READ_ANNOTATIONS = {
    "worker_fresh", "expected_complete_day", "frozen_data_current",
    "publication_available", "checked_at",
}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("PLATFORM_CATALOG_" + code)


def copy_json(value: Any) -> Any:
    cells = 0

    def visit(item: Any, depth: int) -> None:
        nonlocal cells
        cells += 1
        require(cells <= 150_000 and depth <= 30, "TREE_BOUND")
        if type(item) is dict:
            require(all(type(key) is str for key in item), "JSON_KEYS")
            for child in item.values():
                visit(child, depth + 1)
        elif type(item) is list:
            for child in item:
                visit(child, depth + 1)
        else:
            require(item is None or type(item) in (str, int, float, bool), "JSON_TYPE")

    visit(value, 0)
    raw = canonical(value)
    require(len(raw) <= MAX_BYTES, "BYTE_BOUND")
    return json.loads(raw)


def support(status: str, modes: list[str], reason: str) -> dict[str, Any]:
    return {"status": status, "modes": modes, "reason": reason}


def portable_json(value: Any) -> Any:
    """Normalize only new-schema numbers to the JS/Python shared JSON range.

    Original signed source documents are checked before this transformation.
    Monetary values in plan specs remain canonical decimal strings. Adapter
    numeric values stay compatible with the existing workflow validator.
    """
    if type(value) is dict:
        return {key: portable_json(item) for key, item in value.items()}
    if type(value) is list:
        return [portable_json(item) for item in value]
    if type(value) is float:
        require(value == 0 or 0.0001 <= abs(value) <= 10**15, "NUMBER_PORTABLE_RANGE")
        return int(value) if value.is_integer() else value
    return value


def catalog_identity(value: dict[str, Any]) -> str:
    return digest({key: item for key, item in value.items()
                   if key not in {"evidence_sha256", "catalog_sha256"}})


def validate_platform_catalog(value: Any) -> dict[str, Any]:
    value = copy_json(value)
    require(type(value) is dict and value.get("schema_version") == SCHEMA, "SCHEMA")
    checked_document(value)
    require(all(type(value.get(key)) is type(expected) and value[key] == expected
                for key, expected in AUTHORITY.items()), "AUTHORITY")
    require(value.get("catalog_sha256") == catalog_identity(value), "IDENTITY")
    for key in ("datasets", "factors", "models", "strategy_templates", "factor_templates",
                "workflow_defaults", "plan_defaults", "model_artifacts"):
        require(type(value.get(key)) is list, "COLLECTIONS")
    require(value.get("model_activation") is False and value.get("paper_admission") is False
            and value.get("active_model_mutation") is False, "RESEARCH_ONLY")
    return cast(dict[str, Any], value)


def _calendar(value: Any, binding: dict[str, Any]) -> list[str] | None:
    if value is None:
        return None
    require(type(value) is list and 1 <= len(value) <= 4096
            and all(type(day) is str and date.fromisoformat(day).isoformat() == day
                    for day in value) and value == sorted(set(value))
            and value[0] == binding["start"] and value[-1] == binding["actual_end"],
            "CALENDAR")
    return cast(list[str], value)


def _default(spec: dict[str, Any], signal: dict[str, Any], *, factor: bool) -> dict[str, Any]:
    if factor:
        portfolio, execution = spec["portfolio"], spec["execution"]
    else:
        portfolio = {"method": "TopkDropout", **{key: spec[key] for key in (
            "topk", "n_drop", "hold_thresh")},
            "risk_degree": format(Decimal(str(spec["risk_degree"])).normalize(), "f")}
        execution = {key: format(Decimal(str(spec[key])).normalize(), "f") for key in (
            "buy_cost_bps", "sell_cost_bps", "min_cost", "initial_cash")}
        execution["slippage_bps"] = "0"
    return {"schema_version": SPEC_SCHEMA, "name": spec["name"],
        "data_version_id": "", "signal": signal, "portfolio": portfolio,
        "execution": execution, "segments": spec["segments"], "label": {},
        "budget": {"max_runtime_seconds": 3600, "max_score_rows": 100_000},
        "seed": spec.get("seed", 20261026), "live_trading_enabled": False}


def build_platform_catalog(*, factor_catalog: dict[str, Any] | None = None,
                           workflow_catalog: dict[str, Any] | None = None,
                           model_catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    """Adapt supplied verified publications; no paths, network or mutable heads.

    A missing source yields explicit unavailable capabilities. Invalid supplied
    metadata fails closed. Signatures identify supplied bytes, not local archive
    admission; every execution still needs the existing worker revalidation.
    """
    datasets: dict[str, dict[str, Any]] = {}
    factors: dict[str, dict[str, Any]] = {}
    templates: list[dict[str, Any]] = []
    defaults: list[dict[str, Any]] = []
    plans: list[dict[str, Any]] = []
    revision: str | None = None
    factor_catalog_sha256: str | None = None

    def add_dataset(binding: Any, calendar: Any = None) -> dict[str, Any]:
        binding = validate_data_binding(binding)
        identity = binding["data_version_id"]
        calendar = _calendar(calendar, binding)
        if identity in datasets:
            require(datasets[identity]["data_binding"] == binding, "DATA_BINDING_CONFLICT")
            previous = datasets[identity]["calendar"]
            require(previous is None or calendar is None or previous == calendar,
                    "CALENDAR_CONFLICT")
            if calendar is not None:
                datasets[identity].update(calendar=calendar, calendar_sha256=digest(calendar))
        else:
            datasets[identity] = {"data_version_id": identity, "data_binding": binding,
                "calendar": calendar, "calendar_sha256": digest(calendar) if calendar else None,
                "model_modes": [], "factor_modes": [],
                "limitations": ["METADATA_SELECTION_WORKER_RECHECKS_READY_BYTES",
                                "INTERVAL_UNIVERSE_NOT_RECTANGULAR_HISTORY"]}
        return datasets[identity]

    if factor_catalog is not None:
        source = factor_catalog_check(factor_catalog)
        factor_catalog_sha256 = source["catalog_sha256"]
        for row in source["datasets"]:
            add_dataset(row["data_binding"], row["calendar"])
        templates = source["templates"]
        for template in templates:
            definition, spec = template["factor_definition"], template["spec"]
            reference = spec["factor_ref"]
            key = digest(reference)
            if key not in factors:
                factors[key] = {"id": definition["factor_id"],
                    "version": definition["factor_version"], "reference": reference,
                    "name": definition["alias"], "required_fields": definition["input_fields"],
                    "lookback_sessions": definition["required_closes"] - 1,
                    "parameters": definition["parameters"], "formula": definition["formula"],
                    "support": support("SUPPORTED", ["FACTOR_REGISTRATION"],
                        "EXACT_PUBLISHED_FACTOR_AND_EVALUATION_ONLY"),
                    "limitations": ["EXISTING_FIXED_DEFINITION_PARAMETERS_IMMUTABLE",
                        "REGISTRATION_IS_NOT_PORTFOLIO_EXECUTION"], "selections": []}
            binding = template["evaluation_context"]["data_binding"]
            factors[key]["selections"].append({"data_version_id": binding["data_version_id"],
                "evaluation_ref": spec["evaluation_ref"],
                "template_strategy_version": template["strategy_version"]})
            datasets[binding["data_version_id"]]["factor_modes"] = [
                "FACTOR_REGISTRATION", "FACTOR_BACKTEST_LOCAL"]
            plan = _default(spec, {"kind": "FACTOR", "factor_ref": reference,
                "evaluation_ref": spec["evaluation_ref"]}, factor=True)
            plan["data_version_id"] = binding["data_version_id"]
            label = template["evaluation_context"]["label"]
            plan["label"] = {"kind": "RAW_CLOSE_TO_CLOSE",
                             "horizon_sessions": label["horizon_sessions"]}
            plans.append(plan)

    if workflow_catalog is not None and workflow_catalog.get("publication_available") is not False:
        source = copy_json({key: item for key, item in workflow_catalog.items()
                            if key not in READ_ANNOTATIONS})
        checked_document(source)
        require(source.get("schema_version") == WORKFLOW_SCHEMA, "WORKFLOW_SCHEMA")
        revision = source.get("worker", {}).get("source_revision")
        require(type(revision) is str and re.fullmatch(r"[a-f0-9]{40}", revision) is not None,
                "WORKFLOW_REVISION")
        bases = source.get("strategy_versions", [])
        require(type(bases) is list and len(bases) <= 32, "WORKFLOW_BASES")
        for row in source.get("datasets", []):
            if type(row) is dict and "data_binding" in row:
                add_dataset(row["data_binding"], row.get("calendar"))
        model_bases: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for base in bases:
            checked_document(base)
            require(base.get("schema_version") == "qtrade.qlib-strategy-definition.v1",
                    "WORKFLOW_BASE_SOURCE")
            # The publication also retains old releases and registered custom
            # strategies. They remain historical choices on the existing page;
            # they are not defaults for the currently advertised worker.
            if base.get("source_revision") != revision:
                continue
            spec = validate_spec(base["spec"])
            require("data_binding" in spec and spec["feature_set_version"] == FEATURE_SET_VERSION,
                    "WORKFLOW_BOUND_SPEC_REQUIRED")
            binding = spec["data_binding"]
            identity = binding["data_version_id"]
            require(identity in datasets and datasets[identity]["data_binding"] == binding,
                    "WORKFLOW_DATASET_UNPUBLISHED")
            model_bases.setdefault((identity, spec["model"]), []).append(spec)
        for (identity, model), candidates in sorted(model_bases.items()):
            canonical = [item for item in candidates if item["name"] == "alpha158-" + model]
            choices = {digest(item): item for item in (canonical or candidates)}
            if len(choices) != 1:
                # Never select arbitrary parameters among archived/custom runs.
                datasets[identity]["limitations"].append(
                    "AMBIGUOUS_MODEL_STARTING_POINT_REQUIRES_EXPLICIT_EXISTING_FORM")
                continue
            spec = next(iter(choices.values()))
            datasets[identity]["model_modes"] = ["MODEL_TRAIN_BACKTEST"]
            defaults.append(spec)
            plan = _default(spec, {"kind": "MODEL", "model_id": spec["model"],
                "feature_set": "Alpha158", "feature_count": 158}, factor=False)
            plan.update(data_version_id=identity,
                        label={"kind": "OPEN_TO_OPEN", "horizon_sessions": 2})
            plans.append(plan)

    models = [{**row, "feature_set": "Alpha158", "feature_set_version": FEATURE_SET_VERSION,
        "feature_count": 158,
        "required_fields": ["open", "high", "low", "close", "volume", "vwap"],
        "lookback_sessions": 60,
        "support": support("SUPPORTED" if any(spec["model"] == row["id"]
                                               for spec in defaults) else "PENDING",
            ["MODEL_TRAIN_BACKTEST"] if any(spec["model"] == row["id"]
                                           for spec in defaults) else [],
            "FIXED_ALPHA158_WORKFLOW_ONLY" if any(spec["model"] == row["id"] for spec in defaults)
            else "QUALIFIED_WORKFLOW_SOURCE_REQUIRED"),
        "limitations": ["CUSTOM_FACTOR_FEATURES_HAVE_NO_MODEL_ADAPTER",
                        "TRAIN_ONLY_FITTED_PROCESSORS", "EXISTING_FIXED_HYPERPARAMETERS"]}
        for row in capabilities()["models"]]
    models.append({
        "id": "alpha158-lgbm-close1-pilot", "name": "Alpha158 + LightGBM · close1 pilot",
        "feature_set": "Alpha158", "feature_set_version": "qtrade.alpha158-close1-pilot.v1",
        "feature_count": 158, "lookback_sessions": 60,
        "required_fields": ["open", "high", "low", "close", "volume", "vwap"],
        "parameters": {"model": qlib_model.MODEL, "fit": qlib_model.FIT},
        "label": {"kind": "RAW_CLOSE_TO_CLOSE", "horizon_sessions": 1,
                  "formula": qlib_model.LABEL},
        "official_recipe": qlib_model.OFFICIAL_RECIPE,
        "recipe_overrides": qlib_model.OVERRIDES,
        "support": support("LOCAL_ADAPTER_ONLY", ["RESEARCH_WORKBENCH_PROFILE"],
                           "EXPLICIT_APPROVED_ALPHA158_PROFILE_AND_PILOT_SCOPE_REQUIRED"),
        "limitations": [*qlib_model.LIMITATIONS,
                        "DISTINCT_FROM_LEGACY_OPEN_TO_OPEN_WORKFLOW_RECIPE",
                        "CATALOG_ENTRY_DOES_NOT_PROVE_AN_INSTALLED_OPERATOR_PROFILE"],
    })
    artifacts = []
    if model_catalog is not None:
        source = copy_json(model_catalog)
        checked_document(source)
        require(source.get("schema_version") == "qtrade.online-catalog.v1"
                and type(source.get("models")) is list and len(source["models"]) <= 200,
                "MODEL_CATALOG")
        for row in source["models"]:
            definition = row["definition"]
            checked_document(definition)
            require(definition.get("schema_version") == "qtrade.online-model.v1"
                    and type(definition.get("feature_count")) is int
                    and definition["feature_count"] == 158
                    and definition.get("fitted_restore_verified") is True,
                    "MODEL_ARTIFACT_ALPHA158_REQUIRED")
            artifacts.append({"model_id": definition["model_id"],
                "definition_sha256": definition["evidence_sha256"], "state": row["state"],
                "feature_count": 158, "support": support("LEGACY_OUTPUT", [],
                    "FITTED_ARTIFACT_IS_NOT_A_NEW_HISTORICAL_BACKTEST_REQUEST")})
    body = {**AUTHORITY, "schema_version": SCHEMA, "source_revision": revision,
        "factor_catalog_sha256": factor_catalog_sha256,
        "datasets": sorted(datasets.values(), key=lambda row: row["data_version_id"]),
        "factors": sorted(factors.values(), key=lambda row: (row["id"], row["version"])),
        "models": models, "factor_templates": templates, "workflow_defaults": defaults,
        "plan_defaults": plans, "model_artifacts": artifacts,
        "strategy_templates": [
            {"id": "TopkDropout", "name": "TopkDropout", "parameters": {
                "topk": [1, 100], "n_drop": [1, 20], "hold_thresh": [2, 20],
                "risk_degree": ["0.1", "0.95"]}, "support": support("SUPPORTED",
                ["MODEL_TRAIN_BACKTEST", "FACTOR_REGISTRATION"], "EXISTING_EXECUTION_CONTRACT"),
                "limitations": ["MODEL_TOPK_MINIMUM_10", "NO_AUTOMATIC_PAPER_ADMISSION"]},
            {"id": "EqualWeight", "name": "Equal weight baseline", "parameters": {},
                "support": support("LEGACY_OUTPUT", ["LEGACY_COMPARISON"],
                    "EXISTING_COMPARISON_OUTPUT_NO_UNIFIED_PLAN_ADAPTER"),
                "limitations": ["SAME_SPEC_NEW_ALLOCATION_CONTROL_PENDING"]},
            {"id": "FactorModelComposition", "name": "Factor/model composition", "parameters": {},
                "support": support("PENDING", [], "CUSTOM_FEATURE_AND_COMPOSITION_ADAPTER_PENDING"),
                "limitations": ["A_VALID_SPEC_DOES_NOT_MAKE_A_COMBINATION_EXECUTABLE"]},
            {"id": "FactorBacktest", "name": "Registered factor native backtest", "parameters": {},
                "support": support("LOCAL_ADAPTER_ONLY", ["FACTOR_BACKTEST_LOCAL"],
                    "EXACT_REGISTERED_REFS_REQUIRED_NO_WORKER_QUEUE_KIND"),
                "limitations": ["EXISTING_100000_SCORE_ROW_CAP", "NO_AUTOMATIC_JOB_SUBMISSION"]}],
        "limitations": [*LIMITATIONS, "CATALOG_IS_NOT_LOCAL_ARCHIVE_OR_WORKER_READINESS_PROOF"],
        "model_activation": False, "paper_admission": False, "active_model_mutation": False}
    body = portable_json(body)
    result = signed({**body, "catalog_sha256": catalog_identity(body)})
    return validate_platform_catalog(result)
