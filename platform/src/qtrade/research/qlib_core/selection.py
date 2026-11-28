"""Pure JSON selection validation using the native code-reviewed directories."""

from __future__ import annotations

import json
import math
import re
from datetime import date
from typing import Any, cast

from qtrade.research.workflow import canonical

from . import components, feature_registry, label_registry, policy_parameters, processor_registry

SCHEMA = "qtrade.combinatorial-experiment.v1"
VALUATION_POLICIES = ("STRICT_OBSERVED", "CONFIRMED_SUSPENSION_LAST_MARK")


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_CORE_" + code)


def pin(value: Any) -> bool:
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def validate_selection(value: dict[str, Any]) -> dict[str, Any]:
    """Match the reviewed normalization, without a legacy component enum gate."""
    require(type(value) is dict, "SPEC_OBJECT")
    required = {
        "dataset_id",
        "factor_ids",
        "model_id",
        "policy_ids",
        "segments",
        "portfolio_segments",
        "costs",
        "model_mode",
        "frozen_model_id",
    }
    optional = {
        "schema_version",
        "dataset_contract_sha256",
        "acceptance_sha256",
        "wiring_only",
        "valuation_policy",
        "feature_set_id",
        "preparation_root",
        "preparation_sha256",
        "execution_backend",
        "feature_recipe",
        "processor_recipe_id",
        "label_id",
        "policy_parameters",
    }
    require(required <= set(value) and set(value) <= required | optional, "SPEC_FIELDS")
    spec = json.loads(canonical(value))
    require(spec.get("schema_version", SCHEMA) == SCHEMA, "SPEC_SCHEMA")
    spec["schema_version"] = SCHEMA
    require(
        type(spec["dataset_id"]) is str
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", spec["dataset_id"]) is not None,
        "DATASET_ID",
    )
    feature_set = spec.get("feature_set_id", "legacy9")
    require(feature_set in feature_registry.FEATURE_SET_IDS, "FEATURE_SET")
    require(spec.get("execution_backend", "qlib_core") == "qlib_core", "EXECUTION_BACKEND")
    feature_registry.validate_feature_selection(spec)
    processor_registry.recipe_id(spec)  # Optional and deliberately not inserted for old selections.
    label_registry.label_id(spec)  # Omitted default labels retain original projection bytes.
    components.model(spec["model_id"])
    policies = spec["policy_ids"]
    require(
        type(policies) is list
        and 1 <= len(policies) <= len(components.POLICIES)
        and all(type(item) is str for item in policies)
        and len(policies) == len(set(policies)),
        "POLICY_IDS",
    )
    for identity in policies:
        components.policy(identity)
    policy_parameters.validate(spec)
    from . import execution_alignment

    execution_alignment.validate_selection(spec)
    require(spec["model_mode"] in {"FIT_NEW", "REUSE_FROZEN"}, "MODEL_MODE")
    require(
        (spec["model_mode"] == "FIT_NEW" and spec["frozen_model_id"] is None)
        or (spec["model_mode"] == "REUSE_FROZEN" and pin(spec["frozen_model_id"])),
        "FROZEN_MODEL_ID",
    )
    segments = spec["segments"]
    require(type(segments) is dict and set(segments) == {"train", "valid", "test"}, "SEGMENTS")
    for bounds in segments.values():
        require(
            type(bounds) is list
            and len(bounds) == 2
            and all(type(day) is str and re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) for day in bounds),
            "SEGMENT_DATES",
        )
        try:
            require(
                all(date.fromisoformat(day).isoformat() == day for day in bounds)
                and bounds[0] <= bounds[1],
                "SEGMENT_ORDER",
            )
        except ValueError:
            raise ValueError("QLIB_CORE_SEGMENT_DATES") from None
    require(
        segments["train"][1] < segments["valid"][0] and segments["valid"][1] < segments["test"][0],
        "SEGMENT_OVERLAP",
    )
    names = spec["portfolio_segments"]
    require(
        type(names) is list
        and bool(names)
        and len(names) == len(set(names))
        and all(name in {"valid", "test"} for name in names),
        "PORTFOLIO_SEGMENTS",
    )
    costs = spec["costs"]
    require(
        type(costs) is dict and set(costs) == {"buy_cost_bps", "sell_cost_bps", "min_cost"},
        "COST_FIELDS",
    )
    for raw in costs.values():
        require(type(raw) in {int, float, str} and type(raw) is not bool, "COST_VALUE")
    for key, raw in costs.items():
        try:
            number = float(raw)
        except (ValueError, OverflowError):
            raise ValueError("QLIB_CORE_COST_VALUE") from None
        require(math.isfinite(number) and 0 <= number <= 100, "COST_VALUE")
        costs[key] = number
    require(type(spec.get("wiring_only", False)) is bool, "WIRING_FLAG")
    spec["wiring_only"] = spec.get("wiring_only", False)
    require(
        spec.get("valuation_policy", "STRICT_OBSERVED") in VALUATION_POLICIES, "VALUATION_POLICY"
    )
    for key in ("dataset_contract_sha256", "acceptance_sha256", "preparation_sha256"):
        require(
            key not in spec or pin(spec[key]),
            "PREPARATION_PIN" if key == "preparation_sha256" else key.upper(),
        )
    if "preparation_root" in spec:
        require(
            type(spec["preparation_root"]) is str and bool(spec["preparation_root"]),
            "PREPARATION_ROOT",
        )
    spec["feature_set_id"], spec["execution_backend"] = feature_set, "qlib_core"
    return cast(dict[str, Any], spec)
