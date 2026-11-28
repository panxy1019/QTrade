"""Closed TopkDropout parameters over the existing native strategy factory.

Source/gap audit: the existing controlled factory supplies ordinal tie-breaking
and the actual Qlib TopkDropout subclass. Qlib 0.9.7 reads topk, n_drop,
hold_thresh and risk_degree from public attributes at decision time, without a
constructor-derived cache of those values. Reuse that factory and set only these
four attributes before execution. vn.py gateways do not supply this research
parameter contract; neither Exchange nor historical strategy sources change.

Project defaults are 20/2/2/0.8, explicitly passed by the existing factory. They
are not Qlib's library defaults (hold_thresh=1, risk_degree=0.95). Omission and
{} leave the original factory result untouched without new identity fields.
Any nonempty explicit selection receives a separately versioned identity, even
if its effective values equal the project defaults. This module grants no new
policy or account authority and cannot unquarantine turnover_target_10pct.
"""

from __future__ import annotations

import math
from importlib import import_module
from types import MappingProxyType
from typing import Any

from qtrade.research.workflow import digest

SCHEMA = "qtrade.qlib-core-policy-parameters.v1"
POLICY_ID = "topk_dropout"
QLIB_VERSION = "0.9.7"
SOURCE_FILES = ("src/qtrade/research/qlib_core/policy_parameters.py",)
DEFAULTS = MappingProxyType({"topk": 20, "n_drop": 2, "hold_thresh": 2, "risk_degree": 0.8})
_OMITTED = object()


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("QLIB_CORE_POLICY_PARAMETERS_" + code)


def catalog() -> dict[str, Any]:
    """API-safe metadata. Bounds are controlled admission limits, not tuned optima."""
    return {
        "schema_version": SCHEMA,
        "policy_id": POLICY_ID,
        "qlib_version": QLIB_VERSION,
        "parameters": {
            "topk": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "default": 20,
                "description": "Desired number of names; native eligibility can prevent fills.",
            },
            "n_drop": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "default": 2,
                "maximum_parameter": "topk",
                "description": (
                    "Native dropout count. Zero is forbidden: list[-0:] is the full list."
                ),
            },
            "hold_thresh": {
                "type": "integer",
                "minimum": 1,
                "maximum": 60,
                "default": 2,
                "unit": "completed_native_daily_holding_steps_before_decision",
                "description": "Native minimum holding age before a sell, keeping at least T+1.",
            },
            "risk_degree": {
                "type": "number",
                "exclusive_minimum": 0,
                "maximum": 0.8,
                "default": 0.8,
                "description": (
                    "Native fraction used to size buys from available cash. This is not a "
                    "guaranteed mark-to-market gross-exposure cap after price changes."
                ),
            },
        },
        "relations": [
            "1 <= n_drop <= topk <= 100",
            "1 <= hold_thresh <= 60",
            "0 < risk_degree <= 0.8",
        ],
        "additional_properties": False,
        "strings_booleans_null_nan_infinity_allowed": False,
        "omitted_or_empty": "UNCHANGED_REGISTERED_FACTORY_AND_NO_NEW_IDENTITY_FIELDS",
        "nonempty_explicit": "NEW_PARAMETER_IDENTITY_EVEN_WHEN_EFFECTIVE_DEFAULTS_MATCH",
        "unchanged": [
            "ordinal_tie_bridge",
            "only_tradable_false",
            "forbid_all_trade_at_limit_false",
            "native_exchange",
            "directional_blocks",
            "lot_capacity_costs",
            "valuation_and_accounting_guards",
        ],
        "scope": "RESEARCH_ONLY_NO_POLICY_ADMISSION_ACCOUNT_OR_LIVE_AUTHORITY",
    }


def normalize_parameters(policy_id: str, parameters: Any = _OMITTED) -> dict[str, Any]:
    """Normalize only this field; the caller's policy allowlist still gates every ID.

    Empty/omitted parameters are a no-op for any otherwise admitted policy.
    Nonempty parameters are supported only for topk_dropout. Explicit null is an
    error; bool/string/float values cannot masquerade as integer parameters.
    """
    require(type(policy_id) is str and bool(policy_id), "POLICY_ID")
    if parameters is _OMITTED:
        return {}
    require(type(parameters) is dict, "OBJECT")
    if not parameters:
        return {}
    require(policy_id == POLICY_ID, "UNSUPPORTED_POLICY")
    require(all(type(key) is str and key in DEFAULTS for key in parameters), "FIELDS")
    effective = {**DEFAULTS, **parameters}
    for name, maximum in (("topk", 100), ("n_drop", 100), ("hold_thresh", 60)):
        require(type(effective[name]) is int and 1 <= effective[name] <= maximum, name.upper())
    require(effective["n_drop"] <= effective["topk"], "N_DROP_EXCEEDS_TOPK")
    risk = effective["risk_degree"]
    require(type(risk) in {int, float} and 0 < risk <= 0.8 and math.isfinite(risk), "RISK_DEGREE")
    return {
        key: float(parameters[key]) if key == "risk_degree" else parameters[key]
        for key in DEFAULTS
        if key in parameters
    }


def identity(policy_id: str, parameters: Any = _OMITTED) -> dict[str, Any] | None:
    """Caller adds metadata only when non-None; do not inject defaults into old specs."""
    selected = normalize_parameters(policy_id, parameters)
    if not selected:
        return None
    body = {
        "schema_version": SCHEMA,
        "policy_id": policy_id,
        "parameters": {**DEFAULTS, **selected},
        "admission_schema_sha256": digest(catalog()),
        "qlib_version": QLIB_VERSION,
        "factory": "REGISTERED_ORIGINAL_TOPK_FACTORY_THEN_FOUR_NATIVE_PUBLIC_ATTRIBUTES",
        "explicit_parameter_selection": True,
        "account_or_live_authority": False,
    }
    return {**body, "parameter_version": digest(body)}


def validate(spec: dict[str, Any]) -> None:
    """Validate only policy_parameters and its selected-policy relationship.

    Existing selection admission must still validate every policy_id against
    its directory/quarantine. This function never admits a new policy, and no
    defaults or normalized fields are inserted into spec.
    """
    require(type(spec) is dict, "SPEC_OBJECT")
    selected = spec.get("policy_ids")
    require(
        type(selected) is list
        and bool(selected)
        and all(type(value) is str and value for value in selected)
        and len(selected) == len(set(selected)),
        "SELECTED_POLICIES",
    )
    if "policy_parameters" not in spec:
        return
    values = spec["policy_parameters"]
    require(type(values) is dict, "POLICY_MAP")
    for key, parameters in values.items():
        require(type(key) is str and key == POLICY_ID, "UNSUPPORTED_POLICY")
        require(key in selected, "UNSELECTED_POLICY")
        normalize_parameters(key, parameters)


def _selection(spec: dict[str, Any], policy_id: str) -> dict[str, Any]:
    validate(spec)
    require(type(policy_id) is str and policy_id in spec["policy_ids"], "UNSELECTED_POLICY")
    values = spec.get("policy_parameters", {})
    return normalize_parameters(policy_id, values.get(policy_id, {}))


def metadata(spec: dict[str, Any], policy_id: str) -> dict[str, Any] | None:
    """Parameter axis for task/result/portfolio metadata, never the model identity."""
    return identity(policy_id, _selection(spec, policy_id))


def apply(strategy: Any, spec: dict[str, Any], policy_id: str) -> Any:
    """Apply to an original controlled factory result before native execution.

    Omitted/empty values return the same object with zero imports, attribute
    reads, mutations or audit additions. Explicit values fail before execution
    if native class/defaults/flags drift. The caller retains factory selection,
    source closure, parameter metadata and unchanged Exchange/accounting guards.
    """
    # The original low-level portfolio boundary did not require policy_ids in
    # its already resolved per-policy spec. Preserve that exact omitted path.
    if "policy_parameters" not in spec:
        return strategy
    selected = _selection(spec, policy_id)
    if not selected:
        return strategy
    require(import_module("qlib").__version__ == QLIB_VERSION, "AUDITED_QLIB097_REQUIRED")
    native = import_module("qlib.contrib.strategy.signal_strategy").TopkDropoutStrategy
    require(isinstance(strategy, native), "NATIVE_TOPK_CLASS")
    require(
        all(
            type(getattr(strategy, key, None)) is type(value) and getattr(strategy, key) == value
            for key, value in DEFAULTS.items()
        ),
        "ORIGINAL_DEFAULTS_CHANGED",
    )
    require(
        strategy.only_tradable is False and strategy.forbid_all_trade_at_limit is False,
        "ORIGINAL_DIRECTION_FLAGS_CHANGED",
    )
    # Qlib 0.9.7 consumes these attributes directly in generate_trade_decision.
    # Keep its native decision algorithm, signal object and execution path.
    for key, value in selected.items():
        setattr(strategy, key, value)
    return strategy
