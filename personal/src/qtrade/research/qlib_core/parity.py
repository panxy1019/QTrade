"""Read-only M1 comparisons of verified historical and native research archives.

This sidecar never fits, predicts, replays a portfolio, rewrites an archive, or
changes a tolerance after observing a result.  It compares actual archived
events, including partial rejected attempts.  The 200-stock mode is deliberately
an input comparison: a 4,422-stock fitted model is not a 200-stock fitted model.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from qtrade.research import combinatorial_execution as legacy
from qtrade.research import library_models
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

from .contract import plain_path, read_json, write_once

SCHEMA = "qtrade.qlib-core-migration-parity.v1"
THRESHOLDS = {
    "features_labels_masks_endpoints_execution_status_and_indices": "EXACT",
    "processor_state_and_fit_indices": "EXACT_FOR_IDENTICAL_FIT_SCOPE",
    "ridge_score_absolute_tolerance": 1e-12,
    "cash_and_nav_absolute_tolerance_cny": 1e-6,
    "other_event_values_quantities_prices_fees_and_holding_ages": "EXACT",
    "relative_tolerance": 0,
    "nan_policy": "SAME_LOCATION_MISSING_IS_EQUAL_NO_FILL",
}
EXAMPLE_LIMIT = 20
MONEY_FIELDS = {"cash", "net_asset_value", "account", "accepted_nav"}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_CORE_PARITY_" + code)


def _display(value: Any) -> str | None:
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return str(value.isoformat())
    if hasattr(value, "item"):
        value = value.item()
    return repr(value)


def _sidecar_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", name)


def compare_frame(
    left: Any,
    right: Any,
    output: Path,
    name: str,
    *,
    column_tolerances: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compare every common cell and preserve every changed row/cell to Parquet."""
    require(left.index.is_unique and right.index.is_unique, "DUPLICATE_FRAME_INDEX")
    require(left.columns.is_unique and right.columns.is_unique, "DUPLICATE_FRAME_COLUMNS")
    output.mkdir(parents=True, exist_ok=True)
    prefix = _sidecar_name(name)
    left_only = left.index.difference(right.index, sort=False)
    right_only = right.index.difference(left.index, sort=False)
    for suffix, index in (("legacy-only", left_only), ("native-only", right_only)):
        if len(index):
            index.to_frame(index=False).to_parquet(output / f"{prefix}-{suffix}-rows.parquet")
    common = left.index.intersection(right.index, sort=False)
    columns = [column for column in left.columns if column in right.columns]
    a, b = left.loc[common, columns], right.loc[common, columns]
    exact = (a.eq(b) | (a.isna() & b.isna())).fillna(False).to_numpy(dtype=bool)
    allowed = exact.copy()
    maxima = {}
    for offset, column in enumerate(columns):
        tolerance = (column_tolerances or {}).get(str(column), 0)
        if pd.api.types.is_numeric_dtype(a[column]) and pd.api.types.is_numeric_dtype(b[column]):
            x, y = a[column].to_numpy(dtype=float), b[column].to_numpy(dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            maxima[str(column)] = (
                float(np.max(np.abs(x[finite] - y[finite]))) if finite.any() else None
            )
            if tolerance:
                allowed[:, offset] = np.isclose(x, y, rtol=0, atol=tolerance, equal_nan=True)
    changed_rows, changed_columns = np.nonzero(~exact)
    examples = []
    if len(changed_rows):
        # Strings preserve exact scalar repr across mixed timestamp/bool/numeric
        # columns. These are complete differences, not just the examples below.
        details = common.to_frame(index=False).iloc[changed_rows].reset_index(drop=True)
        details.columns = details.columns.map(str)
        details["column"] = [str(columns[i]) for i in changed_columns]
        details["legacy_value"] = [
            _display(value) for value in a.to_numpy()[changed_rows, changed_columns]
        ]
        details["native_value"] = [
            _display(value) for value in b.to_numpy()[changed_rows, changed_columns]
        ]
        details["exceeds_tolerance"] = ~allowed[changed_rows, changed_columns]
        details.to_parquet(output / f"{prefix}-cell-differences.parquet")
        examples = details.head(EXAMPLE_LIMIT).astype(object).where(pd.notna(details), None)
        examples = [
            {key: _display(value) for key, value in row.items()}
            for row in examples.to_dict("records")
        ]
    dtype_differences = {
        str(column): {"legacy": str(a[column].dtype), "native": str(b[column].dtype)}
        for column in columns
        if a[column].dtype != b[column].dtype
    }
    index_dtypes_equal = list(left.index.to_frame(index=False).dtypes.map(str)) == list(
        right.index.to_frame(index=False).dtypes.map(str)
    )
    structure_equal = (
        not len(left_only)
        and not len(right_only)
        and left.index.equals(right.index)
        and left.index.names == right.index.names
        and index_dtypes_equal
        and left.columns.equals(right.columns)
        and not dtype_differences
    )
    beyond = int((~allowed).sum())
    state = (
        "DIFFERENT"
        if not structure_equal or beyond
        else ("WITHIN_TOLERANCE" if len(changed_rows) else "EXACT")
    )
    return {
        "state": state,
        "legacy_rows": len(left),
        "native_rows": len(right),
        "common_rows": len(common),
        "legacy_only_rows": len(left_only),
        "native_only_rows": len(right_only),
        "legacy_columns": list(left.columns),
        "native_columns": list(right.columns),
        "ordered_indices_equal": left.index.equals(right.index),
        "index_names_equal": left.index.names == right.index.names,
        "index_dtypes_equal": index_dtypes_equal,
        "dtype_differences": dtype_differences,
        "changed_cells": len(changed_rows),
        "cells_exceeding_tolerance": beyond,
        "maximum_absolute_difference_by_column": maxima,
        "column_absolute_tolerances": column_tolerances or {},
        "examples": examples,
        "examples_limit": EXAMPLE_LIMIT,
        "all_cell_differences_preserved": True,
        "reason": "STRUCTURE_DTYPE_OR_VALUE_DIFFERENCE" if state == "DIFFERENT" else None,
    }


def compare_events(left: Any, right: Any, output: Path, name: str) -> dict[str, Any]:
    """Keep list order and categorical values; only cash/NAV fields have a tolerance."""
    output.mkdir(parents=True, exist_ok=True)
    details: list[dict[str, Any]] = []
    changed, beyond = 0, 0
    maxima: dict[str, float] = {}

    def record(
        path: str,
        a: Any,
        b: Any,
        reason: str,
        *,
        difference: float | None = None,
        tolerance: float = 0,
    ) -> None:
        nonlocal changed, beyond
        changed += 1
        exceeds = difference is None or difference > tolerance
        beyond += int(exceeds)
        details.append(
            {
                "path": path,
                "legacy_value": str(a),
                "native_value": str(b),
                "reason": reason,
                "absolute_difference": difference,
                "absolute_tolerance": tolerance,
                "exceeds_tolerance": exceeds,
            }
        )

    def walk(a: Any, b: Any, path: str, field: str = "") -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                if key not in a or key not in b:
                    record(path + "/" + str(key), a.get(key), b.get(key), "MISSING_FIELD")
                else:
                    walk(a[key], b[key], path + "/" + str(key), str(key))
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                record(path + "/length", len(a), len(b), "EVENT_SEQUENCE_LENGTH")
            for offset in range(min(len(a), len(b))):
                walk(a[offset], b[offset], path + "/" + str(offset), field)
            for offset in range(min(len(a), len(b)), max(len(a), len(b))):
                record(
                    path + "/" + str(offset),
                    a[offset] if offset < len(a) else None,
                    b[offset] if offset < len(b) else None,
                    "UNMATCHED_EVENT",
                )
        elif type(a) in {int, float} and type(b) in {int, float}:
            if a != b:
                diff = abs(a - b) if math.isfinite(a) and math.isfinite(b) else None
                tolerance = 1e-6 if field in MONEY_FIELDS else 0
                if diff is not None:
                    maxima[field] = max(maxima.get(field, 0), diff)
                record(path, a, b, "NUMERIC_VALUE", difference=diff, tolerance=tolerance)
        elif type(a) is not type(b) or a != b:
            record(path, a, b, "TYPE_OR_CATEGORICAL_VALUE")

    walk(left, right, "")
    if details:
        pd.DataFrame(details).to_parquet(output / f"{_sidecar_name(name)}-differences.parquet")
    return {
        "state": "DIFFERENT" if beyond else "WITHIN_TOLERANCE" if changed else "EXACT",
        "changed_values": changed,
        "values_exceeding_tolerance": beyond,
        "maximum_absolute_difference_by_field": maxima,
        "examples": details[:EXAMPLE_LIMIT],
        "examples_limit": EXAMPLE_LIMIT,
        "all_value_differences_preserved": True,
        "reason": "EVENT_STRUCTURE_OR_VALUE_DIFFERENCE" if beyond else None,
    }


def _project(frame: Any, instruments: list[str] | None, segments: dict[str, list[str]]) -> Any:
    if instruments is None:
        return frame
    require(frame.index.names == ["datetime", "instrument"], "INPUT_INDEX_NAMES")
    days = frame.index.get_level_values("datetime")
    selected = np.zeros(len(frame), dtype=bool)
    for start, end in segments.values():
        selected |= (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))
    selected &= frame.index.get_level_values("instrument").isin(instruments)
    return frame.loc[selected]


def _fit_index(features: Any, fields: Any, spec: dict[str, Any]) -> Any:
    require(features.index.equals(fields.index), "INPUT_FIELD_GRID")
    index = features.index
    days = index.get_level_values("datetime")
    start, end = spec["segments"]["train"]
    endpoints = pd.to_datetime(fields["label_endpoint"])
    train = (
        fields["learning_eligible"] if "learning_eligible" in fields else fields["train_eligible"]
    )
    selected = (
        fields["score_eligible"].to_numpy(dtype=bool)
        & train.to_numpy(dtype=bool)
        & (days >= pd.Timestamp(start))
        & (days <= pd.Timestamp(end))
        & endpoints.notna().to_numpy()
        & (endpoints.to_numpy() > days.to_numpy())
        & (endpoints.to_numpy() <= pd.Timestamp(end).to_datetime64())
        & np.isfinite(fields["label"].to_numpy(dtype=float))
    )
    return index[selected]


def _project_execution_status(
    frame: Any,
    instruments: list[str],
    segments: dict[str, list[str]],
    calendar: list[str],
) -> tuple[Any, Any]:
    """Preserve the audited 61-session warmup and next execution-session tail."""
    require(calendar == sorted(set(calendar)), "SOURCE_CALENDAR")
    require(frame.index.names == ["datetime", "instrument"], "INPUT_INDEX_NAMES")
    decisions = [day for day in calendar if any(a <= day <= z for a, z in segments.values())]
    require(bool(decisions), "SOURCE_OBSERVED_DECISIONS")
    start = max(0, calendar.index(decisions[0]) - 61)
    quote_days = calendar[start : calendar.index(decisions[-1]) + 2]
    keep = frame.index.get_level_values("datetime").isin(
        pd.to_datetime(quote_days)
    ) & frame.index.get_level_values("instrument").isin(instruments)
    expected = pd.MultiIndex.from_product(
        [pd.to_datetime(quote_days), instruments], names=["datetime", "instrument"]
    ).sort_values()
    return frame.loc[keep], expected


def _code(value: str) -> str:
    return value.replace(".", "").upper()


def _tracking_extras(root: Path) -> dict[str, str]:
    """Snapshot mutable metadata outside the native Recorder artifact seal."""
    sealed = root / read_json(root / "recorder.json")["artifact_directory"]
    return {
        path.relative_to(root).as_posix(): file_hash(path)
        for path in sorted((root / "tracking").rglob("*"))
        if path.is_file() and not path.is_relative_to(sealed)
    }


def _subset_membership(
    native_spec: dict[str, Any], preparation: Path | None, source_contract: Path | None
) -> tuple[list[str], dict[str, Any]]:
    preparation = preparation or Path(native_spec["preparation_root"])
    manifest = preparation / "preparation.json" if preparation.is_dir() else preparation
    require(file_hash(manifest) == native_spec["preparation_sha256"], "PREPARATION_PIN")
    receipt = read_json(manifest)
    source_contract = source_contract or Path(receipt["dataset_root"]) / "contract.json"
    require(
        file_hash(source_contract) == native_spec["dataset_contract_sha256"], "SOURCE_CONTRACT_PIN"
    )
    contract = read_json(source_contract)
    parent = contract["instruments"]
    require(len(parent) >= 200, "PARENT_MEMBERSHIP_COUNT")
    expected = [_code(value) for value in parent[:200]]
    actual = [_code(value) for value in receipt["scope"]["instruments"]]
    require(
        receipt["scope"]["id"] == "subset200"
        and receipt["scope"]["selection_rule"]
        == "FIRST200_IMMUTABLE_SOURCE_MEMBERSHIP_ORDER_BEFORE_PRICE_FILTERING"
        and actual == expected
        and len(set(expected)) == 200,
        "FIXED_FIRST200_MEMBERSHIP",
    )
    return expected, {
        "parent_instrument_count": len(parent),
        "compared_instrument_count": 200,
        "instruments": expected,
        "source_contract_sha256": file_hash(source_contract),
        "selection_rule": receipt["scope"]["selection_rule"],
        "history_completeness_filter": False,
        "source_calendar": contract["sessions"],
    }


def _compare_portfolio(
    old: Path,
    new: Path,
    left: dict[str, Any],
    right: dict[str, Any],
    output: Path,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "legacy_state": left["state"],
        "native_state": right["state"],
        "checks": {},
        "not_compared": [],
    }
    checks = result["checks"]
    checks["outcome"] = compare_events(
        {key: left.get(key) for key in ("state", "reason", "rejection_session")},
        {key: right.get(key) for key in ("state", "reason", "rejection_session")},
        output,
        "outcome",
    )
    old_orders = (
        "execution-orders.json"
        if (old / "execution-orders.json").is_file()
        else "failed-execution-orders.json"
    )
    new_orders = (
        "execution-orders.json"
        if (new / "execution-orders.json").is_file()
        else "failed-execution-orders.json"
    )
    a, b = read_json(old / old_orders)["orders"], read_json(new / new_orders)["orders"]
    checks["orders"] = compare_events(a, b, output, "orders")
    checks["fills"] = compare_events(
        [row for row in a if row["deal_amount"] > 0],
        [row for row in b if row["deal_amount"] > 0],
        output,
        "fills",
    )
    checks["unfilled_orders"] = compare_events(
        [row for row in a if row["requested_amount"] > 0 and row["deal_amount"] == 0],
        [row for row in b if row["requested_amount"] > 0 and row["deal_amount"] == 0],
        output,
        "unfilled-orders",
    )
    decision_a = "decisions.json" if (old / "decisions.json").is_file() else "failed-decisions.json"
    decision_b = "decisions.json" if (new / "decisions.json").is_file() else "failed-decisions.json"
    checks["decisions"] = compare_events(
        read_json(old / decision_a), read_json(new / decision_b), output, "decisions"
    )
    if left["state"] == right["state"] == "COMPLETE_RESEARCH_ONLY":
        for field, filename in (
            ("cash_positions_nav", "positions.json"),
            ("holding_ages", "holding-steps.json"),
            ("valuation", "valuation-audit.json"),
        ):
            checks[field] = compare_events(
                read_json(old / filename), read_json(new / filename), output, field
            )
        checks["native_report"] = compare_frame(
            pd.read_parquet(old / "report.parquet"),
            pd.read_parquet(new / "report.parquet"),
            output,
            "native-report",
            column_tolerances={"account": 1e-6},
        )
    elif left["state"] == right["state"] == "REJECTED":
        for field, filename in (
            ("rejection_context", "failed-valuation.json"),
            ("partial_valuation", "failed-valuation-audit.json"),
        ):
            checks[field] = compare_events(
                read_json(old / filename), read_json(new / filename), output, field
            )
        result["not_compared"].append("ACCEPTED_NAV_POSITIONS_AND_AGES_UNAVAILABLE_AFTER_REJECTION")
    else:
        result["not_compared"].append("COMPLETE_NAV_POSITIONS_AND_AGES_NOT_AVAILABLE_ON_BOTH_SIDES")
    result["state"] = (
        "DIFFERENT"
        if any(row["state"] == "DIFFERENT" for row in checks.values())
        else "WITHIN_TOLERANCE"
        if any(row["state"] == "WITHIN_TOLERANCE" for row in checks.values())
        else "EXACT"
    )
    return result


def compare_archives(
    legacy_root: Path,
    native_root: Path,
    output_root: Path,
    *,
    mode: str = "full",
    native_preparation: Path | None = None,
    source_contract: Path | None = None,
) -> dict[str, Any]:
    """Verify both originals, then create one sidecar with fixed comparison semantics."""
    from .runner import verify_result

    require(mode in {"full", "subset200-inputs"}, "MODE")
    old, new = plain_path(legacy_root), plain_path(native_root)
    output = plain_path(output_root, exists=False)
    require(
        not output.exists()
        and output.parent.is_dir()
        and all(
            not output.is_relative_to(root) and not root.is_relative_to(output)
            for root in (old, new)
        ),
        "NEW_DISJOINT_OUTPUT",
    )
    old_result, new_result = legacy.verify_result(old), verify_result(new)
    metadata_before = _tracking_extras(new)
    source_paths = {
        "parity.py": Path(__file__),
        "compare_qlib_core.py": Path(__file__).resolve().parents[4]
        / "scripts/compare_qlib_core.py",
    }
    sources = {name: file_hash(path) for name, path in source_paths.items()}
    old_spec, new_spec = read_json(old / "spec.json"), read_json(new / "spec.json")
    require(
        new_spec.get("feature_set_id") == "legacy9"
        and old_spec["model_id"] == new_spec["model_id"] == "ridge",
        "M1_LEGACY9_RIDGE_ONLY",
    )
    old_result_pin, new_result_pin = file_hash(old / "result.json"), file_hash(new / "result.json")
    output.mkdir()
    write_once(
        output / "declared-thresholds.json",
        {"schema_version": SCHEMA, "mode": mode, "thresholds": THRESHOLDS},
    )
    selected, membership = None, None
    if mode == "subset200-inputs":
        selected, membership = _subset_membership(new_spec, native_preparation, source_contract)
    comparisons: dict[str, Any] = {}
    old_frames, new_frames = {}, {}
    for name, filename in (
        ("features", "factors.parquet"),
        ("labels_eligibility_endpoints", "eligibility-labels.parquet"),
        ("execution_status", "execution-status.parquet"),
    ):
        old_frame = pd.read_parquet(old / "inputs" / filename)
        new_frames[name] = pd.read_parquet(new / "inputs" / filename)
        if name == "execution_status" and selected is not None:
            assert membership is not None
            old_frames[name], expected = _project_execution_status(
                old_frame,
                selected,
                new_spec["segments"],
                membership["source_calendar"],
            )
            old_coverage = old_frames[name].index.equals(expected)
            new_coverage = new_frames[name].index.equals(expected)
            comparisons["execution_status_required_quote_grid"] = {
                "state": "EXACT" if old_coverage and new_coverage else "DIFFERENT",
                "expected_rows": len(expected),
                "legacy_rows": len(old_frames[name]),
                "native_rows": len(new_frames[name]),
                "legacy_complete_ordered_grid": old_coverage,
                "native_complete_ordered_grid": new_coverage,
                "warmup_sessions_requested": 61,
                "next_execution_session_tail_requested": 1,
                "quote_start": str(expected.get_level_values("datetime").min().date()),
                "quote_end": str(expected.get_level_values("datetime").max().date()),
                "missing_rows_reindexed_or_filled": False,
            }
        else:
            old_frames[name] = _project(old_frame, selected, new_spec["segments"])
        comparisons[name] = compare_frame(
            old_frames[name], new_frames[name], output / "inputs", name
        )
    old_frozen, new_frozen = (
        read_json(old / "model/frozen.json"),
        read_json(new / "model/frozen.json"),
    )
    a = _fit_index(old_frames["features"], old_frames["labels_eligibility_endpoints"], new_spec)
    b = _fit_index(new_frames["features"], new_frames["labels_eligibility_endpoints"], new_spec)
    comparisons["purged_fit_indices"] = compare_frame(
        pd.DataFrame(index=a), pd.DataFrame(index=b), output / "fit", "fit-indices"
    )
    fit_binding = {
        "projected_legacy_fit_index_sha256": library_models._index_hash(a),
        "native_observed_fit_index_sha256": library_models._index_hash(b),
        "legacy_recorded_full_fit_index_sha256": old_frozen["identity"]["fit_index_sha256"],
        "native_recorded_fit_index_sha256": new_frozen["identity"]["fit_index_sha256"],
    }
    fit_binding["native_observed_matches_recorded"] = (
        fit_binding["native_observed_fit_index_sha256"]
        == fit_binding["native_recorded_fit_index_sha256"]
    )
    fit_binding["legacy_observed_matches_recorded"] = (
        None
        if mode == "subset200-inputs"
        else fit_binding["projected_legacy_fit_index_sha256"]
        == fit_binding["legacy_recorded_full_fit_index_sha256"]
    )
    context_fields = ("dataset_id", "dataset_contract_sha256", "factor_ids", "segments", "model_id")
    context_differences = {
        key: {"legacy": old_spec.get(key), "native": new_spec.get(key)}
        for key in context_fields
        if old_spec.get(key) != new_spec.get(key)
    }
    not_compared, portfolios = [], {}
    old_matrix = {(row["segment"], row["policy_id"]): row for row in old_result["portfolio_runs"]}
    new_matrix = {(row["segment"], row["policy_id"]): row for row in new_result["portfolio_runs"]}
    common = sorted(set(old_matrix) & set(new_matrix))
    if mode == "subset200-inputs":
        not_compared += [
            "SCORES_FULL_FIT_AND_200_FIT_ARE_DIFFERENT_MODELS",
            "PROCESSOR_STATISTICS_USE_DIFFERENT_TRAIN_UNIVERSES",
            "PORTFOLIOS_HAVE_DIFFERENT_RANKING_AND_CAPITAL_UNIVERSES",
        ]
    elif context_differences:
        not_compared += ["SCORES_PROCESSOR_AND_PORTFOLIOS_DIFFERENT_RESEARCH_CONTRACT"]
    else:
        comparisons["training_recipe_and_factor_versions"] = compare_events(
            {
                key: old_frozen["identity"].get(key)
                for key in (
                    "configuration",
                    "factor_refs",
                    "processor",
                    "numeric_startup_environment",
                )
            },
            {
                key: new_frozen["identity"].get(key)
                for key in (
                    "configuration",
                    "factor_refs",
                    "processor",
                    "numeric_startup_environment",
                )
            },
            output / "fit",
            "training-recipe",
        )
        with (
            np.load(old / "model/processor-state.npz", allow_pickle=False) as left,
            np.load(new / "model/processor-state.npz", allow_pickle=False) as right,
        ):
            require(
                set(left.files) == set(right.files) == {"mean", "scale", "ignore"}, "PROCESSOR_KEYS"
            )
            comparisons["processor_state"] = compare_frame(
                pd.DataFrame(dict(left)),
                pd.DataFrame(dict(right)),
                output / "fit",
                "processor-state",
            )
        comparisons["scores"] = compare_frame(
            pd.read_parquet(old / "scores.parquet"),
            pd.read_parquet(new / "scores.parquet"),
            output / "prediction",
            "scores",
            column_tolerances={"score": 1e-12},
        )
        for segment, policy in common:
            name = segment + "-" + policy
            if old_spec["costs"] != new_spec["costs"] or old_spec.get(
                "valuation_policy", "STRICT_OBSERVED"
            ) != new_spec.get("valuation_policy", "STRICT_OBSERVED"):
                not_compared.append(name + ":COST_OR_VALUATION_CONTRACT_DIFFERS")
                continue
            portfolios[name] = _compare_portfolio(
                old / "portfolios" / name,
                new / "portfolios" / name,
                old_matrix[(segment, policy)],
                new_matrix[(segment, policy)],
                output / "portfolios" / name,
            )
    unchanged = (
        file_hash(old / "result.json") == old_result_pin
        and file_hash(new / "result.json") == new_result_pin
    )
    require(unchanged, "RESULT_CHANGED_DURING_COMPARISON")
    # Full second verification proves every original artifact remains unchanged,
    # not merely the two result document hashes.
    require(
        legacy.verify_result(old) == old_result and verify_result(new) == new_result,
        "ARCHIVE_CHANGED_DURING_COMPARISON",
    )
    metadata_after = _tracking_extras(new)
    metadata_changes = sorted(
        key
        for key in set(metadata_before) | set(metadata_after)
        if metadata_before.get(key) != metadata_after.get(key)
    )
    differences = (
        any(row["state"] == "DIFFERENT" for row in comparisons.values())
        or any(row["state"] == "DIFFERENT" for row in portfolios.values())
        or not fit_binding["native_observed_matches_recorded"]
        or fit_binding["legacy_observed_matches_recorded"] is False
    )
    state = (
        "DIFFERENCES_FOUND"
        if differences
        else "INPUTS_MATCH_ONLY"
        if mode == "subset200-inputs"
        else "NOT_COMPARABLE"
        if context_differences or not portfolios
        else "WITHIN_DECLARED_TOLERANCES"
    )
    report = {
        "schema_version": SCHEMA,
        "state": state,
        "mode": mode,
        "thresholds": THRESHOLDS,
        "legacy": {"run_id": old_result["run_id"], "result_sha256": old_result_pin},
        "native": {
            "run_id": new_result["run_id"],
            "result_sha256": new_result_pin,
            "recorder_id": new_result["recorder_id"],
        },
        "subset_membership": membership,
        "context_differences": context_differences,
        "comparisons": comparisons,
        "fit_index_binding": fit_binding,
        "portfolios": portfolios,
        "portfolio_intersection": [list(key) for key in common],
        "legacy_only_portfolios": [list(key) for key in sorted(set(old_matrix) - set(new_matrix))],
        "native_only_portfolios": [list(key) for key in sorted(set(new_matrix) - set(old_matrix))],
        "not_compared": not_compared,
        "all_sealed_original_artifacts_verified_unchanged": True,
        "whole_original_archives_verified_unchanged": not metadata_changes,
        "mutable_native_tracking_metadata_changed_during_comparison": metadata_changes,
        "model_fit_performed": False,
        "prediction_performed": False,
        "portfolio_replay_performed": False,
        "live_trading_enabled": False,
        "limitations": [
            "OBSERVED_HISTORICAL_PARITY_IS_NOT_UNSEEN_OR_FORWARD_EVIDENCE",
            "REJECTED_PORTFOLIOS_KEEP_NULL_ACCEPTED_NAV",
            "ONLY_COMMON_POLICY_SEGMENT_OUTCOMES_COMPARED",
            "FEES_QUANTITIES_PRICES_AND_OTHER_EVENT_FIELDS_REMAIN_EXACT",
            "NO_POST_OBSERVATION_TOLERANCE_ADJUSTMENT",
        ],
    }
    require(
        {name: file_hash(path) for name, path in source_paths.items()} == sources,
        "COMPARISON_SOURCE_CHANGED",
    )
    report["comparison_sources"] = sources
    report["report_sha256"] = digest(report)
    write_once(output / "parity.json", report)
    return report
