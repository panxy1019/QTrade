"""Fixed factors or frozen Ridge/Alpha158 signals through one native portfolio contract.

Reuse audit: parent/model archive verifiers own their unchanged evidence; reviewed
strategy settings own Topk/cost assumptions; the R3 helpers own provider copying,
resources, account identities, prices and metrics. Only the explicit signal adapters,
explicit range/common panel and their independent archive binding are new here.
No fit, current-model discovery, parent recomputation or execution promotion occurs.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import execution_context
from qtrade.research import factor_feature_model as ridge
from qtrade.research import factor_long_backtest as replay
from qtrade.research import factor_long_evaluation as parent
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import qlib_feature_model as qlib_model
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_evaluation import _label_policy
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.factor_strategy_contract import validate_strategy
from qtrade.research.qlib_publication import verify_signed
from qtrade.research.strategy_contract import ready_dataset
from qtrade.research.workflow import digest
from scripts.run_factor_strategy_backtest import copy_provider

CONTRACT_SCHEMA = "qtrade.signal-portfolio-contract.v1"
RESULT_SCHEMA = "qtrade.signal-portfolio-result.v1"
ARCHIVE_SCHEMA = "qtrade.signal-portfolio-archive.v1"
CONTROLLED_CONTRACT_SCHEMA = "qtrade.signal-portfolio-contract.v2"
CONTROLLED_RESULT_SCHEMA = "qtrade.signal-portfolio-result.v2"
CONTROLLED_ARCHIVE_SCHEMA = "qtrade.signal-portfolio-archive.v2"
CONTROLLED_FAILURE_SCHEMA = "qtrade.signal-portfolio-failure.v2"
SOURCES = tuple(
    sorted(
        {
            *replay.SOURCES,
            "src/qtrade/research/factor_feature_model.py",
            "scripts/run_factor_feature_model.py",
            "src/qtrade/research/signal_portfolio.py",
            "scripts/run_signal_portfolio.py",
        }
    )
)
POLICIES: dict[str, Any] = {
    **replay.POLICIES,
    "common_feature_policy": "ALL_ORDERED_COMMON_FACTOR_FEATURES_FINITE_NO_LABEL_FILTER",
    "ic_endpoint_policy": "PURGE_LABEL_ENDPOINT_AFTER_SELECTED_DECISION_RANGE",
    "signal_allowlist": ["FACTOR_PARENT", "FACTOR_RIDGE"],
}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("SIGNAL_PORTFOLIO_" + code)


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in SOURCES}


def _policies(kind: str) -> dict[str, Any]:
    if kind == qlib_model.KIND:
        return {**replay.POLICIES,
                "common_feature_policy": (
                    "FROZEN_ALPHA158_GRID_POSITIVE_SIGNAL_CLOSE_NO_LABEL_FILTER"),
                "ic_endpoint_policy": "PURGE_LABEL_ENDPOINT_AFTER_SELECTED_DECISION_RANGE",
                "signal_allowlist": [qlib_model.KIND],
                "signal_origin": "EXPLICIT_FROZEN_QLIB_MODEL_ARCHIVE_NOT_FACTOR_PARENT",
                "signal_clock_policy": "POSTHOC_SCHEDULING_AT_15_05_ASIA_SHANGHAI"}
    return POLICIES


def _source_names(kind: str) -> tuple[str, ...]:
    # Keep the old v1 names exact. A new kind freezes its additional verifier
    # dependencies without retroactively extending an old archive's source set.
    return (tuple(sorted({*SOURCES, *qlib_model._sources()}))
            if kind == qlib_model.KIND else SOURCES)


def _kind_sources(kind: str) -> dict[str, str]:
    if kind != qlib_model.KIND:
        return _sources()
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in _source_names(kind)}


def _execution_source_names(kind: str, controlled: bool) -> tuple[str, ...]:
    names = _source_names(kind)
    return tuple(sorted({*names, execution_context.SOURCE})) if controlled else names


def _execution_sources(kind: str, controlled: bool) -> dict[str, str]:
    sources = _kind_sources(kind)
    if controlled:
        root = Path(__file__).resolve().parents[3]
        sources[execution_context.SOURCE] = file_hash(root / execution_context.SOURCE)
    return sources


def _unchanged_input(root: Path, manifest: dict[str, Any], expected: str, kind: str) -> None:
    if kind == qlib_model.KIND:
        current = qlib_model.verify_model_archive(root, specification_sha256=expected)
        require(current == manifest, "QLIB_MODEL_CHANGED_DURING_EXECUTION")
    else:
        replay._unchanged_parent(root, manifest)


def _scope(spec: dict[str, Any], value: list[str]) -> dict[str, Any]:
    sessions = [row["session"] for row in spec["request"]["decisions"]]
    require(
        isinstance(value, list)
        and len(value) == 2
        and all(day in sessions for day in value)
        and value[0] <= value[1],
        "EXPLICIT_PARENT_DECISION_RANGE_REQUIRED",
    )
    return {
        **spec,
        "request": {
            **spec["request"],
            "decisions": [
                row
                for row in spec["request"]["decisions"]
                if value[0] <= row["session"] <= value[1]
            ],
        },
    }


def _read_model_frame(root: Path, name: str) -> Any:
    import pandas as pd  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    frame = pq.read_table(root / name).to_pandas(ignore_metadata=True)
    frame["datetime"] = pd.to_datetime(frame.pop("session"))
    return frame.set_index(["datetime", "instrument"])


def _factor_panel(
    root: Path,
    manifest: dict[str, Any],
    spec: dict[str, Any],
    refs: list[dict[str, str]],
    selected: dict[str, str],
    span: list[str],
    guard: Callable[[], None],
    inventory: dict[str, str] | None,
) -> tuple[Any, Any]:
    import pandas as pd
    import pyarrow.parquet as pq

    original = spec["request"]["ordered_factor_refs"]
    slots = {original.index(ref): index for index, ref in enumerate(refs)}
    values: dict[tuple[str, str], list[float | None]] = {}
    raw_labels: dict[tuple[str, str], float] = {}
    for chunk in manifest["chunks"]:
        if chunk["end"] < span[0] or chunk["start"] > span[1]:
            continue
        guard()
        raw_labels.update(replay._labels(root, chunk, original.index(refs[0]), guard, inventory))
        for batch in pq.ParquetFile(root / chunk["scores"]["path"]).iter_batches(batch_size=8192):
            for row in batch.to_pylist():
                if row["factor_index"] not in slots or not span[0] <= row["session"] <= span[1]:
                    continue
                number = float(row["factor_value"])
                require(math.isfinite(number), "NONFINITE_FACTOR_SIGNAL")
                vector = values.setdefault((row["session"], row["instrument"]), [None] * len(refs))
                slot = slots[row["factor_index"]]
                require(vector[slot] is None, "DUPLICATE_FACTOR_SIGNAL")
                vector[slot] = number
            guard()
    complete = sorted(key for key, vector in values.items() if None not in vector)
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(day), code) for day, code in complete], names=["datetime", "instrument"]
    )
    prediction = pd.Series(
        [values[key][refs.index(selected)] for key in complete],
        index=index,
        name="score",
        dtype=float,
    )
    labels = pd.Series(
        [raw_labels[key] for key in complete], index=index, name="label", dtype=float
    )
    return prediction, labels


def _model_signals(
    *,
    model_root: Path,
    model_sha: str,
    parent_root: Path,
    manifest: dict[str, Any],
    spec: dict[str, Any],
    parent_sha: str,
    refs: list[dict[str, str]],
    span: list[str],
    guard: Callable[[], None],
) -> tuple[Any, Any, dict[str, Any], str]:
    import numpy as np
    import pandas as pd

    model_manifest = ridge.verify_model_archive(model_root, specification_sha256=model_sha)
    model_spec = parent._read_json(model_root / "specification.json")
    require(
        model_spec["parent"]["specification_sha256"] == parent_sha
        and model_spec["parent"]["experiment_id"] == manifest["experiment_id"]
        and model_spec["parent"]["manifest_sha256"] == file_hash(parent_root / "manifest.json")
        and model_spec["data_binding"] == spec["data_binding"]
        and model_spec["calendar_sha256"] == spec["calendar_sha256"]
        and model_spec["label_horizon_sessions"] == spec["request"]["label_horizon_sessions"]
        and model_spec["ordered_factor_refs"] == refs,
        "MODEL_PARENT_OR_COMMON_REFS_MISMATCH",
    )
    segments = ridge._segments(model_spec["segments"], spec)
    segment = next(
        (
            item
            for item in segments
            if item["name"] in {"valid", "test"}
            and item["start"] <= span[0] <= span[1] <= item["end"]
        ),
        None,
    )
    require(segment is not None, "MODEL_EXECUTION_REQUIRES_VALID_OR_TEST_RANGE")
    assert segment is not None
    features, labels, counts = ridge.load_features(
        root=parent_root,
        manifest=manifest,
        specification=spec,
        ordered_factor_refs=refs,
        segments=segments,
        guard=guard,
    )
    saved_features = _read_model_frame(model_root, "features.parquet")
    saved_labels = _read_model_frame(model_root, "labels.parquet")
    try:
        pd.testing.assert_frame_equal(features, saved_features, check_dtype=False)
        pd.testing.assert_frame_equal(labels, saved_labels, check_dtype=False)
    except AssertionError as error:
        raise ValueError("SIGNAL_PORTFOLIO_MODEL_PARENT_FEATURE_OR_LABEL_REPLAY") from error
    require(counts == model_spec["sample_counts"], "MODEL_PARENT_SAMPLE_COUNT_MISMATCH")
    fitted = labels.loc[(labels["segment"] == "train") & labels["diagnostic_eligible"]]
    require(
        not fitted.empty
        and fitted["label_exit_session"].notna().all()
        and fitted["label_exit_session"].max() < span[0],
        "TRAIN_LABEL_ENDPOINT_OVERLAPS_EXECUTION",
    )
    del features, saved_features, saved_labels
    predictions = _read_model_frame(model_root, "predictions.parquet")
    mask = (predictions.index.get_level_values("datetime") >= pd.Timestamp(span[0])) & (
        predictions.index.get_level_values("datetime") <= pd.Timestamp(span[1])
    )
    prediction = predictions.loc[mask, "prediction"].rename("score")
    require(np.isfinite(prediction.to_numpy()).all(), "NONFINITE_MODEL_SIGNAL")
    diagnostic = labels.loc[prediction.index, "raw_label"].rename("label")
    reference = {
        "experiment_id": model_manifest["experiment_id"],
        "specification_sha256": model_sha,
        "manifest_sha256": file_hash(model_root / "manifest.json"),
        "processor_sha256": file_hash(model_root / "processor.json"),
        "coefficient_sha256": file_hash(model_root / "model.json"),
        "binary_sha256": file_hash(model_root / "model.pkl"),
        "model": model_spec["model"],
        "training_label_endpoint_max": fitted["label_exit_session"].max(),
        "source_sha256": model_spec["source_sha256"],
        "runtime": model_spec["runtime"],
    }
    guard()
    return prediction, diagnostic, reference, str(segment["name"])


def _qlib_feature_contract(spec: dict[str, Any]) -> dict[str, Any]:
    """NET input compatibility excludes learner, fit, seed and learning labels."""
    return {
        "feature_set": "Alpha158", "feature_order_sha256": digest(spec["feature_order"]),
        "native_feature_sources": {key: spec["runtime"]["sources"][key]
                                   for key in ("qlib.contrib.data.handler",
                                               "qlib.contrib.data.loader")},
        "inference_processors": spec["recipe_overrides"]["infer_processors"],
        "inference_processor_sources": {
            "qlib.data.dataset.processor": spec["runtime"]["sources"][
                "qlib.data.dataset.processor"],
            **{key: spec["source_sha256"][key] for key in (
                "src/qtrade/research/qlib_processors.py",
                "src/qtrade/research/feature_precision.py")}},
        "signal_grid_policy": "QUALIFIED_ALPHA158_ROWS_WITH_POSITIVE_ACTUAL_SIGNAL_CLOSE",
    }


def _qlib_inputs(
    *, parent_root: Path, parent_sha: str, factor_ref: dict[str, str] | None,
    common_refs: list[dict[str, str]], span: list[str], budgets: dict[str, int],
    model_root: Path | None, model_sha: str | None, guard: Callable[[], None],
) -> tuple[Any, ...]:
    """Only immutable native model predictions enter this neutral execution scope.

    The request-shaped calendar is internal scheduling data, not a fabricated
    factor evaluation. There is no FactorRegistry lookup and no deserialization.
    """
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    require(factor_ref is None and common_refs == [] and model_root is not None
            and model_root.resolve() == parent_root.resolve() and model_sha == parent_sha,
            "QLIB_EXACT_MODEL_ORIGIN_REQUIRED")
    manifest = qlib_model.verify_model_archive(parent_root, specification_sha256=parent_sha)
    original = parent._read_json(parent_root / "specification.json")
    require(isinstance(span, list) and len(span) == 2 and span[0] <= span[1],
            "EXPLICIT_QLIB_DECISION_RANGE")
    segment = next((row for row in original["segments"]
                    if row["name"] in {"valid", "test"}
                    and row["start"] <= span[0] <= span[1] <= row["end"]), None)
    require(segment is not None, "QLIB_EXECUTION_REQUIRES_VALID_OR_TEST_RANGE")
    assert segment is not None
    calendar = original["calendar"]
    require(span[0] in calendar and span[1] in calendar
            and original["purged_train"]["label_endpoint_max"] < span[0],
            "QLIB_TRAIN_LABEL_ENDPOINT_OVERLAPS_EXECUTION")
    days = calendar[calendar.index(span[0]):calendar.index(span[1]) + 1]
    require(len(days) * len(original["instruments"]) <= budgets["score_rows"],
            "SELECTED_SCORE_GRID_ROW_BUDGET")
    guard()
    path = parent_root / ("samples-" + segment["name"] + ".parquet")
    # The model verifier already bounded and checked all 158-column pages. Read
    # only the compact prediction/eligibility columns for portfolio execution.
    frame = pq.read_table(path, columns=["session", "instrument", "prediction", "label",
                                        "signal_close", "signal_eligible"]).to_pandas()
    mask = frame["session"].between(span[0], span[1]) & frame["signal_eligible"]
    frame = frame.loc[mask].copy()
    require(np.isfinite(frame["signal_close"]).all() and (frame["signal_close"] > 0).all(),
            "QLIB_ACTUAL_SIGNAL_CLOSE_REQUIRED")
    index = pd.MultiIndex.from_arrays([pd.to_datetime(frame["session"]), frame["instrument"]],
                                     names=["datetime", "instrument"])
    prediction = pd.Series(frame["prediction"].to_numpy(dtype=float), index=index,
                           name="score").sort_index()
    labels = pd.Series(frame["label"].to_numpy(dtype=float), index=index,
                       name="label").sort_index()
    require(not prediction.empty and prediction.index.is_unique
            and len(prediction) <= budgets["score_rows"]
            and np.isfinite(prediction.to_numpy()).all()
            and int(prediction.memory_usage(index=True, deep=True)
                    + labels.memory_usage(index=True, deep=True)) <= budgets["score_bytes"],
            "NATIVE_SIGNAL_ROW_OR_BYTE_BUDGET")
    purged = [day for day in days if calendar.index(day) + 1 >= len(calendar)
              or calendar[calendar.index(day) + 1] > span[1]]
    labels.loc[[str(day.date()) in purged
                for day in labels.index.get_level_values("datetime")]] = math.nan
    feature_contract = _qlib_feature_contract(original)
    model_ref = {"kind": qlib_model.KIND, "experiment_id": manifest["experiment_id"],
                 "specification_sha256": parent_sha,
                 "manifest_sha256": file_hash(parent_root / "manifest.json"),
                 "processor_sha256": file_hash(parent_root / "processor.json"),
                 "fitted_processor_state_sha256": parent._read_json(
                     parent_root / "processor.json")["processor_sha256"],
                 "binary_sha256": file_hash(parent_root / "fitted-state/params.pkl"),
                 "feature_contract": feature_contract,
                 "all_segment_index_sha256": original["sample_index_sha256"],
                 "training_label_endpoint_max": original["purged_train"]["label_endpoint_max"],
                 "model": original["model"], "fit": original["fit"], "label": original["label"],
                 "official_recipe": original["official_recipe"],
                 "recipe_overrides": original["recipe_overrides"],
                 "source_sha256": original["source_sha256"], "runtime": original["runtime"]}
    spec = {"data_binding": original["data_binding"], "calendar": calendar,
            "calendar_sha256": original["calendar_sha256"], "maturity_at": original["created_at"],
            "runtime_source_sha256": {}, "parent_source_sha256": original["source_sha256"],
            "execution_scope_origin": qlib_model.KIND,
            "request": {"ordered_factor_refs": [], "instruments": original["instruments"],
                        "label_horizon_sessions": 1,
                        "knowledge_mode": "RETROSPECTIVE_RECONSTRUCTION",
                        "decisions": [{"session": day, "decision_at": day + "T07:05:00+00:00"}
                                      for day in days]}}
    metadata = {"signal_kind": qlib_model.KIND, "factor_ref": None, "model_ref": model_ref,
                "common_feature_refs": [], "feature_contract": feature_contract,
                "decision_range": span,
                "range_role": "VALID_SELECTION_WINDOW" if segment["name"] == "valid"
                              else "POSTHOC_TEST_NOT_UNSEEN",
                "prediction_sample_grid_sha256": digest([[str(day.date()), code]
                                                          for day, code in prediction.index]),
                "ic_purged_sessions": purged}
    per_session = prediction.groupby(level="datetime").nunique()
    metadata["signal_diagnostics"] = {
        "prediction_unique_values": int(prediction.nunique()),
        "cross_sectionally_distinct_sessions": int((per_session > 1).sum()),
        "constant_score_tie_ranking": bool((per_session <= 1).all()),
    }
    guard()
    return spec, spec, manifest, prediction, labels, metadata


def _inputs(
    *,
    parent_root: Path,
    parent_sha: str,
    kind: str,
    factor_ref: dict[str, str] | None,
    common_refs: list[dict[str, str]],
    span: list[str],
    budgets: dict[str, int],
    model_root: Path | None,
    model_sha: str | None,
    guard: Callable[[], None],
    inventory: dict[str, str] | None = None,
    manifest: dict[str, Any] | None = None,
) -> tuple[Any, ...]:
    if kind == qlib_model.KIND:
        return _qlib_inputs(parent_root=parent_root, parent_sha=parent_sha,
                            factor_ref=factor_ref, common_refs=common_refs, span=span,
                            budgets=budgets, model_root=model_root, model_sha=model_sha,
                            guard=guard)
    require(kind in POLICIES["signal_allowlist"], "SIGNAL_KIND_NOT_ALLOWLISTED")
    require(
        (
            kind == "FACTOR_PARENT"
            and factor_ref is not None
            and model_root is None
            and model_sha is None
        )
        or (
            kind == "FACTOR_RIDGE"
            and factor_ref is None
            and model_root is not None
            and model_sha is not None
        ),
        "EXPLICIT_SIGNAL_REFERENCES",
    )
    if manifest is None:
        manifest = parent.verify_long_archive(parent_root, specification_sha256=parent_sha)
    spec = replay._parent_spec(parent_root, manifest, parent_sha)
    selected = _scope(spec, span)
    refs = spec["request"]["ordered_factor_refs"]
    require(
        isinstance(common_refs, list)
        and 1 <= len(common_refs) <= 4
        and len({digest(ref) for ref in common_refs}) == len(common_refs)
        and all(ref in refs for ref in common_refs)
        and (factor_ref is None or factor_ref in common_refs),
        "EXACT_COMMON_FEATURE_REFS_REQUIRED",
    )
    require(
        len(selected["request"]["decisions"]) * len(spec["request"]["instruments"])
        <= budgets["score_rows"],
        "SELECTED_SCORE_GRID_ROW_BUDGET",
    )
    require(
        sum(chunk["scores"]["bytes"] for chunk in manifest["chunks"]) <= budgets["score_bytes"],
        "PARENT_COMPACT_SCORE_BYTE_BUDGET",
    )
    if kind == "FACTOR_PARENT":
        assert factor_ref is not None
        prediction, labels = _factor_panel(
            parent_root, manifest, spec, common_refs, factor_ref, span, guard, inventory
        )
        model_ref, role = None, "FIXED_FACTOR_POSTHOC_DIAGNOSTIC"
    else:
        assert model_root is not None and model_sha is not None
        if inventory is not None:
            replay._labels(
                parent_root, manifest["chunks"][0], refs.index(common_refs[0]), guard, inventory
            )
        prediction, labels, model_ref, segment = _model_signals(
            model_root=model_root,
            model_sha=model_sha,
            parent_root=parent_root,
            manifest=manifest,
            spec=spec,
            parent_sha=parent_sha,
            refs=common_refs,
            span=span,
            guard=guard,
        )
        role = "VALID_SELECTION_WINDOW" if segment == "valid" else "POSTHOC_TEST_NOT_UNSEEN"
    require(
        not prediction.empty
        and not prediction.index.has_duplicates
        and len(prediction) <= budgets["score_rows"]
        and int(
            prediction.memory_usage(index=True, deep=True)
            + labels.memory_usage(index=True, deep=True)
        )
        <= budgets["score_bytes"],
        "NATIVE_SIGNAL_ROW_OR_BYTE_BUDGET",
    )
    calendar, horizon = spec["calendar"], spec["request"]["label_horizon_sessions"]
    purged_sessions = {
        row["session"]
        for row in selected["request"]["decisions"]
        if calendar.index(row["session"]) + horizon >= len(calendar)
        or calendar[calendar.index(row["session"]) + horizon] > span[1]
    }
    labels = labels.copy()
    labels.loc[
        [str(day.date()) in purged_sessions for day in labels.index.get_level_values("datetime")]
    ] = math.nan
    metadata = {
        "signal_kind": kind,
        "factor_ref": factor_ref,
        "model_ref": model_ref,
        "common_feature_refs": common_refs,
        "decision_range": span,
        "range_role": role,
        "prediction_sample_grid_sha256": digest(
            [[str(day.date()), code] for day, code in prediction.index]
        ),
        "ic_purged_sessions": sorted(purged_sessions),
    }
    guard()
    return spec, selected, manifest, prediction.sort_index(), labels.sort_index(), metadata


def run_signal_portfolio(
    *,
    version_root: Path,
    data_database: Path,
    registry: FactorRegistry | None,
    parent_root: Path,
    parent_specification_sha256: str,
    reference_definition: dict[str, Any],
    signal_kind: str,
    factor_ref: dict[str, str] | None,
    common_feature_refs: list[dict[str, str]],
    decision_range: list[str],
    budgets: dict[str, Any],
    model_root: Path | None,
    model_specification_sha256: str | None,
    output_root: Path,
    source_revision: str,
    execution_context_mode: str | None = None,
) -> dict[str, Any]:
    native.disabled()
    controlled = execution_context.controlled(execution_context_mode)
    context = execution_context.capture() if controlled else None
    context_fields = ({"execution_context_policy": execution_context.POLICY,
                       "execution_context": context} if controlled else {})
    failure_schema = (CONTROLLED_FAILURE_SCHEMA if controlled
                      else "qtrade.signal-portfolio-failure.v1")
    require(signal_kind == qlib_model.KIND or registry is not None and registry.read_only,
            "READ_ONLY_FACTOR_REGISTRY_REQUIRED")
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION_REQUIRED")
    checked = replay._budgets(budgets)
    protected = (
        Path(__file__).resolve().parents[3],
        version_root,
        data_database,
        *((registry.database,) if registry is not None else ()),
        parent_root,
        *((model_root,) if model_root is not None else ()),
    )
    output = parent._isolated_output(output_root, protected)
    started, run_id = monotonic(), "signal-portfolio-" + uuid4().hex
    contract: dict[str, Any] | None = None

    def guard() -> None:
        replay._resources(output, checked, started)

    try:
        guard()
        sources = _execution_sources(signal_kind, controlled)
        policies = _policies(signal_kind)
        reference = validate_strategy(reference_definition, verify_runtime_source=True)
        spec, selected, manifest, prediction, labels, metadata = _inputs(
            parent_root=parent_root,
            parent_sha=parent_specification_sha256,
            kind=signal_kind,
            factor_ref=factor_ref,
            common_refs=common_feature_refs,
            span=decision_range,
            budgets=checked,
            model_root=model_root,
            model_sha=model_specification_sha256,
            guard=guard,
        )
        require(
            ready_dataset(version_root, data_database) == spec["data_binding"],
            "READY_PARENT_BINDING_MISMATCH",
        )
        require(
            all(
                registry is not None and registry.get(ref)
                == spec["factor_definitions"][spec["request"]["ordered_factor_refs"].index(ref)]
                for ref in common_feature_refs
            ),
            "FACTOR_REGISTRY_BINDING_MISMATCH",
        )
        schedule = replay._schedule(selected)
        require(
            len(schedule) * len(spec["request"]["instruments"]) * len(native.QUOTE_FIELDS)
            <= checked["quote_cells"],
            "QUOTE_CELL_BUDGET_EXCEEDED",
        )
        config = native.native_config(reference)
        require(
            config["portfolio"]["topk"] <= len(spec["request"]["instruments"]),
            "TOPK_EXCEEDS_SELECTED_UNIVERSE",
        )
        config["quote_limits"] = {"cells": checked["quote_cells"], "bytes": checked["quote_bytes"]}
        inventory = copy_provider(version_root, output)
        limitations = [*native.LIMITATIONS]
        if not controlled:
            limitations.append(execution_context.LEGACY_LIMITATION)
        if signal_kind == qlib_model.KIND:
            limitations = [
                *(value for value in limitations if value
                  != "DECIMAL_SCORES_CONVERT_TO_NATIVE_FLOAT64_WITH_NATIVE_TIE_ORDER"),
                *qlib_model.LIMITATIONS,
                "NATIVE_FLOAT64_MODEL_SCORES_SORTED_BY_SESSION_INSTRUMENT_WITH_NATIVE_TIE_ORDER",
            ]
            if metadata["signal_diagnostics"]["constant_score_tie_ranking"]:
                limitations = [*limitations,
                               "NATIVE_TIE_RANKING_NO_CROSS_SECTIONAL_MODEL_ALPHA_CLAIM"]
        contract = signed(
            {
                **AUTHORITY,
                **policies,
                **metadata,
                **context_fields,
                "schema_version": CONTROLLED_CONTRACT_SCHEMA if controlled else CONTRACT_SCHEMA,
                "run_id": run_id,
                "parent_specification_sha256": parent_specification_sha256,
                "parent_experiment_id": manifest["experiment_id"],
                "parent_manifest_sha256": file_hash(parent_root / "manifest.json"),
                "data_binding": spec["data_binding"],
                "instruments": spec["request"]["instruments"],
                "knowledge_mode": spec["request"]["knowledge_mode"],
                "schedule": schedule,
                "reference_settings_sha256": reference["evidence_sha256"],
                "portfolio": reference["spec"]["portfolio"],
                "execution": reference["spec"]["execution"],
                "native_config": config,
                "provider_inventory_sha256": digest(inventory),
                "label_policy": _label_policy(
                    spec["request"]["label_horizon_sessions"], spec["maturity_at"]
                ),
                "budgets": checked,
                "source_revision": source_revision,
                "execution_source_sha256": sources,
                "limitations": limitations,
            }
        )
        for name, value in (
            ("contract.json", contract),
            ("reference-definition.json", reference),
            ("provider-inventory.json", inventory),
        ):
            parent._write_json(output / name, value)
        prediction.to_frame().to_parquet(output / "predictions.parquet")
        labels.to_frame().to_parquet(output / "labels.parquet")
        replay._save_sources(output, sources)
        guard()
        report, positions, packages = native.execute_native(
            output / "provider", spec["request"]["instruments"], schedule, prediction, config
        )
        guard()
        orders, steps = packages.pop("execution_orders"), packages.pop("holding_steps_by_session")
        packages.update(
            execution_orders_sha256=digest(orders), holding_steps_by_session_sha256=digest(steps)
        )
        accounting = replay.audit_accounting(report, positions, orders, config["account"])
        metrics, diagnostics = replay._metrics(report, prediction, labels)
        report.to_parquet(output / "portfolio-report.parquet")
        for name, artifact in (
            ("positions.json", positions),
            ("execution-orders.json", orders),
            ("holding-steps.json", steps),
            ("accounting.json", accounting),
            ("diagnostics.json", diagnostics),
        ):
            parent._write_json(output / name, artifact)
        _unchanged_input(parent_root, manifest, parent_specification_sha256, signal_kind)
        require(
            ready_dataset(version_root, data_database) == spec["data_binding"]
            and _execution_sources(signal_kind, controlled) == sources
            and (not controlled or execution_context.capture() == context),
            "SOURCE_OR_READY_CHANGED",
        )
        result = signed(
            {
                **AUTHORITY,
                **policies,
                **metadata,
                **context_fields,
                "schema_version": CONTROLLED_RESULT_SCHEMA if controlled else RESULT_SCHEMA,
                "run_id": run_id,
                "contract_sha256": contract["evidence_sha256"],
                "data_binding": spec["data_binding"],
                "knowledge_mode": spec["request"]["knowledge_mode"],
                "parent_specification_sha256": parent_specification_sha256,
                "provider_inventory_sha256": digest(inventory),
                "schedule": schedule,
                "executed_sessions": len(report),
                "selected_score_rows": len(prediction),
                "metrics": metrics,
                "total_fees": accounting["total_fees"],
                "packages": packages,
                "execution_source_revision": source_revision,
                "execution_source_sha256": sources,
                "state": "COMPLETE_NONPRODUCTION_DIAGNOSTIC",
                "limitations": limitations,
                "elapsed_seconds": monotonic() - started,
                "process_peak_rss_bytes": replay._peak_rss(),
                "completed_at": datetime.now(UTC).isoformat(),
            }
        )
        parent._write_json(output / "result.json", result)
        archive = signed(
            {
                **AUTHORITY,
                "schema_version": CONTROLLED_ARCHIVE_SCHEMA if controlled else ARCHIVE_SCHEMA,
                "run_id": run_id,
                "files": {
                    p.relative_to(output).as_posix(): file_hash(p)
                    for p in output.rglob("*")
                    if p.is_file()
                },
            }
        )
        _verify(
            output,
            archive,
            parent_root,
            parent_specification_sha256,
            model_root,
            model_specification_sha256,
            guard,
            manifest,
        )
        guard()
        parent._write_json(output / "manifest.json", archive)
        guard()
        return result
    except Exception as error:
        (output / "manifest.json").unlink(missing_ok=True)
        context_sha = None
        if isinstance(error, native.HeldMarkUnavailable):
            rejected = signed(
                {
                    **AUTHORITY,
                    **context_fields,
                    "schema_version": failure_schema,
                    "run_id": run_id,
                    "context": error.context,
                    "contract_sha256": contract["evidence_sha256"] if contract else None,
                    "automatic_retry": False,
                }
            )
            parent._write_json(output / "rejected-execution-context.json", rejected)
            context_sha = rejected["evidence_sha256"]
        parent._write_json(
            output / "failure.json",
            signed(
                {
                    **AUTHORITY,
                    **context_fields,
                    **({"contract_sha256": contract["evidence_sha256"] if contract else None}
                       if controlled else {}),
                    "schema_version": failure_schema,
                    "run_id": run_id,
                    "state": "FAILED_NO_ACCEPTED_BACKTEST_RESULT",
                    "accepted_nav": None,
                    "rejected_context_sha256": context_sha,
                    "error_class": type(error).__name__,
                    "error_code": str(error) if re.fullmatch(r"[A-Z_0-9]+", str(error)) else None,
                    "automatic_retry": False,
                    "failed_at": datetime.now(UTC).isoformat(),
                }
            ),
        )
        raise


def _verify(
    root: Path,
    archive: dict[str, Any],
    parent_root: Path,
    parent_sha: str,
    model_root: Path | None,
    model_sha: str | None,
    guard: Callable[[], None],
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    require(not (root / "failure.json").exists(), "FAILED_OUTPUT_NOT_ACCEPTED")
    contract, result = (parent._read_json(root / name) for name in ("contract.json", "result.json"))
    controlled = archive.get("schema_version") == CONTROLLED_ARCHIVE_SCHEMA
    if controlled:
        context = execution_context.validate(contract.get("execution_context"))
        require(contract.get("execution_context_policy") == execution_context.POLICY
                and result.get("execution_context_policy") == execution_context.POLICY
                and result.get("execution_context") == context, "CONTROLLED_EXECUTION_CONTEXT")
    else:
        require(all("execution_context" not in doc and "execution_context_policy" not in doc
                    for doc in (contract, result)), "V1_HAS_NO_CONTROLLED_CONTEXT")
    policies = _policies(contract.get("signal_kind", ""))
    for document in (archive, contract, result):
        verify_signed(document)
        require(
            all(
                type(document.get(key)) is type(value) and document.get(key) == value
                for key, value in AUTHORITY.items()
            ),
            "ARCHIVE_AUTHORITY",
        )
    require(
        archive["schema_version"] == (CONTROLLED_ARCHIVE_SCHEMA if controlled else ARCHIVE_SCHEMA)
        and contract["schema_version"]
        == (CONTROLLED_CONTRACT_SCHEMA if controlled else CONTRACT_SCHEMA)
        and result["schema_version"] == (CONTROLLED_RESULT_SCHEMA if controlled else RESULT_SCHEMA)
        and archive["run_id"] == contract["run_id"] == result["run_id"]
        and result["contract_sha256"] == contract["evidence_sha256"]
        and result["state"] == "COMPLETE_NONPRODUCTION_DIAGNOSTIC"
        and all(
            digest(doc.get(key)) == digest(value)
            for doc in (contract, result)
            for key, value in policies.items()
        ),
        "ARCHIVE_SCOPE_OR_CONTRACT",
    )
    budgets = replay._budgets(contract["budgets"])
    require(parent._physical_usage(root) <= budgets["output_bytes"], "ARCHIVE_OUTPUT_BYTE_BUDGET")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    require(actual - {"manifest.json"} == set(archive["files"]), "ARCHIVE_INVENTORY")
    for name, expected in archive["files"].items():
        path = root / name
        require(
            path.resolve().is_relative_to(root.resolve())
            and not any(p.is_symlink() for p in (path, *path.parents))
            and file_hash(path) == expected,
            "ARCHIVE_PHYSICAL_HASH",
        )
    inventory = parent._read_json(root / "provider-inventory.json")
    spec, selected, original, prediction, labels, metadata = _inputs(
        parent_root=parent_root,
        parent_sha=parent_sha,
        kind=contract["signal_kind"],
        factor_ref=contract["factor_ref"],
        common_refs=contract["common_feature_refs"],
        span=contract["decision_range"],
        budgets=budgets,
        model_root=model_root,
        model_sha=model_sha,
        guard=guard,
        inventory=inventory,
        manifest=manifest,
    )
    require(
        all(doc.get(key) == value for doc in (contract, result) for key, value in metadata.items())
        and contract["parent_specification_sha256"]
        == result["parent_specification_sha256"]
        == parent_sha
        and contract["parent_manifest_sha256"] == file_hash(parent_root / "manifest.json")
        and contract["parent_experiment_id"] == original["experiment_id"]
        and contract["data_binding"] == result["data_binding"] == spec["data_binding"]
        and contract["instruments"] == spec["request"]["instruments"]
        and contract["knowledge_mode"]
        == result["knowledge_mode"]
        == spec["request"]["knowledge_mode"]
        and contract["schedule"] == result["schedule"] == replay._schedule(selected)
        and contract["label_policy"]
        == _label_policy(spec["request"]["label_horizon_sessions"], spec["maturity_at"]),
        "INPUT_CONTRACT_REPLAY",
    )
    reference = validate_strategy(
        parent._read_json(root / "reference-definition.json"), verify_runtime_source=False
    )
    config = native.native_settings_config(
        reference["spec"]["portfolio"], reference["spec"]["execution"]
    )
    config["quote_limits"] = {"cells": budgets["quote_cells"], "bytes": budgets["quote_bytes"]}
    require(
        digest(contract["native_config"]) == digest(config)
        and contract["portfolio"] == reference["spec"]["portfolio"]
        and contract["execution"] == reference["spec"]["execution"]
        and contract["reference_settings_sha256"] == reference["evidence_sha256"],
        "FROZEN_PORTFOLIO_SETTINGS_REPLAY",
    )
    sources = contract["execution_source_sha256"]
    require(
        set(sources) == set(_execution_source_names(contract["signal_kind"], controlled))
        and sources == result["execution_source_sha256"]
        and contract["source_revision"] == result["execution_source_revision"]
        and all(file_hash(root / "source" / name) == checksum for name, checksum in sources.items())
        and all(
            sources[name] == checksum for name, checksum in reference["source"]["files"].items()
        ),
        "ARCHIVED_SOURCE_BINDING",
    )
    require(
        all(
            sources["src/qtrade/" + name] == checksum
            for name, checksum in spec["runtime_source_sha256"].items()
        )
        and all(
            sources[name] == checksum for name, checksum in spec["parent_source_sha256"].items()
        ),
        "PARENT_EXECUTION_SOURCE_BINDING",
    )
    require(
        digest(inventory)
        == contract["provider_inventory_sha256"]
        == result["provider_inventory_sha256"]
        and all(
            name.startswith("provider/") and archive["files"].get(name) == value
            for name, value in inventory.items()
        ),
        "PROVIDER_INVENTORY_BINDING",
    )
    for name, series in (("predictions.parquet", prediction), ("labels.parquet", labels)):
        frame = replay._frame(
            root / name, rows=budgets["score_rows"], physical_bytes=budgets["score_bytes"]
        )
        require(
            list(frame) == [series.name] and frame.iloc[:, 0].equals(series),
            "SIGNAL_REPLAY_MISMATCH",
        )
    report = replay._frame(root / "portfolio-report.parquet", rows=2520, physical_bytes=16_000_000)
    require(
        [str(day.date()) for day in report.index]
        == [row["execution_session"] for row in result["schedule"]]
        and len(report) == result["executed_sessions"]
        and len(prediction) == result["selected_score_rows"],
        "EXECUTION_CALENDAR_OR_SCORES",
    )
    positions, orders, steps = (
        parent._read_json(root / name)
        for name in ("positions.json", "execution-orders.json", "holding-steps.json")
    )
    replay._audit_holding_steps(positions, orders, steps)
    replay._audit_recorded_prices(root, selected, positions, orders)
    accounting = replay.audit_accounting(report, positions, orders, config["account"])
    metrics, diagnostics = replay._metrics(report, prediction, labels)
    packages = result["packages"]
    require(
        accounting == parent._read_json(root / "accounting.json")
        and result["total_fees"] == accounting["total_fees"]
        and result["metrics"] == metrics
        and diagnostics == parent._read_json(root / "diagnostics.json")
        and packages["pyqlib"] == "0.9.7"
        and packages["continuous_native_backtest_calls"] == 1
        and packages["held_marks_checked_before_account_update"] is True
        and packages["execution_orders_sha256"] == digest(orders)
        and packages["holding_steps_by_session_sha256"] == digest(steps),
        "EXECUTION_EVIDENCE_REPLAY",
    )
    _unchanged_input(parent_root, original, parent_sha, contract["signal_kind"])
    return dict(result)


def verify_signal_portfolio(
    root: Path,
    *,
    parent_root: Path,
    parent_specification_sha256: str,
    model_root: Path | None = None,
    model_specification_sha256: str | None = None,
) -> dict[str, Any]:
    """Reload explicit dependencies and execution evidence; never fit or unpickle."""
    return _verify(
        root,
        parent._read_json(root / "manifest.json"),
        parent_root,
        parent_specification_sha256,
        model_root,
        model_specification_sha256,
        lambda: None,
    )
