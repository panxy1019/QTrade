"""Read-only factor diagnostics over already materialized combinatorial archives.

Reuse/gap audit: the archived FactorRegistry definitions own factor identity and
direction; factor_evaluation owns Decimal IC/ranks/groups/summary statistics;
factor_library_evaluation owns equal-day group aggregation. vn.py execution has
no frozen factor/label diagnostic contract. This adapter only streams archived
rows and binds a new external report; it never computes factors, fits a model,
replays a portfolio, opens a gateway or changes algorithm SOURCE_FILES.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, date, datetime
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from itertools import combinations
from pathlib import Path
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_library_evaluation as library_metrics
from qtrade.research import library_factors
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import factor_ref
from qtrade.research.workflow import canonical, digest

SCHEMA = "qtrade.combinatorial-factor-analysis.v1"
MIN_IC_PAIRS = 30
MIN_CORRELATION_PAIRS = 2
QUANTILES = 5
INPUTS = (
    "spec.json", "attempt.json", "inputs/materialization.json", "inputs/factors.parquet",
    "inputs/eligibility-labels.parquet", "inputs/factors.sqlite",
    "inputs/provider/calendars/day.txt",
)
SOURCE_FILES = (
    "src/qtrade/research/combinatorial_factor_analysis.py",
    "scripts/audit_combinatorial_factors.py",
    "src/qtrade/research/factor_evaluation.py",
    "src/qtrade/research/factor_library_evaluation.py",
    "src/qtrade/research/library_factors.py",
    "src/qtrade/research/factor_registry.py",
    "src/qtrade/research/metrics.py",
    "src/qtrade/research/factors.py",
    "src/qtrade/research/signal_baselines.py",
    "src/qtrade/research/workflow.py",
    "src/qtrade/research/data_versions.py",
    "src/qtrade/monitoring/data_freshness.py",
)
COUNTS = (
    "candidate_rows", "score_eligible_rows", "finite_feature_rows",
    "score_eligible_feature_rows", "finite_label_rows", "purged_label_rows", "valid_pairs",
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("FACTOR_ANALYSIS_" + code)


def _plain(path: Path, *, exists: bool = True) -> Path:
    require(path.is_absolute() and not any(p.is_symlink() for p in (path, *path.parents)),
            "ABSOLUTE_UNALIASED_PATH")
    require(not exists or path.exists(), "PATH_MISSING")
    return path.resolve()


def _json(path: Path) -> dict[str, Any]:
    require(path.is_file() and path.stat().st_size <= 32 * 1024**2, "JSON_BOUND")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        require(len(items) == len(dict(items)), "DUPLICATE_JSON_KEY")
        return dict(items)

    value = json.loads(path.read_bytes(), object_pairs_hook=pairs)
    require(type(value) is dict, "JSON_OBJECT")
    return dict(value)


def _snapshot(root: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "ARCHIVE_SYMLINK")
        if path.is_file():
            require(path.stat().st_nlink == 1, "ARCHIVE_HARDLINK")
            result[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size, "sha256": file_hash(path),
            }
    return result


def _sources() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[3]
    return {name: file_hash(repo / name) for name in SOURCE_FILES}


def _segments(spec: dict[str, Any]) -> dict[str, list[str]]:
    value = spec["segments"]
    require(type(value) is dict and set(value) == {"train", "valid", "test"}, "SEGMENTS")
    result = {}
    previous = ""
    for name in ("train", "valid", "test"):
        bounds = value[name]
        require(type(bounds) is list and len(bounds) == 2 and all(
            type(day) is str and date.fromisoformat(day).isoformat() == day for day in bounds),
            "SEGMENT_DATES")
        require(previous < bounds[0] <= bounds[1], "SEGMENT_OVERLAP")
        previous = bounds[1]
        result[name] = list(bounds)
    return result


def _definitions(database: Path, materialization: dict[str, Any],
                 order: list[str]) -> list[dict[str, Any]]:
    """Immutable SQLite URI cannot create WAL/SHM, even for an old WAL-mode DB."""
    require(not any(Path(str(database) + suffix).exists() for suffix in ("-wal", "-shm")),
            "REGISTRY_MUST_BE_CHECKPOINTED")
    refs = materialization["factor_refs"]
    require(type(refs) is list and len(refs) == len(order), "FACTOR_REFS")
    result = []
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for alias, ref in zip(order, refs, strict=True):
            require(type(ref) is dict and set(ref) == {
                "factor_id", "factor_version", "definition_sha256"}, "FACTOR_REF_FIELDS")
            row = db.execute(
                "SELECT definition_json FROM factor_definitions WHERE factor_id=? "
                "AND factor_version=? AND definition_sha256=?",
                tuple(ref[key] for key in ("factor_id", "factor_version", "definition_sha256")),
            ).fetchone()
            require(row is not None, "FACTOR_REF_NOT_ARCHIVED")
            definition = library_factors.validate_library_definition(
                json.loads(row[0]), verify_runtime_source=False)
            require(factor_ref(definition) == ref and definition["alias"] == alias,
                    "FACTOR_DEFINITION_BINDING")
            result.append(definition)
    return result


def _days(path: Path, columns: list[str], batch_rows: int) -> Iterator[tuple[Any, Any]]:
    """Carry only the final session across batches; row-group boundaries may differ."""
    import pandas as pd  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    parquet = pq.ParquetFile(path)
    names = [*columns, "datetime", "instrument"]
    require(set(names) <= set(parquet.schema_arrow.names), "PARQUET_COLUMNS")
    tail = None
    previous = None
    for batch in parquet.iter_batches(batch_size=batch_rows, columns=names, use_threads=False):
        frame = batch.to_pandas(ignore_metadata=True).set_index(["datetime", "instrument"])
        require(frame.index.is_unique and frame.index.is_monotonic_increasing
                and len(frame) > 0, "ORDERED_UNIQUE_GRID")
        require(previous is None or previous < frame.index[0], "BATCH_GRID_ORDER")
        previous = frame.index[-1]
        require(isinstance(frame.index.levels[0], pd.DatetimeIndex)
                and frame.index.levels[0].tz is None
                and all(type(symbol) is str for symbol in frame.index.get_level_values(1)),
                "GRID_TYPES")
        if tail is not None:
            frame = pd.concat([tail, frame])
        last = frame.index[-1][0]
        for day, rows in frame.loc[frame.index.get_level_values(0) < last].groupby(
                level="datetime", sort=True):
            require(day == day.normalize(), "DAILY_TIMESTAMP")
            yield day, rows
        tail = frame.loc[frame.index.get_level_values(0) == last]
    if tail is not None:
        day = tail.index[0][0]
        require(day == day.normalize(), "DAILY_TIMESTAMP")
        yield day, tail


def _summary(days: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {key: sum(row[key] for row in days) for key in COUNTS}
    denominator = counts["score_eligible_rows"]
    return {
        "coverage": {**counts, "feature_fraction_of_score_eligible": str(
            Decimal(counts["score_eligible_feature_rows"]) / denominator)
            if denominator else None},
        "metrics": daily._summarize(days),
        "groups": library_metrics._groups(days),
        "ic_reason_days": dict(sorted(Counter(
            row["correlation_reason"] for row in days if row["correlation_reason"]).items())),
    }


def _analyze(run: Path, spec: dict[str, Any], materialization: dict[str, Any],
             order: list[str], batch_rows: int) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    segments = _segments(spec)
    calendar = (run / "inputs/provider/calendars/day.txt").read_text().splitlines()
    require(calendar == sorted(set(calendar)) and all(
        date.fromisoformat(day).isoformat() == day for day in calendar), "OBSERVED_CALENDAR")
    requested = [day for day in calendar if any(a <= day <= z for a, z in segments.values())]
    factors: dict[str, list[dict[str, Any]]] = {alias: [] for alias in order}
    correlations: dict[tuple[str, str], list[dict[str, Any]]] = {
        pair: [] for pair in combinations(order, 2)}
    feature_days = _days(run / "inputs/factors.parquet", order, batch_rows)
    field_days = _days(run / "inputs/eligibility-labels.parquet", [
        "label", "label_endpoint", "score_eligible", "learning_eligible"], batch_rows)
    seen = []
    candidate_rows = 0
    score_eligible_rows = 0
    with localcontext():
        for (day, features), (other, fields) in zip(feature_days, field_days, strict=True):
            require(day == other and features.index.equals(fields.index), "INPUT_GRIDS_DIFFER")
            text = str(day.date())
            seen.append(text)
            require(any(a <= text <= z for a, z in segments.values()), "OUTSIDE_SEGMENTS")
            segment = next(name for name, (a, z) in segments.items() if a <= text <= z)
            for name in ("score_eligible", "learning_eligible"):
                require(pd.api.types.is_bool_dtype(fields[name]) and fields[name].notna().all(),
                        "BOOLEAN_ELIGIBILITY")
            score = fields["score_eligible"].to_numpy(dtype=bool)
            learn = fields["learning_eligible"].to_numpy(dtype=bool)
            require((~learn | score).all(), "LEARNING_IMPLIES_SCORE_ELIGIBILITY")
            labels = fields["label"].to_numpy(dtype=float)
            finite_label = np.isfinite(labels)
            endpoints = pd.to_datetime(fields["label_endpoint"], errors="raise")
            endpoint_ok = (endpoints.notna() & (endpoints > day)
                           & (endpoints <= pd.Timestamp(segments[segment][1]))).to_numpy()
            symbols = features.index.get_level_values("instrument")
            values_by_factor = {}
            for alias in order:
                values = features[alias].to_numpy(dtype=float)
                finite = np.isfinite(values)
                values_by_factor[alias] = {symbol: Decimal(str(value)) for symbol, value, valid
                    in zip(symbols, values, score & finite, strict=True) if valid}
                before_purge = score & learn & finite & finite_label
                paired = before_purge & endpoint_ok
                targets = {symbol: Decimal(str(value)) for symbol, value, valid
                    in zip(symbols, labels, paired, strict=True) if valid}
                row = daily._daily_metrics(values_by_factor[alias], targets, minimum=MIN_IC_PAIRS,
                                           quantiles=QUANTILES, previous_top=None)
                if row["correlation_reason"] == "CONSTANT_LEFT":
                    row.update(groups=[], groups_reason="CONSTANT_FACTOR",
                               long_short_spread=None)
                row.pop("top_instruments")
                row["groups"] = [{key: value for key, value in group.items()
                                  if key != "instruments"} for group in row["groups"]]
                row.update(session=text, segment=segment, candidates=len(features),
                    candidate_rows=len(features), score_eligible_rows=int(score.sum()),
                    finite_feature_rows=int(finite.sum()),
                    score_eligible_feature_rows=int((score & finite).sum()),
                    finite_label_rows=int(finite_label.sum()),
                    purged_label_rows=int(before_purge.sum() - paired.sum()),
                    valid_pairs=int(paired.sum()))
                factors[alias].append(row)
            if segment == "train":
                for (left, right), rows in correlations.items():
                    common = sorted(set(values_by_factor[left]) & set(values_by_factor[right]))
                    rows.append({"session": text, **daily._correlation(
                        [values_by_factor[left][symbol] for symbol in common],
                        [values_by_factor[right][symbol] for symbol in common],
                        MIN_CORRELATION_PAIRS)})
            candidate_rows += len(features)
            score_eligible_rows += int(score.sum())
    require(seen == requested and bool(seen), "OBSERVED_SESSION_COVERAGE")
    require(candidate_rows == materialization["candidate_rows"], "CANDIDATE_ROW_COUNT")
    require(score_eligible_rows == materialization["score_eligible_rows"],
            "SCORE_ELIGIBLE_ROW_COUNT")
    factor_reports = []
    for alias, days in factors.items():
        split = {}
        for name, bounds in segments.items():
            selected = [row for row in days if row["segment"] == name]
            years = sorted({row["session"][:4] for row in selected})
            split[name] = {"bounds": bounds,
                "history_classification": "OBSERVED_TEST_NOT_UNSEEN" if name == "test"
                    else "TRAIN_HISTORY" if name == "train" else "VALIDATION_HISTORY",
                **_summary(selected), "annual_stability": [
                    {"year": int(year), **_summary([
                        row for row in selected if row["session"].startswith(year)])}
                    for year in years]}
        factor_reports.append({"alias": alias, "segments": split, "daily_metrics": days})
    pairs = []
    for (left, right), days in correlations.items():
        rank = daily._series([row["spearman"] for row in days])
        pairs.append({"left": left, "right": right,
            "pearson": daily._series([row["pearson"] for row in days]), "spearman": rank,
            "train_redundant": abs(Decimal(rank["mean"])) >= Decimal("0.9")
                if rank["mean"] is not None else None,
            "redundancy_action": "KEEP_ALL_PREDECLARED_FACTORS", "daily": days})
    return {"factors": factor_reports, "train_correlations": pairs,
            "observed_decision_sessions": len(seen), "candidate_rows": candidate_rows}


def audit_factors(*, run_root: Path, expected_result_sha256: str, expected_run_id: str,
                  output_root: Path, batch_rows: int = 65_536) -> dict[str, Any]:
    """Create one external report; the entire original archive must remain exact."""
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(re.fullmatch(r"[a-f0-9]{64}", expected_result_sha256) is not None
            and re.fullmatch(r"combinatorial-[a-f0-9]{32}", expected_run_id) is not None,
            "EXPLICIT_ARCHIVE_PINS")
    require(type(batch_rows) is int and 1 <= batch_rows <= 1_048_576, "BATCH_ROWS")
    run = _plain(run_root)
    output = _plain(output_root, exists=False)
    require(not output.exists() and output.parent.is_dir()
            and not output.is_relative_to(run) and not run.is_relative_to(output),
            "NEW_DISJOINT_OUTPUT_REQUIRED")
    before = _snapshot(run)
    require(before["result.json"]["sha256"] == expected_result_sha256, "RESULT_PHYSICAL_PIN")
    result = _json(run / "result.json")
    body = {key: value for key, value in result.items() if key != "result_sha256"}
    require(result["result_sha256"] == digest(body) and result["run_id"] == expected_run_id
            and result["schema_version"] == "qtrade.combinatorial-result.v1"
            and result["state"] in {"COMPLETE_RESEARCH_ONLY", "COMPLETE_WITH_REJECTIONS"}
            and result["live_trading_enabled"] is False, "COMPLETED_ARCHIVE_IDENTITY")
    require(before == {**result["files"], "result.json": before["result.json"]},
            "COMPLETE_ARCHIVE_PHYSICAL_INVENTORY")
    require(set(INPUTS) <= set(before), "MATERIALIZED_INPUTS_REQUIRED")
    spec = _json(run / "spec.json")
    attempt = _json(run / "attempt.json")
    materialization = _json(run / "inputs/materialization.json")
    order = spec["factor_ids"]
    require(type(order) is list and bool(order) and len(order) == len(set(order))
            and set(order) <= set(library_factors.ALIASES)
            and materialization["factor_ids"] == order, "ORDERED_FACTORS")
    require(result["spec_sha256"] == digest(spec) == attempt["spec_sha256"]
            and attempt["run_id"] == expected_run_id
            and materialization["dataset_id"] == spec["dataset_id"]
            and materialization["contract_sha256"] == spec["dataset_contract_sha256"],
            "MATERIALIZATION_SPEC_BINDING")
    definitions = _definitions(run / "inputs/factors.sqlite", materialization, order)
    sources = _sources()
    context = Context(prec=28, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999,
                      capitals=1, clamp=0, traps=[DivisionByZero, InvalidOperation, Overflow])
    with localcontext(context):
        analysis = _analyze(run, spec, materialization, order, batch_rows)
    require(_snapshot(run) == before and _sources() == sources, "INPUT_OR_ANALYSIS_SOURCE_CHANGED")
    report = {**AUTHORITY, "schema_version": SCHEMA, "state": "COMPLETE_SIDECAR_FACTOR_DIAGNOSTICS",
        "observed_at": datetime.now(UTC).isoformat(), "source_run_id": expected_run_id,
        "archive_source_revision": attempt["source_revision"],
        "archive_result_sha256": expected_result_sha256, "archive_inventory": before,
        "archive_inventory_sha256": digest(before), "analysis_sources": sources,
        "analysis_source_sha256": digest(sources),
        "analysis_source_binding": "EXACT_PHYSICAL_BYTES",
        "ordered_factor_ids": order, "factor_definitions": definitions,
        "wiring_only": spec["wiring_only"], "historical_test_observed": True,
        "model_activation": False, "paper_admission": False,
        "policies": {"ic_minimum_pairs": MIN_IC_PAIRS, "groups_minimum_pairs": MIN_IC_PAIRS,
            "quantiles": QUANTILES, "factor_correlation_minimum_pairs": MIN_CORRELATION_PAIRS,
            "feature_universe": "ARCHIVED_SCORE_ELIGIBLE_MASK_WITHOUT_LABEL_FILTER",
            "labels": materialization["label_basis"],
            "purge": "LABEL_ENDPOINT_STRICTLY_AFTER_DECISION_WITHIN_EACH_SEGMENT",
            "direction": "ARCHIVED_VALUES_AND_DEFINITIONS_HIGHER_SCORE_NO_SIGN_SELECTION",
            "groups": "ASCENDING_SCORE_INSTRUMENT_TIES_GROSS_CLOSE_LABEL_MEANS_NOT_NET_PORTFOLIOS",
            "groups_constant_factor": "NULL_NO_ARTIFICIAL_INSTRUMENT_TIE_SPREAD",
            "aggregation": "EQUAL_WEIGHT_VALID_DAYS_NO_POOLED_CROSS_SEGMENT_IC",
            "redundancy": "TRAIN_ONLY_ABS_MEAN_DAILY_SPEARMAN_GE_0_9_NO_AUTOMATIC_REMOVAL",
            "correlation_scope": "TRAIN_ONLY_SCORE_ELIGIBLE_PAIRWISE_COMPLETE_NO_LABEL_DEPENDENCY",
            "batch_rows": batch_rows,
            "streaming": "COMPLETE_SESSIONS_CARRIED_ACROSS_PARQUET_BATCHES"},
        "reuse_audit": ["ARCHIVED_FACTOR_REGISTRY_IMMUTABLE_READ_ONLY_URI",
            "factor_evaluation._daily_metrics/_summarize/_correlation/_series",
            "factor_library_evaluation._groups", "NO_FACTOR_RECOMPUTATION_OR_EXECUTION_ENGINE"],
        "input_protection": {"whole_archive_before_after_equal": True,
            "sqlite_wal_or_shm_created": False, "old_run_files_written": False,
            "model_fit_performed": False, "portfolio_replay_performed": False},
        "runtime_packages": {name: importlib.metadata.version(name)
                             for name in ("numpy", "pandas", "pyarrow")},
        "limitations": ["RETROSPECTIVE_ARCHIVED_HISTORY_NOT_UNSEEN_OR_FORWARD_EVIDENCE",
            "CLOSE_LABEL_GROUP_MEANS_ARE_GROSS_NOT_NEXT_OPEN_EXECUTABLE_NET_RETURNS",
            "INSUFFICIENT_IC_PAIRS_REMAIN_NULL_NOT_ZERO",
            "CORRELATIONS_WITH_SMALL_CROSS_SECTIONS_ARE_DESCRIPTIVE_NOT_4000_ACCEPTANCE",
            "TRAIN_REDUNDANCY_FLAGS_DO_NOT_REMOVE_FACTORS_OR_SELECT_VALID_TEST_SIGN",
            "FACTOR_DIAGNOSTICS_DO_NOT_REPLACE_DATASET_ACCEPTANCE_OR_PORTFOLIO_RISK"], **analysis}
    report = signed({**report, "analysis_id": digest(report)})
    output.mkdir()
    with (output / "factor-analysis.json").open("xb") as handle:
        handle.write(canonical(report) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    if os.name == "posix":
        descriptor = os.open(output, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    return report
