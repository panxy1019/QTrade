"""Bounded native-Qlib factor evaluation over one parent-frozen benchmark bundle.

Reuse the shared input admission/quality mask and unchanged original metrics,
Decimal controls and archive resource checks. Native expression scores never
use a diagnostic label to decide their trading availability. No worker, old
archive/schema, parameter search, fitting or account operation is added here.
"""

from __future__ import annotations

import importlib
import inspect
import math
import re
import shutil
import tempfile
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from itertools import combinations
from pathlib import Path
from time import monotonic
from typing import Any, cast
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_long_backtest as resources
from qtrade.research import factor_long_evaluation as archive
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import evaluate_builtin, factor_ref
from qtrade.research.library_factors import (
    ALIASES,
    NATIVE_SOURCES,
    LibraryFactorRegistry,
    require,
    validate_library_definition,
)
from qtrade.research.qlib_publication import verify_signed

SCHEMA = "qtrade.factor-library-evaluation.v1"
CHUNK_SESSIONS = 64
MAX_SCORE_ROWS = 100 * 678 * 9
MAX_SCORE_BYTES = 128 * 1024**2
MAX_OUTPUT_BYTES = 512 * 1024**2
MAX_REPORT_BYTES = 128 * 1024**2
MAX_SECONDS = 1800
MAX_RSS = 4 * 1024**3
MIN_FREE_BYTES = 2 * 1024**3
SCORE_COLUMNS = ("session", "instrument", "factor_index", "raw_value", "value",
                 "eligible", "feature_reason")
POLICIES = {
    "quality": "SHARED_61_SESSION_QUALITY_MASK_NO_LABEL_FILTER",
    "labels": "RAW_NORMALIZED_CLOSE1_PURGE_ENDPOINT_OUTSIDE_EACH_SEGMENT",
    "direction": "FIXED_REVIEWED_HIGH_SCORE_NO_SIGN_SEARCH",
    "blocks": "FIXED_10_REQUESTED_SESSIONS_FROM_START_LAST_BLOCK_RETAINED",
    "groups": "ASCENDING_SCORE_THEN_INSTRUMENT_FLOOR_BOUNDARIES_FIVE_GROUPS",
    "redundancy": "ABS_TRAIN_MEAN_DAILY_SPEARMAN_GE_0_9_KEEP_ALL_RESULTS",
    "numeric": "OLD_DECIMAL_PARQUET_CONTROLS_NEW_NATIVE_PROVIDER_FLOAT32_STD_DDOF1",
    "clock": "RETROSPECTIVE_INPUT_CLOCK_UNKNOWN_DISCLOSED_NO_HISTORICAL_COMPUTATION_CLAIM",
    "resources": "64_SESSION_CHUNKS_4GIB_RSS_30MIN_512MIB_OUTPUT_EXTERNAL_NFS_RESERVATION",
    "execution": "SCORES_ONLY_NOT_PORTFOLIO_RETURNS_OR_PAPER_ADMISSION",
}


def _benchmark() -> Any:
    return importlib.import_module("qtrade.research.library_benchmark")


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    names = {
        "src/qtrade/research/library_factors.py",
        "src/qtrade/research/factor_library_evaluation.py",
        "src/qtrade/research/library_benchmark.py",
        "scripts/run_factor_library.py",
        *("src/qtrade/" + name for name in daily._source_snapshot()),
    }
    return {name: file_hash(root / name) for name in sorted(names)}


def _guard(root: Path, started: float) -> None:
    require(monotonic() - started <= MAX_SECONDS, "TIME_BUDGET")
    require(resources._peak_rss() <= MAX_RSS, "RSS_BUDGET")
    require(archive._physical_usage(root) <= MAX_OUTPUT_BYTES, "OUTPUT_BUDGET")
    require(shutil.disk_usage(root).free >= MIN_FREE_BYTES, "LOCAL_FREE_SPACE_BUDGET")


def _grid(contract: dict[str, Any]) -> Any:
    pd = importlib.import_module("pandas")

    symbols, days = contract["instruments"], contract["sessions"]
    require(type(symbols) is list and 1 <= len(symbols) <= 100 and symbols == sorted(set(symbols)),
            "BENCHMARK_INSTRUMENT_BOUND")
    require(type(days) is list and 3 <= len(days) <= 678 and days == sorted(set(days)),
            "BENCHMARK_SESSION_BOUND")
    require(type(contract["calendar"]) is list and len(contract["calendar"]) <= 4096
            and set(days) <= set(contract["calendar"]), "BENCHMARK_CALENDAR")
    require([row["name"] for row in contract["segments"]] == ["train", "valid", "test"],
            "BENCHMARK_SEGMENTS")
    archive._segments(contract["segments"], days)
    return pd.MultiIndex.from_product([pd.to_datetime(days), symbols],
                                      names=["datetime", "instrument"])


def _inputs(root: Path, expected: str) -> tuple[Any, ...]:
    benchmark = _benchmark()
    contract = benchmark.read_contract(root, expected_sha256=expected)
    benchmark.verify_bundle(root, expected_sha256=expected, verify_provider=True)
    grid = _grid(contract)
    eligibility = benchmark.load_eligibility(root)
    labels = benchmark.load_labels(root)
    closes = benchmark.load_raw_closes(root)
    require(eligibility.index.equals(grid) and labels.index.equals(grid)
            and str(eligibility.dtype) == "bool" and not eligibility.isna().any(),
            "EXACT_SHARED_QUALITY_AND_LABEL_GRID")
    require(closes.index.is_unique and closes.index.names == ["datetime", "instrument"]
            and {"close", "available_at", "observed_at"} <= set(closes.columns),
            "NORMALIZED_RAW_CLOSE_SCHEMA")
    require(len(closes) <= 100 * (678 + 61), "NORMALIZED_RAW_CLOSE_ROW_BOUND")
    return contract, grid, eligibility, labels, closes


def _clock_summary(closes: Any) -> dict[str, Any]:
    """Late collection clocks remain disclosed retrospective evidence, not PIT."""
    pd = importlib.import_module("pandas")
    unknown = late = 0
    actual_now = datetime.now(UTC)
    for (instant, _), row in closes.iterrows():
        clocks = []
        for name in ("available_at", "observed_at"):
            raw = row[name]
            value = None if pd.isna(raw) else raw.isoformat() if isinstance(raw, datetime) else raw
            clock = daily._clock(value)
            require(clock is None or clock <= actual_now, "INPUT_CLOCK_AFTER_ACTUAL_EVALUATION")
            clocks.append(clock)
        unknown += any(clock is None for clock in clocks)
        historical_barrier = datetime.fromisoformat(str(instant.date()) + "T15:05:00+08:00")
        late += any(clock is not None and clock > historical_barrier for clock in clocks)
    return {"normalized_raw_rows": len(closes), "rows_with_unknown_clock": unknown,
            "rows_collected_after_historical_session_decision": late,
            "mode": "RETROSPECTIVE_RECONSTRUCTION_NOT_PIT_CERTIFICATION",
            "late_collection_clocks_used_to_delete_historical_rows": False}


def _native(provider: Path, tracking: Path, definitions: list[dict[str, Any]]) -> Any:
    qlib = importlib.import_module("qlib")
    require(qlib.__version__ == "0.9.7", "NATIVE_VERSION")
    for name, expected in NATIVE_SOURCES.items():
        require(file_hash(Path(inspect.getfile(importlib.import_module(name)))) == expected,
                "NATIVE_SOURCE_CHANGED")
    qlib.init(provider_uri=str(provider), region="cn", kernels=1,
              expression_cache=None, dataset_cache=None,
              exp_manager={"class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
                           "kwargs": {"uri": tracking.as_uri(),
                                      "default_exp_name": "factor-library-no-fit"}})
    parser = importlib.import_module("qlib.data.data").LocalExpressionProvider()
    for definition in definitions:
        expression = parser.get_expression_instance(definition["expression"])
        left, right = expression.get_extended_window_size()
        require(type(left) is int and type(right) is int and right == 0
                and left == definition["required_sessions"] - 1, "FEATURE_DEPENDENCY_WINDOW")
    return importlib.import_module("qlib.data").D


def _legacy_values(contract: dict[str, Any], grid: Any, closes: Any,
                   definitions: list[dict[str, Any]]) -> list[dict[tuple[str, str], str]]:
    lookup: dict[tuple[str, str], Decimal | None] = {}
    for (instant, symbol), row in closes.iterrows():
        try:
            value = Decimal(str(row["close"]))
            lookup[(str(instant.date()), symbol)] = (
                value if value.is_finite() and value > 0 else None)
        except (ValueError, ArithmeticError):
            lookup[(str(instant.date()), symbol)] = None
    calendar = contract["calendar"]
    result = []
    for definition in definitions:
        selected: dict[tuple[str, str], str] = {}
        required = definition["required_closes"]
        for day in contract["sessions"]:
            position = calendar.index(day)
            history_days = calendar[max(0, position - required + 1):position + 1]
            histories: dict[str, tuple[Decimal, ...]] = {}
            if len(history_days) == required:
                for symbol in contract["instruments"]:
                    values = tuple(lookup.get((session, symbol)) for session in history_days)
                    if all(value is not None for value in values):
                        histories[symbol] = cast(tuple[Decimal, ...], values)
            computed = evaluate_builtin(definition, histories) if histories else {}
            selected.update({(day, symbol): str(value) for symbol, value in computed.items()})
        result.append(selected)
    require(len(grid) <= 100 * 678, "LEGACY_GRID_BOUND")
    return result


def _compute_raw(root: Path, contract: dict[str, Any], grid: Any, closes: Any,
                 definitions: list[dict[str, Any]], output: Path, started: float) -> list[Any]:
    pd = importlib.import_module("pandas")

    legacy = _legacy_values(contract, grid, closes, definitions[:3])
    result = [pd.Series([rows.get((str(day.date()), symbol)) for day, symbol in grid],
                        index=grid, dtype=object) for rows in legacy]
    native = _native(root / contract["provider"], output / "native-tracking", definitions[3:])
    expressions = [row["expression"] for row in definitions[3:]]
    native_values = [pd.Series(None, index=grid, dtype=object) for _ in expressions]
    for offset in range(0, len(contract["sessions"]), CHUNK_SESSIONS):
        _guard(output, started)
        days = contract["sessions"][offset:offset + CHUNK_SESSIONS]
        require(len(days) * len(contract["instruments"]) * 158 <= 100 * 64 * 158,
                "ORIGINAL_CHUNK_FEATURE_CELL_CAP")
        frame = native.features(contract["instruments"], expressions,
                                start_time=days[0], end_time=days[-1])
        require(frame.index.is_unique and list(frame.columns) == expressions
                and len(frame) <= len(days) * len(contract["instruments"])
                and int(frame.memory_usage(index=True, deep=True).sum()) <= 64 * 1024**2,
                "NATIVE_FEATURE_FRAME_BOUND")
        require(frame.index.names == ["instrument", "datetime"], "NATIVE_FEATURE_INDEX")
        frame = frame.swaplevel().sort_index()
        chunk_grid = pd.MultiIndex.from_product([pd.to_datetime(days), contract["instruments"]],
                                                names=["datetime", "instrument"])
        require(frame.index.isin(chunk_grid).all(), "NATIVE_FEATURE_OUTSIDE_GRID")
        frame = frame.reindex(chunk_grid)
        for index, expression in enumerate(expressions):
            native_values[index].loc[chunk_grid] = [
                str(float(value)) if value is not None and math.isfinite(float(value)) else None
                for value in frame[expression]
            ]
        _guard(output, started)
    return [*result, *native_values]


def _score_frame(grid: Any, raw: list[Any], quality: Any) -> Any:
    pd = importlib.import_module("pandas")

    frames = []
    for index, series in enumerate(raw):
        require(series.index.equals(grid), "FACTOR_SCORE_GRID")
        finite = series.notna()
        usable = quality & finite
        frames.append(pd.DataFrame({
            "session": [str(day.date()) for day, _ in grid],
            "instrument": grid.get_level_values("instrument"), "factor_index": index,
            "raw_value": series.to_numpy(), "value": series.where(usable, None).to_numpy(),
            "eligible": quality.to_numpy(), "feature_reason": [
                "SHARED_61_SESSION_QUALITY_REJECTED" if not allowed
                else "NATIVE_CORRELATION_UNDEFINED_OR_NONFINITE" if index == 6 and not valid
                else "FACTOR_DEPENDENCY_INVALID_OR_NONFINITE" if not valid else None
                for allowed, valid in zip(quality, finite, strict=True)
            ],
        }))
    result = pd.concat(frames, ignore_index=True)
    result["factor_index"] = result["factor_index"].astype("int8")
    for column in ("raw_value", "value", "feature_reason"):
        result[column] = result[column].astype(object).where(result[column].notna(), None)
    require(len(result) <= MAX_SCORE_ROWS and list(result.columns) == list(SCORE_COLUMNS),
            "SCORE_ROW_BOUND")
    return result


def _groups(days: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"group": group, "valid_days": len(values),
             "sample_count": sum(row["count"] for day in days for row in day["groups"]
                                 if row["group"] == group),
             "mean_daily_label": daily._average(values)}
            for group in range(1, 6)
            for values in [[Decimal(row["mean_label"]) for day in days for row in day["groups"]
                            if row["group"] == group and row["mean_label"] is not None]]]


def _diagnostics(contract: dict[str, Any], scores: Any, labels: Any,
                  clocks: dict[str, Any]) -> dict[str, Any]:
    grouped = {index: rows for index, rows in scores.groupby("factor_index", sort=True)}
    daily_rows: dict[str, list[dict[str, Any]]] = {str(index): [] for index in range(9)}
    correlation: list[dict[str, Any]] = []
    previous: dict[str, set[str] | None] = dict.fromkeys(daily_rows)
    calendar = contract["calendar"]
    day_labels = {str(day.date()): values for day, values in labels.groupby(level="datetime")}
    feature_days = {index: {day: frame for day, frame in rows.groupby("session")}
                    for index, rows in grouped.items()}
    for day in contract["sessions"]:
        segment = next(row for row in contract["segments"] if row["start"] <= day <= row["end"])
        position = calendar.index(day) + 1
        endpoint = calendar[position] if position < len(calendar) else None
        purged = endpoint is None or endpoint > segment["end"]
        raw_labels = {} if purged else {
            symbol: Decimal(str(value)) for (_, symbol), value in day_labels[day].items()
            if value is not None and math.isfinite(float(value))
        }
        values_by_factor = {}
        for index in range(9):
            rows = feature_days[index][day]
            values = {row.instrument: Decimal(row.value) for row in rows.itertuples()
                      if row.value is not None}
            values_by_factor[index] = values
            key = str(index)
            metrics = daily._daily_metrics(values, raw_labels, minimum=30, quantiles=5,
                                           previous_top=previous[key])
            metrics.update(session=day, segment=segment["name"], candidates=len(rows),
                           feature_valid=len(values), label_valid=len(raw_labels),
                           raw_feature_valid=int(rows["raw_value"].notna().sum()),
                           shared_quality_valid=int(rows["eligible"].sum()),
                           label_exit_session=endpoint,
                           label_purge_reason="LABEL_ENDPOINT_OUTSIDE_DECLARED_SEGMENT"
                           if purged else None)
            daily_rows[key].append(metrics)
            previous[key] = set(metrics["top_instruments"]) if metrics["top_instruments"] else None
        for left, right in combinations(range(9), 2):
            common = sorted(set(values_by_factor[left]) & set(values_by_factor[right]))
            correlation.append({"session": day, "segment": segment["name"],
                                "left_factor_index": left, "right_factor_index": right,
                                **daily._correlation(
                                    [values_by_factor[left][s] for s in common],
                                    [values_by_factor[right][s] for s in common], 30)})
    factors = []
    for index, alias in enumerate(ALIASES):
        days = daily_rows[str(index)]
        segments = [{"name": segment["name"],
                     "summary": daily._summarize(selected), "groups": _groups(selected)}
                    for segment in contract["segments"]
                    for selected in [[row for row in days if row["segment"] == segment["name"]]]]
        factors.append({"factor_index": index, "alias": alias, "summary": daily._summarize(days),
                        "coverage": {"requested_rows": len(contract["instruments"]) * len(days),
                                     **{key: sum(row[key] for row in days) for key in (
                                         "raw_feature_valid", "shared_quality_valid",
                                         "feature_valid", "label_valid", "pairs")}},
                        "segments": segments, "stability": [
                            {"start": days[offset]["session"], "end": block[-1]["session"],
                             **daily._summarize(block)}
                            for offset in range(0, len(days), 10)
                            for block in [days[offset:offset + 10]]]})
    correlations = []
    for left, right in combinations(range(9), 2):
        rows = [row for row in correlation if row["left_factor_index"] == left
                and row["right_factor_index"] == right]
        train = [row for row in rows if row["segment"] == "train"]
        training = daily._series([row["spearman"] for row in train])
        correlations.append({"left_factor_index": left, "right_factor_index": right,
                             "pearson": daily._series([row["pearson"] for row in rows]),
                             "spearman": daily._series([row["spearman"] for row in rows]),
                             "train_spearman": training,
                             "train_redundant": abs(Decimal(training["mean"])) >= Decimal("0.9")
                             if training["mean"] is not None else None,
                             "redundancy_action": "KEEP_ALL_PREDECLARED_RESULTS"})
    return {"factors": factors, "daily_metrics": daily_rows,
            "correlation_daily": correlation, "correlations": correlations,
            "policies": POLICIES, "input_clocks": clocks, "historical_test_observed": True,
            "portfolio_execution_performed": False}


def _write_scores(path: Path, frame: Any) -> None:
    pa = importlib.import_module("pyarrow")
    pq = importlib.import_module("pyarrow.parquet")

    schema = pa.schema([("session", pa.string()), ("instrument", pa.string()),
                        ("factor_index", pa.int8()), ("raw_value", pa.string()),
                        ("value", pa.string()), ("eligible", pa.bool_()),
                        ("feature_reason", pa.string())])
    with path.open("xb") as handle:
        pq.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False), handle,
                       compression="zstd")
    require(path.stat().st_size <= MAX_SCORE_BYTES, "SCORE_BYTE_BOUND")


def _read_scores(root: Path, manifest: dict[str, Any]) -> Any:
    pq = importlib.import_module("pyarrow.parquet")

    path = root / "scores.parquet"
    require(not path.is_symlink() and path.stat().st_size <= MAX_SCORE_BYTES
            and manifest["files"]["scores.parquet"] == file_hash(path), "SCORE_PHYSICAL_PIN")
    parquet = pq.ParquetFile(path)
    require(parquet.metadata.num_rows <= MAX_SCORE_ROWS
            and parquet.schema_arrow.names == list(SCORE_COLUMNS), "SCORE_PARQUET_BOUND")
    expanded = sum(parquet.metadata.row_group(group).total_byte_size
                   for group in range(parquet.metadata.num_row_groups))
    require(expanded <= MAX_REPORT_BYTES, "SCORE_EXPANDED_BOUND")
    result = parquet.read().to_pandas()
    for column in ("raw_value", "value", "feature_reason"):
        result[column] = result[column].astype(object).where(result[column].notna(), None)
    require(file_hash(path) == manifest["files"]["scores.parquet"], "SCORE_CHANGED_DURING_READ")
    return result


def evaluate_library(*, benchmark_root: Path, benchmark_sha256: str,
                     registry: LibraryFactorRegistry, ordered_factor_refs: list[dict[str, str]],
                     output_root: Path, source_revision: str) -> dict[str, Any]:
    daily._disabled()
    require(registry.read_only, "READ_ONLY_REGISTRY_REQUIRED")
    require(type(source_revision) is str and re.fullmatch(r"[a-f0-9]{40}", source_revision)
            is not None, "SOURCE_REVISION")
    definitions = [validate_library_definition(registry.get(ref)) for ref in ordered_factor_refs]
    require(tuple(row["alias"] for row in definitions) == ALIASES
            and all(row["source"]["revision"] == source_revision for row in definitions),
            "EXACT_NINE_FACTOR_ORDER_AND_SOURCE_REVISION")
    contract, grid, quality, labels, closes = _inputs(benchmark_root, benchmark_sha256)
    output = archive._isolated_output(output_root, (benchmark_root, registry.database,
                                                   Path(__file__).resolve().parents[3]))
    started, sources = monotonic(), _sources()
    try:
        _guard(output, started)
        raw = _compute_raw(benchmark_root, contract, grid, closes, definitions, output, started)
        _benchmark().verify_bundle(benchmark_root, expected_sha256=benchmark_sha256,
                                   verify_provider=True)
        scores = _score_frame(grid, raw, quality)
        _write_scores(output / "scores.parquet", scores)
        with localcontext(archive._context()):
            diagnostics = _diagnostics(contract, scores, labels, _clock_summary(closes))
        _guard(output, started)
        specification = signed({**AUTHORITY, "schema_version": SCHEMA,
                                "run_id": "factor-library-" + uuid4().hex,
                                "benchmark_id": contract["benchmark_id"],
                                "benchmark_sha256": benchmark_sha256,
                                "ordered_factor_refs": ordered_factor_refs,
                                "factor_definitions": definitions,
                                "source_revision": source_revision, "sources": sources,
                                "policies": POLICIES, "native_sources": NATIVE_SOURCES,
                                "score_rows": len(scores), "chunk_sessions": CHUNK_SESSIONS,
                                "created_at": datetime.now(UTC).isoformat()})
        archive._write_json(output / "specification.json", specification)
        archive._write_json(output / "diagnostics.json", diagnostics, MAX_REPORT_BYTES)
        require(_benchmark().read_contract(benchmark_root, expected_sha256=benchmark_sha256)
                == contract and _sources() == sources, "INPUT_OR_SOURCE_CHANGED_DURING_RUN")
        manifest = signed({**AUTHORITY, "schema_version": SCHEMA,
                           "run_id": specification["run_id"],
                           "specification_sha256": specification["evidence_sha256"],
                           "benchmark_sha256": benchmark_sha256,
                           "files": {name: file_hash(output / name) for name in (
                               "specification.json", "diagnostics.json", "scores.parquet")},
                           "state": "COMPLETE_NONPRODUCTION_FACTOR_DIAGNOSTIC"})
        archive._write_json(output / "manifest.json", manifest)
        _guard(output, started)
        return manifest
    except Exception as error:
        archive._write_json(output / "failure.json", {
            **AUTHORITY, "schema_version": SCHEMA, "state": "FAILED_RETAINED_NO_RETRY",
            "error_type": type(error).__name__, "research_or_account_promotion": False,
        })
        raise


def _archive_header(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    require(not (root / "failure.json").exists(), "FAILED_ARCHIVE")
    require(not any(part.is_symlink() for part in (root, *root.parents)), "ARCHIVE_SYMLINK")
    require(archive._physical_usage(root) <= MAX_OUTPUT_BYTES, "ARCHIVE_OUTPUT_BOUND")
    manifest = archive._read_json(root / "manifest.json")
    spec = archive._read_json(root / "specification.json")
    for value in (manifest, spec):
        verify_signed(value)
        require(value["schema_version"] == SCHEMA
                and all(type(value.get(key)) is type(item) and value.get(key) == item
                        for key, item in AUTHORITY.items()), "ARCHIVE_AUTHORITY")
    require(manifest["run_id"] == spec["run_id"]
            and manifest["specification_sha256"] == spec["evidence_sha256"]
            and manifest["benchmark_sha256"] == spec["benchmark_sha256"]
            and manifest["state"] == "COMPLETE_NONPRODUCTION_FACTOR_DIAGNOSTIC"
            and set(manifest["files"]) == {
                "specification.json", "diagnostics.json", "scores.parquet"}, "ARCHIVE_BINDING")
    for name, expected in manifest["files"].items():
        require(file_hash(root / name) == expected, "ARCHIVE_PHYSICAL_PIN")
    return manifest, spec


def verify_library_archive(root: Path, *, benchmark_root: Path,
                           benchmark_sha256: str) -> dict[str, Any]:
    """Recompute bounded native/Decimal scores and metrics; never fit any model."""
    daily._disabled()
    manifest, spec = _archive_header(root)
    require(spec["benchmark_sha256"] == benchmark_sha256 and spec["sources"] == _sources()
            and spec["policies"] == POLICIES and spec["native_sources"] == NATIVE_SOURCES,
            "ARCHIVE_SOURCE_OR_BENCHMARK")
    definitions = [validate_library_definition(row) for row in spec["factor_definitions"]]
    require(tuple(row["alias"] for row in definitions) == ALIASES
            and [factor_ref(row) for row in definitions] == spec["ordered_factor_refs"],
            "ARCHIVE_FACTOR_REFS")
    contract, grid, quality, labels, closes = _inputs(benchmark_root, benchmark_sha256)
    require(contract["benchmark_id"] == spec["benchmark_id"], "BENCHMARK_CONTENT_ID")
    scores = _read_scores(root, manifest)
    with tempfile.TemporaryDirectory(prefix="qtrade-library-verify-") as directory:
        scratch = Path(directory)
        raw = _compute_raw(benchmark_root, contract, grid, closes, definitions,
                           scratch, monotonic())
        expected = _score_frame(grid, raw, quality)
        require(scores.equals(expected), "NATIVE_OR_DECIMAL_SCORE_REPLAY")
    _benchmark().verify_bundle(benchmark_root, expected_sha256=benchmark_sha256,
                               verify_provider=True)
    with localcontext(archive._context()):
        diagnostic = _diagnostics(contract, expected, labels, _clock_summary(closes))
    require(diagnostic == archive._read_json(root / "diagnostics.json", MAX_REPORT_BYTES),
            "DIAGNOSTIC_REPLAY")
    require(_archive_header(root)[0] == manifest, "ARCHIVE_CHANGED_DURING_VERIFY")
    return manifest


def read_library_scores(root: Path, *, factor_ref: dict[str, str]) -> Any:
    """Load physically bound trading scores, including label-purged feature rows."""
    pd = importlib.import_module("pandas")

    manifest, spec = _archive_header(root)
    refs = spec["ordered_factor_refs"]
    require(factor_ref in refs and refs.count(factor_ref) == 1, "EXACT_FACTOR_REF_REQUIRED")
    frame = _read_scores(root, manifest)
    rows = frame[(frame["factor_index"] == refs.index(factor_ref)) & frame["value"].notna()]
    index = pd.MultiIndex.from_arrays([pd.to_datetime(rows["session"]), rows["instrument"]],
                                     names=["datetime", "instrument"])
    require(index.is_unique, "TRADING_SCORE_DUPLICATE")
    return pd.Series([float(Decimal(value)) for value in rows["value"]], index=index,
                     name="score").sort_index()
