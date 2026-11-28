"""Freeze a retrospective complete-coverage control panel, without changing data.

Reuse/gap audit: READY owns admission and full file integrity, the existing
factor request/definitions own warmup, and the native adapter owns quote fields.
The bounded bin reader adapts factor_long_backtest._provider_price's exact
little-endian float32 offset format, reading one instrument/field/window at a
time rather than opening a file per cell. Parquet filtering adapts the daily
evaluator's close-column/window reader. vn.py has no data completeness selector.

This deliberately uses future window availability. It is neither a PIT universe
nor a repair of any rejected experiment. No return, IC or factor value is used.
Archive hashes are content identities, not signatures. External manifest identity
is required for archive verification; price truth requires the frozen READY input.
"""

from __future__ import annotations

import math
import re
import shutil
import struct
from datetime import UTC, date, datetime, time
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_long_evaluation as archive
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.factor_strategy_backtest import QUOTE_FIELDS
from qtrade.research.strategy_contract import ready_dataset, supported_universe

SCHEMA = "qtrade.research-complete-universe.v1"
BUDGET_FIELDS = {
    "archive_bytes", "file_bytes", "quote_cells", "parquet_uncompressed_bytes",
    "decoded_bytes", "gap_cells", "total_seconds", "output_bytes", "minimum_free_bytes",
}
LIMITATIONS = [
    "RETROSPECTIVE_WINDOW_COMPLETENESS_AND_SURVIVORSHIP_SELECTION_BIAS",
    "NOT_POINT_IN_TIME_NOT_BLIND_NOT_UNSEEN_NOT_DYNAMIC_LIVE_UNIVERSE",
    "COMPLETENESS_ONLY_NO_RETURN_IC_FACTOR_SCORE_OR_PROFIT_SELECTION",
    "NEW_CONTROL_PANEL_DOES_NOT_REPAIR_OR_RELABEL_PRIOR_STRICT_REJECTIONS",
    "HISTORICAL_PIT_ADJUSTMENTS_AND_ACTUAL_EXECUTION_CONSTRAINTS_NOT_CERTIFIED",
    "FULL_WINDOW_QUALIFICATION_AND_ALL_12_FINITE_PROVIDER_FIELDS_REQUIRED",
    "CLOSE_LABEL_COMPLETENESS_IS_POSTHOC_SAMPLE_SELECTION_NOT_TRADING_LABEL_FILTER",
    "BUDGETS_ARE_STAGE_BOUNDARY_CHECKS_NOT_HARD_TIMEOUT_OR_RSS_LIMITS",
    "ARCHIVE_BYTES_IS_ONE_FULL_ARCHIVE_SIZE_NOT_CUMULATIVE_IO_OR_PEAK_RAM",
    "NO_REGISTRY_PUBLICATION_MODEL_ACTIVATION_PAPER_OR_LIVE_AUTHORITY",
]
_SOURCE_FILES = (
    "src/qtrade/research/research_universe.py", "scripts/select_research_universe.py",
    "src/qtrade/research/data_versions.py", "src/qtrade/research/strategy_contract.py",
    "src/qtrade/research/factor_evaluation.py", "src/qtrade/research/factor_long_evaluation.py",
    "src/qtrade/research/factor_registry.py", "src/qtrade/research/factor_strategy_backtest.py",
    "src/qtrade/market_data/akshare.py", "src/qtrade/monitoring/data_freshness.py",
    "src/qtrade/research/model_registry.py", "src/qtrade/research/workflow.py",
)


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("RESEARCH_UNIVERSE_" + code)


def _budgets(value: dict[str, Any]) -> dict[str, int]:
    _require(isinstance(value, dict) and set(value) == BUDGET_FIELDS
             and all(type(item) is int and item > 0 for item in value.values()),
             "POSITIVE_EXPLICIT_BUDGETS_REQUIRED")
    return dict(value)


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in _SOURCE_FILES}


def _window(request: dict[str, Any], definitions: list[dict[str, Any]],
            calendar: list[str], now: datetime) -> dict[str, Any]:
    sessions = [item["session"] for item in request["decisions"]]
    _require(1 <= len(calendar) <= 4096 and calendar == sorted(set(calendar))
             and set(sessions) <= set(calendar), "CALENDAR_SCOPE_INVALID")
    positions = [calendar.index(day) for day in sessions]
    _require(positions == list(range(positions[0], positions[-1] + 1)),
             "CONTIGUOUS_COMMON_DECISIONS_REQUIRED")
    warmup = max(item["required_closes"] for item in definitions)
    first = positions[0] - warmup + 1
    last = positions[-1] + max(1, request["label_horizon_sessions"])
    _require(first >= 0, "FULL_WARMUP_OUTSIDE_READY_CALENDAR")
    _require(last < len(calendar), "LABEL_OR_NEXT_EXECUTION_OUTSIDE_READY_CALENDAR")
    _require(datetime.combine(date.fromisoformat(calendar[last]), time(15), SHANGHAI)
             <= now, "WINDOW_NOT_MATURE")
    return {"required_closes": warmup, "first_index": first, "last_index": last,
            "sessions": calendar[first:last + 1], "decision_start": sessions[0],
            "decision_end": sessions[-1], "execution_start": calendar[positions[0] + 1],
            "execution_end": calendar[positions[-1] + 1],
            "label_end": calendar[positions[-1] + request["label_horizon_sessions"]]}


def _bound_entry(root: Path, version: dict[str, Any], name: str,
                 maximum: int) -> dict[str, Any]:
    path = root / name
    _require(name in version["files"] and path.is_file()
             and not any(p.is_symlink() for p in (path, *path.parents))
             and path.resolve().is_relative_to(root.resolve()), "INPUT_NOT_VERSION_BOUND")
    _require(path.stat().st_size <= maximum, "INPUT_FILE_BYTE_BUDGET_EXCEEDED")
    _require(file_hash(path) == version["files"][name], "INPUT_CHANGED_BEFORE_READ")
    return {"path": name, "bytes": path.stat().st_size, "sha256": version["files"][name]}


def _provider_window(path: Path, first: int, last: int) -> list[float | None]:
    """Exact Qlib bin offsets; absent leading/trailing rows remain missing."""
    size = path.stat().st_size
    _require(size >= 4 and size % 4 == 0, "BIN_SIZE_INVALID")
    with path.open("rb") as handle:
        header = struct.unpack("<f", handle.read(4))[0]
        _require(math.isfinite(header) and header >= 0 and header == int(header),
                 "BIN_OFFSET_INVALID")
        start, stop = max(first, int(header)), min(last + 1, int(header) + size // 4 - 1)
        values: list[float | None] = [None] * (last - first + 1)
        if start < stop:
            handle.seek(4 * (start - int(header) + 1))
            raw = handle.read(4 * (stop - start))
            _require(len(raw) == 4 * (stop - start), "BIN_CHANGED_DURING_READ")
            values[start - first:stop - first] = struct.unpack("<" + "f" * (stop - start), raw)
        return values


def _quote_reason(field: str, value: float | None) -> str | None:
    if value is None:
        return "BIN_ROW_MISSING"
    if not math.isfinite(value):
        return "BIN_NONFINITE"
    if field in {"open", "high", "low", "close", "vwap", "factor"} and value <= 0:
        return "BIN_NONPOSITIVE_PRICE_OR_FACTOR"
    if field in {"volume", "amount", "capacity"} and value < 0:
        return "BIN_NEGATIVE_VOLUME_AMOUNT_OR_CAPACITY"
    if field in {"buy_block", "sell_block"} and value not in (0, 1):
        return "BIN_INVALID_BLOCK_FLAG"
    return None


def _normalized_closes(path: Path, sessions: list[str], calendar_rows: int,
                       budgets: dict[str, int], usage: dict[str, int]) -> dict[str, Any]:
    import pyarrow as pa  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    parquet = pq.ParquetFile(path)
    _require(parquet.metadata.num_rows <= calendar_rows
             and {"date", "close"} <= set(parquet.schema_arrow.names), "PARQUET_SCHEMA_OR_ROWS")
    # Close and date only: no returns, labels or factor scores are read/derived.
    columns = ["date", "close"]
    usage["parquet_uncompressed_bytes"] += sum(
        parquet.metadata.row_group(group).column(column).total_uncompressed_size
        for group in range(parquet.metadata.num_row_groups)
        for column in range(parquet.metadata.row_group(group).num_columns)
        if parquet.metadata.row_group(group).column(column).path_in_schema in columns)
    _require(usage["parquet_uncompressed_bytes"] <= budgets["parquet_uncompressed_bytes"],
             "PARQUET_UNCOMPRESSED_BYTE_BUDGET_EXCEEDED")
    is_date = pa.types.is_date(parquet.schema_arrow.field("date").type)
    lower: str | date = date.fromisoformat(sessions[0]) if is_date else sessions[0]
    upper: str | date = date.fromisoformat(sessions[-1]) if is_date else sessions[-1]
    table = pq.read_table(path, columns=columns,
                          filters=[("date", ">=", lower), ("date", "<=", upper)])
    usage["decoded_bytes"] += table.nbytes
    _require(table.num_rows <= len(sessions) and usage["decoded_bytes"] <= budgets["decoded_bytes"],
             "PARQUET_DECODED_BUDGET_EXCEEDED")
    result: dict[str, Any] = {}
    for row in table.to_pylist():
        day = str(row["date"])
        _require(day in sessions and day not in result, "NORMALIZED_SESSION_GRID_INVALID")
        result[day] = row["close"]
    return result


def select_research_universe(*, version_root: Path, data_database: Path,
                            registry: FactorRegistry, request: dict[str, Any],
                            budgets: dict[str, Any], output_root: Path,
                            source_revision: str, now: datetime) -> dict[str, Any]:
    """Select using only frozen window completeness, retaining every exact gap.

    ``request`` is the unchanged daily/long evaluator request with candidate codes.
    The emitted selected-request.json differs only in its instruments. It is the
    request value for run_factor_long_evaluation.py; segments and evaluator budgets
    remain separately explicit. An empty selection emits evidence but no request.
    No source database or provider is ever opened for writing.
    """
    daily._disabled()
    _require(registry.read_only, "READ_ONLY_FACTOR_REGISTRY_REQUIRED")
    _require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None,
             "SOURCE_REVISION_REQUIRED")
    _require(now.tzinfo is not None and now.utcoffset() is not None
             and now <= datetime.now(UTC), "AWARE_NONFUTURE_MATURITY_REQUIRED")
    request = daily._request(request, now)
    _require(request["knowledge_mode"] == "RETROSPECTIVE_RECONSTRUCTION",
             "RETROSPECTIVE_SELECTION_ONLY")
    limits = _budgets(budgets)
    output = archive._isolated_output(output_root, (Path(__file__).resolve().parents[3],
        version_root, data_database, registry.database))
    started = monotonic()

    def guard() -> None:
        _require(monotonic() - started <= limits["total_seconds"], "TOTAL_TIME_BUDGET_EXCEEDED")
        _require(shutil.disk_usage(output).free >= limits["minimum_free_bytes"],
                 "MINIMUM_FREE_DISK_REQUIRED")
        _require(archive._physical_usage(output) <= limits["output_bytes"],
                 "OUTPUT_BYTE_BUDGET_EXCEEDED")

    def write(name: str, value: Any) -> None:
        remaining = limits["output_bytes"] - archive._physical_usage(output)
        archive._write_json(output / name, value, min(archive.MAX_PARENT_BYTES, remaining))
        guard()

    try:
        guard()
        version = archive._read_json(version_root / "version.json", 8_000_000)
        _require(isinstance(version.get("files"), dict) and 7 <= len(version["files"]) <= 50_000,
                 "VERSION_FILE_COUNT_INVALID")
        total = (version_root / "version.json").stat().st_size
        _require(total <= limits["file_bytes"], "INPUT_FILE_BYTE_BUDGET_EXCEEDED")
        for name in version["files"]:
            path = version_root / name
            _require(not Path(name).is_absolute() and path.resolve().is_relative_to(
                version_root.resolve()) and path.is_file(), "VERSION_PATH_INVALID")
            size = path.stat().st_size
            _require(size <= limits["file_bytes"], "INPUT_FILE_BYTE_BUDGET_EXCEEDED")
            total += size
        _require(total <= limits["archive_bytes"], "ARCHIVE_BYTE_BUDGET_EXCEEDED")
        binding = ready_dataset(version_root, data_database)
        _require(version == archive._read_json(version_root / "version.json", 8_000_000),
                 "VERSION_CHANGED_DURING_VERIFY")
        _require(set(request["instruments"]) <= set(supported_universe(version_root)),
                 "CANDIDATES_OUTSIDE_READY_UNIVERSE")
        definitions = [registry.get(ref) for ref in request["ordered_factor_refs"]]
        _require(all(item["price_basis"] == "QLIB_NORMALIZED_ADJUSTMENT_UNCERTIFIED"
                     and item["frequency"] == "day" and item["input_fields"] == ["close"]
                     for item in definitions), "FACTOR_INPUT_BASIS_MISMATCH")
        calendar = [day for day in (version_root / "provider/calendars/day.txt")
                    .read_text().splitlines() if day <= binding["actual_end"]]
        window = _window(request, definitions, calendar, now)
        fields = [field.removeprefix("$") for field in QUOTE_FIELDS]
        cells = len(request["instruments"]) * len(window["sessions"]) * len(fields)
        _require(cells <= limits["quote_cells"], "QUOTE_CELL_BUDGET_EXCEEDED")
        sources = _sources()
        specification = {**AUTHORITY, "schema_version": SCHEMA,
            "selection_id": "research-universe-" + uuid4().hex,
            "request": request, "data_binding": binding, "factor_definitions": definitions,
            "calendar": calendar, "calendar_sha256": daily._hash(calendar), "window": window,
            "provider_fields": fields, "budgets": limits, "source_revision": source_revision,
            "source_sha256": sources, "maturity_at": now.isoformat(),
            "limitations": LIMITATIONS, "version_root": str(version_root.resolve()),
            "selection_rule":
                "ALL_REQUIRED_SESSIONS_QUALIFIED_NORMALIZED_CLOSE_AND_12_QUOTES_VALID",
            "price_repair": False, "historical_pit_certified": False,
            "uses_window_future_availability": True}
        write("specification.json", specification)
        intervals: dict[str, list[tuple[str, str]]] = {}
        interval_path = version_root / "provider/instruments/workflow_supported.txt"
        for line in interval_path.read_text().splitlines():
            code, first, last = line.split("\t")
            intervals.setdefault(code, []).append((first, last))
        entries = [_bound_entry(version_root, version, name, limits["file_bytes"])
                   for name in ("provider/calendars/day.txt",
                                "provider/instruments/workflow_supported.txt")]
        entries.append(archive._file_entry(version_root / "version.json", version_root))
        selected: list[str] = []
        excluded: list[dict[str, Any]] = []
        usage = {"archive_bytes": total, "quote_cells": cells,
                 "parquet_uncompressed_bytes": 0, "decoded_bytes": 0, "gap_cells": 0}
        for code in request["instruments"]:
            guard()
            gaps: list[dict[str, Any]] = []

            def add(field: str, reason: str, days: list[str],
                    target: list[dict[str, Any]] = gaps) -> None:
                if days:
                    usage["gap_cells"] += len(days)
                    _require(usage["gap_cells"] <= limits["gap_cells"], "GAP_CELL_BUDGET_EXCEEDED")
                    target.append({"field": field, "reason": reason, "sessions": days})

            add("qualification", "OUTSIDE_FROZEN_ELIGIBILITY_INTERVAL", [
                day for day in window["sessions"] if not any(
                    first <= day <= last for first, last in intervals[code])])
            name = f"stocks/{code[2:]}/daily.parquet"
            entries.append(_bound_entry(version_root, version, name, limits["file_bytes"]))
            closes = _normalized_closes(version_root / name, window["sessions"],
                                         len(calendar), limits, usage)
            add("normalized.close", "MISSING_NORMALIZED_CLOSE", [
                day for day in window["sessions"] if day not in closes])
            add("normalized.close", "INVALID_NORMALIZED_CLOSE", [
                day for day, close in closes.items() if daily._price({"close": close}) is None])
            _require(file_hash(version_root / name) == entries[-1]["sha256"],
                     "INPUT_CHANGED_DURING_READ")
            for field in fields:
                guard()
                name = f"provider/features/{code.lower()}/{field}.day.bin"
                if name not in version["files"]:
                    add(field, "BIN_FILE_NOT_IN_FROZEN_VERSION", window["sessions"])
                    continue
                entries.append(_bound_entry(version_root, version, name, limits["file_bytes"]))
                values = _provider_window(version_root / name, window["first_index"],
                                           window["last_index"])
                by_reason: dict[str, list[str]] = {}
                for day, value in zip(window["sessions"], values, strict=True):
                    reason = _quote_reason(field, value)
                    if reason:
                        by_reason.setdefault(reason, []).append(day)
                for reason, days in by_reason.items():
                    add(field, reason, days)
                _require(file_hash(version_root / name) == entries[-1]["sha256"],
                         "INPUT_CHANGED_DURING_READ")
            if gaps:
                excluded.append({"instrument": code, "gaps": gaps})
            else:
                selected.append(code)
        selection = {"selected_instruments": selected, "excluded_instruments": excluded,
                     "candidate_count": len(request["instruments"]),
                     "selected_count": len(selected), "excluded_count": len(excluded),
                     "usage": usage}
        write("selection.json", selection)
        write("input-files.json", entries)
        if selected:
            write("selected-request.json", {**request, "instruments": selected})
        _require(ready_dataset(version_root, data_database) == binding and _sources() == sources
                 and all(file_hash(version_root / item["path"]) == item["sha256"]
                         for item in entries)
                 and all(registry.get(ref) == definition for ref, definition in zip(
                     request["ordered_factor_refs"], definitions, strict=True)),
                 "FROZEN_INPUT_OR_SOURCE_CHANGED")
        guard()
        names = ["specification.json", "selection.json", "input-files.json"]
        if selected:
            names.append("selected-request.json")
        manifest = signed({**AUTHORITY, "schema_version": SCHEMA,
            "selection_id": specification["selection_id"],
            "state": "COMPLETE_COVERAGE_PANEL" if selected else "EMPTY_COMPLETE_COVERAGE_PANEL",
            "specification_sha256": daily._hash(specification),
            "candidate_count": selection["candidate_count"], "selected_count": len(selected),
            "excluded_count": len(excluded),
            "files": [archive._file_entry(output / name, output) for name in names],
            "actual_computed_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": monotonic() - started, "portfolio_execution_performed": False})
        write("manifest.json", manifest)
        verify_research_universe_archive(output, manifest_sha256=manifest["evidence_sha256"])
        guard()
        return manifest
    except Exception as error:
        # Partial evidence is retained; no accepted marker survives a failure.
        marker = output / "manifest.json"
        if marker.exists():
            marker.unlink()
        archive._write_json(output / "failure.json", {"error_type": type(error).__name__,
            "automatic_retry": False, "new_output_required": True})
        raise


def verify_research_universe_archive(root: Path, *, manifest_sha256: str) -> dict[str, Any]:
    """Read-only archive integrity check against an externally retained identity."""
    manifest = archive._read_json(root / "manifest.json")
    _require(re.fullmatch(r"[a-f0-9]{64}", manifest_sha256) is not None
             and manifest == signed({k: v for k, v in manifest.items() if k != "evidence_sha256"})
             and manifest["evidence_sha256"] == manifest_sha256, "MANIFEST_IDENTITY_MISMATCH")
    expected = {entry["path"] for entry in manifest["files"]}
    _require(expected in ({"specification.json", "selection.json", "input-files.json"},
        {"specification.json", "selection.json", "input-files.json", "selected-request.json"}),
        "ARCHIVE_FILE_SET_INVALID")
    _require(not any(path.is_symlink() for path in (root, *root.parents))
             and not any(path.is_symlink() for path in root.rglob("*"))
             and {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
             == expected | {"manifest.json"}, "ARCHIVE_FILE_SET_INVALID")
    for entry in manifest["files"]:
        _require(entry == archive._file_entry(root / entry["path"], root),
                 "ARCHIVE_PHYSICAL_MISMATCH")
    spec = archive._read_json(root / "specification.json")
    selection = archive._read_json(root / "selection.json")
    request = daily._request(spec["request"], daily._instant(spec["maturity_at"]))
    _require(manifest["schema_version"] == spec["schema_version"] == SCHEMA
             and manifest["selection_id"] == spec["selection_id"]
             and manifest["specification_sha256"] == daily._hash(spec)
             and spec["limitations"] == LIMITATIONS
             and spec["window"] == _window(request, spec["factor_definitions"],
                                          spec["calendar"], daily._instant(spec["maturity_at"])),
             "SPECIFICATION_MISMATCH")
    selected = selection["selected_instruments"]
    excluded = [item["instrument"] for item in selection["excluded_instruments"]]
    _require(selected == sorted(set(selected)) and excluded == sorted(set(excluded))
             and not set(selected) & set(excluded)
             and sorted(selected + excluded) == request["instruments"]
             and all(item["gaps"] for item in selection["excluded_instruments"])
             and selection["candidate_count"] == manifest["candidate_count"]
             == len(request["instruments"])
             and selection["selected_count"] == manifest["selected_count"] == len(selected)
             and selection["excluded_count"] == manifest["excluded_count"] == len(excluded),
             "SELECTION_PARTITION_MISMATCH")
    _require(manifest["state"] == ("COMPLETE_COVERAGE_PANEL" if selected
                                  else "EMPTY_COMPLETE_COVERAGE_PANEL")
             and manifest["portfolio_execution_performed"] is False
             and all(type(manifest.get(k)) is type(v) and manifest.get(k) == spec.get(k) == v
                     for k, v in AUTHORITY.items())
             and archive._physical_usage(root) <= _budgets(spec["budgets"])["output_bytes"],
             "ARCHIVE_POLICY_MISMATCH")
    if selected:
        _require(archive._read_json(root / "selected-request.json")
                 == {**request, "instruments": selected}, "SELECTED_REQUEST_MISMATCH")
    else:
        _require("selected-request.json" not in expected, "EMPTY_PANEL_HAS_NO_EVALUATOR_REQUEST")
    return dict(manifest)
