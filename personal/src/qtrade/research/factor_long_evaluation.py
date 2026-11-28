"""Bounded serial daily-factor diagnostics, with independent immutable evidence.

Reuse audit: the unchanged v1 evaluator owns admission, warmup, clocks and
numerics. This wrapper owns chunking, global aggregation and label-endpoint
purge. It does not fit factors, execute portfolios, or enlarge a registration.
Wall-time limits are checked at stage boundaries; they do not interrupt a v1
call. Input/decode limits remain those of v1. A failed directory is never reused.
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
import sys
from datetime import UTC, datetime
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
from time import monotonic
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.research import factor_evaluation as daily
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.strategy_contract import ready_dataset

SCHEMA = "qtrade.factor-long-experiment.v1"
MAX_GZIP_BYTES = 8_000_000
MAX_REPORT_BYTES = 256_000_000
MAX_SCORE_BYTES = 64 * 1024**2
MAX_PARENT_BYTES = 32 * 1024**2
BUDGET_FIELDS = {
    "dependency_cells", "chunk_sessions", "chunk_seconds", "total_seconds",
    "output_bytes", "minimum_free_bytes",
}
POLICIES = {
    "fitting": False,
    "unseen_test_claim": False,
    "purge_policy": "EXCLUDE_LABEL_ENDPOINT_OUTSIDE_ITS_DECLARED_SEGMENT",
    "failure_policy": "RETAIN_FAILED_DIRECTORY_NEW_OUTPUT_REQUIRED_NO_AUTOMATIC_RETRY",
    "resource_policy": "V1_INPUT_LIMITS_WALL_TIME_AND_DISK_CHECKED_AT_STAGE_BOUNDARIES",
    "score_policy": "FEATURE_VALID_EXACT_DECIMAL_SIGNAL_SESSION_NO_LABEL_FILTER_OR_SHIFT",
    "source_revision_policy": "EXACT_FILE_BYTES_REVISION_LABEL_NOT_GIT_CERTIFICATION",
}


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("FACTOR_LONG_" + code)


def _context() -> Context:
    return Context(prec=28, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999,
                   capitals=1, clamp=0, flags=[],
                   traps=[DivisionByZero, InvalidOperation, Overflow])


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in (
        "src/qtrade/research/factor_long_evaluation.py",
        "scripts/run_factor_long_evaluation.py",
    )}


def _budgets(value: dict[str, Any]) -> dict[str, int]:
    _require(set(value) == BUDGET_FIELDS
             and all(type(item) is int and item > 0 for item in value.values()),
             "POSITIVE_EXPLICIT_BUDGETS_REQUIRED")
    _require(value["dependency_cells"] <= 1_000_000
             and value["chunk_sessions"] <= 2520, "ORIGINAL_LIMIT_EXCEEDED")
    return dict(value)


def _segments(value: list[dict[str, str]], sessions: list[str]) -> list[dict[str, str]]:
    _require(isinstance(value, list) and 1 <= len(value) <= 3, "SEGMENTS_REQUIRED")
    covered: list[str] = []
    names: list[str] = []
    for segment in value:
        _require(isinstance(segment, dict) and set(segment) == {"name", "start", "end"}
                 and segment["name"] in {"train", "valid", "test", "diagnostic"}
                 and segment["start"] in sessions and segment["end"] in sessions
                 and segment["start"] <= segment["end"], "SEGMENT_INVALID")
        names.append(segment["name"])
        covered.extend(day for day in sessions if segment["start"] <= day <= segment["end"])
    _require(len(set(names)) == len(names) and covered == sessions,
             "SEGMENTS_MUST_PARTITION_ALL_REQUESTED_SESSIONS")
    return daily._copy(value)  # type: ignore[no-any-return]


def _plan(request: dict[str, Any], definitions: list[dict[str, Any]],
          budgets: dict[str, int]) -> list[dict[str, Any]]:
    per_day = len(request["instruments"]) * sum(d["required_closes"] for d in definitions)
    size = min(budgets["dependency_cells"] // per_day, budgets["chunk_sessions"])
    _require(size >= 1, "ONE_SESSION_EXCEEDS_DEPENDENCY_BUDGET")
    decisions = request["decisions"]
    return [{"ordinal": index // size, "start": decisions[index]["session"],
             "end": decisions[min(index + size, len(decisions)) - 1]["session"],
             "decision_offset": index, "decision_count": len(decisions[index:index + size]),
             "dependency_cells": per_day * len(decisions[index:index + size])}
            for index in range(0, len(decisions), size)]


def _isolated_output(root: Path, protected: tuple[Path, ...]) -> Path:
    resolved = root.resolve()
    _require(not any(part.is_symlink() for part in (root, *root.parents))
             and not any(resolved == p.resolve() or resolved.is_relative_to(p.resolve())
                         or p.resolve().is_relative_to(resolved) for p in protected),
             "OUTPUT_OVERLAPS_PROTECTED_INPUT")
    _require(not any(part.casefold() in {
        "production", "prod", "active", "services", "forward-paper"
    } for part in resolved.parts), "NONPRODUCTION_OUTPUT_REQUIRED")
    _require(not resolved.exists(), "OUTPUT_MUST_BE_NEW")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.mkdir()  # Exclusive even when two callers race after the check.
    return resolved


def _write_json(path: Path, value: Any, maximum: int = MAX_PARENT_BYTES) -> None:
    count = 0
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":"))
    with path.open("xb") as handle:
        for part in encoder.iterencode(value):
            raw = part.encode("utf-8")
            count += len(raw)
            _require(count <= maximum, "JSON_BYTE_BUDGET_EXCEEDED")
            handle.write(raw)


def _read_json(path: Path, maximum: int = MAX_PARENT_BYTES) -> Any:
    _require(not any(part.is_symlink() for part in (path, *path.parents))
             and path.is_file(), "REGULAR_ARCHIVE_FILE_REQUIRED")
    with path.open("rb") as handle:
        raw = handle.read(maximum + 1)
    _require(len(raw) <= maximum, "JSON_BYTE_BUDGET_EXCEEDED")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in items:
            _require(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = item
        return result

    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def _file_entry(path: Path, root: Path) -> dict[str, Any]:
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
            "sha256": file_hash(path)}


def _save_report(path: Path, report: dict[str, Any]) -> int:
    count = 0
    pending: list[bytes] = []
    pending_bytes = 0
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":"))
    with path.open("xb") as output, gzip.GzipFile(
        filename="", mode="wb", fileobj=output, mtime=0
    ) as handle:
        for part in encoder.iterencode(report):
            raw = part.encode("utf-8")
            count += len(raw)
            _require(count <= MAX_REPORT_BYTES, "ORIGINAL_REPORT_EXPANSION_BOUND")
            pending.append(raw)
            pending_bytes += len(raw)
            if pending_bytes >= 128 * 1024:
                handle.write(b"".join(pending))
                pending.clear()
                pending_bytes = 0
                _require(output.tell() <= MAX_GZIP_BYTES, "ORIGINAL_GZIP_BYTE_BOUND")
        handle.write(b"".join(pending))
    _require(path.stat().st_size <= MAX_GZIP_BYTES, "ORIGINAL_GZIP_BYTE_BOUND")
    return count


def _load_report(path: Path, entry: dict[str, Any], expanded_bytes: int) -> dict[str, Any]:
    _require(path.stat().st_size == entry["bytes"] <= MAX_GZIP_BYTES
             and _file_entry(path, path.parent) == {
        **entry, "path": path.name
    }, "CHUNK_PHYSICAL_MISMATCH")
    with gzip.open(path, "rb") as handle:
        raw = handle.read(MAX_REPORT_BYTES + 1)
    _require(len(raw) == expanded_bytes <= MAX_REPORT_BYTES, "ORIGINAL_REPORT_EXPANSION_BOUND")
    report = json.loads(raw)
    del raw
    return daily.validate_report(report)


def _score_schema() -> Any:
    import pyarrow as pa  # type: ignore[import-untyped]

    return pa.schema([("session", pa.string()), ("instrument", pa.string()),
                      ("factor_index", pa.int8()), ("factor_value", pa.string())])


def _score_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [{name: sample[name] for name in (
        "session", "instrument", "factor_index", "factor_value"
    )} for sample in report["documents"]["samples"] if sample["factor_value"] is not None]


def _save_scores(path: Path, report: dict[str, Any]) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    rows = _score_rows(report)
    # Decimal strings preserve the evaluator's exact factor values. Dates are
    # signal sessions, with no second shift and no dependence on label maturity.
    with path.open("xb") as handle:
        pq.write_table(pa.Table.from_pylist(rows, schema=_score_schema()), handle,
                       compression="zstd")
    _require(path.stat().st_size <= MAX_SCORE_BYTES, "SCORE_BYTE_BUDGET_EXCEEDED")
    return len(rows)


def _check_report(report: dict[str, Any], spec: dict[str, Any], plan: dict[str, Any]) -> None:
    child = report["documents"]["specification"]
    expected = {**spec["request"], "decisions": spec["request"]["decisions"][
        plan["decision_offset"]:plan["decision_offset"] + plan["decision_count"]]}
    _require(child["request"] == expected and child["data_binding"] == spec["data_binding"]
             and child["calendar"] == spec["calendar"]
             and child["calendar_sha256"] == spec["calendar_sha256"]
             and child["label"]["maturity_barrier"] == spec["maturity_at"]
             and child["runtime_source_sha256"] == spec["runtime_source_sha256"]
             and child["metric_policy"] == spec["metric_policy"]
             and child["numeric_policy"] == spec["numeric_policy"]
             and child["python_version"] == spec["python_version"]
             and child["package_versions"] == spec["package_versions"]
             and report["documents"]["factor_definitions"] == spec["factor_definitions"],
             "CHILD_FROZEN_BINDING_MISMATCH")


def _scalar(day: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in day.items() if key not in {"groups", "top_instruments"}}


class _Aggregate:
    """Keep scalar histories and only the immediately preceding requested Top."""

    def __init__(self, spec: dict[str, Any]):
        self.spec = spec
        self.daily: dict[str, list[dict[str, Any]]] = {
            str(index): [] for index in range(len(spec["factor_definitions"]))}
        self.previous: dict[str, set[str] | None] = dict.fromkeys(self.daily)
        self.previous_ref: dict[str, Any] = dict.fromkeys(self.daily)
        self.redundancy: list[dict[str, Any]] = []
        self.boundaries: list[dict[str, Any]] = []
        self.purge: list[dict[str, Any]] = []
        self.segment_days: dict[str, dict[str, list[dict[str, Any]]]] = {
            segment["name"]: {key: [] for key in self.daily} for segment in spec["segments"]}
        self.segment_previous: dict[tuple[str, str], set[str] | None] = {}

    def consume(self, report: dict[str, Any], ordinal: int) -> None:
        request, calendar = self.spec["request"], self.spec["calendar"]
        documents = report["documents"]
        for key, days in documents["daily_metrics"].items():
            for index, original in enumerate(days):
                top = (set(original["top_instruments"])
                       if original["top_instruments"] is not None else None)
                result = _scalar(original)
                if index == 0:
                    samples = [row for row in documents["samples"]
                               if row["session"] == original["session"]
                               and row["factor_index"] == int(key)]
                    values = {row["instrument"]: Decimal(row["factor_value"])
                              for row in samples if row["factor_value"] is not None}
                    labels = {row["instrument"]: Decimal(row["raw_label"])
                              for row in samples if row["raw_label"] is not None}
                    derived = daily._daily_metrics(values, labels, minimum=request["min_pairs"],
                        quantiles=request["quantiles"], previous_top=self.previous[key])
                    _require(all(derived[name] == original[name] for name in derived
                                 if name not in {"top_group_turnover", "turnover_reason"}),
                             "BOUNDARY_SAMPLE_REPLAY_MISMATCH")
                    result.update({name: derived[name] for name in (
                        "top_group_turnover", "turnover_reason")})
                    self.boundaries.append({"chunk_ordinal": ordinal, "factor_index": int(key),
                        "session": original["session"], "previous_top_ref": self.previous_ref[key],
                        "original_turnover": original["top_group_turnover"],
                        "derived_turnover": derived["top_group_turnover"],
                        "derived_reason": derived["turnover_reason"]})
                self.daily[key].append(result)
                self.previous[key] = top
                self.previous_ref[key] = {"evaluation_id": report["evaluation_id"],
                    "session": original["session"], "factor_index": int(key),
                    "top_sha256": daily._hash(original["top_instruments"])}
                segment = next(item for item in self.spec["segments"]
                               if item["start"] <= original["session"] <= item["end"])
                endpoint = calendar.index(original["session"]) + request["label_horizon_sessions"]
                target = calendar[endpoint] if endpoint < len(calendar) else None
                purged = target is None or target > segment["end"]
                segment_result = dict(result)
                segment_key = (segment["name"], key)
                previous = self.segment_previous.get(segment_key)
                if purged:
                    segment_result.update(_scalar(daily._daily_metrics({}, {},
                        minimum=request["min_pairs"], quantiles=request["quantiles"],
                        previous_top=previous)), label_valid=0)
                    self.purge.append({"session": original["session"], "factor_index": int(key),
                        "segment": segment["name"], "label_exit_session": target,
                        "reason": "LABEL_ENDPOINT_OUTSIDE_DECLARED_SEGMENT",
                        "raw_label_valid": original["label_valid"],
                        "raw_pairs": original["pairs"], "chunk_ordinal": ordinal})
                else:
                    segment_result["top_group_turnover"] = (
                        str(Decimal(len(top - previous)) / len(top))
                        if top is not None and previous is not None else None)
                    segment_result["turnover_reason"] = (
                        None if top is not None and previous is not None
                        else "NO_ADJACENT_VALID_TOP_GROUP")
                self.segment_previous[segment_key] = None if purged else top
                self.segment_days[segment["name"]][key].append(segment_result)
        self.redundancy.extend({key: value for key, value in row.items() if key != "instruments"}
                               for row in documents["redundancy_daily"])

    def finish(self) -> dict[str, Any]:
        size = self.spec["request"]["stability_block_sessions"]
        redundancy = []
        for left, right in combinations(self.daily, 2):
            pair = [row for row in self.redundancy if row["left_factor_index"] == int(left)
                    and row["right_factor_index"] == int(right)]
            redundancy.append({"left_factor_index": int(left), "right_factor_index": int(right),
                "pearson": daily._series([row["pearson"] for row in pair]),
                "spearman": daily._series([row["spearman"] for row in pair])})
        return {"daily_metrics": self.daily, "redundancy_daily": self.redundancy,
            "summary": {"factors": {key: daily._summarize(days)
                                    for key, days in self.daily.items()},
                        "redundancy": redundancy},
            "stability": {key: [{"start": days[index]["session"],
                "end": days[min(index + size, len(days)) - 1]["session"],
                **daily._summarize(days[index:index + size])}
                for index in range(0, len(days), size)] for key, days in self.daily.items()},
            "boundaries": self.boundaries, "purge_ledger": sorted(
                self.purge, key=lambda row: (row["session"], row["factor_index"])),
            "segments": {name: {"daily_metrics": factors,
                "summary": {key: daily._summarize(days) for key, days in factors.items()}}
                for name, factors in self.segment_days.items()}}


def _physical_usage(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _check_resources(root: Path, budgets: dict[str, int], started: float,
                     chunk_started: float | None = None) -> None:
    _require(monotonic() - started <= budgets["total_seconds"], "TOTAL_WALL_TIME_EXCEEDED")
    _require(chunk_started is None or monotonic() - chunk_started <= budgets["chunk_seconds"],
             "CHUNK_WALL_TIME_EXCEEDED")
    _require(_physical_usage(root) <= budgets["output_bytes"], "TOTAL_OUTPUT_BYTES_EXCEEDED")
    _require(shutil.disk_usage(root).free >= budgets["minimum_free_bytes"],
             "FREE_SPACE_RESERVE_EXCEEDED")


def _peak_rss() -> int | None:
    if sys.platform == "win32":
        return None
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def evaluate_long(*, version_root: Path, data_database: Path, registry: FactorRegistry,
                  request: dict[str, Any], segments: list[dict[str, str]],
                  budgets: dict[str, Any], output_root: Path, source_revision: str,
                  now: datetime) -> dict[str, Any]:
    """Create a new immutable parent; failures retain evidence and never retry.

    Limits are deliberately explicit. ``request`` is the unchanged v1 request;
    its original 2520-session and all per-chunk input limits still apply. The
    caller must supply a read-only FactorRegistry and a separately named output.
    """
    daily._disabled()
    _require(registry.read_only, "READ_ONLY_FACTOR_REGISTRY_REQUIRED")
    _require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None,
             "SOURCE_REVISION_REQUIRED")
    _require(now.tzinfo is not None and now.utcoffset() is not None
             and now <= datetime.now(UTC), "AWARE_NONFUTURE_MATURITY_REQUIRED")
    request = daily._request(request, now)
    checked_budgets = _budgets(budgets)
    output = _isolated_output(output_root, (Path(__file__).resolve().parents[3],
                                          version_root, data_database, registry.database))
    started = monotonic()
    completed = 0
    try:
        _check_resources(output, checked_budgets, started)
        definitions = [registry.get(ref) for ref in request["ordered_factor_refs"]]
        binding = ready_dataset(version_root, data_database)
        calendar = [day for day in (version_root / "provider/calendars/day.txt")
                    .read_text().splitlines() if day <= binding["actual_end"]]
        sessions = [item["session"] for item in request["decisions"]]
        _require(len(calendar) <= 4096 and set(sessions) <= set(calendar), "CALENDAR_SCOPE_INVALID")
        positions = [calendar.index(day) for day in sessions]
        _require(positions == list(range(positions[0], positions[-1] + 1)),
                 "CONTIGUOUS_COMMON_CALENDAR_REQUIRED")
        plan = _plan(request, definitions, checked_budgets)
        spec = {**AUTHORITY, **POLICIES, "schema_version": SCHEMA,
            "experiment_id": "factor-long-" + uuid4().hex,
            "request": request, "factor_definitions": definitions, "data_binding": binding,
            "calendar": calendar, "calendar_sha256": daily._hash(calendar),
            "maturity_at": now.isoformat(), "source_revision": source_revision,
            "runtime_source_sha256": {name: item["sha256"]
                                      for name, item in daily._source_snapshot().items()},
            "parent_source_sha256": _sources(), "python_version": sys.version,
            "package_versions": {name: daily._package_version(name)
                                 for name in ("pyarrow", "q-quant-platform")},
            "metric_policy": daily.metric_policy(quantiles=request["quantiles"],
                min_pairs=request["min_pairs"],
                stability_block_sessions=request["stability_block_sessions"]),
            "numeric_policy": daily._numeric_policy(),
            "segments": _segments(segments, sessions), "budgets": checked_budgets,
            "chunks": plan,
            "limitations": daily.LIMITATIONS}
        _write_json(output / "specification.json", spec)
        (output / "chunks").mkdir()
        aggregate = _Aggregate(spec)
        entries = []
        for chunk in plan:
            chunk_started = monotonic()
            _check_resources(output, checked_budgets, started)
            child_request = {**request, "decisions": request["decisions"][
                chunk["decision_offset"]:chunk["decision_offset"] + chunk["decision_count"]]}
            report = daily.evaluate_daily(version_root=version_root, data_database=data_database,
                registry=registry, request=child_request, now=now)
            _check_resources(output, checked_budgets, started, chunk_started)
            # Validation is in-place at the caller level; discard the validator's
            # defensive copy before saving, rather than retaining two reports.
            daily.validate_report(report)
            _check_report(report, spec, chunk)
            folder = output / "chunks" / f"{chunk['ordinal']:04d}"
            folder.mkdir()
            report_path, scores_path = folder / "report.json.gz", folder / "scores.parquet"
            expanded = _save_report(report_path, report)
            score_rows = _save_scores(scores_path, report)
            with localcontext(_context()):
                aggregate.consume(report, chunk["ordinal"])
            entry = {**chunk, "evaluation_id": report["evaluation_id"],
                "specification_sha256": report["specification_sha256"],
                "report_manifest_sha256": report["report_manifest_sha256"],
                "report": _file_entry(report_path, output), "expanded_report_bytes": expanded,
                "scores": _file_entry(scores_path, output), "score_rows": score_rows,
                "elapsed_seconds": monotonic() - chunk_started,
                "process_peak_rss_bytes": _peak_rss()}
            _write_json(folder / "chunk.json", entry)
            entries.append(entry)
            completed += 1
            del report
            _check_resources(output, checked_budgets, started, chunk_started)
        with localcontext(_context()):
            result = aggregate.finish()
        del aggregate
        _write_json(output / "aggregate.json", result)
        _require(ready_dataset(version_root, data_database) == binding
                 and _sources() == spec["parent_source_sha256"]
                 and {name: item["sha256"] for name, item in daily._source_snapshot().items()}
                 == spec["runtime_source_sha256"], "FROZEN_INPUT_OR_SOURCE_CHANGED")
        _check_resources(output, checked_budgets, started)
        state = "DIAGNOSTICS_COMPUTED" if any(
            value["ic"]["valid_days"] for value in result["summary"]["factors"].values()
        ) else "INSUFFICIENT_VALID_SAMPLE"
        manifest = {**AUTHORITY, "schema_version": SCHEMA, "experiment_id": spec["experiment_id"],
            "state": state, "specification_sha256": daily._hash(spec),
            "specification": _file_entry(output / "specification.json", output),
            "aggregate": _file_entry(output / "aggregate.json", output), "chunks": entries,
            "actual_computed_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": monotonic() - started, "process_peak_rss_bytes": _peak_rss(),
            "portfolio_execution_performed": False}
        # Validate from disk before exposing a success marker. Verification itself
        # opens only one v1 report at a time and has the same physical byte bounds.
        _verify(output, manifest)
        _check_resources(output, checked_budgets, started)
        _write_json(output / "manifest.json", manifest)
        _check_resources(output, checked_budgets, started)
        return manifest
    except Exception as error:
        # Only the final marker means success. Retain all partial evidence and
        # record the error class without leaking paths, credentials or raw inputs.
        if (output / "manifest.json").exists():
            (output / "manifest.json").unlink()
        code = str(error) if re.fullmatch(r"[A-Z_0-9]+", str(error)) else None
        _write_json(output / "failure.json", {"schema_version": SCHEMA, "state": "FAILED",
            "error_type": type(error).__name__, "completed_chunks": completed,
            "error_code": code,
            "actual_failed_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": monotonic() - started})
        raise


def _verify(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    _require(not (root / "failure.json").exists(), "FAILED_EXPERIMENT_NOT_ACCEPTABLE")
    spec = _read_json(root / "specification.json")
    _require(manifest["schema_version"] == spec["schema_version"] == SCHEMA
             and manifest["experiment_id"] == spec["experiment_id"]
             and manifest["specification_sha256"] == daily._hash(spec)
             and all(type(manifest.get(key)) is type(value)
                     and manifest.get(key) == spec.get(key) == value
                     for key, value in AUTHORITY.items())
             and manifest["state"] in {"DIAGNOSTICS_COMPUTED", "INSUFFICIENT_VALID_SAMPLE"}
             and manifest["portfolio_execution_performed"] is False,
             "PARENT_IDENTITY_OR_AUTHORITY_MISMATCH")
    budgets = _budgets(spec["budgets"])
    request = daily._request(spec["request"], daily._instant(spec["maturity_at"]))
    sessions = [day["session"] for day in request["decisions"]]
    calendar = spec["calendar"]
    _require(1 <= len(calendar) <= 4096 and set(sessions) <= set(calendar),
             "PARENT_CALENDAR_SCOPE_MISMATCH")
    positions = [calendar.index(day) for day in sessions]
    _require(spec["chunks"] == _plan(request, spec["factor_definitions"], budgets)
             and spec["segments"] == _segments(spec["segments"],
                 sessions)
             and positions == list(range(positions[0], positions[-1] + 1))
             and spec["calendar_sha256"] == daily._hash(spec["calendar"])
             and all(type(spec.get(key)) is type(value) and spec.get(key) == value
                     for key, value in POLICIES.items())
             and spec["numeric_policy"] == daily._numeric_policy()
             and spec["limitations"] == daily.LIMITATIONS
             and len(manifest["chunks"]) == len(spec["chunks"]), "PARENT_SPECIFICATION_MISMATCH")
    _require(manifest["specification"] == _file_entry(root / "specification.json", root)
             and manifest["aggregate"] == _file_entry(root / "aggregate.json", root),
             "PARENT_PHYSICAL_MISMATCH")
    aggregate = _Aggregate(spec)
    ids: set[str] = set()
    allowed = {"specification.json", "aggregate.json", "manifest.json"}
    import pyarrow.parquet as pq

    for entry, plan in zip(manifest["chunks"], spec["chunks"], strict=True):
        folder = root / "chunks" / f"{plan['ordinal']:04d}"
        report_path, scores_path = folder / "report.json.gz", folder / "scores.parquet"
        _require(all(entry[key] == value for key, value in plan.items())
                 and entry == _read_json(folder / "chunk.json")
                 and entry["evaluation_id"] not in ids
                 and entry["report"]["path"] == report_path.relative_to(root).as_posix()
                 and entry["scores"]["path"] == scores_path.relative_to(root).as_posix(),
                 "CHUNK_ORDER_SCOPE_OR_REFERENCE_MISMATCH")
        ids.add(entry["evaluation_id"])
        for path in (report_path, scores_path):
            _require(not any(part.is_symlink() for part in (path, *path.parents)),
                     "REGULAR_ARCHIVE_FILE_REQUIRED")
            allowed.add(path.relative_to(root).as_posix())
        allowed.add((folder / "chunk.json").relative_to(root).as_posix())
        report = _load_report(report_path, entry["report"], entry["expanded_report_bytes"])
        _check_report(report, spec, plan)
        _require(all(report[key] == entry[key] for key in (
            "evaluation_id", "specification_sha256", "report_manifest_sha256")),
            "CHUNK_REPORT_IDENTITY_MISMATCH")
        _require(scores_path.stat().st_size == entry["scores"]["bytes"] <= MAX_SCORE_BYTES
                 and entry["scores"] == _file_entry(scores_path, root), "SCORE_PHYSICAL_MISMATCH")
        parquet = pq.ParquetFile(scores_path)
        expected_rows = _score_rows(report)
        _require(parquet.schema_arrow == _score_schema()
                 and parquet.metadata.num_rows == entry["score_rows"] == len(expected_rows),
                 "SCORE_SCHEMA_OR_ROW_COUNT_MISMATCH")
        offset = 0
        for batch in parquet.iter_batches(batch_size=4096):
            actual = batch.to_pylist()
            _require(actual == expected_rows[offset:offset + len(actual)],
                     "SCORE_VALUE_REPLAY_MISMATCH")
            offset += len(actual)
        with localcontext(_context()):
            aggregate.consume(report, plan["ordinal"])
        del report, expected_rows
    with localcontext(_context()):
        rebuilt = aggregate.finish()
    _require(rebuilt == _read_json(root / "aggregate.json"), "GLOBAL_AGGREGATE_REPLAY_MISMATCH")
    expected_state = "DIAGNOSTICS_COMPUTED" if any(
        value["ic"]["valid_days"] for value in rebuilt["summary"]["factors"].values()
    ) else "INSUFFICIENT_VALID_SAMPLE"
    _require(manifest["state"] == expected_state, "PARENT_STATE_MISMATCH")
    _require(not any(path.is_symlink() for path in root.rglob("*")),
             "REGULAR_ARCHIVE_FILE_REQUIRED")
    _require({path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
             <= allowed and _physical_usage(root) <= budgets["output_bytes"],
             "UNDECLARED_OUTPUT_OR_TOTAL_BYTE_BUDGET")
    return manifest


def verify_long_archive(root: Path, *, specification_sha256: str | None = None) -> dict[str, Any]:
    """Rebuild global metrics from bounded child evidence, without any database writes.

    This verifies recorded evidence and scores; price truth still requires the
    original READY provider. Hashes are content identities, not signatures.
    """
    manifest = _read_json(root / "manifest.json")
    _require(specification_sha256 is None
             or manifest["specification_sha256"] == specification_sha256,
             "EXPECTED_SPECIFICATION_MISMATCH")
    return _verify(root, manifest)
