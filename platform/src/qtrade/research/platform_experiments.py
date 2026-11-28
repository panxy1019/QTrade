"""Bounded read-only projection of an explicitly pinned comparison archive.

The producer's verifier owns archive admission. This view preserves its groups,
ranks and null metrics; it neither discovers runs nor executes research work.
"""
from __future__ import annotations

import os
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research.data_versions import file_hash
from qtrade.research.experiment_comparison import verify_comparison_archive
from qtrade.research.factor_long_evaluation import _read_json
from qtrade.research.workflow import canonical, digest

PATH_ENV = "QTRADE_PLATFORM_COMPARISON_JSON"
HASH_ENV = "QTRADE_PLATFORM_COMPARISON_SHA256"
INDEX_PATH_ENV = "QTRADE_PLATFORM_COMPARISON_INDEX_JSON"
INDEX_HASH_ENV = "QTRADE_PLATFORM_COMPARISON_INDEX_SHA256"
INDEX_SCHEMA = "qtrade.research-comparison-index.v1"
MAX_INDEX_BYTES = 128_000
MAX_ARCHIVES = 16
MAX_COMPARISON_BYTES = 32_000_000
MAX_ARCHIVE_BYTES = 64_000_000
MAX_ARCHIVE_FILES = 128
MAX_ROWS = 200
MAX_RESPONSE_BYTES = 2_000_000
SCHEMA = "qtrade.research-platform-experiments.v1"
METRICS = ("total_return_net", "annual_return_net", "max_drawdown",
           "mean_daily_turnover", "sharpe_net", "benchmark_return")


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("PLATFORM_COMPARISON_INVALID")


class UnapprovedArchive(ValueError):
    """Only a configured whitelist identity may select an archive."""


def _index() -> tuple[dict[str, Any], Path, str] | None:
    """Read one explicitly pinned operator file; never discover a latest archive.

    Each of at most16 archives keeps the original64MB/128-file bounds, so one
    request has at most1,024MB of distinct archive input (hash/verification passes
    read those bytes more than once). No mutable cache or directory discovery.
    """
    source, expected = os.environ.get(INDEX_PATH_ENV), os.environ.get(INDEX_HASH_ENV)
    if source is None and expected is None:
        return None
    _require(type(source) is str and bool(source) and type(expected) is str
             and re.fullmatch(r"[a-f0-9]{64}", expected) is not None)
    path = Path(cast(str, source))
    _require(path.is_absolute() and not any(p.is_symlink() for p in (path, *path.parents))
             and path.is_file() and path.stat().st_size <= MAX_INDEX_BYTES
             and file_hash(path) == expected)
    value = _read_json(path, MAX_INDEX_BYTES)
    _require(type(value) is dict and set(value) == {"schema_version", "default_id", "archives"}
             and value["schema_version"] == INDEX_SCHEMA and type(value["archives"]) is list
             and 1 <= len(value["archives"]) <= MAX_ARCHIVES)
    ids: set[str] = set()
    for entry in value["archives"]:
        _require(type(entry) is dict and set(entry) == {"id", "label", "path", "sha256"}
                 and type(entry["id"]) is str and re.fullmatch(
                     r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", entry["id"]) is not None
                 and entry["id"] not in ids
                 and type(entry["label"]) is str and 1 <= len(entry["label"].strip()) <= 100
                 and len(entry["label"]) <= 100 and all(ord(c) >= 32 for c in entry["label"])
                 and type(entry["path"]) is str and len(entry["path"]) <= 4096
                 and Path(entry["path"]).is_absolute()
                 and Path(entry["path"]).name == "comparison.json"
                 and type(entry["sha256"]) is str
                 and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]) is not None)
        ids.add(entry["id"])
    _require(type(value["default_id"]) is str and value["default_id"] in ids
             and file_hash(path) == expected)
    return cast(dict[str, Any], value), path, cast(str, expected)


def _verified_comparison(source: str, expected: str) -> dict[str, Any]:
    path = Path(source)
    _require(path.is_absolute() and path.name == "comparison.json")
    inventory = _bounded_inventory(path.parent)
    _require(inventory.get("comparison.json") == expected)
    value = verify_comparison_archive(path.parent)
    _require(_bounded_inventory(path.parent) == inventory)
    return _project(value, inventory)


def _number(value: Any) -> None:
    _require(value is None or type(value) is str and len(value) <= 200
             and Decimal(value).is_finite())


def _bounded_inventory(root: Path) -> dict[str, str]:
    _require(root.is_dir() and not any(part.is_symlink() for part in (root, *root.parents)))
    files: dict[str, str] = {}
    size = 0
    for index, path in enumerate(root.rglob("*")):
        _require(index < MAX_ARCHIVE_FILES * 4 and not path.is_symlink())
        if not path.is_file():
            continue
        size += path.stat().st_size
        _require(len(files) < MAX_ARCHIVE_FILES and path.stat().st_size <= MAX_COMPARISON_BYTES
                 and size <= MAX_ARCHIVE_BYTES)
        files[path.relative_to(root).as_posix()] = file_hash(path)
    return files


def _net_summary(contract: dict[str, Any]) -> dict[str, Any]:
    result = {key: value for key, value in contract.items()
              if key not in {"schedule", "instruments"}}
    schedule = contract.get("schedule")
    instruments = contract.get("instruments")
    result["schedule"] = None if not isinstance(schedule, list) else {
        "sessions": len(schedule), "first": schedule[0] if schedule else None,
        "last": schedule[-1] if schedule else None, "sha256": digest(schedule)}
    result["instruments"] = None if not isinstance(instruments, list) else {
        "count": len(instruments), "sha256": digest(instruments)}
    return result


def _project(value: dict[str, Any], inventory: dict[str, str]) -> dict[str, Any]:
    rows, groups = value["rows"], value["groups"]
    _require(value.get("state") == "COMPLETE_RESEARCH_COMPARISON"
             and type(rows) is list and 1 <= len(rows) <= MAX_ROWS
             and type(groups) is list and len(groups) <= MAX_ROWS * 2
             and type(value.get("compatibility_pairs")) is list
             and len(value["compatibility_pairs"]) <= MAX_ROWS * (MAX_ROWS - 1) // 2)
    _require(all(type(row) is dict and type(row.get("row_id")) is str for row in rows))
    by_id = {row["row_id"]: row for row in rows}
    _require(len(by_id) == len(rows))
    net_groups: dict[str, dict[str, Any]] = {}
    ic_groups: dict[str, dict[str, Any]] = {}
    summaries = []
    group_ids: set[str] = set()
    for group in groups:
        _require(type(group) is dict and group.get("kind") in {
            "NET_PORTFOLIO", "IC_DIAGNOSTIC", "INCOMPATIBLE", "LEGACY_REFERENCE"}
            and type(group.get("group_id")) is str and type(group.get("row_ids")) is list
            and bool(group["row_ids"]) and len(set(group["row_ids"])) == len(group["row_ids"])
            and all(key in by_id for key in group["row_ids"]))
        kind, identity = group["kind"], group["group_id"]
        _require(identity not in group_ids)
        group_ids.add(identity)
        _require(group.get("ranked") is (kind == "NET_PORTFOLIO"))
        summary = {key: group[key] for key in ("group_id", "kind", "row_ids", "ranked", "reasons")}
        if kind in {"NET_PORTFOLIO", "IC_DIAGNOSTIC"}:
            contract = group["contract"]
            _require(type(contract) is dict
                     and identity == ("net-" if kind == "NET_PORTFOLIO" else "ic-")
                     + digest(contract))
            target = net_groups if kind == "NET_PORTFOLIO" else ic_groups
            _require(identity not in target)
            target[identity] = group
            field = "net_group_id" if kind == "NET_PORTFOLIO" else "ic_group_id"
            _require(all(by_id[key].get(field) == identity for key in group["row_ids"]))
            summary["contract_sha256"] = digest(contract)
            summary["contract"] = _net_summary(contract) if kind == "NET_PORTFOLIO" else contract
        summaries.append(summary)
    references = value["specification"]["inputs"]
    projected = []
    for row in rows:
        state = row.get("state")
        _require(state in {"ACCEPTED_RESEARCH_RESULT", "FAILED_NO_ACCEPTED_BACKTEST_RESULT",
                           "LEGACY_REFERENCE"})
        metrics, ic = row.get("metrics"), row.get("ic")
        if state == "FAILED_NO_ACCEPTED_BACKTEST_RESULT":
            _require(metrics is None and ic is None and row.get("fees_cny") is None
                     and row.get("performance_rank") is None
                     and row.get("net_group_id") is None and row.get("ic_group_id") is None)
        else:
            _require(type(metrics) is dict and set(metrics) == set(METRICS)
                     and type(ic) is dict and set(ic) == {"ic", "rank_ic"})
            for number in [*metrics.values(), *ic.values(), row.get("fees_cny")]:
                _number(number)
        net = row.get("net_group_id")
        if state == "ACCEPTED_RESEARCH_RESULT" and net is not None:
            _require(net in net_groups)
            group = net_groups[net]
            _require(row["row_id"] in group["row_ids"]
                     and row["net_contract"] == group["contract"]
                     and type(row.get("performance_rank")) is int
                     and row["performance_rank"] == group["row_ids"].index(row["row_id"]) + 1)
        else:
            _require(row.get("performance_rank") is None)
        ic_id = row.get("ic_group_id")
        if ic_id is not None:
            _require(ic_id in ic_groups and row["row_id"] in ic_groups[ic_id]["row_ids"]
                     and row["ic_contract"] == ic_groups[ic_id]["contract"])
        schemas = {"FACTOR_V1": {"qtrade.factor-strategy-backtest-archive.v1"},
                   "FACTOR_LONG": {"qtrade.factor-long-backtest-archive.v1"},
                   "SIGNAL_PORTFOLIO": {"qtrade.signal-portfolio-archive.v1",
                                        "qtrade.signal-portfolio-archive.v2"},
                   "LEGACY_REFERENCE": {"qtrade.strategy-comparison.v1"},
                   "FAILED_ARCHIVE": {"FAILED_ARCHIVE"}}.get(row["archive_kind"])
        _require(schemas is not None)
        sources = [source for source in references if source["run_id"] == row["run_id"]
                   and source["archive_kind"] in cast(set[str], schemas)]
        _require(len(sources) == 1)
        source = sources[0]
        selected = {key: row.get(key) for key in (
            "row_id", "run_id", "archive_kind", "state", "strategy_name", "signal_kind",
            "factor_ref", "model_ref", "common_feature_refs", "range_role",
            "prediction_sample_grid_sha256", "performance_rank", "net_group_id", "ic_group_id",
            "metrics", "ic", "ic_sample_count", "fees_cny", "benchmark", "executed_sessions",
            "failure_reason", "rejected_execution_context", "incompatibility_reasons",
            "limitations")}
        selected["source"] = {key: source.get(key) for key in (
            "archive_kind", "run_id", "manifest_sha256", "inventory_sha256", "result_sha256",
            "source_manifest_present", "long_parent_specification_sha256",
            "long_parent_manifest_sha256", "model_specification_sha256")}
        if source["archive_kind"] == "qtrade.signal-portfolio-archive.v2":
            selected["execution_context_policy"] = row["execution_context_policy"]
            selected["execution_context"] = row["execution_context"]
        projected.append(selected)
    return {"comparison_id": value["comparison_id"],
        "comparison_sha256": inventory["comparison.json"],
        "manifest_sha256": inventory["manifest.json"], "created_at": value["created_at"],
        "source_revision": value["specification"]["source_revision"],
        "implementation_sources": value["specification"]["implementation_sources"],
        "grouping_policy": value["specification"]["grouping_policy"],
        "rows": projected, "groups": summaries,
        "compatibility_pairs": value["compatibility_pairs"], "limitations": value["limitations"]}


def platform_experiments(archive_id: str | None = None) -> dict[str, Any]:
    """Read only the configured immutable archive; never discover a latest run."""
    base = {**AUTHORITY, "schema_version": SCHEMA, "read_only": True,
            "model_activation": False, "paper_admission": False, "active_model_mutation": False}
    try:
        index = _index()
        if index is not None:
            document, index_path, index_sha256 = index
            selected = archive_id if archive_id is not None else document["default_id"]
            if type(selected) is not str or selected not in {row["id"]
                                                          for row in document["archives"]}:
                raise UnapprovedArchive("PLATFORM_ARCHIVE_NOT_APPROVED")
            entries = []
            comparison = None
            for entry in document["archives"]:
                try:
                    projected = _verified_comparison(entry["path"], entry["sha256"])
                except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
                        ArithmeticError, RecursionError):
                    projected = None
                entries.append({"id": entry["id"], "label": entry["label"],
                                "available": projected is not None})
                if entry["id"] == selected:
                    comparison = projected
            _require(not any(part.is_symlink() for part in (index_path, *index_path.parents))
                     and index_path.is_file() and index_path.stat().st_size <= MAX_INDEX_BYTES
                     and file_hash(index_path) == index_sha256)
            result = signed({**base, "state": "AVAILABLE" if comparison else "UNAVAILABLE",
                "reason": None if comparison else "INVALID_SOURCE", "comparison": comparison,
                "archives": entries, "selected_archive_id": selected,
                "index_sha256": index_sha256})
            _require(len(canonical(result)) <= MAX_RESPONSE_BYTES)
            return result
        if archive_id is not None:
            raise UnapprovedArchive("PLATFORM_ARCHIVE_NOT_APPROVED")
        source, expected = os.environ.get(PATH_ENV), os.environ.get(HASH_ENV)
        if source is None and expected is None:
            return signed({**base, "state": "UNAVAILABLE", "reason": "NOT_CONFIGURED",
                           "comparison": None})
        _require(type(source) is str and bool(source) and type(expected) is str
                 and re.fullmatch(r"[a-f0-9]{64}", expected) is not None)
        result = signed({**base, "state": "AVAILABLE", "reason": None,
                         "comparison": _verified_comparison(cast(str, source),
                                                              cast(str, expected))})
        _require(len(canonical(result)) <= MAX_RESPONSE_BYTES)
        return result
    except UnapprovedArchive:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            ArithmeticError, RecursionError):
        # Neither local paths nor exception text are public diagnostics.
        return signed({**base, "state": "UNAVAILABLE", "reason": "INVALID_SOURCE",
                       "comparison": None})
