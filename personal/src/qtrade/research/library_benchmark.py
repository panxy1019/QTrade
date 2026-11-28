"""One immutable, bounded data contract for additive native Qlib algorithms.

The original READY/normalized-price reader and provider copier remain unchanged.
Alpha158 is materialized in independent <=64-session processes, not by enlarging
the old pilot. All algorithms read the same labels and history-only quality mask.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import factor_evaluation as daily
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_publication import verify_signed
from qtrade.research.workflow import digest

SCHEMA = "qtrade.library-benchmark.v1"
EXPANDED_SCHEMA = "qtrade.library-benchmark.v2"
VERSION = "b82baaac956745f4e02a520a35b2aa277b0037510a4d164d798db803ce77e0d5"
UNIVERSE_HASH = "7ffa191bd785770ff34e17023356bf3a5bea511ae4f62a52a3fb36e5248844b3"
EXPANDED_UNIVERSE_HASH = "bb95559c6f13a58f6ce571542c9ccbbd86e3372c76a84bffdd82060bd71a1604"
PARENT_MANIFEST = "8ef415d89c3ea9549041ab742a8b6179f431194c89bd0f0754957b2ed1b5b6d0"
PARENT_AGGREGATE = "d54d1a2f944d98bd70f23f9456d5ad1e946dfcb5d09f0f8c2cdce97815d067d5"
SEGMENTS = [
    {"name": "train", "start": "2024-01-02", "end": "2024-12-31"},
    {"name": "valid", "start": "2025-01-02", "end": "2025-12-31"},
    {"name": "test", "start": "2026-01-05", "end": "2026-10-23"},
]
PORTFOLIO = {
    "topk": 20,
    "n_drop": 2,
    "hold_thresh": 2,
    "risk_degree": "0.8",
    "initial_cash": "1000000",
}
EXECUTION = {
    "buy_cost_bps": "8",
    "sell_cost_bps": "13",
    "min_cost": "5",
    "trade_unit": 100,
    "deal_price": "open",
}
QUOTE_FIELDS = [
    "$open",
    "$high",
    "$low",
    "$close",
    "$volume",
    "$vwap",
    "$factor",
    "$amount",
    "$buy_block",
    "$sell_block",
    "$capacity",
    "$change",
]
MAX_CHUNK = 64
MAX_FILE = 128 * 1024**2
MAX_OUTPUT = 512 * 1024**2
EXPANDED_SCOPE = {
    "instrument_count": 200,
    "selection": "PINNED_ORIGINAL_795_SORTED_FIRST200",
    "universe_sha256": EXPANDED_UNIVERSE_HASH,
}
EXPANDED_MATERIALIZATION = {
    "chunk_sessions": 32,
    "shard_instruments": 100,
    "feature_count": 158,
    "max_feature_lookback_sessions": 60,
    "max_dependency_symbol_sessions": 100 * (MAX_CHUNK + 60),
    "physical_process": "ONE_FRESH_PROCESS_PER_TIME_AND_INSTRUMENT_SHARD",
    "combined_output": "FULL_UNIVERSE_PER_TIME_CHUNK",
}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("LIBRARY_BENCHMARK_" + code)


def disabled() -> None:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")


def _json(path: Path, bound: int = 8_000_000) -> dict[str, Any]:
    require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), "PLAIN_FILE")
    require(path.stat().st_size <= bound, "JSON_BYTE_BOUND")
    value = json.loads(path.read_bytes())
    require(type(value) is dict, "JSON_OBJECT")
    return dict(value)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    with path.open("xb") as handle:
        handle.write(raw)


def _entry(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": file_hash(path)}


def scope_parameters(contract: dict[str, Any]) -> dict[str, Any]:
    """Authenticate one of two fixed scopes; never infer a larger cap from data."""
    expanded = contract.get("schema_version") == EXPANDED_SCHEMA
    require(contract.get("schema_version") in {SCHEMA, EXPANDED_SCHEMA}, "SCOPE_SCHEMA")
    if expanded:
        require(
            contract.get("scope") == EXPANDED_SCOPE
            and contract.get("materialization") == EXPANDED_MATERIALIZATION,
            "EXPANDED_SCOPE_PROTOCOL",
        )
    else:
        require("scope" not in contract and "materialization" not in contract, "V1_SCOPE_UNCHANGED")
    count, size = (200, 32) if expanded else (100, MAX_CHUNK)
    identity = EXPANDED_UNIVERSE_HASH if expanded else UNIVERSE_HASH
    symbols = contract.get("instruments")
    require(
        type(symbols) is list
        and len(symbols) == count
        and symbols == sorted(set(symbols))
        and all(type(code) is str and re.fullmatch(r"(?:SH|SZ)\d{6}", code) for code in symbols)
        and digest(symbols) == identity,
        "FROZEN_UNIVERSE",
    )
    return {
        "instrument_count": count,
        "session_count": 678,
        "chunk_sessions": size,
        "shard_instruments": 100,
        "candidate_rows": count * 678,
        "feature_count": 158,
        "universe_sha256": identity,
        "max_dependency_symbol_sessions": 100 * (MAX_CHUNK + 60),
    }


def materialization_plan(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """Physical native calls, each in a separate child; paths are scope-derived."""
    scope = scope_parameters(contract)
    days, symbols, size = contract["sessions"], contract["instruments"], scope["chunk_sessions"]
    require(type(days) is list and len(days) == scope["session_count"], "PLAN_SESSION_GRID")
    result = []
    for offset in range(0, len(days), size):
        index, selected = offset // size, days[offset : offset + size]
        for start in range(0, len(symbols), scope["shard_instruments"]):
            shard = start // scope["shard_instruments"] if len(symbols) == 200 else None
            suffix = f"-{shard:03d}" if shard is not None else ""
            result.append(
                {
                    "index": index,
                    "shard_index": shard,
                    "start": selected[0],
                    "end": selected[-1],
                    "instruments": symbols[start : start + scope["shard_instruments"]],
                    "path": f"features/{index:03d}{suffix}.parquet",
                }
            )
    return result


def read_contract(
    root: Path, expected_sha256: str | None = None, *, _preparation: bool = False
) -> dict[str, Any]:
    """expected_sha256 pins physical contract.json bytes, not benchmark_id."""
    disabled()
    path = root / ("preparation-contract.json" if _preparation else "contract.json")
    contract = _json(path, 256_000)
    if expected_sha256 is not None:
        require(file_hash(path) == expected_sha256, "CONTRACT_PHYSICAL_HASH")
    verify_signed(contract)
    body = {k: v for k, v in contract.items() if k not in {"benchmark_id", "evidence_sha256"}}
    require(contract.get("benchmark_id") == digest(body), "CONTRACT_CONTENT_ID")
    require(
        contract.get("schema_version") in {SCHEMA, EXPANDED_SCHEMA}
        and contract.get("data_binding", {}).get("data_version_id") == VERSION,
        "FROZEN_VERSION",
    )
    require(
        contract.get("segments") == SEGMENTS
        and contract.get("portfolio") == PORTFOLIO
        and contract.get("execution") == EXECUTION,
        "FROZEN_PROTOCOL",
    )
    scope_parameters(contract)
    require(
        len(contract["sessions"]) == 678
        and contract["sessions"]
        == [d for d in contract["calendar"] if SEGMENTS[0]["start"] <= d <= SEGMENTS[-1]["end"]],
        "FROZEN_SESSION_GRID",
    )
    if contract["schema_version"] == EXPANDED_SCHEMA:
        require(
            contract["calendar"] == sorted(set(contract["calendar"]))
            and len(contract["calendar"]) <= 4096,
            "EXPANDED_CALENDAR",
        )
        _history_days(contract)
    require(
        contract.get("provider") == "provider"
        and contract.get("warmup_sessions") == 61
        and contract.get("label")
        == {
            "formula": "close[t+1]/close[t]-1",
            "horizon_sessions": 1,
            "basis": "NORMALIZED_PARQUET_FLOAT64",
            "purge": "ENDPOINT_WITHIN_SEGMENT",
        },
        "FROZEN_INPUT_SEMANTICS",
    )
    require(all(contract.get(k) == v for k, v in AUTHORITY.items()), "RESEARCH_AUTHORITY")
    if not _preparation:
        require(
            re.fullmatch(r"[a-f0-9]{64}", contract.get("data_identity", "")) is not None,
            "COMPLETE_DATA_IDENTITY_REQUIRED",
        )
    return contract


def purged_range(contract: dict[str, Any], name: str) -> tuple[str, str]:
    row = next(x for x in contract["segments"] if x["name"] == name)
    calendar = contract["calendar"]
    end = calendar[calendar.index(row["end"]) - 1]
    return str(row["start"]), str(end)


def schedule(contract: dict[str, Any], name: str) -> list[dict[str, str]]:
    row = next(x for x in contract["segments"] if x["name"] == name)
    calendar = contract["calendar"]
    result = []
    for day in contract["sessions"]:
        if row["start"] <= day <= row["end"]:
            following = calendar[calendar.index(day) + 1]
            result.append(
                {
                    "session": day,
                    "decision_at": day + "T15:05:00+08:00",
                    "execution_session": following,
                    "execution_at": following + "T09:30:00+08:00",
                }
            )
    return result


def _manifest(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    contract = read_contract(root)
    manifest = _json(root / "manifest.json")
    verify_signed(manifest)
    require(
        manifest["benchmark_id"] == contract["benchmark_id"]
        and manifest["contract_file_sha256"] == file_hash(root / "contract.json"),
        "MANIFEST_CONTRACT",
    )
    require(
        contract["data_identity"]
        == digest({"files": manifest["files"], "feature_chunks": manifest["feature_chunks"]}),
        "CONTRACT_BINDS_ACTUAL_DATA_BYTES",
    )
    if contract["schema_version"] == EXPANDED_SCHEMA:
        require(
            manifest["schema_version"] == "qtrade.library-benchmark-data.v2",
            "EXPANDED_MANIFEST_SCHEMA",
        )
        plan = materialization_plan(contract)
        chunks = manifest["feature_chunks"]
        require(len(chunks) == 22, "EXPANDED_LOGICAL_CHUNK_COUNT")
        for index, chunk in enumerate(chunks):
            tasks = [row for row in plan if row["index"] == index]
            require(
                chunk["path"] == f"features/{index:03d}.parquet"
                and manifest["files"][chunk["path"]]
                == {key: chunk[key] for key in ("sha256", "bytes")}
                and chunk["start"] == tasks[0]["start"]
                and chunk["end"] == tasks[0]["end"]
                and chunk["physical_shards"]
                and len(chunk["physical_shards"]) == len(tasks) == 2,
                "EXPANDED_LOGICAL_CHUNK_IDENTITY",
            )
            for task, shard in zip(tasks, chunk["physical_shards"], strict=True):
                require(
                    all(shard[key] == task[key] for key in task)
                    and manifest["files"][shard["path"]]
                    == {key: shard[key] for key in ("sha256", "bytes")},
                    "EXPANDED_SHARD_MANIFEST_BINDING",
                )
        require(
            manifest["candidate_rows"] == 135600
            and type(manifest["eligible_rows"]) is int
            and 0 <= manifest["eligible_rows"] <= 135600,
            "EXPANDED_QUALITY_COUNTS",
        )
    return contract, manifest


def _frame(root: Path, name: str, manifest: dict[str, Any]) -> Any:
    pd = import_module("pandas")

    path = root / name
    require(path.resolve().is_relative_to(root.resolve()), "RELATIVE_DATA_PATH")
    expected = manifest["files"][name]
    require(
        path.stat().st_size == expected["bytes"] <= MAX_FILE
        and file_hash(path) == expected["sha256"],
        "DATA_PHYSICAL_HASH",
    )
    frame = pd.read_parquet(path)
    require(
        not frame.index.has_duplicates
        and int(frame.memory_usage(index=True, deep=True).sum()) <= MAX_FILE,
        "DATA_FRAME_BOUND",
    )
    require(file_hash(path) == expected["sha256"], "DATA_CHANGED_DURING_READ")
    return frame


def _grid(contract: dict[str, Any]) -> Any:
    pd = import_module("pandas")

    return pd.MultiIndex.from_product(
        [pd.to_datetime(contract["sessions"]), contract["instruments"]],
        names=["datetime", "instrument"],
    )


def _history_days(contract: dict[str, Any]) -> list[str]:
    calendar, days = contract["calendar"], contract["sessions"]
    first, last = calendar.index(days[0]) - 60, calendar.index(days[-1]) + 1
    require(first >= 0 and last < len(calendar), "COMPLETE_WARMUP_AND_LABEL_ENDPOINT")
    return list(calendar[first : last + 1])


def _history_grid(contract: dict[str, Any], *, quotes: bool = False) -> Any:
    pd = import_module("pandas")
    symbols, days = contract["instruments"], pd.to_datetime(_history_days(contract))
    return pd.MultiIndex.from_product(
        [symbols, days] if quotes else [days, symbols],
        names=["instrument", "datetime"] if quotes else ["datetime", "instrument"],
    )


def load_features(root: Path) -> Any:
    pd = import_module("pandas")

    contract, manifest = _manifest(root)
    parts = [_frame(root, chunk["path"], manifest) for chunk in manifest["feature_chunks"]]
    if contract["schema_version"] == EXPANDED_SCHEMA:
        for part, chunk in zip(parts, manifest["feature_chunks"], strict=True):
            days = [day for day in contract["sessions"] if chunk["start"] <= day <= chunk["end"]]
            expected = pd.MultiIndex.from_product(
                [pd.to_datetime(days), contract["instruments"]], names=["datetime", "instrument"]
            )
            require(
                part.index.equals(expected)
                and list(part.columns) == chunk["names"]
                and len(part) == chunk["rows"],
                "EXPANDED_FEATURE_CHUNK_GRID",
            )
            shards = [_frame(root, row["path"], manifest) for row in chunk["physical_shards"]]
            require(
                part.equals(pd.concat(shards).sort_index()), "EXPANDED_LOGICAL_NOT_PHYSICAL_SHARDS"
            )
    result = pd.concat(parts).sort_index()
    require(
        result.index.equals(_grid(contract))
        and len(result.columns) == 158
        and result.columns.is_unique
        and result.size <= scope_parameters(contract)["candidate_rows"] * 158,
        "COMMON_FEATURE_GRID",
    )
    return result


def load_labels(root: Path) -> Any:
    contract, manifest = _manifest(root)
    frame = _frame(root, "labels.parquet", manifest)
    require(
        frame.index.equals(_grid(contract)) and list(frame.columns) == ["label"],
        "COMMON_LABEL_GRID",
    )
    if contract["schema_version"] == EXPANDED_SCHEMA:
        require(str(frame["label"].dtype) == "float64", "EXPANDED_FLOAT64_LABEL")
    return frame["label"]


def load_eligibility(root: Path) -> Any:
    contract, manifest = _manifest(root)
    frame = _frame(root, "eligibility.parquet", manifest)
    require(
        frame.index.equals(_grid(contract))
        and list(frame.columns) == ["eligible"]
        and str(frame["eligible"].dtype) == "bool"
        and not frame["eligible"].isna().any(),
        "COMMON_ELIGIBILITY_GRID",
    )
    if contract["schema_version"] == EXPANDED_SCHEMA:
        require(
            int(frame["eligible"].sum()) == manifest["eligible_rows"], "ACTUAL_ELIGIBILITY_COUNT"
        )
    return frame["eligible"]


def load_raw_closes(root: Path) -> Any:
    contract, manifest = _manifest(root)
    frame = _frame(root, "raw-closes.parquet", manifest)
    if contract["schema_version"] == EXPANDED_SCHEMA:
        require(
            frame.index.equals(_history_grid(contract))
            and {"close", "available_at", "observed_at"} <= set(frame.columns)
            and str(frame["close"].dtype) == "float64",
            "EXPANDED_ORIGINAL_RAW_GRID",
        )
    return frame


def load_quotes(root: Path) -> Any:
    contract, manifest = _manifest(root)
    frame = _frame(root, "quotes.parquet", manifest)
    if contract["schema_version"] == EXPANDED_SCHEMA:
        require(
            frame.index.equals(_history_grid(contract, quotes=True))
            and list(frame.columns) == QUOTE_FIELDS,
            "EXPANDED_QUOTE_GRID",
        )
    return frame


def verify_bundle(
    root: Path, expected_sha256: str | None = None, *, verify_provider: bool = True
) -> dict[str, Any]:
    """Verify the frozen data bytes before/after native provider consumption."""
    read_contract(root, expected_sha256)
    _, manifest = _manifest(root)
    for name, expected in manifest["files"].items():
        path = root / name
        require(
            path.resolve().is_relative_to(root.resolve())
            and not any(p.is_symlink() for p in (path, *path.parents)),
            "BOUND_FILE_PATH",
        )
        require(
            path.stat().st_size == expected["bytes"] <= MAX_FILE
            and path.stat().st_nlink == 1
            and file_hash(path) == expected["sha256"],
            "BOUND_DATA_FILE_CHANGED",
        )
    if verify_provider:
        preparation = _json(root / "preparation.json")
        for name, expected_hash in preparation["provider_files"].items():
            path = root / name
            require(
                path.resolve().is_relative_to((root / "provider").resolve())
                and path.is_file()
                and not path.is_symlink()
                and file_hash(path) == expected_hash,
                "BOUND_PROVIDER_CHANGED",
            )
    if read_contract(root)["schema_version"] == EXPANDED_SCHEMA:
        load_features(root)
        load_labels(root)
        load_eligibility(root)
        load_raw_closes(root)
        load_quotes(root)
    return manifest


def _normalized_label(left: Decimal | None, right: Decimal | None) -> float:
    if left is None or right is None:
        return math.nan
    with localcontext() as context:
        context.prec, context.rounding = 28, ROUND_HALF_EVEN
        return float(right / left - Decimal(1))


def prepare_bundle(
    *,
    version_root: Path,
    data_database: Path,
    parent_root: Path,
    output_root: Path,
    source_revision: str,
    scope: int = 100,
) -> dict[str, Any]:
    """Create common original-source inputs; does not fit or run portfolios."""
    pd = import_module("pandas")
    copy_provider = import_module("scripts.run_factor_strategy_backtest").copy_provider

    disabled()
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    require(version_root.name == VERSION, "VERSION_SELECTION")
    require(shutil.disk_usage(output_root.parent).free >= 100 * 1024**3, "NFS_RESERVE")
    require(
        file_hash(parent_root / "manifest.json") == PARENT_MANIFEST
        and file_hash(parent_root / "aggregate.json") == PARENT_AGGREGATE,
        "ORIGINAL_PARENT_PINS",
    )
    original = _json(parent_root / "specification.json")
    parent_manifest = _json(parent_root / "manifest.json")
    require(
        parent_manifest["specification_sha256"]
        == digest(original)
        == "00f2abc7451de34fcfa7a78b709f08d81f63b8418173e5527175b4000d7ed708",
        "ORIGINAL_SPECIFICATION_CONTENT",
    )
    require(type(scope) is int and scope in (100, 200), "SCOPE_SELECTION")
    instruments = original["request"]["instruments"][:scope]
    expected_universe = EXPANDED_UNIVERSE_HASH if scope == 200 else UNIVERSE_HASH
    require(digest(instruments) == expected_universe, "UNIVERSE_SELECTION")
    require(
        not output_root.exists()
        and not any(p.is_symlink() for p in (output_root, *output_root.parents)),
        "CREATE_ONLY_OUTPUT",
    )
    for protected in (
        version_root,
        data_database,
        parent_root,
        Path(__file__).resolve().parents[3],
    ):
        require(
            not output_root.resolve().is_relative_to(protected.resolve())
            and not protected.resolve().is_relative_to(output_root.resolve()),
            "OUTPUT_ISOLATION",
        )
    calendar = (version_root / "provider/calendars/day.txt").read_text().splitlines()
    sessions = [day for day in calendar if SEGMENTS[0]["start"] <= day <= SEGMENTS[-1]["end"]]
    decisions = [{"session": day, "decision_at": day + "T15:05:00+08:00"} for day in sessions]
    source = daily._read_dataset(
        version_root,
        data_database,
        instruments,
        decisions=decisions,
        required_closes=61,
        label_horizon=1,
    )
    calendar = source["calendar"]
    output_root.mkdir(parents=True)
    provider_files = copy_provider(version_root, output_root)
    contract_body = {
        **AUTHORITY,
        "schema_version": EXPANDED_SCHEMA if scope == 200 else SCHEMA,
        "source_revision": source_revision,
        "created_at": datetime.now(UTC).isoformat(),
        "data_binding": source["data_binding"],
        "instruments": instruments,
        "sessions": sessions,
        "calendar": calendar,
        "segments": SEGMENTS,
        "provider": "provider",
        "warmup_sessions": 61,
        "portfolio": PORTFOLIO,
        "execution": EXECUTION,
        "label": {
            "formula": "close[t+1]/close[t]-1",
            "horizon_sessions": 1,
            "basis": "NORMALIZED_PARQUET_FLOAT64",
            "purge": "ENDPOINT_WITHIN_SEGMENT",
        },
        "knowledge_mode": "RETROSPECTIVE_RECONSTRUCTION_UNKNOWN_CLOCKS_DISCLOSED",
        "history_classification": {
            "train": "DEVELOPMENT_TRAIN",
            "valid": "DEVELOPMENT_VALIDATION",
            "test": "PREVIOUSLY_OBSERVED_HISTORY",
            "forward": "NO_FORWARD_CLAIM",
        },
        "parent_manifest_file_sha256": PARENT_MANIFEST,
        "parent_aggregate_file_sha256": PARENT_AGGREGATE,
        "limitations": [
            f"POSTHOC_COMPLETE_795_SUBSET_FIRST{scope}_SHANGHAI_SORT_BIAS",
            "VENDOR_ADJUSTMENT_AND_HISTORICAL_PIT_UNCERTIFIED",
            "NATIVE_PROVIDER_FLOAT32_FEATURES_NORMALIZED_FLOAT64_LABELS",
            "NEXT_OPEN_EXECUTION_HAS_DAY_CONSTRAINT_AND_FACTOR_INFORMATION",
            "CASH_ZERO_REFERENCE_NOT_MARKET_ALPHA",
            "NO_PAPER_OR_LIVE_AUTHORITY",
        ],
    }
    if scope == 200:
        contract_body.update(
            scope=dict(EXPANDED_SCOPE), materialization=dict(EXPANDED_MATERIALIZATION)
        )
    contract = signed({**contract_body, "benchmark_id": digest(contract_body)})
    _write(output_root / "preparation-contract.json", contract)
    records = []
    for code, rows in source["rows"].items():
        for day, row in rows.items():
            records.append({"datetime": pd.Timestamp(day), "instrument": code, **row})
    raw = pd.DataFrame(records).set_index(["datetime", "instrument"]).sort_index()
    if scope == 200:
        raw = raw.reindex(_history_grid(contract))
        raw["close"] = raw["close"].astype("float64")
    raw.to_parquet(output_root / "raw-closes.parquet")
    labels = []
    for day in sessions:
        following = calendar[calendar.index(day) + 1]
        for code in instruments:
            left = daily._price(source["rows"][code].get(day))
            right = daily._price(source["rows"][code].get(following))
            labels.append(_normalized_label(left, right))
    pd.DataFrame({"label": labels}, index=_grid(contract)).to_parquet(
        output_root / "labels.parquet"
    )
    _write(
        output_root / "preparation.json",
        {
            "provider_files": provider_files,
            "qualified_intervals": source["intervals"],
            "normal_source_files": {
                f"stocks/{code[2:]}/daily.parquet": source["version_manifest"]["files"][
                    f"stocks/{code[2:]}/daily.parquet"
                ]
                for code in instruments
            },
            "full_ready_binding_verified": True,
            "implementation_sources": {
                name: file_hash(Path(__file__).resolve().parents[3] / name)
                for name in (
                    "src/qtrade/research/library_benchmark.py",
                    "scripts/run_library_benchmark_data.py",
                    "src/qtrade/research/factor_evaluation.py",
                    "src/qtrade/research/strategy_contract.py",
                    "scripts/run_factor_strategy_backtest.py",
                )
            },
        },
    )
    return contract


def materialize_chunk(root: Path, index: int, *, shard_index: int | None = None) -> dict[str, Any]:
    """Run in a fresh child to discard native expression caches between chunks."""
    np = import_module("numpy")
    pd = import_module("pandas")

    contract = read_contract(root, _preparation=True)
    scope = scope_parameters(contract)
    require(type(index) is int and index >= 0, "CHUNK_INDEX")
    if scope["instrument_count"] == 200:
        require(type(shard_index) is int and shard_index in (0, 1), "EXPLICIT_PHYSICAL_SHARD")
    else:
        require(shard_index is None, "V1_SINGLE_SHARD")
    selected = [
        row
        for row in materialization_plan(contract)
        if row["index"] == index and row["shard_index"] == shard_index
    ]
    require(len(selected) == 1, "CHUNK_INDEX")
    task = selected[0]
    require(version("pyqlib") == "0.9.7", "QLIB_VERSION")
    qlib = import_module("qlib")
    qlib.init(
        provider_uri=str(root / "provider"),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    data = import_module("qlib.data").D
    loader = import_module("qlib.contrib.data.loader").Alpha158DL
    fields, names = loader.get_feature_config()
    require(len(fields) == len(names) == 158 and len(set(names)) == 158, "NATIVE_ALPHA158")
    parser = import_module("qlib.data.data").LocalExpressionProvider()
    windows = [parser.get_expression_instance(field).get_extended_window_size() for field in fields]
    require(all(0 <= a <= 60 and b == 0 for a, b in windows), "NO_FUTURE_FEATURE_DEPENDENCY")
    size = scope["chunk_sessions"]
    days = contract["sessions"][index * size : (index + 1) * size]
    instruments = task["instruments"]
    require(
        0 < len(days) <= size
        and len(instruments) <= 100
        and len(instruments) * (len(days) + max(a for a, _ in windows))
        <= scope["max_dependency_symbol_sessions"],
        "CHUNK_DEPENDENCY_BOUND",
    )
    frame = data.features(instruments, fields, start_time=days[0], end_time=days[-1])
    frame = frame.reorder_levels(["datetime", "instrument"]).sort_index()
    frame.columns = names
    expected = pd.MultiIndex.from_product(
        [pd.to_datetime(days), instruments], names=["datetime", "instrument"]
    )
    require(
        frame.index.is_unique and frame.index.isin(expected).all(), "NATIVE_FRAME_OUTSIDE_SHARD"
    )
    frame = frame.reindex(expected)
    require(
        frame.size <= 100 * MAX_CHUNK * 158
        and int(frame.memory_usage(index=True, deep=True).sum()) < 64 * 1024**2,
        "CHUNK_BYTE_CELL_BOUND",
    )
    destination = root / task["path"]
    if scope["instrument_count"] == 200:
        require(
            not any(p.is_symlink() for p in (destination, *destination.parents)), "SHARD_PATH_ALIAS"
        )
    require(not destination.exists(), "CHUNK_CREATE_ONLY")
    destination.parent.mkdir(exist_ok=True)
    frame.to_parquet(destination)
    result = {
        "path": destination.relative_to(root).as_posix(),
        "start": days[0],
        "end": days[-1],
        "rows": len(frame),
        "nonfinite_cells": int((~np.isfinite(frame.to_numpy())).sum()),
        "extended_windows": [list(x) for x in windows],
        "names": list(names),
        "fields": list(fields),
        "native_sources": {
            name: file_hash(Path(inspect.getfile(import_module(name))))
            for name in ("qlib.contrib.data.loader", "qlib.data.data", "qlib.data.ops")
        },
        **_entry(destination),
    }
    if scope["instrument_count"] == 200:
        result.update(
            index=index,
            shard_index=shard_index,
            instruments=instruments,
            nan_cells=int(np.isnan(frame.to_numpy()).sum()),
            positive_inf_cells=int(np.isposinf(frame.to_numpy()).sum()),
            negative_inf_cells=int(np.isneginf(frame.to_numpy()).sum()),
            dependency_symbol_sessions=len(instruments) * (len(days) + max(a for a, _ in windows)),
        )
    _write(destination.with_suffix(".json"), result)
    return result


def _combine_expanded_chunks(root: Path, contract: dict[str, Any]) -> list[dict[str, Any]]:
    """Authenticate all 44 physical results, then combine disjoint full-grid blocks."""
    np, pd = import_module("numpy"), import_module("pandas")
    scope, plan = scope_parameters(contract), materialization_plan(contract)
    require(scope["instrument_count"] == 200, "EXPANDED_COMBINE_ONLY")
    chunks = []
    recipe = None
    for index in sorted({row["index"] for row in plan}):
        tasks = [row for row in plan if row["index"] == index]
        parts, shards = [], []
        for task in tasks:
            path = root / task["path"]
            shard = _json(path.with_suffix(".json"), 256_000)
            require(
                not any(p.is_symlink() for p in (path, *path.parents))
                and path.stat().st_nlink == 1
                and all(
                    shard.get(key) == task[key]
                    for key in ("index", "shard_index", "path", "start", "end", "instruments")
                )
                and _entry(path) == {key: shard[key] for key in ("bytes", "sha256")}
                and path.stat().st_size <= MAX_FILE,
                "PHYSICAL_SHARD_IDENTITY",
            )
            fields = {
                key: shard[key] for key in ("native_sources", "fields", "names", "extended_windows")
            }
            if recipe is None:
                recipe = fields
            require(fields == recipe, "NATIVE_RECIPE_CHANGED_BETWEEN_SHARDS")
            require(
                len(shard["fields"]) == len(shard["names"]) == len(set(shard["names"])) == 158
                and len(shard["extended_windows"]) == 158
                and all(0 <= a <= 60 and b == 0 for a, b in shard["extended_windows"]),
                "NATIVE_ALPHA158_SHARD_RECIPE",
            )
            days = contract["sessions"][
                index * scope["chunk_sessions"] : (index + 1) * scope["chunk_sessions"]
            ]
            expected = pd.MultiIndex.from_product(
                [pd.to_datetime(days), task["instruments"]], names=["datetime", "instrument"]
            )
            frame = pd.read_parquet(path)
            dependency = len(task["instruments"]) * (
                len(days) + max(a for a, _ in shard["extended_windows"])
            )
            require(
                frame.index.equals(expected)
                and list(frame.columns) == shard["names"]
                and len(frame) == shard["rows"]
                and frame.size <= 100 * MAX_CHUNK * 158
                and int(frame.memory_usage(index=True, deep=True).sum()) < 64 * 1024**2
                and shard["dependency_symbol_sessions"]
                == dependency
                <= scope["max_dependency_symbol_sessions"]
                and shard["nonfinite_cells"] == int((~np.isfinite(frame.to_numpy())).sum())
                and shard["nan_cells"] == int(np.isnan(frame.to_numpy()).sum())
                and shard["positive_inf_cells"] == int(np.isposinf(frame.to_numpy()).sum())
                and shard["negative_inf_cells"] == int(np.isneginf(frame.to_numpy()).sum()),
                "PHYSICAL_SHARD_GRID_OR_STATS",
            )
            require(file_hash(path) == shard["sha256"], "SHARD_CHANGED_DURING_COMBINE")
            parts.append(frame)
            shards.append(shard)
        frame = pd.concat(parts).sort_index()
        expected = pd.MultiIndex.from_product(
            [pd.to_datetime(days), contract["instruments"]], names=["datetime", "instrument"]
        )
        require(
            frame.index.equals(expected) and not frame.index.has_duplicates, "COMBINED_FULL_GRID"
        )
        require(
            frame.size <= 100 * MAX_CHUNK * 158
            and int(frame.memory_usage(index=True, deep=True).sum()) < 64 * 1024**2,
            "COMBINED_ORIGINAL_CELL_BOUND",
        )
        destination = root / "features" / f"{index:03d}.parquet"
        require(not destination.exists(), "COMBINED_CREATE_ONLY")
        frame.to_parquet(destination)
        combined = {
            "path": destination.relative_to(root).as_posix(),
            "start": days[0],
            "end": days[-1],
            "rows": len(frame),
            "nonfinite_cells": sum(row["nonfinite_cells"] for row in shards),
            "nan_cells": sum(row["nan_cells"] for row in shards),
            "positive_inf_cells": sum(row["positive_inf_cells"] for row in shards),
            "negative_inf_cells": sum(row["negative_inf_cells"] for row in shards),
            **fields,
            "physical_shards": shards,
            **_entry(destination),
        }
        _write(destination.with_suffix(".json"), combined)
        chunks.append(combined)
    return chunks


def finish_bundle(root: Path) -> dict[str, Any]:
    np = import_module("numpy")
    pd = import_module("pandas")

    contract = read_contract(root, _preparation=True)
    scope = scope_parameters(contract)
    require(version("pyqlib") == "0.9.7", "QLIB_VERSION")
    qlib = import_module("qlib")
    qlib.init(
        provider_uri=str(root / "provider"),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    calendar, days = contract["calendar"], contract["sessions"]
    first, last = calendar.index(days[0]) - 60, calendar.index(days[-1]) + 1
    quote_days = calendar[first : last + 1]
    data = import_module("qlib.data").D
    quotes = data.features(
        contract["instruments"], QUOTE_FIELDS, start_time=quote_days[0], end_time=quote_days[-1]
    )
    quotes = quotes.reorder_levels(["instrument", "datetime"]).sort_index()
    index = pd.MultiIndex.from_product(
        [contract["instruments"], pd.to_datetime(quote_days)], names=["instrument", "datetime"]
    )
    quotes = quotes.reindex(index)
    require(
        quotes.size <= scope["instrument_count"] * 740 * 12
        and int(quotes.memory_usage(index=True, deep=True).sum()) < MAX_FILE,
        "QUOTE_BOUND",
    )
    quotes.to_parquet(root / "quotes.parquet")
    raw = pd.read_parquet(root / "raw-closes.parquet")
    preparation = _json(root / "preparation.json")
    allowed = {}
    fields = ["$open", "$high", "$low", "$close", "$volume", "$vwap", "$factor", "$amount"]
    for code in contract["instruments"]:
        frame = quotes.xs(code, level="instrument")
        good = pd.Series(
            np.isfinite(frame[fields]).all(axis=1) & (frame[fields] > 0).all(axis=1),
            index=frame.index,
        )
        raw_code = raw.xs(code, level="instrument").reindex(frame.index)
        good &= np.isfinite(raw_code["close"]) & raw_code["close"].gt(0)
        for clock in ("available_at", "observed_at"):
            for value in raw_code[clock].dropna():
                instant = datetime.fromisoformat(str(value))
                require(
                    instant.tzinfo is not None and instant <= datetime.now(UTC),
                    "SOURCE_CLOCK_AWARE_NOT_IN_FUTURE",
                )
        historical = good.rolling(61, min_periods=61).sum().eq(61)
        for day in days:
            position = calendar.index(day)
            warm_days = calendar[position - 60 : position + 1]
            qualify = any(
                a <= warm_days[0] and day <= z for a, z in preparation["qualified_intervals"][code]
            )
            allowed[(pd.Timestamp(day), code)] = bool(historical.loc[pd.Timestamp(day)] and qualify)
    mask = (
        pd.Series(allowed, name="eligible")
        .rename_axis(["datetime", "instrument"])
        .reindex(_grid(contract))
    )
    require(str(mask.dtype) == "bool" and not mask.isna().any(), "HISTORY_ONLY_COMMON_MASK")
    mask.to_frame().to_parquet(root / "eligibility.parquet")
    if scope["instrument_count"] == 200:
        chunks = _combine_expanded_chunks(root, contract)
    else:
        count = (len(days) + MAX_CHUNK - 1) // MAX_CHUNK
        chunks = [_json(root / "features" / f"{index:03d}.json", 256_000) for index in range(count)]
    require(
        sum(c["rows"] for c in chunks) == len(days) * scope["instrument_count"],
        "MATERIALIZED_ALL_ROWS",
    )
    require(
        all(
            all(
                chunk[key] == chunks[0][key]
                for key in ("native_sources", "fields", "names", "extended_windows")
            )
            for chunk in chunks
        ),
        "NATIVE_RECIPE_CHANGED_BETWEEN_CHUNKS",
    )
    shard_paths = (
        [row["path"] for row in materialization_plan(contract)]
        if scope["instrument_count"] == 200
        else []
    )
    inventory = {
        name: _entry(root / name)
        for name in [
            "raw-closes.parquet",
            "labels.parquet",
            "quotes.parquet",
            "eligibility.parquet",
            "preparation.json",
        ]
        + [x["path"] for x in chunks]
        + shard_paths
        + [str(Path(name).with_suffix(".json")) for name in shard_paths]
        + (
            [str(Path(row["path"]).with_suffix(".json")) for row in chunks]
            if scope["instrument_count"] == 200
            else []
        )
    }
    require(
        all(file_hash(root / name) == sha for name, sha in preparation["provider_files"].items()),
        "PROVIDER_BYTES_UNCHANGED",
    )
    require(
        sum(path.stat().st_size for path in root.rglob("*") if path.is_file()) <= MAX_OUTPUT,
        "BUNDLE_OUTPUT_BOUND",
    )
    body = {
        key: value
        for key, value in contract.items()
        if key not in {"benchmark_id", "evidence_sha256"}
    }
    body["data_identity"] = digest({"files": inventory, "feature_chunks": chunks})
    contract = signed({**body, "benchmark_id": digest(body)})
    _write(root / "contract.json", contract)
    manifest = signed(
        {
            **AUTHORITY,
            "schema_version": "qtrade.library-benchmark-data.v2"
            if scope["instrument_count"] == 200
            else "qtrade.library-benchmark-data.v1",
            "benchmark_id": contract["benchmark_id"],
            "contract_file_sha256": file_hash(root / "contract.json"),
            "files": inventory,
            "feature_chunks": chunks,
            "eligible_rows": int(mask.sum()),
            "candidate_rows": len(mask),
            "created_at": datetime.now(UTC).isoformat(),
        }
    )
    _write(root / "manifest.json", manifest)
    if scope["instrument_count"] == 200:
        verify_bundle(root, expected_sha256=file_hash(root / "contract.json"))
    return manifest


def materialize_bundle(**kwargs: Any) -> dict[str, Any]:
    """Finite orchestration; caller supplies hard process/RSS supervision."""
    root = Path(kwargs["output_root"])
    contract = prepare_bundle(**kwargs)
    for task in materialization_plan(contract):
        index = task["index"]
        extra = (
            ["--shard-index", str(task["shard_index"])] if task["shard_index"] is not None else []
        )
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "scripts.run_library_benchmark_data",
                "chunk",
                "--root",
                str(root),
                "--index",
                str(index),
                *extra,
            ],
            check=False,
            timeout=1800,
            capture_output=True,
        )
        suffix = f"-{task['shard_index']:03d}" if task["shard_index"] is not None else ""
        (root / f"chunk-{index:03d}{suffix}.stdout").write_bytes(result.stdout)
        (root / f"chunk-{index:03d}{suffix}.stderr").write_bytes(result.stderr)
        require(result.returncode == 0, "NATIVE_CHUNK_FAILED_" + str(index))
    return finish_bundle(root)
