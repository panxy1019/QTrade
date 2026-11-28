"""Finite personal daily snapshots from a frozen accepted universe and real quotes.

Reuse audit: unified_daily_data owns immutable extension, annual RAW/HFQ overlap
checks, materialization and recovery. extend_dynamic_pool owns bounded SDK work.
The accepted base master keeps its original observation clocks and exact-code
fragments. This entry point owns a separate snapshot and publishes no data head.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import re
import socket
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from qtrade.research import dynamic_pool as pool
from qtrade.research import research_dataset_acceptance as acceptance
from qtrade.research import unified_daily_data as daily
from qtrade.research.personal.contract import mainboard_code
from scripts.audit_unified_daily_data import verify_scoped_master
from scripts.extend_dynamic_pool import collect_extension_batch, data_vendor_session
from scripts.run_unified_daily_service import require_local_lock_root, writer_lease

SOURCE_SCHEMA = "qtrade.personal-daily-source.v1"
MASTER_POLICY = "FIXED_ACCEPTED_BASE_MASTER_CLOCK_RETAINED"
BENCHMARK = "sh.510300"


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_DAILY_" + code)


def mainboard(code: str) -> bool:
    return mainboard_code(code.replace(".", "").upper())


def data_only() -> None:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
            "LIVE_MUST_REMAIN_FALSE")


def reference_complete(record: dict, operation: str, request: dict) -> None:
    daily._observed_reference(record)
    require(record.get("source") == "BaoStock " + operation
            and record.get("request") == request
            and type(record.get("sdk_terminal_page_rows")) is int
            and type(record.get("sdk_page_size")) is int
            and 0 <= record["sdk_terminal_page_rows"] < record["sdk_page_size"],
            "REFERENCE_TRANSPORT_INCOMPLETE")


def added_sessions(root: Path) -> list[str]:
    contract = pool.read_json(root / "contract.json")
    plan = pool.read_json(root / "extension-plan.json")
    base = Path(plan["base_root"])
    require(daily.pin(base / "contract.json") == plan["base_pins"]["contract.json"],
            "BASE_CONTRACT_CHANGED")
    prior = pool.read_json(base / "contract.json")
    expected = [day for day in contract["sessions"] if day > prior["end"]]
    require(bool(expected) and expected == plan["new_sessions"]
            and plan["base_end"] == prior["end"]
            and [day for day in contract["sessions"] if day <= prior["end"]] == prior["sessions"]
            and expected[-1] == contract["end"], "ADDED_SESSION_PLAN_CHANGED")
    return expected


def external_lease(path: Path, root: Path, base: Path) -> None:
    absolute = path.absolute()
    require(".." not in absolute.parts
            and not any(part.is_symlink() for part in (absolute, *absolute.parents)),
            "LEASE_PATH_ALIAS")
    require(not absolute.resolve().is_relative_to(root.resolve())
            and not absolute.resolve().is_relative_to(base.resolve()), "EXTERNAL_LEASE_REQUIRED")


def verify_source(root: Path) -> dict:
    document = pool.read_json(root / "metadata-source.json")
    require(document.get("schema_version") == SOURCE_SCHEMA
            and document.get("master_policy") == MASTER_POLICY
            and document.get("historical_pit_certified") is False
            and document.get("live_trading_enabled") is False
            and document.get("evidence_sha256") == pool.digest(
                {key: value for key, value in document.items() if key != "evidence_sha256"}),
            "SOURCE_CONTRACT_INVALID")
    plan = pool.read_json(root / "extension-plan.json")
    base = Path(plan["base_root"])
    require(document["base_root"] == str(base)
            and document["base_pins"] == plan["base_pins"], "SOURCE_BASE_BINDING_CHANGED")
    base_contract = pool.read_json(base / "contract.json")
    for path in (base / "master.json", root / "master.json"):
        require(daily.pin(path) == document["master_pin"]
                and document["master_pin"]["sha256"] == base_contract["master_sha256"],
                "FROZEN_MASTER_CHANGED")
    master = pool.read_json(root / "master.json")
    require({key: master[key] for key in (
        "query_started_at", "observed_at", "system_available_at"
    )} == document["retained_master_clocks"], "MASTER_CLOCK_CHANGED")
    require(daily.pin(root / "calendar.json") == document["calendar_pin"],
            "CALENDAR_PIN_CHANGED")
    contract = pool.read_json(root / "contract.json")
    require(contract["dataset_id"] == document["dataset_id"]
            and contract["dataset_id"] == pool.digest(
                {key: value for key, value in contract.items() if key != "dataset_id"}),
            "SOURCE_DATASET_CHANGED")
    added_sessions(root)
    expected_scope = {"input_stocks": len(contract["instruments"]),
                      "input_mainboard_stocks": sum(mainboard(code)
                                                    for code in contract["instruments"]),
                      "benchmark": BENCHMARK, "benchmark_in_stock_count": False,
                      "full_current_market_coverage": False,
                      "new_listing_coverage": "OUTSIDE_FROZEN_UNIVERSE_NOT_ENUMERATED"}
    require(document["scope"] == expected_scope
            and document.get("execution_admitted") is False, "SOURCE_SCOPE_CHANGED")
    reference_complete(pool.read_json(root / "calendar.json"), "query_trade_dates", {
        "start_date": contract["start"], "end_date": contract["end"],
    })
    return document


def initialize(*, root: Path, base_root: Path, legacy_catalogue: Path,
               base_manifest_sha256: str, base_acceptance_sha256: str,
               master_record: Path, calendar_record: Path, calendar_sha256: str,
               end: str, attempt_id: str) -> dict:
    data_only()
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", attempt_id) is not None,
            "ATTEMPT_ID_INVALID")
    require(not any(path.is_symlink() for path in (base_root, *base_root.parents)),
            "BASE_PATH_ALIAS")
    root, base = root.absolute(), base_root.resolve()
    require(not any(path.is_symlink() for path in (root, *root.parents)), "PATH_ALIAS")
    require(not root.exists(), "NEW_ROOT_REQUIRED")
    base_contract = daily._verify_base(base, base_manifest_sha256, base_acceptance_sha256)
    master_pin = daily.pin(base / "master.json")
    require(daily.pin(master_record) == master_pin, "FROZEN_MASTER_CHANGED")
    require(daily.pin(calendar_record)["sha256"] == calendar_sha256, "CALENDAR_PIN_CHANGED")
    master, calendar = pool.read_json(master_record), pool.read_json(calendar_record)
    reference_complete(calendar, "query_trade_dates", {
        "start_date": base_contract["start"], "end_date": end,
    })
    now = datetime.now(UTC).astimezone(ZoneInfo("Asia/Shanghai"))
    require(end < now.date().isoformat()
            or (end == now.date().isoformat() and (now.hour, now.minute) >= (16, 30)),
            "TARGET_NOT_CLOSED")
    verify_scoped_master(base, base_contract["instruments"])
    temporary = root.parent / ("initializing-" + root.name + "-" + attempt_id)
    require(not temporary.exists(), "NEW_INITIALIZATION_REQUIRED")
    plan = daily.initialize_extension(
        base_root=base, output_root=temporary, legacy_catalogue_path=legacy_catalogue,
        master_record=master, calendar_record=calendar, end=end,
        base_manifest_sha256=base_manifest_sha256,
        base_acceptance_sha256=base_acceptance_sha256,
    )
    require(daily.pin(temporary / "master.json") == master_pin,
            "MASTER_SERIALIZATION_CHANGED")
    for fragment in master["fragments"]:
        name = fragment["path"]
        require(name == f"metadata/stock-basic/{fragment['code']}.json",
                "MASTER_FRAGMENT_PATH_INVALID")
        daily.copy_exact(base / name, temporary / name,
                         {key: fragment[key] for key in ("bytes", "sha256")})
    contract = pool.read_json(temporary / "contract.json")
    document = {
        "schema_version": SOURCE_SCHEMA, "master_policy": MASTER_POLICY,
        "base_root": str(base), "base_pins": plan["base_pins"],
        "dataset_id": contract["dataset_id"], "master_pin": master_pin,
        "calendar_pin": daily.pin(temporary / "calendar.json"),
        "retained_master_clocks": {key: master[key] for key in (
            "query_started_at", "observed_at", "system_available_at"
        )},
        "membership_policy": "ACCEPTED_BASE_UNION_FROZEN_LEGACY_TARGET_MEMBERS",
        "quote_status_policy": "ACTUAL_RAW_TRADESTATUS_AND_ISST_PER_SESSION",
        "scope": {"input_stocks": len(contract["instruments"]),
                  "input_mainboard_stocks": sum(mainboard(code)
                                                for code in contract["instruments"]),
                  "benchmark": BENCHMARK, "benchmark_in_stock_count": False,
                  "full_current_market_coverage": False,
                  "new_listing_coverage": "OUTSIDE_FROZEN_UNIVERSE_NOT_ENUMERATED"},
        "created_at": datetime.now(UTC).isoformat(), "historical_pit_certified": False,
        "live_trading_enabled": False, "execution_admitted": False,
    }
    document["evidence_sha256"] = pool.digest(document)
    daily._write_receipt(temporary / "metadata-source.json", document)
    verify_source(temporary)
    daily._sync_committed([temporary / name for name in (
        "master.json", "calendar.json", "contract.json", "universe.json", "extension-plan.json"
    )])
    temporary.rename(root)
    daily._sync_directory(root.parent)
    return progress(root)


def signature(path: Path) -> tuple:
    require(not path.is_symlink(), "CACHE_PATH_ALIAS")
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextlib.contextmanager
def metadata_cache(root: Path) -> Iterator[dict]:
    """Cache parsing for four immutable files inside one finite single process.

    Every hit checks physical identity. Entry/exit SHA256 checks and an object
    digest detect source or in-memory changes. RAW/HFQ and final audit stay on
    their existing full physical verification paths.
    """
    plan = pool.read_json(root / "extension-plan.json")
    base = Path(plan["base_root"])
    pins = {base / name: plan["base_pins"][name]
            for name in ("manifest.json", "contract.json")}
    pins.update({root / name: daily.pin(root / name)
                 for name in ("contract.json", "master.json")})
    original = pool.read_json
    cached, signatures, objects = {}, {}, {}
    statistics = {"cached_files": len(pins), "hits": 0}
    for path, expected in pins.items():
        before = signature(path)
        payload = path.read_bytes()
        require({"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                == expected and signature(path) == before, "CACHE_SOURCE_CHANGED")
        cached[path] = json.loads(payload)
        signatures[path] = before
        objects[path] = pool.digest(cached[path])

    def read(path: Path) -> Any:
        path = Path(path).absolute()
        if path in cached:
            require(signature(path) == signatures[path], "CACHE_SOURCE_CHANGED")
            statistics["hits"] += 1
            return cached[path]
        return original(path)

    pool.read_json = read
    try:
        yield statistics
    finally:
        pool.read_json = original
        for path, expected in pins.items():
            require(signature(path) == signatures[path] and daily.pin(path) == expected,
                    "CACHE_SOURCE_CHANGED")
            require(pool.digest(cached[path]) == objects[path], "CACHE_OBJECT_CHANGED")


def progress(root: Path, maximum_attempts: int = 3) -> dict:
    result = daily.extension_progress(root, maximum_attempts=maximum_attempts)
    result["scope"] = pool.read_json(root / "metadata-source.json")["scope"]
    result["head_published"] = False
    result["historical_pit_certified"] = False
    return result


def collect(root: Path, vendor: Any, *, batch_size: int, maximum_attempts: int) -> dict:
    data_only()
    require(type(batch_size) is int and 1 <= batch_size <= 100
            and type(maximum_attempts) is int and 1 <= maximum_attempts <= 5,
            "COLLECTION_BOUND_INVALID")
    verify_source(root)
    with metadata_cache(root) as statistics:
        result = collect_extension_batch(root, vendor, batch_size=batch_size,
                                         maximum_attempts=maximum_attempts)
    result["metadata_cache"] = statistics
    if result["status"] != "BLOCKED" and any(
        row.get("state") != "SUCCEEDED" for row in result.get("batch_attempts", [])
    ):
        result["status"] = "RETRY_REQUIRED"
    result.update(scope=pool.read_json(root / "metadata-source.json")["scope"],
                  head_published=False, historical_pit_certified=False)
    return result


def parallel_preflight(root: Path, attempt_id: str, writer_lock_path: Path) -> tuple:
    """Verify a personal coordinator's held lease and original finite request."""
    from scripts import parallel_unified_daily_data as parallel

    data_only()
    require(sys.platform == "linux" and os.getpgrp() == os.getpid(), "LINUX_LEADER_REQUIRED")
    parallel.plain(root)
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", attempt_id) is not None, "ATTEMPT_ID_INVALID")
    writer_fd = parallel.inherited_writer_fd(writer_lock_path)
    path = root / "personal-parallel-requests" / attempt_id / "request.json"
    parallel.plain(path)
    require(path.stat().st_size <= 4_000_000, "BOUNDED_PARALLEL_REQUEST_REQUIRED")
    request = pool.read_json(path)
    require(request.get("schema_version") == "qtrade.personal-daily-parallel-request.v1"
            and request.get("attempt_id") == attempt_id and request.get("phase") == "COLLECT"
            and request.get("root") == str(root) and request.get("live_trading_enabled") is False
            and type(request.get("timeout_seconds")) is int
            and request["timeout_seconds"] == parallel.OUTER_SECONDS,
            "PARALLEL_REQUEST_BINDING_INVALID")
    started = parallel.stamp(request["started_at"])
    deadline = started + timedelta(seconds=parallel.OUTER_SECONDS)
    remaining = (deadline - datetime.now(UTC)).total_seconds()
    require(parallel.CLEANUP_SECONDS < remaining <= parallel.OUTER_SECONDS,
            "PARALLEL_REQUEST_DEADLINE_INVALID")
    return writer_fd, deadline


def collect_parallel(root: Path, *, vendor_lease_path: Path, writer_lock_path: Path,
                     batch_size: int, maximum_attempts: int, attempt_id: str,
                     workers: int = 4) -> dict:
    """Reuse the existing Linux coordinator and disjoint exec-worker assignments."""
    from scripts import parallel_unified_daily_data as parallel

    data_only()
    require(sys.platform == "linux" and os.getpgrp() == os.getpid(), "LINUX_LEADER_REQUIRED")
    parallel.plain(root)
    parallel.partition([], batch_size, workers)
    require(type(maximum_attempts) is int and 1 <= maximum_attempts <= 5,
            "COLLECTION_BOUND_INVALID")
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", attempt_id) is not None, "ATTEMPT_ID_INVALID")
    parallel.inherited_writer_fd(writer_lock_path)
    source = verify_source(root)
    external_lease(writer_lock_path, root, Path(source["base_root"]))
    external_lease(vendor_lease_path, root, Path(source["base_root"]))
    require(not (root / "manifest.json").exists(), "SEALED_ROOT_IMMUTABLE")
    daily._write_receipt(root / "personal-parallel-requests" / attempt_id / "request.json", {
        "schema_version": "qtrade.personal-daily-parallel-request.v1", "attempt_id": attempt_id,
        "root": str(root), "phase": "COLLECT", "started_at": datetime.now(UTC).isoformat(),
        "timeout_seconds": parallel.OUTER_SECONDS, "live_trading_enabled": False,
    })
    started = time.monotonic()
    result = parallel.collect_parallel_batch(
        root, lease_path=vendor_lease_path, writer_lock_path=writer_lock_path,
        batch_size=batch_size, maximum_attempts=maximum_attempts,
        workers=workers, attempt_id=attempt_id,
    )
    result.update(scope=pool.read_json(root / "metadata-source.json")["scope"],
                  head_published=False, historical_pit_certified=False,
                  elapsed_monotonic_seconds=time.monotonic() - started)
    return result


def session_coverage(root: Path, members: list[str]) -> dict:
    """Independently count each added session in the full and personal scopes."""
    import pyarrow.parquet as pq

    days = added_sessions(root)

    def empty(day: str) -> dict:
        return {"date": day, "candidate": 0, "raw_valid": 0, "adjustment_valid": 0,
                "score_eligible": 0, "buy_eligible": 0, "sell_eligible": 0,
                "source_status_observed_count": 0, "suspended_count": 0,
                "price_pair_or_confirmed_suspension_count": 0,
                "missing_status_symbols": [], "missing_price_basis_symbols": []}

    def count(stats: dict, code: str, row: dict) -> None:
        for field in ("candidate", "raw_valid", "adjustment_valid", "score_eligible",
                      "buy_eligible", "sell_eligible"):
            stats[field] += int(row[field])
        if not row["candidate"]:
            return
        stats["source_status_observed_count"] += int(row["tradestatus"] in {"0", "1"})
        stats["suspended_count"] += int(row["tradestatus"] == "0")
        resolved = row["tradestatus"] == "0" or (row["raw_valid"] and row["adjustment_valid"])
        stats["price_pair_or_confirmed_suspension_count"] += int(resolved)
        if row["tradestatus"] not in {"0", "1"}:
            stats["missing_status_symbols"].append(code)
        if row["tradestatus"] != "0" and not resolved:
            stats["missing_price_basis_symbols"].append(code)

    def finish(stats: dict) -> dict:
        active = stats["candidate"]
        stats["source_status_observation_fraction"] = (
            stats["source_status_observed_count"] / active if active else 0.0
        )
        stats["price_pair_or_suspension_fraction"] = (
            stats["price_pair_or_confirmed_suspension_count"] / active if active else 0.0
        )
        stats["minimum_fraction"] = 0.99
        stats["passed"] = bool(active and stats["source_status_observation_fraction"] >= 0.99
                               and stats["price_pair_or_suspension_fraction"] >= 0.99)
        return stats

    full = {day: empty(day) for day in days}
    personal = {day: empty(day) for day in days}
    columns = ["date", "candidate", "raw_valid", "adjustment_valid", "score_eligible",
               "buy_eligible", "sell_eligible", "tradestatus"]
    for code in members:
        table = pq.read_table(root / "daily" / (code + ".parquet"), columns=columns)
        rows = table.slice(max(0, table.num_rows - len(days)), len(days)).to_pylist()
        require([str(row["date"]) for row in rows] == days, "ADDED_SESSION_GRID_INCOMPLETE")
        for row in rows:
            count(full[str(row["date"])], code, row)
            if mainboard(code):
                count(personal[str(row["date"])], code, row)
    benchmark = pq.read_table(root / "benchmark" / (BENCHMARK + ".parquet"))
    benchmark_rows = benchmark.slice(max(0, benchmark.num_rows - len(days)), len(days)).to_pylist()
    benchmark_passed = ([str(row["date"]) for row in benchmark_rows] == days
                        and all(row["raw_valid"] and row["adjustment_valid"]
                                for row in benchmark_rows))
    full_days = [finish(full[day]) for day in days]
    personal_days = [finish(personal[day]) for day in days]
    return {"new_sessions": days, "full_input_daily_counts": full_days,
            "mainboard_daily_counts": personal_days, "benchmark": BENCHMARK,
            "benchmark_all_added_sessions_observed": benchmark_passed,
            "passed": bool(days and benchmark_passed
                           and all(row["passed"] for row in [*full_days, *personal_days]))}


def qualified(root: Path, accepted: dict) -> dict:
    contract = pool.read_json(root / "contract.json")
    return {"status": "QUALIFIED", "target_day": contract["end"],
            "dataset_root": str(root), "dataset_id": contract["dataset_id"],
            "contract_sha256": pool.file_hash(root / "contract.json"),
            "manifest_sha256": pool.file_hash(root / "manifest.json"),
            "acceptance_sha256": pool.file_hash(root / "quality-acceptance.json"),
            "scope": pool.read_json(root / "metadata-source.json")["scope"],
            "session_coverage": accepted["personal_session_coverage"],
            "progress": {"completed": len(contract["instruments"]) + 1,
                         "total": len(contract["instruments"]) + 1,
                         "failed": 0, "phase": "QUALIFIED"},
            "head_published": False, "historical_pit_certified": False,
            "live_trading_enabled": False, "execution_admitted": False}


def audit(root: Path, strict_path: Path) -> dict:
    """Run the original full data auditor plus the explicit frozen-master policy."""
    data_only()
    source = verify_source(root)
    members = daily.validate_extension_membership(root)
    verify_scoped_master(root, members)
    manifest = pool.read_json(root / "manifest.json")
    require(
        manifest["files"].get("metadata-source.json") == daily.pin(root / "metadata-source.json"),
        "SOURCE_CONTRACT_NOT_PINNED",
    )
    bindings = {
        "selection_verifier_source_sha256": pool.file_hash(Path(daily.__file__)),
        "extension_plan_sha256": pool.file_hash(root / "extension-plan.json"),
        "union_members_sha256": pool.digest(members),
        "personal_sync_verifier_source_sha256": pool.file_hash(Path(__file__)),
        "metadata_source_contract_sha256": pool.file_hash(root / "metadata-source.json"),
        "master_policy": MASTER_POLICY,
    }
    accepted_path = root / "quality-acceptance.json"
    if accepted_path.exists():
        accepted = acceptance.require_acceptance(
            root, pool.file_hash(accepted_path), pool.file_hash(root / "contract.json")
        )
        require(all(accepted.get(key) == value for key, value in bindings.items()),
                "PRIOR_ACCEPTANCE_BINDING_CHANGED")
        return qualified(root, accepted)
    absolute = strict_path.absolute()
    require(not strict_path.exists() and ".." not in absolute.parts
            and not any(part.is_symlink() for part in (absolute, *absolute.parents))
            and not absolute.resolve().is_relative_to(root.resolve())
            and not absolute.resolve().is_relative_to(Path(source["base_root"]).resolve()),
            "NEW_EXTERNAL_AUDIT_RECEIPT_REQUIRED")
    strict = acceptance.audit_dataset(
        root, output_path=strict_path, minimum_instruments=len(members),
        allow_unified_extension=True,
    )
    if strict["state"] != "PASSED":
        return {"status": "BLOCKED", "progress": {"phase": "INDEPENDENT_AUDIT_BLOCKED"},
                "error_code": "PERSONAL_DAILY_INDEPENDENT_AUDIT_BLOCKED",
                "strict_receipt": str(strict_path), "reasons": strict["reasons"]}
    coverage = session_coverage(root, members)
    if not coverage["passed"] or strict["daily_counts"][-1]["score_eligible"] < 1:
        return {"status": "BLOCKED", "progress": {"phase": "SESSION_COVERAGE_BLOCKED"},
                "error_code": "PERSONAL_DAILY_ADDED_SESSION_COVERAGE_INCOMPLETE",
                "strict_receipt": str(strict_path), "session_coverage": coverage}
    accepted = {key: value for key, value in strict.items()
                if key not in {"acceptance_sha256", "evidence_sha256"}}
    accepted.update(bindings)
    accepted.update(personal_session_coverage=coverage,
                    independent_audit_path=str(strict_path.absolute()),
                    independent_audit_sha256=pool.file_hash(strict_path))
    accepted["limitations"] = [*accepted["limitations"], MASTER_POLICY,
                               "NEW_LISTINGS_OUTSIDE_FROZEN_MEMBERS_NOT_ENUMERATED"]
    accepted["evidence_sha256"] = pool.digest(accepted)
    daily._write_receipt(accepted_path, accepted)
    acceptance.verify_acceptance(root, pool.file_hash(accepted_path),
                                 pool.file_hash(root / "contract.json"))
    return qualified(root, accepted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("init", "collect", "progress", "seal", "audit"),
                        required=True)
    parser.add_argument("--base-root", type=Path)
    parser.add_argument("--base-manifest-sha256")
    parser.add_argument("--base-acceptance-sha256")
    parser.add_argument("--legacy-catalogue", type=Path)
    parser.add_argument("--master-record", type=Path)
    parser.add_argument("--calendar-record", type=Path)
    parser.add_argument("--calendar-sha256")
    parser.add_argument("--end")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--workers", type=int, choices=(1, 4), default=1)
    parser.add_argument("--maximum-attempts", type=int, default=3)
    parser.add_argument("--attempt-id", default=uuid4().hex)
    parser.add_argument("--writer-lease-path", type=Path, required=True)
    parser.add_argument("--vendor-lease-path", type=Path)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    data_only()
    root = args.root.absolute()
    require(not args.result.exists(), "NEW_EXTERNAL_RESULT_REQUIRED")
    require(not any(path.is_symlink() for path in (root, *root.parents)), "PATH_ALIAS")
    if args.mode == "init":
        require(args.base_root is not None, "INITIALIZATION_ARGUMENTS_REQUIRED")
        base = args.base_root.resolve()
    else:
        base = Path(verify_source(root)["base_root"]).resolve()
    result_path = args.result.absolute()
    require(".." not in result_path.parts
            and not any(part.is_symlink() for part in (result_path, *result_path.parents)),
            "RESULT_PATH_ALIAS")
    require(not result_path.resolve().is_relative_to(base.resolve())
            and not result_path.resolve().is_relative_to(root.resolve()),
            "NEW_EXTERNAL_RESULT_REQUIRED")
    external_lease(args.writer_lease_path, root, base)
    if args.vendor_lease_path is not None:
        external_lease(args.vendor_lease_path, root, base)
    if args.mode == "progress":
        result = progress(root, args.maximum_attempts)
    else:
        require_local_lock_root(args.writer_lease_path.parent)
        with writer_lease(args.writer_lease_path) as writer:
            if args.mode == "init":
                required = (args.base_root, args.base_manifest_sha256, args.base_acceptance_sha256,
                            args.legacy_catalogue, args.master_record, args.calendar_record,
                            args.calendar_sha256, args.end)
                require(all(required), "INITIALIZATION_ARGUMENTS_REQUIRED")
                result = initialize(
                    root=root, base_root=args.base_root, legacy_catalogue=args.legacy_catalogue,
                    base_manifest_sha256=args.base_manifest_sha256,
                    base_acceptance_sha256=args.base_acceptance_sha256,
                    master_record=args.master_record, calendar_record=args.calendar_record,
                    calendar_sha256=args.calendar_sha256, end=args.end,
                    attempt_id=args.attempt_id,
                )
            elif args.mode == "collect":
                require(args.vendor_lease_path is not None, "VENDOR_LEASE_REQUIRED")
                verify_source(root)
                require(not (root / "manifest.json").exists(), "SEALED_ROOT_IMMUTABLE")
                if args.workers == 4:
                    os.set_inheritable(writer.fileno(), True)
                    result = collect_parallel(
                        root, vendor_lease_path=args.vendor_lease_path,
                        writer_lock_path=args.writer_lease_path, batch_size=args.batch_size,
                        maximum_attempts=args.maximum_attempts, attempt_id=args.attempt_id,
                    )
                else:
                    socket.setdefaulttimeout(30)
                    vendor = importlib.import_module("baostock")
                    with data_vendor_session(vendor, root=root, lease_path=args.vendor_lease_path):
                        result = collect(root, vendor, batch_size=args.batch_size,
                                         maximum_attempts=args.maximum_attempts)
            elif args.mode == "seal":
                verify_source(root)
                result = daily.seal_extension(root, maximum_attempts=args.maximum_attempts)
            else:
                result = audit(root, args.result.with_name(args.result.stem + ".strict.json"))
    daily._write_receipt(args.result, result)
    print(json.dumps({key: result[key] for key in ("status", "progress")}, sort_keys=True))


if __name__ == "__main__":
    main()
