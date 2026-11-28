"""Run one finite data-only batch; immutable acceptance/publication is separate."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import socket
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from qtrade.research import dynamic_pool as pool
from qtrade.research import unified_daily_data as daily
from scripts.extend_dynamic_pool import (
    capture_reference,
    collect_extension_batch,
    data_vendor_session,
)


def version_root(service_root: Path, day: str) -> Path:
    if date.fromisoformat(day).isoformat() != day:
        raise ValueError("UNIFIED_SERVICE_TARGET_INVALID")
    root = service_root.resolve() / "versions" / day
    if any(path.is_symlink() for path in (root, *root.parents)):
        raise ValueError("UNIFIED_SERVICE_PATH_ALIAS")
    return root


def service_catalog(catalog: dict[str, Any], legacy_path: Path) -> dict[str, Any]:
    legacy = pool.read_json(legacy_path)
    securities = legacy.get("securities", legacy.get("master", {}).get("securities", []))
    return {
        **catalog,
        "planned_count": catalog["universe_count"],
        "directory_count": sum(row.get("security_type") == "STOCK" for row in securities),
    }


def sync_metadata(root: Path) -> None:
    for name in ("master.json", "calendar.json", "universe.json", "contract.json",
                 "extension-plan.json"):
        with (root / name).open("r+b") as handle:
            os.fsync(handle.fileno())
    if os.name != "nt":
        sync_directory(root)


def scoped_metadata_batch(service_root: Path, base: Path, legacy: Path, vendor: Any,
                          lease: Path, batch_size: int) -> tuple[dict | None, dict]:
    """Refresh exact requested securities without the SDK's bulk-master pages."""
    contract = pool.read_json(base / "contract.json")
    membership = daily.legacy_membership(pool.read_json(legacy))
    stocks = sorted(set(contract["instruments"]) | set(membership["stocks"]))
    requested = [*stocks, "sh.510300"]
    observed_day = datetime.now(UTC).astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat()
    cache = service_root / "reference-cache" / observed_day / pool.digest(requested)
    completed = {}
    for code in requested:
        path = cache / code / "accepted.json"
        if path.exists():
            try:
                record = pool.read_json(path)
            except (json.JSONDecodeError, UnicodeDecodeError):
                # Earlier releases copied directly into the final cache name.
                # Retain a torn uncommitted file; complete-but-invalid JSON still
                # fails closed below and is never silently replaced/requeried.
                physical = daily.pin(path)
                recovery = path.parent / "recovery" / uuid4().hex
                daily._write_receipt(recovery / "recovery.json", {
                    "state": "INCOMPLETE_UNCOMMITTED_METADATA_CACHE",
                    "code": code, "original_path": str(path), "original_pin": physical,
                    "observed_at": datetime.now(UTC).isoformat(),
                })
                path.rename(recovery / "accepted.partial.json")
                if os.name != "nt":
                    for directory in (recovery, recovery.parent, path.parent):
                        sync_directory(directory)
                continue
            daily._observed_reference(record)
            if (record.get("request") != {"code": code} or len(record.get("rows", [])) != 1
                    or record["rows"][0].get("code") != code):
                raise ValueError("UNIFIED_SCOPED_MASTER_CACHE_INVALID")
            completed[code] = record
    pending = [code for code in requested if code not in completed]
    failures = []
    if pending:
        with data_vendor_session(vendor, root=cache, lease_path=lease):
            for code in pending[:batch_size]:
                evidence = cache / code / "attempts" / uuid4().hex
                try:
                    record = capture_reference(vendor, operation="query_stock_basic",
                                               request={"code": code}, evidence_root=evidence)
                    if len(record["rows"]) != 1 or record["rows"][0].get("code") != code:
                        raise ValueError("UNIFIED_SCOPED_MASTER_SECURITY_MISSING")
                    daily.copy_exact(evidence / "query_stock_basic.json",
                                     cache / code / "accepted.json",
                                     daily.pin(evidence / "query_stock_basic.json"))
                    completed[code] = record
                except Exception as error:
                    failures.append({"code": code, "error_type": type(error).__name__})
                    break
    progress = {"completed": len(completed), "total": len(requested),
                "failed": len(failures), "phase": "SECURITY_METADATA",
                "planned_stock_count": len(stocks),
                "directory_stock_count": service_catalog({"universe_count": len(stocks)},
                                                            legacy)["directory_count"],
                "benchmark_count": 1}
    if failures:
        return None, {"status": "RETRY_REQUIRED", "progress": progress,
                      "error_code": "UNIFIED_SCOPED_MASTER_QUERY_FAILED",
                      "failed_securities": failures}
    if len(completed) != len(requested):
        return None, {"status": "IN_PROGRESS", "progress": progress}
    records = [completed[code] for code in requested]
    result = {
        "source": "BaoStock complete exact-code security queries",
        "request": {}, "rows": [record["rows"][0] for record in records],
        "query_started_at": min(record["query_started_at"] for record in records),
        "observed_at": max(record["observed_at"] for record in records),
        "system_available_at": datetime.now(UTC).isoformat(),
        "historical_available_at": None, "historical_pit_certified": False,
        "sdk_error_code": "0", "body_complete": True, "transport_diagnostics": "",
        "assembly": "ALL_EXPLICIT_UNIFIED_MEMBERS_COMPLETE_INDIVIDUAL_RESPONSES",
        "fragments": [{"code": code,
                       "path": f"metadata/stock-basic/{code}.json",
                       "cache_path": str(cache / code / "accepted.json"),
                       **daily.pin(cache / code / "accepted.json")} for code in requested],
    }
    return result, {"status": "METADATA_COMPLETE", "progress": progress}


def sync_directory(root: Path) -> None:
    descriptor = os.open(root, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def run_step(service_root: Path, target_day: str, batch_size: int, attempt_id: str, *,
             workers: int = 1, writer_lock_path: Path | None = None) -> dict:
    if os.environ.get("LIVE_TRADING_ENABLED", "false").lower() != "false":
        raise ValueError("UNIFIED_SERVICE_LIVE_MUST_REMAIN_FALSE")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", attempt_id) or not 1 <= batch_size <= 100:
        raise ValueError("UNIFIED_SERVICE_BATCH_ARGUMENT_INVALID")
    if type(workers) is not int or workers not in {1, 2, 4}:
        raise ValueError("UNIFIED_SERVICE_WORKER_BOUND")
    if workers != 1 and (writer_lock_path is None or sys.platform != "linux"):
        raise ValueError("UNIFIED_SERVICE_PARALLEL_REQUIRES_LINUX_INHERITED_WRITER")
    service_root = service_root.resolve()
    if workers != 1:
        from scripts.parallel_unified_daily_data import parallel_preflight
        parallel_preflight(service_root, target_day, attempt_id, writer_lock_path)
    config = pool.read_json(service_root / "config.json")
    minimum_free = int(config.get("minimum_free_bytes", 100 * 1024**3))
    if minimum_free < 0 or shutil.disk_usage(service_root).free < minimum_free:
        raise ValueError("UNIFIED_SERVICE_STORAGE_RESERVE")
    root = version_root(service_root, target_day)
    legacy_path = Path(config["legacy_catalogue_path"])
    if pool.file_hash(legacy_path) != config["legacy_catalogue_sha256"]:
        raise ValueError("UNIFIED_SERVICE_LEGACY_SOURCE_CHANGED")
    maximum_attempts = int(config.get("max_attempts_per_symbol", 3))
    if not 1 <= maximum_attempts <= 5:
        raise ValueError("UNIFIED_SERVICE_SYMBOL_RETRY_BOUND")
    lease = Path(config.get("vendor_lease_path", "runtime/data/baostock-session.lock"))
    socket.setdefaulttimeout(30)
    vendor = importlib.import_module("baostock")
    if not root.exists():
        current_path = service_root / "public/current.json"
        if current_path.exists():
            current = pool.read_json(current_path)
            base = Path(current["dataset_root"])
            manifest_pin, accepted_pin = current["manifest_sha256"], current["acceptance_sha256"]
        else:
            base = Path(config["base_dataset_root"])
            manifest_pin = config["base_manifest_sha256"]
            accepted_pin = config["base_acceptance_sha256"]
        base_contract = daily._verify_base(base, manifest_pin, accepted_pin)
        evidence = service_root / "initialization-attempts" / attempt_id
        temporary = service_root / "initializing" / (target_day + "-" + attempt_id)
        if evidence.exists() or temporary.exists():
            raise ValueError("UNIFIED_SERVICE_NEW_INITIALIZATION_REQUIRED")
        master, metadata_progress = scoped_metadata_batch(
            service_root, base, legacy_path, vendor, lease, batch_size
        )
        if master is None:
            return {**metadata_progress, "target_day": target_day,
                    "operation_attempt_id": attempt_id}
        with data_vendor_session(vendor, root=evidence, lease_path=lease):
            calendar = capture_reference(vendor, operation="query_trade_dates", request={
                "start_date": base_contract["start"], "end_date": target_day,
            }, evidence_root=evidence)
        daily.initialize_extension(
            base_root=base, output_root=temporary, legacy_catalogue_path=legacy_path,
            master_record=master, calendar_record=calendar, end=target_day,
            base_manifest_sha256=manifest_pin, base_acceptance_sha256=accepted_pin,
        )
        for fragment in master["fragments"]:
            daily.copy_exact(Path(fragment["cache_path"]), temporary / fragment["path"],
                             {key: fragment[key] for key in ("bytes", "sha256")})
        if os.name != "nt":
            for directory in (temporary / "metadata/stock-basic", temporary / "metadata"):
                sync_directory(directory)
        root.parent.mkdir(parents=True, exist_ok=True)
        # Complete reference metadata appears at the stable version path together.
        # Interrupted temporary roots remain evidence and are never reused.
        sync_metadata(temporary)
        temporary.rename(root)
        if os.name != "nt":
            for directory in (temporary.parent, root.parent, service_root):
                sync_directory(directory)
    daily.validate_extension_membership(root)
    if workers == 1:
        if not (root / "manifest.json").exists() and (root / "candidates").exists():
            allowed = set(pool.read_json(root / "contract.json")["instruments"]) | {"sh.510300"}
            for candidate in (root / "candidates").iterdir():
                if candidate.name not in allowed or candidate.is_symlink() or not candidate.is_dir():
                    raise ValueError("UNIFIED_SERVICE_UNPLANNED_CANDIDATE_PATH")
                daily.recover_incomplete_symbol(root, candidate.name)
        progress = daily.extension_progress(root, maximum_attempts=maximum_attempts)
        if progress["data_end"] != target_day:
            raise ValueError("UNIFIED_SERVICE_VERSION_DATE_CHANGED")
        if progress["status"] == "IN_PROGRESS":
            with data_vendor_session(vendor, root=root, lease_path=lease):
                progress = collect_extension_batch(root, vendor, batch_size=batch_size,
                                                     maximum_attempts=maximum_attempts)
    else:
        from scripts.parallel_unified_daily_data import collect_parallel_batch
        progress = collect_parallel_batch(
            root, lease_path=lease, writer_lock_path=writer_lock_path,
            batch_size=batch_size, maximum_attempts=maximum_attempts,
            workers=workers, attempt_id=attempt_id,
        )
    if progress["status"] == "READY_FOR_SEAL":
        progress = daily.seal_extension(root, maximum_attempts=maximum_attempts)
    progress["catalog"] = service_catalog(progress["catalog"], legacy_path)
    progress["progress"].update({
        "planned_stock_count": progress["catalog"]["universe_count"],
        "directory_stock_count": progress["catalog"]["directory_count"],
        "benchmark_count": 1,
    })
    progress.update({"target_day": target_day, "operation_attempt_id": attempt_id,
                     "observed_at": datetime.now(UTC).isoformat()})
    # Preserve a failed stock's original evidence, and let the scheduler back off
    # before a fresh SDK session rather than repeatedly filling the same batch.
    failures = [row for row in progress.get("batch_attempts", [])
                if row.get("state") != "SUCCEEDED"]
    if failures and progress["status"] != "BLOCKED":
        progress["status"] = "RETRY_REQUIRED"
        progress["error_code"] = failures[-1].get("error_code") or "VENDOR_SYMBOL_ATTEMPT_FAILED"
    return progress


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-root", type=Path, required=True)
    parser.add_argument("--target-day", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--writer-lock-path", type=Path,
                        help="Required inherited Service writer lease path for workers > 1")
    args = parser.parse_args()
    result = run_step(args.service_root, args.target_day, args.batch_size, args.attempt_id,
                      workers=args.workers, writer_lock_path=args.writer_lock_path)
    pool.write_json(args.result, result)
    print(json.dumps({k: result[k] for k in ("status", "target_day", "progress")}, sort_keys=True))


if __name__ == "__main__":
    main()
