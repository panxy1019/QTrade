"""Collect an independent immutable retrospective pool; never touch old owners."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import os
import socket
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qtrade.research import dynamic_pool as pool
from scripts.collect_pit_evidence import rows
from scripts.vendor_session import baostock_session


def _now() -> str:
    return datetime.now(UTC).isoformat()


class RecordedResult:
    """Retain SDK-returned rows even when the reused consumer later raises."""

    def __init__(self, result: Any, observed: list[Any]):
        self.result, self.observed = result, observed

    def __getattr__(self, name: str) -> Any:
        return getattr(self.result, name)

    def get_row_data(self) -> Any:
        value = self.result.get_row_data()
        self.observed.append(value)
        return value


@contextlib.contextmanager
def session(vendor: Any, *, root: Path | None = None) -> Any:
    """Use the shared vendor lease, never launch another old collector."""
    for retry in range(3):
        with baostock_session():
            started, diagnostics = _now(), io.StringIO()
            with contextlib.redirect_stdout(diagnostics):
                result = vendor.login()
            if root is not None:
                pool.write_json(
                    root / "session-attempts" / (uuid.uuid4().hex + ".json"),
                    {
                        "operation": "ANONYMOUS_VENDOR_LOGIN",
                        "started_at": started,
                        "observed_at": _now(),
                        "sdk_error_code": result.error_code,
                        "transport_diagnostics": diagnostics.getvalue(),
                        "state": "SUCCEEDED" if result.error_code == "0" else "FAILED",
                    },
                )
            if result.error_code == "0":
                try:
                    yield
                finally:
                    with contextlib.redirect_stdout(io.StringIO()):
                        vendor.logout()
                return
        # Release the shared lease during a transient anonymous-login retry.
        if retry < 2:
            time.sleep(3 * (retry + 1))
    raise ValueError("DYNAMIC_POOL_ANONYMOUS_VENDOR_LOGIN_FAILED")


def capture(vendor: Any, request: dict[str, str], *, root: Path) -> dict[str, Any]:
    attempt_id = uuid.uuid4().hex
    started = _now()
    pool.write_json(
        root / "attempts" / (attempt_id + ".request.json"),
        {"attempt_id": attempt_id, "request": request, "started_at": started},
    )
    diagnostics, observed, response = io.StringIO(), [], None
    try:
        with contextlib.redirect_stdout(diagnostics):
            response = vendor.query_history_k_data_plus(**request)
            # Save partial raw values independently from the consumer's return.
            partial_rows: list[Any] = []
            observed = rows(RecordedResult(response, partial_rows))
        # The installed SDK returns False on a failed pagination socket read while
        # retaining error_code=0. A full terminal page is therefore incomplete.
        terminal_rows = len(response.data)
        if diagnostics.getvalue() or terminal_rows == int(response.per_page_count):
            raise ValueError("DYNAMIC_POOL_VENDOR_TERMINAL_PAGE_INCOMPLETE")
        payload = {
            "schema_version": "qtrade.dynamic-pool-source.v1",
            "attempt_id": attempt_id,
            "source": "BaoStock query_history_k_data_plus",
            "request": request,
            "fields": response.fields,
            "rows": observed,
            "sdk_error_code": "0",
            "query_started_at": started,
            "observed_at": _now(),
            "system_available_at": _now(),
            "historical_available_at": None,
            "historical_pit_certified": False,
            "raw_transport_bytes_captured": False,
            "body_complete": True,
            "sdk_terminal_page_rows": terminal_rows,
            "sdk_page_size": int(response.per_page_count),
            "transport_diagnostics": diagnostics.getvalue(),
        }
        pool._source_rows(
            payload,
            code=request["code"],
            start=request["start_date"],
            end=request["end_date"],
            adjustflag=request["adjustflag"],
        )
        pool.write_json(
            root / "attempts" / (attempt_id + ".receipt.json"),
            {
                "attempt_id": attempt_id,
                "state": "SUCCEEDED",
                "request": request,
                "rows": len(observed),
                "source_content_sha256": pool.digest(payload),
                "finished_at": _now(),
            },
        )
        return payload
    except Exception as error:
        # Error strings from network libraries may contain URLs or credentials.
        # Store type and numeric vendor code only, with the exact public request.
        pool.write_json(
            root / "attempts" / (attempt_id + ".capture.json"),
            {
                "attempt_id": attempt_id,
                "request": request,
                "rows": observed if observed else locals().get("partial_rows", []),
                "sdk_error_code": getattr(response, "error_code", None),
                "body_complete": False,
                "transport_diagnostics": diagnostics.getvalue(),
                "observed_at": _now(),
            },
        )
        pool.write_json(
            root / "attempts" / (attempt_id + ".receipt.json"),
            {
                "attempt_id": attempt_id,
                "state": "FAILED",
                "request": request,
                "error_type": type(error).__name__,
                "vendor_code": getattr(error, "vendor_code", None),
                "finished_at": _now(),
            },
        )
        raise


def yearly_requests(request: dict[str, str]) -> list[dict[str, str]]:
    start_year, end_year = int(request["start_date"][:4]), int(request["end_date"][:4])
    result = []
    for year in range(start_year, end_year + 1):
        result.append(
            {
                **request,
                "start_date": max(request["start_date"], f"{year}-01-01"),
                "end_date": min(request["end_date"], f"{year}-12-31"),
            }
        )
    return result


def capture_partitioned(
    vendor: Any, request: dict[str, str], *, root: Path, basis: str
) -> dict[str, Any]:
    """Annual pages avoid the SDK's transport-ambiguous 1000-row pagination."""
    captures, references = [], []
    for part in yearly_requests(request):
        year = part["start_date"][:4]
        path = root / "fragments" / request["code"] / basis / (year + ".json")
        if path.exists():
            record = pool.read_json(path)
            pool._source_rows(
                record,
                code=part["code"],
                start=part["start_date"],
                end=part["end_date"],
                adjustflag=part["adjustflag"],
            )
        else:
            record = capture(vendor, part, root=root)
            pool.write_json(path, record)
        captures.append(record)
        references.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": pool.file_hash(path),
                "bytes": path.stat().st_size,
                "start": part["start_date"],
                "end": part["end_date"],
                "observed_at": record["observed_at"],
                "body_complete": record["body_complete"],
            }
        )
    combined = {
        "schema_version": "qtrade.dynamic-pool-source.v1",
        "source": "BaoStock successful annual fragments",
        "request": request,
        "fields": pool.FIELDS.split(","),
        "rows": [row for capture in captures for row in capture["rows"]],
        "query_started_at": min(c["query_started_at"] for c in captures),
        "observed_at": max(c["observed_at"] for c in captures),
        "system_available_at": _now(),
        "historical_available_at": None,
        "historical_pit_certified": False,
        "sdk_error_code": "0",
        "body_complete": True,
        "raw_transport_bytes_captured": False,
        "fragments": references,
        "assembly": "CONCATENATE_ALL_REQUESTED_ANNUAL_FRAGMENTS_NO_PRICE_FILL",
    }
    pool._source_rows(
        combined,
        code=request["code"],
        start=request["start_date"],
        end=request["end_date"],
        adjustflag=request["adjustflag"],
    )
    return combined


def initialize(root: Path, vendor: Any, *, start: str, end: str, count: int) -> dict[str, Any]:
    if (root / "contract.json").exists():
        existing = pool.read_json(root / "contract.json")
        if (existing["start"], existing["end"], existing["target_instruments"]) != (
            start,
            end,
            count,
        ):
            raise ValueError("DYNAMIC_POOL_EXISTING_SCOPE_MISMATCH")
        return dict(existing)
    with session(vendor, root=root):
        started = _now()
        master_rows = rows(vendor.query_stock_basic())
        master: dict[str, Any] = {
            "source": "BaoStock query_stock_basic",
            "request": {},
            "rows": master_rows,
            "query_started_at": started,
            "observed_at": _now(),
            "historical_available_at": None,
            "historical_pit_certified": False,
        }
        started = _now()
        calendar_rows = rows(vendor.query_trade_dates(start_date=start, end_date=end))
        calendar = {
            "source": "BaoStock query_trade_dates",
            "request": {"start_date": start, "end_date": end},
            "rows": calendar_rows,
            "query_started_at": started,
            "observed_at": _now(),
            "historical_available_at": None,
            "historical_pit_certified": False,
        }
    instruments, stats = pool.select_universe(master_rows, start=start, end=end, count=count)
    sessions = [row["calendar_date"] for row in calendar_rows if row["is_trading_day"] == "1"]
    pool.write_json(root / "master.json", master)
    pool.write_json(root / "calendar.json", calendar)
    pool.write_json(
        root / "universe.json",
        {
            "instruments": instruments,
            "selection_counts": stats,
            "selection_before_history_fetch": True,
        },
    )
    contract = pool.build_contract(
        master_sha256=pool.file_hash(root / "master.json"),
        calendar_sha256=pool.file_hash(root / "calendar.json"),
        instruments=instruments,
        sessions=sessions,
        start=start,
        end=end,
    )
    pool.write_json(root / "contract.json", contract)
    print(
        json.dumps(
            {
                "stage": "INITIALIZED",
                "dataset_id": contract["dataset_id"],
                "sessions": len(sessions),
                "first": sessions[0],
                "last": sessions[-1],
                "selection_counts": stats,
            }
        ),
        flush=True,
    )
    return contract


def collect_batch(
    root: Path,
    vendor: Any,
    *,
    maximum: int,
    include_benchmark: bool = True,
    retry_failed: bool = True,
    exclude_codes: set[str] | None = None,
) -> dict[str, Any]:
    if (root / "manifest.json").exists():
        raise ValueError("DYNAMIC_POOL_SEALED_ROOT_IMMUTABLE")
    contract = pool.read_json(root / "contract.json")
    instruments = (["sh.510300"] if include_benchmark else []) + contract["instruments"]
    pending = [
        code
        for code in instruments
        if not all((root / "raw" / code / (basis + ".json")).exists() for basis in ["raw", "hfq"])
    ]
    if exclude_codes:
        pending = [code for code in pending if code not in exclude_codes]
    if not retry_failed:
        failed_codes = {
            pool.read_json(p)["request"]["code"]
            for p in (root / "attempts").glob("*.receipt.json")
            if pool.read_json(p).get("state") == "FAILED"
        }
        pending = [code for code in pending if code not in failed_codes]
    selected = pending[:maximum]
    successes, failures = [], []
    if selected:
        with session(vendor, root=root):
            for code in selected:
                ok = True
                for basis, adjustflag in [("raw", "3"), ("hfq", "1")]:
                    target = root / "raw" / code / (basis + ".json")
                    if target.exists():
                        continue
                    request = {
                        "code": code,
                        "fields": pool.FIELDS,
                        "start_date": contract["start"],
                        "end_date": contract["end"],
                        "frequency": "d",
                        "adjustflag": adjustflag,
                    }
                    try:
                        payload = capture_partitioned(vendor, request, root=root, basis=basis)
                        # Validate returned identity/dates before accepting the new file.
                        pool._source_rows(
                            payload,
                            code=code,
                            start=contract["start"],
                            end=contract["end"],
                            adjustflag=adjustflag,
                        )
                        pool.write_json(target, payload)
                    except Exception as error:
                        ok = False
                        failures.append(
                            {"code": code, "basis": basis, "error_type": type(error).__name__}
                        )
                        # A transport failure poisons the SDK's process-global socket.
                        with contextlib.redirect_stdout(io.StringIO()):
                            vendor.logout()
                            login = vendor.login()
                        if login.error_code != "0":
                            raise ValueError("DYNAMIC_POOL_VENDOR_RELOGIN_FAILED") from None
                        break
                if ok:
                    successes.append(code)
                    if code in contract["instruments"]:
                        pool.materialize_symbol(root, code)
                    elif code == "sh.510300":
                        pool.materialize_benchmark(root)
                progress = {
                    "schema_version": "qtrade.dynamic-pool-progress.v1",
                    "dataset_id": contract["dataset_id"],
                    "observed_at": _now(),
                    "expected_instruments": len(contract["instruments"]),
                    "raw_files": sum(
                        (root / "raw" / c / "raw.json").exists() for c in contract["instruments"]
                    ),
                    "hfq_files": sum(
                        (root / "raw" / c / "hfq.json").exists() for c in contract["instruments"]
                    ),
                    "daily_files": len(list((root / "daily").glob("*.parquet"))),
                    "last_code": code,
                    "batch_failures": failures,
                    "coverage_is_file_count_not_certified_history": True,
                    "formal_experiments_allowed": False,
                }
                pool.write_json(root / "progress.json", progress, immutable=False)
                print(
                    json.dumps(
                        {
                            "stage": "COLLECTING",
                            "code": code,
                            "ok": ok,
                            "raw_files": progress["raw_files"],
                            "hfq_files": progress["hfq_files"],
                        }
                    ),
                    flush=True,
                )
    return {
        "requested": len(selected),
        "succeeded": successes,
        "failures": failures,
        "remaining_before_batch": len(pending),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--start", default="2016-10-24")
    parser.add_argument("--end", default="2026-10-29")
    parser.add_argument("--count", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument(
        "--mode", choices=["init", "collect", "materialize", "seal"], default="collect"
    )
    parser.add_argument("--skip-failed", action="store_true")
    args = parser.parse_args()
    if (
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() != "false"
        or args.batch_size < 1
        or args.batches < 1
    ):
        raise ValueError("DYNAMIC_POOL_AUTHORITY_OR_ARGUMENT_INVALID")
    args.root.mkdir(parents=True, exist_ok=True)
    if args.mode == "seal":
        print(json.dumps(pool.seal_manifest(args.root)["coverage"]))
        return
    if args.mode == "materialize":
        for code in pool.read_json(args.root / "contract.json")["instruments"]:
            pool.materialize_symbol(args.root, code)
        return
    socket.setdefaulttimeout(30)
    vendor = importlib.import_module("baostock")
    initialize(args.root, vendor, start=args.start, end=args.end, count=args.count)
    if args.mode == "init":
        return
    failed_in_pass: set[str] = set()
    for _ in range(args.batches):
        outcome = collect_batch(
            args.root,
            vendor,
            maximum=args.batch_size,
            retry_failed=not args.skip_failed,
            exclude_codes=failed_in_pass,
        )
        failed_in_pass.update(item["code"] for item in outcome["failures"])
        print(json.dumps({"stage": "BATCH_COMPLETE", **outcome}), flush=True)
        if not outcome["requested"]:
            break
        # Yield the vendor lease between batches so original collectors can run.
        time.sleep(1)
    if failed_in_pass:
        print(
            json.dumps(
                {
                    "stage": "PASS_PARTIAL",
                    "failed_codes": sorted(failed_in_pass),
                    "retry": "EXPLICIT_NEW_PASS_REQUIRED_NO_REPEAT_WITHIN_PASS",
                }
            ),
            flush=True,
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
