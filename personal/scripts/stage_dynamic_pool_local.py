"""Stage actual annual vendor responses locally; no cluster, model or account work."""
from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata
import io
import json
import os
import socket
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.research import dynamic_pool as pool
from scripts import collect_dynamic_pool as collector
from scripts.collect_pit_evidence import VendorQueryError


def now() -> str:
    return datetime.now(UTC).isoformat()


@contextlib.contextmanager
def local_vendor_lease(path: Path) -> Iterator[None]:
    """One local downloader; the Linux cluster lease and collector stay unchanged."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


def retain_reference(source: Path, target: Path, expected: str) -> None:
    if pool.file_hash(source) != expected:
        raise ValueError("LOCAL_STAGE_REFERENCE_PIN_MISMATCH")
    if target.exists():
        if pool.file_hash(target) != expected:
            raise ValueError("LOCAL_STAGE_EXISTING_REFERENCE_MISMATCH")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(source.read_bytes())
        stream.flush()
        os.fsync(stream.fileno())


def request_window_wait(
    timestamps: deque[float], needed: int, current: float, *, limit: int = 47000,
) -> float:
    """Conservative rolling24h headroom, independent of vendor midnight timezone."""
    if not 0 <= needed <= limit:
        raise ValueError("LOCAL_STAGE_REQUEST_RESERVATION_INVALID")
    while timestamps and timestamps[0] <= current - 86400:
        timestamps.popleft()
    excess = len(timestamps) + needed - limit
    return max(0.0, timestamps[excess - 1] + 86400 - current) if excess > 0 else 0.0


def verified_pairs(payload: Path, candidates: list[str], contract: Any) -> set[str]:
    """An existing filename alone cannot certify a completed cached response."""
    existing = set()
    for code in candidates:
        paths = [payload / "raw" / code / (basis + ".json") for basis in ("raw", "hfq")]
        if not all(path.is_file() for path in paths):
            continue
        for path, flag in zip(paths, ("3", "1"), strict=True):
            value = pool.read_json(path)
            pool._source_rows(value, code=code, start=contract["start"],
                              end=contract["end"], adjustflag=flag)
            pool.verify_fragments(payload, value)
        existing.add(code)
    return existing


class CountedHistoryClient:
    """Count real SDK calls; responses and the original capture logic are unchanged."""
    def __init__(self, vendor: Any, timestamps: deque[float]) -> None:
        self.vendor, self.timestamps = vendor, timestamps

    def query_history_k_data_plus(self, **request: str) -> Any:
        self.timestamps.append(time.time())
        return self.vendor.query_history_k_data_plus(**request)


class LocalSessions:
    def __init__(self, vendor: Any, run: Path, report: Callable[..., None],
                 timestamps: deque[float] | None = None) -> None:
        self.vendor, self.run, self.report = vendor, run, report
        self.timestamps = timestamps if timestamps is not None else deque()
        self.active, self.logins = False, 0

    def close(self) -> None:
        if self.active:
            self.active = False
            self.timestamps.append(time.time())
            pool.write_json(self.run / "logouts" / f"{self.logins:04d}.json",
                            {"started_at": now(), "operation": "ANONYMOUS_LOGOUT"})
            with contextlib.redirect_stdout(io.StringIO()):
                self.vendor.logout()

    def open(self) -> None:
        self.close()
        self.logins += 1
        diagnostic, started = io.StringIO(), now()
        self.timestamps.append(time.time())
        with contextlib.redirect_stdout(diagnostic):
            login = self.vendor.login()
        pool.write_json(self.run / "logins" / f"{self.logins:04d}.json", {
            "started_at": started, "observed_at": now(),
            "sdk_error_code": login.error_code,
            "diagnostics": diagnostic.getvalue(), "anonymous": True,
        })
        if login.error_code != "0":
            self.report("LOGIN_FAILED_STAGING_PRESERVED", vendor_code=login.error_code)
            raise VendorQueryError(login.error_code)
        self.active = True


def stage(args: Any) -> None:
    if os.environ.get("LIVE_TRADING_ENABLED", "false").lower() != "false":
        raise ValueError("LOCAL_STAGE_LIVE_MUST_REMAIN_FALSE")
    contract = pool.read_json(args.contract)
    if (
        pool.file_hash(args.contract) != args.contract_sha256
        or contract["target_instruments"] != 4000
        or len(set(contract["instruments"])) != 4000
        or args.max_symbols < 1
    ):
        raise ValueError("LOCAL_STAGE_SCOPE_OR_PIN_INVALID")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    retain_reference(args.contract, root / "reference/contract.json", args.contract_sha256)
    run = root / "runs" / uuid4().hex
    run.mkdir(parents=True)
    vendor = importlib.import_module("baostock")
    sdk_version = importlib.metadata.version("baostock")
    if sdk_version != "0.9.3":
        raise ValueError("LOCAL_STAGE_REQUIRES_ORIGINAL_SDK_093")
    payload = root / "payload"
    # Reverse fetch priority, identical frozen set: cluster already fetched much
    # of the front. No stock is selected by its history, completeness or return.
    candidates = list(reversed(contract["instruments"]))
    if args.benchmark:
        candidates.insert(0, "sh.510300")
    existing = verified_pairs(payload, candidates, contract)
    call_files = [*(payload / "attempts").glob("*.request.json"),
                  *(root / "runs").glob("*/login.json"),
                  *(root / "runs").glob("*/logins/*.json"),
                  *(root / "runs").glob("*/logouts/*.json")]
    timestamps = deque(sorted(
        datetime.fromisoformat(pool.read_json(path)["started_at"]).timestamp()
        for path in call_files
    ))
    client = CountedHistoryClient(vendor, timestamps)
    pending = [code for code in candidates if code not in existing][:args.max_symbols]
    progress: dict[str, Any] = {
        "state": "STARTING", "run_id": run.name, "observed_at": now(),
        "baseline_dataset_id": contract["dataset_id"],
        "baseline_contract_sha256": args.contract_sha256,
        "candidate_stock_count": 4000, "selected_this_pass": len(pending),
        "completed_stock_pairs": len(existing - {"sh.510300"}),
        "benchmark_pair_complete": "sh.510300" in existing,
        "start": contract["start"], "end": contract["end"],
        "formal_experiments_allowed": False, "cluster_contacted": False,
        "automatic_upload": False, "historical_pit_certified": False,
    }
    pool.write_json(run / "request.json", {**progress, "codes": pending,
        "sdk_version": sdk_version, "sdk_protocol_version": vendor.__version__,
        "collector_sha256": pool.file_hash(Path(collector.__file__)),
        "driver_sha256": pool.file_hash(Path(__file__)),
        "rolling24h_vendor_call_limit": 47000, "session_stock_limit": 25,
        "maximum_attempts_per_basis": 3,
        "assembly": "ORIGINAL_ANNUAL_CAPTURE_NO_FILL"})

    def report(state: str, **details: Any) -> None:
        progress.update(state=state, observed_at=now(), **details)
        pool.write_json(root / "progress.json", progress, immutable=False)
        print(json.dumps(progress, sort_keys=True), flush=True)

    try:
        socket.setdefaulttimeout(30)
        with local_vendor_lease(root.parent / "baostock-local-session.lock"):
            sessions = LocalSessions(vendor, run, report, timestamps)
            try:
                for index, code in enumerate(pending):
                    if index % 25 == 0:
                        sessions.close()
                    for basis, flag in (("raw", "3"), ("hfq", "1")):
                        target = payload / "raw" / code / (basis + ".json")
                        if target.exists():
                            value = pool.read_json(target)
                            pool._source_rows(value, code=code, start=contract["start"],
                                              end=contract["end"], adjustflag=flag)
                            pool.verify_fragments(payload, value)
                            continue
                        request = {"code": code, "fields": pool.FIELDS,
                            "start_date": contract["start"], "end_date": contract["end"],
                            "frequency": "d", "adjustflag": flag}
                        for attempt in range(3):
                            needed = sum(
                                not (payload / "fragments" / code / basis
                                     / (part["start_date"][:4] + ".json")).exists()
                                for part in collector.yearly_requests(request)
                            )
                            if needed:
                                while wait := request_window_wait(
                                    timestamps, needed + 2, time.time()
                                ):
                                    sessions.close()
                                    report("WAIT_VENDOR_REQUEST_WINDOW", current_code=code,
                                        current_basis=basis, wait_seconds=wait,
                                        rolling24h_vendor_calls=len(timestamps))
                                    time.sleep(min(wait, 60))
                            report("DOWNLOADING", current_code=code, current_basis=basis,
                                   basis_attempt=attempt + 1, vendor_code=None)
                            try:
                                if needed and not sessions.active:
                                    sessions.open()
                                value = collector.capture_partitioned(
                                    client, request, root=payload, basis=basis
                                )
                                break
                            except Exception as error:
                                transient = (
                                    getattr(error, "vendor_code", None) == "10002007"
                                    or isinstance(error, TimeoutError)
                                    or str(error) == "DYNAMIC_POOL_VENDOR_TERMINAL_PAGE_INCOMPLETE"
                                )
                                if not transient or attempt == 2:
                                    raise
                                sessions.close()
                                report("RETRYING_TRANSIENT_HISTORY", current_code=code,
                                    current_basis=basis, failed_attempt=attempt + 1,
                                    vendor_code=getattr(error, "vendor_code", None))
                                time.sleep(30 * (attempt + 1))
                        pool.verify_fragments(payload, value)
                        pool.write_json(target, value)
                    existing.add(code)
                    report("DOWNLOADING", last_code=code,
                        completed_stock_pairs=len(existing - {"sh.510300"}),
                        benchmark_pair_complete="sh.510300" in existing)
                    time.sleep(1)
            finally:
                sessions.close()
        report("PASS_COMPLETE_STAGING_ONLY",
               remaining_stock_pairs=4000 - len(existing - {"sh.510300"}))
        pool.write_json(run / "terminal.json", progress)
    except Exception as error:
        report("FAILED_STAGING_PRESERVED", error_class=type(error).__name__,
               vendor_code=getattr(error, "vendor_code", None))
        pool.write_json(run / "terminal.json", progress)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--max-symbols", type=int, required=True)
    parser.add_argument("--benchmark", action="store_true")
    stage(parser.parse_args())


if __name__ == "__main__":
    main()
