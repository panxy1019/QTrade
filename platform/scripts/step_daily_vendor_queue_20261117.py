"""DATA-only lease queue with a post-grant readiness source timeout."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
import socket
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from scripts import extend_dynamic_pool as extension
from scripts import run_daily_vendor_queue_20261117 as entry
from scripts import step_daily_maintenance_20261115 as previous

BASE_SESSION = extension.data_vendor_session


def check_owner(plan, pin):
    case, root, runtime = (Path(plan[key]) for key in ("case", "service_root", "runtime_root"))
    window = entry.physical.read(case / "window.json")
    owner = entry.physical.read(case / "owner-admitted.json")["owner"]
    entry.require(
        datetime.fromisoformat(window["opened_at"])
        <= entry.now()
        < datetime.fromisoformat(window["deadline_at"])
        <= datetime.fromisoformat(plan["absolute_deadline"]),
        "QUEUE_DEADLINE",
    )
    observed = entry.physical.process(owner["pid"])
    entry.require(
        observed
        and observed["start"] == owner["start"]
        and observed["state"] not in ("Z", "X")
        and os.getppid() == owner["pid"],
        "QUEUE_OWNER",
    )
    entry.require(
        all(entry.physical.locks(runtime / name) == {owner["pid"]} for name in entry.LOCKS[:2]),
        "QUEUE_WRITER",
    )
    fence = entry.physical.read(root / "schedule/exclusive-data-owner/owner.json")
    entry.require(
        fence["owner"] == owner and fence["plan_sha256"] == window["plan_sha256"] == pin,
        "QUEUE_FENCE",
    )
    return owner


def acquire_vendor(handle, *, plan, pin, args, folder, sequence):
    """Wait without SDK calls or debits, preserving the existing absolute bound."""
    import fcntl

    queued_at, began = entry.now(), time.monotonic()
    entry.physical.create(
        folder / "vendor-waits" / f"{sequence:03d}.json",
        {
            "schema": entry.GRANT_SCHEMA,
            "state": "WAITING_VENDOR",
            "plan_sha256": pin,
            "target_day": args.target_day,
            "phase": args.phase,
            "child": entry.physical.identity(),
            "queued_at": queued_at.isoformat(),
            "ordinary_vendor_calls": 0,
        },
    )
    while True:
        owner = check_owner(plan, pin)
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            time.sleep(plan["vendor_queue"]["poll_seconds"])
            continue
        check_owner(plan, pin)
        entry.physical.checked_lease(handle, Path(plan["runtime_root"]) / entry.LOCKS[2])
        granted_at, granted = entry.now(), time.monotonic()
        receipt = {
            "schema": entry.GRANT_SCHEMA,
            "state": "VENDOR_LEASE_GRANTED",
            "plan_sha256": pin,
            "target_day": args.target_day,
            "phase": args.phase,
            "child": entry.physical.identity(),
            "owner": owner,
            "queued_at": queued_at.isoformat(),
            "granted_at": granted_at.isoformat(),
            "granted_monotonic_seconds": granted,
            "queue_elapsed_seconds": granted - began,
            "vendor_calls_before_grant": 0,
        }
        entry.physical.create(folder / "vendor-grants" / f"{sequence:03d}.json", receipt)
        return receipt


def run(args, plan, pin):
    original_entry = previous.entry
    previous.entry = entry
    try:
        case, root, runtime, folder = previous.validate_request(args, plan, pin)
        if args.phase == "AUDIT":
            return previous.run(args, plan, pin)
        policy, policy_pin = entry.policy_for(plan, args.target_day)
        version = root / "versions" / args.target_day
        sdk = importlib.import_module("baostock")
        transport = importlib.import_module("baostock.util.socketutil")
        socket.setdefaulttimeout(30)
        grants = []

        def source_guard():
            check_owner(plan, pin)
            if getattr(transport.send_msg, "_qtrade_wire_meter", False):
                entry.require(
                    entry.physical.locks(runtime / entry.LOCKS[2]) == {os.getpid()}, "SEND_VENDOR"
                )
            if args.phase == "READINESS" and grants:
                entry.require(
                    time.monotonic() - grants[0]["granted_monotonic_seconds"] < 60,
                    "SOURCE_READINESS_DEADLINE",
                )

        def sdk_guard():
            entry.compare(plan["sdk_pins"])

        @contextmanager
        def queued_session(vendor, *, root, lease_path):
            sequence = len(grants) + 1

            def acquire(handle):
                grant = acquire_vendor(
                    handle, plan=plan, pin=pin, args=args, folder=folder, sequence=sequence
                )
                grants.append(grant)
                if args.phase == "READINESS":

                    def expired(*_):
                        raise ValueError("RESUME_SOURCE_READINESS_TIMEOUT")

                    signal.signal(signal.SIGALRM, expired)
                    signal.setitimer(signal.ITIMER_REAL, 60)

            with BASE_SESSION(vendor, root=root, lease_path=lease_path, acquire=acquire):
                yield

        budget = entry.wire.ContinuationWireBudget(
            case / "vendor-budget.json",
            pin,
            plan["predecessor"]["budget_sha256"],
            source_guard,
            sdk_guard,
            total_limit=plan["total_limit"],
        )
        with budget.vendor_context(sdk, transport):
            if args.phase == "READINESS":
                from scripts.collect_dynamic_pool import capture_partitioned

                query = {
                    "code": "sh.600000",
                    "fields": previous.pool.FIELDS,
                    "start_date": args.target_day,
                    "end_date": args.target_day,
                    "frequency": "d",
                    "adjustflag": "3",
                }
                try:
                    with queued_session(sdk, root=folder, lease_path=runtime / entry.LOCKS[2]):
                        record = capture_partitioned(sdk, query, root=folder, basis="raw")
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                previous.pool.verify_fragments(folder, record)
                previous.pool.write_json(folder / "source.json", record)
                return {
                    "state": entry.natural.classify_readiness(record, args.target_day),
                    "target_day": args.target_day,
                    "slot": args.probe_slot,
                    "plan_sha256": pin,
                    "source_sha256": previous.pool.file_hash(folder / "source.json"),
                    "vendor_grant_sha256": entry.physical.sha(folder / "vendor-grants/001.json"),
                    "live_trading_enabled": False,
                    "paper_authority": False,
                }
            previous.previous.attach_policy(version, policy, policy_pin)
            old_original_session, old_extension_session = (
                previous.original.data_vendor_session,
                extension.data_vendor_session,
            )
            previous.original.data_vendor_session = extension.data_vendor_session = queued_session
            try:
                with previous.retired.collector_context(version, policy, policy_pin):
                    result = previous.original.run_step(
                        root, args.target_day, args.batch_size, args.attempt_id
                    )
            finally:
                previous.original.data_vendor_session, extension.data_vendor_session = (
                    old_original_session,
                    old_extension_session,
                )
            previous.previous.attach_policy(version, policy, policy_pin)
            return result
    finally:
        previous.entry = original_entry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--phase", choices=("COLLECT", "AUDIT", "READINESS"), required=True)
    parser.add_argument("--service-root", type=Path, required=True)
    parser.add_argument("--target-day", required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--probe-slot", type=int)
    args = parser.parse_args(argv)
    plan = entry.load(args.plan, args.plan_sha256)
    result = run(args, plan, args.plan_sha256)
    previous.pool.write_json(args.result, result)
    print(
        json.dumps(
            {key: result[key] for key in ("state", "status", "target_day") if key in result}
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            raise
        print(
            json.dumps(
                {"state": "DATA_VENDOR_QUEUE_CHILD_FAILED", "error_type": type(error).__name__}
            ),
            flush=True,
        )
        raise SystemExit(2) from None
