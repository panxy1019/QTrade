"""One native anonymous-login/raw-day probe, confined to an approved new case."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import socket
from datetime import datetime, timedelta
from pathlib import Path

from scripts import recover_unified_daily_health_20261109 as entry


def require_probe_parent(plan, pin):
    entry.validate_plan(plan, pin)
    entry.require(entry.instance_identity() == plan["instance"], "INSTANCE_CHANGED")
    entry.require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED_REQUIRED"
    )
    entry.require(not (entry.CASE / "owner-admitted.json").exists(), "SOURCE_HEALTH_SCOPE_CHANGED")
    started = entry.read(entry.CASE / "owner-started.json")
    window = entry.read(entry.CASE / "pre-admission-window.json")
    request = entry.read(entry.CASE / "source-health/request.json")
    parent = entry.process(started["owner"]["pid"])
    entry.require(
        parent
        and parent["state"] not in ("Z", "X")
        and parent["start"] == started["owner"]["start"]
        and os.getppid() == parent["pid"],
        "PREVIOUS_OWNER_ALIVE",
    )
    entry.require(
        window["plan_sha256"] == request["plan_sha256"] == pin
        and window["maximum_runtime_seconds"] == entry.MAX_SECONDS
        and datetime.fromisoformat(window["deadline_at"])
        == datetime.fromisoformat(window["opened_at"]) + timedelta(seconds=entry.MAX_SECONDS)
        and datetime.fromisoformat(window["opened_at"])
        <= entry.now()
        < datetime.fromisoformat(window["deadline_at"])
        and request["phase"] == "SOURCE_HEALTH"
        and request["target_day"] == entry.TARGET
        and request["timeout_seconds"] == entry.HEALTH_TIMEOUT
        and re.fullmatch(r"[a-f0-9]{32}", request["attempt_id"]) is not None
        and datetime.fromisoformat(window["opened_at"])
        <= datetime.fromisoformat(request["started_at"])
        <= entry.now()
        and request["argv"]
        == [
            pin if value == "@ADMISSION_PLAN_SHA256@" else value
            for value in entry.expected_health_argv()
        ]
        and request["owner"]["pid"] == parent["pid"]
        and request["owner"]["start"] == parent["start"],
        "SOURCE_HEALTH_SCOPE_CHANGED",
    )
    fence = entry.read(entry.FENCE / "owner.json")
    entry.require(
        fence["plan_sha256"] == pin
        and fence["owner"]["pid"] == parent["pid"]
        and fence["owner"]["start"] == parent["start"],
        "FENCE_CHANGED",
    )
    for name in ("unified-daily.lock", "unified-daily-recovery-operator.lock"):
        entry.require(entry.locks(entry.RUNTIME / name) == {parent["pid"]}, "LEASE_NOT_OWNED")
    expected = (entry.RUNTIME / "unified-daily.lock").stat()
    inherited = False
    for fd in Path("/proc/self/fd").iterdir():
        try:
            value = fd.stat()
            inherited |= (value.st_dev, value.st_ino) == (expected.st_dev, expected.st_ino)
        except FileNotFoundError:
            pass
    entry.require(inherited, "LEASE_FD_CHANGED")
    entry.guards(plan)
    entry.compare(plan["data_pins"], "DATA_CAS_CHANGED")
    return request


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)
    root = entry.CASE / "source-health"
    entry.require(args.result == root / "result.json", "SOURCE_HEALTH_SCOPE_CHANGED")
    plan = entry.read(entry.CASE / "plan.json")
    request = require_probe_parent(plan, args.plan_sha256)
    entry.require(
        not (root / "fragments").exists() and not args.result.exists(),
        "SOURCE_HEALTH_ALREADY_STARTED",
    )
    entry.create(
        root / "started.json",
        {
            "owner": entry.identity(),
            "attempt_id": request["attempt_id"],
            "plan_sha256": args.plan_sha256,
        },
    )
    from qtrade.research import dynamic_pool as pool
    from scripts.collect_dynamic_pool import capture_partitioned
    from scripts.extend_dynamic_pool import data_vendor_session

    socket.setdefaulttimeout(30)
    vendor = importlib.import_module("baostock")
    query = {
        "code": "sh.600000",
        "fields": pool.FIELDS,
        "start_date": entry.TARGET,
        "end_date": entry.TARGET,
        "frequency": "d",
        "adjustflag": "3",
    }
    with data_vendor_session(vendor, root=root, lease_path=entry.RUNTIME / "baostock-session.lock"):
        record = capture_partitioned(vendor, query, root=root, basis="raw")
    pool._source_rows(
        record, code="sh.600000", start=entry.TARGET, end=entry.TARGET, adjustflag="3"
    )
    pool.verify_fragments(root, record)
    entry.require(
        len(record["rows"]) == 1 and pool.valid_bar(record["rows"][0]), "SOURCE_HEALTH_FAILED"
    )
    entry.create(root / "source.json", record)
    result = {
        "schema": "qtrade.source-health-result.v1",
        "state": "PASSED_NATIVE_LOGIN_AND_COMPLETE_RAW_DAY",
        "plan_sha256": args.plan_sha256,
        "attempt_id": request["attempt_id"],
        "source_path": "source.json",
        "source_sha256": entry.sha(root / "source.json"),
        "vendor_logins": 1,
        "vendor_queries": 1,
        "formal_experiments_allowed": False,
        "historical_pit_certified": False,
        "live_trading_enabled": False,
        "paper_authority": False,
    }
    entry.create(args.result, result)
    print(
        json.dumps(
            {"state": result["state"], "vendor_queries": 1, "formal_experiments_allowed": False}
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
            json.dumps({"state": "SOURCE_APP_HEALTH_FAILED", "error_type": type(error).__name__}),
            flush=True,
        )
        raise SystemExit(2) from None
