"""Explicit child bridge under the admitted native Service writer."""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

from scripts import recover_unified_daily_resolutions_20261109 as entry


def require_admitted_child(plan, pin):
    entry.validate_plan(plan, pin)
    entry.require(entry.instance_identity() == plan["instance"], "INSTANCE_CHANGED")
    entry.require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").strip().lower() == "false",
        "LIVE_DISABLED_REQUIRED",
    )
    admitted = entry.read(entry.CASE / "owner-admitted.json")
    window = entry.read(entry.CASE / "window.json")
    entry.require(
        admitted["plan_sha256"] == window["plan_sha256"] == pin
        and datetime.fromisoformat(window["opened_at"])
        <= entry.now()
        < datetime.fromisoformat(window["deadline_at"])
        and window["maximum_runtime_seconds"] == entry.MAX_SECONDS,
        "BUDGET_EXPIRED",
    )
    owner = entry.process(admitted["owner"]["pid"])
    entry.require(
        owner and owner["start"] == admitted["owner"]["start"] and owner["state"] not in ("Z", "X"),
        "PREVIOUS_OWNER_ALIVE",
    )
    fence = entry.read(entry.FENCE / "owner.json")
    entry.require(
        fence["plan_sha256"] == pin
        and fence["owner"]["pid"] == owner["pid"]
        and fence["owner"]["start"] == owner["start"],
        "FENCE_CHANGED",
    )
    lock = entry.RUNTIME / "unified-daily.lock"
    entry.require(entry.locks(lock) == {owner["pid"]}, "LEASE_NOT_OWNED")
    expected = lock.stat()
    held = False
    for fd in Path("/proc/self/fd").iterdir():
        try:
            stat = fd.stat()
            held |= (stat.st_dev, stat.st_ino) == (expected.st_dev, expected.st_ino)
        except FileNotFoundError:
            pass
    entry.require(held, "LEASE_FD_CHANGED")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--phase", choices=("COLLECT", "AUDIT"), required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--service-root", type=Path, required=True)
    parser.add_argument("--target-day", required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = entry.read(entry.CASE / "plan.json")
    require_admitted_child(plan, args.plan_sha256)
    entry.require(
        args.service_root == entry.D and args.target_day == entry.TARGET, "TARGET_CHANGED"
    )
    entry.require(
        re.fullmatch(r"[a-f0-9]{32}", args.attempt_id) is not None
        and args.result == entry.D / "attempts" / args.attempt_id / "result.json",
        "TARGET_CHANGED",
    )
    request = entry.read(entry.D / "attempts" / args.attempt_id / "request.json")
    active = entry.read(entry.D / "schedule/state.json").get("active_attempt")
    entry.require(
        request == active
        and request["attempt_id"] == args.attempt_id
        and request["target_day"] == entry.TARGET
        and request["phase"] == args.phase
        and request["timeout_seconds"] == (600 if args.phase == "COLLECT" else 3600),
        "ORIGINAL_STATE_CHANGED",
    )
    entry.guards(plan)
    from qtrade.research import dynamic_pool as pool
    from qtrade.research import saved_daily_resolution_20261109 as repair

    policy = entry.D / "versions" / entry.TARGET / "saved-source-resolution-policy.json"
    pin = plan["resolution_policy_sha256"]
    entry.require(entry.sha(policy) == pin, "APPROVED_POLICY_CHANGED")
    if args.phase == "AUDIT":
        root = entry.D / "versions" / entry.TARGET
        manifest = entry.read(root / "manifest.json")
        entry.require(
            manifest["files"].get(policy.name) == repair.daily.pin(policy),
            "APPROVED_POLICY_CHANGED",
        )
        result = repair.audit_version(entry.D, args.target_day, args.attempt_id, policy, pin)
    else:
        entry.require(args.batch_size == 20, "ORIGINAL_BUDGET_CHANGED")
        result = repair.collect_step(
            entry.D, args.target_day, args.batch_size, args.attempt_id, policy, pin
        )
    pool.write_json(args.result, result)
    print(
        json.dumps({k: result[k] for k in ("status", "target_day", "progress") if k in result}),
        flush=True,
    )


if __name__ == "__main__":
    main()
