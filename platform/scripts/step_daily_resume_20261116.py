"""Reuse full DATA phases with explicit resume entry, guards and continued meter."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

from scripts import run_daily_resume_20261116 as entry
from scripts import step_daily_maintenance_20261115 as previous

BASE_VALIDATE = previous.validate_request


def validate_request(args, plan, pin):
    result = BASE_VALIDATE(args, plan, pin)
    trigger = entry.physical.read(Path(plan["case"]) / "triggers" / (args.target_day + ".json"))
    entry.require(
        trigger["historical_backfill"] == (args.target_day in plan["backlog_days"]),
        "CHILD_TRIGGER_KIND",
    )
    return result


@contextmanager
def adapter():
    old_entry, old_validate = previous.entry, previous.validate_request
    previous.entry, previous.validate_request = entry, validate_request
    try:
        yield
    finally:
        previous.entry, previous.validate_request = old_entry, old_validate


def run(args, plan, pin):
    with adapter():
        return previous.run(args, plan, pin)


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
        print('{"state":"DATA_RESUME_CHILD_FAILED"}', flush=True)
        raise SystemExit(2) from None
