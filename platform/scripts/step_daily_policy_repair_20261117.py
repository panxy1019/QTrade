"""Original DATA phases plus one explicitly bounded policy-source resolution."""

from __future__ import annotations

import argparse
import importlib
import json
from contextlib import contextmanager
from pathlib import Path

from qtrade.research import policy_repair_resolution_20261117 as resolution
from scripts import run_daily_policy_repair_20261117 as entry
from scripts import step_daily_maintenance_20261115 as previous

BASE_RUN_STEP = previous.original.run_step
BASE_VALIDATE = previous.validate_request


def validate_request(args, plan, pin):
    result = BASE_VALIDATE(args, plan, pin)
    trigger = entry.physical.read(Path(plan["case"]) / "triggers" / (args.target_day + ".json"))
    entry.require(
        trigger["historical_backfill"] == (args.target_day in plan["backlog_days"]),
        "CHILD_TRIGGER_KIND",
    )
    return result


def run(args, plan, pin):
    root = Path(plan["service_root"]) / "versions" / args.target_day
    path, policy_pin = entry.policy_for(plan, args.target_day)
    spec = plan["resolution"]

    def assert_admission():
        previous.admitted(plan, pin)
        entry.compare(plan["retained_success_pins"])
        entry.resolution.checked_inputs(root, spec)
        state = entry.physical.read(Path(plan["service_root"]) / "schedule/state.json")
        entry.require(
            state["active_attempt"]["attempt_id"] == args.attempt_id, "REPAIR_ACTIVE_ATTEMPT"
        )

    def run_step(service_root, target_day, batch_size, attempt_id, **kwargs):
        if target_day == resolution.DAY and not (root / resolution.PROOF).exists():
            case = Path(plan["case"]) / "resolution-capture"
            if not (case / "candidate" / resolution.PROOF).exists():
                from scripts.collect_dynamic_pool import capture_partitioned
                from scripts.extend_dynamic_pool import data_vendor_session

                vendor = importlib.import_module("baostock")
                capture_attempt = resolution.begin_capture(
                    root, case, path, policy_pin, spec, assert_admission=assert_admission
                )
                with data_vendor_session(
                    vendor, root=case, lease_path=Path(plan["runtime_root"]) / entry.LOCKS[2]
                ):
                    resolution.capture_candidate(
                        root,
                        case,
                        path,
                        policy_pin,
                        spec,
                        vendor=vendor,
                        capture_partitioned=capture_partitioned,
                        assert_admission=assert_admission,
                        capture_attempt=capture_attempt,
                    )
            resolution.commit(root, case, path, policy_pin, spec, assert_admission=assert_admission)
        return BASE_RUN_STEP(service_root, target_day, batch_size, attempt_id, **kwargs)

    @contextmanager
    def collector(folder, policy_path, selected_pin):
        if args.target_day == resolution.DAY:
            with resolution.collector_context(folder, policy_path, selected_pin, spec):
                yield
        else:
            with resolution.RETIRED_COLLECTOR(folder, policy_path, selected_pin):
                yield

    def verify_version(folder, policy_path, selected_pin):
        if args.target_day == resolution.DAY:
            return resolution.verify_version(folder, policy_path, selected_pin, spec)
        return resolution.RETIRED_VERIFY(folder, policy_path, selected_pin)

    before = (
        previous.entry,
        previous.validate_request,
        previous.original.run_step,
        previous.retired.collector_context,
        previous.retired.verify_version,
    )
    previous.entry, previous.validate_request = entry, validate_request
    previous.original.run_step = run_step
    previous.retired.collector_context, previous.retired.verify_version = collector, verify_version
    try:
        return previous.run(args, plan, pin)
    finally:
        (
            previous.entry,
            previous.validate_request,
            previous.original.run_step,
            previous.retired.collector_context,
            previous.retired.verify_version,
        ) = before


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
                {"state": "DATA_POLICY_REPAIR_CHILD_FAILED", "error_type": type(error).__name__}
            ),
            flush=True,
        )
        raise SystemExit(2) from None
