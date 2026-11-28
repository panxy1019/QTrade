"""Thin DATA child adapter for the accepted post-grant vendor queue."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace

from qtrade.research import continuous_daily_data_20261117 as continuous
from scripts import run_continuous_daily_data_20261117 as entry
from scripts import step_daily_vendor_queue_20261117 as queued


def check_owner(plan, pin):
    case, root, runtime = (Path(plan[key]) for key in ("case", "service_root", "runtime_root"))
    window = entry.physical.read(case / "window.json")
    admission = entry.physical.read(case / "owner-admitted.json")
    owner = admission["owner"]
    entry.require(window["run_until"] == "OPERATOR_STOP"
                  and window["plan_sha256"] == admission["plan_sha256"] == pin
                  and window["owner"] == owner
                  and datetime.fromisoformat(window["opened_at"]) <= entry.now()
                  and not entry.operator_stopped(plan), "CHILD_LIFECYCLE")
    observed = entry.physical.process(owner["pid"])
    entry.require(observed and observed["start"] == owner["start"]
                  and observed["state"] not in ("Z", "X") and os.getppid() == owner["pid"],
                  "CHILD_PARENT")
    supervisor = entry.physical.read(Path(plan["base_case"]) / "supervisor.json")
    entry.require(window["supervisor"] == supervisor["owner"], "CHILD_SUPERVISOR_CHANGED")
    supervisor_process = entry.physical.process(supervisor["owner"]["pid"])
    entry.require(supervisor_process and supervisor_process["start"] == supervisor["owner"]["start"]
                  and supervisor_process["state"] not in ("Z", "X"), "CHILD_SUPERVISOR_LOST")
    entry.require(all(entry.physical.locks(runtime / name) == {owner["pid"]}
                      for name in entry.LOCKS[:2]), "CHILD_WRITER")
    fence = entry.physical.read(root / "schedule/exclusive-data-owner/owner.json")
    entry.require(fence["owner"] == owner and fence["plan_sha256"] == pin
                  and fence["case"] == str(case), "CHILD_FENCE")
    return owner


def validate_request(args, plan, pin):
    entry.guards({**plan, "case": plan["base_case"]})
    check_owner(plan, pin)
    case, root, runtime = (Path(plan[key]) for key in ("case", "service_root", "runtime_root"))
    entry.require(args.service_root == root and args.batch_size == 20, "CHILD_SCOPE")
    entry.policy_for(plan, args.target_day)
    trigger = entry.physical.read(Path(plan["base_case"]) / "triggers" / (args.target_day + ".json"))
    entry.require(trigger["passed"] is True and trigger["plan_sha256"] == pin
                  and trigger["target_day"] == args.target_day, "CHILD_TRIGGER")
    expected = (runtime / entry.LOCKS[0]).stat()
    inherited = False
    for path in Path("/proc/self/fd").iterdir():
        try:
            actual = path.stat()
            inherited |= (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino)
        except FileNotFoundError:
            pass
    entry.require(inherited, "CHILD_INHERITED_WRITER")
    if args.phase == "READINESS":
        entry.require(type(args.probe_slot) is int and args.probe_slot >= 0, "READINESS_SLOT")
        folder = case / "readiness" / args.target_day / f"{args.probe_slot:06d}"
        entry.require(args.attempt_id == f"readiness-{args.target_day}-{args.probe_slot}", "READINESS_ID")
    else:
        active = entry.physical.read(root / "schedule/state.json")["active_attempt"]
        entry.require(active and active["attempt_id"] == args.attempt_id
                      and active["target_day"] == args.target_day and active["phase"] == args.phase,
                      "CHILD_ACTIVE_ATTEMPT")
        folder = root / "attempts" / args.attempt_id
        entry.require(entry.physical.read(folder / "request.json") == active
                      and active["timeout_seconds"] == (3600 if args.phase == "AUDIT" else 600),
                      "CHILD_REQUEST")
    entry.require(args.result == folder / "result.json" and folder.is_dir()
                  and not args.result.exists(), "CHILD_RESULT_PATH")
    return case, root, runtime, folder


@contextmanager
def adapter(plan):
    """The imported 420 queue source stays intact in this child process."""
    previous_entry, previous_owner = queued.entry, queued.check_owner
    previous_validation = queued.previous.validate_request

    def budget(path, *args, **kwargs):
        expected = Path(plan["case"]) / "vendor-budget.json"
        entry.require(Path(path) == expected, "CHILD_BUDGET_PATH")
        return continuous.ContinuousWireBudget(
            Path(plan["base_case"]) / "vendor-budget.json", *args, **kwargs)

    namespace = SimpleNamespace(**{**vars(entry), "wire": SimpleNamespace(ContinuationWireBudget=budget)})
    queued.entry, queued.check_owner = namespace, check_owner
    queued.previous.validate_request = validate_request
    try:
        yield
    finally:
        queued.entry, queued.check_owner = previous_entry, previous_owner
        queued.previous.validate_request = previous_validation


def run(args, plan, pin):
    with adapter(plan):
        return queued.run(args, plan, pin)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--phase", choices=("COLLECT", "AUDIT", "READINESS"), required=True)
    parser.add_argument("--service-root", type=Path, required=True)
    parser.add_argument("--target-day", required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--probe-slot", type=int)
    args = parser.parse_args(argv)
    plan = entry.session_plan(entry.load(args.plan, args.plan_sha256), args.session)
    result = run(args, plan, args.plan_sha256)
    queued.previous.pool.write_json(args.result, result)
    print(json.dumps({key: result[key] for key in ("state", "status", "target_day") if key in result}), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
