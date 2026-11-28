"""Explicit same-instance continuation of the quiet P08 policy-defect window."""

from __future__ import annotations

import argparse
import os
import re
import signal
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from qtrade.research import policy_repair_resolution_20261117 as resolution
from scripts import run_daily_resume_20261116 as resume

physical, native, natural, retired, wire = (
    resume.physical,
    resume.native,
    resume.natural,
    resume.retired,
    resume.wire,
)
LOCKS, NATIVE_BOUNDS = resume.LOCKS, resume.NATIVE_BOUNDS
STEP_MODULE = "scripts.step_daily_policy_repair_20261117"
now, compare, policy_for, require = resume.now, resume.compare, resume.policy_for, resume.require
BASE_GUARDS = resume.guards
BASE_CHECKPOINT_CYCLE = resume.checkpoint_cycle


def load(path, pin):
    path = wire.checked_path(path)
    require(wire.is_pin(pin) and physical.sha(path) == pin, "PLAN_PIN")
    plan = physical.read(path)
    case = Path(plan["case"])
    require(
        path == case / "plan.json"
        and plan["schema"] == "qtrade.daily-policy-repair.v1"
        and plan["state"] == "FROZEN",
        "PLAN_SCHEMA",
    )
    require(
        Path(__file__).resolve() == case / "source/scripts/run_daily_policy_repair_20261117.py",
        "SOURCE_ORIGIN",
    )
    require(
        plan["instance"] == plan["predecessor"]["instance"]
        and plan["recovery_kind"] == "QUIET_SAME_INSTANCE_POLICY_REPAIR",
        "REPAIR_SCOPE",
    )
    require(
        plan["authority"]["basis"] == "USER_CONTINUOUS_DATA_SYNC_AND_P08_EXECUTION"
        and plan["authority"]["previous_instance_no_longer_writes"] is True
        and plan["authority"]["fresh_hash_approval_claimed"] is False,
        "AUTHORITY",
    )
    require(
        all(
            plan[key] is False
            for key in (
                "live_trading_enabled",
                "paper_authority",
                "rolling_enabled",
                "research_fit_allowed",
                "automatic_restart",
                "automatic_extension",
            )
        ),
        "SCOPE",
    )
    require(
        plan["target_days"] == ["2026-11-16", "2026-11-17", "2026-11-18"]
        and plan["backlog_days"] == ["2026-11-16"]
        and plan["future_days"] == ["2026-11-17", "2026-11-18"]
        and plan["daily_limit"] == 48000
        and plan["total_limit"] == 144000
        and plan["absolute_deadline"] == "2026-11-19T08:00:00+08:00"
        and 0 < plan["maximum_runtime_seconds"] <= 72 * 3600,
        "BOUNDS",
    )
    require(
        plan["resolution"]["code"] == resolution.CODE
        and plan["resolution"]["target_day"] == resolution.DAY
        and plan["resolution"]["maximum_capture_attempts"] == 3,
        "RESOLUTION_SCOPE",
    )
    return plan


def guards(plan):
    BASE_GUARDS(plan)


def migration_preflight(plan, *, owned=False, vendor_owned=False):
    predecessor = plan["predecessor"]
    compare(predecessor["pins"])
    require(
        physical.instance_identity() == plan["instance"] == predecessor["instance"],
        "INSTANCE_CHANGED",
    )
    terminal = physical.read(Path(predecessor["case"]) / "owner-result.json")
    cleanup = physical.read(Path(predecessor["case"]) / "physical-cleanup.json")
    require(
        terminal["state"] == "RESUME_STOP_REQUESTED"
        and terminal["admitted"] is True
        and terminal["plan_sha256"] == predecessor["plan_sha256"]
        and cleanup["quiet"] is True,
        "PREDECESSOR_NOT_QUIET",
    )
    owner = physical.process(predecessor["owner"]["pid"])
    require(
        not owner
        or owner["start"] != predecessor["owner"]["start"]
        or owner["state"] in ("Z", "X"),
        "PREVIOUS_OWNER_ALIVE",
    )
    require(
        all(not physical.live_process_group(int(group)) for group in cleanup["groups"]),
        "PREDECESSOR_GROUP_ALIVE",
    )
    root, runtime = Path(plan["service_root"]), Path(plan["runtime_root"])
    require(
        not (root / "schedule/exclusive-data-owner").exists()
        and not (root / "schedule/publication.json").exists()
        and physical.read(root / "schedule/state.json")["active_attempt"] is None,
        "UNRESOLVED_STATE",
    )
    require(
        all(
            resume.lease_holders(runtime / name) == ({os.getpid()} if owned else set())
            for name in LOCKS[:2]
        ),
        "WRITER_LEASE_CONFLICT",
    )
    require(
        resume.lease_holders(runtime / LOCKS[2]) == ({os.getpid()} if vendor_owned else set()),
        "VENDOR_LEASE_CONFLICT",
    )
    require(
        physical.sha(Path(predecessor["released_fence_path"])) == predecessor["fence_sha256"],
        "PREDECESSOR_FENCE_CHANGED",
    )
    ledger = wire.read_snapshot(
        Path(predecessor["case"]) / "vendor-budget.json", predecessor["budget_sha256"]
    )
    require(
        ledger["rpc_upper_bound_total"] == plan["capacity_forecast"]["carried_units"] == 110174
        and ledger["stopped"] is False,
        "PRIOR_BUDGET_CHANGED",
    )
    return ledger


def validate_state(plan, state, current, config, observed):
    require(
        observed.tzinfo is not None
        and observed < datetime.fromisoformat(plan["start_not_after"])
        and all(observed < natural.cutoff(day) for day in plan["future_days"]),
        "START_EXPIRED",
    )
    require(
        current["data_end"] == plan["initial_data_end"]
        and current["version_id"] == plan["initial_dataset_id"],
        "INITIAL_CURRENT",
    )
    require(all(config[key] == value for key, value in NATIVE_BOUNDS.items()), "NATIVE_BOUNDS")
    require(
        physical.sha(Path(config["calendar_path"]))
        == config["calendar_sha256"]
        == plan["calendar_sha256"],
        "CALENDAR_PIN",
    )
    require(
        state == plan["retained_state"] and state["active_attempt"] is None,
        "RETAINED_STATE_CHANGED",
    )
    target = state["targets"][resolution.DAY]
    require(
        target.get("blocked") is False
        and target["attempts"] == 390
        and target["failures"] == 2
        and target["failure_events_since_progress_fix"] == 7
        and target["symbol_checkpoint"]["completed"] == 44
        and target["symbol_checkpoint"]["receipts_sha256"] == plan["retained_completed_digest"],
        "RETAINED_COUNTER_CHANGED",
    )
    resolution.checked_inputs(Path(plan["resolution"]["dataset_root"]), plan["resolution"])
    compare(plan["retained_success_pins"])
    require(
        all(
            day not in state["targets"]
            and not (Path(plan["service_root"]) / "versions" / day).exists()
            for day in plan["future_days"]
        ),
        "FUTURE_TARGET_CONFLICT",
    )
    forecast = plan["capacity_forecast"]
    require(
        forecast["carried_units"] + forecast["new_wire_units"] <= plan["total_limit"],
        "DECLARED_CAPACITY",
    )


def install_fence(plan, pin):
    migration_preflight(plan, owned=True, vendor_owned=True)
    case, root = Path(plan["case"]), Path(plan["service_root"])
    predecessor = plan["predecessor"]
    resume.copy_exact(
        Path(predecessor["released_fence_path"]),
        case / "predecessor-fence-owner.json",
        predecessor["fence_sha256"],
    )
    fence = {
        "owner": physical.identity(),
        "plan_sha256": pin,
        "case": str(case),
        "instance": plan["instance"],
        "automatic_stale_eviction": False,
        "predecessor_fence_sha256": predecessor["fence_sha256"],
    }
    path = root / "schedule/exclusive-data-owner"
    path.mkdir(mode=0o700)
    physical.create(path / "owner.json", fence)
    version_policy = (
        Path(plan["resolution"]["dataset_root"]) / "retired-history-forward-policy.json"
    )
    previous_pin = plan["previous_version_policy_sha256"]
    require(physical.sha(version_policy) == previous_pin, "CANONICAL_POLICY_CAS")
    resume.copy_exact(version_policy, case / "previous-version-retired-policy.json", previous_pin)
    policy, new_pin = policy_for(plan, resolution.DAY)
    staged = case / "canonical-policy-replacement.json"
    resume.copy_exact(policy, staged, new_pin)
    require(physical.sha(version_policy) == previous_pin, "CANONICAL_POLICY_CAS")
    staged.replace(version_policy)
    physical.sync_directory(version_policy.parent)
    physical.create(
        case / "canonical-policy-transition.json",
        {
            "path": str(version_policy),
            "previous_sha256": previous_pin,
            "new_sha256": new_pin,
            "previous_bytes_archive": str(case / "previous-version-retired-policy.json"),
            "contract_sha256": plan["resolution"]["references"]["contract.json"]["sha256"],
            "retained_completed_digest": plan["retained_completed_digest"],
            "owner": physical.identity(),
            "plan_sha256": pin,
            "observed_at": now().isoformat(),
        },
    )
    return fence


def checkpoint_cycle(service, plan, pin):
    target = native.next_missing(service.calendar, service.current["data_end"], service.now())
    if target != resolution.DAY:
        return BASE_CHECKPOINT_CYCLE(service, plan, pin)
    path, policy_pin = policy_for(plan, target)
    with resolution.checkpoint_context(service, path, policy_pin, plan["resolution"]):
        return service.cycle()


@contextmanager
def adapter():
    replacements = {
        "guards": guards,
        "migration_preflight": migration_preflight,
        "validate_state": validate_state,
        "install_fence": install_fence,
        "checkpoint_cycle": checkpoint_cycle,
        "STEP_MODULE": STEP_MODULE,
    }
    before = {name: getattr(resume, name) for name in replacements}
    maintenance_module = resume.maintenance.STEP_MODULE
    try:
        for name, value in replacements.items():
            setattr(resume, name, value)
        # resume.commands binds its own STEP_MODULE into the existing process adapter.
        yield
    finally:
        for name, value in before.items():
            setattr(resume, name, value)
        resume.maintenance.STEP_MODULE = maintenance_module


def run(plan, pin, journal):
    with adapter():
        return resume.run(plan, pin, journal)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args(argv)
    with physical.owner_journal(args.plan.resolve().parent) as journal:
        journal.plan_sha256 = args.plan_sha256
        old_alarm = None
        try:
            plan = load(args.plan, args.plan_sha256)
            seconds = min(
                plan["maximum_runtime_seconds"],
                (datetime.fromisoformat(plan["absolute_deadline"]) - now()).total_seconds(),
            )
            require(seconds > 0, "DEADLINE_EXPIRED")

            def expired(*_):
                raise ValueError("RESUME_HARD_DEADLINE")

            old_alarm = signal.signal(signal.SIGALRM, expired)
            signal.setitimer(signal.ITIMER_REAL, seconds)
            run(plan, args.plan_sha256, journal)
        except BaseException as error:
            code = str(error) if isinstance(error, ValueError) else "RESUME_OPERATION_FAILED"
            if re.fullmatch(r"[A-Z_]{1,120}", code) is None:
                code = "RESUME_OPERATION_FAILED"
            physical.create(
                args.plan.parent / "stop-reason.json",
                {
                    "code": code,
                    "error_type": type(error).__name__,
                    "observed_at": now().isoformat(),
                },
            )
            raise
        finally:
            if old_alarm is not None:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old_alarm)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            raise
        print('{"state":"DATA_POLICY_REPAIR_STOPPED_SEE_RECEIPTS"}', flush=True)
        raise SystemExit(2) from None
