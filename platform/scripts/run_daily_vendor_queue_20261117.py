"""Qualified-Nov16 handoff and finite queued DATA work for Nov17/18."""

from __future__ import annotations

import argparse
import math
import os
import re
import signal
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from qtrade.research import research_dataset_acceptance as acceptance
from scripts import run_daily_resume_20261116 as resume

physical, native, natural, retired, wire = (
    resume.physical,
    resume.native,
    resume.natural,
    resume.retired,
    resume.wire,
)
LOCKS, NATIVE_BOUNDS = resume.LOCKS, resume.NATIVE_BOUNDS
STEP_MODULE = "scripts.step_daily_vendor_queue_20261117"
GRANT_SCHEMA = "qtrade.data-vendor-queue-grant.v1"
COMPLETED = "TWO_QUEUED_NATURAL_SESSIONS_QUALIFIED_PUBLISHED"
QUEUE_CONTRACT = {
    "poll_seconds": 0.25,
    "readiness_source_seconds": 60,
    "collect_total_seconds": 600,
    "wait_deadline": "EXISTING_ABSOLUTE_WINDOW_DEADLINE",
}
now, compare, policy_for, require = resume.now, resume.compare, resume.policy_for, resume.require
BASE_GUARDS = resume.guards


def load(path, pin):
    path = wire.checked_path(path)
    require(wire.is_pin(pin) and physical.sha(path) == pin, "PLAN_PIN")
    plan = physical.read(path)
    case = Path(plan["case"])
    require(
        path == case / "plan.json"
        and plan["schema"] == "qtrade.daily-vendor-queue.v1"
        and plan["state"] == "FROZEN",
        "PLAN_SCHEMA",
    )
    require(
        Path(__file__).resolve() == case / "source/scripts/run_daily_vendor_queue_20261117.py",
        "SOURCE_ORIGIN",
    )
    require(
        plan["instance"] == plan["predecessor"]["instance"]
        and plan["initial_data_end"] == "2026-11-16"
        and plan["target_days"] == plan["future_days"] == ["2026-11-17", "2026-11-18"]
        and plan["backlog_days"] == []
        and plan["vendor_queue"] == QUEUE_CONTRACT,
        "QUEUE_SCOPE",
    )
    require(
        plan["authority"]["basis"] == "USER_CONTINUOUS_DATA_SYNC_AND_P08_EXECUTION"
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
        plan["daily_limit"] == 48000
        and plan["total_limit"] == 144000
        and plan["absolute_deadline"] == "2026-11-19T08:00:00+08:00"
        and type(plan["maximum_runtime_seconds"]) is int
        and 0 < plan["maximum_runtime_seconds"] <= 72 * 3600,
        "BOUNDS",
    )
    return plan


def guards(plan):
    BASE_GUARDS(plan)
    compare(plan["qualified_nov16_pins"])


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
        terminal["admitted"] is True
        and terminal["state"] == "RESUME_STOP_REQUESTED"
        and terminal["plan_sha256"] == predecessor["plan_sha256"]
        and terminal["current_data_end"] == "2026-11-16"
        and cleanup["quiet"] is True,
        "PREDECESSOR_NOT_QUALIFIED_QUIET",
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
    if vendor_owned:
        require(
            resume.lease_holders(runtime / LOCKS[2]) == {os.getpid()},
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
        ledger["plan_sha256"] == predecessor["plan_sha256"]
        and ledger["stopped"] is False
        and ledger["rpc_upper_bound_total"] == plan["capacity_forecast"]["carried_units"],
        "PRIOR_BUDGET_CHANGED",
    )
    return ledger


def check_admission_vendor_wait(plan):
    observed = now()
    require(
        observed < datetime.fromisoformat(plan["start_not_after"])
        and observed < natural.cutoff(plan["future_days"][0])
        and observed < datetime.fromisoformat(plan["absolute_deadline"]),
        "START_EXPIRED",
    )
    guards(plan)
    migration_preflight(plan, owned=True)


@contextmanager
def owner_vendor_lease(plan):
    """Queue admission under both writer leases before creating budget or fence."""
    import fcntl

    case = Path(plan["case"])
    path = Path(plan["runtime_root"]) / LOCKS[2]
    began = time.monotonic()
    physical.create(
        case / "owner-vendor-wait.json",
        {
            "state": "WAITING_VENDOR",
            "owner": physical.identity(),
            "queued_at": now().isoformat(),
            "ordinary_vendor_calls": 0,
            "budget_created": False,
        },
    )
    with path.open("a+b") as handle:
        while True:
            check_admission_vendor_wait(plan)
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(plan["vendor_queue"]["poll_seconds"])
                continue
            check_admission_vendor_wait(plan)
            physical.checked_lease(handle, path)
            migration_preflight(plan, owned=True, vendor_owned=True)
            physical.create(
                case / "owner-vendor-grant.json",
                {
                    "state": "VENDOR_LEASE_GRANTED",
                    "owner": physical.identity(),
                    "granted_at": now().isoformat(),
                    "queue_elapsed_seconds": time.monotonic() - began,
                    "vendor_calls_before_grant": 0,
                    "budget_created": False,
                },
            )
            yield handle
            return


def validate_state(plan, state, current, config, observed):
    resume.maintenance.validate_state(plan, state, current, config, observed)
    require(state == plan["retained_state"], "RETAINED_STATE_CHANGED")
    target = state["targets"].get("2026-11-16", {})
    require(
        target.get("completed_at") is not None and target.get("blocked") is False,
        "NOV16_NOT_COMPLETE",
    )
    version = Path(plan["service_root"]) / "versions/2026-11-16"
    quality = acceptance.verify_acceptance(
        version, current["acceptance_sha256"], current["contract_sha256"]
    )
    require(
        quality["state"] == "PASSED" and quality["dataset_id"] == plan["initial_dataset_id"],
        "NOV16_NOT_QUALIFIED",
    )
    compare(plan["qualified_nov16_pins"])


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
    destination = root / "schedule/exclusive-data-owner"
    destination.mkdir(mode=0o700)
    physical.create(destination / "owner.json", fence)
    return fence


def validate_grant(grant, *, plan, pin, target, child_pid, began, ended):
    value = grant.get("granted_monotonic_seconds")
    wait = grant.get("queue_elapsed_seconds")
    require(
        grant.get("schema") == GRANT_SCHEMA
        and grant.get("state") == "VENDOR_LEASE_GRANTED"
        and grant.get("plan_sha256") == pin
        and grant.get("target_day") == target
        and grant.get("phase") == "READINESS"
        and grant["child"]["pid"] == child_pid
        and type(value) in (int, float)
        and math.isfinite(value)
        and began <= value <= ended
        and type(wait) in (int, float)
        and math.isfinite(wait)
        and 0 <= wait <= value - began
        and grant.get("vendor_calls_before_grant") == 0,
        "READINESS_GRANT_IDENTITY",
    )
    require(
        datetime.fromisoformat(grant["granted_at"])
        < datetime.fromisoformat(plan["absolute_deadline"]),
        "READINESS_GRANT_DEADLINE",
    )


def validate_probe_outcome(outcome):
    require(
        outcome["state"] == "COMPLETED"
        and outcome["returncode"] == 0
        and outcome["live_group"] == []
        and outcome["vendor_grant_sha256"]
        and 0 <= outcome["source_elapsed_seconds"] <= 65
        and 0 <= outcome["queue_elapsed_seconds"] <= outcome["elapsed_seconds"]
        and outcome["queue_elapsed_seconds"] + outcome["source_elapsed_seconds"]
        <= outcome["elapsed_seconds"] + 0.001,
        "READINESS_FAILED",
    )


def probe(service, plan, pin, target, slot, writer, deadline):
    case = Path(plan["case"])
    folder = case / "readiness" / target / f"{slot:03d}"
    if folder.exists():
        outcome = physical.read(folder / "outcome.json")
        validate_probe_outcome(outcome)
        result = physical.read(folder / "result.json")
        require(
            result["plan_sha256"] == pin
            and result["target_day"] == target
            and result["vendor_grant_sha256"]
            == outcome["vendor_grant_sha256"]
            == physical.sha(folder / "vendor-grants/001.json"),
            "READINESS_IDENTITY",
        )
        return result
    folder.mkdir(parents=True)
    argv = [
        sys.executable,
        "-B",
        "-m",
        STEP_MODULE,
        "--plan",
        str(case / "plan.json"),
        "--plan-sha256",
        pin,
        "--phase",
        "READINESS",
        "--service-root",
        plan["service_root"],
        "--target-day",
        target,
        "--attempt-id",
        "readiness-" + target + "-" + str(slot),
        "--result",
        str(folder / "result.json"),
        "--batch-size",
        "20",
        "--probe-slot",
        str(slot),
    ]
    began, grant = time.monotonic(), None
    with (folder / "output.log").open("xb") as stream:
        process = native.subprocess.Popen(
            argv,
            cwd=case / "source",
            env={
                **os.environ,
                "PYTHONPATH": str(case / "source/src"),
                "LIVE_TRADING_ENABLED": "false",
            },
            pass_fds=(writer.fileno(),),
            start_new_session=True,
            stdout=stream,
            stderr=stream,
        )
        state = "COMPLETED"
        try:
            while process.poll() is None:
                path = folder / "vendor-grants/001.json"
                if path.exists():
                    grant = physical.read(path)
                    validate_grant(
                        grant,
                        plan=plan,
                        pin=pin,
                        target=target,
                        child_pid=process.pid,
                        began=began,
                        ended=time.monotonic(),
                    )
                service.health(
                    "RUNNING" if grant else "WAITING_VENDOR", target=target, child_pid=process.pid
                )
                if (
                    now() >= deadline
                    or service.stop.is_set()
                    or (grant and time.monotonic() - grant["granted_monotonic_seconds"] >= 60)
                ):
                    state = "TIMEOUT_OR_STOP"
                    break
                service.stop.wait(1)
        finally:
            if process.poll() is None:
                native.terminate_child(process)
            ended = time.monotonic()
            path = folder / "vendor-grants/001.json"
            grant = physical.read(path) if path.exists() else None
            if grant:
                validate_grant(
                    grant,
                    plan=plan,
                    pin=pin,
                    target=target,
                    child_pid=process.pid,
                    began=began,
                    ended=ended,
                )
            outcome = {
                "state": state,
                "returncode": process.returncode,
                "elapsed_seconds": ended - began,
                "queue_elapsed_seconds": grant["queue_elapsed_seconds"] if grant else ended - began,
                "source_elapsed_seconds": ended - grant["granted_monotonic_seconds"]
                if grant
                else None,
                "vendor_grant_sha256": physical.sha(path) if grant else None,
                "observed_at": now().isoformat(),
                "live_group": physical.live_process_group(process.pid),
            }
            physical.create(folder / "outcome.json", outcome)
    validate_probe_outcome(outcome)
    result = physical.read(folder / "result.json")
    require(
        result["target_day"] == target
        and result["plan_sha256"] == pin
        and result["vendor_grant_sha256"] == outcome["vendor_grant_sha256"],
        "READINESS_IDENTITY",
    )
    return result


@contextmanager
def adapter(plan=None):
    replacements = {
        "guards": guards,
        "migration_preflight": migration_preflight,
        "validate_state": validate_state,
        "install_fence": install_fence,
        "observe_triggers": resume.maintenance.observe_triggers,
        "STEP_MODULE": STEP_MODULE,
        "COMPLETED": COMPLETED,
    }
    old = {name: getattr(resume, name) for name in replacements}
    old_probe = resume.maintenance.probe
    old_lease = native.writer_lease

    @contextmanager
    def lease(path):
        if Path(path) == Path(plan["runtime_root"]) / LOCKS[2]:
            with owner_vendor_lease(plan) as handle:
                yield handle
        else:
            with old_lease(path) as handle:
                yield handle

    try:
        for name, value in replacements.items():
            setattr(resume, name, value)
        resume.maintenance.probe = probe
        if plan is not None:
            native.writer_lease = lease
        yield
    finally:
        for name, value in old.items():
            setattr(resume, name, value)
        resume.maintenance.probe = old_probe
        native.writer_lease = old_lease


def run(plan, pin, journal):
    with adapter(plan):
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
        print('{"state":"DATA_VENDOR_QUEUE_STOPPED_SEE_RECEIPTS"}', flush=True)
        raise SystemExit(2) from None
