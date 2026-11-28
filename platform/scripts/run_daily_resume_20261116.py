"""Explicit finite DATA resume after replacement of a confirmed stopped instance.

The original Service, collector, full QA, publisher and checkpoint adapter are
reused. Admission preserves the old budget and fence bytes before installing a
new identity under both writer leases. This entry has its own instance guards.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from qtrade.research import vendor_wire_budget_continuation_20261115 as wire
from scripts import run_daily_maintenance_20261115 as maintenance

previous = maintenance.previous
physical = previous.physical
native = previous.native
natural = previous.natural
retired = previous.retired
LOCKS = previous.LOCKS
NATIVE_BOUNDS = previous.NATIVE_BOUNDS
STEP_MODULE = "scripts.step_daily_resume_20261116"
SCHEMA = "qtrade.daily-instance-resume.v1"
COMPLETED = "BACKFILL_AND_TWO_NATURAL_SESSIONS_QUALIFIED_PUBLISHED"
now = previous.now
compare = previous.compare
policy_for = previous.policy_for
preserved_state = previous.preserved_state
checkpoint_cycle = previous.checkpoint_cycle


def require(condition, code):
    if not condition:
        raise ValueError("RESUME_" + code)


def load(path, pin):
    path = wire.checked_path(path)
    require(wire.is_pin(pin) and physical.sha(path) == pin, "PLAN_PIN")
    plan = physical.read(path)
    case = Path(plan["case"])
    require(path == case / "plan.json" and case.is_absolute(), "PLAN_PATH")
    require(plan["schema"] == SCHEMA and plan["state"] == "FROZEN", "PLAN_SCHEMA")
    require(
        Path(__file__).resolve() == case / "source/scripts/run_daily_resume_20261116.py",
        "SOURCE_ORIGIN",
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
        and set(plan["policies"]) == set(plan["target_days"]),
        "TARGETS",
    )
    require(
        type(plan["maximum_runtime_seconds"]) is int
        and 0 < plan["maximum_runtime_seconds"] <= 72 * 3600
        and plan["daily_limit"] == 48000
        and plan["total_limit"] == 144000,
        "BOUNDS",
    )
    require(
        datetime.fromisoformat(plan["absolute_deadline"])
        <= datetime.fromisoformat("2026-11-19T08:00:00+08:00"),
        "DEADLINE_SCOPE",
    )
    require(plan["predecessor"]["instance"] != plan["instance"], "INSTANCE_NOT_REPLACED")
    return plan


def guards(plan):
    require(
        sys.platform == "linux"
        and os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
        "LIVE_OR_PLATFORM",
    )
    require(physical.instance_identity() == plan["instance"], "INSTANCE_CHANGED")
    runtime = Path(plan["runtime_root"])
    require(
        runtime.is_absolute()
        and not any(path.is_symlink() for path in (runtime, *runtime.parents)),
        "UNSAFE_RUNTIME",
    )
    native.require_local_lock_root(runtime)
    require(bool(plan["source_files"]) and bool(plan["sdk_pins"]), "SOURCE_PINS_REQUIRED")
    compare(plan["predecessor"]["pins"])
    compare(plan["protected_pins"])
    compare(plan["sdk_pins"])
    source = Path(plan["case"]) / "source"
    compare({str(source / name): pin for name, pin in plan["source_files"].items()})
    require(
        Path(native.__file__).resolve() == source / "scripts/run_unified_daily_service.py",
        "NATIVE_ORIGIN",
    )
    require(
        physical.sha(Path(plan["service_root"]) / "config.json") == plan["config_sha256"],
        "CONFIG_CHANGED",
    )
    for day in plan["target_days"]:
        policy_for(plan, day)


def lease_holders(path):
    return physical.locks(path) if path.exists() else set()


def namespace_members(identity):
    """Inspect readable processes in this /proc view.

    Other namespaces can be hidden or permission restricted. The frozen human
    confirmation supplies the fact that the previous instance has stopped.
    """
    result = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if os.readlink(proc / "ns/pid") == identity["pid_namespace"]:
                observed = physical.process(int(proc.name))
                if observed and observed["state"] not in ("Z", "X"):
                    result.append(observed)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return result


def migration_preflight(plan, *, owned=False, vendor_owned=False):
    """Read-only checks, repeated after actual lock acquisition before fence change."""
    predecessor = plan["predecessor"]
    compare(predecessor["pins"])
    require(
        physical.instance_identity() == plan["instance"]
        and predecessor["instance"] != plan["instance"],
        "INSTANCE_CHANGED",
    )
    require(plan["authority"]["previous_instance_no_longer_writes"] is True, "AUTHORITY")
    old = physical.process(predecessor["owner"]["pid"])
    require(
        not old or old["start"] != predecessor["owner"]["start"] or old["state"] in ("Z", "X"),
        "PREVIOUS_OWNER_ALIVE",
    )
    require(not namespace_members(predecessor["instance"]), "PREVIOUS_NAMESPACE_ALIVE")
    root, runtime = Path(plan["service_root"]), Path(plan["runtime_root"])
    require(
        physical.read(root / "schedule/state.json")["active_attempt"] is None
        and not (root / "schedule/publication.json").exists(),
        "PUBLICATION_OR_ATTEMPT_ACTIVE",
    )
    fence = root / "schedule/exclusive-data-owner/owner.json"
    require(
        physical.sha(fence) == predecessor["fence_sha256"]
        and physical.read(fence) == predecessor["fence"],
        "PREDECESSOR_FENCE_CHANGED",
    )
    writer_expected = {os.getpid()} if owned else set()
    require(
        all(lease_holders(runtime / name) == writer_expected for name in LOCKS[:2]),
        "WRITER_LEASE_CONFLICT",
    )
    require(
        lease_holders(runtime / LOCKS[2]) == ({os.getpid()} if vendor_owned else set()),
        "VENDOR_LEASE_CONFLICT",
    )
    budget = wire.read_snapshot(
        Path(predecessor["case"]) / "vendor-budget.json", predecessor["budget_sha256"]
    )
    require(
        budget["plan_sha256"] == predecessor["plan_sha256"]
        and budget["stopped"] is False
        and budget["rpc_upper_bound_total"] == plan["capacity_forecast"]["carried_units"],
        "PRIOR_BUDGET_CHANGED",
    )
    return budget


def validate_state(plan, state, current, config, observed):
    require(observed.tzinfo is not None, "AWARE_CLOCK_REQUIRED")
    require(
        current["data_end"] == plan["initial_data_end"]
        and current["version_id"] == plan["initial_dataset_id"],
        "INITIAL_CURRENT",
    )
    require(all(config[key] == value for key, value in NATIVE_BOUNDS.items()), "NATIVE_BOUNDS")
    require(
        observed < datetime.fromisoformat(plan["start_not_after"])
        and all(natural.cutoff(day) > observed for day in plan["future_days"])
        and all(natural.cutoff(day) <= observed for day in plan["backlog_days"]),
        "START_EXPIRED",
    )
    calendar = native.Calendar(Path(config["calendar_path"]))
    require(
        physical.sha(Path(config["calendar_path"]))
        == config["calendar_sha256"]
        == plan["calendar_sha256"],
        "CALENDAR_PIN",
    )
    expected = []
    day = datetime.fromisoformat(plan["initial_data_end"]).date() + timedelta(days=1)
    through = datetime.fromisoformat(plan["target_days"][-1]).date()
    while day <= through:
        if calendar.is_open(day):
            expected.append(day.isoformat())
        day += timedelta(days=1)
    require(expected == plan["target_days"], "CALENDAR_SCOPE")
    require(state["active_attempt"] is None, "UNRESOLVED_STATE")
    root = Path(plan["service_root"])
    require(
        all(
            day not in state["targets"] and not (root / "versions" / day).exists()
            for day in plan["target_days"]
        ),
        "TARGET_CONFLICT",
    )
    forecast = plan["capacity_forecast"]
    require(
        type(forecast["new_wire_units"]) is int
        and forecast["new_wire_units"] > 0
        and forecast["carried_units"] + forecast["new_wire_units"] <= plan["total_limit"],
        "DECLARED_CAPACITY",
    )


def trigger(plan, day, observed, current_end, active_attempt):
    if day in plan["future_days"]:
        return natural.trigger(plan, day, observed, current_end, active_attempt)
    require(day in plan["backlog_days"] and observed.tzinfo is not None, "TRIGGER_SCOPE")
    passed = (
        observed >= natural.cutoff(day)
        and current_end == plan["initial_data_end"]
        and active_attempt is None
    )
    return {
        "state": "HISTORICAL_BACKFILL_ADMISSION",
        "target_day": day,
        "observed_at": observed.isoformat(),
        "historical_backfill": True,
        "natural_trigger_claimed": False,
        "time_acceleration": False,
        "passed": passed,
        "actual_current_data_end": current_end,
        "prior_required_data_end": plan["initial_data_end"],
        "live_trading_enabled": False,
        "paper_authority": False,
    }


def observe_triggers(service, plan, pin):
    case = Path(plan["case"])
    observed = now()
    for day in plan["target_days"]:
        path = case / "triggers" / (day + ".json")
        if path.exists():
            receipt = physical.read(path)
        elif observed >= natural.cutoff(day):
            receipt = {
                **trigger(
                    plan,
                    day,
                    observed,
                    service.current["data_end"],
                    service.state["active_attempt"],
                ),
                "plan_sha256": pin,
                "owner": physical.identity(),
            }
            physical.create(path, receipt)
        else:
            continue
        require(
            receipt["passed"] is True
            and receipt["plan_sha256"] == pin
            and receipt["target_day"] == day
            and receipt["historical_backfill"] == (day in plan["backlog_days"]),
            "TRIGGER_REJECTED",
        )


@contextmanager
def commands(service, plan, pin, children):
    """Bind the existing native child/process adapter to this entry in this owner."""
    old_module, old_triggers = maintenance.STEP_MODULE, maintenance.observe_triggers
    maintenance.STEP_MODULE, maintenance.observe_triggers = STEP_MODULE, observe_triggers
    try:
        with maintenance.commands(service, plan, pin, children):
            yield
    finally:
        maintenance.STEP_MODULE, maintenance.observe_triggers = old_module, old_triggers


def copy_exact(source, destination, expected):
    raw = source.read_bytes()
    require(physical.sha(source) == expected, "SNAPSHOT_CHANGED")
    with destination.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    physical.sync_directory(destination.parent)
    require(physical.sha(destination) == expected, "SNAPSHOT_CHANGED")


def install_fence(plan, pin):
    case, root = Path(plan["case"]), Path(plan["service_root"])
    predecessor = plan["predecessor"]
    migration_preflight(plan, owned=True, vendor_owned=True)
    old_fence = root / "schedule/exclusive-data-owner"
    archived = case / "predecessor-fence"
    require(not archived.exists(), "FENCE_ALREADY_MIGRATED")
    copy_exact(
        old_fence / "owner.json", case / "predecessor-fence-owner.json", predecessor["fence_sha256"]
    )
    old_fence.rename(archived)
    physical.sync_directory(old_fence.parent)
    require(
        physical.sha(archived / "owner.json") == predecessor["fence_sha256"],
        "ARCHIVED_FENCE_CHANGED",
    )
    fence = {
        "owner": physical.identity(),
        "plan_sha256": pin,
        "case": str(case),
        "instance": plan["instance"],
        "automatic_stale_eviction": False,
        "predecessor_fence_sha256": predecessor["fence_sha256"],
    }
    old_fence.mkdir(mode=0o700)
    physical.create(old_fence / "owner.json", fence)
    return fence


def run(plan, pin, journal):
    case, root, runtime = (Path(plan[key]) for key in ("case", "service_root", "runtime_root"))
    guards(plan)
    migration_preflight(plan)
    compare(plan["initial_data_pins"])
    config = native.load_config(root / "config.json")
    state, current = (
        physical.read(root / "schedule/state.json"),
        physical.read(root / "public/current.json"),
    )
    opened = now()
    validate_state(plan, state, current, config, opened)
    deadline = min(
        datetime.fromisoformat(plan["absolute_deadline"]),
        opened + timedelta(seconds=plan["maximum_runtime_seconds"]),
    )
    require(
        deadline > natural.cutoff(plan["future_days"][-1]) + timedelta(hours=6), "DEADLINE_CAPACITY"
    )
    journal.deadline_at = deadline.isoformat()
    fence_path, fence = root / "schedule/exclusive-data-owner", None
    service, children, handlers = None, [], {}
    try:
        with ExitStack() as stack:
            operator = stack.enter_context(native.writer_lease(runtime / LOCKS[1]))
            writer = stack.enter_context(native.writer_lease(runtime / LOCKS[0]))
            for handle, name in ((writer, LOCKS[0]), (operator, LOCKS[1])):
                physical.checked_lease(handle, runtime / name)
            with native.writer_lease(runtime / LOCKS[2]) as vendor:
                physical.checked_lease(vendor, runtime / LOCKS[2])
                guards(plan)
                compare(plan["initial_data_pins"])
                migration_preflight(plan, owned=True, vendor_owned=True)
                snapshot = case / "predecessor-budget.json"
                copy_exact(
                    Path(plan["predecessor"]["case"]) / "vendor-budget.json",
                    snapshot,
                    plan["predecessor"]["budget_sha256"],
                )
                budget = wire.continued_budget(
                    snapshot,
                    plan["predecessor"]["budget_sha256"],
                    pin,
                    expected_prior_plan_sha256=plan["predecessor"]["plan_sha256"],
                    total_limit=plan["total_limit"],
                )
                physical.create(case / "vendor-budget.json", budget)
                fence = install_fence(plan, pin)
            physical.create(
                case / "window.json",
                {
                    "opened_at": opened.isoformat(),
                    "deadline_at": deadline.isoformat(),
                    "plan_sha256": pin,
                    "maximum_runtime_seconds": plan["maximum_runtime_seconds"],
                    "owner": physical.identity(),
                },
            )
            physical.create(case / "initial-state.json", state)
            physical.create(
                case / "owner-admitted.json",
                {
                    "plan_sha256": pin,
                    "owner": physical.identity(),
                    "instance": plan["instance"],
                    "authority": plan["authority"],
                    "predecessor_plan_sha256": plan["predecessor"]["plan_sha256"],
                    "prior_budget_sha256": plan["predecessor"]["budget_sha256"],
                    "namespace_scan_scope": "CURRENT_VISIBLE_READABLE_PROC",
                    "counters_reset": False,
                },
            )
            journal.admitted = True
            service = native.Service(root, runtime, config, lease=writer)
            for signum in (signal.SIGTERM, signal.SIGINT):
                handlers[signum] = signal.signal(signum, lambda *_: service.stop.set())
            began = time.monotonic()
            with commands(service, plan, pin, children):
                while not service.stop.is_set():
                    guards(plan)
                    preserved_state(state, service.state, plan["target_days"])
                    for handle, name in ((writer, LOCKS[0]), (operator, LOCKS[1])):
                        physical.checked_lease(handle, runtime / name)
                    require(physical.read(fence_path / "owner.json") == fence, "FENCE_CHANGED")
                    observe_triggers(service, plan, pin)
                    remaining = min(
                        (deadline - now()).total_seconds(),
                        plan["maximum_runtime_seconds"] - (time.monotonic() - began),
                    )
                    journal.current_data_end = service.current["data_end"]
                    if service.current["data_end"] == plan["target_days"][-1]:
                        journal.state = COMPLETED
                        break
                    require(
                        not physical.read(case / "vendor-budget.json")["stopped"], "BUDGET_STOPPED"
                    )
                    target = native.next_missing(
                        service.calendar, service.current["data_end"], service.now()
                    )
                    if target is None:
                        require(remaining > 30, "DEADLINE_EXPIRED")
                        service.health("WAITING")
                        service.stop.wait(min(10, remaining - 30))
                        continue
                    require(target in plan["target_days"], "TARGET_SCOPE")
                    record = service.state["targets"].get(target, {})
                    require(not record.get("blocked"), "BLOCKED")
                    needed = 3600 if record.get("phase") == "AUDIT" else 600
                    require(remaining > needed + 30, "INSUFFICIENT_PHASE_TIME")
                    ready = case / "readiness" / target / "accepted.json"
                    if not ready.exists():
                        slot = natural.readiness_slot(plan, target, now(), opened)
                        require(slot is not None, "READINESS_NOT_DUE")
                        result = maintenance.probe(
                            service, plan, pin, target, slot, writer, deadline
                        )
                        if result["state"] == "FRESH_TARGET_DAY_SOURCE_READY":
                            physical.create(
                                ready,
                                {
                                    "plan_sha256": pin,
                                    "target_day": target,
                                    "probe_result": str(
                                        case / "readiness" / target / f"{slot:03d}" / "result.json"
                                    ),
                                    "source_sha256": result["source_sha256"],
                                },
                            )
                        else:
                            require(
                                result["state"] == "COMPLETE_EMPTY_NOT_READY" and slot < 3,
                                "SOURCE_NOT_READY_WITHIN_BOUND",
                            )
                            service.health("WAITING", target=target)
                            service.stop.wait(10)
                            continue
                    health = checkpoint_cycle(service, plan, pin)
                    physical.create(
                        case
                        / "cycles"
                        / (
                            str(service.state["attempt_total"])
                            + "-"
                            + physical.uuid4().hex
                            + ".json"
                        ),
                        {
                            "health": health,
                            "current": service.current,
                            "observed_at": now().isoformat(),
                            "plan_sha256": pin,
                        },
                    )
                    require(health["state"] != "BLOCKED", "BLOCKED")
                    service.stop.wait(1 if health["state"] == "RUNNING" else 10)
            if service.stop.is_set():
                journal.state = "RESUME_STOP_REQUESTED"
            require(service.state["active_attempt"] is None, "ACTIVE_OUTCOME")
            service.health("STOPPED")
    finally:
        if service:
            service.stop.set()
            journal.current_data_end = service.current["data_end"]
        for child in children:
            if child.poll() is None:
                native.terminate_child(child)
        if fence is not None:
            groups = {str(child.pid): physical.live_process_group(child.pid) for child in children}
            leases = {name: sorted(lease_holders(runtime / name)) for name in LOCKS}
            active = physical.read(root / "schedule/state.json")["active_attempt"]
            quiet = (
                not any(groups.values())
                and not any(leases.values())
                and active is None
                and not (root / "schedule/publication.json").exists()
            )
            physical.create(
                case / "physical-cleanup.json",
                {
                    "quiet": quiet,
                    "groups": groups,
                    "leases": leases,
                    "active_attempt": active,
                    "observed_at": now().isoformat(),
                },
            )
            if quiet:
                require(physical.read(fence_path / "owner.json") == fence, "FENCE_CHANGED")
                physical.create(
                    fence_path / "released.json",
                    {"owner": physical.identity(), "observed_at": now().isoformat()},
                )
                fence_path.rename(case / "released-fence")
                physical.sync_directory(fence_path.parent)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args(argv)
    with physical.owner_journal(args.plan.resolve().parent) as journal:
        journal.plan_sha256 = args.plan_sha256
        previous_alarm = None
        try:
            plan = load(args.plan, args.plan_sha256)
            seconds = min(
                plan["maximum_runtime_seconds"],
                (datetime.fromisoformat(plan["absolute_deadline"]) - now()).total_seconds(),
            )
            require(seconds > 0, "DEADLINE_EXPIRED")

            def expired(*_):
                raise ValueError("RESUME_HARD_DEADLINE")

            previous_alarm = signal.signal(signal.SIGALRM, expired)
            signal.setitimer(signal.ITIMER_REAL, seconds)
            run(plan, args.plan_sha256, journal)
        except BaseException as error:
            code = error.args[0] if isinstance(error, ValueError) and error.args else ""
            if (
                not isinstance(code, str)
                or re.fullmatch(r"(RESUME|SYNC|WIRE)_[A-Z_]{1,90}", code) is None
            ):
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
            if previous_alarm is not None:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous_alarm)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            raise
        print('{"state":"DATA_RESUME_STOPPED_SEE_STATIC_RECEIPTS"}', flush=True)
        raise SystemExit(2) from None
