"""Same-instance supervised DATA maintenance until an explicit operator stop."""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from types import MethodType

from qtrade.research import continuous_daily_data_20261117 as continuous
from scripts import run_daily_vendor_queue_20261117 as queue

physical, native, natural, retired, wire = (
    queue.physical, queue.native, queue.natural, queue.retired, queue.wire
)
LOCKS, NATIVE_BOUNDS = queue.LOCKS, queue.NATIVE_BOUNDS
STEP_MODULE = "scripts.step_continuous_daily_data_20261117"
GRANT_SCHEMA = queue.GRANT_SCHEMA
now, compare, require = queue.now, queue.compare, continuous.require
QUEUE_CONTRACT = {**queue.QUEUE_CONTRACT, "wait_deadline": "OWNER_STOP_OR_LEASE_LOSS"}


def execution_source(plan):
    original = Path(plan.get("base_case", plan["case"])) / "source"
    return Path(plan.get("runtime_binding", {}).get("source_root", original))


def bind_rebuilt_runtime(plan, pin, source):
    binding_path = wire.checked_path(source.parent / "runtime-binding.json")
    binding_pin = os.environ.get("QTRADE_DATA_RUNTIME_BINDING_SHA256")
    require(wire.is_pin(binding_pin) and physical.sha(binding_path) == binding_pin, "RUNTIME_BINDING_PIN")
    binding = physical.read(binding_path)
    replaced = binding["schema"] == "qtrade.continuous-data-runtime-binding.v2"
    require((replaced or binding["schema"] == "qtrade.continuous-data-runtime-binding.v1")
            and binding["authority"] == "USER_STANDING_DATA_RECOVERY"
            and binding["live_trading_enabled"] is False
            and binding["original_plan_sha256"] == pin
            and binding["source_root"] == str(source)
            and binding.get("original_instance", binding["previous_instance"]) == plan["instance"],
            "RUNTIME_BINDING_SCOPE")
    previous, current = binding["previous_instance"], binding["instance"]
    require(physical.instance_identity() == current
            and previous["boot_id"] == current["boot_id"]
            and all((previous[key] != current[key]) == replaced
                    for key in ("pid_namespace", "mount_namespace"))
            and int(current["pid1_start"]) > int(previous["pid1_start"]), "RUNTIME_REBUILD_IDENTITY")
    if replaced:
        prior_path = wire.checked_path(Path(binding["prior_runtime_binding"]))
        require(physical.sha(prior_path) == binding["prior_runtime_binding_sha256"],
                "PRIOR_RUNTIME_BINDING_PIN")
        prior = physical.read(prior_path)
        require(prior["schema"] == "qtrade.continuous-data-runtime-binding.v1"
                and prior["instance"] == previous and prior["previous_instance"] == plan["instance"]
                and prior["original_plan_sha256"] == pin, "PRIOR_RUNTIME_BINDING_IDENTITY")
        evidence_path = wire.checked_path(source.parent / "replacement-evidence.json")
        require(physical.sha(evidence_path) == binding["replacement_evidence_sha256"],
                "REPLACEMENT_EVIDENCE_PIN")
        evidence = physical.read(evidence_path)
        require(evidence["state"] == "AUTHENTICATED_REPLACEMENT_WITH_QUIET_PREDECESSOR"
                and evidence["previous_ssh_state"] in ("CONNECTION_REFUSED", "CONNECTION_TIMED_OUT")
                and evidence["previous_instance"] == previous and evidence["current_instance"] == current
                and evidence["schedule_sha256"] == binding["schedule_sha256"]
                and evidence["old_fence_sha256"] == binding["old_fence_sha256"]
                and evidence["old_supervisor_sha256"] == binding["old_supervisor_sha256"],
                "REPLACEMENT_EVIDENCE_IDENTITY")
    else:
        require(previous == plan["instance"], "RUNTIME_BINDING_SCOPE")
    require(set(binding["source_files"]) == {"scripts/run_continuous_daily_data_20261117.py"},
            "RUNTIME_SOURCE_SCOPE")
    upgrade = binding.get("source_upgrade")
    if upgrade is not None:
        previous_binding = wire.checked_path(Path(upgrade["previous_binding_path"]))
        require(replaced and previous_binding != binding_path
                and physical.sha(previous_binding) == upgrade["previous_binding_sha256"]
                and wire.is_pin(upgrade["previous_supervisor_sha256"]), "SOURCE_UPGRADE_PIN")
        prior_release = physical.read(previous_binding)
        require(prior_release["schema"] == binding["schema"] and prior_release["instance"] == current
                and prior_release["original_plan_sha256"] == pin
                and prior_release["replacement_evidence_sha256"] == binding["replacement_evidence_sha256"]
                and not prior_release.get("source_upgrade"), "SOURCE_UPGRADE_IDENTITY")
    for name in ("schedule_sha256", "budget_sha256", "current_sha256", "old_fence_sha256"):
        require(wire.is_pin(binding[name]), "RUNTIME_INPUT_PIN")
    return {**plan, "instance": current, "runtime_binding": binding,
            "runtime_binding_sha256": binding_pin,
            "source_files": {**plan["source_files"], **binding["source_files"]}}


def load(path, pin):
    path = wire.checked_path(path)
    require(wire.is_pin(pin) and physical.sha(path) == pin, "PLAN_PIN")
    plan = physical.read(path)
    case = Path(plan["case"])
    require(path == case / "plan.json" and plan["state"] == "FROZEN"
            and plan["schema"] == "qtrade.continuous-daily-data.v1", "PLAN_IDENTITY")
    source = Path(__file__).resolve().parents[1]
    if source != case / "source":
        plan = bind_rebuilt_runtime(plan, pin, source)
    require(plan["authority"]["basis"] == "USER_CONTINUOUS_DATA_SYNC_AND_P08_EXECUTION"
            and plan["authority"]["fresh_hash_approval_claimed"] is False, "AUTHORITY")
    require(all(plan[key] is False for key in (
        "live_trading_enabled", "paper_authority", "rolling_enabled", "research_fit_allowed")), "SCOPE")
    require(plan["run_until"] == "OPERATOR_STOP" and plan["daily_limit"] == 48000
            and plan["lifetime_limit"] is None and plan["vendor_queue"] == QUEUE_CONTRACT,
            "CONTINUOUS_BOUNDS")
    require(plan["supervisor"] == {"same_instance_only": True, "restart_seconds": 60,
            "poll_seconds": 1, "lease": "continuous-data-supervisor.lock"}, "SUPERVISOR")
    require(plan["readiness_retry_seconds"] == 900
            and plan["calendar"]["boundary_state"] == "WAITING_CALENDAR_VERSION"
            and plan["retired_policy"]["refresh_year"] == 2026, "INPUT_CAPABILITIES")
    require(plan["initial_data_end"] and plan["initial_dataset_id"]
            and plan["retained_state"] is not None and plan["initial_data_pins"]
            and wire.is_pin(plan["predecessor"]["budget_sha256"])
            and wire.is_pin(plan["predecessor"]["fence_sha256"]), "ACTUAL_HANDOFF_PINS_REQUIRED")
    return plan


def guards(plan):
    require(sys.platform == "linux"
            and os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_OR_PLATFORM")
    require(physical.instance_identity() == plan["instance"], "INSTANCE_CHANGED")
    runtime = Path(plan["runtime_root"])
    require(runtime.is_absolute() and not any(path.is_symlink() for path in (runtime, *runtime.parents)),
            "RUNTIME_PATH")
    native.require_local_lock_root(runtime)
    require(bool(plan["source_files"]) and bool(plan["sdk_pins"]), "SOURCE_PINS_REQUIRED")
    compare(plan["protected_pins"])
    compare(plan["sdk_pins"])
    compare({str(execution_source(plan) / name): pin
             for name, pin in plan["source_files"].items()})
    root = Path(plan["service_root"])
    require(physical.sha(root / "config.json") == plan["config_sha256"], "CONFIG_CHANGED")
    compare({plan["calendar"]["path"]: plan["calendar"]["sha256"],
             plan["retired_policy"]["path"]: plan["retired_policy"]["sha256"]})
    require(Path(native.__file__).resolve() == execution_source(plan) / "scripts/run_unified_daily_service.py",
            "NATIVE_ORIGIN")


def session_plan(plan, session):
    case = Path(plan["case"])
    session = wire.checked_path(session)
    require(session.parent == case / "generations", "SESSION_SCOPE")
    return {**plan, "base_case": str(case), "case": str(session), "total_limit": None}


def meter(plan, pin):
    return continuous.ContinuousWireBudget(
        Path(plan.get("base_case", plan["case"])) / "vendor-budget.json", pin,
        plan["predecessor"]["budget_sha256"], lambda: True, lambda: True)


def operator_provider_retry(plan, pin):
    """Apply an explicit operator retry with a recoverable ledger CAS receipt."""
    case = Path(plan["case"])
    request_path = case / "operator-retry-provider.json"
    if not request_path.exists():
        return False
    request_sha = physical.sha(request_path)
    receipt_root = case / "operator-resolutions" / request_sha
    receipt_root.mkdir(parents=True, exist_ok=True)
    if (receipt_root / "result.json").exists():
        return False
    request = physical.read(request_path)
    require(request["action"] == "RETRY_PROVIDER_DENIAL" and request["plan_sha256"] == pin
            and request["basis"] == "EXPLICIT_OPERATOR_ACTION"
            and isinstance(request["reason"], str) and bool(request["reason"].strip())
            and datetime.fromisoformat(request["observed_at"]).tzinfo is not None
            and datetime.fromisoformat(request["observed_at"]) <= now(), "OPERATOR_RETRY_RECORD")
    budget_path = case / "vendor-budget.json"
    before_path = receipt_root / "before-budget.json"
    archived_request = receipt_root / "request.json"
    if archived_request.exists():
        require(physical.sha(archived_request) == request_sha, "OPERATOR_REQUEST_CHANGED")
    else:
        queue.resume.copy_exact(request_path, archived_request, request_sha)
    if not before_path.exists():
        value = meter(plan, pin)._load()
        require(value["stopped"] and value.get("stop_code") == "WIRE_PROVIDER_DENIAL"
                and physical.sha(budget_path) == request["budget_sha256"], "OPERATOR_RETRY_BINDING")
        queue.resume.copy_exact(budget_path, before_path, request["budget_sha256"])
    require(physical.sha(before_path) == request["budget_sha256"], "OPERATOR_RETRY_BEFORE")
    before = physical.read(before_path)
    require(before["stopped"] and before.get("stop_code") == "WIRE_PROVIDER_DENIAL"
            and before["plan_sha256"] == pin, "OPERATOR_RETRY_PROVIDER_SCOPE")
    after = {**before, "stopped": False, "operator_resolutions": [*before.get("operator_resolutions", []),
        {"request_sha256": request_sha, "prior_budget_sha256": request["budget_sha256"],
         "original_stop_code": before["stop_code"], "observed_at": request["observed_at"]}]}
    after.pop("stop_code")
    actual = physical.read(budget_path)
    require(actual == before or actual == after, "OPERATOR_RETRY_CAS")
    if actual == before:
        native.write_json(budget_path, after)
    meter(plan, pin)._load()
    physical.create(receipt_root / "result.json", {"state": "OPERATOR_PROVIDER_RETRY_APPLIED",
        "plan_sha256": pin, "request_sha256": request_sha, "request": request,
        "before_sha256": request["budget_sha256"], "after_sha256": physical.sha(budget_path),
        "wire_calls_added": 0, "observed_at": now().isoformat()})
    return True


def check_supervisor(plan):
    admitted = physical.read(Path(plan["case"]) / "supervisor.json")
    observed = physical.process(admitted["owner"]["pid"])
    require(observed and observed["start"] == admitted["owner"]["start"]
            and observed["state"] not in ("Z", "X")
            and admitted["instance"] == plan["instance"]
            and admitted.get("runtime_binding_sha256") == plan.get("runtime_binding_sha256")
            and os.getppid() == admitted["owner"]["pid"], "SUPERVISOR_LOST")
    require(physical.locks(Path(plan["runtime_root"]) / plan["supervisor"]["lease"])
            == {admitted["owner"]["pid"]}, "SUPERVISOR_LEASE")


def operator_stopped(plan):
    return (Path(plan.get("base_case", plan["case"])) / "operator-stop.json").exists()


def check_fence_binding(plan, pin, path, fence):
    require(fence["plan_sha256"] == pin, "FOREIGN_FENCE")
    if fence["instance"] != plan["instance"]:
        binding = plan.get("runtime_binding", {})
        require(fence["instance"] == binding.get("previous_instance")
                and physical.sha(path) == binding.get("old_fence_sha256"), "FOREIGN_FENCE")


def previous_owner_running(plan, pin):
    """A live owner may still be writing cleanup after releasing both writers."""
    path = Path(plan["service_root"]) / "schedule/exclusive-data-owner/owner.json"
    try:
        fence = physical.read(path)
    except FileNotFoundError:
        return False
    check_fence_binding(plan, pin, path, fence)
    owner = physical.process(fence["owner"]["pid"])
    return bool(owner and owner["start"] == fence["owner"]["start"] and owner["state"] not in ("Z", "X"))


def migration_preflight(plan, *, owned=False, vendor_owned=False):
    predecessor = plan["predecessor"]
    compare(predecessor["pins"])
    compare(plan["initial_data_pins"])
    terminal = physical.read(Path(predecessor["case"]) / "owner-result.json")
    cleanup = physical.read(Path(predecessor["case"]) / "physical-cleanup.json")
    require(terminal["admitted"] is True and terminal["plan_sha256"] == predecessor["plan_sha256"]
            and terminal["current_data_end"] == plan["initial_data_end"]
            and terminal["state"] in ("RESUME_STOP_REQUESTED", "HANDOFF_STOPPED",
                                      queue.COMPLETED, queue.resume.maintenance.COMPLETED)
            and cleanup["quiet"] is True, "PREDECESSOR_TERMINAL")
    observed = physical.process(predecessor["owner"]["pid"])
    require(not observed or observed["start"] != predecessor["owner"]["start"]
            or observed["state"] in ("Z", "X"), "PREDECESSOR_RUNNING")
    require(all(not physical.live_process_group(int(group)) for group in cleanup["groups"]),
            "PREDECESSOR_GROUP")
    root, runtime = Path(plan["service_root"]), Path(plan["runtime_root"])
    require(not (root / "schedule/exclusive-data-owner").exists()
            and not (root / "schedule/publication.json").exists()
            and physical.read(root / "schedule/state.json")["active_attempt"] is None,
            "HANDOFF_UNRESOLVED_STATE")
    require(all(physical.locks(runtime / name) == ({os.getpid()} if owned else set())
                for name in LOCKS[:2]), "WRITER_LEASE_CONFLICT")
    if vendor_owned:
        require(physical.locks(runtime / LOCKS[2]) == {os.getpid()}, "VENDOR_LEASE_CONFLICT")
    require(physical.sha(Path(predecessor["released_fence_path"])) == predecessor["fence_sha256"],
            "PREDECESSOR_FENCE")
    prior = wire.read_snapshot(Path(predecessor["case"]) / "vendor-budget.json",
                               predecessor["budget_sha256"])
    require(prior["stopped"] is False and prior["plan_sha256"] == predecessor["plan_sha256"]
            and prior["rpc_upper_bound_total"] == plan["carried_units"], "ACTUAL_BUDGET_CARRY")


@contextmanager
def admission_vendor(plan):
    import fcntl

    path = Path(plan["runtime_root"]) / LOCKS[2]
    with path.open("a+b") as handle:
        while True:
            check_supervisor(plan)
            require(not operator_stopped(plan), "OPERATOR_STOP")
            migration_preflight(plan, owned=True)
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(plan["vendor_queue"]["poll_seconds"])
        physical.checked_lease(handle, path)
        migration_preflight(plan, owned=True, vendor_owned=True)
        yield handle


def initial_handoff(plan, pin):
    case, root = Path(plan["case"]), Path(plan["service_root"])
    snapshot = case / "predecessor-budget.json"
    if snapshot.exists():
        require(physical.sha(snapshot) == plan["predecessor"]["budget_sha256"], "HANDOFF_SNAPSHOT_CHANGED")
    else:
        queue.resume.copy_exact(Path(plan["predecessor"]["case"]) / "vendor-budget.json", snapshot,
                                plan["predecessor"]["budget_sha256"])
    budget = continuous.initial_budget(snapshot, plan["predecessor"]["budget_sha256"], pin,
                                       plan["predecessor"]["plan_sha256"])
    if (case / "vendor-budget.json").exists():
        require(physical.read(case / "vendor-budget.json") == budget, "UNADMITTED_BUDGET_CHANGED")
    else:
        physical.create(case / "vendor-budget.json", budget)
    current, state = physical.read(root / "public/current.json"), physical.read(root / "schedule/state.json")
    require(current["data_end"] == plan["initial_data_end"]
            and current["version_id"] == plan["initial_dataset_id"]
            and state == plan["retained_state"], "INITIAL_STATE_CHANGED")
    record = state["targets"].get(plan["initial_data_end"], {})
    require(record.get("completed_at") and not record.get("blocked", False), "HANDOFF_NOT_COMPLETE")
    quality = queue.acceptance.verify_acceptance(root / "versions" / plan["initial_data_end"],
                                                current["acceptance_sha256"], current["contract_sha256"])
    require(quality["state"] == "PASSED" and quality["dataset_id"] == plan["initial_dataset_id"],
            "HANDOFF_FULL_QA")
    fence_copy = case / "predecessor-fence-owner.json"
    if fence_copy.exists():
        require(physical.sha(fence_copy) == plan["predecessor"]["fence_sha256"], "HANDOFF_FENCE_CHANGED")
    else:
        queue.resume.copy_exact(Path(plan["predecessor"]["released_fence_path"]), fence_copy,
                                plan["predecessor"]["fence_sha256"])
    physical.create(case / "handoff.json", {
        "state": "HANDOFF_STOPPED", "observed_at": now().isoformat(), "plan_sha256": pin,
        "predecessor": plan["predecessor"], "initial_current": current,
        "retained_state_sha256": physical.digest(state), "carried_units": plan["carried_units"],
        "original_terminal_state": physical.read(Path(plan["predecessor"]["case"]) / "owner-result.json")["state"],
        "counters_reset": False, "predecessor_ledger_modified": False})


def apply_rebuild_retry(plan, pin, session, previous_session):
    """Consume the single operator retry for the retained checkpoint under both writer leases."""
    binding = plan["runtime_binding"]
    release = execution_source(plan).parent
    receipt = release / "rebuild-retry.json"
    if receipt.exists():
        require(physical.read(receipt)["runtime_binding_sha256"] == plan["runtime_binding_sha256"],
                "RUNTIME_RETRY_ALREADY_BOUND")
        return
    supervisor = binding["previous_supervisor"]
    actual = physical.process(supervisor["pid"])
    require(not actual or actual["start"] != supervisor["start"] or actual["state"] in ("Z", "X"),
            "REBUILD_PREVIOUS_SUPERVISOR_RUNNING")
    root, case = (Path(plan[key]) for key in ("service_root", "case"))
    state_path = root / "schedule/state.json"
    budget_path = case / "vendor-budget.json"
    require(not operator_stopped(plan) and not (root / "schedule/publication.json").exists()
            and physical.sha(root / "public/current.json") == binding["current_sha256"]
            and physical.sha(budget_path) == binding["budget_sha256"]
            and continuous.budget_state(meter(plan, pin)._load(), now()) == "AVAILABLE",
            "REBUILD_RETAINED_STATE")
    before_path = release / "schedule-before.json"
    if not before_path.exists():
        temporary = release / (".schedule-before-" + physical.uuid4().hex)
        try:
            queue.resume.copy_exact(state_path, temporary, binding["schedule_sha256"])
            os.link(temporary, before_path)
            physical.sync_directory(release)
        finally:
            temporary.unlink(missing_ok=True)
    require(physical.sha(before_path) == binding["schedule_sha256"], "REBUILD_SCHEDULE_PIN")
    expected = physical.read(before_path)
    target = binding["retry_target"]
    record = expected["targets"][target]
    checkpoint = binding["checkpoint"]
    require(expected["active_attempt"] is None and record["blocked"] is True
            and native.instant(record["retry_not_before"]) <= now()
            and record.get("symbol_checkpoint") == checkpoint, "REBUILD_BLOCKED_CHECKPOINT")
    scope = session_plan(plan, previous_session)
    policy_path, policy_pin = policy_for(scope, target)
    config = native.load_config(root / "config.json")
    service = native.Service(root, Path(plan["runtime_root"]), config)
    with retired.checkpoint_context(service, policy_path, policy_pin):
        physical_checkpoint = service.collection_checkpoint(target)
    if checkpoint is None:
        require(binding["schema"] == "qtrade.continuous-data-runtime-binding.v2"
                and physical_checkpoint is None and not record.get("attempts")
                and not (root / "versions" / target).exists()
                and not any((root / "initializing").glob(target + "-*")),
                "REBUILD_EMPTY_CHECKPOINT")
    else:
        require(physical_checkpoint is not None and physical_checkpoint["failed"] == 0
                and len(physical_checkpoint["completed"]) == checkpoint["completed"]
                and native.identity(physical_checkpoint["completed"]) == checkpoint["receipts_sha256"],
                "REBUILD_PHYSICAL_CHECKPOINT")
    record["blocked"] = False
    if physical.sha(state_path) == binding["schedule_sha256"]:
        native.write_json(state_path, expected)
    require(physical.read(state_path) == expected, "REBUILD_SCHEDULE_CAS")
    physical.create(receipt, {"state": "REBUILT_RUNTIME_RETRY_APPLIED", "target_day": target,
        "runtime_binding_sha256": plan["runtime_binding_sha256"], "plan_sha256": pin,
        "observed_at": now().isoformat(), "generation": str(session),
        "schedule_before_sha256": binding["schedule_sha256"], "schedule_after_sha256": physical.sha(state_path),
        "budget_sha256": binding["budget_sha256"], "changed_field": "blocked"})


def reconcile_generation(plan, pin, session):
    """Only the sole writer may retire a dead generation fence and recover state."""
    case, root = Path(plan["case"]), Path(plan["service_root"])
    fence = root / "schedule/exclusive-data-owner"
    if fence.exists():
        old = physical.read(fence / "owner.json")
        check_fence_binding(plan, pin, fence / "owner.json", old)
        owner = physical.process(old["owner"]["pid"])
        require(not owner or owner["start"] != old["owner"]["start"] or owner["state"] in ("Z", "X"),
                "OLD_OWNER_RUNNING")
        old_session = wire.checked_path(old["case"])
        require(old_session.parent == case / "generations", "OLD_SESSION_SCOPE")
        groups = {}
        for path in (old_session / "children").glob("*.json"):
            item = physical.read(path)
            groups[str(item["leader_pid"])] = physical.live_process_group(item["leader_pid"])
        require(not any(groups.values()), "OLD_CHILD_GROUP_RUNNING")
        if old["instance"] != plan["instance"]:
            apply_rebuild_retry(plan, pin, session, old_session)
        physical.create(session / "recovered-predecessor.json", {
            "old_fence": old, "groups": groups, "observed_at": now().isoformat(),
            "publication_pending": (root / "schedule/publication.json").exists(),
            "active_attempt": physical.read(root / "schedule/state.json")["active_attempt"]})
        fence.rename(session / "retired-predecessor-fence")
        physical.sync_directory(fence.parent)
        physical.sync_directory(session)
    elif plan.get("runtime_binding"):
        upgrade = plan["runtime_binding"].get("source_upgrade")
        release = (Path(upgrade["previous_binding_path"]).parent if upgrade
                   else execution_source(plan).parent)
        expected = (upgrade["previous_binding_sha256"] if upgrade else plan["runtime_binding_sha256"])
        receipt = release / "rebuild-retry.json"
        require(receipt.is_file() and physical.read(receipt)["runtime_binding_sha256"]
                == expected, "REBUILD_PREVIOUS_FENCE_REQUIRED")
    value = {"owner": physical.identity(), "plan_sha256": pin, "case": str(session),
             "instance": plan["instance"], "automatic_stale_eviction": False}
    fence.mkdir(mode=0o700)
    physical.create(fence / "owner.json", value)
    return value


def policy_for(plan, day):
    session = Path(plan["case"])
    record = physical.read(session / "days" / day / "day.json")
    path = Path(record["policy_path"])
    policy = retired.read_policy(path, record["policy_sha256"])
    require(day in policy["target_days"] and policy["service_root"] == plan["service_root"], "POLICY_SCOPE")
    return path, record["policy_sha256"]


def ensure_day(service, plan, pin, day):
    folder = Path(plan["case"]) / "days" / day
    path = folder / "day.json"
    if path.exists():
        record = physical.read(path)
        require(record["plan_sha256"] == pin and record["target_day"] == day, "DAY_IDENTITY")
        policy_for(plan, day)
        return
    template = retired.read_policy(Path(plan["retired_policy"]["path"]), plan["retired_policy"]["sha256"])
    policy = continuous.derive_policy(template, day, service.current["data_end"])
    policy["target_days"] = sorted(set(policy["target_days"]) | {
        value for value in service.state["targets"] if template["initial_accepted_base"]["end"] < value <= day
        and int(value[:4]) == template["refresh_year"]})
    policy_path = folder / "retired-policy.json"
    if policy_path.exists():
        require(physical.read(policy_path) == policy, "PARTIAL_DAY_POLICY_CHANGED")
    else:
        physical.create(policy_path, policy)
    physical.create(path, {"plan_sha256": pin, "target_day": day,
        "policy_path": str(policy_path), "policy_sha256": physical.sha(policy_path),
        "template_sha256": plan["retired_policy"]["sha256"],
        "actual_current": service.current, "created_at": now().isoformat()})


def observe_triggers(service, plan, pin):
    observed = service.now()
    if continuous.calendar_state(service.calendar, observed) != "AVAILABLE":
        return
    after = datetime.fromisoformat(service.current["data_end"]).date()
    day = after
    while day < observed.astimezone(continuous.base.ZONE).date():
        day += timedelta(days=1)
        if service.calendar.is_open(day):
            break
    if day == after or not service.calendar.is_open(day) or observed < natural.cutoff(day.isoformat()):
        return
    record_trigger(service, plan, pin, day, observed)


def record_trigger(service, plan, pin, day, observed):
    target = day.isoformat()
    path = Path(plan["base_case"]) / "triggers" / (target + ".json")
    if not path.exists():
        receipt = continuous.trigger(target, observed, service.current["data_end"],
                                     service.calendar.previous(day - timedelta(days=1)).isoformat(),
                                     service.state["active_attempt"])
        physical.create(path, {**receipt, "plan_sha256": pin, "owner": physical.identity()})


def validate_grant(grant, *, plan, pin, target, child_pid, began, ended):
    value, wait = grant.get("granted_monotonic_seconds"), grant.get("queue_elapsed_seconds")
    require(grant.get("schema") == GRANT_SCHEMA and grant.get("state") == "VENDOR_LEASE_GRANTED"
            and grant.get("plan_sha256") == pin and grant.get("target_day") == target
            and grant.get("phase") == "READINESS" and grant["child"]["pid"] == child_pid
            and type(value) in (int, float) and math.isfinite(value) and began <= value <= ended
            and type(wait) in (int, float) and math.isfinite(wait) and 0 <= wait <= value - began
            and grant.get("vendor_calls_before_grant") == 0, "READINESS_GRANT")


def probe(service, plan, pin, target, slot, writer):
    case, base_case = Path(plan["case"]), Path(plan["base_case"])
    source = execution_source(plan)
    folder = case / "readiness" / target / f"{slot:06d}"
    folder.mkdir(parents=True)
    argv = [sys.executable, "-B", "-m", STEP_MODULE, "--plan", str(base_case / "plan.json"),
            "--plan-sha256", pin, "--session", str(case), "--phase", "READINESS",
            "--service-root", plan["service_root"], "--target-day", target,
            "--attempt-id", f"readiness-{target}-{slot}", "--result", str(folder / "result.json"),
            "--batch-size", "20", "--probe-slot", str(slot)]
    began, grant, state = time.monotonic(), None, "COMPLETED"
    with (folder / "output.log").open("xb") as stream:
        process = native.subprocess.Popen(argv, cwd=source,
            env={**os.environ, "PYTHONPATH": str(source / "src"), "LIVE_TRADING_ENABLED": "false"},
            pass_fds=(writer.fileno(),), start_new_session=True, stdout=stream, stderr=stream)
        try:
            while process.poll() is None:
                path = folder / "vendor-grants/001.json"
                if path.exists():
                    grant = physical.read(path)
                    validate_grant(grant, plan=plan, pin=pin, target=target,
                                   child_pid=process.pid, began=began, ended=time.monotonic())
                service.health("RUNNING" if grant else "WAITING_VENDOR", target=target, child_pid=process.pid)
                if service.stop.is_set() or (grant and time.monotonic() - grant["granted_monotonic_seconds"] >= 60):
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
                validate_grant(grant, plan=plan, pin=pin, target=target,
                               child_pid=process.pid, began=began, ended=ended)
            outcome = {"state": state, "returncode": process.returncode,
                "elapsed_seconds": ended - began,
                "queue_elapsed_seconds": grant["queue_elapsed_seconds"] if grant else ended - began,
                "source_elapsed_seconds": ended - grant["granted_monotonic_seconds"] if grant else None,
                "vendor_grant_sha256": physical.sha(path) if grant else None,
                "observed_at": now().isoformat(), "live_group": physical.live_process_group(process.pid)}
            physical.create(folder / "outcome.json", outcome)
    queue.validate_probe_outcome(outcome)
    result = physical.read(folder / "result.json")
    require(result["target_day"] == target and result["plan_sha256"] == pin
            and result["vendor_grant_sha256"] == outcome["vendor_grant_sha256"], "READINESS_RESULT")
    return result, folder


def readiness(service, plan, pin, day, writer, *, collecting):
    case = Path(plan["case"])
    folder = case / "readiness" / day
    accepted = folder / "accepted.json"
    if accepted.exists():
        return True
    recorded = sorted(folder.glob("[0-9]*"))
    if recorded:
        attempt = recorded[-1] / "outcome.json"
        observed = physical.read(attempt)["observed_at"] if attempt.is_file() else None
        if observed and now() < native.instant(observed) + timedelta(seconds=plan["readiness_retry_seconds"]):
            return False
    slot = len(recorded)
    try:
        result, request = probe(service, plan, pin, day, slot, writer)
        if result["state"] == "FRESH_TARGET_DAY_SOURCE_READY":
            physical.create(accepted, {"plan_sha256": pin, "target_day": day,
                "probe_result": str(request / "result.json"),
                "probe_result_sha256": physical.sha(request / "result.json"),
                "outcome_sha256": physical.sha(request / "outcome.json"),
                "source_sha256": result["source_sha256"]})
            return True
        require(result["state"] == "COMPLETE_EMPTY_NOT_READY", "READINESS_CLASSIFICATION")
    except (OSError, ValueError, KeyError) as error:
        if collecting:
            service.fail(day, "CONTINUOUS_READINESS_FAILED", f"readiness-{day}-{slot}")
        physical.create(case / "readiness-errors" / (physical.uuid4().hex + ".json"),
            {"error_type": type(error).__name__, "observed_at": now().isoformat(),
             "target_day": day, "slot": slot})
    return False


def observe_closing_readiness(service, plan, pin, target, writer):
    """Make the same-day source available to PAPER while the older gap is collected."""
    observed = service.now()
    day = observed.astimezone(continuous.base.ZONE).date()
    closing = day.isoformat()
    if target > closing or not service.calendar.is_open(day) or observed < natural.cutoff(closing):
        return False
    record = service.state["targets"].get(closing, {})
    retry = record.get("retry_not_before")
    if target == closing and not record.get("blocked") and not (retry and observed < native.instant(retry)):
        return False
    record_trigger(service, plan, pin, day, observed)
    ensure_day(service, plan, pin, closing)
    readiness(service, plan, pin, closing, writer, collecting=False)
    return True


def operator_closed_day_readiness(service, plan, pin, writer):
    """Run one native source preflight for a closed session without unlocking its data job."""
    case = Path(plan["base_case"])
    path = case / "operator-closed-day-readiness.json"
    if not path.is_file():
        return False
    request_pin = physical.sha(path)
    receipt = case / "operator-readiness" / request_pin
    if (receipt / "started.json").exists() or (receipt / "result.json").exists():
        return False
    try:
        request = physical.read(path)
        day = request["target_day"]
        session = date.fromisoformat(day)
        observed = service.now()
        require(request["schema"] == "qtrade.operator-closed-day-readiness.v1"
                and request["basis"] == "EXPLICIT_OPERATOR_ACTION"
                and request["plan_sha256"] == pin
                and native.instant(request["observed_at"]) <= observed
                and session.isoformat() == day and service.current["data_end"] < day
                and service.calendar.is_open(session) and observed >= natural.cutoff(day),
                "CLOSED_DAY_READINESS_REQUEST")
    except (KeyError, TypeError, ValueError):
        physical.create(receipt / "result.json", {"state": "OPERATOR_READINESS_REJECTED",
            "request_sha256": request_pin, "observed_at": service.now().isoformat()})
        return False
    previous = f"generations/*/readiness/{day}"
    if any(case.glob(previous + "/accepted.json")):
        physical.create(receipt / "result.json", {"state": "ALREADY_ACCEPTED", "target_day": day,
            "request_sha256": request_pin, "observed_at": observed.isoformat()})
        return False
    latest = max((native.instant(physical.read(item)["observed_at"])
                  for item in case.glob(previous + "/[0-9]*/outcome.json")), default=None)
    if latest is not None and observed < latest + timedelta(seconds=plan["readiness_retry_seconds"]):
        return False
    receipt.mkdir(parents=True, exist_ok=True)
    archived = receipt / "request.json"
    if not archived.exists():
        queue.resume.copy_exact(path, archived, request_pin)
    require(physical.sha(archived) == request_pin, "CLOSED_DAY_REQUEST_PIN")
    physical.create(receipt / "started.json", {"request_sha256": request_pin, "target_day": day,
        "owner": physical.identity(), "generation": plan["case"], "observed_at": observed.isoformat(),
        "before_budget_sha256": physical.sha(case / "vendor-budget.json")})
    record_trigger(service, plan, pin, session, observed)
    ensure_day(service, plan, pin, day)
    accepted = readiness(service, plan, pin, day, writer, collecting=False)
    physical.create(receipt / "result.json", {"state": "SOURCE_READY" if accepted else "SOURCE_UNAVAILABLE",
        "request_sha256": request_pin, "target_day": day, "observed_at": service.now().isoformat(),
        "generation": plan["case"], "budget_sha256": physical.sha(case / "vendor-budget.json")})
    return True


@contextmanager
def commands(service, plan, pin, children):
    original_child, original_health, original_fail = service.child, service.health, service.fail
    original_popen = native.subprocess.Popen
    base_case, case = Path(plan["base_case"]), Path(plan["case"])

    def child(instance, target, phase):
        policy_for(plan, target)
        argv = [sys.executable, "-B", "-m", STEP_MODULE, "--plan", str(base_case / "plan.json"),
            "--plan-sha256", pin, "--session", str(case), "--service-root", "{service_root}",
            "--target-day", "{target_day}", "--attempt-id", "{attempt_id}", "--result", "{result_path}",
            "--batch-size", "{batch_size}"]
        config = instance.config
        instance.config = {**config, "command_argv": [*argv, "--phase", "COLLECT"],
                           "audit_argv": [*argv, "--phase", "AUDIT"]}
        try:
            return original_child(target, phase)
        finally:
            instance.config = config

    def health(instance, state, **kwargs):
        try:
            check_supervisor({**plan, "case": str(base_case)})
        except ValueError:
            instance.stop.set()
        if operator_stopped(plan):
            instance.stop.set()
        observe_triggers(instance, plan, pin)
        return original_health(state, **kwargs)

    def fail(instance, target, code, attempt_id, *, progressed=False):
        value = meter(plan, pin)._load()
        pause = value.get("daily_pause")
        child_pid = children[-1].pid if children else None
        if pause and pause["actor_pid"] == child_pid and continuous.budget_state(value, now()) == "WAITING_DAILY_BUDGET":
            record = instance.state["targets"].setdefault(target, {})
            event = {"at": now().isoformat(), "attempt_id": attempt_id,
                     "code": "WIRE_DAILY_BUDGET_EXHAUSTED", "original_error": code,
                     "retry_not_before": continuous.next_midnight(now()).isoformat()}
            record.setdefault("daily_budget_pauses", []).append(event)
            record["retry_not_before"] = event["retry_not_before"]
            instance.state["last_error"] = event
            instance.state["active_attempt"] = None
            instance.save()
        else:
            original_fail(target, code, attempt_id, progressed=progressed)

    def popen(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        children.append(process)
        physical.create(case / "children" / f"{process.pid}-{physical.uuid4().hex}.json", {
            "leader_pid": process.pid, "physical": physical.process(process.pid),
            "observed_at": now().isoformat(), "new_process_group": kwargs.get("start_new_session") is True})
        return process

    service.child, service.health, service.fail = (
        MethodType(child, service), MethodType(health, service), MethodType(fail, service))
    native.subprocess.Popen = popen
    try:
        yield
    finally:
        native.subprocess.Popen = original_popen
        del service.child, service.health, service.fail


def boundary_health(service, state, plan, pin):
    """Publish an honest unavailable-calendar heartbeat without Calendar.expected."""
    observed = service.now()
    value = {**native.AUTHORITY, "schema_version": native.PREFIX + "health.v1",
        "service": "unified-stock-daily", "state": state, "heartbeat_at": observed.isoformat(),
        "generated_at": observed.isoformat(), "heartbeat_ttl_seconds": 60,
        "target_day": None, "expected_complete_day": None,
        "baseline_data_end": service.config["start_after"],
        "last_qualified_day": service.current["data_end"],
        "current_version_id": service.current["version_id"], "attempt_total": service.state["attempt_total"],
        "universe_count": service.current["universe_count"], "qualification": "QUALIFIED_CURRENT",
        "consecutive_failures": 0, "target_attempts": 0, "retry_not_before": None,
        "last_attempt_id": service.state.get("last_attempt_id"),
        "last_error": service.state.get("last_error"), "progress": service.state.get("progress", {}),
        "plan_sha256": pin, "calendar": plan["calendar"], "retired_policy": plan["retired_policy"],
        "operation": "RETROSPECTIVE_DATA_EXTENSION"}
    native.write_json(service.public / "health.json", value)
    service.save()
    return value


def run_owner(plan, pin, session, journal):
    case, root, runtime = (Path(plan[key]) for key in ("case", "service_root", "runtime_root"))
    guards(plan)
    check_supervisor(plan)
    config = native.load_config(root / "config.json")
    require(all(config[key] == value for key, value in NATIVE_BOUNDS.items()), "NATIVE_BOUNDS")
    require(config["calendar_path"] == plan["calendar"]["path"]
            and config["calendar_sha256"] == plan["calendar"]["sha256"], "CALENDAR_CONFIG")
    active_plan = session_plan(plan, session)
    service, children, fence, handlers = None, [], None, {}
    try:
        with ExitStack() as stack:
            operator = stack.enter_context(native.writer_lease(runtime / LOCKS[1]))
            writer = stack.enter_context(native.writer_lease(runtime / LOCKS[0]))
            for handle, name in ((operator, LOCKS[1]), (writer, LOCKS[0])):
                physical.checked_lease(handle, runtime / name)
            if not (case / "handoff.json").exists():
                with admission_vendor(plan):
                    initial_handoff(plan, pin)
            meter(plan, pin)._load()
            fence = reconcile_generation(plan, pin, session)
            physical.create(session / "window.json", {"opened_at": now().isoformat(),
                "run_until": "OPERATOR_STOP", "plan_sha256": pin, "owner": physical.identity(),
                "supervisor": physical.read(case / "supervisor.json")["owner"]})
            physical.create(session / "owner-admitted.json", {"owner": physical.identity(),
                "plan_sha256": pin, "instance": plan["instance"], "authority": plan["authority"],
                "runtime_binding_sha256": plan.get("runtime_binding_sha256")})
            journal.admitted = True
            service = native.Service(root, runtime, config, lease=writer)
            service.recover_interrupted()
            for signum in (signal.SIGTERM, signal.SIGINT):
                handlers[signum] = signal.signal(signum, lambda *_: service.stop.set())
            physical.create(session / "reconciled.json", {"observed_at": now().isoformat(),
                "state_sha256": physical.sha(root / "schedule/state.json"),
                "budget_sha256": physical.sha(case / "vendor-budget.json"), "current": service.current})
            with commands(service, active_plan, pin, children):
                while not service.stop.is_set():
                    check_supervisor(plan)
                    if operator_stopped(plan):
                        service.stop.set()
                        break
                    for handle, name in ((operator, LOCKS[1]), (writer, LOCKS[0])):
                        physical.checked_lease(handle, runtime / name)
                    require(physical.read(root / "schedule/exclusive-data-owner/owner.json") == fence,
                            "FENCE_CHANGED")
                    journal.current_data_end = service.current["data_end"]
                    calendar_status = continuous.calendar_state(service.calendar, service.now())
                    if calendar_status != "AVAILABLE":
                        boundary_health(service, calendar_status, plan, pin)
                        service.stop.wait(10)
                        continue
                    observe_triggers(service, active_plan, pin)
                    operator_provider_retry(plan, pin)
                    budget_status = continuous.budget_state(meter(plan, pin)._load(), service.now())
                    if budget_status != "AVAILABLE":
                        service.health(budget_status)
                        service.stop.wait(10)
                        continue
                    if operator_closed_day_readiness(service, active_plan, pin, writer):
                        continue
                    target = native.next_missing(service.calendar, service.current["data_end"], service.now())
                    if target is None:
                        service.health("WAITING")
                        service.stop.wait(10)
                        continue
                    if int(target[:4]) != plan["retired_policy"]["refresh_year"]:
                        boundary_health(service, "WAITING_RETIRED_POLICY_VERSION", plan, pin)
                        service.stop.wait(10)
                        continue
                    if plan.get("runtime_binding") and observe_closing_readiness(
                            service, active_plan, pin, target, writer):
                        budget_status = continuous.budget_state(meter(plan, pin)._load(), service.now())
                        if budget_status != "AVAILABLE":
                            service.health(budget_status)
                            service.stop.wait(10)
                            continue
                    ensure_day(service, active_plan, pin, target)
                    record = service.state["targets"].get(target, {})
                    if record.get("blocked"):
                        service.health("BLOCKED", target=target)
                        service.stop.wait(10)
                        continue
                    if record.get("retry_not_before") and service.now() < native.instant(record["retry_not_before"]):
                        service.health("RETRY_WAIT", target=target)
                        service.stop.wait(10)
                        continue
                    if record.get("phase") != "AUDIT" and not readiness(
                            service, active_plan, pin, target, writer, collecting=True):
                        service.health("WAITING_SOURCE", target=target)
                        service.stop.wait(10)
                        continue
                    path, policy_pin = policy_for(active_plan, target)
                    with retired.checkpoint_context(service, path, policy_pin):
                        health = service.cycle()
                    physical.create(session / "cycles" / (physical.uuid4().hex + ".json"), {
                        "health": health, "current": service.current, "observed_at": now().isoformat(),
                        "plan_sha256": pin, "budget_sha256": physical.sha(case / "vendor-budget.json")})
                    service.stop.wait(1 if health["state"] == "RUNNING" else 10)
            journal.state = "OPERATOR_STOPPED" if operator_stopped(plan) else "OWNER_STOPPED"
    finally:
        if service:
            service.stop.set()
            journal.current_data_end = service.current["data_end"]
        for child in children:
            if child.poll() is None:
                native.terminate_child(child)
        groups = {str(child.pid): physical.live_process_group(child.pid) for child in children}
        if fence is not None:
            # Writer contexts have now exited. A surviving child still holds its inherited lease.
            leases = {name: sorted(physical.locks(runtime / name)) for name in LOCKS[:2]}
            active = physical.read(root / "schedule/state.json")["active_attempt"]
            quiet = (not any(groups.values()) and not any(leases.values()) and active is None
                     and not (root / "schedule/publication.json").exists())
            physical.create(session / "physical-cleanup.json", {"quiet": quiet, "groups": groups,
                "leases": leases, "active_attempt": active, "observed_at": now().isoformat()})
            if quiet:
                fence_path = root / "schedule/exclusive-data-owner"
                require(physical.read(fence_path / "owner.json") == fence, "FENCE_CHANGED")
                fence_path.rename(session / "released-fence")
                physical.sync_directory(fence_path.parent)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def supervisor(plan, pin):
    case, runtime = Path(plan["case"]), Path(plan["runtime_root"])
    source = execution_source(plan)
    guards(plan)
    native.require_local_lock_root(runtime)
    stopped, worker, handlers = False, None, {}

    def stop(*_):
        nonlocal stopped
        stopped = True
        if not operator_stopped(plan):
            physical.create(case / "operator-stop.json", {"observed_at": now().isoformat(),
                "basis": "ACTUAL_SUPERVISOR_SIGNAL", "supervisor": physical.identity()})

    with native.writer_lease(runtime / plan["supervisor"]["lease"]) as lease:
        physical.checked_lease(lease, runtime / plan["supervisor"]["lease"])
        prior = physical.read(case / "supervisor.json") if (case / "supervisor.json").exists() else None
        binding = plan.get("runtime_binding", {})
        if binding.get("schema") == "qtrade.continuous-data-runtime-binding.v2":
            upgrade = binding.get("source_upgrade")
            require(prior is not None and (
                    physical.sha(case / "supervisor.json") == binding["old_supervisor_sha256"]
                    or (prior["instance"] == plan["instance"]
                        and (prior.get("runtime_binding_sha256") == plan["runtime_binding_sha256"]
                             or (upgrade is not None
                                 and prior.get("runtime_binding_sha256") == upgrade["previous_binding_sha256"]
                                 and physical.sha(case / "supervisor.json")
                                 == upgrade["previous_supervisor_sha256"])))),
                    "REPLACEMENT_SUPERVISOR_CHANGED")
        if prior:
            physical.create(case / "supervisor-history" / (physical.uuid4().hex + ".json"), prior)
        native.write_json(case / "supervisor.json", {"plan_sha256": pin, "instance": plan["instance"],
            "owner": physical.identity(), "opened_at": now().isoformat(),
            "runtime_binding_sha256": plan.get("runtime_binding_sha256")})
        for signum in (signal.SIGTERM, signal.SIGINT):
            handlers[signum] = signal.signal(signum, stop)
        try:
            while not stopped and not operator_stopped(plan):
                require(physical.instance_identity() == plan["instance"], "INSTANCE_CHANGED")
                # Old owner health notices the supervisor identity change and retires itself.
                if any(physical.locks(runtime / name) for name in LOCKS[:2]):
                    native.write_json(case / "supervisor-health.json", {"state": "WAITING_PREVIOUS_OWNER_QUIET",
                        "observed_at": now().isoformat(), "owner": physical.identity()})
                    time.sleep(1)
                    continue
                if previous_owner_running(plan, pin):
                    native.write_json(case / "supervisor-health.json", {"state": "WAITING_PREVIOUS_OWNER_EXIT",
                        "observed_at": now().isoformat(), "owner": physical.identity()})
                    time.sleep(1)
                    continue
                session = case / "generations" / (now().strftime("%Y%m%dT%H%M%S") + "-" + physical.uuid4().hex)
                session.mkdir(parents=True)
                argv = [sys.executable, "-B", "-m", "scripts.run_continuous_daily_data_20261117",
                    "--plan", str(case / "plan.json"), "--plan-sha256", pin, "--owner", "--session", str(session)]
                with (session / "owner.log").open("xb") as log:
                    worker = subprocess.Popen(argv, cwd=source, start_new_session=True,
                        env={**os.environ, "PYTHONPATH": str(source / "src"), "LIVE_TRADING_ENABLED": "false"},
                        stdout=log, stderr=log)
                    physical.create(session / "worker-process.json", {"pid": worker.pid,
                        "physical": physical.process(worker.pid), "argv": argv, "started_at": now().isoformat()})
                    while worker.poll() is None and not stopped and not operator_stopped(plan):
                        physical.checked_lease(lease, runtime / plan["supervisor"]["lease"])
                        native.write_json(case / "supervisor-health.json", {"state": "RUNNING",
                            "observed_at": now().isoformat(), "worker": physical.process(worker.pid),
                            "session": str(session), "owner": physical.identity()})
                        time.sleep(1)
                    if worker.poll() is None:
                        native.terminate_child(worker)
                    physical.create(session / "worker-exit.json", {"returncode": worker.returncode,
                        "observed_at": now().isoformat(), "live_group": physical.live_process_group(worker.pid)})
                if stopped or operator_stopped(plan):
                    break
                until = time.monotonic() + plan["supervisor"]["restart_seconds"]
                while time.monotonic() < until and not stopped and not operator_stopped(plan):
                    native.write_json(case / "supervisor-health.json", {"state": "RESTART_WAIT",
                        "observed_at": now().isoformat(), "prior_session": str(session),
                        "prior_returncode": worker.returncode, "owner": physical.identity()})
                    time.sleep(1)
        finally:
            if worker and worker.poll() is None:
                native.terminate_child(worker)
            state = "OPERATOR_STOPPED" if stopped or operator_stopped(plan) else "SUPERVISOR_FAILED"
            native.write_json(case / "supervisor-health.json", {"state": state,
                "observed_at": now().isoformat(), "owner": physical.identity()})
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--owner", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--session", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    plan = load(args.plan, args.plan_sha256)
    if args.owner:
        require(args.session is not None, "SESSION_REQUIRED")
        with physical.owner_journal(args.session) as journal:
            journal.plan_sha256 = args.plan_sha256
            run_owner(plan, args.plan_sha256, args.session, journal)
    else:
        supervisor(plan, args.plan_sha256)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
