"""Operator-only DATA recovery following review of an exact Nov18 specification."""

import argparse
from contextlib import ExitStack
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from scripts import audit_data_business_retry_20261118 as audit
from scripts import prepare_data_business_retry_20261118 as prepare


CONTROL = ["/usr/bin/supervisorctl", "-c", "/etc/supervisor/supervisord.conf"]
OPERATION_CASE = audit.RESEARCH / "p08-data-login-recovery-20261118-v1"


def create(case, name, data):
    body = data if isinstance(data, bytes) else (json.dumps(data, indent=2) + "\n").encode()
    with (case / name).open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())


def matches(physical, identity):
    process = physical.process(identity["pid"])
    return bool(process and process["start"] == identity["start"] and process["state"] not in ("Z", "X"))


def wait_for(predicate, seconds, error):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if value := predicate():
            return value
        time.sleep(0.25)
    raise ValueError(error)


def control(action, case, timeout):
    result = subprocess.run([*CONTROL, action, audit.PROGRAM], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=timeout, check=False)
    create(case, f"{action}-result.json", dict(returncode=result.returncode,
           stdout=result.stdout.decode(errors="replace"), stderr=result.stderr.decode(errors="replace")))
    audit.require(result.returncode == 0, f"DATA_CONTROL_FAILED:{action}")


def protected_processes():
    return {role: audit.verify_process(dict(pid=pid, start=start, ppid=ppid))
            for role, (pid, start, ppid) in audit.PROTECTED.items()}


def approved_snapshot(spec):
    live = audit.preflight()
    audit.require(live["gate"] == "PREREQUISITES_OBSERVED" and live["instance"] == spec["instance"]
                  and live["owner"] == spec["owner"] and live["supervisor"] == spec["supervisor"]
                  and live["generation"] == spec["generation"]
                  and live["stable_schedule_sha256"] == spec["stable_schedule_sha256"]
                  and audit.clock(json.loads(live["schedule"]["original_json"])["last_observed_at"])
                  >= audit.clock(spec["schedule_last_observed_at"])
                  and live["budget"]["sha256"] == spec["budget_sha256"]
                  and live["metadata"]["accepted_manifest_sha256"] == spec["metadata_manifest_sha256"]
                  and live["provider_proof"]["path"] == spec["provider_proof"]["path"]
                  and live["provider_proof"]["sha256"] == spec["provider_proof"]["sha256"],
                  "LIVE_SNAPSHOT_DIFFERS_FROM_REVIEWED_SPEC")
    audit.require(audit.clock(live["observed_at"]).astimezone(
        audit.ZoneInfo("Asia/Shanghai")).date().isoformat() == audit.TARGET, "CACHE_DAY_CHANGED")
    return live


def apply(spec_path, spec_sha):
    require = audit.require
    spec_raw = audit.file_bytes(spec_path, spec_sha)
    spec = json.loads(spec_raw)
    require(spec["schema"] == "qtrade.p08-data-business-retry.20261118.v1"
            and spec["target_day"] == audit.TARGET and spec["plan_sha256"] == audit.PLAN_PIN
            and spec["changed_field"] == f"targets.{audit.TARGET}.blocked"
            and spec["live_trading_enabled"] is False and spec["program"] == audit.PROGRAM
            and spec["program_config_sha256"] == audit.PROGRAM_CONFIG_PIN
            and spec["operation_case"] == str(OPERATION_CASE), "OPERATOR_SPEC_SCOPE")
    for module, name in ((audit, "audit"), (prepare, "prepare")):
        audit.file_bytes(Path(module.__file__).resolve(), spec["tool_sha256"][name])
    audit.file_bytes(Path(__file__).resolve(), spec["tool_sha256"]["apply"])

    live = approved_snapshot(spec)
    entry, plan = audit.load_entry()
    from qtrade.research import unified_daily_data as daily

    physical, native = entry.physical, entry.native
    root, runtime = (Path(plan[key]) for key in ("service_root", "runtime_root"))
    generation = Path(live["generation"])
    state_path, budget_path = Path(live["schedule"]["path"]), Path(live["budget"]["path"])
    fence_path = root / "schedule/exclusive-data-owner"
    supervisor_lease = runtime / plan["supervisor"]["lease"]
    marker = audit.DATA_CASE / "operator-stop.json"
    OPERATION_CASE.mkdir()
    case = OPERATION_CASE
    create(case, "operator-plan.json", spec_raw)
    create(case, "live-preflight.json", live)
    schedule = live["schedule"]
    create(case, "original-running-schedule.json", schedule["original_json"].encode())
    for name, artifact in (("budget", live["budget"]), ("provider-proof", live["provider_proof"])):
        create(case, f"original-{name}.json", audit.file_bytes(Path(artifact["path"]), artifact["sha256"]))
    create(case, "explicit-stop-intent.json", {"spec_sha256": spec_sha, "program": audit.PROGRAM,
           "observed_at": datetime.now(UTC).isoformat(), "owner": audit.OLD_OWNER,
           "supervisor": audit.OLD_SUPERVISOR})
    physical.sync_directory(case)
    physical.sync_directory(case.parent)

    control("stop", case, 45)
    wait_for(lambda: not any(matches(physical, item) for item in (audit.OLD_SUPERVISOR, audit.OLD_OWNER)),
             10, "DATA_PROCESSES_REMAIN")
    require(audit.document(generation / "physical-cleanup.json")["quiet"] is True
            and audit.document(generation / "owner-result.json")["admitted"] is True,
            "OWNER_DID_NOT_REPORT_QUIET_STOP")
    marker_raw = audit.file_bytes(marker)
    marker_data = json.loads(marker_raw)
    require(marker_data["basis"] == "ACTUAL_SUPERVISOR_SIGNAL"
            and all(marker_data["supervisor"][key] == audit.OLD_SUPERVISOR[key] for key in ("pid", "start")),
            "STOP_MARKER_IDENTITY")
    with ExitStack() as stack:
        for name in reversed(entry.LOCKS[:2]):
            lease = stack.enter_context(native.writer_lease(runtime / name))
            physical.checked_lease(lease, runtime / name)
        state_raw = audit.file_bytes(state_path)
        state_pin = audit.digest(state_raw)
        budget_raw = audit.file_bytes(budget_path, spec["budget_sha256"])
        metadata, stock_codes = audit.verify_retained(root, json.loads(state_raw),
                                                      entry.meter(plan, audit.PLAN_PIN)._load(), daily)
        proof = audit.validate_provider(Path(spec["provider_proof"]["path"]),
                                       failed_at=audit.clock(audit.EXPECTED_FAILURE),
                                       observed_at=datetime.now(UTC), pool_codes=stock_codes)
        require(proof is not None and proof["sha256"] == spec["provider_proof"]["sha256"], "PROVIDER_PROOF_CHANGED")
        require(protected_processes() == live["protected_processes"], "PROTECTED_PROCESS_CHANGED")
        quiet = dict(old_supervisor_absent=not matches(physical, audit.OLD_SUPERVISOR),
                     old_owner_absent=not matches(physical, audit.OLD_OWNER),
                     supervisor_lease_empty=not physical.locks(supervisor_lease), fence_released=not fence_path.exists(),
                     publication_pending=(root / "schedule/publication.json").exists(), actor_pid=os.getpid(),
                     child_groups=[item.name for item in (generation / "children").glob("*.json")
                                   if physical.live_process_group(audit.document(item)["leader_pid"])],
                     writer_leases={name: sorted(physical.locks(runtime / name)) for name in entry.LOCKS[:2]})
        observed = datetime.now(UTC).isoformat()
        after_raw = prepare.prepare_state(state_raw, budget_raw, state_sha256=state_pin,
                                          specification=spec, observed_at=observed,
                                          metadata=metadata, quiet=quiet)
        create(case, "original-quiet-schedule.json", state_raw)
        create(case, "quiet-reconciliation.json", {"quiet": quiet, "observed_at": observed,
               "state_sha256": audit.digest(state_raw), "budget_sha256": audit.digest(budget_raw),
               "metadata_manifest_sha256": metadata["accepted_manifest_sha256"]})
        create(case, "prepared-state.json", after_raw)
        create(case, "operator-stop-original.json", marker_raw)
        audit.file_bytes(audit.PROGRAM_CONFIG, audit.PROGRAM_CONFIG_PIN)
        audit.file_bytes(state_path, state_pin)
        audit.file_bytes(budget_path, spec["budget_sha256"])
        audit.file_bytes(marker, audit.digest(marker_raw))
        physical.sync_directory(case)
        temporary = state_path.with_name(".state-business-retry-" + uuid4().hex)
        create(temporary.parent, temporary.name, after_raw)
        os.replace(temporary, state_path)
        physical.sync_directory(state_path.parent)
        audit.file_bytes(state_path, audit.digest(after_raw))
        audit.file_bytes(budget_path, spec["budget_sha256"])
        create(case, "cas-result.json", {"observed_at": datetime.now(UTC).isoformat(), "spec_sha256": spec_sha,
               "state_before_sha256": state_pin, "state_after_sha256": audit.digest(after_raw),
               "changed_field": spec["changed_field"], "budget_before_and_after_sha256": spec["budget_sha256"]})
        physical.sync_directory(case)
        marker.rename(case / "operator-stop-released.json")
        physical.sync_directory(marker.parent)
        physical.sync_directory(case)

    require(not physical.locks(supervisor_lease)
            and all(not physical.locks(runtime / name) for name in entry.LOCKS[:2]), "LOCK_REACQUIRED")
    audit.file_bytes(audit.PROGRAM_CONFIG, audit.PROGRAM_CONFIG_PIN)
    require(protected_processes() == live["protected_processes"], "PROTECTED_PROCESS_CHANGED")
    control("start", case, 15)

    def admission():
        sup = audit.document(audit.DATA_CASE / "supervisor.json")["owner"]
        if not matches(physical, sup) or sup["start"] == audit.OLD_SUPERVISOR["start"]:
            return None
        try:
            fence = audit.document(fence_path / "owner.json")
        except ValueError as error:
            if str(error).startswith("FILE_IDENTITY:") and not (fence_path / "owner.json").exists():
                return None
            raise
        owner = fence["owner"]
        if not matches(physical, owner) or owner["start"] == audit.OLD_OWNER["start"]:
            return None
        require(fence["plan_sha256"] == audit.PLAN_PIN and fence["instance"] == plan["instance"]
                and Path(fence["case"]).parent == audit.DATA_CASE / "generations"
                and fence["case"] != str(generation), "NEW_OWNER_FENCE_SCOPE")
        audit.verify_process({**sup, "ppid": audit.OLD_SUPERVISOR["ppid"]})
        audit.verify_process({**owner, "ppid": sup["pid"]})
        if any(physical.locks(runtime / name) != {owner["pid"]} for name in entry.LOCKS[:2]):
            return None
        return {"supervisor": sup, "fence": fence}

    admitted = wait_for(admission, 25, "ORIGINAL_SERVICE_ADMISSION_NOT_OBSERVED")
    require(protected_processes() == live["protected_processes"], "PROTECTED_PROCESS_CHANGED")
    result = dict(state="SAME_DATA_SERVICE_RESTART_ADMITTED", spec_sha256=spec_sha, **admitted)
    create(case, "restart-result.json", result)
    physical.sync_directory(case)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--explicit-data-retry", action="store_true", required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--reviewed-spec-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(apply(args.spec, args.reviewed_spec_sha256)))
