"""Prepare the Nov18 one-field schedule transition without writing anything."""

import json

from scripts import audit_data_business_retry_20261118 as audit


WRITER_LEASES = ("unified-daily.lock", "unified-daily-recovery-operator.lock")


def prepare_state(state_raw, budget_raw, *, state_sha256, specification, observed_at, metadata, quiet):
    """Allow one pinned business unblock after stop and independent reconciliation."""
    require = audit.require
    require(specification["target_day"] == audit.TARGET
            and specification["plan_sha256"] == audit.PLAN_PIN
            and specification["changed_field"] == f"targets.{audit.TARGET}.blocked",
            "PLAN_SCOPE")
    require(audit.digest(state_raw) == state_sha256, "STATE_CAS_PIN")
    require(audit.digest(budget_raw) == specification["budget_sha256"], "BUDGET_CAS_PIN")
    now = audit.clock(observed_at)
    require(now >= audit.clock(specification["retry_not_before"]), "RETRY_TIME_PENDING")
    require(now.astimezone(audit.ZoneInfo("Asia/Shanghai")).date().isoformat() == audit.TARGET,
            "EXACT_METADATA_CACHE_DAY_CHANGED")
    require(quiet["old_supervisor_absent"] is True and quiet["old_owner_absent"] is True
            and quiet["supervisor_lease_empty"] is True and quiet["fence_released"] is True
            and quiet["publication_pending"] is False and quiet["child_groups"] == [], "DATA_NOT_QUIET")
    actor = quiet["actor_pid"]
    require(type(actor) is int and actor > 0
            and quiet["writer_leases"] == {name: [actor] for name in WRITER_LEASES},
            "EXCLUSIVE_DUAL_WRITER_LEASE_REQUIRED")
    require(metadata["accepted"] == 4286 and metadata["requested"] == 4423
            and metadata["accepted_manifest_sha256"] == specification["metadata_manifest_sha256"],
            "RETAINED_METADATA_CHANGED")

    state, budget = json.loads(state_raw), json.loads(budget_raw)
    require(audit.stable_schedule(state) == specification["stable_schedule_sha256"]
            and audit.clock(state["last_observed_at"]) >= audit.clock(specification["schedule_last_observed_at"]),
            "SCHEDULE_CHANGED_AFTER_READBACK")
    record = state["targets"][audit.TARGET]
    require(state["schema_version"] == "qtrade.unified-daily.schedule.v1"
            and state["active_attempt"] is None and record == specification["target_record"]
            and record["blocked"] is True and record.get("symbol_checkpoint") is None
            and not record.get("completed_at"), "STATE_SCOPE")
    require(audit.clock(record["retry_not_before"]) == audit.clock(specification["retry_not_before"]),
            "RETRY_CLOCK_CHANGED")
    require(budget["schema"] == "qtrade.continuous-data-wire-budget.v1"
            and budget["plan_sha256"] == audit.PLAN_PIN and budget["live_trading_enabled"] is False
            and budget["stopped"] is False and budget["daily_limit"] == 48000
            and budget["days"][audit.TARGET]["rpc_upper_bound"] == 6879,
            "ORIGINAL_BUDGET_SCOPE")
    record["blocked"] = False
    return (json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
