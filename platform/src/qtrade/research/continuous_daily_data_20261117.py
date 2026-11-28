"""Continuous DATA accounting and explicit calendar-day lifecycle decisions."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from qtrade.research import vendor_wire_budget_continuation_20261115 as continuation

base = continuation.previous
SCHEMA = "qtrade.continuous-data-wire-budget.v1"
DAILY_LIMIT = 48000


def require(condition, code):
    if not condition:
        raise ValueError("CONTINUOUS_" + code)


def initial_budget(snapshot, snapshot_sha, plan_sha, prior_plan_sha):
    snapshot = continuation.checked_path(snapshot)
    prior = continuation.read_snapshot(snapshot, snapshot_sha)
    require(prior["plan_sha256"] == prior_plan_sha != plan_sha, "BUDGET_LINEAGE")
    require(prior["stopped"] is False, "PREDECESSOR_STICKY_STOP")
    require(continuation.is_pin(plan_sha), "PLAN_PIN")
    return {
        "schema": SCHEMA,
        "plan_sha256": plan_sha,
        "case_root": str(snapshot.parent),
        "daily_limit": DAILY_LIMIT,
        "lifetime_limit": None,
        "run_until": "OPERATOR_STOP",
        "lineage": {
            "prior_path": str(snapshot),
            "prior_sha256": snapshot_sha,
            "prior_plan_sha256": prior_plan_sha,
            "prior_window_total_limit": prior["total_limit"],
            "carried_units": prior["rpc_upper_bound_total"],
        },
        "days": {
            day: {"carried_units": item["rpc_upper_bound"], "wire_calls": 0,
                  "rpc_upper_bound": item["rpc_upper_bound"]}
            for day, item in prior["days"].items()
        },
        "wire_calls_total": 0,
        "rpc_upper_bound_total": prior["rpc_upper_bound_total"],
        "last_observed_at": prior.get("last_observed_at"),
        "daily_pause": None,
        "stopped": False,
        "live_trading_enabled": False,
    }


class ContinuousWireBudget(base.WireBudget):
    """Keep the accepted transport instrumentation and pre-send debit contract."""

    def __init__(self, *args, total_limit=None, **kwargs):
        require(total_limit is None, "NO_LIFETIME_CAP")
        super().__init__(*args, **kwargs)

    def _load(self):
        path = continuation.checked_path(self.path)
        value = base.native.read_json(path)
        require(value["schema"] == SCHEMA and value["plan_sha256"] == self.plan_sha
                and value["daily_limit"] == DAILY_LIMIT and value["lifetime_limit"] is None
                and value["run_until"] == "OPERATOR_STOP"
                and value["live_trading_enabled"] is False
                and type(value["stopped"]) is bool, "BUDGET_IDENTITY")
        require(continuation.checked_path(value["case_root"]) == path.parent, "BUDGET_ROOT")
        lineage = value["lineage"]
        require(lineage["prior_sha256"] == self.prior_sha, "BUDGET_PRIOR_PIN")
        snapshot = continuation.checked_path(lineage["prior_path"])
        require(snapshot.parent == path.parent, "BUDGET_SNAPSHOT_ROOT")
        prior = continuation.read_snapshot(snapshot, self.prior_sha)
        require(prior["plan_sha256"] == lineage["prior_plan_sha256"] != self.plan_sha
                and prior["stopped"] is False
                and prior["total_limit"] == lineage["prior_window_total_limit"]
                and prior["rpc_upper_bound_total"] == lineage["carried_units"], "BUDGET_CARRY")
        require(set(prior["days"]) <= set(value["days"]), "BUDGET_DAY_REMOVED")
        units = wires = 0
        for day, item in value["days"].items():
            require(date.fromisoformat(day).isoformat() == day, "BUDGET_DAY")
            carried = prior["days"].get(day, {}).get("rpc_upper_bound", 0)
            require(set(item) == {"carried_units", "wire_calls", "rpc_upper_bound"}
                    and base.integer(item["carried_units"]) and item["carried_units"] == carried
                    and base.integer(item["wire_calls"])
                    and base.integer(item["rpc_upper_bound"])
                    and item["rpc_upper_bound"] == carried + item["wire_calls"] <= DAILY_LIMIT,
                    "BUDGET_BALANCE")
            units += item["rpc_upper_bound"]
            wires += item["wire_calls"]
        require(base.integer(value["rpc_upper_bound_total"])
                and base.integer(value["wire_calls_total"])
                and units == value["rpc_upper_bound_total"]
                and wires == value["wire_calls_total"], "BUDGET_TOTAL")
        require(not wires or bool(value.get("last_observed_at")), "BUDGET_WIRE_CLOCK")
        if prior.get("last_observed_at"):
            require(value.get("last_observed_at") is not None
                    and base.aware(value["last_observed_at"]) >= base.aware(prior["last_observed_at"]),
                    "BUDGET_CLOCK")
        pause = value.get("daily_pause")
        require(pause is None or (pause["day"] in value["days"]
                and value["days"][pause["day"]]["rpc_upper_bound"] == DAILY_LIMIT
                and base.integer(pause["actor_pid"]) and base.aware(pause["at"])), "BUDGET_PAUSE")
        return value

    def _debit(self, operation):
        import os

        self._guards()
        value = self._load()
        self._guards()
        base.require(not value["stopped"], "STICKY_STOP")
        observed = self.clock()
        base.require(observed.tzinfo is not None, "AWARE_CLOCK_REQUIRED")
        if value.get("last_observed_at"):
            base.require(observed >= base.aware(value["last_observed_at"]), "CLOCK_REGRESSION")
        day = observed.astimezone(base.ZONE).date().isoformat()
        item = value["days"].get(day, {"carried_units": 0, "wire_calls": 0, "rpc_upper_bound": 0})
        if item["rpc_upper_bound"] == DAILY_LIMIT:
            value.update(daily_pause={"day": day, "at": observed.isoformat(), "actor_pid": os.getpid()},
                         last_observed_at=observed.isoformat())
            base.native.write_json(self.path, value)
            raise ValueError("WIRE_DAILY_BUDGET_EXHAUSTED")
        value["days"][day] = {**item, "wire_calls": item["wire_calls"] + 1,
                               "rpc_upper_bound": item["rpc_upper_bound"] + 1}
        value.update(wire_calls_total=value["wire_calls_total"] + 1,
                     rpc_upper_bound_total=value["rpc_upper_bound_total"] + 1,
                     last_observed_at=observed.isoformat(), last_operation=operation)
        base.native.write_json(self.path, value)


def budget_state(value, observed):
    require(observed.tzinfo is not None, "AWARE_CLOCK")
    if value["stopped"]:
        return "BLOCKED_PROVIDER_OR_TRANSPORT_STOP"
    day = observed.astimezone(base.ZONE).date().isoformat()
    if value["days"].get(day, {}).get("rpc_upper_bound", 0) >= DAILY_LIMIT:
        return "WAITING_DAILY_BUDGET"
    return "AVAILABLE"


def trigger(day, observed, current, previous_day, active):
    scheduled = datetime.combine(date.fromisoformat(day), time(16, 30), base.ZONE)
    lag = (observed - scheduled).total_seconds()
    require(lag >= 0, "TRIGGER_NOT_DUE")
    natural = lag <= 60 and current == previous_day and active is None
    return {"state": "ACTUAL_SCHEDULED_1630_TRIGGER" if natural else "LATE_BACKFILL_TRIGGER",
            "target_day": day, "scheduled_at": scheduled.isoformat(),
            "observed_at": observed.isoformat(), "observation_lag_seconds": lag,
            "prior_required_data_end": previous_day, "actual_current_data_end": current,
            "prior_child_absent": active is None, "natural_trigger_passed": natural,
            "historical_backfill": not natural, "passed": True, "time_acceleration": False}


def calendar_state(calendar, observed):
    local = observed.astimezone(base.ZONE).date()
    return "AVAILABLE" if calendar.start <= local <= calendar.end else "WAITING_CALENDAR_VERSION"


def next_midnight(observed):
    local = observed.astimezone(base.ZONE)
    return datetime.combine(local.date() + timedelta(days=1), time(), base.ZONE)


def derive_policy(template, target, current):
    require(date.fromisoformat(target).year == template["refresh_year"] == 2026,
            "RETIRED_POLICY_VERSION_REQUIRED")
    result = {**template, "target_days": sorted(set(template["target_days"]) | {current, target})}
    require(result["target_days"] == sorted(set(result["target_days"])), "POLICY_TARGETS")
    return result
