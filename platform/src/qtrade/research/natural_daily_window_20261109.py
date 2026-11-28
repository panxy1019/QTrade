"""Finite DATA window gates; original scheduling, capture, QA and publication remain."""
from __future__ import annotations

import math
import os
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts import run_unified_daily_service as native

ZONE = ZoneInfo("Asia/Shanghai")
BUDGET_SCHEMA = "qtrade.p04-natural-vendor-budget.v1"


def require(condition, code):
    if not condition:
        raise ValueError("NATURAL_" + code)


def cutoff(day):
    return datetime.combine(date.fromisoformat(day), time(16,30), ZONE)


def trigger(plan, day, now, current_end, active_attempt):
    """Pure evaluation; the production owner only supplies its actual UTC clock."""
    require(now.tzinfo is not None, "AWARE_CLOCK_REQUIRED")
    require(day in plan["future_days"], "TRIGGER_SCOPE")
    due = cutoff(day)
    lag = (now-due).total_seconds()
    require(lag >= 0, "TRIGGER_NOT_DUE")
    previous = plan["target_days"][plan["target_days"].index(day)-1]
    passed = lag <= 60 and current_end == previous and active_attempt is None
    return {"state":"ACTUAL_FUTURE_1630_TRIGGER" if passed else "NATURAL_TRIGGER_REJECTED",
        "target_day":day,"scheduled_at":due.isoformat(),"observed_at":now.isoformat(),
        "observation_lag_seconds":lag,"prior_required_data_end":previous,
        "actual_current_data_end":current_end,"prior_child_absent":active_attempt is None,
        "historical_backfill":False,"time_acceleration":False,"passed":passed,
        "live_trading_enabled":False,"paper_authority":False}


def readiness_slot(plan, day, now, opened_at):
    require(day in plan["target_days"] and now.tzinfo is not None, "READINESS_SCOPE")
    if day in plan["future_days"]:
        slots = [cutoff(day)+timedelta(seconds=seconds) for seconds in (0,5400,10800,16200)]
    else:
        slots = [opened_at+timedelta(seconds=5400*number) for number in range(4)]
    due = [number for number, instant in enumerate(slots) if instant <= now]
    return max(due) if due else None


def classify_readiness(record, day):
    """Empty complete responses wait; incomplete transport is an explicit failure."""
    from qtrade.research import dynamic_pool as pool

    pool._source_rows(record,code="sh.600000",start=day,end=day,adjustflag="3")
    if not record["rows"]:
        return "COMPLETE_EMPTY_NOT_READY"
    require(len(record["rows"]) == 1 and record["rows"][0]["date"] == day
            and pool.valid_bar(record["rows"][0]), "SOURCE_READINESS_INVALID")
    return "FRESH_TARGET_DAY_SOURCE_READY"


class VendorBudget:
    """Charge a conservative SDK pagination bound before every allowed call.

    This is this DATA owner's budget, not visibility of other vendor clients.
    A minimum 200-row page gives <=3 requests for an annual daily query, <=2
    for exact one-code metadata, and ceil(calendar_days/200)+1 for a calendar.
    Original source receipts and terminal-page completeness checks still apply.
    """
    def __init__(self, path, pin, verify_lease, *, clock=lambda:datetime.now(UTC)):
        self.path, self.pin = Path(path), pin
        self.verify_lease, self.clock = verify_lease, clock

    def stopped(self):
        value = native.read_json(self.path)
        return value.get("stopped") is True

    def debit(self, operation, units):
        self.verify_lease()
        require(os.environ.get("LIVE_TRADING_ENABLED","false").strip().lower() == "false", "LIVE_DISABLED_REQUIRED")
        value = native.read_json(self.path)
        require(value["schema"] == BUDGET_SCHEMA and value["plan_sha256"] == self.pin, "BUDGET_IDENTITY")
        require(not value.get("stopped"), "VENDOR_STICKY_STOP")
        observed = self.clock()
        require(observed.tzinfo is not None, "AWARE_CLOCK_REQUIRED")
        if value.get("last_observed_at"):
            require(observed >= datetime.fromisoformat(value["last_observed_at"]), "CLOCK_REGRESSION")
        day = observed.astimezone(ZONE).date().isoformat()
        require(type(units) is int and 1 <= units <= 100, "BUDGET_UNITS")
        used = value["days"].get(day,{"calls":0,"rpc_upper_bound":0})
        if (used["rpc_upper_bound"]+units > 48000 or value["rpc_upper_bound_total"]+units > 144000):
            value.update(stopped=True,stop_code="NATURAL_VENDOR_BUDGET_EXHAUSTED",last_observed_at=observed.isoformat())
            native.write_json(self.path,value)
            raise ValueError("NATURAL_VENDOR_BUDGET_EXHAUSTED")
        value["days"][day] = {"calls":used["calls"]+1,"rpc_upper_bound":used["rpc_upper_bound"]+units}
        value.update(calls_total=value["calls_total"]+1,rpc_upper_bound_total=value["rpc_upper_bound_total"]+units,
                     last_observed_at=observed.isoformat(),last_operation=operation)
        native.write_json(self.path,value)

    def deny(self, code):
        value = native.read_json(self.path)
        require(value["schema"] == BUDGET_SCHEMA and value["plan_sha256"] == self.pin, "BUDGET_IDENTITY")
        value.update(stopped=True,stop_code=code)
        native.write_json(self.path,value)
        raise ValueError(code)

    @staticmethod
    def weight(operation, args, kwargs):
        require(not args, "VENDOR_POSITIONAL_OR_CREDENTIAL_ARGUMENTS")
        if operation in {"login","logout"}:
            require(not kwargs, "VENDOR_POSITIONAL_OR_CREDENTIAL_ARGUMENTS")
            return 1
        if operation == "query_stock_basic":
            from qtrade.research.unified_daily_data import normalize_code
            require(set(kwargs) == {"code"} and normalize_code(kwargs["code"]) == kwargs["code"], "VENDOR_METADATA_SCOPE")
            return 2
        start,end = (date.fromisoformat(kwargs[key]) for key in ("start_date","end_date"))
        require(start <= end, "VENDOR_DATE_SCOPE")
        if operation == "query_trade_dates":
            require(set(kwargs) == {"start_date","end_date"} and (end-start).days < 15000, "VENDOR_CALENDAR_SCOPE")
            return math.ceil(((end-start).days+1)/200)+1
        from qtrade.research import dynamic_pool as pool
        from qtrade.research.unified_daily_data import normalize_code
        require(operation == "query_history_k_data_plus" and start.year == end.year
            and set(kwargs) == {"code","fields","start_date","end_date","frequency","adjustflag"}
            and normalize_code(kwargs["code"]) == kwargs["code"] and kwargs["fields"] == pool.FIELDS
            and kwargs.get("frequency") == "d" and kwargs.get("adjustflag") in {"1","3"}, "VENDOR_PRICE_SCOPE")
        return 3

    @contextmanager
    def vendor_context(self, vendor):
        allowed={"login","logout","query_stock_basic","query_trade_dates","query_history_k_data_plus"}
        names=[name for name in dir(vendor) if name in {"login","logout"} or name.startswith("query_")]
        originals={name:getattr(vendor,name) for name in names if callable(getattr(vendor,name))}
        require(allowed <= originals.keys(), "SDK_API_MISSING")

        def wrapper(name, function):
            def call(*args, **kwargs):
                if name not in allowed:
                    return self.deny("NATURAL_VENDOR_API_NOT_ALLOWED")
                self.debit(name,self.weight(name,args,kwargs))
                result=function(*args,**kwargs)
                if str(getattr(result,"error_code","0")) == "10001011":
                    self.deny("NATURAL_VENDOR_PROVIDER_DENIAL")
                if name.startswith("query_"):
                    page_size = getattr(result,"per_page_count",None)
                    require(type(page_size) in (int,str) and str(page_size).isdigit()
                            and int(page_size) >= 200, "SDK_PAGE_BOUND_CHANGED")
                    original_next=result.next

                    def next_page():
                        returned=original_next()
                        if str(getattr(result,"error_code","0")) == "10001011":
                            self.deny("NATURAL_VENDOR_PROVIDER_DENIAL")
                        return returned

                    result.next=next_page
                return result
            return call

        try:
            for name,function in originals.items():
                setattr(vendor,name,wrapper(name,function))
            yield vendor
        finally:
            for name,function in originals.items():
                setattr(vendor,name,function)


def initial_budget(pin):
    return {"schema":BUDGET_SCHEMA,"plan_sha256":pin,"days":{},"calls_total":0,
        "rpc_upper_bound_total":0,"stopped":False,"daily_limit":48000,"total_limit":144000,
        "scope":"THIS_EXCLUSIVE_DATA_OWNER_ONLY","live_trading_enabled":False}
