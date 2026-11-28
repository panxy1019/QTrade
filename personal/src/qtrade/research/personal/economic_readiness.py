"""Read-only original-source readiness; never an execution or account grant."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from qtrade.research import dynamic_pool
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import plain_path, read_json

from .contract import digest, mainboard_code
from .data_audit import _relative, _valid_basis, canonical_day
from .fees import require
from .study import preflight

GAP_KEYS = ("adjacent_factor_change","listed_missing_valuation","delisted_without_observed_price")


def audit_readiness(proposal: dict[str,Any]) -> dict[str,Any]:
    """Recheck retained originals and derive dated acquisition requests.

    Factor transitions are evidence requests, never inferred dividends/bonus
    shares. Missing marks are potential held-asset gaps, not actual held losses.
    This bounded audit does not implement a vendor action-coverage reader or
    market dispatcher and deliberately cannot mint a market task/admission.
    """
    import pyarrow.parquet as pq

    proposal = deepcopy(proposal)
    study = preflight(proposal)
    coverage = read_json(Path(proposal["coverage_audit"]["path"]))
    labels = read_json(Path(proposal["h5_audit"]["path"]))
    root = plain_path(Path(proposal["data_root"]))
    pins = coverage["snapshot_pins"]
    expected = dict(coverage["physical_files_checked"])
    require(not set(expected) & set(pins),"READINESS_CONTROL_FILE_COLLISION")
    expected.update({name:{"sha256":pin} for name,pin in pins.items()})

    def verify_bytes() -> None:
        for name,pin in expected.items():
            _relative(name)
            path = plain_path(root/name)
            require(path.is_relative_to(root) and path.is_file() and
                    ("bytes" not in pin or path.stat().st_size == pin["bytes"]) and
                    file_hash(path) == pin["sha256"],"READINESS_SNAPSHOT_BYTES")

    verify_bytes()
    contract,manifest = read_json(root/"contract.json"),read_json(root/"manifest.json")
    master = {r["code"]:r for r in read_json(root/"master.json")["rows"]}
    codes = sorted(code for code in contract["instruments"] if
        mainboard_code(code.replace(".","").upper()) and master[code].get("type") == "1")
    calendar = contract["sessions"]
    entries = read_json(root/"calendar.json")["rows"]
    if all(type(row) is str for row in entries):
        observed_calendar = entries
    else:
        require(all(type(row) is dict and {"calendar_date","is_trading_day"} <= set(row) and
                    row["is_trading_day"] in {"0","1"} and canonical_day(row["calendar_date"]) == row["calendar_date"]
                    for row in entries),"READINESS_CALENDAR_RECORDS")
        dates = [row["calendar_date"] for row in entries]
        require(dates == sorted(set(dates)),"READINESS_CALENDAR_RECORDS")
        observed_calendar = [row["calendar_date"] for row in entries if row["is_trading_day"] == "1"]
    require(contract["dataset_id"] == coverage["dataset_id"] and len(codes) == coverage["mainboard_stock_instruments"] and
            set(coverage["physical_files_checked"]) == {"master.json","calendar.json",*(f"daily/{c}.parquet" for c in codes)} and
            all(manifest["files"][name] == pin for name,pin in coverage["physical_files_checked"].items()) and
            observed_calendar == calendar,"READINESS_SOURCE_BINDING")
    execution_segments = ["valid","test"]
    execution_days = {r["date"] for r in coverage["daily_counts"] if any(
        start <= r["date"] <= end for name,(start,end) in study["segments"].items() if name in execution_segments)}
    require(bool(execution_days),"READINESS_EMPTY_EXECUTION_RANGE")
    observed = {day:Counter({key:0 for key in GAP_KEYS}) for day in execution_days}
    transitions,valuation = [],defaultdict(list)
    for code in codes:
        rows = pq.read_table(root/f"daily/{code}.parquet").to_pylist()
        require([r["date"] for r in rows] == calendar and all(r["instrument"] == code for r in rows),
                "READINESS_SOURCE_GRID")
        previous = None
        for row in rows:
            day = row["date"]
            if day in execution_days:
                raw = row.get("raw_valid") is True and dynamic_pool.valid_bar(row)
                changed = bool(previous and _valid_basis(row) and _valid_basis(previous) and
                    abs(float(row["factor"])-float(previous["factor"])) > 1e-8)
                if changed:
                    transitions.append(dict(instrument=code.replace(".","").upper(),session=day,
                        previous_session=previous["date"],previous_factor=float(previous["factor"]),factor=float(row["factor"])))
                findings = dict(adjacent_factor_change=changed,
                    listed_missing_valuation=row.get("candidate") is True and row.get("list_state") == "LISTED" and not raw,
                    delisted_without_observed_price=row.get("list_state") == "DELISTED" and not raw)
                for key,value in findings.items():
                    observed[day][key] += value
                    if value and key != "adjacent_factor_change":
                        valuation[(code.replace(".","").upper(),key.upper())].append(day)
            previous = row
    for row in coverage["daily_counts"]:
        if row["date"] in execution_days:
            require(all(observed[row["date"]][key] == row[key] for key in GAP_KEYS),"READINESS_GAP_RECONCILIATION")
    verify_bytes()
    for name in ("coverage_audit","h5_audit"):
        require(file_hash(Path(proposal[name]["path"])) == proposal[name]["sha256"],"READINESS_AUDIT_CHANGED")
    segments = {}
    for name,(start,end) in study["segments"].items():
        selected = [r for r in coverage["daily_counts"] if start <= r["date"] <= end]
        segments[name] = {"sessions":len(selected),"mainboard_instrument_sessions":sum(r["mainboard_members"] for r in selected),
            **{key:sum(r[key] for r in selected) for key in GAP_KEYS},
            "learning_rows_after_endpoint_purge":labels["segment_counts"][name]["learning_rows_after_endpoint_purge"]}
    nonempty = all(v["learning_rows_after_endpoint_purge"] > 0 for v in segments.values())
    gates = {
        "fixed_source_bytes":{"state":"VERIFIED","blocker":None},
        "h5_learning_rows":{"state":"VERIFIED" if nonempty else "BLOCKED","blocker":None if nonempty else "EMPTY_H5_SEGMENT"},
        "corporate_actions":{"state":"BLOCKED","blocker":"REAL_ACTION_COVERAGE_ORIGINALS_AND_READER_NOT_ADMITTED"},
        "held_asset_valuation":{"state":"BLOCKED","blocker":"REAL_HELD_MARKS_AND_FINAL_SETTLEMENT_COVERAGE_NOT_ADMITTED"},
        "market_preparation":{"state":"BLOCKED","blocker":"REAL_SOURCE_PHYSICAL_PREPARATION_AND_RECORDER_NOT_ADMITTED"},
        "market_dispatch":{"state":"BLOCKED","blocker":"REAL_MARKET_TASK_ADMISSION_AND_DISPATCH_NOT_IMPLEMENTED"},
        "theme_membership":{"state":"C0_SHARED_UNKNOWN_BUCKET_ONLY","blocker":None}}
    if study["theme_budget_mode"] != "C0_UNKNOWN_ALL_NAMES_CORRELATED":
        gates["theme_membership"] = {"state":"BLOCKED","blocker":"HISTORICAL_THEME_MEMBERS_AND_CORRELATION_GROUPS_NOT_CERTIFIED"}
    source = Path(__file__).resolve().parents[4]
    body = {"schema_version":"qtrade.personal-economic-source-readiness.v1",
        "status":"SOURCE_GAPS_MEASURED_NO_ECONOMIC_ADMISSION","proposal":proposal,"preflight_id":study["preflight_id"],
        "dataset_root":str(root),"dataset_id":coverage["dataset_id"],"snapshot_pins":pins,
        "scope":coverage["scope"],"execution_segments":execution_segments,"segment_coverage":segments,
        "source_verification":{"files_checked":len(expected),"file_pins":expected,
            "meaning":"FIXED_BYTES_MATCH_RETAINED_AUDIT_NOT_VENDOR_OR_PIT_RECERTIFICATION"},
        "factor_transition_requests":sorted(transitions,key=lambda r:(r["instrument"],r["session"])),
        "valuation_requests":[dict(instrument=code,kind=kind,sessions=days) for (code,kind),days in sorted(valuation.items())],
        "gates":gates,"blockers":[v["blocker"] for v in gates.values() if v["blocker"]],
        "source_sha256":{**study["source_sha256"],**{name:file_hash(source/name) for name in
            ("src/qtrade/research/personal/economic_readiness.py","scripts/audit_personal_economic_readiness.py")}},
        "limitations":["FACTOR_TRANSITIONS_DO_NOT_IDENTIFY_ACTION_TERMS_OR_PROVE_COMPLETE_EVENT_COVERAGE",
            "GAPS_ARE_POTENTIAL_HELD_EXPOSURES_NOT_AN_EXECUTED_PORTFOLIO_OR_REALIZED_LOSS",
            "EMPTY_EVENT_TABLE_OR_EDITED_BOOLEAN_CANNOT_CERTIFY_REAL_SOURCE_COVERAGE",
            "READINESS_IS_NOT_AN_EXECUTABLE_TASK_OR_PREPARATION_PROFILE","ALL_2026_IS_PREVIOUSLY_OBSERVED_HISTORY"],
        "fee_status":study["fee_status"],"risk_status":study["risk_status"],"historical_pit_certified":False,
        "personal_economic_admission":False,"research_submission_allowed":False,"market_task_emitted":False,
        "market_model_fitted_or_predicted":False,"market_portfolio_run":False,"paper_admission":False,"live_trading_enabled":False}
    return {**body,"readiness_id":digest(body)}
