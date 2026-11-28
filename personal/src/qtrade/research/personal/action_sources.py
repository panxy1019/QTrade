"""Immutable retrospective source observations; no economic or PIT admission."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import inspect
import math
from pathlib import Path
import time
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import inventory, plain_path, read_json, write_once

from .contract import digest, mainboard_code
from .fees import require
from .prepared_storage import StorageScope
from .study import preflight

SOURCES = ("src/qtrade/research/personal/action_sources.py","scripts/collect_personal_action_sources.py",
    "scripts/extend_dynamic_pool.py","scripts/collect_dynamic_pool.py","scripts/collect_pit_evidence.py",
    "src/qtrade/research/unified_daily_data.py","src/qtrade/research/dynamic_pool.py",
    "src/qtrade/research/personal/identity.py","scripts/run_personal_worker.py",
    "src/qtrade/research/personal/action_source_audit.py")
SDK_QUERY_SHA256 = "4a0c2fdc62f0161f47b52b9ff35690a5541db948ed0a2fcb719befa6f8f0bac7"


def build_plan(proposal: dict[str,Any]) -> dict[str,Any]:
    """Derive complete membership/year scope from pinned original metadata."""
    proposal = deepcopy(proposal)
    study = preflight(proposal)
    coverage = read_json(Path(proposal["coverage_audit"]["path"]))
    root = plain_path(Path(proposal["data_root"]))
    metadata = {name:{"sha256":pin} for name,pin in coverage["snapshot_pins"].items()}
    metadata.update({name:coverage["physical_files_checked"][name] for name in ("master.json","calendar.json")})
    for name,pin in metadata.items():
        path = plain_path(root/name)
        require(("bytes" not in pin or path.stat().st_size == pin["bytes"]) and
                file_hash(path) == pin["sha256"],"ACTION_SOURCE_SNAPSHOT_METADATA")
    contract = read_json(root/"contract.json")
    master = {r["code"]:r for r in read_json(root/"master.json")["rows"]}
    codes = sorted(code for code in contract["instruments"] if
        mainboard_code(code.replace(".","").upper()) and master[code].get("type") == "1")
    require(contract["dataset_id"] == coverage["dataset_id"] and len(codes) == coverage["mainboard_stock_instruments"],
            "ACTION_SOURCE_FIXED_MEMBERSHIP")
    years = sorted({str(year) for name,(start,end) in study["segments"].items() if name in {"valid","test"}
                    for year in range(int(start[:4]),int(end[:4])+1)})
    require(years and max(map(int,years)) <= datetime.now(timezone.utc).year,"ACTION_SOURCE_OBSERVED_YEARS_ONLY")
    source = Path(__file__).resolve().parents[4]
    body = {"schema_version":"qtrade.personal-action-acquisition-plan.v1",
        "purpose":"RETROSPECTIVE_VENDOR_SOURCE_OBSERVATIONS_NOT_PIT_OR_ECONOMIC_ADMISSION",
        "proposal":proposal,"dataset_root":str(root),"dataset_id":coverage["dataset_id"],"metadata_pins":metadata,
        "instruments":codes,"years":years,"execution_segments":["valid","test"],
        "requests":[dict(code=code,year=year,yearType="operate") for code in codes for year in years],
        "source_sha256":{**study["source_sha256"],**{name:file_hash(source/name) for name in SOURCES}},
        "historical_pit_certified":False,"personal_economic_admission":False,"research_submission_allowed":False,
        "live_trading_enabled":False}
    return {**body,"plan_id":digest(body)}


def collect_batch(vendor: Any,plan: dict[str,Any],output: Path,scope: StorageScope,*,
                  start: int,count: int,interval_seconds: float) -> dict[str,Any]:
    """One bounded anonymous-source batch; existing observations never replace."""
    from scripts.extend_dynamic_pool import capture_reference
    from .action_source_audit import parse_observation

    plan = deepcopy(plan)
    require(plan.get("plan_id") == digest({k:v for k,v in plan.items() if k != "plan_id"}) and
            plan["plan_id"] == build_plan(plan["proposal"])["plan_id"],"ACTION_SOURCE_PLAN_BINDING")
    scope.input_path(Path(plan["dataset_root"]))
    require(type(start) is int and type(count) is int and start >= 0 and count > 0 and
            start+count <= len(plan["requests"]) and type(interval_seconds) in {int,float} and
            math.isfinite(interval_seconds) and 0.1 <= interval_seconds <= 2,"ACTION_SOURCE_BATCH_BOUND")
    output = scope.destination(output,fresh=True)
    selected = plan["requests"][start:start+count]
    query_source = Path(inspect.getfile(vendor.query_dividend_data))
    query_pin = file_hash(query_source)
    output.mkdir()
    write_once(output/"plan.json",plan)
    (output/"observations").mkdir()
    entries = []
    for offset,request in enumerate(selected,start):
        began = time.monotonic()
        directory = output/"observations"/f"{offset:05d}-{request['code']}-{request['year']}"
        directory.mkdir()
        path = directory/"query_dividend_data.json"
        row = {"request":request,"path":path.relative_to(output).as_posix()}
        try:
            capture_reference(vendor,operation="query_dividend_data",request=request,evidence_root=directory)
            # Reject wrong request identities/years before another call can
            # consume a delayed reply from the same SDK socket.
            parse_observation(read_json(path),request,tax_rate_scenario="0")
            row["state"] = "COMPLETE_SDK_RESPONSE_NOT_EVENT_COVERAGE_CERTIFICATION"
        except Exception as error:
            row.update(state="FAILED",error_type=type(error).__name__)
        if path.is_file():
            row["pin"] = {"bytes":path.stat().st_size,"sha256":file_hash(path)}
        entries.append(row)
        if row["state"] == "FAILED":
            break
        if len(entries) % 100 == 0:
            print(digest({"completed_requests":len(entries),"expected_requests":len(selected)})+
                  f" source_requests={len(entries)}/{len(selected)}",flush=True)
        remaining = interval_seconds-(time.monotonic()-began)
        if remaining > 0:
            time.sleep(remaining)
    require(plan["plan_id"] == build_plan(plan["proposal"])["plan_id"] and file_hash(query_source) == query_pin,
            "ACTION_SOURCE_PLAN_OR_SDK_CHANGED_DURING_COLLECTION")
    complete = sum(r["state"] != "FAILED" for r in entries)
    attempted=len(entries)
    status = ("INCOMPLETE_VENDOR_RESPONSES_NOT_ADMITTED" if complete < count else
              "FULL_PLANNED_SDK_RESPONSES_OBSERVED_NOT_ADMITTED" if count == len(plan["requests"]) else
              "PARTIAL_SCOPE_OBSERVED_NOT_ADMITTED")
    body = {"schema_version":"qtrade.personal-action-source-batch.v2","plan_id":plan["plan_id"],"status":status,
        "source":"BaoStock query_dividend_data","provider_module":getattr(vendor,"__name__",None),
        "sdk_query_source_sha256":query_pin,"official_query_source_matches":query_pin == SDK_QUERY_SHA256,
        "expected_requests":len(plan["requests"]),"start_index":start,"attempted_requests":attempted,
        "requested_request_capacity":count,"unattempted_request_indexes":list(range(start+attempted,start+count)),
        "source_session_policy":"STOP_ON_FIRST_FAILED_RESPONSE_NEW_PROCESS_REQUIRED",
        "stop_reason":"FAILED_RESPONSE_REQUIRES_FRESH_PROCESS" if complete < attempted else None,
        "interval_seconds":interval_seconds,"selected_requests":selected[:attempted],"complete_responses":complete,
        "failed_responses":attempted-complete,"observations":entries,"files":inventory(output),
        "historical_pit_certified":False,"personal_economic_admission":False,"research_submission_allowed":False,
        "market_model_fitted_or_predicted":False,"market_portfolio_run":False,"live_trading_enabled":False}
    accepted = {**body,"batch_id":digest(body)}
    write_once(output/"source-batch.json",accepted)
    return accepted
