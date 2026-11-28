"""Closed real-source acquisition plumbing; providers here are synthetic."""

from copy import deepcopy
from pathlib import Path

import pytest

from qtrade.research.personal import action_sources
from qtrade.research.personal.prepared_storage import StorageScope
from test_personal_economic_readiness import proposal as proposal
from test_personal_data_audit import snapshot as snapshot
from test_personal_label_audit import base as base
from test_personal_prepared_storage import storage as storage


class Response:
    fields = ["code","dividPreNoticeDate","dividAgmPumDate","dividPlanAnnounceDate","dividPlanDate",
              "dividRegistDate","dividOperateDate","dividPayDate","dividStockMarketDate",
              "dividCashPsBeforeTax","dividCashPsAfterTax","dividStocksPs","dividCashStock","dividReserveToStockPs"]
    error_code,error_msg,per_page_count = "0","success",200
    def __init__(self,code,partial=False):
        self.data = [[code,"","2026-10-01","2026-09-28","2026-10-20","2026-10-30","2026-11-02",
                     "2026-11-03","","0.41","0.369或0.41","0.000000","10派4.1元（含税，扣税后3.69或4.1元）",""]]
        if partial:
            self.data *= 200
        self.index = 0
    def next(self):
        self.index += 1
        return self.index == 1
    def get_row_data(self):
        return self.data[0]


class Vendor:
    __name__ = "SYNTHETIC_VENDOR_NOT_BAOSTOCK"
    def __init__(self,partial=False):
        self.partial = partial
    def query_dividend_data(self,**request):
        return Response(request["code"],self.partial)


@pytest.mark.parametrize("failure",["receive","wrong_year","wrong_code"])
def test_failed_response_stops_before_another_request_and_records_unattempted_capacity(proposal,storage,failure):
    class BrokenSession(Vendor):
        def __init__(self):self.calls=[]
        def query_dividend_data(self,**request):
            self.calls.append(request)
            value=Response(request["code"])
            if failure=="receive":
                value.error_code,value.error_msg="10002007","SYNTHETIC_RECEIVE_ERROR"
                value.fields,value.data=[],[]
            elif failure=="wrong_year":value.data[0][6]="2025-11-03"
            else:value.data[0][0]="sh.600999"
            return value
    vendor=BrokenSession()
    plan=action_sources.build_plan(proposal)
    root=storage.runtime_root/"broken-session"
    result=action_sources.collect_batch(vendor,plan,root,scope_for(storage,proposal),start=0,count=3,interval_seconds=.1)
    assert len(vendor.calls)==1
    assert result["schema_version"]=="qtrade.personal-action-source-batch.v2"
    assert result["requested_request_capacity"]==3 and result["attempted_requests"]==1
    assert result["unattempted_request_indexes"]==[1,2]
    assert result["selected_requests"]==plan["requests"][:1]
    assert result["failed_responses"]==1 and result["complete_responses"]==0
    assert result["stop_reason"]=="FAILED_RESPONSE_REQUIRES_FRESH_PROCESS"
    assert len(list((root/"observations").glob('*/query_dividend_data.json')))==1


def scope_for(storage,proposal):
    return StorageScope(storage.runtime_root,(*storage.read_only_roots,Path(proposal["data_root"])),storage.protected_roots)


def test_plan_uses_whole_fixed_mainboard_and_declared_execution_years(proposal):
    plan = action_sources.build_plan(proposal)
    assert plan["instruments"] == ["sh.600000","sh.600001","sz.000001"]
    assert plan["years"] == ["2026"]
    assert plan["requests"] == [{"code":c,"year":"2026","yearType":"operate"} for c in
                               ["sh.600000","sh.600001","sz.000001"]]
    assert plan["historical_pit_certified"] is plan["personal_economic_admission"] is False


def test_bounded_source_batch_preserves_originals_clocks_and_partial_scope(proposal,storage):
    plan = action_sources.build_plan(proposal)
    scope = scope_for(storage,proposal)
    output = storage.runtime_root/"source-batch"
    result = action_sources.collect_batch(Vendor(),plan,output,scope,start=0,count=2,interval_seconds=0.1)
    assert result["status"] == "PARTIAL_SCOPE_OBSERVED_NOT_ADMITTED"
    assert result["expected_requests"] == 3 and result["attempted_requests"] == result["complete_responses"] == 2
    assert result["selected_requests"] == plan["requests"][:2]
    first = result["observations"][0]
    import json
    raw = json.loads((output/first["path"]).read_text(encoding="utf-8"))
    assert raw["rows"][0]["dividCashPsAfterTax"] == "0.369或0.41"
    assert raw["historical_available_at"] is None and raw["historical_pit_certified"] is False
    assert raw["query_started_at"] <= raw["observed_at"] <= raw["system_available_at"]
    assert result["research_submission_allowed"] is False
    with pytest.raises(ValueError,match="FRESH_DESTINATION"):
        action_sources.collect_batch(Vendor(),plan,output,scope,start=0,count=2,interval_seconds=0.1)


def test_full_terminal_sdk_page_cannot_become_empty_or_complete_coverage(proposal,storage):
    plan = action_sources.build_plan(proposal)
    result = action_sources.collect_batch(Vendor(partial=True),plan,storage.runtime_root/"failed-source-batch",
        scope_for(storage,proposal),start=0,count=3,interval_seconds=0.1)
    assert result["status"] == "INCOMPLETE_VENDOR_RESPONSES_NOT_ADMITTED"
    assert result["complete_responses"] == 0 and result["failed_responses"] == 1
    assert result["attempted_requests"] == 1 and result["unattempted_request_indexes"] == [1,2]
    assert all(r["state"] == "FAILED" for r in result["observations"])


def test_resealed_membership_change_and_protected_output_do_not_start_requests(proposal,storage):
    plan = action_sources.build_plan(proposal)
    changed = deepcopy(plan)
    changed["requests"] = changed["requests"][:1]
    from qtrade.research.personal.contract import digest
    changed["plan_id"] = digest({k:v for k,v in changed.items() if k != "plan_id"})
    with pytest.raises(ValueError,match="ACTION_SOURCE_PLAN_BINDING"):
        action_sources.collect_batch(Vendor(),changed,storage.runtime_root/"unstarted",scope_for(storage,proposal),
            start=0,count=1,interval_seconds=0.1)
    assert not (storage.runtime_root/"unstarted").exists()
    with pytest.raises(ValueError,match="DESTINATION_OUTSIDE_RUNTIME"):
        action_sources.collect_batch(Vendor(),plan,storage.protected_roots[0]/"forbidden",scope_for(storage,proposal),
            start=0,count=1,interval_seconds=0.1)
