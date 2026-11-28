"""Vendor terms remain distinct from account tax and historical availability."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from qtrade.research.personal import action_source_audit
from qtrade.research.personal.action_sources import build_plan,collect_batch
from qtrade.research.personal.economic_readiness import audit_readiness
from qtrade.research.data_versions import file_hash
from test_personal_action_sources import Vendor,scope_for
from test_personal_economic_readiness import proposal as proposal
from test_personal_data_audit import snapshot as snapshot
from test_personal_label_audit import base as base
from test_personal_prepared_storage import storage as storage


def observation():
    return dict(source="BaoStock query_dividend_data",request=dict(code="sh.600000",year="2025",yearType="operate"),
        rows=[dict(code="sh.600000",dividPreNoticeDate="",dividAgmPumDate="2025-06-28",
            dividPlanAnnounceDate="2025-03-29",dividPlanDate="2025-07-10",dividRegistDate="2025-07-15",
            dividOperateDate="2025-07-16",dividPayDate="2025-07-16",dividStockMarketDate="",
            dividCashPsBeforeTax="0.41",dividCashPsAfterTax="0.369或0.41",dividStocksPs="0.000000",
            dividCashStock="10派4.1元（含税，扣税后3.69或4.1元）",dividReserveToStockPs="")],
        query_started_at="2026-11-06T10:00:00+00:00",observed_at="2026-11-06T10:00:01+00:00",
        system_available_at="2026-11-06T10:00:02+00:00",historical_available_at=None,historical_pit_certified=False,
        sdk_error_code="0",body_complete=True,sdk_terminal_page_rows=1,sdk_page_size=200,
        transport_diagnostics="",raw_transport_bytes_captured=False)


def test_cash_terms_preserve_multivalue_vendor_tax_and_real_observation_clock():
    raw = observation()
    before = deepcopy(raw)
    result = action_source_audit.parse_observation(raw,raw["request"],tax_rate_scenario="0.20")
    record = result["draft_records"][0]
    assert record["instrument"] == "SH600000" and record["ex_date"] == "2025-07-16"
    assert record["gross_cash_per_raw_share"] == "0.41" and record["tax_per_raw_share_scenario"] == "0.082"
    assert record["vendor_after_tax_text"] == "0.369或0.41"
    assert record["announcement_date"] == "2025-07-10"
    assert record["first_public_at"] is record["vendor_published_at"] is None
    assert record["system_observed_at"] == "2026-11-06T10:00:01+00:00"
    assert record["terms_supported"] is True and record["historical_system_availability_proved"] is False
    assert "NO_HISTORICAL_SYSTEM_AVAILABILITY_PROOF" in record["execution_blockers"]
    assert result["events_emitted"] is result["personal_economic_admission"] is False
    assert raw == before


def test_compound_stock_and_cash_terms_parse_exactly_without_inventing_share_credit_date():
    raw = observation()
    raw["rows"][0].update(dividStocksPs="0.2",dividReserveToStockPs="0.3",dividCashPsBeforeTax="0.10",
        dividCashStock="10送2股转增3股派1元（含税）",dividStockMarketDate="2025-07-17")
    record = action_source_audit.parse_observation(raw,raw["request"],tax_rate_scenario="0.20")["draft_records"][0]
    assert record["action_types"] == ["CASH_DIVIDEND","BONUS_SHARES"]
    assert (record["share_multiplier_numerator"],record["share_multiplier_denominator"]) == (3,2)
    assert record["bonus_tradable_date"] == "2025-07-17" and record["bonus_credit_date"] is None
    assert record["tax_per_raw_share_scenario"] == "0.02"
    assert "BONUS_CREDIT_DATE_NOT_SUPPLIED_BY_SDK" in record["execution_blockers"]


@pytest.mark.parametrize("changes,issue",[
    ({"dividCashStock":"以公司公告为准","dividReserveToStockPs":""},"PLAN_TEXT_OR_EMPTY_TERMS_UNRESOLVED"),
    ({"dividCashPsBeforeTax":"0.42"},"NUMERIC_AND_PLAN_TERMS_DISAGREE"),
    ({"dividPlanDate":""},"IMPLEMENTATION_ANNOUNCEMENT_DATE_MISSING"),
    ({"dividPayDate":""},"CASH_CREDIT_DATE_MISSING"),
    ({"dividRegistDate":"2025-07-18"},"RECORD_EX_OR_PAYMENT_DATE_ORDER"),
])
def test_missing_or_conflicting_terms_are_retained_and_cannot_be_executable(changes,issue):
    raw = observation()
    raw["rows"][0].update(changes)
    record = action_source_audit.parse_observation(raw,raw["request"],tax_rate_scenario="0.20")["draft_records"][0]
    assert issue in record["execution_blockers"]
    assert record["raw_vendor_row"] == raw["rows"][0]
    assert record["execution_allowed"] is False


def test_complete_empty_response_is_observed_empty_not_proof_of_no_actions():
    raw = observation()
    raw["rows"] = []
    raw["sdk_terminal_page_rows"] = 0
    result = action_source_audit.parse_observation(raw,raw["request"],tax_rate_scenario="0.20")
    assert result["draft_records"] == []
    assert result["empty_response_is_no_event_proof"] is False
    assert result["coverage_certified"] is False


@pytest.mark.parametrize("change",[dict(body_complete=False),dict(sdk_terminal_page_rows=200),
    dict(historical_pit_certified=True),dict(historical_available_at="2025-07-10T00:00:00+00:00"),
    dict(sdk_error_code="10003001"),dict(transport_diagnostics="socket timeout"),dict(request=dict(code="sz.000001",year="2025",yearType="operate"))])
def test_incomplete_failed_or_relabelled_envelopes_do_not_parse_as_valid_source(change):
    raw = observation()
    expected = deepcopy(raw["request"])
    raw.update(change)
    with pytest.raises(ValueError):
        action_source_audit.parse_observation(raw,expected,tax_rate_scenario="0.20")


@pytest.fixture
def source_batch(proposal,storage):
    scope = scope_for(storage,proposal)
    plan = build_plan(proposal)
    root = storage.runtime_root/"source-originals"
    batch = collect_batch(Vendor(),plan,root,scope,start=0,count=3,interval_seconds=0.1)
    readiness = storage.runtime_root/"readiness.json"
    readiness.write_text(json.dumps(audit_readiness(proposal)),encoding="utf-8")
    reference = {"path":str(readiness),"sha256":file_hash(readiness)}
    return root,batch,reference,scope


def test_complete_request_matrix_and_factor_date_matches_do_not_override_clock_or_vendor_proof(source_batch):
    root,batch,reference,scope = source_batch
    report = action_source_audit.audit_batch(root,batch["batch_id"],reference,scope,tax_rate_scenario="0.20")
    assert report["expected_requests"] == report["valid_source_observations"] == 3
    assert report["vendor_rows"] == report["supported_term_rows"] == 3
    assert report["factor_transition_requests"] == report["transitions_with_vendor_row"] == 1
    assert report["transitions_with_supported_terms"] == 1 and report["unmatched_factor_transitions"] == []
    assert report["all_planned_requests_observed"] is True
    assert report["historical_pit_certified"] is report["coverage_certified"] is report["research_submission_allowed"] is False
    assert "NON_OFFICIAL_OR_UNVERIFIED_CAPTURE_RUNTIME" in report["blockers"]
    assert "NO_HISTORICAL_SYSTEM_AVAILABILITY_PROOF" in report["blockers"]


@pytest.mark.parametrize("empty",[False,True])
@pytest.mark.parametrize("code,accepted",[("10002007",0),("10001001",2)])
def test_legacy_failed_reply_quarantines_only_untrusted_session_alignment(source_batch,empty,code,accepted):
    from qtrade.research.qlib_core.contract import inventory
    from qtrade.research.personal.contract import digest

    root,batch,reference,scope=source_batch
    first=root/batch["observations"][0]["path"]
    raw=json.loads(first.read_text(encoding="utf-8"));raw["sdk_error_code"]=code
    raw.update(body_complete=False,rows=[],sdk_terminal_page_rows=0,error_type="VendorQueryError",vendor_code=code)
    first.write_text(json.dumps(raw),encoding="utf-8")
    batch["schema_version"]="qtrade.personal-action-source-batch.v1"
    for key in ("requested_request_capacity","unattempted_request_indexes","source_session_policy","stop_reason"):
        batch.pop(key,None)
    batch["observations"][0]["state"]="FAILED"
    batch["observations"][0]["error_type"]="VendorQueryError"
    batch["observations"][0]["pin"]={"sha256":file_hash(first),"bytes":first.stat().st_size}
    if empty:
        for item in batch["observations"][1:]:
            path=root/item["path"];value=json.loads(path.read_text(encoding="utf-8"))
            value["rows"]=[];value["sdk_terminal_page_rows"]=0
            path.write_text(json.dumps(value),encoding="utf-8")
            item["pin"]={"sha256":file_hash(path),"bytes":path.stat().st_size}
    batch["complete_responses"],batch["failed_responses"]=2,1
    batch["files"]=inventory(root,excluded=("source-batch.json",))
    batch["batch_id"]=digest({key:value for key,value in batch.items() if key!="batch_id"})
    (root/"source-batch.json").write_text(json.dumps(batch),encoding="utf-8")
    report=action_source_audit.audit_batch(root,batch["batch_id"],reference,scope,tax_rate_scenario=".20")
    assert report["valid_source_observations"]==accepted
    assert report["vendor_rows"]==(0 if empty else accepted)
    assert report["session_quarantined_responses"]==2-accepted
    assert sum(item["state"]=="SESSION_QUARANTINED" for item in report["parse_errors"])==2-accepted
    assert report["personal_economic_admission"] is False


@pytest.mark.parametrize("change",[
    {"transport_diagnostics":"socket timeout while receiving response"},
    {"transport_diagnostics":None},
    {"source":"unknown"},
    {"request":{"code":"sz.000001","year":"2025","yearType":"operate"}},
    {"error_type":"TimeoutError"},
    {"vendor_code":"10002007"},
    {"unknown_error_origin":True},
    {"observed_at":"2020-01-01T00:00:00+00:00"},
    {"rows":[{"unknown":"partial"}]},
    {"sdk_terminal_page_rows":1},
    {"error_type":None},
])
def test_no_login_code_does_not_trust_transport_mixed_or_unknown_failure(source_batch,change):
    from qtrade.research.qlib_core.contract import inventory
    from qtrade.research.personal.contract import digest

    root,batch,reference,scope=source_batch
    first=batch["observations"][0]
    path=root/first["path"]
    raw=json.loads(path.read_text(encoding="utf-8"))
    raw.update(sdk_error_code="10001001",body_complete=False,rows=[],sdk_terminal_page_rows=0,
               error_type="VendorQueryError",vendor_code="10001001")
    raw.update(change)
    path.write_text(json.dumps(raw),encoding="utf-8")
    first.update(state="FAILED",error_type="VendorQueryError",
                 pin={"sha256":file_hash(path),"bytes":path.stat().st_size})
    batch["schema_version"]="qtrade.personal-action-source-batch.v1"
    for item in batch["observations"][1:]:
        later=root/item["path"];value=json.loads(later.read_text(encoding="utf-8"))
        value.update(rows=[],sdk_terminal_page_rows=0)
        later.write_text(json.dumps(value),encoding="utf-8")
        item["pin"]={"sha256":file_hash(later),"bytes":later.stat().st_size}
    batch.update(complete_responses=2,failed_responses=1,
                 files=inventory(root,excluded=("source-batch.json",)))
    batch["batch_id"]=digest({key:value for key,value in batch.items() if key!="batch_id"})
    (root/"source-batch.json").write_text(json.dumps(batch),encoding="utf-8")
    report=action_source_audit.audit_batch(root,batch["batch_id"],reference,scope,tax_rate_scenario=".20")
    assert report["valid_source_observations"]==0
    assert report["session_quarantined_responses"]==2


def test_legacy_missing_failed_original_cannot_make_later_replies_trustworthy(source_batch):
    from qtrade.research.qlib_core.contract import inventory
    from qtrade.research.personal.contract import digest

    root,batch,reference,scope=source_batch
    first=batch["observations"][0]
    (root/first["path"]).unlink()
    first["state"]="FAILED";first.pop("pin")
    batch["schema_version"]="qtrade.personal-action-source-batch.v1"
    batch["complete_responses"],batch["failed_responses"]=2,1
    batch["files"]=inventory(root,excluded=("source-batch.json",))
    batch["batch_id"]=digest({key:value for key,value in batch.items() if key!="batch_id"})
    (root/"source-batch.json").write_text(json.dumps(batch),encoding="utf-8")
    report=action_source_audit.audit_batch(root,batch["batch_id"],reference,scope,tax_rate_scenario=".20")
    assert report["valid_source_observations"]==0 and report["session_quarantined_responses"]==2


@pytest.mark.parametrize("field,value",[("requested_request_capacity",2),("unattempted_request_indexes",[2]),
    ("source_session_policy","REUSE_BROKEN_SESSION"),("stop_reason","FAILED_RESPONSE_REQUIRES_FRESH_PROCESS")])
def test_v2_capacity_and_stop_receipt_cannot_be_resealed_inconsistently(source_batch,field,value):
    from qtrade.research.personal.contract import digest
    root,batch,reference,scope=source_batch
    batch[field]=value
    batch["batch_id"]=digest({key:value for key,value in batch.items() if key!="batch_id"})
    (root/"source-batch.json").write_text(json.dumps(batch),encoding="utf-8")
    with pytest.raises(ValueError,match="SOURCE_BATCH_STOP_CONTRACT"):
        action_source_audit.audit_batch(root,batch["batch_id"],reference,scope,tax_rate_scenario=".20")


def test_source_file_tamper_and_foreign_fixed_snapshot_do_not_become_audited(source_batch):
    root,batch,reference,scope = source_batch
    first = root/batch["observations"][0]["path"]
    first.write_bytes(first.read_bytes()+b" ")
    with pytest.raises(ValueError,match="ACTION_SOURCE_BATCH_BYTES"):
        action_source_audit.audit_batch(root,batch["batch_id"],reference,scope,tax_rate_scenario="0.20")


@pytest.mark.parametrize("change",["missing_snapshot_pins","other_execution_window"])
def test_resealed_readiness_must_preserve_snapshot_pins_and_frozen_research_window(source_batch,change):
    root,batch,reference,scope = source_batch
    from pathlib import Path
    from qtrade.research.personal.contract import digest
    path = Path(reference["path"])
    value = json.loads(path.read_text(encoding="utf-8"))
    if change == "missing_snapshot_pins":
        value["snapshot_pins"] = {}
    else:
        value["proposal"]["segments"]["valid"][1] = "2026-11-01"
    value["readiness_id"] = digest({k:v for k,v in value.items() if k != "readiness_id"})
    path.write_text(json.dumps(value),encoding="utf-8")
    reference["sha256"] = file_hash(path)
    with pytest.raises(ValueError,match="ACTION_SOURCE_FOREIGN_SNAPSHOT"):
        action_source_audit.audit_batch(root,batch["batch_id"],reference,scope,tax_rate_scenario="0.20")


def test_partial_source_batch_preserves_unmatched_factor_requests(proposal,storage):
    scope = scope_for(storage,proposal)
    plan = build_plan(proposal)
    root = storage.runtime_root/"partial-originals"
    batch = collect_batch(Vendor(),plan,root,scope,start=0,count=2,interval_seconds=0.1)
    readiness = storage.runtime_root/"readiness.json"
    readiness.write_text(json.dumps(audit_readiness(proposal)),encoding="utf-8")
    report = action_source_audit.audit_batch(root,batch["batch_id"],{"path":str(readiness),"sha256":file_hash(readiness)},
        scope,tax_rate_scenario="0.20")
    assert report["all_planned_requests_observed"] is False
    assert report["valid_source_observations"] == 2 and report["expected_requests"] == 3
    assert len(report["unmatched_factor_transitions"]) == 1
    assert report["unmatched_factor_transitions"][0]["instrument"] == "SZ000001"
    assert "PLANNED_SOURCE_REQUESTS_MISSING_OR_INVALID" in report["blockers"]


@pytest.fixture
def failed_batch(proposal,storage):
    from test_personal_action_sources import Response

    class LostLogin(Vendor):
        def query_dividend_data(self,**request):
            response = Response(request["code"])
            if request["code"] == "sz.000001":
                response.error_code,response.error_msg = "10001001","not logged in"
                response.fields,response.data = [],[]
            return response

    scope = scope_for(storage,proposal)
    plan = build_plan(proposal)
    root = storage.runtime_root/"failed-base"
    batch = collect_batch(LostLogin(),plan,root,scope,start=0,count=3,interval_seconds=0.1)
    path = storage.runtime_root/"readiness.json"
    path.write_text(json.dumps(audit_readiness(proposal)),encoding="utf-8")
    reference = {"path":str(path),"sha256":file_hash(path)}
    return plan,root,batch,reference,scope


def test_failed_query_repair_combines_fixed_scope_without_erasing_failed_original(failed_batch,storage):
    plan,root,batch,reference,scope = failed_batch
    before = file_hash(root/"source-batch.json")
    patch_root = storage.runtime_root/"one-failed-query-repair"
    patch = collect_batch(Vendor(),plan,patch_root,scope,start=2,count=1,interval_seconds=0.1)
    report = action_source_audit.audit_batches([
        {"root":str(root),"batch_id":batch["batch_id"]},
        {"root":str(patch_root),"batch_id":patch["batch_id"]}],reference,scope,tax_rate_scenario="0.20")
    assert report["expected_requests"] == report["valid_source_observations"] == 3
    assert report["repaired_requests"] == 1 and report["unresolved_request_indexes"] == []
    assert report["vendor_rows"] == report["supported_term_rows"] == 3
    assert report["transitions_with_vendor_row"] == 1
    assert report["all_planned_requests_observed"] is True
    assert "PLANNED_SOURCE_REQUESTS_MISSING_OR_INVALID" not in report["blockers"]
    assert "NO_HISTORICAL_SYSTEM_AVAILABILITY_PROOF" in report["blockers"]
    assert report["events_emitted"] is report["coverage_certified"] is report["personal_economic_admission"] is False
    assert report["research_submission_allowed"] is report["live_trading_enabled"] is False
    assert file_hash(root/"source-batch.json") == before
    assert sum(row["state"] == "FAILED" for row in batch["observations"]) == 1
    assert {r["source_batch_id"] for r in report["draft_records"]} == {batch["batch_id"],patch["batch_id"]}


def test_repair_must_target_failed_original_requests_instead_of_requerying_success(failed_batch,storage):
    plan,root,batch,reference,scope = failed_batch
    patch_root = storage.runtime_root/"success-overwrite-attempt"
    patch = collect_batch(Vendor(),plan,patch_root,scope,start=0,count=1,interval_seconds=0.1)
    with pytest.raises(ValueError,match="ACTION_SOURCE_REPAIR_SCOPE"):
        action_source_audit.audit_batches([
            {"root":str(root),"batch_id":batch["batch_id"]},
            {"root":str(patch_root),"batch_id":patch["batch_id"]}],reference,scope,tax_rate_scenario="0.20")


def test_same_batch_or_two_successful_repairs_cannot_count_a_request_twice(failed_batch,storage):
    plan,root,batch,reference,scope = failed_batch
    references = [{"root":str(root),"batch_id":batch["batch_id"]}]
    with pytest.raises(ValueError,match="ACTION_SOURCE_REPAIR_REFERENCES"):
        action_source_audit.audit_batches(references*2,reference,scope,tax_rate_scenario="0.20")
    for name in ("repair-first","repair-second"):
        patch_root = storage.runtime_root/name
        patch = collect_batch(Vendor(),plan,patch_root,scope,start=2,count=1,interval_seconds=0.1)
        references.append({"root":str(patch_root),"batch_id":patch["batch_id"]})
    with pytest.raises(ValueError,match="ACTION_SOURCE_REPAIR_MULTIPLE_VALID_RESPONSES"):
        action_source_audit.audit_batches(references,reference,scope,tax_rate_scenario="0.20")


def test_unrepaired_failure_remains_a_dated_gap(failed_batch):
    _,root,batch,reference,scope = failed_batch
    report = action_source_audit.audit_batches([{"root":str(root),"batch_id":batch["batch_id"]}],
        reference,scope,tax_rate_scenario="0.20")
    assert report["valid_source_observations"] == 2 and report["repaired_requests"] == 0
    assert report["unresolved_request_indexes"] == [2]
    assert report["all_planned_requests_observed"] is False
    assert "PLANNED_SOURCE_REQUESTS_MISSING_OR_INVALID" in report["blockers"]


@pytest.mark.parametrize("valid_pin",[False,True])
def test_repair_audit_cli_binds_reference_bytes_before_writing(failed_batch,storage,monkeypatch,valid_pin):
    from scripts import audit_personal_action_sources as cli
    _,root,batch,reference,scope = failed_batch
    references = storage.runtime_root/"source-batches.json"
    references.write_text(json.dumps([{"root":str(root),"batch_id":batch["batch_id"]}]),encoding="utf-8")
    scope_path = storage.runtime_root/"scope.json"
    source = Path(cli.__file__).resolve().parents[1]
    scope_path.write_text(json.dumps(dict(schema_version="qtrade.personal-source-acquisition-scope.v1",
        runtime_root=str(scope.runtime_root),read_only_roots=[*map(str,scope.read_only_roots),str(source)],
        protected_roots=list(map(str,scope.protected_roots)))),encoding="utf-8")
    output = storage.runtime_root/"cli-report.json"
    monkeypatch.setenv("LIVE_TRADING_ENABLED","false")
    monkeypatch.setattr("sys.argv",["audit_personal_action_sources","--scope",str(scope_path),
        "--source-batches",str(references),"--source-batches-sha256",file_hash(references) if valid_pin else "0"*64,
        "--readiness",reference["path"],"--readiness-sha256",reference["sha256"],"--tax-rate-scenario","0.20",
        "--collector-source-root",str(source),"--output",str(output)])
    if valid_pin:
        cli.main()
        report = json.loads(output.read_text(encoding="utf-8"))
        assert report["valid_source_observations"] == 2 and report["unresolved_request_indexes"] == [2]
        assert report["personal_economic_admission"] is False
    else:
        with pytest.raises(ValueError,match="ACTION_SOURCE_BATCH_REFERENCES_PIN"):
            cli.main()
        assert not output.exists()


@pytest.mark.parametrize("text,stock,reserve,cash,numerator,denominator",[
    ("10转4派3.81元（含税，扣税后3.429或3.81元）","0.000000","0.400000","0.381",7,5),
    ("10转1送3派2.1元（含税，扣税后1.59或2.1元）","0.300000","0.100000","0.21",7,5),
    ("10送3转增1派2.1元（含税）","0.3","0.1","0.21",7,5),
    ("10转增4股派3.81元","0","0.4","0.381",7,5),
    ("10转4","0","0.4","",7,5),
])
def test_closed_per10_vendor_clauses_accept_omitted_share_units_and_both_orders(
        text,stock,reserve,cash,numerator,denominator):
    raw = observation()
    raw["rows"][0].update(dividCashStock=text,dividStocksPs=stock,dividReserveToStockPs=reserve,
                          dividCashPsBeforeTax=cash,dividStockMarketDate="2025-07-17")
    record = action_source_audit.parse_observation(raw,raw["request"],tax_rate_scenario="0.20")["draft_records"][0]
    assert record["terms_supported"] is True
    assert (record["share_multiplier_numerator"],record["share_multiplier_denominator"]) == (numerator,denominator)
    assert record["execution_allowed"] is False
    assert record["bonus_credit_date"] is None
    assert "NO_HISTORICAL_SYSTEM_AVAILABILITY_PROOF" in record["execution_blockers"]


@pytest.mark.parametrize("text",[
    "10转1转3派3.81元","10转4派3.81元另配股1股","10转4派3.81","10转4元派3.81元",
    "10转4股派3.81元（另配股1股）",
])
def test_unknown_duplicate_or_substantive_parenthetical_clauses_remain_unresolved(text):
    raw = observation()
    raw["rows"][0].update(dividCashStock=text,dividStocksPs="0",dividReserveToStockPs="0.4",
                          dividCashPsBeforeTax="0.381",dividStockMarketDate="2025-07-17")
    record = action_source_audit.parse_observation(raw,raw["request"],tax_rate_scenario="0.20")["draft_records"][0]
    assert record["terms_supported"] is False
    assert "PLAN_TEXT_OR_EMPTY_TERMS_UNRESOLVED" in record["execution_blockers"]
