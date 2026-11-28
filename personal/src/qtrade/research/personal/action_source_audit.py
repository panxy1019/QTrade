"""Parse actual supplier terms while preserving unknown clocks and rights."""

from __future__ import annotations

from copy import deepcopy
from collections import Counter,defaultdict
from decimal import Decimal
from fractions import Fraction
import re
from pathlib import Path
from typing import Any

from qtrade.research.unified_daily_data import _observed_reference
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import inventory,plain_path,read_json

from .contract import digest,mainboard_code
from .data_audit import _relative,canonical_day,clock
from .fees import number,require
from .prepared_storage import StorageScope
from .action_sources import build_plan,SDK_QUERY_SHA256

ROW_FIELDS = {"code","dividPreNoticeDate","dividAgmPumDate","dividPlanAnnounceDate","dividPlanDate",
    "dividRegistDate","dividOperateDate","dividPayDate","dividStockMarketDate","dividCashPsBeforeTax",
    "dividCashPsAfterTax","dividStocksPs","dividCashStock","dividReserveToStockPs"}
CAPTURE_FIELDS = {"source","request","rows","query_started_at","observed_at","system_available_at",
    "historical_available_at","historical_pit_certified","sdk_error_code","body_complete",
    "sdk_terminal_page_rows","sdk_page_size","transport_diagnostics","raw_transport_bytes_captured"}
_AMOUNT = r"\d+(?:\.\d+)?"
_CLAUSE = rf"(?:(?:送|转增|转){_AMOUNT}股?|派{_AMOUNT}元)"
_TAX_NOTE = rf"含税(?:[，,]扣税后{_AMOUNT}(?:或{_AMOUNT})*元)?"
PLAN_TEXT = re.compile(rf"^10(?P<body>(?:{_CLAUSE}){{1,3}})(?:（{_TAX_NOTE}）|\({_TAX_NOTE}\))?$")
PLAN_CLAUSE = re.compile(rf"(送|转增|转|派)({_AMOUNT})(?:股|元)?")


def _framed_no_login(value: Any,observation: dict[str,Any]) -> bool:
    """Recognize only the collector's closed, transport-clean semantic error."""
    if not (type(value) is dict and set(value) == CAPTURE_FIELDS | {"error_type","vendor_code"} and
            value["source"] == "BaoStock query_dividend_data" and value["request"] == observation["request"] and
            observation.get("error_type") == value["error_type"] == "VendorQueryError" and
            value["sdk_error_code"] == value["vendor_code"] == "10001001" and
            value["transport_diagnostics"] == "" and value["body_complete"] is False and value["rows"] == [] and
            type(value["sdk_terminal_page_rows"]) is int and value["sdk_terminal_page_rows"] == 0 and
            type(value["sdk_page_size"]) is int and value["sdk_page_size"] > 0 and
            value["historical_available_at"] is None and value["historical_pit_certified"] is False and
            value["raw_transport_bytes_captured"] is False):
        return False
    try:
        return clock(value["query_started_at"]) <= clock(value["observed_at"]) <= clock(value["system_available_at"])
    except (ValueError,TypeError):
        return False


def _plan_terms(text: str) -> dict[str,Decimal] | None:
    """Closed per10 clauses, with no repeated leg or ignored substantive note."""
    match = PLAN_TEXT.fullmatch(text)
    if match is None:
        return None
    terms = {}
    for kind,amount in PLAN_CLAUSE.findall(match.group("body")):
        key = {"送":"stock","转":"reserve","转增":"reserve","派":"cash"}[kind]
        if key in terms:
            return None
        terms[key] = Decimal(amount)/10
    return terms


def audit_batch(root: Path,batch_id: str,readiness: dict[str,str],scope: StorageScope,*,
               tax_rate_scenario: str,collector_source_root: Path | None = None) -> dict[str,Any]:
    root = scope.input_path(root)
    path = root/"source-batch.json"
    batch_pin = file_hash(path)
    batch = read_json(path)
    require(batch.get("schema_version") in {"qtrade.personal-action-source-batch.v1","qtrade.personal-action-source-batch.v2"} and batch.get("batch_id") == batch_id and
            batch_id == digest({k:v for k,v in batch.items() if k != "batch_id"}),"ACTION_SOURCE_BATCH_SEAL")
    require(inventory(root,excluded=("source-batch.json",)) == batch["files"],"ACTION_SOURCE_BATCH_BYTES")
    plan = read_json(root/"plan.json")
    require(plan.get("plan_id") == batch["plan_id"] == digest({k:v for k,v in plan.items() if k != "plan_id"}),
            "ACTION_SOURCE_PLAN_BINDING")
    source = Path(__file__).resolve().parents[4]
    original_code = source if collector_source_root is None else scope.input_path(collector_source_root)
    for name,pin in plan["source_sha256"].items():
        _relative(name)
        code = plain_path(original_code/name)
        require(code.is_relative_to(original_code) and file_hash(code) == pin,"ACTION_SOURCE_COLLECTOR_BYTES")
    # Recompute original membership/year scope under matching collector source.
    # Never load or execute a class from a supplied source file/manifest.
    require(file_hash(Path(__file__).with_name("action_sources.py")) ==
            plan["source_sha256"]["src/qtrade/research/personal/action_sources.py"] and
            build_plan(plan["proposal"])["plan_id"] == plan["plan_id"],"ACTION_SOURCE_PLAN_BINDING")
    require(type(readiness) is dict and set(readiness) == {"path","sha256"},"ACTION_SOURCE_READINESS_REFERENCE")
    readiness_path = scope.input_path(Path(readiness["path"]))
    require(file_hash(readiness_path) == readiness["sha256"],"ACTION_SOURCE_READINESS_PIN")
    ready = read_json(readiness_path)
    def proposal_meaning(value: dict[str,Any]) -> str:
        require(type(value) is dict and set(value) == set(plan["proposal"]),"ACTION_SOURCE_FOREIGN_SNAPSHOT")
        value = deepcopy(value)
        for field in ("coverage_audit","h5_audit"):
            require(type(value[field]) is dict and set(value[field]) == {"path","sha256"},"ACTION_SOURCE_FOREIGN_SNAPSHOT")
            # Retained identical audit bytes can reside in a different immutable
            # source package. Bind content and every economic/window choice.
            value[field] = {"sha256":value[field]["sha256"]}
        return digest(value)
    require(ready.get("schema_version") == "qtrade.personal-economic-source-readiness.v1" and
            ready.get("readiness_id") == digest({k:v for k,v in ready.items() if k != "readiness_id"}) and
            ready["dataset_id"] == plan["dataset_id"] and ready["dataset_root"] == plan["dataset_root"] and
            set(ready["snapshot_pins"]) == {"contract.json","manifest.json","quality-acceptance.json"} and
            all(ready["snapshot_pins"][name] == plan["metadata_pins"][name]["sha256"] for name in ready["snapshot_pins"]) and
            proposal_meaning(ready["proposal"]) == proposal_meaning(plan["proposal"]),
            "ACTION_SOURCE_FOREIGN_SNAPSHOT")
    expected = plan["requests"]
    start,count = batch["start_index"],batch["attempted_requests"]
    require(type(start) is int and type(count) is int and 0 <= start < len(expected) and 0 < count <= len(expected)-start and
            batch["expected_requests"] == len(expected) and batch["selected_requests"] == expected[start:start+count] and
            len(batch["observations"]) == count and
            [r["request"] for r in batch["observations"]] == batch["selected_requests"],"ACTION_SOURCE_BATCH_REQUEST_GRID")
    states=[item["state"] for item in batch["observations"]]
    require(all(state in {"FAILED","COMPLETE_SDK_RESPONSE_NOT_EVENT_COVERAGE_CERTIFICATION"} for state in states) and
            batch["failed_responses"] == states.count("FAILED") and batch["complete_responses"] == count-states.count("FAILED"),
            "ACTION_SOURCE_BATCH_RESPONSE_COUNTS")
    if batch["schema_version"] == "qtrade.personal-action-source-batch.v2":
        capacity=batch.get("requested_request_capacity")
        require(type(capacity) is int and count <= capacity <= len(expected)-start and
                batch.get("unattempted_request_indexes") == list(range(start+count,start+capacity)) and
                batch.get("source_session_policy") == "STOP_ON_FIRST_FAILED_RESPONSE_NEW_PROCESS_REQUIRED" and
                (states.count("FAILED") == 1 and states[-1] == "FAILED" and
                 batch.get("stop_reason") == "FAILED_RESPONSE_REQUIRES_FRESH_PROCESS" or
                 "FAILED" not in states and capacity == count and batch.get("stop_reason") is None),
                "ACTION_SOURCE_BATCH_STOP_CONTRACT")
    records,valid_requests,errors = [],set(),[]
    broken_at=None
    for index,observation in enumerate(batch["observations"],start):
        _relative(observation["path"])
        if broken_at is not None:
            errors.append({"request":observation["request"],"state":"SESSION_QUARANTINED","broken_request_index":broken_at})
            continue
        if observation["state"] == "FAILED":
            errors.append({"request":observation["request"],"state":"CAPTURE_FAILED"})
            # Only a pinned, closed, transport-clean semantic NO_LOGIN error
            # preserves reply alignment. The error code alone is insufficient.
            # Missing/unknown originals also quarantine later empty rows.
            failed_path=plain_path(root/observation["path"],exists=False)
            try:
                failed=read_json(scope.input_path(failed_path)) if failed_path.is_file() else None
            except ValueError:
                failed=None
            pin=observation.get("pin")
            pinned=(type(pin) is dict and set(pin) == {"sha256","bytes"} and failed_path.is_file() and
                    failed_path.stat().st_size == pin["bytes"] and file_hash(failed_path) == pin["sha256"])
            if not pinned or not _framed_no_login(failed,observation):
                broken_at=index
            continue
        original = scope.input_path(root/observation["path"])
        pin = observation["pin"]
        require(original.is_relative_to(root) and original.stat().st_size == pin["bytes"] and
                file_hash(original) == pin["sha256"],"ACTION_SOURCE_BATCH_BYTES")
        try:
            parsed = parse_observation(read_json(original),observation["request"],tax_rate_scenario=tax_rate_scenario)
        except ValueError as error:
            errors.append({"request":observation["request"],"state":"SOURCE_PARSE_REJECTED","reason":str(error)})
            broken_at=index
            continue
        valid_requests.add(digest(observation["request"]))
        records.extend({**record,"source_request":observation["request"],
                        "observation_path":observation["path"],"observation_sha256":pin["sha256"]}
                       for record in parsed["draft_records"])
    correspondence = _correspondence(records,ready,plan["proposal"])
    all_observed = len(valid_requests) == len(expected)
    blockers = set(correspondence["blockers"])
    if not all_observed:
        blockers.add("PLANNED_SOURCE_REQUESTS_MISSING_OR_INVALID")
    if batch["provider_module"] != "baostock" or batch["sdk_query_source_sha256"] != SDK_QUERY_SHA256:
        blockers.add("NON_OFFICIAL_OR_UNVERIFIED_CAPTURE_RUNTIME")
    require(file_hash(path) == batch_pin and inventory(root,excluded=("source-batch.json",)) == batch["files"] and
            file_hash(readiness_path) == readiness["sha256"],"ACTION_SOURCE_INPUT_CHANGED_DURING_AUDIT")
    body = {"schema_version":"qtrade.personal-action-source-correspondence.v2",
        "purpose":"VENDOR_TERM_AND_DATE_CORRESPONDENCE_NOT_EXECUTABLE_ACTION_EVIDENCE",
        "plan_id":plan["plan_id"],"batch_id":batch_id,"source_batch_sha256":batch_pin,
        "dataset_id":plan["dataset_id"],"readiness_reference":readiness,"readiness_id":ready["readiness_id"],
        "expected_requests":len(expected),"valid_source_observations":len(valid_requests),
        "valid_observation_requests":[r for r in batch["selected_requests"] if digest(r) in valid_requests],
        "all_planned_requests_observed":all_observed,"parse_errors":errors,
        "session_quarantined_responses":sum(item["state"] == "SESSION_QUARANTINED" for item in errors),
        "source_session_policy":"QUARANTINE_SUFFIX_AFTER_TRANSPORT_UNKNOWN_OR_PARSE_FAILURE",
        **correspondence,"draft_records":records,"blockers":sorted(blockers),
        "source_sha256":{"src/qtrade/research/personal/action_source_audit.py":file_hash(Path(__file__)),
                         "src/qtrade/research/personal/action_sources.py":file_hash(Path(__file__).with_name("action_sources.py"))},
        "limitations":["DATE_CORRESPONDENCE_DOES_NOT_RECONCILE_FACTOR_MAGNITUDE_OR_CERTIFY_ALL_CAPITAL_EVENTS",
            "EMPTY_RESPONSE_IS_NOT_NO_EVENT_PROOF","VENDOR_ANNOUNCEMENT_DATE_NOT_PRECISE_FIRST_PUBLIC_TIME",
            "BONUS_TRADING_DATE_NOT_PROOF_OF_SHARE_REGISTRATION_CREDIT_DATE"],
        "historical_pit_certified":False,"coverage_certified":False,"events_emitted":False,
        "personal_economic_admission":False,"research_submission_allowed":False,"market_portfolio_run":False,"live_trading_enabled":False}
    return {**body,"source_audit_id":digest(body)}


def _correspondence(records: list[dict[str,Any]],ready: dict[str,Any],proposal: dict[str,Any]) -> dict[str,Any]:
    """The same date/term comparison for individual and repaired observations."""
    by_date = defaultdict(list)
    within = 0
    for row in records:
        ex = row["ex_date"]
        if ex is not None and any(start <= ex <= end for name,(start,end) in proposal["segments"].items()
                                  if name in {"valid","test"}):
            by_date[(row["instrument"],ex)].append(row)
            within += 1
    unmatched,ambiguous = [],[]
    matched,supported = 0,0
    for request in ready["factor_transition_requests"]:
        matches = by_date[(request["instrument"],request["session"])]
        matched += bool(matches)
        supported += len(matches) == 1 and matches[0]["terms_supported"]
        if not matches:
            unmatched.append(request)
        elif len(matches) > 1:
            ambiguous.append(request)
    issues = Counter(issue for row in records for issue in row["execution_blockers"])
    blockers = {"SDK_RESPONSES_NOT_FULL_CORPORATE_ACTION_COVERAGE_CERTIFICATION",*issues}
    if unmatched:
        blockers.add("FACTOR_TRANSITIONS_WITHOUT_VENDOR_EVENT_ROW")
    if ambiguous:
        blockers.add("MULTIPLE_VENDOR_ROWS_FOR_ONE_FACTOR_TRANSITION")
    return {"vendor_rows":len(records),
        "vendor_rows_within_execution_windows":within,"supported_term_rows":sum(r["terms_supported"] for r in records),
        "factor_transition_requests":len(ready["factor_transition_requests"]),"transitions_with_vendor_row":matched,
        "transitions_with_supported_terms":supported,"unmatched_factor_transitions":unmatched,
        "ambiguous_factor_transitions":ambiguous,"term_and_clock_issue_counts":dict(sorted(issues.items())),
        "blockers":sorted(blockers)}


def audit_batches(references: list[dict[str,str]],readiness: dict[str,str],scope: StorageScope,*,
                  tax_rate_scenario: str,collector_source_root: Path | None = None) -> dict[str,Any]:
    """Join a full first pass and bounded failed-query repairs; retain every origin.

    Only failed original requests may be repaired. Two valid responses for the
    same request reject rather than choosing the preferred history or terms.
    Each original is reverified by audit_batch; supplied summaries never count.
    """
    require(type(references) is list and bool(references) and all(type(r) is dict and
            set(r) == {"root","batch_id"} and all(type(v) is str for v in r.values()) for r in references),
            "ACTION_SOURCE_REPAIR_REFERENCES")
    roots = [scope.input_path(Path(r["root"])) for r in references]
    require(len(set(roots)) == len(roots) and len({r["batch_id"] for r in references}) == len(references),
            "ACTION_SOURCE_REPAIR_REFERENCES")
    reports,batches = [],[]
    for root,reference in zip(roots,references,strict=True):
        reports.append(audit_batch(root,reference["batch_id"],readiness,scope,
            tax_rate_scenario=tax_rate_scenario,collector_source_root=collector_source_root))
        batches.append(read_json(root/"source-batch.json"))
    base = batches[0]
    plan = read_json(roots[0]/"plan.json")
    expected = plan["requests"]
    require(base["start_index"] == 0 and base["attempted_requests"] == len(expected) and
            all(r["plan_id"] == base["plan_id"] for r in reports),"ACTION_SOURCE_REPAIR_SCOPE")
    failed = {digest(r["request"]) for r in base["observations"] if r["state"] == "FAILED"}
    valid,records,origins = set(),[],[]
    for index,(root,report,batch) in enumerate(zip(roots,reports,batches,strict=True)):
        if index:
            require(all(digest(r) in failed for r in batch["selected_requests"]),"ACTION_SOURCE_REPAIR_SCOPE")
        selected = {digest(r) for r in report["valid_observation_requests"]}
        require(valid.isdisjoint(selected),"ACTION_SOURCE_REPAIR_MULTIPLE_VALID_RESPONSES")
        valid.update(selected)
        records.extend({**r,"source_batch_id":batch["batch_id"],"source_batch_root":str(root)}
                       for r in report["draft_records"])
        origins.append({"root":str(root),"batch_id":batch["batch_id"],
            "source_batch_sha256":report["source_batch_sha256"],"source_audit_id":report["source_audit_id"]})
    readiness_path = scope.input_path(Path(readiness["path"]))
    ready = read_json(readiness_path)
    correspondence = _correspondence(records,ready,plan["proposal"])
    unresolved = [i for i,r in enumerate(expected) if digest(r) not in valid]
    blockers = set(correspondence["blockers"])
    if unresolved:
        blockers.add("PLANNED_SOURCE_REQUESTS_MISSING_OR_INVALID")
    if any("NON_OFFICIAL_OR_UNVERIFIED_CAPTURE_RUNTIME" in r["blockers"] for r in reports):
        blockers.add("NON_OFFICIAL_OR_UNVERIFIED_CAPTURE_RUNTIME")
    for root,batch,report in zip(roots,batches,reports,strict=True):
        require(file_hash(root/"source-batch.json") == report["source_batch_sha256"] and
                inventory(root,excluded=("source-batch.json",)) == batch["files"],
                "ACTION_SOURCE_INPUT_CHANGED_DURING_AUDIT")
    require(file_hash(readiness_path) == readiness["sha256"],"ACTION_SOURCE_INPUT_CHANGED_DURING_AUDIT")
    body = {"schema_version":"qtrade.personal-repaired-action-source-correspondence.v2",
        "purpose":"VENDOR_TERM_AND_DATE_CORRESPONDENCE_NOT_EXECUTABLE_ACTION_EVIDENCE",
        "plan_id":plan["plan_id"],"dataset_id":plan["dataset_id"],"source_batches":origins,
        "readiness_reference":readiness,"readiness_id":ready["readiness_id"],
        "expected_requests":len(expected),"valid_source_observations":len(valid),
        "all_planned_requests_observed":not unresolved,"unresolved_request_indexes":unresolved,
        "repaired_requests":len(failed & valid),"historical_capture_failures":sum(b["failed_responses"] for b in batches),
        "session_quarantined_responses":sum(r["session_quarantined_responses"] for r in reports),
        "source_session_policy":"QUARANTINE_SUFFIX_AFTER_TRANSPORT_UNKNOWN_OR_PARSE_FAILURE",
        **correspondence,"draft_records":records,"blockers":sorted(blockers),
        "source_sha256":reports[0]["source_sha256"],"limitations":reports[0]["limitations"],
        "historical_pit_certified":False,"coverage_certified":False,"events_emitted":False,
        "personal_economic_admission":False,"research_submission_allowed":False,"market_portfolio_run":False,"live_trading_enabled":False}
    return {**body,"source_audit_id":digest(body)}


def _decimal_text(value: Decimal | None) -> str | None:
    return None if value is None else format(value.normalize(),"f")


def _draft(row: dict[str,str],observation: dict[str,Any],rate: Decimal) -> dict[str,Any]:
    issues,term_issues = [],[]
    text = re.sub(r"\s+","",row["dividCashStock"])
    plan_terms = _plan_terms(text)
    if plan_terms is None:
        term_issues.append("PLAN_TEXT_OR_EMPTY_TERMS_UNRESOLVED")
    terms = {}
    derivations = {}
    for field,key in (("dividCashPsBeforeTax","cash"),("dividStocksPs","stock"),("dividReserveToStockPs","reserve")):
        supplied = row[field]
        try:
            numeric = number(supplied,"ACTION_SOURCE_DECIMAL") if supplied else None
        except ValueError:
            numeric = None
            term_issues.append("NON_NUMERIC_VENDOR_"+key.upper())
        from_text = plan_terms.get(key,Decimal("0")) if plan_terms is not None else None
        if numeric is not None and from_text is not None and numeric != from_text:
            term_issues.append("NUMERIC_AND_PLAN_TERMS_DISAGREE")
        terms[key] = numeric if numeric is not None else from_text
        derivations[key] = "NUMERIC_VENDOR_FIELD" if numeric is not None else (
            "CLOSED_COMPLETE_PER10_PLAN_TEXT" if from_text is not None else "UNKNOWN")
    if any(value is None for value in terms.values()) or not any(value for value in terms.values()):
        term_issues.append("PLAN_TEXT_OR_EMPTY_TERMS_UNRESOLVED")
    dates = {}
    for field in ("dividPlanDate","dividRegistDate","dividOperateDate","dividPayDate","dividStockMarketDate"):
        raw = row[field]
        try:
            dates[field] = canonical_day(raw) if raw else None
        except ValueError:
            dates[field] = None
            issues.append("NONCANONICAL_VENDOR_DATE_"+field)
    announcement,record,ex,pay,tradable = (dates[key] for key in
        ("dividPlanDate","dividRegistDate","dividOperateDate","dividPayDate","dividStockMarketDate"))
    if not announcement:
        issues.append("IMPLEMENTATION_ANNOUNCEMENT_DATE_MISSING")
    if not record or not ex:
        issues.append("RECORD_OR_EX_DATE_MISSING")
    if announcement and record and announcement >= record:
        issues.append("IMPLEMENTATION_PUBLICATION_BEFORE_RECORD_NOT_SHOWN")
    if record and ex and (record >= ex or pay and pay < ex or tradable and tradable < ex):
        issues.append("RECORD_EX_OR_PAYMENT_DATE_ORDER")
    gross,stock,reserve = (terms[key] for key in ("cash","stock","reserve"))
    bonus = None if stock is None or reserve is None else stock+reserve
    multiplier = None if bonus is None else Fraction(1)+Fraction(bonus)
    types = []
    if gross:
        types.append("CASH_DIVIDEND")
        if not pay:
            issues.append("CASH_CREDIT_DATE_MISSING")
    if bonus:
        types.append("BONUS_SHARES")
        if not tradable:
            issues.append("BONUS_TRADABLE_DATE_MISSING")
        issues.append("BONUS_CREDIT_DATE_NOT_SUPPLIED_BY_SDK")
    # Date-only vendor statements never become invented first-public/vendor
    # timestamps or an earlier system observation. Existing strict ActionEvidence
    # admission remains separate and cannot consume this draft schema.
    issues.append("NO_HISTORICAL_SYSTEM_AVAILABILITY_PROOF")
    body = {"instrument":row["code"].replace(".","").upper(),"action_types":types,
        "announcement_date":announcement,"announcement_date_source":"VENDOR_dividPlanDate_DATE_ONLY_NOT_INDEPENDENT_PUBLICATION_PROOF",
        "record_date":record,"ex_date":ex,"cash_credit_date":pay,"bonus_tradable_date":tradable,"bonus_credit_date":None,
        "gross_cash_per_raw_share":_decimal_text(gross),"bonus_stock_per_raw_share":_decimal_text(stock),
        "reserve_stock_per_raw_share":_decimal_text(reserve),
        "share_multiplier_numerator":None if multiplier is None else multiplier.numerator,
        "share_multiplier_denominator":None if multiplier is None else multiplier.denominator,
        "tax_rate_scenario":_decimal_text(rate),"tax_per_raw_share_scenario":None if gross is None else _decimal_text(gross*rate),
        "tax_policy":"EXPLICIT_RESEARCH_SCENARIO_NOT_VENDOR_AFTER_TAX_OR_PERSONAL_TAX_VERIFICATION",
        "vendor_after_tax_text":row["dividCashPsAfterTax"],"term_derivations":derivations,
        "first_public_at":None,"vendor_published_at":None,"system_observed_at":observation["observed_at"],
        "historical_system_availability_proved":False,"terms_supported":not term_issues,
        "execution_blockers":sorted(set(issues+term_issues)),"execution_allowed":False,"raw_vendor_row":row}
    return {**body,"draft_id":digest(body)}


def parse_observation(value: dict[str,Any],request: dict[str,str],*,tax_rate_scenario: str) -> dict[str,Any]:
    value = deepcopy(value)
    require(type(value) is dict and set(value) == CAPTURE_FIELDS and value["source"] == "BaoStock query_dividend_data" and
            value["request"] == request and set(request) == {"code","year","yearType"} and request["yearType"] == "operate" and
            mainboard_code(request["code"].replace(".","").upper()) and re.fullmatch(r"\d{4}",request["year"]) is not None,
            "ACTION_SOURCE_CAPTURE_CONTRACT")
    _observed_reference(value)
    require(value["raw_transport_bytes_captured"] is False and type(value["sdk_page_size"]) is int and
            type(value["sdk_terminal_page_rows"]) is int and
            0 <= value["sdk_terminal_page_rows"] < value["sdk_page_size"],"ACTION_SOURCE_TERMINAL_PAGE")
    for name in ("query_started_at","observed_at","system_available_at"):
        clock(value[name])
    rate = number(tax_rate_scenario,"ACTION_SOURCE_EXPLICIT_TAX_RATE_SCENARIO")
    require(rate <= 1 and type(value["rows"]) is list,"ACTION_SOURCE_EXPLICIT_TAX_RATE_SCENARIO")
    records = []
    for row in value["rows"]:
        require(type(row) is dict and set(row) == ROW_FIELDS and all(type(v) is str for v in row.values()) and
                row["code"] == request["code"],"ACTION_SOURCE_ROW_CONTRACT")
        record = _draft(row,value,rate)
        require(record["ex_date"] is None or record["ex_date"][:4] == request["year"],"ACTION_SOURCE_OPERATE_YEAR_BINDING")
        records.append(record)
    require(len({digest(r["raw_vendor_row"]) for r in records}) == len(records),"ACTION_SOURCE_DUPLICATE_ROWS")
    body = {"schema_version":"qtrade.personal-vendor-action-term-drafts.v1","request":request,
        "draft_records":records,"observed_rows":len(records),"tax_rate_scenario":tax_rate_scenario,
        "purpose":"SOURCE_TERMS_AND_UNKNOWN_CLOCKS_NOT_EXECUTABLE_ACTION_EVIDENCE",
        "empty_response_is_no_event_proof":False,"coverage_certified":False,
        "events_emitted":False,"personal_economic_admission":False,"research_submission_allowed":False,"live_trading_enabled":False}
    return {**body,"source_parse_id":digest(body)}
