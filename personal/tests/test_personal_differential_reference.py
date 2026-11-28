"""Source-explicit reference coefficients never change investor entitlements."""

from copy import deepcopy
import json

import pytest

pytest.importorskip("qlib")

from qtrade.research.personal.corporate_actions import EntitlementBook
from qtrade.research.personal.exchange import FifoLedger,native_source_fingerprint
from qtrade.research.personal.native_actions import NativeActionBridge,NativeRawPosition
from test_personal_compound_distributions import load,paired_document
from test_personal_corporate_actions import BASIS,DAYS,bundle,cash_event,bonus_event
from test_personal_contract import software_contract
from test_personal_native_execution import market as market,native as native


def reference(events,*,participating=1822990731,total=1834328747,cash="1.39135",shares="1.00000"):
    return {"reference_id":"explicit-reference","event_ids":[event["event_id"] for event in events],
        "basis":"SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE",
        "participating_raw_shares":participating,"total_issued_raw_shares":total,
        "cash_per_total_issued_share":cash,"share_multiplier":shares,
        "coefficient_rounding":"HALF_UP_DECIMAL_PLACES","coefficient_decimal_places":5,
        "reference_price_rounding":"HALF_UP_FEN","source":events[0]["source"]}


def document(tmp_path,*,compound=False):
    if compound:
        path,value=paired_document(tmp_path,[cash_event(gross_cash_per_raw_share="1.4",tax_per_raw_share_scenario="0.28"),bonus_event()])
        value["distributions"][0]["reference_mark_policy"]="SOURCE_EXPLICIT_REFERENCE_INPUTS_BY_EVENT_SET"
    else:
        path=bundle(tmp_path,[cash_event(gross_cash_per_raw_share="1.4",tax_per_raw_share_scenario="0.28")]).evidence.path
        value=json.loads(path.read_text(encoding="utf-8"))
        value["distributions"]=[]
    value["schema_version"]="qtrade.personal-corporate-actions.v3"
    value["references"]=[reference(value["events"],shares="1.49691" if compound else "1.00000")]
    path.write_text(json.dumps(value),encoding="utf-8")
    return path,value


def test_source_explicit_cash_reference_uses_diluted_coefficient_and_pays_full_entitlement(tmp_path):
    path,_=document(tmp_path)
    source=load(path)
    ledger=FifoLedger(DAYS);ledger.fill("SH600000",1,100,DAYS[0],1.0)
    position=NativeRawPosition(cash=27594,position_dict={"SH600000":{"amount":100,"price":24.06}})
    bridge=NativeActionBridge(position,EntitlementBook(source,DAYS,price_basis=BASIS),native_source_fingerprint(),quote_basis=BASIS,ledger=ledger)
    bridge.begin_session(DAYS[0]);bridge.record_close(DAYS[0])
    ex=bridge.begin_session(DAYS[1])
    assert ex["derived_action_reference_marks"]["SH600000"]==pytest.approx(22.67)
    assert position.get_cash()==27594 and position.dividend_receivable_cny==112
    assert position.get_stock_amount("SH600000")==100 and ledger.quantity("SH600000")==100
    assert position.calculate_value()==pytest.approx(29973)
    bridge.record_close(DAYS[1]);bridge.begin_session(DAYS[2]);bridge.record_close(DAYS[2]);bridge.begin_session(DAYS[3])
    assert position.get_cash()==27706 and position.dividend_receivable_cny==0
    assert bridge.book.credits[-1]["entries"][0]["gross_cash_cny"]=="140.00"
    assert source.references[0]["cash_per_total_issued_share"]=="1.39135"


@pytest.mark.parametrize("gross,coefficient",[("0.0830000","0.0822942"),("0.0750000","0.0743622")])
def test_truncated_reference_supports_yingpaisi_implementation_coefficients(tmp_path,gross,coefficient):
    # The retained notices use these amounts. This fixture supplies synthetic
    # source/capture records and does not assert historical system availability.
    path,value=document(tmp_path)
    value["events"][0].update(gross_cash_per_raw_share=gross,tax_per_raw_share_scenario="0")
    value["references"][0].update(participating_raw_shares=146540276,total_issued_raw_shares=147796976,
        cash_per_total_issued_share=coefficient,share_multiplier="1.0000000",
        coefficient_rounding="TRUNCATE_DECIMAL_PLACES",coefficient_decimal_places=7)
    path.write_text(json.dumps(value),encoding="utf-8")
    assert load(path).references[0]["cash_per_total_issued_share"]==coefficient
    value["references"][0]["coefficient_rounding"]="HALF_UP_DECIMAL_PLACES"
    path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError,match="ACTION_SOURCE_REFERENCE_COEFFICIENT_CONFLICT"):
        load(path)


def test_truncation_applies_to_bonus_reference_coefficient_with_original_entitlement(tmp_path):
    path,value=document(tmp_path,compound=True)
    value["references"][0].update(participating_raw_shares=3,total_issued_raw_shares=7,
        cash_per_total_issued_share="0.60000",share_multiplier="1.21428",
        coefficient_rounding="TRUNCATE_DECIMAL_PLACES")
    path.write_text(json.dumps(value),encoding="utf-8")
    source=load(path)
    bonus=next(event for event in source.events if event.action_type=="BONUS_SHARES")
    assert (bonus.share_multiplier_numerator,bonus.share_multiplier_denominator)==(3,2)
    value["references"][0]["share_multiplier"]="1.21429"
    path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError,match="ACTION_SOURCE_REFERENCE_COEFFICIENT_CONFLICT"):
        load(path)


@pytest.mark.parametrize("rounding",["HALF_UP_DECIMAL_PLACES","TRUNCATE_DECIMAL_PLACES"])
@pytest.mark.parametrize("field",["cash_per_total_issued_share","share_multiplier"])
def test_each_reference_rounding_policy_rejects_wrong_coefficients(tmp_path,rounding,field):
    path,value=document(tmp_path)
    value["references"][0]["coefficient_rounding"]=rounding
    value["references"][0][field]="1.11111"
    path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError,match="ACTION_SOURCE_REFERENCE_COEFFICIENT_CONFLICT"):
        load(path)


@pytest.mark.parametrize("rounding",["UNKNOWN",None,["TRUNCATE_DECIMAL_PLACES"]])
def test_unknown_reference_coefficient_rounding_is_rejected(tmp_path,rounding):
    path,value=document(tmp_path)
    value["references"][0]["coefficient_rounding"]=rounding
    path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError,match="ACTION_SOURCE_REFERENCE_BASIS_OR_ROUNDING"):
        load(path)


@pytest.mark.parametrize("compound",[False,True])
@pytest.mark.parametrize("change",["no_references","cash_conflict","share_conflict","wrong_basis","wrong_rounding",
    "unknown_precision","participating_above_total","bool_shares","duplicate","unknown_event","partial_group",
    "foreign_source","unknown_field"])
def test_explicit_reference_requires_complete_source_bound_reconciled_inputs(tmp_path,compound,change):
    path,value=document(tmp_path,compound=compound)
    item=value["references"][0]
    if change=="no_references":value["references"]=[]
    elif change=="cash_conflict":item["cash_per_total_issued_share"]="1.4"
    elif change=="share_conflict":item["share_multiplier"]="1.1"
    elif change=="wrong_basis":item["basis"]="INFERRED_FROM_FACTOR"
    elif change=="wrong_rounding":item["reference_price_rounding"]="UNKNOWN"
    elif change=="unknown_precision":item["coefficient_decimal_places"]=None
    elif change=="participating_above_total":item["participating_raw_shares"]=item["total_issued_raw_shares"]+1
    elif change=="bool_shares":item["participating_raw_shares"]=True
    elif change=="duplicate":value["references"].append(deepcopy(item))
    elif change=="unknown_event":item["event_ids"]=["foreign"]
    elif change=="partial_group":item["event_ids"]=item["event_ids"][:-1]
    elif change=="foreign_source":item["source"]="missing.pdf"
    else:item["allow_mismatch"]=True
    path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError):load(path)


@pytest.mark.parametrize("compound",[False,True])
def test_differential_reference_sets_are_filtered_with_new_account_rights(tmp_path,compound):
    from qtrade.research.personal.account_scope import flat_account_view

    path,_=document(tmp_path,compound=compound)
    source=load(path)
    assert len(source.references)==1
    view=flat_account_view(source,DAYS,DAYS[3:])
    assert view.events==() and view.references==()
    assert len(source.references)==1


@pytest.mark.parametrize("version",["v1","v2"])
def test_old_versions_cannot_silently_gain_reference_overrides(tmp_path,version):
    path,value=document(tmp_path,compound=version=="v2")
    value["schema_version"]="qtrade.personal-corporate-actions."+version
    if version=="v1":value.pop("distributions")
    path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError):load(path)


@pytest.mark.parametrize("field,value",[("cash_per_total_issued_share",1.39135),("share_multiplier",1.0)])
def test_source_coefficients_require_exact_decimal_strings(tmp_path,field,value):
    path,value_doc=document(tmp_path)
    value_doc["references"][0][field]=value
    path.write_text(json.dumps(value_doc),encoding="utf-8")
    with pytest.raises(ValueError,match="SOURCE_REFERENCE"):
        load(path)


def test_two_reference_slots_require_full_coverage_and_scope_keeps_only_its_rights(tmp_path):
    from qtrade.research.personal.account_scope import flat_account_view

    path,value=document(tmp_path)
    later=cash_event(event_id="later-cash",gross_cash_per_raw_share="1.4",tax_per_raw_share_scenario="0.28",
                     record_session=DAYS[2],ex_session=DAYS[3],credit_session=DAYS[4])
    value["events"].append(later)
    path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError,match="SOURCE_REFERENCE_COVERAGE"):load(path)
    item=reference([later]);item["reference_id"]="later-reference"
    value["references"].append(item)
    path.write_text(json.dumps(value),encoding="utf-8")
    source=load(path)
    view=flat_account_view(source,DAYS,DAYS[2:])
    assert [event.event_id for event in view.events]==["later-cash"]
    assert [item["reference_id"] for item in view.references]==["later-reference"]
    assert len(source.events)==len(source.references)==2


def test_invalid_derived_reference_cannot_commit_same_day_cash_or_book_state(tmp_path):
    path,value=document(tmp_path)
    value["events"][0]["credit_session"]=DAYS[1]
    path.write_text(json.dumps(value),encoding="utf-8")
    ledger=FifoLedger(DAYS);ledger.fill("SH600000",1,100,DAYS[0],1.0)
    position=NativeRawPosition(cash=29900,position_dict={"SH600000":{"amount":100,"price":1.0}})
    bridge=NativeActionBridge(position,EntitlementBook(load(path),DAYS,price_basis=BASIS),native_source_fingerprint(),quote_basis=BASIS,ledger=ledger)
    bridge.begin_session(DAYS[0]);bridge.record_close(DAYS[0])
    state=lambda:(position.__dict__,{key:value for key,value in bridge.book.__dict__.items() if key!="evidence"},ledger.__dict__,bridge.receipts)
    before=deepcopy(state())
    with pytest.raises(ValueError,match="REFERENCE_MARK"):
        bridge.begin_session(DAYS[1])
    assert before==state()


@pytest.mark.parametrize("compound,bonus_credit,cash_credit,end",[(False,3,3,12),(True,3,3,12),(True,8,9,12),(True,9,10,7)])
def test_differential_reference_native_account_cash_shares_and_independent_audit(
        market,tmp_path,monkeypatch,compound,bonus_credit,cash_credit,end):
    from qtrade.research.personal import native_actions
    from qtrade.research.personal.portfolio import run_personal_portfolio

    codes=[f"SH60000{i}" for i in range(7)]
    after=15.14 if compound else 22.67
    overrides={(code,offset,"factor"):1.0 for code in codes for offset in range(25)}
    overrides.update({("SH600000",offset,field):(24.06 if offset<3 else after)
                      for offset in range(25) for field in ("open","high","low","close","vwap")})
    case=market(overrides)
    path,value=document(tmp_path,compound=compound)
    for event in value["events"]:
        event.update(record_session=case.sessions[2],ex_session=case.sessions[3],
            credit_session=case.sessions[bonus_credit if event["action_type"]=="BONUS_SHARES" else cash_credit],
            first_public_at="2024-01-02T10:00:00+08:00",vendor_published_at="2024-01-02T10:01:00+08:00",
            system_observed_at="2024-01-02T10:02:00+08:00")
        if event["action_type"]=="BONUS_SHARES":event["tradable_session"]=case.sessions[max(bonus_credit,9)]
    path.write_text(json.dumps(value),encoding="utf-8")
    audit=native_actions.audit_cash_action_accounting
    calls=[]
    def capture(*args,**kwargs):
        calls.append((args,kwargs))
        return audit(*args,**kwargs)
    monkeypatch.setattr(native_actions,"audit_cash_action_accounting",capture)
    output=case.root/"native-output"
    quotes=case.quotes.copy(deep=True)
    result=run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
        execution_sessions=case.sessions[1:end+1],instruments=case.codes,quotes=case.quotes,scores=case.scores,
        eligibility=case.eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),output=output,action_evidence=load(path,case.sessions))
    positions=json.loads((output/"positions.json").read_text())["positions"]
    transitions=json.loads((output/"action-transitions.json").read_text())["transitions"]
    accounting=json.loads((output/"accounting.json").read_text())
    quantity=positions[1]["holdings"]["SH600000"]
    assert quantity>0 and quantity%100==0
    expected_net=quantity*1.12
    assert positions[2]["dividend_receivable_cny"]==pytest.approx(expected_net if cash_credit>3 else 0)
    assert positions[2]["cash"]==pytest.approx(positions[1]["cash"]+(expected_net if cash_credit==3 else 0))
    assert positions[2]["net_asset_value"]==pytest.approx(positions[1]["net_asset_value"]-quantity*(.23 if compound else .27),abs=.002)
    assert accounting["source_reference_mark_groups_checked"]==1
    assert transitions[2]["source_reference_ids"]==["explicit-reference"]
    assert transitions[2]["derived_action_reference_marks"]["SH600000"]==pytest.approx(after)
    assert accounting["cash_shares_nav_cost_turnover_reconciled"] is True
    assert result["continuous_native_backtest_calls"]==1 and quotes.equals(case.quotes)
    assert result["personal_economic_admission"] is False
    args,kwargs=calls[0]
    args[3].receipts[2]["source_reference_ids"]=[]
    with pytest.raises(ValueError,match="ACCOUNTING_SOURCE_REFERENCE"):
        audit(*args,**kwargs)
    args[3].receipts[2]["source_reference_ids"]=["explicit-reference"]
    args[3].receipts[2]["derived_action_reference_marks"]["SH600000"]+=.25
    with pytest.raises(ValueError,match="ACCOUNTING_SOURCE_REFERENCE"):
        audit(*args,**kwargs)
