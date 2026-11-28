"""Explicit compound distributions; announcements and prices are synthetic."""

from copy import deepcopy
from collections import deque
import json

import pytest

pytest.importorskip("qlib")

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.corporate_actions import ActionEvidence,EntitlementBook
from qtrade.research.personal.exchange import FifoLedger,RawLot,native_source_fingerprint
from qtrade.research.personal.native_actions import NativeActionBridge,NativeRawPosition
from test_personal_corporate_actions import BASIS,DAYS,bonus_event,bundle,cash_event
from test_personal_contract import software_contract
from test_personal_native_execution import market as market,native as native


def paired_document(tmp_path,events=None):
    book = bundle(tmp_path,[cash_event()])
    path = book.evidence.path
    value = json.loads(path.read_text(encoding="utf-8"))
    value["schema_version"] = "qtrade.personal-corporate-actions.v2"
    value["events"] = [cash_event(),bonus_event()] if events is None else events
    value["distributions"] = [{"distribution_id":"combined-1","event_ids":["dividend-1","bonus-1"],
        "quantity_basis":"RECORD_CLOSE_RAW_SHARES_BEFORE_ALL_DISTRIBUTION_LEGS",
        "reference_mark_policy":"SUBTRACT_GROSS_CASH_THEN_DIVIDE_SHARE_MULTIPLIER"}]
    path.write_text(json.dumps(value),encoding="utf-8")
    return path,value


def load(path,sessions=DAYS):
    return ActionEvidence(path.parent,file_hash(path),sessions)


def test_v1_does_not_infer_compound_group_from_coincident_dates(tmp_path):
    path,value = paired_document(tmp_path)
    value["schema_version"] = "qtrade.personal-corporate-actions.v1"
    value.pop("distributions")
    path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError,match="SIMULTANEOUS_EVENTS_UNSUPPORTED"):
        load(path)


@pytest.mark.parametrize("bonus_first",[False,True])
def test_compound_ex_mark_and_dual_receivables_ignore_document_order(tmp_path,bonus_first):
    events = [bonus_event(),cash_event()] if bonus_first else [cash_event(),bonus_event()]
    path,_ = paired_document(tmp_path,events)
    book = EntitlementBook(load(path),DAYS,price_basis=BASIS)
    ledger = FifoLedger(DAYS)
    ledger.fill("SH600000",1,100,DAYS[0],1.0)
    position = NativeRawPosition(cash=29000,position_dict={"SH600000":{"amount":100,"price":10.0}})
    action = NativeActionBridge(position,book,native_source_fingerprint(),quote_basis=BASIS,ledger=ledger)
    action.begin_session(DAYS[0]);action.record_close(DAYS[0])
    ex = action.begin_session(DAYS[1])
    assert ex["derived_action_reference_marks"]["SH600000"] == pytest.approx(6.0)
    assert position.get_cash() == 29000 and position.dividend_receivable_cny == 80
    assert position.bonus_receivable_shares == {"SH600000":50}
    assert position.calculate_value() == pytest.approx(29980)
    assert action.book.entitlements == {"dividend-1":100,"bonus-1":100}
    assert action.book.pending_entitlement_names(DAYS[1]) == {"SH600000"}
    # Parent sale does not spend either receivable or erase the recorded rights.
    position._sell_stock("SH600000",600,0,6)
    ledger.fill("SH600000",0,100,DAYS[1],1.0)
    action.record_close(DAYS[1])
    action.begin_session(DAYS[2])
    assert position.get_cash() == 29600 and position.get_stock_amount("SH600000") == 50
    assert position.dividend_receivable_cny == 80 and position.bonus_receivable_shares == {}
    assert ledger.sellable("SH600000",DAYS[2]) == 0
    action.record_close(DAYS[2]);action.begin_session(DAYS[3])
    assert position.get_cash() == 29680 and position.dividend_receivable_cny == 0
    assert position.calculate_value() == pytest.approx(29980)
    assert ledger.sellable("SH600000",DAYS[3]) == 50
    assert ledger.lots["SH600000"][0].entry_session == DAYS[0]
    assert ex["personal_economic_admission"] is False


@pytest.mark.parametrize("credit_bonus,credit_cash",[(1,1),(1,3),(3,1)])
def test_compound_separate_credit_dates_use_original_record_quantity(tmp_path,credit_bonus,credit_cash):
    events = [bonus_event(credit_session=DAYS[credit_bonus],tradable_session=DAYS[3]),
              cash_event(credit_session=DAYS[credit_cash])]
    path,_ = paired_document(tmp_path,events)
    ledger = FifoLedger(DAYS);ledger.fill("SH600000",1,100,DAYS[0],1.0)
    position = NativeRawPosition(cash=29000,position_dict={"SH600000":{"amount":100,"price":10.0}})
    action = NativeActionBridge(position,EntitlementBook(load(path),DAYS,price_basis=BASIS),
                               native_source_fingerprint(),quote_basis=BASIS,ledger=ledger)
    action.begin_session(DAYS[0]);action.record_close(DAYS[0])
    for index in range(1,4):
        action.begin_session(DAYS[index])
        assert position.get_cash() == 29000+(80 if index>=credit_cash else 0)
        assert position.get_stock_amount("SH600000") == 100+(50 if index>=credit_bonus else 0)
        assert position.calculate_value() == pytest.approx(29980)
        assert ledger.sellable("SH600000",DAYS[index]) == (150 if index==3 else 100)
        action.record_close(DAYS[index])


@pytest.mark.parametrize("change",["missing_group","wrong_basis","wrong_mark_policy","duplicate_leg",
    "unknown_leg","same_type","different_record","different_instrument","different_clock","different_source",
    "third_leg","duplicate_group","unknown_group_field"])
def test_compound_requires_exactly_one_coherent_explicit_pair(tmp_path,change):
    path,value = paired_document(tmp_path)
    group = value["distributions"][0]
    if change == "missing_group":value["distributions"] = []
    elif change == "wrong_basis":group["quantity_basis"] = "POST_BONUS_HOLDINGS"
    elif change == "wrong_mark_policy":group["reference_mark_policy"] = "DIVIDE_THEN_SUBTRACT_CASH"
    elif change == "duplicate_leg":group["event_ids"] = ["dividend-1","dividend-1"]
    elif change == "unknown_leg":group["event_ids"] = ["dividend-1","unknown"]
    elif change == "same_type":value["events"][1] = cash_event(event_id="bonus-1")
    elif change == "different_record":value["events"][1].update(record_session=DAYS[1],ex_session=DAYS[2])
    elif change == "different_instrument":value["events"][1]["instrument"] = "SH600001"
    elif change == "different_clock":value["events"][1]["first_public_at"] = "2026-10-29T15:59:00+08:00"
    elif change == "different_source":
        original = path.parent/"second.txt";original.write_text("SECOND_SYNTHETIC_SOURCE",encoding="utf-8")
        value["events"][1]["source"] = "second.txt"
        value["files"]["second.txt"] = {"bytes":original.stat().st_size,"sha256":file_hash(original)}
    elif change == "third_leg":value["events"].append(cash_event(event_id="extra-cash"))
    elif change == "duplicate_group":value["distributions"].append(deepcopy(group))
    else:group["inferred_from_factor"] = True
    path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError):load(path)


def test_fractional_bonus_cannot_commit_a_same_day_cash_credit_first(tmp_path):
    path,_ = paired_document(tmp_path,[cash_event(credit_session=DAYS[1]),bonus_event()])
    ledger = FifoLedger(DAYS)
    ledger.lots["SH600000"] = deque([RawLot(DAYS[0],101)])
    ledger.factors["SH600000"] = 1.0  # Existing odd holdings, never a fabricated101-share buy.
    position = NativeRawPosition(cash=28990,position_dict={"SH600000":{"amount":101,"price":10.0}})
    action = NativeActionBridge(position,EntitlementBook(load(path),DAYS,price_basis=BASIS),
                               native_source_fingerprint(),quote_basis=BASIS,ledger=ledger)
    action.begin_session(DAYS[0]);action.record_close(DAYS[0])
    original_book = action.book
    state = lambda:{key:value for key,value in action.book.__dict__.items() if key != "evidence"}
    before = deepcopy((position.__dict__,state(),ledger.__dict__))
    with pytest.raises(ValueError,match="FRACTIONAL_ALLOTMENT"):
        action.begin_session(DAYS[1])
    assert action.book is original_book and before == (position.__dict__,state(),ledger.__dict__)


@pytest.mark.parametrize("credit_bonus,credit_cash,end",[(3,3,12),(8,9,12),(9,10,7)])
def test_compound_distribution_continuous_native_account_and_independent_reference_check(
        market,tmp_path,monkeypatch,credit_bonus,credit_cash,end):
    from qtrade.research.personal import native_actions
    from qtrade.research.personal.portfolio import run_personal_portfolio

    codes = [f"SH60000{i}" for i in range(7)]
    overrides = {(code,offset,"factor"):1.0 for code in codes for offset in range(25)}
    overrides.update({("SH600000",offset,field):(40 if offset<3 else 26) for offset in range(25)
                      for field in ("open","high","low","close","vwap")})
    case = market(overrides)
    events = [bonus_event(credit_session=case.sessions[credit_bonus],tradable_session=case.sessions[max(credit_bonus,9)]),
              cash_event(credit_session=case.sessions[credit_cash])]
    for event in events:
        event.update(record_session=case.sessions[2],ex_session=case.sessions[3],
            first_public_at="2024-01-02T10:00:00+08:00",vendor_published_at="2024-01-02T10:01:00+08:00",
            system_observed_at="2024-01-02T10:02:00+08:00")
    path,_ = paired_document(tmp_path,events)
    original = native_actions.audit_cash_action_accounting
    captured = []
    def audit(*args,**kwargs):
        captured.append((args,kwargs))
        return original(*args,**kwargs)
    monkeypatch.setattr(native_actions,"audit_cash_action_accounting",audit)
    before_quotes = case.quotes.copy(deep=True)
    output = case.root/"native-output"
    result = run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
        execution_sessions=case.sessions[1:end+1],instruments=case.codes,quotes=case.quotes,scores=case.scores,
        eligibility=case.eligibility,themes=case.themes,contract=software_contract(native_source_sha256=native_source_fingerprint()),
        output=output,action_evidence=load(path,case.sessions))
    snapshots = json.loads((output/"positions.json").read_text())["positions"]
    accounting = json.loads((output/"accounting.json").read_text())
    assert snapshots[1]["holdings"]["SH600000"] == 100
    assert snapshots[2]["net_asset_value"] == pytest.approx(snapshots[1]["net_asset_value"]-20,abs=0.001)
    assert snapshots[2]["cash"] == snapshots[1]["cash"]+(80 if credit_cash==3 else 0)
    assert result["continuous_native_backtest_calls"] == result["engine_account_initializations"] == 1
    assert result["personal_economic_admission"] is False and before_quotes.equals(case.quotes)
    assert accounting["cash_shares_nav_cost_turnover_reconciled"] is True
    assert accounting["compound_reference_mark_groups_checked"] == 1
    if credit_bonus>end:
        assert snapshots[-1]["bonus_receivable_shares"] == {"SH600000":50}
    else:
        fifo = json.loads((output/"fifo.json").read_text())
        assert fifo["action_credits"][0]["raw_shares"] == 50
        assert all(r["entry_session"] == case.sessions[1] for r in fifo["closed"] if r.get("action_event_id"))
    args,kwargs = captured[0]
    args[3].receipts[2]["derived_action_reference_marks"]["SH600000"] += 0.25
    with pytest.raises(ValueError,match="ACCOUNTING_COMPOUND_REFERENCE"):
        original(*args,**kwargs)
