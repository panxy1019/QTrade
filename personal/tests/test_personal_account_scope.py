"""New independent account windows never inherit an earlier account's rights."""

from copy import deepcopy
from decimal import Decimal
import json

import pytest

pytest.importorskip("qlib")

from qtrade.research.personal.corporate_actions import EntitlementBook
from qtrade.research.personal.delisting import NativeSettlementBridge
from qtrade.research.personal.exchange import FifoLedger,native_source_fingerprint
from qtrade.research.personal.native_actions import NativeActionBridge,NativeRawPosition
from test_personal_compound_distributions import load,paired_document
from test_personal_corporate_actions import BASIS,DAYS,cash_event
from test_personal_delisting import evidence as settlement_evidence
from test_personal_native_execution import market as market,native as native


def test_flat_view_preserves_full_original_and_keeps_compound_legs_together(tmp_path):
    from qtrade.research.personal.account_scope import flat_account_view

    path,value = paired_document(tmp_path)
    value["events"].append(cash_event(event_id="future-cash",record_session=DAYS[3],ex_session=DAYS[4],credit_session=DAYS[4]))
    path.write_text(json.dumps(value),encoding="utf-8")
    original = load(path)
    before = path.read_bytes()
    view = flat_account_view(original,DAYS,[DAYS[2]])
    assert type(view) is type(original) and view is not original
    assert view.events == () and view.distributions == ()
    assert view.root == original.root and view.expected_sha256 == original.expected_sha256
    assert len(original.events) == 3 and len(original.distributions) == 1
    assert view.account_scope["included_event_ids"] == []
    assert set(view.account_scope["excluded_prior_event_ids"]) == {"dividend-1","bonus-1"}
    assert view.account_scope["excluded_future_event_ids"] == ["future-cash"]
    assert view.account_scope["basis_field"] == "record_session"
    assert path.read_bytes() == before
    pair = flat_account_view(original,DAYS,DAYS[:2])
    assert {event.event_id for event in pair.events} == {"dividend-1","bonus-1"}
    assert len(pair.distributions) == 1
    assert pair.account_scope["personal_economic_admission"] is False


@pytest.mark.parametrize("window",[[],[DAYS[0],DAYS[2]],[DAYS[1],DAYS[0]],[DAYS[0],DAYS[0]],["2026-10-31"]])
def test_flat_scope_rejects_missing_noncontiguous_or_foreign_calendar(tmp_path,window):
    from qtrade.research.personal.account_scope import flat_account_view

    path,_ = paired_document(tmp_path)
    with pytest.raises(ValueError,match="ACCOUNT_SCOPE"):
        flat_account_view(load(path),DAYS,window)


def test_scoped_views_cannot_be_rescoped_and_hide_original_exclusions(tmp_path):
    from qtrade.research.personal.account_scope import flat_account_view

    path,_ = paired_document(tmp_path)
    view = flat_account_view(load(path),DAYS,DAYS[:2])
    with pytest.raises(ValueError,match="ACCOUNT_SCOPE"):
        flat_account_view(view,DAYS,DAYS[2:])


def test_historical_validation_keeps_native_calendar_and_excludes_prior_delayed_rights(tmp_path):
    from qtrade.research.personal.account_scope import flat_account_view
    from qtrade.research.personal.contract import digest

    path,_ = paired_document(tmp_path)
    original = load(path)
    calendar = DAYS[2:]
    pins = {str(path):original.expected_sha256}
    with pytest.raises(ValueError,match="ACTION_EXPLICIT_SESSION_REQUIRED"):
        flat_account_view(original,calendar,calendar)
    view = flat_account_view(original,calendar,calendar,validation_calendar=DAYS,
                             validation_source_pins=pins)
    assert view.events == ()
    assert view.account_scope["excluded_prior_event_ids"] == ["bonus-1","dividend-1"]
    assert view.account_scope["calendar_id"] == digest(calendar)
    assert view.account_scope["validation_calendar"] == {
        "calendar_id":digest(DAYS),"source_pins":pins}
    position,ledger = NativeRawPosition(cash=30000),FifoLedger(calendar)
    bridge = bridge_for(view,"actions",position,ledger,calendar)
    for day in calendar:
        bridge.begin_session(day)
        bridge.record_close(day)
    assert position.get_cash() == position.calculate_value() == 30000
    assert position.dividend_receivable_cny == 0 and not position.bonus_receivable_shares
    assert not ledger.action_credits


def source_for(tmp_path,kind):
    if kind == "actions":
        path,_ = paired_document(tmp_path)
        return load(path)
    return settlement_evidence(tmp_path,DAYS)


def bridge_for(source,kind,position,ledger,calendar=DAYS):
    if kind == "actions":
        return NativeActionBridge(position,EntitlementBook(source,calendar,price_basis=BASIS),
                                  native_source_fingerprint(),quote_basis=BASIS,ledger=ledger)
    return NativeSettlementBridge(position,ledger,source,native_source_fingerprint(),calendar)


@pytest.mark.parametrize("kind",["actions","settlements"])
@pytest.mark.parametrize("dirty",["stock","receivable","fifo_history"])
def test_flat_scope_cannot_reset_positions_claims_or_previous_trade_history(tmp_path,kind,dirty):
    from qtrade.research.personal.account_scope import flat_account_view

    source = flat_account_view(source_for(tmp_path,kind),DAYS,DAYS)
    position = NativeRawPosition(cash=30000)
    ledger = FifoLedger(DAYS)
    if dirty == "stock":
        position._buy_stock("SH600000",1000,0,10)
        ledger.fill("SH600000",1,100,DAYS[0],1.0)
    elif dirty == "receivable":
        position.dividend_receivable_cny = Decimal("1.00")
    else:
        ledger.fill("SH600000",1,100,DAYS[0],1.0)
        ledger.fill("SH600000",0,100,DAYS[1],1.0)
    before = deepcopy((position.__dict__,ledger.__dict__))
    with pytest.raises(ValueError,match="ACCOUNT_SCOPE"):
        bridge_for(source,kind,position,ledger)
    assert before == (position.__dict__,ledger.__dict__)


@pytest.mark.parametrize("kind",["actions","settlements"])
def test_scoped_bridge_requires_first_declared_session_and_rejects_later_reuse(tmp_path,kind):
    from qtrade.research.personal.account_scope import flat_account_view

    source = flat_account_view(source_for(tmp_path,kind),DAYS,DAYS[3:])
    position,ledger = NativeRawPosition(cash=30000),FifoLedger(DAYS)
    bridge = bridge_for(source,kind,position,ledger)
    with pytest.raises(ValueError,match="ACCOUNT_SCOPE"):
        bridge.begin_session(DAYS[2])
    with pytest.raises(ValueError,match="ACCOUNT_SCOPE"):
        bridge.begin_session(DAYS[4])
    bridge.begin_session(DAYS[3])
    if kind == "actions":bridge.record_close(DAYS[3])
    bridge.begin_session(DAYS[4])
    assert position.get_cash() == position.calculate_value() == 30000
    assert not position.get_stock_list()
    if kind == "settlements":
        assert source.account_scope["basis_field"] == "conversion_session"
        assert source.account_scope["excluded_prior_event_ids"] == ["final-cash"]


@pytest.mark.parametrize("kind",["actions","settlements"])
def test_scoped_bridge_cannot_run_beyond_its_declared_rights_window(tmp_path,kind):
    from qtrade.research.personal.account_scope import flat_account_view

    source = flat_account_view(source_for(tmp_path,kind),DAYS,[DAYS[3]])
    bridge = bridge_for(source,kind,NativeRawPosition(cash=30000),FifoLedger(DAYS))
    bridge.begin_session(DAYS[3])
    if kind == "actions":bridge.record_close(DAYS[3])
    with pytest.raises(ValueError,match="ACCOUNT_SCOPE"):
        bridge.begin_session(DAYS[4])


@pytest.mark.parametrize("kind",["actions","settlements"])
def test_scope_calendar_must_match_the_actual_native_fifo_calendar(tmp_path,kind):
    from qtrade.research.personal.account_scope import flat_account_view

    source = flat_account_view(source_for(tmp_path,kind),DAYS,DAYS[3:])
    with pytest.raises(ValueError,match="ACCOUNT_SCOPE"):
        calendar = [*DAYS,"2026-11-09"]
        bridge_for(source,kind,NativeRawPosition(cash=30000),FifoLedger(calendar),calendar)


def test_resealed_scope_report_cannot_claim_economic_admission(tmp_path):
    from qtrade.research.personal.account_scope import flat_account_view
    from qtrade.research.personal.contract import digest

    source = flat_account_view(source_for(tmp_path,"actions"),DAYS,DAYS[3:])
    source.account_scope["personal_economic_admission"] = True
    source.account_scope["scope_id"] = digest({key:value for key,value in source.account_scope.items() if key != "scope_id"})
    with pytest.raises(ValueError,match="ACCOUNT_SCOPE"):
        bridge_for(source,"actions",NativeRawPosition(cash=30000),FifoLedger(DAYS))


@pytest.mark.parametrize("payment",[2,4])
def test_prior_cancellation_survives_scope_without_creating_old_account_cash(tmp_path,payment):
    from qtrade.research.personal.account_scope import flat_account_view

    original = settlement_evidence(tmp_path,DAYS,conversion=2,payment=payment)
    source = flat_account_view(original,DAYS,DAYS[3:])
    position,ledger = NativeRawPosition(cash=30000),FifoLedger(DAYS)
    bridge = bridge_for(source,"settlements",position,ledger)
    for session in DAYS[3:]:
        receipt = bridge.begin_session(session)
        assert bridge.converted_names == {"SH600000"}
        assert receipt["conversions"] == [] and receipt["cash_credit_cny"] == "0.00"
        assert receipt["prior_cancellation_event_ids"] == ["final-cash"]
    assert not bridge.entitlements and not bridge.paid and not ledger.closed
    assert position.get_cash() == position.calculate_value() == 30000
    assert position.settlement_receivable_cny == 0 and not position.get_stock_list()
    assert source.events == () and len(original.events) == 1
    assert source.account_scope["prior_cancellation_event_ids"] == ["final-cash"]


def test_future_conversion_does_not_block_an_earlier_independent_account(tmp_path):
    from qtrade.research.personal.account_scope import flat_account_view

    source = flat_account_view(settlement_evidence(tmp_path,DAYS),DAYS,DAYS[:2])
    bridge = bridge_for(source,"settlements",NativeRawPosition(cash=30000),FifoLedger(DAYS))
    for session in DAYS[:2]:
        bridge.begin_session(session)
        assert bridge.converted_names == set()
    assert source.account_scope["prior_cancellation_event_ids"] == []


def test_new_native_account_cannot_rebuy_cancelled_stock_with_conflicting_listed_quotes(market,tmp_path):
    from qtrade.research.personal.account_scope import flat_account_view
    from qtrade.research.personal.portfolio import run_personal_portfolio
    from test_personal_contract import software_contract

    codes = [f"SH60000{i}" for i in range(7)]
    case = market({(code,offset,"factor"):1.0 for code in codes for offset in range(25)})
    original = settlement_evidence(tmp_path/"settlement",case.sessions,conversion=2,payment=5)
    source = flat_account_view(original,case.sessions,case.sessions[3:8])
    quotes_before = case.quotes.copy(deep=True)
    output = case.root/"native-output"
    result = run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
        execution_sessions=case.sessions[3:8],instruments=case.codes,quotes=case.quotes,scores=case.scores,
        eligibility=case.eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),
        output=output,settlement_evidence=source)
    positions = json.loads((output/"positions.json").read_text())["positions"]
    orders = json.loads((output/"execution-orders.json").read_text())["orders"]
    decisions = json.loads((output/"decisions.json").read_text())["decisions"]
    transitions = json.loads((output/"settlement-transitions.json").read_text())["transitions"]
    accounting = json.loads((output/"accounting.json").read_text())
    assert all("SH600000" not in row["holdings"] for row in positions)
    assert all(row["instrument"] != "SH600000" for row in orders)
    assert any(item == {"instrument":"SH600000","reason":"FINAL_CASH_CANCELLED_SECURITY"}
               for row in decisions for item in row["exclusions"])
    assert all(row["settlement_receivable_cny"] == 0 for row in positions)
    assert all(row["cash_credit_cny"] == "0.00" and row["conversions"] == [] for row in transitions)
    assert accounting["total_final_settlement_cash_credits"] == "0.00"
    assert accounting["cash_shares_nav_cost_turnover_reconciled"] is True
    assert result["settlement_scope"]["prior_cancellation_event_ids"] == ["final-cash"]
    assert quotes_before.equals(case.quotes) and result["personal_economic_admission"] is False


def test_native_exchange_rejects_prior_cancelled_security_even_without_strategy_selection(market,native,tmp_path):
    from qtrade.research.personal.account_scope import flat_account_view
    from test_personal_native_execution import exchange_for,order,start

    case = market()
    source = flat_account_view(settlement_evidence(tmp_path/"settlement",case.sessions),case.sessions,case.sessions[3:8])
    exchange,_,_ = exchange_for(case,native)
    position = NativeRawPosition(cash=30000)
    exchange.settlement_bridge = NativeSettlementBridge(position,exchange.ledger,source,
                                                       native_source_fingerprint(),case.sessions)
    exchange.settlement_bridge.begin_session(case.sessions[3])
    start(exchange,case,position,3)
    assert not exchange.reserve_buy("cancelled-reservation","SH600000")
    buy = order(case,offset=3)
    assert exchange.deal_order(buy,position=position)[:2] == (0,0)
    assert exchange.events[-1]["rejection"] == "FINAL_CASH_CANCELLED_SECURITY"
    assert not exchange.reservations and not exchange.ledger.names()
    assert position.get_cash() == position.calculate_value() == 30000
