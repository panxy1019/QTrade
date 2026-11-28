"""Native continuous bonus/receivable/FIFO integration using synthetic originals."""

from collections import deque
from copy import deepcopy
import json

import pytest

pytest.importorskip("qlib")

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.corporate_actions import ActionEvidence, EntitlementBook
from qtrade.research.personal.exchange import FifoLedger, RawLot, native_source_fingerprint
from qtrade.research.personal.native_actions import NativeActionBridge, NativeRawPosition
from qtrade.research.personal.portfolio import run_personal_portfolio
from test_personal_contract import software_contract
from test_personal_corporate_actions import BASIS, DAYS, bonus_event, bundle
from test_personal_native_execution import market as market, native as native, exchange_for


def test_bonus_fifo_keeps_entry_age_locks_and_skips_locked_batches():
    ledger = FifoLedger(DAYS)
    ledger.fill("SH600000",1,100,DAYS[0],1.0)
    ledger.credit_bonus(event_id="bonus",code="SH600000",record_lots=deepcopy(list(ledger.lots["SH600000"])),
        numerator=3,denominator=2,credit_session=DAYS[1],tradable_session=DAYS[3])
    assert ledger.quantity("SH600000") == 150
    assert ledger.sellable("SH600000",DAYS[1]) == 100
    ledger.fill("SH600000",0,100,DAYS[1],1.0)
    ledger.fill("SH600000",1,100,DAYS[1],1.0)
    assert ledger.sellable("SH600000",DAYS[2]) == 100
    ledger.fill("SH600000",0,100,DAYS[2],1.0)  # Skip older locked bonus.
    assert ledger.quantity("SH600000") == 50
    assert ledger.sellable("SH600000",DAYS[2]) == 0
    assert ledger.sellable("SH600000",DAYS[3]) == 50
    ledger.fill("SH600000",0,50,DAYS[3],1.0)
    assert ledger.closed[-1]["entry_session"] == DAYS[0]
    assert ledger.closed[-1]["action_event_id"] == "bonus" and not ledger.names()


def test_fractional_record_lot_requires_allotment_even_when_total_is_integer():
    ledger = FifoLedger(DAYS)
    ledger.lots["SH600000"] = deque([RawLot(DAYS[0],1),RawLot(DAYS[0],1)])
    ledger.factors["SH600000"] = 1.0
    before = deepcopy(ledger.__dict__)
    with pytest.raises(ValueError,match="FRACTIONAL_LOT_ALLOTMENT"):
        ledger.credit_bonus(event_id="bonus",code="SH600000",record_lots=list(ledger.lots["SH600000"]),
            numerator=3,denominator=2,credit_session=DAYS[1],tradable_session=DAYS[3])
    assert ledger.__dict__ == before


def test_bonus_credit_replay_and_missing_claim_price_do_not_invent_assets(tmp_path):
    ledger = FifoLedger(DAYS)
    ledger.fill("SH600000",1,100,DAYS[0],1.0)
    terms = dict(event_id="bonus",code="SH600000",record_lots=deepcopy(list(ledger.lots["SH600000"])),
                 numerator=3,denominator=2,credit_session=DAYS[1],tradable_session=DAYS[3])
    ledger.credit_bonus(**terms)
    before = deepcopy(ledger.__dict__)
    with pytest.raises(ValueError,match="REPLAY"):
        ledger.credit_bonus(**terms)
    assert ledger.__dict__ == before


def test_delayed_bonus_credit_after_sale_recreates_real_native_position_and_preserves_nav(tmp_path):
    book = bundle(tmp_path,[bonus_event()])
    ledger = FifoLedger(DAYS)
    ledger.fill("SH600000",1,100,DAYS[0],1.0)
    position = NativeRawPosition(cash=29000,position_dict={"SH600000":{"amount":100,"price":10.0}})
    action = NativeActionBridge(position,book,native_source_fingerprint(),quote_basis=BASIS,ledger=ledger)
    action.begin_session(DAYS[0]);action.record_close(DAYS[0])
    action.begin_session(DAYS[1])
    assert position.bonus_receivable_shares == {"SH600000":50}
    assert position.calculate_value() == pytest.approx(30000)
    # Sell the parent at its ex reference; bonus shares remain a noncash claim.
    price = position.get_stock_price("SH600000")
    position._sell_stock("SH600000",100*price,0,price)
    ledger.fill("SH600000",0,100,DAYS[1],1.0)
    action.record_close(DAYS[1])
    assert not position.get_stock_list() and position.calculate_value() == pytest.approx(30000)
    credited = action.begin_session(DAYS[2])
    assert credited["after_raw_holdings"] == {"SH600000":50}
    assert position.bonus_receivable_shares == {} and position.calculate_value() == pytest.approx(30000)
    assert ledger.sellable("SH600000",DAYS[2]) == 0
    assert ledger.sellable("SH600000",DAYS[3]) == 50


def test_pending_bonus_name_and_exposure_count_after_parent_disposal(market,tmp_path,native):
    codes = [f"SH60000{i}" for i in range(7)]
    case = market({(code,offset,"factor"):1.0 for code in codes for offset in range(25)})
    evidence = make_evidence(tmp_path,case,8,9)
    exchange,_,contract = exchange_for(case,native)
    ledger = exchange.ledger
    for code in case.codes[:5]:
        ledger.fill(code,1,100,case.sessions[0],1.0)
    position = NativeRawPosition(cash=20000,position_dict={c:{"amount":100,"price":20.0} for c in codes[:5]})
    action = NativeActionBridge(position,EntitlementBook(evidence,case.sessions,price_basis=BASIS),
        contract.native_source_sha256,quote_basis=BASIS,ledger=ledger)
    action.begin_session(case.sessions[2]);action.record_close(case.sessions[2])
    action.begin_session(case.sessions[3])
    price = position.get_stock_price(codes[0])
    position._sell_stock(codes[0],100*price,0,price)
    ledger.fill(codes[0],0,100,case.sessions[3],1.0)
    exchange.action_bridge = action
    exchange.begin_session(case.sessions[3],position)
    assert len(ledger.names()) == 4 and not exchange.reserve_buy("sixth",codes[5])
    assert exchange.reserve_buy("same-pending-name",codes[0])
    values = {c:position.get_stock_amount(c)*position.get_stock_price(c) for c in ledger.names()}
    labels = {c:("ALL",) for c in codes}
    exchange.configure_buy_limits(prior_nav=position.calculate_value(),prior_held_values=values,
        theme_labels=labels,bonus_receivable_values=position.bonus_receivable_values())
    assert exchange.risk_context["held_values"][codes[0]] == pytest.approx(50*20/1.5)
    assert sum(exchange.risk_context["held_values"].values()) == pytest.approx(sum(values.values())+50*20/1.5)


def test_bonus_claim_without_current_observed_quote_refuses_accepted_nav(market,tmp_path):
    import numpy as np

    codes = [f"SH60000{i}" for i in range(7)]
    overrides = {(code,offset,"factor"):1.0 for code in codes for offset in range(25)}
    overrides.update({("SH600000",offset,field):(40 if offset < 3 else 40/1.5) for offset in range(25)
                      for field in ("open","high","low","close","vwap")})
    overrides.update({("SH600000",7,field):np.nan for field in ("open","high","low","close","vwap")})
    overrides.update({("SH600000",7,field):1.0 for field in ("buy_block","sell_block")})
    overrides[("SH600000",7,"capacity")] = 0
    case = market(overrides)
    evidence = make_evidence(tmp_path,case,9,10)
    with pytest.raises(ValueError,match="BONUS_RECEIVABLE_OBSERVED_MARK_REQUIRED"):
        run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
            execution_sessions=case.sessions[1:8],instruments=case.codes,quotes=case.quotes,scores=case.scores,
            eligibility=case.eligibility,themes=case.themes,
            contract=software_contract(native_source_sha256=native_source_fingerprint()),
            output=case.root/"native-output",action_evidence=evidence)
    assert not (case.root/"native-output/report.parquet").exists()


def make_evidence(tmp_path,case,credit,tradable):
    directory = tmp_path/"bonus-originals"
    directory.mkdir()
    source = bundle(directory,[bonus_event()]).evidence.path
    document = json.loads(source.read_text())
    event = bonus_event(record_session=case.sessions[2],ex_session=case.sessions[3],credit_session=case.sessions[credit],
        tradable_session=case.sessions[tradable],first_public_at="2024-01-02T10:00:00+08:00",
        vendor_published_at="2024-01-02T10:01:00+08:00",system_observed_at="2024-01-02T10:02:00+08:00")
    document["events"] = [event]
    source.write_text(json.dumps(document))
    return ActionEvidence(source.parent,file_hash(source),case.sessions)


@pytest.mark.parametrize("credit,tradable,end",[(3,3,12),(3,9,12),(8,9,12),(9,10,7)])
def test_one_native_account_bonus_cash_shares_nav_locks_and_odd_lot_exit(market,tmp_path,credit,tradable,end):
    codes = [f"SH60000{i}" for i in range(7)]
    overrides = {(code,offset,"factor"):1.0 for code in codes for offset in range(25)}
    overrides.update({("SH600000",offset,field):(40 if offset < 3 else 40/1.5) for offset in range(25)
                      for field in ("open","high","low","close","vwap")})
    case = market(overrides)
    evidence = make_evidence(tmp_path,case,credit,tradable)
    quote_before = case.quotes.copy(deep=True)
    result = run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
        execution_sessions=case.sessions[1:end+1],instruments=case.codes,quotes=case.quotes,scores=case.scores,
        eligibility=case.eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),
        output=case.root/"native-output",action_evidence=evidence)
    output = case.root/"native-output"
    snapshots = json.loads((output/"positions.json").read_text())["positions"]
    accounting = json.loads((output/"accounting.json").read_text())
    fifo = json.loads((output/"fifo.json").read_text())
    owned = snapshots[1]["holdings"]["SH600000"]
    assert owned == 100
    assert result["bonus_share_fifo_integration_implemented"] is True
    assert result["continuous_native_backtest_calls"] == result["engine_account_initializations"] == 1
    assert accounting["cash_shares_nav_cost_turnover_reconciled"] is True
    assert snapshots[2]["cash"] == snapshots[1]["cash"]
    assert snapshots[2]["net_asset_value"] == pytest.approx(snapshots[1]["net_asset_value"],abs=0.001)
    if end < credit:
        assert snapshots[-1]["bonus_receivable_shares"] == {"SH600000":50}
        assert "SH600000" not in snapshots[-1]["holdings"]
    else:
        assert fifo["action_credits"][0]["raw_shares"] == 50
        bonus_closes = [r for r in fifo["closed"] if r.get("action_event_id")]
        assert len(bonus_closes) == 1 and bonus_closes[0]["raw_shares"] == 50
        assert bonus_closes[0]["exit_session"] >= case.sessions[tradable]
        assert bonus_closes[0]["entry_session"] == case.sessions[1]
    assert quote_before.equals(case.quotes)
    assert result["personal_economic_admission"] is False
