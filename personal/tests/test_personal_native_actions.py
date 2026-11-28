"""Real native Position transitions with explicit synthetic action evidence."""

from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP

import pytest
import json
from copy import deepcopy as copy_state

pytest.importorskip("qlib")

from qtrade.research.personal.exchange import native_source_fingerprint
from qtrade.research.personal.native_actions import NativeActionBridge, NativeRawPosition
from test_personal_corporate_actions import BASIS, DAYS, bonus_event, bundle, cash_event
from test_personal_native_execution import market as market, native as native
from test_personal_contract import software_contract
from qtrade.research.personal.portfolio import run_personal_portfolio


def bridge(tmp_path, event):
    position = NativeRawPosition(cash=29000,position_dict={"SH600000":{"amount":100,"price":10.0}})
    book = bundle(tmp_path,[event])
    return NativeActionBridge(position,book,native_source_fingerprint(),quote_basis=BASIS)


def test_native_cash_dividend_receivable_and_credit_do_not_double_count_or_enable_early_buy(tmp_path):
    action = bridge(tmp_path,cash_event())
    action.begin_session(DAYS[0]); action.record_close(DAYS[0])
    assert action.position.calculate_value() == 30000
    ex = action.begin_session(DAYS[1])
    assert action.position.get_cash() == 29000 and action.position.dividend_receivable_cny == 80
    assert action.position.get_stock_price("SH600000") == 9.0
    assert action.position.calculate_value() == 29980  # Explicit20 CNY tax scenario.
    assert ex["vendor_quote_mutated"] is ex["fake_order_created"] is False
    action.record_close(DAYS[1])
    action.begin_session(DAYS[2]); action.record_close(DAYS[2])
    pay = action.begin_session(DAYS[3])
    assert action.position.get_cash() == 29080 and action.position.dividend_receivable_cny == 0
    assert action.position.calculate_value() == 29980
    assert pay["native_nav_cny"] == ex["native_nav_cny"]
    assert pay["personal_economic_admission"] is False


def test_native_simple_bonus_preserves_reference_nav_without_inventing_cash(tmp_path):
    event = bonus_event(credit_session=DAYS[1],tradable_session=DAYS[1])
    action = bridge(tmp_path,event)
    action.begin_session(DAYS[0]); action.record_close(DAYS[0])
    row = action.begin_session(DAYS[1])
    assert action.position.get_stock_amount("SH600000") == 150
    assert action.position.get_cash() == 29000
    assert action.position.calculate_value() == pytest.approx(30000)
    assert row["derived_action_reference_marks"]["SH600000"] == pytest.approx(10/1.5)


def test_delayed_bonus_native_transition_refuses_without_partial_position_or_book_mutation(tmp_path):
    action = bridge(tmp_path,bonus_event())
    action.begin_session(DAYS[0]); action.record_close(DAYS[0])
    before_position = deepcopy(action.position.position)
    before_book = deepcopy((action.book.opened,action.book.credited))
    with pytest.raises(ValueError,match="BONUS_LOT_OR_DELAYED"):
        action.begin_session(DAYS[1])
    assert before_position == action.position.position
    assert before_book == (action.book.opened,action.book.credited)


def test_native_replay_and_hfq_price_basis_fail_closed(tmp_path):
    action = bridge(tmp_path,cash_event())
    action.begin_session(DAYS[0]); action.record_close(DAYS[0])
    with pytest.raises(ValueError,match="REPLAY"):action.begin_session(DAYS[0])
    with pytest.raises(ValueError,match="RAW_POSITION"):
        NativeActionBridge(action.position,action.book,native_source_fingerprint(),quote_basis="HFQ_TOTAL_RETURN")


@pytest.mark.parametrize("end,credit_offset,gross,tax",[(4,5,"1.0","0.2"),(7,5,"1.0","0.2"),
                                                        (12,9,"0.137","0.0274")])
def test_one_native_account_cash_dividend_uses_receivable_then_actual_cash(market,tmp_path,monkeypatch,
                                                                         end,credit_offset,gross,tax):
    codes = [f"SH60000{i}" for i in range(7)]
    overrides = {(code,offset,"factor"):1.0 for code in codes for offset in range(25)}
    overrides.update({("SH600000",offset,field):20.0-float(gross) for offset in range(3,25)
                      for field in ("open","high","low","close","vwap")})
    case = market(overrides)
    event = cash_event(record_session=case.sessions[2],ex_session=case.sessions[3],credit_session=case.sessions[credit_offset],
        gross_cash_per_raw_share=gross,tax_per_raw_share_scenario=tax,
        first_public_at="2024-01-02T10:00:00+08:00",vendor_published_at="2024-01-02T10:01:00+08:00",
        system_observed_at="2024-01-02T10:02:00+08:00")
    action_root = tmp_path/"action-source"
    action_root.mkdir()
    # Reuse the synthetic source fixture, validated on this actual market calendar.
    source_book = bundle(action_root,[cash_event()])
    path = source_book.evidence.path
    document = json.loads(path.read_text())
    document["events"] = [event]
    path.write_text(json.dumps(document))
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from qtrade.research.data_versions import file_hash
    evidence = ActionEvidence(path.parent,file_hash(path),case.sessions)
    from qtrade.research.personal import native_actions
    original_audit = native_actions.audit_cash_action_accounting
    captured = []
    def capture(*args):
        captured.append(args)
        return original_audit(*args)
    monkeypatch.setattr(native_actions,"audit_cash_action_accounting",capture)
    quote_before = copy_state(case.quotes)
    result = run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
        execution_sessions=case.sessions[1:end+1],instruments=case.codes,quotes=case.quotes,scores=case.scores,
        eligibility=case.eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),
        output=case.root/"native-output",cash_action_evidence=evidence)
    assert result["cash_action_native_position_and_account_integrated"] is True
    assert result["continuous_native_backtest_calls"] == result["engine_account_initializations"] == 1
    ledger = json.loads((case.root/"native-output/accounting.json").read_text())
    positions = json.loads((case.root/"native-output/positions.json").read_text())["positions"]
    owned = positions[1]["holdings"]["SH600000"]
    fen = lambda value:value.quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)
    net = float(fen(Decimal(owned)*Decimal(gross))-fen(Decimal(owned)*Decimal(tax)))
    assert ledger["daily"][2]["dividend_receivable_cny"] == pytest.approx(net)
    if end >= credit_offset:
        assert ledger["daily"][credit_offset-1]["dividend_receivable_cny"] == 0
        assert float(ledger["daily"][credit_offset-1]["cash_credit_cny"]) == pytest.approx(net)
    else:
        assert ledger["daily"][-1]["dividend_receivable_cny"] == pytest.approx(net)
        assert ledger["total_cash_dividend_credits"] == "0.00"
    assert ledger["daily"][2]["cash"] == ledger["daily"][1]["cash"]
    assert result["personal_economic_admission"] is False
    assert quote_before.equals(case.quotes)
    if credit_offset == 9:
        assert "SH600000" not in positions[5]["holdings"]  # Sold before payday; record rights persist.
        assert ledger["cash_shares_nav_cost_turnover_reconciled"] is True
    report,snapshots,orders,native_bridge,initial_cash = captured[0]
    changed = copy_state(snapshots)
    changed[2]["dividend_receivable_cny"] += 1
    with pytest.raises(ValueError,match="ACCOUNTING_RECEIVABLE"):
        original_audit(report,changed,orders,native_bridge,initial_cash)
    native_bridge.receipts[2]["dividend_receivable_cny"] = str(Decimal(str(net))+1)
    with pytest.raises(ValueError,match="ENTITLEMENT_CREDIT"):
        original_audit(report,snapshots,orders,native_bridge,initial_cash)
