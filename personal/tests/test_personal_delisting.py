"""Final cash cancellation uses explicit synthetic originals, never zero fallback."""

from copy import deepcopy
import json

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.delisting import SettlementEvidence, NativeSettlementBridge
from qtrade.research.personal.exchange import FifoLedger, native_source_fingerprint
from qtrade.research.personal.portfolio import run_personal_portfolio
from test_personal_contract import software_contract
from test_personal_corporate_actions import DAYS, bundle, cash_event
from test_personal_native_execution import market as market, native as native


def evidence(tmp_path,days,*,conversion=2,payment=3,net="7.25",change=None):
    tmp_path.mkdir(exist_ok=True)
    original = tmp_path/"synthetic-final-notice.txt"
    original.write_text("SYNTHETIC SOFTWARE ONLY. Final net cash and all security rights cancelled; not market evidence.")
    event = dict(event_id="final-cash",instrument="SH600000",conversion_session=days[conversion],
        cash_credit_session=days[payment],final_net_cash_per_raw_share=net,
        final_rights="FINAL_NET_CASH_AND_NO_REMAINING_SECURITY_RIGHTS",
        first_public_at="2024-01-02T10:00:00+08:00",vendor_published_at="2024-01-02T10:01:00+08:00",
        system_observed_at="2024-01-02T10:02:00+08:00",source=original.name)
    event.update(change or {})
    document = dict(schema_version="qtrade.personal-final-cash-cancellation.v1",purpose="SOFTWARE_VALIDATION_ONLY",
        price_basis="RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES",rounding="PER_EVENT_NET_HALF_UP_FEN",
        files={original.name:{"sha256":file_hash(original),"bytes":original.stat().st_size}},events=[event])
    path = tmp_path/"delisting-settlements.json"
    path.write_text(json.dumps(document))
    return SettlementEvidence(tmp_path,file_hash(path),days)


@pytest.mark.parametrize("change",[
    {"final_net_cash_per_raw_share":None}, {"final_net_cash_per_raw_share":"-1"},
    {"final_rights":"UNKNOWN_OR_RESIDUAL_EQUITY"}, {"instrument":"SZ300001"},
    {"system_observed_at":"2026-11-06T12:00:00+08:00"}, {"cash_credit_session":DAYS[0]},
])
def test_unknown_final_terms_late_observation_or_unsupported_board_reject(tmp_path,change):
    with pytest.raises((ValueError,TypeError)):
        evidence(tmp_path,DAYS,change=change)


def test_source_change_and_replay_leave_native_position_unmodified(tmp_path):
    pytest.importorskip("qlib")
    from qtrade.research.personal.native_actions import NativeRawPosition

    source = evidence(tmp_path,DAYS)
    ledger = FifoLedger(DAYS)
    ledger.fill("SH600000",1,100,DAYS[0],1.0)
    position = NativeRawPosition(cash=29000,position_dict={"SH600000":{"amount":100,"price":10.0}})
    bridge = NativeSettlementBridge(position,ledger,source,native_source_fingerprint(),DAYS)
    bridge.begin_session(DAYS[0])
    before = deepcopy(position.position)
    with pytest.raises(ValueError,match="REPLAY"):
        bridge.begin_session(DAYS[0])
    assert position.position == before
    (source.root/"synthetic-final-notice.txt").write_text("changed")
    with pytest.raises(ValueError):
        bridge.begin_session(DAYS[1])
    assert position.position == before and not bridge.entitlements


def test_final_net_cash_conversion_is_not_an_exchange_sale_and_does_not_release_early_cash(tmp_path):
    pytest.importorskip("qlib")
    from qtrade.research.personal.native_actions import NativeRawPosition

    source = evidence(tmp_path,DAYS)
    ledger = FifoLedger(DAYS)
    ledger.fill("SH600000",1,100,DAYS[0],1.0)
    position = NativeRawPosition(cash=29000,position_dict={"SH600000":{"amount":100,"price":10.0}})
    bridge = NativeSettlementBridge(position,ledger,source,native_source_fingerprint(),DAYS)
    bridge.begin_session(DAYS[0]);bridge.begin_session(DAYS[1])
    conversion = bridge.begin_session(DAYS[2])
    assert not position.get_stock_list() and not ledger.names()
    assert position.get_cash() == 29000 and position.settlement_receivable_cny == 725
    assert position.calculate_value() == 29725
    assert conversion["no_synthetic_exchange_fill"] is True
    assert ledger.closed[0]["exit_reason"] == "FINAL_CASH_CANCELLATION_NOT_EXCHANGE_SALE"
    bridge.begin_session(DAYS[3])
    assert position.get_cash() == position.calculate_value() == 29725 and position.settlement_receivable_cny == 0


@pytest.mark.parametrize("payment,end,net",[(3,7,"7.25"),(6,8,"7.25"),(9,7,"7.25"),(6,8,"0")])
def test_one_native_account_final_cancellation_missing_quotes_receivable_payment_and_no_rebuy(market,tmp_path,monkeypatch,payment,end,net):
    import numpy as np

    codes = [f"SH60000{i}" for i in range(7)]
    overrides = {(code,offset,"factor"):1.0 for code in codes for offset in range(25)}
    overrides.update({("SH600000",offset,field):np.nan for offset in range(3,25)
                      for field in ("open","high","low","close","vwap")})
    overrides.update({("SH600000",offset,field):1.0 for offset in range(3,25) for field in ("buy_block","sell_block")})
    overrides.update({("SH600000",offset,"capacity"):0.0 for offset in range(3,25)})
    case = market(overrides)
    source = evidence(tmp_path/"settlement-source",case.sessions,conversion=3,payment=payment,net=net)
    from qtrade.research.personal import native_actions
    original_audit = native_actions.audit_cash_action_accounting
    captured = []
    def capture(*args,**kwargs):
        captured.append((args,kwargs))
        return original_audit(*args,**kwargs)
    monkeypatch.setattr(native_actions,"audit_cash_action_accounting",capture)
    original_quotes = case.quotes.copy(deep=True)
    output = case.root/"native-output"
    result = run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
        execution_sessions=case.sessions[1:end+1],instruments=case.codes,quotes=case.quotes,scores=case.scores,
        eligibility=case.eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),
        output=output,settlement_evidence=source)
    snapshots = json.loads((output/"positions.json").read_text())["positions"]
    transitions = json.loads((output/"settlement-transitions.json").read_text())["transitions"]
    orders = json.loads((output/"execution-orders.json").read_text())["orders"]
    accounting = json.loads((output/"accounting.json").read_text())
    qty = snapshots[1]["holdings"][codes[0]]
    assert qty > 0 and all(codes[0] not in row["holdings"] for row in snapshots[2:])
    assert all(row["instrument"] != codes[0] for row in orders if row["session"] >= case.sessions[3])
    expected = qty*float(net)
    assert transitions[2]["conversions"][0]["net_cash_cny"] == f"{expected:.2f}"
    if payment > end:
        assert snapshots[-1]["settlement_receivable_cny"] == expected
        assert accounting["total_final_settlement_cash_credits"] == "0.00"
    else:
        assert snapshots[payment-1]["settlement_receivable_cny"] == 0
        assert float(accounting["total_final_settlement_cash_credits"]) == expected
    assert accounting["cash_shares_nav_cost_turnover_reconciled"] is True
    assert result["continuous_native_backtest_calls"] == result["engine_account_initializations"] == 1
    assert result["personal_economic_admission"] is False and original_quotes.equals(case.quotes)
    args,kwargs = captured[0]
    changed = list(args)
    changed[1] = deepcopy(changed[1])
    changed[1][2]["settlement_receivable_cny"] += 1
    with pytest.raises(ValueError,match="SETTLEMENT_ACCOUNTING_RECEIVABLE"):
        original_audit(*changed,**kwargs)
    kwargs["settlement_bridge"].receipts[2]["cash_credit_cny"] = "1.00"
    with pytest.raises(ValueError,match="SETTLEMENT_ACCOUNTING_TRANSITION"):
        original_audit(*args,**kwargs)


def test_pending_cash_dividend_survives_final_security_cancellation_in_same_native_account(market,tmp_path):
    import numpy as np
    from qtrade.research.personal.corporate_actions import ActionEvidence

    codes = [f"SH60000{i}" for i in range(7)]
    overrides = {(code,offset,"factor"):1.0 for code in codes for offset in range(25)}
    overrides.update({("SH600000",2,field):19.0 for field in ("open","high","low","close","vwap")})
    overrides.update({("SH600000",offset,field):np.nan for offset in range(3,25)
                      for field in ("open","high","low","close","vwap")})
    overrides.update({("SH600000",offset,field):1.0 for offset in range(3,25) for field in ("buy_block","sell_block")})
    overrides.update({("SH600000",offset,"capacity"):0.0 for offset in range(3,25)})
    case = market(overrides)
    source = evidence(tmp_path/"settlement-source",case.sessions,conversion=3,payment=6)
    action_dir = tmp_path/"action-source"
    action_dir.mkdir()
    action_path = bundle(action_dir,[cash_event()]).evidence.path
    document = json.loads(action_path.read_text())
    document["events"] = [cash_event(record_session=case.sessions[1],ex_session=case.sessions[2],credit_session=case.sessions[5],
        first_public_at="2024-01-02T10:00:00+08:00",vendor_published_at="2024-01-02T10:01:00+08:00",
        system_observed_at="2024-01-02T10:02:00+08:00")]
    action_path.write_text(json.dumps(document))
    actions = ActionEvidence(action_path.parent,file_hash(action_path),case.sessions)
    output = case.root/"native-output"
    result = run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
        execution_sessions=case.sessions[1:9],instruments=case.codes,quotes=case.quotes,scores=case.scores,
        eligibility=case.eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),
        output=output,settlement_evidence=source,action_evidence=actions)
    positions = json.loads((output/"positions.json").read_text())["positions"]
    accounting = json.loads((output/"accounting.json").read_text())
    qty = positions[0]["holdings"][codes[0]]
    assert positions[2]["dividend_receivable_cny"] == qty*0.8
    assert positions[2]["settlement_receivable_cny"] == qty*7.25
    assert float(accounting["total_cash_dividend_credits"]) == qty*0.8
    assert float(accounting["total_final_settlement_cash_credits"]) == qty*7.25
    assert result["continuous_native_backtest_calls"] == 1
