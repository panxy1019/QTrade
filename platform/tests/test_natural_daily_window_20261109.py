"""Offline window gates and query budgets; these do not qualify production data."""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from qtrade.research import dynamic_pool as pool
from qtrade.research import natural_daily_window_20261109 as gate
from scripts import run_unified_daily_service as native
from test_unified_daily_data import STOCK, reference, vendor

PLAN={'target_days':['2026-11-09','2026-11-10','2026-11-11'],
      'future_days':['2026-11-10','2026-11-11']}
PIN='1'*64


def test_real_trigger_requires_timely_actual_clock_and_published_previous_session():
    now=datetime.fromisoformat('2026-11-10T16:30:05+08:00')
    result=gate.trigger(PLAN,'2026-11-10',now,'2026-11-09',None)
    assert result['passed'] and result['observation_lag_seconds']==5
    assert result['observed_at']==now.isoformat() and not result['historical_backfill']
    for instant,current,active in ((now+timedelta(seconds=56),'2026-11-09',None),
            (now,'2026-11-06',None),(now,'2026-11-09',{'attempt':'still-running'})):
        assert not gate.trigger(PLAN,'2026-11-10',instant,current,active)['passed']
    assert gate.trigger(PLAN,'2026-11-11',now+timedelta(days=1),'2026-11-10',None)['passed']
    with pytest.raises(ValueError,match='TRIGGER_NOT_DUE'):
        gate.trigger(PLAN,'2026-11-10',now-timedelta(seconds=6),'2026-11-09',None)
    with pytest.raises(ValueError,match='TRIGGER_SCOPE'):
        gate.trigger(PLAN,'2026-11-09',now,'2026-11-06',None)


def test_readiness_slots_do_not_move_passed_events_or_automatically_add_probes():
    opened=datetime.fromisoformat('2026-11-09T22:00:00+08:00')
    for day in PLAN['future_days']:
        assert gate.readiness_slot(PLAN,day,gate.cutoff(day)-timedelta(seconds=1),opened) is None
        assert gate.readiness_slot(PLAN,day,gate.cutoff(day),opened)==0
        assert gate.readiness_slot(PLAN,day,gate.cutoff(day)+timedelta(hours=10),opened)==3
    assert gate.readiness_slot(PLAN,'2026-11-09',opened,opened)==0
    assert gate.readiness_slot(PLAN,'2026-11-09',opened+timedelta(hours=2),opened)==1


def test_complete_empty_is_waiting_and_incomplete_response_is_rejected():
    day='2026-11-10'
    def capture(days):
        # This original fixture uses a fake SDK result; there is no vendor network.
        from scripts.collect_dynamic_pool import rows
        result=vendor(days).query_history_k_data_plus(code=STOCK,fields=pool.FIELDS,
            start_date=day,end_date=day,frequency='d',adjustflag='3')
        document=reference(rows(result))
        document.update(request={'code':STOCK,'fields':pool.FIELDS,'start_date':day,
            'end_date':day,'frequency':'d','adjustflag':'3'},fields=pool.FIELDS.split(','))
        return document
    assert gate.classify_readiness(capture([]),day)=='COMPLETE_EMPTY_NOT_READY'
    assert gate.classify_readiness(capture([day]),day)=='FRESH_TARGET_DAY_SOURCE_READY'
    incomplete=capture([]);incomplete['body_complete']=False
    with pytest.raises(ValueError):gate.classify_readiness(incomplete,day)


@pytest.fixture
def budget(tmp_path,monkeypatch):
    monkeypatch.setenv('LIVE_TRADING_ENABLED','false')
    path=tmp_path/'isolated-budget.json';native.write_json(path,gate.initial_budget(PIN))
    return gate.VendorBudget(path,PIN,lambda:None,
        clock=lambda:datetime.fromisoformat('2026-11-10T16:30:00+08:00'))


def test_budget_debits_before_call_and_preserves_old_day_counters(budget):
    budget.debit('login',1);budget.debit('query_stock_basic',2)
    budget.clock=lambda:datetime.fromisoformat('2026-11-11T00:00:00+08:00')
    budget.debit('login',1)
    value=native.read_json(budget.path)
    assert value['calls_total']==3 and value['rpc_upper_bound_total']==4
    assert value['days']=={'2026-11-10':{'calls':2,'rpc_upper_bound':3},
                           '2026-11-11':{'calls':1,'rpc_upper_bound':1}}
    before=budget.path.read_bytes();budget.clock=lambda:datetime(2026,11,9,tzinfo=UTC)
    with pytest.raises(ValueError,match='CLOCK_REGRESSION'):budget.debit('login',1)
    assert budget.path.read_bytes()==before


@pytest.mark.parametrize('field,value',[('daily',48000),('total',144000)])
def test_budget_limit_sticks_without_refund_or_fourth_api_call(budget,field,value):
    state=native.read_json(budget.path)
    if field=='daily':state['days']['2026-11-10']={'calls':12,'rpc_upper_bound':value}
    else:state['rpc_upper_bound_total']=value
    native.write_json(budget.path,state)
    with pytest.raises(ValueError,match='BUDGET_EXHAUSTED'):budget.debit('login',1)
    denied=budget.path.read_bytes()
    with pytest.raises(ValueError,match='STICKY_STOP'):budget.debit('logout',1)
    assert budget.path.read_bytes()==denied


def fake_sdk(budget,denial=False):
    calls=[]
    def call(**kwargs):
        assert native.read_json(budget.path)['calls_total']>0
        calls.append(kwargs)
        return SimpleNamespace(error_code='10001011' if denial else '0',per_page_count=200,next=lambda:False)
    return SimpleNamespace(**{name:call for name in ('login','logout','query_stock_basic',
        'query_trade_dates','query_history_k_data_plus','query_hs300_stocks')}),calls


def test_sdk_denial_is_sticky_and_wrappers_restore_original_module(budget):
    sdk,calls=fake_sdk(budget,True);original=sdk.login
    with pytest.raises(ValueError,match='PROVIDER_DENIAL'):
        with budget.vendor_context(sdk):sdk.login()
    assert sdk.login is original and len(calls)==1 and budget.stopped()
    with pytest.raises(ValueError,match='STICKY_STOP'):
        with budget.vendor_context(sdk):sdk.login()
    assert len(calls)==1


def test_unknown_api_and_credential_arguments_never_reach_sdk(budget):
    sdk,calls=fake_sdk(budget)
    with budget.vendor_context(sdk):
        with pytest.raises(ValueError,match='CREDENTIAL_ARGUMENTS'):sdk.login(password='synthetic-do-not-send')
        with pytest.raises(ValueError,match='API_NOT_ALLOWED'):sdk.query_hs300_stocks()
    assert not calls and budget.stopped()


def test_only_annual_daily_price_queries_and_complete_exact_metadata_are_budgeted():
    assert gate.VendorBudget.weight('query_stock_basic',(),{'code':STOCK})==2
    assert gate.VendorBudget.weight('query_trade_dates',(),{'start_date':'2016-10-24','end_date':'2026-11-10'})==20
    query={'code':STOCK,'fields':pool.FIELDS,'start_date':'2026-01-01','end_date':'2026-11-10',
           'frequency':'d','adjustflag':'1'}
    assert gate.VendorBudget.weight('query_history_k_data_plus',(),query)==3
    for changed in ({'start_date':'2025-01-01'},{'frequency':'5'},{'fields':'code'},{'adjustflag':'2'}):
        with pytest.raises(ValueError):gate.VendorBudget.weight('query_history_k_data_plus',(),{**query,**changed})
