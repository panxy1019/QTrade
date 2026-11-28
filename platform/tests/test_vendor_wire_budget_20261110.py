"""SYNTHETIC candidate ledgers/transports. Never production source or acceptance."""
from __future__ import annotations

import base64
from datetime import UTC,datetime
import hashlib
import json
from pathlib import Path
import socket
from threading import Thread
from types import SimpleNamespace

import pytest

from qtrade.research import vendor_wire_budget_20261110 as wire

REPO=Path(__file__).resolve().parents[1]
OLD='a'*64;NEW='b'*64
NOW=datetime(2026,11,10,2,tzinfo=UTC)
FIELDS='date,code,open,high,low,close,preclose,volume,amount,adjustflag,tradestatus,isST'
QUERY={'code':'sh.600000','fields':FIELDS,'start_date':'2026-01-01','end_date':'2026-11-10',
    'frequency':'d','adjustflag':'3'}


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    monkeypatch.setenv('LIVE_TRADING_ENABLED','false')
    def deny(*_,**__):raise AssertionError('SYNTHETIC_TEST_NETWORK_FORBIDDEN')
    monkeypatch.setattr(socket.socket,'connect',deny)
    monkeypatch.setattr(socket.socket,'connect_ex',deny)
    monkeypatch.setattr(socket,'create_connection',deny)


def source_budget(days=None,stopped=False):
    days=days or {'2026-11-10':{'calls':10000,'rpc_upper_bound':25000}}
    return {'schema':wire.PRIOR_SCHEMA,'plan_sha256':OLD,'days':days,
        'calls_total':sum(v['calls'] for v in days.values()),
        'rpc_upper_bound_total':sum(v['rpc_upper_bound'] for v in days.values()),
        'daily_limit':48000,'total_limit':144000,'stopped':stopped,
        'scope':'THIS_EXCLUSIVE_DATA_OWNER_ONLY','live_trading_enabled':False,
        'last_observed_at':'2026-11-10T00:00:00+00:00'}


def test_imports_bound_to_this_source_package():
    assert Path(wire.__file__).resolve().is_relative_to(REPO)
    assert Path(wire.native.__file__).resolve().is_relative_to(REPO)


def setup_case(tmp_path,prior=None):
    prior=prior or source_budget()
    raw=(json.dumps(prior,sort_keys=True)+'\n').encode();pin=hashlib.sha256(raw).hexdigest()
    oldpath=tmp_path/'prior-budget.json';oldpath.write_bytes(raw)
    path=tmp_path/'new-budget.json'
    seed=wire.carried_budget(raw,pin,NEW,expected_prior_plan_sha=OLD)
    wire.native.write_json(path,seed)
    guards={'lease':True,'source':True};sent=[]
    transport=SimpleNamespace()
    def send(*_,**__):
        # The saved charge must be visible before any underlying send attempt.
        saved=wire.native.read_json(path)
        sent.append(saved['wire_calls_total'])
        return None
    transport.send_msg=send
    result=SimpleNamespace(error_code='0',per_page_count=2000)
    def next_page():transport.send_msg('SYNTHETIC_PAGE');return False
    result.next=next_page
    def query(**kwargs):transport.send_msg('SYNTHETIC_QUERY');return result
    def login():transport.send_msg('SYNTHETIC_LOGIN');return SimpleNamespace(error_code='0')
    vendor=SimpleNamespace(login=login,logout=login,query_stock_basic=query,
        query_trade_dates=query,query_history_k_data_plus=query,
        query_unapproved=query)
    meter=wire.WireBudget(path,NEW,pin,lambda:guards['lease'],lambda:guards['source'],clock=lambda:NOW)
    return SimpleNamespace(path=path,oldpath=oldpath,prior_raw=raw,prior_pin=pin,
        meter=meter,guards=guards,sent=sent,transport=transport,vendor=vendor,result=result)


def test_whole_prior_bytes_and_charges_carried_without_mutating_old_file(tmp_path):
    case=setup_case(tmp_path)
    value=wire.native.read_json(case.path)
    assert base64.b64decode(value['lineage']['prior_raw_base64'])==case.prior_raw
    assert value['rpc_upper_bound_total']==25000 and value['wire_calls_total']==0
    with case.meter.vendor_context(case.vendor,case.transport):case.vendor.login()
    assert case.oldpath.read_bytes()==case.prior_raw
    assert wire.native.read_json(case.path)['rpc_upper_bound_total']==25001


def test_every_bootstrap_and_pagination_send_charged_before_transport(tmp_path):
    case=setup_case(tmp_path)
    with case.meter.vendor_context(case.vendor,case.transport):
        response=case.vendor.query_history_k_data_plus(**QUERY)
        response.next();response.next()
    assert case.sent==[1,2,3]
    value=wire.native.read_json(case.path)
    assert value['wire_calls_total']==3 and value['rpc_upper_bound_total']==25003


def test_failed_transport_keeps_prepaid_charge_and_restores_bindings(tmp_path):
    case=setup_case(tmp_path);original_login=case.vendor.login
    def failed(*_,**__):
        assert wire.native.read_json(case.path)['wire_calls_total']==1
        raise OSError('SYNTHETIC_TRANSPORT_FAILURE')
    case.transport.send_msg=failed
    with pytest.raises(OSError,match='SYNTHETIC'):
        with case.meter.vendor_context(case.vendor,case.transport):case.vendor.login()
    assert case.transport.send_msg is failed and case.vendor.login is original_login
    assert wire.native.read_json(case.path)['rpc_upper_bound_total']==25001


def test_prior_exhausted_current_day_cannot_be_evaded_with_new_identity(tmp_path):
    prior=source_budget({'2026-11-10':{'calls':20000,'rpc_upper_bound':48000}},stopped=True)
    case=setup_case(tmp_path,prior)
    with pytest.raises(ValueError,match='WIRE_BUDGET_EXHAUSTED'):
        with case.meter.vendor_context(case.vendor,case.transport):case.vendor.login()
    assert case.sent==[] and wire.native.read_json(case.path)['stopped'] is True
    assert case.oldpath.read_bytes()==case.prior_raw


def test_daily_last_unit_then_sticky_stop_before_next_send(tmp_path):
    case=setup_case(tmp_path,source_budget({'2026-11-10':{'calls':20000,'rpc_upper_bound':47999}}))
    with pytest.raises(ValueError,match='WIRE_BUDGET_EXHAUSTED'):
        with case.meter.vendor_context(case.vendor,case.transport):
            response=case.vendor.query_history_k_data_plus(**QUERY);response.next()
    assert case.sent==[1]
    assert wire.native.read_json(case.path)['rpc_upper_bound_total']==48000
    with pytest.raises(ValueError,match='WIRE_STICKY_STOP'):
        with case.meter.vendor_context(case.vendor,case.transport):pass


def test_total_limit_applies_on_new_day(tmp_path):
    days={day:{'calls':20000,'rpc_upper_bound':48000} for day in ('2026-11-07','2026-11-08','2026-11-09')}
    case=setup_case(tmp_path,source_budget(days))
    with pytest.raises(ValueError,match='WIRE_BUDGET_EXHAUSTED'):
        with case.meter.vendor_context(case.vendor,case.transport):case.vendor.login()
    assert case.sent==[]


def test_new_day_does_not_erase_old_day_charge(tmp_path):
    case=setup_case(tmp_path,source_budget({'2026-11-09':{'calls':20000,'rpc_upper_bound':48000}}))
    with case.meter.vendor_context(case.vendor,case.transport):case.vendor.login()
    value=wire.native.read_json(case.path)
    assert value['days']['2026-11-09']['rpc_upper_bound']==48000
    assert value['days']['2026-11-10']['rpc_upper_bound']==1
    assert value['rpc_upper_bound_total']==48001


@pytest.mark.parametrize('change',['erase_day','refund','raw_pin','wire_total_type'])
def test_changed_carry_or_totals_decline_before_transport(tmp_path,change):
    case=setup_case(tmp_path);value=wire.native.read_json(case.path)
    if change=='erase_day':value['days']={};value['rpc_upper_bound_total']=0
    if change=='refund':
        value['days']['2026-11-10']['carried_units']=0
        value['days']['2026-11-10']['rpc_upper_bound']=0;value['rpc_upper_bound_total']=0
    if change=='raw_pin':value['lineage']['prior_raw_base64']=base64.b64encode(b'{}').decode()
    if change=='wire_total_type':value['wire_calls_total']=False
    wire.native.write_json(case.path,value)
    with pytest.raises(ValueError):
        with case.meter.vendor_context(case.vendor,case.transport):case.vendor.login()
    assert case.sent==[]


@pytest.mark.parametrize('kind',['lease','source'])
def test_caller_guard_failure_blocks_wire(tmp_path,kind):
    case=setup_case(tmp_path)
    with case.meter.vendor_context(case.vendor,case.transport):
        case.guards[kind]=False
        with pytest.raises(ValueError):case.vendor.login()
    assert case.sent==[]


def test_unapproved_api_and_direct_transport_denied_without_packet(tmp_path):
    case=setup_case(tmp_path)
    with pytest.raises(ValueError,match='WIRE_API_NOT_ALLOWED'):
        with case.meter.vendor_context(case.vendor,case.transport):case.vendor.query_unapproved()
    assert case.sent==[] and wire.native.read_json(case.path)['stopped'] is True
    other=tmp_path/'other';other.mkdir();case=setup_case(other)
    with pytest.raises(ValueError,match='WIRE_TRANSPORT_OUTSIDE_APPROVED_API'):
        with case.meter.vendor_context(case.vendor,case.transport):case.transport.send_msg('SYNTHETIC_DIRECT')
    assert case.sent==[]


def test_original_api_scope_validator_still_applies(tmp_path):
    case=setup_case(tmp_path)
    with pytest.raises(ValueError,match='WIRE_API_SCOPE_DENIED'):
        with case.meter.vendor_context(case.vendor,case.transport):
            case.vendor.query_history_k_data_plus(**{**QUERY,'frequency':'5'})
    assert case.sent==[]


@pytest.mark.parametrize('stage',['first','next'])
def test_provider_denial_retains_charge_and_stops(tmp_path,stage):
    case=setup_case(tmp_path)
    if stage=='first':case.result.error_code='10001011'
    else:
        def denied_next():
            case.transport.send_msg('SYNTHETIC_DENIED_PAGE');case.result.error_code='10001011';return False
        case.result.next=denied_next
    with pytest.raises(ValueError,match='WIRE_PROVIDER_DENIAL'):
        with case.meter.vendor_context(case.vendor,case.transport):
            result=case.vendor.query_history_k_data_plus(**QUERY)
            result.next()
    assert len(case.sent)==(1 if stage=='first' else 2)
    assert wire.native.read_json(case.path)['stopped'] is True


def test_old_result_and_function_handles_expire_after_context(tmp_path):
    case=setup_case(tmp_path)
    with case.meter.vendor_context(case.vendor,case.transport):
        result=case.vendor.query_history_k_data_plus(**QUERY);login=case.vendor.login
    with pytest.raises(ValueError,match='WIRE_CONTEXT_EXPIRED'):result.next()
    with pytest.raises(ValueError,match='WIRE_CONTEXT_EXPIRED'):login()
    with case.meter.vendor_context(case.vendor,case.transport):
        with pytest.raises(ValueError,match='WIRE_CONTEXT_EXPIRED'):result.next()
    assert case.sent==[1]


def test_foreign_thread_and_live_true_blocked(tmp_path,monkeypatch):
    case=setup_case(tmp_path);errors=[]
    with case.meter.vendor_context(case.vendor,case.transport):
        def foreign():
            try:case.vendor.login()
            except ValueError as error:errors.append(str(error))
        thread=Thread(target=foreign);thread.start();thread.join(timeout=5)
        assert not thread.is_alive()
        monkeypatch.setenv('LIVE_TRADING_ENABLED','true')
        with pytest.raises(ValueError,match='WIRE_LIVE_DISABLED_REQUIRED'):case.vendor.login()
    assert case.sent==[] and errors==['WIRE_CONTEXT_EXPIRED_OR_FOREIGN_ACTOR']


def test_naive_and_regressing_clock_decline_before_wire(tmp_path):
    case=setup_case(tmp_path)
    with case.meter.vendor_context(case.vendor,case.transport):
        for stamp in (datetime(2026,11,10),datetime(2026,11,9,tzinfo=UTC)):
            case.meter.clock=lambda:stamp
            with pytest.raises(ValueError):case.vendor.login()
    assert case.sent==[]


def test_candidate_cannot_write_legacy_budget_schema(tmp_path):
    case=setup_case(tmp_path)
    case.meter.path=case.oldpath
    with pytest.raises(ValueError,match='WIRE_BUDGET_IDENTITY'):
        with case.meter.vendor_context(case.vendor,case.transport):case.vendor.login()
    assert case.oldpath.read_bytes()==case.prior_raw and case.sent==[]
