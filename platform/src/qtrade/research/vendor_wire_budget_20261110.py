"""Undeployed transport-budget candidate. No admission, SDK import or entry point.

A separately frozen owner must verify the latest sealed predecessor, sole writer,
source closure and actual deadline, then create the new budget with old.create.
This module never changes the old budget and cannot authorize a new DATA window.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC,datetime
import hashlib
import json
import os
from pathlib import Path
import re
from threading import get_ident
from zoneinfo import ZoneInfo

from scripts import run_unified_daily_service as native
from qtrade.research.natural_daily_window_20261109 import VendorBudget

SCHEMA='qtrade.p04-carried-wire-budget.v1'
PRIOR_SCHEMA='qtrade.p04-natural-vendor-budget.v1'
ZONE=ZoneInfo('Asia/Shanghai')
ALLOWED=frozenset(('login','logout','query_stock_basic','query_trade_dates','query_history_k_data_plus'))


def require(value,code):
    if not value:raise ValueError('WIRE_'+code)


def aware(value):
    parsed=datetime.fromisoformat(value)
    require(parsed.tzinfo is not None,'AWARE_CLOCK_REQUIRED')
    return parsed


def integer(value):
    return type(value) is int and value>=0


def prior_budget(raw,expected_sha):
    require(type(raw) is bytes and len(raw)<=16384,'PRIOR_BYTES')
    require(hashlib.sha256(raw).hexdigest()==expected_sha,'PRIOR_PHYSICAL_PIN')
    value=json.loads(raw)
    allowed={'schema','plan_sha256','days','calls_total','rpc_upper_bound_total','stopped',
        'daily_limit','total_limit','scope','live_trading_enabled','last_observed_at','last_operation','stop_code'}
    require(isinstance(value,dict) and set(value)<=allowed,'PRIOR_SCHEMA_FIELDS')
    require(value['schema']==PRIOR_SCHEMA and value['daily_limit']==48000 and value['total_limit']==144000
        and value['live_trading_enabled'] is False and type(value['stopped']) is bool,'PRIOR_IDENTITY')
    require(re.fullmatch('[a-f0-9]{64}',value['plan_sha256']) is not None,'PRIOR_PLAN_PIN')
    calls=units=0
    for day,item in value['days'].items():
        require(datetime.fromisoformat(day).date().isoformat()==day,'PRIOR_DAY')
        require(integer(item['calls']) and integer(item['rpc_upper_bound'])
            and item['calls']<=item['rpc_upper_bound']<=48000,'PRIOR_DAILY_BALANCE')
        calls+=item['calls'];units+=item['rpc_upper_bound']
    require(integer(value['calls_total']) and integer(value['rpc_upper_bound_total'])
        and calls==value['calls_total'] and units==value['rpc_upper_bound_total']<=144000,'PRIOR_TOTAL_BALANCE')
    if value.get('last_observed_at'):aware(value['last_observed_at'])
    return value


def carried_budget(raw_prior,expected_prior_sha,new_plan_sha,*,expected_prior_plan_sha):
    """Pure create-only input. Caller must independently authorize and reconcile."""
    prior=prior_budget(raw_prior,expected_prior_sha)
    require(prior['plan_sha256']==expected_prior_plan_sha and new_plan_sha!=expected_prior_plan_sha
        and re.fullmatch('[a-f0-9]{64}',new_plan_sha) is not None,'NEW_PLAN_IDENTITY')
    return {'schema':SCHEMA,'plan_sha256':new_plan_sha,'daily_limit':48000,'total_limit':144000,
        'lineage':{'prior_plan_sha256':expected_prior_plan_sha,'prior_sha256':expected_prior_sha,
            'prior_raw_base64':base64.b64encode(raw_prior).decode()},
        'days':{day:{'carried_units':item['rpc_upper_bound'],'wire_calls':0,
            'rpc_upper_bound':item['rpc_upper_bound']} for day,item in prior['days'].items()},
        'wire_calls_total':0,'rpc_upper_bound_total':prior['rpc_upper_bound_total'],
        'last_observed_at':prior.get('last_observed_at'),'stopped':False,'live_trading_enabled':False}


class WireBudget:
    def __init__(self,path,plan_sha,prior_sha,verify_lease_and_window,verify_sdk_source,
                 *,clock=lambda:datetime.now(UTC)):
        require(callable(verify_lease_and_window) and callable(verify_sdk_source),'REQUIRED_CALLER_GUARDS')
        self.path,self.plan_sha,self.prior_sha=Path(path),plan_sha,prior_sha
        self.verify_lease_and_window,self.verify_sdk_source=verify_lease_and_window,verify_sdk_source
        self.clock=clock;self._nonce=None;self._operation=ContextVar('qtrade_wire_operation',default=None)
        self._actor=None

    def _load(self):
        require(not any(path.is_symlink() for path in (self.path,*self.path.parents)),'BUDGET_PATH_ALIAS')
        value=native.read_json(self.path)
        require(value['schema']==SCHEMA and value['plan_sha256']==self.plan_sha
            and value['live_trading_enabled'] is False and value['daily_limit']==48000
            and value['total_limit']==144000 and type(value['stopped']) is bool,'BUDGET_IDENTITY')
        lineage=value['lineage'];require(lineage['prior_sha256']==self.prior_sha,'LINEAGE_PIN')
        prior=prior_budget(base64.b64decode(lineage['prior_raw_base64'],validate=True),self.prior_sha)
        require(lineage['prior_plan_sha256']==prior['plan_sha256']!=self.plan_sha,'LINEAGE_IDENTITY')
        require(set(prior['days'])<=set(value['days']),'CARRIED_DAY_REMOVED')
        units=wires=0
        for day,item in value['days'].items():
            require(datetime.fromisoformat(day).date().isoformat()==day,'BUDGET_DAY')
            carried=prior['days'].get(day,{}).get('rpc_upper_bound',0)
            require(item['carried_units']==carried and integer(item['wire_calls'])
                and item['rpc_upper_bound']==carried+item['wire_calls']<=48000,'CARRIED_BALANCE_CHANGED')
            units+=item['rpc_upper_bound'];wires+=item['wire_calls']
        require(integer(value['wire_calls_total']) and integer(value['rpc_upper_bound_total'])
            and units==value['rpc_upper_bound_total']<=144000 and wires==value['wire_calls_total'],
            'TOTAL_BALANCE_CHANGED')
        return value

    def _guards(self):
        require(os.environ.get('LIVE_TRADING_ENABLED','false').strip().lower()=='false','LIVE_DISABLED_REQUIRED')
        require(self.verify_lease_and_window() is not False,'CALLER_LEASE_OR_WINDOW_DENIED')
        require(self.verify_sdk_source() is not False,'CALLER_SOURCE_DENIED')

    def _deny(self,code):
        self._guards();value=self._load()
        value.update(stopped=True,stop_code='WIRE_'+code)
        native.write_json(self.path,value)
        raise ValueError('WIRE_'+code)

    def _debit(self,operation):
        self._guards();value=self._load()
        require(not value['stopped'],'STICKY_STOP')
        observed=self.clock();require(observed.tzinfo is not None,'AWARE_CLOCK_REQUIRED')
        if value.get('last_observed_at'):
            require(observed>=aware(value['last_observed_at']),'CLOCK_REGRESSION')
        day=observed.astimezone(ZONE).date().isoformat()
        item=value['days'].get(day,{'carried_units':0,'wire_calls':0,'rpc_upper_bound':0})
        if item['rpc_upper_bound']+1>48000 or value['rpc_upper_bound_total']+1>144000:
            value.update(stopped=True,stop_code='WIRE_BUDGET_EXHAUSTED',last_observed_at=observed.isoformat())
            native.write_json(self.path,value)
            raise ValueError('WIRE_BUDGET_EXHAUSTED')
        value['days'][day]={**item,'wire_calls':item['wire_calls']+1,'rpc_upper_bound':item['rpc_upper_bound']+1}
        value.update(wire_calls_total=value['wire_calls_total']+1,
            rpc_upper_bound_total=value['rpc_upper_bound_total']+1,
            last_observed_at=observed.isoformat(),last_operation=operation)
        native.write_json(self.path,value)

    def _active(self,nonce):
        require(self._nonce is nonce and self._actor==(os.getpid(),get_ident()),'CONTEXT_EXPIRED_OR_FOREIGN_ACTOR')
        require(os.environ.get('LIVE_TRADING_ENABLED','false').strip().lower()=='false','LIVE_DISABLED_REQUIRED')

    def _provider(self,result):
        if str(getattr(result,'error_code','0'))=='10001011':self._deny('PROVIDER_DENIAL')

    @contextmanager
    def vendor_context(self,vendor,transport):
        """Meter send_msg only in this explicit scope; no SDK source mutation."""
        self._guards();require(not self._load()['stopped'],'STICKY_STOP')
        require(self._nonce is None and callable(transport.send_msg)
            and not getattr(transport.send_msg,'_qtrade_wire_meter',False),'CONTEXT_ALREADY_ACTIVE')
        originals={name:getattr(vendor,name) for name in dir(vendor)
            if (name in {'login','logout'} or name.startswith('query_')) and callable(getattr(vendor,name))}
        require(ALLOWED<=originals.keys(),'SDK_API_MISSING')
        original_send=transport.send_msg;nonce=object()
        self._nonce=nonce;self._actor=(os.getpid(),get_ident())
        def send(*args,**kwargs):
            self._active(nonce);operation=self._operation.get()
            if operation not in ALLOWED:self._deny('TRANSPORT_OUTSIDE_APPROVED_API')
            self._debit(operation)
            return original_send(*args,**kwargs)
        send._qtrade_wire_meter=True
        def wrapper(name,function):
            def call(*args,**kwargs):
                self._active(nonce)
                if name not in ALLOWED:self._deny('API_NOT_ALLOWED')
                try:VendorBudget.weight(name,args,kwargs)
                except (TypeError,ValueError,KeyError):self._deny('API_SCOPE_DENIED')
                token=self._operation.set(name)
                try:result=function(*args,**kwargs)
                finally:self._operation.reset(token)
                self._provider(result)
                if name.startswith('query_'):
                    size=getattr(result,'per_page_count',None)
                    require(type(size) in (int,str) and str(size).isdigit() and int(size)>=200,'SDK_PAGE_BOUND_CHANGED')
                    original_next=result.next
                    def next_page():
                        self._active(nonce);token=self._operation.set(name)
                        try:returned=original_next()
                        finally:self._operation.reset(token)
                        self._provider(result)
                        return returned
                    result.next=next_page
                return result
            return call
        try:
            transport.send_msg=send
            for name,function in originals.items():setattr(vendor,name,wrapper(name,function))
            yield vendor
        finally:
            self._nonce=None;self._actor=None
            transport.send_msg=original_send
            for name,function in originals.items():setattr(vendor,name,function)
