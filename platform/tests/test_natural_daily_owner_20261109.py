"""Isolated owner/child boundaries; no test is evidence of a natural production day."""
from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy
import os
import signal
import shutil
import socket
import subprocess
import sys
from datetime import UTC,datetime,timedelta
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from qtrade.research import dynamic_pool as pool
from qtrade.research import natural_daily_window_20261109 as gate
from scripts import run_natural_daily_window_20261109 as entry
from scripts import run_unified_daily_service as native
from scripts import step_natural_daily_20261109 as bridge
from test_retired_daily_extension_20261109 import ACTIVE,ETF,NEW_DAYS,STOCK
from test_retired_daily_extension_20261109 import case as retired_case
from test_unified_daily_data import vendor

PIN='a'*64
NOW=datetime(2026,11,9,13,tzinfo=UTC)


@pytest.fixture(autouse=True)
def no_vendor_network(monkeypatch):
    monkeypatch.setenv('LIVE_TRADING_ENABLED','false')
    def deny(*_,**__):raise AssertionError('ISOLATED_OWNER_TEST_NETWORK_FORBIDDEN')
    monkeypatch.setattr(socket.socket,'connect',deny)
    monkeypatch.setattr(socket.socket,'connect_ex',deny)
    monkeypatch.setattr(socket,'create_connection',deny)


@pytest.fixture
def paths(tmp_path,monkeypatch):
    case=tmp_path/'SYNTHETIC_DATA_ONLY';data=tmp_path/'synthetic-data';runtime=tmp_path/'local-runtime'
    case.mkdir();(case/'source').mkdir();(data/'schedule').mkdir(parents=True);runtime.mkdir()
    monkeypatch.setattr(entry,'CASE',case);monkeypatch.setattr(entry,'D',data)
    monkeypatch.setattr(entry,'RUNTIME',runtime);monkeypatch.setattr(entry,'FENCE',data/'schedule/exclusive-data-owner')
    monkeypatch.setattr(entry.old,'identity',lambda:{'pid':777,'start':'SYNTHETIC_FIXTURE_ONLY'})
    return case,data,runtime


def plan():
    return {'schema':'qtrade.p04-natural-continuity-window.v1','state':'FROZEN','case':str(entry.CASE),
        'service_root':str(entry.D),'runtime_root':str(entry.RUNTIME),
        'target_days':['2026-11-09','2026-11-10','2026-11-11'],'future_days':['2026-11-10','2026-11-11'],
        'start_not_after':'2026-11-10T00:00:00+08:00','absolute_deadline':'2026-11-12T08:00:00+08:00',
        'maximum_runtime_seconds':216000,'authority':{'basis':'EXPLICIT_USER_ORDERED_DATA_ONLY_STAGE4',
        'fresh_hash_approval_claimed':False},'live_trading_enabled':False,'paper_authority':False,
        'research_fit_allowed':False,'rolling_enabled':False,'initial_dataset_id':entry.INITIAL_DATASET}


@pytest.mark.parametrize('field,value',[('future_days',['2026-11-09','2026-11-10']),
    ('maximum_runtime_seconds',216001),('live_trading_enabled',True),('initial_dataset_id','SYNTHETIC_WRONG_ID')])
def test_frozen_scope_cannot_expand_or_relabel_passed_days(paths,field,value):
    candidate=plan();candidate[field]=value
    entry.old.create(entry.CASE/'plan.json',candidate)
    with pytest.raises(ValueError):entry.load(entry.old.sha(entry.CASE/'plan.json'))


def test_arbitrary_owner_argument_never_enters_receipts_and_duplicate_preserves_first(paths):
    with pytest.raises(ValueError,match='PLAN_PIN_FORMAT'):entry.main(['--owner','SYNTHETIC_PRIVATE_CANARY'])
    result=(entry.CASE/'owner-result.json').read_bytes()
    assert b'SYNTHETIC_PRIVATE_CANARY' not in result
    assert entry.old.read(entry.CASE/'owner-result.json')['plan_sha256'] is None
    assert entry.old.read(entry.CASE/'stop-reason.json')['code']=='NATURAL_PLAN_PIN_FORMAT'
    with pytest.raises(ValueError,match='OWNER_ALREADY_STARTED'):entry.main(['--owner',PIN])
    assert (entry.CASE/'owner-result.json').read_bytes()==result and not entry.FENCE.exists()


def test_initial_head_uses_actual_native_current_version_id_schema(paths):
    current={'version_id':entry.INITIAL_DATASET,'data_end':'2026-11-06',
             'dataset_root':str(entry.D/'versions/2026-11-06')}
    entry.require_initial_current(current)
    wrong={**current,'dataset_id':current['version_id']};wrong.pop('version_id')
    with pytest.raises(ValueError,match='INITIAL_BASE'):entry.require_initial_current(wrong)


@pytest.mark.skipif(sys.platform != 'linux',reason='Real owner hard deadline uses POSIX ITIMER_REAL')
def test_window_deadline_is_earliest_absolute_or_monotonic_bound(paths,monkeypatch):
    monkeypatch.setattr(entry,'now',lambda:NOW)
    journal=SimpleNamespace();timers=[]
    monkeypatch.setattr(signal,'setitimer',lambda *args:timers.append(args))
    with entry.window(plan(),journal) as budget:
        assert budget.deadline==datetime.fromisoformat('2026-11-12T08:00:00+08:00')
        assert 0 < entry.remaining(budget) < 216000
        assert journal.deadline_at==budget.deadline.isoformat()
    assert timers[0][1]==(budget.deadline-NOW).total_seconds() and timers[-1][1]==0
    monkeypatch.setattr(entry,'now',lambda:NOW+timedelta(days=1))
    with pytest.raises(ValueError,match='START_EXPIRED'):
        with entry.window(plan(),journal):pytest.fail('expired window entered')


def test_trigger_receipts_are_actual_observations_never_backdated_or_replaced(paths,monkeypatch):
    service=SimpleNamespace(current={'data_end':'2026-11-09'},state={'active_attempt':None})
    observed=datetime.fromisoformat('2026-11-10T16:30:07+08:00')
    monkeypatch.setattr(entry,'now',lambda:observed)
    entry.observe_triggers(service,plan(),PIN)
    path=entry.CASE/'triggers/2026-11-10.json';before=path.read_bytes()
    assert entry.old.read(path)['observed_at']==observed.isoformat()
    entry.observe_triggers(service,plan(),PIN);assert path.read_bytes()==before
    monkeypatch.setattr(entry,'now',lambda:observed+timedelta(days=1,minutes=1))
    service.current['data_end']='2026-11-10'
    with pytest.raises(ValueError,match='TRIGGER_REJECTED'):entry.observe_triggers(service,plan(),PIN)
    rejected=entry.old.read(entry.CASE/'triggers/2026-11-11.json')
    assert not rejected['passed'] and rejected['observation_lag_seconds']==67
    assert path.read_bytes()==before


def test_child_command_adapter_restores_original_config_and_methods(paths,monkeypatch):
    monkeypatch.setattr(entry,'observe_triggers',lambda *_:None)
    class Service:
        config={'frozen_config':'unchanged','command_argv':['old'],'audit_argv':['old-audit']}
        def child(self,target,phase):
            assert 'scripts.step_natural_daily_20261109' in self.config['command_argv']
            raise ValueError('SYNTHETIC_NATIVE_CHILD_FAILURE')
        def health(self,state,**kwargs):return {'state':state}
    service=Service();before=copy.deepcopy(service.config)
    with entry.commands(service,plan(),PIN,[]):
        with pytest.raises(ValueError,match='SYNTHETIC_NATIVE_CHILD_FAILURE'):service.child('2026-11-09','COLLECT')
    assert service.config==before and 'child' not in vars(service) and 'health' not in vars(service)


@pytest.mark.skipif(sys.platform != 'linux',reason='Actual process-group cleanup and leases require Linux')
def test_stopped_source_precheck_kills_group_and_retains_failed_attempt(paths,monkeypatch):
    original_popen=subprocess.Popen
    children=[]
    def fake_source(*_,**__):
        child=original_popen([sys.executable,'-B','-c','import time; time.sleep(60)'],start_new_session=True)
        children.append(child);return child
    monkeypatch.setattr(subprocess,'Popen',fake_source)
    monkeypatch.setattr(entry,'remaining',lambda *_:1000)
    stopped=Event();stopped.set()
    service=SimpleNamespace(stop=stopped,health=lambda *_,**__:{})
    with (paths[2]/'synthetic-writer-fd').open('wb') as writer:
        with pytest.raises(ValueError,match='SOURCE_PREFLIGHT_FAILED'):
            entry.probe(service,plan(),PIN,SimpleNamespace(),writer,'2026-11-09',0)
    assert children and children[0].poll() is not None and not entry.live_group(children[0].pid)
    outcome=entry.old.read(entry.CASE/'readiness/2026-11-09/000/outcome.json')
    assert outcome['returncode'] != 0 and outcome['live_group']==[]
    with pytest.raises(ValueError,match='PROBE_ALREADY_ATTEMPTED'):
        entry.probe(service,plan(),PIN,SimpleNamespace(),None,'2026-11-09',0)
    assert len(children)==1


@pytest.mark.skipif(sys.platform != 'linux',reason='Original two-exec child chain and inherited flock require Linux')
def test_original_service_two_exec_chain_resolves_derived_module_and_keeps_writer_fd(paths,monkeypatch):
    case,data,runtime=paths;source=case/'source'
    # A separate local copy; only its fake receiver is replaced. No production file is touched.
    shutil.copytree(native.REPO,source,dirs_exist_ok=True)
    lease=runtime/'unified-daily.lock'
    receiver='''import argparse,json,os
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--result');p.add_argument('--target-day')
a,_=p.parse_known_args()
expected=Path(@@LEASE@@).stat()
held=False
for fd in Path('/proc/self/fd').iterdir():
    try:
        s=fd.stat();held |= (s.st_dev,s.st_ino)==(expected.st_dev,expected.st_ino)
    except FileNotFoundError:pass
Path(a.result).write_text(json.dumps({'status':'IN_PROGRESS','target_day':a.target_day,
    'synthetic_receiver':True,'inherited_writer_fd':held,'receiver_source':__file__}))
'''.replace('@@LEASE@@',repr(str(lease)))
    (source/'scripts/step_natural_daily_20261109.py').write_text(receiver,encoding='utf8')
    monkeypatch.setattr(native,'REPO',source)
    monkeypatch.setattr(entry,'observe_triggers',lambda *_:None)
    service=object.__new__(native.Service)
    service.root=data;service.runtime=runtime;service.public=data/'public';service.state_path=data/'schedule/state.json'
    service.current={'data_end':'2026-11-06','version_id':'SYNTHETIC_ONLY','universe_count':2}
    service.config={'command_argv':['not-used'],'audit_argv':['not-used'],'step_timeout_seconds':10,
        'audit_timeout_seconds':10,'heartbeat_seconds':1,'backoff_initial_seconds':1,'start_after':'2026-11-06','batch_size':20}
    service.state={'attempt_total':0,'targets':{},'active_attempt':None,'last_observed_at':None}
    service.clock=lambda:NOW;service.stop=Event();service.calendar=SimpleNamespace(expected=lambda *_:NOW)
    with native.writer_lease(lease) as writer:
        service.lease=writer
        children=[]
        with entry.commands(service,plan(),PIN,children):result=service.child('2026-11-09','COLLECT')
    assert result['synthetic_receiver'] and result['inherited_writer_fd']
    assert Path(result['receiver_source']).resolve()==(source/'scripts/step_natural_daily_20261109.py').resolve()
    assert len(children)==1 and children[0].poll()==0 and not entry.live_group(children[0].pid)


@pytest.mark.skipif(sys.platform != 'linux',reason='Original serial collector and audit use Linux flock/fsync')
def test_child_bridge_runs_original_collector_then_entire_auditor_in_private_fixture(retired_case,tmp_path,monkeypatch):
    case=retired_case;run=tmp_path/'SYNTHETIC_CHILD_ONLY';run.mkdir()
    runtime=tmp_path/'bridge-local-runtime';runtime.mkdir()
    monkeypatch.setattr(entry,'CASE',run);monkeypatch.setattr(entry,'D',case['service']);monkeypatch.setattr(entry,'RUNTIME',runtime)
    policy=run/'retired-policy.json';policy.write_bytes(case['path'].read_bytes());policy_pin=pool.file_hash(policy)
    legacy=case['service'].parent/'synthetic-legacy.json'
    native.write_json(case['service']/'config.json',{'minimum_current_observation_fraction':.99,
        'minimum_free_bytes':0,'legacy_catalogue_path':str(legacy),'legacy_catalogue_sha256':pool.file_hash(legacy),
        'max_attempts_per_symbol':3,'vendor_lease_path':str(runtime/'baostock-session.lock')})
    native.write_json(run/'vendor-budget.json',gate.initial_budget(PIN))
    query_calls=[]
    def query(**request):
        query_calls.append(request)
        return vendor([] if request['code']==STOCK else NEW_DAYS).query_history_k_data_plus(**request)
    sdk=SimpleNamespace(login=lambda:SimpleNamespace(error_code='0'),logout=lambda:None,
        query_stock_basic=lambda **_:pytest.fail('metadata unexpectedly queried'),
        query_trade_dates=lambda **_:pytest.fail('calendar unexpectedly queried'),query_history_k_data_plus=query)
    original_import=bridge.importlib.import_module
    monkeypatch.setattr(bridge.importlib,'import_module',lambda name,*args,**kwargs:
        sdk if name=='baostock' else original_import(name,*args,**kwargs))
    collect=run/'synthetic-collect';collect.mkdir();audit=run/'synthetic-audit';audit.mkdir()
    monkeypatch.setattr(bridge,'validate_request',lambda args,*_:collect if args.phase=='COLLECT' else audit)
    frozen={'retired_policy_sha256':policy_pin}
    args=SimpleNamespace(phase='COLLECT',target_day=NEW_DAYS[-1],batch_size=20,attempt_id='synthetic-collect')
    result=bridge.run(args,frozen,PIN)
    assert result['status']=='READY_FOR_AUDIT' and result['progress']['completed']==3
    assert len(query_calls)==6 and all(request['start_date']=='2026-01-01' for request in query_calls)
    assert (case['root']/'retired-history-forward-policy.json').read_bytes()==policy.read_bytes()
    args.phase='AUDIT';args.attempt_id='b'*32
    result=bridge.run(args,frozen,PIN)
    assert result['status']=='QUALIFIED'
    assert not pool.read_json(audit/'retired-provenance-supplement.json')['full_qa_accepted']
    assert pool.read_json(case['root']/'quality-acceptance.json')['state']=='PASSED'
    assert not (case['service']/'public/current.json').exists()
