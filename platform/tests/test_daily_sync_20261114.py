"""Regression coverage for recovery admission and native sync entry points."""
from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

from contextlib import contextmanager
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import run_daily_sync_20261114 as entry
from scripts import step_daily_sync_20261114 as step
from qtrade.research import vendor_wire_budget_20261110 as wire
from qtrade.research import dynamic_pool as pool
from test_retired_daily_extension_20261109 import case as retired_case
from test_retired_daily_extension_20261109 import extend as retired_extend
from test_unified_daily_data import Result, price_rows


@pytest.fixture(autouse=True)
def forbid_vendor_network(monkeypatch):
    monkeypatch.setenv('LIVE_TRADING_ENABLED', 'false')
    def deny(*_, **__):
        raise AssertionError('SYNTHETIC_SYNC_TEST_NETWORK_FORBIDDEN')
    monkeypatch.setattr(socket, 'create_connection', deny)
    monkeypatch.setattr(socket.socket, 'connect', deny)


@pytest.fixture
def inputs(tmp_path):
    case, data = tmp_path/'case', tmp_path/'data'
    partial = data/'versions/2026-11-10'
    partial.mkdir(parents=True)
    (partial/'contract.json').write_text('{"partial":true}')
    calendar = tmp_path/'calendar.json'
    calendar.write_text(json.dumps({'valid_from': '2026-01-01', 'valid_through': '2026-12-31',
        'timezone': 'Asia/Shanghai', 'sources': [{'name': 'SYNTHETIC_TEST_ONLY'}],
        'weekday_closures': [], 'limitation': 'SYNTHETIC_TEST_ONLY'}))
    state = {'active_attempt': None, 'attempt_total': 3384,
             'targets': {'2026-11-10': {'attempts': 332, 'failures': 1, 'blocked': False,
                                       'failure_events_since_progress_fix': 4}}}
    current = {'data_end': '2026-11-09', 'version_id': 'a'*64}
    config = {**entry.NATIVE_BOUNDS, 'calendar_path': str(calendar),
              'calendar_sha256': entry.physical.sha(calendar)}
    plan = {'case': str(case), 'service_root': str(data), 'initial_data_end': '2026-11-09',
            'initial_dataset_id': 'a'*64, 'start_not_after': '2026-11-15T00:00:00+08:00',
            'target_days': ['2026-11-10', '2026-11-11', '2026-11-12', '2026-11-13',
                            '2026-11-16', '2026-11-17'], 'future_days': ['2026-11-16', '2026-11-17'],
            'existing_targets': {'2026-11-10': {str(partial/'contract.json'): entry.physical.sha(partial/'contract.json')}},
            'calendar_sha256': config['calendar_sha256']}
    return plan, state, current, config


def test_admission_preserves_original_failure_and_attempt_counters(inputs):
    plan, state, current, config = inputs
    before = copy.deepcopy(state)
    entry.validate_state(plan, state, current, config, datetime.fromisoformat('2026-11-14T11:00:00+08:00'))
    assert state == before


@pytest.mark.parametrize('change,code', [
    ('blocked', 'BLOCKED'), ('target', 'TARGET_CONFLICT'), ('sealed', 'PARTIAL_SEALED'),
    ('calendar', 'CALENDAR_SCOPE'), ('source', 'PIN_CHANGED'), ('late', 'START_EXPIRED')])
def test_partial_admission_refuses_drift(inputs, change, code):
    plan, state, current, config = inputs
    observed = datetime.fromisoformat('2026-11-14T11:00:00+08:00')
    if change == 'blocked':
        state['targets']['2026-11-10']['blocked'] = True
    elif change == 'target':
        state['targets']['2026-11-11'] = {'attempts': 1}
    elif change == 'sealed':
        (Path(plan['service_root'])/'versions/2026-11-10/manifest.json').write_text('{}')
    elif change == 'calendar':
        plan['target_days'].remove('2026-11-12')
    elif change == 'source':
        (Path(plan['service_root'])/'versions/2026-11-10/contract.json').write_text('{"changed":true}')
    elif change == 'late':
        observed = datetime.fromisoformat('2026-11-15T00:00:00+08:00')
    with pytest.raises(ValueError, match=code):
        entry.validate_state(plan, state, current, config, observed)


def test_different_target_policies_keep_old_policy_identity(retired_case):
    case = retired_case
    old = case['path'].read_bytes()
    plan = {'target_days': [case['policy']['target_days'][0]], 'service_root': str(case['service']),
            'policies': {case['policy']['target_days'][0]: {'path': str(case['path']), 'sha256': case['sha']}}}
    assert entry.policy_for(plan, plan['target_days'][0]) == (case['path'], case['sha'])
    assert case['path'].read_bytes() == old


def test_native_checkpoint_counts_preserved_partial_success(retired_case):
    case = retired_case
    receipt = retired_extend(case)
    assert receipt['state'] == 'SUCCEEDED'
    before = list((case['root']/'symbol-attempts').rglob('*.json'))
    class Service:
        root = case['service']
        config = {'max_attempts_per_symbol': 3}
        state = {'targets': {case['root'].name: {}}}
        def collection_checkpoint(self, target):
            raise AssertionError('RETIRED_POLICY_REQUIRES_ADAPTER')
    service = Service()
    plan = {'target_days': [case['root'].name], 'service_root': str(case['service']),
            'policies': {case['root'].name: {'path': str(case['path']), 'sha256': case['sha']}}}
    path, pin = entry.policy_for(plan, case['root'].name)
    with entry.retired.checkpoint_context(service, path, pin):
        checkpoint = service.collection_checkpoint(case['root'].name)
    assert checkpoint['total'] == 3 and len(checkpoint['completed']) == 1
    assert before == list((case['root']/'symbol-attempts').rglob('*.json'))


def test_command_adapter_restores_config_and_does_not_nest_checkpoint(inputs, monkeypatch):
    plan, _, _, _ = inputs
    (Path(plan['case'])/'source').mkdir(parents=True)
    monkeypatch.setattr(entry, 'policy_for', lambda *_: (Path('fixture'), 'f'*64))
    class Service:
        config = {'original': True}
        def child(self, target, phase):
            assert self.config['command_argv'][3] == 'scripts.step_daily_sync_20261114'
            raise ValueError('SYNTHETIC_CHILD_ERROR')
        def health(self, state, **kwargs):
            return {'state': state}
    service = Service()
    with entry.commands(service, plan, 'b'*64, []):
        with pytest.raises(ValueError, match='SYNTHETIC_CHILD_ERROR'):
            service.child('2026-11-10', 'COLLECT')
    assert service.config == {'original': True} and 'child' not in vars(service)


def test_readiness_uses_native_module_lookup_and_bounded_process(inputs, monkeypatch):
    plan, _, _, _ = inputs
    case = Path(plan['case'])
    source = case/'source'
    source.mkdir(parents=True)
    monkeypatch.setattr(entry, 'now', lambda: datetime.fromisoformat('2026-11-14T12:00:00+08:00'))
    monkeypatch.setattr(entry.physical, 'live_process_group', lambda _: [])
    result_path = case/'readiness/2026-11-10/000/result.json'
    class Process:
        pid, returncode = 777, 0
        def poll(self):
            return 0
    def spawn(argv, **kwargs):
        assert argv[1:4] == ['-B', '-m', 'scripts.step_daily_sync_20261114']
        assert kwargs['cwd'] == source and kwargs['pass_fds'] == (99,)
        entry.physical.create(result_path, {'target_day': '2026-11-10', 'plan_sha256': 'b'*64,
                                           'state': 'FRESH_TARGET_DAY_SOURCE_READY'})
        return Process()
    monkeypatch.setattr(entry.native.subprocess, 'Popen', spawn)
    result = entry.probe(SimpleNamespace(), plan, 'b'*64, '2026-11-10', 0,
        SimpleNamespace(fileno=lambda: 99), datetime.fromisoformat('2026-11-14T13:00:00+08:00'), [])
    assert result['state'] == 'FRESH_TARGET_DAY_SOURCE_READY'


@pytest.mark.skipif(sys.platform != 'linux', reason='Actual kernel leases require Linux')
def test_inherited_native_writer_lease_survives_exec(tmp_path):
    runtime = tmp_path/'local-runtime'
    runtime.mkdir()
    path = runtime/'unified-daily.lock'
    with entry.native.writer_lease(path) as handle:
        assert entry.physical.locks(path) == {os.getpid()}
        child = subprocess.Popen([sys.executable, '-B', '-c',
            'import os,sys; p=sys.argv[1]; s=os.stat(p); '
            'assert any((os.fstat(int(f)).st_dev,os.fstat(int(f)).st_ino)==(s.st_dev,s.st_ino) '
            'for f in os.listdir("/proc/self/fd") if f.isdigit() and int(f)==int(sys.argv[2]))',
            str(path), str(handle.fileno())], pass_fds=(handle.fileno(),), start_new_session=True)
        assert child.wait(timeout=10) == 0
    assert entry.physical.locks(path) == set()


@pytest.mark.skipif(sys.platform != 'linux', reason='Actual process groups require Linux')
def test_native_termination_releases_child_group(tmp_path):
    child = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(30)'], start_new_session=True)
    entry.native.terminate_child(child)
    assert child.poll() is not None and entry.physical.live_process_group(child.pid) == []


@pytest.mark.skipif(sys.platform != 'linux', reason='Actual SDK lease acquisition requires Linux')
def test_readiness_enters_meter_then_acquires_native_vendor_lease(tmp_path, monkeypatch):
    """Exercise the normal bridge path with real file locks and no vendor network."""
    case, data, runtime = tmp_path/'case', tmp_path/'data', tmp_path/'runtime'
    folder = case/'readiness/2026-11-10/000'
    folder.mkdir(parents=True)
    runtime.mkdir()
    (runtime/entry.LOCKS[2]).touch()
    owner = entry.physical.identity()
    pin, prior_pin, old_pin = 'b'*64, 'c'*64, 'a'*64
    old = {'schema': wire.PRIOR_SCHEMA, 'plan_sha256': old_pin, 'days': {}, 'calls_total': 0,
           'rpc_upper_bound_total': 0, 'stopped': True, 'daily_limit': 48000, 'total_limit': 144000,
           'live_trading_enabled': False}
    raw = json.dumps(old).encode()
    prior_pin = hashlib.sha256(raw).hexdigest()
    entry.physical.create(case/'vendor-budget.json', wire.carried_budget(raw, prior_pin, pin,
                                                                      expected_prior_plan_sha=old_pin))
    entry.physical.create(case/'owner-admitted.json', {'owner': owner})
    entry.physical.create(case/'window.json', {'deadline_at': '2026-12-01T00:00:00+08:00'})
    entry.physical.create(data/'schedule/exclusive-data-owner/owner.json', {'owner': owner, 'plan_sha256': pin})
    plan = {'case': str(case), 'service_root': str(data), 'runtime_root': str(runtime),
            'predecessor': {'budget_sha256': prior_pin}, 'sdk_pins': {}}
    monkeypatch.setattr(step, 'validate_request', lambda *_: (case, data, runtime, folder))
    monkeypatch.setattr(entry, 'policy_for', lambda *_: (tmp_path/'unused-policy', 'd'*64))
    sent = []
    def send():
        ledger = entry.physical.read(case/'vendor-budget.json')
        assert ledger['wire_calls_total'] == len(sent)+1
        assert entry.physical.locks(runtime/entry.LOCKS[2]) == {os.getpid()}
        sent.append(ledger['last_operation'])
    transport = SimpleNamespace(send_msg=send)
    def login():
        transport.send_msg()
        return SimpleNamespace(error_code='0')
    def query(**kwargs):
        transport.send_msg()
        return Result(price_rows(kwargs['code'], kwargs['adjustflag'], [kwargs['start_date']]))
    vendor = SimpleNamespace(login=login, logout=login, query_stock_basic=query,
        query_trade_dates=query, query_history_k_data_plus=query)
    original_import = step.importlib.import_module
    monkeypatch.setattr(step.importlib, 'import_module', lambda name: vendor if name == 'baostock'
                        else transport if name == 'baostock.util.socketutil' else original_import(name))
    args = SimpleNamespace(phase='READINESS', target_day='2026-11-10', probe_slot=0)
    with entry.native.writer_lease(runtime/entry.LOCKS[0]), entry.native.writer_lease(runtime/entry.LOCKS[1]):
        result = step.run(args, plan, pin)
    assert result['state'] == 'FRESH_TARGET_DAY_SOURCE_READY'
    assert sent == ['login', 'query_history_k_data_plus', 'logout']
    assert entry.physical.locks(runtime/entry.LOCKS[2]) == set()
