import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

"""Synthetic admission, scheduling and native bridge tests for maintenance."""
import copy
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts import audit_daily_maintenance_20261115 as audit
from scripts import run_daily_maintenance_20261115 as entry
from scripts import step_daily_maintenance_20261115 as step
from test_vendor_wire_budget_continuation_20261115 import forbid_network, prior_wire, setup_case
from test_unified_daily_data import Result, price_rows

PIN = 'c'*64
OPENED = datetime.fromisoformat('2026-11-18T10:00:00+08:00')
DAYS = ['2026-11-18', '2026-11-19', '2026-11-20', '2026-11-23']


@pytest.fixture
def inputs(tmp_path):
    case, root, runtime, predecessor = (tmp_path/name for name in ('case', 'data', 'runtime', 'predecessor'))
    case.mkdir()
    runtime.mkdir()
    for name in entry.LOCKS:
        (runtime/name).touch()
    entry.physical.create(predecessor/'vendor-budget.json', prior_wire())
    entry.physical.create(predecessor/'independent-final-audit.json', {
        'state': 'NATURAL_CONTINUITY_ACCEPTED', 'plan_sha256': 'b'*64,
        'captured_bytes_stable': True, 'additional_bytes_stable': True,
        'days': {'2026-11-17': {'state': 'FULL_QA_PUBLISHED_VERIFIED'}}})
    entry.physical.create(predecessor/'owner-result.json', {
        'state': 'TWO_REAL_FUTURE_SESSIONS_QUALIFIED_PUBLISHED', 'plan_sha256': 'b'*64,
        'admitted': True, 'owner': {'pid': 900000001, 'start': 'SYNTHETIC_ABSENT'}})
    entry.physical.create(predecessor/'physical-cleanup.json', {'quiet': True, 'groups': {}})
    calendar = tmp_path/'calendar.json'
    calendar.write_text(json.dumps({'valid_from': '2026-01-01', 'valid_through': '2026-12-31',
        'timezone': 'Asia/Shanghai', 'sources': [{'name': 'SYNTHETIC_TEST_ONLY'}],
        'weekday_closures': [], 'limitation': 'SYNTHETIC_TEST_ONLY'}))
    state = {'active_attempt': None, 'attempt_total': 4000,
        'targets': {'2026-11-17': {'attempts': 401, 'failures': 0,
            'failure_events_since_progress_fix': 7, 'completed_at': '2026-11-18T01:00:00+08:00'}}}
    current = {'data_end': '2026-11-17', 'version_id': 'e'*64}
    entry.physical.create(root/'schedule/state.json', state)
    entry.physical.create(root/'public/current.json', current)
    config = {**entry.NATIVE_BOUNDS, 'calendar_path': str(calendar),
        'calendar_sha256': entry.physical.sha(calendar)}
    plan = {'schema': 'qtrade.daily-maintenance-window.v1', 'state': 'FROZEN',
        'case': str(case), 'service_root': str(root), 'runtime_root': str(runtime),
        'instance': {'name': 'SYNTHETIC_DATA_INSTANCE'},
        'authority': {'basis': 'USER_20261114_CONTINUE_AND_KEEP_DATA_SYNCHRONIZED',
                      'fresh_hash_approval_claimed': False},
        'initial_data_end': '2026-11-17', 'initial_dataset_id': 'e'*64,
        'start_not_after': '2026-11-18T16:00:00+08:00', 'target_days': DAYS.copy(),
        'maximum_runtime_seconds': 7*24*3600, 'absolute_deadline': '2026-11-24T08:00:00+08:00',
        'daily_limit': 48000, 'total_limit': 100000, 'calendar_sha256': config['calendar_sha256'],
        'policies': {day: {} for day in DAYS}, 'initial_data_pins': {},
        'predecessor': {'case': str(predecessor), 'plan_sha256': 'b'*64,
            'independent_audit_path': str(predecessor/'independent-final-audit.json'),
            'budget_sha256': entry.physical.sha(predecessor/'vendor-budget.json'),
            'pins': {str(predecessor/name): entry.physical.sha(predecessor/name) for name in (
                'vendor-budget.json', 'independent-final-audit.json', 'owner-result.json', 'physical-cleanup.json')}},
        'capacity_forecast': {'carried_units': 25000, 'new_wire_units': 60000},
        **{key: False for key in ('live_trading_enabled', 'paper_authority', 'rolling_enabled', 'research_fit_allowed')}}
    return plan, state, current, config


def test_load_requires_the_actual_frozen_plan_and_source_origin(inputs, monkeypatch):
    plan, *_ = inputs
    path = Path(plan['case'])/'plan.json'
    entry.physical.create(path, plan)
    monkeypatch.setattr(entry, '__file__', str(path.parent/'source/scripts/run_daily_maintenance_20261115.py'))
    assert entry.load(path, entry.physical.sha(path)) == plan
    with pytest.raises(ValueError, match='PLAN_PIN'):
        entry.load(path, 'f'*64)


@pytest.mark.parametrize('change', ['live', 'paper', 'rolling', 'fit', 'authority', 'duplicate', 'limit', 'duration'])
def test_load_rejects_scope_and_bound_drift(inputs, monkeypatch, change):
    plan, *_ = inputs
    if change in ('live', 'paper', 'rolling', 'fit'):
        field = {'live': 'live_trading_enabled', 'paper': 'paper_authority',
                 'rolling': 'rolling_enabled', 'fit': 'research_fit_allowed'}[change]
        plan[field] = True
    elif change == 'authority':
        plan['authority']['fresh_hash_approval_claimed'] = True
    elif change == 'duplicate':
        plan['target_days'].append(DAYS[-1])
    elif change == 'limit':
        plan['total_limit'] = False
    else:
        plan['maximum_runtime_seconds'] += 1
    path = Path(plan['case'])/'plan.json'
    entry.physical.create(path, plan)
    monkeypatch.setattr(entry, '__file__', str(path.parent/'source/scripts/run_daily_maintenance_20261115.py'))
    with pytest.raises(ValueError):
        entry.load(path, entry.physical.sha(path))


def test_same_day_admission_before_cutoff_preserves_old_records(inputs):
    plan, state, current, config = inputs
    before = copy.deepcopy(state)
    entry.validate_state(plan, state, current, config, OPENED)
    assert state == before


@pytest.mark.parametrize('change,code', [
    ('late', 'START_EXPIRED'), ('at_cutoff', 'START_EXPIRED'), ('target', 'TARGET_CONFLICT'),
    ('version', 'TARGET_CONFLICT'), ('calendar', 'CALENDAR_SCOPE'), ('active', 'UNRESOLVED_STATE'),
    ('head', 'INITIAL_CURRENT'), ('carry', 'DECLARED_CAPACITY'), ('capacity', 'DECLARED_CAPACITY')])
def test_admission_rejects_conflict_late_start_or_insufficient_capacity(inputs, change, code):
    plan, state, current, config = inputs
    observed = OPENED
    if change == 'late':
        observed = datetime.fromisoformat(plan['start_not_after'])
    elif change == 'at_cutoff':
        observed = entry.natural.cutoff(DAYS[0])
    elif change == 'target':
        state['targets'][DAYS[0]] = {'blocked': False}
    elif change == 'version':
        (Path(plan['service_root'])/'versions'/DAYS[0]).mkdir(parents=True)
    elif change == 'calendar':
        plan['target_days'].remove(DAYS[1])
    elif change == 'active':
        state['active_attempt'] = {'attempt_id': 'SYNTHETIC_ACTIVE'}
    elif change == 'head':
        current['data_end'] = '2026-11-16'
    elif change == 'carry':
        plan['capacity_forecast']['carried_units'] -= 1
    else:
        plan['total_limit'] = 84999
    with pytest.raises(ValueError, match=code):
        entry.validate_state(plan, state, current, config, observed)


@pytest.mark.skipif(sys.platform != 'linux', reason='Actual kernel lease inspection requires Linux')
def test_completed_and_independently_accepted_predecessor_is_required(inputs):
    plan, *_ = inputs
    assert entry.quiet_predecessor(plan)['admitted'] is True
    path = Path(plan['predecessor']['independent_audit_path'])
    value = entry.physical.read(path)
    value['state'] = 'NOT_READY'
    entry.native.write_json(path, value)
    plan['predecessor']['pins'][str(path)] = entry.physical.sha(path)
    with pytest.raises(ValueError, match='PREDECESSOR_INDEPENDENT_AUDIT'):
        entry.quiet_predecessor(plan)


@pytest.mark.parametrize('day,previous', [(DAYS[0], '2026-11-17'), (DAYS[1], DAYS[0]), (DAYS[-1], DAYS[-2])])
def test_each_trigger_binds_the_immediately_previous_published_day(inputs, day, previous):
    plan, *_ = inputs
    result = entry.scheduled_trigger(plan, day, entry.natural.cutoff(day)+timedelta(seconds=10), previous, None)
    assert result['passed'] is True and result['prior_required_data_end'] == previous
    assert result['historical_backfill'] is result['time_acceleration'] is False


@pytest.mark.parametrize('lag,current,active', [(61, '2026-11-17', None), (10, '2026-11-16', None),
                                                (10, '2026-11-17', {'attempt_id': 'SYNTHETIC_ACTIVE'})])
def test_late_or_conflicting_trigger_is_retained_as_rejection(inputs, lag, current, active):
    plan, *_ = inputs
    result = entry.scheduled_trigger(plan, DAYS[0], entry.natural.cutoff(DAYS[0])+timedelta(seconds=lag),
                                     current, active)
    assert result['passed'] is False


def test_trigger_observation_is_create_only_and_retains_rejection(inputs, monkeypatch):
    plan, state, current, _ = inputs
    monkeypatch.setattr(entry, 'now', lambda: entry.natural.cutoff(DAYS[0])+timedelta(seconds=61))
    service = SimpleNamespace(state=state, current=current)
    path = Path(plan['case'])/'triggers'/(DAYS[0]+'.json')
    with pytest.raises(ValueError, match='TRIGGER_REJECTED'):
        entry.observe_triggers(service, plan, PIN)
    before = path.read_bytes()
    with pytest.raises(ValueError, match='TRIGGER_REJECTED'):
        entry.observe_triggers(service, plan, PIN)
    assert path.read_bytes() == before


def test_command_adapter_uses_new_child_and_restores_original_config(inputs, monkeypatch):
    plan, *_ = inputs
    monkeypatch.setattr(entry, 'policy_for', lambda *_: (Path('SYNTHETIC_UNUSED'), 'f'*64))
    class Service:
        config = {'original': True}
        def child(self, target, phase):
            assert self.config['command_argv'][3] == entry.STEP_MODULE
            raise ValueError('SYNTHETIC_CHILD_ERROR')
        def health(self, state, **kwargs):
            return {'state': state}
    service = Service()
    with entry.commands(service, plan, PIN, []):
        with pytest.raises(ValueError, match='SYNTHETIC_CHILD_ERROR'):
            service.child(DAYS[0], 'COLLECT')
    assert service.config == {'original': True} and 'child' not in vars(service)


def test_probe_keeps_native_module_fd_and_timeout_contract(inputs, monkeypatch):
    plan, *_ = inputs
    case = Path(plan['case'])
    (case/'source').mkdir()
    monkeypatch.setattr(entry, 'now', lambda: entry.natural.cutoff(DAYS[0]))
    monkeypatch.setattr(entry.physical, 'live_process_group', lambda _: [])
    class Process:
        pid, returncode = 777, 0
        def poll(self):
            return 0
    def spawn(argv, **kwargs):
        assert argv[1:4] == ['-B', '-m', entry.STEP_MODULE]
        assert kwargs['pass_fds'] == (99,) and kwargs['start_new_session'] is True
        entry.physical.create(case/'readiness'/DAYS[0]/'000/result.json',
            {'target_day': DAYS[0], 'plan_sha256': PIN, 'state': 'FRESH_TARGET_DAY_SOURCE_READY'})
        return Process()
    monkeypatch.setattr(entry.native.subprocess, 'Popen', spawn)
    result = entry.probe(SimpleNamespace(), plan, PIN, DAYS[0], 0,
        SimpleNamespace(fileno=lambda: 99), entry.natural.cutoff(DAYS[0])+timedelta(hours=1))
    assert result['state'] == 'FRESH_TARGET_DAY_SOURCE_READY'


def test_child_rejects_an_unaccepted_trigger_before_importing_sdk(inputs, monkeypatch):
    plan, *_ = inputs
    case, root, runtime = (Path(plan[key]) for key in ('case', 'service_root', 'runtime_root'))
    monkeypatch.setattr(step, 'admitted', lambda *_: (case, root, runtime))
    entry.physical.create(case/'triggers'/(DAYS[0]+'.json'),
        {'passed': False, 'plan_sha256': PIN, 'target_day': DAYS[0]})
    args = SimpleNamespace(service_root=root, target_day=DAYS[0], batch_size=20, phase='READINESS')
    with pytest.raises(ValueError, match='CHILD_TRIGGER'):
        step.validate_request(args, plan, PIN)


@pytest.mark.skipif(sys.platform != 'linux', reason='Actual SDK and writer leases require Linux')
def test_new_child_bridge_prepays_sdk_calls_under_real_kernel_leases(tmp_path, monkeypatch):
    meter_case = setup_case(tmp_path)
    case, data, runtime = tmp_path/'case', tmp_path/'data', tmp_path/'runtime'
    folder = case/'readiness'/DAYS[0]/'000'
    folder.mkdir(parents=True)
    runtime.mkdir()
    (runtime/entry.LOCKS[2]).touch()
    owner = entry.physical.identity()
    entry.physical.create(case/'owner-admitted.json', {'owner': owner})
    entry.physical.create(case/'window.json', {'deadline_at': '2099-01-01T00:00:00+08:00'})
    entry.physical.create(data/'schedule/exclusive-data-owner/owner.json', {'owner': owner, 'plan_sha256': PIN})
    plan = {'case': str(case), 'service_root': str(data), 'runtime_root': str(runtime),
        'predecessor': {'budget_sha256': meter_case.snapshot_pin}, 'sdk_pins': {}, 'total_limit': 192000}
    original_meter = step.wire.ContinuationWireBudget
    monkeypatch.setattr(step.wire, 'ContinuationWireBudget',
        lambda *args, **kwargs: original_meter(*args, **kwargs, clock=lambda: OPENED))
    monkeypatch.setattr(step, 'validate_request', lambda *_: (case, data, runtime, folder))
    monkeypatch.setattr(entry, 'policy_for', lambda *_: (tmp_path/'SYNTHETIC_UNUSED', 'd'*64))
    sent = []
    def send():
        ledger = entry.physical.read(case/'vendor-budget.json')
        assert ledger['wire_calls_total'] == len(sent)+1
        assert ledger['rpc_upper_bound_total'] == 25000+len(sent)+1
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
    args = SimpleNamespace(phase='READINESS', target_day=DAYS[0], probe_slot=0)
    with entry.native.writer_lease(runtime/entry.LOCKS[0]), entry.native.writer_lease(runtime/entry.LOCKS[1]):
        result = step.run(args, plan, PIN)
    assert result['state'] == 'FRESH_TARGET_DAY_SOURCE_READY'
    assert sent == ['login', 'query_history_k_data_plus', 'logout']
    assert entry.physical.locks(runtime/entry.LOCKS[2]) == set()


def test_independent_window_allows_same_day_start_before_cutoff(inputs):
    plan, *_ = inputs
    window = {'opened_at': OPENED.isoformat(), 'deadline_at': plan['absolute_deadline'],
        'maximum_runtime_seconds': plan['maximum_runtime_seconds'], 'plan_sha256': PIN}
    assert audit.check_window(plan, PIN, window)[0] == OPENED
    window['opened_at'] = entry.natural.cutoff(DAYS[0]).isoformat()
    with pytest.raises(ValueError, match='AUDIT_WINDOW_SCOPE'):
        audit.check_window(plan, PIN, window)


@pytest.mark.parametrize('change', ['lag', 'previous', 'child', 'historical', 'completion'])
def test_independent_trigger_checks_time_prior_publication_and_scope(inputs, change, monkeypatch):
    plan, state, *_ = inputs
    observed = entry.natural.cutoff(DAYS[0])+timedelta(seconds=10)
    monkeypatch.setattr(entry, 'now', lambda: observed+timedelta(minutes=1))
    trigger = {**entry.scheduled_trigger(plan, DAYS[0], observed, '2026-11-17', None), 'plan_sha256': PIN}
    if change == 'lag':
        trigger['observed_at'] = (observed+timedelta(seconds=60)).isoformat()
    elif change == 'previous':
        trigger['actual_current_data_end'] = '2026-11-16'
    elif change == 'child':
        trigger['prior_child_absent'] = False
    elif change == 'historical':
        trigger['historical_backfill'] = True
    else:
        state['targets']['2026-11-17']['completed_at'] = (observed+timedelta(seconds=1)).isoformat()
        entry.native.write_json(Path(plan['service_root'])/'schedule/state.json', state)
    entry.physical.create(Path(plan['case'])/'triggers'/(DAYS[0]+'.json'), trigger)
    with pytest.raises(ValueError, match='AUDIT_REAL_TRIGGER'):
        audit.check_trigger(plan, PIN, DAYS[0], {'opened_at': OPENED.isoformat()}, {})


def test_independent_trigger_requires_an_actual_elapsed_observation(inputs, monkeypatch):
    plan, *_ = inputs
    observed = entry.natural.cutoff(DAYS[0])+timedelta(seconds=10)
    trigger = {**entry.scheduled_trigger(plan, DAYS[0], observed, '2026-11-17', None), 'plan_sha256': PIN}
    entry.physical.create(Path(plan['case'])/'triggers'/(DAYS[0]+'.json'), trigger)
    monkeypatch.setattr(entry, 'now', lambda: observed+timedelta(seconds=1))
    audit.check_trigger(plan, PIN, DAYS[0], {'opened_at': OPENED.isoformat()}, {})
    monkeypatch.setattr(entry, 'now', lambda: observed-timedelta(seconds=1))
    with pytest.raises(ValueError, match='AUDIT_REAL_TRIGGER'):
        audit.check_trigger(plan, PIN, DAYS[0], {'opened_at': OPENED.isoformat()}, {})


@pytest.mark.skipif(sys.platform != 'linux', reason='Actual owner leases require Linux')
@pytest.mark.parametrize('fail', [False, True])
def test_finite_owner_run_releases_real_leases_and_fence_after_completion_or_failure(inputs, monkeypatch, fail):
    """The scheduling clock and native QA dependency are synthetic in this test."""
    plan, state, current, config = inputs
    clock = {'now': OPENED}
    monkeypatch.setattr(entry, 'now', lambda: clock['now'])
    monkeypatch.setattr(entry, 'guards', lambda *_: None)
    monkeypatch.setattr(entry.native, 'load_config', lambda *_: config)
    class Stop:
        stopped = False
        def is_set(self):
            return self.stopped
        def set(self):
            self.stopped = True
        def wait(self, _):
            pending = [day for day in DAYS if day > current['data_end']]
            if pending:
                clock['now'] = entry.natural.cutoff(pending[0])
    class Service:
        def __init__(self, *_, **kwargs):
            self.state, self.current, self.config = state, current, config
            self.calendar = entry.native.Calendar(Path(config['calendar_path']))
            self.stop = Stop()
        def now(self):
            return clock['now']
        def child(self, *_):
            raise AssertionError('SYNTHETIC_NATIVE_DEPENDENCY_REQUIRED')
        def health(self, status, **kwargs):
            return {'state': status}
    monkeypatch.setattr(entry.native, 'Service', Service)
    def probe(*_):
        if fail:
            raise ValueError('SYNTHETIC_READINESS_FAILURE')
        return {'state': 'FRESH_TARGET_DAY_SOURCE_READY', 'source_sha256': 'f'*64}
    monkeypatch.setattr(entry, 'probe', probe)
    def cycle(service, *_):
        target = next(day for day in DAYS if day > current['data_end'])
        current['data_end'] = target
        state['targets'][target] = {'completed_at': clock['now'].isoformat(), 'attempts': 1,
            'failures': 0, 'failure_events_since_progress_fix': 0}
        state['attempt_total'] += 1
        return {'state': 'WAITING'}
    monkeypatch.setattr(entry, 'checkpoint_cycle', cycle)
    journal = SimpleNamespace(admitted=False, state='STARTING')
    if fail:
        with pytest.raises(ValueError, match='SYNTHETIC_READINESS_FAILURE'):
            entry.run(plan, PIN, journal)
    else:
        entry.run(plan, PIN, journal)
        assert journal.state == entry.COMPLETED
        assert current['data_end'] == DAYS[-1]
    case, runtime = Path(plan['case']), Path(plan['runtime_root'])
    assert journal.admitted is True
    assert entry.physical.read(case/'physical-cleanup.json')['quiet'] is True
    assert all(entry.physical.locks(runtime/name) == set() for name in entry.LOCKS)
    assert (case/'released-fence/owner.json').exists()
    assert not (Path(plan['service_root'])/'schedule/exclusive-data-owner').exists()
    snapshot = case/'predecessor-budget.json'
    assert snapshot.read_bytes() == (Path(plan['predecessor']['case'])/'vendor-budget.json').read_bytes()
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == plan['predecessor']['budget_sha256']
    assert entry.physical.read(case/'vendor-budget.json')['rpc_upper_bound_total'] == 25000


@pytest.fixture
def physical_audit_case(inputs, monkeypatch):
    """Stub the independently tested daily QA boundary and exercise final physical checks."""
    if sys.platform != 'linux':
        pytest.skip('Final physical acceptance requires Linux')
    plan, state, current, _ = inputs
    case, root = Path(plan['case']), Path(plan['service_root'])
    plan['instance'] = entry.physical.instance_identity()
    owner = {'pid': 900000001, 'start': 'SYNTHETIC_ABSENT'}
    entry.physical.create(case/'plan.json', plan)
    entry.physical.create(case/'initial-state.json', state)
    for day in DAYS:
        state['targets'][day] = {'attempts': 1, 'completed_at':
            (entry.natural.cutoff(day)+timedelta(hours=5)).isoformat()}
    state['attempt_total'] += len(DAYS)
    entry.native.write_json(root/'schedule/state.json', state)
    current['data_end'] = DAYS[-1]
    entry.native.write_json(root/'public/current.json', current)
    entry.physical.create(root/'public/catalog.json', {'SYNTHETIC': True})
    entry.physical.create(case/'owner-started.json', {'owner': owner})
    entry.physical.create(case/'owner-admitted.json', {'owner': owner, 'plan_sha256': PIN,
        'instance': plan['instance'], 'counters_reset': False,
        'predecessor_plan_sha256': plan['predecessor']['plan_sha256'],
        'prior_budget_sha256': plan['predecessor']['budget_sha256']})
    entry.physical.create(case/'window.json', {'owner': owner, 'plan_sha256': PIN,
        'opened_at': OPENED.isoformat(), 'deadline_at': plan['absolute_deadline'],
        'maximum_runtime_seconds': plan['maximum_runtime_seconds']})
    entry.physical.create(case/'owner-result.json', {'owner': owner, 'plan_sha256': PIN,
        'admitted': True, 'state': entry.COMPLETED, 'ended_at': '2026-11-23T23:00:00+08:00',
        'automatic_restart': False, 'paper_authority': False, 'live_trading_enabled': False})
    entry.physical.create(case/'physical-cleanup.json', {'quiet': True, 'groups': {}})
    entry.physical.create(case/'released-fence/owner.json', {'owner': owner, 'plan_sha256': PIN,
        'case': str(case), 'instance': plan['instance']})
    snapshot = case/'predecessor-budget.json'
    snapshot.write_bytes((Path(plan['predecessor']['case'])/'vendor-budget.json').read_bytes())
    entry.physical.create(case/'vendor-budget.json', entry.wire.continued_budget(snapshot,
        plan['predecessor']['budget_sha256'], PIN,
        expected_prior_plan_sha256=plan['predecessor']['plan_sha256'], total_limit=plan['total_limit']))
    monkeypatch.setattr(entry, 'guards', lambda *_: None)
    monkeypatch.setattr(entry, 'now', lambda: datetime.fromisoformat('2026-11-24T00:00:00+08:00'))
    monkeypatch.setattr(audit, 'audit_day', lambda plan, pin, day, captured:
        {'state': 'FULL_QA_PUBLISHED_VERIFIED', 'target_day': day})
    monkeypatch.setattr(audit, 'check_base', lambda *_: None)
    monkeypatch.setattr(audit, 'check_readiness', lambda *_: None)
    monkeypatch.setattr(audit, 'check_trigger', lambda *_: None)
    return plan


def test_independent_final_physical_acceptance_requires_a_closed_stable_case(physical_audit_case):
    result = audit.collect(physical_audit_case, PIN)
    assert result['state'] == 'DATA_MAINTENANCE_ACCEPTED'
    assert result['captured_bytes_stable'] is True
    assert result['physical_before']['owner_alive'] is False
    assert result['budget_total'] == 25000


@pytest.mark.parametrize('change', ['owner', 'live', 'active', 'transaction', 'fence', 'late', 'future_terminal',
                                    'budget_stopped', 'old_counter', 'lineage'])
def test_independent_final_acceptance_refuses_physical_or_history_drift(physical_audit_case, change):
    plan = physical_audit_case
    case, root = Path(plan['case']), Path(plan['service_root'])
    if change in ('owner', 'live', 'late', 'future_terminal'):
        path = case/'owner-result.json'
        value = entry.physical.read(path)
        if change == 'owner':
            value['owner']['pid'] += 1
        elif change == 'live':
            value['live_trading_enabled'] = True
        elif change == 'late':
            value['ended_at'] = '2026-11-24T08:01:00+08:00'
        else:
            value['ended_at'] = '2026-11-24T07:00:00+08:00'
    elif change in ('active', 'old_counter'):
        path = root/'schedule/state.json'
        value = entry.physical.read(path)
        if change == 'active':
            value['active_attempt'] = {'attempt_id': 'SYNTHETIC_ACTIVE'}
        else:
            value['targets']['2026-11-17']['failure_events_since_progress_fix'] += 1
    elif change in ('transaction', 'fence'):
        path = root/'schedule'/('publication.json' if change == 'transaction'
                                else 'exclusive-data-owner/owner.json')
        value = {'SYNTHETIC_UNRESOLVED': True}
    elif change == 'lineage':
        path = case/'owner-admitted.json'
        value = entry.physical.read(path)
        value['prior_budget_sha256'] = 'f'*64
    else:
        path = case/'vendor-budget.json'
        value = entry.physical.read(path)
        value['stopped'] = True
    entry.native.write_json(path, value)
    with pytest.raises(ValueError):
        audit.collect(plan, PIN)


def test_independent_final_acceptance_waits_for_the_actual_owner_exit(physical_audit_case):
    plan = physical_audit_case
    case = Path(plan['case'])
    owner = entry.physical.identity()
    for name in ('owner-started.json', 'owner-admitted.json', 'window.json',
                 'owner-result.json', 'released-fence/owner.json'):
        path = case/name
        value = entry.physical.read(path)
        value['owner'] = owner
        entry.native.write_json(path, value)
    with pytest.raises(ValueError, match='AUDIT_COMPLETE_PHYSICAL_STABILITY'):
        audit.collect(plan, PIN)


def test_independent_final_acceptance_checks_every_recorded_child_group(physical_audit_case, monkeypatch):
    plan = physical_audit_case
    entry.physical.create(Path(plan['case'])/'children/synthetic.json',
        {'leader_pid': 900000002, 'new_process_group': True})
    monkeypatch.setattr(entry.physical, 'live_process_group',
        lambda group: [{'pid': 900000003, 'start': 'SYNTHETIC_SURVIVOR'}] if group == 900000002 else [])
    with pytest.raises(ValueError, match='AUDIT_COMPLETE_PHYSICAL_STABILITY'):
        audit.collect(plan, PIN)


def test_independent_final_acceptance_refuses_an_active_writer_lease(physical_audit_case):
    plan = physical_audit_case
    with entry.native.writer_lease(Path(plan['runtime_root'])/entry.LOCKS[0]):
        with pytest.raises(ValueError, match='AUDIT_COMPLETE_PHYSICAL_STABILITY'):
            audit.collect(plan, PIN)


def test_independent_final_acceptance_rechecks_captured_bytes(physical_audit_case, monkeypatch):
    plan = physical_audit_case
    calls = []
    def guards(_):
        calls.append(True)
        if len(calls) == 2:
            entry.native.write_json(Path(plan['service_root'])/'public/catalog.json', {'SYNTHETIC_CHANGED': True})
    monkeypatch.setattr(entry, 'guards', guards)
    with pytest.raises(ValueError, match='AUDIT_COMPLETE_PHYSICAL_STABILITY'):
        audit.collect(plan, PIN)
