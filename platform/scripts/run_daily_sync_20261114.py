"""Finite, explicitly admitted DATA recovery and natural daily synchronization."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime, timedelta
import os
from pathlib import Path
import re
import signal
import sys
import time
from types import MethodType

from scripts import recover_unified_daily_health_20261109 as physical
from scripts import run_unified_daily_service as native
from qtrade.research import natural_daily_window_20261109 as natural
from qtrade.research import retired_daily_extension_20261109 as retired
from qtrade.research import vendor_wire_budget_20261110 as wire

LOCKS = ('unified-daily.lock', 'unified-daily-recovery-operator.lock', 'baostock-session.lock')
NATIVE_BOUNDS = {'batch_size': 20, 'heartbeat_seconds': 10, 'step_timeout_seconds': 600,
                 'audit_timeout_seconds': 3600, 'max_consecutive_failures': 3,
                 'max_stagnant_batches': 3, 'max_attempts_per_symbol': 3,
                 'batch_interval_seconds': 1}


def require(condition, code):
    if not condition:
        raise ValueError('SYNC_' + code)


def now():
    return datetime.now(UTC)


def load(path, pin):
    path = Path(path).resolve()
    require(re.fullmatch('[a-f0-9]{64}', pin) is not None
            and physical.sha(path) == pin, 'PLAN_PIN')
    plan = physical.read(path)
    case = Path(plan['case'])
    require(path == case/'plan.json' and case.is_absolute(), 'PLAN_PATH')
    require(plan['schema'] == 'qtrade.daily-sync-window.v1' and plan['state'] == 'FROZEN', 'PLAN_SCHEMA')
    require(plan['authority']['basis'] == 'USER_20261114_CONTINUE_AND_KEEP_DATA_SYNCHRONIZED'
            and plan['authority']['fresh_hash_approval_claimed'] is False, 'AUTHORITY')
    require(all(plan[key] is False for key in (
        'live_trading_enabled', 'paper_authority', 'rolling_enabled', 'research_fit_allowed')), 'SCOPE')
    require(plan['target_days'] == sorted(set(plan['target_days']))
            and set(plan['policies']) == set(plan['target_days']), 'TARGETS')
    require(len(plan['future_days']) == 2
            and plan['target_days'][-2:] == plan['future_days'], 'FUTURE_SCOPE')
    require(0 < plan['maximum_runtime_seconds'] <= 96*3600
            and plan['daily_limit'] == 48000 and plan['total_limit'] == 144000, 'BOUNDS')
    require(Path(__file__).resolve() == case/'source/scripts/run_daily_sync_20261114.py', 'SOURCE_ORIGIN')
    return plan


def compare(pins):
    for name, expected in pins.items():
        path = Path(name)
        digest = expected['sha256'] if isinstance(expected, dict) else expected
        require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
                and physical.sha(path) == digest, 'PIN_CHANGED')


def guards(plan):
    require(sys.platform == 'linux'
            and os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() == 'false', 'LIVE_OR_PLATFORM')
    require(physical.instance_identity() == plan['instance'], 'INSTANCE_CHANGED')
    physical.guards(physical.read(physical.CASE/'plan.json'))
    compare(plan['predecessor']['pins'])
    compare(plan['protected_pins'])
    compare(plan['sdk_pins'])
    source = Path(plan['case'])/'source'
    compare({str(source/name): pin for name, pin in plan['source_files'].items()})
    require(Path(native.__file__).resolve() == source/'scripts/run_unified_daily_service.py', 'NATIVE_ORIGIN')
    require(native.file_hash(Path(plan['service_root'])/'config.json') == plan['config_sha256'], 'CONFIG_CHANGED')
    for item in plan['policies'].values():
        require(physical.sha(Path(item['path'])) == item['sha256'], 'POLICY_CHANGED')


def quiet_predecessor(plan):
    root = Path(plan['service_root'])
    runtime = Path(plan['runtime_root'])
    previous = plan['predecessor']
    compare(previous['pins'])
    terminal = physical.read(Path(previous['case'])/'owner-result.json')
    cleanup = physical.read(Path(previous['case'])/'physical-cleanup.json')
    require(terminal['plan_sha256'] == previous['plan_sha256']
            and terminal['admitted'] is True and cleanup['quiet'] is True, 'PREDECESSOR_TERMINAL')
    observed = physical.process(terminal['owner']['pid'])
    require(not observed or observed['start'] != terminal['owner']['start']
            or observed['state'] in ('Z', 'X'), 'PREDECESSOR_RUNNING')
    require(all(not physical.live_process_group(int(pgid)) for pgid in cleanup['groups']), 'PREDECESSOR_GROUP')
    require(all(not physical.locks(runtime/name) for name in LOCKS), 'LEASE_CONFLICT')
    require(not (root/'schedule/exclusive-data-owner').exists()
            and not (root/'schedule/publication.json').exists()
            and physical.read(root/'schedule/state.json')['active_attempt'] is None, 'UNRESOLVED_STATE')
    return terminal


def validate_state(plan, state, current, config, observed):
    require(current['data_end'] == plan['initial_data_end']
            and current['version_id'] == plan['initial_dataset_id'], 'INITIAL_CURRENT')
    require(all(config[key] == value for key, value in NATIVE_BOUNDS.items()), 'NATIVE_BOUNDS')
    require(observed < datetime.fromisoformat(plan['start_not_after']), 'START_EXPIRED')
    calendar = native.Calendar(Path(config['calendar_path']))
    require(native.file_hash(Path(config['calendar_path'])) == config['calendar_sha256']
            == plan['calendar_sha256'], 'CALENDAR_PIN')
    expected = []
    day = datetime.fromisoformat(plan['initial_data_end']).date()+timedelta(days=1)
    through = datetime.fromisoformat(plan['target_days'][-1]).date()
    while day <= through:
        if calendar.is_open(day):
            expected.append(day.isoformat())
        day += timedelta(days=1)
    require(expected == plan['target_days'], 'CALENDAR_SCOPE')
    today = observed.astimezone(natural.ZONE).date().isoformat()
    require(all(day > today for day in plan['future_days']), 'FUTURE_NOT_FUTURE')
    require(state['active_attempt'] is None
            and all(not state['targets'].get(day, {}).get('blocked') for day in plan['target_days']), 'BLOCKED')
    for day in plan['target_days']:
        version = Path(plan['service_root'])/'versions'/day
        if version.exists():
            require(day in plan['existing_targets'] and day in state['targets'], 'UNPLANNED_PARTIAL')
            compare(plan['existing_targets'][day])
            require(not (version/'manifest.json').exists(), 'PARTIAL_SEALED')
        else:
            require(day not in plan['existing_targets'] and day not in state['targets'], 'TARGET_CONFLICT')


def policy_for(plan, day):
    require(day in plan['target_days'], 'TARGET_SCOPE')
    item = plan['policies'][day]
    path = Path(item['path'])
    policy = retired.read_policy(path, item['sha256'])
    require(day in policy['target_days'] and policy['service_root'] == plan['service_root'], 'POLICY_SCOPE')
    return path, item['sha256']


def observe_triggers(service, plan, pin):
    case = Path(plan['case'])
    observed = now()
    for day in plan['future_days']:
        path = case/'triggers'/(day+'.json')
        if path.exists():
            require(physical.read(path)['passed'] is True, 'TRIGGER_REJECTED')
        elif observed >= natural.cutoff(day):
            receipt = natural.trigger(plan, day, observed, service.current['data_end'],
                                      service.state['active_attempt'])
            physical.create(path, {**receipt, 'plan_sha256': pin, 'owner': physical.identity()})
            require(receipt['passed'], 'TRIGGER_REJECTED')


@contextmanager
def commands(service, plan, pin, children):
    case = Path(plan['case'])
    original_child, original_health = service.child, service.health
    original_popen = native.subprocess.Popen

    def child(instance, target, phase):
        policy_for(plan, target)
        base = [sys.executable, '-B', '-m', 'scripts.step_daily_sync_20261114',
                '--plan', str(case/'plan.json'), '--plan-sha256', pin,
                '--service-root', '{service_root}', '--target-day', '{target_day}',
                '--attempt-id', '{attempt_id}', '--result', '{result_path}',
                '--batch-size', '{batch_size}']
        original_config = instance.config
        instance.config = {**original_config, 'command_argv': [*base, '--phase', 'COLLECT'],
                           'audit_argv': [*base, '--phase', 'AUDIT']}
        try:
            return original_child(target, phase)
        finally:
            instance.config = original_config

    def health(instance, state, **kwargs):
        observe_triggers(instance, plan, pin)
        return original_health(state, **kwargs)

    def popen(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        children.append(process)
        physical.create(case/'children'/(str(process.pid)+'-'+physical.uuid4().hex+'.json'),
                        {'leader_pid': process.pid, 'physical': physical.process(process.pid),
                         'observed_at': now().isoformat(),
                         'new_process_group': kwargs.get('start_new_session') is True})
        return process

    require('child' not in vars(service) and 'health' not in vars(service), 'METHOD_ALREADY_ADAPTED')
    service.child, service.health = MethodType(child, service), MethodType(health, service)
    native.subprocess.Popen = popen
    try:
        yield
    finally:
        native.subprocess.Popen = original_popen
        del service.child, service.health


def checkpoint_cycle(service, plan, pin):
    target = native.next_missing(service.calendar, service.current['data_end'], service.now())
    require(target in plan['target_days'], 'TARGET_SCOPE')
    path, policy_pin = policy_for(plan, target)
    with retired.checkpoint_context(service, path, policy_pin):
        return service.cycle()


def preserved_state(before, after, targets):
    require(after['attempt_total'] >= before['attempt_total'], 'ATTEMPT_COUNTER_REGRESSION')
    for day, original in before['targets'].items():
        current = after['targets'].get(day)
        if day not in targets:
            require(current == original, 'OLD_TARGET_CHANGED')
        else:
            require(current is not None and current.get('attempts', 0) >= original.get('attempts', 0)
                    and current.get('failure_events_since_progress_fix', 0)
                    >= original.get('failure_events_since_progress_fix', 0), 'TARGET_COUNTER_REGRESSION')


def probe(service, plan, pin, target, slot, writer, deadline, children):
    case = Path(plan['case'])
    folder = case/'readiness'/target/f'{slot:03d}'
    if folder.exists():
        outcome = physical.read(folder/'outcome.json')
        require(outcome['state'] == 'COMPLETED' and outcome['returncode'] == 0, 'READINESS_FAILED')
        result = physical.read(folder/'result.json')
        require(result['target_day'] == target and result['plan_sha256'] == pin, 'READINESS_IDENTITY')
        return result
    folder.mkdir(parents=True)
    argv = [sys.executable, '-B', '-m', 'scripts.step_daily_sync_20261114',
            '--plan', str(case/'plan.json'), '--plan-sha256', pin, '--phase', 'READINESS',
            '--service-root', plan['service_root'], '--target-day', target,
            '--attempt-id', 'readiness-'+target+'-'+str(slot), '--result', str(folder/'result.json'),
            '--batch-size', '20', '--probe-slot', str(slot)]
    began = time.monotonic()
    with (folder/'output.log').open('xb') as stream:
        process = native.subprocess.Popen(argv, cwd=case/'source',
            env={**os.environ, 'PYTHONPATH': str(case/'source/src'), 'LIVE_TRADING_ENABLED': 'false'},
            pass_fds=(writer.fileno(),), start_new_session=True, stdout=stream, stderr=stream)
        state = 'COMPLETED'
        try:
            while process.poll() is None:
                service.health('WAITING', target=target, child_pid=process.pid)
                if time.monotonic()-began >= 60 or now() >= deadline or service.stop.is_set():
                    state = 'TIMEOUT_OR_STOP'
                    break
                service.stop.wait(1)
        finally:
            if process.poll() is None:
                native.terminate_child(process)
            physical.create(folder/'outcome.json', {'state': state, 'returncode': process.returncode,
                'elapsed_seconds': time.monotonic()-began, 'observed_at': now().isoformat(),
                'live_group': physical.live_process_group(process.pid)})
    require(state == 'COMPLETED' and process.returncode == 0
            and not physical.live_process_group(process.pid), 'READINESS_FAILED')
    result = physical.read(folder/'result.json')
    require(result['target_day'] == target and result['plan_sha256'] == pin, 'READINESS_IDENTITY')
    return result


def run(plan, pin, journal):
    case, root, runtime = (Path(plan[key]) for key in ('case', 'service_root', 'runtime_root'))
    guards(plan)
    quiet_predecessor(plan)
    compare(plan['initial_data_pins'])
    config = native.load_config(root/'config.json')
    state, current = physical.read(root/'schedule/state.json'), physical.read(root/'public/current.json')
    opened = now()
    validate_state(plan, state, current, config, opened)
    deadline = min(datetime.fromisoformat(plan['absolute_deadline']),
                   opened+timedelta(seconds=plan['maximum_runtime_seconds']))
    require(deadline > natural.cutoff(plan['future_days'][-1])+timedelta(hours=6), 'DEADLINE_CAPACITY')
    journal.deadline_at = deadline.isoformat()
    fence_path = root/'schedule/exclusive-data-owner'
    fence = {'owner': physical.identity(), 'plan_sha256': pin, 'case': str(case),
             'instance': plan['instance'], 'automatic_stale_eviction': False}
    fence_path.mkdir(mode=0o700)
    physical.create(fence_path/'owner.json', fence)
    service = None
    children = []
    handlers = {}
    try:
        with ExitStack() as stack:
            operator = stack.enter_context(native.writer_lease(runtime/LOCKS[1]))
            writer = stack.enter_context(native.writer_lease(runtime/LOCKS[0]))
            physical.checked_lease(operator, runtime/LOCKS[1])
            physical.checked_lease(writer, runtime/LOCKS[0])
            with native.writer_lease(runtime/LOCKS[2]) as vendor:
                physical.checked_lease(vendor, runtime/LOCKS[2])
                compare(plan['initial_data_pins'])
            budget_path = Path(plan['predecessor']['case'])/'vendor-budget.json'
            budget = wire.carried_budget(budget_path.read_bytes(), plan['predecessor']['budget_sha256'], pin,
                                        expected_prior_plan_sha=plan['predecessor']['plan_sha256'])
            physical.create(case/'vendor-budget.json', budget)
            physical.create(case/'window.json', {'opened_at': opened.isoformat(),
                'deadline_at': deadline.isoformat(), 'plan_sha256': pin,
                'maximum_runtime_seconds': plan['maximum_runtime_seconds'], 'owner': physical.identity()})
            physical.create(case/'initial-state.json', state)
            physical.create(case/'owner-admitted.json', {'plan_sha256': pin, 'owner': physical.identity(),
                'instance': plan['instance'], 'authority': plan['authority'],
                'predecessor_plan_sha256': plan['predecessor']['plan_sha256'],
                'prior_budget_sha256': plan['predecessor']['budget_sha256'], 'counters_reset': False})
            journal.admitted = True
            service = native.Service(root, runtime, config, lease=writer)
            for signum in (signal.SIGTERM, signal.SIGINT):
                handlers[signum] = signal.signal(signum, lambda *_: service.stop.set())
            began = time.monotonic()
            with commands(service, plan, pin, children):
                while not service.stop.is_set():
                    guards(plan)
                    preserved_state(state, service.state, plan['target_days'])
                    for handle, name in ((writer, LOCKS[0]), (operator, LOCKS[1])):
                        physical.checked_lease(handle, runtime/name)
                    require(physical.read(fence_path/'owner.json') == fence, 'FENCE_CHANGED')
                    observe_triggers(service, plan, pin)
                    remaining = min((deadline-now()).total_seconds(),
                                    plan['maximum_runtime_seconds']-(time.monotonic()-began))
                    journal.current_data_end = service.current['data_end']
                    if service.current['data_end'] == plan['future_days'][-1]:
                        journal.state = 'TWO_REAL_FUTURE_SESSIONS_QUALIFIED_PUBLISHED'
                        break
                    require(not physical.read(case/'vendor-budget.json')['stopped'], 'BUDGET_STOPPED')
                    target = native.next_missing(service.calendar, service.current['data_end'], service.now())
                    if target is None:
                        require(remaining > 30, 'DEADLINE_EXPIRED')
                        service.health('WAITING')
                        service.stop.wait(min(10, remaining-30))
                        continue
                    require(target in plan['target_days'], 'TARGET_SCOPE')
                    record = service.state['targets'].get(target, {})
                    require(not record.get('blocked'), 'BLOCKED')
                    needed = 3600 if record.get('phase') == 'AUDIT' else 600
                    require(remaining > needed+30, 'INSUFFICIENT_PHASE_TIME')
                    ready = case/'readiness'/target/'accepted.json'
                    if not ready.exists():
                        slot = natural.readiness_slot(plan, target, now(), opened)
                        require(slot is not None, 'READINESS_NOT_DUE')
                        result = probe(service, plan, pin, target, slot, writer, deadline, children)
                        if result['state'] == 'FRESH_TARGET_DAY_SOURCE_READY':
                            physical.create(ready, {'plan_sha256': pin, 'target_day': target,
                                'probe_result': str(case/'readiness'/target/f'{slot:03d}'/'result.json'),
                                'source_sha256': result['source_sha256']})
                        else:
                            require(result['state'] == 'COMPLETE_EMPTY_NOT_READY' and slot < 3,
                                    'SOURCE_NOT_READY_WITHIN_BOUND')
                            service.health('WAITING', target=target)
                            service.stop.wait(10)
                            continue
                    health = checkpoint_cycle(service, plan, pin)
                    physical.create(case/'cycles'/(str(service.state['attempt_total'])+'-'+physical.uuid4().hex+'.json'),
                                    {'health': health, 'current': service.current, 'observed_at': now().isoformat(),
                                     'plan_sha256': pin})
                    require(health['state'] != 'BLOCKED', 'BLOCKED')
                    service.stop.wait(1 if health['state'] == 'RUNNING' else 10)
            if service.stop.is_set():
                journal.state = 'SYNC_STOP_REQUESTED'
            require(service.state['active_attempt'] is None, 'ACTIVE_OUTCOME')
            service.health('STOPPED')
            journal.current_data_end = service.current['data_end']
    finally:
        if service:
            service.stop.set()
            journal.current_data_end = service.current['data_end']
        for child in children:
            if child.poll() is None:
                native.terminate_child(child)
        groups = {str(child.pid): physical.live_process_group(child.pid) for child in children}
        leases = {name: sorted(physical.locks(runtime/name)) for name in LOCKS}
        active = physical.read(root/'schedule/state.json')['active_attempt']
        quiet = not any(groups.values()) and not any(leases.values()) and active is None \
            and not (root/'schedule/publication.json').exists()
        physical.create(case/'physical-cleanup.json', {'quiet': quiet, 'groups': groups, 'leases': leases,
                        'active_attempt': active, 'observed_at': now().isoformat()})
        if quiet:
            require(physical.read(fence_path/'owner.json') == fence, 'FENCE_CHANGED')
            physical.create(fence_path/'released.json', {'owner': physical.identity(), 'observed_at': now().isoformat()})
            fence_path.rename(case/'released-fence')
            physical.sync_directory(fence_path.parent)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args(argv)
    with physical.owner_journal(args.plan.resolve().parent) as journal:
        journal.plan_sha256 = args.plan_sha256
        previous_alarm = None
        try:
            plan = load(args.plan, args.plan_sha256)
            deadline_seconds = min(plan['maximum_runtime_seconds'],
                (datetime.fromisoformat(plan['absolute_deadline'])-now()).total_seconds())
            require(deadline_seconds > 0, 'DEADLINE_EXPIRED')
            def expired(*_):
                raise ValueError('SYNC_HARD_DEADLINE')
            previous_alarm = signal.signal(signal.SIGALRM, expired)
            signal.setitimer(signal.ITIMER_REAL, deadline_seconds)
            run(plan, args.plan_sha256, journal)
        except BaseException as error:
            code = error.args[0] if isinstance(error, ValueError) and error.args else ''
            if not isinstance(code, str) or re.fullmatch(r'(SYNC|WIRE)_[A-Z_]{1,90}', code) is None:
                code = 'SYNC_OPERATION_FAILED'
            physical.create(args.plan.parent/'stop-reason.json', {'code': code,
                'error_type': type(error).__name__, 'observed_at': now().isoformat()})
            raise
        finally:
            if previous_alarm is not None:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous_alarm)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            raise
        print('{"state":"DATA_SYNC_STOPPED_SEE_STATIC_RECEIPTS"}', flush=True)
        raise SystemExit(2) from None
