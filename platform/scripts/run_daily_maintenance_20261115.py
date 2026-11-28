"""Finite scheduled DATA maintenance after independently accepted predecessor closure."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta
import os
from pathlib import Path
import re
import signal
import sys
import time
from types import MethodType

from scripts import run_daily_sync_20261114 as previous
from qtrade.research import vendor_wire_budget_continuation_20261115 as wire

physical = previous.physical
native = previous.native
natural = previous.natural
retired = previous.retired
LOCKS = previous.LOCKS
NATIVE_BOUNDS = previous.NATIVE_BOUNDS
STEP_MODULE = 'scripts.step_daily_maintenance_20261115'
COMPLETED = 'ALL_SCHEDULED_SESSIONS_QUALIFIED_PUBLISHED'
require = previous.require
now = previous.now
compare = previous.compare
guards = previous.guards
policy_for = previous.policy_for
preserved_state = previous.preserved_state
checkpoint_cycle = previous.checkpoint_cycle


def load(path, pin):
    path = wire.checked_path(path)
    require(wire.is_pin(pin) and physical.sha(path) == pin, 'PLAN_PIN')
    plan = physical.read(path)
    case = Path(plan['case'])
    require(path == case/'plan.json' and case.is_absolute(), 'PLAN_PATH')
    require(plan['schema'] == 'qtrade.daily-maintenance-window.v1'
            and plan['state'] == 'FROZEN', 'PLAN_SCHEMA')
    require(plan['authority']['basis'] == 'USER_20261114_CONTINUE_AND_KEEP_DATA_SYNCHRONIZED'
            and plan['authority']['fresh_hash_approval_claimed'] is False, 'AUTHORITY')
    require(all(plan[key] is False for key in (
        'live_trading_enabled', 'paper_authority', 'rolling_enabled', 'research_fit_allowed')), 'SCOPE')
    require(bool(plan['target_days']) and plan['target_days'] == sorted(set(plan['target_days']))
            and set(plan['policies']) == set(plan['target_days']), 'TARGETS')
    require(type(plan['maximum_runtime_seconds']) is int
            and 0 < plan['maximum_runtime_seconds'] <= 7*24*3600
            and plan['daily_limit'] == wire.DAILY_LIMIT
            and wire.previous.integer(plan['total_limit']), 'BOUNDS')
    require(Path(__file__).resolve() == case/'source/scripts/run_daily_maintenance_20261115.py',
            'SOURCE_ORIGIN')
    return plan


def quiet_predecessor(plan):
    terminal = previous.quiet_predecessor(plan)
    accepted_states = ('TWO_REAL_FUTURE_SESSIONS_QUALIFIED_PUBLISHED', COMPLETED)
    require(terminal['state'] in accepted_states, 'PREDECESSOR_UNACCEPTED_TERMINAL')
    predecessor = plan['predecessor']
    audit_path = Path(predecessor['independent_audit_path'])
    require(audit_path.parent == Path(predecessor['case'])
            and str(audit_path) in predecessor['pins'], 'PREDECESSOR_AUDIT_PATH')
    audit = physical.read(audit_path)
    require(audit['plan_sha256'] == predecessor['plan_sha256']
            and audit['state'] in ('NATURAL_CONTINUITY_ACCEPTED', 'DATA_MAINTENANCE_ACCEPTED')
            and audit['captured_bytes_stable'] is audit['additional_bytes_stable'] is True
            and bool(audit['days'])
            and all(item['state'] == 'FULL_QA_PUBLISHED_VERIFIED' for item in audit['days'].values()),
            'PREDECESSOR_INDEPENDENT_AUDIT')
    return terminal


def validate_state(plan, state, current, config, observed):
    require(observed.tzinfo is not None, 'AWARE_CLOCK_REQUIRED')
    require(current['data_end'] == plan['initial_data_end']
            and current['version_id'] == plan['initial_dataset_id'], 'INITIAL_CURRENT')
    require(all(config[key] == value for key, value in NATIVE_BOUNDS.items()), 'NATIVE_BOUNDS')
    require(observed < datetime.fromisoformat(plan['start_not_after'])
            and observed < natural.cutoff(plan['target_days'][0]), 'START_EXPIRED')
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
    require(state['active_attempt'] is None, 'UNRESOLVED_STATE')
    root = Path(plan['service_root'])
    require(all(day not in state['targets'] and not (root/'versions'/day).exists()
                for day in plan['target_days']), 'TARGET_CONFLICT')
    predecessor = plan['predecessor']
    ledger = wire.read_snapshot(Path(predecessor['case'])/'vendor-budget.json',
                                predecessor['budget_sha256'])
    forecast = plan['capacity_forecast']
    require(ledger['stopped'] is False and ledger['plan_sha256'] == predecessor['plan_sha256']
            and forecast['carried_units'] == ledger['rpc_upper_bound_total']
            and type(forecast['new_wire_units']) is int and forecast['new_wire_units'] > 0
            and ledger['rpc_upper_bound_total']+forecast['new_wire_units'] <= plan['total_limit'],
            'DECLARED_CAPACITY')


def scheduled_trigger(plan, day, observed, current_end, active_attempt):
    require(day in plan['target_days'] and observed.tzinfo is not None, 'TRIGGER_SCOPE')
    scheduled = natural.cutoff(day)
    lag = (observed-scheduled).total_seconds()
    require(lag >= 0, 'TRIGGER_NOT_DUE')
    index = plan['target_days'].index(day)
    previous_day = plan['target_days'][index-1] if index else plan['initial_data_end']
    passed = lag <= 60 and current_end == previous_day and active_attempt is None
    return {'state': 'ACTUAL_SCHEDULED_1630_TRIGGER' if passed else 'SCHEDULED_TRIGGER_REJECTED',
        'target_day': day, 'scheduled_at': scheduled.isoformat(), 'observed_at': observed.isoformat(),
        'observation_lag_seconds': lag, 'prior_required_data_end': previous_day,
        'actual_current_data_end': current_end, 'prior_child_absent': active_attempt is None,
        'historical_backfill': False, 'time_acceleration': False, 'passed': passed,
        'live_trading_enabled': False, 'paper_authority': False}


def observe_triggers(service, plan, pin):
    case = Path(plan['case'])
    observed = now()
    for day in plan['target_days']:
        path = case/'triggers'/(day+'.json')
        if path.exists():
            trigger = physical.read(path)
            require(trigger['passed'] is True and trigger['plan_sha256'] == pin
                    and trigger['target_day'] == day, 'TRIGGER_REJECTED')
        elif observed >= natural.cutoff(day):
            trigger = scheduled_trigger(plan, day, observed, service.current['data_end'],
                                        service.state['active_attempt'])
            physical.create(path, {**trigger, 'plan_sha256': pin, 'owner': physical.identity()})
            require(trigger['passed'], 'TRIGGER_REJECTED')


@contextmanager
def commands(service, plan, pin, children):
    case = Path(plan['case'])
    original_child, original_health = service.child, service.health
    original_popen = native.subprocess.Popen

    def child(instance, target, phase):
        policy_for(plan, target)
        argv = [sys.executable, '-B', '-m', STEP_MODULE,
            '--plan', str(case/'plan.json'), '--plan-sha256', pin,
            '--service-root', '{service_root}', '--target-day', '{target_day}',
            '--attempt-id', '{attempt_id}', '--result', '{result_path}',
            '--batch-size', '{batch_size}']
        config = instance.config
        instance.config = {**config, 'command_argv': [*argv, '--phase', 'COLLECT'],
                           'audit_argv': [*argv, '--phase', 'AUDIT']}
        try:
            return original_child(target, phase)
        finally:
            instance.config = config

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


def probe(service, plan, pin, target, slot, writer, deadline):
    case = Path(plan['case'])
    folder = case/'readiness'/target/f'{slot:03d}'
    if folder.exists():
        outcome = physical.read(folder/'outcome.json')
        require(outcome['state'] == 'COMPLETED' and outcome['returncode'] == 0, 'READINESS_FAILED')
    else:
        folder.mkdir(parents=True)
        argv = [sys.executable, '-B', '-m', STEP_MODULE,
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
    require(deadline > natural.cutoff(plan['target_days'][-1])+timedelta(hours=6), 'DEADLINE_CAPACITY')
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
            for handle, name in ((writer, LOCKS[0]), (operator, LOCKS[1])):
                physical.checked_lease(handle, runtime/name)
            with native.writer_lease(runtime/LOCKS[2]) as vendor:
                physical.checked_lease(vendor, runtime/LOCKS[2])
                compare(plan['initial_data_pins'])
                quiet_predecessor_audit = Path(plan['predecessor']['independent_audit_path'])
                compare({str(quiet_predecessor_audit): plan['predecessor']['pins'][str(quiet_predecessor_audit)]})
            prior_path = Path(plan['predecessor']['case'])/'vendor-budget.json'
            snapshot = case/'predecessor-budget.json'
            raw = prior_path.read_bytes()
            require(physical.sha(prior_path) == plan['predecessor']['budget_sha256'], 'PRIOR_BUDGET_CHANGED')
            with snapshot.open('xb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            physical.sync_directory(case)
            budget = wire.continued_budget(snapshot, plan['predecessor']['budget_sha256'], pin,
                expected_prior_plan_sha256=plan['predecessor']['plan_sha256'], total_limit=plan['total_limit'])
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
                    if service.current['data_end'] == plan['target_days'][-1]:
                        journal.state = COMPLETED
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
                        schedule = {**plan, 'future_days': plan['target_days']}
                        slot = natural.readiness_slot(schedule, target, now(), opened)
                        require(slot is not None, 'READINESS_NOT_DUE')
                        result = probe(service, plan, pin, target, slot, writer, deadline)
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
            seconds = min(plan['maximum_runtime_seconds'],
                (datetime.fromisoformat(plan['absolute_deadline'])-now()).total_seconds())
            require(seconds > 0, 'DEADLINE_EXPIRED')
            def expired(*_):
                raise ValueError('SYNC_HARD_DEADLINE')
            previous_alarm = signal.signal(signal.SIGALRM, expired)
            signal.setitimer(signal.ITIMER_REAL, seconds)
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
        print('{"state":"DATA_MAINTENANCE_STOPPED_SEE_STATIC_RECEIPTS"}', flush=True)
        raise SystemExit(2) from None
