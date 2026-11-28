"""Read-only acceptance of scheduled publications, carried debt and physical release."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

from scripts import audit_daily_sync_20261114 as baseline
from scripts import audit_daily_sync_20261114_v2 as stronger
from scripts import run_daily_maintenance_20261115 as entry
from qtrade.research import vendor_wire_budget_continuation_20261115 as wire

read = stronger.read
facts = baseline.facts
check_base = stronger.check_base
child_groups = stronger.child_groups


def check_window(plan, pin, window):
    opened = datetime.fromisoformat(window['opened_at'])
    deadline = datetime.fromisoformat(window['deadline_at'])
    entry.require(opened.tzinfo is not None and deadline.tzinfo is not None
        and window['plan_sha256'] == pin
        and window['maximum_runtime_seconds'] == plan['maximum_runtime_seconds']
        and opened < datetime.fromisoformat(plan['start_not_after'])
        and opened < entry.natural.cutoff(plan['target_days'][0])
        and deadline == min(datetime.fromisoformat(plan['absolute_deadline']),
                            opened+timedelta(seconds=plan['maximum_runtime_seconds'])),
        'AUDIT_WINDOW_SCOPE')
    return opened, deadline


def check_readiness(plan, pin, day, window, captured):
    case = Path(plan['case'])
    accepted = read(case/'readiness'/day/'accepted.json', captured)
    result_path = Path(accepted['probe_result'])
    folder = result_path.parent
    entry.require(result_path.name == 'result.json' and folder.parent == case/'readiness'/day
        and folder.name in ('000', '001', '002', '003')
        and accepted['target_day'] == day and accepted['plan_sha256'] == pin, 'AUDIT_READINESS_PATH')
    result = read(result_path, captured)
    outcome = read(folder/'outcome.json', captured)
    source = read(folder/'source.json', captured)
    entry.require(result['state'] == 'FRESH_TARGET_DAY_SOURCE_READY'
        and result['target_day'] == day and result['plan_sha256'] == pin
        and result['slot'] == int(folder.name)
        and result['source_sha256'] == accepted['source_sha256'] == captured[str(folder/'source.json')]
        and result['live_trading_enabled'] is result['paper_authority'] is False,
        'AUDIT_READINESS_IDENTITY')
    entry.require(outcome['state'] == 'COMPLETED' and outcome['returncode'] == 0
        and 0 <= outcome['elapsed_seconds'] <= 65 and outcome['live_group'] == [],
        'AUDIT_READINESS_OUTCOME')
    pool = stronger.pool
    pool._source_rows(source, code='sh.600000', start=day, end=day, adjustflag='3')
    entry.require(len(source['rows']) == 1 and source['rows'][0]['date'] == day
        and pool.valid_bar(source['rows'][0]), 'AUDIT_READINESS_BAR')
    pool.verify_fragments(folder, source)
    for fragment in source['fragments']:
        captured[str(folder/fragment['path'])] = fragment['sha256']
    opened, deadline = check_window(plan, pin, window)
    started = datetime.fromisoformat(source['query_started_at'])
    observed = datetime.fromisoformat(source['observed_at'])
    ended = datetime.fromisoformat(outcome['observed_at'])
    entry.require(opened <= started <= observed <= ended < deadline
        and started >= entry.natural.cutoff(day), 'AUDIT_READINESS_CLOCK')


def audit_day(plan, pin, day, captured):
    case, root = Path(plan['case']), Path(plan['service_root'])
    version = root/'versions'/day
    state = entry.physical.read(root/'schedule/state.json')
    target = state['targets'].get(day, {})
    if not target.get('completed_at'):
        return {'state': 'INCOMPLETE', 'target_day': day,
                'attempts': target.get('attempts'), 'checkpoint': target.get('symbol_checkpoint')}
    contract = read(version/'contract.json', captured)
    quality = read(version/'quality-acceptance.json', captured)
    strict_path = Path(quality['independent_audit_path'])
    entry.require(strict_path.parent.parent == root/'audit-attempts'
                  and strict_path.name == 'strict-result.json', 'AUDIT_STRICT_PATH')
    strict = read(strict_path, captured)
    pins = {'contract': captured[str(version/'contract.json')],
            'manifest': entry.physical.sha(version/'manifest.json'),
            'strict': captured[str(strict_path)]}
    captured[str(version/'manifest.json')] = pins['manifest']
    baseline.full_qa.check_full_qa(day, contract, quality, strict, pins,
                                  {'source_pins': plan['source_files']})
    baseline.acceptance.verify_acceptance(version,
        captured[str(version/'quality-acceptance.json')], pins['contract'])
    _, policy_pin = entry.policy_for(plan, day)
    policy_path = version/'retired-history-forward-policy.json'
    entry.require(entry.physical.sha(policy_path) == policy_pin, 'AUDIT_POLICY')
    captured[str(policy_path)] = policy_pin
    cycles = []
    for path in (case/'cycles').glob('*.json'):
        record = entry.physical.read(path)
        if record['current']['data_end'] == day:
            cycles.append((path, record))
    entry.require(bool(cycles), 'AUDIT_PUBLICATION_CYCLE')
    cycle_path, _ = min(cycles, key=lambda item: item[1]['observed_at'])
    cycle = read(cycle_path, captured)
    current = cycle['current']
    entry.require(cycle['plan_sha256'] == pin and current['version_id'] == contract['dataset_id']
        and current['manifest_sha256'] == pins['manifest']
        and current['acceptance_sha256'] == captured[str(version/'quality-acceptance.json')],
        'AUDIT_PUBLICATION_BINDING')
    attempt_id = cycle['health']['last_attempt_id']
    attempt = root/'attempts'/attempt_id
    request, outcome, result = (read(attempt/name, captured) for name in (
        'request.json', 'outcome.json', 'result.json'))
    expected = [sys.executable, '-B', '-m', entry.STEP_MODULE,
        '--plan', str(case/'plan.json'), '--plan-sha256', pin, '--service-root', str(root),
        '--target-day', day, '--attempt-id', attempt_id, '--result', str(attempt/'result.json'),
        '--batch-size', '20', '--phase', 'AUDIT']
    entry.require(request['argv'] == expected and request['phase'] == 'AUDIT'
        and request['timeout_seconds'] == 3600
        and outcome['status'] == 'COMPLETED' and outcome['returncode'] == 0
        and 0 <= outcome['elapsed_monotonic_seconds'] <= 3630
        and result['status'] == 'QUALIFIED'
        and all(current.get(key) == value for key, value in result['current'].items())
        and current['catalog_sha256'] == baseline.full_qa.sha(
            baseline.full_qa.published_catalog_bytes(result, day)), 'AUDIT_NATIVE_OUTCOME')
    return {'state': 'FULL_QA_PUBLISHED_VERIFIED', 'target_day': day,
        'completed_at': target['completed_at'], 'dataset_id': contract['dataset_id'],
        'rows_checked': quality['rows_checked'], 'audit_attempt_id': attempt_id}


def check_trigger(plan, pin, day, window, captured):
    case, root = Path(plan['case']), Path(plan['service_root'])
    trigger = read(case/'triggers'/(day+'.json'), captured)
    index = plan['target_days'].index(day)
    previous = plan['target_days'][index-1] if index else plan['initial_data_end']
    state = entry.physical.read(root/'schedule/state.json')
    completed = datetime.fromisoformat(state['targets'][previous]['completed_at'])
    scheduled = entry.natural.cutoff(day)
    observed = datetime.fromisoformat(trigger['observed_at'])
    lag = (observed-scheduled).total_seconds()
    entry.require(trigger['state'] == 'ACTUAL_SCHEDULED_1630_TRIGGER'
        and trigger['passed'] is True and trigger['plan_sha256'] == pin
        and trigger['target_day'] == day and 0 <= lag <= 60
        and trigger['observation_lag_seconds'] == lag
        and datetime.fromisoformat(trigger['scheduled_at']) == scheduled
        and trigger['prior_required_data_end'] == trigger['actual_current_data_end'] == previous
        and trigger['prior_child_absent'] is True
        and trigger['historical_backfill'] is trigger['time_acceleration'] is False
        and datetime.fromisoformat(window['opened_at']) < scheduled
        and completed <= observed <= entry.now(), 'AUDIT_REAL_TRIGGER')


def collect(plan, pin):
    entry.guards(plan)
    before = facts(plan)
    groups_before = child_groups(plan)
    case = Path(plan['case'])
    captured = {}
    window = read(case/'window.json', captured)
    opened, deadline = check_window(plan, pin, window)
    entry.require(opened <= entry.now(), 'AUDIT_WINDOW_NOT_OPEN')
    started = read(case/'owner-started.json', captured)
    admitted = read(case/'owner-admitted.json', captured)
    identity = {key: started['owner'][key] for key in ('pid', 'start')}
    entry.require(all(all(document['owner'][key] == expected for key, expected in identity.items())
        and document['plan_sha256'] == pin for document in (window, admitted)), 'AUDIT_OWNER_IDENTITY')
    entry.require(admitted['instance'] == plan['instance'] and admitted['counters_reset'] is False
        and admitted['predecessor_plan_sha256'] == plan['predecessor']['plan_sha256']
        and admitted['prior_budget_sha256'] == plan['predecessor']['budget_sha256'],
        'AUDIT_ADMISSION_LINEAGE')
    root = Path(plan['service_root'])
    initial_state = read(case/'initial-state.json', captured)
    state = read(root/'schedule/state.json', captured)
    entry.preserved_state(initial_state, state, plan['target_days'])
    for path in (case/'plan.json', case/'vendor-budget.json', root/'public/current.json', root/'public/catalog.json'):
        captured[str(path)] = entry.physical.sha(path)
    meter = wire.ContinuationWireBudget(case/'vendor-budget.json', pin,
        plan['predecessor']['budget_sha256'], lambda: False, lambda: False,
        total_limit=plan['total_limit'])
    ledger = meter._load()
    captured[str(case/'predecessor-budget.json')] = plan['predecessor']['budget_sha256']
    days = {day: audit_day(plan, pin, day, captured) for day in plan['target_days']}
    for day, record in days.items():
        if record['state'] == 'FULL_QA_PUBLISHED_VERIFIED':
            check_base(plan, day, captured)
            check_readiness(plan, pin, day, window, captured)
            check_trigger(plan, pin, day, window, captured)
    terminal_path = case/'owner-result.json'
    terminal = read(terminal_path, captured) if terminal_path.exists() else None
    complete = bool(terminal and terminal['admitted'] is True and terminal['state'] == entry.COMPLETED
        and all(record['state'] == 'FULL_QA_PUBLISHED_VERIFIED' for record in days.values()))
    if complete:
        cleanup = read(case/'physical-cleanup.json', captured)
        released = read(case/'released-fence/owner.json', captured)
        entry.require(cleanup['quiet'] is True and ledger['stopped'] is False
            and all(not entry.physical.live_process_group(int(group)) for group in cleanup['groups'])
            and all(document['owner'][key] == expected for document in (terminal, released)
                    for key, expected in identity.items())
            and terminal['plan_sha256'] == released['plan_sha256'] == pin
            and released['case'] == plan['case'] and released['instance'] == plan['instance'],
            'AUDIT_RELEASE_IDENTITY')
        ended = datetime.fromisoformat(terminal['ended_at'])
        entry.require(opened < ended <= deadline+timedelta(seconds=30) and ended <= entry.now()
            and terminal['automatic_restart'] is terminal['paper_authority']
            is terminal['live_trading_enabled'] is False, 'AUDIT_TERMINAL_SCOPE')
    after = facts(plan)
    groups_after = child_groups(plan)
    entry.guards(plan)
    stable = all(entry.physical.sha(Path(path)) == digest for path, digest in captured.items())
    if complete:
        entry.require(stable and before == after and not before['owner_alive']
            and before['instance'] == plan['instance'] and not any(before['leases'].values())
            and not before['fence_present'] and before['released_fence_present']
            and before['active_attempt'] is None and not before['publication_transaction_present']
            and not any(groups_before.values()) and groups_before == groups_after,
            'AUDIT_COMPLETE_PHYSICAL_STABILITY')
    return {'state': 'DATA_MAINTENANCE_ACCEPTED' if complete else 'NOT_READY',
        'auditor_version': 1, 'observed_at': entry.now().isoformat(), 'plan_sha256': pin,
        'days': days, 'physical_before': before, 'physical_after': after,
        'captured_bytes_stable': stable, 'additional_bytes_stable': stable,
        'additional_captured_pins': captured,
        'source_readiness_and_base_chain_verified': [day for day, record in days.items()
            if record['state'] == 'FULL_QA_PUBLISHED_VERIFIED'],
        'all_child_groups_before': groups_before, 'all_child_groups_after': groups_after,
        'budget_total': ledger['rpc_upper_bound_total'], 'budget_stopped': ledger['stopped'],
        'terminal': terminal, 'guards': ['PASS', 'PASS'], 'FIT': 0, 'live_trading_enabled': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    plan = entry.load(args.plan, args.plan_sha256)
    print(json.dumps(collect(plan, args.plan_sha256)))


if __name__ == '__main__':
    main()
