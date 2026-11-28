"""Read-only evidence checks for the finite DATA sync owner and its publications."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from scripts import run_daily_sync_20261114 as entry
from scripts import audit_natural_daily_window_20261110_v3 as full_qa
from qtrade.research import research_dataset_acceptance as acceptance
from qtrade.research import vendor_wire_budget_20261110 as wire


def facts(plan):
    case, root, runtime = (Path(plan[key]) for key in ('case', 'service_root', 'runtime_root'))
    started = entry.physical.read(case/'owner-started.json')
    identity = started['owner']
    observed = entry.physical.process(identity['pid'])
    return {'instance': entry.physical.instance_identity(), 'owner': observed,
            'owner_alive': bool(observed and observed['start'] == identity['start']
                                and observed['state'] not in ('Z', 'X')),
            'leases': {name: sorted(entry.physical.locks(runtime/name)) for name in entry.LOCKS},
            'fence_present': (root/'schedule/exclusive-data-owner').exists(),
            'released_fence_present': (case/'released-fence/owner.json').exists(),
            'active_attempt': entry.physical.read(root/'schedule/state.json')['active_attempt'],
            'publication_transaction_present': (root/'schedule/publication.json').exists()}


def audit_day(plan, pin, day):
    case, root = Path(plan['case']), Path(plan['service_root'])
    version = root/'versions'/day
    state = entry.physical.read(root/'schedule/state.json')
    target = state['targets'].get(day, {})
    if not target.get('completed_at'):
        return {'state': 'INCOMPLETE', 'target_day': day,
                'attempts': target.get('attempts'), 'checkpoint': target.get('symbol_checkpoint')}
    contract = entry.physical.read(version/'contract.json')
    quality = entry.physical.read(version/'quality-acceptance.json')
    strict_path = Path(quality['independent_audit_path'])
    entry.require(strict_path.parent.parent == root/'audit-attempts'
                  and strict_path.name == 'strict-result.json', 'AUDIT_STRICT_PATH')
    strict = entry.physical.read(strict_path)
    pins = {'contract': entry.physical.sha(version/'contract.json'),
            'manifest': entry.physical.sha(version/'manifest.json'),
            'strict': entry.physical.sha(strict_path)}
    full_qa.check_full_qa(day, contract, quality, strict, pins, {'source_pins': plan['source_files']})
    acceptance.verify_acceptance(version, entry.physical.sha(version/'quality-acceptance.json'), pins['contract'])
    policy, policy_pin = entry.policy_for(plan, day)
    entry.require(entry.physical.sha(version/'retired-history-forward-policy.json') == policy_pin, 'AUDIT_POLICY')
    cycles = []
    for path in (case/'cycles').glob('*.json'):
        record = entry.physical.read(path)
        if record['current']['data_end'] == day:
            cycles.append(record)
    entry.require(bool(cycles), 'AUDIT_PUBLICATION_CYCLE')
    cycle = min(cycles, key=lambda item: item['observed_at'])
    current = cycle['current']
    entry.require(cycle['plan_sha256'] == pin and current['version_id'] == contract['dataset_id']
                  and current['manifest_sha256'] == pins['manifest']
                  and current['acceptance_sha256'] == entry.physical.sha(version/'quality-acceptance.json'),
                  'AUDIT_PUBLICATION_BINDING')
    attempt_id = cycle['health']['last_attempt_id']
    attempt = root/'attempts'/attempt_id
    request, outcome, result = (entry.physical.read(attempt/name) for name in (
        'request.json', 'outcome.json', 'result.json'))
    expected = [sys.executable, '-B', '-m', 'scripts.step_daily_sync_20261114',
        '--plan', str(case/'plan.json'), '--plan-sha256', pin, '--service-root', str(root),
        '--target-day', day, '--attempt-id', attempt_id, '--result', str(attempt/'result.json'),
        '--batch-size', '20', '--phase', 'AUDIT']
    entry.require(request['argv'] == expected and request['phase'] == 'AUDIT'
                  and request['timeout_seconds'] == 3600
                  and outcome['status'] == 'COMPLETED' and outcome['returncode'] == 0
                  and 0 <= outcome['elapsed_monotonic_seconds'] <= 3630
                  and result['status'] == 'QUALIFIED'
                  and all(current.get(key) == value for key, value in result['current'].items())
                  and current['catalog_sha256'] == full_qa.sha(full_qa.published_catalog_bytes(result, day)),
                  'AUDIT_NATIVE_OUTCOME')
    return {'state': 'FULL_QA_PUBLISHED_VERIFIED', 'target_day': day,
            'completed_at': target['completed_at'], 'dataset_id': contract['dataset_id'],
            'rows_checked': quality['rows_checked'], 'audit_attempt_id': attempt_id}


def collect(plan, pin):
    case = Path(plan['case'])
    entry.guards(plan)
    before = facts(plan)
    watched = [case/'plan.json', case/'vendor-budget.json',
               Path(plan['service_root'])/'public/current.json',
               Path(plan['service_root'])/'public/catalog.json']
    terminal_path = case/'owner-result.json'
    if terminal_path.exists():
        watched += [terminal_path, case/'physical-cleanup.json']
    hashes = {str(path): entry.physical.sha(path) for path in watched}
    days = {day: audit_day(plan, pin, day) for day in plan['target_days']}
    ledger = entry.physical.read(case/'vendor-budget.json')
    meter = wire.WireBudget(case/'vendor-budget.json', pin,
        plan['predecessor']['budget_sha256'], lambda: None, lambda: None)
    meter._load()
    terminal = entry.physical.read(terminal_path) if terminal_path.exists() else None
    complete = bool(terminal and terminal['admitted'] is True
        and terminal['state'] == 'TWO_REAL_FUTURE_SESSIONS_QUALIFIED_PUBLISHED'
        and all(record['state'] == 'FULL_QA_PUBLISHED_VERIFIED' for record in days.values()))
    if complete:
        window = entry.physical.read(case/'window.json')
        for day in plan['future_days']:
            trigger = entry.physical.read(case/'triggers'/(day+'.json'))
            previous = plan['target_days'][plan['target_days'].index(day)-1]
            scheduled = entry.natural.cutoff(day)
            observed = datetime.fromisoformat(trigger['observed_at'])
            lag = (observed-scheduled).total_seconds()
            entry.require(trigger['passed'] is True and trigger['plan_sha256'] == pin
                and trigger['target_day'] == day and 0 <= lag <= 60
                and trigger['observation_lag_seconds'] == lag
                and trigger['prior_required_data_end'] == trigger['actual_current_data_end'] == previous
                and trigger['prior_child_absent'] is True
                and trigger['historical_backfill'] is trigger['time_acceleration'] is False
                and datetime.fromisoformat(window['opened_at']).date() < scheduled.date()
                and datetime.fromisoformat(days[previous]['completed_at']) <= observed,
                'AUDIT_REAL_TRIGGER')
        cleanup = entry.physical.read(case/'physical-cleanup.json')
        entry.require(cleanup['quiet'] is True
            and all(not entry.physical.live_process_group(int(group)) for group in cleanup['groups']),
            'AUDIT_GROUPS')
    after = facts(plan)
    entry.guards(plan)
    stable = all(entry.physical.sha(Path(path)) == digest for path, digest in hashes.items())
    if complete:
        entry.require(stable and before == after
            and before['instance'] == plan['instance'] and not before['owner_alive']
            and not any(before['leases'].values()) and not before['fence_present']
            and before['released_fence_present'] and before['active_attempt'] is None
            and not before['publication_transaction_present'], 'AUDIT_PHYSICAL_RELEASE')
    return {'state': 'NATURAL_CONTINUITY_ACCEPTED' if complete else 'NOT_READY',
            'observed_at': entry.now().isoformat(), 'plan_sha256': pin, 'days': days,
            'physical_before': before, 'physical_after': after, 'captured_bytes_stable': stable,
            'budget_total': ledger['rpc_upper_bound_total'], 'budget_stopped': ledger['stopped'],
            'terminal': terminal, 'guards': ['PASS', 'PASS'], 'FIT': 0,
            'live_trading_enabled': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    plan = entry.load(args.plan, args.plan_sha256)
    print(json.dumps(collect(plan, args.plan_sha256)))


if __name__ == '__main__':
    main()
