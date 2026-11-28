"""Independent sync acceptance with source readiness, base chain and group checks."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path

from scripts import audit_daily_sync_20261114 as baseline
from scripts import run_daily_sync_20261114 as entry
from qtrade.research import dynamic_pool as pool


def read(path, captured):
    path = Path(path)
    value = entry.physical.read(path)
    captured[str(path)] = entry.physical.sha(path)
    return value


def check_window(plan, pin, window):
    opened = datetime.fromisoformat(window['opened_at'])
    deadline = datetime.fromisoformat(window['deadline_at'])
    entry.require(opened.tzinfo is not None and deadline.tzinfo is not None
        and window['plan_sha256'] == pin
        and window['maximum_runtime_seconds'] == plan['maximum_runtime_seconds']
        and opened < datetime.fromisoformat(plan['start_not_after'])
        and deadline == min(datetime.fromisoformat(plan['absolute_deadline']),
                            opened+timedelta(seconds=plan['maximum_runtime_seconds']))
        and all(day > opened.astimezone(entry.natural.ZONE).date().isoformat()
                for day in plan['future_days']), 'AUDIT_WINDOW_SCOPE')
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
        and 0 <= outcome['elapsed_seconds'] <= 65 and outcome['live_group'] == [], 'AUDIT_READINESS_OUTCOME')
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
    entry.require(opened <= started <= observed <= ended < deadline, 'AUDIT_READINESS_CLOCK')
    if day in plan['future_days']:
        entry.require(started >= entry.natural.cutoff(day), 'AUDIT_READINESS_FUTURE')


def check_base(plan, day, captured):
    root = Path(plan['service_root'])
    previous = plan['initial_data_end'] if day == plan['target_days'][0] \
        else plan['target_days'][plan['target_days'].index(day)-1]
    extension = read(root/'versions'/day/'extension-plan.json', captured)
    base = root/'versions'/previous
    entry.require(extension['base_root'] == str(base) and extension['base_end'] == previous,
                  'AUDIT_BASE_CHAIN')
    for name in ('contract.json', 'manifest.json', 'quality-acceptance.json'):
        entry.require(entry.physical.sha(base/name) == extension['base_pins'][name]['sha256'],
                      'AUDIT_BASE_PIN')
        captured[str(base/name)] = extension['base_pins'][name]['sha256']


def child_groups(plan):
    result = {}
    for path in (Path(plan['case'])/'children').glob('*.json'):
        record = entry.physical.read(path)
        entry.require(record['new_process_group'] is True, 'AUDIT_CHILD_GROUP_IDENTITY')
        result[str(record['leader_pid'])] = entry.physical.live_process_group(record['leader_pid'])
    return result


def collect(plan, pin):
    entry.guards(plan)
    before = baseline.facts(plan)
    groups_before = child_groups(plan)
    captured = {}
    window = read(Path(plan['case'])/'window.json', captured)
    opened, deadline = check_window(plan, pin, window)
    case = Path(plan['case'])
    started = read(case/'owner-started.json', captured)
    admitted = read(case/'owner-admitted.json', captured)
    identity = {key: started['owner'][key] for key in ('pid', 'start')}
    entry.require(all(all(document['owner'][key] == value for key, value in identity.items())
                      and document['plan_sha256'] == pin for document in (window, admitted)),
                  'AUDIT_OWNER_IDENTITY')
    value = baseline.collect(plan, pin)
    for day, record in value['days'].items():
        if record['state'] == 'FULL_QA_PUBLISHED_VERIFIED':
            check_base(plan, day, captured)
            check_readiness(plan, pin, day, window, captured)
    after = baseline.facts(plan)
    groups_after = child_groups(plan)
    entry.guards(plan)
    stable = all(entry.physical.sha(Path(path)) == pin for path, pin in captured.items())
    if value['state'] == 'NATURAL_CONTINUITY_ACCEPTED':
        terminal = value['terminal']
        released = read(case/'released-fence/owner.json', captured)
        entry.require(all(document['owner'][key] == expected for document in (terminal, released)
                          for key, expected in identity.items())
            and terminal['plan_sha256'] == released['plan_sha256'] == pin
            and released['case'] == plan['case'] and released['instance'] == plan['instance'],
            'AUDIT_RELEASE_IDENTITY')
        ended = datetime.fromisoformat(terminal['ended_at'])
        entry.require(opened < ended <= deadline+timedelta(seconds=30)
            and terminal['automatic_restart'] is terminal['paper_authority']
            is terminal['live_trading_enabled'] is False, 'AUDIT_TERMINAL_SCOPE')
        stable = stable and all(entry.physical.sha(Path(path)) == digest for path, digest in captured.items())
        entry.require(before == after and not before['owner_alive']
            and not any(groups_before.values()) and groups_before == groups_after and stable,
            'AUDIT_COMPLETE_PHYSICAL_STABILITY')
    return {**value, 'auditor_version': 2, 'source_readiness_and_base_chain_verified': [
                day for day, record in value['days'].items() if record['state'] == 'FULL_QA_PUBLISHED_VERIFIED'],
            'additional_captured_pins': captured, 'additional_bytes_stable': stable,
            'all_child_groups_before': groups_before, 'all_child_groups_after': groups_after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    plan = entry.load(args.plan, args.plan_sha256)
    print(json.dumps(collect(plan, args.plan_sha256)))


if __name__ == '__main__':
    main()
