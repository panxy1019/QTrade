"""Original DATA collection and full QA under the maintenance owner and carried meter."""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import socket
import sys

from scripts import run_daily_maintenance_20261115 as entry
from scripts import step_unified_daily_data as original
from scripts import step_natural_daily_20261109 as previous
from qtrade.research import dynamic_pool as pool
from qtrade.research import vendor_wire_budget_continuation_20261115 as wire
from qtrade.research import retired_daily_extension_20261109 as retired


def admitted(plan, pin):
    entry.guards(plan)
    case, root, runtime = (Path(plan[key]) for key in ('case', 'service_root', 'runtime_root'))
    owner = entry.physical.read(case/'owner-admitted.json')
    window = entry.physical.read(case/'window.json')
    entry.require(owner['plan_sha256'] == window['plan_sha256'] == pin
                  and datetime.fromisoformat(window['opened_at']) <= entry.now()
                  < datetime.fromisoformat(window['deadline_at']), 'CHILD_WINDOW')
    observed = entry.physical.process(owner['owner']['pid'])
    entry.require(observed and observed['start'] == owner['owner']['start']
                  and observed['state'] not in ('Z', 'X') and os.getppid() == observed['pid'], 'CHILD_PARENT')
    fence = entry.physical.read(root/'schedule/exclusive-data-owner/owner.json')
    entry.require(fence['owner'] == owner['owner'] and fence['plan_sha256'] == pin, 'CHILD_FENCE')
    for name in entry.LOCKS[:2]:
        entry.require(entry.physical.locks(runtime/name) == {observed['pid']}, 'CHILD_LEASE')
    expected = (runtime/entry.LOCKS[0]).stat()
    inherited = False
    for fd in Path('/proc/self/fd').iterdir():
        try:
            stat = fd.stat()
            inherited |= (stat.st_dev, stat.st_ino) == (expected.st_dev, expected.st_ino)
        except FileNotFoundError:
            pass
    entry.require(inherited, 'CHILD_INHERITED_WRITER')
    return case, root, runtime


def validate_request(args, plan, pin):
    case, root, runtime = admitted(plan, pin)
    entry.require(args.service_root == root and args.target_day in plan['target_days']
                  and args.batch_size == 20, 'CHILD_SCOPE')
    trigger = entry.physical.read(case/'triggers'/(args.target_day+'.json'))
    entry.require(trigger['passed'] is True and trigger['plan_sha256'] == pin
                  and trigger['target_day'] == args.target_day, 'CHILD_TRIGGER')
    if args.phase == 'READINESS':
        entry.require(type(args.probe_slot) is int and 0 <= args.probe_slot <= 3, 'PROBE_SLOT')
        folder = case/'readiness'/args.target_day/f'{args.probe_slot:03d}'
    else:
        state = entry.physical.read(root/'schedule/state.json')
        active = state['active_attempt']
        entry.require(active and active['attempt_id'] == args.attempt_id
                      and active['target_day'] == args.target_day and active['phase'] == args.phase,
                      'CHILD_ACTIVE_ATTEMPT')
        request_path = root/'attempts'/args.attempt_id/'request.json'
        entry.require(entry.physical.read(request_path) == active, 'CHILD_REQUEST')
        folder = request_path.parent
    entry.require(args.result == folder/'result.json' and folder.is_dir()
                  and not args.result.exists(), 'CHILD_RESULT_PATH')
    return case, root, runtime, folder


def run(args, plan, pin):
    case, root, runtime, folder = validate_request(args, plan, pin)
    policy, policy_pin = entry.policy_for(plan, args.target_day)
    version = root/'versions'/args.target_day
    if args.phase == 'AUDIT':
        from scripts import audit_unified_daily_data as audit
        previous.attach_policy(version, policy, policy_pin)
        manifest = pool.read_json(version/'manifest.json')
        entry.require(manifest['files']['retired-history-forward-policy.json'] == retired.daily.pin(policy),
                      'AUDIT_POLICY_BINDING')
        pool.write_json(folder/'retired-provenance-supplement.json',
                        retired.verify_version(version, policy, policy_pin))
        return audit.audit_version(root, args.target_day, args.attempt_id)

    def lease_and_window():
        # This check runs before each send; the expensive full source guard ran at admission.
        window = entry.physical.read(case/'window.json')
        entry.require(entry.now() < datetime.fromisoformat(window['deadline_at']), 'SEND_DEADLINE')
        owner = entry.physical.read(case/'owner-admitted.json')['owner']
        observed = entry.physical.process(owner['pid'])
        entry.require(observed and observed['start'] == owner['start'] and observed['state'] not in ('Z', 'X'),
                      'SEND_OWNER')
        for name in entry.LOCKS[:2]:
            entry.require(entry.physical.locks(runtime/name) == {owner['pid']}, 'SEND_WRITER')
        vendor_owners = entry.physical.locks(runtime/entry.LOCKS[2])
        metering = getattr(transport.send_msg, '_qtrade_wire_meter', False)
        entry.require(vendor_owners == {os.getpid()} or not metering and not vendor_owners, 'SEND_VENDOR')
        fence = entry.physical.read(root/'schedule/exclusive-data-owner/owner.json')
        entry.require(fence['plan_sha256'] == pin and fence['owner'] == owner, 'SEND_FENCE')

    # WireBudget checks the SDK bytes before sending. It preserves the previous conservative debt.
    def sdk_source():
        entry.compare(plan['sdk_pins'])

    budget = wire.ContinuationWireBudget(case/'vendor-budget.json', pin,
        plan['predecessor']['budget_sha256'], lease_and_window, sdk_source,
        total_limit=plan['total_limit'])
    socket.setdefaulttimeout(30)
    sdk = importlib.import_module('baostock')
    transport = importlib.import_module('baostock.util.socketutil')
    with budget.vendor_context(sdk, transport):
        if args.phase == 'READINESS':
            from scripts.collect_dynamic_pool import capture_partitioned
            from scripts.extend_dynamic_pool import data_vendor_session
            query = {'code': 'sh.600000', 'fields': pool.FIELDS, 'start_date': args.target_day,
                     'end_date': args.target_day, 'frequency': 'd', 'adjustflag': '3'}
            with data_vendor_session(sdk, root=folder, lease_path=runtime/entry.LOCKS[2]):
                record = capture_partitioned(sdk, query, root=folder, basis='raw')
            pool.verify_fragments(folder, record)
            pool.write_json(folder/'source.json', record)
            return {'state': entry.natural.classify_readiness(record, args.target_day),
                    'target_day': args.target_day, 'slot': args.probe_slot, 'plan_sha256': pin,
                    'source_sha256': pool.file_hash(folder/'source.json'),
                    'live_trading_enabled': False, 'paper_authority': False}
        previous.attach_policy(version, policy, policy_pin)
        with retired.collector_context(version, policy, policy_pin):
            result = original.run_step(root, args.target_day, args.batch_size, args.attempt_id)
        previous.attach_policy(version, policy, policy_pin)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--phase', choices=('COLLECT', 'AUDIT', 'READINESS'), required=True)
    parser.add_argument('--service-root', type=Path, required=True)
    parser.add_argument('--target-day', required=True)
    parser.add_argument('--batch-size', type=int, default=20)
    parser.add_argument('--attempt-id', required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--probe-slot', type=int)
    args = parser.parse_args(argv)
    # Direct script invocation in READINESS must resolve the same pinned package as native -m children.
    plan = entry.load(args.plan, args.plan_sha256)
    result = run(args, plan, args.plan_sha256)
    pool.write_json(args.result, result)
    print(json.dumps({key: result[key] for key in ('state', 'status', 'target_day') if key in result}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            raise
        print(json.dumps({'state': 'DATA_SYNC_CHILD_FAILED', 'error_type': type(error).__name__}), flush=True)
        raise SystemExit(2) from None
