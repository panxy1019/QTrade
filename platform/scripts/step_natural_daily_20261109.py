"""Pinned children of the independently admitted finite DATA natural owner."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import socket
from datetime import datetime
from pathlib import Path

from scripts import run_natural_daily_window_20261109 as entry


def admitted(plan,pin):
    entry.guards(plan)
    entry.require(entry.old.sha(entry.CASE/"plan.json") == pin,"PLAN_PIN_CHANGED")
    window=entry.old.read(entry.CASE/"window.json")
    owner=entry.old.read(entry.CASE/"owner-admitted.json")
    entry.require(window["plan_sha256"] == owner["plan_sha256"] == pin
        and datetime.fromisoformat(window["opened_at"]) <= entry.now()
        < datetime.fromisoformat(window["deadline_at"]),"DEADLINE_EXPIRED")
    physical=entry.old.process(owner["owner"]["pid"])
    entry.require(physical and physical["start"] == owner["owner"]["start"]
        and physical["state"] not in ("Z","X") and os.getppid() == physical["pid"],"OWNER_CONFLICT")
    fence=entry.old.read(entry.FENCE/"owner.json")
    entry.require(fence["plan_sha256"] == pin and fence["owner"] == owner["owner"],"FENCE_CHANGED")
    for name in ("unified-daily.lock","unified-daily-recovery-operator.lock"):
        entry.require(entry.old.locks(entry.RUNTIME/name) == {physical["pid"]},"LEASE_CHANGED")
    expected=(entry.RUNTIME/"unified-daily.lock").stat()
    inherited=False
    for fd in Path('/proc/self/fd').iterdir():
        try:
            actual=fd.stat();inherited |= (actual.st_dev,actual.st_ino) == (expected.st_dev,expected.st_ino)
        except FileNotFoundError:pass
    entry.require(inherited,"LEASE_FD_CHANGED")
    return owner,window


def validate_request(args,plan,pin):
    owner,window=admitted(plan,pin)
    entry.require(args.service_root == entry.D and args.target_day in plan["target_days"] and args.batch_size == 20,
                  "TARGET_SCOPE")
    if args.target_day in plan["future_days"]:
        trigger=entry.old.read(entry.CASE/"triggers"/(args.target_day+'.json'))
        entry.require(trigger["plan_sha256"] == pin and trigger["passed"] and trigger["target_day"] == args.target_day,
                      "TRIGGER_REJECTED")
    if args.phase == 'READINESS':
        entry.require(type(args.probe_slot) is int and 0 <= args.probe_slot <= 3,"PROBE_SCOPE")
        folder=entry.CASE/'readiness'/args.target_day/f'{args.probe_slot:03d}'
        request=entry.old.read(folder/'request.json')
        entry.require(args.result == folder/'result.json' and args.attempt_id == f'readiness-{args.target_day}-{args.probe_slot}'
            and request['plan_sha256'] == pin and request['owner'] == owner['owner']
            and request['target_day'] == args.target_day and request['slot'] == args.probe_slot
            and request['timeout_seconds'] == 60
            and datetime.fromisoformat(window['opened_at']) <= datetime.fromisoformat(request['started_at']) <= entry.now()
            and entry.old.read(entry.D/'schedule/state.json')['active_attempt'] is None,'PROBE_SCOPE')
        # Native bounded_exec set the 60-second alarm before exec/imports. Never reset it.
        entry.old.create(folder/'started.json',{'owner':entry.old.identity(),'observed_at':entry.now().isoformat()})
        return folder
    entry.require(args.probe_slot is None and re.fullmatch(r'[a-f0-9]{32}',args.attempt_id) is not None
        and args.result == entry.D/'attempts'/args.attempt_id/'result.json','ATTEMPT_SCOPE')
    folder=args.result.parent
    request=entry.old.read(folder/'request.json')
    entry.require(request == entry.old.read(entry.D/'schedule/state.json')['active_attempt']
        and request['attempt_id'] == args.attempt_id and request['target_day'] == args.target_day
        and request['phase'] == args.phase and request['timeout_seconds'] == (3600 if args.phase == 'AUDIT' else 600),
                  'ATTEMPT_SCOPE')
    ready=entry.old.read(entry.CASE/'readiness'/args.target_day/'accepted.json')
    proof=Path(ready['probe_result'])
    entry.require(ready['plan_sha256'] == pin and ready['target_day'] == args.target_day
        and proof.parent.parent == entry.CASE/'readiness'/args.target_day
        and proof.name == 'result.json' and proof.parent.name in {f'{slot:03d}' for slot in range(4)}
        and not any(path.is_symlink() for path in (proof,*proof.parents))
        and entry.old.sha(proof) == ready['probe_result_sha256']
        and entry.old.read(proof)['state'] == 'FRESH_TARGET_DAY_SOURCE_READY','SOURCE_PREFLIGHT_BINDING')
    entry.verify_probe_result(proof.parent,args.target_day,int(proof.parent.name),pin)
    return folder


def attach_policy(root,policy,pin):
    from qtrade.research import unified_daily_data as daily
    if root.exists():
        destination=root/'retired-history-forward-policy.json'
        if destination.exists():entry.require(entry.old.sha(destination) == pin,'POLICY_CHANGED')
        else:
            entry.require(not (root/'manifest.json').exists(),'POLICY_NOT_SEALED')
            daily.copy_exact(policy,destination,daily.pin(policy))


def run(args,plan,pin):
    folder=validate_request(args,plan,pin)
    from qtrade.research import dynamic_pool as pool
    from qtrade.research import natural_daily_window_20261109 as gate
    from qtrade.research import retired_daily_extension_20261109 as retired
    from scripts import step_unified_daily_data as original

    policy=entry.CASE/'retired-policy.json';policy_pin=plan['retired_policy_sha256']
    def vendor_lease():
        entry.require(entry.old.locks(entry.RUNTIME/'baostock-session.lock') == {os.getpid()},'VENDOR_LEASE_CHANGED')
    budget=gate.VendorBudget(entry.CASE/'vendor-budget.json',pin,vendor_lease)
    root=entry.D/'versions'/args.target_day
    if args.phase == 'AUDIT':
        from scripts import audit_unified_daily_data as audit
        attach_policy(root,policy,policy_pin)
        manifest=pool.read_json(root/'manifest.json')
        entry.require(manifest['files'].get('retired-history-forward-policy.json') == retired.daily.pin(policy),
                      'POLICY_NOT_SEALED')
        supplement=retired.verify_version(root,policy,policy_pin)
        pool.write_json(folder/'retired-provenance-supplement.json',supplement)
        return audit.audit_version(entry.D,args.target_day,args.attempt_id)
    socket.setdefaulttimeout(30)
    sdk=importlib.import_module('baostock')
    with budget.vendor_context(sdk):
        if args.phase == 'READINESS':
            from scripts.collect_dynamic_pool import capture_partitioned
            from scripts.extend_dynamic_pool import data_vendor_session
            query={'code':'sh.600000','fields':pool.FIELDS,'start_date':args.target_day,
                'end_date':args.target_day,'frequency':'d','adjustflag':'3'}
            with data_vendor_session(sdk,root=folder,lease_path=entry.RUNTIME/'baostock-session.lock'):
                record=capture_partitioned(sdk,query,root=folder,basis='raw')
            pool.verify_fragments(folder,record)
            state=gate.classify_readiness(record,args.target_day)
            pool.write_json(folder/'source.json',record)
            return {'state':state,'target_day':args.target_day,'slot':args.probe_slot,'plan_sha256':pin,
                'source_sha256':pool.file_hash(folder/'source.json'),'vendor_logins':1,'vendor_queries':1,
                'historical_pit_certified':False,'paper_authority':False,'live_trading_enabled':False}
        attach_policy(root,policy,policy_pin)
        with retired.collector_context(root,policy,policy_pin):
            result=original.run_step(entry.D,args.target_day,args.batch_size,args.attempt_id)
        attach_policy(root,policy,policy_pin)
        return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--phase',choices=('COLLECT','AUDIT','READINESS'),required=True)
    parser.add_argument('--service-root',type=Path,required=True)
    parser.add_argument('--target-day',required=True)
    parser.add_argument('--batch-size',type=int,default=20)
    parser.add_argument('--attempt-id',required=True)
    parser.add_argument('--result',type=Path,required=True)
    parser.add_argument('--probe-slot',type=int)
    args=parser.parse_args(argv)
    plan=entry.load(args.plan_sha256)
    result=run(args,plan,args.plan_sha256)
    from qtrade.research import dynamic_pool as pool
    pool.write_json(args.result,result)
    print(json.dumps({k:result[k] for k in ('state','status','target_day','progress') if k in result}),flush=True)


if __name__ == '__main__':
    try:main()
    except BaseException as error:
        if isinstance(error,SystemExit) and error.code in (None,0):raise
        code=error.args[0] if isinstance(error,ValueError) and error.args else None
        if type(code) is not str or code not in entry.SAFE_CODES:code='NATURAL_CHILD_OPERATION_FAILED'
        print(json.dumps({'state':'NATURAL_CHILD_REFUSED_OR_FAILED','code':code,'error_type':type(error).__name__}),flush=True)
        raise SystemExit(2) from None
