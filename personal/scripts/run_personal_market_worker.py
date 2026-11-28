"""One isolated market-diagnostic queue operation, with a stdin-only signing key."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope',type=Path,required=True)
    parser.add_argument('--scope-sha256',required=True)
    parser.add_argument('--spool',type=Path,required=True)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--operation',required=True,choices=['submit','work-once','status','cancel','result'])
    parser.add_argument('--task',type=Path)
    parser.add_argument('--task-sha256')
    parser.add_argument('--job-id')
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    source = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(source/'src'),str(source)]
    from scripts.run_personal_worker import isolate_environment,require
    require(args.scope.is_absolute() and not any(p.is_symlink() for p in (args.scope,*args.scope.parents)),
            'MARKET_WORKER_SCOPE_PATH')
    raw = args.scope.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == args.scope_sha256,'MARKET_WORKER_SCOPE_PIN')
    value = json.loads(raw)
    require(type(value) is dict and set(value) == {'schema_version','runtime_root','read_only_roots','protected_roots'} and
            value['schema_version'] == 'qtrade.personal-market-diagnostic-worker-scope.v1','MARKET_WORKER_SCOPE_FIELDS')
    isolate_environment(value,source)
    secret = sys.stdin.readline(4096).rstrip('\r\n')
    require(len(secret) >= 32,'MARKET_WORKER_STDIN_SIGNING_KEY_REQUIRED')
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal_market_jobs import PersonalMarketQueue
    scope = StorageScope(Path(value['runtime_root']),tuple(Path(p) for p in value['read_only_roots']),
                         tuple(Path(p) for p in value['protected_roots']))
    queue = PersonalMarketQueue(args.spool,args.runs,scope,secret)
    if args.operation == 'submit':
        require(args.task is not None and args.task_sha256 is not None and args.job_id is None,'MARKET_WORKER_SUBMIT_FIELDS')
        raw = scope.input_path(args.task).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == args.task_sha256,'MARKET_WORKER_TASK_PIN')
        result = queue.submit(json.loads(raw))
    elif args.operation == 'work-once':
        require(args.job_id is args.task is args.task_sha256 is None,'MARKET_WORKER_ONCE_FIELDS')
        result = queue.worker_once()
    else:
        require(args.job_id is not None and args.task is args.task_sha256 is None,'MARKET_WORKER_JOB_FIELDS')
        if args.operation == 'result':
            report = queue.result(args.job_id)
            result = {key:report[key] for key in ['job_id','task_id','source_result_id',
                'component_path_economic_validation_passed','personal_economic_admission','diagnostic_only','result_id']}
        else:
            result = queue.status(args.job_id) if args.operation == 'status' else queue.cancel(args.job_id)
    print(json.dumps(dict(operation=args.operation,result=result,live_trading_enabled=False)))


if __name__ == '__main__':
    main()
