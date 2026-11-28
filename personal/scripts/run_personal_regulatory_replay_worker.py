"""One isolated regulatory replay queue operation; new signing key via stdin."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['scope', 'reference', 'template', 'spool', 'runs']:
        parser.add_argument('--' + name, required=True, type=Path)
    for name in ['scope-sha256', 'reference-sha256', 'template-sha256']:
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--operation', required=True, choices=['work-once', 'status', 'cancel'])
    parser.add_argument('--job-id')
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    source = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(source / 'src'), str(source)]
    from scripts.run_personal_worker import isolate_environment, require
    from qtrade.research.qlib_core.contract import plain_path, read_json
    require(os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() == 'false', 'REGULATORY_WORKER_LIVE_ENV_FALSE')
    path = plain_path(args.scope)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == args.scope_sha256, 'REGULATORY_WORKER_SCOPE_PIN')
    value = read_json(path)
    require(set(value) == {'schema_version', 'runtime_root', 'read_only_roots', 'protected_roots'} and
            value['schema_version'] == 'qtrade.personal-regulatory-replay-scope.v1', 'REGULATORY_WORKER_SCOPE_FIELDS')
    isolate_environment(value, source)
    secret = sys.stdin.readline(4096).rstrip('\r\n')
    require(len(secret) >= 32, 'REGULATORY_WORKER_STDIN_SIGNING_KEY_REQUIRED')
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal_regulatory_replay_jobs import PersonalRegulatoryReplayQueue
    scope = StorageScope(Path(value['runtime_root']), tuple(Path(p) for p in value['read_only_roots']),
                         tuple(Path(p) for p in value['protected_roots']))
    reference, template = scope.input_path(args.reference), scope.input_path(args.template)
    for document, expected in [(reference, args.reference_sha256), (template, args.template_sha256)]:
        require(hashlib.sha256(document.read_bytes()).hexdigest() == expected, 'REGULATORY_WORKER_DOCUMENT_PIN')
    queue = PersonalRegulatoryReplayQueue(args.spool, args.runs, scope, secret, read_json(reference), read_json(template))
    if args.operation == 'work-once':
        require(args.job_id is None, 'REGULATORY_WORKER_NO_JOB_OVERRIDE')
        result = queue.worker_once()
    else:
        require(args.job_id is not None, 'REGULATORY_WORKER_JOB_REQUIRED')
        result = queue.status(args.job_id) if args.operation == 'status' else queue.cancel(args.job_id)
    for document, expected in [(reference, args.reference_sha256), (template, args.template_sha256)]:
        require(hashlib.sha256(document.read_bytes()).hexdigest() == expected, 'REGULATORY_WORKER_DOCUMENT_CHANGED')
    print(json.dumps(dict(operation=args.operation, result=result, live_trading_enabled=False)))


if __name__ == '__main__':
    main()
