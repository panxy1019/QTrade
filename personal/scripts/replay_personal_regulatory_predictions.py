"""Replay one pinned regulatory parent in an isolated Qlib process; never fit."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['scope', 'reference', 'request', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ['scope-sha256', 'reference-sha256', 'request-sha256']:
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source / 'src'), str(source)]
    from scripts.run_personal_worker import isolate_environment, require
    from qtrade.research.qlib_core.contract import plain_path, read_json
    require(os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() == 'false', 'REGULATORY_REPLAY_LIVE_ENV_FALSE')
    descriptor = plain_path(args.scope)
    require(hashlib.sha256(descriptor.read_bytes()).hexdigest() == args.scope_sha256, 'REGULATORY_REPLAY_SCOPE_PIN')
    value = read_json(descriptor)
    require(set(value) == {'schema_version', 'runtime_root', 'read_only_roots', 'protected_roots'} and
            value['schema_version'] == 'qtrade.personal-regulatory-replay-scope.v1', 'REGULATORY_REPLAY_SCOPE_FIELDS')
    isolate_environment(value, source)
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal_regulatory_replay import run_regulatory_replay
    scope = StorageScope(Path(value['runtime_root']), tuple(Path(p) for p in value['read_only_roots']),
                         tuple(Path(p) for p in value['protected_roots']))
    reference, request = scope.input_path(args.reference), scope.input_path(args.request)
    for path, expected in [(reference, args.reference_sha256), (request, args.request_sha256)]:
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'REGULATORY_REPLAY_DOCUMENT_PIN')
    result = run_regulatory_replay(read_json(request), read_json(reference), args.output, scope)
    for path, expected in [(reference, args.reference_sha256), (request, args.request_sha256)]:
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'REGULATORY_REPLAY_DOCUMENT_CHANGED')
    print(json.dumps({k: result[k] for k in ['replay_id', 'parent_result_id', 'prediction_sha256', 'model_fit_count',
                                          'component_path_economic_validation_passed', 'personal_economic_admission',
                                          'market_portfolio_run', 'live_trading_enabled']}))


if __name__ == '__main__':
    main()
