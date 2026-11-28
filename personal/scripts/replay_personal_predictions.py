"""Replay sealed C0 predictions in a fresh isolated runtime; never fit a model."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['scope','replay','output']:parser.add_argument('--'+name,type=Path,required=True)
    for name in ['scope-sha256','replay-sha256']:parser.add_argument('--'+name,required=True)
    args=parser.parse_args();source=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True
    sys.path[:0]=[str(source/'src'),str(source)]
    from scripts.run_personal_worker import isolate_environment,require
    from qtrade.research.qlib_core.contract import plain_path,read_json
    descriptor=plain_path(args.scope)
    require(hashlib.sha256(descriptor.read_bytes()).hexdigest()==args.scope_sha256,'REPLAY_SCOPE_PIN')
    value=read_json(descriptor)
    require(set(value)=={'schema_version','runtime_root','read_only_roots','protected_roots'} and
            value['schema_version']=='qtrade.personal-prediction-replay-scope.v1','REPLAY_SCOPE_FIELDS')
    isolate_environment(value,source)
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal.prediction_replay import run_prediction_replay
    scope=StorageScope(Path(value['runtime_root']),tuple(Path(p) for p in value['read_only_roots']),
                       tuple(Path(p) for p in value['protected_roots']))
    path=scope.input_path(args.replay)
    require(hashlib.sha256(path.read_bytes()).hexdigest()==args.replay_sha256,'REPLAY_DOCUMENT_PIN')
    result=run_prediction_replay(read_json(path),args.output,scope)
    require(hashlib.sha256(path.read_bytes()).hexdigest()==args.replay_sha256,'REPLAY_DOCUMENT_CHANGED')
    keys=['replay_id','personal_economic_admission','model_fit_count','market_portfolio_run','live_trading_enabled']
    keys.extend(k for k in ['partial_diagnostic_only','execution_segments','omitted_execution_segments'] if k in result)
    print(json.dumps({k:result[k] for k in keys}))


if __name__=='__main__':main()
