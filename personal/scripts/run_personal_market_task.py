"""Run one pinned observed-history C0 diagnostic, never a service or account."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ['scope','task','output']:parser.add_argument('--'+n,type=Path,required=True)
    for n in ['scope-sha256','task-sha256']:parser.add_argument('--'+n,required=True)
    args=parser.parse_args();source=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True
    sys.path[:0]=[str(source/'src'),str(source)]
    from scripts.run_personal_worker import isolate_environment,require
    from qtrade.research.qlib_core.contract import plain_path,read_json
    path=plain_path(args.scope);raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==args.scope_sha256,'MARKET_TASK_SCOPE_PIN')
    value=json.loads(raw)
    require(type(value) is dict and set(value)=={'schema_version','runtime_root','read_only_roots','protected_roots'} and
            value['schema_version']=='qtrade.personal-market-task-scope.v1','MARKET_TASK_SCOPE_FIELDS')
    isolate_environment(value,source)
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal.market_task import run_market_task
    scope=StorageScope(Path(value['runtime_root']),tuple(Path(p) for p in value['read_only_roots']),
                       tuple(Path(p) for p in value['protected_roots']))
    task=scope.input_path(args.task)
    require(hashlib.sha256(task.read_bytes()).hexdigest()==args.task_sha256,'MARKET_TASK_DOCUMENT_PIN')
    result=run_market_task(read_json(task),args.output,scope)
    require(hashlib.sha256(task.read_bytes()).hexdigest()==args.task_sha256,'MARKET_TASK_DOCUMENT_CHANGED')
    print(json.dumps({k:result[k] for k in ['task_id','personal_economic_admission','market_model_fitted_or_predicted',
                                         'market_portfolio_run','live_trading_enabled']}))


if __name__=='__main__':main()
