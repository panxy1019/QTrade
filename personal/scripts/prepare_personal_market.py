"""Create fixed-source mainboard native9/H5 inputs; no model, account or service."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['scope','proposal','boundary-calendar','output']:parser.add_argument('--'+name,type=Path,required=True)
    for name in ['scope-sha256','proposal-sha256','boundary-sha256','source-revision']:
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args();source=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True
    sys.path[:0]=[str(source/'src'),str(source)]
    from scripts.run_personal_worker import isolate_environment,require
    from qtrade.research.qlib_core.contract import plain_path,read_json
    path=plain_path(args.scope);raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==args.scope_sha256,'MARKET_PREPARATION_SCOPE_PIN')
    value=json.loads(raw)
    require(type(value) is dict and set(value)=={'schema_version','runtime_root','read_only_roots','protected_roots'} and
            value['schema_version']=='qtrade.personal-market-preparation-scope.v1','MARKET_PREPARATION_SCOPE_FIELDS')
    isolate_environment(value,source)
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal.source_controls import FixedSourceControls
    from qtrade.research.personal.market_preparation import build_market_preparation
    scope=StorageScope(Path(value['runtime_root']),tuple(Path(p) for p in value['read_only_roots']),
                       tuple(Path(p) for p in value['protected_roots']))
    proposal=scope.input_path(args.proposal)
    require(hashlib.sha256(proposal.read_bytes()).hexdigest()==args.proposal_sha256,'MARKET_PREPARATION_PROPOSAL_PIN')
    controls=FixedSourceControls(read_json(proposal),scope)
    result=build_market_preparation(controls,args.output,scope,boundary_calendar=args.boundary_calendar,
                                    boundary_sha256=args.boundary_sha256,source_revision=args.source_revision)
    require(hashlib.sha256(proposal.read_bytes()).hexdigest()==args.proposal_sha256,'MARKET_PREPARATION_PROPOSAL_CHANGED')
    print(json.dumps({k:result[k] for k in ['market_preparation_id','dataset_id','source_controls_id',
        'physical_market_preparation_created','market_model_fitted_or_predicted','personal_economic_admission']}))


if __name__=='__main__':main()
