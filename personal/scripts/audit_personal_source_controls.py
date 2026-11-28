"""Bounded full-mainboard RAW/source-control audit; no model or account run."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import sys

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope',type=Path,required=True);parser.add_argument('--scope-sha256',required=True)
    parser.add_argument('--proposal',type=Path,required=True);parser.add_argument('--proposal-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    source=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True
    sys.path[:0]=[str(source/'src'),str(source)]
    from scripts.run_personal_worker import isolate_environment,require
    require(args.scope.is_absolute() and not any(p.is_symlink() for p in (args.scope,*args.scope.parents)),
            'SOURCE_CONTROL_SCOPE_PATH')
    raw=args.scope.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==args.scope_sha256,'SOURCE_CONTROL_SCOPE_PIN')
    scope_value=json.loads(raw)
    require(type(scope_value) is dict and set(scope_value)=={'schema_version','runtime_root','read_only_roots','protected_roots'} and
            scope_value['schema_version']=='qtrade.personal-source-control-scope.v1','SOURCE_CONTROL_SCOPE_FIELDS')
    isolate_environment(scope_value,source)
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal.source_controls import FixedSourceControls
    from qtrade.research.qlib_core.contract import read_json,write_once
    scope=StorageScope(Path(scope_value['runtime_root']),tuple(Path(p) for p in scope_value['read_only_roots']),
                       tuple(Path(p) for p in scope_value['protected_roots']))
    proposal=scope.input_path(args.proposal)
    require(hashlib.sha256(proposal.read_bytes()).hexdigest()==args.proposal_sha256,'SOURCE_CONTROL_PROPOSAL_PIN')
    output=scope.destination(args.output,fresh=True)
    reader=FixedSourceControls(read_json(proposal),scope)
    report=reader.audit_raw_grid()
    require(hashlib.sha256(proposal.read_bytes()).hexdigest()==args.proposal_sha256,'SOURCE_CONTROL_PROPOSAL_CHANGED')
    write_once(output,report)
    print(json.dumps({k:report[k] for k in ['source_grid_audit_id','parent_instruments','mainboard_instruments',
        'sessions','total_instrument_sessions','market_model_fitted_or_predicted','personal_economic_admission']}))

if __name__=='__main__':main()
