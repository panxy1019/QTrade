"""Verify immutable vendor originals and retain action terms/clock gaps."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.action_source_audit import audit_batch,audit_batches
from qtrade.research.personal.fees import require
from qtrade.research.personal.prepared_storage import StorageScope
from qtrade.research.qlib_core.contract import plain_path,read_json,write_once


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",type=Path,required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--batch-root",type=Path)
    inputs.add_argument("--source-batches",type=Path)
    parser.add_argument("--batch-id")
    parser.add_argument("--source-batches-sha256")
    parser.add_argument("--readiness",type=Path,required=True)
    parser.add_argument("--readiness-sha256",required=True)
    parser.add_argument("--tax-rate-scenario",required=True)
    parser.add_argument("--collector-source-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    require(os.environ.get("LIVE_TRADING_ENABLED","false").lower() == "false","ACTION_SOURCE_LIVE_DISABLED")
    scope_value = read_json(plain_path(args.scope))
    require(set(scope_value) == {"schema_version","runtime_root","read_only_roots","protected_roots"} and
            scope_value["schema_version"] == "qtrade.personal-source-acquisition-scope.v1","ACTION_SOURCE_SCOPE_FIELDS")
    scope = StorageScope(Path(scope_value["runtime_root"]),tuple(Path(p) for p in scope_value["read_only_roots"]),
                         tuple(Path(p) for p in scope_value["protected_roots"]))
    output = scope.destination(args.output,fresh=True)
    retained = [scope.input_path(args.readiness),scope.input_path(args.collector_source_root),args.scope.resolve()]
    readiness = {"path":str(args.readiness),"sha256":args.readiness_sha256}
    if args.source_batches is not None:
        references_path = scope.input_path(args.source_batches)
        require(args.batch_id is None and file_hash(references_path) == args.source_batches_sha256,
                "ACTION_SOURCE_BATCH_REFERENCES_PIN")
        references = json.loads(references_path.read_text(encoding="utf-8"))
        require(type(references) is list and references and all(type(r) is dict and
                set(r) == {"root","batch_id"} for r in references),"ACTION_SOURCE_REPAIR_REFERENCES")
        retained.extend([references_path,*[scope.input_path(Path(r["root"])) for r in references]])
    else:
        require(args.batch_id is not None and args.source_batches_sha256 is None,"ACTION_SOURCE_BATCH_ARGUMENTS")
        retained.append(scope.input_path(args.batch_root))
    require(all(not output.is_relative_to(path) and not path.is_relative_to(output) for path in retained),
            "ACTION_SOURCE_OUTPUT_OVERLAPS_INPUT")
    if args.source_batches is not None:
        report = audit_batches(references,readiness,scope,tax_rate_scenario=args.tax_rate_scenario,
            collector_source_root=args.collector_source_root)
        require(file_hash(references_path) == args.source_batches_sha256,"ACTION_SOURCE_INPUT_CHANGED_DURING_AUDIT")
    else:
        report = audit_batch(args.batch_root,args.batch_id,readiness,scope,
            tax_rate_scenario=args.tax_rate_scenario,collector_source_root=args.collector_source_root)
    write_once(output,report)
    print(json.dumps({k:report[k] for k in ("source_audit_id","expected_requests","valid_source_observations",
        "vendor_rows","transitions_with_vendor_row","transitions_with_supported_terms","blockers")},ensure_ascii=False))


if __name__ == "__main__":
    main()
