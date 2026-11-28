"""Bounded independent anonymous-data collection; no preparation/task execution."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import socket
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",type=Path,required=True)
    parser.add_argument("--scope-sha256",required=True)
    parser.add_argument("--proposal",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--count",type=int)
    parser.add_argument("--interval-seconds",type=float,default=0.2)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source/"src"),str(source)]
    from scripts.run_personal_worker import isolate_environment,require
    require(args.scope.is_absolute() and not any(p.is_symlink() for p in (args.scope,*args.scope.parents)),
            "PERSONAL_SOURCE_SCOPE_PATH")
    raw = args.scope.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == args.scope_sha256,"PERSONAL_SOURCE_SCOPE_PIN")
    value = json.loads(raw)
    require(set(value) == {"schema_version","runtime_root","read_only_roots","protected_roots"} and
            value["schema_version"] == "qtrade.personal-source-acquisition-scope.v1","PERSONAL_SOURCE_SCOPE_FIELDS")
    isolate_environment(value,source)
    socket.setdefaulttimeout(15)
    from qtrade.research.personal.action_sources import build_plan,collect_batch,SDK_QUERY_SHA256
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.qlib_core.contract import read_json
    from qtrade.research.data_versions import file_hash
    import inspect
    import baostock as vendor
    require(file_hash(Path(inspect.getfile(vendor.query_dividend_data))) == SDK_QUERY_SHA256,
            "PERSONAL_SOURCE_OFFICIAL_SDK_QUERY_PIN")
    scope = StorageScope(Path(value["runtime_root"]),tuple(Path(p) for p in value["read_only_roots"]),
                         tuple(Path(p) for p in value["protected_roots"]))
    plan = build_plan(read_json(scope.input_path(args.proposal)))
    count = len(plan["requests"])-args.start if args.count is None else args.count
    diagnostics = io.StringIO()
    with contextlib.redirect_stdout(diagnostics):
        login = vendor.login()
    require(login.error_code == "0","PERSONAL_SOURCE_ANONYMOUS_VENDOR_LOGIN_FAILED")
    try:
        result = collect_batch(vendor,plan,args.output,scope,start=args.start,count=count,interval_seconds=args.interval_seconds)
    finally:
        with contextlib.redirect_stdout(io.StringIO()):
            vendor.logout()
    print(json.dumps({k:result[k] for k in ("batch_id","status","expected_requests","attempted_requests",
        "complete_responses","failed_responses","research_submission_allowed")},ensure_ascii=False))


if __name__ == "__main__":
    main()
