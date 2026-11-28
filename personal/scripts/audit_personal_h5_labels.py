"""Audit fixed existing H5 label availability only, no preparation or model run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from qtrade.research.personal.data_audit import write_report
from qtrade.research.personal.fees import require
from qtrade.research.personal.label_audit import audit_h5


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-audit",type=Path,required=True)
    parser.add_argument("--base-audit-sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    require(os.environ.get("LIVE_TRADING_ENABLED","false").lower()=="false","H5_AUDIT_LIVE_DISABLED")
    result=audit_h5(args.base_audit,args.base_audit_sha256)
    write_report(args.output,result,request_path=args.base_audit)
    print(json.dumps({k:result[k] for k in ("status","audit_id","segment_counts")},ensure_ascii=False))


if __name__=="__main__":
    main()
