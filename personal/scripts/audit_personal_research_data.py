"""Read a pinned request; write one create-only personal data audit, no services."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from qtrade.research.personal.data_audit import audit_snapshot, write_report
from qtrade.research.personal.fees import require
from qtrade.research.qlib_core.contract import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "AUDIT_LIVE_DISABLED")
    report = audit_snapshot(read_json(args.request))
    write_report(args.output, report, request_path=args.request)
    print(json.dumps({k: report[k] for k in ("audit_id", "status", "parent_instruments",
                     "mainboard_stock_instruments", "audited_sessions", "gate_blockers")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
