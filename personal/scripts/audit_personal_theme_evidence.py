"""Create or verify a strict Shanghai-date readonly personal theme audit v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.theme_audit import create_theme_report, verify_theme_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    create = sub.add_parser("create", help="Write one create-only readonly report")
    create.add_argument("--request", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify", help="Reproduce a report with its external SHA256 pin")
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.operation == "create":
        report = create_theme_report(args.request, args.output)
        path = args.output
    else:
        report = verify_theme_report(args.report, args.sha256)
        path = args.report
    print(json.dumps({"operation": args.operation, "report_sha256": file_hash(path),
                      **{k: report[k] for k in ["audit_id", "status", "query_count", "session_timezone",
                          "historical_pit_certified", "personal_economic_admission", "research_submission_allowed",
                          "paper_admission", "live_trading_enabled"]}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
