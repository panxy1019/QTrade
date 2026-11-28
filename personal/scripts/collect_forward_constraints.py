"""Collect bounded public EOD facts into a NEW nonproduction pilot directory.

This command never starts an account or changes a lake/provider/candidate. Use
only an explicit frozen 1-5 ordinary main-board subset. Actual same-day EOD clocks
are mandatory; there is no --now, historical replay, credential or recovery flag.
An overlay still needs same-day raw replay and recent-status receipts separately.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from qtrade.monitoring.data_freshness import Calendar
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_constraints import collect_constraints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instrument", action="append", required=True)
    parser.add_argument("--session", type=date.fromisoformat, required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--quote-source", choices=("eastmoney", "tencent"), default="eastmoney")
    parser.add_argument("--http-attempts", type=int, choices=(1, 2), default=1,
                        help="Tencent only: max two transient HTTP attempts; no collector replay")
    args = parser.parse_args()
    manifest = collect_constraints(
        instruments=args.instrument,
        session=args.session,
        calendar=Calendar(args.calendar),
        output_root=args.output_root,
        quote_source=args.quote_source,
        http_attempts=args.http_attempts,
    )
    print(
        json.dumps(
            {
                "schema_version": manifest["schema_version"],
                "manifest": str((args.output_root / "manifest.json").resolve()),
                "manifest_sha256": file_hash(args.output_root / "manifest.json"),
                "receipts": len(manifest["receipts"]),
                "account_started": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
