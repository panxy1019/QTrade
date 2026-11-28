"""Generate a read-only P08 PAPER attribution and net ETF sidecar report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import uuid4

from qtrade.research.paper_profitability import build_paper_profitability


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account-root", type=Path, required=True)
    parser.add_argument("--forward-database", type=Path)
    parser.add_argument("--benchmark-observation", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, help="Independent sidecar JSON. Defaults to stdout.")
    args = parser.parse_args()
    if args.output and args.output.resolve().is_relative_to(args.account_root.resolve()):
        parser.error("--output must use an independent sidecar directory outside --account-root")
    inputs = [args.forward_database, *args.benchmark_observation]
    if args.output and any(path and path.resolve() == args.output.resolve() for path in inputs):
        parser.error("--output overlaps an input file")
    report = build_paper_profitability(
        args.account_root,
        forward_database=args.forward_database,
        benchmark_observations=args.benchmark_observation,
    )
    raw = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + "." + uuid4().hex + ".tmp")
        temporary.write_text(raw, encoding="utf-8")
        temporary.replace(args.output)
        print(
            json.dumps(
                {
                    "output": str(args.output.resolve()),
                    "state": report["state"],
                    "completed_sessions": report["completed_sessions"],
                    "benchmark_state": report["net_etf_benchmark"]["state"],
                }
            )
        )
    else:
        print(raw, end="")


if __name__ == "__main__":
    main()
