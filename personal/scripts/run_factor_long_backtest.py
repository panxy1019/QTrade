"""Run one continuous nonproduction Qlib account from an immutable long-factor archive.

All inputs are read-only. A reference strategy supplies reviewed factor/settings
only: its old evaluation/registration scope is never expanded. Budgets JSON has
score_rows, score_bytes, quote_cells, quote_bytes, max_peak_rss_bytes,
total_seconds, output_bytes, minimum_free_bytes (all positive integers).
Limits are stage-boundary checks; use an external supervisor for hard RSS/time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.factor_long_backtest import run_long_backtest, verify_long_backtest
from qtrade.research.factor_registry import FactorRegistry


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--version-root", type=Path, required=True)
    execute.add_argument("--data-database", type=Path, required=True)
    execute.add_argument("--factor-database", type=Path, required=True)
    execute.add_argument("--long-archive", type=Path, required=True)
    execute.add_argument("--long-specification-sha256", required=True)
    execute.add_argument("--reference-definition", type=Path, required=True)
    execute.add_argument("--budgets", type=Path, required=True)
    execute.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Unique NEW nonproduction directory; failed runs are never reused",
    )
    execute.add_argument("--source-revision", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--output-root", type=Path, required=True)
    verify.add_argument("--long-archive", type=Path, required=True)
    verify.add_argument("--long-specification-sha256", required=True)
    args = parser.parse_args()
    if args.command == "run":
        result = run_long_backtest(
            version_root=args.version_root,
            data_database=args.data_database,
            registry=FactorRegistry(args.factor_database, read_only=True),
            long_archive=args.long_archive,
            long_specification_sha256=args.long_specification_sha256,
            reference_definition=json.loads(args.reference_definition.read_bytes()),
            budgets=json.loads(args.budgets.read_bytes()),
            output_root=args.output_root,
            source_revision=args.source_revision,
        )
    else:
        result = verify_long_backtest(
            args.output_root,
            long_archive=args.long_archive,
            long_specification_sha256=args.long_specification_sha256,
        )
    print(
        json.dumps(
            {key: result[key] for key in ("run_id", "state", "executed_sessions")}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
