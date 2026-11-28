"""Run bounded serial research diagnostics into a unique nonproduction directory.

The input JSON has exactly request (unchanged daily-evaluator request), segments
([{name,start,end}]), and budgets. Budget fields are dependency_cells (<=1000000),
chunk_sessions, chunk_seconds, total_seconds, output_bytes, minimum_free_bytes.
For example, use 1000000, 16, 300, 20000, 8589934592, 2147483648 respectively.
Time budgets are stage-boundary checks, not hard interruption or RSS limits.
FactorRegistry and data admission SQLite are opened read-only. No worker,
production, broker, training or portfolio account is started by this command.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from qtrade.research.factor_long_evaluation import evaluate_long, verify_long_archive
from qtrade.research.factor_registry import FactorRegistry


def run(*, version_root: Path, data_database: Path, factor_database: Path,
        specification: dict[str, Any], output_root: Path, source_revision: str,
        maturity_at: datetime) -> dict[str, Any]:
    if set(specification) != {"request", "segments", "budgets"}:
        raise ValueError("FACTOR_LONG_INPUT_FIELDS_INVALID")
    manifest = evaluate_long(version_root=version_root, data_database=data_database,
        registry=FactorRegistry(factor_database, read_only=True),
        request=specification["request"], segments=specification["segments"],
        budgets=specification["budgets"], output_root=output_root,
        source_revision=source_revision, now=maturity_at)
    return {"experiment_id": manifest["experiment_id"],
            "specification_sha256": manifest["specification_sha256"],
            "manifest": str((output_root / "manifest.json").resolve()),
            "chunks": len(manifest["chunks"]), "state": manifest["state"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run", help="Create a new independent immutable experiment")
    execute.add_argument("--version-root", type=Path, required=True,
                         help="Frozen admitted READY directory, read-only")
    execute.add_argument("--data-database", type=Path, required=True,
                         help="Existing data admission SQLite, mode=ro")
    execute.add_argument("--factor-database", type=Path, required=True,
                         help="Existing FactorRegistry SQLite, read_only=True")
    execute.add_argument("--specification", type=Path, required=True)
    execute.add_argument("--output-root", type=Path, required=True,
                         help="Unique NEW directory; existing/failed outputs are rejected")
    execute.add_argument("--source-revision", required=True,
                         help="Explicit 40-character Git revision label for this parent release")
    execute.add_argument("--maturity-at", required=True,
                         help="One aware nonfuture ISO time shared by every chunk")
    verify = commands.add_parser("verify", help="Independently replay one archive without writes")
    verify.add_argument("--output-root", type=Path, required=True)
    verify.add_argument("--specification-sha256", required=True)
    args = parser.parse_args()
    if args.command == "verify":
        manifest = verify_long_archive(args.output_root,
                                      specification_sha256=args.specification_sha256)
        result = {"experiment_id": manifest["experiment_id"], "state": "VERIFIED",
                  "chunks": len(manifest["chunks"])}
    else:
        result = run(version_root=args.version_root, data_database=args.data_database,
            factor_database=args.factor_database,
            specification=json.loads(args.specification.read_bytes()),
            output_root=args.output_root, source_revision=args.source_revision,
            maturity_at=datetime.fromisoformat(args.maturity_at))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
