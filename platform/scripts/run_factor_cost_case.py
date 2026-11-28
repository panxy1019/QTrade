"""Execute/verify one predeclared nonproduction cost case, preserving old validators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.cost_sensitivity import run_case, verify_case
from qtrade.research.factor_registry import FactorRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--reference-definition", type=Path)
    parser.add_argument("--version-root", type=Path)
    parser.add_argument("--data-database", type=Path)
    parser.add_argument("--factor-database", type=Path)
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    if args.command == "verify":
        result = verify_case(args.output_root, parent_root=args.parent_root)
    else:
        if any(
            getattr(args, name) is None
            for name in (
                "selection",
                "reference_definition",
                "version_root",
                "data_database",
                "factor_database",
                "source_revision",
            )
        ):
            parser.error("run requires all input paths and source revision")
        result = run_case(
            version_root=args.version_root,
            data_database=args.data_database,
            registry=FactorRegistry(args.factor_database, read_only=True),
            parent_root=args.parent_root,
            reference_definition=json.loads(args.reference_definition.read_bytes()),
            **json.loads(args.selection.read_bytes()),
            output_root=args.output_root,
            source_revision=args.source_revision,
        )
    print(json.dumps({key: result[key] for key in ("run_id", "case_id", "executed_sessions")}))


if __name__ == "__main__":
    main()
