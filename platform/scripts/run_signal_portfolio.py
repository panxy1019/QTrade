"""Execute a fixed factor or frozen model on one explicit feature grid/range.

Input JSON exactly: signal_kind (FACTOR_PARENT/FACTOR_RIDGE/QLIB_ALPHA158_LGBM),
factor_ref (null for model signals), common_feature_refs ([] for Alpha158),
decision_range [first,last], budgets. Alpha158 uses the same explicit model and
parent archive/root SHA and no FactorRegistry. Old paths keep their exact refs.
All source databases/artifacts are read-only; outputs must be uniquely named.
New execution requires CPython started with PYTHONHASHSEED=0. --legacy explicitly
retains v1 unrecorded-seed behavior and makes no cross-process tie parity claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research import execution_context
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.qlib_feature_model import KIND as QLIB_KIND
from qtrade.research.signal_portfolio import run_signal_portfolio, verify_signal_portfolio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    for name in (
        "version-root",
        "data-database",
        "parent-root",
        "reference-definition",
        "specification",
        "output-root",
    ):
        execute.add_argument("--" + name, type=Path, required=True)
    execute.add_argument("--factor-database", type=Path)
    execute.add_argument("--parent-specification-sha256", required=True)
    execute.add_argument("--source-revision", required=True)
    execute.add_argument("--model-root", type=Path)
    execute.add_argument("--model-specification-sha256")
    execute.add_argument("--legacy", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument("--output-root", type=Path, required=True)
    verify.add_argument("--parent-root", type=Path, required=True)
    verify.add_argument("--parent-specification-sha256", required=True)
    verify.add_argument("--model-root", type=Path)
    verify.add_argument("--model-specification-sha256")
    args = parser.parse_args()
    if args.command == "run":
        mode = "legacy" if args.legacy else "controlled"
        if execution_context.controlled(mode):
            execution_context.capture()
        selection = json.loads(args.specification.read_bytes())
        if set(selection) != {
            "signal_kind",
            "factor_ref",
            "common_feature_refs",
            "decision_range",
            "budgets",
        }:
            raise ValueError("SIGNAL_PORTFOLIO_SELECTION_FIELDS")
        if selection["signal_kind"] != QLIB_KIND and args.factor_database is None:
            raise ValueError("SIGNAL_PORTFOLIO_FACTOR_DATABASE_REQUIRED")
        result = run_signal_portfolio(
            version_root=args.version_root,
            data_database=args.data_database,
            registry=(None if selection["signal_kind"] == QLIB_KIND
                      else FactorRegistry(args.factor_database, read_only=True)),
            parent_root=args.parent_root,
            parent_specification_sha256=args.parent_specification_sha256,
            reference_definition=json.loads(args.reference_definition.read_bytes()),
            **selection,
            model_root=args.model_root,
            model_specification_sha256=args.model_specification_sha256,
            output_root=args.output_root,
            source_revision=args.source_revision,
            execution_context_mode=mode,
        )
    else:
        result = verify_signal_portfolio(
            args.output_root,
            parent_root=args.parent_root,
            parent_specification_sha256=args.parent_specification_sha256,
            model_root=args.model_root,
            model_specification_sha256=args.model_specification_sha256,
        )
    print(
        json.dumps(
            {key: result[key] for key in ("run_id", "state", "executed_sessions")}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
