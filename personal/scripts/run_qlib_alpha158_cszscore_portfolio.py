"""Execute the explicit CSZScore Alpha158 archive through the unchanged engine.

Uses the original signal-portfolio selection JSON and controlled PYTHONHASHSEED=0
contract. No legacy mode, model refit, ACTIVE discovery or account action.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research import execution_context
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.qlib_alpha158_cszscore import KIND as QLIB_KIND
from qtrade.research.qlib_alpha158_cszscore_portfolio import (
    run_signal_portfolio,
    verify_signal_portfolio,
)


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
    verify = commands.add_parser("verify")
    verify.add_argument("--output-root", type=Path, required=True)
    verify.add_argument("--parent-root", type=Path, required=True)
    verify.add_argument("--parent-specification-sha256", required=True)
    verify.add_argument("--model-root", type=Path)
    verify.add_argument("--model-specification-sha256")
    args = parser.parse_args()
    if args.command == "run":
        mode = "controlled"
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
        if selection["signal_kind"] != QLIB_KIND:
            raise ValueError("ALPHA158_CSZSCORE_MODEL_SIGNAL_REQUIRED")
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
