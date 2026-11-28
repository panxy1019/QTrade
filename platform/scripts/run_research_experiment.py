"""Run a fixed factor/Ridge or bounded native Alpha158 experiment with explicit budgets.

Selection JSON: mode (FACTOR_ONLY/RIDGE), request (existing daily evaluator input,
1-4 ordered exact factor refs), segments (train/valid/test), portfolio_segment
(valid/test), budgets {evaluation: existing six fields, model: seven fields or
null, portfolio: eight fields PER portfolio}. Every factor and optional fixed
alpha=1 Ridge uses the same complete feature panel and selected split. No search,
ACTIVE mutation or Paper start. Failed outputs are retained; choose a new output.
Existing verified parent-root can be explicitly reused without recalculation.
Selected factor refs may be an exact ordered subset; all other request scope is unchanged.
QLIB_ALPHA158_LGBM instead requires request={instruments,sessions}, no factor
parent, <=100 names/64 sessions, evaluation budget null, and its own six-field
native model budget. The close1 recipe fits only train; valid/test only predict.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from qtrade.research.factor_long_evaluation import _read_json
from qtrade.research.research_experiment import run_research_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in (
        "version-root",
        "data-database",
        "factor-database",
        "reference-definition",
        "selection",
        "output-root",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument(
        "--maturity-at",
        type=datetime.fromisoformat,
        help="Aware nonfuture ISO clock; required when creating a parent",
    )
    parser.add_argument("--parent-root", type=Path)
    parser.add_argument("--parent-specification-sha256")
    parser.add_argument("--frozen-model-root", type=Path)
    parser.add_argument("--frozen-model-specification-sha256")
    parser.add_argument("--frozen-model-manifest-sha256")
    args = parser.parse_args()
    result = run_research_experiment(
        version_root=args.version_root,
        data_database=args.data_database,
        factor_database=args.factor_database,
        reference_definition=_read_json(args.reference_definition),
        selection=_read_json(args.selection),
        output_root=args.output_root,
        source_revision=args.source_revision,
        maturity_at=args.maturity_at,
        parent_root=args.parent_root,
        parent_specification_sha256=args.parent_specification_sha256,
        command=["python", "scripts/run_research_experiment.py", *sys.argv[1:]],
        frozen_model_root=args.frozen_model_root,
        frozen_model_specification_sha256=args.frozen_model_specification_sha256,
        frozen_model_manifest_sha256=args.frozen_model_manifest_sha256,
    )
    print(
        json.dumps(
            {key: result[key] for key in ("experiment_id", "outcome")}
            | {"summary": str((args.output_root / "orchestration-summary.json").resolve())},
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
