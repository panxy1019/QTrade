"""Run or verify one controlled Qlib TrainerR task in an isolated process.

Linux reproduction (existing audited Python 3.11/Qlib 0.9.7 environment):
  LIVE_TRADING_ENABLED=false PYTHONHASHSEED=0 python -B -m scripts.run_qlib_core run \
    --dataset-root /accepted/dataset --spec /reviewed/spec.json \
    --output-root /new/create-only/run --source-revision <40-hex-git-commit>
No dependency installation or framework upgrade is performed by this entrypoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    from qtrade.research.qlib_core import execute_job, restore_probe, verify_result
    from qtrade.research.qlib_core.runner import portfolio_child

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--dataset-root", type=Path, required=True)
    run.add_argument("--spec", type=Path, required=True)
    run.add_argument("--output-root", type=Path, required=True)
    run.add_argument("--source-revision", required=True)
    run.add_argument("--frozen-model-root", type=Path)
    restore = commands.add_parser("restore")
    restore.add_argument("--run-root", type=Path, required=True)
    restore.add_argument("--proof-output", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--run-root", type=Path, required=True)
    portfolio = commands.add_parser("portfolio")
    portfolio.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        result = execute_job(
            args.dataset_root,
            json.loads(args.spec.read_bytes()),
            args.output_root,
            args.source_revision,
            args.frozen_model_root,
        )
    elif args.command == "restore":
        result = restore_probe(args.run_root, args.proof_output)
    elif args.command == "portfolio":
        result = portfolio_child(args.run_root)
    else:
        result = verify_result(args.run_root)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "run_id",
                    "state",
                    "model_id",
                    "recorder_id",
                    "fresh_process",
                )
                if key in result
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
