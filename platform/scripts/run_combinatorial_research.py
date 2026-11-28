"""Independent real Qlib combination run, immutable result verification or no-fit child."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    from qtrade.research.combinatorial_execution import execute_job, restore_probe, verify_result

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
    else:
        result = verify_result(args.run_root)
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("run_id", "state", "model_id", "fresh_process")
                if key in result
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
