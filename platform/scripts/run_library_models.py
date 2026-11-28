"""One fixed model-library attempt or independent no-fit native-state restoration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.library_models import (
    ALGORITHMS,
    restore_model,
    run_model,
    verify_model_archive,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--benchmark-root", type=Path, required=True)
    run.add_argument("--algorithm-id", choices=ALGORITHMS, required=True)
    run.add_argument("--output-root", type=Path, required=True)
    run.add_argument("--source-revision", required=True)
    run.add_argument("--expected-benchmark-id")
    for name in ("restore", "verify"):
        sub = commands.add_parser(name)
        sub.add_argument("--model-root", type=Path, required=True)
        sub.add_argument("--benchmark-root", type=Path, required=True)
        if name == "restore":
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        result = run_model(
            benchmark_root=args.benchmark_root,
            algorithm_id=args.algorithm_id,
            output_root=args.output_root,
            source_revision=args.source_revision,
            expected_benchmark_id=args.expected_benchmark_id,
        )
    elif args.command == "restore":
        result = restore_model(args.model_root, args.benchmark_root, args.output)
    else:
        result = verify_model_archive(args.model_root, benchmark_root=args.benchmark_root)
    print(
        json.dumps(
            {key: result[key] for key in ("run_id", "benchmark_id", "algorithm_id", "state")},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
