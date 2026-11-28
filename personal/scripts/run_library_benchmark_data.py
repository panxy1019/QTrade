"""Explicit frozen-bundle materialization; no worker/account/registry changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research import library_benchmark as benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    for name in ("version-root", "data-database", "parent-root", "output-root"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--source-revision", required=True)
    run.add_argument("--scope", type=int, choices=(100, 200), default=100)
    chunk = sub.add_parser("chunk")
    chunk.add_argument("--root", type=Path, required=True)
    chunk.add_argument("--index", type=int, required=True)
    chunk.add_argument("--shard-index", type=int, choices=(0, 1))
    args = vars(parser.parse_args())
    command = args.pop("command")
    result = (
        benchmark.materialize_chunk(**args)
        if command == "chunk"
        else benchmark.materialize_bundle(**args)
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("benchmark_id", "eligible_rows", "candidate_rows")
                if key in result
            }
        )
    )


if __name__ == "__main__":
    main()
