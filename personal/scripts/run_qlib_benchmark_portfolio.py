"""Run/verify one explicitly frozen native-Qlib benchmark portfolio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.qlib_benchmark_portfolio import run_portfolio, verify_portfolio
from qtrade.research.qlib_benchmark_strategies import STRATEGIES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--benchmark-sha256")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--score-path", type=Path)
    parser.add_argument("--algorithm-id")
    parser.add_argument("--strategy-id", choices=STRATEGIES)
    parser.add_argument("--segment", choices=("train", "valid", "test"))
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    if args.command == "verify":
        result = verify_portfolio(args.output_root, benchmark_root=args.benchmark_root)
    else:
        if any(
            getattr(args, name) is None
            for name in ("score_path", "algorithm_id", "strategy_id", "segment", "source_revision")
        ):
            parser.error(
                "run requires score-path, algorithm-id, strategy-id, segment, source-revision"
            )
        result = run_portfolio(
            benchmark_root=args.benchmark_root,
            benchmark_sha256=args.benchmark_sha256,
            score_path=args.score_path,
            algorithm_id=args.algorithm_id,
            strategy_id=args.strategy_id,
            segment=args.segment,
            output_root=args.output_root,
            source_revision=args.source_revision,
        )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "run_id",
                    "algorithm_id",
                    "strategy_id",
                    "segment",
                    "executed_sessions",
                    "metrics",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
