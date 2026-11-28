"""Run one fixed initial half-ETF continuous P3 reference from accepted P1 inputs."""

import argparse
import json
from pathlib import Path

from qtrade.research.personal_p3_benchmark import run_benchmark
from qtrade.research.qlib_core.contract import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent-contract", "source", "policy", "official-source-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start", default="2025-01-02")
    parser.add_argument("--end", default="2026-10-29")
    args = parser.parse_args()
    result = run_benchmark(parent_contract=read_json(args.parent_contract), source_path=args.source,
                           policy_path=args.policy, official_source_root=args.official_source_root,
                           start=args.start, end=args.end, output=args.output)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
