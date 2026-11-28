"""Aggregate frozen P3 runs and apply the historical validation selection rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.personal_p3_analysis import analyze_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--valid-start", default="2025-01-02")
    parser.add_argument("--valid-end", default="2025-12-31")
    args = parser.parse_args()
    runs = json.loads(args.runs.read_text(encoding="utf-8-sig"))
    result = analyze_runs(runs, args.output, valid_start=args.valid_start, valid_end=args.valid_end)
    print(
        json.dumps(
            {"analysis_id": result["analysis_id"], "selection": result["selection"]},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
