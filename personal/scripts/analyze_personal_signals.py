"""Measure fixed personal predictions without fitting or portfolio execution."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent-root", "trace-root", "preparation-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prediction-sha256", required=True)
    parser.add_argument("--minimum-pairs", type=int, default=30)
    args = parser.parse_args()
    require_live_false = os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false"
    if not require_live_false:
        raise ValueError("PERSONAL_SIGNAL_LIVE_ENV_FALSE_REQUIRED")
    root = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(root / "src"), str(root)]
    from qtrade.research.personal_signal_diagnostics import run_diagnostics

    result = run_diagnostics(
        parent_root=args.parent_root,
        trace_root=args.trace_root,
        preparation_root=args.preparation_root,
        output=args.output,
        prediction_sha256=args.prediction_sha256,
        minimum_pairs=args.minimum_pairs,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "prediction_rows",
                    "evaluated_candidate_rows",
                    "model_fit_count_this_stage",
                    "clock_evidence",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
