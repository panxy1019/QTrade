"""Export read-only Rank IC for the two frozen forward PAPER account cohorts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    from qtrade.research.personal_p4_signal_diagnostics import analyze_forward

    result = analyze_forward(args.config, args.config_sha256, args.output)
    print(json.dumps({"state": result["state"], "analysis_id": result["analysis_id"],
                      "evaluation_asof": result["evaluation_asof"], "rows": len(result["rows"]),
                      "history_files_read": len(result["history_inputs"]),
                      "model_fit_count": 0, "processor_fit_count": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
