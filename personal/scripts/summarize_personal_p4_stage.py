"""Export a read-only P4 five, ten or twenty real-session research report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--sessions", type=int, choices=(5, 10, 20), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    from qtrade.research.personal_p4_stage_report import summarize_stage

    result = summarize_stage(args.config, args.config_sha256, args.sessions, args.output)
    print(json.dumps({key: result[key] for key in (
        "state", "target_sessions", "actual_completed_sessions", "report_sessions",
        "evaluation_asof", "report_id", "model_fit_count", "processor_fit_count",
    )}, sort_keys=True))


if __name__ == "__main__":
    main()
