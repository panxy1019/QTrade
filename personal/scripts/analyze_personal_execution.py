"""Attribute persisted personal execution artifacts without portfolio execution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--details", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    software = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(software / "src"), str(software)]
    from qtrade.research.personal_execution_attribution import analyze_execution

    result = analyze_execution(args.parent, args.details, args.output)
    print(
        json.dumps(
            {key: result[key] for key in ("state", "run_id", "segments")}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
