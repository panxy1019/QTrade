"""Execute a frozen P3 portfolio request without training or service changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.personal_p3_execution import run_portfolios
from qtrade.research.qlib_core.contract import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_portfolios(read_json(args.request), args.output)
    print(json.dumps({"state": result["state"], "result_id": result["result_id"]}))


if __name__ == "__main__":
    main()
