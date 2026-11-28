"""Execute the independent, frozen zero-FIT ETF comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.etf_profit_comparison import run_comparison


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    result = run_comparison(args.plan.resolve())
    print(json.dumps({key: value for key, value in result.items() if key != 'cases'}))


if __name__ == '__main__':
    main()
