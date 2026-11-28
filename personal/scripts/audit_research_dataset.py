"""Independently accept a new dynamic dataset; never publishes or trades."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.research_dataset_acceptance import audit_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--minimum-instruments", type=int, default=4000)
    parser.add_argument("--wiring-only", action="store_true")
    args = parser.parse_args()
    result = audit_dataset(
        args.dataset_root,
        output_path=args.output,
        minimum_instruments=args.minimum_instruments,
        wiring_only=args.wiring_only,
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "daily_counts"},
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
