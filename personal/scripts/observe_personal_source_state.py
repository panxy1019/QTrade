"""Capture independent source-pointer or accepted lifecycle observations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pointer = commands.add_parser("pointer")
    pointer.add_argument("--current", type=Path, required=True)
    pointer.add_argument("--previous", type=Path)
    pointer.add_argument("--output", type=Path, required=True)
    lifecycle = commands.add_parser("lifecycle")
    lifecycle.add_argument("--latest-csv", type=Path, required=True)
    lifecycle.add_argument("--lifecycle", type=Path, required=True)
    lifecycle.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from qtrade.research.personal_source_observations import observe_lifecycle, observe_pointer

    if args.command == "pointer":
        result = observe_pointer(args.current, args.output, args.previous)
    else:
        result = observe_lifecycle(args.latest_csv, args.lifecycle, args.output)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "observation_id",
                    "observed_at",
                    "transition",
                    "previous_pin",
                    "new_pin",
                    "writer_id",
                    "fixed_mainboard_members",
                    "effective_members",
                    "state_counts",
                )
                if key in result
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
