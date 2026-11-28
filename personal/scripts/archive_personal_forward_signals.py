"""Explicit read-only frozen-model forward publication or matured evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    publish = commands.add_parser("publish")
    publish.add_argument("--request", type=Path, required=True)
    publish.add_argument("--request-sha256", required=True)
    publish.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare-forward")
    prepare.add_argument("--request", type=Path, required=True)
    prepare.add_argument("--request-sha256", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--signal", type=Path, required=True)
    evaluate.add_argument("--labels", type=Path, required=True)
    evaluate.add_argument("--labels-sha256", required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from qtrade.research.personal_forward_signals import (
        append_evaluation,
        archive_forward,
        prepare_forward_features,
    )
    from qtrade.research.personal_source_observations import read_pinned

    if args.command in {"publish", "prepare-forward"}:
        request, _ = read_pinned(args.request, args.request_sha256)
        result = (
            archive_forward(request, args.output)
            if args.command == "publish"
            else prepare_forward_features(request, args.output)
        )
    else:
        result = append_evaluation(args.signal, args.labels, args.labels_sha256, args.output)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "state",
                    "signal_run_id",
                    "attempt_id",
                    "evaluation_id",
                    "reasons",
                    "content_hash",
                    "preparation_id",
                    "rows",
                )
                if key in result
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
