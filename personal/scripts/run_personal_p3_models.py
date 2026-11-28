"""Offline personal P3 model matrix. Each train invocation fits exactly one model."""

from __future__ import annotations

import argparse
from pathlib import Path

from qtrade.research.personal_p3_training import (
    MATRIX,
    diagnose,
    freeze_config,
    prepare_features,
    print_result,
    quarterly_folds,
    train_model,
)
from qtrade.research.qlib_core.contract import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--preparation-root", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--folds-json", type=Path)
    freeze.add_argument("--quarterly-start")
    freeze.add_argument("--quarterly-end")
    freeze.add_argument("--train-start", default="2024-01-02")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--workers", type=int, default=1)
    train = commands.add_parser("train")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--features", type=Path, required=True)
    train.add_argument("--model", choices=list(MATRIX), required=True)
    train.add_argument("--fold", default="first_round")
    train.add_argument("--output", type=Path, required=True)
    diagnostic = commands.add_parser("diagnose")
    diagnostic.add_argument("--config", type=Path, required=True)
    diagnostic.add_argument("--features", type=Path, required=True)
    diagnostic.add_argument("--run", action="append", type=Path, required=True)
    diagnostic.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        folds = None
        if args.folds_json:
            folds = read_json(args.folds_json)["folds"]
        if args.quarterly_start:
            if not args.quarterly_end:
                parser.error("quarterly-end is required")
            parent = read_json(args.preparation_root / "market-preparation.json")
            folds = quarterly_folds(parent["calendar"], args.train_start,
                                    args.quarterly_start, args.quarterly_end)
        value = freeze_config(args.preparation_root, args.output, folds)
    elif args.command == "prepare":
        value = prepare_features(args.config, args.output, workers=args.workers)
    elif args.command == "train":
        value = train_model(args.config, args.features, args.model, args.fold, args.output)
    else:
        value = diagnose(args.config, args.features, args.run, args.output)
    print_result(value)


if __name__ == "__main__":
    main()
