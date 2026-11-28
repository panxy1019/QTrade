"""Prepare and publish fixed P4 Alpha158 signals without training or execution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    model = commands.add_parser("model-contract")
    model.add_argument("--result", required=True, type=Path)
    model.add_argument("--feature-definition", required=True, type=Path)
    model.add_argument("--output", required=True, type=Path)
    for name in ("prepare", "generate", "prepare-bundle"):
        command = commands.add_parser(name)
        command.add_argument("--request", required=True, type=Path)
        command.add_argument("--request-sha256", required=True)
        command.add_argument("--output", required=True, type=Path)
        if name == "prepare-bundle":
            command.add_argument("--session", required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parents[1]
    for path in (root, root / "tests", root / "src"):
        sys.path.insert(0, str(path))
    from qtrade.research.personal_p4_forward import (
        archive_forward,
        model_contract,
        prepare_bundle_features,
        prepare_forward_features,
    )
    from qtrade.research.personal_source_observations import publish_once, read_pinned

    if args.command == "model-contract":
        result = model_contract(args.result, args.feature_definition)
        committed = publish_once(args.output, result)
        if committed != result:
            raise ValueError("P4_MODEL_CONTRACT_OUTPUT_CONFLICT")
    else:
        request, _ = read_pinned(args.request, args.request_sha256)
        if args.command == "prepare-bundle":
            result = prepare_bundle_features(request, args.session, args.output)
        elif args.command == "prepare":
            result = prepare_forward_features(request, args.output)
        else:
            result = archive_forward(request, args.output)
    print(json.dumps({key: result[key] for key in (
        "state", "signal_run_id", "attempt_id", "reasons", "content_hash",
        "preparation_id", "rows", "model_id", "training_id",
    ) if key in result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
