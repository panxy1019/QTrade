"""Initialize, freeze, settle and inspect the independent daily P3 PAPER account."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.personal_p3_paper import (
    amend_unstarted_data_policy,
    freeze_intent,
    initialize,
    make_execution_contract,
    settle_request,
    status,
)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    initial = commands.add_parser("init")
    initial.add_argument("--calendar", type=Path, required=True)
    initial.add_argument("--signal", type=Path, required=True)
    initial.add_argument("--contract", type=Path, required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--signal", type=Path, required=True)
    settle = commands.add_parser("settle")
    settle.add_argument("--request", type=Path, required=True)
    commands.add_parser("status")
    commands.add_parser("amend-data-policy")
    args = parser.parse_args()
    if args.command == "init":
        result = initialize(
            args.root,
            calendar=read(args.calendar),
            signal=read(args.signal),
            execution_contract=make_execution_contract(read(args.contract)),
        )
    elif args.command == "freeze":
        intent = freeze_intent(args.root, read(args.signal))
        result = {
            "intent_id": intent["intent_id"],
            "execution_session": intent["execution_session"],
            "nominal_execution_session": intent["nominal_execution_session"],
            "frozen_at": intent["frozen_at"],
            "reschedule_reason": intent["reschedule_reason"],
            "status": status(args.root),
        }
    elif args.command == "settle":
        result = settle_request(args.root, read(args.request))
    elif args.command == "amend-data-policy":
        result = amend_unstarted_data_policy(args.root)
    else:
        result = status(args.root)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
