"""Native candidate and PAPER gates with accepted research or scope-only signal inputs."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    from qtrade.monitoring.data_freshness import Calendar
    from qtrade.research import candidate_forward as documents
    from qtrade.research.qlib_core import forward
    from qtrade.research.qlib_core.contract import read_json, write_once

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    candidate = commands.add_parser("freeze-candidate")
    candidate.add_argument("--run-root", type=Path, required=True)
    candidate.add_argument(
        "--scope", required=True, help="Sorted explicit SH/SZ codes, comma separated"
    )
    candidate.add_argument("--policy", type=Path, required=True)
    candidate.add_argument("--fees", type=Path, required=True)
    candidate.add_argument("--opening-cash", type=Decimal, required=True)
    candidate.add_argument("--actor", required=True)
    candidate.add_argument("--output", type=Path, required=True)
    for name in ("readiness", "score-target", "check-session"):
        command = commands.add_parser(name)
        command.add_argument("--candidate", type=Path, required=True)
        command.add_argument("--calendar", type=Path, required=True)
        if name == "check-session":
            command.add_argument("--request", type=Path, required=True)
        else:
            command.add_argument(
                "--dataset-root", type=Path, required=True,
                help="Accepted research root or independently accepted five-stock signal root",
            )
        command.add_argument("--output", type=Path, required=True)
    account = commands.add_parser("create-account")
    account.add_argument("--candidate", type=Path, required=True)
    account.add_argument("--root", type=Path, required=True)
    account.add_argument("--actor", required=True)
    for name in ("start-fresh", "freeze-target", "observe"):
        command = commands.add_parser(name)
        command.add_argument("--candidate", type=Path, required=True)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--calendar", type=Path, required=True)
        if name == "start-fresh":
            command.add_argument(
                "--dataset-root", type=Path, required=True,
                help="Accepted research root or independently accepted five-stock signal root",
            )
            command.add_argument("--actor", required=True)
        else:
            command.add_argument(
                "--reconcile-actor", help="Explicit current human reconciliation, never automatic"
            )
            if name == "freeze-target":
                command.add_argument("--target-root", type=Path, required=True)
            else:
                command.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze-candidate":
        result = forward.freeze_candidate(
            run_root=args.run_root,
            instruments=args.scope.split(","),
            policy=read_json(args.policy),
            fees=documents._fees(read_json(args.fees)),
            opening_cash=args.opening_cash,
            actor=args.actor,
            output=args.output,
        )
    elif args.command == "create-account":
        result = forward.create_new_account(
            root=args.root, candidate_path=args.candidate, actor=args.actor
        )
    elif args.command in {"start-fresh", "freeze-target", "observe"}:
        account = forward.NativeForwardAccount(args.root, args.candidate)
        try:
            calendar = Calendar(args.calendar)
            if args.command == "start-fresh":
                result = account.start_fresh(
                    actor=args.actor, dataset_root=args.dataset_root, calendar=calendar
                )
            elif args.command == "freeze-target":
                result = account.freeze_target(
                    target_root=args.target_root,
                    calendar=calendar,
                    reconcile_actor=args.reconcile_actor,
                )
            else:
                result = account.observe(
                    calendar=calendar,
                    request=read_json(args.request),
                    reconcile_actor=args.reconcile_actor,
                )
        finally:
            account.close()
    elif args.command == "score-target":
        result = forward.score_prospective_target(
            candidate_path=args.candidate,
            dataset_root=args.dataset_root,
            calendar=Calendar(args.calendar),
            output_root=args.output,
        )
    else:
        if args.command == "check-session":
            result = forward.check_observed_constraints(
                candidate_path=args.candidate,
                calendar=Calendar(args.calendar),
                request=read_json(args.request),
            )
        else:
            result = forward.admission_readiness(
                candidate_path=args.candidate,
                dataset_root=args.dataset_root,
                calendar=Calendar(args.calendar),
            )
        write_once(forward._new_root(args.output, (args.candidate,)), result)
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("state", "candidate_id", "target_ready", "reasons")
                if key in result
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
