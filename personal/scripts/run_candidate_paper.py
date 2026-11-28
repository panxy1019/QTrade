"""Manual local CLI for a new isolated candidate PAPER account; no daemon.

observe reuses the real raw-receipt adapter. That adapter deliberately leaves
unproven trading constraints unknown; this CLI cannot override them with JSON.
All clocks come from the process; there is no historical replay/--now option.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from qtrade.monitoring.data_freshness import Calendar
from qtrade.research.candidate_forward import (
    CandidatePaper,
    _fees,
    _write,
    candidate_from_archive,
)
from qtrade.research.experiment_comparison import ArchiveInput
from qtrade.research.topk_forward import ALLOCATION
from scripts.qlib_forward_paper_adapter import observed_session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("freeze-candidate", "init", "start-new", "freeze", "observe", "recover", "status"),
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--candidate-id")
    parser.add_argument("--actor")
    parser.add_argument(
        "--recover-actor",
        help="Explicit human recovery for this one observation; never set by a scheduler",
    )
    parser.add_argument("--research-archive", type=Path)
    parser.add_argument("--long-parent", type=Path)
    parser.add_argument("--long-specification-sha256")
    parser.add_argument(
        "--model-archive",
        type=Path,
        help="Reserved; factor-feature model forward inference is unsupported",
    )
    parser.add_argument("--name")
    parser.add_argument("--opening-cash", type=Decimal)
    parser.add_argument("--risk-degree", type=Decimal)
    parser.add_argument("--topk", type=int)
    parser.add_argument("--allocation-method", default="TOPK_EQUAL_WEIGHT_EVERY_SESSION",
                        choices=("TOPK_EQUAL_WEIGHT_EVERY_SESSION", ALLOCATION))
    parser.add_argument("--fees", type=Path)
    parser.add_argument("--source-revision")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--version-root", type=Path)
    parser.add_argument("--data-database", type=Path)
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--raw-store", type=Path)
    parser.add_argument("--batch-id", action="append", default=[])
    parser.add_argument("--previous-batch-id", action="append", default=[])
    parser.add_argument("--day", type=date.fromisoformat)
    args = parser.parse_args()
    if args.model_archive is not None:
        raise ValueError("CANDIDATE_FORWARD_UNSUPPORTED_MODEL_FORWARD")

    def needed(*names: str) -> None:
        if any(getattr(args, name) is None for name in names):
            parser.error(
                "required for this action: "
                + ", ".join("--" + name.replace("_", "-") for name in names)
            )

    if args.action == "freeze-candidate":
        needed(
            "research_archive",
            "name",
            "opening_cash",
            "risk_degree",
            "topk",
            "fees",
            "source_revision",
            "output",
        )
        candidate = candidate_from_archive(
            ArchiveInput(args.research_archive, args.long_parent, args.long_specification_sha256),
            name=args.name,
            opening_cash=args.opening_cash,
            risk_degree=args.risk_degree,
            topk=args.topk,
            source_revision=args.source_revision,
            fees=_fees(json.loads(args.fees.read_bytes())),
            allocation_method=args.allocation_method,
        )
        protected = [args.research_archive, args.long_parent]
        if any(
            path is not None and args.output.resolve().is_relative_to(path.resolve())
            for path in protected
        ):
            raise ValueError("CANDIDATE_FORWARD_OUTPUT_OVERLAPS_RESEARCH_ARCHIVE")
        _write(args.output, candidate)
        result = {"candidate_id": candidate["candidate_id"], "state": "FROZEN_NOT_STARTED"}
    elif args.action == "init":
        needed("root", "candidate", "actor")
        book = CandidatePaper.create(
            args.root, json.loads(args.candidate.read_bytes()), actor=args.actor
        )
        result = book.status()
    else:
        needed("root", "candidate_id")
        book = CandidatePaper(args.root, args.candidate_id)
        if args.action in {"start-new", "recover"}:
            needed("actor")
            if args.action == "start-new":
                book.start_new(actor=args.actor)
            else:
                book.recover(actor=args.actor)
            result = book.status()
        elif args.action == "freeze":
            needed("version_root", "data_database", "calendar")
            result = book.freeze_daily(
                version_root=args.version_root,
                data_database=args.data_database,
                calendar=Calendar(args.calendar),
            )
        elif args.action == "observe":
            needed("day", "calendar", "raw_store")
            packet = book.load_target(args.day.isoformat())
            symbols = sorted(
                set(packet["forward_target"]["weights"])
                | {s for s, _ in packet["forward_target"].get("scores", [])}
                | {
                    symbol
                    for symbol, row in book.book.bundle.ledger.account.positions.items()
                    if row.quantity
                }
            )
            # The existing raw adapter requires at least one requested instrument.
            # A cash-only no-signal day still verifies candidate-scope raw inputs.
            symbols = symbols or book.candidate["instruments"]
            try:
                market, _ = observed_session(
                    args.raw_store,
                    args.batch_id,
                    day=args.day,
                    instruments=symbols,
                    calendar=Calendar(args.calendar),
                    previous_batch_ids=args.previous_batch_id or None,
                )
            except Exception:
                book.book.bundle.report_incident("candidate observed raw input unavailable")
                raise
            if args.recover_actor:
                book.recover(actor=args.recover_actor)
            result = book.observe(market)
        else:
            result = book.status()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
