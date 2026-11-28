"""Operator-only four-group P2 experiment with isolated dependency writes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "parent-root",
        "parent-reference",
        "preparation-root",
        "readiness-basis",
        "spec",
        "output",
        "runtime",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--readiness-sha256", required=True)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument(
        "--policy",
        action="append",
        choices=("PARENT_C0", "BUFFER_ONLY", "COST_GATE_ONLY", "BUFFER_PLUS_COST"),
    )
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source / "src"), str(source)]
    from scripts.run_personal_worker import isolate_environment

    args.runtime.mkdir(exist_ok=False)
    isolate_environment(
        dict(
            runtime_root=str(args.runtime),
            read_only_roots=[
                str(args.parent_root),
                str(args.preparation_root),
                str(args.spec),
                str(args.readiness_basis),
            ],
            protected_roots=[str(source.parent.parent / "qtrade-unified-daily")],
        ),
        source,
    )
    from qtrade.research.personal_p2_execution import run_experiment

    result = run_experiment(
        parent_root=args.parent_root,
        reference_path=args.parent_reference,
        preparation_root=args.preparation_root,
        readiness_path=args.readiness_basis,
        readiness_sha256=args.readiness_sha256,
        spec_path=args.spec,
        spec_sha256=args.spec_sha256,
        output=args.output,
        selected_policy_ids=None if args.policy is None else tuple(args.policy),
    )
    print(
        json.dumps({key: result[key] for key in ("state", "result_id", "elapsed_seconds")}),
        flush=True,
    )


if __name__ == "__main__":
    main()
