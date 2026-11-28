"""Plan/run isolated historical native rolling; no production lifecycle controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    from qtrade.research.qlib_core.contract import read_json, write_once
    from qtrade.research.qlib_core.lifecycle import (
        execute_historical_plan,
        rolling_plan,
        verify_historical_lifecycle,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--preparation-root", type=Path, required=True)
    plan.add_argument("--spec", type=Path, required=True)
    plan.add_argument("--step", type=int, default=64)
    plan.add_argument("--max-windows", type=int, default=2)
    plan.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output-root", type=Path, required=True)
    run.add_argument("--source-revision", required=True)
    run.add_argument("--prior-component-evidence", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "plan":
        result = rolling_plan(
            args.preparation_root,
            read_json(args.spec),
            step=args.step,
            max_windows=args.max_windows,
        )
        write_once(args.output, result)
    elif args.action == "run":
        result = execute_historical_plan(
            args.plan,
            args.output_root,
            args.source_revision,
            prior_component_evidence=args.prior_component_evidence,
        )
    else:
        result = verify_historical_lifecycle(args.output_root)
    print(
        json.dumps(
            {key: result[key] for key in ("state", "plan_id", "classification") if key in result}
        )
    )


if __name__ == "__main__":
    main()
