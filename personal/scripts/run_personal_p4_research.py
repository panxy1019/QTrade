"""Plan, execute and inspect the two approved offline P4 factor accounts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.personal_p4_research import analyze_saved, plan_research, run_research


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--source", type=Path, required=True)
    plan.add_argument("--qpy", type=Path, required=True)
    plan.add_argument("--features-path", type=Path, required=True)
    plan.add_argument("--reference-root", type=Path, required=True)
    plan.add_argument("--actions-descriptor", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--parallel", type=int, choices=(1, 2), default=1)
    run = sub.add_parser("run")
    run.add_argument("--plan", type=Path, required=True)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--portfolio-root", type=Path, required=True)
    analyze.add_argument("--prediction-path", type=Path, required=True)
    analyze.add_argument("--labels-path", type=Path, required=True)
    analyze.add_argument("--preparation-root", type=Path)
    analyze.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = vars(args).copy()
    values.pop("command")
    if args.command == "plan":
        result = plan_research(**values)
        receipt = dict(state="PLANNED", output=result["output"], coverage=result["coverage"],
                       new_base_economic_paths=result["new_base_economic_paths"])
    elif args.command == "run":
        result = run_research(args.plan)
        receipt = dict(state=result["state"], actual_fit_count=result["actual_fit_count"],
                       stress_selection=result["stress_selection"],
                       failed_paths=result["failed_paths"])
    else:
        result = analyze_saved(**values)
        receipt = dict(state=result["state"], diagnostic_rows=result["diagnostic_rows"],
                       cash=result["cash"])
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
