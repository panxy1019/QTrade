"""Create a bounded M2 plan, explicitly submit one fit, or inspect real evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    from qtrade.research.data_versions import file_hash
    from qtrade.research.general_research_jobs import load_profile
    from qtrade.research.qlib_core import benchmark

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "submit", "reuse-spec", "bind-web", "check"):
        child = commands.add_parser(command)
        child.add_argument("--profile", type=Path, required=True)
        if command == "plan":
            child.add_argument("--dataset-id", default="unified-a-4422")
            child.add_argument("--nonce", required=True)
            child.add_argument("--output", type=Path, required=True)
        else:
            child.add_argument("--plan", type=Path, required=True)
            child.add_argument("--plan-sha256", required=True)
        if command == "submit":
            child.add_argument("--task", required=True)
            child.add_argument("--actor", default="qlib-core-benchmark")
        if command == "bind-web":
            child.add_argument("--job-id", required=True)
            child.add_argument("--receipt", type=Path, required=True)
        if command == "check":
            child.add_argument("--external-receipt", type=Path)
    args = parser.parse_args()
    service = load_profile(args.profile)
    if args.command == "plan":
        plan = benchmark.create_plan(
            service, dataset_alias=args.dataset_id, nonce=args.nonce, output=args.output
        )
        result = {
            "plan_id": plan["plan_id"],
            "plan_sha256": file_hash(args.output),
            "plan_path": str(args.output),
            "tasks": plan["tasks"],
            "expected_fit_count": 10,
            "expected_reuse_count": 1,
            "expected_portfolios": 32,
        }
    else:
        plan = benchmark.load_plan(args.plan, expected_sha256=args.plan_sha256, service=service)
        if args.command == "submit":
            result = benchmark.submit_task(service, plan, args.task, actor=args.actor)
        elif args.command == "reuse-spec":
            result = benchmark.reuse_spec(service, plan)
        elif args.command == "bind-web":
            result = benchmark.bind_web_job(service, plan, args.job_id, args.receipt)
        else:
            result = benchmark.check_plan(service, plan, external_receipt=args.external_receipt)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
