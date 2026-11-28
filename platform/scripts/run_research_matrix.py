"""Prepare/advance an accepted4000 preregistered matrix; no account authority."""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    from qtrade.research.general_research_jobs import load_profile, write_once
    from qtrade.research.research_matrix import advance, prepare_plan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--matrix", type=Path, required=True)
    prepare.add_argument("--dataset-id", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    step = commands.add_parser("advance")
    step.add_argument("--root", type=Path, required=True)
    step.add_argument("--plan-sha256", required=True)
    step.add_argument("--actor", required=True)
    step.add_argument("--receipt", type=Path, required=True)
    watch = commands.add_parser("watch")
    watch.add_argument("--root", type=Path, required=True)
    watch.add_argument("--plan-sha256", required=True)
    watch.add_argument("--actor", required=True)
    watch.add_argument("--receipt-dir", type=Path, required=True)
    watch.add_argument("--analysis-output", type=Path, required=True)
    watch.add_argument("--max-passes", type=int, required=True)
    watch.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    service = load_profile(args.profile.resolve(strict=True))
    if args.command == "prepare":
        result = prepare_plan(service, args.matrix.resolve(strict=True), args.dataset_id,
                              args.output.resolve())
    else:
        secret = os.environ.get("QTRADE_GENERAL_RESEARCH_SECRET", "")
        if len(secret) < 32:
            raise ValueError("RESEARCH_MATRIX_QUEUE_SECRET_REQUIRED")
        if args.command == "advance":
            result = advance(service, args.root.resolve(strict=True), args.plan_sha256,
                             secret=secret, actor=args.actor)
            write_once(args.receipt.resolve(), result)
        else:
            if args.max_passes < 1 or not 5 <= args.poll_seconds <= 60:
                raise ValueError("RESEARCH_MATRIX_BOUNDED_OBSERVATION_ARGUMENTS")
            args.receipt_dir.mkdir(parents=True, exist_ok=False)
            for index in range(args.max_passes):
                result = advance(service, args.root.resolve(strict=True), args.plan_sha256,
                                 secret=secret, actor=args.actor)
                write_once(args.receipt_dir / f"{index:06d}-{uuid.uuid4().hex}.json", result)
                print(json.dumps({"pass": index + 1, "phase": "NATIVE_EXECUTION",
                                  "state": result["state"],
                                  "completed_native_portfolios":
                                      result["completed_native_portfolios"]}), flush=True)
                if result["state"] != "RUNNING":
                    break
                if index + 1 < args.max_passes:
                    time.sleep(args.poll_seconds)
            result = {**result, "controller_limit_reached": result["state"] == "RUNNING",
                      "jobs_terminated": False}
            if result["state"] != "RUNNING":
                from qtrade.research.research_analysis import analyze_matrix

                diagnostics = analyze_matrix(
                    service, args.root.resolve(strict=True), args.plan_sha256,
                    args.analysis_output.resolve(), secret=secret,
                )
                result = {**result, "native_matrix_state": result["state"],
                          "state": diagnostics["state"],
                          "research_analysis": {"state": diagnostics["state"],
                                                "output": str(args.analysis_output)}}
                write_once(args.receipt_dir / (uuid.uuid4().hex + "-analysis.json"), result)
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"},
                     sort_keys=True))


if __name__ == "__main__":
    main()
