"""Analyze completed native jobs into a new sidecar root; no queue submission."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    from qtrade.research.general_research_jobs import load_profile
    from qtrade.research.research_analysis import analyze_job, analyze_matrix

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    job = commands.add_parser("job")
    job.add_argument("--job-id", required=True)
    matrix = commands.add_parser("matrix")
    matrix.add_argument("--root", type=Path, required=True)
    matrix.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    secret = os.environ.get("QTRADE_GENERAL_RESEARCH_SECRET", "")
    if len(secret) < 32:
        raise ValueError("RESEARCH_ANALYSIS_QUEUE_SECRET_REQUIRED")
    service = load_profile(args.profile.resolve(strict=True))
    if args.command == "job":
        report = analyze_job(service, args.job_id, args.output.resolve(), secret=secret)
    else:
        report = analyze_matrix(service, args.root.resolve(strict=True), args.plan_sha256,
                                args.output.resolve(), secret=secret)
    print(json.dumps({key: report[key] for key in ("state", "profile_sha256")}
                     | {"output": str(args.output), "model_fit_performed": False,
                        "portfolio_replay_performed": False}, sort_keys=True))


if __name__ == "__main__":
    main()
