"""Run one explicitly configured independent workbench job. Never a daemon.

Set QTRADE_RESEARCH_WORKBENCH_SECRET (32+ characters) in the operator environment.
Run python -B -m scripts.run_research_workbench --profile /absolute/profile.json --once.
The API uses QTRADE_RESEARCH_WORKBENCH_PROFILE and the same signing secret, plus
the existing research username/password hash/session key. No Git key is needed.

Profile schema and browser contract live in qtrade.research.workbench_jobs.
Research Python must be an absolute executable from the existing Qlib environment;
this command installs nothing. Failed/running outputs are never automatically
retried. Reconcile crashed workers/children before manually removing a stale lock.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from qtrade.research.workbench_jobs import load_profile, require, worker_once


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--once", action="store_true", required=True)
    args = parser.parse_args()
    secret = os.environ.get("QTRADE_RESEARCH_WORKBENCH_SECRET", "")
    require(len(secret) >= 32, "SIGNING_SECRET_REQUIRED")
    result = worker_once(load_profile(args.profile), secret=secret)
    print(
        json.dumps(
            {"job_id": result["job_id"], "state": result["state"]}
            if result
            else {"state": "NO_QUEUED_JOB"},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
