"""Opt-in serial research worker; existing claims and failures are never retried."""
from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path
from threading import Event

from qtrade.research.workbench_jobs import load_profile, require, worker_once


def run(profile: Path, *, poll_seconds: int) -> None:
    require(1 <= poll_seconds <= 60, "WORKER_POLL_BOUND")
    secret = os.environ.get("QTRADE_RESEARCH_WORKBENCH_SECRET", "")
    require(len(secret) >= 32, "SIGNING_SECRET_REQUIRED")
    service = load_profile(profile)
    stop = Event()
    while not stop.is_set():
        result = worker_once(service, secret=secret)
        if result is not None:
            print(json.dumps({"job_id": result["job_id"], "state": result["state"]}), flush=True)
        else:
            stop.wait(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=int, default=5)
    args = parser.parse_args()

    def interrupt(*_args: object) -> None:
        # Raise in Python's main thread so worker_once/supervise finally blocks
        # clean their owned native child. A consumed claim is never resumed.
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        run(args.profile, poll_seconds=args.poll_seconds)
    except KeyboardInterrupt:
        print(json.dumps({"state": "STOPPED_NO_AUTOMATIC_REPLAY"}), flush=True)
    except Exception as error:
        print(json.dumps({"state": "WORKER_FAILED", "error_type": type(error).__name__}),
              flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
