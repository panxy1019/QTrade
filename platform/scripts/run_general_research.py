"""Run the independent serial research queue. Interrupted claims never replay."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def has_pending_candidate(profile: Path) -> bool:
    """Cheap scheduling hint; only the child validates HMAC/source and claims."""
    if profile.stat().st_size > 4_000_000:
        raise ValueError("GENERAL_RESEARCH_PROFILE_BOUND")
    spool = Path(json.loads(profile.read_bytes())["spool_root"])
    if not spool.is_dir():
        return False
    return any(
        path.is_dir() and re.fullmatch(r"[a-f0-9]{32}", path.name) is not None
        and (path / "request.json").is_file()
        and not (path / "claim.json").exists() and not (path / "terminal.json").exists()
        for path in spool.iterdir()
    )


def configure_dependency_overlay() -> None:
    """Expose only explicitly pinned, physically verified optional dependencies."""
    from qtrade.research import library_models
    from qtrade.research.general_research_jobs import require

    root = os.environ.get(library_models.OVERLAY_ROOT_ENV)
    pin = os.environ.get(library_models.OVERLAY_PIN_ENV)
    if root is None and pin is None:
        return
    require(root is not None and pin is not None, "DEPENDENCY_OVERLAY_EXPLICIT_PIN")
    overlay = library_models._dependency_overlay()
    require(overlay is not None, "DEPENDENCY_OVERLAY_REQUIRED")
    assert overlay is not None
    sys.path.insert(0, overlay["pythonpath"])


def main() -> None:
    configure_numeric_startup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.poll_seconds <= 60:
        raise ValueError("GENERAL_RESEARCH_POLL_SECONDS")
    secret = os.environ.get("QTRADE_GENERAL_RESEARCH_SECRET", "")
    if len(secret) < 32:
        raise ValueError("GENERAL_RESEARCH_QUEUE_SECRET_REQUIRED")
    if args.once:
        from qtrade.research.general_research_jobs import (
            configured_analysis_root,
            load_profile,
            worker_once,
        )

        configure_dependency_overlay()
        service = load_profile(args.profile.resolve(strict=True))
        configured_analysis_root(service)
        result = worker_once(service, secret=secret)
        if result is not None:
            print(json.dumps({
                **{key: result[key] for key in ("job_id", "run_id", "state")},
                "worker_child_pid": os.getpid(), "worker_supervisor_pid": os.getppid(),
                **({"analysis_state": result["status"]["analysis_state"]}
                   if result.get("status", {}).get("analysis_state") else {}),
            }), flush=True)
        return
    # Qlib/BLAS/provider caches are process-global. Keep the serial supervisor
    # numerical-library-free and execute at most one permanent claim per child.
    child: subprocess.Popen[bytes] | None = None
    stopping = False

    def stop(signum: int, frame: object) -> None:
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    profile = args.profile.resolve(strict=True)
    while not stopping:
        if not has_pending_candidate(profile):
            time.sleep(args.poll_seconds)
            continue
        child = subprocess.Popen([
            sys.executable, "-B", "-m", "scripts.run_general_research",
            "--profile", str(profile), "--once", "--poll-seconds", str(args.poll_seconds),
        ])
        code = child.wait()
        if code:
            print(json.dumps({"state": "WORKER_CHILD_FAILED", "returncode": code,
                              "automatic_replay": False, "worker_child_pid": child.pid}),
                  flush=True)
        child = None
        if not stopping:
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
