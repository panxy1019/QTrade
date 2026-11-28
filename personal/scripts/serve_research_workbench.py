"""Serve an explicit isolated research profile only on Linux loopback.

Secrets are read from a private0600 JSON outside Git; credentials are never logged.
This does not install/start any production service or offer model/Paper controls.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import stat
import sys
from pathlib import Path

from qtrade.research.data_versions import file_hash
from qtrade.research.workbench_jobs import _path, require

SECRET_FIELDS = {"QTRADE_RESEARCH_WORKBENCH_SECRET", "QTRADE_RESEARCH_SESSION_KEY",
                 "QTRADE_RESEARCH_PASSWORD_HASH", "QTRADE_RESEARCH_USER"}


def configure(*, profile: Path, profile_sha256: str, secrets_file: Path,
              static_root: Path, origin: str, observed_paper_profile: Path | None = None,
              observed_paper_profile_sha256: str | None = None,
              paper_account_index: Path | None = None,
              paper_account_index_sha256: str | None = None) -> None:
    require(sys.platform.startswith("linux"), "LOCAL_SERVICE_REQUIRES_LINUX")
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
            "LIVE_DISABLED_REQUIRED")
    require(re.fullmatch(r"http://localhost:[1-9][0-9]{0,4}", origin) is not None
            and 1024 <= int(origin.rsplit(":", 1)[1]) <= 65535, "LOCAL_ORIGIN_REQUIRED")
    root = Path(__file__).resolve().parents[1]
    profile, secrets_file, static_root = (_path(str(p), directory=p == static_root)
                                          for p in (profile, secrets_file, static_root))
    require(file_hash(profile) == profile_sha256, "PROFILE_PHYSICAL_HASH")
    require(not secrets_file.is_relative_to(root)
            and not secrets_file.is_relative_to(static_root)
            and secrets_file.stat().st_uid == os.geteuid()
            and stat.S_IMODE(secrets_file.stat().st_mode) == 0o600
            and secrets_file.stat().st_size <= 4000, "PRIVATE_SECRETS_FILE_REQUIRED")
    value = json.loads(secrets_file.read_bytes())
    require(type(value) is dict and set(value) == SECRET_FIELDS
            and all(type(v) is str for v in value.values())
            and all(len(value[k]) >= 32 for k in
                    ("QTRADE_RESEARCH_WORKBENCH_SECRET", "QTRADE_RESEARCH_SESSION_KEY")),
            "SECRET_CONFIGURATION")
    require(re.fullmatch(r"pbkdf2_sha256\$[1-5][0-9]{5}\$[a-f0-9]{32}\$[a-f0-9]{64}",
                         value["QTRADE_RESEARCH_PASSWORD_HASH"]) is not None
            and int(value["QTRADE_RESEARCH_PASSWORD_HASH"].split("$")[1]) <= 500_000
            and 1 <= len(value["QTRADE_RESEARCH_USER"]) <= 80, "LOGIN_CONFIGURATION")
    require(not profile.is_relative_to(static_root), "PRIVATE_PROFILE_REQUIRED")
    require((static_root / "index.html").is_file(), "STATIC_BUILD_REQUIRED")
    files = list(static_root.rglob("*"))
    require(len(files) <= 256 and all(not p.is_symlink() for p in files)
            and sum(p.stat().st_size for p in files if p.is_file()) <= 32_000_000,
            "STATIC_BUILD_BOUND")
    require((observed_paper_profile is None) == (observed_paper_profile_sha256 is None),
            "OBSERVED_PAPER_PROFILE_PAIR_REQUIRED")
    for name in ("QTRADE_OBSERVED_PAPER_PROFILE", "QTRADE_OBSERVED_PAPER_PROFILE_SHA256"):
        os.environ.pop(name, None)
    if observed_paper_profile is not None:
        observer = _path(str(observed_paper_profile))
        require(not observer.is_relative_to(static_root)
                and file_hash(observer) == observed_paper_profile_sha256,
                "OBSERVED_PAPER_PROFILE_PIN_REQUIRED")
        os.environ.update(QTRADE_OBSERVED_PAPER_PROFILE=str(observer),
                          QTRADE_OBSERVED_PAPER_PROFILE_SHA256=str(observed_paper_profile_sha256))
    require((paper_account_index is None) == (paper_account_index_sha256 is None),
            "PAPER_ACCOUNT_INDEX_PAIR_REQUIRED")
    for name in ("QTRADE_PAPER_ACCOUNT_INDEX", "QTRADE_PAPER_ACCOUNT_INDEX_SHA256"):
        os.environ.pop(name, None)
    if paper_account_index is not None:
        index = _path(str(paper_account_index))
        require(not index.is_relative_to(static_root)
                and file_hash(index) == paper_account_index_sha256,
                "PAPER_ACCOUNT_INDEX_PIN_REQUIRED")
        os.environ.update(QTRADE_PAPER_ACCOUNT_INDEX=str(index),
                          QTRADE_PAPER_ACCOUNT_INDEX_SHA256=str(paper_account_index_sha256))
    os.environ.update(value, LIVE_TRADING_ENABLED="false",
        QTRADE_RESEARCH_WORKBENCH_PROFILE=str(profile), QTRADE_RESEARCH_ORIGIN=origin)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "secrets-file", "static-root", "worker-log"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--profile-sha256", required=True)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--poll-seconds", type=int, default=5)
    parser.add_argument("--maximum-seconds", type=int, default=8 * 3600)
    parser.add_argument("--observed-paper-profile", type=Path)
    parser.add_argument("--observed-paper-profile-sha256")
    parser.add_argument("--paper-account-index", type=Path)
    parser.add_argument("--paper-account-index-sha256")
    args = parser.parse_args()
    require(1024 <= args.port <= 65535, "LOCAL_SERVICE_PORT")
    require(120 <= args.maximum_seconds <= 24 * 3600, "LOCAL_SERVICE_DURATION")
    configure(profile=args.profile, profile_sha256=args.profile_sha256,
        secrets_file=args.secrets_file, static_root=args.static_root, origin=args.origin,
        observed_paper_profile=args.observed_paper_profile,
        observed_paper_profile_sha256=args.observed_paper_profile_sha256,
        paper_account_index=args.paper_account_index,
        paper_account_index_sha256=args.paper_account_index_sha256)
    import uvicorn

    from qtrade.api.research_local import create_app

    server = uvicorn.Server(uvicorn.Config(
        create_app(static_root=args.static_root, profile_path=args.profile,
            worker_log=args.worker_log, poll_seconds=args.poll_seconds),
        host="127.0.0.1", port=args.port, access_log=False, log_level="warning"))

    async def serve() -> None:
        async def expire() -> None:
            await asyncio.sleep(args.maximum_seconds)
            server.should_exit = True

        deadline = asyncio.create_task(expire())
        try:
            await server.serve()
        finally:
            deadline.cancel()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
