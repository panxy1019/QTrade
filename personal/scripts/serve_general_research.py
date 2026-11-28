"""Serve the independent general research queue on an explicit new loopback port."""

from __future__ import annotations

import argparse
import os
import re
import stat
from pathlib import Path

from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_jobs import plain_path, read_json, require


def configure(*, profile: Path, profile_sha256: str, secrets_file: Path,
              static_root: Path, port: int, browser_origin: str | None = None) -> None:
    require(1024 <= port <= 65535 and port != 8112, "NEW_LOOPBACK_PORT_REQUIRED")
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    origin = browser_origin or f"http://localhost:{port}"
    require(re.fullmatch(r"http://(?:localhost|127\.0\.0\.1):[1-9][0-9]{0,4}", origin) is not None
            and 1024 <= int(origin.rsplit(":", 1)[1]) <= 65535
            and int(origin.rsplit(":", 1)[1]) != 8112, "BROWSER_LOOPBACK_ORIGIN_REQUIRED")
    repo = Path(__file__).resolve().parents[1]
    profile, secrets_file, static_root = (
        plain_path(str(path)) for path in (profile, secrets_file, static_root)
    )
    require(file_hash(profile) == profile_sha256, "PROFILE_PHYSICAL_PIN")
    require(not secrets_file.is_relative_to(repo)
            and not secrets_file.is_relative_to(static_root), "PRIVATE_SECRETS_REQUIRED")
    if os.name == "posix":
        require(stat.S_IMODE(secrets_file.stat().st_mode) == 0o600
                and secrets_file.stat().st_uid == os.geteuid(),  # type: ignore[attr-defined]
                "PRIVATE_SECRETS_MODE")
    value = read_json(secrets_file, 5000)
    base = {"QTRADE_RESEARCH_SESSION_KEY", "QTRADE_RESEARCH_PASSWORD_HASH", "QTRADE_RESEARCH_USER"}
    require(set(value) in (base | {"QTRADE_GENERAL_RESEARCH_SECRET"},
                           base | {"QTRADE_RESEARCH_WORKBENCH_SECRET"}), "SECRET_FIELDS")
    if "QTRADE_RESEARCH_WORKBENCH_SECRET" in value:
        # Existing private login material is reused without changing its file.
        value["QTRADE_GENERAL_RESEARCH_SECRET"] = value.pop("QTRADE_RESEARCH_WORKBENCH_SECRET")
    require(all(type(item) is str for item in value.values())
            and len(value["QTRADE_GENERAL_RESEARCH_SECRET"]) >= 32
            and len(value["QTRADE_RESEARCH_SESSION_KEY"]) >= 32, "SECRET_CONFIGURATION")
    require(re.fullmatch(r"pbkdf2_sha256\$[1-5][0-9]{5}\$[a-f0-9]{32}\$[a-f0-9]{64}",
                         value["QTRADE_RESEARCH_PASSWORD_HASH"]) is not None
            and int(value["QTRADE_RESEARCH_PASSWORD_HASH"].split("$")[1]) <= 500_000,
            "PASSWORD_CONFIGURATION")
    require((static_root / "index.html").is_file(), "STATIC_BUILD_REQUIRED")
    require(not profile.is_relative_to(static_root), "PRIVATE_PROFILE_REQUIRED")
    os.environ.update(value)
    os.environ.update(QTRADE_GENERAL_RESEARCH_PROFILE=str(profile),
                      QTRADE_RESEARCH_ORIGIN=origin,
                      LIVE_TRADING_ENABLED="false")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--profile-sha256", required=True)
    parser.add_argument("--secrets-file", type=Path, required=True)
    parser.add_argument("--static-root", type=Path, required=True)
    parser.add_argument("--worker-log", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--browser-origin", help="Browser loopback origin, e.g. http://localhost:8113")
    parser.add_argument("--poll-seconds", type=int, default=5)
    args = parser.parse_args()
    configure(profile=args.profile, profile_sha256=args.profile_sha256,
              secrets_file=args.secrets_file, static_root=args.static_root, port=args.port,
              browser_origin=args.browser_origin)
    import uvicorn

    from qtrade.api.general_research_local import create_app

    uvicorn.run(create_app(static_root=args.static_root, profile_path=args.profile,
                          worker_log=args.worker_log, poll_seconds=args.poll_seconds),
                host="127.0.0.1", port=args.port, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
