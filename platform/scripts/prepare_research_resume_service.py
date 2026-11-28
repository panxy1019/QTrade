"""Create private login material for a new research service; never start it.

This standalone POSIX helper is deliberately outside the frozen research runtime.
An existing matrix must supply its current-round job key, not a replacement key.
Only password hashes and keys are stored in new owner-only files, never stdout.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import secrets
import stat
import sys
from pathlib import Path
from typing import Any


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("RESEARCH_RESUME_" + code)


def plain(path: Path) -> Path:
    require(path.is_absolute(), "ABSOLUTE_PATH_REQUIRED")
    require(not any(item.is_symlink() for item in (path, *path.parents)), "PATH_ALIAS")
    return path.resolve()


def private_file(path: Path) -> None:
    info = path.stat()
    require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_uid == os.geteuid(), "PRIVATE_FILE_MODE")


def read_job_secret(path: Path) -> str:
    path = plain(path)
    private_file(path)
    require(path.stat().st_size <= 5000, "KEY_FILE_BOUND")

    def unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
        require(len(items) == len(dict(items)), "DUPLICATE_KEY_FIELD")
        return dict(items)

    value = json.loads(path.read_bytes(), object_pairs_hook=unique)
    fields = {"QTRADE_GENERAL_RESEARCH_SECRET", "QTRADE_RESEARCH_USER",
              "QTRADE_RESEARCH_PASSWORD_HASH", "QTRADE_RESEARCH_SESSION_KEY"}
    require(type(value) is dict and set(value) == fields
            and all(type(item) is str for item in value.values()),
            "CURRENT_ROUND_CREDENTIAL_FIELDS")
    secret = value["QTRADE_GENERAL_RESEARCH_SECRET"]
    require(type(secret) is str and 32 <= len(secret) <= 4096, "CURRENT_ROUND_JOB_KEY")
    return str(secret)


def write_private(path: Path, value: dict[str, str]) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    private_file(path)


def private_layout(private_root: Path, source_root: Path, static_root: Path) -> None:
    # A copied helper protects its operators directory, not the whole round.
    for protected in (Path(__file__).resolve().parent, source_root, static_root):
        require(not private_root.is_relative_to(protected)
                and not protected.is_relative_to(private_root), "DISJOINT_PRIVATE_ROOT")


def prepare(*, private_root: Path, source_root: Path, static_root: Path, user: str,
            current_round_credentials: Path | None, new_queue: bool, password: str) -> None:
    require(os.name == "posix", "POSIX_PRIVATE_MODES_REQUIRED")
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(re.fullmatch(r"[A-Za-z0-9_.@-]{1,80}", user) is not None, "USER_FORMAT")
    require((current_round_credentials is None) == new_queue, "EXPLICIT_KEY_SOURCE_REQUIRED")
    require(16 <= len(password) <= 256, "PASSWORD_LENGTH")
    private_root, source_root, static_root = map(plain, (private_root, source_root, static_root))
    require(source_root.is_dir() and private_root.parent.is_dir(), "PARENT_PATHS_REQUIRED")
    require(not private_root.exists(), "NEW_PRIVATE_ROOT_REQUIRED")
    private_layout(private_root, source_root, static_root)
    if new_queue:
        job_secret = secrets.token_urlsafe(48)
    else:
        assert current_round_credentials is not None
        job_secret = read_job_secret(current_round_credentials)
    salt = secrets.token_hex(16)
    rounds = 210_000
    password_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), rounds,
    ).hex()
    private_root.mkdir(mode=0o700)
    private_root.chmod(0o700)
    require(stat.S_IMODE(private_root.stat().st_mode) == 0o700
            and private_root.stat().st_uid == os.geteuid(), "PRIVATE_ROOT_MODE")
    write_private(private_root / "server-credentials.json", {
        "QTRADE_RESEARCH_USER": user,
        "QTRADE_RESEARCH_PASSWORD_HASH": f"pbkdf2_sha256${rounds}${salt}${password_hash}",
        "QTRADE_RESEARCH_SESSION_KEY": secrets.token_urlsafe(48),
        "QTRADE_GENERAL_RESEARCH_SECRET": job_secret,
    })
    descriptor = os.open(private_root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--static-root", type=Path, required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--password-stdin", action="store_true",
                        help="Read one password line from stdin; otherwise prompt without echo")
    key = parser.add_mutually_exclusive_group(required=True)
    key.add_argument("--current-round-credentials", type=Path,
                     help="Owner-only four-field credentials from this same new matrix round")
    key.add_argument("--new-queue", action="store_true",
                     help="Generate a key only before creating a completely new queue")
    args = parser.parse_args()
    try:
        require(os.name == "posix", "POSIX_PRIVATE_MODES_REQUIRED")
        if args.password_stdin:
            line = sys.stdin.readline(258)
            require(line.endswith("\n") and not sys.stdin.read(1), "ONE_PASSWORD_LINE_REQUIRED")
            password = line[:-1].removesuffix("\r")
        else:
            require(sys.stdin.isatty(), "PRIVATE_TTY_OR_PASSWORD_STDIN_REQUIRED")
            password = getpass.getpass("New research password (not stored): ")
        arguments = vars(args)
        arguments.pop("password_stdin")
        prepare(**arguments, password=password)
    except (ValueError, OSError, TypeError, KeyError, EOFError):
        # Do not emit exception text or tracebacks containing private material.
        print('{"state":"FAILED_PRIVATE_PREPARATION","service_started":false}')
        return 1
    print('{"state":"PRIVATE_FILES_PREPARED","service_started":false,"secrets_printed":false}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
