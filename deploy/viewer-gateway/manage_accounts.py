"""Set, list, or revoke an invited QTrade gateway account locally."""

import argparse
import getpass
import json
import os
import shutil
import subprocess
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from render_gateway import USER, load_accounts, private_path, replace_private, validate_account


@contextmanager
def registry_lock(path: Path) -> Iterator[None]:
    lock_path = private_path(path.with_name(path.name + ".lock"))
    with lock_path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def password_hash(caddy: str, user: str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        password = getpass.getpass("Gateway password: ")
        confirmation = getpass.getpass("Confirm gateway password: ")
    if password != confirmation:
        raise ValueError("Passwords did not match")
    if not (16 <= len(password) <= 72 and password.isascii() and password.isprintable()):
        raise ValueError("Use a random password of 16 to 72 printable ASCII characters")
    result = subprocess.run(
        [caddy, "hash-password", "--algorithm", "bcrypt", "--bcrypt-cost", "12"],
        input=password + "\n",
        text=True,
        capture_output=True,
        timeout=20,
    )
    if result.returncode != 0:
        raise ValueError("Caddy could not hash the password")
    digest = result.stdout.strip()
    validate_account(user, digest)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--accounts", required=True, type=Path, help="private JSON account registry"
    )
    actions = parser.add_subparsers(dest="action", required=True)
    add = actions.add_parser("set", help="add an invited account or rotate its password")
    add.add_argument("user")
    add.add_argument("--caddy", default=shutil.which("caddy"))
    actions.add_parser("list", help="list the account names")
    remove = actions.add_parser("remove", help="revoke an account")
    remove.add_argument("user")
    args = parser.parse_args()

    try:
        path = private_path(args.accounts)
        if args.action == "list":
            print("\n".join(sorted(load_accounts(path))))
            return
        if not USER.fullmatch(args.user):
            raise ValueError("Invalid lowercase gateway username")
        if args.action == "set" and not args.caddy:
            raise ValueError("Provide the path to caddy with --caddy")
        digest = password_hash(args.caddy, args.user) if args.action == "set" else None
        with registry_lock(path):
            accounts = load_accounts(path) if path.exists() else {}
            if digest is not None:
                accounts[args.user] = digest
            else:
                if args.user not in accounts:
                    raise ValueError("Gateway account not found")
                del accounts[args.user]
            replace_private(path, json.dumps(accounts, indent=2, sort_keys=True) + "\n")
        print("Gateway account registry updated.")
    except getpass.GetPassWarning:
        parser.error("Use an interactive terminal that can hide password input")
    except (OSError, ValueError, EOFError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
