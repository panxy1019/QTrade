"""Render the local Caddy configuration for the QTrade viewing gateway."""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

from public_reads import PUBLIC_JSON_ROUTES

TEMPLATE = Path(__file__).with_name("Caddyfile.template")
NATIVE_SESSIONS = (
    "/api/research/login",
    "/api/research/logout",
    "/api/research/general/login",
    "/api/personal-research/login",
    "/api/personal-research/logout",
)
PUBLIC_STUDY_SUBMISSIONS = ("/research/personal/api/jobs", "/research/personal/api/scenarios")
USER = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
BCRYPT = re.compile(r"\$2[aby]\$1[0-4]\$[./A-Za-z0-9]{53}")
DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def private_path(path: Path) -> Path:
    path = path.resolve()
    if any((parent / ".git").exists() for parent in (path, *path.parents)):
        raise ValueError("Keep gateway runtime files outside Git worktrees")
    return path


def validate_account(user: str, digest: str) -> None:
    if not USER.fullmatch(user):
        raise ValueError(
            "Use a lowercase username made of letters, digits, dots, underscores or hyphens"
        )
    if not isinstance(digest, str) or not BCRYPT.fullmatch(digest):
        raise ValueError("Each account requires a bcrypt hash with a cost between 10 and 14")


def unique_accounts(pairs: list[tuple[str, str]]) -> dict[str, str]:
    accounts = dict(pairs)
    if len(accounts) != len(pairs):
        raise ValueError("Duplicate account in gateway registry")
    return accounts


def load_accounts(path: Path) -> dict[str, str]:
    try:
        accounts = json.loads(
            path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_accounts
        )
    except (json.JSONDecodeError, UnicodeError):
        raise ValueError("Invalid JSON in account registry") from None
    if not isinstance(accounts, dict):
        raise ValueError("Account registry must map usernames to bcrypt hashes")
    for user, digest in accounts.items():
        validate_account(user, digest)
    return accounts


def replace_private(path: Path, content: str) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def render_gateway(
    accounts: dict[str, str],
    port: int = 18141,
    upstream: int = 8140,
    public_host: str = "",
    *,
    public_readonly: bool = False,
    public_json_port: int = 18142,
) -> str:
    if not 1024 <= port <= 65535 or not 1024 <= upstream <= 65535 or port == upstream:
        raise ValueError(
            "The listening and upstream ports must be distinct ports from 1024 to 65535"
        )
    public_host = public_host.lower()
    if public_host:
        labels = public_host.split(".")
        if (
            len(public_host) > 253
            or len(labels) < 2
            or labels[-1].isdigit()
            or not all(DNS_LABEL.fullmatch(label) for label in labels)
        ):
            raise ValueError("Provide a public DNS hostname without scheme, port or path")
    if public_readonly and (
        not public_host
        or not 1024 <= public_json_port <= 65535
        or public_json_port in {port, upstream}
    ):
        raise ValueError("Public reads require an HTTPS hostname and a distinct JSON loopback port")
    if not accounts:
        raise ValueError("At least one gateway account is required")
    for user, digest in accounts.items():
        validate_account(user, digest)

    allowed_hosts = [f"127.0.0.1:{port}", f"localhost:{port}"]
    if public_host:
        allowed_hosts.append(public_host)
    replacements = {
        "LISTEN_PORT": str(port),
        "UPSTREAM_PORT": str(upstream),
        "PUBLIC_HOST": public_host,
        "PUBLIC_MODE": "true" if public_readonly else "false",
        "PUBLIC_ENTRY": "\t\timport public_readonly" if public_readonly else "",
        "PUBLIC_JSON_ROUTES": ", ".join(map(json.dumps, PUBLIC_JSON_ROUTES)),
        "PUBLIC_JSON_PORT": str(public_json_port),
        "PUBLIC_STUDY_SUBMISSIONS": ", ".join(map(json.dumps, PUBLIC_STUDY_SUBMISSIONS)),
        "ALLOWED_HOSTS": ", ".join(map(json.dumps, allowed_hosts)),
        "NATIVE_SESSIONS": ", ".join(map(json.dumps, NATIVE_SESSIONS)),
        "ACCOUNTS": "\n".join(
            f"\t\t\t{user} {digest}" for user, digest in sorted(accounts.items())
        ),
    }
    config = TEMPLATE.read_text(encoding="utf-8")
    for key, value in replacements.items():
        config = config.replace(f"@@{key}@@", value)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--accounts", required=True, type=Path, help="private JSON account registry"
    )
    parser.add_argument("--output", required=True, type=Path, help="private generated Caddyfile")
    parser.add_argument("--listen-port", type=int, default=18141)
    parser.add_argument("--upstream-port", type=int, default=8140)
    parser.add_argument(
        "--public-readonly",
        action="store_true",
        help="enable public viewing and the approved simulation research routes",
    )
    parser.add_argument("--public-json-port", type=int, default=18142)
    parser.add_argument(
        "--public-host",
        default="",
        help="exact HTTPS hostname, or omit for local testing",
    )
    args = parser.parse_args()
    try:
        registry = private_path(args.accounts)
        output = private_path(args.output)
        if output == registry:
            raise ValueError("The account registry and Caddyfile must be separate files")
        config = render_gateway(
            load_accounts(registry),
            args.listen_port,
            args.upstream_port,
            args.public_host,
            public_readonly=args.public_readonly,
            public_json_port=args.public_json_port,
        )
        replace_private(output, config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
