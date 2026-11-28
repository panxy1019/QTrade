"""Read-only admission of an isolated personal research identity and its roots.

Reuse audit: existing profile pins and plain_path reject aliases; existing native
Qlib owns numerical execution. vn.py gateways do not provide HTTP/session or
research storage isolation. This contract adds no economic settings or authority.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_jobs import (
    NATIVE_BACKEND,
    NATIVE_PROFILE_SCHEMA,
    plain_path,
    read_json,
)

SCHEMA = "qtrade.personal-research-identity.v1"
DEFAULT_COOKIE = "qtrade_research_session"
IDENTITY_SOURCE_FILES = (
    "src/qtrade/api/research_workflow.py",
    "src/qtrade/api/general_research.py",
    "src/qtrade/research/personal/identity.py",
    "src/qtrade/research/personal/runtime.py",
    "scripts/serve_personal_research.py",
)
FIELDS = {
    "schema_version", "namespace", "cookie_name", "session_audience", "browser_origin",
    "listen_port", "source_root", "runtime_root", "profile_path", "profile_sha256",
    "static_root", "worker_log", "analysis_root", "cache_root", "temporary_root",
    "protected_roots", "read_only_roots", "identity_sources",
}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_IDENTITY_" + code)


def disjoint(left: Path, right: Path) -> bool:
    return not left.is_relative_to(right) and not right.is_relative_to(left)


@dataclass(frozen=True)
class PersonalIdentity:
    namespace: str
    cookie_name: str
    session_audience: str
    browser_origin: str
    listen_port: int
    source_root: Path
    runtime_root: Path
    profile_path: Path
    profile_sha256: str
    static_root: Path
    worker_log: Path
    analysis_root: Path | None
    cache_root: Path
    temporary_root: Path
    writable_roots: tuple[Path, ...]
    protected_roots: tuple[Path, ...]
    read_only_roots: tuple[Path, ...]


def validate_identity(value: dict[str, Any]) -> PersonalIdentity:
    """Validate all paths and fixed input/profile bindings without creating files.

    protected_roots is a required operator inventory of old deployments; it must
    be reviewed at deployment. No absent runtime or remote port is certified by
    this source-only admission. A personal namespace never supplies a PAPER grant.
    """
    require(type(value) is dict and set(value) == FIELDS, "FIELDS")
    require(value["schema_version"] == SCHEMA, "SCHEMA")
    for name in ("namespace", "session_audience"):
        require(type(value[name]) is str
                and re.fullmatch(r"[a-z][a-z0-9_.:-]{2,127}", value[name]) is not None,
                "NAMESPACE")
    cookie = value["cookie_name"]
    require(type(cookie) is str and cookie != DEFAULT_COOKIE
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", cookie) is not None, "COOKIE")
    origin, port = value["browser_origin"], value["listen_port"]
    require(type(port) is int and 1024 <= port <= 65535
            and port not in {8112, 8114, 8115, 8116}, "LISTEN_PORT")
    require(type(origin) is str
            and re.fullmatch(r"http://(?:localhost|127\.0\.0\.1):[1-9][0-9]{0,4}", origin)
            is not None and 1024 <= int(origin.rsplit(":", 1)[1]) <= 65535
            and int(origin.rsplit(":", 1)[1]) not in {8112, 8114, 8115, 8116}, "BROWSER_ORIGIN")
    source = plain_path(value["source_root"])
    require(source == Path(__file__).resolve().parents[4], "SOURCE_ROOT")
    sources = value["identity_sources"]
    require(type(sources) is dict and set(sources) == set(IDENTITY_SOURCE_FILES)
            and all(type(pin) is str and re.fullmatch(r"[a-f0-9]{64}", pin) is not None
                    and file_hash(source / name) == pin for name, pin in sources.items()),
            "IDENTITY_SOURCE_PIN")
    runtime = plain_path(value["runtime_root"])
    require(runtime.is_dir() and disjoint(runtime, source), "RUNTIME_ROOT")
    profile_path = plain_path(value["profile_path"])
    pin = value["profile_sha256"]
    require(type(pin) is str and re.fullmatch(r"[a-f0-9]{64}", pin) is not None
            and file_hash(profile_path) == pin, "PROFILE_PIN")
    profile = read_json(profile_path)
    profile_fields = {
        "schema_version", "source_revision", "runtime_source_sha256", "spool_root",
        "output_root", "python", "datasets", "frozen_models", "execution_backend",
    }
    require(set(profile) == profile_fields and profile["schema_version"] == NATIVE_PROFILE_SCHEMA
            and profile["execution_backend"] == NATIVE_BACKEND, "NATIVE_PROFILE")
    require(profile["frozen_models"] == [], "INITIAL_FROZEN_MODELS_EMPTY")
    require(type(profile["datasets"]) is list and bool(profile["datasets"]), "DATASETS")
    inputs = set()
    for row in profile["datasets"]:
        require(type(row) is dict and {"root", "preparation_root"} <= set(row), "DATASET_FIELDS")
        inputs.update((plain_path(row["root"]), plain_path(row["preparation_root"])))
    declared = value["read_only_roots"]
    require(type(declared) is list and bool(declared), "READ_ONLY_ROOTS")
    read_only = tuple(plain_path(item) for item in declared)
    require(len(read_only) == len(set(read_only)) and set(read_only) == inputs,
            "EXACT_PINNED_INPUT_ROOTS")
    protected = value["protected_roots"]
    require(type(protected) is list and bool(protected), "PROTECTED_ROOTS")
    protected_paths = tuple(plain_path(item, exists=False) for item in protected)
    require(len(protected_paths) == len(set(protected_paths)), "PROTECTED_ROOTS")
    static = plain_path(value["static_root"])
    log = plain_path(value["worker_log"], exists=False)
    cache = plain_path(value["cache_root"])
    temporary = plain_path(value["temporary_root"])
    analysis = (plain_path(value["analysis_root"], exists=False)
                if value["analysis_root"] is not None else None)
    spool = plain_path(profile["spool_root"], exists=False)
    output = plain_path(profile["output_root"], exists=False)
    roots = (profile_path.parent, spool, output, static, log.parent, cache, temporary)
    if analysis is not None:
        roots += (analysis,)
    require(all(root != runtime and root.is_relative_to(runtime) for root in roots),
            "WRITABLE_ROOT_OUTSIDE_RUNTIME")
    require(all(disjoint(left, right) for left, right in combinations(roots, 2)),
            "WRITABLE_ROOT_OVERLAP")
    require(all(disjoint(runtime, root) for root in (*protected_paths, *read_only)),
            "PROTECTED_RUNTIME_OVERLAP")
    require(all(root.is_dir() for root in (static, log.parent, cache, temporary)),
            "RUNTIME_DIRECTORIES_REQUIRED")
    require((static / "index.html").is_file(), "STATIC_BUILD_REQUIRED")
    return PersonalIdentity(
        value["namespace"], cookie, value["session_audience"], origin, port, source, runtime,
        profile_path, pin, static, log, analysis, cache, temporary, roots,
        protected_paths, read_only,
    )


def load_identity(path: Path, expected_sha256: str) -> PersonalIdentity:
    path = plain_path(str(path))
    require(type(expected_sha256) is str
            and re.fullmatch(r"[a-f0-9]{64}", expected_sha256) is not None
            and file_hash(path) == expected_sha256, "CONTRACT_PIN")
    return validate_identity(read_json(path))
