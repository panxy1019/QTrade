"""Personal API environment admission; no service starts on import or configure."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from qtrade.research.general_research_jobs import (
    ANALYSIS_ROOT_ENV,
    configured_analysis_root,
    load_profile,
    plain_path,
    read_json,
)
from qtrade.research.personal.identity import PersonalIdentity, load_identity, require

# Only operating-system process lookup/locales survive. In particular, no
# QTRADE_*, PYTHONPATH, HOME, vendor/account variable or archive index is inherited.
SYSTEM_ENVIRONMENT = {
    "PATH", "SystemRoot", "SYSTEMROOT", "WINDIR", "SystemDrive", "SYSTEMDRIVE",
    "COMSPEC", "PATHEXT", "LANG", "LC_ALL", "TZ",
}
SECRET_FIELDS = {
    "QTRADE_RESEARCH_USER", "QTRADE_RESEARCH_PASSWORD_HASH",
    "QTRADE_RESEARCH_SESSION_KEY", "QTRADE_GENERAL_RESEARCH_SECRET",
}


def personal_environment(identity: PersonalIdentity, secrets_file: Path) -> dict[str, str]:
    """Read only the explicitly supplied new private material; never create keys."""
    secrets_file = plain_path(str(secrets_file))
    require(secrets_file != identity.profile_path
            and secrets_file.is_relative_to(identity.profile_path.parent), "PRIVATE_SECRETS_ROOT")
    if os.name == "posix":
        require(stat.S_IMODE(secrets_file.stat().st_mode) == 0o600
                and secrets_file.stat().st_uid == os.geteuid(), "PRIVATE_SECRETS_MODE")
    values = read_json(secrets_file, 5000)
    require(set(values) == SECRET_FIELDS and all(type(value) is str for value in values.values()),
            "SECRET_FIELDS")
    require(len(values["QTRADE_RESEARCH_SESSION_KEY"]) >= 32
            and len(values["QTRADE_GENERAL_RESEARCH_SECRET"]) >= 32
            and values["QTRADE_RESEARCH_SESSION_KEY"] != values["QTRADE_GENERAL_RESEARCH_SECRET"],
            "INDEPENDENT_KEYS")
    require(1 <= len(values["QTRADE_RESEARCH_USER"]) <= 100, "USER")
    environment = {name: value for name, value in os.environ.items() if name in SYSTEM_ENVIRONMENT}
    environment.update(values)
    environment.update({
        "LIVE_TRADING_ENABLED": "false", "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
        "PYTHONPATH": str(identity.source_root / "src") + os.pathsep + str(identity.source_root),
        "QTRADE_GENERAL_RESEARCH_PROFILE": str(identity.profile_path),
        "QTRADE_RESEARCH_COOKIE_NAME": identity.cookie_name,
        "QTRADE_RESEARCH_SESSION_AUDIENCE": identity.session_audience,
        "QTRADE_RESEARCH_ORIGIN": identity.browser_origin,
        "HOME": str(identity.cache_root), "USERPROFILE": str(identity.cache_root),
        "XDG_CACHE_HOME": str(identity.cache_root),
        "MPLCONFIGDIR": str(identity.cache_root / "matplotlib"),
        "TEMP": str(identity.temporary_root), "TMP": str(identity.temporary_root),
        "TMPDIR": str(identity.temporary_root),
    })
    if identity.analysis_root is not None:
        environment[ANALYSIS_ROOT_ENV] = str(identity.analysis_root)
    return environment


def configure_personal(*, contract: Path, contract_sha256: str,
                       secrets_file: Path) -> PersonalIdentity:
    """Validate proposed API settings without constructing an app or worker.

    This is deliberately a separate entry from the compatible mainline launcher.
    Failure restores the process environment and creates no directories or logs.
    Optional dependency overlays and data/account/archive views require a later
    explicit personal contract; their ambient mainline settings are not retained.
    No callable in this module launches the economically incompatible general
    worker. Personal economic/API integration is a separate admission requirement.
    """
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    identity = load_identity(contract, contract_sha256)
    environment = personal_environment(identity, secrets_file)
    previous = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(environment)
        from scripts.serve_general_research import configure

        configure(profile=identity.profile_path, profile_sha256=identity.profile_sha256,
                  secrets_file=secrets_file, static_root=identity.static_root,
                  port=identity.listen_port, browser_origin=identity.browser_origin)
        service = load_profile(identity.profile_path)
        service.require_write_backend()
        configured_analysis_root(service, protected_roots=(
            identity.static_root, identity.profile_path, identity.worker_log,
            identity.cache_root, identity.temporary_root, *identity.protected_roots,
        ))
    except BaseException:
        os.environ.clear()
        os.environ.update(previous)
        raise
    return identity
