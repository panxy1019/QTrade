"""Optional, operator-owned GitHub publication settings fixed at import."""

from __future__ import annotations

import os
import re


def github_repository(key: str) -> str:
    value = os.environ.get(key, "")
    if value and not re.fullmatch(r"[A-Za-z0-9-]{1,39}/[A-Za-z0-9_.-]{1,100}", value):
        raise ValueError("PUBLICATION_REPOSITORY_INVALID")
    return value


_OBSERVATIONS = github_repository("QTRADE_OBSERVATION_GITHUB_REPOSITORY")
OBSERVATION_RAW_ROOT = (
    f"https://raw.githubusercontent.com/{_OBSERVATIONS}/" if _OBSERVATIONS else ""
)
OBSERVATION_REFS_URL = (
    f"https://github.com/{_OBSERVATIONS}.git/info/refs?service=git-upload-pack"
    if _OBSERVATIONS else ""
)
OBSERVATION_SSH_URL = (
    f"ssh://git@ssh.github.com:443/{_OBSERVATIONS}.git" if _OBSERVATIONS else ""
)
PUBLIC_RESEARCH_ORIGIN = os.environ.get("QTRADE_PUBLIC_RESEARCH_ORIGIN", "")
if PUBLIC_RESEARCH_ORIGIN and not re.fullmatch(
    r"https://[A-Za-z0-9.-]+(?::[0-9]{1,5})?", PUBLIC_RESEARCH_ORIGIN
):
    raise ValueError("PUBLICATION_ORIGIN_INVALID")
