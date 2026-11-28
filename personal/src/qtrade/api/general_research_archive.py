"""Read-only bridge to a physically pinned original research source context."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_jobs import plain_path, read_json, require
from qtrade.research.workflow import digest

CONTEXTS_ENV = "QTRADE_GENERAL_ARCHIVE_CONTEXTS"
CONTEXTS_PIN_ENV = "QTRADE_GENERAL_ARCHIVE_CONTEXTS_SHA256"


def contexts() -> list[dict[str, str | None]]:
    """An operator-pinned list keeps each original profile in its own process."""
    names = ("QTRADE_GENERAL_ARCHIVE_SOURCE", "QTRADE_GENERAL_ARCHIVE_PROFILE",
             "QTRADE_GENERAL_ARCHIVE_PROFILE_SHA256")
    values = [os.environ.get(name, "") for name in names]
    require(not any(values) or all(values), "ARCHIVE_CONFIGURATION")
    path, pin = os.environ.get(CONTEXTS_ENV), os.environ.get(CONTEXTS_PIN_ENV)
    require(bool(path) == bool(pin), "ARCHIVE_CONTEXTS_CONFIGURATION")
    require(not path or not any(values), "ARCHIVE_CONTEXTS_AMBIGUOUS")
    if path:
        document = plain_path(path)
        require(type(pin) is str and re.fullmatch(r"[a-f0-9]{64}", pin) is not None
                and file_hash(document) == pin, "ARCHIVE_CONTEXTS_PIN")
        manifest = read_json(document)
        require(set(manifest) == {"schema_version", "contexts"}
                and manifest["schema_version"] == "qtrade.general-research-archive-contexts.v1"
                and type(manifest["contexts"]) is list
                and 1 <= len(manifest["contexts"]) <= 16, "ARCHIVE_CONTEXTS")
        result = manifest["contexts"]
    elif all(values):
        result = [{"source_root": values[0], "profile_path": values[1],
                   "profile_sha256": values[2],
                   "analysis_root": os.environ.get("QTRADE_GENERAL_ARCHIVE_ANALYSIS_ROOT")}]
    else:
        return []
    profiles = set()
    for row in result:
        require(type(row) is dict and set(row) == {
            "source_root", "profile_path", "profile_sha256", "analysis_root",
        }, "ARCHIVE_CONTEXT_FIELDS")
        source = plain_path(row["source_root"])
        profile = plain_path(row["profile_path"])
        require(profile not in profiles, "ARCHIVE_CONTEXT_DUPLICATE_PROFILE")
        profiles.add(profile)
        require((source / "src/qtrade/research/general_research_jobs.py").is_file(),
                "ARCHIVE_SOURCE")
        require(type(row["profile_sha256"]) is str
                and re.fullmatch(r"[a-f0-9]{64}", row["profile_sha256"]) is not None
                and file_hash(profile) == row["profile_sha256"], "ARCHIVE_PROFILE_PIN")
        require(row["analysis_root"] is None or type(row["analysis_root"]) is str,
                "ARCHIVE_ANALYSIS_ROOT")
        if row["analysis_root"] is not None:
            plain_path(row["analysis_root"], exists=False)
    return result


def configured() -> bool:
    return bool(contexts())


def _read_context(context: dict[str, str | None], operation: str,
                  identity: str = "", *selection: str) -> Any:
    require(operation in {"jobs", "job", "result", "comparison", "curve", "models"},
            "ARCHIVE_OPERATION")
    require(not identity or re.fullmatch(r"[a-f0-9]{32}", identity) is not None,
            "ARCHIVE_JOB_ID")
    root = plain_path(context["source_root"])
    profile = plain_path(context["profile_path"])
    pin = context["profile_sha256"]
    require(re.fullmatch(r"[a-f0-9]{64}", pin) is not None, "ARCHIVE_PROFILE_PIN")
    require((root / "src/qtrade/research/general_research_jobs.py").is_file(), "ARCHIVE_SOURCE")
    secret = os.environ.get("QTRADE_GENERAL_RESEARCH_SECRET", "")
    require(len(secret) >= 32, "ARCHIVE_SECRET")
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(root / "src") + os.pathsep
           + str(root), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "LIVE_TRADING_ENABLED": "false", "QTRADE_GENERAL_RESEARCH_SECRET": secret}
    analysis = context["analysis_root"]
    if analysis:
        env["QTRADE_GENERAL_RESEARCH_ANALYSIS_ROOT"] = str(plain_path(analysis, exists=False))
    script = Path(__file__).resolve().parents[3] / "scripts/read_general_research_archive.py"
    proc = subprocess.run([sys.executable, "-B", "-P", str(script), operation, str(profile),
                           pin, identity, *selection], cwd=root, env=env, capture_output=True,
                          timeout=120, check=True)
    require(len(proc.stdout) <= 32_000_000, "ARCHIVE_RESPONSE_SIZE")
    return json.loads(proc.stdout)


def read(operation: str, identity: str = "", *selection: str) -> Any:
    sources = contexts()
    require(bool(sources), "ARCHIVE_NOT_CONFIGURED")
    if len(sources) == 1:
        return _read_context(sources[0], operation, identity, *selection)
    # Verify every context before routing an identity. A broken source is unknown,
    # never silently omitted or replaced by another context's evidence.
    ownership = {}
    jobs = []
    for source in sources:
        rows = _read_context(source, "jobs")
        require(type(rows) is list, "ARCHIVE_JOBS")
        for row in rows:
            require(row["job_id"] not in ownership, "ARCHIVE_JOB_COLLISION")
            ownership[row["job_id"]] = source
            jobs.append(row)
    if operation == "jobs":
        return sorted(jobs, key=lambda row: row["submitted_at"], reverse=True)
    if operation in {"job", "result", "curve"}:
        require(identity in ownership, "ARCHIVE_JOB_NOT_FOUND")
        return _read_context(ownership[identity], operation, identity, *selection)
    values = [_read_context(source, operation) for source in sources]
    if operation == "comparison":
        combined = {**values[0], "groups": [], "excluded": []}
        groups = {}
        for value in values:
            for group in value["groups"]:
                prior = groups.get(group["group_id"])
                if prior is None:
                    groups[group["group_id"]] = group
                    combined["groups"].append(group)
                else:
                    require(prior["contract"] == group["contract"],
                            "ARCHIVE_COMPARISON_COLLISION")
                    prior["rows"].extend(group["rows"])
            combined["excluded"].extend(value["excluded"])
        return combined
    require(operation == "models", "ARCHIVE_OPERATION")
    models, seen = [], {}
    for value in values:
        require(value["read_only"] is True and value["submission_allowed"] is False,
                "ARCHIVE_MODEL_AUTHORITY")
        for model in value["models"]:
            # Each original process has already verified the frozen content ID
            # and physical model bytes. A later profile can reference that same
            # immutable model. Conflicting metadata remains a hard failure.
            if model["id"] in seen:
                prior, original = seen[model["id"]]
                require(original == model, "ARCHIVE_MODEL_COLLISION")
                prior["source_profile_sha256s"].append(value["profile_sha256"])
                continue
            row = {**model, "profile_sha256": value["profile_sha256"],
                   "source_profile_sha256s": [value["profile_sha256"]]}
            seen[model["id"]] = (row, model)
            models.append(row)
    profiles = [value["profile_sha256"] for value in values]
    return {"schema_version": "qtrade.general-research-archive-models.v2",
            "profile_sha256": digest(profiles), "profiles": profiles,
            "read_only": True, "submission_allowed": False, "models": models}
