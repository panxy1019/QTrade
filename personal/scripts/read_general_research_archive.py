"""Read original queue evidence in its original source context; never execute jobs."""
from __future__ import annotations

import json
import os
import re
import runpy
import sys
from datetime import date
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_analysis import read_job_analysis
from qtrade.research.general_research_jobs import (
    algorithm,
    configured_analysis_root,
    load_profile,
    plain_path,
    read_json,
)
from qtrade.research.workflow import digest


def main() -> None:
    operation, profile_path, profile_hash, identity, *selection = sys.argv[1:]
    profile = Path(profile_path)
    if file_hash(profile) != profile_hash:
        raise ValueError("ARCHIVE_PROFILE_CHANGED")
    service = load_profile(profile)
    secret = os.environ["QTRADE_GENERAL_RESEARCH_SECRET"]
    rows = service.jobs(secret=secret)
    if any(row["profile_sha256"] != service.profile_sha256 for row in rows):
        raise ValueError("ARCHIVE_JOB_PROFILE_MISMATCH")
    value: Any
    if operation == "jobs":
        value = rows
    elif operation == "models":
        models = service.models()
        if len(models) > 1000:
            raise ValueError("ARCHIVE_MODEL_LIMIT")
        output = []
        for model in models.values():
            root = plain_path(model["root"])
            path = plain_path(str(root / "frozen.json"))
            if file_hash(path) != model["frozen_sha256"]:
                raise ValueError("ARCHIVE_MODEL_PIN")
            frozen = read_json(path)
            original = algorithm()._verify_frozen(root, frozen["identity"], model["id"])
            if original != frozen or digest({k: v for k, v in frozen.items()
                                              if k != "model_id"}) != model["id"]:
                raise ValueError("ARCHIVE_MODEL_IDENTITY")
            identity = frozen["identity"]
            kind, dataset = identity["model_id"], identity["dataset_id"]
            start, end = identity["segments"]["train"]
            if (not isinstance(kind, str) or re.fullmatch(r"[a-z0-9_]{1,64}", kind) is None
                    or not isinstance(dataset, str)
                    or re.fullmatch(r"[a-f0-9]{64}", dataset) is None
                    or not isinstance(start, str) or not isinstance(end, str)
                    or date.fromisoformat(start).isoformat() != start
                    or date.fromisoformat(end).isoformat() != end or start > end):
                raise ValueError("ARCHIVE_MODEL_METADATA")
            output.append({"id": model["id"], "model_id": kind, "train_start": start,
                           "train_end": end, "dataset_id": dataset,
                           "submission_allowed": False, "reason": "HISTORICAL_PROFILE_ONLY"})
        value = {"schema_version": "qtrade.general-research-archive-models.v1",
                 "profile_sha256": service.profile_sha256, "read_only": True,
                 "submission_allowed": False, "models": sorted(output, key=lambda row: row["id"])}
    elif operation == "comparison":
        value = service.comparison(secret=secret)
    elif operation in {"job", "result", "curve"}:
        if identity not in {row["job_id"] for row in rows}:
            raise ValueError("ARCHIVE_JOB_NOT_FOUND")
        if operation == "job":
            value = service.job(identity, secret=secret)
        elif operation == "result":
            checked = service.result(identity, secret=secret)
            analysis_root = configured_analysis_root(service)
            value = {**checked, "analysis": read_job_analysis(
                service, checked, analysis_root, secret=secret)}
        else:
            if len(selection) != 2:
                raise ValueError("ARCHIVE_CURVE_SELECTION")
            checked = service.result(identity, secret=secret)
            project = runpy.run_path(str(Path(__file__).with_name("general_research_curve.py")))[
                "project"]
            value = project(service, checked, *selection)
    else:
        raise ValueError("ARCHIVE_OPERATION")
    sys.stdout.write(json.dumps(value, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
