"""Operator-only projection of a verified offline native run into a new queue.

This imports byte-identical artifacts, not a new training claim. The terminal
request is published atomically, so a worker can never execute the imported task.
There is no HTTP import endpoint or user-controlled server path.
"""

from __future__ import annotations

import copy
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qtrade.research import general_research_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import runner as native
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal

ORIGIN = "VERIFIED_OFFLINE_NATIVE_IMPORT"


def request_spec(spec: dict[str, Any], dataset_alias: str) -> dict[str, Any]:
    """Invert only the public grammar; admission must recover the exact selection."""
    fields = jobs.SPEC_FIELDS | {
        "valuation_policy",
        "feature_set_id",
        "feature_recipe",
        "processor_recipe_id",
        "label_id",
        "policy_parameters",
    }
    body = copy.deepcopy({key: value for key, value in spec.items() if key in fields})
    body["dataset_id"] = dataset_alias
    body["segments"] = [
        {"name": name, "start": spec["segments"][name][0], "end": spec["segments"][name][1]}
        for name in ("train", "valid", "test")
    ]
    projected = jobs.display_numbers(body)
    # Costs use the established display-decimal grammar, while the new closed
    # policy admission intentionally accepts JSON numbers only.
    if "policy_parameters" in body:
        projected["policy_parameters"] = body["policy_parameters"]
    return projected


def import_verified(
    service: jobs.GeneralResearch,
    *,
    source: Path,
    expected_result_sha256: str,
    dataset_alias: str,
    job_id: str,
    secret: str,
) -> dict[str, Any]:
    """Create an explicitly labelled completion; never fit, predict or replay."""
    service.source()
    service.require_write_backend()
    jobs.require(re.fullmatch(r"[a-f0-9]{32}", job_id) is not None, "IMPORT_JOB_ID")
    jobs.require(len(secret) >= 32, "QUEUE_SECRET_REQUIRED")
    jobs.require(
        re.fullmatch(r"[a-f0-9]{64}", expected_result_sha256) is not None, "IMPORT_RESULT_PIN"
    )
    source = jobs.plain_path(str(source))
    protected = [Path(__file__).resolve().parents[3], service.spool, service.output]
    protected += [
        Path(row[key]) for row in service.datasets.values() for key in ("root", "preparation_root")
    ]
    jobs.require(
        all(not source.is_relative_to(p) and not p.is_relative_to(source) for p in protected),
        "IMPORT_SOURCE_DISJOINT",
    )
    jobs.require(all(not p.is_symlink() for p in source.rglob("*")), "IMPORT_SOURCE_SYMLINK")
    jobs.require(file_hash(source / "result.json") == expected_result_sha256, "IMPORT_RESULT_PIN")
    algorithm = service.algorithm()
    verified = algorithm.verify_result(source)
    jobs.require(
        verified["state"] in {"COMPLETE_RESEARCH_ONLY", "COMPLETE_WITH_REJECTIONS"},
        "IMPORT_COMPLETE_NATIVE_REQUIRED",
    )
    model_id = verified.get("model_ref")
    jobs.require(
        type(model_id) is str and re.fullmatch(r"[a-f0-9]{64}", model_id) is not None,
        "IMPORT_MODEL_ID",
    )
    frozen = jobs.read_json(source / "model/frozen.json")
    native.verify_frozen(source / "model", frozen["identity"], model_id)
    spec = jobs.read_json(source / "spec.json")
    public_spec = request_spec(spec, dataset_alias)
    selected, _ = service.selection(public_spec)
    jobs.require(selected == spec, "IMPORT_SELECTION_CHANGED")
    attempt = jobs.read_json(source / "attempt.json")
    jobs.require(
        attempt["source_revision"] == service.profile["source_revision"]
        and attempt["sources"] == native.source_hashes()
        and attempt["run_id"] == verified["run_id"],
        "IMPORT_SOURCE_CHANGED",
    )
    elapsed = verified.get("elapsed_seconds")
    jobs.require(
        type(elapsed) in {int, float} and 0 < elapsed < 7 * 86400, "IMPORT_NATIVE_DURATION"
    )
    started = datetime.fromisoformat(attempt["started_at"])
    jobs.require(started.tzinfo is not None and started <= datetime.now(UTC), "IMPORT_NATIVE_CLOCK")
    destination, queue = service.output / job_id, service.spool / job_id
    staging = service.spool / (".native-import-" + job_id)
    jobs.require(not any(p.exists() for p in (destination, queue, staging)), "IMPORT_CREATE_ONLY")
    service.output.mkdir(parents=True, exist_ok=True)
    service.spool.mkdir(parents=True, exist_ok=True)
    # A failed copy is retained but is never made visible as a queued request.
    shutil.copytree(source, destination)
    checked = algorithm.verify_result(destination)
    jobs.require(
        checked == verified
        and file_hash(source / "result.json") == expected_result_sha256
        and file_hash(destination / "result.json") == expected_result_sha256,
        "IMPORT_COPY_CHANGED",
    )
    service.source()
    now = datetime.now(UTC).isoformat()
    origin = jobs.display_numbers(
        {
            "kind": ORIGIN,
            "imported_at": now,
            "native_started_at": attempt["started_at"],
            "native_elapsed_seconds": elapsed,
            "native_run_id": verified["run_id"],
            "native_result_file_sha256": expected_result_sha256,
        }
    )
    request = {
        "schema_version": jobs.JOB_SCHEMA,
        "job_id": job_id,
        "run_id": "general-" + job_id,
        "profile_sha256": service.profile_sha256,
        "catalog_sha256": service.catalog()["catalog_sha256"],
        "actor": "verified-offline-native-import",
        "spec": public_spec,
        "selection": selected,
        "execution_backend": service.execution_backend,
        "submitted_at": now,
        "origin": origin,
    }
    binding = {"job_id": job_id, "request_sha256": digest(request)}
    public = {key: checked[key] for key in jobs.PUBLIC_RESULT_FIELDS if key in checked}
    public["comparison_contracts"] = jobs.archive_contracts(destination, checked, selected)
    staging.mkdir()
    jobs.write_once(staging / "request.json", seal(request, secret))
    jobs.write_once(
        staging / "claim.json",
        seal(
            {
                **binding,
                "state": "CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED",
                "claimed_at": now,
                "operation": ORIGIN,
                "native_execution_performed": False,
            },
            secret,
        ),
    )
    jobs.write_once(staging / "queue-result.json", public)
    jobs.write_once(
        staging / "terminal.json",
        seal(
            {
                **binding,
                "state": "COMPLETE"
                if public["state"] == "COMPLETE_RESEARCH_ONLY"
                else public["state"],
                "result_sha256": digest(public),
                "algorithm_run_id": public["run_id"],
                "completed_at": now,
                "operation": ORIGIN,
            },
            secret,
        ),
    )
    # Nonempty target directories cannot be replaced by rename on either platform.
    jobs.require(not queue.exists(), "IMPORT_CREATE_ONLY")
    os.rename(staging, queue)
    if model_id:
        registry = service.spool / "frozen-models"
        registry.mkdir(exist_ok=True)
        path = registry / (model_id + ".json")
        entry = {
            "id": model_id,
            "root": str(destination / "model"),
            "frozen_sha256": file_hash(destination / "model/frozen.json"),
            "job_id": job_id,
            "profile_sha256": service.profile_sha256,
        }
        if not path.exists():
            jobs.write_once(path, seal(entry, secret))
    service.source()
    return service.result(job_id, secret=secret)
