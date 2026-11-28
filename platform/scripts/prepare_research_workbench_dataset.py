"""Append one pinned five-name/16-decision dataset to an immutable Workbench profile.

Preparation only: use original Workbench/READY/registry/budget validators and old
job/result readers. Never submit/run a job, acquire a worker claim, replace a
profile, change an admission database or operate a service. The sole optional
field change is an explicitly supplied current data catalog; all old bindings
must still match exactly. Old frozen-model data IDs remain unchanged.
"""

from __future__ import annotations

import argparse
import os
import re
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_long_evaluation as archive
from qtrade.research import workbench_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.strategy_contract import ready_dataset
from qtrade.research.workflow import canonical, digest
from qtrade.research.workflow_queue import unseal


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("WORKBENCH_DATASET_" + code)


def _queue(workbench: jobs.Workbench, secret: str) -> dict[str, Any]:
    """Read original signed terminal objects; no worker_once or queue write."""
    files: dict[str, str] = {}
    responses = []
    if workbench.spool.exists():
        require(
            not any(
                (workbench.spool / name).exists()
                for name in ("worker-lock.json", "submission-lock.json")
            ),
            "QUEUE_BUSY",
        )
        for path in workbench.spool.rglob("*"):
            require(not path.is_symlink(), "QUEUE_ALIAS")
            if path.is_file():
                require(path.stat().st_nlink == 1 and len(files) < 10_000, "QUEUE_INVENTORY")
                files[path.relative_to(workbench.spool).as_posix()] = file_hash(path)
        for root in sorted(workbench.spool.iterdir()):
            if re.fullmatch(r"[a-f0-9]{32}", root.name) is None:
                continue
            require(root.is_dir() and (root / "terminal.json").is_file(), "QUEUE_NOT_TERMINAL")
            job = workbench.job(root.name, secret=secret)
            require(
                job["state"] in {"COMPLETE", "COMPLETE_WITH_REJECTIONS", "FAILED"},
                "QUEUE_NOT_TERMINAL",
            )
            if (root / "claim.json").exists():
                request = unseal(jobs._read(root / "request.json"), secret)
                claim = unseal(jobs._read(root / "claim.json"), secret)
                require(
                    claim["job_id"] == root.name and claim["request_sha256"] == digest(request),
                    "CLAIM_IDENTITY",
                )
            result = (
                workbench.result(root.name, secret=secret) if job["state"] != "FAILED" else None
            )
            responses.append({"job_id": root.name, "job": job, "result": result})
    return {"files": files, "responses": responses}


def _window(
    workbench: jobs.Workbench, dataset: dict[str, Any], scope_source_data_id: str
) -> dict[str, Any]:
    require(scope_source_data_id in workbench.datasets, "ORIGINAL_SCOPE_DATASET_REQUIRED")
    reference = workbench.datasets[scope_source_data_id]["request"]["instruments"]
    request = dataset["request"]
    require(
        len(reference) == 5 and request["instruments"] == reference, "EXACT_ORIGINAL_FIVE_SCOPE"
    )
    require(
        len(request["decisions"]) == 16
        and request["label_horizon_sessions"] == 1
        and dataset["parent"] is None,
        "FRESH_SIXTEEN_SESSION_HORIZON_ONE",
    )
    root = Path(dataset["version_root"])
    end = dataset["data_binding"]["actual_end"]
    calendar = [
        d for d in (root / "provider/calendars/day.txt").read_text().splitlines() if d <= end
    ]
    days = [d["session"] for d in request["decisions"]]
    positions = [calendar.index(d) for d in days]
    require(
        positions == list(range(positions[0], positions[0] + 16))
        and positions[-1] + 1 < len(calendar)
        and calendar[positions[-1] + 1] == end,
        "MATURE_LAST_DECISION_BEFORE_VERSION_END",
    )
    maturity = daily._instant(dataset["maturity_at"])
    require(
        datetime.combine(date.fromisoformat(end), time(15), SHANGHAI)
        <= maturity
        <= datetime.now(UTC),
        "ACTUAL_LABEL_MATURITY",
    )
    definitions = list(workbench.factors.values())
    plan = archive._plan(request, definitions, workbench.profile["budgets"]["evaluation"])
    maximum = max(d["required_closes"] for d in definitions)
    grid = daily._read_dataset(
        root,
        workbench.data_db,
        reference,
        decisions=request["decisions"],
        required_closes=maximum,
        label_horizon=1,
    )
    require(grid["data_binding"] == dataset["data_binding"], "READY_CHANGED")
    for position in positions:
        required = (
            calendar[position - maximum + 1 : position + 2] if position >= maximum - 1 else []
        )
        require(len(required) == maximum + 1, "WARMUP_REQUIRED")
        for symbol in reference:
            require(
                all(
                    daily._price(grid["rows"][symbol].get(day)) is not None
                    and any(start <= day <= stop for start, stop in grid["intervals"][symbol])
                    for day in required
                ),
                "COMPLETE_FEATURE_AND_MATURE_LABEL_GRID_REQUIRED",
            )
    return {
        "instruments_sha256": digest(reference),
        "decision_count": 16,
        "first_decision": days[0],
        "last_decision": days[-1],
        "last_label_session": end,
        "label_horizon_sessions": 1,
        "maturity_at": dataset["maturity_at"],
        "chunk_plan": plan,
    }


def prepare_profile(
    *,
    profile: Path,
    profile_sha256: str,
    dataset: Path,
    dataset_sha256: str,
    scope_source_data_id: str,
    output_root: Path,
    secret: str,
    data_database: Path | None = None,
) -> dict[str, Any]:
    daily._disabled()
    require(len(secret) >= 32, "SIGNING_SECRET_REQUIRED")
    require(
        file_hash(profile) == profile_sha256 and file_hash(dataset) == dataset_sha256,
        "INPUT_PHYSICAL_PIN",
    )
    original = jobs._read(profile)
    appended = jobs._read(dataset)
    old = jobs.Workbench(original)
    original_db_sha = file_hash(old.data_db)
    before = _queue(old, secret)
    successor = daily._copy(original)
    require(
        type(appended) is dict and appended.get("id") not in old.datasets, "NEW_DATASET_ID_REQUIRED"
    )
    successor["datasets"].append(appended)
    if data_database is not None:
        successor["data_database"] = str(jobs._path(str(data_database)))
    new = jobs.Workbench(successor)
    for row in original["datasets"]:
        require(
            ready_dataset(Path(row["version_root"]), new.data_db) == row["data_binding"],
            "OLD_READY_BINDING_CHANGED",
        )
    window = _window(new, appended, scope_source_data_id)
    after = _queue(new, secret)
    require(before == after, "OLD_QUEUE_OR_PUBLIC_RESPONSES_CHANGED")
    require(
        new.profile["datasets"][:-1] == original["datasets"]
        and all(
            new.profile[k] == v
            for k, v in original.items()
            if k not in {"datasets", "data_database"}
        ),
        "ORIGINAL_FIELDS_CHANGED",
    )
    require(
        file_hash(profile) == profile_sha256
        and file_hash(dataset) == dataset_sha256
        and file_hash(old.data_db) == original_db_sha
        and _queue(old, secret) == before,
        "PREPARATION_INPUT_CHANGED",
    )
    protected = (
        Path(__file__).resolve().parents[1],
        profile,
        dataset,
        old.data_db,
        new.data_db,
        old.factor_db,
        old.spool,
        old.output,
        *(Path(row["version_root"]) for row in successor["datasets"]),
        *(Path(row["parent"]["root"]) for row in original["datasets"] if row["parent"] is not None),
        *(Path(m["root"]) for m in original.get("frozen_ridge_models", [])),
    )
    output = archive._isolated_output(output_root, protected)
    target = output / "operator-profile.json"
    jobs._write(target, successor)
    require(
        jobs.load_profile(target).profile == new.profile
        and _queue(new, secret) == before
        and file_hash(profile) == profile_sha256
        and file_hash(old.data_db) == original_db_sha,
        "POST_WRITE_VALIDATION_FAILED",
    )
    changed_db = original["data_database"] != successor["data_database"]
    receipt = signed(
        {
            **AUTHORITY,
            "schema_version": "qtrade.workbench-dataset-preparation.v1",
            "prepared_at": datetime.now(UTC).isoformat(),
            "old_profile_file_sha256": profile_sha256,
            "old_profile_sha256": old.profile_sha256,
            "new_profile_file_sha256": file_hash(target),
            "new_profile_sha256": new.profile_sha256,
            "dataset_file_sha256": dataset_sha256,
            "added_data_id": appended["id"],
            "data_binding": appended["data_binding"],
            "window": window,
            "old_dataset_count": len(old.datasets),
            "new_dataset_count": len(new.datasets),
            "unchanged_old_dataset_hashes": [digest(row) for row in original["datasets"]],
            "unchanged_original_fields_sha256": digest(
                {k: v for k, v in original.items() if k not in {"datasets", "data_database"}}
            ),
            "data_database_override": {
                "explicit": data_database is not None,
                "changed": changed_db,
                "old": original["data_database"],
                "new": successor["data_database"],
                "reason": "EXPLICIT_CURRENT_CATALOG_ALL_ORIGINAL_READY_BINDINGS_REVERIFIED"
                if changed_db
                else None,
            },
            "old_database_file_sha256": original_db_sha,
            "terminal_jobs": [
                {
                    "job_id": r["job_id"],
                    "state": r["job"]["state"],
                    "job_sha256": digest(r["job"]),
                    "result_sha256": digest(r["result"]) if r["result"] else None,
                }
                for r in before["responses"]
            ],
            "queue_files_sha256": digest(before["files"]),
            "preparer_source_sha256": file_hash(Path(__file__).resolve()),
            "job_submitted": False,
            "worker_once_called": False,
            "service_action": False,
            "historical_profile_or_database_modified": False,
            "limitations": [
                "READ_ONLY_STABLE_SNAPSHOTS_NOT_A_QUEUE_WRITER_LOCK_OR_SERVICE_HANDOVER",
                "NO_JOB_EXECUTION_OR_NEW_DATASET_PERFORMANCE_ACCEPTANCE",
                "OLD_REQUEST_PROFILE_IDENTITIES_PRESERVED_NOT_REWRITTEN",
                "OLD_FROZEN_MODELS_KEEP_ORIGINAL_DATA_IDS_NEW_DATASET_REQUIRES_SEPARATE_SELECTION",
            ],
        }
    )
    jobs._write(output / "receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "dataset", "output-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("profile-sha256", "dataset-sha256", "scope-source-data-id"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--data-database", type=Path)
    args = parser.parse_args()
    receipt = prepare_profile(
        **vars(args), secret=os.environ.get("QTRADE_RESEARCH_WORKBENCH_SECRET", "")
    )
    print(canonical(receipt).decode())


if __name__ == "__main__":
    main()
