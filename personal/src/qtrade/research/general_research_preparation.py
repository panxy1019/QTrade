"""Prepare a new formal profile from an explicitly pinned accepted4000 dataset.

Reuse/gap audit: GeneralResearch owns profile/source validation; its dataset()
delegates full physical reads to dynamic_pool and independent acceptance binding
to verify_acceptance. vn.py account/execution services have no such research
profile contract. This adapter only gates and writes two create-only documents.
It neither audits/seals the dataset again nor starts a service or submits work.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, date, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from qtrade.research import general_research_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

SCHEMA = "qtrade.general-research-preparation.v1"
PREPARATION_SOURCES = (
    "src/qtrade/research/general_research_preparation.py",
    "scripts/prepare_general_research.py",
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("GENERAL_PREPARATION_" + code)


def _runtime_names() -> list[str]:
    return sorted(set(jobs.SOURCE_FILES) | set(jobs.algorithm(jobs.NATIVE_BACKEND).SOURCE_FILES))


def _sources(names: list[str]) -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in sorted(set(names) | set(PREPARATION_SOURCES))}


def _new_destinations(paths: list[Path], dataset: Path) -> list[Path]:
    """Reject retained roots before the first profile or receipt byte is written."""
    result = [jobs.plain_path(str(path), exists=False) for path in paths]
    source = Path(__file__).resolve().parents[3]
    require(not any(path.exists() for path in result), "NEW_PATHS_REQUIRED")
    require(all(not (left.is_relative_to(right) or right.is_relative_to(left))
                for left, right in combinations(result, 2)), "DISJOINT_NEW_PATHS")
    require(all(not (path.is_relative_to(root) or root.is_relative_to(path))
                for path in result for root in (source, dataset)), "PROTECTED_INPUT_ROOT")
    for path in result:
        for parent in path.parents:
            retained_source = ((parent / "pyproject.toml").is_file()
                               and (parent / "src/qtrade").is_dir()) or (parent / ".git").exists()
            retained_data = ((parent / "contract.json").is_file()
                             and ((parent / "manifest.json").is_file()
                                  or (parent / "daily").is_dir()))
            archive = (parent / "spec.json").is_file() and (parent / "attempt.json").is_file()
            model = (parent / "frozen.json").is_file()
            require(not (retained_source or retained_data or archive or model),
                    "RETAINED_INPUT_ROOT")
    require(all(path.parent.is_dir() for path in result[2:]), "DOCUMENT_PARENTS_MUST_EXIST")
    return result


def _coverage(data: dict[str, Any]) -> dict[str, Any]:
    accepted = data["acceptance"]
    instruments, sessions = data["instruments"], data["sessions"]
    require(type(instruments) is list and len(instruments) >= 4000
            and len(instruments) == len(set(instruments)), "MINIMUM_4000_UNIQUE_INSTRUMENTS")
    require(type(sessions) is list and bool(sessions) and sessions == sorted(set(sessions))
            and all(type(day) is str and date.fromisoformat(day).isoformat() == day
                    for day in sessions), "OBSERVED_SESSION_GRID")
    require(accepted["state"] == "PASSED" and accepted["formal_experiments_allowed"] is True
            and data["quality"]["large_run_allowed"] is True, "FORMAL_ACCEPTANCE_REQUIRED")
    require(type(accepted["instrument_count"]) is int
            and type(accepted["actual_covered_instruments"]) is int
            and accepted["instrument_count"] == accepted["actual_covered_instruments"]
            == len(instruments), "ACTUAL_FULL_CANDIDATE_COVERAGE")
    require(type(accepted["rows_checked"]) is int
            and accepted["rows_checked"] == len(instruments) * len(sessions)
            and accepted["first_session"] == sessions[0]
            and accepted["last_session"] == sessions[-1]
            and [row["date"] for row in accepted["daily_counts"]] == sessions,
            "ACCEPTANCE_CALENDAR_COVERAGE")
    require(data["physical_files_verified_in_this_read"] is True
            and data["verification_mode"] == "FULL_FILE_BYTES", "FULL_PHYSICAL_READ_REQUIRED")
    return {"instrument_count": len(instruments),
            "actual_covered_instruments": accepted["actual_covered_instruments"],
            "observed_session_count": len(sessions), "first_session": sessions[0],
            "last_session": sessions[-1], "rows_independently_checked": accepted["rows_checked"],
            "bytes_in_independent_acceptance": accepted["bytes_verified"],
            "physical_files_verified_in_this_read": True, "verification_mode": "FULL_FILE_BYTES",
            "quality_state": data["quality"]["state"],
            "formal_experiments_allowed": True,
            "acceptance_verifier_source_sha256": accepted["verifier_source_sha256"]}


def prepare_general_research(*, dataset_root: Path, dataset_alias: str, dataset_label: str,
                             manifest_sha256: str, dataset_contract_sha256: str,
                             acceptance_sha256: str, source_revision: str, worker_python: Path,
                             spool_root: Path, output_root: Path, profile_path: Path,
                             receipt_path: Path, preparation_root: Path,
                             preparation_sha256: str) -> dict[str, Any]:
    """Validate everything before first write; absent spool/output stay uncreated.

    Document parents must already exist. The two files are create-only, not an
    atomic pair: on an I/O error retain any written bytes for reconciliation;
    absence of a complete receipt never authorizes launch or automatic retry.
    The operator-supplied revision labels the new Git archive. Exact current
    runtime file hashes bind execution; this function does not certify Git or
    invoke the worker interpreter to validate its packages.
    """
    jobs.disabled()
    require(type(source_revision) is str and re.fullmatch(r"[a-f0-9]{40}", source_revision)
            is not None, "SOURCE_REVISION")
    require(all(type(pin) is str and re.fullmatch(r"[a-f0-9]{64}", pin) is not None
                for pin in (manifest_sha256, dataset_contract_sha256, acceptance_sha256,
                            preparation_sha256)),
            "EXPLICIT_DATA_PINS")
    preparation = jobs.plain_path(str(preparation_root))
    require(file_hash(preparation / "preparation.json") == preparation_sha256,
            "PREPARATION_PIN")
    dataset = jobs.plain_path(str(dataset_root))
    python = jobs.plain_path(str(worker_python))
    require(dataset.is_dir() and python.is_file() and os.access(python, os.X_OK),
            "DATA_DIRECTORY_AND_EXECUTABLE_REQUIRED")
    destinations = _new_destinations([spool_root, output_root, profile_path, receipt_path], dataset)
    spool, output, profile_file, receipt_file = destinations
    require(all(not (path.is_relative_to(preparation) or preparation.is_relative_to(path))
                for path in destinations), "PROTECTED_PREPARATION_ROOT")
    names = _runtime_names()
    sources = _sources(names)
    runtime_pin = digest({name: sources[name] for name in names})
    worker_pin = file_hash(python)
    dataset_row = {"id": dataset_alias, "label": dataset_label, "root": str(dataset),
                   "manifest_sha256": manifest_sha256,
                   "dataset_contract_sha256": dataset_contract_sha256,
                   "acceptance_sha256": acceptance_sha256, "wiring_only": False,
                   "preparation_root": str(preparation),
                   "preparation_sha256": preparation_sha256}
    profile = {"schema_version": jobs.NATIVE_PROFILE_SCHEMA, "source_revision": source_revision,
               "execution_backend": jobs.NATIVE_BACKEND,
               "runtime_source_sha256": runtime_pin, "spool_root": str(spool),
               "output_root": str(output), "python": str(python),
               "datasets": [dataset_row], "frozen_models": []}
    service = jobs.GeneralResearch(profile)
    data = service.dataset(dataset_alias, verify_files=True)
    coverage = _coverage(data)
    prepared = service.preparation(dataset_alias, verify_files=True)
    require(prepared["dataset"]["dataset_id"] == data["dataset_id"],
            "PREPARATION_DATASET_BINDING")
    require(prepared["scope"]["id"] == "full"
            and prepared["scope"]["instruments"] == data["instruments"],
            "FULL_PREPARATION_SCOPE_REQUIRED")
    require(data["manifest_sha256"] == manifest_sha256
            and data["contract_sha256"] == dataset_contract_sha256
            and data["acceptance"]["acceptance_sha256"] == acceptance_sha256,
            "DATA_PHYSICAL_BINDING")
    service.source()
    require(_sources(names) == sources and file_hash(python) == worker_pin, "SOURCE_CHANGED")
    require(all(file_hash(dataset / name) == pin for name, pin in (
        ("manifest.json", manifest_sha256), ("contract.json", dataset_contract_sha256),
        ("quality-acceptance.json", acceptance_sha256),
    )), "DATA_METADATA_CHANGED")
    require(file_hash(preparation / "preparation.json") == preparation_sha256,
            "PREPARATION_CHANGED")
    _new_destinations(destinations, dataset)
    receipt = {"schema_version": SCHEMA, "state": "PREPARED_ACCEPTED4000_PROFILE",
        "observed_at": datetime.now(UTC).isoformat(), "profile_path": str(profile_file),
        "profile_sha256": service.profile_sha256,
        "profile_file_sha256": digest(profile), "receipt_path": str(receipt_file),
        "source_revision": source_revision, "runtime_source_sha256": runtime_pin,
        "execution_backend": jobs.NATIVE_BACKEND,
        "source_binding": "EXACT_RUNTIME_FILE_BYTES_OPERATOR_SUPPLIED_GIT_REVISION",
        "preparation_sources": sources, "preparation_source_sha256": digest(sources),
        "dataset": {**dataset_row, "dataset_id": data["dataset_id"]}, "coverage": coverage,
        "worker_python": str(python), "worker_python_file_sha256": worker_pin,
        "spool_root": str(spool), "output_root": str(output), "frozen_models": [],
        "service_started": False, "worker_started": False, "tasks_submitted": False,
        "credentials_read": False, "existing_profile_modified": False,
        "dataset_written": False, "live_trading_enabled": False, "paper_admission": False,
        "limitations": ["PROFILE_PREPARATION_IS_NOT_NATIVE_MATRIX_OR_BROWSER_ACCEPTANCE",
            "ACCEPTANCE_IS_OPERATOR_PINNED_RETROSPECTIVE_HISTORY_NOT_PIT_CERTIFICATION",
            "WORKER_FILE_BYTES_ONLY_PACKAGES_AND_EXECUTION_NOT_PROBED",
            "NO_SERVICE_LAUNCH_OR_FROZEN_MODEL_LOAD_OR_ACCOUNT_AUTHORITY",
            "CREATE_ONLY_DOCUMENT_PAIR_REQUIRES_RECONCILIATION_IF_IO_FAILS"]}
    # write_once serializes exactly canonical(profile), without a trailing newline.
    require(file_hash(Path(__file__)) == sources[PREPARATION_SOURCES[0]], "SOURCE_CHANGED")
    jobs.write_once(profile_file, profile)
    require(file_hash(profile_file) == receipt["profile_file_sha256"], "WRITTEN_PROFILE_CHANGED")
    sealed = {**receipt, "preparation_id": digest(receipt)}
    jobs.write_once(receipt_file, sealed)
    return sealed
