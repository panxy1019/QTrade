"""Attach read-only research diagnostics outside immutable native archives.

The queue owns native completion. This separate analysis gate owns descriptive
factor/eligibility reports; it cannot submit/replay work or change an account.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_jobs import (
    GeneralResearch,
    plain_path,
    read_json,
    safe_error,
    write_once,
)
from qtrade.research.workflow import digest

SCHEMA = "qtrade.general-research-analysis.v1"


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("RESEARCH_ANALYSIS_" + code)


def _storage_guard(service: GeneralResearch, output: Path, *,
                   protected_roots: tuple[Path, ...] = ()) -> Path:
    output = plain_path(str(output), exists=False)
    protected = [Path(__file__).resolve().parents[3], service.spool, service.output,
                 *[Path(row["root"]) for row in service.datasets.values()],
                 *[Path(row["root"]) for row in service.frozen_models.values()], *protected_roots]
    require(not any(output.is_relative_to(path) or path.is_relative_to(output)
                    for path in protected), "DISJOINT_OUTPUT")
    # This profile need not know every retained source/dataset/archive/model.
    # Check their markers before even creating the input-binding document.
    for parent in output.parents:
        source = ((parent / "pyproject.toml").is_file()
                  and (parent / "src/qtrade").is_dir()) or (parent / ".git").exists()
        data = ((parent / "contract.json").is_file()
                and ((parent / "manifest.json").is_file() or (parent / "daily").is_dir()))
        archive = (parent / "spec.json").is_file() and (parent / "attempt.json").is_file()
        model = (parent / "frozen.json").is_file()
        sidecar = (parent / "input-binding.json").is_file()
        require(not (source or data or archive or model or sidecar), "RETAINED_INPUT_ROOT")
    return output


def _output(service: GeneralResearch, output: Path) -> Path:
    output = _storage_guard(service, output)
    require(not output.exists(), "OUTPUT_MUST_BE_NEW")
    return output


def _archive_snapshot(root: Path) -> dict[str, Any]:
    plain_path(str(root))
    files, directories = {}, []
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "ARCHIVE_SYMLINK")
        name = path.relative_to(root).as_posix()
        if path.is_file():
            require(path.stat().st_nlink == 1, "ARCHIVE_HARDLINK")
            files[name] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        elif path.is_dir():
            directories.append(name)
        else:
            require(False, "ARCHIVE_SPECIAL_FILE")
    return {"files": files, "directories": directories}


def _analyzers() -> tuple[Any, Any]:
    from qtrade.research.combinatorial_diagnostics import audit_archive
    from qtrade.research.combinatorial_factor_analysis import audit_factors

    return audit_archive, audit_factors


def analyze_job(service: GeneralResearch, identity: str, output: Path, *,
                secret: str) -> dict[str, Any]:
    """One new sidecar, bound to an already completed and fully verified job."""
    service.source()
    checked = service.result(identity, secret=secret)
    return _analyze_verified_job(service, identity, checked, output,
                                 recheck=lambda: service.result(identity, secret=secret))


def _analyze_verified_job(service: GeneralResearch, identity: str, checked: dict[str, Any],
                          output: Path, *, recheck: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Internal reuse only; the caller supplies its strict native admission verifier."""
    native = checked["result"]
    output = _output(service, output)
    source_pin = file_hash(Path(__file__))
    archive = service.output / identity
    archive_before = _archive_snapshot(archive)
    result_pin = file_hash(archive / "result.json")
    binding = {"job_id": identity, "source_run_id": native["run_id"],
               "profile_sha256": service.profile_sha256,
               "native_result_file_sha256": result_pin,
               "native_queue_result_sha256": digest(native),
               "analysis_controller_sha256": source_pin}
    output.mkdir(parents=True, exist_ok=False)
    write_once(output / "input-binding.json", binding)
    try:
        audit_archive, audit_factors = _analyzers()
        diagnostics = audit_archive(
            archive, output / "eligibility",
            dataset_root=Path(service.datasets[checked["spec"]["dataset_id"]]["root"]),
            require_source_reasons=True,
        )
        factors = audit_factors(
            run_root=archive, expected_result_sha256=result_pin,
            expected_run_id=native["run_id"], output_root=output / "factors",
        )
        require(diagnostics["run_id"] == factors["source_run_id"] == native["run_id"],
                "SIDECAR_RUN_IDENTITY")
        require(diagnostics["fit_rows"] == native["train_rows"]
                and diagnostics["prediction_rows"] == native["prediction_rows"],
                "SIDECAR_ACTUAL_ROW_COUNTS")
        require(factors["ordered_factor_ids"] == checked["spec"]["factor_ids"],
                "SIDECAR_FACTOR_ORDER")
        # Verify the complete original archive again, including the score/model/
        # portfolio files. Neither analysis may add even a SQLite WAL to it.
        after = recheck()
        require(after["result"] == native and file_hash(archive / "result.json") == result_pin
                and _archive_snapshot(archive) == archive_before
                and file_hash(Path(__file__)) == source_pin, "INPUT_CHANGED")
        files = {name: {"bytes": (output / name).stat().st_size,
                        "sha256": file_hash(output / name)} for name in (
            "input-binding.json", "eligibility/diagnostics.json", "factors/factor-analysis.json",
        )}
        report = {"schema_version": SCHEMA, "state": "COMPLETE_RESEARCH_ANALYSIS",
                  **binding, "native_state": checked["state"],
                  "files": files, "fit_rows": native["train_rows"],
                  "prediction_rows": native["prediction_rows"],
                  "ordered_factor_ids": factors["ordered_factor_ids"],
                  "whole_native_archive_unchanged": True,
                  "model_fit_performed": False, "prediction_performed": False,
                  "portfolio_replay_performed": False, "rank": None,
                  "observation_class": "OBSERVED_HISTORY_DEVELOPMENT_VALIDATION",
                  "live_trading_enabled": False, "paper_admission": False}
        write_once(output / "analysis.json", {**report, "analysis_id": digest(report)})
        return report
    except Exception as error:
        write_once(output / "analysis-failure.json", {
            "schema_version": SCHEMA, "state": "FAILED", **binding,
            "error_class": type(error).__name__, "error_code": safe_error(error),
            "metrics": None, "automatic_retry": False,
            "native_result_rewritten": False,
        })
        raise


def analyze_matrix(service: GeneralResearch, root: Path, expected_sha256: str,
                   output: Path, *, secret: str) -> dict[str, Any]:
    """Analyze terminal formal jobs; never call advance or submit a queue item."""
    from qtrade.research import research_matrix
    from qtrade.research.general_research_analysis import verified_analysis_reference
    from qtrade.research.general_research_jobs import configured_analysis_root

    service.source()
    require(file_hash(root / "plan.json") == expected_sha256, "PLAN_CHANGED")
    plan = read_json(root / "plan.json")
    require(plan["schema_version"] == research_matrix.SCHEMA
            and plan["profile_sha256"] == service.profile_sha256
            and plan["controller_sha256"] == file_hash(Path(research_matrix.__file__)),
            "PLAN_PROFILE_OR_CONTROLLER_CHANGED")
    alias = plan["dataset"]["id"]
    require(alias in service.datasets, "DATASET_NOT_CONFIGURED")
    configured = service.datasets[alias]
    require(plan["dataset"] == {key: configured[key] for key in (
        "id", "manifest_sha256", "dataset_contract_sha256", "acceptance_sha256",
    )}, "PLAN_DATASET_PINS_CHANGED")
    canonical_tasks = research_matrix.matrix_tasks(plan["matrix"], alias)
    require(bool(canonical_tasks) and plan["tasks"] == canonical_tasks
            and plan["expected_base_portfolios"] == plan["matrix"]["expected_base_portfolios"],
            "PLAN_TASKS_DIFFER_FROM_FROZEN_MATRIX")
    data = service.dataset(alias)
    require(len(data["instruments"]) >= 4000
            and data["dataset_id"] == plan["dataset_id"]
            and data["acceptance"]["state"] == "PASSED"
            and data["acceptance"]["formal_experiments_allowed"] is True
            and data["quality"]["large_run_allowed"] is True
            and configured["wiring_only"] is False,
            "FORMAL_DATA_REQUIRED")
    selections = []
    completed: dict[str, dict[str, Any]] = {}
    for task in plan["tasks"]:
        identity = digest({"plan_id": plan["plan_id"], "case": task["name"]})[:32]
        parent = completed.get(task["parent"])
        if parent is not None and parent["state"] == "FAILED":
            selections.append({"name": task["name"], "job_id": None,
                               "native_state": "BLOCKED_PARENT_FAILURE"})
            completed[task["name"]] = {"state": "FAILED"}
            continue
        job = service.job(identity, secret=secret)
        require(job["state"] in {"COMPLETE", "COMPLETE_WITH_REJECTIONS", "FAILED"},
                "NATIVE_MATRIX_NOT_TERMINAL")
        spec = copy.deepcopy(task["spec"])
        if task["parent"] is not None:
            if parent is None:
                raise ValueError("RESEARCH_ANALYSIS_COST_PARENT_MISSING")
            spec["frozen_model_id"] = parent["model_ref"]
        require(job["spec"] == spec, "ACTUAL_JOB_SELECTION_CHANGED")
        actual = (service.result(identity, secret=secret)["result"]
                  if job["state"] != "FAILED" else {})
        if actual:
            archive_spec = read_json(service.output / identity / "spec.json")
            require(actual["wiring_only"] is False and archive_spec["wiring_only"] is False
                    and archive_spec["dataset_id"] == plan["dataset_id"]
                    and archive_spec["dataset_contract_sha256"]
                    == configured["dataset_contract_sha256"]
                    and archive_spec["acceptance_sha256"] == configured["acceptance_sha256"],
                    "ACTUAL_ARCHIVE_DATASET_BINDING")
        completed[task["name"]] = {"state": job["state"], **actual}
        selections.append({"name": task["name"], "job_id": identity,
                           "native_state": job["state"]})
    analysis_root = configured_analysis_root(service)
    if analysis_root is not None:
        _storage_guard(service, output, protected_roots=(analysis_root,))
    output = _output(service, output)
    require(not output.is_relative_to(root) and not root.is_relative_to(output),
            "DISJOINT_MATRIX_ANALYSIS")
    output.mkdir(parents=True, exist_ok=False)
    source_pin = file_hash(Path(__file__))
    rows = []
    for selected in selections:
        row = dict(selected)
        if row["native_state"] in {"FAILED", "BLOCKED_PARENT_FAILURE"}:
            row.update(state="EXCLUDED_NATIVE_FAILURE", metrics=None, rank=None)
        else:
            target = output / row["job_id"]
            try:
                if analysis_root is None:
                    report = analyze_job(service, row["job_id"], target, secret=secret)
                    row.update(state=report["state"],
                               analysis_file_sha256=file_hash(target / "analysis.json"))
                else:
                    checked = service.result(row["job_id"], secret=secret)
                    reference = verified_analysis_reference(
                        service, checked, analysis_root, secret=secret)
                    require(reference is not None, "CONFIGURED_ANALYSIS_NOT_AVAILABLE")
                    assert reference is not None
                    row["analysis_reference"] = reference
                    if reference["state"] == "COMPLETE_RESEARCH_ANALYSIS":
                        row.update(state=reference["state"],
                                   analysis_file_sha256=reference["analysis_file_sha256"])
                    else:
                        row.update(state="FAILED_ANALYSIS", metrics=None, rank=None,
                                   error_code=reference.get("error_code")
                                   or "GENERAL_ANALYSIS_SEALED_FAILURE")
            except Exception as error:
                row.update(state="FAILED_ANALYSIS", metrics=None, rank=None,
                           error_class=type(error).__name__, error_code=safe_error(error))
        rows.append(row)
    require(file_hash(root / "plan.json") == expected_sha256
            and file_hash(Path(__file__)) == source_pin, "INPUT_CHANGED")
    successful = all(row["state"] == "COMPLETE_RESEARCH_ANALYSIS"
                     and row["native_state"] == "COMPLETE" for row in rows)
    report = {"schema_version": SCHEMA, "plan_sha256": expected_sha256,
              "plan_id": plan["plan_id"], "profile_sha256": service.profile_sha256,
              "analysis_controller_sha256": source_pin,
              "state": "COMPLETE" if successful else "FINISHED_WITH_FAILURES",
              "tasks": rows, "rank": None,
              "native_tasks_submitted": False, "native_tasks_replayed": False,
              "live_trading_enabled": False, "paper_admission": False}
    write_once(output / "matrix-analysis.json", {**report, "analysis_id": digest(report)})
    return report
