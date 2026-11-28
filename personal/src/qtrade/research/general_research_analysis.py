"""Create-only, HMAC-bound descriptive analysis outside native queue archives.

The claimed entry verifies the actual signed queue/native result without opening
the public completed-result gate. Existing completed jobs use that strict gate.
Neither entry fits, predicts, replays or changes a native terminal document.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, cast

from qtrade.research import general_research_jobs as jobs
from qtrade.research import research_analysis as analysis
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal, unseal

SCHEMA = "qtrade.general-research-analysis-receipt.v1"
VIEW_SCHEMA = "qtrade.general-research-analysis-view.v1"
CLAIMED = "CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED"
COMPLETE = "COMPLETE_RESEARCH_ANALYSIS"
PUBLIC_FIELDS = jobs.PUBLIC_RESULT_FIELDS
LIMITATIONS = [
    "DESCRIPTIVE_OBSERVED_HISTORY_NOT_UNSEEN_OR_FORWARD_VALIDATION",
    "ANALYSIS_DOES_NOT_FIT_PREDICT_REPLAY_SELECT_OR_ADMIT_A_MODEL",
    "QUOTE_GATES_ARE_RETROSPECTIVE_NOT_CASH_HOLDINGS_OR_T_PLUS_ONE_SELLABILITY",
]


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("GENERAL_ANALYSIS_" + code)


def validate_analysis_root(service: jobs.GeneralResearch, root: Path, *,
                           protected_roots: tuple[Path, ...] = ()) -> Path:
    """Operator-only configuration gate; does not create any path."""
    root = analysis._storage_guard(service, root, protected_roots=protected_roots)
    # Checking a virtual child also rejects retained markers on root itself.
    analysis._storage_guard(service, root / ("0" * 32), protected_roots=protected_roots)
    require(not root.exists() or root.is_dir(), "ROOT_DIRECTORY")
    return root


def _job_path(service: jobs.GeneralResearch, identity: str, root: Path) -> Path:
    require(type(identity) is str and re.fullmatch(r"[a-f0-9]{32}", identity) is not None,
            "JOB_ID")
    root = validate_analysis_root(service, root)
    return cast(Path, jobs.plain_path(str(root / identity), exists=False))


def _binding(service: jobs.GeneralResearch, identity: str, public: dict[str, Any], *,
             secret: str) -> dict[str, Any]:
    request = service.request(identity, secret)
    require(request["profile_sha256"] == service.profile_sha256, "PROFILE_CHANGED")
    queue = service.spool / identity
    claim = unseal(jobs.read_json(queue / "claim.json"), secret)
    require(claim["job_id"] == identity and claim["request_sha256"] == digest(request)
            and claim["state"] == CLAIMED, "SIGNED_CLAIM_BINDING")
    queued = jobs.read_json(queue / "queue-result.json", 16_000_000)
    require(queued == public, "QUEUE_RESULT_CHANGED")
    return {"job_id": identity, "source_run_id": public["run_id"],
            "profile_sha256": service.profile_sha256, "request_sha256": digest(request),
            "request_file_sha256": file_hash(queue / "request.json"),
            "claim_file_sha256": file_hash(queue / "claim.json"),
            "native_queue_result_sha256": digest(public),
            "native_queue_result_file_sha256": file_hash(queue / "queue-result.json"),
            "native_result_file_sha256": file_hash(service.output / identity / "result.json")}


def _claimed_checked(service: jobs.GeneralResearch, identity: str, public: dict[str, Any], *,
                     secret: str) -> dict[str, Any]:
    service.source()
    require(not (service.spool / identity / "terminal.json").exists(), "ALREADY_TERMINAL")
    binding = _binding(service, identity, public, secret=secret)
    job = service.job(identity, secret=secret)
    require(job["state"] == CLAIMED and job["profile_sha256"] == service.profile_sha256,
            "CLAIMED_JOB_REQUIRED")
    request = service.request(identity, secret)
    archive = service.output / identity
    verified = service.algorithm().verify_result(archive)
    require(verified["state"] in {"COMPLETE_RESEARCH_ONLY", "COMPLETE_WITH_REJECTIONS"},
            "NATIVE_COMPLETE_REQUIRED")
    require(jobs.read_json(archive / "spec.json") == request["selection"],
            "NATIVE_SELECTION_CHANGED")
    attempt = jobs.read_json(archive / "attempt.json")
    require(attempt["source_revision"] == service.profile["source_revision"]
            and attempt["run_id"] == verified["run_id"], "NATIVE_SOURCE_OR_RUN_CHANGED")
    expected = {key: verified[key] for key in PUBLIC_FIELDS if key in verified}
    expected["comparison_contracts"] = jobs.archive_contracts(
        archive, verified, request["selection"]
    )
    require(expected == public and binding["source_run_id"] == verified["run_id"],
            "NATIVE_QUEUE_PROJECTION_CHANGED")
    return {**job, "result": copy.deepcopy(public)}


def _completed_checked(service: jobs.GeneralResearch, identity: str, *,
                       secret: str) -> dict[str, Any]:
    service.source()
    checked = service.result(identity, secret=secret)
    require(checked["job_id"] == identity and checked["profile_sha256"] == service.profile_sha256
            and checked["state"] in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}
            and checked["status"]["result_sha256"] == digest(checked["result"]),
            "COMPLETED_JOB_BINDING")
    return cast(dict[str, Any], checked)


def _base(checked: dict[str, Any], state: str) -> dict[str, Any]:
    native = checked.get("result", {}).get("execution_engine") == "QLIB_TRAINER_R"
    schema = "qtrade.general-research-analysis-view.v2" if native else VIEW_SCHEMA
    return {"schema_version": schema, "state": state, "job_id": checked["job_id"],
            "source_run_id": checked["result"]["run_id"],
            "profile_sha256": checked["profile_sha256"], "analysis_id": None,
            "analysis_file_sha256": None, "receipt_sha256": None,
            "factor_summary": [], "train_correlations": [], "eligibility_summary": None,
            "daily_eligibility": [], "limitations": list(LIMITATIONS), "error_code": None,
            "metrics": None, "rank": None, "model_fit_performed": False,
            "prediction_performed": False, "portfolio_replay_performed": False}


def _project(checked: dict[str, Any], output: Path) -> dict[str, Any]:
    report = jobs.read_json(output / "analysis.json", 32_000_000)
    require(report["state"] == COMPLETE
            and report["analysis_id"] == digest({key: value for key, value in report.items()
                                                if key != "analysis_id"}), "REPORT_CONTENT_ID")
    require(report["job_id"] == checked["job_id"]
            and report["source_run_id"] == checked["result"]["run_id"]
            and report["profile_sha256"] == checked["profile_sha256"]
            and report["whole_native_archive_unchanged"] is True, "REPORT_NATIVE_BINDING")
    factors = jobs.read_json(output / "factors/factor-analysis.json", 256 * 1024**2)
    eligibility = jobs.read_json(output / "eligibility/diagnostics.json", 64 * 1024**2)
    value = _base(checked, COMPLETE)
    if checked["result"].get("execution_engine") == "QLIB_TRAINER_R":
        require(factors["feature_set_id"] == checked["spec"].get("feature_set_id", "legacy9"),
                "NATIVE_FEATURE_SET")
        require(factors["ordered_factor_ids"] == [row["alias"] for row in factors["factors"]]
                and len(factors["factor_refs"]) == len(factors["ordered_factor_ids"]),
                "NATIVE_FEATURE_ORDER")
        value.update(feature_set_id=factors["feature_set_id"],
                     ordered_factor_ids=factors["ordered_factor_ids"],
                     factor_refs=factors["factor_refs"])
    value.update(analysis_id=report["analysis_id"],
        analysis_file_sha256=file_hash(output / "analysis.json"),
        factor_summary=[{"alias": row["alias"], "segments": row["segments"]}
                        for row in factors["factors"]],
        train_correlations=[{key: item for key, item in row.items() if key != "daily"}
                            for row in factors["train_correlations"]],
        eligibility_summary={key: eligibility[key]
                             for key in ("fit_rows", "prediction_rows", "segments", "totals")},
        daily_eligibility=eligibility["daily"],
        limitations=list(dict.fromkeys([*LIMITATIONS, *factors["limitations"]])))
    return value


def _seal_analysis(service: jobs.GeneralResearch, identity: str, checked: dict[str, Any],
                   root: Path, binding: dict[str, Any], operation: Any, *,
                   secret: str) -> dict[str, Any]:
    output = _job_path(service, identity, root)
    # The shared analyzer owns this create-only directory, including failed attempts.
    analysis._output(service, output)
    source_paths = {"general_research_analysis.py": Path(__file__),
                    "research_analysis.py": Path(analysis.__file__)}
    source_pins = {name: file_hash(path) for name, path in source_paths.items()}
    error_code = None
    try:
        operation(output)
        view = _project(checked, output)
    except Exception as error:
        # Invalid preflight/root/claim never gets here; ordinary compute failures
        # retain any partial sidecars without rewriting the native result.
        require(output.is_dir(), "ANALYSIS_DID_NOT_CREATE_OUTPUT")
        error_code = jobs.safe_error(error)
        view = _base(checked, "FAILED")
        view["error_code"] = error_code
    require(_binding(service, identity, checked["result"], secret=secret) == binding,
            "INPUT_BINDING_CHANGED")
    require(all(file_hash(path) == source_pins[name] for name, path in source_paths.items()),
            "ANALYSIS_SOURCE_CHANGED")
    jobs.write_once(output / "view.json", view)
    inventory = analysis._archive_snapshot(output)
    receipt = {"schema_version": SCHEMA, "state": view["state"], **binding,
               "files": inventory["files"], "directories": inventory["directories"],
               "analysis_id": view["analysis_id"],
               "analysis_file_sha256": view["analysis_file_sha256"], "error_code": error_code,
               "analysis_sources": source_pins,
               "automatic_retry": False, "native_result_rewritten": False,
               "metrics": None, "rank": None, "model_fit_performed": False,
               "prediction_performed": False, "portfolio_replay_performed": False}
    jobs.write_once(output / "receipt.json", seal(receipt, secret))
    return {**view, "receipt_sha256": file_hash(output / "receipt.json")}


def analyze_claimed_job(service: jobs.GeneralResearch, identity: str, public: dict[str, Any],
                        root: Path, *, secret: str) -> dict[str, Any]:
    """Worker-only hook after queue-result, before native terminal; no ledger mutation."""
    _job_path(service, identity, root)
    checked = _claimed_checked(service, identity, public, secret=secret)
    binding = _binding(service, identity, public, secret=secret)

    def operation(output: Path) -> dict[str, Any]:
        analyzer = analysis._analyze_verified_job
        if service.execution_backend == jobs.NATIVE_BACKEND:
            from qtrade.research.qlib_core.analysis import analyze_verified_job

            analyzer = analyze_verified_job
        return analyzer(service, identity, checked, output,
            recheck=lambda: _claimed_checked(service, identity, public, secret=secret))

    return _seal_analysis(service, identity, checked, root, binding, operation, secret=secret)


def analyze_completed_job(service: jobs.GeneralResearch, identity: str, root: Path, *,
                          secret: str) -> dict[str, Any]:
    """Analyze an old completed job through the unchanged strict public gate."""
    _job_path(service, identity, root)
    checked = _completed_checked(service, identity, secret=secret)
    binding = _binding(service, identity, checked["result"], secret=secret)

    def operation(output: Path) -> dict[str, Any]:
        if service.execution_backend == jobs.NATIVE_BACKEND:
            from qtrade.research.qlib_core.analysis import analyze_verified_job

            return dict(analyze_verified_job(service, identity, checked, output,
                recheck=lambda: _completed_checked(service, identity, secret=secret)))
        return analysis.analyze_job(service, identity, output, secret=secret)

    return _seal_analysis(service, identity, checked, root, binding, operation, secret=secret)


def _checked_binding(service: jobs.GeneralResearch, checked: dict[str, Any], *,
                      secret: str) -> dict[str, Any]:
    require(checked["state"] in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}
            and checked["profile_sha256"] == service.profile_sha256
            and checked["status"]["result_sha256"] == digest(checked["result"]),
            "VERIFIED_COMPLETED_RESULT_REQUIRED")
    return _binding(service, checked["job_id"], checked["result"], secret=secret)


def _fallback(service: jobs.GeneralResearch, binding: dict[str, Any], *,
               secret: str) -> tuple[dict[str, Any], Path] | None:
    path = service.spool / binding["job_id"] / "analysis-failure.json"
    if not path.exists():
        return None
    value = unseal(jobs.read_json(path), secret)
    keys = ("job_id", "request_sha256", "profile_sha256", "source_run_id",
            "native_queue_result_sha256", "native_result_file_sha256")
    require(all(value.get(key) == binding[key] for key in keys)
            and value["state"] == "FAILED" and value["metrics"] is None
            and value["rank"] is None and all(value.get(key) is False for key in (
                "model_fit_performed", "prediction_performed", "portfolio_replay_performed")),
            "FALLBACK_BINDING")
    return value, path


def _load(service: jobs.GeneralResearch, checked: dict[str, Any], root: Path, *,
           secret: str) -> tuple[dict[str, Any], dict[str, Any] | None, Path | None]:
    output = _job_path(service, checked["job_id"], root)
    binding = _checked_binding(service, checked, secret=secret)
    receipt_path = output / "receipt.json"
    # The worker can detect drift/IO failure after an otherwise complete sidecar.
    # Its separately sealed failure is authoritative and never exposes metrics.
    fallback = _fallback(service, binding, secret=secret)
    if fallback is not None:
        failure, path = fallback
        failure_pin = file_hash(path)
        expected_failure = checked["status"].get("analysis_failure_sha256")
        require(expected_failure is None or expected_failure == failure_pin,
                "TERMINAL_FALLBACK_CHANGED")
        value = _base(checked, "FAILED")
        value.update(error_code=failure.get("error_code"), receipt_sha256=failure_pin)
        value["limitations"].append("PARTIAL_OUTPUT_REQUIRES_RECONCILIATION_NO_AUTOMATIC_RETRY")
        return value, failure, path
    if not receipt_path.exists():
        expected = checked["status"].get("analysis_state") in {
            COMPLETE, "FAILED", "INCOMPLETE_REQUIRES_RECONCILIATION"}
        state = "INCOMPLETE_REQUIRES_RECONCILIATION" if output.exists() or expected \
            else "NOT_AVAILABLE"
        return _base(checked, state), None, None
    receipt_pin = file_hash(receipt_path)
    expected_receipt = checked["status"].get("analysis_receipt_sha256")
    require(expected_receipt is None or expected_receipt == receipt_pin, "TERMINAL_RECEIPT_CHANGED")
    receipt = unseal(jobs.read_json(receipt_path, 32_000_000), secret)
    require(receipt["schema_version"] == SCHEMA
            and receipt["state"] in {COMPLETE, "FAILED"}
            and all(receipt.get(key) == value for key, value in binding.items()),
            "RECEIPT_BINDING")
    snapshot = analysis._archive_snapshot(output)
    snapshot["files"].pop("receipt.json")
    require(snapshot == {"files": receipt["files"], "directories": receipt["directories"]},
            "ANALYSIS_FILES_CHANGED")
    view = jobs.read_json(output / "view.json", 64 * 1024**2)
    require(view["schema_version"] in {VIEW_SCHEMA, "qtrade.general-research-analysis-view.v2"}
            and (view["schema_version"] == "qtrade.general-research-analysis-view.v2")
            == (checked["result"].get("execution_engine") == "QLIB_TRAINER_R")
            and view["state"] == receipt["state"]
            and all(view[key] == binding[key] for key in (
                "job_id", "source_run_id", "profile_sha256"))
            and view["analysis_id"] == receipt["analysis_id"]
            and view["analysis_file_sha256"] == receipt["analysis_file_sha256"], "VIEW_BINDING")
    require(view["metrics"] is None and view["rank"] is None
            and all(view[key] is False for key in (
                "model_fit_performed", "prediction_performed", "portfolio_replay_performed")),
            "VIEW_AUTHORITY")
    if receipt["state"] == "FAILED":
        require(view["factor_summary"] == view["daily_eligibility"]
                == view["train_correlations"] == [] and view["eligibility_summary"] is None
                and view["analysis_id"] is view["analysis_file_sha256"] is None,
                "FAILED_VIEW_MUST_REMAIN_NULL")
    if receipt["state"] == COMPLETE:
        require(file_hash(output / "analysis.json") == receipt["analysis_file_sha256"],
                "REPORT_CHANGED")
    require(file_hash(receipt_path) == receipt_pin, "RECEIPT_CHANGED_DURING_READ")
    return {**view, "receipt_sha256": receipt_pin}, receipt, receipt_path


def read_job_analysis(service: jobs.GeneralResearch, checked: dict[str, Any], root: Path | None, *,
                       secret: str) -> dict[str, Any]:
    """Project only an operator-configured store beside a fully verified native result."""
    if root is None:
        return _base(checked, "NOT_CONFIGURED")
    try:
        return _load(service, checked, root, secret=secret)[0]
    except Exception as error:
        value = _base(checked, "INCOMPLETE_REQUIRES_RECONCILIATION")
        value["error_code"] = jobs.safe_error(error)
        return value


def verified_analysis_reference(service: jobs.GeneralResearch, checked: dict[str, Any],
                                  root: Path | None, *, secret: str) -> dict[str, Any] | None:
    """Internal matrix reuse; corrupted/partial existing attempts must never be recomputed."""
    if root is None:
        return None
    view, receipt, receipt_path = _load(service, checked, root, secret=secret)
    if view["state"] == "NOT_AVAILABLE":
        return None
    require(receipt is not None and receipt_path is not None, "INCOMPLETE_EXISTING_ATTEMPT")
    receipt = cast(dict[str, Any], receipt)
    output = _job_path(service, checked["job_id"], root)
    return {key: view[key] for key in (
        "state", "job_id", "source_run_id", "profile_sha256", "analysis_id",
        "analysis_file_sha256", "receipt_sha256", "error_code",
    )} | {"receipt_path": str(receipt_path), "analysis_path": str(output / "analysis.json")
         if view["state"] == COMPLETE else None,
         "native_queue_result_sha256": receipt["native_queue_result_sha256"],
         "native_result_file_sha256": receipt["native_result_file_sha256"],
         "reports": {name: {"path": str(output / name), **pin}
                     for name, pin in receipt.get("files", {}).items()}}
