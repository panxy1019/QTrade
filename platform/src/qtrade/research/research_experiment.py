"""One manual research command over existing evaluators, fixed Ridge and replay.

Each stage owns its original contracts, verification and explicit resource caps.
This module only selects inputs, retains independent outputs and records outcomes.
No Registry writes, search/tuning, ACTIVE changes or account admission occur.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.research import daily_ridge_signal as frozen_ridge
from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_feature_model as model
from qtrade.research import factor_long_backtest as replay
from qtrade.research import factor_long_evaluation as evaluation
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import qlib_feature_model as qlib_model
from qtrade.research import signal_portfolio as portfolio
from qtrade.research.data_versions import file_hash
from qtrade.research.experiment_comparison import ArchiveInput, compare_archives
from qtrade.research.factor_registry import FactorRegistry, validate_definition
from qtrade.research.factor_strategy_contract import validate_strategy
from qtrade.research.strategy_contract import ready_dataset

SOURCES = ("src/qtrade/research/research_experiment.py", "scripts/run_research_experiment.py",
           *frozen_ridge.SOURCES, "src/qtrade/research/factor_model_forecast.py")


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("RESEARCH_EXPERIMENT_" + code)


def alpha_request(value: Any, calendar: list[str], binding: dict[str, Any]) -> dict[str, Any]:
    """An approved small data scope, independent of factor evaluation requests."""
    require(type(value) is dict and set(value) == {"instruments", "sessions"},
            "ALPHA_REQUEST_FIELDS")
    codes, days = value["instruments"], value["sessions"]
    require(type(codes) is list and 1 <= len(codes) <= 100
            and all(type(code) is str and re.fullmatch(r"(?:SH|SZ)\d{6}", code) for code in codes)
            and codes == sorted(set(codes)), "ALPHA_PILOT_UNIVERSE")
    require(type(days) is list and 7 <= len(days) <= 64
            and all(type(day) is str and day in calendar
                    and binding["start"] <= day <= binding["actual_end"] for day in days)
            and days == sorted(set(days))
            and days == calendar[calendar.index(days[0]):calendar.index(days[-1]) + 1],
            "ALPHA_PILOT_CONTIGUOUS_SESSIONS")
    return {"instruments": list(codes), "sessions": list(days)}


def _run_alpha_experiment(
    *, version_root: Path, data_database: Path, factor_database: Path,
    reference_definition: dict[str, Any], selection: dict[str, Any], output_root: Path,
    source_revision: str, maturity_at: datetime | None, parent_root: Path | None,
    parent_sha: str | None, command: list[str] | None,
) -> dict[str, Any]:
    """A separate recipe archive, followed by the shared portfolio/comparison stages."""
    require(parent_root is None and parent_sha is None, "ALPHA_FACTOR_PARENT_NOT_USED")
    limits = selection["budgets"]
    require(type(limits) is dict and set(limits) == {"evaluation", "model", "portfolio"}
            and limits["evaluation"] is None, "ALPHA_STAGE_BUDGET_FIELDS")
    qlib_model._budgets(limits["model"])
    replay._budgets(limits["portfolio"])
    reference = validate_strategy(reference_definition, verify_runtime_source=True)
    binding = ready_dataset(version_root, data_database)
    calendar = (version_root / "provider/calendars/day.txt").read_text().splitlines()
    request = alpha_request(selection["request"], calendar, binding)
    segments = selection["segments"]
    qlib_model._plan(segments, request["sessions"])
    chosen = next(row for row in segments if row["name"] == selection["portfolio_segment"])
    require(maturity_at is not None and maturity_at.tzinfo is not None
            and maturity_at <= datetime.now(UTC), "AWARE_NONFUTURE_MATURITY_REQUIRED")
    assert maturity_at is not None
    require(len(request["instruments"]) * len(request["sessions"]) * 158
            <= limits["model"]["feature_cells"], "ALPHA_APPROVED_FEATURE_CELL_BUDGET")
    repo = Path(__file__).resolve().parents[3]
    sources = {name: file_hash(repo / name) for name in SOURCES}
    output = evaluation._isolated_output(output_root,
                                        (repo, version_root, data_database, factor_database))
    summary: dict[str, Any] = {
        **AUTHORITY, "kind": "RESEARCH_EXPERIMENT_ORCHESTRATION",
        "experiment_id": "research-experiment-" + uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(), "selection": selection, "command": command,
        "source_revision": source_revision, "sources": sources, "data_binding": binding,
        "reference_settings_sha256": reference["evidence_sha256"],
        "maturity_at": maturity_at.isoformat(), "stages": [], "model_activation": False,
        "paper_admission": False, "active_model_mutation": False,
        "limitations": [*qlib_model.LIMITATIONS, "POSTHOC_RESEARCH_NOT_UNSEEN_PERFORMANCE",
                        "NO_FACTOR_EVALUATION_OR_REGISTERED_FACTOR_FEATURE_CLAIM"],
    }
    stage = "model"
    try:
        evaluation._write_json(output / "selection.json", selection)
        evaluation._write_json(output / "reference-definition.json", reference)
        for name in SOURCES:
            target = output / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write((repo / name).read_bytes())
        model_root = output / "model"
        fitted = qlib_model.fit_qlib_model(
            version_root=version_root, data_database=data_database,
            instruments=request["instruments"], segments=segments, budgets=limits["model"],
            output_root=model_root, source_revision=source_revision)
        sha = fitted["specification_sha256"]
        manifest_sha = file_hash(model_root / "manifest.json")
        summary["stages"].append({"stage": stage, "outcome": "COMPLETE", "root": "model",
                                  "signal_kind": qlib_model.KIND, "specification_sha256": sha,
                                  "manifest_sha256": manifest_sha})
        stage, run_root = "alpha158", output / "alpha158"
        row: dict[str, Any] = {"stage": stage, "root": stage,
                               "signal_kind": qlib_model.KIND, "factor_ref": None}
        rejected = False
        try:
            result = portfolio.run_signal_portfolio(
                version_root=version_root, data_database=data_database, registry=None,
                parent_root=model_root, parent_specification_sha256=sha,
                reference_definition=reference, signal_kind=qlib_model.KIND, factor_ref=None,
                common_feature_refs=[], decision_range=[chosen["start"], chosen["end"]],
                budgets=limits["portfolio"], model_root=model_root,
                model_specification_sha256=sha, output_root=run_root,
                source_revision=source_revision)
            row.update(outcome="COMPLETE", run_id=result["run_id"],
                       manifest_sha256=file_hash(run_root / "manifest.json"))
        except native.HeldMarkUnavailable:
            rejected = True
            row.update(outcome="REJECTED", error_class="HeldMarkUnavailable",
                       failure_sha256=file_hash(run_root / "failure.json"))
        summary["stages"].append(row)
        stage = "comparison"
        compared = compare_archives([ArchiveInput(run_root, model_root, sha, model_root, sha)],
                                    output=output / stage, source_revision=source_revision)
        summary["stages"].append({"stage": stage, "root": stage, "outcome": "COMPLETE",
                                  "comparison_id": compared["comparison_id"],
                                  "rows": len(compared["rows"]),
                                  "manifest_sha256": file_hash(output / stage / "manifest.json")})
        require(ready_dataset(version_root, data_database) == binding
                and qlib_model.verify_model_archive(model_root, specification_sha256=sha) == fitted
                and file_hash(model_root / "manifest.json") == manifest_sha
                and sources == {name: file_hash(repo / name) for name in SOURCES},
                "INPUT_OR_SOURCE_CHANGED")
        summary["outcome"] = "COMPLETE_WITH_REJECTIONS" if rejected else "COMPLETE"
        return summary
    except Exception as error:
        summary["outcome"] = "FAILED"
        summary["stages"].append({"stage": stage, "outcome": "FAILED",
                                  "error_class": type(error).__name__,
                                  "error_code": str(error) if re.fullmatch(
                                      r"[A-Z_0-9]+", str(error))
                                                else None})
        raise
    finally:
        summary["completed_at"] = datetime.now(UTC).isoformat()
        evaluation._write_json(output / "orchestration-summary.json", summary)


def run_research_experiment(
    *,
    version_root: Path,
    data_database: Path,
    factor_database: Path,
    reference_definition: dict[str, Any],
    selection: dict[str, Any],
    output_root: Path,
    source_revision: str,
    maturity_at: datetime | None = None,
    parent_root: Path | None = None,
    parent_specification_sha256: str | None = None,
    command: list[str] | None = None,
    frozen_model_root: Path | None = None,
    frozen_model_specification_sha256: str | None = None,
    frozen_model_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Run each factor and optional fixed Ridge on the same complete feature panel.

    Selection: mode, original request, chronological segments, portfolio_segment,
    budgets {evaluation, model (null for FACTOR_ONLY), portfolio}. Reused parents
    must match the request's data/decision scope and READY binding; factor refs
    may be an explicit ordered exact subset. Original refs/split remain recorded
    separately. The explicitly selected new split controls Ridge fit
    and the common portfolio range, never automatic test selection.
    """
    daily._disabled()
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    require(
        type(selection) is dict
        and set(selection) == {"mode", "request", "segments", "portfolio_segment", "budgets"}
        and selection["mode"] in {"FACTOR_ONLY", "RIDGE", qlib_model.KIND}
        and selection["portfolio_segment"] in {"valid", "test"},
        "SELECTION_FIELDS",
    )
    selection = daily._copy(selection)
    reuse_model = frozen_model_root is not None
    require((frozen_model_specification_sha256 is not None) == reuse_model
            and (frozen_model_manifest_sha256 is not None) == reuse_model,
            "EXACT_FROZEN_MODEL_REFERENCE")
    require(not reuse_model or selection["mode"] == "RIDGE" and parent_root is not None,
            "FROZEN_MODEL_REQUIRES_RIDGE_AND_ORIGINAL_PARENT")
    if selection["mode"] == qlib_model.KIND:
        return _run_alpha_experiment(
            version_root=version_root, data_database=data_database, factor_database=factor_database,
            reference_definition=reference_definition, selection=selection, output_root=output_root,
            source_revision=source_revision, maturity_at=maturity_at, parent_root=parent_root,
            parent_sha=parent_specification_sha256, command=command)
    limits = selection["budgets"]
    require(
        type(limits) is dict and set(limits) == {"evaluation", "model", "portfolio"},
        "STAGE_BUDGET_FIELDS",
    )
    evaluation._budgets(limits["evaluation"])
    replay._budgets(limits["portfolio"])
    if selection["mode"] == "RIDGE":
        model._budgets(limits["model"])
    else:
        require(limits["model"] is None, "UNUSED_MODEL_BUDGET_MUST_BE_NULL")
    reference = validate_strategy(reference_definition, verify_runtime_source=True)
    registry = FactorRegistry(factor_database, read_only=True)
    binding = ready_dataset(version_root, data_database)
    reused = parent_root is not None
    require(reused == (parent_specification_sha256 is not None), "EXACT_REUSE_REFERENCE")
    manifest: dict[str, Any] | None = None
    original: dict[str, Any] | None = None
    if parent_root is not None:
        manifest = evaluation.verify_long_archive(
            parent_root, specification_sha256=parent_specification_sha256
        )
        original = evaluation._read_json(parent_root / "specification.json")
        inherited = datetime.fromisoformat(original["maturity_at"])
        require(maturity_at is None or maturity_at == inherited, "REUSE_MATURITY_MISMATCH")
        maturity_at = inherited
        require(original["data_binding"] == binding, "REUSE_REQUEST_OR_BINDING_MISMATCH")
    require(
        maturity_at is not None
        and maturity_at.tzinfo is not None
        and maturity_at.utcoffset() is not None
        and maturity_at <= datetime.now(UTC),
        "AWARE_NONFUTURE_MATURITY_REQUIRED",
    )
    assert maturity_at is not None
    request = daily._request(selection["request"], maturity_at)
    if original is not None:
        parent_request = original["request"]
        require(
            {key: value for key, value in request.items() if key != "ordered_factor_refs"}
            == {key: value for key, value in parent_request.items() if key != "ordered_factor_refs"}
            and all(
                ref in parent_request["ordered_factor_refs"]
                for ref in request["ordered_factor_refs"]
            ),
            "REUSE_REQUEST_OR_BINDING_MISMATCH",
        )
    segments = model._segments(selection["segments"], {"request": request})
    refs = request["ordered_factor_refs"]
    frozen_manifest = None
    if frozen_model_root is not None:
        assert parent_root is not None
        assert frozen_model_specification_sha256 is not None
        assert frozen_model_manifest_sha256 is not None
        frozen_manifest, frozen_spec = frozen_ridge._pinned_model(
            frozen_model_root, frozen_model_specification_sha256, frozen_model_manifest_sha256)
        require(frozen_spec["data_binding"] == binding
                and frozen_spec["ordered_factor_refs"] == refs
                and frozen_spec["segments"] == segments
                and Path(frozen_spec["parent"]["root"]).resolve() == parent_root.resolve()
                and frozen_spec["parent"]["specification_sha256"] == parent_specification_sha256
                and frozen_spec["parent"]["manifest_sha256"]
                    == file_hash(parent_root / "manifest.json"), "FROZEN_MODEL_SCOPE_MISMATCH")
    for ref in refs:
        validate_definition(registry.get(ref), verify_runtime_source=True)
    chosen = next(row for row in segments if row["name"] == selection["portfolio_segment"])
    span = [chosen["start"], chosen["end"]]
    repo = Path(__file__).resolve().parents[3]
    sources = {name: file_hash(repo / name) for name in SOURCES}
    protected = (
        repo,
        version_root,
        data_database,
        factor_database,
        *((parent_root,) if parent_root is not None else ()),
        *((frozen_model_root,) if frozen_model_root is not None else ()),
    )
    output = evaluation._isolated_output(output_root, protected)
    summary: dict[str, Any] = {
        **AUTHORITY,
        "kind": "RESEARCH_EXPERIMENT_ORCHESTRATION",
        "experiment_id": "research-experiment-" + uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        "selection": selection,
        "command": command,
        "source_revision": source_revision,
        "sources": sources,
        "data_binding": binding,
        "reference_settings_sha256": reference["evidence_sha256"],
        "maturity_at": maturity_at.isoformat(),
        "stages": [],
        "model_activation": False,
        "paper_admission": False,
        "active_model_mutation": False,
        "limitations": [
            "FIXED_ALPHA_1_NO_TUNING_OR_AUTOMATIC_TEST_SELECTION",
            "POSTHOC_RESEARCH_NOT_UNSEEN_PERFORMANCE",
            "STAGE_BUDGETS_CHECKED_AT_BOUNDARIES_NOT_HARD_PROCESS_LIMITS",
            "COMPARISON_USES_EXISTING_32MB_RESULT_BOUND_NO_EXTRA_RESOURCE_ENFORCEMENT",
        ],
    }
    stage_name = "evaluation"
    try:
        evaluation._write_json(output / "selection.json", selection)
        evaluation._write_json(output / "reference-definition.json", reference)
        for name in SOURCES:
            target = output / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write((repo / name).read_bytes())
        if parent_root is None:
            parent_root = output / "evaluation"
            manifest = evaluation.evaluate_long(
                version_root=version_root,
                data_database=data_database,
                registry=registry,
                request=request,
                segments=segments,
                budgets=limits["evaluation"],
                output_root=parent_root,
                source_revision=source_revision,
                now=maturity_at,
            )
        assert manifest is not None
        parent_sha = manifest["specification_sha256"]
        parent_manifest_sha = file_hash(parent_root / "manifest.json")
        parent_spec = evaluation._read_json(parent_root / "specification.json")
        summary["stages"].append(
            {
                "stage": stage_name,
                "outcome": "REUSED" if reused else "COMPLETE",
                "root": str(parent_root.resolve()),
                "specification_sha256": parent_sha,
                "manifest_sha256": parent_manifest_sha,
                "original_segments": parent_spec["segments"],
                "original_ordered_factor_refs": parent_spec["request"]["ordered_factor_refs"],
            }
        )
        model_root, model_sha = None, None
        if selection["mode"] == "RIDGE":
            stage_name, model_root = "model", frozen_model_root or output / "model"
            fitted = frozen_manifest if frozen_manifest is not None else model.fit_factor_model(
                parent_root=parent_root,
                parent_specification_sha256=parent_sha,
                version_root=version_root,
                data_database=data_database,
                registry=registry,
                ordered_factor_refs=refs,
                segments=segments,
                budgets=limits["model"],
                output_root=model_root,
                source_revision=source_revision,
            )
            model_sha = fitted["specification_sha256"]
            summary["stages"].append(
                {
                    "stage": stage_name,
                    "outcome": "REUSED" if reuse_model else "COMPLETE",
                    "root": str(model_root.resolve()) if reuse_model else "model",
                    "specification_sha256": model_sha,
                    "manifest_sha256": file_hash(model_root / "manifest.json"),
                }
            )
        inputs, rejected = [], 0
        signals = [(f"factor-{index:02d}", "FACTOR_PARENT", ref) for index, ref in enumerate(refs)]
        if model_root is not None:
            signals.append(("ridge", "FACTOR_RIDGE", None))
        for stage_name, kind, ref in signals:
            run_root = output / stage_name
            row: dict[str, Any] = {
                "stage": stage_name,
                "root": stage_name,
                "signal_kind": kind,
                "factor_ref": ref,
            }
            try:
                result = portfolio.run_signal_portfolio(
                    version_root=version_root,
                    data_database=data_database,
                    registry=registry,
                    parent_root=parent_root,
                    parent_specification_sha256=parent_sha,
                    reference_definition=reference,
                    signal_kind=kind,
                    factor_ref=ref,
                    common_feature_refs=refs,
                    decision_range=span,
                    budgets=limits["portfolio"],
                    model_root=model_root if kind == "FACTOR_RIDGE" else None,
                    model_specification_sha256=model_sha if kind == "FACTOR_RIDGE" else None,
                    output_root=run_root,
                    source_revision=source_revision,
                )
                row.update(
                    outcome="COMPLETE",
                    run_id=result["run_id"],
                    manifest_sha256=file_hash(run_root / "manifest.json"),
                )
            except native.HeldMarkUnavailable:
                # The original engine has already archived its exact rejected
                # exposure. Preserve it as a failure card, never a zero return.
                row.update(
                    outcome="REJECTED",
                    error_class="HeldMarkUnavailable",
                    failure_sha256=file_hash(run_root / "failure.json"),
                )
                rejected += 1
            summary["stages"].append(row)
            inputs.append(
                ArchiveInput(
                    run_root,
                    parent_root,
                    parent_sha,
                    model_root if kind == "FACTOR_RIDGE" else None,
                    model_sha if kind == "FACTOR_RIDGE" else None,
                )
            )
        stage_name = "comparison"
        compared = compare_archives(
            inputs, output=output / stage_name, source_revision=source_revision
        )
        summary["stages"].append(
            {
                "stage": stage_name,
                "root": stage_name,
                "outcome": "COMPLETE",
                "comparison_id": compared["comparison_id"],
                "rows": len(compared["rows"]),
                "manifest_sha256": file_hash(output / stage_name / "manifest.json"),
            }
        )
        require(
            ready_dataset(version_root, data_database) == binding
            and file_hash(parent_root / "manifest.json") == parent_manifest_sha
            and sources == {name: file_hash(repo / name) for name in SOURCES},
            "INPUT_OR_SOURCE_CHANGED",
        )
        require(frozen_model_root is None or file_hash(frozen_model_root / "manifest.json")
                == frozen_model_manifest_sha256, "FROZEN_MODEL_CHANGED")
        summary["outcome"] = "COMPLETE_WITH_REJECTIONS" if rejected else "COMPLETE"
        return summary
    except Exception as error:
        summary["outcome"] = "FAILED"
        summary["stages"].append(
            {
                "stage": stage_name,
                "outcome": "FAILED",
                "error_class": type(error).__name__,
                "error_code": str(error) if re.fullmatch(r"[A-Z_0-9]+", str(error)) else None,
            }
        )
        raise
    finally:
        summary["completed_at"] = datetime.now(UTC).isoformat()
        evaluation._write_json(output / "orchestration-summary.json", summary)
