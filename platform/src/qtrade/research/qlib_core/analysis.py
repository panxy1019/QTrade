"""Read-only native Recorder analysis over its physically verified projections.

The native verifier owns Recorder/artifact admission. Reused pure eligibility and
factor summary functions own their established product schema; this adapter does
not use the old archive/FactorRegistry admission envelope or initialize Qlib.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from qtrade.research import combinatorial_diagnostics as eligibility
from qtrade.research import combinatorial_factor_analysis as factor_analysis
from qtrade.research import research_analysis as controller
from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_jobs import safe_error, write_once
from qtrade.research.qlib_core import data, runner
from qtrade.research.qlib_core.contract import read_json, require
from qtrade.research.workflow import digest

SOURCE_FILES = (
    "src/qtrade/research/qlib_core/analysis.py",
    "src/qtrade/research/combinatorial_diagnostics.py",
    "src/qtrade/research/combinatorial_factor_analysis.py",
    "src/qtrade/research/factor_evaluation.py",
    "src/qtrade/research/factor_library_evaluation.py",
    "src/qtrade/research/research_analysis.py",
)
LIMITATIONS = [
    "DESCRIPTIVE_OBSERVED_HISTORY_NOT_UNSEEN_OR_FORWARD_VALIDATION",
    "FLOAT64_MATRIX_DIAGNOSTICS_NOT_ORIGINAL_DECIMAL_REPORT_ARITHMETIC",
    "GROSS_CLOSE_LABEL_GROUPS_NOT_EXECUTABLE_NEXT_OPEN_RETURNS",
    "PAIRWISE_COMPLETE_TRAIN_ONLY_CORRELATIONS_NO_FACTOR_SELECTION",
    "NO_MODEL_FIT_PREDICTION_PORTFOLIO_REPLAY_OR_ACCOUNT_AUTHORITY",
]


def _sources() -> dict[str, str]:
    repository = Path(__file__).resolve().parents[4]
    return {name: file_hash(repository / name) for name in SOURCE_FILES}


def _text(value: Any) -> str | None:
    import numpy as np

    return str(float(value)) if np.isfinite(value) else None


def _column_correlation(left: Any, right: Any) -> tuple[Any, Any, Any, Any]:
    """Pairwise finite, centered column correlations without stock Python loops."""
    import numpy as np

    mask = np.isfinite(left) & np.isfinite(right)
    counts = mask.sum(axis=0)
    denominator = np.maximum(counts, 1)
    mean_left = np.where(mask, left, 0).sum(axis=0) / denominator
    mean_right = np.where(mask, right, 0).sum(axis=0) / denominator
    a, b = np.where(mask, left - mean_left, 0), np.where(mask, right - mean_right, 0)
    aa, bb = (a * a).sum(axis=0), (b * b).sum(axis=0)
    divisor = np.sqrt(aa * bb)
    result = np.full(left.shape[1], np.nan)
    np.divide((a * b).sum(axis=0), divisor, out=result, where=divisor > 0)
    return np.clip(result, -1, 1), counts, aa == 0, bb == 0


def _factor_day(day: Any, segment: str, values: Any, fields: Any,
                end: str) -> list[dict[str, Any]]:
    import numpy as np
    import pandas as pd

    raw = values.to_numpy(dtype=float)
    score = fields["score_eligible"].to_numpy(dtype=bool)
    learn = fields.get("learning_eligible", fields["train_eligible"]).to_numpy(dtype=bool)
    require(bool((~learn | score).all()), "ANALYSIS_LEARNING_IMPLIES_SCORE")
    labels = fields["label"].to_numpy(dtype=float)
    endpoint = pd.to_datetime(fields["label_endpoint"])
    endpoint_ok = (endpoint.notna() & (endpoint > day) & (endpoint <= pd.Timestamp(end))).to_numpy()
    finite = np.isfinite(raw)
    before_purge = finite & score[:, None] & learn[:, None] & np.isfinite(labels[:, None])
    paired = before_purge & endpoint_ok[:, None]
    selected = np.where(paired, raw, np.nan)
    targets = np.where(paired, labels[:, None], np.nan)
    pearson, counts, constant_feature, constant_label = _column_correlation(selected, targets)
    rank_values = pd.DataFrame(selected).rank(axis=0, method="average").to_numpy()
    rank_labels = pd.DataFrame(targets).rank(axis=0, method="average").to_numpy()
    spearman = _column_correlation(rank_values, rank_labels)[0]
    # Stable input order is lexical instrument order. Stable sort therefore gives
    # precisely the established (factor value, instrument) tie ordering.
    order = np.argsort(np.where(paired, raw, np.inf), axis=0, kind="stable")
    ordered_labels = np.take_along_axis(np.broadcast_to(labels[:, None], raw.shape), order, axis=0)
    positions = np.arange(len(values))[:, None]
    group_numbers = ((positions + 1) * factor_analysis.QUANTILES - 1) // np.maximum(counts, 1)
    group_means, group_counts = [], []
    for group in range(factor_analysis.QUANTILES):
        members = (positions < counts) & (group_numbers == group)
        sizes = members.sum(axis=0)
        sums = np.where(members, ordered_labels, 0).sum(axis=0)
        means = np.full(len(values.columns), np.nan)
        np.divide(sums, sizes, out=means, where=sizes > 0)
        group_means.append(means)
        group_counts.append(sizes)
    rows = []
    for column in range(len(values.columns)):
        count = int(counts[column])
        reason = ("INSUFFICIENT_PAIRS" if count < factor_analysis.MIN_IC_PAIRS else
                  "CONSTANT_LEFT" if constant_feature[column] else
                  "CONSTANT_RIGHT" if constant_label[column] else None)
        groups_allowed = count >= factor_analysis.MIN_IC_PAIRS and not constant_feature[column]
        groups = [{"group": group + 1, "count": int(group_counts[group][column]),
                   "mean_label": _text(group_means[group][column])}
                  for group in range(factor_analysis.QUANTILES)] if groups_allowed else []
        rows.append({"session": str(day.date()), "segment": segment,
                     "candidates": len(values), "pairs": count,
                     "ic": _text(pearson[column]) if reason is None else None,
                     "rank_ic": _text(spearman[column]) if reason is None else None,
                     "correlation_reason": reason, "groups": groups,
                     "groups_reason": None if groups else "CONSTANT_FACTOR"
                     if constant_feature[column] and count >= factor_analysis.MIN_IC_PAIRS
                     else "INSUFFICIENT_PAIRS",
                     "long_short_spread": _text(group_means[-1][column] - group_means[0][column])
                     if groups else None,
                     "top_group_turnover": None, "turnover_reason": "NO_ADJACENT_VALID_TOP_GROUP",
                     "candidate_rows": len(values), "score_eligible_rows": int(score.sum()),
                     "finite_feature_rows": int(finite[:, column].sum()),
                     "score_eligible_feature_rows": int((score & finite[:, column]).sum()),
                     "finite_label_rows": int(np.isfinite(labels).sum()),
                     "purged_label_rows": int(before_purge[:, column].sum() - count),
                     "valid_pairs": count})
    return rows


def _matrix_series(matrices: Any) -> list[dict[str, Any]]:
    """Aggregate all train pairs together, retaining no pair-by-stock lists."""
    import numpy as np

    finite = np.isfinite(matrices)
    counts = finite.sum(axis=0)
    means = np.full(counts.shape, np.nan)
    np.divide(np.where(finite, matrices, 0).sum(axis=0), counts, out=means, where=counts > 0)
    deviations = np.full(counts.shape, np.nan)
    squares = np.where(finite, matrices - means, 0) ** 2
    np.divide(squares.sum(axis=0), counts - 1, out=deviations, where=counts > 1)
    deviations = np.sqrt(deviations)
    positive = np.full(counts.shape, np.nan)
    np.divide((finite & (matrices > 0)).sum(axis=0), counts, out=positive, where=counts > 0)
    rows = []
    for position in range(len(counts)):
        count = int(counts[position])
        deviation = deviations[position]
        reason = "INSUFFICIENT_DAYS" if count < 2 else (
            "ZERO_SAMPLE_STANDARD_DEVIATION" if deviation == 0 else None)
        rows.append({"valid_days": count, "mean": _text(means[position]),
                     "sample_std_ddof1": _text(deviation),
                     "ir": _text(means[position] / deviation) if reason is None else None,
                     "ir_reason": reason, "positive_fraction": _text(positive[position])})
    return rows


def factor_frames(spec: dict[str, Any], factors: Any, fields: Any,
                  factor_refs: list[dict[str, Any]]) -> dict[str, Any]:
    """Vectorized daily factor diagnostics and pairwise-complete train matrices."""
    import numpy as np

    require(factors.index.equals(fields.index) and factors.index.is_unique
            and factors.index.is_monotonic_increasing, "ANALYSIS_FACTOR_GRID")
    order = list(factors.columns)
    require(order == spec["factor_ids"] and len(order) == len(factor_refs), "ANALYSIS_FACTOR_ORDER")
    segments = data.normalize_segments(spec["segments"])
    per_factor: list[list[dict[str, Any]]] = [[] for _ in order]
    triangle = np.triu_indices(len(order), k=1)
    train_pearson, train_spearman = [], []
    observed_days = []
    for day, positions in factors.groupby(level="datetime", sort=True).indices.items():
        text = str(day.date())
        segment = next((name for name, (start, end) in segments.items()
                        if start <= text <= end), None)
        if segment is None:
            continue
        values, selected_fields = factors.iloc[positions], fields.iloc[positions]
        for name in ("score_eligible", "learning_eligible", "train_eligible"):
            if name in selected_fields:
                require(str(selected_fields[name].dtype) == "bool"
                        and selected_fields[name].notna().all(), "ANALYSIS_BOOLEAN_MASK")
        rows = _factor_day(day, segment, values, selected_fields, segments[segment][1])
        for column, row in enumerate(rows):
            per_factor[column].append(row)
        if segment == "train":
            panel = values.where(selected_fields["score_eligible"], axis=0)
            train_pearson.append(panel.corr(method="pearson", min_periods=2).to_numpy()[triangle])
            train_spearman.append(panel.corr(method="spearman", min_periods=2).to_numpy()[triangle])
        observed_days.append(text)
    require(bool(observed_days) and bool(train_pearson), "ANALYSIS_OBSERVED_TRAIN_REQUIRED")
    reports = []
    for alias, days in zip(order, per_factor, strict=True):
        split = {}
        for name, bounds in segments.items():
            selected = [row for row in days if row["segment"] == name]
            years = sorted({row["session"][:4] for row in selected})
            split[name] = {"bounds": bounds,
                           "history_classification": "OBSERVED_TEST_NOT_UNSEEN" if name == "test"
                           else "TRAIN_HISTORY" if name == "train" else "VALIDATION_HISTORY",
                           **factor_analysis._summary(selected),
                           "annual_stability": [{"year": int(year), **factor_analysis._summary(
                               [row for row in selected if row["session"].startswith(year)])}
                               for year in years]}
        # Daily detail is derivable from pinned physical inputs. Omitting it here
        # keeps a 158-factor report bounded while preserving every aggregate.
        reports.append({"alias": alias, "segments": split})
    pearson = _matrix_series(np.asarray(train_pearson))
    spearman = _matrix_series(np.asarray(train_spearman))
    pairs = [{"left": order[left], "right": order[right], "pearson": pearson[position],
              "spearman": spearman[position],
              "train_redundant": abs(float(spearman[position]["mean"])) >= 0.9
              if spearman[position]["mean"] is not None else None,
              "redundancy_action": "KEEP_ALL_PREDECLARED_FACTORS"}
             for position, (left, right) in enumerate(zip(*triangle, strict=True))]
    return {"schema_version": "qtrade.qlib-core-factor-analysis.v1",
            "state": "COMPLETE_SIDECAR_FACTOR_DIAGNOSTICS", "factors": reports,
            "train_correlations": pairs, "ordered_factor_ids": order,
            "feature_set_id": spec.get("feature_set_id", "legacy9"), "factor_refs": factor_refs,
            "observed_decision_sessions": len(observed_days),
            "numeric_policy": "FLOAT64_PAIRWISE_COMPLETE_CENTERED_CORRELATIONS_AVERAGE_TIED_RANKS",
            "daily_pair_objects_materialized": False, "limitations": list(LIMITATIONS)}


def analyze_verified_job(service: Any, identity: str, checked: dict[str, Any], output: Path, *,
                         recheck: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """One create-only sidecar; never deserialize Recorder models or run execution."""
    import pandas as pd

    output = controller._output(service, output)
    archive = service.output / identity
    verified = runner.verify_result(archive)
    spec = read_json(archive / "spec.json")
    preparation = Path(spec["preparation_root"]).resolve()
    require(not output.is_relative_to(preparation) and not preparation.is_relative_to(output),
            "ANALYSIS_PREPARATION_DISJOINT")
    native = checked["result"]
    require(verified["run_id"] == native["run_id"]
            and verified["state"] in {"COMPLETE_RESEARCH_ONLY", "COMPLETE_WITH_REJECTIONS"},
            "ANALYSIS_NATIVE_RUN")
    before = controller._archive_snapshot(archive)
    sources = _sources()
    result_pin = file_hash(archive / "result.json")
    binding = {"job_id": identity, "source_run_id": native["run_id"],
               "profile_sha256": service.profile_sha256,
               "native_result_file_sha256": result_pin,
               "native_queue_result_sha256": digest(native),
               "analysis_controller_sha256": sources[SOURCE_FILES[0]]}
    output.mkdir(parents=True, exist_ok=False)
    write_once(output / "input-binding.json", binding)
    try:
        frozen = read_json(archive / "model/frozen.json")
        dataset_root = Path(service.datasets[checked["spec"]["dataset_id"]]["root"])
        receipt = data.verify_preparation(preparation, spec["preparation_sha256"], dataset_root)
        frames = pd.read_parquet(archive / "inputs/factors.parquet")
        fields = pd.read_parquet(archive / "inputs/eligibility-labels.parquet")
        status = pd.read_parquet(archive / "inputs/execution-status.parquet")
        scores = pd.read_parquet(archive / "scores.parquet")["score"]
        effective = {**spec, "factor_ids": list(frames.columns)}
        identity_contract = frozen["identity"]
        require(effective["factor_ids"] == identity_contract["factor_ids"]
                and len(identity_contract["factor_refs"]) == len(frames.columns),
                "ANALYSIS_FROZEN_FEATURE_IDENTITY")
        if spec["feature_set_id"] == "composed_v1":
            from .feature_registry import resolve_prepared_metadata

            selected = resolve_prepared_metadata(spec, receipt["feature_sets"])
        else:
            selected = receipt["feature_sets"][spec["feature_set_id"]]
        mapping = dict(zip(selected["factor_ids"], selected["factor_refs"], strict=True))
        require([mapping[name] for name in frames.columns] == identity_contract["factor_refs"],
                "ANALYSIS_PREPARED_FACTOR_REFS")
        used: dict[str, Any] = {}
        quotes, missing = eligibility._provider(preparation, receipt["files"], status,
                                               receipt["calendar"], used)
        reasons, reason_binding = eligibility._source_reasons(
            dataset_root, receipt["dataset"], status)
        require(reason_binding["state"] == "BOUND", "ANALYSIS_SOURCE_REASONS")
        diagnostics = eligibility.diagnose_frames(effective, frames, fields, status, scores,
                                                  receipt["calendar"], quotes, reasons)
        require(diagnostics["fit_rows"] == native["train_rows"]
                and diagnostics["prediction_rows"] == native["prediction_rows"]
                and diagnostics["fit_index_sha256"] == identity_contract["fit_index_sha256"],
                "ANALYSIS_ACTUAL_COUNTS")
        (output / "eligibility").mkdir()
        write_once(output / "eligibility/diagnostics.json", {
            **diagnostics, "run_id": native["run_id"], "source_binding": reason_binding,
            "missing_provider_fields": missing, "preparation_id": receipt["preparation_id"]})
        factors = factor_frames(effective, frames, fields, identity_contract["factor_refs"])
        (output / "factors").mkdir()
        write_once(output / "factors/factor-analysis.json", {
            **factors, "source_run_id": native["run_id"], "analysis_sources": sources})
        require(recheck()["result"] == native and runner.verify_result(archive) == verified
                and controller._archive_snapshot(archive) == before
                and _sources() == sources, "ANALYSIS_INPUT_CHANGED")
        files = {name: {"bytes": (output / name).stat().st_size,
                        "sha256": file_hash(output / name)} for name in (
            "input-binding.json", "eligibility/diagnostics.json", "factors/factor-analysis.json")}
        body = {"schema_version": controller.SCHEMA, "state": "COMPLETE_RESEARCH_ANALYSIS",
                **binding, "native_state": checked["state"], "files": files,
                "fit_rows": native["train_rows"], "prediction_rows": native["prediction_rows"],
                "ordered_factor_ids": factors["ordered_factor_ids"],
                "feature_set_id": factors["feature_set_id"],
                "factor_refs": factors["factor_refs"], "analysis_sources": sources,
                "whole_native_archive_unchanged": True, "model_fit_performed": False,
                "prediction_performed": False, "portfolio_replay_performed": False,
                "rank": None, "observation_class": "OBSERVED_HISTORY_DEVELOPMENT_VALIDATION",
                "live_trading_enabled": False, "paper_admission": False}
        report = {**body, "analysis_id": digest(body)}
        write_once(output / "analysis.json", report)
        return report
    except Exception as error:
        write_once(output / "analysis-failure.json", {
            "schema_version": controller.SCHEMA, "state": "FAILED", **binding,
            "error_class": type(error).__name__, "error_code": safe_error(error),
            "metrics": None, "automatic_retry": False, "native_result_rewritten": False})
        raise
