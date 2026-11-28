"""Bounded P4 factor research over the existing P3 native accounts.

Source/gap audit. native9 already contains the two frozen factor values. P3's
stage controller supplies isolated workers, resource receipts and native account
execution. Its summary reader reconciles cash, positions, fees and Recorder
artifacts. This module prepares scores, applies the approved experiment budget
and reports saved signal/risk evidence. It performs no model fitting.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

FACTORS = ("momentum20", "reversal5")
SCHEMA = "qtrade.personal-p4-factor-research.v1"
SOURCE_FILES = (
    "src/qtrade/research/personal_p4_research.py",
    "scripts/run_personal_p4_research.py",
    "scripts/run_personal_p3_stages.py",
    "src/qtrade/research/personal_p3_execution.py",
    "src/qtrade/research/personal_p3_strategy.py",
)


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_P4_RESEARCH_" + reason)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _stages() -> Any:
    from scripts import run_personal_p3_stages

    return run_personal_p3_stages


def common_scores(features: Any, reference: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Freeze membership using existing scores and both features before labels."""
    import numpy as np

    for frame in (features, reference):
        require(frame.index.names == ["datetime", "instrument"]
                and frame.index.is_unique and frame.index.is_monotonic_increasing,
                "SORTED_UNIQUE_SCORE_GRID")
    require(set(FACTORS) <= set(features.columns) and "score" in reference, "SCORE_COLUMNS")
    require(np.isfinite(reference["score"]).all(), "REFERENCE_FINITE")
    selected = features.reindex(reference.index)[list(FACTORS)]
    finite = np.isfinite(selected.to_numpy()).all(axis=1)
    panel = selected.loc[finite]
    require(len(panel) > 0, "EMPTY_COMMON_PANEL")
    expected_days = reference.index.get_level_values("datetime").unique()
    require(panel.index.get_level_values("datetime").unique().equals(expected_days),
            "COMMON_PANEL_LOST_SESSION")
    coverage = dict(
        reference_rows=len(reference), common_rows=len(panel),
        dropped_rows=int((~finite).sum()),
        missing_by_factor={name: int((~np.isfinite(selected[name])).sum()) for name in FACTORS},
        feature_rows_outside_reference=len(features.index.difference(reference.index)),
        future_label_used_for_membership=False,
        reference_replay_required=not bool(finite.all()),
    )
    scores = {name: panel[name].rename("score").to_frame() for name in FACTORS}
    scores["M4"] = reference.loc[panel.index, ["score"]]
    return scores, coverage


def select_stress(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict 2025 profit, non-inferior 2025 DD, full DD strictly below 10%."""
    indexed = {(row["model_id"], row["period"]): row for row in metrics}
    baseline = indexed.get(("M4", "valid"))
    if baseline is None:
        return dict(selected_factor=None, state="REFERENCE_INCOMPLETE", candidates=[])
    candidates = []
    for name in FACTORS:
        valid, continuous = indexed.get((name, "valid")), indexed.get((name, "continuous"))
        if valid is None or continuous is None:
            candidates.append(dict(factor=name, eligible=False, reason="INCOMPLETE_ECONOMIC_PATH"))
            continue
        tests = dict(
            strictly_higher_2025_profit=Decimal(valid["net_profit_cny"])
            > Decimal(baseline["net_profit_cny"]),
            noninferior_2025_drawdown=Decimal(valid["maximum_drawdown"])
            <= Decimal(baseline["maximum_drawdown"]),
            continuous_drawdown_below_10pct=Decimal(continuous["maximum_drawdown"])
            < Decimal("0.10"),
        )
        candidates.append(dict(factor=name, eligible=all(tests.values()), tests=tests))
    winners = [row["factor"] for row in candidates if row["eligible"]]
    winners.sort(key=lambda name: (
        -Decimal(indexed[(name, "valid")]["net_profit_cny"]),
        Decimal(indexed[(name, "valid")]["maximum_drawdown"]), name,
    ))
    return dict(
        selected_factor=winners[0] if winners else None,
        state="TWO_FIXED_STRESSES_REQUIRED" if winners else "NO_FACTOR_QUALIFIED",
        candidates=candidates,
        extra_slippage_bps_per_side=[5, 10] if winners else [],
        tie_breaker="2025_PROFIT_DESC_THEN_DRAWDOWN_ASC_THEN_FACTOR_NAME_ASC",
        history_previously_observed=True,
    )


def plan_research(*, source: Path, qpy: Path, features_path: Path,
                  reference_root: Path, actions_descriptor: Path, output: Path,
                  parallel: int = 1) -> dict[str, Any]:
    """Pin inputs, emit unchanged factor values and exactly two base requests."""
    import pandas as pd

    stages = _stages()
    source, qpy = source.resolve(), qpy.resolve()
    features_path, reference_root = features_path.resolve(), reference_root.resolve()
    actions_descriptor, output = actions_descriptor.resolve(), output.resolve()
    require(not output.exists() and source.is_dir() and qpy.is_file(), "NEW_OUTPUT_AND_RUNTIME")
    require(parallel in (1, 2), "PARALLELISM")
    request_path = reference_root / "requests" / "ma60.json"
    request = read_json(request_path)
    require(request["model_id"] == "M4" and request["policy_ids"] == ["S1"]
            and request["market_filter"] is True
            and request.get("extra_slippage_bps_per_side", 0) == 0
            and request["unknown_bucket_cap"] == "0.50", "REFERENCE_S1_MA60")
    contract_path = reference_root / "paths" / "ma60" / "S1" / "contract.json"
    contract = read_json(contract_path)
    require(contract["initial_cash_cny"] == "30000"
            and contract["max_positive_positions"] == 3
            and contract["rebalance_sessions"] == 10
            and contract["risk"]["warning_drawdown"] == "0.05"
            and contract["risk"]["stop_new_drawdown"] == "0.07"
            and contract["risk"]["halt_drawdown"] == "0.08"
            and contract["risk"]["drawdown_budget"] == "0.10"
            and contract["risk_high_water_reset"] is False
            and contract["live_trading_enabled"] is False, "FROZEN_ACCOUNT_CONTRACT")
    sessions = request["execution_sessions"]
    require(len(sessions) == 440 and sessions == sorted(set(sessions))
            and sessions[0] == "2025-01-02" and sessions[-1] == "2026-10-29",
            "FIXED_440_SESSION_WINDOW")
    actions = read_json(actions_descriptor)
    require(actions == request["corporate_actions"], "SAME_CORPORATE_ACTIONS")
    preparation = Path(request["preparation_root"])
    receipt_path = features_path.parent / "features.json"
    receipt = read_json(receipt_path)
    require(stages.sha256(features_path) == receipt["files"]["native9.parquet"],
            "NATIVE9_FEATURE_PIN")
    require(receipt["parent_inputs_sha256"][str(preparation / "market-preparation.json")]
            == request["preparation_sha256"], "SAME_FEATURE_PREPARATION")
    prediction_path = Path(request["prediction_path"])
    require(stages.sha256(prediction_path) == request["prediction_sha256"], "M4_PREDICTION_PIN")
    labels_path = features_path.parent / "labels.parquet"
    require(stages.sha256(labels_path) == receipt["files"]["labels.parquet"], "LABEL_PIN")
    retained = [source, features_path.parent, reference_root, preparation,
                Path(actions["root"]), Path(request["readiness_path"]).parent]
    if request.get("regulatory_risk"):
        retained.append(Path(request["regulatory_risk"]["root"]))
    require(all(not output.is_relative_to(path) and not path.is_relative_to(output)
                for path in retained), "OUTPUT_INPUT_OVERLAP")
    scores, coverage = common_scores(
        pd.read_parquet(features_path), pd.read_parquet(prediction_path))
    output.mkdir(parents=True)
    for folder in ("requests", "jobs", "logs", "runtime", "scores", "paths"):
        (output / folder).mkdir()
    inputs = [features_path, receipt_path, labels_path, request_path,
              reference_root / "paths" / "ma60" / "acceptance.json", actions_descriptor,
              contract_path]
    plan = dict(
        schema_version=SCHEMA, created_at=stages.now(), source=str(source), qpy=str(qpy),
        output=str(output), parallelism=parallel, valid_end="2025-12-31",
        reference_root=str(reference_root), features_path=str(features_path),
        labels_path=str(labels_path), common_request=request, coverage=coverage,
        read_only_roots=[str(path) for path in retained],
        input_sha256={str(path): stages.sha256(path) for path in inputs},
        source_sha256={name: stages.sha256(source / name) for name in SOURCE_FILES},
        runtime_resources=stages.runtime_resources(), actual_fit_count=0,
        live_trading_enabled=False, broker_orders_enabled=False, online_auto_retraining=False,
        automatic_job_retries=False,
    )
    jobs = []
    names = [*FACTORS, *(["M4"] if coverage["reference_replay_required"] else [])]
    for name in names:
        prediction = output / "scores" / (name + ".parquet")
        scores[name].to_parquet(prediction)
        own = dict(request, model_id=name, prediction_path=str(prediction),
                   prediction_sha256=stages.sha256(prediction), source_cache_max_symbols=128)
        jobs.append(stages.stage_job(plan, name, "portfolio", own, output / "paths" / name,
                                     expected_result="acceptance.json"))
    plan["base_jobs"] = jobs
    plan["new_base_economic_paths"] = len(jobs)
    stages.create_json(output / "plan.json", plan)
    return plan


def _failed_prefix(output: Path, name: str) -> dict[str, Any]:
    policy = output / "paths" / name / "S1"
    prefix = policy / "completed-close-prefix.json"
    rows = read_json(prefix).get("positions", []) if prefix.is_file() else []
    stderr = output / "logs" / (name + "-stderr.log")
    return dict(
        model_id=name, state="FAILED", completed_closes=len(rows),
        last_confirmed_session=rows[-1]["session"] if rows else None,
        native_prefix_path=str(prefix) if prefix.is_file() else None,
        failure_log=str(stderr),
        native_failure={filename: read_json(policy / filename)
                        for filename in ("rejection.json", "failure.json")
                        if (policy / filename).is_file()},
        failure_tail=stderr.read_text(encoding="utf-8", errors="replace")[-12000:]
        if stderr.is_file() else None,
        full_window_ranking_eligible=False,
    )


def run_research(plan_path: Path) -> dict[str, Any]:
    """Execute the two fixed factors and only their permitted conditional stresses."""
    stages = _stages()
    plan = read_json(plan_path)
    require(plan["schema_version"] == SCHEMA, "PLAN_SCHEMA")
    output, source = Path(plan["output"]), Path(plan["source"])
    require(not (output / "status.json").exists(), "PLAN_ALREADY_STARTED")
    for path, pin in plan["input_sha256"].items():
        require(stages.sha256(Path(path)) == pin, "FROZEN_INPUT_CHANGED")
    for name, pin in plan["source_sha256"].items():
        require(stages.sha256(source / name) == pin, "SOURCE_CHANGED")
    status: dict[str, Any] = dict(state="RUNNING", jobs={})
    stages.atomic_json(output / "status.json", status)
    stages.run_jobs(plan, plan["base_jobs"], status)
    completed = [item["name"] for item in plan["base_jobs"]
                 if status["jobs"][item["name"]]["state"] == "COMPLETED"]
    failed = [_failed_prefix(output, item["name"]) for item in plan["base_jobs"]
              if item["name"] not in completed]
    runs = [dict(model_id=name, portfolio_root=str(output / "paths" / name),
                 role="COMMON_PANEL_REFERENCE" if name == "M4" else "FIXED_FACTOR_BASE")
            for name in completed]
    if not plan["coverage"]["reference_replay_required"]:
        runs.append(dict(model_id="M4", role="ORIGINAL_M4_S1_MA60_REFERENCE",
                         portfolio_root=str(Path(plan["reference_root"]) / "paths" / "ma60")))
    metrics = []
    if runs:
        summary_job = stages.stage_job(
            plan, "summary-base", "summarize",
            dict(runs=runs, valid_end=plan["valid_end"], actual_fit_count=0),
            output / "summary-base")
        stages.run_jobs(plan, [summary_job], status)
        if status["jobs"]["summary-base"]["state"] == "COMPLETED":
            metrics = read_json(output / "summary-base" / "result.json")["metrics"]
    selection = select_stress(metrics)
    stages.create_json(output / "stress-selection.json", selection)
    stress_jobs = []
    winner = selection["selected_factor"]
    if winner is not None:
        base = read_json(output / "requests" / (winner + ".json"))
        for extra in (5, 10):
            name = winner + "-extra-" + str(extra) + "bp"
            stress_jobs.append(stages.stage_job(
                plan, name, "portfolio", dict(base, extra_slippage_bps_per_side=extra),
                output / "paths" / name, expected_result="acceptance.json"))
        stages.run_jobs(plan, stress_jobs, status)
        for item in stress_jobs:
            name = item["name"]
            if status["jobs"][name]["state"] == "COMPLETED":
                runs.append(dict(model_id=winner, role=name,
                                 portfolio_root=str(output / "paths" / name)))
            else:
                failed.append(_failed_prefix(output, name))
        summary_job = stages.stage_job(
            plan, "summary-all", "summarize",
            dict(runs=runs, valid_end=plan["valid_end"], actual_fit_count=0),
            output / "summary-all")
        stages.run_jobs(plan, [summary_job], status)
    summaries_ok = all(row["state"] == "COMPLETED" for name, row in status["jobs"].items()
                       if name.startswith("summary-"))
    result = dict(
        schema_version=SCHEMA,
        state="COMPLETED" if not failed and summaries_ok else "PARTIAL",
        actual_fit_count=0, new_base_economic_paths=len(plan["base_jobs"]),
        new_stress_economic_paths=len(stress_jobs), coverage=plan["coverage"],
        stress_selection=selection, failed_paths=failed, jobs=status["jobs"],
        history_previously_observed=True, live_trading_enabled=False,
        broker_orders_enabled=False, online_auto_retraining=False,
    )
    stages.create_json(output / "result.json", result)
    status["state"] = result["state"]
    stages.atomic_json(output / "status.json", status)
    return result


def cash_attribution(portfolio_root: Path, *, policy_id: str = "S1") -> dict[str, Any]:
    """Describe saved close and decision clocks, with observed reason counts."""
    policy = portfolio_root / policy_id
    with (portfolio_root / "p3_daily.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["policy_id"] == policy_id]
    decisions = read_json(policy / "decisions.json")["decisions"]
    risks = read_json(policy / "risk.json")["observations"]
    orders = read_json(policy / "execution-orders.json")["orders"]
    require(rows and [row["session"] for row in rows] == [row["session"] for row in risks]
            == [row["session"] for row in decisions], "CASH_CLOCK_COVERAGE")
    all_cash = [Decimal(row["cash_fraction"]) == 1 for row in rows]
    trailing = 0
    for value in reversed(all_cash):
        if not value:
            break
        trailing += 1
    exclusions = Counter(item["reason"] for row in decisions for item in row["exclusions"])
    rejection = Counter(str(row.get("rejection") or "UNSPECIFIED")
                        for row in orders if not row["raw_shares"])
    decision_states = {}
    for accepts in (True, False):
        selected = [row for row, decision in zip(rows, decisions, strict=True)
                    if decision["risk_accepts_new"] is accepts]
        decision_states[str(accepts).lower()] = dict(
            sessions=len(selected),
            all_cash_closes=sum(Decimal(r["cash_fraction"]) == 1 for r in selected),
            mean_cash_fraction=None if not selected else str(
                sum((Decimal(r["cash_fraction"]) for r in selected), Decimal(0)) / len(selected)),
        )
    periods = {}
    for period, selected in (("continuous", rows),
                             ("valid", [r for r in rows if r["session"] <= "2025-12-31"]),
                             ("test", [r for r in rows if r["session"] > "2025-12-31"])):
        if selected:
            periods[period] = dict(
                sessions=len(selected),
                mean_cash_fraction=str(sum((Decimal(r["cash_fraction"]) for r in selected),
                                           Decimal(0)) / len(selected)),
                all_cash_closes=sum(Decimal(r["cash_fraction"]) == 1 for r in selected),
            )
    return dict(
        schema_version=SCHEMA, portfolio_root=str(portfolio_root), policy_id=policy_id,
        periods=periods, trailing_all_cash_closes=trailing,
        first_stop_new_close=next((r["session"] for r in risks if r["stop_new"]), None),
        first_stop_new_observation=next((r for r in risks if r["stop_new"]), None),
        first_new_risk_blocked_decision=next(
            (r["session"] for r in decisions if not r["risk_accepts_new"]), None),
        stop_new_closes=sum(bool(r["stop_new"]) for r in risks),
        blocked_new_risk_decisions=sum(not r["risk_accepts_new"] for r in decisions),
        halted_closes=sum(bool(r["halted"]) for r in risks),
        data_pause_closes=sum(bool(r.get("data_pause")) for r in risks),
        by_decision_accepts_new=decision_states,
        missing_stop_reason_closes=sum(r["stop_new"] and not r.get("reason") for r in risks),
        risk_reasons=dict(Counter(str(r["reason"]) for r in risks if r.get("reason"))),
        exclusion_reason_counts=dict(exclusions), zero_fill_rejection_counts=dict(rejection),
        filled_orders=sum(r["raw_shares"] > 0 for r in orders),
        partially_filled_orders=sum(
            0 < r["raw_shares"] < r["requested_raw_shares"] for r in orders),
        total_fees_cny=str(sum((Decimal(str(r["fee"])) for r in orders), Decimal(0))),
        total_slippage_cny=str(sum((Decimal(str(r.get("slippage_cost_cny", 0)))
                                   for r in orders), Decimal(0))),
        attribution_scope="OBSERVED_STATE_AND_REASONS_WITHOUT_COUNTERFACTUAL_PNL_ALLOCATION",
    )


def signal_diagnostics(scores: Any, labels: Any, decisions: list[dict], *,
                       evaluation_asof: str, prior_eligible: Any = None) -> Any:
    """Select Top3/5 before checking mature labels, retaining halted-day signals."""
    import numpy as np
    import pandas as pd

    require(scores.index.is_unique and scores.index.names == ["datetime", "instrument"],
            "DIAGNOSTIC_SCORE_INDEX")
    contexts = {row["signal_session"]: row for row in decisions}
    rows = []
    for stamp, block in scores.groupby(level="datetime", sort=True):
        signal = str(stamp.date())
        context = contexts.get(signal)
        if context is None:
            continue
        period_end = (min(evaluation_asof, "2025-12-31")
                      if context["session"] <= "2025-12-31" else evaluation_asof)
        block = block.sort_index()
        cohorts = [("SCORE_CANDIDATES", block)]
        if prior_eligible is not None:
            permitted = prior_eligible.reindex(block.index).fillna(False).astype(bool)
            cohorts.append(("PRIOR_ELIGIBLE", block.loc[permitted]))
        for cohort, selected in cohorts:
            ranked = selected.sort_values("score", ascending=False, kind="stable")
            truth = labels.reindex(ranked.index)
            endpoint = pd.to_datetime(truth["label_endpoint"])
            mature = endpoint.notna() & endpoint.gt(stamp) & endpoint.le(pd.Timestamp(period_end))
            gross = truth["raw_label"].where(mature)
            finite = gross.notna() & np.isfinite(gross)
            gross = gross.where(finite)
            paired = int(finite.sum())
            ic = None
            if (paired >= 30 and ranked.loc[finite, "score"].nunique() > 1
                    and gross[finite].nunique() > 1):
                ic = float(ranked.loc[finite, "score"].rank().corr(gross[finite].rank()))
            for topn in (3, 5):
                values = gross.iloc[:topn].dropna()
                rows.append(dict(
                    session=context["session"], signal_session=signal,
                    period="valid" if context["session"] <= "2025-12-31" else "test",
                    risk_accepts_new=context["risk_accepts_new"], cohort=cohort, top_n=topn,
                    score_candidates=len(ranked), valid_pairs=paired, rank_ic=ic,
                    head_selected=min(topn, len(ranked)), head_evaluated=len(values),
                    head_missing_or_unmature=min(topn, len(ranked)) - len(values),
                    head_mean_gross_h5=float(values.mean()) if len(values) else None,
                    head_positive_fraction=float(values.gt(0).mean()) if len(values) else None,
                    evaluation_asof=period_end,
                ))
    return pd.DataFrame(rows)


def analyze_saved(*, portfolio_root: Path, prediction_path: Path, labels_path: Path,
                  output: Path, preparation_root: Path | None = None) -> dict[str, Any]:
    """Write read-only cash attribution and mature H5 diagnostics for one account."""
    import pandas as pd

    stages = _stages()
    retained = [portfolio_root.resolve(), prediction_path.parent.resolve(),
                labels_path.parent.resolve()]
    if preparation_root is not None:
        retained.append(preparation_root.resolve())
    require(not output.exists() and all(
        not output.resolve().is_relative_to(path) and not path.is_relative_to(output.resolve())
        for path in retained), "NEW_SEPARATE_ANALYSIS_OUTPUT")
    cash = cash_attribution(portfolio_root)
    decisions_path = portfolio_root / "S1" / "decisions.json"
    decisions = read_json(decisions_path)["decisions"]
    inputs = [prediction_path, labels_path, decisions_path,
              portfolio_root / "p3_daily.csv", portfolio_root / "S1" / "risk.json",
              portfolio_root / "S1" / "execution-orders.json"]
    eligible = None
    if preparation_root is not None:
        from qtrade.research.personal_signal_diagnostics import DAILY_COLUMNS

        manifest_path = preparation_root / "market-preparation.json"
        manifest = read_json(manifest_path)
        daily_path = preparation_root / "daily-inputs.parquet"
        require(stages.sha256(daily_path) == manifest["files"]["daily-inputs.parquet"]["sha256"],
                "DIAGNOSTIC_DAILY_PIN")
        inputs.extend([daily_path, manifest_path])
        first, last = decisions[0]["signal_session"], decisions[-1]["signal_session"]
        daily = pd.read_parquet(daily_path, columns=DAILY_COLUMNS,
                                filters=[("date", ">=", first), ("date", "<=", last)])
        daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.rename(columns={"date": "datetime"}).set_index(["datetime", "instrument"])
        eligible = (daily["candidate"] & daily["adjustment_valid"] & daily["raw_valid"]
                    & daily["score_eligible"] & ~daily["initial_listing"]
                    & daily["is_st"].eq("0") & daily["tradestatus"].eq("1"))
    stats = signal_diagnostics(pd.read_parquet(prediction_path), pd.read_parquet(labels_path),
                               decisions, evaluation_asof=decisions[-1]["session"],
                               prior_eligible=eligible)
    output.mkdir(parents=True)
    stats.to_csv(output / "signal-daily.csv", index=False, encoding="utf-8-sig")
    if not stats.empty:
        grouped = stats.groupby(["period", "cohort", "risk_accepts_new", "top_n"], sort=True)
        summary = grouped.agg(
            sessions=("session", "size"), head_evaluated=("head_evaluated", "sum"),
            head_missing_or_unmature=("head_missing_or_unmature", "sum"),
            mean_daily_head_gross_h5=("head_mean_gross_h5", "mean"),
            mean_daily_head_positive_fraction=("head_positive_fraction", "mean"),
            mean_daily_rank_ic=("rank_ic", "mean"),
        ).reset_index()
        summary.to_csv(output / "signal-summary.csv", index=False, encoding="utf-8-sig")
    result = dict(
        schema_version=SCHEMA, state="COMPLETED", cash=cash,
        input_sha256={str(path.resolve()): stages.sha256(path) for path in inputs},
        diagnostic_rows=len(stats),
        limitations=["OVERLAPPING_H5_WINDOWS_ARE_DAILY_MEANS",
                     "PRIOR_ELIGIBLE_COHORT_EXCLUDES_FULL_REGULATORY_NOTICE_SCREEN",
                     "HEAD_RETURNS_ARE_GROSS_SIGNALS_WITHOUT_EXECUTION_COSTS",
                     "ALL_2025_AND_2026_HISTORY_PREVIOUSLY_OBSERVED"],
        actual_fit_count=0, live_trading_enabled=False,
    )
    stages.create_json(output / "result.json", result)
    return result
