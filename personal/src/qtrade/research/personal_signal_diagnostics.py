"""Read-only diagnostics of fixed personal predictions and original open labels.

No model, portfolio, account or gateway is instantiated. Future price validity
changes the measured labels only. Membership and Top-N are selected first.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 10, 20)
DAILY_COLUMNS = [
    "date",
    "instrument",
    "hfq_open",
    "candidate",
    "adjustment_valid",
    "raw_valid",
    "score_eligible",
    "is_st",
    "tradestatus",
    "initial_listing",
]
COHORTS = ("SCORE_CANDIDATES", "PRIOR_ELIGIBLE", "REALIZED_ENTRY_BUY_PROXY")


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_SIGNAL_" + code)


def file_pin(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_daily(daily: pd.DataFrame, calendar: list[str]) -> pd.DataFrame:
    require(calendar == sorted(set(calendar)) and bool(calendar), "CALENDAR")
    require(set(DAILY_COLUMNS) <= set(daily), "DAILY_COLUMNS")
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    require(not daily.duplicated(["date", "instrument"]).any(), "DAILY_DUPLICATES")
    grid = daily.set_index(["date", "instrument"]).sort_index()
    expected = pd.MultiIndex.from_product(
        [pd.to_datetime(calendar), sorted(daily["instrument"].unique())],
        names=["date", "instrument"],
    )
    require(grid.index.equals(expected), "EXPLICIT_COMMON_CALENDAR")
    for column in (
        "candidate",
        "adjustment_valid",
        "raw_valid",
        "score_eligible",
        "initial_listing",
    ):
        require(str(grid[column].dtype) == "bool" and grid[column].notna().all(), "BOOL_FLAGS")
    return grid


def open_window_labels(
    grid: pd.DataFrame,
    calendar: list[str],
    signal_session: str,
    instruments: list[str],
    horizon: int,
    evaluation_asof: str,
) -> pd.DataFrame:
    """Original float64 HFQ(t+h+1)/HFQ(t+1), with common-session offsets."""
    require(horizon in HORIZONS, "HORIZON")
    require(signal_session in calendar, "SIGNAL_IN_CALENDAR")
    offset = calendar.index(signal_session)
    entry = calendar[offset + 1] if offset + 1 < len(calendar) else None
    exit_day = calendar[offset + horizon + 1] if offset + horizon + 1 < len(calendar) else None
    result = pd.DataFrame(index=pd.Index(instruments, name="instrument"))
    result["label_entry"] = entry
    result["label_endpoint"] = exit_day
    result["label"] = np.nan
    if exit_day is None:
        result["missing_reason"] = "ENDPOINT_OUTSIDE_SOURCE_CALENDAR"
        return result
    if exit_day > evaluation_asof:
        result["missing_reason"] = "UNMATURED_AT_EVALUATION_ASOF"
        return result
    first = grid.xs(pd.Timestamp(entry), level="date").reindex(instruments)
    last = grid.xs(pd.Timestamp(exit_day), level="date").reindex(instruments)
    first_price = first["hfq_open"].to_numpy(dtype="float64")
    last_price = last["hfq_open"].to_numpy(dtype="float64")
    first_price_ok = np.isfinite(first_price) & (first_price > 0)
    last_price_ok = np.isfinite(last_price) & (last_price > 0)
    first_ok = first["candidate"].to_numpy() & first["adjustment_valid"].to_numpy()
    last_ok = last["candidate"].to_numpy() & last["adjustment_valid"].to_numpy()
    reason = np.select(
        [~first_price_ok, ~first_ok, ~last_price_ok, ~last_ok],
        [
            "ENTRY_MISSING_PRICE",
            "ENTRY_CANDIDATE_OR_ADJUSTMENT_INVALID",
            "EXIT_MISSING_PRICE",
            "EXIT_CANDIDATE_OR_ADJUSTMENT_INVALID",
        ],
        default="VALID",
    )
    valid = reason == "VALID"
    values = np.full(len(instruments), np.nan)
    values[valid] = last_price[valid] / first_price[valid] - 1
    require(np.isfinite(values[valid]).all(), "FINITE_RETURN")
    result["label"] = values
    result["missing_reason"] = reason
    return result


def build_candidate_panel(
    predictions: pd.DataFrame,
    daily: pd.DataFrame,
    calendar: list[str],
    sessions: list[dict[str, Any]],
    raw_entry: pd.DataFrame,
) -> pd.DataFrame:
    """Bind actual completed execution sessions to their actual prior signal."""
    require(bool(sessions), "NO_COMPLETED_SESSIONS")
    first_signal = min(row["signal_session"] for row in sessions)
    last_asof = max(row["evaluation_asof"] for row in sessions)
    projection_calendar = [day for day in calendar if first_signal <= day <= last_asof]
    projected = daily.loc[pd.to_datetime(daily["date"]).between(first_signal, last_asof)]
    grid = validate_daily(projected, projection_calendar)
    require(
        predictions.index.names == ["datetime", "instrument"]
        and predictions.index.is_unique
        and "score" in predictions,
        "PREDICTION_GRID",
    )
    require(np.isfinite(predictions["score"].to_numpy()).all(), "PREDICTION_FINITE")
    require(
        raw_entry.index.names == ["datetime", "instrument"] and raw_entry.index.is_unique,
        "RAW_ENTRY_GRID",
    )
    require({"$open", "$buy_block", "$capacity"} <= set(raw_entry), "RAW_ENTRY_COLUMNS")
    keys = [(row["segment"], row["session"]) for row in sessions]
    require(len(keys) == len(set(keys)), "SESSION_DUPLICATES")
    parts = []
    fixed_pool_count = len(grid.index.get_level_values("instrument").unique())
    for row in sessions:
        day, signal = row["session"], row["signal_session"]
        require(
            day in calendar
            and calendar.index(day) > 0
            and calendar[calendar.index(day) - 1] == signal,
            "PRIOR_SESSION_SINGLE_SHIFT",
        )
        require(type(row["risk_accepts_new"]) is bool, "RISK_FLAG")
        # A known historical arrival after the decision is rejected. Unknown
        # historical arrival is retained with an explicit unverified status.
        if row.get("available_at") is not None:
            require(
                row.get("decision_at") is not None
                and pd.Timestamp(row["available_at"]) <= pd.Timestamp(row["decision_at"]),
                "FUTURE_INFORMATION",
            )
        require(signal <= row["evaluation_asof"] and day <= row["evaluation_asof"], "ASOF")
        try:
            scores = predictions.xs(pd.Timestamp(signal), level="datetime")["score"]
        except KeyError:
            scores = pd.Series(dtype="float64", name="score")
        if scores.empty:
            continue
        instruments = scores.index.tolist()
        prior = grid.xs(pd.Timestamp(signal), level="date").reindex(instruments)
        require(prior["candidate"].notna().all(), "PREDICTION_UNIVERSE")
        raw_index = pd.MultiIndex.from_product(
            [[pd.Timestamp(day)], instruments], names=["datetime", "instrument"]
        )
        raw = raw_entry.reindex(raw_index)
        require(
            raw["$buy_block"].notna().all() and raw["$capacity"].notna().all(), "RAW_ENTRY_COVERAGE"
        )
        part = scores.rename("score").to_frame()
        for key in (
            "segment",
            "session",
            "signal_session",
            "evaluation_asof",
            "halt_event_type",
            "halt_phase",
            "risk_accepts_new",
            "rebalance",
        ):
            part[key] = row[key]
        part["availability_status"] = (
            "VERIFIED_AT_OR_BEFORE_DECISION"
            if row.get("available_at")
            else "availability_unverified"
        )
        part["prior_eligible"] = (
            prior["candidate"]
            & prior["adjustment_valid"]
            & prior["raw_valid"]
            & prior["score_eligible"]
            & ~prior["initial_listing"]
            & prior["is_st"].eq("0")
            & prior["tradestatus"].eq("1")
        )
        part["entry_raw_open"] = raw["$open"].to_numpy()
        part["entry_buy_block"] = raw["$buy_block"].to_numpy()
        part["entry_capacity_raw_shares"] = raw["$capacity"].to_numpy()
        part["realized_entry_buy_proxy"] = (
            part["prior_eligible"]
            & part["entry_buy_block"].eq(0)
            & np.isfinite(part["entry_raw_open"])
            & part["entry_raw_open"].gt(0)
            & part["entry_capacity_raw_shares"].ge(100)
        )
        selected = set(row.get("score_selected_before_affordability", []))
        part["actual_parent_selected_pre_affordability"] = part.index.isin(selected)
        part["actual_parent_new_risk_permitted"] = row["risk_accepts_new"]
        part["fixed_pool_instruments"] = fixed_pool_count
        ordered = part.reset_index().sort_values(["score", "instrument"], ascending=[False, True])
        ordered = ordered.set_index("instrument")
        part["score_rank"] = pd.Series(np.arange(1, len(ordered) + 1), index=ordered.index)
        for horizon in HORIZONS:
            labels = open_window_labels(
                grid, calendar, signal, instruments, horizon, row["evaluation_asof"]
            )
            part[f"label_h{horizon}"] = labels["label"]
            part[f"missing_reason_h{horizon}"] = labels["missing_reason"]
            part[f"label_endpoint_h{horizon}"] = labels["label_endpoint"]
        part["label_entry"] = day
        parts.append(part.reset_index())
    require(bool(parts), "NO_PREDICTION_SESSIONS")
    return pd.concat(parts, ignore_index=True)


def daily_statistics(
    panel: pd.DataFrame,
    sessions: list[dict[str, Any]],
    *,
    minimum_pairs: int = 30,
    top_ns: tuple[int, ...] = (5, 20),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require(type(minimum_pairs) is int and minimum_pairs >= 2, "MINIMUM_PAIRS")
    require(bool(top_ns) and all(type(n) is int and n > 0 for n in top_ns), "TOP_N")
    statistics, stability = [], []
    grouped = {
        (segment, day): frame for (segment, day), frame in panel.groupby(["segment", "session"])
    }
    previous: dict[tuple[str, str], pd.DataFrame] = {}
    for context in sessions:
        segment, day = context["segment"], context["session"]
        candidates = grouped.get((segment, day), panel.iloc[:0])
        for cohort in COHORTS:
            selected = candidates
            if cohort == "PRIOR_ELIGIBLE":
                selected = candidates.loc[candidates["prior_eligible"]]
            elif cohort == "REALIZED_ENTRY_BUY_PROXY":
                selected = candidates.loc[candidates["realized_entry_buy_proxy"]]
            ranked = selected.sort_values(
                ["score", "instrument"], ascending=[False, True], kind="stable"
            )
            ranks = ranked[["instrument", "score"]].copy().set_index("instrument")
            ranks["ordinal_rank"] = np.arange(1, len(ranks) + 1)
            prior = previous.get((segment, cohort))
            common = ranks.index.intersection(prior.index) if prior is not None else pd.Index([])
            rank_correlation = None
            displacement = None
            if len(common) >= 2:
                rank_correlation = _spearman(ranks.loc[common, "score"], prior.loc[common, "score"])
                displacement = float(
                    (ranks.loc[common, "ordinal_rank"] - prior.loc[common, "ordinal_rank"])
                    .abs()
                    .mean()
                )
            for top_n in top_ns:
                head = ranks.index[:top_n]
                prior_head = prior.index[:top_n] if prior is not None else pd.Index([])
                entries = len(head.difference(prior_head)) if prior is not None else None
                exits = len(prior_head.difference(head)) if prior is not None else None
                base = {
                    key: context[key]
                    for key in (
                        "segment",
                        "session",
                        "signal_session",
                        "halt_event_type",
                        "halt_phase",
                        "risk_accepts_new",
                        "rebalance",
                    )
                }
                base.update(
                    cohort=cohort,
                    top_n=top_n,
                    score_candidates=len(candidates),
                    cohort_candidates=len(ranked),
                    prior_eligible=int(candidates["prior_eligible"].sum()),
                    realized_entry_buy_proxy=int(candidates["realized_entry_buy_proxy"].sum()),
                    fixed_pool_instruments=int(candidates["fixed_pool_instruments"].iloc[0])
                    if len(candidates)
                    else None,
                    actual_parent_selected_pre_affordability=int(
                        candidates["actual_parent_selected_pre_affordability"].sum()
                    ),
                    new_risk_permitted_entry_proxy=int(candidates["realized_entry_buy_proxy"].sum())
                    if context["risk_accepts_new"]
                    else 0,
                )
                stability.append(
                    {
                        **base,
                        "adjacent_common_names": len(common),
                        "adjacent_score_rank_ic": rank_correlation,
                        "mean_absolute_ordinal_rank_change": displacement,
                        "head_selected": len(head),
                        "head_entries": entries,
                        "head_exits": exits,
                        "head_entry_rate": entries / len(head)
                        if entries is not None and len(head)
                        else None,
                        "head_exit_rate": exits / len(prior_head)
                        if exits is not None and len(prior_head)
                        else None,
                    }
                )
                # Select the score-ranked head before dropping any missing or
                # unmatured label. A missing top name never promotes rank N+1.
                for horizon in HORIZONS:
                    label = ranked[f"label_h{horizon}"]
                    valid = label.notna()
                    head_values = label.iloc[:top_n].dropna()
                    rest_values = label.iloc[top_n:].dropna()
                    pairs = int(valid.sum())
                    ic = (
                        _spearman(ranked.loc[valid, "score"], label.loc[valid])
                        if pairs >= minimum_pairs
                        else None
                    )
                    reason = (
                        "VALID"
                        if ic is not None
                        else ("BELOW_MINIMUM_PAIRS" if pairs < minimum_pairs else "CONSTANT_RANKS")
                    )
                    missing = (
                        ranked.loc[~valid, f"missing_reason_h{horizon}"].value_counts().to_dict()
                    )
                    stats = {
                        **base,
                        "horizon_sessions": horizon,
                        "evaluation_asof": context["evaluation_asof"],
                        "valid_pairs": pairs,
                        "missing_or_unmature_pairs": len(ranked) - pairs,
                        "rank_ic": ic,
                        "rank_ic_status": reason,
                        "head_selected": len(head),
                        "head_evaluated": len(head_values),
                        "rest_evaluated": len(rest_values),
                        "head_missing_or_unmature": len(head) - len(head_values),
                        "missing_reason_counts": json.dumps(missing, sort_keys=True),
                    }
                    for prefix, values in (("head", head_values), ("rest", rest_values)):
                        stats.update(_distribution(prefix, values))
                    stats["head_minus_rest_mean_gross_label"] = (
                        float(head_values.mean() - rest_values.mean())
                        if len(head_values) and len(rest_values)
                        else None
                    )
                    statistics.append(stats)
            previous[(segment, cohort)] = ranks
    return pd.DataFrame(statistics), pd.DataFrame(stability)


def _spearman(left: pd.Series, right: pd.Series) -> float | None:
    if left.nunique() < 2 or right.nunique() < 2:
        return None
    value = float(left.rank(method="average").corr(right.rank(method="average")))
    return value if np.isfinite(value) else None


def _distribution(prefix: str, values: pd.Series) -> dict[str, Any]:
    return {
        f"{prefix}_{key}_gross_label": float(value) if pd.notna(value) else None
        for key, value in {
            "mean": values.mean(),
            "median": values.median(),
            "p10": values.quantile(0.1),
            "p90": values.quantile(0.9),
            "positive_fraction": values.gt(0).mean() if len(values) else np.nan,
        }.items()
    }


def summarize_statistics(daily: pd.DataFrame) -> pd.DataFrame:
    """Daily-equal IC/return spread and separately identified pair-weighted IC."""
    rows = []
    keys = ["segment", "cohort", "horizon_sessions", "top_n"]
    for phase, selected in [("ALL", daily), *list(daily.groupby("halt_phase", sort=True))]:
        for key, group in selected.groupby(keys, sort=True):
            ic = group["rank_ic"].dropna()
            pairs = group.loc[ic.index, "valid_pairs"]
            spread = group["head_minus_rest_mean_gross_label"].dropna()
            rows.append(
                dict(
                    zip(keys, key, strict=False),
                    halt_phase=phase,
                    sessions=len(group),
                    ic_sessions=len(ic),
                    total_valid_pairs=int(group["valid_pairs"].sum()),
                    total_missing_or_unmature_pairs=int(group["missing_or_unmature_pairs"].sum()),
                    mean_daily_rank_ic=float(ic.mean()) if len(ic) else None,
                    median_daily_rank_ic=float(ic.median()) if len(ic) else None,
                    daily_rank_ic_std=float(ic.std(ddof=1)) if len(ic) > 1 else None,
                    daily_rank_ic_positive_fraction=float(ic.gt(0).mean()) if len(ic) else None,
                    pair_weighted_daily_rank_ic=float(np.average(ic, weights=pairs))
                    if len(ic)
                    else None,
                    spread_sessions=len(spread),
                    mean_daily_head_minus_rest_gross_label=float(spread.mean())
                    if len(spread)
                    else None,
                    head_evaluated=int(group["head_evaluated"].sum()),
                    head_missing_or_unmature=int(group["head_missing_or_unmature"].sum()),
                )
            )
    return pd.DataFrame(rows)


def load_actual_sessions(
    parent_root: Path, trace_root: Path, calendar: list[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sessions, evidence = [], {}
    for segment in ("valid", "test"):
        trace = trace_root / segment
        prefix = json.loads((trace / "completed-close-prefix.json").read_text(encoding="utf-8"))
        decisions = json.loads((trace / "decisions.json").read_text(encoding="utf-8"))["decisions"]
        risk = json.loads((parent_root / segment / "risk.json").read_text(encoding="utf-8"))[
            "observations"
        ]
        completed = [row["session"] for row in prefix["positions"]]
        require(
            prefix["native_completed_closes_only"] is True and completed == sorted(set(completed)),
            "COMPLETED_CLOSE_PREFIX",
        )
        require(completed == [row["session"] for row in risk], "RISK_COMPLETED_COVERAGE")
        decisions_by_day = {row["session"]: row for row in decisions}
        require(
            len(decisions_by_day) == len(decisions) and set(completed) <= set(decisions_by_day),
            "DECISION_COVERAGE",
        )
        stopped = [row for row in risk if row["stop_new"] or row["halted"]]
        first_stop = stopped[0] if stopped else None
        event_day = first_stop["session"] if first_stop else None
        event_type = (
            "VALUATION_RECONCILIATION_STOP"
            if first_stop and "STALE_HELD_MARK" in str(first_stop.get("reason"))
            else "RISK_THRESHOLD_STOP"
            if first_stop
            else "NO_STOP_EVENT"
        )
        for day in completed:
            decision = decisions_by_day[day]
            require(
                calendar[calendar.index(day) - 1] == decision["signal_session"],
                "ACTUAL_SIGNAL_CLOCK",
            )
            sessions.append(
                {
                    **decision,
                    "segment": segment,
                    "evaluation_asof": completed[-1],
                    "halt_event_type": event_type,
                    "halt_phase": "EVENT_OR_AFTER"
                    if event_day and day >= event_day
                    else "BEFORE_EVENT",
                }
            )
        evidence[segment] = {
            "completed_sessions": len(completed),
            "first": completed[0],
            "last": completed[-1],
            "first_stop_close": first_stop,
            "halt_event_type": event_type,
            "first_new_risk_blocked_decision": next(
                (
                    r["session"]
                    for r in sessions
                    if r["segment"] == segment and not r["risk_accepts_new"]
                ),
                None,
            ),
        }
    return sessions, evidence


def run_diagnostics(
    *,
    parent_root: Path,
    trace_root: Path,
    preparation_root: Path,
    output: Path,
    prediction_sha256: str,
    minimum_pairs: int = 30,
) -> dict[str, Any]:
    """Verify the actually used fixed preparation files and export diagnostics."""
    started_at = datetime.now(UTC).isoformat()
    parents = [parent_root.resolve(), trace_root.resolve(), preparation_root.resolve()]
    require(
        not output.exists()
        and all(
            not output.resolve().is_relative_to(p) and not p.is_relative_to(output.resolve())
            for p in parents
        ),
        "FRESH_SEPARATE_OUTPUT",
    )
    manifest_path = preparation_root / "market-preparation.json"
    manifest_pin = file_pin(manifest_path)
    preparation = json.loads(manifest_path.read_text(encoding="utf-8"))
    task = json.loads((parent_root / "task.json").read_text(encoding="utf-8"))
    result = json.loads((parent_root / "result.json").read_text(encoding="utf-8"))
    from qtrade.research.personal.contract import digest

    require(digest(task) == result["task_id"], "TASK_ID")
    require(
        digest({k: v for k, v in preparation.items() if k != "market_preparation_id"})
        == preparation["market_preparation_id"],
        "PREPARATION_CONTENT_ID",
    )
    require(
        task["preparation_id"] == result["preparation_id"] == preparation["market_preparation_id"],
        "PREPARATION_ID",
    )
    require(
        task["feature_set_id"] == result["feature_set_id"] == "native9"
        and task["model_id"] == result["model_id"] == "ridge"
        and result["model_fit_count"] == 1,
        "PARENT_MODEL",
    )
    used: dict[str, str] = {}

    def fixed(path: Path, expected: str | None = None) -> Path:
        observed = file_pin(path)
        require(expected is None or observed == expected, "INPUT_PIN")
        used[str(path.resolve())] = observed
        return path

    prediction_path = fixed(parent_root / "predictions.parquet", prediction_sha256)
    fixed(manifest_path, manifest_pin)
    for name in ("task.json", "result.json"):
        fixed(parent_root / name)
    daily_path = preparation_root / "daily-inputs.parquet"
    daily_meta = preparation["files"]["daily-inputs.parquet"]
    fixed(daily_path, daily_meta["sha256"])
    calendar = preparation["calendar"]
    sessions, clock = load_actual_sessions(parent_root, trace_root, calendar)
    first_signal = min(row["signal_session"] for row in sessions)
    last_asof = max(row["evaluation_asof"] for row in sessions)
    daily = pd.read_parquet(
        daily_path,
        columns=DAILY_COLUMNS,
        filters=[("date", ">=", first_signal), ("date", "<=", last_asof)],
    )
    for segment in ("valid", "test"):
        for path in (
            parent_root / segment / "risk.json",
            trace_root / segment / "completed-close-prefix.json",
            trace_root / segment / "decisions.json",
        ):
            fixed(path)
    predictions = pd.read_parquet(prediction_path)
    require(len(predictions) == result["prediction_rows"], "PREDICTION_ROW_COUNT")
    signal_days = {pd.Timestamp(row["signal_session"]) for row in sessions}
    selected_scores = predictions.loc[
        predictions.index.get_level_values("datetime").isin(signal_days)
    ]
    codes = sorted(selected_scores.index.get_level_values("instrument").unique())
    days = pd.to_datetime(sorted({row["session"] for row in sessions}))
    raw_parts = []
    for offset, code in enumerate(codes):
        name = f"raw-quotes/{code}.parquet"
        path = preparation_root / name
        fixed(path, preparation["files"][name]["sha256"])
        raw = pd.read_parquet(path, columns=["$open", "$buy_block", "$capacity"]).reindex(days)
        raw.index.name = "datetime"
        raw["instrument"] = code
        raw_parts.append(raw.reset_index().set_index(["datetime", "instrument"]))
        if (offset + 1) % 500 == 0:
            print(f"signal_quote_projections={offset + 1}/{len(codes)}", flush=True)
    raw_entry = pd.concat(raw_parts).sort_index()
    panel = build_candidate_panel(selected_scores, daily, calendar, sessions, raw_entry)
    label_name = "component-preparation/raw-labels.parquet"
    original_labels = pd.read_parquet(
        fixed(preparation_root / label_name, preparation["files"][label_name]["sha256"])
    )["raw_label"]
    label_index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(panel["signal_session"]), panel["instrument"]],
        names=["datetime", "instrument"],
    )
    original = original_labels.reindex(label_index).to_numpy(dtype="float64")
    mature = panel["missing_reason_h5"].ne("UNMATURED_AT_EVALUATION_ASOF") & panel[
        "missing_reason_h5"
    ].ne("ENDPOINT_OUTSIDE_SOURCE_CALENDAR")
    require(
        np.array_equal(panel.loc[mature, "label_h5"].to_numpy(), original[mature], equal_nan=True),
        "FROZEN_H5_LABEL_EQUIVALENCE",
    )
    daily_stats, stability = daily_statistics(panel, sessions, minimum_pairs=minimum_pairs)
    summary = summarize_statistics(daily_stats)
    # Files verified immediately before projection remain read-only. Recheck the
    # manifest, predictions and trace clocks after calculations as bounded pins.
    require(
        file_pin(manifest_path) == manifest_pin and file_pin(prediction_path) == prediction_sha256,
        "FIXED_INPUT_CHANGED",
    )
    for path, pin in used.items():
        if Path(path).name in (
            "risk.json",
            "completed-close-prefix.json",
            "decisions.json",
            "task.json",
            "result.json",
        ):
            require(file_pin(Path(path)) == pin, "CLOCK_CHANGED")
    output.mkdir(parents=True)
    panel.to_parquet(output / "candidate-labels.parquet", index=False)
    daily_stats.to_csv(output / "daily-ic-and-topn.csv", index=False)
    stability.to_csv(output / "adjacent-rank-stability.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    clock_fields = (
        "segment",
        "session",
        "signal_session",
        "evaluation_asof",
        "halt_event_type",
        "halt_phase",
        "risk_accepts_new",
        "rebalance",
    )
    session_clocks = [{key: row[key] for key in clock_fields} for row in sessions]
    (output / "session-clocks.json").write_text(
        json.dumps(session_clocks, indent=2) + "\n", encoding="utf-8"
    )
    source_root = Path(__file__).resolve().parents[3]
    source_names = (
        "src/qtrade/research/personal_signal_diagnostics.py",
        "scripts/analyze_personal_signals.py",
        "src/qtrade/research/personal/preparation.py",
        "src/qtrade/research/personal/portfolio.py",
        "src/qtrade/research/qlib_core/execution_alignment.py",
    )
    body = {
        "schema_version": "qtrade.personal-fixed-signal-diagnostics.v1",
        "stage_id": "P1-B",
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "status": "MEASURED_LIMITED_OBSERVED_HISTORY",
        "diagnostic_branch": "PENDING_QUANTITATIVE_REVIEW",
        "branch_reason": (
            "Final branch is recorded in the reviewed report using numerical signal "
            "and execution evidence."
        ),
        "prediction_sha256": prediction_sha256,
        "prediction_rows": len(predictions),
        "evaluated_candidate_rows": len(panel),
        "preparation_manifest_sha256": manifest_pin,
        "frozen_h5_mature_labels_compared": int(mature.sum()),
        "historical_availability_unverified_candidate_rows": int(
            panel["availability_status"].eq("availability_unverified").sum()
        ),
        "parent_task_id": result["task_id"],
        "parent_preparation_id": task["preparation_id"],
        "model_fit_count_this_stage": 0,
        "clock_evidence": clock,
        "source_calculation": {
            "label_expression": "HFQ_OPEN(t+h+1)/HFQ_OPEN(t+1)-1",
            "entry": "ACTUAL_PARENT_EXECUTION_SESSION_PRIOR_SIGNAL_SINGLE_SHIFT",
            "horizons": list(HORIZONS),
            "maturity": "ENDPOINT_LE_SEGMENT_LAST_COMPLETED_CLOSE",
            "price_basis": "ORIGINAL_FLOAT64_HFQ_OPEN",
            "corporate_actions": (
                "VENDOR_HFQ_PRICE_WINDOW_NO_SEPARATE_DIVIDEND_CASH_OR_SHARE_LEDGER"
            ),
            "raw_execution_price": "ENTRY_RAW_OPEN_ONLY_FOR_MARKET_PROXY_NO_NEW_FILL_SIMULATION",
            "task_runtime_label_string": task["model_runtime"]["configuration"]["label"],
            "historical_available_at": "availability_unverified",
            "future_label_changes_membership": False,
            "minimum_ic_pairs": minimum_pairs,
            "spearman_ties": "AVERAGE_RANK",
            "topn_ties": "SCORE_DESC_INSTRUMENT_ASC_EXACT_N_BEFORE_LABEL_FILTER",
            "primary_weight": "EQUAL_SESSION_IC_AND_EQUAL_NAMES_WITHIN_SESSION",
            "secondary_weight": "PAIR_WEIGHTED_DAILY_IC_SEPARATELY_NAMED",
            "cohorts": list(COHORTS),
            "entry_proxy": (
                "PRIOR_ELIGIBLE_AND_REALIZED_RAW_OPEN_BUY_UNBLOCKED_CAPACITY_GE100"
                "_EX_POST_NO_ACCOUNT_OR_REGULATORY_OR_RISK_GUARANTEE"
            ),
        },
        "limitations": [
            "HISTORICAL_AVAILABILITY_UNVERIFIED",
            "COMPLETE_CORPORATE_ACTION_COVERAGE_UNCERTIFIED",
            "FIXED_POOL_SURVIVORSHIP_AND_THEME_PIT_UNCERTIFIED",
            "OVERLAPPING_LABEL_WINDOWS_NO_IID_SIGNIFICANCE_CLAIM",
            "ENDPOINT_LABELS_DO_NOT_REQUIRE_INTERMEDIATE_HELD_POSITION_MARKS",
            "LABEL_RETURN_IS_GROSS_STATISTIC",
            "ENTRY_MARKET_PROXY_DOES_NOT_ENFORCE_CASH_SLOTS_FEES_T1_EXIT_OR_PARENT_REBALANCE",
            "NO_TRADE_OR_EXECUTABLE_NET_RETURN_COMPUTED",
            "ALL_2026_PREVIOUSLY_OBSERVED_HISTORY",
        ],
        "input_file_pins": used,
        "historical_pit_certified": False,
        "economic_certified": False,
        "source_sha256": {name: file_pin(source_root / name) for name in source_names},
        "live_trading_enabled": False,
        "rolling_training_enabled": False,
        "paper_enabled": False,
    }
    body["output_file_pins"] = {p.name: file_pin(p) for p in output.iterdir() if p.is_file()}
    (output / "result.json").write_text(
        json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return body
