"""Read-only failure attribution from frozen scores and executed account ledgers.

Reuse audit: original accounting/age checks own native ledger reconciliation;
the accepted projection owns the old 32 outcomes. This sidecar adds descriptive
signal/execution attribution. It never initializes Qlib, loads a model or opens
SQLite. vn.py gateways supply no research-statistics functionality to reuse.
"""

from __future__ import annotations

import io
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qtrade.research.workflow import digest

SCHEMA = "qtrade.qlib-alpha-failure-diagnostics.v1"
LIMITATIONS = [
    "POST_HOC_OBSERVED_HISTORY_DIAGNOSIS_NOT_UNSEEN_ALPHA_OR_CAUSAL_PROOF",
    "NO_FIT_PREDICTION_STRATEGY_EXECUTION_OR_ACCOUNT_AUTHORITY",
    "CLOSE_LABEL_AND_NEXT_OPEN_INTRADAY_ARE_DIFFERENT_GROSS_RETURN_INTERVALS",
    "FIXED_PATH_COST_ATTRIBUTION_IS_NOT_A_ZERO_COST_OR_CAPITAL_SENSITIVITY_RERUN",
    "CURRENT_POOL_SELECTION_SURVIVORSHIP_AND_VENDOR_ADJUSTMENT_LIMITATIONS_RETAINED",
    "NO_PIT_INDUSTRY_OR_SIZE_INPUT_NO_NEUTRALIZATION_CLAIM",
]


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("ALPHA_DIAGNOSTICS_" + code)


def disabled() -> None:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")


def unavailable(reason: str) -> dict[str, Any]:
    return {"state": "NOT_MEASURABLE", "value": None, "reason": reason}


def verify_portfolio_join(summary: dict[str, Any], original: dict[str, Any],
                          benchmark: dict[str, Any]) -> None:
    """Reproduce the four exact enrichment fields in native portfolio_child.

    The physical per-portfolio summary precedes its benchmark join. Comparing
    the two whole documents without this explicit join rejects valid archives.
    Unknown extra fields or any changes to original financial values still fail.
    """
    joined = dict(summary)
    joined.update(
        market_benchmark_state=benchmark["state"],
        market_benchmark_sha256=digest(benchmark),
        alpha=None,
        market_excess_total_return_net=(
            summary["metrics"]["total_return_net"] - benchmark["metrics"]["total_return_net"]
            if summary["state"] == benchmark["state"] == "COMPLETE_RESEARCH_ONLY" else None
        ),
    )
    require(joined == original, "ORIGINAL_PORTFOLIO_BENCHMARK_JOIN")


class PinnedReader:
    """Read finite pinned ordinary files; no database or executable artifact reader."""

    def __init__(self) -> None:
        self.pins: dict[str, str] = {}
        self.bytes = 0

    def raw(self, path: Path, expected: str, maximum: int = 512 * 1024**2) -> bytes:
        from hashlib import sha256

        require(path.is_absolute() and path.suffix in {".json", ".parquet"}, "READABLE_FILE_KIND")
        require(not any(p.is_symlink() for p in (path, *path.parents)), "INPUT_ALIAS")
        before = path.stat()
        require(path.is_file() and before.st_nlink == 1 and before.st_size <= maximum, "READ_BOUND")
        with path.open("rb") as stream:
            raw = stream.read(maximum + 1)
        after = path.stat()
        require(len(raw) == before.st_size <= maximum and all(
            getattr(before, field) == getattr(after, field)
            for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        ), "INPUT_CHANGED_DURING_READ")
        require(sha256(raw).hexdigest() == expected, "INPUT_HASH")
        require(str(path) not in self.pins or self.pins[str(path)] == expected, "INPUT_CHANGED")
        self.pins[str(path)] = expected
        self.bytes += len(raw)
        require(self.bytes <= 16 * 1024**3 and len(self.pins) <= 1000, "TOTAL_READ_BOUND")
        return raw

    def document(self, path: Path, expected: str) -> dict[str, Any]:
        def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
            require(len(items) == len(dict(items)), "DUPLICATE_JSON_KEY")
            return dict(items)

        value = json.loads(self.raw(path, expected, 64 * 1024**2), object_pairs_hook=pairs)
        require(type(value) is dict, "JSON_OBJECT")
        json.dumps(value, allow_nan=False)
        return value

    def frame(self, path: Path, expected: str) -> Any:
        import pyarrow.parquet as pq

        data = self.raw(path, expected)
        parquet = pq.ParquetFile(io.BytesIO(data))
        require(parquet.metadata.num_rows <= 5_000_000
                and parquet.metadata.num_columns <= 40, "FRAME_DECODE_BOUND")
        frame = parquet.read().to_pandas()
        require(frame.index.is_unique, "DUPLICATE_FRAME_INDEX")
        return frame

    def recheck(self) -> None:
        from qtrade.research.data_versions import file_hash

        for path, expected in self.pins.items():
            require(file_hash(Path(path)) == expected, "INPUT_CHANGED_AFTER_ANALYSIS")


def _mean(values: list[Any]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return math.fsum(finite) / len(finite) if finite else None


def _correlation(frame: Any, label: str, minimum: int) -> dict[str, Any]:
    paired = frame[["score", label]].replace([np.inf, -np.inf], np.nan).dropna()
    reason = ("INSUFFICIENT_PAIRS" if len(paired) < minimum else
              "CONSTANT_SCORE" if paired["score"].nunique() < 2 else
              "CONSTANT_LABEL" if paired[label].nunique() < 2 else None)
    return {"pairs": len(paired), "reason": reason,
            "pearson": None if reason else float(paired["score"].corr(paired[label])),
            "rank_ic": None if reason else float(paired["score"].rank(method="average").corr(
                paired[label].rank(method="average")))}


def signal_diagnostics(scores: Any, fields: Any, segments: dict[str, list[str]],
                       calendar: list[str], quotes: Any | None = None, *,
                       topk: int = 20, quantiles: int = 5, minimum: int = 30) -> dict[str, Any]:
    """Top membership uses scores only; unavailable labels never select winners.

    Correlations use the old mature close-label split mask. Intraday labels are
    retrospective open[t+1] -> close[t+1], not executed portfolio returns.
    """
    require(type(topk) is int and 1 <= topk <= 100 and 2 <= quantiles <= 20
            and minimum >= quantiles, "SIGNAL_POLICY")
    require(calendar == sorted(set(calendar)) and len(calendar) > 1, "CALENDAR")
    require(scores.index.is_unique and fields.index.is_unique
            and scores.index.names == ["datetime", "instrument"], "SIGNAL_GRID")
    require(scores.index.isin(fields.index).all(), "SCORE_OUTSIDE_FIELDS")
    require(all(str(fields[key].dtype) == "bool" and fields[key].notna().all()
                for key in ("score_eligible", "learning_eligible")), "BOOLEAN_MASKS")
    require(fields.reindex(scores.index)["score_eligible"].all()
            and np.isfinite(scores.to_numpy()).all(), "ACTUAL_FINITE_CAUSAL_SCORES")
    following = dict(zip(calendar[:-1], calendar[1:], strict=True))
    daily = []
    # Index days once; avoid scanning the entire large panel for each session.
    score_days = scores.groupby(level="datetime", sort=True).indices
    for segment, (start, end) in segments.items():
        previous: set[str] | None = None
        for day in (day for day in calendar if start <= day <= end):
            stamp = pd.Timestamp(day)
            selected = scores.iloc[score_days.get(stamp, [])]
            frame = fields.reindex(selected.index).copy()
            frame["score"] = selected
            endpoints = pd.to_datetime(frame["label_endpoint"])
            mature = (frame["learning_eligible"] & endpoints.notna() & (endpoints > stamp)
                      & (endpoints <= pd.Timestamp(end)))
            frame["close_label"] = frame["label"].where(mature)
            frame["intraday"] = np.nan
            frame["overnight"] = np.nan
            execution = following.get(day)
            if quotes is not None and execution is not None and len(frame):
                codes = selected.index.get_level_values("instrument")
                current = quotes.reindex(pd.MultiIndex.from_arrays(
                    [np.repeat(stamp, len(codes)), codes], names=["datetime", "instrument"]))
                after = quotes.reindex(pd.MultiIndex.from_arrays(
                    [np.repeat(pd.Timestamp(execution), len(codes)), codes],
                    names=["datetime", "instrument"]))
                opened, closed = after["$open"].to_numpy(), after["$close"].to_numpy()
                prior = current["$close"].to_numpy()
                valid = np.isfinite(opened) & np.isfinite(closed) & (opened > 0) & (closed > 0)
                intraday = np.full(len(frame), np.nan)
                np.divide(closed, opened, out=intraday, where=valid)
                frame["intraday"] = intraday - 1
                valid = np.isfinite(prior) & (prior > 0) & np.isfinite(opened) & (opened > 0)
                overnight = np.full(len(frame), np.nan)
                np.divide(opened, prior, out=overnight, where=valid)
                frame["overnight"] = overnight - 1
            frame = frame.reset_index().sort_values(["score", "instrument"], kind="stable")
            # Frozen, score-only membership; lexical ties are explicit.
            top = frame.sort_values(["score", "instrument"], ascending=[False, True],
                                    kind="stable").head(topk)
            top_ids = set(top["instrument"])
            groups = []
            for number in range(quantiles):
                group = frame.iloc[number * len(frame) // quantiles:
                                   (number + 1) * len(frame) // quantiles]
                groups.append({"group": number + 1, "members": len(group),
                               "valid_close_labels": int(group["close_label"].notna().sum()),
                               "mean_close_label": _mean(group["close_label"].tolist()),
                               "mean_next_open_intraday": _mean(group["intraday"].tolist())})
            daily.append({"segment": segment, "session": day, "execution_session": execution,
                          "scored": len(frame),
                          "close": _correlation(frame, "close_label", minimum),
                          "next_open_intraday": _correlation(frame, "intraday", minimum),
                          "topk_instruments": sorted(top_ids), "topk_count": len(top),
                          "topk_valid_close_labels": int(top["close_label"].notna().sum()),
                          "topk_close_label_mean": _mean(top["close_label"].tolist()),
                          "topk_next_open_intraday_mean": _mean(top["intraday"].tolist()),
                          "topk_overnight_mean": _mean(top["overnight"].tolist()),
                          "new_top_fraction": len(top_ids - previous) / len(top_ids)
                          if previous is not None and top_ids else None, "groups": groups})
            previous = top_ids if top_ids else None

    def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {"days": len(rows), "close_pearson": _mean([r["close"]["pearson"] for r in rows]),
                "close_rank_ic": _mean([r["close"]["rank_ic"] for r in rows]),
                "intraday_pearson": _mean([r["next_open_intraday"]["pearson"] for r in rows]),
                "intraday_rank_ic": _mean([r["next_open_intraday"]["rank_ic"] for r in rows]),
                "topk_close_label_mean": _mean([r["topk_close_label_mean"] for r in rows]),
                "topk_intraday_mean": _mean([r["topk_next_open_intraday_mean"] for r in rows]),
                "mean_new_top_fraction": _mean([r["new_top_fraction"] for r in rows]),
                "close_reason_days": dict(Counter(r["close"]["reason"] or "VALID" for r in rows))}

    return {"daily": daily, "by_segment": {name: summary([r for r in daily if r["segment"] == name])
                                            for name in segments},
            "by_year": [{"segment": name, "year": year, **summary([
                r for r in daily if r["segment"] == name and r["session"][:4] == year])}
                for name in segments for year in sorted({
                    r["session"][:4] for r in daily if r["segment"] == name})],
            "membership_policy": "SCORE_ONLY_HIGH_FIRST_LEXICAL_TIES_NO_LABEL_FILTER",
            "head_is_actual_portfolio": False,
            "head_interpretation": "DAILY_SCORE_HEAD_NOT_PATH_DEPENDENT_DROPOUT_HOLDINGS",
            "group_returns": "GROSS_LABEL_DIAGNOSTICS_NOT_TRADEABLE_GROUP_PORTFOLIOS",
            "topk": topk, "minimum_pairs": minimum, "quantiles": quantiles,
            "intraday_state": "MEASURED_GROSS_ONLY" if quotes is not None else "NOT_MEASURABLE"}


def account_attribution(report: Any, positions: list[dict[str, Any]], orders: list[dict[str, Any]],
                        ages: list[dict[str, Any]], initial_cash: float) -> dict[str, Any]:
    """Reconcile actual account first, then attribute the unchanged realized path."""
    from qtrade.research.factor_long_backtest import _audit_holding_steps, audit_accounting

    _audit_holding_steps(positions, orders, ages)
    audit = audit_accounting(report, positions, orders, initial_cash)
    gross = report["return"].to_numpy(dtype=float)
    cost = report["cost"].to_numpy(dtype=float)
    net = gross - cost
    require(np.isfinite(gross).all() and (1 + gross > 0).all(), "GROSS_RETURNS")
    gross_wealth, net_wealth = np.cumprod(1 + gross), np.cumprod(1 + net)
    before_net = np.r_[1., net_wealth[:-1]]
    after_gross = np.r_[np.cumprod((1 + gross)[::-1])[::-1][1:], 1.]
    contributions = before_net * cost * after_gross
    drag = float(gross_wealth[-1] - net_wealth[-1])
    require(math.isclose(drag, math.fsum(contributions), rel_tol=1e-9, abs_tol=1e-12),
            "COMPOUND_FEE_ATTRIBUTION")
    prior_nav = np.r_[initial_cash, report["account"].to_numpy()[:-1]]
    pnl = math.fsum(prior_nav * gross)
    fees = math.fsum(order["fee"] for order in orders)
    require(math.isclose(report["account"].iloc[-1] - initial_cash, pnl - fees,
                         rel_tol=1e-9, abs_tol=1e-6), "PNL_FEE_BRIDGE")
    holding_values = [age for record in ages for age in record["holding_steps"].values()]
    daily = [{**row, "gross_return": float(gross[i]), "net_return": float(net[i]),
              "cost_fraction": float(cost[i]),
              "terminal_fee_drag_contribution": float(contributions[i])}
             for i, row in enumerate(audit["daily"])]
    return {"cash_shares_nav_cost_turnover_reconciled": True, "daily": daily,
            "gross_return_compounded_fixed_path": float(gross_wealth[-1] - 1),
            "net_return_compounded": float(net_wealth[-1] - 1),
            "terminal_compound_fee_drag": drag, "sum_daily_cost_fractions": float(cost.sum()),
            "gross_market_pnl_cny_on_actual_capital": pnl, "fees_cny": fees,
            "net_pnl_cny": float(report["account"].iloc[-1] - initial_cash),
            "mean_daily_two_sided_trade_value_over_prior_nav": float(report["turnover"].mean()),
            "holding_steps": {"mean_held_stock_day_age": _mean(holding_values),
                              "maximum": max(holding_values, default=None),
                              "observations": len(holding_values)},
            "realized_holding_intervals": holding_intervals(orders, report.index),
            "by_execution_year": [{"year": int(year), "sessions": len(rows),
                                    "fees_cny": math.fsum(r["fees"] for r in rows),
                                    "gross_market_pnl_cny": math.fsum(
                                        r["opening_nav"] * r["gross_return"] for r in rows),
                                    "net_pnl_cny": rows[-1]["closing_nav"] - rows[0]["opening_nav"]}
                                   for year in sorted({r["session"][:4] for r in daily})
                                   for rows in [[r for r in daily
                                                 if r["session"].startswith(year)]]],
            "interpretation": "FIXED_REALIZED_EXPOSURE_PATH_ARITHMETIC_NOT_ZERO_FEE_RERUN"}


def holding_intervals(orders: list[dict[str, Any]], index: Any) -> dict[str, Any]:
    """FIFO fill interval observations; unfinished holdings are right-censored."""
    calendar = {str(day.date()): position for position, day in enumerate(index)}
    lots: dict[str, list[list[float]]] = {}
    closed = []
    for order in orders:
        amount = float(order["deal_amount"])
        if amount <= 0:
            continue
        symbol, offset = order["instrument"], calendar[order["session"]]
        if order["direction"] == 1:
            lots.setdefault(symbol, []).append([offset, amount])
            continue
        for lot in lots.get(symbol, []):
            consumed = min(amount, lot[1])
            if consumed > 1e-8:
                closed.append({"instrument": symbol, "execution_sessions": offset - int(lot[0]),
                               "normalized_amount": consumed})
                lot[1] -= consumed
                amount -= consumed
        require(amount <= 1e-5, "HOLDING_INTERVAL_NEGATIVE_QUANTITY")
    censored = [{"instrument": symbol, "elapsed_execution_sessions": len(index) - 1 - int(lot[0]),
                 "normalized_amount": lot[1]} for symbol, rows in lots.items()
                for lot in rows if lot[1] > 1e-8]
    return {"fifo_matched_fragments": closed, "terminal_right_censored_lots": censored,
            "mean_closed_fragment_sessions": _mean([r["execution_sessions"] for r in closed]),
            "interpretation": "FILL_INTERVALS_DISTINCT_FROM_END_OF_DAY_HOLDING_STEP_AGE"}


def capacity_diagnostics(orders: list[dict[str, Any]], quotes: Any | None) -> dict[str, Any]:
    if quotes is None or not {"$factor", "$volume", "$capacity"} <= set(quotes):
        return unavailable("ACTUAL_ARCHIVED_VOLUME_FACTOR_CAPACITY_REQUIRED")
    measured, missing = [], 0
    for order in orders:
        key = (pd.Timestamp(order["session"]), order["instrument"])
        if key not in quotes.index:
            missing += 1
            continue
        quote = quotes.loc[key]
        factor, volume, capacity = (float(quote[name]) for name in
                                    ("$factor", "$volume", "$capacity"))
        if not all(math.isfinite(value) for value in (factor, volume, capacity)) \
                or factor <= 0 or volume <= 0 or capacity < 0:
            missing += 1
            continue
        amount = float(order["deal_amount"])
        measured.append({"session": order["session"], "instrument": order["instrument"],
                         "filled_raw_shares": amount * factor,
                         "observed_same_day_raw_volume": volume * factor,
                         "filled_fraction_same_day_volume": amount / volume,
                         "used_fraction_frozen_capacity": amount / capacity
                         if capacity > 0 else None,
                         "scale_to_frozen_capacity_fixed_orders": capacity / amount
                         if amount else None})
    return {"state": "STATIC_OBSERVED_FILL_ESTIMATE", "orders": measured,
            "missing_volume_orders": missing,
            "maximum_same_day_participation": max((r["filled_fraction_same_day_volume"]
                                                     for r in measured), default=None),
            "capital_or_cost_sensitivity_rerun": False,
            "limitations": ["SAME_DAY_VOLUME_IS_EX_POST_NOT_PREOPEN_CAPACITY",
                            "CAPITAL_SCALING_CHANGES_ORDERS_CASH_FEES_AND_FILLS_REQUIRES_RERUN"]}


def regime_diagnostics(report: Any, benchmark_quotes: Any | None) -> dict[str, Any]:
    """Fixed descriptive regimes: lagged ETF trailing20 close return >=0 or <0."""
    if benchmark_quotes is None or "$close" not in benchmark_quotes:
        return unavailable("ACTUAL_ETF_HISTORY_REQUIRED_FOR_LAGGED_MARKET_STATES")
    require(set(benchmark_quotes.index.get_level_values("instrument")) == {"SH510300"},
            "REGIME_ETF_SCOPE")
    close = benchmark_quotes["$close"].droplevel("instrument").sort_index()
    valid = close.where(np.isfinite(close) & close.gt(0))
    state = (valid / valid.shift(20) - 1).shift(1).reindex(report.index)
    net = report["return"] - report["cost"]
    rows = []
    for name, mask in (("LAGGED_20_UP_OR_FLAT", state.ge(0)), ("LAGGED_20_DOWN", state.lt(0))):
        selected = net[mask]
        rows.append({"regime": name, "days": len(selected),
                     "mean_daily_net_return": _mean(selected.tolist()),
                     "mean_daily_turnover": _mean(report.loc[mask, "turnover"].tolist())})
    return {"state": "DESCRIPTIVE_RULE_FROZEN_FOR_THIS_POSTHOC_DIAGNOSIS",
            "rule": "SH510300_CLOSE_T_MINUS1_OVER_T_MINUS21",
            "threshold": 0, "unknown_history_days": int(state.isna().sum()), "groups": rows,
            "parameter_selection": False, "unseen_claim": False}


def projection_summary(projection: dict[str, Any]) -> dict[str, Any]:
    disabled()
    require(projection.get("state") == "FINAL_ACCEPTED_OBSERVED_HISTORY_PROJECTION"
            and projection.get("live_trading_enabled") is False
            and projection.get("replay_performed") is False, "ACCEPTED_PROJECTION_REQUIRED")
    rows, counts = [], Counter()
    for job in projection["results"]:
        for slot in job["portfolios"]:
            counts[slot["state"]] += 1
            rejected = slot["state"] == "REJECTED"
            require(slot["state"] in {"REJECTED", "COMPLETE_RESEARCH_ONLY"}, "TERMINAL_SLOT")
            require(not rejected or all(slot.get(key) is None for key in
                    ("metrics", "accepted_nav", "annual_performance", "execution_diagnostics")),
                    "REJECTED_FINANCIALS_MUST_STAY_NULL")
            benchmark = job["market_benchmarks"].get(slot["segment"])
            metric = slot["metrics"]
            benchmark_net = benchmark.get("metrics", {}).get("total_return_net") \
                if benchmark and benchmark["state"] == "COMPLETE_RESEARCH_ONLY" else None
            actual_etf = bool(benchmark and benchmark.get("instrument") == "SH510300"
                              and benchmark_net is not None)
            diagnostic = job["diagnostics"][slot["segment"]]
            pearson, rank = diagnostic["ic"], diagnostic["rank_ic"]
            rows.append({"job_id": job["job_id"], "task_name": job["task_name"],
                         "segment": slot["segment"], "policy_id": slot["policy_id"],
                         "state": slot["state"], "close_pearson": pearson, "close_rank_ic": rank,
                         "pearson_rank_sign_disagreement": pearson * rank < 0
                         if pearson is not None and rank is not None else None,
                         "metrics": metric, "execution_diagnostics": slot["execution_diagnostics"],
                         "annual_performance": slot["annual_performance"],
                         "valuation_diagnostics": slot.get("valuation_diagnostics"),
                         "actual_etf_benchmark": benchmark if actual_etf else None,
                         "arithmetic_excess_total_return": (
                             metric["total_return_net"] - benchmark_net)
                         if metric is not None and actual_etf else None,
                         "benchmark_comparison": (
                             "EXECUTED_80_PERCENT_SH510300_NOT_100_PERCENT_INDEX")
                         if actual_etf else "NOT_MEASURABLE",
                         "rejection": {key: slot.get(key) for key in
                            ("reason", "error_code", "rejection_session", "failure_artifacts")}
                         if rejected else None,
                         "detailed_attribution": unavailable("FROZEN_LEDGER_FILES_NOT_READ")})
    require(counts["COMPLETE_RESEARCH_ONLY"] == projection["portfolio_outcome_counts"][
        "COMPLETE_RESEARCH_ONLY"] and counts["REJECTED"] == projection["null_metric_slots"],
        "PROJECTION_SLOT_COUNTS")
    return {"schema_version": SCHEMA, "state": "PROJECTION_ONLY_DIAGNOSTICS",
            "plan_id": projection["plan_id"], "slots": rows, "slot_counts": dict(counts),
            "pit_industry_attribution": unavailable("NO_FROZEN_POINT_IN_TIME_INDUSTRY_INPUT"),
            "pit_size_attribution": unavailable("NO_FROZEN_POINT_IN_TIME_MARKET_CAP_INPUT"),
            "model_selection_performed": False, "training_performed": False,
            "portfolio_replay_performed": False, "paper_admission": False,
            "live_trading_enabled": False, "limitations": LIMITATIONS}


def analyze_archives(projection: dict[str, Any], archive_base: Path, preparation_root: Path,
                     reader: PinnedReader) -> dict[str, Any]:
    """Use old physical pins, never compare historical execution to new source hashes."""
    report = projection_summary(projection)
    by_job = {job["job_id"]: job for job in projection["results"]}
    quote_cache: dict[str, Any] = {}
    reports = {}
    for job_id, job in by_job.items():
        root = archive_base / job_id
        result = reader.document(root / "result.json", job["analysis_reference"][
            "native_result_file_sha256"])
        require(result["run_id"] == job["run_id"] and result["model_ref"] == job["model_ref"]
                and result["result_sha256"] == digest({k: v for k, v in result.items()
                                                       if k != "result_sha256"}),
                "ORIGINAL_NATIVE_RESULT_BINDING")

        def document(name: str, root: Path = root,
                     result: dict[str, Any] = result) -> dict[str, Any]:
            return reader.document(root / name, result["files"][name]["sha256"])

        def frame(name: str, root: Path = root, result: dict[str, Any] = result) -> Any:
            return reader.frame(root / name, result["files"][name]["sha256"])

        spec = document("spec.json")
        require(result["spec_sha256"] == digest(spec), "ORIGINAL_SPEC")
        preparation = reader.document(preparation_root / "preparation.json",
                                      spec["preparation_sha256"])
        require(preparation["dataset"]["dataset_id"] == spec["dataset_id"], "PREPARATION_DATASET")
        if not quote_cache:
            for name in ("quotes.parquet", "benchmark-quotes.parquet"):
                quote_cache[name] = reader.frame(preparation_root / name,
                                                 preparation["files"][name]["sha256"])
                q = quote_cache[name]
                require(set(q.index.names) == {"datetime", "instrument"}, "QUOTE_INDEX")
                quote_cache[name] = q.reorder_levels(["datetime", "instrument"]).sort_index()
        scores = frame("scores.parquet")["score"]
        fields = frame("inputs/eligibility-labels.parquet")
        require(len(scores) == job["prediction_rows"], "SCORE_COUNT")
        reports[job_id] = signal_diagnostics(scores, fields, spec["segments"],
                                             preparation["calendar"], quote_cache["quotes.parquet"])
        native_slots = {(slot["segment"], slot["policy_id"]): slot
                        for slot in result["portfolio_runs"]}
        require(len(native_slots) == len(result["portfolio_runs"]), "DUPLICATE_NATIVE_SLOT")
        for row in (row for row in report["slots"] if row["job_id"] == job_id):
            prefix = f"portfolios/{row['segment']}-{row['policy_id']}"
            original = native_slots[row["segment"], row["policy_id"]]
            require(original["state"] == row["state"], "SLOT_STATE")
            original_benchmark = result["market_benchmarks"][row["segment"]]
            if row["state"] == "REJECTED":
                # Each failure is resolved independently: same code need not mean same stock/date.
                rejection = document(prefix + "/rejection.json")
                verify_portfolio_join(rejection, original, original_benchmark)
                require(all(
                    row["rejection"][key] == original.get(key) for key in row["rejection"]
                ) and all(original.get(key) is None for key in (
                    "metrics", "accepted_nav", "annual_performance", "execution_diagnostics"
                )), "ORIGINAL_REJECTION_BINDING")
                failure_names = {"failed-valuation.json", "failed-execution-orders.json",
                                 "failed-decisions.json"}
                require(set(original["failure_artifacts"]) == failure_names and all(
                    result["files"][prefix + "/" + name]["sha256"]
                    == original["failure_artifacts"][name] for name in failure_names
                ), "ORIGINAL_FAILURE_ARTIFACT_PINS")
                failed = document(prefix + "/failed-valuation.json")
                require(failed["session"] == original["rejection_session"],
                        "ORIGINAL_REJECTION_SESSION")
                row["rejection"]["original_failed_valuation"] = failed
                row["rejection"]["orders_before_failure"] = len(document(
                    prefix + "/failed-execution-orders.json")["orders"])
                row["rejection"]["original_failed_decisions"] = document(
                    prefix + "/failed-decisions.json")
                row["rejection"]["original_failed_valuation_audit"] = document(
                    prefix + "/failed-valuation-audit.json")
                row["detailed_attribution"] = {"state": "REJECTED_UNVALUED", "metrics": None,
                                               "accepted_nav": None, "failure_context": failed}
                continue
            summary = document(prefix + "/summary.json")
            verify_portfolio_join(summary, original, original_benchmark)
            native = frame(prefix + "/report.parquet")
            positions = document(prefix + "/positions.json")["positions"]
            orders = document(prefix + "/execution-orders.json")["orders"]
            ages = document(prefix + "/holding-steps.json")["ages"]
            details = account_attribution(native, positions, orders, ages, summary["initial_cash"])
            require(math.isclose(details["net_return_compounded"],
                                 row["metrics"]["total_return_net"], rel_tol=1e-9, abs_tol=1e-10),
                    "ORIGINAL_METRIC_PARITY")
            details["capacity"] = capacity_diagnostics(orders, quote_cache["quotes.parquet"])
            details["regimes"] = regime_diagnostics(native, quote_cache["benchmark-quotes.parquet"])
            bench_prefix = f"market-benchmarks/{row['segment']}"
            benchmark = frame(bench_prefix + "/report.parquet")
            require(native.index.equals(benchmark.index), "ETF_EXECUTION_CALENDAR")
            details["actual_etf_net_return_recomputed"] = float((
                1 + benchmark["return"] - benchmark["cost"]).prod() - 1)
            require(row["actual_etf_benchmark"] is not None and math.isclose(
                details["actual_etf_net_return_recomputed"], row["actual_etf_benchmark"]["metrics"][
                    "total_return_net"], rel_tol=1e-9, abs_tol=1e-10), "ACTUAL_ETF_PARITY")
            details["state"] = "RECONCILED_FROZEN_LEDGER_ATTRIBUTION"
            row["detailed_attribution"] = details
    reader.recheck()
    report.update(state="FROZEN_ARCHIVE_ALPHA_DIAGNOSTICS", signal_diagnostics=reports,
                  input_pins=dict(reader.pins), consumed_input_bytes=reader.bytes)
    return report
