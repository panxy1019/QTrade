"""Independent allocation/causality oracles; no fixture PnL is native evidence."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qtrade.research import qlib_benchmark_portfolio as portfolio
from qtrade.research import qlib_benchmark_strategies as strategies


def history():
    days = pd.bdate_range("2024-01-02", periods=40)
    index = pd.MultiIndex.from_product(
        [days, ["SH600000", "SH600001"]], names=["datetime", "instrument"]
    )
    return pd.DataFrame(
        {
            "close": [
                10 + (i // 2) * 0.1 + ((i // 2) % 3) * (i % 2) * 0.2 for i in range(len(index))
            ]
        },
        index=index,
    )


def test_fixed_strategy_specs_and_total_order_tie_bridge_leave_raw_scores_unchanged():
    assert len(strategies.STRATEGIES) == 7
    assert strategies.specification("topk_dropout")["n_drop"] == 2
    assert strategies.specification("equal_daily")["n_drop"] is None
    assert strategies.specification("equal_5session")["rebalance_sessions"] == 5
    assert strategies.specification("equal_20session")["rebalance_sessions"] == 20
    with pytest.raises(ValueError, match="UNKNOWN_STRATEGY"):
        strategies.specification("arbitrary")
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-02"), code) for code in ["SH600002", "SH600000", "SH600001"]],
        names=["datetime", "instrument"],
    )
    raw = pd.Series([1.0, 1.0, 2.0], index=index, name="score")
    original = raw.copy()
    ordinal = strategies.ordinal_signal(raw)
    assert raw.equals(original)
    assert ordinal.xs(pd.Timestamp("2024-01-02")).to_dict() == {
        "SH600000": 2.0,
        "SH600001": 3.0,
        "SH600002": 1.0,
    }


def test_equal_score_and_capped_allocations_preserve_negative_scores_and_declared_cash():
    score = pd.Series({"SH600002": -3.0, "SH600000": -1.0, "SH600001": -2.0})
    weights, evidence = strategies.target_weights(score, None, None, "score_daily")
    assert evidence["selected"] == ["SH600000", "SH600001", "SH600002"]
    assert weights == {"SH600000": 2 / 3, "SH600001": 1 / 3, "SH600002": 0}
    capped, _ = strategies.target_weights(score, None, None, "score_capped_daily")
    assert max(capped.values()) * 0.8 <= 0.08 + 1e-12
    assert sum(capped.values()) < 1  # unused budget is cash, not redistributed
    tied, evidence = strategies.target_weights(score * 0, None, None, "score_daily")
    assert set(tied.values()) == {1 / 3} and evidence["constant_selected_scores"] is True
    equal, _ = strategies.target_weights(score, None, None, "equal_daily")
    assert equal == tied


def test_inverse_volatility_has_exact_past_window_floor_and_future_invariance():
    raw = history()
    day = raw.index.get_level_values("datetime").unique()[24]
    scores = pd.Series({"SH600000": 1.0, "SH600001": 2.0})
    weights, evidence = strategies.target_weights(scores, raw, day, "inverse_vol_daily")
    expected = {}
    for code in scores.index:
        closes = raw.xs(code, level="instrument").loc[:day, "close"].iloc[-21:].to_numpy()
        expected[code] = 1 / max(float(np.std(closes[1:] / closes[:-1] - 1)), 0.005)
    assert weights == pytest.approx(
        {code: value / sum(expected.values()) for code, value in expected.items()}
    )
    assert all(
        row["close_count"] == 21 and row["last_history_session"] == str(day.date())
        for row in evidence["weight_inputs"].values()
    )
    changed = raw.copy()
    changed.loc[changed.index.get_level_values("datetime") > day, "close"] = 1e20
    assert strategies.target_weights(scores, changed, day, "inverse_vol_daily") == (
        weights,
        evidence,
    )
    gap = raw.drop((raw.index.get_level_values("datetime").unique()[20], "SH600000"))
    with pytest.raises(ValueError, match="HISTORY_INCOMPLETE"):
        strategies.target_weights(scores, gap, day, "inverse_vol_daily")


def test_underage_share_lock_rescales_free_budget_and_discloses_unavoidable_deviation():
    plan = strategies.plan_amounts(
        holdings={"A": 90}, cash=100, ages={"A": 1}, weights={"B": 1}, closes={"A": 10, "B": 5}
    )
    assert plan["targets"] == {"A": 90, "B": 0}
    assert plan["underage_locked"] == ["A"]
    assert plan["target_gross_after_age_locks"] == 0.9
    assert plan["unavoidable_target_gross_excess"] == pytest.approx(0.1)
    released = strategies.plan_amounts(
        holdings={"A": 90}, cash=100, ages={"A": 2}, weights={"B": 1}, closes={"A": 10, "B": 5}
    )
    assert released["targets"] == {"A": 0, "B": 160}


@pytest.mark.parametrize("fault", ["missing-close", "nan-close", "negative-weight", "over-budget"])
def test_no_stale_mark_fallback_or_hidden_unsafe_weights(fault):
    closes, weights = {"A": 10.0, "B": 5.0}, {"B": 1.0}
    if fault == "missing-close":
        del closes["A"]
    if fault == "nan-close":
        closes["A"] = np.nan
    if fault == "negative-weight":
        weights["B"] = -0.1
    if fault == "over-budget":
        weights["A"] = 0.5
    with pytest.raises(ValueError):
        strategies.plan_amounts(
            holdings={"A": 10.0}, cash=100.0, ages={"A": 2}, weights=weights, closes=closes
        )


def test_common_thirty_pair_diagnostics_keep_finance_unchanged_and_aggregate_valid_days_only():
    days = pd.bdate_range("2024-01-02", periods=4)
    index = pd.MultiIndex.from_tuples(
        [
            (day, f"SH600{i:03d}")
            for day, count in zip(days, [29, 30, 35, 40], strict=True)
            for i in range(count)
        ],
        names=["datetime", "instrument"],
    )
    score = pd.Series([float(i) for i in range(len(index))], index=index, name="score")
    label = score.copy().rename("label")
    score.loc[days[2]] = 1
    label.loc[days[3]] = np.nan
    report = pd.DataFrame(
        {"return": [0.01] * 4, "cost": [0.001] * 4, "turnover": [0.1] * 4, "bench": [0.0] * 4},
        index=days,
    )
    original, _ = portfolio.replay._metrics(report, score, label)
    metrics, diagnostic = portfolio.benchmark_metrics(report, score, label, {str(days[3].date())})
    assert {key: value for key, value in metrics.items() if key not in {"ic", "rank_ic"}} == {
        key: value for key, value in original.items() if key not in {"ic", "rank_ic"}
    }
    assert metrics["ic"] == pytest.approx(1) and metrics["rank_ic"] == pytest.approx(1)
    assert diagnostic["minimum_pairs"] == 30
    assert diagnostic["ic_valid_days"] == diagnostic["rank_ic_valid_days"] == 1
    assert [row["reason"] for row in diagnostic["days"]] == [
        "INSUFFICIENT_PAIRS",
        None,
        "CONSTANT_PREDICTION",
        "SEGMENT_ENDPOINT_PURGED",
    ]
