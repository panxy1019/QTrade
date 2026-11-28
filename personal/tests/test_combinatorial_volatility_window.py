"""Exact old-kernel oracle and bounded-access checks for the new native adapter."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_native as native
from qtrade.research import qlib_benchmark_strategies as strategies


@pytest.fixture
def panel():
    days = pd.bdate_range("2025-01-02", periods=40, name="datetime")
    codes = [f"SH{600000 + i}" for i in range(30)]
    index = pd.MultiIndex.from_product([days, codes], names=["datetime", "instrument"])
    prices = [
        10 + j + i * 0.03 + np.sin(i * (j + 1) / 7) * 0.2
        for i in range(len(days)) for j in range(len(codes))
    ]
    # Unsorted source and tied scores exercise the original sorting/tie rules.
    raw = pd.DataFrame({"close": prices}, index=index).sample(frac=1, random_state=7)
    scores = pd.Series([float(i // 2) for i in range(len(codes))], index=codes[::-1])
    return days, codes, raw, scores


def outcome(score, raw, day):
    try:
        return ("OK", strategies.target_weights(score, raw, day, "inverse_vol_daily"))
    except Exception as error:
        return (type(error), error.args)


def assert_oracle(raw, scores, days):
    bounded = native._InverseVolatilityHistory(raw)
    for day in days:
        assert outcome(scores, bounded.window(day), day) == outcome(scores, raw, day)


def test_multiday_weights_evidence_and_series_input_match_full_kernel(panel):
    days, _, raw, scores = panel
    selected_days = [days[20], days[24], days[31], days[-1]]
    assert_oracle(raw, scores, selected_days)
    assert_oracle(raw["close"], scores, selected_days)
    assert_oracle(raw, scores * 0 + 1, selected_days)


def test_future_prices_and_future_only_symbol_cannot_change_weights(panel):
    days, _, raw, scores = panel
    day = days[25]
    original = raw.loc[raw.index.get_level_values("datetime") <= day]
    polluted = raw.copy()
    polluted.loc[polluted.index.get_level_values("datetime") > day, "close"] = np.inf
    future_index = pd.MultiIndex.from_tuples(
        [(days[-1] + pd.Timedelta(days=20), "FUTURE_ONLY")], names=raw.index.names
    )
    polluted = pd.concat([polluted, pd.DataFrame({"close": [-100.0]}, index=future_index)])
    assert outcome(scores, original, day) == outcome(scores, polluted, day)
    assert_oracle(polluted, scores, [day])


@pytest.mark.parametrize("kind", ["global_day", "selected_day", "nan", "inf", "zero", "negative"])
def test_missing_observations_and_invalid_prices_keep_original_errors(panel, kind):
    days, _, raw, scores = panel
    selected = strategies.ranked(scores)[0][0]
    if kind == "global_day":
        raw = raw.drop(days[17], level="datetime")
    elif kind == "selected_day":
        raw = raw.drop((days[17], selected))
    else:
        raw.loc[(days[17], selected), "close"] = {
            "nan": np.nan, "inf": np.inf, "zero": 0.0, "negative": -1.0
        }[kind]
    assert_oracle(raw, scores, [days[20], days[30], days[-1]])


def test_short_and_zero_history_empty_and_invalid_scores_match_full_kernel(panel):
    days, _, raw, scores = panel
    before = days[0] - pd.Timedelta(days=1)
    assert_oracle(raw, scores, [before, days[0], days[19]])
    assert_oracle(raw, scores.iloc[:0], [before, days[20]])
    assert_oracle(raw.iloc[:0], scores.iloc[:0], [before, days[20]])
    assert_oracle(raw.iloc[:0], scores, [before, days[20]])
    assert_oracle(raw, pd.Series([1.0, 2.0], index=["same", "same"]), [days[20]])
    assert_oracle(raw, pd.Series([np.nan], index=["MISSING"]), [days[20]])


def test_lazy_lookup_preserves_missing_symbol_and_first_error_order(panel):
    days, codes, raw, _ = panel
    missing_first = pd.Series([2.0, 1.0], index=["MISSING", codes[0]])
    missing_later = pd.Series([2.0, 1.0], index=[codes[0], "MISSING"])
    assert_oracle(raw, missing_first, [days[19], days[20]])
    assert_oracle(raw, missing_later, [days[19], days[20]])
    assert outcome(missing_later, raw, days[19]) == (
        ValueError, ("QLIB_BENCHMARK_VOLATILITY_HISTORY_INCOMPLETE_NO_FILL",)
    )
    assert outcome(missing_later, raw, days[20]) == (KeyError, ("MISSING",))


def test_each_rebalance_only_reads_top20_times21_without_rescanning_calendar(panel, monkeypatch):
    days, _, raw, scores = panel
    expected = {day: outcome(scores, raw, day) for day in days[20:]}
    history = native._InverseVolatilityHistory(raw)
    original_levels = pd.MultiIndex.get_level_values
    original_xs = native._InverseVolatilityWindow.xs
    accesses = []

    def no_full_calendar_scan(index, level):
        if level == "datetime" and len(index) > 21:
            pytest.fail("rebalance rescanned the complete panel calendar")
        return original_levels(index, level)

    def counted_xs(window, code, level):
        result = original_xs(window, code, level)
        accesses.append((code, len(window.index), len(result)))
        return result

    monkeypatch.setattr(pd.MultiIndex, "get_level_values", no_full_calendar_scan)
    monkeypatch.setattr(native._InverseVolatilityWindow, "xs", counted_xs)
    selected = [code for code, _ in strategies.ranked(scores)[:20]]
    for day in days[20:]:
        accesses.clear()
        assert outcome(scores, history.window(day), day) == expected[day]
        assert [code for code, _, _ in accesses] == selected
        assert all(window == 21 and rows == 21 for _, window, rows in accesses)


def test_instance_binding_keeps_signal_shift_dataframe_scores_and_evidence(panel):
    days, _, raw, scores = panel
    calls = []

    def get_step_time(step, shift):
        calls.append((step, shift))
        return days[25] + pd.Timedelta(hours=15), days[25] + pd.Timedelta(hours=16)

    instance = SimpleNamespace(trade_calendar=SimpleNamespace(
        get_trade_step=lambda: 3, get_step_time=get_step_time
    ))
    untouched = SimpleNamespace(generate_target_weight_position="other-instance")
    decisions = [{"session": "existing-evidence"}]
    native._bind_inverse_volatility_window(instance, raw, decisions)
    expected_weights, expected_evidence = strategies.target_weights(
        scores, raw, days[25], "inverse_vol_daily"
    )
    assert instance.generate_target_weight_position(
        scores.to_frame("score"), None, None, None
    ) == expected_weights
    assert decisions == [{"session": "existing-evidence", **expected_evidence}]
    assert calls == [(3, 1)]
    assert untouched.generate_target_weight_position == "other-instance"
