"""Quote-boundary restrictions; source data and missing-held-mark rules stay strict."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qtrade.research.combinatorial_data import _write_provider_symbol, normalize_quotes
from qtrade.research.combinatorial_native import _ValuationAudit
from qtrade.research.factor_strategy_backtest import HeldMarkUnavailable, validate_quotes


@pytest.fixture
def daily():
    return pd.DataFrame({
        "date": ["2025-01-02", "2025-01-03", "2025-01-06"],
        "instrument": "sh.600000", "close": [10.0, 11.0, 12.0],
        "hfq_open": [20.0, 22.0, 24.0], "hfq_high": [20.2, 22.2, 24.2],
        "hfq_low": [19.8, 21.8, 23.8], "hfq_close": [20.0, 22.0, 24.0],
        "volume": 100000.0, "amount": [1000000.0, 1100000.0, 1200000.0],
        "raw_valid": True, "adjustment_valid": True,
        "buy_eligible": True, "sell_eligible": True,
    })


def quotes_for(daily):
    days = daily["date"].tolist()
    quotes = normalize_quotes(daily, days)
    quotes["instrument"] = "SH600000"
    return quotes.reset_index().set_index(["instrument", "datetime"])


def assert_unpriced_blocked(quotes, row=1):
    quote = quotes.iloc[row]
    assert quote[["$open", "$high", "$low", "$close", "$factor"]].isna().all()
    assert quote[["$buy_block", "$sell_block", "$capacity"]].tolist() == [1.0, 1.0, 0.0]


def test_raw_sell_permission_cannot_admit_missing_adjustment_price(daily):
    daily.loc[1, ["adjustment_valid", "buy_eligible"]] = False
    daily.loc[1, ["hfq_open", "hfq_high", "hfq_low", "hfq_close"]] = np.nan
    before = daily.copy(deep=True)
    assert daily.loc[1, "raw_valid"] and daily.loc[1, "sell_eligible"]
    quotes = quotes_for(daily)
    assert_unpriced_blocked(quotes)
    assert quotes.iloc[2]["$capacity"] == 0  # Previous-session capacity remains causal.
    validate_quotes(quotes, ["SH600000"], daily["date"].tolist())
    pd.testing.assert_frame_equal(daily, before)


def test_actual_sz302132_20250102_missing_hfq_row_is_blocked_in_provider_bytes(tmp_path):
    # Recorded production offender; no whole-dataset read or fabricated HFQ price.
    daily = pd.DataFrame([{
        "instrument": "sz.302132", "date": "2025-01-02", "candidate": True,
        "tradestatus": "1", "raw_valid": True, "adjustment_valid": False,
        "buy_eligible": False, "sell_eligible": True, "open": 71.01, "close": 67.24,
        "hfq_open": None, "hfq_high": None, "hfq_low": None, "hfq_close": None,
        "volume": 16742519.0, "amount": 1153350246.02,
    }])
    before = daily.copy(deep=True)
    quotes = normalize_quotes(daily, ["2025-01-02"])
    assert_unpriced_blocked(quotes, row=0)
    _write_provider_symbol(tmp_path, "SZ302132", quotes)
    for field in ("open", "close", "factor", "buy_block", "sell_block", "capacity"):
        stored = np.fromfile(tmp_path / "features/sz302132" / (field + ".day.bin"), dtype="<f4")
        assert len(stored) == 2 and stored[0] == 0  # Native binary's calendar offset.
        if field in {"open", "close", "factor"}:
            assert np.isnan(stored[1])
        else:
            assert stored[1] == (0 if field == "capacity" else 1)
    pd.testing.assert_frame_equal(daily, before)


@pytest.mark.parametrize("field", ["hfq_open", "hfq_high", "hfq_low", "hfq_close"])
@pytest.mark.parametrize("value", [1e40, 1e-50, 0.0, -1.0, np.inf, np.nan])
def test_nonpositive_nonfinite_or_float32_unrepresentable_prices_block(daily, field, value):
    daily.loc[1, field] = value
    quotes = quotes_for(daily)
    assert_unpriced_blocked(quotes)
    assert quotes.iloc[2]["$capacity"] == 0
    validate_quotes(quotes, ["SH600000"], daily["date"].tolist())


@pytest.mark.parametrize("raw_close", [1e50, 1e-50])
def test_float32_factor_underflow_or_overflow_blocks_without_substitution(daily, raw_close):
    daily.loc[1, "close"] = raw_close
    quotes = quotes_for(daily)
    assert_unpriced_blocked(quotes)
    validate_quotes(quotes, ["SH600000"], daily["date"].tolist())


@pytest.mark.parametrize("normalized", [float(np.finfo("float32").max),
                                       float(np.finfo("float32").smallest_subnormal)])
def test_representable_float32_positive_price_boundaries_remain_observed(daily, normalized):
    daily.loc[1, "hfq_open"] = normalized * 20.0
    quotes = quotes_for(daily)
    assert quotes.iloc[1]["$open"] == float(np.float32(normalized))
    assert quotes.iloc[1][["$buy_block", "$sell_block"]].tolist() == [0.0, 0.0]
    validate_quotes(quotes, ["SH600000"], daily["date"].tolist())


@pytest.mark.parametrize("volume", [np.nan, np.inf, -1.0, 0.0])
@pytest.mark.parametrize("adjustment_valid", [True, False])
def test_invalid_raw_volume_is_not_hidden_by_quote_restrictions(daily, volume, adjustment_valid):
    daily.loc[1, "volume"] = volume
    daily.loc[1, "adjustment_valid"] = adjustment_valid
    with pytest.raises(ValueError, match="QUOTE_SOURCE_VOLUME_INVALID"):
        quotes_for(daily)


@pytest.mark.parametrize("volume", [1e40, 1e-50])
def test_float32_volume_overflow_or_underflow_fails_instead_of_silent_block(daily, volume):
    daily.loc[1, "volume"] = volume
    with pytest.raises(ValueError, match="QUOTE_PROVIDER_VOLUME_INVALID"):
        quotes_for(daily)


def test_float32_capacity_overflow_fails_instead_of_zero_liquidity(daily):
    daily.loc[0, "volume"] = 1e36  # Representable normalized volume at factor0.1.
    daily.loc[1, "close"] = 1.1e40  # Factor1e-40 still positive in float32.
    daily.loc[1, "volume"] = 1e-10  # Its own normalized volume remains representable.
    with pytest.raises(ValueError, match="QUOTE_PROVIDER_CAPACITY_INVALID"):
        quotes_for(daily)


def test_valid_quote_values_keep_original_float32_cash_share_and_change_semantics(daily):
    actual = normalize_quotes(daily, daily["date"].tolist())
    expected = pd.DataFrame({
        "$open": [1.0, 1.1, 1.2], "$high": [1.01, 1.11, 1.21],
        "$low": [0.99, 1.09, 1.19], "$close": [1.0, 1.1, 1.2],
        "$volume": [1000000.0] * 3, "$amount": [1000000.0, 1100000.0, 1200000.0],
        "$factor": [0.1] * 3, "$vwap": [1.0, 1.1, 1.2],
        "$buy_block": [0.0] * 3, "$sell_block": [0.0] * 3,
        "$capacity": [0.0, 10000.0, 10000.0],
        "$change": [np.nan, 0.1, 1 / 11],
    }, index=pd.DatetimeIndex(daily["date"], name="datetime")).astype("float32").astype("float64")
    pd.testing.assert_frame_equal(actual, expected)


def test_valid_prices_preserve_original_directional_restrictions(daily):
    daily.loc[1, "buy_eligible"] = False
    daily.loc[2, "sell_eligible"] = False
    quotes = quotes_for(daily)
    assert quotes[["$buy_block", "$sell_block"]].values.tolist() == [
        [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]


def test_unobserved_row_can_retain_missing_volume_without_inventing_a_quote(daily):
    daily.loc[1, ["raw_valid", "adjustment_valid"]] = False
    daily.loc[1, ["volume", "amount"]] = np.nan
    quotes = quotes_for(daily)
    assert_unpriced_blocked(quotes)


def test_non_suspension_held_missing_adjustment_still_rejects_valuation(daily):
    daily.loc[1, "adjustment_valid"] = False
    quotes = quotes_for(daily)
    assert_unpriced_blocked(quotes)
    controls = pd.DataFrame({"candidate": True, "list_state": "LISTED", "tradestatus": "1"},
                            index=quotes.index)

    class HeldPosition:
        def get_stock_list(self):
            return ["SH600000"]

        def get_stock_amount(self, code):
            return 100.0

        def get_stock_price(self, code):
            return 1.0

        def get_cash(self):
            return 1000.0

    audit = _ValuationAudit({"calendar": daily["date"].tolist(), "valuation_controls": controls},
                            quotes, "CONFIRMED_SUSPENSION_LAST_MARK")
    audit.mark(HeldPosition(), pd.Timestamp(daily.loc[0, "date"]))
    with pytest.raises(HeldMarkUnavailable):
        audit.mark(HeldPosition(), pd.Timestamp(daily.loc[1, "date"]))
    assert str(pd.Timestamp(daily.loc[1, "date"]).date()) not in audit.snapshots
