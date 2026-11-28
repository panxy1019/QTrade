"""Independent arithmetic counterexamples; these fixtures are not factor acceptance."""

from __future__ import annotations

import copy
import math
from datetime import UTC, date, datetime, timedelta

import pytest

from qtrade.research.qlib_core.public_factors import (
    CLOCK_POLICY,
    FIELD_UNITS,
    catalog,
    evaluate_factor,
)

OBSERVED = datetime(2026, 11, 4, 8, tzinfo=UTC)
AUDIT = OBSERVED + timedelta(minutes=1)


def sample(count=300):
    start = date(2023, 1, 2)
    days = [start + timedelta(days=i) for i in range(count * 2)]
    sessions = [day.isoformat() for day in days if day.weekday() < 5][:count]
    rows = [
        {
            "session": day,
            "open": 10.0,
            "high": 11.0,
            "low": 9.0,
            "close": 10.0,
            "volume": 100.0,
            "amount": 1000.0,
            "turnover_rate": 0.02,
            "adjustment_valid": True,
        }
        for day in sessions
    ]
    return sessions, rows


def run(factor, rows, sessions, **kwargs):
    return evaluate_factor(
        factor,
        rows,
        sessions=sessions,
        decision_session=kwargs.pop("decision_session", sessions[-1]),
        evidence_observed_at=kwargs.pop("evidence_observed_at", OBSERVED),
        audit_asof=kwargs.pop("audit_asof", AUDIT),
        input_units=kwargs.pop("input_units", FIELD_UNITS),
        **kwargs,
    )


def prices(rows, returns, start=100.0):
    values = [start]
    for value in returns:
        values.append(values[-1] * (1 + value))
    assert len(values) == len(rows)
    for row, value in zip(rows, values, strict=True):
        row.update(open=value, high=value * 1.1, low=value * 0.9, close=value)
    return rows


def test_closed_catalog_has_twelve_definitions_and_does_not_claim_independence():
    definitions = catalog()
    assert len(definitions) == len({row["factor_id"] for row in definitions}) == 12
    assert all(row["overlap"] and len(row["definition_sha256"]) == 64 for row in definitions)
    assert all(row["historical_pit_certified"] is False for row in definitions)
    assert all(row["formula_language"] == "DOCUMENTATION_ONLY" for row in definitions)
    definitions[0]["required_units"]["close"] = "changed"
    assert catalog()[0]["required_units"]["close"] == FIELD_UNITS["close"]
    sessions, rows = sample()
    with pytest.raises(ValueError, match="UNREVIEWED_FACTOR"):
        run("__import__('os').system('anything')", rows, sessions)


def test_skip_recent_momentum_is_not_momentum_with_a_renamed_window():
    sessions, rows = sample(280)
    for i, row in enumerate(rows):
        row["close"] = float(100 + i)
    decision = sessions[252]
    result = run("momentum252_skip21", rows, sessions, decision_session=decision)
    assert result["value"] == pytest.approx(331 / 100 - 1)
    assert result["window_sessions"][-1] == sessions[231]
    # The skipped month and all future observations cannot affect this feature.
    for row in rows[232:]:
        row.update(close=1e10, adjustment_valid=False)
    assert run("momentum252_skip21", rows, sessions, decision_session=decision) == result


def test_amihud_is_mean_of_return_over_actual_cny_not_ratio_of_means():
    sessions, rows = sample(21)
    for i, row in enumerate(rows):
        row["close"] = 100 if i % 2 == 0 else 110
        row["amount"] = 1e6 if i % 2 else 2e6
    result = run("amihud20", rows, sessions)
    expected = (0.1 / 1e6 + (1 / 11) / 2e6) / 2 * 1e6
    assert result["value"] == pytest.approx(expected)
    assert result["value"] != pytest.approx(((0.1 + 1 / 11) / 2) / 1.5e6 * 1e6)
    rows[-1]["amount"] = 0
    assert run("amihud20", rows, sessions)["value"] is None


def test_wilder_atr_seed_gap_and_recursion_are_not_sma_of_the_last_range():
    sessions, rows = sample(17)
    rows[15].update(close=20.0, high=21.0, low=19.0)
    rows[16].update(close=20.0, high=21.0, low=19.0)
    seeded = run("natr14_low", rows, sessions, decision_session=sessions[14])
    assert seeded["value"] == pytest.approx(-20.0)
    expected_atr = ((13 * 2 + 11) / 14 * 13 + 2) / 14
    result = run("natr14_low", rows, sessions)
    assert result["value"] == pytest.approx(-100 * expected_atr / 20)
    assert result["value"] != pytest.approx(-100 * (13 * 2 + 11) / 14 / 20)
    # A gap in the frozen recursive prefix cannot silently restart the seed.
    missing = rows[:2] + rows[3:]
    assert run("natr14_low", missing, sessions)["reason"] == "MISSING_SESSION"


def test_abnormal_volume_baseline_excludes_current_day():
    sessions, rows = sample(21)
    rows[-1]["volume"] = 400.0
    assert run("abnormal_volume20", rows, sessions)["value"] == 3.0
    assert run("abnormal_volume20", rows[:-1], sessions)["reason"] == "MISSING_SESSION"


def test_residual_momentum_calibrates_before_the_measurement_window_and_skips_five():
    sessions, benchmark = sample(86)
    _, rows = sample(86)
    market_returns = [0.01 if i % 2 else -0.006 for i in range(85)]
    stock_returns = [
        0.001 + 1.5 * value + (0.002 if 60 <= i < 80 else 0.0)
        for i, value in enumerate(market_returns)
    ]
    prices(benchmark, market_returns)
    prices(rows, stock_returns)
    kwargs = {
        "benchmark_rows": benchmark,
        "benchmark_id": "SH510300",
        "benchmark_evidence_observed_at": OBSERVED,
    }
    result = run("residual_momentum20_skip5", rows, sessions, **kwargs)
    assert result["value"] == pytest.approx(20 * 0.002, abs=1e-12)
    assert result["benchmark_neutralization"] == "ONE_ETF_MARKET_MODEL_NOT_INDUSTRY_SIZE"
    # Sum of in-sample intercept residuals would be zero: this is genuinely held out.
    for row in rows[-5:]:
        row.update(close=1e6, adjustment_valid=False)
    assert run("residual_momentum20_skip5", rows, sessions, **kwargs) == result


def test_idiosyncratic_vol_uses_ols_two_parameter_degrees_of_freedom():
    sessions, benchmark = sample(61)
    _, rows = sample(61)
    market = [-0.01, 0.01] * 30
    residuals = [0.003, 0.003, -0.003, -0.003] * 15
    prices(benchmark, market)
    prices(rows, [0.001 + 1.5 * x + e for x, e in zip(market, residuals, strict=True)])
    result = run(
        "idiosyncratic_vol60_low",
        rows,
        sessions,
        benchmark_rows=benchmark,
        benchmark_id="SH510300",
        benchmark_evidence_observed_at=OBSERVED,
    )
    assert result["value"] == pytest.approx(-math.sqrt(60 * 0.003**2 / 58), abs=1e-13)


def test_downside_denominator_is_all_sessions_not_only_negative_sessions():
    sessions, rows = sample(21)
    prices(rows, [0.1, -0.05] * 10)
    assert run("downside_risk20_low", rows, sessions)["value"] == pytest.approx(
        -math.sqrt(10 * 0.05**2 / 20)
    )
    prices(rows, [0.1] * 20)
    assert run("downside_risk20_low", rows, sessions)["value"] == 0


def test_overnight_and_intraday_components_use_different_denominators():
    sessions, rows = sample(21)
    previous = 10.0
    for row in rows:
        row["open"] = previous * 1.02
        row["close"] = row["open"] * 1.01
        previous = row["close"]
    assert run("overnight_reversal20", rows, sessions)["value"] == pytest.approx(-0.02)
    assert run("intraday_momentum20", rows, sessions)["value"] == pytest.approx(0.01)


def test_close_location_flow_is_volume_weighted_and_flat_ranges_stay_unavailable():
    sessions, rows = sample(20)
    for i, row in enumerate(rows):
        row.update(high=12.0, low=8.0, close=11.0, volume=float(i + 1))
    rows[-1]["close"] = 9.0
    expected = (0.5 * sum(range(1, 20)) - 0.5 * 20) / sum(range(1, 21))
    assert run("close_location_flow20", rows, sessions)["value"] == pytest.approx(expected)
    rows[-1].update(high=10.0, low=10.0, close=10.0)
    result = run("close_location_flow20", rows, sessions)
    assert result["value"] is None and result["reason"] == "ZERO_HIGH_LOW_RANGE"


def test_high_proximity_uses_close_anchor_and_turnover_needs_real_fraction():
    sessions, rows = sample(252)
    rows[0]["close"] = 20.0
    assert run("high_proximity252", rows, sessions)["value"] == -0.5
    assert run("turnover_crowding20_low", rows, sessions)["value"] == pytest.approx(-0.02)
    for row in rows:
        del row["turnover_rate"]
    assert run("turnover_crowding20_low", rows, sessions)["value"] is None
    # Raw volume and amount remain present; neither is substituted for turnover.
    wrong = {**FIELD_UNITS, "turnover_rate": "PERCENT"}
    assert run("turnover_crowding20_low", rows, sessions, input_units=wrong)["reason"] == (
        "UNDECLARED_OR_WRONG_UNITS"
    )


@pytest.mark.parametrize("factor", [row["factor_id"] for row in catalog()])
def test_every_factor_requires_its_complete_warmup(factor):
    sessions, rows = sample(14)
    result = run(factor, rows, sessions)
    assert result["state"] == "UNAVAILABLE"
    assert result["value"] is None and result["reason"] == "INSUFFICIENT_COMMON_SESSION_WARMUP"


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -1, 0, True, "10"])
def test_invalid_source_is_missing_not_zero_filled_or_coerced(bad):
    sessions, rows = sample(21)
    rows[-1]["close"] = bad
    result = run("amihud20", rows, sessions)
    assert result["state"] == "UNAVAILABLE" and result["value"] is None
    assert result["input_filled"] is False


def test_common_calendar_gap_and_unsorted_duplicate_rows_cannot_be_compressed():
    sessions, rows = sample(21)
    assert run("downside_risk20_low", rows[:9] + rows[10:], sessions)["reason"] == "MISSING_SESSION"
    with pytest.raises(ValueError, match="ROW_ORDER_OR_DUPLICATE_OR_CALENDAR"):
        run("downside_risk20_low", rows[::-1], sessions)
    with pytest.raises(ValueError, match="ROW_ORDER_OR_DUPLICATE_OR_CALENDAR"):
        run("downside_risk20_low", rows + rows[-1:], sessions)
    with pytest.raises(ValueError, match="CALENDAR_ORDER_OR_DUPLICATE"):
        run("downside_risk20_low", rows, sessions[::-1])


def test_retrospective_evidence_is_allowed_without_fabricating_historical_pit():
    sessions, rows = sample(21)
    original = copy.deepcopy(rows)
    result = run("amihud20", rows, sessions)
    assert result["state"] == "AVAILABLE"
    assert result["clock_policy"] == CLOCK_POLICY
    assert result["evidence_observed_at"] == OBSERVED.isoformat()
    assert result["historical_pit_certified"] is result["prospective_inference_admitted"] is False
    assert rows == original
    with pytest.raises(ValueError, match="EVIDENCE_AFTER_AUDIT_ASOF"):
        run("amihud20", rows, sessions, evidence_observed_at=AUDIT + timedelta(seconds=1))
    with pytest.raises(ValueError, match="AWARE_CLOCK_REQUIRED"):
        run("amihud20", rows, sessions, audit_asof=AUDIT.replace(tzinfo=None))
    with pytest.raises(ValueError, match="EOD_NOT_YET_OBSERVED"):
        run(
            "amihud20",
            rows,
            sessions,
            evidence_observed_at=datetime.fromisoformat(sessions[-1]).replace(tzinfo=UTC),
        )


def test_missing_wrong_or_flat_benchmark_never_becomes_market_beta_zero():
    sessions, rows = sample(86)
    factor = "residual_momentum20_skip5"
    assert run(factor, rows, sessions)["reason"] == "REAL_SH510300_BENCHMARK_REQUIRED"
    assert (
        run(
            factor,
            rows,
            sessions,
            benchmark_rows=rows,
            benchmark_id="SYNTHETIC_MARKET",
            benchmark_evidence_observed_at=OBSERVED,
        )["reason"]
        == "REAL_SH510300_BENCHMARK_REQUIRED"
    )
    assert (
        run(
            factor,
            rows,
            sessions,
            benchmark_rows=rows,
            benchmark_id="SH510300",
            benchmark_evidence_observed_at=OBSERVED,
        )["reason"]
        == "BENCHMARK_VARIANCE_UNIDENTIFIABLE"
    )
    assert run(
        factor,
        rows,
        sessions,
        benchmark_rows=rows[:10] + rows[11:],
        benchmark_id="SH510300",
        benchmark_evidence_observed_at=OBSERVED,
    )["reason"] == ("MISSING_SESSION")


def test_required_adjustment_and_ohlc_bounds_are_validated_without_changing_other_factors():
    sessions, rows = sample(21)
    rows[-1]["adjustment_valid"] = False
    assert run("amihud20", rows, sessions)["reason"] == "ADJUSTMENT_NOT_VALID"
    assert run("abnormal_volume20", rows, sessions)["state"] == "AVAILABLE"
    rows[-1].update(adjustment_valid=True, low=12.0)
    assert run("close_location_flow20", rows, sessions)["reason"] == "INVALID_OHLC_BOUNDS"
