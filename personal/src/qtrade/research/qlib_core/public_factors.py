"""Closed, original mathematical references for reviewed daily price/volume hypotheses.

No Qlib import, registry mutation, data loading, model fitting, or file writes.
Historical calculations explicitly use a frozen retrospective snapshot, not a
claim that the vendor's adjusted history was known at each historical close.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

SCHEMA = "qtrade.public-factor-reference.v1"
CLOCK_POLICY = "RETROSPECTIVE_FROZEN_SNAPSHOT_NOT_HISTORICAL_PIT"
FIELD_UNITS = {
    "open": "SAME_BASIS_ADJUSTED_PRICE",
    "high": "SAME_BASIS_ADJUSTED_PRICE",
    "low": "SAME_BASIS_ADJUSTED_PRICE",
    "close": "SAME_BASIS_ADJUSTED_PRICE",
    "volume": "RAW_SHARES",
    "amount": "CNY",
    "turnover_rate": "FRACTION",
}
SOURCES = {
    "alpha101": "https://arxiv.org/abs/1601.00991v3",
    "ta_atr": "https://raw.githubusercontent.com/TA-Lib/ta-lib/v0.6.4/src/ta_func/ta_ATR.c",
    "momentum": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/"
    "det_mom_factor_daily.html",
    "amihud": "https://vlab.stern.nyu.edu/docs/liquidity",
}


@dataclass(frozen=True)
class FactorSpec:
    factor_id: str
    category: str
    fields: tuple[str, ...]
    required_sessions: int
    formula: str
    overlap: str
    source: str
    benchmark: bool = False
    terminal_lag: int = 0
    recursive: bool = False


SPECS = (
    FactorSpec(
        "momentum252_skip21",
        "MEDIUM_TERM_TREND",
        ("close",),
        253,
        "C[t-21]/C[t-252]-1",
        "native9 momentum20/60; Alpha158 ROC, not a new family",
        "momentum",
        terminal_lag=21,
    ),
    FactorSpec(
        "amihud20",
        "PRICE_IMPACT_PREMIUM",
        ("close", "amount"),
        21,
        "1e6*mean(abs(C[d]/C[d-1]-1)/amount[d],20)",
        "native9 liquidity_amount20 is amount level, not return/amount impact",
        "amihud",
    ),
    FactorSpec(
        "natr14_low",
        "GAP_AWARE_RANGE_RISK",
        ("high", "low", "close"),
        15,
        "-100*WilderATR14[t]/C[t]; seed=mean(first14 true ranges)",
        "native9 close-return lowvol; Alpha158 range/STD are related but not Wilder ATR",
        "ta_atr",
        recursive=True,
    ),
    FactorSpec(
        "abnormal_volume20",
        "PARTICIPATION_SHOCK",
        ("volume",),
        21,
        "V[t]/mean(V[t-20:t-1])-1",
        "Alpha158 VMA/VSTD/VSUMP; raw volume corporate-action breaks disclosed",
        "ORIGINAL_MATH",
    ),
    FactorSpec(
        "residual_momentum20_skip5",
        "MARKET_ADJUSTED_TREND",
        ("close",),
        86,
        "sum(r-alpha-beta*b,last20 ending t-5); OLS preceding60, intercept included",
        "Related to momentum; one ETF market model, not industry/size/FF residual alpha",
        "ORIGINAL_MATH",
        benchmark=True,
        terminal_lag=5,
    ),
    FactorSpec(
        "idiosyncratic_vol60_low",
        "MARKET_MODEL_RESIDUAL_RISK",
        ("close",),
        61,
        "-sqrt(sum((r-alpha-beta*b)^2)/58), last60; OLS intercept+beta",
        "Related lowvol family; no industry/size neutralization or annualization",
        "ORIGINAL_MATH",
        benchmark=True,
    ),
    FactorSpec(
        "downside_risk20_low",
        "ASYMMETRIC_LOSS_RISK",
        ("close",),
        21,
        "-sqrt(mean(min(r,0)^2,20)); denominator includes all20 sessions",
        "Related to native9 lowvol; not another lowvol window",
        "ORIGINAL_MATH",
    ),
    FactorSpec(
        "overnight_reversal20",
        "OVERNIGHT_DEMAND_REVERSAL",
        ("open", "close"),
        21,
        "-mean(O[d]/C[d-1]-1,20)",
        "native9 reversal5 aggregates whole days; Alpha158 OPEN contains related data",
        "ORIGINAL_MATH",
    ),
    FactorSpec(
        "intraday_momentum20",
        "INTRADAY_PRICE_DISCOVERY",
        ("open", "close"),
        20,
        "mean(C[d]/O[d]-1,20)",
        "Alpha158 KMID and Alpha101#101 are related, not exact replications",
        "alpha101",
    ),
    FactorSpec(
        "close_location_flow20",
        "CLOSE_LOCATION_ACTIVITY_PRESSURE",
        ("high", "low", "close", "volume"),
        20,
        "sum(((2*C-H-L)/(H-L))*V,20)/sum(V,20)",
        "Alpha158 candlestick/volume features and Alpha101#100 overlap; no signed trades",
        "alpha101",
    ),
    FactorSpec(
        "high_proximity252",
        "REFERENCE_PRICE_ANCHOR",
        ("close",),
        252,
        "C[t]/max(C[t-251:t])-1",
        "Alpha158 MAX/IMAX and native9 RSV related; not independent of trend",
        "ORIGINAL_MATH",
    ),
    FactorSpec(
        "turnover_crowding20_low",
        "OWNERSHIP_CHURN",
        ("turnover_rate",),
        20,
        "-mean(actual fractional turnover_rate,20)",
        "Amount/volume are not a substitute for point-in-time share-denominator turnover",
        "ORIGINAL_MATH",
    ),
)
_SPEC = {spec.factor_id: spec for spec in SPECS}


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("PUBLIC_FACTOR_" + reason)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def catalog() -> list[dict[str, Any]]:
    """Return closed definitions, not permission to execute arbitrary expressions."""
    result = []
    for spec in SPECS:
        definition = {
            **asdict(spec),
            "schema_version": SCHEMA,
            "formula_language": "DOCUMENTATION_ONLY",
            "direction": "HIGHER_PREDECLARED_HYPOTHESIS_NO_VALID_TEST_SIGN_SELECTION",
            "clock_policy": CLOCK_POLICY,
            "historical_pit_certified": False,
            "benchmark_id": "SH510300" if spec.benchmark else None,
            "source_url": SOURCES.get(spec.source),
            "implementation": "ORIGINAL_STDLIB_REFERENCE_NOT_THIRD_PARTY_CODE",
            "missing_policy": "COMPLETE_COMMON_SESSIONS_NO_FILL_NO_EPSILON_DENOMINATOR",
            "seed_policy": "ENTIRE_FROZEN_PREFIX_NO_RESTART" if spec.recursive else None,
            "required_units": {field: FIELD_UNITS[field] for field in spec.fields},
        }
        result.append({**definition, "definition_sha256": _digest(definition)})
    return result


def _session(value: Any) -> str:
    _require(type(value) is str, "SESSION_FORMAT")
    try:
        _require(date.fromisoformat(value).isoformat() == value, "SESSION_FORMAT")
    except ValueError as error:
        raise ValueError("PUBLIC_FACTOR_SESSION_FORMAT") from error
    return str(value)


def _clock(value: datetime) -> None:
    _require(
        isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None,
        "AWARE_CLOCK_REQUIRED",
    )


def _index(
    rows: Sequence[Mapping[str, Any]], sessions: Sequence[str]
) -> dict[str, Mapping[str, Any]]:
    allowed = set(sessions)
    indexed: dict[str, Mapping[str, Any]] = {}
    prior = ""
    for row in rows:
        day = _session(row.get("session"))
        _require(day > prior and day in allowed, "ROW_ORDER_OR_DUPLICATE_OR_CALENDAR")
        prior = day
        indexed[day] = row
    return indexed


class _Unavailable(Exception):
    pass


def _numbers(
    rows: list[Mapping[str, Any] | None], fields: tuple[str, ...]
) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {field: [] for field in fields}
    prices = {"open", "high", "low", "close"} & set(fields)
    for row in rows:
        if row is None:
            raise _Unavailable("MISSING_SESSION")
        if prices and row.get("adjustment_valid") is not True:
            raise _Unavailable("ADJUSTMENT_NOT_VALID")
        for field in fields:
            raw = row.get(field)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise _Unavailable("MISSING_OR_NONNUMERIC_" + field.upper())
            value = float(raw)
            if not math.isfinite(value) or value < 0 or (field != "turnover_rate" and value == 0):
                raise _Unavailable("INVALID_" + field.upper())
            result[field].append(value)
        if {"high", "low"} <= prices:
            high, low = result["high"][-1], result["low"][-1]
            if low > high or ("close" in prices and not low <= result["close"][-1] <= high):
                raise _Unavailable("INVALID_OHLC_BOUNDS")
    return result


def _returns(closes: list[float]) -> list[float]:
    return [right / left - 1 for left, right in zip(closes[:-1], closes[1:], strict=True)]


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _ols(stock: list[float], market: list[float]) -> tuple[float, float]:
    x, y = _mean(market), _mean(stock)
    centered = [value - x for value in market]
    variance = math.fsum(value * value for value in centered)
    # Reject unidentifiable/ill-conditioned regressions; do not set beta to zero.
    if variance <= 1e-24 * max(1.0, math.fsum(value * value for value in market)):
        raise _Unavailable("BENCHMARK_VARIANCE_UNIDENTIFIABLE")
    beta = math.fsum(a * (b - y) for a, b in zip(centered, stock, strict=True)) / variance
    return y - beta * x, beta


def _calculate(factor_id: str, data: dict[str, list[float]], market: list[float] | None) -> float:
    close = data.get("close", [])
    returns = _returns(close)
    if factor_id == "momentum252_skip21":
        return close[-1] / close[0] - 1
    if factor_id == "amihud20":
        return 1e6 * _mean(
            [abs(r) / amount for r, amount in zip(returns, data["amount"][1:], strict=True)]
        )
    if factor_id == "natr14_low":
        ranges = [
            max(high - low, abs(high - previous), abs(low - previous))
            for high, low, previous in zip(
                data["high"][1:], data["low"][1:], close[:-1], strict=True
            )
        ]
        atr = _mean(ranges[:14])
        for value in ranges[14:]:
            atr = (13 * atr + value) / 14
        return -100 * atr / close[-1]
    if factor_id == "abnormal_volume20":
        return data["volume"][-1] / _mean(data["volume"][:-1]) - 1
    if factor_id in {"residual_momentum20_skip5", "idiosyncratic_vol60_low"}:
        assert market is not None
        benchmark = _returns(market)
        calibration = 60
        alpha, beta = _ols(returns[:calibration], benchmark[:calibration])
        residuals = [r - alpha - beta * b for r, b in zip(returns, benchmark, strict=True)]
        if factor_id == "residual_momentum20_skip5":
            return math.fsum(residuals[calibration:])
        return -math.sqrt(math.fsum(value * value for value in residuals) / 58)
    if factor_id == "downside_risk20_low":
        return -math.sqrt(_mean([min(value, 0.0) ** 2 for value in returns]))
    if factor_id == "overnight_reversal20":
        return -_mean(
            [
                opening / previous - 1
                for opening, previous in zip(data["open"][1:], close[:-1], strict=True)
            ]
        )
    if factor_id == "intraday_momentum20":
        return _mean(
            [closing / opening - 1 for closing, opening in zip(close, data["open"], strict=True)]
        )
    if factor_id == "close_location_flow20":
        if any(high == low for high, low in zip(data["high"], data["low"], strict=True)):
            raise _Unavailable("ZERO_HIGH_LOW_RANGE")
        flow = [
            (2 * closing - high - low) / (high - low) * volume
            for closing, high, low, volume in zip(
                close, data["high"], data["low"], data["volume"], strict=True
            )
        ]
        return math.fsum(flow) / math.fsum(data["volume"])
    if factor_id == "high_proximity252":
        return close[-1] / max(close) - 1
    assert factor_id == "turnover_crowding20_low"
    return -_mean(data["turnover_rate"])


def evaluate_factor(
    factor_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    sessions: Sequence[str],
    decision_session: str,
    evidence_observed_at: datetime,
    audit_asof: datetime,
    input_units: Mapping[str, str],
    benchmark_rows: Sequence[Mapping[str, Any]] | None = None,
    benchmark_id: str | None = None,
    benchmark_evidence_observed_at: datetime | None = None,
) -> dict[str, Any]:
    """One security, one EOD decision; ordered common calendar is caller-pinned.

    This retrospective reference admits evidence observed today for historical
    development without inventing historical availability. It cannot admit a
    prospective inference, certify a data source, or change any score mask.
    """
    _require(factor_id in _SPEC, "UNREVIEWED_FACTOR")
    for clock in (evidence_observed_at, audit_asof):
        _clock(clock)
    _require(evidence_observed_at <= audit_asof, "EVIDENCE_AFTER_AUDIT_ASOF")
    calendar = [_session(day) for day in sessions]
    _require(
        bool(calendar) and all(a < b for a, b in zip(calendar[:-1], calendar[1:], strict=True)),
        "CALENDAR_ORDER_OR_DUPLICATE",
    )
    decision = _session(decision_session)
    _require(decision in calendar, "DECISION_NOT_IN_CALENDAR")
    end = calendar.index(decision) + 1
    decision_close = datetime.fromisoformat(decision).replace(
        hour=15, tzinfo=timezone(timedelta(hours=8))
    )
    _require(
        audit_asof >= decision_close and evidence_observed_at >= decision_close,
        "EOD_NOT_YET_OBSERVED",
    )
    indexed = _index(rows, calendar)
    spec = _SPEC[factor_id]
    definition = next(row for row in catalog() if row["factor_id"] == factor_id)
    result: dict[str, Any] = {
        "schema_version": SCHEMA,
        "factor_id": factor_id,
        "state": "UNAVAILABLE",
        "value": None,
        "reason": None,
        "decision_session": decision,
        "definition_sha256": definition["definition_sha256"],
        "evidence_observed_at": evidence_observed_at.isoformat(),
        "audit_asof": audit_asof.isoformat(),
        "clock_policy": CLOCK_POLICY,
        "historical_pit_certified": False,
        "prospective_inference_admitted": False,
        "required_sessions": spec.required_sessions,
        "window_sessions": [],
        "benchmark_id": "SH510300" if spec.benchmark else None,
        "benchmark_evidence_observed_at": None,
        "input_filled": False,
        "benchmark_neutralization": "ONE_ETF_MARKET_MODEL_NOT_INDUSTRY_SIZE"
        if spec.benchmark
        else None,
    }
    try:
        if end < spec.required_sessions:
            raise _Unavailable("INSUFFICIENT_COMMON_SESSION_WARMUP")
        if any(input_units.get(field) != FIELD_UNITS[field] for field in spec.fields):
            raise _Unavailable("UNDECLARED_OR_WRONG_UNITS")
        window = calendar[:end] if spec.recursive else calendar[end - spec.required_sessions : end]
        if spec.terminal_lag:
            window = window[: -spec.terminal_lag]
        result["window_sessions"] = window
        data = _numbers([indexed.get(day) for day in window], spec.fields)
        market = None
        if spec.benchmark:
            if (
                benchmark_rows is None
                or benchmark_id != "SH510300"
                or benchmark_evidence_observed_at is None
            ):
                raise _Unavailable("REAL_SH510300_BENCHMARK_REQUIRED")
            _clock(benchmark_evidence_observed_at)
            _require(
                decision_close <= benchmark_evidence_observed_at <= audit_asof,
                "BENCHMARK_EVIDENCE_CLOCK",
            )
            result["benchmark_evidence_observed_at"] = benchmark_evidence_observed_at.isoformat()
            bench = _index(benchmark_rows, calendar)
            market = _numbers([bench.get(day) for day in window], ("close",))["close"]
        value = _calculate(factor_id, data, market)
        if not math.isfinite(value):
            raise _Unavailable("NONFINITE_OUTPUT")
        result.update(state="AVAILABLE", value=value)
    except _Unavailable as error:
        result["reason"] = str(error)
    except (OverflowError, ZeroDivisionError):
        result["reason"] = "NUMERICAL_OVERFLOW_OR_ZERO_DENOMINATOR"
    return result
