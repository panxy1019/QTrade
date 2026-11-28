"""Sealed-score capital diagnostic: narrow adaptation of the frozen portfolio driver.

Source/gap audit: the frozen portfolio driver has no strategy injection argument.
This driver preserves its quote, fill, lot, age and accounting checks, reuses its
valuation/order-generator helpers, and delegates fills to Qlib. Only strategy
construction is resolved through the native controlled directory. Historical
executors, policies and archive readers are neither modified nor monkeypatched.
"""

from __future__ import annotations

import inspect
import math
from importlib import import_module
from pathlib import Path
from typing import Any

from qtrade.research.combinatorial_execution import _write, require
from qtrade.research.combinatorial_native import (
    _bind_inverse_volatility_window,
    _confirmed_halt_generator,
    _ValuationAudit,
    annual_performance,
    execution_schedule,
)
from qtrade.research.data_versions import file_hash

from qtrade.research import factor_long_backtest as accounting
from qtrade.research import factor_strategy_backtest as original

from . import components

CAPITALS = (100_000, 1_000_000, 10_000_000)


def _cash(value: Any) -> float:
    require(
        type(value) in {int, float} and math.isfinite(value) and value in CAPITALS,
        "DECLARED_INITIAL_CASH",
    )
    return float(value)


def _benchmark_factory(
    selected: Any, quotes: Any, instruments: list[str], decisions: list[dict[str, Any]]
) -> Any:
    """Verbatim original initial80% actual-open sizing; engine is unchanged."""
    Base: Any = import_module("qlib.contrib.strategy.signal_strategy").BaseSignalStrategy
    native_decision = import_module("qlib.backtest.decision")

    class BuyAndHold(Base):  # type: ignore[misc]
        def generate_trade_decision(self, execute_result: Any = None) -> Any:
            step = self.trade_calendar.get_trade_step()
            day, end = self.trade_calendar.get_step_time(step)
            signal, _ = self.trade_calendar.get_step_time(step, shift=1)
            decisions.append(
                {
                    "session": str(day.date()),
                    "signal_session": str(signal.date()),
                    "rebalance": step == 0,
                    "policy": "ONE_INITIAL_80PCT_CASH_BUY_THEN_HOLD",
                    "price_information": "OBSERVED_EXECUTION_OPEN_FOR_SIZING",
                }
            )
            if step:
                return native_decision.TradeDecisionWO([], self)
            code = instruments[0]
            price = float(quotes.loc[(code, day.normalize()), "$open"])
            require(math.isfinite(price) and price > 0, "BENCHMARK_INITIAL_OPEN_UNAVAILABLE")
            cash = float(self.trade_position.get_cash())
            order = native_decision.Order(
                stock_id=code,
                amount=0.8 * cash / price,
                direction=native_decision.Order.BUY,
                start_time=day,
                end_time=end,
            )
            return native_decision.TradeDecisionWO([order], self)

    return BuyAndHold(signal=selected, risk_degree=0.8)


def run_portfolio(
    bundle: dict[str, Any],
    spec: dict[str, Any],
    scores: Any,
    segment: str,
    policy: str,
    output: Path,
    *,
    strategy_config: components.PolicyComponent | None = None,
    initial_cash: float = 1_000_000.0,
) -> dict[str, Any]:
    """Exactly one native account per segment/policy; feature chunks never reset it."""
    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]

    initial_cash = _cash(initial_cash)
    require(policy in {"topk_dropout", "market_buy_and_hold"}, "CAPITAL_POLICY_SCOPE")
    component = None if policy == "market_buy_and_hold" else components.policy(policy)
    require(strategy_config is None or strategy_config is component, "REGISTERED_STRATEGY_CONFIG")
    require(not output.exists(), "PORTFOLIO_OUTPUT_MUST_BE_NEW")
    output.mkdir(parents=True)
    schedule = execution_schedule(bundle["calendar"], spec["segments"][segment])
    require(bool(schedule), "NO_EXECUTABLE_SESSIONS")
    days = [row["execution_session"] for row in schedule]
    signal_days = pd.to_datetime([row["session"] for row in schedule])
    selected = scores.loc[scores.index.get_level_values("datetime").isin(signal_days)]
    require(not selected.empty, "NO_PORTFOLIO_SCORES")
    instruments = bundle["instruments"]
    quote_days = sorted({*days, *[row["session"] for row in schedule]})
    # Quotes have a full control grid, while missing prices are preserved as NaN.
    quotes = bundle["quotes"].reorder_levels(["instrument", "datetime"]).sort_index()
    quote_grid = pd.MultiIndex.from_product(
        [instruments, pd.to_datetime(quote_days)], names=["instrument", "datetime"]
    )
    quotes = quotes.reindex(quote_grid)
    original.validate_quotes(quotes, instruments, quote_days)
    native = import_module("qlib")
    require(native.__version__ == "0.9.7", "AUDITED_QLIB_REQUIRED")
    native.init(
        provider_uri=str(bundle["provider_root"]),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    observed = import_module("qlib.data").D.features(
        instruments, original.QUOTE_FIELDS, start_time=quote_days[0], end_time=quote_days[-1]
    )
    observed = observed.reorder_levels(["instrument", "datetime"]).reindex(quote_grid)
    require(
        np.allclose(
            observed[original.QUOTE_FIELDS].to_numpy(),
            quotes[original.QUOTE_FIELDS].to_numpy(),
            rtol=0,
            atol=0,
            equal_nan=True,
        ),
        "PROVIDER_QUOTE_BYTES",
    )
    orders: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    valuation = _ValuationAudit(bundle, quotes, spec.get("valuation_policy", "STRICT_OBSERVED"))
    Executor: Any = import_module("qlib.backtest.executor").SimulatorExecutor

    class MarkedExecutor(Executor):  # type: ignore[misc]
        def _collect_data(self, trade_decision: Any, level: int = 0) -> Any:
            result, details = super()._collect_data(trade_decision, level)
            day, _ = self.trade_calendar.get_step_time()
            for order, value, fee, price in result:
                require(
                    all(
                        math.isfinite(float(v)) and v >= 0 for v in (value, fee, order.deal_amount)
                    ),
                    "NATIVE_DEAL_VALUES",
                )
                require(value == 0 or math.isfinite(float(price)) and price > 0, "NATIVE_PRICE")
                orders.append(
                    {
                        "session": str(day.date()),
                        "instrument": order.stock_id,
                        "direction": int(order.direction),
                        "requested_amount": float(order.amount),
                        "deal_amount": float(order.deal_amount),
                        "trade_value": float(value),
                        "fee": float(fee),
                        "price": float(price) if math.isfinite(float(price)) else None,
                        "factor": float(order.factor) if order.factor is not None else None,
                    }
                )
            valuation.mark(self.trade_account.current_position, day)
            return result, details

    # Dynamic execution eligibility is already encoded as actual day directional
    # $buy_block/$sell_block. It does not enter score selection or model features.
    exchange = import_module("qlib.backtest.exchange").Exchange(
        start_time=quote_days[0],
        end_time=quote_days[-1],
        codes=instruments,
        subscribe_fields=original.QUOTE_FIELDS,
        freq="day",
        deal_price="open",
        trade_unit=100,
        limit_threshold=("$buy_block", "$sell_block"),
        volume_threshold=("cum", "$capacity"),
        open_cost=spec["costs"]["buy_cost_bps"] / 10000,
        close_cost=spec["costs"]["sell_cost_bps"] / 10000,
        min_cost=spec["costs"]["min_cost"],
        impact_cost=0.0,
    )
    strategy = (
        _benchmark_factory(selected, quotes, instruments, decisions)
        if component is None
        else component.factory(policy, selected, quotes, bundle["raw_closes"], decisions)
    )
    if component is not None and component.inverse_volatility_history:
        _bind_inverse_volatility_window(strategy, bundle["raw_closes"], decisions)
    if (
        valuation.policy == "CONFIRMED_SUSPENSION_LAST_MARK"
        and component is not None
        and component.uses_weight_order_generator
    ):
        strategy.order_generator = _confirmed_halt_generator(valuation, decisions)
    try:
        report, native_positions = import_module("qlib.contrib.evaluate").backtest_daily(
            start_time=days[0],
            end_time=days[-1],
            strategy=strategy,
            account=initial_cash,
            benchmark=pd.Series(0.0, index=pd.to_datetime(days)),
            exchange_kwargs={"exchange": exchange},
            executor=MarkedExecutor(
                time_per_step="day", generate_portfolio_metrics=True, trade_type="serial"
            ),
        )
    except Exception as error:
        _write(output / "failed-execution-orders.json", {"orders": orders})
        _write(output / "failed-decisions.json", {"decisions": decisions})
        _write(
            output / "failed-valuation-audit.json",
            {
                **valuation.summary(),
                "days": valuation.days,
            },
        )
        if isinstance(error, original.HeldMarkUnavailable):
            _write(output / "failed-valuation.json", error.context)
        raise
    original.validate_portfolio_report(report, days)
    positions = [valuation.snapshot(position, day) for day, position in native_positions.items()]
    ages = [
        {
            "session": str(day.date()),
            "holding_steps": {
                code: int(position.get_stock_count(code, bar="day"))
                for code in sorted(position.get_stock_list())
            },
        }
        for day, position in native_positions.items()
    ]
    accounting._audit_holding_steps(positions, orders, ages)
    audit = accounting.audit_accounting(report, positions, orders, initial_cash)
    for day in valuation.days:
        for stock in day["stale_holdings"]:
            require(
                all(
                    order["deal_amount"] == order["trade_value"] == order["fee"] == 0
                    for order in orders
                    if order["session"] == day["session"]
                    and order["instrument"] == stock["instrument"]
                ),
                "CONFIRMED_HALT_CANNOT_FILL",
            )
    quote_index = quotes.reorder_levels(["datetime", "instrument"])
    for order in orders:
        if not order["deal_amount"]:
            continue
        key = (pd.Timestamp(order["session"]), order["instrument"])
        field = "$buy_block" if order["direction"] == 1 else "$sell_block"
        require(quote_index.loc[key, field] == 0, "INELIGIBLE_NATIVE_FILL")
        require(
            math.isclose(order["price"], quote_index.loc[key, "$open"], rel_tol=1e-7, abs_tol=1e-8),
            "NATIVE_OPEN_FILL_PRICE",
        )
        factor = float(quote_index.loc[key, "$factor"])
        require(
            order["factor"] is not None
            and math.isclose(order["factor"], factor, rel_tol=1e-7, abs_tol=1e-8),
            "NATIVE_LOT_FACTOR",
        )
        raw_shares = order["deal_amount"] * factor
        if order["direction"] == 1:
            require(
                math.isclose(raw_shares / 100, round(raw_shares / 100), rel_tol=1e-7, abs_tol=1e-6),
                "NATIVE_RAW_SHARE_LOT",
            )
        require(order["deal_amount"] <= quote_index.loc[key, "$capacity"] + 1e-5, "NATIVE_CAPACITY")
    report.to_parquet(output / "report.parquet")
    _write(output / "positions.json", {"positions": positions})
    _write(output / "execution-orders.json", {"orders": orders})
    _write(output / "holding-steps.json", {"ages": ages})
    _write(output / "decisions.json", {"decisions": decisions})
    _write(output / "accounting.json", audit)
    _write(output / "valuation-audit.json", {**valuation.summary(), "days": valuation.days})
    metrics, _ = accounting._metrics(report, selected, pd.Series(np.nan, index=selected.index))
    runtime = {
        name: file_hash(Path(inspect.getfile(import_module(name))))
        for name in (
            "qlib.backtest.exchange",
            "qlib.backtest.executor",
            "qlib.backtest.account",
            "qlib.backtest.position",
            "qlib.backtest.decision",
        )
    }
    result = {
        "segment": segment,
        "policy_id": policy,
        "state": "COMPLETE_RESEARCH_ONLY",
        "sessions": len(days),
        "last_executed_signal_session": schedule[-1]["session"],
        "last_execution_session": schedule[-1]["execution_session"],
        "unexecuted_observed_tail_signal_sessions": [
            day
            for day in bundle["calendar"]
            if spec["segments"][segment][0] <= day <= spec["segments"][segment][1]
            and day not in {row["session"] for row in schedule}
        ],
        "initial_cash": initial_cash,
        "cash_units": "CNY",
        "valuation_policy": valuation.policy,
        "valuation_diagnostics": valuation.summary(),
        "quote_price_units": "NORMALIZED_HFQ_PRICE_NOT_RAW_CNY",
        "position_amount_units": "NORMALIZED_UNITS_RAW_SHARES_EQUAL_AMOUNT_TIMES_FACTOR",
        "continuous_native_backtest_calls": 1,
        "engine_account_initializations": 1,
        "metrics": metrics,
        "execution_diagnostics": {
            "total_fees_cny": math.fsum(order["fee"] for order in orders),
            "total_trade_value_cny": math.fsum(order["trade_value"] for order in orders),
            "submitted_orders": len(orders),
            "unfilled_orders": sum(
                order["requested_amount"] > 0 and order["deal_amount"] == 0 for order in orders
            ),
            "partial_fill_orders": sum(
                0 < order["deal_amount"] < order["requested_amount"] for order in orders
            ),
            "report_cost_fraction_sum": float(report["cost"].sum()),
            "missing_held_mark_policy": (
                "CONFIRMED_SUSPENSION_LAST_MARK_ELSE_RAISE_HELD_MARK_UNAVAILABLE"
                if valuation.policy == "CONFIRMED_SUSPENSION_LAST_MARK"
                else "RAISE_HELD_MARK_UNAVAILABLE_NO_CARRY"
            ),
        },
        "annual_performance": annual_performance(report),
        "native_sources": runtime,
        "cash_shares_nav_cost_turnover_reconciled": True,
    }
    _write(output / "summary.json", result)
    return result


def run_market_benchmark(
    bundle: dict[str, Any] | None,
    spec: dict[str, Any],
    segment: str,
    output: Path,
    *,
    initial_cash: float = 1_000_000.0,
) -> dict[str, Any]:
    """Same pinned ETF, 80% initial cash and native driver at the declared capital."""
    import pandas as pd

    initial_cash = _cash(initial_cash)
    require(bundle is not None, "PINNED_BENCHMARK_REQUIRED")
    days = [
        day
        for day in bundle["calendar"]
        if spec["segments"][segment][0] <= day <= spec["segments"][segment][1]
    ]
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(days), bundle["instruments"]], names=["datetime", "instrument"]
    )
    scores = pd.Series(1.0, index=index, name="score")
    result = run_portfolio_attempt(
        bundle, spec, scores, segment, "market_buy_and_hold", output, initial_cash=initial_cash
    )
    return {
        **result,
        "instrument": "SH510300",
        "source_sha256": bundle["source_sha256"],
        "initial_cash_fraction": 0.8,
        "alpha": None,
        "limitations": bundle["limitations"],
    }


def run_portfolio_attempt(
    bundle: dict[str, Any],
    spec: dict[str, Any],
    scores: Any,
    segment: str,
    policy: str,
    output: Path,
    *,
    strategy_config: components.PolicyComponent | None = None,
    initial_cash: float = 1_000_000.0,
) -> dict[str, Any]:
    """Isolate a known strict valuation rejection; programming failures still raise."""
    try:
        return run_portfolio(
            bundle,
            spec,
            scores,
            segment,
            policy,
            output,
            strategy_config=strategy_config,
            initial_cash=initial_cash,
        )
    except original.HeldMarkUnavailable as error:
        result = {
            "segment": segment,
            "policy_id": policy,
            "state": "REJECTED",
            "reason": "HELD_MARK_UNAVAILABLE",
            "error_code": str(error),
            "rejection_session": error.context["session"],
            "metrics": None,
            "accepted_nav": None,
            "annual_performance": None,
            "execution_diagnostics": None,
            "alpha": None,
            "price_filled_or_carried": False,
            "failure_artifacts": {
                name: file_hash(output / name)
                for name in (
                    "failed-valuation.json",
                    "failed-execution-orders.json",
                    "failed-decisions.json",
                )
            },
        }
        _write(output / "rejection.json", result)
        return result
