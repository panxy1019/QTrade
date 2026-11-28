"""Thin dynamic-data adapter; native Qlib Exchange/Executor own every fill and NAV."""

from __future__ import annotations

import inspect
import math
from bisect import bisect_right
from importlib import import_module
from pathlib import Path
from types import MethodType
from typing import Any

from qtrade.research import factor_long_backtest as accounting
from qtrade.research import factor_strategy_backtest as original
from qtrade.research import qlib_benchmark_strategies as strategies
from qtrade.research.combinatorial_execution import VALUATION_POLICIES, _write, require
from qtrade.research.data_versions import file_hash


def execution_schedule(calendar: list[str], bounds: list[str]) -> list[dict[str, str]]:
    """Signals execute on the next actual exchange session, never a synthetic weekday."""
    require(calendar == sorted(set(calendar)) and len(calendar) > 1, "NATIVE_CALENDAR")
    return [
        {"session": day, "execution_session": calendar[i + 1]}
        for i, day in enumerate(calendar[:-1])
        if bounds[0] <= day <= bounds[1]
    ]


def annual_performance(report: Any) -> list[dict[str, Any]]:
    result = []
    for year, rows in report.groupby(report.index.year):
        net = rows["return"] - rows["cost"]
        equity = (1 + net).cumprod()
        result.append(
            {
                "year": int(year),
                "sessions": len(rows),
                "total_return_net": float(equity.iloc[-1] - 1),
                "max_drawdown": float((equity / equity.cummax().clip(lower=1) - 1).min()),
                "cost_fraction_sum": float(rows["cost"].sum()),
                "mean_daily_turnover": float(rows["turnover"].mean()),
            }
        )
    return result


class _InverseVolatilityHistory:
    """Index observed prices once; expose only the original kernel's 21-day window."""

    def __init__(self, raw_closes: Any):
        import pandas as pd  # type: ignore[import-untyped]

        raw = raw_closes["close"] if hasattr(raw_closes, "columns") else raw_closes
        self.calendar = pd.DatetimeIndex(
            sorted(set(raw.index.get_level_values("datetime"))), name="datetime"
        )
        # An outer, sorted instrument level makes xs a contiguous index lookup,
        # rather than a boolean scan of every stock and date at every rebalance.
        self.raw = raw.reorder_levels(["instrument", "datetime"]).sort_index()

    def window(self, signal_day: Any) -> Any:
        end = bisect_right(self.calendar, signal_day)
        return _InverseVolatilityWindow(self.raw, self.calendar[max(0, end - 21):end])


class _InverseVolatilityWindow:
    """Read-only Series protocol used by the unchanged inverse-volatility kernel.

    Keep symbol lookup lazy: the kernel owns ranking and error order, including
    an incomplete first symbol before a missing later symbol. Missing dates and
    values remain missing; the kernel's original reindex and validation apply.
    """

    def __init__(self, raw: Any, calendar: Any):
        self.raw = raw
        self.index = calendar

    def xs(self, code: str, level: str) -> Any:
        history = self.raw.xs(code, level=level)
        if self.index.empty:
            return history.iloc[:0]
        return history.loc[self.index[0]:self.index[-1]]


def _bind_inverse_volatility_window(
    strategy: Any, raw_closes: Any, decisions: list[dict[str, Any]]
) -> None:
    history = _InverseVolatilityHistory(raw_closes)

    def generate_target_weight_position(
        self: Any, score: Any, current: Any, trade_start_time: Any, trade_end_time: Any
    ) -> Any:
        signal_day, _ = self.trade_calendar.get_step_time(
            self.trade_calendar.get_trade_step(), shift=1
        )
        signal_day = signal_day.normalize()
        if hasattr(score, "columns"):
            score = score.iloc[:, 0]
        weights, evidence = strategies.target_weights(
            score, history.window(signal_day), signal_day, "inverse_vol_daily"
        )
        decisions[-1].update(evidence)
        return weights

    strategy.generate_target_weight_position = MethodType(generate_target_weight_position, strategy)


class _ValuationAudit:
    """Audit Qlib's own retained Position price for explicitly confirmed halts.

    No provider quote is filled and no native Position is modified here. A mark
    is reusable only after this same account held it on a real close and Qlib's
    stored price still equals that independently observed mark.
    """

    def __init__(self, bundle: dict[str, Any], quotes: Any, policy: str):
        require(policy in VALUATION_POLICIES, "VALUATION_POLICY")
        self.policy = policy
        self.quotes = quotes
        controls = bundle.get("valuation_controls")
        self.controls = (
            controls.reorder_levels(["instrument", "datetime"]).sort_index()
            if controls is not None
            else None
        )
        self.calendar = {day: i for i, day in enumerate(bundle["calendar"])}
        self.last_marks: dict[str, dict[str, Any]] = {}
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.days: list[dict[str, Any]] = []

    def mark(self, position: Any, day: Any) -> None:
        import numpy as np

        session = str(day.date())
        stocks = {
            code: float(position.get_stock_amount(code))
            for code in sorted(position.get_stock_list())
        }
        cash = float(position.get_cash())
        require(
            math.isfinite(cash) and cash >= -1e-6
            and all(math.isfinite(amount) and amount >= 0 for amount in stocks.values()),
            "POSITION_AUTHORITY",
        )
        prices: dict[str, float] = {}
        stale = []
        missing = []
        for code, amount in stocks.items():
            key = (code, day)
            price = float(self.quotes.loc[key, "$close"]) if key in self.quotes.index else math.nan
            if math.isfinite(price) and price > 0:
                prices[code] = price
                self.last_marks[code] = {"price": price, "source_session": session}
                continue
            control = (
                self.controls.loc[key]
                if self.controls is not None and key in self.controls.index
                else None
            )
            confirmed = (
                self.policy == "CONFIRMED_SUSPENSION_LAST_MARK"
                and control is not None
                and type(control.get("candidate")) in {bool, np.bool_}
                and bool(control["candidate"])
                and type(control.get("list_state")) is str
                and control["list_state"] == "LISTED"
                and type(control.get("tradestatus")) is str
                and control["tradestatus"] == "0"
                and key in self.quotes.index
                and self.quotes.loc[key, "$buy_block"] == 1
                and self.quotes.loc[key, "$sell_block"] == 1
                and self.quotes.loc[key, "$capacity"] == 0
            )
            prior = self.last_marks.get(code)
            if confirmed and prior is not None:
                native_price = float(position.get_stock_price(code))
                source = prior["source_session"]
                age = self.calendar[session] - self.calendar[source]
                if (
                    age > 0 and math.isfinite(native_price) and native_price > 0
                    and math.isclose(native_price, prior["price"], rel_tol=1e-7, abs_tol=1e-8)
                ):
                    prices[code] = native_price
                    stale.append({
                        "instrument": code, "amount": amount, "valuation_price": native_price,
                        "source_session": source, "stale_age_sessions": age,
                        "market_value_cny": amount * native_price,
                        "source_confirmation": {
                            "candidate": True, "list_state": "LISTED", "tradestatus": "0",
                        },
                    })
                    continue
            missing.append({"instrument": code, "amount": amount,
                            "reason": "NO_ELIGIBLE_CONFIRMED_HALT_LAST_MARK"})
        if missing:
            raise original.HeldMarkUnavailable({
                "session": session, "cash": cash, "holdings": stocks,
                "available_close_prices": {
                    code: price for code, price in prices.items()
                    if self.last_marks.get(code, {}).get("source_session") == session
                },
                "eligible_confirmed_halt_last_marks": stale, "unpriced_holdings": missing,
                "accepted_nav": None, "price_filled_or_carried": False,
                "valuation_policy": self.policy, "state": "REJECTED_BEFORE_ACCOUNT_VALUATION",
            })
        self.last_marks = {code: mark for code, mark in self.last_marks.items() if code in stocks}
        value = math.fsum(stocks[code] * prices[code] for code in stocks)
        nav = cash + value
        stale_value = math.fsum(row["market_value_cny"] for row in stale)
        self.snapshots[session] = {
            "session": session, "cash": cash, "holdings": stocks,
            "close_prices": prices, "market_value": value, "net_asset_value": nav,
        }
        self.days.append({
            "session": session, "stale_holdings": stale, "stale_market_value_cny": stale_value,
            "stale_exposure_fraction": stale_value / nav if nav > 0 else 0.0,
            "quote_price_filled": False, "native_position_price_modified": False,
        })

    def snapshot(self, position: Any, day: Any) -> dict[str, Any]:
        result = self.snapshots[str(day.date())]
        require(
            set(position.get_stock_list()) == set(result["holdings"])
            and math.isclose(
                float(position.get_cash()), result["cash"], rel_tol=1e-10, abs_tol=1e-6
            ),
            "NATIVE_VALUATION_POSITION",
        )
        for code, amount in result["holdings"].items():
            require(
                math.isclose(float(position.get_stock_amount(code)), amount, rel_tol=1e-12)
                and math.isclose(
                    float(position.get_stock_price(code)), result["close_prices"][code],
                    rel_tol=1e-7, abs_tol=1e-8,
                ),
                "NATIVE_VALUATION_MARK",
            )
        return result

    def summary(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "stale_sessions": sum(bool(row["stale_holdings"]) for row in self.days),
            "stale_held_rows": sum(len(row["stale_holdings"]) for row in self.days),
            "max_stale_age_sessions": max(
                (stock["stale_age_sessions"]
                 for row in self.days for stock in row["stale_holdings"]),
                default=0,
            ),
            "max_stale_exposure": max(
                (row["stale_exposure_fraction"] for row in self.days), default=0.0
            ),
            "terminal_stale_exposure": (
                self.days[-1]["stale_exposure_fraction"] if self.days else 0.0
            ),
            "exposure_units": "FRACTION_OF_ACCOUNT_NAV",
            "position_price_basis": "ACTUAL_CLOSE_OR_EXPLICIT_CONFIRMED_SUSPENSION_LAST_MARK",
            "observed_price_series_filled": False,
            "confirmed_halt_orders_can_fill": False,
        }

    def planning_marks(self, current: Any, signal_day: Any, symbols: set[str]) -> tuple[Any, Any]:
        """Only existing confirmed-halt holdings may use their audited NAV mark."""
        import numpy as np

        prices, stale = {}, []
        held = set(current.get_stock_list())
        for code in symbols:
            key = (code, signal_day)
            price = float(self.quotes.loc[key, "$close"]) if key in self.quotes.index else math.nan
            if math.isfinite(price) and price > 0:
                prices[code] = price
                continue
            control = (
                self.controls.loc[key]
                if self.controls is not None and key in self.controls.index else None
            )
            prior = self.last_marks.get(code)
            if (
                self.policy == "CONFIRMED_SUSPENSION_LAST_MARK"
                and code in held and prior is not None and control is not None
                and type(control.get("candidate")) in {bool, np.bool_}
                and bool(control["candidate"])
                and type(control.get("list_state")) is str and control["list_state"] == "LISTED"
                and type(control.get("tradestatus")) is str and control["tradestatus"] == "0"
                and key in self.quotes.index
                and self.quotes.loc[key, "$buy_block"] == self.quotes.loc[key, "$sell_block"] == 1
                and self.quotes.loc[key, "$capacity"] == 0
            ):
                source = prior["source_session"]
                native_price = float(current.get_stock_price(code))
                age = self.calendar[str(signal_day.date())] - self.calendar[source]
                if age > 0 and math.isclose(
                    native_price, prior["price"], rel_tol=1e-7, abs_tol=1e-8
                ):
                    prices[code] = native_price
                    stale.append({"instrument": code, "valuation_price": native_price,
                                  "source_session": source, "stale_age_sessions": age,
                                  "basis": "EXISTING_HELD_NAV_MARK_NOT_OBSERVED_SIGNAL_QUOTE"})
                    continue
            prices[code] = math.nan
        return prices, stale


def _plan_confirmed_halt_budget(
    *, holdings: dict[str, float], cash: float, ages: dict[str, int],
    weights: dict[str, float], closes: dict[str, float], halt_locked: set[str],
    risk_degree: float = 0.8,
) -> dict[str, Any]:
    """Reserve audited held halt values before allocating any free risky budget.

    The original planner still owns desired quantities and age constraints. Its
    actual ages/prices are unchanged. Halts supply an additional quantity floor;
    shrinking the remaining budget can then lock further underage holdings.
    """
    require(
        halt_locked <= set(holdings)
        and all(weights.get(code, 0) == 0 for code in halt_locked),
        "HALT_BUDGET_REQUIRES_EXISTING_ZERO_TARGET_HOLDINGS",
    )
    plan = strategies.plan_amounts(
        holdings=holdings, cash=cash, ages=ages, weights=weights, closes=closes,
        risk_degree=risk_degree,
    )
    targets = plan["targets"].copy()
    underage = set(plan["underage_locked"])
    nav = plan["prior_nav"]
    budget = nav * risk_degree
    if halt_locked:
        for _ in range(len(holdings) + 1):
            fixed = halt_locked | underage
            for code in fixed:
                targets[code] = holdings[code]
            fixed_value = math.fsum(holdings[code] * closes[code] for code in fixed)
            free = set(targets) - fixed
            free_value = math.fsum(targets[code] * closes[code] for code in free)
            free_budget = max(budget - fixed_value, 0.0)
            if free_value > free_budget + 1e-8:
                scale = free_budget / free_value
                for code in free:
                    targets[code] *= scale
            added = {
                code for code, amount in holdings.items()
                if ages[code] < 2 and targets[code] < amount - 1e-10
            } - fixed
            if not added:
                break
            underage |= added
        else:
            raise ValueError("COMBINATORIAL_HALT_BUDGET_DID_NOT_CONVERGE")
    fixed = halt_locked | underage
    fixed_value = math.fsum(holdings[code] * closes[code] for code in fixed)
    target_value = math.fsum(targets[code] * closes[code] for code in targets)
    require(
        all(targets[code] == holdings[code] for code in halt_locked)
        and all(targets[code] >= amount - 1e-8 or ages[code] >= 2
                for code, amount in holdings.items())
        and target_value <= max(budget, fixed_value) + 1e-7,
        "HALT_AND_AGE_FIXED_BUDGET",
    )
    # Preserve the original no-halt numerical fields byte-for-byte. Only the
    # confirmed-halt adapter adds these separately named constraint disclosures.
    if halt_locked:
        plan.update(
            targets={code: targets[code] for code in sorted(targets)},
            underage_locked=sorted(underage),
            target_nav_weights_after_age_locks={
                code: targets[code] * closes[code] / nav for code in sorted(targets)
            },
            target_gross_after_age_locks=target_value / nav,
            unavoidable_target_gross_excess=max(target_value / nav - risk_degree, 0.0),
        )
    return {
        **plan, "halt_locked": sorted(halt_locked),
        "halt_locked_market_value_cny": math.fsum(
            holdings[code] * closes[code] for code in halt_locked
        ),
        "fixed_market_value_cny": fixed_value,
        "free_risky_budget_cny": max(budget - fixed_value, 0.0),
        "holding_ages": dict(sorted(ages.items())),
    }


def _confirmed_halt_generator(valuation: _ValuationAudit, decisions_audit: list[Any]) -> Any:
    base: Any = import_module("qlib.contrib.strategy.order_generator").OrderGenerator
    native_order = import_module("qlib.backtest.decision").Order

    class ConfirmedHaltPlanning(base):  # type: ignore[misc]
        def generate_order_list_from_target_weight_position(
            self, current: Any, trade_exchange: Any, target_weight_position: Any,
            risk_degree: float, pred_start_time: Any, pred_end_time: Any,
            trade_start_time: Any, trade_end_time: Any,
        ) -> Any:
            holdings = {str(code): float(amount)
                        for code, amount in current.get_stock_amount_dict().items()}
            prices, stale = valuation.planning_marks(
                current, pred_start_time.normalize(), set(holdings) | set(target_weight_position)
            )
            require(
                all(target_weight_position.get(row["instrument"], 0) == 0 for row in stale),
                "NEW_TARGET_REQUIRES_OBSERVED_SIGNAL_CLOSE",
            )
            plan = _plan_confirmed_halt_budget(
                holdings=holdings, cash=float(current.get_cash()),
                ages={code: int(current.get_stock_count(code, bar="day")) for code in holdings},
                weights=target_weight_position, closes=prices, risk_degree=risk_degree,
                halt_locked={row["instrument"] for row in stale},
            )
            decisions_audit[-1].update(plan)
            decisions_audit[-1]["confirmed_halt_planning_marks"] = stale
            intents = [(code, amount - holdings.get(code, 0))
                       for code, amount in plan["targets"].items()
                       if abs(amount - holdings.get(code, 0)) > 1e-8]
            return [native_order(
                stock_id=code, amount=abs(delta),
                direction=native_order.BUY if delta > 0 else native_order.SELL,
                start_time=trade_start_time, end_time=trade_end_time,
            ) for code, delta in sorted(intents, key=lambda row: (row[1] > 0, row[0]))]

    return ConfirmedHaltPlanning()


def run_portfolio(
    bundle: dict[str, Any],
    spec: dict[str, Any],
    scores: Any,
    segment: str,
    policy: str,
    output: Path,
) -> dict[str, Any]:
    """Exactly one native account per segment/policy; feature chunks never reset it."""
    import numpy as np
    import pandas as pd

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
    if policy == "market_buy_and_hold":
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

        strategy = BuyAndHold(signal=selected, risk_degree=0.8)
    else:
        strategy = strategies.build_strategy(
            policy, selected, quotes, bundle["raw_closes"], decisions
        )
        if policy == "inverse_vol_daily":
            _bind_inverse_volatility_window(strategy, bundle["raw_closes"], decisions)
        if valuation.policy == "CONFIRMED_SUSPENSION_LAST_MARK" and policy != "topk_dropout":
            strategy.order_generator = _confirmed_halt_generator(valuation, decisions)
    try:
        report, native_positions = import_module("qlib.contrib.evaluate").backtest_daily(
            start_time=days[0],
            end_time=days[-1],
            strategy=strategy,
            account=1_000_000.0,
            benchmark=pd.Series(0.0, index=pd.to_datetime(days)),
            exchange_kwargs={"exchange": exchange},
            executor=MarkedExecutor(
                time_per_step="day", generate_portfolio_metrics=True, trade_type="serial"
            ),
        )
    except Exception as error:
        _write(output / "failed-execution-orders.json", {"orders": orders})
        _write(output / "failed-decisions.json", {"decisions": decisions})
        _write(output / "failed-valuation-audit.json", {
            **valuation.summary(), "days": valuation.days,
        })
        if isinstance(error, original.HeldMarkUnavailable):
            _write(output / "failed-valuation.json", error.context)
        raise
    original.validate_portfolio_report(report, days)
    positions = [
        valuation.snapshot(position, day)
        for day, position in native_positions.items()
    ]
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
    audit = accounting.audit_accounting(report, positions, orders, 1_000_000.0)
    for day in valuation.days:
        for stock in day["stale_holdings"]:
            require(
                all(order["deal_amount"] == order["trade_value"] == order["fee"] == 0
                    for order in orders if order["session"] == day["session"]
                    and order["instrument"] == stock["instrument"]),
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
        "initial_cash": 1_000_000.0,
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
    bundle: dict[str, Any] | None, spec: dict[str, Any], segment: str, output: Path
) -> dict[str, Any]:
    import pandas as pd

    if bundle is None:
        return {
            "state": "UNAVAILABLE",
            "segment": segment,
            "instrument": "SH510300",
            "metrics": None,
            "reason": "PINNED_TRADABLE_ETF_DATA_UNAVAILABLE",
            "alpha": None,
        }
    days = [
        day
        for day in bundle["calendar"]
        if spec["segments"][segment][0] <= day <= spec["segments"][segment][1]
    ]
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(days), bundle["instruments"]], names=["datetime", "instrument"]
    )
    scores = pd.Series(1.0, index=index, name="score")
    result = run_portfolio_attempt(bundle, spec, scores, segment, "market_buy_and_hold", output)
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
) -> dict[str, Any]:
    """Isolate a known strict valuation rejection; programming failures still raise."""
    try:
        return run_portfolio(bundle, spec, scores, segment, policy, output)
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
