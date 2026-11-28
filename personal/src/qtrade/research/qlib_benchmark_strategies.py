"""Seven frozen allocation policies for the common Qlib research benchmark.

Reuse audit: Qlib 0.9.7 owns TopkDropout, WeightStrategyBase, Order, matching and
accounting. Its default weight order generator consults execution-day directionless
tradability and can fall back to stored prices. This independent generator uses
only positive original signal-day closes, then submits directional native Orders.
The unchanged native Exchange alone applies execution-day limits, lots and costs.
"""

from __future__ import annotations

import math
from importlib import import_module
from typing import Any

STRATEGIES = (
    "topk_dropout",
    "equal_daily",
    "score_daily",
    "inverse_vol_daily",
    "score_capped_daily",
    "equal_5session",
    "equal_20session",
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_BENCHMARK_" + code)


def specification(identity: str) -> dict[str, Any]:
    require(identity in STRATEGIES, "UNKNOWN_STRATEGY")
    return {
        "strategy_id": identity,
        "topk": 20,
        "risk_degree": "0.8",
        "hold_thresh": 2,
        "rebalance_sessions": {"equal_5session": 5, "equal_20session": 20}.get(identity, 1),
        "membership": "NATIVE_DROPOUT" if identity == "topk_dropout" else "SCORE_TOP20_REWEIGHT",
        "n_drop": 2 if identity == "topk_dropout" else None,
        "tie_policy": "RAW_SCORE_DESC_SYMBOL_ASC_STRICT_ORDINAL_FOR_NATIVE_TOPK",
        "signal_price_policy": "ORIGINAL_POSITIVE_SIGNAL_DAY_CLOSE_NO_CARRY_OR_FALLBACK",
        "volatility_window_returns": 20 if identity == "inverse_vol_daily" else None,
        "volatility_floor_daily": "0.005" if identity == "inverse_vol_daily" else None,
        "single_name_nav_target_cap": "0.08" if identity == "score_capped_daily" else None,
        "underage_policy": "LOCK_REDUCTIONS_RESCALE_FREE_TARGETS_REPORT_UNAVOIDABLE_DEVIATION",
    }


def ranked(score: Any) -> list[tuple[str, float]]:
    require(not score.index.has_duplicates, "DUPLICATE_CROSS_SECTION")
    rows = [(str(code), float(value)) for code, value in score.items()]
    require(all(math.isfinite(value) for _, value in rows), "NONFINITE_SCORE")
    return sorted(rows, key=lambda row: (-row[1], row[0]))


def ordinal_signal(prediction: Any) -> Any:
    import pandas as pd  # type: ignore[import-untyped]

    pairs, values = [], []
    for day, rows in prediction.groupby(level="datetime", sort=True):
        selected = ranked(rows.droplevel("datetime"))
        for index, (code, _) in enumerate(selected):
            pairs.append((day, code))
            values.append(float(len(selected) - index))
    return pd.Series(
        values,
        index=pd.MultiIndex.from_tuples(pairs, names=["datetime", "instrument"]),
        name="score",
        dtype="float64",
    ).sort_index()


def target_weights(
    score: Any, raw_closes: Any, signal_day: Any, identity: str
) -> tuple[dict[str, float], dict[str, Any]]:
    """Allocation uses no execution-day prices, masks, labels or future history."""
    import numpy as np

    specification(identity)
    rows = ranked(score)[:20]
    if not rows:
        return {}, {"selected": [], "constant_selected_scores": None, "weight_inputs": {}}
    values = [value for _, value in rows]
    constant = max(values) == min(values)
    inputs: dict[str, Any] = {}
    if identity == "inverse_vol_daily":
        raw = raw_closes["close"] if hasattr(raw_closes, "columns") else raw_closes
        window = sorted(set(raw.index.get_level_values("datetime")))
        window = [day for day in window if day <= signal_day][-21:]
        weights = []
        for code, _ in rows:
            history = raw.xs(code, level="instrument").sort_index()
            history = history.reindex(window)
            closes = history.to_numpy(dtype="float64")
            require(
                len(closes) == 21 and np.isfinite(closes).all() and (closes > 0).all(),
                "VOLATILITY_HISTORY_INCOMPLETE_NO_FILL",
            )
            sigma = float(np.std(closes[1:] / closes[:-1] - 1, ddof=0))
            require(math.isfinite(sigma), "NONFINITE_VOLATILITY")
            inputs[code] = {
                "last_history_session": str(history.index[-1].date()),
                "close_count": 21,
                "daily_sigma": sigma,
            }
            weights.append(1 / max(sigma, 0.005))
    elif identity in {"score_daily", "score_capped_daily"} and not constant:
        weights = [max(value - min(values), 0) for value in values]
    else:
        weights = [1.0] * len(rows)
    total = math.fsum(weights)
    require(math.isfinite(total) and total > 0, "INVALID_WEIGHT_TOTAL")
    result = {code: weight / total for (code, _), weight in zip(rows, weights, strict=True)}
    if identity == "score_capped_daily":
        # These are fractions of the 80% risky budget, so 10% is 8% of NAV.
        # Excess remains cash; it is never redistributed above another cap.
        result = {code: min(weight, 0.1) for code, weight in result.items()}
    return result, {
        "selected": [code for code, _ in rows],
        "constant_selected_scores": constant,
        "weight_inputs": inputs,
    }


def plan_amounts(
    *,
    holdings: dict[str, float],
    cash: float,
    ages: dict[str, int],
    weights: dict[str, float],
    closes: dict[str, float],
    risk_degree: float = 0.8,
) -> dict[str, Any]:
    """Prior-close quantities; underage share floors survive even when risk drifts."""
    symbols = set(holdings) | set(weights)
    require(
        math.isfinite(cash) and cash >= -1e-6 and 0 < risk_degree <= 0.8,
        "INVALID_PRIOR_CASH_OR_RISK",
    )
    require(
        all(
            code in closes and math.isfinite(closes[code]) and closes[code] > 0 for code in symbols
        ),
        "SIGNAL_CLOSE_REQUIRED_NO_FALLBACK",
    )
    require(
        all(math.isfinite(value) and value >= 0 for value in holdings.values())
        and all(math.isfinite(value) and 0 <= value <= 1 for value in weights.values())
        and math.fsum(weights.values()) <= 1 + 1e-12,
        "INVALID_AMOUNT_OR_WEIGHT",
    )
    nav = cash + math.fsum(amount * closes[code] for code, amount in holdings.items())
    require(nav > 0 and math.isfinite(nav), "INVALID_PRIOR_NAV")
    targets = {code: nav * risk_degree * weights.get(code, 0) / closes[code] for code in symbols}
    locked: set[str] = set()
    for _ in range(len(holdings) + 1):
        added = {
            code
            for code, amount in holdings.items()
            if ages[code] < 2 and targets[code] < amount - 1e-10
        } - locked
        locked |= added
        for code in locked:
            targets[code] = holdings[code]
        fixed_value = math.fsum(targets[code] * closes[code] for code in locked)
        free_value = math.fsum(targets[code] * closes[code] for code in symbols - locked)
        free_budget = max(nav * risk_degree - fixed_value, 0)
        if free_value > free_budget + 1e-8:
            scale = free_budget / free_value
            for code in symbols - locked:
                targets[code] *= scale
            continue
        if not added:
            break
    require(
        all(targets[code] >= amount - 1e-8 or ages[code] >= 2 for code, amount in holdings.items()),
        "UNDERAGE_REDUCTION_NOT_LOCKED",
    )
    target_nav_weights = {code: targets[code] * closes[code] / nav for code in sorted(symbols)}
    return {
        "prior_nav": nav,
        "targets": {code: targets[code] for code in sorted(symbols)},
        "desired_nav_weights": {
            code: risk_degree * value for code, value in sorted(weights.items())
        },
        "target_nav_weights_after_age_locks": target_nav_weights,
        "underage_locked": sorted(locked),
        "target_gross_after_age_locks": math.fsum(target_nav_weights.values()),
        "unavoidable_target_gross_excess": max(
            math.fsum(target_nav_weights.values()) - risk_degree, 0
        ),
    }


def build_strategy(
    identity: str,
    prediction: Any,
    quotes: Any,
    raw_closes: Any,
    decision_audit: list[dict[str, Any]],
) -> Any:
    """Construct actual native classes lazily; no model/dataset or execution fallback."""
    native = import_module("qlib.contrib.strategy.signal_strategy")
    generators = import_module("qlib.contrib.strategy.order_generator")
    decisions = import_module("qlib.backtest.decision")
    spec = specification(identity)
    generator_base: Any = generators.OrderGenerator
    weight_base: Any = native.WeightStrategyBase
    topk_base: Any = native.TopkDropoutStrategy
    close_series = quotes["$close"].reorder_levels(["datetime", "instrument"]).sort_index()

    class DirectionalPriorCloseGenerator(generator_base):  # type: ignore[misc]
        def generate_order_list_from_target_weight_position(
            self,
            current: Any,
            trade_exchange: Any,
            target_weight_position: Any,
            risk_degree: float,
            pred_start_time: Any,
            pred_end_time: Any,
            trade_start_time: Any,
            trade_end_time: Any,
        ) -> list[Any]:
            # Never query trade_exchange or use a holding's stale recorded price.
            holdings = {
                str(code): float(amount) for code, amount in current.get_stock_amount_dict().items()
            }
            symbols = set(holdings) | set(target_weight_position)
            closes = {
                code: float(close_series.get((pred_start_time.normalize(), code), math.nan))
                for code in symbols
            }
            plan = plan_amounts(
                holdings=holdings,
                cash=float(current.get_cash()),
                ages={code: int(current.get_stock_count(code, bar="day")) for code in holdings},
                weights=target_weight_position,
                closes=closes,
                risk_degree=risk_degree,
            )
            decision_audit[-1].update(plan)
            intents = []
            for code, amount in plan["targets"].items():
                delta = amount - holdings.get(code, 0)
                if abs(delta) > 1e-8:
                    intents.append((code, delta))
            return [
                decisions.Order(
                    stock_id=code,
                    amount=abs(delta),
                    direction=decisions.Order.BUY if delta > 0 else decisions.Order.SELL,
                    start_time=trade_start_time,
                    end_time=trade_end_time,
                )
                for code, delta in sorted(intents, key=lambda row: (row[1] > 0, row[0]))
            ]

    class Weighted(weight_base):  # type: ignore[misc]
        def generate_trade_decision(self, execute_result: Any = None) -> Any:
            step = self.trade_calendar.get_trade_step()
            day, _ = self.trade_calendar.get_step_time(step)
            signal_day, _ = self.trade_calendar.get_step_time(step, shift=1)
            decision_audit.append(
                {
                    "session": str(day.date()),
                    "signal_session": str(signal_day.date()),
                    "rebalance": step % spec["rebalance_sessions"] == 0,
                    "target_information": "SIGNAL_DAY_AND_EARLIER_ONLY",
                }
            )
            if step % spec["rebalance_sessions"]:
                return decisions.TradeDecisionWO([], self)
            return super().generate_trade_decision(execute_result)

        def generate_target_weight_position(
            self, score: Any, current: Any, trade_start_time: Any, trade_end_time: Any
        ) -> Any:
            signal_day, _ = self.trade_calendar.get_step_time(
                self.trade_calendar.get_trade_step(), shift=1
            )
            if hasattr(score, "columns"):
                score = score.iloc[:, 0]
            weights, evidence = target_weights(score, raw_closes, signal_day.normalize(), identity)
            decision_audit[-1].update(evidence)
            return weights

    class NativeTopk(topk_base):  # type: ignore[misc]
        def generate_trade_decision(self, execute_result: Any = None) -> Any:
            step = self.trade_calendar.get_trade_step()
            day, _ = self.trade_calendar.get_step_time(step)
            signal_day, _ = self.trade_calendar.get_step_time(step, shift=1)
            decision_audit.append(
                {
                    "session": str(day.date()),
                    "signal_session": str(signal_day.date()),
                    "rebalance": True,
                    "selection_signal": "DECLARED_ORDINAL_TIE_BRIDGE_RAW_SCORE_ARCHIVED",
                }
            )
            return super().generate_trade_decision(execute_result)

    if identity == "topk_dropout":
        return NativeTopk(
            signal=ordinal_signal(prediction),
            topk=20,
            n_drop=2,
            hold_thresh=2,
            risk_degree=0.8,
            only_tradable=False,
            forbid_all_trade_at_limit=False,
        )
    return Weighted(
        signal=prediction,
        risk_degree=0.8,
        order_generator_cls_or_obj=DirectionalPriorCloseGenerator(),
    )
