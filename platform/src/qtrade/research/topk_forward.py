"""Qlib 0.9.7 TopkDropout decisions in a raw-share Paper snapshot.

Source/gap audit: reuse the actual native strategy and Position. Only the
one-session calendar, frozen signal and raw Paper quote/fee boundary are adapted.
There is no copied ranking algorithm and no gateway reference in this module.
Native adjusted-share accounts cannot be imported into this raw-share contract.
"""

from __future__ import annotations

import inspect
import math
import os
import platform
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from qtrade.domain import Side
from qtrade.execution import FeeSchedule
from qtrade.research.data_versions import file_hash

if TYPE_CHECKING:
    from qtrade.research.forward_paper import ObservedSession

ALLOCATION = "QLIB_0_9_7_TOPK_DROPOUT_RAW_PAPER"
AUDITED_SIGNAL_SOURCE = "b1b4145e94065879768cfc9750c08a7c3af8880d3c338e0de675f5fb6b78d932"
LIMITATIONS = (
    "NATIVE_TOPK_SELECTION_WITH_RAW_PAPER_EXECUTION_NOT_ADJUSTED_BACKTEST_EQUIVALENCE",
    "RAW_SHARE_UNITS_USE_FACTOR_ONE_NO_NATIVE_ADJUSTED_POSITION_IMPORT",
    "PAPER_CENT_ROUNDED_DECOMPOSED_FEES_DIFFER_FROM_NATIVE_CONTINUOUS_COSTS",
    "PAPER_STRICT_PREVIOUS_VOLUME_REJECTION_DIFFERS_FROM_NATIVE_CAPACITY_CLIPPING",
    "NATIVE_SET_HOLDING_ORDER_AND_PANDAS_TIES_ARE_RECORDED_PER_DECISION",
    "ACTUAL_RISK_REJECTION_CAN_HALT_PROJECTED_SELL_BUDGET_BEFORE_NEW_BUYS",
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("TOPK_FORWARD_" + code)


def native_runtime() -> dict[str, str]:
    """Fail closed without the audited native dependency; never install it."""
    qlib = import_module("qlib")
    require(qlib.__version__ == "0.9.7", "QLIB_0_9_7_REQUIRED")
    result = {"qlib": qlib.__version__, "python": platform.python_version()}
    for name in ("pandas", "numpy"):
        result[name] = str(import_module(name).__version__)
    for name in ("contrib.strategy.signal_strategy", "backtest.position", "backtest.signal",
                 "backtest.decision", "backtest.utils"):
        module = import_module("qlib." + name)
        result[name + "_sha256"] = file_hash(Path(inspect.getfile(module)))
    require(result["contrib.strategy.signal_strategy_sha256"] == AUDITED_SIGNAL_SOURCE,
            "AUDITED_NATIVE_STRATEGY_SOURCE_REQUIRED")
    return result


@dataclass(frozen=True)
class TopkPolicy:
    topk: int
    n_drop: int
    hold_thresh: int
    risk_degree: Decimal

    def validate(self) -> None:
        require(type(self.topk) is int and 1 <= self.topk <= 100, "TOPK")
        require(type(self.n_drop) is int and 0 <= self.n_drop <= self.topk, "N_DROP")
        require(type(self.hold_thresh) is int and self.hold_thresh >= 1, "HOLD_THRESH")
        require(
            isinstance(self.risk_degree, Decimal)
            and self.risk_degree.is_finite()
            and 0 < self.risk_degree <= Decimal("0.95"),
            "RISK_DEGREE",
        )


@dataclass(frozen=True)
class OrderIntent:
    symbol: str
    side: Side
    quantity: int


class _Calendar:
    """Map native shift=1 exactly once to the already-frozen signal session."""

    def __init__(self, signal_session: date, market: ObservedSession):
        self.signal_session, self.market = signal_session, market

    def get_trade_step(self) -> int:
        return 0

    def get_step_time(self, trade_step: int | None = None, shift: int = 0) -> tuple[Any, Any]:
        pd = import_module("pandas")
        require(trade_step in (None, 0) and shift in (0, 1), "CALENDAR_REQUEST")
        day = self.signal_session if shift else self.market.trading_day
        start = pd.Timestamp(day)
        return start, start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    def get_freq(self) -> str:
        return "day"


class _RawExchange:
    """Native strategy's quote boundary; projection uses actual Paper fees.

    Strict volume rejection is deliberate. Native Exchange's partial capacity
    fills and continuous proportional fees are a different execution contract.
    """

    def __init__(self, market: ObservedSession, fees: FeeSchedule):
        self.market, self.fees = market, fees
        self.projected_sells: list[dict[str, Any]] = []

    def is_stock_tradable(self, stock_id: str, direction: Any = None, **_: Any) -> bool:
        row = self.market.securities.get(stock_id)
        if row is None or row.block_reason():
            return False
        if direction is None:
            return row.lower_limit < row.raw_open < row.upper_limit  # type: ignore[operator]
        return (
            row.raw_open < row.upper_limit  # type: ignore[operator]
            if int(direction) == 1
            else row.raw_open > row.lower_limit  # type: ignore[operator]
        )

    def get_deal_price(self, stock_id: str, **_: Any) -> float:
        return float(self.market.securities[stock_id].raw_open)

    def get_factor(self, **_: Any) -> float:
        # Unit conversion only: the account/quote are raw, independently of the
        # historical provider's actual corporate-action adjustment factors.
        return 1.0

    def round_amount_by_trade_unit(self, deal_amount: float, factor: float) -> float:
        require(factor == 1.0, "RAW_SHARE_UNITS_REQUIRED")
        return (deal_amount + 0.1) // 100 * 100

    def check_order(self, order: Any) -> bool:
        return self.is_stock_tradable(order.stock_id, direction=order.direction)

    def deal_order(self, order: Any, position: Any) -> tuple[float, float, float]:
        row = self.market.securities[order.stock_id]
        quantity = int(order.amount)
        require(quantity == order.amount and quantity % 100 == 0, "RAW_WHOLE_LOTS_REQUIRED")
        assert row.previous_session_volume is not None
        if quantity > row.previous_session_volume // 100:
            order.deal_amount = 0.0
            self.projected_sells.append({"symbol": order.stock_id, "quantity": quantity,
                                         "net_cash": "0", "capacity_blocked": True})
            return 0.0, 0.0, float(row.raw_open)
        value = row.raw_open * quantity
        fee = self.fees.calculate(Side.SELL, row.raw_open, quantity)
        order.deal_amount = order.amount
        position.update_order(order, float(value), float(fee), float(row.raw_open))
        self.projected_sells.append({"symbol": order.stock_id, "quantity": quantity,
                                     "net_cash": str(value - fee), "capacity_blocked": False})
        return float(value), float(fee), float(row.raw_open)


def decision(
    *,
    policy: TopkPolicy,
    scores: tuple[tuple[str, Decimal], ...],
    signal_session: date,
    generated_at: datetime,
    execution_at: datetime,
    market: ObservedSession,
    holdings: dict[str, int],
    holding_counts: dict[str, int],
    cash: Decimal,
    fees: FeeSchedule,
    expected_runtime: dict[str, str],
) -> tuple[list[OrderIntent], dict[str, Any]]:
    """Call the real native strategy on a disposable snapshot, without orders.

    Frozen score order is significant. No labels, latest ACTIVE discovery or
    additional signal lag is accepted. Every resulting intent still requires
    the existing risk/OMS/execution path; this function has no account authority.
    """
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    policy.validate()
    require(generated_at.tzinfo is not None and execution_at.tzinfo is not None, "AWARE_CLOCKS")
    require(generated_at < execution_at == market.open_at, "FROZEN_BEFORE_EXECUTION")
    require(signal_session == market.previous_session, "PREVIOUS_SIGNAL_SESSION")
    require(signal_session < execution_at.date(), "SIGNAL_SESSION")
    require(expected_runtime == native_runtime(), "FROZEN_NATIVE_RUNTIME_CHANGED")
    require(cash.is_finite() and cash >= 0, "CASH")
    require(set(holding_counts) == set(holdings), "HOLDING_COUNTS")
    require(
        all(type(q) is int and q > 0 and q % 100 == 0 for q in holdings.values())
        and all(type(n) is int and n >= 1 for n in holding_counts.values()),
        "RAW_WHOLE_LOT_STATE_REQUIRED",
    )
    require(len(scores) <= 6000 and len({s for s, _ in scores}) == len(scores), "SCORE_INDEX")
    require(
        all(s and v.is_finite() and math.isfinite(float(v)) for s, v in scores), "SCORES"
    )
    for symbol in set(holdings) | {s for s, _ in scores}:
        row = market.securities.get(symbol)
        require(row is None or row.lot_size == 100, "RAW_100_SHARE_LOTS_REQUIRED")
    pd = import_module("pandas")
    native = import_module("qlib.contrib.strategy.signal_strategy")
    signal_module = import_module("qlib.backtest.signal")
    position_class = import_module("qlib.backtest.position").Position
    utils = import_module("qlib.backtest.utils")
    position = position_class(
        cash=float(cash),
        position_dict={s: {"amount": q, "price": float(market.securities[s].raw_open),
                           "count_day": holding_counts[s]} for s, q in holdings.items()},
    )
    calendar = _Calendar(signal_session, market)
    pred_start, pred_end = calendar.get_step_time(0, shift=1)
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(signal_session), s) for s, _ in scores],
        names=["datetime", "instrument"],
    )
    cached_signal = signal_module.SignalWCache(
        pd.Series([float(v) for _, v in scores], index=index, dtype=float)
    )

    signal_base = signal_module.Signal

    class FrozenSignal(signal_base):  # type: ignore[misc, valid-type]
        def get_signal(self, start_time: Any, end_time: Any) -> Any:
            require(start_time == pred_start and end_time == pred_end, "SIGNAL_DOUBLE_SHIFT")
            return cached_signal.get_signal(start_time, end_time) if scores else None

    exchange = _RawExchange(market, fees)
    common = utils.CommonInfrastructure()
    common.reset_infra(trade_account=SimpleNamespace(current_position=position))
    level = utils.LevelInfrastructure()
    level.reset_infra(trade_calendar=calendar)
    strategy = native.TopkDropoutStrategy(
        topk=policy.topk, n_drop=policy.n_drop, hold_thresh=policy.hold_thresh,
        risk_degree=float(policy.risk_degree), method_sell="bottom", method_buy="top",
        only_tradable=False, forbid_all_trade_at_limit=False, signal=FrozenSignal(),
        common_infra=common, level_infra=level, trade_exchange=exchange,
    )
    result = strategy.generate_trade_decision()
    intents = []
    for order in result.get_decision():
        require(math.isfinite(order.amount) and order.amount >= 0, "NATIVE_AMOUNT")
        quantity = int(round(order.amount))
        require(abs(order.amount - quantity) < 1e-7 and quantity % 100 == 0,
                "NATIVE_RAW_CONVERSION")
        if quantity:
            intents.append(OrderIntent(
                order.stock_id, Side.BUY if int(order.direction) else Side.SELL, quantity))
    return intents, {
        "schema_version": "qtrade.topk-forward-decision.v1", "allocation_method": ALLOCATION,
        "native_runtime": expected_runtime, "signal_session": signal_session.isoformat(),
        "native_holding_order": position.get_stock_list(),
        "frozen_score_order": [s for s, _ in scores], "holding_counts": holding_counts,
        "initial_cash": str(cash), "projected_sells": exchange.projected_sells,
        "no_signal": not scores, "limitations": list(LIMITATIONS),
    }
