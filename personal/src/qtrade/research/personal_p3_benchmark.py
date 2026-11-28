"""Fixed initial 50% SH510300 plus cash through one continuous native account.

Reuse audit. P1 already owns the original ETF source, mill-price restoration,
native Exchange, fee schedule, FIFO, dividend claims and Recorder transport.
Its runner hardcodes full-budget sizing and independent annual accounts. This
adapter supplies a fixed half-budget initial order and a continuous account.
vn.py has no historical ETF dividend/source contract to replace these adapters.
"""

from __future__ import annotations

import math
import os
from copy import deepcopy
from decimal import ROUND_HALF_UP, Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qtrade.research import personal_etf_benchmark as etf
from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.exchange import FifoLedger, integer_raw_shares
from qtrade.research.personal.fees import FeeSchedule
from qtrade.research.qlib_core.contract import plain_path, write_once

NAMESPACE = "personal-p3-fixed-half-etf-continuous-v1"
BUDGET = Decimal("15000")
SLIP = Decimal("0.0005")
POLICY = {
    **etf.POLICY,
    "initial_cash_budget_fraction": "0.50",
    "sizing_clock": "PRIOR_SESSION_ORIGINAL_RAW_CLOSE_ONLY",
    "requested_units": "MAXIMUM_100_UNIT_LOT_WITH_EXACT_FEES_WITHIN_15000_CNY",
    "execution": "FIRST_OPEN_PLUS_ADVERSE_5BP_CASH_AND_CAPACITY_CLIP_ONLY",
    "slipped_price_precision": "DECIMAL_RAW_MILL_PRICE_TIMES_1_0005_NO_EXTRA_TICK_ROUNDING",
    "account_continuity": "SINGLE_ACCOUNT_NO_YEAR_OR_QUARTER_RESET",
}


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError("PERSONAL_P3_BENCHMARK_" + reason)


def clipped_units(price: Decimal, limit: int, fees: FeeSchedule, session: str,
                  cash: Decimal = BUDGET) -> int:
    """The inherited cash solver with precise P3 slipped prices and a fixed envelope."""
    require(price.is_finite() and price > 0 and type(limit) is int and limit >= 0,
            "PRICE_OR_LIMIT")
    available = min(BUDGET, cash)
    low, high = 0, limit // 100
    while low < high:
        middle = (low + high + 1) // 2
        value = price * (middle * 100)
        fee = fees.calculate(value, 1, session)["total"]
        if value + fee <= available and float(available) - (float(value) + float(fee)) >= 0:
            low = middle
        else:
            high = middle - 1
    return low * 100


def exchange_class(frame: pd.DataFrame, projected: pd.DataFrame, fees: FeeSchedule,
                   first: str, maximum: Decimal, ledger: FifoLedger) -> type:
    Base = etf._exchange_class(frame, projected, fees, first, maximum, ledger)

    class HalfBudgetExchange(Base):
        def _calc_trade_info_by_order(self, order: Any, position: Any,
                                      dealt_order_amount: dict) -> tuple[float, float, float]:
            day = str(order.start_time.date())
            native_open = self.get_quote_info(etf.CODE, order.start_time, order.end_time, "$open")
            raw = self._restore("open", order.start_time, native_open)
            native_deal = self.get_deal_price(etf.CODE, order.start_time, order.end_time,
                                               order.direction)
            require(float(native_deal) == float(native_open), "RAW_OPEN_NO_FALLBACK")
            price = etf._price(raw) * (Decimal(1) + SLIP)
            order.factor = float(self.get_factor(etf.CODE, order.start_time, order.end_time))
            require(order.factor == 1.0 and position is not None, "RAW_NATIVE_ACCOUNT")
            order.deal_amount = order.amount
            self._clip_amount_by_volume(order, dealt_order_amount)
            prior = ledger.offsets[day] - 1
            capacity = int(etf._number(frame.loc[list(ledger.offsets)[prior], "volume"]) *
                           Decimal("0.01"))
            limit = min(math.floor(order.deal_amount), capacity, int(order.amount))
            if etf._price(raw) > maximum:
                order.deal_amount = 0.0
                order.benchmark_rejection = "EXECUTION_GAP_ABOVE_PREDECLARED_PRICE"
                return float(price), 0.0, 0.0
            units = clipped_units(price, limit, fees, day, etf._number(position.get_cash()))
            order.deal_amount = float(units)
            if not units:
                order.benchmark_rejection = "HALF_BUDGET_CASH_LOT_OR_CAPACITY"
                return float(price), 0.0, 0.0
            value = price * units
            return float(price), float(value), float(fees.calculate(value, 1, day)["total"])

    return HalfBudgetExchange


def reconcile(frame: pd.DataFrame, sessions: list[str], positions: list[dict[str, Any]],
              orders: list[dict[str, Any]], events: list[dict[str, Any]], report: pd.DataFrame,
              requested: int, fees: FeeSchedule) -> list[dict[str, Any]]:
    """Independent Decimal cash, original RAW units, dividends and native NAV replay."""
    require(len(positions) == len(sessions) == len(report), "COMPLETE_NATIVE_CLOSES")
    require(len(orders) == (1 if requested else 0), "SINGLE_INITIAL_ORDER")
    cash, units = Decimal("30000"), 0
    entitlements: dict[str, int] = {}
    claims: dict[str, Decimal] = {}
    previous_nav = cash
    daily = []
    for session, snapshot in zip(sessions, positions, strict=True):
        require(snapshot["session"] == session, "SESSION_GRID")
        credits = Decimal(0)
        for event in events:
            identity = event["event_id"]
            if event["ex_session"] == session:
                claims[identity] = (entitlements.get(identity, 0) *
                                    etf._number(event["gross_cash_per_unit"])).quantize(
                                        etf.FEN, rounding=ROUND_HALF_UP)
            if event["credit_session"] == session:
                credits += claims.pop(identity, Decimal(0))
        cash += credits
        day_fee, turnover = Decimal(0), Decimal(0)
        for order in [row for row in orders if row["session"] == session]:
            quantity = order["raw_shares"]
            require(session == sessions[0] and order["direction"] == 1
                    and order["instrument"] == etf.CODE
                    and order["requested_raw_shares"] == requested
                    and type(quantity) is int and 0 <= quantity <= requested
                    and quantity % 100 == 0, "INITIAL_ORDER_UNITS")
            price = etf._price(frame.loc[session, "open"]) * (Decimal(1) + SLIP)
            value = price * quantity
            expected_fees = fees.calculate(value, 1, session)
            fee = expected_fees["total"]
            require(abs(etf._number(order["trade_value"]) - value) <= Decimal("0.0000001")
                    and etf._number(order["fee"]) == fee
                    and order["fee_components"] == {key: str(v) for key, v in expected_fees.items()}
                    and value + fee <= BUDGET, "SLIPPED_FILL_BUDGET_AND_FEES")
            if quantity:
                prior = frame.index[frame.index.get_loc(session) - 1]
                require(abs(etf._number(order["price"]) - price) <= Decimal("0.0000000001")
                        and quantity <= etf._number(frame.loc[prior, "volume"]) * Decimal("0.01")
                        and bool(frame.loc[session, "buy_eligible"])
                        and etf._price(frame.loc[session, "open"])
                        < etf._price(frame.loc[session, "limit_up"]), "RAW_CAPACITY_AND_LIMIT")
            units += quantity
            cash -= value + fee
            day_fee += fee
            turnover += value
            require(abs(etf._number(order["cash_after"]) - cash) <= Decimal("0.000001"),
                    "FILL_CASH")
        for event in events:
            if event["record_session"] == session:
                entitlements[event["event_id"]] = units
        stock_value = etf._price(frame.loc[session, "close"]) * units
        receivable = sum(claims.values(), Decimal(0))
        nav = cash + stock_value + receivable
        native = report.loc[pd.Timestamp(session)]
        require(cash >= 0 and snapshot["holdings"] == ({etf.CODE: units} if units else {})
                and abs(etf._number(snapshot["cash"]) - cash) <= Decimal("0.000001")
                and abs(etf._number(snapshot["market_value"]) - stock_value) <= Decimal("0.000001")
                and etf._number(snapshot["dividend_receivable_cny"]) == receivable
                and abs(etf._number(snapshot["net_asset_value"]) - nav) <= Decimal("0.000001")
                and abs(etf._number(native["account"]) - nav) <= Decimal("0.000001"),
                "CASH_UNITS_DIVIDENDS_NAV")
        require(math.isclose(float(native["return"] - native["cost"]),
                             float(nav / previous_nav - 1), abs_tol=1e-10)
                and math.isclose(float(native["cost"]), float(day_fee / previous_nav),
                                 abs_tol=1e-10)
                and math.isclose(float(native["turnover"]), float(turnover / previous_nav),
                                 abs_tol=1e-10), "NATIVE_REPORT")
        daily.append({"session": session, "nav": str(nav), "cash": float(cash),
                      "stock_value": float(stock_value), "raw_units": units,
                      "dividend_receivable_cny": str(receivable), "cash_credit_cny": str(credits),
                      "fees": float(day_fee), "stock_exposure": float(stock_value / nav),
                      "net_return": float(nav / previous_nav - 1)})
        previous_nav = nav
    return daily


def run_continuous(contract: dict[str, Any], frame: pd.DataFrame, projected: pd.DataFrame,
                   sessions: list[str], output: Path) -> dict[str, Any]:
    from qtrade.research.personal.native_actions import NativeRawPosition

    first = sessions[0]
    calendar = contract["calendar"]
    prior = calendar[calendar.index(first) - 1]
    prior_close = etf._price(frame.loc[prior, "close"])
    fees = etf._fees(etf.POLICY, first, sessions[-1])
    requested = etf.affordable_units(cash=BUDGET, price=prior_close,
                                     raw_limit=int(BUDGET / prior_close), fees=fees, session=first)
    maximum = etf.maximum_buy_price(prior_close)
    ledger = FifoLedger(calendar)
    bridge = etf._DividendBridge(contract["dividends"], ledger)
    Exchange = exchange_class(frame, projected, fees, first, maximum, ledger)
    exchange = Exchange(start_time=frame.index[0], end_time=frame.index[-1], codes=[etf.CODE],
                        subscribe_fields=list(projected.columns), freq="day", deal_price="open",
                        trade_unit=100, limit_threshold=("$buy_block", "$sell_block"),
                        volume_threshold=("cum", "$capacity"), open_cost=0.0, close_cost=0.0,
                        min_cost=0.0, impact_cost=0.0)
    native = import_module("qlib.backtest.decision")
    Strategy = import_module("qlib.contrib.strategy.signal_strategy").BaseSignalStrategy
    Executor = import_module("qlib.backtest.executor").SimulatorExecutor
    decisions, snapshots = [], []

    class InitialAllocation(Strategy):
        def generate_trade_decision(self, execute_result: Any = None) -> Any:
            step = self.trade_calendar.get_trade_step()
            start, end = self.trade_calendar.get_step_time(step)
            session = str(start.date())
            bridge.begin(session, self.trade_position)
            decisions.append({"session": session, "initial_order": step == 0,
                              "sizing_information_session": prior if step == 0 else None,
                              "prior_close": str(prior_close) if step == 0 else None,
                              "budget_cny": str(BUDGET) if step == 0 else None,
                              "requested_raw_shares": requested if step == 0 else 0})
            orders = []
            if step == 0 and requested:
                order = native.Order(stock_id=etf.CODE, amount=requested,
                                     direction=native.Order.BUY,
                                     start_time=start, end_time=end)
                order.benchmark_order_id = first + ":INITIAL_BUY"
                orders.append(order)
            return native.TradeDecisionWO(orders, self)

    class ContinuousExecutor(Executor):
        def _collect_data(self, trade_decision: Any, level: int = 0) -> Any:
            result, details = super()._collect_data(trade_decision, level)
            instant, _ = self.trade_calendar.get_step_time()
            session = str(instant.date())
            position = self.trade_account.current_position
            units = integer_raw_shares(float(position.get_stock_amount(etf.CODE)), 1.0) \
                if etf.CODE in position.get_stock_list() else 0
            require(units == ledger.quantity(etf.CODE), "FIFO_NATIVE_UNITS")
            if units:
                position.update_stock_price(etf.CODE,
                                            float(etf._price(frame.loc[session, "close"])))
            bridge.record_close(session)
            snapshots.append({"session": session, "cash": float(position.get_cash()),
                              "holdings": {etf.CODE: units} if units else {},
                              "market_value": float(position.calculate_stock_value()),
                              "net_asset_value": float(position.calculate_value()),
                              "dividend_receivable_cny": str(position.dividend_receivable_cny)})
            return result, details

    signal_index = pd.MultiIndex.from_product([pd.to_datetime(frame.index), [etf.CODE]],
                                              names=["datetime", "instrument"])
    try:
        report, _ = import_module("qlib.contrib.evaluate").backtest_daily(
            start_time=first, end_time=sessions[-1], account=30000.0,
            strategy=InitialAllocation(signal=pd.Series(1.0, index=signal_index), risk_degree=1.0),
            benchmark=pd.Series(0.0, index=pd.to_datetime(sessions)),
            exchange_kwargs={"exchange": exchange}, pos_type=NativeRawPosition,
            executor=ContinuousExecutor(time_per_step="day", generate_portfolio_metrics=True,
                                        trade_type="serial"))
        require([str(day.date()) for day in report.index] == sessions, "NATIVE_CALENDAR")
        daily = reconcile(frame, sessions, snapshots, exchange.events, contract["dividends"],
                          report, requested, fees)
        risk = etf._risk_observations(snapshots, daily)
        write_once(output / "accounting.json", {"daily": daily,
                                               "state": "INDEPENDENTLY_RECONCILED"})
        write_once(output / "risk.json", risk)
        report.to_parquet(output / "report.parquet")
        pd.DataFrame(daily).to_csv(output / "daily.csv", index=False)
        pd.DataFrame(exchange.events).to_csv(output / "trades.csv", index=False)
    finally:
        write_once(output / "positions.json", {"positions": snapshots})
        write_once(output / "execution-orders.json", {"orders": exchange.events})
        write_once(output / "decisions.json", {"decisions": decisions})
        write_once(output / "dividend-actions.json", {"receipts": bridge.receipts,
                                                     "record_close_raw_units": bridge.entitlements})
    filled = bool(exchange.events and exchange.events[0]["raw_shares"])
    table = pd.DataFrame(daily)
    table.index = pd.to_datetime(table["session"])
    metrics = None
    if filled:
        monthly = (1 + table["net_return"]).groupby(table.index.to_period("M")).prod() - 1
        quarterly = (1 + table["net_return"]).groupby(table.index.to_period("Q")).prod() - 1
        metrics = {"net_profit_cny": float(Decimal(daily[-1]["nav"]) - Decimal("30000")),
                   "net_return": float(Decimal(daily[-1]["nav"]) / Decimal("30000") - 1),
                   "maximum_drawdown": max(float(row["drawdown"]) for row in risk["observations"]),
                   "mean_stock_exposure": float(table["stock_exposure"].mean()),
                   "transaction_fees_cny": float(table["fees"].sum()), "fills": 1,
                   "monthly_returns": {str(k): float(v) for k, v in monthly.items()},
                   "worst_quarter_return": float(quarterly.min())}
    return {"state": "COMPLETED" if filled else "REJECTED_INITIAL_FILL", "metrics": metrics,
            "requested_raw_shares": requested, "first_execution_session": first,
            "last_execution_session": sessions[-1], "sessions": len(sessions),
            "sizing_information_session": prior, "prior_close": str(prior_close),
            "accepted_nav": float(daily[-1]["nav"]) if filled else None,
            "continuous_native_backtest_calls": 1, "engine_account_initializations": 1}


def run_benchmark(*, parent_contract: dict[str, Any], source_path: Path, policy_path: Path,
                   official_source_root: Path, start: str, end: str, output: Path,
                   record: bool = True) -> dict[str, Any]:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    parent_contract = deepcopy(parent_contract)
    etf._verify_inputs(parent_contract, source_path, policy_path, official_source_root)
    calendar = parent_contract["calendar"]
    require(start in calendar and end in calendar and start <= end
            and parent_contract["execution_segments"]["valid"][0] <= start
            and end <= parent_contract["execution_segments"]["test"][-1], "OBSERVED_WINDOW")
    sessions = [day for day in calendar if start <= day <= end]
    output = plain_path(output, exists=False)
    protected = [Path(__file__).resolve().parents[3], source_path.resolve(), policy_path.resolve(),
                 official_source_root.resolve()]
    require(not output.exists() and all(not output.is_relative_to(path)
                                        and not path.is_relative_to(output) for path in protected),
            "FRESH_DISJOINT_OUTPUT")
    output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[3]
    contract = {"schema_version": "qtrade.personal-p3-half-etf-contract.v1", "namespace": NAMESPACE,
                "policy": POLICY, "start": start, "end": end,
                "parent_contract_id": parent_contract["contract_id"],
                "parent_source_pin": parent_contract["source_pin"],
                "source_sha256": {**etf._sources(), **{name: file_hash(root / name) for name in (
                    "src/qtrade/research/personal_p3_benchmark.py",
                    "scripts/run_personal_p3_benchmark.py")}}, "live_trading_enabled": False}
    contract["contract_id"] = digest(contract)
    write_once(output / "contract.json", contract)
    try:
        frame, audit = etf._audit_source(parent_contract, source_path)
        write_once(output / "source-audit.json", audit)
        provider, projected = etf._prepare_provider(frame, calendar, output)
        import_module("qlib").init(provider_uri=str(provider), region="cn", kernels=1,
                                   expression_cache=None, dataset_cache=None)
        observed = import_module("qlib.data").D.features(
            [etf.CODE], list(projected.columns), start_time=frame.index[0], end_time=frame.index[-1]
        ).xs(etf.CODE, level="instrument")
        require(observed.index.equals(projected.index) and np.array_equal(
            observed[projected.columns].to_numpy(), projected.to_numpy(), equal_nan=True),
            "ORIGINAL_PROVIDER_PROJECTION")
        result = {"schema_version": "qtrade.personal-p3-half-etf-result.v1", "namespace": NAMESPACE,
                  "contract_id": contract["contract_id"], "instrument": etf.CODE,
                  **run_continuous(parent_contract, frame, projected, sessions, output),
                  "initial_cash_cny": "30000", "initial_cash_budget_fraction": "0.50",
                  "slippage_bps_per_side": 5, "dividend_reinvestment": False,
                  "terminal_liquidation": False, "model_fit_count": 0,
                  "risk_mode": etf.RISK_MODE,
                  "risk_comparable_to_dynamic_strategy": False,
                  "all_history_previously_observed": True,
                  "historical_pit_certified": False, "live_trading_enabled": False}
        etf._verify_inputs(parent_contract, source_path, policy_path, official_source_root)
        write_once(output / "result.json", result)
        if record:
            recording = etf._record_benchmark(output)
            client = import_module("mlflow.tracking").MlflowClient(
                tracking_uri=(output / "mlruns").as_uri())
            client.set_tag(recording["recorder_id"], "qtrade.namespace", NAMESPACE)
            client.set_tag(recording["recorder_id"], "mlflow.runName",
                           "p3-fixed-half-etf-continuous")
            recording["namespace"] = NAMESPACE
            write_once(output / "recording.json", recording)
        return result
    except BaseException as error:
        write_once(output / "failure.json", {"state": "FAILED", "error_type": type(error).__name__,
                                              "error": str(error), "live_trading_enabled": False})
        raise
