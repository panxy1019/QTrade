"""Source-pinned RAW ETF buy-and-hold research through Qlib 0.9.7.

Reuse audit is recorded in PERSONAL_P1_BENCHMARK_SOURCE_AUDIT_20261114.md.
Qlib owns order validation, capacity clipping, execution, Account and Position.
Personal FeeSchedule, integer RAW mapping, FIFO and receivable-aware Position
are reused. This isolated adapter supplies ETF mill prices and cash dividends.
"""

from __future__ import annotations

import inspect
import math
import os
import platform
from collections import defaultdict
from copy import deepcopy
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from importlib import import_module
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.exchange import (
    FifoLedger,
    integer_raw_shares,
    native_source_fingerprint,
)
from qtrade.research.personal.fees import FeeBand, FeeSchedule
from qtrade.research.qlib_core.contract import plain_path, read_json, write_once

SCHEMA = "qtrade.personal-etf-benchmark-contract.v1"
PURPOSE = "PREVIOUSLY_OBSERVED_HISTORY_RESEARCH_SCENARIO"
NAMESPACE = "personal-30k-passive-etf-benchmark-p1-v1"
RISK_MODE = "PASSIVE_BENCHMARK_RISK_OBSERVATION_ONLY"
CODE = "SH510300"
TICK = Decimal("0.001")
FEN = Decimal("0.01")
PRICE_FIELDS = ("open", "high", "low", "close")
POLICY = {
    "instrument": CODE,
    "source_instrument": "sh.510300",
    "initial_cash_cny": "30000",
    "initial_cash_budget_fraction": "1",
    "initial_order": "ONE_INITIAL_ORDER_ONLY_NO_RETRY_OR_REBALANCE",
    "sizing_clock": "PRIOR_SESSION_RAW_CLOSE_TIMES_1_10_HALF_UP_TO_0_001",
    "requested_units": "MAXIMUM_100_UNIT_LOT_WITH_EXACT_FEES_AT_MAXIMUM_BUY_PRICE",
    "execution": "NEXT_SESSION_RAW_OPEN_NATIVE_LIMIT_CAPACITY_AND_CASH_CLIPPING",
    "capacity": "ONE_PERCENT_PRIOR_SESSION_RAW_VOLUME_NATIVE_AND_RAW_CAPS",
    "price_tick_cny": "0.001",
    "buy_lot_units": 100,
    "daily_price_limit": "0.10",
    "sellability": "T_PLUS_ONE_SECONDARY_MARKET_DOMESTIC_EQUITY_ETF",
    "quote_basis": "RAW_PRICES_FACTOR_ONE_SEPARATE_CASH_DISTRIBUTIONS",
    "dividend_entitlement": "RECORD_CLOSE_RAW_UNITS_EX_DATE_RECEIVABLE_PAY_DATE_CASH",
    "dividend_reinvestment": False,
    "cash_interest": "0",
    "terminal": "MARK_LAST_CLOSE_KEEP_HOLDINGS",
    "risk_mode": RISK_MODE,
    "observed_drawdown_budget": "0.10",
    "risk_actions": "FIXED_FALSE_NO_DRAWDOWN_TRADES_OR_STOCK_EXPOSURE_CAPS",
    "initial_fill_failure": "REJECTED_WITH_NULL_RETURN_NO_LATER_ENTRY",
    "fees": {
        "status": "RESEARCH_SCENARIO",
        "aggregation": "PER_EXECUTION_FILL",
        "rounding": "EACH_COMPONENT_HALF_UP_FEN",
        "historical_basis": "CURRENT_SCENARIO_REPLAY",
        "commission_rate": "0.0005",
        "minimum_commission_cny": "5.00",
        "commission_includes_regulatory_fees": True,
        "additional_regulatory_rate": "0",
        "transfer_rate": "0",
        "sell_stamp_rate": "0",
    },
}
REQUIRED_SOURCES = {
    "ETF_LOT_TICK",
    "ETF_TPLUS1",
    "ETF_STAMP_EXEMPT",
    "SSE_FUND_HANDLING_2025",
    "SSE_FUND_HANDLING_CURRENT",
    "TRADING_RULE_2023_BODY",
    "TRADING_RULE_2026_BODY",
    "ETF_RULE_2020_BODY",
    "CSDC_SHANGHAI_FEES_2026",
}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_ETF_BENCHMARK_" + code)


def _number(value: Any) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as error:
        raise ValueError("PERSONAL_ETF_BENCHMARK_FINITE_NONNEGATIVE_NUMBER") from error
    require(result.is_finite() and result >= 0, "FINITE_NONNEGATIVE_NUMBER")
    return result


def _price(value: Any) -> Decimal:
    result = _number(value)
    require(result > 0 and result == result.quantize(TICK), "ORIGINAL_MILL_PRICE")
    return result


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    names = [
        "src/qtrade/research/personal_etf_benchmark.py",
        "src/qtrade/research/personal/fees.py",
        "src/qtrade/research/personal/exchange.py",
        "src/qtrade/research/personal/native_actions.py",
        "src/qtrade/research/personal/contract.py",
        "src/qtrade/research/qlib_core/contract.py",
    ]
    return {name: file_hash(root / name) for name in names}


def _runtime() -> dict[str, Any]:
    versions = {"python": platform.python_version()}
    versions.update(
        {
            name: import_module(name).__version__
            for name in ("qlib", "numpy", "pandas", "pyarrow", "mlflow")
        }
    )
    modules = (
        "qlib.contrib.evaluate",
        "qlib.data.data",
        "qlib.data.storage.file_storage",
        "qlib.data.cache",
        "qlib.utils.index_data",
        "qlib.workflow.recorder",
        "pandas.io.parquet",
        "pyarrow.parquet.core",
        "pyarrow._parquet",
        "mlflow.tracking.client",
        "mlflow.store.artifact.local_artifact_repo",
    )
    pins = {name: file_hash(Path(inspect.getfile(import_module(name)))) for name in modules}
    return {"versions": versions, "source_sha256": pins}


def maximum_buy_price(prior_close: Any) -> Decimal:
    return (_price(prior_close) * Decimal("1.10")).quantize(TICK, rounding=ROUND_HALF_UP)


def affordable_units(
    *, cash: Any, price: Any, raw_limit: int, fees: FeeSchedule, session: str
) -> int:
    """Adapt the audited personal Decimal solver to the ETF's 0.001 price tick."""
    budget, unit_price = _number(cash), _price(price)
    require(type(raw_limit) is int and raw_limit >= 0, "RAW_LIMIT")
    low, high = 0, raw_limit // 100
    while low < high:
        middle = (low + high + 1) // 2
        value = unit_price * (middle * 100)
        fee = fees.calculate(value, 1, session)["total"]
        fits = value + fee <= budget and float(budget) - (float(value) + float(fee)) >= 0
        if fits:
            low = middle
        else:
            high = middle - 1
    return low * 100


def _fees(policy: dict[str, Any], first: str, last: str) -> FeeSchedule:
    terms = policy["fees"]
    require(
        terms
        == {
            "status": "RESEARCH_SCENARIO",
            "aggregation": "PER_EXECUTION_FILL",
            "rounding": "EACH_COMPONENT_HALF_UP_FEN",
            "historical_basis": "CURRENT_SCENARIO_REPLAY",
            "commission_rate": "0.0005",
            "minimum_commission_cny": "5.00",
            "commission_includes_regulatory_fees": True,
            "additional_regulatory_rate": "0",
            "transfer_rate": "0",
            "sell_stamp_rate": "0",
        },
        "FROZEN_ETF_FEE_SCENARIO",
    )
    metadata = {
        key: terms[key] for key in ("status", "aggregation", "rounding", "historical_basis")
    }
    band = {key: value for key, value in terms.items() if key not in metadata}
    return FeeSchedule(
        **metadata, bands=(FeeBand(effective_from=first, effective_until=last, **band),)
    )


def _validate_policy(policy: dict[str, Any]) -> None:
    require(policy == POLICY, "FROZEN_PASSIVE_POLICY")


def create_contract(
    *, source_path: Path, policy_path: Path, expected_policy_sha256: str
) -> dict[str, Any]:
    """Bind a previously frozen policy to original bytes and this native runtime."""
    import pandas as pd

    source_path, policy_path = plain_path(source_path), plain_path(policy_path)
    require(file_hash(policy_path) == expected_policy_sha256, "POLICY_PHYSICAL_PIN")
    freeze = read_json(policy_path)
    require(
        freeze["schema_version"] == "qtrade.personal-p1-etf-policy-freeze.v1"
        and freeze["purpose"] == PURPOSE
        and freeze["benchmark_results_computed"] is False
        and freeze["historical_pit_certified"] is False
        and freeze["live_trading_enabled"] is False,
        "POLICY_FREEZE",
    )
    _validate_policy(freeze["policy"])
    pin = {"bytes": source_path.stat().st_size, "sha256": file_hash(source_path)}
    require(pin == freeze["source_pin"], "ORIGINAL_SOURCE_PIN")
    calendar = pd.read_parquet(source_path, columns=["date"])["date"].tolist()
    require(calendar == sorted(set(calendar)) and len(calendar) > 1, "SOURCE_CALENDAR")
    segments = {}
    require(set(freeze["segments"]) == {"valid", "test"}, "TWO_FIXED_SEGMENTS")
    for name, window in freeze["segments"].items():
        days = [day for day in calendar if window["start"] <= day <= window["end"]]
        require(
            len(days) == window["sessions"]
            and days[0] == window["start"]
            and days[-1] == window["end"]
            and calendar.index(days[0]) > 0
            and calendar.index(days[-1]) + 1 < len(calendar),
            "COMPLETE_EXECUTION_WINDOW",
        )
        segments[name] = days
    require(segments["valid"][-1] < segments["test"][0], "DISJOINT_SEGMENTS")
    require(set(freeze["official_sources"]) >= REQUIRED_SOURCES, "OFFICIAL_RULE_SOURCES")
    fees = _fees(freeze["policy"], segments["valid"][0], segments["test"][-1])
    value = {
        "schema_version": SCHEMA,
        "purpose": PURPOSE,
        "namespace": NAMESPACE,
        "instrument": CODE,
        "source_pin": pin,
        "calendar": calendar,
        "execution_segments": segments,
        "policy_freeze_sha256": expected_policy_sha256,
        "policy": freeze["policy"],
        "fees": fees.descriptor(),
        "dividends": freeze["dividends"],
        "official_sources": freeze["official_sources"],
        "parent_prediction_sha256": freeze["parent_prediction_sha256"],
        "source_sha256": _sources(),
        "native_source_sha256": native_source_fingerprint(),
        "runtime": _runtime(),
        "historical_pit_certified": False,
        "personal_economic_admission": False,
        "paper_admission": False,
        "live_trading_enabled": False,
    }
    return {**value, "contract_id": digest(value)}


def _verify_inputs(
    contract: dict[str, Any], source_path: Path, policy_path: Path, official_source_root: Path
) -> None:
    require(
        digest(contract)
        == digest(
            create_contract(
                source_path=source_path,
                policy_path=policy_path,
                expected_policy_sha256=contract["policy_freeze_sha256"],
            )
        ),
        "CONTRACT_IDENTITY_OR_SOURCE",
    )
    official_source_root = plain_path(official_source_root)
    for entry in contract["official_sources"].values():
        path = plain_path(official_source_root / entry["path"])
        require(
            path.is_relative_to(official_source_root)
            and path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == entry["bytes"]
            and file_hash(path) == entry["sha256"],
            "OFFICIAL_SOURCE_PHYSICAL_PIN",
        )


def _audit_source(contract: dict[str, Any], source_path: Path) -> tuple[Any, dict[str, Any]]:
    import pandas as pd

    frame = pd.read_parquet(source_path)
    require(
        frame["date"].tolist() == contract["calendar"]
        and set(frame["instrument"]) == {"sh.510300"},
        "SOURCE_INSTRUMENT_CALENDAR",
    )
    frame = frame.set_index("date", drop=False)
    calendar = contract["calendar"]
    first = calendar[calendar.index(contract["execution_segments"]["valid"][0]) - 1]
    last = contract["execution_segments"]["test"][-1]
    selected = frame.loc[first:last]
    events = {event["ex_session"]: event for event in contract["dividends"]}
    require(
        len(events)
        == len(contract["dividends"])
        == len({event["event_id"] for event in contract["dividends"]}),
        "UNIQUE_DIVIDEND_EVENTS",
    )
    for event in events.values():
        require(
            event["instrument"] == CODE
            and event["source_id"] in contract["official_sources"]
            and event["publication_date"]
            <= event["record_session"]
            < event["ex_session"]
            <= event["credit_session"]
            and _number(event["gross_cash_per_unit"]) > 0
            and event["tax_per_unit"] == "0",
            "SOURCE_DIVIDEND_TERMS",
        )
        require(
            all(
                day in calendar
                for day in (event["record_session"], event["ex_session"], event["credit_session"])
            )
            and calendar.index(event["ex_session"]) == calendar.index(event["record_session"]) + 1,
            "DIVIDEND_CALENDAR",
        )
    changes = []
    previous = None
    for row in selected.to_dict("records"):
        day = row["date"]
        require(
            row["raw_valid"] is True and row["tradestatus"] == "1" and row["t_plus_one"] is True,
            "SOURCE_RAW_TRADING_STATUS",
        )
        prices = {field: _price(row[field]) for field in (*PRICE_FIELDS, "preclose")}
        require(
            prices["low"]
            <= min(prices["open"], prices["close"])
            <= max(prices["open"], prices["close"])
            <= prices["high"],
            "SOURCE_OHLC",
        )
        require(
            _number(row["volume"]) > 0
            and _number(row["amount"]) > 0
            and _number(row["factor"]) > 0,
            "SOURCE_VOLUME_FACTOR",
        )
        for field in PRICE_FIELDS:
            require(
                math.isclose(
                    float(row["hfq_" + field]),
                    float(prices[field]) * float(row["factor"]),
                    rel_tol=1e-8,
                    abs_tol=1e-8,
                ),
                "SOURCE_RAW_HFQ_BINDING",
            )
        for field, multiplier in (("limit_up", "1.10"), ("limit_down", "0.90")):
            expected = (prices["preclose"] * Decimal(multiplier)).quantize(
                TICK, rounding=ROUND_HALF_UP
            )
            require(_price(row[field]) == expected, "SOURCE_OFFICIAL_LIMIT_PRICE")
        require(
            _price(row["limit_down"]) <= prices["low"] <= prices["high"] <= _price(row["limit_up"]),
            "SOURCE_OHLC_OFFICIAL_PRICE_BAND",
        )
        if previous is not None:
            event = events.get(day)
            cash = Decimal(0) if event is None else _number(event["gross_cash_per_unit"])
            require(
                prices["preclose"] == _price(previous["close"]) - cash,
                "SOURCE_PRECLOSE_ACTION_CONTINUITY",
            )
            changed = not math.isclose(
                float(row["factor"]), float(previous["factor"]), rel_tol=1e-9
            )
            require(changed == (event is not None), "UNEXPLAINED_OR_MISSING_FACTOR_CHANGE")
            if changed:
                actual_ratio = float(row["factor"]) / float(previous["factor"])
                expected_ratio = float(_price(previous["close"]) / prices["preclose"])
                require(
                    math.isclose(actual_ratio, expected_ratio, rel_tol=2e-5),
                    "DIVIDEND_FACTOR_RATIO",
                )
                changes.append(
                    {
                        "session": day,
                        "event_id": event["event_id"],
                        "source_id": event["source_id"],
                        "factor_before": previous["factor"],
                        "factor_after": row["factor"],
                        "source_preclose": row["preclose"],
                        "previous_raw_close": previous["close"],
                        "gross_cash_per_unit": event["gross_cash_per_unit"],
                    }
                )
        previous = row
    audit = {
        "state": "AUDITED_DECLARED_OBSERVED_HISTORY_SCOPE",
        "source_pin": contract["source_pin"],
        "first_source_session": first,
        "last_source_session": last,
        "source_rows": len(selected),
        "factor_changes": changes,
        "unexplained_factor_changes": 0,
        "limit_price_mismatches": 0,
        "source_execution_admitted_values": sorted(
            set(bool(v) for v in selected["execution_admitted"])
        ),
        "source_historical_pit_certified_values": sorted(
            set(bool(v) for v in selected["historical_pit_certified"])
        ),
        "execution_factor": 1,
        "hfq_used_for_execution_or_valuation": False,
        "cash_dividends_separate_from_raw_prices": True,
        "historical_pit_certified": False,
        "all_historical_disclosures_certified": False,
        "live_trading_enabled": False,
    }
    return selected, audit


def _prepare_provider(frame: Any, calendar: list[str], output: Path) -> tuple[Path, Any]:
    import numpy as np
    import pandas as pd

    rows = frame.to_dict("records")
    values = {
        "$" + field: frame[field].to_numpy(dtype=float)
        for field in (*PRICE_FIELDS, "volume", "amount")
    }
    values["$factor"] = np.ones(len(frame))
    values["$vwap"] = values["$amount"] / values["$volume"]
    values["$change"] = values["$close"] / frame["preclose"].to_numpy(dtype=float) - 1
    values["$capacity"] = np.r_[0.0, frame["volume"].to_numpy(dtype=float)[:-1] * 0.01]
    values["$buy_block"] = np.array(
        [not (r["buy_eligible"] is True and r["open"] < r["limit_up"]) for r in rows], dtype=float
    )
    values["$sell_block"] = np.array(
        [not (r["sell_eligible"] is True and r["open"] > r["limit_down"]) for r in rows],
        dtype=float,
    )
    quotes = (
        pd.DataFrame(values, index=pd.DatetimeIndex(frame.index, name="datetime"))
        .astype("float32")
        .astype("float64")
    )
    provider = output / "raw-provider"
    for name in ("calendars", "instruments", "features/" + CODE.lower()):
        (provider / name).mkdir(parents=True)
    for name in ("day.txt", "day_future.txt"):
        (provider / "calendars" / name).write_text("\n".join(calendar) + "\n", encoding="utf-8")
    (provider / "instruments/all.txt").write_text(
        f"{CODE}\t{frame.index[0]}\t{frame.index[-1]}\n", encoding="utf-8"
    )
    offset = calendar.index(frame.index[0])
    for field, column in quotes.items():
        np.asarray([offset, *column.tolist()], dtype="<f4").tofile(
            provider / "features" / CODE.lower() / f"{field[1:]}.day.bin"
        )
    return provider, quotes


def _exchange_class(
    frame: Any,
    projected: Any,
    fees: FeeSchedule,
    first: str,
    max_price: Decimal,
    ledger: FifoLedger,
) -> type:
    Base = import_module("qlib.backtest.exchange").Exchange

    class EtfExchange(Base):
        def __init__(self, **kwargs: Any):
            self.events: list[dict[str, Any]] = []
            super().__init__(**kwargs)

        def _restore(self, field: str, start: Any, native: Any) -> float:
            day = str(start.date())
            expected = float(projected.loc[day, "$" + field])
            require(
                native is not None and float(native) == expected, "NATIVE_ORIGINAL_PRICE_PROJECTION"
            )
            return float(_price(frame.loc[day, field]))

        def get_close(
            self, stock_id: str, start_time: Any, end_time: Any, method: str = "ts_data_last"
        ) -> Any:
            require(stock_id == CODE and method == "ts_data_last", "RAW_SINGLE_CLOSE_SCOPE")
            return self._restore(
                "close", start_time, super().get_close(stock_id, start_time, end_time, method)
            )

        def _calc_trade_info_by_order(
            self, order: Any, position: Any, dealt_order_amount: dict
        ) -> tuple[float, float, float]:
            day = str(order.start_time.date())
            native_open = self.get_quote_info(CODE, order.start_time, order.end_time, "$open")
            price = self._restore("open", order.start_time, native_open)
            native_deal = super().get_deal_price(
                CODE, order.start_time, order.end_time, order.direction
            )
            require(float(native_deal) == float(native_open), "NO_CLOSE_FALLBACK")
            order.factor = float(self.get_factor(CODE, order.start_time, order.end_time))
            require(order.factor == 1.0 and position is not None, "RAW_NATIVE_ACCOUNT_REQUIRED")
            order.deal_amount = order.amount
            self._clip_amount_by_volume(order, dealt_order_amount)
            previous_day = ledger.offsets[day] - 1
            raw_capacity = _number(
                frame.loc[list(ledger.offsets)[previous_day], "volume"]
            ) * Decimal("0.01")
            limit = min(math.floor(order.deal_amount), int(raw_capacity), int(order.amount))
            if _price(price) > max_price:
                order.deal_amount = 0.0
                order.benchmark_rejection = "EXECUTION_GAP_ABOVE_PREDECLARED_PRICE"
                return price, 0.0, 0.0
            units = affordable_units(
                cash=position.get_cash(), price=price, raw_limit=limit, fees=fees, session=day
            )
            order.deal_amount = float(units)
            if not units:
                order.benchmark_rejection = "CASH_LOT_OR_CAPACITY"
                return price, 0.0, 0.0
            value = _price(price) * units
            return price, float(value), float(fees.calculate(value, 1, day)["total"])

        def deal_order(
            self,
            order: Any,
            trade_account: Any = None,
            position: Any = None,
            dealt_order_amount: dict | None = None,
        ) -> tuple[float, float, float]:
            require(
                order.stock_id == CODE
                and int(order.direction) == 1
                and str(order.start_time.date()) == first
                and not self.events
                and getattr(order, "benchmark_order_id", None) == first + ":INITIAL_BUY",
                "SINGLE_INITIAL_BUY_ONLY",
            )
            current = trade_account.current_position if trade_account is not None else position
            require(
                current is not None and (trade_account is None or position is None),
                "ONE_NATIVE_ACCOUNT",
            )
            order.benchmark_rejection = None
            result = super().deal_order(
                order,
                trade_account=trade_account,
                position=position,
                dealt_order_amount=dealt_order_amount
                if dealt_order_amount is not None
                else defaultdict(float),
            )
            value, fee, price = (float(v) for v in result)
            units = integer_raw_shares(float(order.deal_amount), 1.0) if value else 0
            if units:
                ledger.fill(CODE, 1, units, first, 1.0)
            require(value > 0 or fee == 0, "ZERO_FILL_ZERO_FEE")
            self.events.append(
                {
                    "session": first,
                    "order_id": order.benchmark_order_id,
                    "instrument": CODE,
                    "direction": 1,
                    "requested_raw_shares": int(order.amount),
                    "raw_shares": units,
                    "requested_amount": float(order.amount),
                    "deal_amount": float(order.deal_amount),
                    "price": price if math.isfinite(price) else None,
                    "factor": 1.0,
                    "trade_value": value,
                    "fee": fee,
                    "fee_components": {
                        key: str(v) for key, v in fees.calculate(str(value), 1, first).items()
                    },
                    "cash_after": float(current.get_cash()),
                    "minimum_holding_age": 1,
                    "maximum_raw_buy_price": str(max_price),
                    "rejection": order.benchmark_rejection
                    or ("NATIVE_TRADABILITY_BLOCK" if units == 0 else None),
                }
            )
            return value, fee, price

    return EtfExchange


class _DividendBridge:
    """Audited ETF cash entitlement clocks around the native receivable Position."""

    def __init__(self, events: list[dict[str, Any]], ledger: FifoLedger):
        self.events = events
        self.ledger = ledger
        self.entitlements: dict[str, int] = {}
        self.claims: dict[str, Decimal] = {}
        self.receipts: list[dict[str, Any]] = []

    def begin(self, session: str, position: Any) -> None:
        credits = Decimal("0.00")
        opened = []
        for event in self.events:
            identity = event["event_id"]
            if event["ex_session"] == session:
                quantity = self.entitlements.get(identity, 0)
                cash = _number(event["gross_cash_per_unit"])
                self.claims[identity] = (quantity * cash).quantize(FEN, rounding=ROUND_HALF_UP)
                if quantity:
                    require(self.ledger.quantity(CODE) == quantity, "DIVIDEND_RECORD_RAW_QUANTITY")
                    reference = _price(position.get_stock_price(CODE)) - cash
                    position.update_stock_price(CODE, float(reference))
                opened.append(identity)
            if event["credit_session"] == session:
                credits += self.claims.pop(identity, Decimal("0.00"))
        before = _number(position.get_cash())
        position.position["cash"] = float(before + credits)
        position.dividend_receivable_cny = sum(self.claims.values(), Decimal("0.00"))
        position.position["now_account_value"] = position.calculate_value()
        self.receipts.append(
            {
                "session": session,
                "cash_credit_cny": str(credits),
                "opened_event_ids": opened,
                "cash_after_cny": float(position.get_cash()),
                "dividend_receivable_cny": str(position.dividend_receivable_cny),
                "buying_power_excludes_dividend_receivable": True,
            }
        )

    def record_close(self, session: str) -> None:
        for event in self.events:
            if event["record_session"] == session:
                require(event["event_id"] not in self.entitlements, "DUPLICATE_RECORD_CLOSE")
                self.entitlements[event["event_id"]] = self.ledger.quantity(CODE)


def _risk_observations(
    positions: list[dict[str, Any]], daily: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    high_water = Decimal("30000")
    rows = []
    require(daily is None or len(daily) == len(positions), "RISK_CANONICAL_DAILY_GRID")
    for offset, snapshot in enumerate(positions):
        if daily is not None:
            require(daily[offset]["session"] == snapshot["session"], "RISK_CANONICAL_SESSION")
        nav = _number(snapshot["net_asset_value"] if daily is None else daily[offset]["nav"])
        high_water = max(high_water, nav)
        drawdown = Decimal(1) - nav / high_water
        rows.append(
            {
                "session": snapshot["session"],
                "nav": str(nav),
                "high_water": str(high_water),
                "drawdown": str(drawdown),
                "warning": False,
                "stop_new": False,
                "halted": False,
                "budget_breached": False,
                "reason": None,
                "observed_drawdown_budget_exceeded": drawdown >= Decimal("0.10"),
            }
        )
    return {
        "mode": RISK_MODE,
        "observations": rows,
        "action_flags_policy": (
            "warning_stop_new_halted_budget_breached_are_disabled_passive_policy_actions"
        ),
        "observed_drawdown_budget": "0.10",
        "nav_basis": (
            "INDEPENDENT_DECIMAL_CASH_RAW_CLOSE_AND_ENTITLEMENTS"
            if daily is not None
            else "PARTIAL_NATIVE_CLOSES_WITHOUT_COMPLETED_ACCOUNTING"
        ),
        "live_trading_enabled": False,
    }


def _record_benchmark(output: Path) -> dict[str, Any]:
    """Adapt the personal Recorder roundtrip with ETF experiment/run identities."""
    uri = (output / "mlruns").as_uri()
    client = import_module("mlflow.tracking").MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.create_experiment(
        "personal-observed-history-etf-benchmark", artifact_location=(output / "artifacts").as_uri()
    )
    run = client.create_run(
        experiment,
        tags={
            "mlflow.runName": "observed-history-sh510300-passive-buy-and-hold",
            "qtrade.purpose": PURPOSE,
            "qtrade.namespace": NAMESPACE,
            "qtrade.instrument": CODE,
            "qtrade.model_fit_count": "0",
        },
    )
    recorder = import_module("qlib.workflow.recorder").MLflowRecorder(
        experiment, uri, mlflow_run=run
    )
    readback = output / "readback"
    readback.mkdir()
    files = [
        path
        for path in sorted(output.rglob("*"))
        if path.is_file()
        and not path.is_relative_to(output / "mlruns")
        and not path.is_relative_to(output / "artifacts")
    ]
    pins = {}
    try:
        for path in files:
            name = path.relative_to(output).as_posix()
            parent = Path(name).parent.as_posix()
            recorder.save_objects(
                local_path=str(path), artifact_path=None if parent == "." else parent
            )
            copied = Path(recorder.download_artifact(name, str(readback)))
            require(
                copied.resolve().is_relative_to(output) and file_hash(copied) == file_hash(path),
                "RECORDER_ROUNDTRIP_BYTES",
            )
            pins[name] = file_hash(path)
    except BaseException:
        client.set_terminated(run.info.run_id, status="FAILED")
        raise
    client.set_terminated(run.info.run_id, status="FINISHED")
    return {
        "recorder_id": run.info.run_id,
        "experiment_id": experiment,
        "namespace": NAMESPACE,
        "artifact_sha256": pins,
        "native_recorder_roundtrip_verified": True,
    }


def _audit_segment(
    frame: Any,
    sessions: list[str],
    positions: list[dict[str, Any]],
    orders: list[dict[str, Any]],
    events: list[dict[str, Any]],
    report: Any,
) -> dict[str, Any]:
    """Recompute cash, units, entitlements and NAV from original rows and fills."""
    cash, units, total_fees = Decimal("30000"), 0, Decimal("0.00")
    entitlements: dict[str, int] = {}
    claims: dict[str, Decimal] = {}
    daily = []
    previous_nav = cash
    prior = frame.index[frame.index.get_loc(sessions[0]) - 1]
    maximum = (_price(frame.loc[prior, "close"]) * Decimal("1.10")).quantize(
        TICK, rounding=ROUND_HALF_UP
    )
    requested = int(Decimal("30000") / maximum) // 100 * 100
    while requested:
        value = requested * maximum
        fee = max(value * Decimal("0.0005"), Decimal("5.00")).quantize(FEN, rounding=ROUND_HALF_UP)
        if value + fee <= Decimal("30000") and 30000.0 - (float(value) + float(fee)) >= 0:
            break
        requested -= 100
    require(
        len(orders) == (1 if requested else 0)
        and all(
            row["session"] == sessions[0]
            and row["order_id"] == sessions[0] + ":INITIAL_BUY"
            and row["requested_raw_shares"] == requested
            and _price(row["maximum_raw_buy_price"]) == maximum
            for row in orders
        ),
        "INDEPENDENT_PRIOR_PRICE_INITIAL_ORDER",
    )
    require(len(positions) == len(report) == len(sessions), "COMPLETE_NATIVE_CLOSES")
    for snapshot, session in zip(positions, sessions, strict=True):
        require(snapshot["session"] == session, "NATIVE_CLOSE_SESSION")
        credit = Decimal("0.00")
        for event in events:
            identity = event["event_id"]
            if event["ex_session"] == session:
                claims[identity] = (
                    entitlements.get(identity, 0) * _number(event["gross_cash_per_unit"])
                ).quantize(FEN, rounding=ROUND_HALF_UP)
            if event["credit_session"] == session:
                credit += claims.pop(identity, Decimal("0.00"))
        cash += credit
        day_fees = Decimal("0.00")
        day_turnover = Decimal(0)
        for order in [row for row in orders if row["session"] == session]:
            quantity = order["raw_shares"]
            require(
                type(quantity) is int
                and quantity >= 0
                and quantity % 100 == 0
                and order["direction"] == 1
                and order["instrument"] == CODE,
                "AUDIT_RAW_BUY",
            )
            value = Decimal(0) if not quantity else _price(frame.loc[session, "open"]) * quantity
            fee = (
                Decimal("0.00")
                if not quantity
                else max(value * Decimal("0.0005"), Decimal("5.00")).quantize(
                    FEN, rounding=ROUND_HALF_UP
                )
            )
            require(
                abs(_number(order["trade_value"]) - value) <= Decimal("0.0000001")
                and _number(order["fee"]) == fee,
                "INDEPENDENT_TRADE_FEE",
            )
            if quantity:
                require(
                    _price(order["price"])
                    == _price(frame.loc[session, "open"])
                    <= _price(order["maximum_raw_buy_price"]),
                    "INDEPENDENT_RAW_OPEN_PRICE",
                )
                require(
                    quantity <= requested
                    and quantity <= _number(frame.loc[prior, "volume"]) * Decimal("0.01")
                    and bool(frame.loc[session, "buy_eligible"])
                    and _price(order["price"]) < _price(frame.loc[session, "limit_up"]),
                    "INDEPENDENT_NATIVE_BUY_CAPACITY_AND_LIMIT",
                )
            require(
                order["fee_components"]
                == {
                    "commission": str(fee),
                    "regulatory": "0.00",
                    "transfer": "0.00",
                    "stamp": "0.00",
                    "total": str(fee),
                },
                "INDEPENDENT_FEE_COMPONENTS",
            )
            units += quantity
            cash -= value + fee
            day_fees += fee
            day_turnover += value
            require(
                abs(_number(order["cash_after"]) - cash) <= Decimal("0.000001"),
                "INDEPENDENT_FILL_CASH",
            )
        for event in events:
            if event["record_session"] == session:
                entitlements[event["event_id"]] = units
        stock_value = _price(frame.loc[session, "close"]) * units
        receivable = sum(claims.values(), Decimal("0.00"))
        nav = cash + stock_value + receivable
        require(
            cash >= 0
            and snapshot["holdings"] == ({CODE: units} if units else {})
            and abs(_number(snapshot["cash"]) - cash) <= Decimal("0.000001")
            and abs(_number(snapshot["market_value"]) - stock_value) <= Decimal("0.000001")
            and abs(_number(snapshot["net_asset_value"]) - nav) <= Decimal("0.000001")
            and _number(snapshot["dividend_receivable_cny"]) == receivable,
            "INDEPENDENT_CASH_UNITS_RECEIVABLE_NAV",
        )
        native = report.loc[session]
        require(
            abs(_number(native["account"]) - nav) <= Decimal("0.000001")
            and math.isclose(
                float(native["return"] - native["cost"]),
                float(nav / previous_nav - 1),
                abs_tol=1e-10,
            )
            and math.isclose(float(native["cost"]), float(day_fees / previous_nav), abs_tol=1e-10)
            and math.isclose(
                float(native["turnover"]), float(day_turnover / previous_nav), abs_tol=1e-10
            ),
            "INDEPENDENT_NATIVE_REPORT",
        )
        daily.append(
            {
                "session": session,
                "cash": float(cash),
                "nav": str(nav),
                "stock_value": float(stock_value),
                "fees": float(day_fees),
                "cash_credit_cny": str(credit),
                "settlement_cash_credit_cny": "0.00",
                "bonus_share_credits": {},
                "dividend_receivable_cny": str(receivable),
                "bonus_receivable_value_cny": "0.00",
                "settlement_receivable_cny": "0.00",
                "raw_units": units,
            }
        )
        total_fees += day_fees
        previous_nav = nav
    return {
        "state": "INDEPENDENTLY_RECONCILED",
        "daily": daily,
        "total_fees": float(total_fees),
        "cash_raw_units_dividends_native_report_reconciled": True,
        "personal_economic_admission": False,
        "live_trading_enabled": False,
    }


def _run_segment(
    contract: dict[str, Any], frame: Any, projected: Any, name: str, output: Path
) -> dict[str, Any]:
    import pandas as pd

    from qtrade.research.personal.native_actions import NativeRawPosition

    output.mkdir()
    sessions = contract["execution_segments"][name]
    first = sessions[0]
    calendar = contract["calendar"]
    prior = calendar[calendar.index(first) - 1]
    maximum = maximum_buy_price(frame.loc[prior, "close"])
    fees = _fees(
        contract["policy"],
        contract["execution_segments"]["valid"][0],
        contract["execution_segments"]["test"][-1],
    )
    requested = affordable_units(
        cash="30000",
        price=maximum,
        raw_limit=int(Decimal("30000") / maximum),
        fees=fees,
        session=first,
    )
    ledger = FifoLedger(calendar)
    bridge = _DividendBridge(contract["dividends"], ledger)
    Exchange = _exchange_class(frame, projected, fees, first, maximum, ledger)
    exchange = Exchange(
        start_time=frame.index[0],
        end_time=frame.index[-1],
        codes=[CODE],
        subscribe_fields=list(projected.columns),
        freq="day",
        deal_price="open",
        trade_unit=100,
        limit_threshold=("$buy_block", "$sell_block"),
        volume_threshold=("cum", "$capacity"),
        open_cost=0.0,
        close_cost=0.0,
        min_cost=0.0,
        impact_cost=0.0,
    )
    NativeDecision = import_module("qlib.backtest.decision")
    Strategy = import_module("qlib.contrib.strategy.signal_strategy").BaseSignalStrategy
    Executor = import_module("qlib.backtest.executor").SimulatorExecutor
    decisions: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []

    class BuyAndHold(Strategy):
        def generate_trade_decision(self, execute_result: Any = None) -> Any:
            step = self.trade_calendar.get_trade_step()
            start, end = self.trade_calendar.get_step_time(step)
            session = str(start.date())
            bridge.begin(session, self.trade_position)
            row = {
                "session": session,
                "initial_order": step == 0,
                "sizing_information_session": prior if step == 0 else None,
                "requested_raw_shares": requested if step == 0 else 0,
                "maximum_raw_buy_price": str(maximum) if step == 0 else None,
                "prior_confirmed_cash_budget_cny": "30000" if step == 0 else None,
                "policy": "ONE_INITIAL_ORDER_ONLY_NO_RETRY_OR_REBALANCE",
            }
            decisions.append(row)
            orders = []
            if step == 0 and requested:
                order = NativeDecision.Order(
                    stock_id=CODE,
                    amount=requested,
                    direction=NativeDecision.Order.BUY,
                    start_time=start,
                    end_time=end,
                )
                order.benchmark_order_id = first + ":INITIAL_BUY"
                orders.append(order)
            return NativeDecision.TradeDecisionWO(orders, self)

    class AuditedExecutor(Executor):
        def _collect_data(self, trade_decision: Any, level: int = 0) -> Any:
            result, details = super()._collect_data(trade_decision, level)
            instant, _ = self.trade_calendar.get_step_time()
            session = str(instant.date())
            position = self.trade_account.current_position
            units = ledger.quantity(CODE)
            holdings = (
                {CODE: integer_raw_shares(float(position.get_stock_amount(CODE)), 1.0)}
                if units
                else {}
            )
            require(holdings == ({CODE: units} if units else {}), "NATIVE_FIFO_RAW_UNITS")
            close = float(_price(frame.loc[session, "close"]))
            if units:
                position.update_stock_price(CODE, close)
            bridge.record_close(session)
            snapshots.append(
                {
                    "session": session,
                    "cash": float(position.get_cash()),
                    "holdings": holdings,
                    "close_prices": {CODE: close} if units else {},
                    "market_value": float(position.calculate_stock_value()),
                    "net_asset_value": float(position.calculate_value()),
                    "dividend_receivable_cny": str(position.dividend_receivable_cny),
                    "bonus_receivable_value_cny": 0.0,
                    "settlement_receivable_cny": 0.0,
                    "bonus_receivable_shares": {},
                    "bonus_receivable_prices": {},
                }
            )
            return result, details

    index = pd.MultiIndex.from_product(
        [pd.to_datetime(frame.index), [CODE]], names=["datetime", "instrument"]
    )
    signal = pd.Series(1.0, index=index)
    accounting = None
    try:
        report, native_positions = import_module("qlib.contrib.evaluate").backtest_daily(
            start_time=first,
            end_time=sessions[-1],
            strategy=BuyAndHold(signal=signal, risk_degree=1.0),
            account=30000.0,
            benchmark=pd.Series(0.0, index=pd.to_datetime(sessions)),
            exchange_kwargs={"exchange": exchange},
            pos_type=NativeRawPosition,
            executor=AuditedExecutor(
                time_per_step="day", generate_portfolio_metrics=True, trade_type="serial"
            ),
        )
        require([str(day.date()) for day in report.index] == sessions, "NATIVE_REPORT_CALENDAR")
        require(
            [str(day.date()) for day in native_positions] == sessions, "NATIVE_POSITION_CALENDAR"
        )
        accounting = _audit_segment(
            frame, sessions, snapshots, exchange.events, contract["dividends"], report
        )
        report.to_parquet(output / "report.parquet")
        write_once(output / "accounting.json", accounting)
    finally:
        write_once(output / "positions.json", {"positions": snapshots})
        write_once(output / "execution-orders.json", {"orders": exchange.events})
        write_once(output / "decisions.json", {"decisions": decisions})
        write_once(
            output / "dividend-actions.json",
            {"receipts": bridge.receipts, "record_close_raw_units": bridge.entitlements},
        )
        risk = _risk_observations(snapshots, None if accounting is None else accounting["daily"])
        write_once(output / "risk.json", risk)
    filled = bool(exchange.events and exchange.events[0]["raw_shares"] > 0)
    metrics = None
    if filled:
        metrics = {
            "net_total_return": float(report.iloc[-1]["account"] / 30000 - 1),
            "max_drawdown": max(float(row["drawdown"]) for row in risk["observations"]),
            "total_fees_cny": accounting["total_fees"],
        }
    result = {
        "segment": name,
        "state": "COMPLETE_OBSERVED_HISTORY_RESEARCH" if filled else "REJECTED_INITIAL_FILL",
        "sessions": len(sessions),
        "first_execution_session": first,
        "last_execution_session": sessions[-1],
        "initial_cash": 30000.0,
        "requested_raw_shares": requested,
        "maximum_raw_buy_price": str(maximum),
        "sizing_information_session": prior,
        "metrics": metrics,
        "accepted_nav": float(report.iloc[-1]["account"]) if filled else None,
        "cash_raw_units_dividends_native_report_reconciled": True,
        "continuous_native_backtest_calls": 1,
        "engine_account_initializations": 1,
        "risk_mode": RISK_MODE,
        "historical_pit_certified": False,
        "personal_economic_admission": False,
        "paper_admission": False,
        "live_trading_enabled": False,
    }
    write_once(output / "summary.json", result)
    return result


def run_benchmark(
    *,
    contract: dict[str, Any],
    source_path: Path,
    policy_path: Path,
    official_source_root: Path,
    output: Path,
    record: bool = True,
) -> dict[str, Any]:
    """Run both frozen segments in separate continuous native accounts without fit."""
    import numpy as np

    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_MUST_REMAIN_FALSE"
    )
    require(type(record) is bool, "EXPLICIT_RECORDER_MODE")
    contract = deepcopy(contract)
    _verify_inputs(contract, source_path, policy_path, official_source_root)
    output = plain_path(output, exists=False)
    source_root = Path(__file__).resolve().parents[3]
    protected = [
        source_root,
        plain_path(source_path),
        plain_path(policy_path),
        plain_path(official_source_root),
    ]
    require(
        not output.exists()
        and all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in protected),
        "FRESH_DISJOINT_OUTPUT",
    )
    output.mkdir(parents=True)
    write_once(output / "contract.json", contract)
    try:
        frame, audit = _audit_source(contract, source_path)
        write_once(output / "source-audit.json", audit)
        provider, quotes = _prepare_provider(frame, contract["calendar"], output)
        import_module("qlib").init(
            provider_uri=str(provider),
            region="cn",
            kernels=1,
            expression_cache=None,
            dataset_cache=None,
        )
        observed = (
            import_module("qlib.data")
            .D.features(
                [CODE], list(quotes.columns), start_time=frame.index[0], end_time=frame.index[-1]
            )
            .xs(CODE, level="instrument")
        )
        require(
            np.array_equal(observed[quotes.columns].to_numpy(), quotes.to_numpy(), equal_nan=True)
            and observed.index.equals(quotes.index),
            "PROVIDER_ORIGINAL_FLOAT32_PROJECTION",
        )
        results = {
            name: _run_segment(contract, frame, quotes, name, output / name)
            for name in ("valid", "test")
        }
        _verify_inputs(contract, source_path, policy_path, official_source_root)
        result = {
            "schema_version": "qtrade.personal-etf-benchmark-result.v1",
            "contract_id": contract["contract_id"],
            "state": "COMPLETED"
            if all(row["metrics"] is not None for row in results.values())
            else "COMPLETED_WITH_REJECTIONS",
            "instrument": CODE,
            "segments": results,
            "model_fit_count": 0,
            "initial_cash_budget_fraction": "1",
            "dividend_reinvestment": False,
            "terminal_liquidation": False,
            "risk_mode": RISK_MODE,
            "personal_economic_admission": False,
            "historical_pit_certified": False,
            "paper_admission": False,
            "live_trading_enabled": False,
        }
        write_once(output / "result.json", result)
        if record:
            write_once(output / "recording.json", _record_benchmark(output))
        return result
    except BaseException as error:
        write_once(
            output / "failure.json",
            {
                "state": "FAILED",
                "error_type": type(error).__name__,
                "error": str(error),
                "metrics": None,
                "accepted_nav": None,
                "live_trading_enabled": False,
            },
        )
        raise
