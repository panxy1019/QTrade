"""Source-pinned Qlib 0.9.7 fee/cash/RAW-lot adapter, never a matching engine.

Inherited: Exchange.check_order, directional masks, suspension checks, native
quote/deal prices, native volume clipping, deal_order -> Account -> Position.
Adapted: _calc_trade_info_by_order (exact fee and affordability, strict RAW lots
and T+1), plus a source-bound RAW get_close precision view. The default HFQ path
keeps native quotes. No monkeypatch or modification of old Exchange instances.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from decimal import Decimal
import hashlib
from importlib import import_module
import inspect
import math
from pathlib import Path
from typing import Any

from .contract import NATIVE_MODULES, PersonalContract, digest, mainboard_code
from .fees import affordable_raw_shares, require
from .risk import RiskState


def native_source_fingerprint() -> dict[str, str]:
    require(import_module("qlib").__version__ == "0.9.7", "QLIB097_REQUIRED")
    return {name: hashlib.sha256(Path(inspect.getfile(import_module(name))).read_bytes()).hexdigest()
            for name in NATIVE_MODULES}


def integer_raw_shares(amount: float, factor: float) -> int:
    require(math.isfinite(amount) and amount >= 0 and math.isfinite(factor) and factor > 0, "RAW_SHARE_MAPPING")
    raw = amount * factor
    nearest = round(raw)
    require(math.isclose(raw, nearest, rel_tol=1e-10, abs_tol=1e-6), "NONINTEGER_RAW_HOLDING")
    return nearest


@dataclass
class RawLot:
    entry_session: str
    quantity: int
    tradable_session: str | None = None
    action_event_id: str | None = None


class FifoLedger:
    """Independent actual-fill lots, not Qlib's per-name average holding age."""
    def __init__(self, sessions: list[str]) -> None:
        require(bool(sessions) and sessions == sorted(set(sessions)), "SESSION_CALENDAR")
        self.offsets = {session: index for index, session in enumerate(sessions)}
        self.lots: dict[str, deque[RawLot]] = {}
        self.factors: dict[str, float] = {}
        self.closed: list[dict[str, Any]] = []
        self.action_credits: list[dict[str, Any]] = []

    def quantity(self, code: str) -> int:
        return sum(lot.quantity for lot in self.lots.get(code, ()))

    def names(self) -> set[str]:
        return {code for code in self.lots if self.quantity(code) > 0}

    def sellable(self, code: str, session: str, minimum_age: int = 1) -> int:
        require(session in self.offsets and type(minimum_age) is int and minimum_age >= 1, "SELLABLE_SESSION")
        return sum(lot.quantity for lot in self.lots.get(code, ())
                   if self.lot_sellable(lot, session, minimum_age))

    def lot_sellable(self, lot: RawLot, session: str, minimum_age: int) -> bool:
        require(lot.entry_session in self.offsets and
                (lot.tradable_session is None or lot.tradable_session in self.offsets), "LOT_CALENDAR")
        return (self.offsets[session] - self.offsets[lot.entry_session] >= minimum_age and
                (lot.tradable_session is None or session >= lot.tradable_session))

    def credit_bonus(self, *, event_id: str, code: str, record_lots: list[RawLot], numerator: int,
                     denominator: int, credit_session: str, tradable_session: str) -> None:
        """Source-lot proportional rights; fractions need external allotment proof."""
        require(mainboard_code(code) and type(numerator) is int and type(denominator) is int and
                numerator > denominator > 0 and credit_session in self.offsets and
                tradable_session in self.offsets and credit_session <= tradable_session and
                not any(r["event_id"] == event_id for r in self.action_credits), "BONUS_FIFO_TERMS_OR_REPLAY")
        staged = []
        for lot in record_lots:
            require(type(lot.quantity) is int and lot.quantity > 0 and lot.entry_session in self.offsets and
                    lot.entry_session < credit_session, "BONUS_FIFO_RECORD_LOT")
            amount, fractional = divmod(lot.quantity*(numerator-denominator),denominator)
            require(not fractional, "BONUS_FIFO_FRACTIONAL_LOT_ALLOTMENT_REQUIRED")
            if amount:
                staged.append(RawLot(lot.entry_session,amount,tradable_session,event_id))
        require(len(self.names() | ({code} if staged else set())) <= 5, "BONUS_FIFO_FIVE_NAMES")
        if staged:
            self.check_factor(code,1.0)
            self.lots.setdefault(code,deque()).extend(staged)
            # Preserve age order among available batches; locked lots are skipped.
            self.lots[code] = deque(sorted(self.lots[code],key=lambda lot:lot.entry_session))
            self.factors[code] = 1.0
        self.action_credits.append({"event_id":event_id,"instrument":code,"credit_session":credit_session,
                                   "tradable_session":tradable_session,"raw_shares":sum(l.quantity for l in staged),
                                   "source_entry_sessions":[l.entry_session for l in staged]})

    def check_factor(self, code: str, factor: float) -> None:
        require(math.isfinite(factor) and factor > 0, "EXECUTION_FACTOR_REQUIRED")
        if self.quantity(code):
            require(math.isclose(factor, self.factors[code], rel_tol=1e-12, abs_tol=1e-14),
                    "HELD_FACTOR_CHANGE_REQUIRES_CORPORATE_ACTION_LEDGER")

    def fill(self, code: str, direction: int, quantity: int, session: str, factor: float, *, minimum_age: int = 1) -> None:
        require(type(direction) is int and direction in (0, 1) and type(quantity) is int and quantity > 0,
                "ACTUAL_RAW_FILL")
        require(session in self.offsets, "FILL_SESSION")
        self.check_factor(code, factor)
        queue = self.lots.setdefault(code, deque())
        if direction == 1:
            require(quantity % 100 == 0, "BUY_RAW_LOT")
            queue.append(RawLot(session, quantity))
            self.factors[code] = factor
        else:
            require(quantity <= self.sellable(code, session, minimum_age), "T_PLUS_ONE_OR_OVERSELL")
            remaining = quantity
            for lot in queue:
                if not remaining:
                    break
                if not self.lot_sellable(lot, session, minimum_age):
                    continue
                used = min(remaining, lot.quantity)
                self.closed.append({"instrument": code, "entry_session": lot.entry_session,
                                    "exit_session": session, "raw_shares": used,
                                    "sessions": self.offsets[session] - self.offsets[lot.entry_session]})
                if lot.action_event_id is not None:
                    self.closed[-1].update(action_event_id=lot.action_event_id,
                                           tradable_session=lot.tradable_session)
                lot.quantity -= used
                remaining -= used
            self.lots[code] = deque(lot for lot in queue if lot.quantity)
            queue = self.lots[code]
            if not queue:
                self.factors.pop(code, None)

    def terminal(self, session: str) -> list[dict[str, Any]]:
        return [{"instrument": code, "entry_session": lot.entry_session, "raw_shares": lot.quantity,
                 "observed_sessions": self.offsets[session] - self.offsets[lot.entry_session],
                 "right_censored": True,
                 **({"action_event_id":lot.action_event_id,"tradable_session":lot.tradable_session}
                    if lot.action_event_id is not None else {})}
                for code in sorted(self.lots) for lot in self.lots[code]]

    def final_cash_cancellation(self, event_id: str, code: str, session: str, expected_raw_shares: int) -> None:
        require(session in self.offsets and self.quantity(code) == expected_raw_shares > 0,
                "DELISTING_FIFO_QUANTITY")
        for lot in self.lots[code]:
            self.closed.append({"instrument":code,"entry_session":lot.entry_session,"exit_session":session,
                "raw_shares":lot.quantity,"sessions":self.offsets[session]-self.offsets[lot.entry_session],
                "exit_reason":"FINAL_CASH_CANCELLATION_NOT_EXCHANGE_SALE","event_id":event_id})
        self.lots[code].clear()
        self.factors.pop(code,None)


def personal_order(*, order_id: str, code: str, raw_shares: int, prior_factor: float,
                   direction: int, start: Any, end: Any, cash_budget: float,
                   max_raw_buy_price: float) -> Any:
    require(type(raw_shares) is int and raw_shares > 0 and direction in (0, 1), "ORDER_RAW_QUANTITY")
    require(type(direction) is int and mainboard_code(code), "MAINBOARD_ORDER_REQUIRED")
    require(type(order_id) is str and bool(order_id.strip()), "ORDER_ID")
    require(math.isfinite(cash_budget) and cash_budget >= 0
            and math.isfinite(max_raw_buy_price) and max_raw_buy_price >= 0, "ORDER_BUDGET")
    require(direction == 0 or raw_shares % 100 == 0, "ORDER_BUY_LOT")
    require(math.isfinite(prior_factor) and prior_factor > 0, "ORDER_PRIOR_FACTOR")
    native = import_module("qlib.backtest.decision")
    order = native.Order(stock_id=code, amount=raw_shares / prior_factor, direction=direction,
                         start_time=start, end_time=end)
    order.personal_id = order_id
    order.personal_raw_shares = raw_shares
    order.personal_cash_budget = cash_budget
    order.personal_max_raw_buy_price = max_raw_buy_price
    return order


def build_exchange_class(contract: PersonalContract) -> type:
    """Validate the complete native source closure before creating an adapter."""
    contract.__post_init__()
    require(native_source_fingerprint() == contract.native_source_sha256, "NATIVE_SOURCE_PIN_MISMATCH")
    Base = import_module("qlib.backtest.exchange").Exchange

    class PersonalExchange(Base):
        def __init__(self, *, ledger: FifoLedger, risk_state: RiskState, raw_price_view: Any = None,
                     regulatory_guard: Any = None, **kwargs: Any) -> None:
            require(kwargs.get("impact_cost") == 0 and kwargs.get("trade_unit") == 100 and
                    kwargs.get("deal_price") == "open" and kwargs.get("freq") == "day",
                    "FIXED_NATIVE_EXECUTION_BOUNDARY")
            require(risk_state.policy == contract.risk, "RISK_CONTRACT_MISMATCH")
            self.personal_contract = contract
            if raw_price_view is not None:
                from .raw_price_precision import OriginalRawPriceView
                require(type(raw_price_view) is OriginalRawPriceView, 'SOURCE_RAW_PRICE_VIEW_TYPE')
            self.raw_price_view = raw_price_view
            if regulatory_guard is not None:
                from .regulatory_risk import RegulatoryGuard
                require(type(regulatory_guard) is RegulatoryGuard, "REGULATORY_GUARD_TYPE")
            self.regulatory_guard = regulatory_guard
            self.ledger = ledger
            self.risk_state = risk_state
            self.reservations: dict[str, str] = {}
            self.events: list[dict[str, Any]] = []
            self.session: str | None = None
            self.opening_cash = Decimal(0)
            self.buy_cash_used = Decimal(0)
            self.risk_context: dict[str, Any] | None = None
            self.risk_context_id: str | None = None
            self.actual_buy_values: dict[str, float] = {}
            super().__init__(**kwargs)

        def reserve_buy(self, order_id: str, code: str) -> bool:
            require(type(order_id) is str and bool(order_id), "ORDER_ID")
            require(order_id not in self.reservations or self.reservations[order_id] == code,
                    "RESERVATION_ID_REUSED")
            if (getattr(self,"settlement_bridge",None) is not None and
                    code in self.settlement_bridge.converted_names):
                return False
            pending = set() if getattr(self,"action_bridge",None) is None else self.action_bridge.book.pending_entitlement_names(self.session)
            names = self.ledger.names() | pending | set(self.reservations.values()) | {code}
            if len(names) > contract.max_positive_positions:
                return False
            self.reservations[order_id] = code
            return True

        def cancel_buy(self, order_id: str) -> None:
            self.reservations.pop(order_id, None)

        def assert_native_position(self, position: Any, session: str) -> None:
            from pandas import Timestamp

            names = {code for code in position.get_stock_list() if float(position.get_stock_amount(code)) > 0}
            require(names == self.ledger.names(), "NATIVE_RAW_LEDGER_NAMES")
            for code in names:
                factor = float(self.get_factor(code, Timestamp(session), Timestamp(session)))
                if math.isfinite(factor) and factor > 0:
                    self.ledger.check_factor(code, factor)
                else:
                    # Only reconcile unchanged quantities here. The strict daily
                    # valuation will refuse the missing mark; no price/factor is
                    # inserted into quotes and no accepted NAV is manufactured.
                    factor = self.ledger.factors[code]
                require(integer_raw_shares(float(position.get_stock_amount(code)), factor) == self.ledger.quantity(code),
                        "NATIVE_RAW_LEDGER_QUANTITY")
            pending = set() if getattr(self,"action_bridge",None) is None else self.action_bridge.book.pending_entitlement_names(session)
            require(len(names | pending | set(self.reservations.values())) <= 5, "FIVE_NAME_INVARIANT")
            require(math.isfinite(float(position.get_cash())) and float(position.get_cash()) >= 0,
                    "INTERMEDIATE_CASH_NONNEGATIVE")

        def begin_session(self, session: str, position: Any) -> None:
            require(session in self.ledger.offsets, "EXECUTION_SESSION")
            self.assert_native_position(position, session)
            if self.session == session:
                return  # A second call cannot release actual same-day sell proceeds.
            require(self.session is None or session > self.session, "SESSION_MUST_ADVANCE")
            self.session = session
            self.opening_cash = Decimal(str(float(position.get_cash())))
            self.opening_bonus_values = dict(getattr(position,"bonus_receivable_values",lambda:{})())
            self.opening_dividend_receivable = float(getattr(position,"dividend_receivable_cny",0))
            self.opening_settlement_receivable = float(getattr(position,"settlement_receivable_cny",0))
            self.buy_cash_used = Decimal(0)
            self.risk_context = None
            self.risk_context_id = None
            self.actual_buy_values = {}

        def configure_buy_limits(self, *, prior_nav: float, prior_held_values: dict[str, float],
                                 theme_labels: dict[str, tuple[str, ...]],
                                 bonus_receivable_values: dict[str,float] | None = None,
                                 dividend_receivable_cny: float = 0.0,settlement_receivable_cny: float = 0.0) -> None:
            """Freeze one prior-information envelope; sells cannot replenish it."""
            labels = {code: tuple(sorted(set(values))) for code, values in theme_labels.items()}
            bonus = bonus_receivable_values or {}
            require(bonus == self.opening_bonus_values and dividend_receivable_cny == self.opening_dividend_receivable and
                    settlement_receivable_cny == self.opening_settlement_receivable and
                    math.isfinite(settlement_receivable_cny) and settlement_receivable_cny >= 0 and
                    math.isfinite(dividend_receivable_cny) and dividend_receivable_cny >= 0 and
                    all(math.isfinite(value) and value > 0 for value in bonus.values()),"PRIOR_RECEIVABLE_VALUES_REQUIRED")
            combined_values = {code:prior_held_values.get(code,0)+bonus.get(code,0) for code in set(prior_held_values)|set(bonus)}
            context = {"nav": prior_nav, "held_values": combined_values, "themes": labels,
                       "dividend_receivable_cny":dividend_receivable_cny,"settlement_receivable_cny":settlement_receivable_cny}
            identity = digest(context)
            if self.risk_context_id is not None:
                require(identity == self.risk_context_id, "INTRADAY_RISK_BUDGET_RESET_FORBIDDEN")
                return
            require(self.session is not None and math.isfinite(prior_nav) and prior_nav > 0,
                    "PRIOR_NAV_REQUIRED")
            require(set(prior_held_values) == self.ledger.names() and
                    all(math.isfinite(value) and value > 0 for value in prior_held_values.values()),
                    "PRIOR_HELD_VALUES_REQUIRED")
            require(math.isclose(prior_nav, float(self.opening_cash) + math.fsum(combined_values.values()) +
                                 dividend_receivable_cny + settlement_receivable_cny,
                                 rel_tol=1e-12, abs_tol=1e-6), "PRIOR_NAV_RECONCILIATION")
            require(set(combined_values) <= set(labels) and
                    all(values and all(type(value) is str and bool(value) for value in values)
                        for values in labels.values()), "RISK_THEME_EVIDENCE_REQUIRED")
            self.risk_context, self.risk_context_id = context, identity

        def _actual_buy_risk_room(self, code: str) -> float:
            context = self.risk_context
            require(context is not None and code in context["themes"], "FROZEN_BUY_RISK_CONTEXT_REQUIRED")
            nav, held, labels = context["nav"], context["held_values"], context["themes"]
            gross = (nav * float(Decimal(contract.risk.gross_equity_cap)) - math.fsum(held.values())
                     - math.fsum(self.actual_buy_values.values()))
            single = (nav * float(Decimal(contract.risk.single_stock_cap)) - held.get(code, 0.0)
                      - self.actual_buy_values.get(code, 0.0))
            theme_rooms = []
            for label in labels[code]:
                previous = math.fsum(value for symbol, value in held.items() if label in labels[symbol])
                added = math.fsum(value for symbol, value in self.actual_buy_values.items() if label in labels[symbol])
                theme_rooms.append(nav * float(Decimal(contract.risk.correlated_theme_cap)) - previous - added)
            return max(min(gross, single, *theme_rooms), 0.0)

        def _zero(self, order: Any, reason: str, price: float) -> tuple[float, float, float]:
            order.deal_amount = 0.0
            order.personal_rejection = reason
            return price, 0.0, 0.0

        def get_close(self, stock_id: str, start_time: Any, end_time: Any, method: str = 'ts_data_last') -> Any:
            native = super().get_close(stock_id, start_time, end_time, method)
            if self.raw_price_view is None:
                return native
            require(method == 'ts_data_last', 'SOURCE_RAW_PRICE_SCALAR_CLOSE_REQUIRED')
            return self.raw_price_view.restore(stock_id, start_time, end_time, '$close', native)

        def _calc_trade_info_by_order(self, order: Any, position: Any,
                                      dealt_order_amount: dict) -> tuple[float, float, float]:
            require(position is not None and str(order.start_time.date()) == self.session, "SESSION_CASH_SNAPSHOT_REQUIRED")
            if order.direction == 1 and self.regulatory_guard is not None:
                check = self.regulatory_guard.check(order.stock_id, self.session, "NATIVE_FILL")
                if check["blocked"]:
                    return self._zero(order, "REGULATORY_RISK_NEW_BUY", math.nan)
            price = float(self.get_deal_price(order.stock_id, order.start_time, order.end_time, order.direction))
            actual_open = float(self.get_quote_info(order.stock_id, order.start_time, order.end_time, "$open"))
            require(math.isfinite(actual_open) and actual_open > 0 and price == actual_open,
                    "OPEN_UNAVAILABLE_NO_CLOSE_FALLBACK")
            factor = float(self.get_factor(order.stock_id, order.start_time, order.end_time))
            if self.raw_price_view is not None:
                require(factor == 1.0, 'SOURCE_RAW_PRICE_RAW_FACTOR_ONE')
                price = self.raw_price_view.restore(order.stock_id, order.start_time, order.end_time, '$open', price)
            self.ledger.check_factor(order.stock_id, factor)
            order.factor = factor
            # The explicit RAW intention survives a changed execution factor for
            # a new name. Held factor changes are rejected by begin_session.
            order.amount = order.personal_raw_shares / factor
            order.deal_amount = order.amount
            self._clip_amount_by_volume(order, dealt_order_amount)
            raw_capacity = max(0, math.floor(order.deal_amount * factor))
            raw_limit = min(order.personal_raw_shares, raw_capacity)
            if order.direction == 1:
                if not self.risk_state.accepts_new_risk:
                    return self._zero(order, "HALTED_OR_STOP_NEW", price)
                if price / factor > order.personal_max_raw_buy_price:
                    return self._zero(order, "EXECUTION_GAP_ABOVE_PREDECLARED_PRICE", price)
                remaining = max(self.opening_cash - self.buy_cash_used, Decimal(0))
                cash = min(float(position.get_cash()), float(remaining), order.personal_cash_budget,
                           self._actual_buy_risk_room(order.stock_id))
                raw_fill = (self.raw_price_view.affordable(order.stock_id,order.start_time,raw_limit=raw_limit,
                    cash_limit=cash,fees=contract.fees,fee_session=self.session) if self.raw_price_view is not None else
                    affordable_raw_shares(raw_limit=raw_limit,factor=factor,normalized_price=price,
                        cash_limit=cash,fees=contract.fees,session=self.session))
            else:
                held = self.ledger.quantity(order.stock_id)
                raw_fill = min(raw_limit, self.ledger.sellable(order.stock_id, self.session,
                    getattr(order,"personal_minimum_age",1)))
                if raw_fill != held:
                    raw_fill = raw_fill // 100 * 100
            if raw_fill == 0:
                return self._zero(order, "CASH_LOT_CAPACITY_OR_T_PLUS_ONE", price)
            order.deal_amount = raw_fill / factor
            value = (float(self.raw_price_view.notional(order.stock_id, order.start_time, raw_fill))
                     if self.raw_price_view is not None else order.deal_amount * price)
            fee = float(contract.fees.calculate(str(value), int(order.direction), self.session)["total"])
            if order.direction == 0 and float(position.get_cash()) + value - fee < 0:
                return self._zero(order, "SELL_FEE_EXCEEDS_CASH_AND_PROCEEDS", price)
            require(order.deal_amount <= raw_capacity / factor, "NATIVE_CAPACITY_OVERRUN")
            # Check the actual proposed fill after native tradability, RAW lots,
            # cash and risk clipping, before Base Exchange mutates the account.
            # This does not re-rank or substitute the prior signal's candidates.
            if order.direction == 1 and getattr(self,'source_audit',None) is not None:
                self.source_audit.before_buy(self.session,order.stock_id,order.personal_id,raw_fill)
            return price, value, fee

        def deal_order(self, order: Any, trade_account: Any = None, position: Any = None,
                       dealt_order_amount: dict | None = None) -> tuple[float, float, float]:
            require(hasattr(order, "personal_id") and hasattr(order, "personal_raw_shares"), "PERSONAL_RAW_ORDER_REQUIRED")
            require(mainboard_code(order.stock_id), "MAINBOARD_ORDER_REQUIRED")
            current = trade_account.current_position if trade_account is not None else position
            require(current is not None and not (trade_account is not None and position is not None), "ONE_NATIVE_ACCOUNT_REQUIRED")
            require(self.session == str(order.start_time.date()), "SESSION_CASH_SNAPSHOT_REQUIRED")
            self.assert_native_position(current, self.session)
            order.personal_rejection = None
            requested_amount = float(order.amount)
            regulatory_check = (self.regulatory_guard.check(order.stock_id, self.session, "DIRECT_BUY")
                                if order.direction == 1 and self.regulatory_guard is not None else None)
            regulatory_block = regulatory_check is not None and regulatory_check["blocked"]
            blocked = order.direction == 1 and not regulatory_block and not self.reserve_buy(order.personal_id, order.stock_id)
            cancelled = (getattr(self,"settlement_bridge",None) is not None and
                         order.stock_id in self.settlement_bridge.converted_names)
            try:
                if regulatory_block or blocked or cancelled:
                    order.deal_amount = 0.0
                    order.personal_rejection = ("REGULATORY_RISK_NEW_BUY" if regulatory_block else
                        "FINAL_CASH_CANCELLED_SECURITY" if cancelled else "MAX_FIVE_HELD_OR_RESERVED_NAMES")
                    result = (0.0, 0.0, math.nan)
                else:
                    result = super().deal_order(order, trade_account=trade_account, position=position,
                                                dealt_order_amount=dealt_order_amount if dealt_order_amount is not None else defaultdict(float))
                value, fee, price = (float(item) for item in result)
                raw_fill = integer_raw_shares(float(order.deal_amount), float(order.factor)) if value > 0 else 0
                if raw_fill:
                    self.ledger.fill(order.stock_id, int(order.direction), raw_fill, self.session, float(order.factor),
                                     minimum_age=getattr(order,"personal_minimum_age",1))
                    if order.direction == 1:
                        self.buy_cash_used += Decimal(str(value)) + Decimal(str(fee))
                        self.actual_buy_values[order.stock_id] = self.actual_buy_values.get(order.stock_id, 0.0) + value
                require(value > 0 or fee == 0, "ZERO_FILL_ZERO_FEE")
                self.events.append({"session": self.session, "order_id": order.personal_id,
                                    "instrument": order.stock_id, "direction": int(order.direction),
                                    "requested_amount": max(requested_amount, float(order.deal_amount)),
                                    "requested_raw_shares": order.personal_raw_shares,
                                    "deal_amount": float(order.deal_amount), "raw_shares": raw_fill,
                                    "trade_value": value, "fee": fee,
                                    "fee_components": {key: str(amount) for key, amount in contract.fees.calculate(str(value), int(order.direction), self.session).items()},
                                    "price": price if math.isfinite(price) else None,
                                    "factor": float(order.factor) if order.factor is not None else None,
                                    "rejection": order.personal_rejection or ("NATIVE_TRADABILITY_BLOCK" if value == 0 else None),
                                    "cash_after": float(current.get_cash()),
                                    "exit_reason":getattr(order,"personal_exit_reason",None),
                                    "minimum_holding_age":getattr(order,"personal_minimum_age",None),
                                    "positive_positions_after": len(self.ledger.names())})
                if regulatory_check is not None:
                    self.events[-1]["regulatory_check"] = regulatory_check
                return value, fee, price
            finally:
                if order.direction == 1:
                    self.cancel_buy(order.personal_id)
                self.assert_native_position(current, self.session)

    return PersonalExchange
