"""Controlled RAW Position transition checks; not an economic run dispatcher.

Qlib continues to own Position/order/account behavior. This adapter adds explicit
corporate-action credits and an isolated dividend receivable, never fake orders.
Cash/bonus rights integrate with the continuous native Account and optional RAW
FIFO. Source/tax certification and economic admission remain separately gated.
"""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP
import math
from typing import Any

from qlib.backtest.position import Position

from .contract import digest
from .corporate_actions import EntitlementBook
from .exchange import FifoLedger, integer_raw_shares, native_source_fingerprint
from .fees import require
from .account_scope import require_flat_initial_state,require_scoped_session


class NativeRawPosition(Position):
    """Unpaid dividends contribute to NAV but never to get_cash/buying power."""

    def __init__(self, cash: float = 0, position_dict: dict | None = None):
        self.dividend_receivable_cny = Decimal("0.00")
        self.settlement_receivable_cny = Decimal("0.00")
        self.bonus_receivable_shares: dict[str,int] = {}
        self.bonus_receivable_prices: dict[str,float] = {}
        super().__init__(cash=cash, position_dict={} if position_dict is None else position_dict)

    def calculate_value(self) -> float:
        return (super().calculate_value() + float(self.dividend_receivable_cny) + float(self.settlement_receivable_cny)
                + sum(self.bonus_receivable_values().values()))

    def bonus_receivable_values(self) -> dict[str,float]:
        return {code:qty*self.bonus_receivable_prices[code] for code,qty in self.bonus_receivable_shares.items()}


class NativeActionBridge:
    """Validate first, then apply a source-pinned action to one real Position.

    Record/ex sessions must be consecutive. With a RAW FIFO, exact record-lot
    rights can credit after disposal, remain locked until their trading date,
    and preserve source-lot ages. Missing fractional allotments are rejected.
    """

    def __init__(self, position: NativeRawPosition, book: EntitlementBook,
                 native_sources: dict[str, str], *, quote_basis: str, ledger: FifoLedger | None = None):
        require(type(position) is NativeRawPosition and
                quote_basis == "RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES", "ACTION_NATIVE_RAW_POSITION")
        require(native_source_fingerprint() == native_sources, "ACTION_NATIVE_SOURCE_PIN")
        require_flat_initial_state(book.evidence,position,ledger)
        if getattr(book.evidence,"account_scope",None) is not None:
            require(not book.opened and not book.entitlements and not book.credited,"ACCOUNT_SCOPE_NEW_ENTITLEMENT_BOOK_REQUIRED")
            require(book.sessions == list(ledger.offsets),"ACCOUNT_SCOPE_BOOK_CALENDAR_BINDING")
        bonuses = [e for e in book.evidence.events if e.action_type == "BONUS_SHARES"]
        for event in bonuses:
            require(not any(other.instrument == event.instrument and other.event_id != event.event_id and
                            event.ex_session < other.ex_session <= event.credit_session for other in book.evidence.events),
                    "ACTION_NATIVE_OVERLAPPING_BONUS_RIGHTS_UNSUPPORTED")
        self.position, self.book = position, book
        self.ledger = ledger
        self.record_lots: dict[str,list[Any]] = {}
        self.receipts: list[dict[str, Any]] = []
        self.bonus_mark_receipts: dict[str,dict[str,Any]] = {}

    def holdings(self) -> dict[str, int]:
        return {code: integer_raw_shares(float(self.position.get_stock_amount(code)), 1.0)
                for code in self.position.get_stock_list() if self.position.get_stock_amount(code) > 0}

    def begin_session(self, session: str) -> dict[str, Any]:
        position, original = self.position, self.book
        require_scoped_session(original.evidence,session,first=not self.receipts)
        staged = deepcopy(original)
        staged_ledger = deepcopy(self.ledger)
        before = self.holdings()
        require(len(before) <= 5 and math.isfinite(float(position.get_cash())) and position.get_cash() >= 0,
                "ACTION_NATIVE_POSITION_INVARIANTS")
        credit = staged.begin_session(session)
        before_cash = Decimal(str(position.get_cash()))
        exact_cash = before_cash + Decimal(credit["cash_credit_cny"])
        cash = float(exact_cash)
        after = dict(before)
        prices = {code: float(position.get_stock_price(code)) for code in before}
        previous_claim_prices = dict(position.bonus_receivable_prices)
        ex_groups: dict[str,list[Any]] = {}
        for event in original.evidence.events:
            if event.ex_session != session:
                continue
            require(original.sessions.index(event.ex_session) == original.sessions.index(event.record_session) + 1,
                    "ACTION_NATIVE_NONCONSECUTIVE_EX_DATE_UNSUPPORTED")
            qty = staged.entitlements[event.event_id]
            ex_groups.setdefault(event.instrument,[]).append(event)
            if event.action_type == "BONUS_SHARES":
                require((staged_ledger is not None or event.credit_session == session) and
                        before.get(event.instrument, 0) == qty,
                        "ACTION_NATIVE_BONUS_LOT_OR_DELAYED_CREDIT_UNSUPPORTED")
        applied_references=[]
        for code,events in ex_groups.items():
            require(len({staged.entitlements[e.event_id] for e in events}) == 1,
                    "ACTION_NATIVE_DISTRIBUTION_RECORD_QUANTITY")
            if code not in prices:
                continue
            gross = sum((Decimal(e.gross_cash_per_raw_share) for e in events if e.action_type == "CASH_DIVIDEND"),Decimal(0))
            bonus = next((e for e in events if e.action_type == "BONUS_SHARES"),None)
            reference = Decimal(str(prices[code]))-gross
            if bonus is not None:
                reference = reference*bonus.share_multiplier_denominator/bonus.share_multiplier_numerator
            explicit=next((item for item in original.evidence.references
                           if set(item["event_ids"]) == {event.event_id for event in events}),None)
            if explicit is not None:
                reference=((Decimal(str(prices[code]))-Decimal(explicit["cash_per_total_issued_share"]))/
                           Decimal(explicit["share_multiplier"])).quantize(Decimal(".01"),rounding=ROUND_HALF_UP)
                applied_references.append(explicit["reference_id"])
            prices[code] = float(reference)
        for code, amount in credit["raw_share_credits"].items():
            if amount:
                require(code in before or staged_ledger is not None and code in previous_claim_prices,
                        "ACTION_NATIVE_BONUS_POSITION_RECREATION_UNSUPPORTED")
                after[code] = after.get(code,0)+amount
                if code not in prices:
                    prices[code] = previous_claim_prices[code]
        if staged_ledger is not None:
            require(before == {c:staged_ledger.quantity(c) for c in staged_ledger.names()},"ACTION_NATIVE_FIFO_BEFORE")
            for event in original.evidence.events:
                if event.action_type == "BONUS_SHARES" and event.credit_session == session:
                    require(event.event_id in self.record_lots,"ACTION_NATIVE_RECORD_LOTS_REQUIRED")
                    staged_ledger.credit_bonus(event_id=event.event_id,code=event.instrument,
                        record_lots=self.record_lots[event.event_id],numerator=event.share_multiplier_numerator,
                        denominator=event.share_multiplier_denominator,credit_session=session,
                        tradable_session=event.tradable_session)
            require(after == {c:staged_ledger.quantity(c) for c in staged_ledger.names()},"ACTION_NATIVE_FIFO_AFTER")
        bonus_claims = staged.uncredited_bonus_claims(session)
        claim_prices = {code:prices.get(code,previous_claim_prices.get(code)) for code in bonus_claims}
        require(len(set(after) | staged.pending_entitlement_names(session)) <= 5 and
                all(value is not None and math.isfinite(value) and value > 0 for value in claim_prices.values()),
                "ACTION_NATIVE_BONUS_CLAIM_MARK_OR_NAMES")
        require(len(after) <= 5 and all(math.isfinite(p) and p > 0 for p in prices.values()),
                "ACTION_NATIVE_REFERENCE_MARK")
        claims = staged.unpaid_cash_claims(session)
        receivable = Decimal(claims["net_receivable_cny"])
        require(math.isfinite(cash) and cash >= 0 and receivable >= 0 and math.isfinite(float(receivable)),
                "ACTION_NATIVE_FINITE_CASH_AND_RECEIVABLE")
        check = staged.reconcile_credit(session, before_cash=str(before_cash), after_cash=str(exact_cash),
                                        before_holdings=before, after_holdings=after)
        # Direct controlled action mutation is separate from order execution;
        # prices below are explicitly derived reference marks, not vendor quotes.
        for code, qty in after.items():
            if code not in position.position:
                position._init_stock(code,qty,prices[code])
            else:
                position.position[code]["amount"] = qty
            position.update_stock_price(code, prices[code])
        position.position["cash"] = cash
        position.dividend_receivable_cny = receivable
        position.bonus_receivable_shares,position.bonus_receivable_prices = bonus_claims,claim_prices
        position.position["now_account_value"] = position.calculate_value()
        self.book = staged
        if staged_ledger is not None:
            self.ledger.lots,self.ledger.factors = staged_ledger.lots,staged_ledger.factors
            self.ledger.action_credits = staged_ledger.action_credits
        result = {"schema_version": "qtrade.personal-native-action-transition.v1", "session": session,
                  "before_raw_holdings": before, "after_raw_holdings": after, "cash_after_cny": cash,
                  "dividend_receivable_cny": str(receivable), "native_nav_cny": position.calculate_value(),
                  "bonus_receivable_shares":bonus_claims,"bonus_receivable_reference_prices":claim_prices,
                  "locked_bonus_shares":staged.locked_bonus_shares(session),
                  "buying_power_excludes_dividend_receivable": True, "derived_action_reference_marks": prices,
                  "source_reference_ids":sorted(applied_references),
                  "vendor_quote_mutated": False, "fake_order_created": False, "credit_check_id": check["check_id"],
                  "native_position_transition_implemented": True,
                  "bonus_share_fifo_account_integration_implemented":self.ledger is not None,
                  "personal_economic_admission": False}
        result["transition_id"] = digest(result)
        self.receipts.append(result)
        return result

    def record_close(self, session: str) -> None:
        staged = deepcopy(self.book)
        staged.record_close(session, self.holdings())
        record_lots = deepcopy(self.record_lots)
        if self.ledger is not None:
            for event in self.book.evidence.events:
                if event.action_type == "BONUS_SHARES" and event.record_session == session:
                    lots = deepcopy(list(self.ledger.lots.get(event.instrument,())))
                    require(sum(l.quantity for l in lots) == staged.entitlements[event.event_id],
                            "ACTION_NATIVE_RECORD_LOTS_QUANTITY")
                    record_lots[event.event_id] = lots
        self.book,self.record_lots = staged,record_lots

    def mark_bonus_receivables(self, session: str, quotes: Any, instant: Any) -> None:
        prices = {}
        for code in self.position.bonus_receivable_shares:
            price = float(quotes.loc[(code,instant),"$close"])
            require(math.isfinite(price) and price > 0, "ACTION_BONUS_RECEIVABLE_OBSERVED_MARK_REQUIRED")
            prices[code] = price
        self.position.bonus_receivable_prices = prices
        self.bonus_mark_receipts[session] = {"observed_close_prices":dict(prices),"vendor_quote_modified":False}


def audit_cash_action_accounting(report: Any, positions: list[dict[str, Any]], orders: list[dict[str, Any]],
                                 bridge: NativeActionBridge | None, initial_cash: float, *,
                                 settlement_bridge: Any = None) -> dict[str, Any]:
    """Independent trade cash/shares, action cash/receivable and native NAV proof.

    No synthetic trade or price is added to the original native report. Dividend
    tax in the declared scenario reduces asset value; native trading-cost fields
    remain brokerage costs rather than being rewritten to hide that distinction.
    """
    from qtrade.research.factor_strategy_backtest import validate_portfolio_report

    days = [str(d.date()) for d in report.index]
    validate_portfolio_report(report,days)
    require([p["session"] for p in positions] == days and
            (bridge is None or days == [r["session"] for r in bridge.receipts]) and
            (settlement_bridge is None or days == [r["session"] for r in settlement_bridge.receipts]),"ACTION_ACCOUNTING_CALENDAR")
    previous_cash = previous_nav = initial_cash
    previous_holdings: dict[str, float] = {}
    recorded: dict[str, int] = {}
    audit_lots: dict[str,list[dict[str,Any]]] = {}
    recorded_lots: dict[str,list[dict[str,Any]]] = {}
    rows = []
    compound_groups_checked = 0
    source_references_checked = 0
    events = () if bridge is None else bridge.book.evidence.events
    if bridge is not None:
        bridge.book.evidence.verify_unchanged()
    settled_entitlements: dict[str,Decimal] = {}
    total_settlement_credits = Decimal("0.00")
    if settlement_bridge is not None:
        settlement_bridge.evidence.verify_unchanged()
    def net_cash(event: Any) -> Decimal:
        require(event.event_id in recorded, "ACTION_ACCOUNTING_MISSING_RECORD")
        qty = Decimal(recorded[event.event_id])
        fen = lambda value: value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return fen(qty*Decimal(event.gross_cash_per_raw_share)) - fen(qty*Decimal(event.tax_per_raw_share_scenario))

    for offset,(instant,snapshot) in enumerate(zip(report.index,positions,strict=True)):
        session = str(instant.date())
        previous_after_settlement = dict(previous_holdings)
        expected_settlement_credit = Decimal("0.00")
        expected_settlement_receivable = Decimal("0.00")
        if settlement_bridge is not None:
            settlement_events = settlement_bridge.evidence.events
            conversion_rows = []
            for event in settlement_events:
                if event.conversion_session == session:
                    quantity = int(previous_after_settlement.pop(event.instrument,0))
                    value = (Decimal(quantity)*Decimal(event.final_net_cash_per_raw_share)).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)
                    settled_entitlements[event.event_id] = value
                    audit_lots.pop(event.instrument,None)
                    conversion_rows.append({"event_id":event.event_id,"instrument":event.instrument,"raw_shares":quantity,
                        "net_cash_cny":str(value),"conversion_session":session,"cash_credit_session":event.cash_credit_session})
                if event.cash_credit_session == session:
                    require(event.event_id in settled_entitlements,"SETTLEMENT_ACCOUNTING_PAYMENT_WITHOUT_RIGHTS")
                    expected_settlement_credit += settled_entitlements[event.event_id]
                if event.event_id in settled_entitlements and session < event.cash_credit_session:
                    expected_settlement_receivable += settled_entitlements[event.event_id]
            transition = settlement_bridge.receipts[offset]
            require(transition["before_raw_holdings"] == previous_holdings and
                    transition["after_raw_holdings"] == previous_after_settlement and transition["conversions"] == conversion_rows and
                    Decimal(transition["cash_credit_cny"]) == expected_settlement_credit and
                    Decimal(transition["settlement_receivable_cny"]) == expected_settlement_receivable and
                    math.isclose(transition["cash_after_cny"],previous_cash+float(expected_settlement_credit),abs_tol=1e-6),
                    "SETTLEMENT_ACCOUNTING_TRANSITION")
            total_settlement_credits += expected_settlement_credit
        action = None if bridge is None else bridge.receipts[offset]
        credit = {"cash_credit_cny":"0.00","raw_share_credits":{}} if bridge is None else next(
            c for c in bridge.book.credits if c["session"] == session)
        expected_credit = sum((net_cash(e) for e in events if e.action_type == "CASH_DIVIDEND" and
                               e.credit_session == session),Decimal("0.00"))
        expected_receivable = sum((net_cash(e) for e in events
                                   if e.action_type == "CASH_DIVIDEND" and
                                   e.ex_session <= session < e.credit_session),Decimal("0.00"))
        share_credits: dict[str,int] = {}
        pending_bonus: dict[str,int] = {}
        for event in events:
            if event.action_type != "BONUS_SHARES" or event.ex_session > session:
                continue
            require(event.event_id in recorded,"ACTION_ACCOUNTING_MISSING_RECORD")
            amount,fraction = divmod(recorded[event.event_id]*(event.share_multiplier_numerator-event.share_multiplier_denominator),
                                    event.share_multiplier_denominator)
            require(not fraction,"ACTION_ACCOUNTING_FRACTIONAL_BONUS")
            if amount and session < event.credit_session:
                pending_bonus[event.instrument] = pending_bonus.get(event.instrument,0)+amount
            if event.credit_session == session:
                share_credits[event.instrument] = share_credits.get(event.instrument,0)+amount
                for lot in recorded_lots[event.event_id]:
                    delta,remainder = divmod(lot["quantity"]*(event.share_multiplier_numerator-event.share_multiplier_denominator),
                                            event.share_multiplier_denominator)
                    require(not remainder,"ACTION_ACCOUNTING_FRACTIONAL_RECORD_LOT")
                    if delta:
                        audit_lots.setdefault(event.instrument,[]).append({"entry_session":lot["entry_session"],
                            "quantity":delta,"tradable_session":event.tradable_session})
                audit_lots[event.instrument] = sorted(audit_lots.get(event.instrument,[]),key=lambda lot:lot["entry_session"])
        after_actions = dict(previous_after_settlement)
        for code,amount in share_credits.items():
            if amount:
                after_actions[code] = after_actions.get(code,0)+amount
        require(Decimal(credit["cash_credit_cny"]) == expected_credit and
                credit["raw_share_credits"] == share_credits and
                (action is None or action["before_raw_holdings"] == previous_after_settlement and action["after_raw_holdings"] == after_actions and
                action["bonus_receivable_shares"] == pending_bonus and
                math.isclose(action["cash_after_cny"],previous_cash+float(expected_credit+expected_settlement_credit),abs_tol=1e-6) and
                Decimal(action["dividend_receivable_cny"]) == expected_receivable),
                "ACTION_ACCOUNTING_ENTITLEMENT_CREDIT")
        if bridge is not None:
            by_id = {event.event_id:event for event in events}
            for distribution in bridge.book.evidence.distributions:
                pair = [by_id[name] for name in distribution["event_ids"]]
                if pair[0].ex_session != session:
                    continue
                quantities = {recorded[event.event_id] for event in pair}
                require(len(quantities) == 1,"ACTION_ACCOUNTING_COMPOUND_REFERENCE")
                if not next(iter(quantities)):
                    continue
                if any(set(item["event_ids"]) == set(distribution["event_ids"]) for item in bridge.book.evidence.references):
                    compound_groups_checked += 1
                    continue
                dividend = next(event for event in pair if event.action_type == "CASH_DIVIDEND")
                bonus = next(event for event in pair if event.action_type == "BONUS_SHARES")
                code = dividend.instrument
                require(offset > 0 and code in previous_after_settlement,"ACTION_ACCOUNTING_COMPOUND_REFERENCE")
                prior_mark = Decimal(str(positions[offset-1]["close_prices"][code]))
                expected_mark = ((prior_mark-Decimal(dividend.gross_cash_per_raw_share))*
                                 bonus.share_multiplier_denominator/bonus.share_multiplier_numerator)
                actual_mark = action["derived_action_reference_marks"].get(code)
                require(actual_mark is not None and math.isfinite(actual_mark) and
                        math.isclose(actual_mark,float(expected_mark),rel_tol=1e-10,abs_tol=1e-8),
                        "ACTION_ACCOUNTING_COMPOUND_REFERENCE")
                compound_groups_checked += 1
            expected_reference_ids=[]
            for item in bridge.book.evidence.references:
                pair=[by_id[name] for name in item["event_ids"]]
                code=pair[0].instrument
                if pair[0].ex_session != session or code not in previous_after_settlement:
                    continue
                require(offset > 0 and len({recorded[event.event_id] for event in pair}) == 1,
                        "ACTION_ACCOUNTING_SOURCE_REFERENCE")
                before=Decimal(str(positions[offset-1]["close_prices"][code]))
                reference_cash=Decimal(item["cash_per_total_issued_share"])
                reference_shares=Decimal(item["share_multiplier"])
                expected_price=((before-reference_cash)/reference_shares).quantize(Decimal(".01"),rounding=ROUND_HALF_UP)
                observed_price=action["derived_action_reference_marks"].get(code)
                require(observed_price is not None and expected_price > 0 and math.isfinite(observed_price) and
                        math.isclose(observed_price,float(expected_price),rel_tol=1e-10,abs_tol=1e-8),
                        "ACTION_ACCOUNTING_SOURCE_REFERENCE")
                expected_reference_ids.append(item["reference_id"])
                source_references_checked += 1
            require(action["source_reference_ids"] == sorted(expected_reference_ids),"ACTION_ACCOUNTING_SOURCE_REFERENCE")
        cash = previous_cash + float(expected_credit+expected_settlement_credit)
        holdings = after_actions
        fees, turnover = 0.0, 0.0
        for order in (o for o in orders if o["session"] == session):
            amount,value,fee = (float(order[k]) for k in ("deal_amount","trade_value","fee"))
            require(order["direction"] in (0,1) and all(math.isfinite(v) and v >= 0 for v in (amount,value,fee)) and
                    (value == 0 or math.isclose(value,amount*order["price"],rel_tol=1e-9,abs_tol=1e-6)),
                    "ACTION_ACCOUNTING_FILL")
            sign = 1 if order["direction"] == 1 else -1
            code = order["instrument"]
            require(amount == int(amount),"ACTION_ACCOUNTING_RAW_FILL")
            if amount and sign == 1:
                require(int(amount)%100 == 0,"ACTION_ACCOUNTING_RAW_BUY_LOT")
                audit_lots.setdefault(code,[]).append({"entry_session":session,"quantity":int(amount),"tradable_session":None})
            if amount and sign == -1:
                minimum_age = order.get("minimum_holding_age") or 1
                offsets = bridge.ledger.offsets if bridge is not None else settlement_bridge.ledger.offsets
                require(type(minimum_age) is int and minimum_age >= 1,"ACTION_ACCOUNTING_MINIMUM_AGE")
                remaining = int(amount)
                for lot in audit_lots.get(code,[]):
                    if (offsets[session]-offsets[lot["entry_session"]] < minimum_age or
                            lot["tradable_session"] is not None and lot["tradable_session"] > session):
                        continue
                    used = min(lot["quantity"],remaining)
                    lot["quantity"] -= used
                    remaining -= used
                require(remaining == 0,"ACTION_ACCOUNTING_LOCKED_SHARES_OR_T1_OVERSELL")
                audit_lots[code] = [lot for lot in audit_lots.get(code,[]) if lot["quantity"]]
            holdings[code] = holdings.get(code,0.0)+sign*amount
            cash -= sign*value+fee
            require(all(q >= -1e-6 for q in holdings.values()) and
                    math.isclose(cash,order["cash_after"],rel_tol=1e-10,abs_tol=1e-6),
                    "ACTION_ACCOUNTING_ORDER_CASH_OR_OVERSELL")
            fees += fee
            turnover += value
        holdings = {c:q for c,q in holdings.items() if q > 1e-6}
        require(set(holdings) == set(snapshot["holdings"]) and all(
            math.isclose(q,snapshot["holdings"][c],rel_tol=1e-10,abs_tol=1e-6) for c,q in holdings.items()),
            "ACTION_ACCOUNTING_SHARES")
        require(math.isfinite(cash) and cash >= -1e-6 and
                math.isclose(cash,snapshot["cash"],rel_tol=1e-10,abs_tol=1e-6), "ACTION_ACCOUNTING_CASH")
        prices = snapshot["close_prices"]
        require(set(prices) == set(holdings) and all(math.isfinite(p) and p > 0 for p in prices.values()),
                "ACTION_ACCOUNTING_PRICES")
        market = math.fsum(holdings[c]*prices[c] for c in holdings)
        receivable = float(snapshot["dividend_receivable_cny"])
        require(math.isclose(receivable,float(expected_receivable),rel_tol=1e-10,abs_tol=1e-6),
                "ACTION_ACCOUNTING_RECEIVABLE")
        require(snapshot["bonus_receivable_shares"] == pending_bonus and
                len(set(holdings)|set(pending_bonus)) <= 5,"ACTION_ACCOUNTING_BONUS_CLAIM_SHARES_OR_NAMES")
        bonus_prices = snapshot["bonus_receivable_prices"]
        require(set(bonus_prices) == set(pending_bonus) and all(math.isfinite(p) and p > 0 for p in bonus_prices.values()) and
                (bridge is None and not bonus_prices or
                 bridge is not None and bonus_prices == bridge.bonus_mark_receipts[session]["observed_close_prices"]),
                "ACTION_ACCOUNTING_BONUS_MARKS")
        bonus_value = math.fsum(qty*bonus_prices[code] for code,qty in pending_bonus.items())
        require(math.isclose(bonus_value,snapshot["bonus_receivable_value_cny"],rel_tol=1e-10,abs_tol=1e-6),
                "ACTION_ACCOUNTING_BONUS_VALUE")
        require(math.isclose(float(expected_settlement_receivable),snapshot["settlement_receivable_cny"],abs_tol=1e-6),
                "SETTLEMENT_ACCOUNTING_RECEIVABLE")
        nav = cash+market+receivable+bonus_value+float(expected_settlement_receivable)
        row = report.loc[instant]
        require(receivable >= 0 and all(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-6) for a,b in (
            (market,snapshot["market_value"]),(nav,snapshot["net_asset_value"]),(nav,float(row["account"])),
            (nav,previous_nav*(1+float(row["return"])-float(row["cost"]))),
            (fees,previous_nav*float(row["cost"])),(turnover,previous_nav*float(row["turnover"])))),
            "ACTION_ACCOUNTING_NAV_COST_TURNOVER")
        rows.append({"session":session,"cash_credit_cny":credit["cash_credit_cny"],"cash":cash,
                     "stock_value":market,"dividend_receivable_cny":receivable,"bonus_receivable_value_cny":bonus_value,
                     "bonus_share_credits":share_credits,"nav":nav,"fees":fees})
        rows[-1].update(settlement_cash_credit_cny=str(expected_settlement_credit),
                        settlement_receivable_cny=str(expected_settlement_receivable))
        for event in events:
            if event.record_session == session:
                qty = snapshot["holdings"].get(event.instrument,0)
                require(math.isfinite(qty) and qty >= 0 and int(qty) == qty, "ACTION_ACCOUNTING_RAW_RECORD")
                recorded[event.event_id] = int(qty)
                if event.action_type == "BONUS_SHARES":
                    recorded_lots[event.event_id] = deepcopy(audit_lots.get(event.instrument,[]))
        previous_cash,previous_nav,previous_holdings = cash,nav,holdings
    require(all(o["session"] in days for o in orders),"ACTION_ACCOUNTING_OUTSIDE_ORDER")
    require(bridge is None or recorded == bridge.book.entitlements,"ACTION_ACCOUNTING_RECORD_ENTITLEMENTS")
    return {"schema_version":"qtrade.personal-native-action-accounting.v2","daily":rows,
            "total_fees":math.fsum(o["fee"] for o in orders),
            "total_cash_dividend_credits":str(sum((Decimal(c["cash_credit_cny"]) for c in
                ([] if bridge is None else bridge.book.credits)),Decimal(0))),
            "total_final_settlement_cash_credits":str(total_settlement_credits),
            "compound_reference_mark_groups_checked":compound_groups_checked,
            "source_reference_mark_groups_checked":source_references_checked,
            "cash_shares_nav_cost_turnover_reconciled":True,"engine_account_initializations":1,
            "brokerage_cost_separate_from_dividend_tax_scenario":True,"personal_economic_admission":False}
