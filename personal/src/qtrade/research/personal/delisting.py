"""Explicit final cash cancellation; no inferred delisting price or liquidation.

Reuse native Position cash/stock state and the actual personal FIFO. Final legal
cash rights are an independent asset until paid. A missing settlement original
never selects zero, carries a stale share price, or fabricates an exchange fill.
Only synthetic software validation is admitted by this input contract.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import plain_path, read_json
from qtrade.research.unified_research_data import _pinned

from .contract import digest, mainboard_code
from .data_audit import _relative, canonical_day, clock
from .exchange import FifoLedger, integer_raw_shares, native_source_fingerprint
from .fees import number, require
from .account_scope import require_flat_initial_state,require_scoped_session


@dataclass(frozen=True)
class FinalCashCancellation:
    event_id: str
    instrument: str
    conversion_session: str
    cash_credit_session: str
    final_net_cash_per_raw_share: str
    final_rights: str
    first_public_at: str
    vendor_published_at: str
    system_observed_at: str
    source: str

    def validate(self, sessions: list[str]) -> None:
        require(type(self.event_id) is str and bool(self.event_id.strip()) and mainboard_code(self.instrument),
                "DELISTING_EVENT_ID")
        require(canonical_day(self.conversion_session) in sessions and canonical_day(self.cash_credit_session) in sessions and
                self.conversion_session <= self.cash_credit_session,"DELISTING_EXPLICIT_SESSIONS")
        require(self.final_rights == "FINAL_NET_CASH_AND_NO_REMAINING_SECURITY_RIGHTS",
                "DELISTING_FINAL_CASH_RIGHTS_REQUIRED")
        number(self.final_net_cash_per_raw_share,"DELISTING_EXPLICIT_FINAL_NET_CASH")
        clocks = [clock(value) for value in (self.first_public_at,self.vendor_published_at,self.system_observed_at)]
        require(clocks[0] <= clocks[1] <= clocks[2] <= clock(self.conversion_session+"T09:00:00+08:00"),
                "DELISTING_SOURCE_AVAILABILITY")


class SettlementEvidence:
    def __init__(self, root: Path, expected_sha256: str, sessions: list[str]):
        self.root = plain_path(root)
        self.path = self.root/"delisting-settlements.json"
        require(file_hash(self.path) == expected_sha256,"DELISTING_DOCUMENT_PIN")
        self.expected_sha256 = expected_sha256
        document = read_json(self.path)
        require(set(document) == {"schema_version","purpose","price_basis","rounding","files","events"} and
                document["schema_version"] == "qtrade.personal-final-cash-cancellation.v1" and
                document["purpose"] == "SOFTWARE_VALIDATION_ONLY" and
                document["price_basis"] == "RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES" and
                document["rounding"] == "PER_EVENT_NET_HALF_UP_FEN" and
                type(document["files"]) is dict and type(document["events"]) is list,
                "DELISTING_DOCUMENT_CONTRACT")
        self.events = tuple(FinalCashCancellation(**row) for row in document["events"])
        self.prior_cancellations: tuple[FinalCashCancellation,...] = ()
        self.files = document["files"]
        require(len({e.event_id for e in self.events}) == len(self.events) and
                len({e.instrument for e in self.events}) == len(self.events),"DELISTING_DUPLICATE_EVENT_OR_INSTRUMENT")
        for event in self.events:
            event.validate(sessions)
            require(event.source in self.files,"DELISTING_SOURCE_REQUIRED")
        require(set(self.files) == {e.source for e in self.events},"DELISTING_SOURCE_BINDING")
        self.verify_unchanged()

    def verify_unchanged(self) -> None:
        require(file_hash(self.path) == self.expected_sha256,"DELISTING_DOCUMENT_CHANGED")
        for name in self.files:
            _relative(name)
            plain_path(_pinned(self.root,name,self.files))


class NativeSettlementBridge:
    def __init__(self, position: Any, ledger: FifoLedger, evidence: SettlementEvidence,
                 native_sources: dict[str,str], sessions: list[str]):
        from .native_actions import NativeRawPosition

        require(type(position) is NativeRawPosition and native_source_fingerprint() == native_sources,
                "DELISTING_NATIVE_RAW_POSITION_AND_PINS")
        require(sessions == sorted(set(sessions)) and sessions == list(ledger.offsets),"DELISTING_CALENDAR")
        require_flat_initial_state(evidence,position,ledger)
        for event in evidence.events:
            event.validate(sessions)
        for event in evidence.prior_cancellations:
            event.validate(sessions)
        self.position,self.ledger,self.evidence = position,ledger,evidence
        self.entitlements: dict[str,dict[str,Any]] = {}
        self.paid: set[str] = set()
        self.receipts: list[dict[str,Any]] = []

    @property
    def converted_names(self) -> set[str]:
        return {e.instrument for e in self.evidence.prior_cancellations} | {
            e.instrument for e in self.evidence.events if e.event_id in self.entitlements}

    def begin_session(self, session: str) -> dict[str,Any]:
        require_scoped_session(self.evidence,session,first=not self.receipts)
        require(session in self.ledger.offsets and (not self.receipts or session > self.receipts[-1]["session"]),
                "DELISTING_SESSION_ORDER_OR_REPLAY")
        self.evidence.verify_unchanged()
        require(all(e.event_id in self.entitlements for e in self.evidence.events if e.conversion_session < session) and
                all(e.event_id in self.paid for e in self.evidence.events if e.cash_credit_session < session),
                "DELISTING_SKIPPED_CONVERSION_OR_PAYMENT")
        entitlements,paid = deepcopy(self.entitlements),set(self.paid)
        ledger = deepcopy(self.ledger)
        position = deepcopy(self.position.position)
        before_holdings = {code:integer_raw_shares(self.position.get_stock_amount(code),1.0)
                           for code in self.position.get_stock_list()}
        require(before_holdings == {code:ledger.quantity(code) for code in ledger.names()},"DELISTING_NATIVE_FIFO_BEFORE")
        cash = Decimal(str(self.position.get_cash()))
        conversions,credited = [],Decimal("0.00")
        for event in self.evidence.events:
            if event.conversion_session == session:
                require(event.event_id not in entitlements and event.instrument not in self.position.bonus_receivable_shares,
                        "DELISTING_REPLAY_OR_PENDING_BONUS_UNSUPPORTED")
                qty = before_holdings.get(event.instrument,0)
                claim = (Decimal(qty)*Decimal(event.final_net_cash_per_raw_share)).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)
                entitlement = {"instrument":event.instrument,"raw_shares":qty,"net_cash_cny":str(claim),
                               "conversion_session":session,"cash_credit_session":event.cash_credit_session}
                entitlements[event.event_id] = entitlement
                if qty:
                    ledger.final_cash_cancellation(event.event_id,event.instrument,session,qty)
                    position.pop(event.instrument)
                conversions.append({"event_id":event.event_id,**entitlement})
            if event.cash_credit_session == session:
                require(event.event_id in entitlements and event.event_id not in paid,"DELISTING_PAYMENT_WITHOUT_CONVERSION_OR_REPLAY")
                credited += Decimal(entitlements[event.event_id]["net_cash_cny"])
                paid.add(event.event_id)
        cash += credited
        receivable = sum((Decimal(value["net_cash_cny"]) for key,value in entitlements.items() if key not in paid),Decimal("0.00"))
        require(cash >= 0 and receivable >= 0 and all(math.isfinite(float(value)) for value in (cash,receivable)),
                "DELISTING_FINITE_CASH_AND_RECEIVABLE")
        position["cash"] = float(cash)
        self.position.position = position
        self.position.settlement_receivable_cny = receivable
        self.position.position["now_account_value"] = self.position.calculate_value()
        self.ledger.lots,self.ledger.factors,self.ledger.closed = ledger.lots,ledger.factors,ledger.closed
        self.entitlements,self.paid = entitlements,paid
        receipt = {"schema_version":"qtrade.personal-native-final-cash-cancellation-transition.v1","session":session,
                   "prior_cancellation_event_ids":sorted(e.event_id for e in self.evidence.prior_cancellations),
                   "conversions":conversions,"cash_credit_cny":str(credited),"cash_after_cny":float(cash),
                   "settlement_receivable_cny":str(receivable),"before_raw_holdings":before_holdings,
                   "after_raw_holdings":{code:ledger.quantity(code) for code in ledger.names()},
                   "no_synthetic_exchange_fill":True,"vendor_quote_modified":False,
                   "final_cash_terms_source_sha256":self.evidence.expected_sha256,"personal_economic_admission":False}
        receipt["transition_id"] = digest(receipt)
        self.receipts.append(receipt)
        return receipt
