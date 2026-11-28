"""Source-pinned, raw-share action accounting for software validation only.

This independent entitlement book never infers events from adjustment factors,
changes a Qlib Position, or grants economic admission. Native action settlement
and account-specific dividend-tax timing remain separate integration gates.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP, localcontext
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import plain_path, read_json
from qtrade.research.unified_research_data import _pinned

from .contract import digest, mainboard_code
from .data_audit import _relative, canonical_day, clock
from .fees import number, require

DISTRIBUTION_QUANTITY_BASIS = "RECORD_CLOSE_RAW_SHARES_BEFORE_ALL_DISTRIBUTION_LEGS"
DISTRIBUTION_REFERENCE_POLICY = "SUBTRACT_GROSS_CASH_THEN_DIVIDE_SHARE_MULTIPLIER"
SOURCE_REFERENCE_POLICY = "SOURCE_EXPLICIT_REFERENCE_INPUTS_BY_EVENT_SET"
REFERENCE_FIELDS = {"reference_id","event_ids","basis","participating_raw_shares","total_issued_raw_shares",
    "cash_per_total_issued_share","share_multiplier","coefficient_rounding","coefficient_decimal_places",
    "reference_price_rounding","source"}


@dataclass(frozen=True)
class Action:
    event_id: str
    instrument: str
    action_type: str
    record_session: str
    ex_session: str
    credit_session: str
    tradable_session: str | None
    share_multiplier_numerator: int | None
    share_multiplier_denominator: int | None
    gross_cash_per_raw_share: str | None
    tax_per_raw_share_scenario: str | None
    first_public_at: str | None
    vendor_published_at: str | None
    system_observed_at: str
    source: str

    def validate(self, sessions: list[str]) -> None:
        self._validate_terms(sessions)
        published, vendor, observed = [clock(value) for value in (
            self.first_public_at, self.vendor_published_at, self.system_observed_at)]
        require(published <= vendor <= observed and
                observed <= clock(self.record_session + "T15:00:00+08:00"), "ACTION_AVAILABILITY")

    def _validate_terms(self,sessions: list[str]) -> None:
        require(type(self.event_id) is str and bool(self.event_id.strip()) and mainboard_code(self.instrument),
                "ACTION_IDENTITY")
        require(self.action_type in {"BONUS_SHARES", "CASH_DIVIDEND"}, "ACTION_TYPE_UNSUPPORTED")
        for session in (self.record_session, self.ex_session, self.credit_session):
            require(canonical_day(session) in sessions, "ACTION_EXPLICIT_SESSION_REQUIRED")
        require(self.record_session < self.ex_session <= self.credit_session, "ACTION_SESSION_ORDER")
        if self.action_type == "BONUS_SHARES":
            n, d = self.share_multiplier_numerator, self.share_multiplier_denominator
            require(type(n) is int and type(d) is int and n > d > 0 and
                    self.tradable_session in sessions and self.credit_session <= self.tradable_session and
                    self.gross_cash_per_raw_share is self.tax_per_raw_share_scenario is None,
                    "ACTION_BONUS_TERMS")
        else:
            require(self.tradable_session is self.share_multiplier_numerator is self.share_multiplier_denominator is None,
                    "ACTION_CASH_NO_SHARE_INFERENCE")
            gross = number(self.gross_cash_per_raw_share, "ACTION_GROSS_CASH")
            tax = number(self.tax_per_raw_share_scenario, "ACTION_EXPLICIT_TAX_SCENARIO")
            require(gross > 0 and tax <= gross, "ACTION_CASH_TERMS")


@dataclass(frozen=True)
class ObservedHistoryAction(Action):
    publication_id: str
    publication: Any

    def validate(self,sessions: list[str]) -> None:
        from .observed_sources import ObservedPublication,MODE
        self._validate_terms(sessions)
        require(type(self.publication) is ObservedPublication and self.publication.information_mode == MODE and
                self.publication_id == self.publication.publication_id and
                self.first_public_at is self.vendor_published_at is None and
                self.system_observed_at == self.publication.notice_observed_at and
                clock(self.publication.publication_upper_bound) <= clock(self.record_session+'T15:00:00+08:00'),
                'ACTION_OBSERVED_HISTORY_AVAILABILITY')
        require(self.publication.instrument is None or self.publication.instrument==self.instrument,
                'ACTION_PUBLICATION_INSTRUMENT_BINDING')


class ActionEvidence:
    def __init__(self, root: Path, expected_sha256: str, sessions: list[str]):
        self.root = plain_path(root)
        self.path = self.root / "corporate-actions.json"
        require(file_hash(self.path) == expected_sha256, "ACTION_DOCUMENT_PIN")
        self.expected_sha256 = expected_sha256
        value = read_json(self.path)
        fields = {"schema_version", "purpose", "price_basis", "tax_policy", "files", "events"}
        history = value.get("schema_version") == "qtrade.personal-corporate-actions.v4"
        explicit = history or value.get("schema_version") == "qtrade.personal-corporate-actions.v3"
        compound = explicit or value.get("schema_version") == "qtrade.personal-corporate-actions.v2"
        require((history and set(value) == fields | {"distributions","references","publication_evidence"} or
                 explicit and not history and set(value) == fields | {"distributions","references"} or
                 not explicit and compound and set(value) == fields | {"distributions"} or
                 value.get("schema_version") == "qtrade.personal-corporate-actions.v1" and set(value) == fields) and
                value["purpose"] == ("PREVIOUSLY_OBSERVED_HISTORY_RESEARCH_SCENARIO" if history else "SOFTWARE_VALIDATION_ONLY") and
                value["price_basis"] == "RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES" and
                value["tax_policy"] == "EXPLICIT_PER_EVENT_RESEARCH_SCENARIO_NOT_PERSONAL_TAX_VERIFICATION" and
                type(value["files"]) is dict and type(value["events"]) is list, "ACTION_DOCUMENT_CONTRACT")
        self.files = value["files"]
        for name in self.files:
            _relative(name)
            plain_path(_pinned(self.root, name, self.files))
        self.information_mode=value['purpose'];self.publications=None
        if history:
            from dataclasses import fields as action_fields
            from .observed_sources import ObservedPublicationEvidence
            reference=value['publication_evidence']
            require(type(reference) is dict and set(reference) == {'root','sha256'},'ACTION_PUBLICATION_REFERENCE')
            _relative(reference['root'])
            require(reference['root'] != '.','ACTION_PUBLICATION_REFERENCE')
            self.publications=ObservedPublicationEvidence(self.root/reference['root'],reference['sha256'])
            events=[]
            for row in value['events']:
                require(type(row) is dict and set(row) == {f.name for f in action_fields(Action)}|{'publication_id'} and
                        row['publication_id'] in self.publications.entries,'ACTION_PUBLICATION_EVENT_BINDING')
                publication=self.publications.entries[row['publication_id']]
                require(row['source'] in self.files and self.files[row['source']] ==
                        {'sha256':publication.notice_sha256,'bytes':publication.notice_bytes},'ACTION_PUBLICATION_SOURCE_BINDING')
                events.append(ObservedHistoryAction(**row,publication=publication))
            self.events=tuple(events)
            require({e.publication_id for e in self.events} == set(self.publications.entries),'ACTION_UNUSED_PUBLICATION')
        else:
            self.events = tuple(Action(**row) for row in value["events"])
        require(len({event.event_id for event in self.events}) == len(self.events), "ACTION_DUPLICATE_EVENT")
        for event in self.events:
            event.validate(sessions)
            require(event.source in self.files, "ACTION_SOURCE_REQUIRED")
        require({event.source for event in self.events} == set(self.files), "ACTION_UNREFERENCED_SOURCE")
        self.distributions: tuple[dict[str,Any],...] = ()
        self.references: tuple[dict[str,Any],...] = ()
        if not compound:
            require(len({(e.instrument, e.ex_session) for e in self.events}) == len(self.events),
                    "ACTION_SIMULTANEOUS_EVENTS_UNSUPPORTED")
            return
        groups = value["distributions"]
        require(type(groups) is list and (explicit or bool(groups)),"ACTION_DISTRIBUTION_GROUPS_REQUIRED")
        by_id = {event.event_id:event for event in self.events}
        by_slot: dict[tuple[str,str],set[str]] = {}
        for event in self.events:
            by_slot.setdefault((event.instrument,event.ex_session),set()).add(event.event_id)
        used,ids,declared = set(),set(),set()
        for group in groups:
            require(type(group) is dict and set(group) == {"distribution_id","event_ids","quantity_basis","reference_mark_policy"}
                    and type(group["distribution_id"]) is str and bool(group["distribution_id"].strip()) and
                    group["distribution_id"] not in ids and type(group["event_ids"]) is list and len(group["event_ids"]) == 2 and
                    all(type(name) is str and name in by_id for name in group["event_ids"]),"ACTION_DISTRIBUTION_CONTRACT")
            names = set(group["event_ids"])
            require(len(names) == 2 and not names & used and group["quantity_basis"] == DISTRIBUTION_QUANTITY_BASIS and
                    group["reference_mark_policy"] == (SOURCE_REFERENCE_POLICY if explicit else DISTRIBUTION_REFERENCE_POLICY),
                    "ACTION_DISTRIBUTION_BASIS_OR_DUPLICATE")
            pair = [by_id[name] for name in group["event_ids"]]
            require({e.action_type for e in pair} == {"CASH_DIVIDEND","BONUS_SHARES"},"ACTION_DISTRIBUTION_PAIR")
            identity = lambda e:(e.instrument,e.record_session,e.ex_session,e.source,
                                e.first_public_at,e.vendor_published_at,e.system_observed_at,getattr(e,'publication_id',None))
            slot = (pair[0].instrument,pair[0].ex_session)
            require(identity(pair[0]) == identity(pair[1]) and by_slot[slot] == names and slot not in declared,
                    "ACTION_DISTRIBUTION_COHERENCE")
            used.update(names);ids.add(group["distribution_id"]);declared.add(slot)
        require(declared == {slot for slot,names in by_slot.items() if len(names) > 1},"ACTION_DISTRIBUTION_COVERAGE")
        self.distributions = tuple(groups)
        if explicit:
            references=value["references"]
            require(type(references) is list and bool(references),"ACTION_SOURCE_REFERENCES_REQUIRED")
            used_slots,reference_ids=set(),set()
            for item in references:
                require(type(item) is dict and set(item) == REFERENCE_FIELDS and
                        type(item["reference_id"]) is str and bool(item["reference_id"].strip()) and
                        item["reference_id"] not in reference_ids and type(item["event_ids"]) is list and
                        bool(item["event_ids"]) and all(type(name) is str and name in by_id for name in item["event_ids"]),
                        "ACTION_SOURCE_REFERENCE_CONTRACT")
                names=set(item["event_ids"])
                pair=[by_id[name] for name in item["event_ids"]]
                slot=(pair[0].instrument,pair[0].ex_session)
                require(len(names) == len(pair) and names == by_slot[slot] and slot not in used_slots and
                        all((event.instrument,event.ex_session) == slot and event.source == item["source"] for event in pair),
                        "ACTION_SOURCE_REFERENCE_EVENT_BINDING")
                require(item["basis"] == "SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE" and
                        item["coefficient_rounding"] in ("HALF_UP_DECIMAL_PLACES", "TRUNCATE_DECIMAL_PLACES") and
                        item["reference_price_rounding"] == "HALF_UP_FEN" and
                        type(item["coefficient_decimal_places"]) is int and 0 <= item["coefficient_decimal_places"] <= 10 and
                        type(item["participating_raw_shares"]) is type(item["total_issued_raw_shares"]) is int and
                        0 < item["participating_raw_shares"] <= item["total_issued_raw_shares"] <= 10**16,
                        "ACTION_SOURCE_REFERENCE_BASIS_OR_ROUNDING")
                cash=number(item["cash_per_total_issued_share"],"ACTION_SOURCE_REFERENCE_CASH")
                shares=number(item["share_multiplier"],"ACTION_SOURCE_REFERENCE_SHARES")
                gross=sum((Decimal(event.gross_cash_per_raw_share) for event in pair
                           if event.action_type == "CASH_DIVIDEND"),Decimal(0))
                bonus=next((event for event in pair if event.action_type == "BONUS_SHARES"),None)
                with localcontext() as context:
                    context.prec=60
                    fraction=Decimal(item["participating_raw_shares"])/Decimal(item["total_issued_raw_shares"])
                    multiplier=Decimal(1) if bonus is None else Decimal(bonus.share_multiplier_numerator)/bonus.share_multiplier_denominator
                    quantum=Decimal(1).scaleb(-item["coefficient_decimal_places"])
                    rounding=ROUND_DOWN if item["coefficient_rounding"] == "TRUNCATE_DECIMAL_PLACES" else ROUND_HALF_UP
                    cash_coefficient=gross*fraction
                    share_coefficient=1+(multiplier-1)*fraction
                    if rounding == ROUND_DOWN:
                        # Multiply before division so an exact decimal such as
                        # 1.4 * 3 / 7 is not truncated below its true value.
                        cash_coefficient=(
                            gross*item["participating_raw_shares"]/item["total_issued_raw_shares"]
                        )
                        if bonus is not None:
                            share_denominator=bonus.share_multiplier_denominator*item["total_issued_raw_shares"]
                            share_numerator=share_denominator+(
                                bonus.share_multiplier_numerator-bonus.share_multiplier_denominator
                            )*item["participating_raw_shares"]
                            share_coefficient=Decimal(share_numerator)/Decimal(share_denominator)
                    require(cash == cash_coefficient.quantize(quantum,rounding=rounding) and
                            shares == share_coefficient.quantize(quantum,rounding=rounding) and shares >= 1,
                            "ACTION_SOURCE_REFERENCE_COEFFICIENT_CONFLICT")
                used_slots.add(slot);reference_ids.add(item["reference_id"])
            require(used_slots == set(by_slot),"ACTION_SOURCE_REFERENCE_COVERAGE")
            self.references=tuple(references)

    def verify_unchanged(self) -> None:
        require(file_hash(self.path) == self.expected_sha256, "ACTION_DOCUMENT_CHANGED")
        for name in self.files:
            _pinned(self.root, name, self.files)
        if self.publications is not None:self.publications.verify_unchanged()


class EntitlementBook:
    """Record-date entitlements persist through later stock disposals.

    Positive deltas are calculation outputs only. They must be reconciled against
    an independently implemented native-account settlement before they are used.
    No hypothetical dividend is available for buying before the credit session.
    """

    def __init__(self, evidence: ActionEvidence, sessions: list[str], *, price_basis: str):
        require(price_basis == "RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES", "ACTION_DOUBLE_COUNT_PRICE_BASIS")
        require(bool(sessions) and sessions == sorted(set(sessions)), "ACTION_CALENDAR")
        for event in evidence.events:
            event.validate(sessions)
        self.evidence, self.sessions = evidence, list(sessions)
        self.entitlements: dict[str, int] = {}
        self.credited: set[str] = set()
        self.opened: set[str] = set()
        self.closed: set[str] = set()
        self.share_deltas: dict[str, int] = {}
        self.credits: list[dict[str, Any]] = []

    def begin_session(self, session: str) -> dict[str, Any]:
        canonical_day(session)
        require(session in self.sessions and session not in self.opened and
                (not self.opened or session > max(self.opened) and max(self.opened) in self.closed),
                "ACTION_OPEN_ORDER_OR_REPLAY")
        self.evidence.verify_unchanged()
        due = [e for e in self.evidence.events if e.record_session < session]
        require(all(e.event_id in self.entitlements for e in due), "ACTION_RECORD_CLOSE_MISSING")
        require(all(e.event_id in self.credited for e in due if e.credit_session < session),
                "ACTION_SKIPPED_CREDIT_SESSION")
        cash, shares, entries = Decimal("0.00"), {}, []
        # Validate every due operation before mutating book state.
        for event in due:
            if event.credit_session != session:
                continue
            qty = self.entitlements[event.event_id]
            require(event.event_id not in self.credited, "ACTION_EVENT_REPLAY")
            if event.action_type == "BONUS_SHARES":
                numerator = qty * (event.share_multiplier_numerator - event.share_multiplier_denominator)
                require(numerator % event.share_multiplier_denominator == 0, "ACTION_FRACTIONAL_ALLOTMENT_UNSUPPORTED")
                delta = numerator // event.share_multiplier_denominator
                shares[event.instrument] = shares.get(event.instrument, 0) + delta
                entries.append({"event_id": event.event_id, "raw_share_credit": delta, "cash_credit_cny": "0.00"})
            else:
                fen = lambda value: value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                gross = fen(Decimal(qty) * Decimal(event.gross_cash_per_raw_share))
                tax = fen(Decimal(qty) * Decimal(event.tax_per_raw_share_scenario))
                net = gross - tax
                require(net >= 0, "ACTION_NEGATIVE_NET_CASH")
                cash += net
                entries.append({"event_id": event.event_id, "raw_share_credit": 0,
                                "gross_cash_cny": str(gross), "tax_scenario_cny": str(tax), "cash_credit_cny": str(net)})
        self.opened.add(session)
        self.credited.update(e["event_id"] for e in entries)
        for event in due:
            if event.action_type == "BONUS_SHARES" and event.credit_session == session:
                self.share_deltas[event.event_id] = next(e["raw_share_credit"] for e in entries
                                                       if e["event_id"] == event.event_id)
        result = {"session": session, "cash_credit_cny": str(cash), "raw_share_credits": shares,
                  "entries": entries, "native_position_mutated": False, "personal_economic_admission": False}
        self.credits.append(result)
        return result

    def record_close(self, session: str, raw_holdings: dict[str, int]) -> None:
        require(session in self.opened and session not in self.closed and session == max(self.opened),
                "ACTION_RECORD_CLOSE_ORDER_OR_REPLAY")
        require(type(raw_holdings) is dict and len(raw_holdings) <= 5 and
                all(mainboard_code(code) and type(qty) is int and qty > 0 for code, qty in raw_holdings.items()),
                "ACTION_RAW_RECORD_HOLDINGS")
        self.evidence.verify_unchanged()
        for event in self.evidence.events:
            if event.record_session == session:
                self.entitlements[event.event_id] = raw_holdings.get(event.instrument, 0)
        self.closed.add(session)

    def locked_bonus_shares(self, session: str) -> dict[str, int]:
        require(session in self.sessions, "ACTION_LOCK_SESSION")
        result: dict[str, int] = {}
        for event in self.evidence.events:
            if event.event_id in self.share_deltas and session < event.tradable_session:
                result[event.instrument] = result.get(event.instrument, 0) + self.share_deltas[event.event_id]
        return result

    def pending_entitlement_names(self, session: str) -> set[str]:
        require(session in self.sessions, "ACTION_PENDING_SESSION")
        return {event.instrument for event in self.evidence.events if event.action_type == "BONUS_SHARES" and
                self.entitlements.get(event.event_id, 0) > 0 and event.event_id not in self.credited}

    def unpaid_cash_claims(self, session: str) -> dict[str, Any]:
        """Net scenario receivables after ex-date, explicitly unavailable for buys."""
        require(session in self.opened, "ACTION_RECEIVABLE_SESSION_NOT_OPENED")
        require(session == max(self.opened), "ACTION_RECEIVABLE_ASOF_SESSION")
        claims = []
        fen = lambda value: value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        for event in self.evidence.events:
            qty = self.entitlements.get(event.event_id, 0)
            if event.action_type == "CASH_DIVIDEND" and qty > 0 and event.ex_session <= session < event.credit_session:
                gross = fen(Decimal(qty) * Decimal(event.gross_cash_per_raw_share))
                tax = fen(Decimal(qty) * Decimal(event.tax_per_raw_share_scenario))
                claims.append({"event_id": event.event_id, "net_receivable_cny": str(gross-tax),
                               "credit_session": event.credit_session})
        return {"session": session, "claims": claims,
                "net_receivable_cny": str(sum((Decimal(c["net_receivable_cny"]) for c in claims), Decimal("0.00"))),
                "available_for_buying": False, "native_nav_integration_implemented": False}

    def uncredited_bonus_claims(self, session: str) -> dict[str, int]:
        """Exact shares owed after ex-date, not an actual or sellable position."""
        require(session in self.opened and session == max(self.opened), "ACTION_BONUS_CLAIM_SESSION")
        result: dict[str,int] = {}
        for event in self.evidence.events:
            if event.action_type == "BONUS_SHARES" and event.ex_session <= session < event.credit_session:
                require(event.event_id in self.entitlements,"ACTION_RECORD_CLOSE_MISSING")
                qty = self.entitlements[event.event_id]
                amount, fractional = divmod(qty*(event.share_multiplier_numerator-event.share_multiplier_denominator),
                                             event.share_multiplier_denominator)
                require(not fractional,"ACTION_FRACTIONAL_ALLOTMENT_UNSUPPORTED")
                if amount:
                    result[event.instrument] = result.get(event.instrument,0)+amount
        return result

    def reconcile_credit(self, session: str, *, before_cash: str, after_cash: str,
                         before_holdings: dict[str, int], after_holdings: dict[str, int]) -> dict[str, Any]:
        require(session in self.opened, "ACTION_RECONCILE_SESSION")
        credit = next(c for c in self.credits if c["session"] == session)
        require(number(after_cash, "ACTION_AFTER_CASH") - number(before_cash, "ACTION_BEFORE_CASH") ==
                Decimal(credit["cash_credit_cny"]), "ACTION_CASH_RECONCILIATION")
        for holdings in (before_holdings, after_holdings):
            require(type(holdings) is dict and all(mainboard_code(code) and type(qty) is int and qty > 0
                                                 for code, qty in holdings.items()), "ACTION_RECONCILE_HOLDINGS")
        expected = {**before_holdings}
        for code, amount in credit["raw_share_credits"].items():
            if amount:
                expected[code] = expected.get(code, 0) + amount
        require(expected == after_holdings and len(expected) <= 5, "ACTION_SHARES_RECONCILIATION_OR_NAME_LIMIT")
        body = {"schema_version": "qtrade.personal-action-credit-check.v1", "session": session,
                "expected_credit": credit, "cash_and_shares_reconciled": True,
                "price_basis": "RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES",
                "native_settlement_integration_implemented": False,
                "personal_economic_admission": False}
        return {**body, "check_id": digest(body)}
