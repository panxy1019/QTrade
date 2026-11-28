"""Read-only rights views for explicitly new, independent software accounts.

Original bytes and event terms remain pinned. A view records its date selection;
it cannot reset a funded book, transfer prior-account claims, or admit market data.
"""

from __future__ import annotations

from copy import copy
from decimal import Decimal
from typing import Any

from .contract import digest
from .data_audit import canonical_day
from .fees import require

SCOPE_FIELDS = {"schema_version","initial_state","basis_field","original_document_sha256","calendar_id",
    "execution_sessions","included_event_ids","excluded_prior_event_ids","excluded_future_event_ids",
    "prior_cancellation_event_ids","original_source_root_unchanged","personal_economic_admission","live_trading_enabled","scope_id"}


def _basis_field(evidence: Any) -> str:
    from .corporate_actions import ActionEvidence
    from .delisting import SettlementEvidence

    require(type(evidence) in {ActionEvidence,SettlementEvidence},"ACCOUNT_SCOPE_EVIDENCE_TYPE")
    return "record_session" if type(evidence) is ActionEvidence else "conversion_session"


def flat_account_view(evidence: Any,calendar: list[str],execution_sessions: list[str],*,
                      validation_calendar: list[str] | None = None,
                      validation_source_pins: dict[str,str] | None = None) -> Any:
    if evidence is None:
        return None
    field = _basis_field(evidence)
    require(getattr(evidence,"account_scope",None) is None,"ACCOUNT_SCOPE_ALREADY_SCOPED")
    require(type(calendar) is list and bool(calendar) and calendar == sorted(set(calendar)) and
            all(canonical_day(day) == day for day in calendar),"ACCOUNT_SCOPE_CALENDAR")
    require(type(execution_sessions) is list and bool(execution_sessions) and
            execution_sessions == sorted(set(execution_sessions)) and
            all(day in calendar for day in execution_sessions),"ACCOUNT_SCOPE_EXECUTION_WINDOW")
    start,end = execution_sessions[0],execution_sessions[-1]
    require(execution_sessions == calendar[calendar.index(start):calendar.index(end)+1],"ACCOUNT_SCOPE_CONTIGUOUS_WINDOW")
    if validation_calendar is not None:
        require(type(validation_calendar) is list and bool(validation_calendar) and
                validation_calendar == sorted(set(validation_calendar)) and
                all(canonical_day(day) == day for day in validation_calendar) and
                set(calendar) <= set(validation_calendar),"ACCOUNT_SCOPE_VALIDATION_CALENDAR")
        require(type(validation_source_pins) is dict and bool(validation_source_pins) and
                all(type(path) is str and bool(path) and type(pin) is str and len(pin) == 64
                    for path,pin in validation_source_pins.items()),"ACCOUNT_SCOPE_VALIDATION_PINS")
    else:
        require(validation_source_pins is None,"ACCOUNT_SCOPE_VALIDATION_CALENDAR_REQUIRED")
    evidence.verify_unchanged()
    for event in evidence.events:
        event.validate(calendar if validation_calendar is None else validation_calendar)
    view = copy(evidence)
    view.events = tuple(event for event in evidence.events if start <= getattr(event,field) <= end)
    for event in view.events:
        event.validate(calendar)
    # Account claims expire with the old account, but a cancelled security does
    # not become tradable again when a new independent account starts.
    if field == "conversion_session":
        view.prior_cancellations = tuple(event for event in evidence.events if event.conversion_session < start)
    included = {event.event_id for event in view.events}
    if field == "record_session":
        require(all(not (set(group["event_ids"]) & included) or set(group["event_ids"]) <= included
                    for group in evidence.distributions),"ACCOUNT_SCOPE_SPLIT_DISTRIBUTION")
        view.distributions = tuple(group for group in evidence.distributions if set(group["event_ids"]) <= included)
        require(all(not (set(item["event_ids"]) & included) or set(item["event_ids"]) <= included
                    for item in evidence.references),"ACCOUNT_SCOPE_SPLIT_REFERENCE")
        view.references=tuple(item for item in evidence.references if set(item["event_ids"]) <= included)
    body = {"schema_version":"qtrade.personal-flat-account-evidence-scope.v2",
        "initial_state":"NEW_FLAT_ACCOUNT_WITHOUT_PRIOR_RIGHTS_OR_TRADES","basis_field":field,
        "original_document_sha256":evidence.expected_sha256,"calendar_id":digest(calendar),
        "execution_sessions":list(execution_sessions),"included_event_ids":sorted(included),
        "excluded_prior_event_ids":sorted(event.event_id for event in evidence.events if getattr(event,field) < start),
        "excluded_future_event_ids":sorted(event.event_id for event in evidence.events if getattr(event,field) > end),
        "prior_cancellation_event_ids":sorted(event.event_id for event in getattr(view,"prior_cancellations",())),
        "original_source_root_unchanged":True,"personal_economic_admission":False,"live_trading_enabled":False}
    if validation_calendar is not None:
        body["validation_calendar"] = {"calendar_id":digest(validation_calendar),
                                       "source_pins":dict(validation_source_pins)}
    view.account_scope = {**body,"scope_id":digest(body)}
    return view


def _verified_scope(evidence: Any) -> dict[str,Any] | None:
    scope = getattr(evidence,"account_scope",None)
    if scope is None:
        return None
    require(type(scope) is dict and
            set(scope) in (SCOPE_FIELDS,SCOPE_FIELDS | {"validation_calendar"}) and
            scope["schema_version"] == "qtrade.personal-flat-account-evidence-scope.v2" and
            scope["basis_field"] == _basis_field(evidence) and
            scope["personal_economic_admission"] is scope["live_trading_enabled"] is False and
            scope["original_source_root_unchanged"] is True and
            type(scope["execution_sessions"]) is list and bool(scope["execution_sessions"]) and
            scope["execution_sessions"] == sorted(set(scope["execution_sessions"])) and
            scope.get("scope_id") == digest({key:value for key,value in scope.items() if key != "scope_id"}) and
            scope.get("original_document_sha256") == evidence.expected_sha256 and
            scope.get("initial_state") == "NEW_FLAT_ACCOUNT_WITHOUT_PRIOR_RIGHTS_OR_TRADES" and
            sorted(event.event_id for event in evidence.events) == scope["included_event_ids"],"ACCOUNT_SCOPE_VIEW_BINDING")
    if "validation_calendar" in scope:
        validation = scope["validation_calendar"]
        require(type(validation) is dict and set(validation) == {"calendar_id","source_pins"} and
                type(validation["calendar_id"]) is str and len(validation["calendar_id"]) == 64 and
                type(validation["source_pins"]) is dict and bool(validation["source_pins"]) and
                all(type(path) is str and bool(path) and type(pin) is str and len(pin) == 64
                    for path,pin in validation["source_pins"].items()),
                "ACCOUNT_SCOPE_VALIDATION_BINDING")
    prior = getattr(evidence,"prior_cancellations",())
    require(type(prior) is tuple and
            sorted(event.event_id for event in prior) == scope["prior_cancellation_event_ids"] and
            (not prior if scope["basis_field"] == "record_session" else
             scope["prior_cancellation_event_ids"] == scope["excluded_prior_event_ids"] and
             all(event.conversion_session < scope["execution_sessions"][0] for event in prior)),
            "ACCOUNT_SCOPE_PRIOR_CANCELLATION_BINDING")
    return scope


def require_flat_initial_state(evidence: Any,position: Any,ledger: Any) -> None:
    scope = _verified_scope(evidence)
    if scope is None:
        return
    require(not position.get_stock_list() and position.dividend_receivable_cny == Decimal(0) and
            position.settlement_receivable_cny == Decimal(0) and not position.bonus_receivable_shares and
            not position.bonus_receivable_prices,"ACCOUNT_SCOPE_NEW_FLAT_POSITION_REQUIRED")
    require(ledger is not None and not ledger.lots and not ledger.factors and not ledger.closed and
            not ledger.action_credits,"ACCOUNT_SCOPE_NEW_FIFO_REQUIRED")
    require(scope["calendar_id"] == digest(list(ledger.offsets)),"ACCOUNT_SCOPE_NATIVE_CALENDAR_BINDING")


def require_scoped_session(evidence: Any,session: str,*,first: bool) -> None:
    scope = _verified_scope(evidence)
    if scope is not None:
        require(session in scope["execution_sessions"] and (not first or session == scope["execution_sessions"][0]),
                "ACCOUNT_SCOPE_SESSION_WINDOW")
