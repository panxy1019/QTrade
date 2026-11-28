"""Append-stable native settlement input pins for independent flat-start accounts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import asdict, dataclass, fields
from datetime import datetime, time
from pathlib import Path
from types import MappingProxyType
from typing import Any

from prove_forward_calendar import (
    BASE_FILE,
    PREFIX_FILE,
    PROOF_SCHEMA,
    SEED_SHA256,
    SESSIONS_FILE,
    SHANGHAI,
    calendar_prefixes,
    instant,
    iso_date,
    load_pinned,
    require,
)
from qtrade.research.personal.account_scope import _verified_scope
from qtrade.research.personal.contract import digest
from qtrade.research.personal.corporate_actions import Action, ActionEvidence, ObservedHistoryAction


@dataclass(frozen=True)
class CalendarProof:
    sessions: tuple[str, ...]
    day_prefixes: Mapping[str, tuple[str | None, str]]
    observer_calendar_sha256: str
    proof_sha256: str
    parent_proof_sha256: str | None
    evidence_kind: str


def load_calendar_proof(
    proof_path: Path, expected_sha256: str, *, synthetic: bool = False,
) -> CalendarProof:
    """Load a trusted proof pin and verify its files and derived session axis."""
    _, proof = load_pinned(proof_path, expected_sha256)
    require(
        proof["schema_version"] == PROOF_SCHEMA
        and proof["evidence_kind"] == ("SYNTHETIC" if synthetic else "REAL")
        and proof["state"] in {"VERIFIED_BASE", "APPROVED_APPEND"}
        and (synthetic or proof["initial_seed_sha256"] == SEED_SHA256),
        "PAIRED_FORWARD_CALENDAR_PROOF_REQUIRED",
    )
    files = proof["output_sha256"]
    _, calendar = load_pinned(proof_path.parent / BASE_FILE, files[BASE_FILE])
    _, sessions = load_pinned(proof_path.parent / SESSIONS_FILE, files[SESSIONS_FILE])
    _, rows = load_pinned(proof_path.parent / PREFIX_FILE, files[PREFIX_FILE])
    expected_sessions, expected_rows = calendar_prefixes(calendar)
    require(
        sessions == expected_sessions and rows == expected_rows
        and proof["verified_from"] == calendar["valid_from"]
        and proof["verified_through"] == calendar["valid_through"]
        and proof["trading_sessions"] == len(sessions)
        and proof["calendar_days"] == len(rows)
        and proof["terminal_prefix_sha256"] == rows[-1]["prefix_sha256"],
        "PAIRED_FORWARD_CALENDAR_PROOF_BINDING",
    )
    prefixes = {
        row["date"]: (row["previous_open_session"], row["prefix_sha256"])
        for row in rows if row["state"] == "OPEN"
    }
    return CalendarProof(
        sessions=tuple(sessions),
        day_prefixes=MappingProxyType(prefixes),
        observer_calendar_sha256=files[BASE_FILE],
        proof_sha256=expected_sha256,
        parent_proof_sha256=proof["parent_proof_sha256"],
        evidence_kind=proof["evidence_kind"],
    )


def _relations(rows: Sequence[dict[str, Any]], included: set[str]) -> list[dict[str, Any]]:
    selected = [row for row in rows if included.intersection(row["event_ids"])]
    require(all(set(row["event_ids"]) <= included for row in selected), "PAIRED_FORWARD_SPLIT_ACTION")
    return selected


def day_validation_inputs(
    calendar_proof: CalendarProof,
    action_evidence: ActionEvidence,
    execution_sessions: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Build each execution day's calendar and effective action projection."""
    days = tuple(execution_sessions)
    require(bool(days) and all(day in calendar_proof.day_prefixes for day in days),
            "PAIRED_FORWARD_APPROVED_SESSION_REQUIRED")
    offset = calendar_proof.sessions.index(days[0])
    require(offset > 0 and days == calendar_proof.sessions[offset:offset + len(days)],
            "PAIRED_FORWARD_CONTIGUOUS_SESSIONS_REQUIRED")
    require(type(action_evidence) is ActionEvidence, "PAIRED_FORWARD_ACTION_EVIDENCE_REQUIRED")
    scope = _verified_scope(action_evidence)
    require(scope is not None and tuple(scope["execution_sessions"]) == days
            and scope["calendar_id"] == digest(list(calendar_proof.sessions)),
            "PAIRED_FORWARD_FLAT_ACTION_SCOPE_REQUIRED")

    action_evidence.verify_unchanged()
    _, archive = load_pinned(action_evidence.path, action_evidence.expected_sha256)
    records = {row["event_id"]: row for row in archive["events"]
               if days[0] <= row["record_session"] <= days[-1]}
    require(set(records) == {event.event_id for event in action_evidence.events},
            "PAIRED_FORWARD_ACTION_ARCHIVE_SCOPE_MISMATCH")
    references = _relations(archive.get("references", []), set(records))
    distributions = _relations(archive.get("distributions", []), set(records))
    require(tuple(references) == action_evidence.references
            and tuple(distributions) == action_evidence.distributions,
            "PAIRED_FORWARD_ACTION_RELATIONS_CHANGED")

    action_fields = tuple(field.name for field in fields(Action))
    projected = {}
    for event in action_evidence.events:
        terms = {key: getattr(event, key) for key in action_fields}
        publication = None
        record_close = datetime.combine(iso_date(event.record_session), time(15), SHANGHAI)
        if type(event) is ObservedHistoryAction:
            terms["publication_id"] = event.publication_id
            require(event.publication == action_evidence.publications.entries[event.publication_id],
                    "PAIRED_FORWARD_ACTION_PUBLICATION_CHANGED")
            publication = asdict(event.publication)
            known_at = max(instant(event.publication.index_observed_at),
                           instant(event.publication.notice_observed_at))
        else:
            known_at = instant(event.system_observed_at)
        require(terms == records[event.event_id], "PAIRED_FORWARD_ACTION_TERMS_CHANGED")
        require(known_at <= record_close,
                f"PAIRED_FORWARD_ACTION_OBSERVED_AFTER_RECORD_CLOSE:{event.event_id}")
        event.validate(list(calendar_proof.sessions))
        projected[event.event_id] = {
            "terms": terms,
            "source_pin": dict(archive["files"][event.source]),
            "publication": publication,
            "record_close_cutoff_at": record_close.isoformat(),
        }

    result = {}
    for day in days:
        prior, prefix_sha256 = calendar_proof.day_prefixes[day]
        effective = sorted(event_id for event_id, row in records.items() if row["record_session"] <= day)
        result[day] = {
            "schema_version": "qtrade.personal.forward-day-validation.v1",
            "start_session": days[0],
            "execution_session": day,
            "prior_open_session": prior,
            "calendar_prefix_sha256": prefix_sha256,
            "events": [projected[event_id] for event_id in effective],
            "references": sorted(_relations(references, set(effective)), key=lambda row: row["reference_id"]),
            "distributions": sorted(_relations(distributions, set(effective)), key=lambda row: row["distribution_id"]),
        }
    return result


def paired_frozen_inputs(
    arguments: dict[str, Any],
    intents: list[dict[str, Any]],
    *,
    calendar_proof: CalendarProof,
    committed_pins: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Inject at the new account's native input-pin call, before native execution."""
    from qtrade.research.personal_p3_paper import _frozen_inputs
    from qtrade.research.personal.regulatory_risk import ForwardRegulatoryEvidence

    days = arguments["execution_sessions"]
    require(tuple(arguments["calendar"]) == calendar_proof.sessions
            and tuple(intent["execution_session"] for intent in intents) == tuple(days),
            "PAIRED_FORWARD_NATIVE_WINDOW_BINDING")
    actions = arguments["action_evidence"]
    projections = day_validation_inputs(calendar_proof, actions, days)
    regulatory = arguments.get("regulatory_evidence")
    if type(regulatory) is ForwardRegulatoryEvidence:
        for day in days:
            projections[day]["regulatory_observation"] = regulatory.day_descriptor(day)
    source = arguments["source_controls"]
    context = getattr(source, "action_validation_input", None)
    scope = actions.account_scope
    validation_calendar_id = scope.get("validation_calendar", scope)["calendar_id"]
    require(isinstance(context, dict)
            and context.get("observer_calendar_sha256") == calendar_proof.observer_calendar_sha256
            and context.get("original_document_sha256") == actions.expected_sha256
            and context.get("calendar_id") == validation_calendar_id,
            "PAIRED_FORWARD_NATIVE_SOURCE_CONTEXT_BINDING")

    native_source_view = copy(source)
    del native_source_view.action_validation_input
    native_pins = _frozen_inputs({**arguments, "source_controls": native_source_view}, intents)
    pins = {day: digest({"native_quote_and_intent_sha256": native_pins[day], "validation": projections[day]})
            for day in days}
    if committed_pins is not None:
        require(set(committed_pins) == set(days[:len(committed_pins)]),
                "PAIRED_FORWARD_COMMITTED_PREFIX_REQUIRED")
        require(all(pins[day] == value for day, value in committed_pins.items()),
                "PAIRED_FORWARD_COMMITTED_INPUT_CHANGED")
    return pins
