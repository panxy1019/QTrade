"""Resolve each paired session's prospectively frozen regulatory source."""

from __future__ import annotations

from pathlib import Path

from validate_forward_pair import seal

from qtrade.research.personal.fees import require
from qtrade.research.personal.regulatory_risk import (
    ForwardRegulatoryEvidence,
    ForwardRegulatoryObservation,
    RegulatoryEvidence,
)


RISK_FIELDS = {"signal_session", "available_at", "sha256", "source_path", "evidence_id"}


def regulatory_schedule(observations, evidence_kind):
    """Reopen pinned archives, retaining each day's original capture cutoff."""
    require(evidence_kind in {"REAL", "SYNTHETIC"} and bool(observations),
            "FORWARD_REGULATORY_SCOPE")
    enriched = ["source_path" in row for row in observations.values()]
    if evidence_kind == "SYNTHETIC" and not any(enriched):
        return None
    require(all(enriched), "FORWARD_REGULATORY_SEALED_SOURCES_REQUIRED")
    material = "MANUALLY_REVIEWED_ACTUAL_ORIGINALS" if evidence_kind == "REAL" else "LABELLED_SYNTHETIC_FIXTURE"
    archives, rows = {}, {}
    for day, observation in observations.items():
        require(set(observation) == RISK_FIELDS, "FORWARD_REGULATORY_OBSERVATION_FIELDS")
        path = Path(observation["source_path"])
        pin = seal(observation["sha256"])
        key = (path, pin)
        if key not in archives:
            archives[key] = RegulatoryEvidence(path.parent, pin)
        archive = archives[key]
        require(path == archive.path and archive.identity == seal(observation["evidence_id"])
                and archive.material_kind == material, "FORWARD_REGULATORY_ARCHIVE_BINDING")
        rows[day] = ForwardRegulatoryObservation(observation["signal_session"], observation["available_at"], archive)
    return ForwardRegulatoryEvidence(rows)


def bind_regulatory_schedule(arguments, seals, evidence_kind):
    """Bind the close request to the last pre-open archive, then restore its whole prefix."""
    days = arguments["execution_sessions"]
    require(list(seals) == days, "FORWARD_REGULATORY_EXECUTION_WINDOW")
    observations = {day: seals[day]["signals"]["baseline"]["risk_observation"] for day in days}
    schedule = regulatory_schedule(observations, evidence_kind)
    if schedule is None:
        return arguments
    latest = schedule.observations[days[-1]].archive
    requested = arguments.get("regulatory_evidence")
    require(type(requested) is RegulatoryEvidence and requested.path == latest.path
            and requested.expected_sha256 == latest.expected_sha256 and requested.identity == latest.identity,
            "FORWARD_REGULATORY_CLOSE_REPLACES_SEALED_ARCHIVE")
    return {**arguments, "regulatory_evidence": schedule}
