"""Strict Shanghai-date theme queries; readonly provenance, never admission.

The sealed v1 reader retains its historical bytes and revision/source rules.
All new personal theme audits enter here and normalize decisions before using
that reader. Neither clock consistency nor a vendor claim certifies PIT data.
"""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import plain_path, read_json, write_once

from .contract import digest, mainboard_code
from .data_audit import SOURCE_FILES as LEGACY_SOURCE_FILES
from .data_audit import ThemeEvidence, canonical_day, clock
from .fees import require

REQUEST_SCHEMA = "qtrade.personal-theme-audit-request.v2"
SCHEMA = "qtrade.personal-theme-audit.v2"
SESSION_TIMEZONE = "Asia/Shanghai"
SOURCE_FILES = tuple(sorted(set(LEGACY_SOURCE_FILES) | {
    "src/qtrade/research/personal/theme_audit.py",
    "scripts/audit_personal_theme_evidence.py",
}))


def _pin(value: Any) -> str:
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            "THEME_AUDIT_SHA256")
    return value


def source_pins() -> dict[str, str]:
    root = Path(__file__).resolve().parents[4]
    return {name: file_hash(plain_path(root / name)) for name in SOURCE_FILES}


def shanghai_decision(session: str, decision_at: str) -> str:
    """Match the Shanghai calendar date, independent of the input UTC offset.

    This does not certify an exchange trading calendar or a market cutoff time.
    Naive/future decisions and ISO forms outside the closed timestamp format
    are rejected rather than assigned an assumed timezone or precision.
    """
    canonical_day(session)
    require(type(decision_at) is str and re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})",
        decision_at) is not None, "THEME_AUDIT_DECISION_CLOCK")
    decision = clock(decision_at).astimezone(ZoneInfo(SESSION_TIMEZONE))
    require(decision.date().isoformat() == session, "THEME_AUDIT_DECISION_SESSION")
    return decision.isoformat()


class StrictThemeEvidence:
    """Pinned v1 evidence under the v2 Shanghai decision-date contract."""

    def __init__(self, root: Path, sha256: str):
        self.root = plain_path(root)
        self.pin = _pin(sha256)
        self._reader = ThemeEvidence(self.root)
        require(self._reader.pin == self.pin, "THEME_AUDIT_EVIDENCE_PIN")
        self._loaded_state = deepcopy(vars(self._reader))
        self.verify_unchanged()

    def verify_unchanged(self) -> None:
        require(vars(self._reader) == self._loaded_state and
                self.root == self._reader.root and self.pin == self._reader.pin,
                "THEME_AUDIT_READER_CHANGED")
        plain_path(self.root)
        plain_path(self._reader.path)
        for name in self._reader.files:
            plain_path(self.root / name)
        self._reader.verify_unchanged()

    def labels_at(self, instrument: str, session: str, decision_at: str) -> list[str] | None:
        require(mainboard_code(instrument), "THEME_AUDIT_MAINBOARD_INSTRUMENT")
        decision = shanghai_decision(session, decision_at)
        self.verify_unchanged()
        labels = self._reader.labels_at(instrument, session, decision)
        self.verify_unchanged()
        return labels

    def descriptor(self) -> dict[str, Any]:
        self.verify_unchanged()
        doc = read_json(self._reader.path)
        self.verify_unchanged()
        return {"root": str(self.root), "theme_evidence_sha256": self.pin,
                "taxonomy": doc["taxonomy"], "taxonomy_version": doc["taxonomy_version"],
                "themes": doc["themes"], "files": deepcopy(self._reader.files)}


def audit_theme_queries(request: dict[str, Any]) -> dict[str, Any]:
    """Validate closed queries and retain UNKNOWN versus explicit empty labels."""
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
            "THEME_AUDIT_LIVE_DISABLED")
    require(type(request) is dict and set(request) == {
        "schema_version", "session_timezone", "theme_evidence_root", "theme_evidence_sha256", "queries"
    } and request["schema_version"] == REQUEST_SCHEMA and
        request["session_timezone"] == SESSION_TIMEZONE and
        type(request["theme_evidence_root"]) is str and
        type(request["queries"]) is list and bool(request["queries"]), "THEME_AUDIT_REQUEST")
    value = deepcopy(request)
    before = source_pins()
    reader = StrictThemeEvidence(Path(value["theme_evidence_root"]), value["theme_evidence_sha256"])
    rows = []
    for query in value["queries"]:
        require(type(query) is dict and set(query) == {"instrument", "session", "decision_at"},
                "THEME_AUDIT_QUERY")
        decision = shanghai_decision(query["session"], query["decision_at"])
        labels = reader.labels_at(query["instrument"], query["session"], decision)
        rows.append({**query, "shanghai_decision_at": decision, "labels": labels,
                     "knowledge": "UNKNOWN" if labels is None else
                     "EXPLICIT_EMPTY" if not labels else "LABELS_AVAILABLE_UNCERTIFIED"})
    evidence = reader.descriptor()
    reader.verify_unchanged()
    require(request == value, "THEME_AUDIT_REQUEST_CHANGED_DURING_READ")
    require(source_pins() == before, "THEME_AUDIT_SOURCE_CHANGED_DURING_READ")
    body = dict(schema_version=SCHEMA, status="READONLY_CLOCK_AND_SOURCE_CHECKED_NOT_ADMITTED",
        request=value, request_file=None, source_sha256=before, evidence=evidence,
        session_timezone=SESSION_TIMEZONE, query_count=len(rows), rows=rows,
        exchange_calendar_certified=False, market_cutoff_certified=False,
        historical_pit_certified=False, security_theme_membership_independently_certified=False,
        complete_theme_coverage_certified=False, personal_economic_admission=False,
        research_submission_allowed=False, market_model_called=False, market_portfolio_run=False,
        services_started=False, paper_admission=False, live_trading_enabled=False, rolling_enabled=False,
        limitations=["SOURCE_CLOCK_CLAIMS_NOT_INDEPENDENTLY_CERTIFIED",
                     "SHANGHAI_DATE_CHECK_IS_NOT_EXCHANGE_CALENDAR_OR_CUTOFF_ADMISSION",
                     "UNKNOWN_MEMBERSHIP_MUST_NOT_BECOME_AN_EMPTY_SET",
                     "C1_STUDY_AND_MARKET_SUBMISSION_REMAIN_UNIMPLEMENTED",
                     "LEGACY_V1_ENTRY_RETAINS_OFFSET_DEPENDENT_SESSION_DATE_LIMITATION"])
    return {**body, "audit_id": digest(body)}


def _audit_request_file(path: Path) -> dict[str, Any]:
    path = plain_path(path)
    pin = file_hash(path)
    request = read_json(path)
    result = audit_theme_queries(request)
    require(file_hash(plain_path(path)) == pin, "THEME_AUDIT_REQUEST_FILE_CHANGED")
    body = {k: v for k, v in result.items() if k != "audit_id"}
    body["request_file"] = {"path": str(path), "sha256": pin}
    return {**body, "audit_id": digest(body)}


def create_theme_report(request_path: Path, output: Path) -> dict[str, Any]:
    """Create once, outside all readonly input roots; never emit a runnable task."""
    report = _audit_request_file(request_path)
    output = plain_path(output, exists=False)
    roots = [Path(__file__).resolve().parents[4], plain_path(request_path),
             plain_path(Path(report["request"]["theme_evidence_root"]))]
    require(all(output != root and not output.is_relative_to(root) and
                not root.is_relative_to(output) for root in roots), "THEME_AUDIT_OUTPUT_OVERLAPS_INPUT")
    write_once(output, report)
    return report


def verify_theme_report(path: Path, sha256: str) -> dict[str, Any]:
    """Verify an external output pin and reproduce the complete readonly result."""
    path = plain_path(path)
    pin = _pin(sha256)
    require(file_hash(path) == pin, "THEME_AUDIT_REPORT_PIN")
    report = read_json(path)
    require(report.get("schema_version") == SCHEMA and
            report.get("audit_id") == digest({k: v for k, v in report.items() if k != "audit_id"}) and
            type(report.get("request_file")) is dict and set(report["request_file"]) == {"path", "sha256"},
            "THEME_AUDIT_REPORT_IDENTITY")
    reference = report["request_file"]
    require(type(reference["path"]) is str and
            file_hash(plain_path(Path(reference["path"]))) == _pin(reference["sha256"]),
            "THEME_AUDIT_REQUEST_FILE_PIN")
    require(report == _audit_request_file(Path(reference["path"])), "THEME_AUDIT_REPORT_REPRODUCTION")
    require(file_hash(plain_path(path)) == pin, "THEME_AUDIT_REPORT_CHANGED_DURING_READ")
    return report
