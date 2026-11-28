"""Source-bound, deny-only regulatory risk for personal research.

Paired extraction text and its human review are trusted, pinned research inputs;
this runtime does not claim to re-extract PDFs or certify historical visibility.
An unmentioned instrument never obtains a listing or safety clearance here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import plain_path
from qtrade.research.unified_research_data import _pinned
from .contract import digest, mainboard_code
from .data_audit import _relative, canonical_day, clock
from .fees import require
from .observed_sources import MODE, ObservedPublicationEvidence

SCHEMA = "qtrade.personal-regulatory-risk-evidence.v1"
SPEC_PATH = "plans/personal/PERSONAL_REGULATORY_RISK_CONTRACT_SPEC_20261110.json"
SPEC_SHA256 = "d031221db552ad4f2b6953d66b0f3b0548551581081b07e4c63f9a8b3854a480"
SEMANTICS = {"PRELIMINARY_MAJOR_ILLEGAL_DELISTING_RISK", "CONFIRMED_MAJOR_ILLEGAL_DELISTING_OR_PROCEDURE",
             "ISSUANCE_FRAUD_DELISTING_PROCEDURE"}
KINDS = {"ISSUER_PRELIMINARY_DELISTING_RISK", "ISSUER_CONFIRMED_DELISTING_OR_PROCEDURE",
         "MULTI_ISSUER_CONFIRMED_DELISTING"}
MATERIALS = {"MANUALLY_REVIEWED_ACTUAL_ORIGINALS", "LABELLED_SYNTHETIC_FIXTURE"}
EVENT_FIELDS = {"event_id", "instrument", "publication_id", "issuer_name", "semantics",
                "issuer_text_source", "regulator_source", "regulator_kind",
                "issuer_risk_quote", "regulator_risk_quote"}


# Source documents stay small; full-panel runtime traces have a separate bound.
SOURCE_JSON_LIMIT = 16 * 1024**2
RUNTIME_JSON_LIMIT = 512 * 1024**2


def _read(path: Path, *, max_bytes: int = SOURCE_JSON_LIMIT) -> Any:
    require(path.stat().st_size <= max_bytes, "REGULATORY_INPUT_SIZE")
    def unique(pairs):
        require(len(pairs) == len(dict(pairs)), "REGULATORY_DUPLICATE_FIELD")
        return dict(pairs)
    def constant(_):
        raise ValueError("PERSONAL_REGULATORY_NONFINITE_JSON")
    return json.loads(path.read_text("utf-8"), object_pairs_hook=unique, parse_constant=constant)


def _normal(value: Any) -> str:
    require(type(value) is str, "REGULATORY_TEXT")
    return "".join(value.split())


class _Visible(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hidden = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _positive_sentence(text: str, quote: str, semantics: str) -> None:
    require(len(quote) >= 10 and quote in text, "REGULATORY_QUOTE_NOT_IN_ORIGINAL_TEXT")
    # A substring cut out of "not at risk" cannot become a positive statement.
    matches = [m.start() for m in re.finditer(re.escape(quote), text)]
    require(any((a == 0 or text[a - 1] in "。！？；") and
                (a + len(quote) == len(text) or quote[-1] in "。！？；") for a in matches),
            "REGULATORY_COMPLETE_SENTENCE_REQUIRED")
    require(not any(word in quote for word in ("不存在", "不涉及", "未涉及", "不触及", "未触及", "不可能", "不会", "并非")),
            "REGULATORY_NEGATIVE_OR_AMBIGUOUS_QUOTE")
    if semantics != "PRELIMINARY_MAJOR_ILLEGAL_DELISTING_RISK":
        require(not any(word in quote for word in ("如果", "若", "如根据", "如后续", "如公司", "一旦", "将触及")),
                "REGULATORY_CONDITIONAL_IS_NOT_CONFIRMED")
    if semantics == "ISSUANCE_FRAUD_DELISTING_PROCEDURE":
        require("欺诈发行" in quote and "退市" in quote and any(s in quote for s in ("启动", "触及", "实施")),
                "REGULATORY_ISSUANCE_RISK_TEXT")
    else:
        require("重大违法强制退市" in quote, "REGULATORY_EXPLICIT_DELISTING_RISK_TEXT")
        uncertain = any(s in quote for s in ("可能", "涉嫌", "预计"))
        require(uncertain if semantics == "PRELIMINARY_MAJOR_ILLEGAL_DELISTING_RISK" else
                not uncertain and any(s in quote for s in ("触及", "启动", "实施")), "REGULATORY_SEMANTICS_TEXT")


@dataclass(frozen=True)
class RegulatoryEvent:
    event_id: str
    instrument: str
    publication_id: str
    issuer_name: str
    semantics: str
    available_by: str
    issuer_text_source: str
    regulator_source: str
    regulator_kind: str
    issuer_risk_quote: str
    regulator_risk_quote: str


class RegulatoryEvidence:
    def __init__(self, root: Path, expected_sha256: str):
        self.root = plain_path(root)
        self.path = self.root / "regulatory-risk-evidence.json"
        require(file_hash(self.path) == expected_sha256, "REGULATORY_EVIDENCE_PIN")
        self.expected_sha256 = expected_sha256
        self.spec_path = Path(__file__).resolve().parents[4] / SPEC_PATH
        require(file_hash(self.spec_path) == SPEC_SHA256, "REGULATORY_FROZEN_SPEC_PIN")
        value = _read(self.path)
        require(type(value) is dict and set(value) == {"schema_version", "purpose", "material_kind",
                "research_spec_sha256", "publication_evidence", "files", "events"} and
                value["schema_version"] == SCHEMA and value["purpose"] == MODE and
                value["material_kind"] in MATERIALS and value["research_spec_sha256"] == SPEC_SHA256 and
                type(value["files"]) is dict and type(value["events"]) is list and value["events"],
                "REGULATORY_CLOSED_DOCUMENT")
        self.material_kind = value["material_kind"]
        self.files = value["files"]
        reference = value["publication_evidence"]
        require(type(reference) is dict and set(reference) == {"root", "sha256"}, "REGULATORY_PUBLICATION_REFERENCE")
        _relative(reference["root"])
        publication_root = plain_path(self.root / reference["root"])
        require(publication_root != self.root and publication_root.is_relative_to(self.root), "REGULATORY_PUBLICATION_ROOT")
        require(_read(publication_root / "publication-evidence.json")["schema_version"] ==
                "qtrade.personal-observed-publication.v2", "REGULATORY_OFFICIAL_QUERY_REQUIRED")
        self.publications = ObservedPublicationEvidence(publication_root, reference["sha256"])
        for name in self.files:
            _relative(name)
            plain_path(_pinned(self.root, name, self.files))
        events = []
        used = set()
        ids = set()
        for item in value["events"]:
            require(type(item) is dict and set(item) == EVENT_FIELDS and
                    all(type(v) is str and v.strip() == v and bool(v) for v in item.values()), "REGULATORY_EVENT_FIELDS")
            require(item["event_id"] not in ids and mainboard_code(item["instrument"]) and
                    len(item["issuer_name"]) >= 3 and item["semantics"] in SEMANTICS and
                    item["regulator_kind"] in KINDS, "REGULATORY_EVENT_SCOPE")
            ids.add(item["event_id"])
            require((item["regulator_kind"] == "ISSUER_PRELIMINARY_DELISTING_RISK") ==
                    (item["semantics"] == "PRELIMINARY_MAJOR_ILLEGAL_DELISTING_RISK"), "REGULATORY_SOURCE_SEMANTICS_KIND")
            require(item["publication_id"] in self.publications.entries, "REGULATORY_PUBLICATION_ID")
            pub = self.publications.entries[item["publication_id"]]
            require(pub.instrument == item["instrument"] and pub.first_public_at is None and
                    pub.historical_system_availability_proved is False, "REGULATORY_SECURITY_OR_CLOCK")
            names = [item["issuer_text_source"], item["regulator_source"]]
            require(len(set(names)) == 2 and all(name in self.files for name in names), "REGULATORY_EVENT_SOURCES")
            used.update(names)
            reviewed = _read(self.root / names[0])
            require(type(reviewed) is dict and set(reviewed) == {"schema_version", "notice_sha256", "notice_bytes",
                    "left_pages", "right_pages", "extractors", "identity_and_risk_regions_reviewed"} and
                    reviewed["schema_version"] == "qtrade.reviewed-issuer-text.v1" and
                    reviewed["notice_sha256"] == pub.notice_sha256 and reviewed["notice_bytes"] == pub.notice_bytes and
                    reviewed["identity_and_risk_regions_reviewed"] is True, "REGULATORY_REVIEW_BINDING")
            a, b = reviewed["left_pages"], reviewed["right_pages"]
            require(type(a) is list and type(b) is list and len(a) == len(b) and a and
                    all(type(x) is str for x in a + b) and
                    all(_normal(x) == _normal(y) for x, y in zip(a, b)), "REGULATORY_DUAL_TEXT_REVIEW")
            decoders = reviewed["extractors"]
            expected = ["PyMuPDF", "pypdf"] if self.material_kind == "MANUALLY_REVIEWED_ACTUAL_ORIGINALS" else ["SYNTHETIC_LEFT", "SYNTHETIC_RIGHT"]
            require(type(decoders) is list and len(decoders) == 2 and
                    all(type(d) is dict and set(d) == {"name", "version"} and type(d["version"]) is str and d["version"] for d in decoders) and
                    [d["name"] for d in decoders] == expected, "REGULATORY_EXTRACTION_MODE")
            text = _normal("".join(a))
            header = re.search(r"(?:证券|股票)代码[:：]([0-9]{6})", _normal(a[0]))
            require(header is not None and header.group(1) == item["instrument"][2:] and
                    item["issuer_name"] in text, "REGULATORY_ISSUER_IDENTITY")
            issuer_quote = _normal(item["issuer_risk_quote"])
            _positive_sentence(text, issuer_quote, item["semantics"])
            regulator = _read(self.root / names[1])
            require(type(regulator) is dict and {"url", "title", "contentHtml", "publishedTimeStr"} <= set(regulator),
                    "REGULATORY_REGULATOR_RECORD")
            url = regulator["url"]
            require(type(url) is str, "REGULATORY_REGULATOR_AUTHORITY")
            parsed = urlsplit("https:" + url if url.startswith("//") else url)
            require(parsed.scheme == "https" and parsed.hostname == "www.csrc.gov.cn" and
                    parsed.username is parsed.password is None and not parsed.fragment and
                    parsed.path.startswith("/csrc/") and parsed.path.endswith("/content.shtml"), "REGULATORY_REGULATOR_AUTHORITY")
            parser = _Visible()
            parser.feed(regulator["contentHtml"])
            regulator_text = _normal("".join(parser.parts))
            require(item["issuer_name"] in regulator_text, "REGULATORY_REGULATOR_SUBJECT")
            regulator_quote = _normal(item["regulator_risk_quote"])
            require(item["issuer_name"] in regulator_quote, "REGULATORY_QUOTE_SUBJECT")
            _positive_sentence(regulator_text, regulator_quote, item["semantics"])
            # A later corroboration cannot silently become an earlier issuer bound.
            require(canonical_day(regulator["publishedTimeStr"][:10]) <= pub.publication_by_date,
                    "REGULATORY_CORROBORATION_AFTER_ISSUER_BOUND")
            events.append(RegulatoryEvent(**{**item, "issuer_risk_quote": issuer_quote,
                "regulator_risk_quote": regulator_quote, "available_by": pub.publication_upper_bound}))
        require(used == set(self.files), "REGULATORY_UNREFERENCED_SOURCE")
        self.events = tuple(sorted(events, key=lambda e: e.event_id))
        self.identity = digest(self.descriptor())
        self.verify_unchanged()

    def descriptor(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA, "purpose": MODE, "material_kind": self.material_kind,
                "evidence_sha256": self.expected_sha256, "research_spec_sha256": SPEC_SHA256,
                "files": self.files, "events": [asdict(e) for e in self.events],
                "publications": {k: asdict(v) for k, v in sorted(self.publications.entries.items())},
                "manual_text_review_is_not_runtime_pdf_reextraction": True,
                "absence_is_not_clearance": True, "historical_pit_certified": False,
                "personal_economic_admission": False, "live_trading_enabled": False}

    def verify_unchanged(self) -> None:
        require(file_hash(self.path) == self.expected_sha256 and file_hash(self.spec_path) == SPEC_SHA256 and
                self.identity == digest(self.descriptor()), "REGULATORY_EVIDENCE_CHANGED")
        for name in self.files:
            plain_path(_pinned(self.root, name, self.files))
        self.publications.verify_unchanged()


@dataclass(frozen=True)
class ForwardRegulatoryObservation:
    signal_session: str
    available_at: str
    archive: RegulatoryEvidence


class ForwardRegulatoryEvidence:
    """Reconstruct known deny facts from the archive actually sealed each day."""

    def __init__(self, observations: dict[str, ForwardRegulatoryObservation]):
        days = tuple(observations)
        require(bool(days) and days == tuple(sorted(set(days))), "FORWARD_REGULATORY_EVIDENCE_DAYS")
        require(all(type(row) is ForwardRegulatoryObservation and type(row.archive) is RegulatoryEvidence
                    for row in observations.values()), "FORWARD_REGULATORY_OBSERVATION_TYPE")
        materials = {row.archive.material_kind for row in observations.values()}
        require(len(materials) == 1, "FORWARD_REGULATORY_EVIDENCE_MATERIAL")
        self.material_kind, = materials
        self.observations = MappingProxyType(dict(observations))
        self._archives = tuple(dict.fromkeys(row.archive for row in observations.values()))
        facts, active, day_pins = {}, {}, {}
        for day, row in observations.items():
            require(canonical_day(day) == day and canonical_day(row.signal_session) == row.signal_session
                    and row.signal_session < day, "FORWARD_REGULATORY_EVIDENCE_DAYS")
            cutoff = clock(row.available_at)
            require(clock(row.signal_session + "T15:00:00+08:00") <= cutoff
                    < datetime.fromisoformat(day + "T09:15:00+08:00"), "FORWARD_REGULATORY_OBSERVATION_CLOCK")
            for event in row.archive.events:
                publication = row.archive.publications.entries[event.publication_id]
                require(max(clock(publication.index_observed_at), clock(publication.notice_observed_at))
                        <= cutoff, "FORWARD_REGULATORY_NOTICE_OBSERVED_AFTER_SEAL")
                fingerprint = digest({
                    "event": asdict(event), "notice_sha256": publication.notice_sha256,
                    "regulator_sha256": row.archive.files[event.regulator_source]["sha256"],
                })
                previous = facts.get(event.event_id)
                require(previous is None or previous[0] == fingerprint, "FORWARD_REGULATORY_EVENT_REDEFINED")
                facts[event.event_id] = (fingerprint, event)
            active[day] = tuple(value[1] for _, value in sorted(facts.items()))
            day_pins[day] = tuple(value[0] for _, value in sorted(facts.items()))
        self._active = MappingProxyType(active)
        self._event_pins = MappingProxyType(day_pins)
        self.expected_sha256 = digest(self.descriptor()["observations"])
        self.identity = digest(self.descriptor())

    def day_descriptor(self, session: str) -> dict[str, Any]:
        row = self.observations[session]
        return {"signal_session": row.signal_session, "available_at": row.available_at,
                "archive_sha256": row.archive.expected_sha256, "archive_id": row.archive.identity,
                "known_event_sha256": self._event_pins[session]}

    def descriptor(self) -> dict[str, Any]:
        return {
            "schema_version": "qtrade.personal-forward-regulatory-evidence.v1",
            "material_kind": self.material_kind,
            "observations": {day: self.day_descriptor(day) for day in self.observations},
        }

    def prefix(self, sessions: list[str]) -> ForwardRegulatoryEvidence:
        days = tuple(self.observations)
        require(tuple(sessions) == days[:len(sessions)] and bool(sessions),
                "FORWARD_REGULATORY_CONTIGUOUS_PREFIX_REQUIRED")
        return self if len(sessions) == len(days) else ForwardRegulatoryEvidence(
            {day: self.observations[day] for day in sessions}
        )

    def verify_unchanged(self) -> None:
        for archive in self._archives:
            archive.verify_unchanged()
        descriptor = self.descriptor()
        require(self.expected_sha256 == digest(descriptor["observations"])
                and self.identity == digest(descriptor), "FORWARD_REGULATORY_EVIDENCE_CHANGED")


class RegulatoryGuard:
    def __init__(self, evidence: RegulatoryEvidence | ForwardRegulatoryEvidence, calendar: list[str],
                 sessions: list[str]):
        require(type(evidence) in (RegulatoryEvidence, ForwardRegulatoryEvidence), "REGULATORY_EVIDENCE_TYPE")
        require(calendar == sorted(set(calendar)) and all(canonical_day(d) == d for d in calendar) and
                sessions == sorted(set(sessions)) and bool(sessions) and set(sessions) <= set(calendar), "REGULATORY_CALENDAR")
        offsets = [calendar.index(d) for d in sessions]
        require(offsets[0] > 0 and offsets == list(range(offsets[0], offsets[-1] + 1)), "REGULATORY_EXECUTION_SCOPE")
        self.evidence = evidence.prefix(sessions) if type(evidence) is ForwardRegulatoryEvidence else evidence
        self.calendar = tuple(calendar)
        self.sessions = tuple(sessions)
        self.identity = digest(self.descriptor())
        self.checks = []

    def descriptor(self) -> dict[str, Any]:
        return {"schema_version": "qtrade.personal-regulatory-guard.v1", "evidence_id": self.evidence.identity,
                "evidence_sha256": self.evidence.expected_sha256, "research_spec_sha256": SPEC_SHA256,
                "calendar": list(self.calendar), "execution_sessions": list(self.sessions)}

    def decision_evidence(self, session: str):
        signal = self.calendar[self.calendar.index(session) - 1]
        if type(self.evidence) is ForwardRegulatoryEvidence:
            observed = self.evidence.observations[session]
            require(observed.signal_session == signal, "FORWARD_REGULATORY_SIGNAL_SESSION")
            return signal, observed.available_at, self.evidence._active[session]
        return signal, signal + "T23:59:59.999999+08:00", self.evidence.events

    def check(self, code: str, session: str, phase: str) -> dict[str, Any]:
        self.evidence.verify_unchanged()
        return self._check(code, session, phase)

    def candidates(self, codes: list[str], session: str) -> list[dict[str, Any]]:
        """One synchronous candidate batch shares one complete source verification."""
        self.evidence.verify_unchanged()
        require(len(codes) == len(set(codes)), "REGULATORY_DUPLICATE_CANDIDATE")
        return [self._check(code, session, "CANDIDATE") for code in codes]

    def _check(self, code: str, session: str, phase: str) -> dict[str, Any]:
        require(self.identity == digest(self.descriptor()) and session in self.sessions and mainboard_code(code) and
                phase in {"CANDIDATE", "DIRECT_BUY", "NATIVE_FILL"}, "REGULATORY_GUARD_SCOPE")
        signal, cutoff, events = self.decision_evidence(session)
        ids = sorted(event.event_id for event in events
                     if event.instrument == code and clock(event.available_by) <= clock(cutoff))
        result = {"instrument": code, "session": session, "signal_session": signal, "decision_cutoff": cutoff,
                  "phase": phase, "guard_id": self.identity, "event_ids": ids, "blocked": bool(ids),
                  "state": "KNOWN_REGULATORY_RISK_DENY_NEW_BUY" if ids else "NO_ACCEPTED_NOTICE_IN_DECLARED_SCOPE_NOT_CLEARANCE"}
        self.checks.append(result)
        return result

    def report(self) -> dict[str, Any]:
        body = {**self.descriptor(), "guard_id": self.identity, "checks": self.checks,
                "personal_economic_admission": False, "historical_pit_certified": False,
                "live_trading_enabled": False}
        return {**body, "regulatory_audit_id": digest(body)}


def reconcile_regulatory_risk(root: Path, evidence: RegulatoryEvidence | ForwardRegulatoryEvidence,
                              calendar: list[str], sessions: list[str]) -> dict[str, Any]:
    """Recompute clocks and every denied/filled buy from the pinned event facts."""
    evidence.verify_unchanged()
    saved = _read(root / "regulatory-risk-audit.json", max_bytes=RUNTIME_JSON_LIMIT)
    guard = RegulatoryGuard(evidence, calendar, sessions)
    require(saved["regulatory_audit_id"] == digest({k: v for k, v in saved.items() if k != "regulatory_audit_id"}) and
            saved["guard_id"] == guard.identity and
            all(saved[k] == v for k, v in guard.descriptor().items()), "REGULATORY_AUDIT_BINDING")
    decisions = _read(root / "decisions.json", max_bytes=RUNTIME_JSON_LIMIT)["decisions"]
    orders = _read(root / "execution-orders.json", max_bytes=RUNTIME_JSON_LIMIT)["orders"]
    def independently_check(row):
        session, code = row["session"], row["instrument"]
        require(session in sessions and mainboard_code(code), "REGULATORY_REPLAY_SCOPE")
        signal, cutoff, events = guard.decision_evidence(session)
        active = sorted(event.event_id for event in events
                        if event.instrument == code and clock(event.available_by) <= clock(cutoff))
        require(row["signal_session"] == signal and row["decision_cutoff"] == cutoff and
                row["guard_id"] == guard.identity and row["event_ids"] == active and
                type(row["blocked"]) is bool and row["blocked"] == bool(active), "REGULATORY_REPLAY_CLOCK_OR_DECISION")
        return bool(active)
    for row in saved["checks"]:
        require(row["phase"] in {"CANDIDATE", "DIRECT_BUY", "NATIVE_FILL"}, "REGULATORY_REPLAY_PHASE")
        independently_check(row)
    candidate_rows = []
    for decision in decisions:
        require(decision.get("regulatory_guard_id") == guard.identity, "REGULATORY_DECISION_ID")
        checked = decision["regulatory_checks"]
        require(all(row["phase"] == "CANDIDATE" and row["session"] == decision["session"] for row in checked),
                "REGULATORY_CANDIDATE_TRACE")
        candidate_rows.extend(checked)
        require(len({row["instrument"] for row in checked}) == len(checked), "REGULATORY_CANDIDATE_DUPLICATE")
        require([row["instrument"] for row in checked] == decision["regulatory_ranked_mainboard_candidates"],
                "REGULATORY_CANDIDATE_COVERAGE")
        selected = set(decision.get("score_selected_before_affordability", [])) - set(decision["held_names"])
        require(selected <= {row["instrument"] for row in checked}, "REGULATORY_UNCHECKED_SELECTION")
        for row in checked:
            require(not independently_check(row) or row["instrument"] not in selected, "REGULATORY_FILTER_BEFORE_TOPK")
    require(candidate_rows == [r for r in saved["checks"] if r["phase"] == "CANDIDATE"], "REGULATORY_CANDIDATE_LOG")
    direct = []
    for order in orders:
        if order["direction"] != 1:
            continue
        row = order.get("regulatory_check")
        require(type(row) is dict and row["phase"] == "DIRECT_BUY" and row["instrument"] == order["instrument"] and
                row["session"] == order["session"], "REGULATORY_DIRECT_BUY_TRACE")
        blocked = independently_check(row)
        require(not blocked or (order["raw_shares"] == 0 and order["trade_value"] == 0 and order["fee"] == 0 and
                order["rejection"] == "REGULATORY_RISK_NEW_BUY"), "REGULATORY_EXECUTED_BUY_PROHIBITED")
        direct.append(row)
    require(direct == [r for r in saved["checks"] if r["phase"] == "DIRECT_BUY"], "REGULATORY_DIRECT_LOG")
    native = [r for r in saved["checks"] if r["phase"] == "NATIVE_FILL"]
    available = list(direct)
    for row in native:
        require(not independently_check(row), "REGULATORY_NATIVE_FILL_PROHIBITED")
        counterpart = {**row, "phase": "DIRECT_BUY"}
        require(counterpart in available, "REGULATORY_UNBOUND_NATIVE_FILL")
        available.remove(counterpart)
    for order in orders:
        if order["direction"] == 1 and order["raw_shares"] > 0:
            require({**order["regulatory_check"], "phase": "NATIVE_FILL"} in native,
                    "REGULATORY_UNCHECKED_ACTUAL_FILL")
    return {"schema_version": "qtrade.personal-regulatory-independent-reconciliation.v1",
            "guard_id": guard.identity, "evidence_id": guard.evidence.identity,
            "regulatory_audit_id": saved["regulatory_audit_id"],
            "candidate_checks": len(candidate_rows), "direct_buy_checks": len(direct),
            "native_fill_checks": len(native),
            "independent_source_clocks_and_buy_constraints_reconciled": True,
            "personal_economic_admission": False, "historical_pit_certified": False, "live_trading_enabled": False}
