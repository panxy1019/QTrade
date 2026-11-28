"""Bounded multi-account display from pinned original documents, without a Book.

Reuse audit: the existing fixed-factor reader retains its complete v1 validation.
Its physical document reader and Decimal accounting projection are reused for
Ridge's distinct original profile/candidate/packet/observation schemas. No executor
admission, source-context capture, database access or account action is performed.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import candidate_forward as documents
from qtrade.research import observed_paper_view as old
from qtrade.research.workflow import digest

INDEX_SCHEMA = "qtrade.paper-account-index.v1"
SCHEMA = "qtrade.paper-accounts-view.v1"
ACCOUNT_SCHEMA = "qtrade.paper-account-view.v2"
ACCOUNT_LIMIT = 10
INDEX_LIMIT = 32_000
KINDS = {"FIXED_FACTOR", "FACTOR_RIDGE"}
_ERRORS = (OSError, ValueError, TypeError, KeyError, ArithmeticError, RuntimeError)


def _require(condition: bool) -> None:
    old._require(condition)


def _instant(value: Any) -> datetime:
    _require(type(value) is str and len(value) <= 50)
    stamp = datetime.fromisoformat(value)
    _require(stamp.tzinfo is not None and stamp.utcoffset() is not None)
    return stamp


def _factor(value: Any) -> dict[str, Any]:
    _require(type(value) is dict and set(value) == {
        "factor_id", "factor_version", "definition_sha256"})
    old._text(value["factor_id"])
    _require(old._hash(value["factor_version"]) and old._hash(value["definition_sha256"]))
    return dict(value)


def _scope(value: Any) -> list[str]:
    _require(type(value) is list and len(value) == 5 and value == sorted(set(value))
             and all(type(s) is str and re.fullmatch(r"(?:SH60|SZ00)\d{4}", s) for s in value))
    return list(value)


def _ridge_account(evidence: old._Evidence, path: Path,
                   identity: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    profile = evidence.document(path, expected=identity)
    _require(profile.get("schema_version") == "qtrade.ridge-candidate-owner-profile.v1")
    candidate = evidence.document(Path(profile["candidate_path"]), old.FILE_LIMIT,
                                  profile["candidate_file_sha256"])
    _require(candidate.get("schema_version") == "qtrade.frozen-ridge-paper-candidate.v1")
    old._identity(candidate)
    model = candidate["model"]
    _require(type(model) is dict and set(model) == {
        "root", "experiment_id", "specification_sha256", "manifest_sha256", "instruments",
        "ordered_factor_refs"})
    _require(type(model["experiment_id"]) is str
             and re.fullmatch(r"factor-model-[a-f0-9]{32}", model["experiment_id"]) is not None
             and all(old._hash(model[k]) for k in (
                 "specification_sha256", "manifest_sha256")))
    scope = _scope(model["instruments"])
    refs = model["ordered_factor_refs"]
    _require(type(refs) is list and len(refs) == 3)
    refs = [_factor(value) for value in refs]
    _require(len({value["factor_id"] for value in refs}) == 3)
    contract = old._checked(candidate["research_contract"])
    _require(contract.get("schema_version") in {
        "qtrade.signal-portfolio-contract.v1", "qtrade.signal-portfolio-contract.v2"}
             and contract.get("signal_kind") == "FACTOR_RIDGE"
             and contract["instruments"] == scope and contract["common_feature_refs"] == refs
             and all(contract["model_ref"][k] == model[k] for k in (
                 "experiment_id", "specification_sha256", "manifest_sha256")))
    _require(profile["candidate_id"] == candidate["candidate_id"]
             and profile["candidate_sha256"] == candidate["evidence_sha256"]
             and profile["instruments"] == scope
             and profile["instruments_sha256"] == digest(scope)
             and old._hash(profile["source_revision"], 40)
             and old._hash(candidate["source_revision"], 40)
             and candidate["knowledge_policy"] in {
                 "ROW_DUAL_CLOCK", "FROZEN_READY_SYSTEM_OBSERVATION"})
    cash = old._decimal(candidate["opening_cash"], Decimal(0))
    _require(Decimal(cash) > 0)
    return profile, candidate, {
        "candidate_id": candidate["candidate_id"],
        "candidate_sha256": candidate["evidence_sha256"],
        "source_revision": candidate["source_revision"],
        "knowledge_policy": candidate["knowledge_policy"], "signal_kind": "FACTOR_RIDGE",
        "factor_ref": None,
        "model_ref": {**{k: model[k] for k in (
            "experiment_id", "specification_sha256", "manifest_sha256")},
            "ordered_factor_refs": refs},
        "instruments": scope, "planned_initial_cash": cash,
    }


def _packet(packet: dict[str, Any], candidate: dict[str, Any], day: str) -> dict[str, Any]:
    """Bind the original packet to its pure reconstructed target, without a Book."""
    _require(packet.get("schema_version") == "qtrade.frozen-ridge-forward-target.v1"
             and packet["candidate_id"] == candidate["candidate_id"]
             and packet["candidate_sha256"] == candidate["evidence_sha256"])
    signal = packet["signal"]
    _require(type(signal) is dict)
    receipt = old._checked(signal["ridge_receipt"])
    expected_schema = "qtrade.daily-ridge-signal." + (
        "v2" if candidate["knowledge_policy"] == "FROZEN_READY_SYSTEM_OBSERVATION" else "v1")
    model = candidate["model"]
    _require(receipt["schema_version"] == expected_schema
             and receipt["model_id"] == model["experiment_id"]
             and receipt["model_specification_sha256"] == model["specification_sha256"]
             and receipt["model_manifest_sha256"] == model["manifest_sha256"]
             and receipt["ordered_factor_refs"] == model["ordered_factor_refs"]
             and receipt["instruments"] == model["instruments"]
             and receipt["source_revision"] == candidate["source_revision"]
             and receipt["knowledge_policy"] == candidate["knowledge_policy"]
             and receipt["feature_columns"] == ["F000", "F001", "F002"]
             and type(receipt["label_horizon_sessions"]) is int
             and receipt["label_horizon_sessions"] == 0
             and all(receipt[k] is False for k in (
                 "new_labels_read", "new_model_or_processor_fit", "portfolio_or_target_created",
                 "paper_admission", "model_activation", "source_row_publication_clocks_certified")))
    binding = old._checked(receipt["data_binding"], "qtrade.qlib-research-data-binding.v1")
    _require(all(old._hash(binding[k]) for k in (
        "data_version_id", "manifest_sha256", "ready_event_id")))
    actual_end = old._day(binding["actual_end"])
    _require(actual_end == receipt["session"] and actual_end < day
             and actual_end > old._day(candidate["research_scope_end"]))
    target = documents._target(packet["forward_target"])
    _require(target.identity == packet["target_id"]
             and target.strategy_id == "ridge-candidate-" + candidate["candidate_id"]
             and target.signal_id == digest(signal)
             and target.data_version == binding["data_version_id"]
             and target.source_revision == candidate["source_revision"]
             and target.execution_at == _instant(signal["execution_at"])
             and target.execution_at.date().isoformat() == day
             and target.generated_at == old._stamp(signal["generated_at"])
             and target.limitations == tuple(candidate["limitations"]))
    rows = receipt["rows"]
    _require(type(rows) is list and len(rows) <= 5)
    symbols = [row["instrument"] for row in rows]
    _require(symbols == sorted(set(symbols)) and set(symbols) <= set(model["instruments"])
             and receipt["state"] == ("SCORED" if rows else "NO_SIGNAL"))
    scores = []
    for row in rows:
        _require(type(row["features"]) is list and len(row["features"]) == 3)
        for value in row["features"]:
            old._decimal(value)
        scores.append((row["instrument"], Decimal(old._decimal(row["score"]))))
    if rows:
        _require(packet["forward_target"]["action"] == "TOPK_DROPOUT"
                 and target.scores == tuple(scores)  # type: ignore[attr-defined]
                 and target.score_session.isoformat() == actual_end  # type: ignore[attr-defined]
                 and packet["forward_target"]["policy"] == candidate["policy"]
                 and packet["forward_target"]["native_runtime"] == candidate["native_runtime"])
        lineage = receipt["forecast_lineage"]
        _require(type(lineage) is dict and lineage["model_id"] == model["experiment_id"]
                 and lineage["model_root"] == model["root"]
                 and lineage["model_manifest_sha256"] == model["manifest_sha256"]
                 and lineage["model_specification_sha256"] == model["specification_sha256"]
                 and lineage["ordered_factor_refs"] == model["ordered_factor_refs"]
                 and lineage["prediction_rows"] == len(rows)
                 and all(lineage[k] is False for k in (
                     "label_used_for_prediction", "model_fit_performed",
                     "new_processor_fit_performed", "pickle_loaded")))
        _require(old._stamp(receipt["started_at"]) <= old._stamp(lineage["computed_at"])
                 <= old._stamp(receipt["completed_at"]))
    else:
        _require(packet["forward_target"]["action"] == "MARK_ONLY"
                 and receipt["forecast_lineage"] is None)
    admission = signal["ready_admission"]
    event = old._checked(json.loads(admission["event"]["payload"], object_pairs_hook=old._pairs))
    _require(event["evidence_sha256"] == admission["event"]["event_id"] == binding["ready_event_id"]
             and event["kind"] == "QLIB_DATA_READY"
             and event["version_id"] == admission["version"]["version_id"]
             == binding["data_version_id"]
             and event["manifest_sha256"] == admission["version"]["manifest_sha256"]
             == binding["manifest_sha256"]
             and event["actual_end"] == admission["version"]["actual_end"] == actual_end
             and event["admitted_at"] == admission["version"]["admitted_at"]
             == receipt["ready_admitted_at"])
    _require(old._stamp(receipt["ready_admitted_at"]) <= old._stamp(receipt["started_at"])
             <= old._stamp(receipt["completed_at"]) <= target.generated_at
             <= old._stamp(packet["frozen_at"]) <= old._stamp(packet["commit_checked_at"])
             < target.execution_at)
    _require(old._hash(signal["calendar_sha256"]) and old._hash(signal["version_file_sha256"]))
    return {"target_id": packet["target_id"], "session": day, "version_binding": {
        "data_version_id": binding["data_version_id"], "actual_end": actual_end,
        "generated_at": signal["generated_at"], "execution_at": signal["execution_at"],
        "frozen_at": packet["frozen_at"], "commit_checked_at": packet["commit_checked_at"],
        "packet_sha256": packet["evidence_sha256"],
    }}


def _observation(report: dict[str, Any], packet: dict[str, Any], envelope: dict[str, Any],
                 account: dict[str, Any], day: str) -> dict[str, Any]:
    _require(report.get("schema_version") == "qtrade.ridge-candidate-observation-report.v1"
             and report.get("state") == "OBSERVED"
             and report["candidate_id"] == account["candidate_id"]
             and report["packet_sha256"] == packet["evidence_sha256"]
             and report["observation"] == envelope
             and report["account_start_action"] is False
             and report["account_recovery_action"] is False)
    _require(envelope["schema_version"] == "qtrade.frozen-ridge-observation.v1"
             and envelope["candidate_id"] == account["candidate_id"])
    proof = old._checked(report["inputs"], "qtrade.ridge-candidate-inputs.v1")
    _require(proof["candidate_id"] == account["candidate_id"] and proof["session"] == day
             and proof["collection_action"] is False and proof["account_action"] is False
             and old._stamp(proof["started_at"]) <= old._stamp(proof["completed_at"])
             <= old._stamp(report["completed_at"]))
    row = envelope["observation"]
    target = packet["forward_target"]
    _require(type(row) is dict and type(row["schema_version"]) is int
             and row["schema_version"] == 1 and row["mode"] == "PAPER"
             and row["status"] in {"PAPER_OBSERVED", "PAPER_MARK_ONLY"}
             and row["LIVE_TRADING_ENABLED"] is False
             and row["execution_kind"] == "SIMULATED_END_OF_DAY_OPEN_PRICE"
             and row["strategy_id"] == "ridge-candidate-" + account["candidate_id"]
             and row["source_revision"] == account["source_revision"]
             and row["session"] == day
             and row["target_id"] == envelope["target_id"] == report["target_id"]
             == packet["target_id"]
             and row["signal_id"] == target["signal_id"]
             and row["data_version"] == target["data_version"]
             and row["calendar_evidence"] == packet["signal"]["calendar_sha256"]
             and old._hash(row["market_evidence"])
             and old._stamp(row["observed_at"]) <= old._stamp(report["completed_at"]))
    return old._accounting(row, account)


def _run(evidence: old._Evidence, root: Path, profile: dict[str, Any], identity: str,
         candidate: dict[str, Any], account: dict[str, Any], result: dict[str, Any]) -> None:
    lifecycle = result["lifecycle"]
    entries = {p.name: p for p in evidence.entries(root)}
    terminal = None
    if "owner-terminal.json" in entries:
        terminal = evidence.document(entries["owner-terminal.json"])
        _require(terminal.get("schema_version") == "qtrade.ridge-candidate-owner-terminal.v1"
                 and terminal["state"] == "HALTED"
                 and terminal["candidate_id"] == account["candidate_id"]
                 and terminal["profile_sha256"] == identity
                 and terminal["automatic_recovery"] is False
                 and terminal["existing_store_restart_permitted"] is False)
        old._stamp(terminal["at"])
        lifecycle.update(state="HALTED", process_state="HALTED",
                         terminal_reason=old._reason(terminal["reason"]),
                         reconciliation_required=True)
    intent = evidence.document(root / "owner-intent.json")
    _require(intent["schema_version"] == "qtrade.ridge-candidate-owner-intent.v1"
             and intent["candidate_id"] == account["candidate_id"]
             and intent["profile_sha256"] == identity
             and intent["source_revision"] == profile["source_revision"]
             and all(intent[k] is False for k in (
                 "existing_store_adoption", "automatic_recovery", "collection_action")))
    previous = old._stamp(intent["started_at"])
    observed: dict[str, tuple[str, datetime]] = {}
    targets: dict[str, dict[str, Any]] = {}
    target_entries = evidence.entries(root / "targets") if "targets" in entries else []
    for path in target_entries:
        day = old._day(path.stem)
        _require(path.name == day + ".json")
        packet = evidence.document(path, old.FILE_LIMIT)
        targets[day] = packet
        _packet(packet, candidate, day)
    reports = evidence.entries(root / "reports") if "reports" in entries else []
    _require(bool(reports) or terminal is not None)
    reported_targets: set[str] = set()
    for number, path in enumerate(reports, 1):
        report = evidence.document(path)
        state = report["state"]
        _require(state in old.STATES and path.name == f"{number:08d}-{state}.json"
                 and report["schema_version"] == "qtrade.ridge-candidate-owner-status.v1"
                 and report["candidate_id"] == account["candidate_id"]
                 and report["profile_sha256"] == identity
                 and report["source_revision"] == profile["source_revision"]
                 and type(report["running"]) is bool and report["automatic_recovery"] is False
                 and report["collection_action"] is False)
        at = old._stamp(report["at"])
        _require(at >= previous)
        previous = at
        lifecycle.update(last_report_state=state, last_report_at=report["at"])
        detail = report["detail"]
        _require(type(detail) is dict)
        if state == "TARGET_FROZEN_AWAIT_OPEN":
            day = old._day(detail["session"])
            _require(day in targets)
            packet = targets[day]
            _require(detail.get("target_id") in {None, packet["target_id"]})
            _require(old._stamp(packet["commit_checked_at"]) <= at)
            result["target"] = _packet(packet, candidate, day)
            reported_targets.add(day)
        elif state == "OBSERVED":
            day = old._day(detail["session"])
            _require(day not in observed and old._hash(detail["report_sha256"]))
            observed[day] = detail["report_sha256"], at
        elif state == "HALTED":
            lifecycle.update(state="HALTED", process_state="HALTED",
                             terminal_reason=old._reason(detail["reason"]),
                             reconciliation_required=True)
    if terminal is not None:
        _require(old._stamp(terminal["at"]) >= previous)
        lifecycle["terminal_reason"] = old._reason(terminal["reason"])
    _require(reported_targets == set(targets))
    completed: dict[str, dict[str, Any]] = {}
    days = evidence.entries(root / "observations") if "observations" in entries else []
    for directory in days:
        day = old._day(directory.name)
        _require({p.name for p in evidence.entries(directory)} == {
            "intent.json", "original-target.json", "original-observation.json",
            "operator-report.json"})
        receipt_intent = evidence.document(directory / "intent.json")
        _require(receipt_intent["schema_version"] == "qtrade.ridge-candidate-observation-intent.v1"
                 and receipt_intent["candidate_id"] == account["candidate_id"]
                 and receipt_intent["session"] == day
                 and receipt_intent["account_start_action"] is False
                 and receipt_intent["account_recovery_action"] is False)
        packet = evidence.document(directory / "original-target.json", old.FILE_LIMIT)
        envelope = evidence.document(directory / "original-observation.json", old.FILE_LIMIT)
        _require(day in targets and packet == targets[day])
        _packet(packet, candidate, day)
        report = evidence.document(directory / "operator-report.json", old.FILE_LIMIT)
        _require(day in observed and report["evidence_sha256"] == observed[day][0])
        _require(old._stamp(receipt_intent["started_at"]) <= old._stamp(report["completed_at"])
                 <= observed[day][1])
        completed[day] = _observation(report, packet, envelope, account, day)
    _require(set(completed) == set(observed))
    if completed:
        result["latest_completed"] = completed[max(completed)]
    if lifecycle["terminal_reason"] not in {None, "OPERATOR_STOP_OR_PROCESS_EXIT"}:
        result["latest_completed"] = None


def read_account(kind: str, profile_path: Path, profile_sha256: str) -> dict[str, Any]:
    """Isolate account evidence errors and sign a new DTO, never a relabelled receipt."""
    if kind == "FIXED_FACTOR":
        value = old.read_view(profile_path, profile_sha256)
        old._checked(value, old.SCHEMA)
        return signed({**{k: v for k, v in value.items() if k != "evidence_sha256"},
                       "schema_version": ACCOUNT_SCHEMA,
                       "observed_at": old._clock().isoformat()})
    result = old.read_view()
    result.pop("evidence_sha256")
    result["schema_version"] = ACCOUNT_SCHEMA
    lifecycle = result["lifecycle"]
    evidence = old._Evidence()
    try:
        _require(kind == "FACTOR_RIDGE" and old._hash(profile_sha256))
        profile, candidate, account = _ridge_account(evidence, profile_path, profile_sha256)
        result["account"] = account
        root = Path(profile["run_root"])
        evidence.path(root)
        if not root.exists():
            evidence.absent.append(root)
            lifecycle["state"] = "PREPARED"
        else:
            lifecycle.update(state="REPORTED", process_state="UNKNOWN")
            _run(evidence, root, profile, profile_sha256, candidate, account, result)
        evidence.finish()
    except _ERRORS:
        lifecycle.update(state="HALTED" if lifecycle["terminal_reason"] else "EVIDENCE_UNAVAILABLE",
                         process_state="HALTED" if lifecycle["terminal_reason"] else "UNKNOWN",
                         reconciliation_required=True)
        result["target"] = result["latest_completed"] = None
    result["observed_at"] = old._clock().isoformat()
    return signed(result)


def _index(evidence: old._Evidence, path: Path, identity: str) -> list[dict[str, Any]]:
    _require(old._hash(identity))
    value = evidence.document(path, INDEX_LIMIT, identity)
    _require(set(value) == {*AUTHORITY, "schema_version", "accounts", "evidence_sha256"}
             and value["schema_version"] == INDEX_SCHEMA
             and type(value["accounts"]) is list and len(value["accounts"]) <= ACCOUNT_LIMIT)
    ids, paths = set(), set()
    for row in value["accounts"]:
        _require(type(row) is dict and set(row) == {
            "id", "label", "kind", "profile_path", "profile_sha256"})
        _require(type(row["id"]) is str
                 and re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", row["id"]) is not None
                 and row["id"] not in ids and row["kind"] in KINDS)
        label = row["label"]
        _require(type(label) is str and 1 <= len(label) <= 80 and label == label.strip()
                 and not any(unicodedata.category(c) in {"Cc", "Cf"} or c in "/\\:"
                             for c in label))
        _require(type(row["profile_path"]) is str and len(row["profile_path"]) <= 4096
                 and old._hash(row["profile_sha256"]))
        profile = Path(row["profile_path"])
        _require(profile.is_absolute() and str(profile.resolve()) not in paths)
        ids.add(row["id"])
        paths.add(str(profile.resolve()))
    return list(value["accounts"])


def read_view(index_path: Path | None = None,
              index_sha256: str | None = None) -> dict[str, Any]:
    """Read a private fixed index; malformed index fails without disclosing paths."""
    result: dict[str, Any] = {**AUTHORITY, "schema_version": SCHEMA,
                              "observed_at": old._clock().isoformat(), "accounts": []}
    if index_path is None and index_sha256 is None:
        return signed(result)
    try:
        _require(index_path is not None and type(index_sha256) is str)
        evidence = old._Evidence()
        rows = _index(evidence, index_path, str(index_sha256))  # type: ignore[arg-type]
        result["accounts"] = [{"id": row["id"], "label": row["label"],
            "view": read_account(row["kind"], Path(row["profile_path"]), row["profile_sha256"])}
            for row in rows]
        evidence.finish()
    except _ERRORS:
        raise ValueError("PAPER_ACCOUNTS_CONFIGURATION_UNAVAILABLE") from None
    result["observed_at"] = old._clock().isoformat()
    return signed(result)
