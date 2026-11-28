"""Bounded historical projection of one explicitly pinned observed Paper owner.

This reader never imports executor admission, opens a Book/SQLite, selects inputs,
or starts/reconciles an account. Checksums bind local evidence, not trade authority.
Owner transition reports are not heartbeats: a reported process stays UNKNOWN.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path
from typing import Any

from qtrade.domain import OrderStatus
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research.workflow import digest

SCHEMA = "qtrade.observed-paper-view.v1"
DETAIL_LIMIT = 50
FILE_LIMIT = 16_000_000
TOTAL_LIMIT = 64_000_000
ENTRY_LIMIT = 2048
STATES = {
    "STARTED_FRESH", "WAITING_NEXT_READY", "TARGET_FROZEN_AWAIT_OPEN",
    "AWAIT_ACTUAL_EOD", "WAITING_EOD_INPUTS", "OBSERVED", "HALTED",
}


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("OBSERVED_PAPER_EVIDENCE_INVALID")


def _clock() -> datetime:
    return datetime.now(UTC)


def _hash(value: Any, length: int = 64) -> bool:
    return type(value) is str and re.fullmatch(r"[a-f0-9]{" + str(length) + "}", value) is not None


def _stamp(value: Any) -> datetime:
    _require(type(value) is str and len(value) <= 50)
    stamp = datetime.fromisoformat(value)
    _require(stamp.tzinfo is not None and stamp.utcoffset() is not None and stamp <= _clock())
    return stamp


def _day(value: Any) -> str:
    _require(type(value) is str and date.fromisoformat(value).isoformat() == value)
    return str(value)


def _decimal(value: Any, minimum: Decimal | None = None) -> str:
    _require(type(value) is str and len(value) <= 200)
    number = Decimal(value)
    _require(number.is_finite() and (minimum is None or number >= minimum))
    exponent = number.as_tuple().exponent
    _require(type(exponent) is int and -190 <= exponent <= 190
             and -190 <= number.adjusted() <= 190)
    plain = format(number, "f")
    _require(len(plain) <= 200)
    return plain


def _text(value: Any) -> str:
    # Reasons are codes or existing plain-English risk messages, never paths/URLs.
    _require(type(value) is str and re.fullmatch(r"[A-Za-z][A-Za-z0-9_. :()-]{0,199}", value)
             is not None)
    return str(value)


def _reason(value: Any) -> str:
    return value if type(value) is str and re.fullmatch(r"[A-Z][A-Z0-9_]{0,127}", value) \
        else "OWNER_HALTED"


def _checked(value: Any, schema: str | None = None) -> dict[str, Any]:
    _require(type(value) is dict)
    _require(all(type(value.get(k)) is type(v) and value[k] == v for k, v in AUTHORITY.items()))
    _require(signed({k: v for k, v in value.items() if k != "evidence_sha256"}) == value)
    _require(_hash(value.get("evidence_sha256")))
    _require(schema is None or value.get("schema_version") == schema)
    return dict(value)


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    _require(len(dict(items)) == len(items))
    return dict(items)


class _Evidence:
    """Read a finite, stable set of create-only documents; no cached DB projection."""

    def __init__(self) -> None:
        self.bytes = 0
        self.files: dict[Path, tuple[str, int]] = {}
        self.directories: dict[Path, set[str]] = {}
        self.absent: list[Path] = []

    @staticmethod
    def path(path: Path) -> None:
        _require(path.is_absolute() and not any(p.is_symlink() for p in (path, *path.parents)))

    def raw(self, path: Path, maximum: int) -> bytes:
        self.path(path)
        before = path.stat()
        _require(path.is_file() and before.st_nlink == 1 and before.st_size <= maximum)
        with path.open("rb") as handle:
            raw = handle.read(maximum + 1)
        after = path.stat()
        _require(all(getattr(before, key) == getattr(after, key) for key in (
            "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"))
                 and len(raw) == before.st_size and len(raw) <= maximum)
        self.path(path)
        self.bytes += len(raw)
        _require(self.bytes <= TOTAL_LIMIT)
        return raw

    def document(self, path: Path, maximum: int = 64_000,
                 expected: str | None = None) -> dict[str, Any]:
        raw = self.raw(path, maximum)
        identity = sha256(raw).hexdigest()
        _require(expected is None or _hash(expected) and identity == expected)
        self.files[path] = identity, maximum
        return _checked(json.loads(raw, object_pairs_hook=_pairs))

    def entries(self, path: Path) -> list[Path]:
        self.path(path)
        _require(path.is_dir())
        values: list[Path] = []
        for child in path.iterdir():
            values.append(child)
            _require(len(values) <= ENTRY_LIMIT)
        names = {p.name for p in values}
        _require(path not in self.directories or self.directories[path] == names)
        self.directories[path] = names
        return sorted(values)

    def finish(self) -> None:
        for path, (identity, maximum) in self.files.items():
            _require(sha256(self.raw(path, maximum)).hexdigest() == identity)
        for path in tuple(self.directories):
            self.entries(path)
        for path in self.absent:
            self.path(path)
            _require(not path.exists())


def _identity(document: dict[str, Any]) -> None:
    _require(_hash(document.get("candidate_id")) and document["candidate_id"] == digest(
        {k: v for k, v in document.items() if k not in {"candidate_id", "evidence_sha256"}}
    ))


def _account(evidence: _Evidence, path: Path,
             identity: str) -> tuple[dict[str, Any], dict[str, Any]]:
    profile = evidence.document(path, expected=identity)
    _require(profile.get("schema_version") == "qtrade.observed-candidate-owner-profile.v1")
    candidate = evidence.document(Path(profile["candidate_path"]), FILE_LIMIT,
                                  profile["candidate_file_sha256"])
    _require(candidate.get("schema_version") == "qtrade.observed-research-paper-candidate.v3")
    _identity(candidate)
    base = _checked(candidate["base_candidate"])
    _identity(base)
    _require(base.get("schema_version") in {
        "qtrade.research-paper-candidate.v1", "qtrade.research-paper-candidate.v2",
    } and base.get("signal_kind") == "FIXED_FACTOR" and base.get("model_ref") is None)
    instruments = base["instruments"]
    _require(type(instruments) is list and len(instruments) == 5
             and instruments == sorted(set(instruments)) and all(
                 type(s) is str and re.fullmatch(r"(?:SH60|SZ00)\d{4}", s) for s in instruments))
    _require(profile["candidate_id"] == candidate["candidate_id"]
             and profile["candidate_sha256"] == candidate["evidence_sha256"]
             and profile["instruments"] == instruments
             and profile["instruments_sha256"] == digest(instruments)
             and _hash(profile["source_revision"], 40) and _hash(candidate["source_revision"], 40)
             and candidate["knowledge_policy"] in {
                 "ROW_DUAL_CLOCK", "FROZEN_READY_SYSTEM_OBSERVATION",
             })
    factor = base["factor_ref"]
    _require(type(factor) is dict and set(factor) == {
        "factor_id", "factor_version", "definition_sha256",
    } and _hash(factor["factor_version"]) and _hash(factor["definition_sha256"]))
    _text(factor["factor_id"])
    _require(Decimal(_decimal(base["opening_cash"], Decimal(0))) > 0)
    return profile, {
        "candidate_id": candidate["candidate_id"],
        "candidate_sha256": candidate["evidence_sha256"],
        "source_revision": candidate["source_revision"],
        "knowledge_policy": candidate["knowledge_policy"], "signal_kind": "FIXED_FACTOR",
        "factor_ref": dict(factor), "model_ref": None, "instruments": instruments,
        "planned_initial_cash": _decimal(base["opening_cash"], Decimal(0)),
    }


def _observation(report: dict[str, Any], account: dict[str, Any], day: str) -> dict[str, Any]:
    _require(report.get("schema_version") == "qtrade.observed-candidate-observation-report.v1"
             and report.get("state") == "OBSERVED"
             and report.get("candidate_id") == account["candidate_id"]
             and _hash(report.get("packet_sha256"))
             and report.get("account_start_action") is False
             and report.get("account_recovery_action") is False)
    envelope = _checked(report["observation"], "qtrade.observed-candidate-observation.v1")
    proof = _checked(report["inputs"], "qtrade.observed-candidate-inputs.v1")
    _require(envelope["candidate_id"] == proof["candidate_id"] == account["candidate_id"]
             and proof["session"] == day and proof["collection_action"] is False
             and proof["account_action"] is False
             and all(envelope[k] is False for k in (
                 "model_activation", "active_model_mutation", "production_account_admission")))
    _require(_stamp(proof["started_at"]) <= _stamp(proof["completed_at"])
             <= _stamp(report["completed_at"]))
    row = envelope["observation"]
    _require(type(row) is dict and type(row.get("schema_version")) is int
             and row["schema_version"] == 1 and row.get("mode") == "PAPER"
             and row.get("status") in {"PAPER_OBSERVED", "PAPER_MARK_ONLY"}
             and row.get("LIVE_TRADING_ENABLED") is False
             and row.get("execution_kind") == "SIMULATED_END_OF_DAY_OPEN_PRICE"
             and row.get("strategy_id") == "observed-candidate-" + account["candidate_id"]
             and row.get("source_revision") == account["source_revision"]
             and row.get("session") == day
             and row.get("target_id") == envelope["target_id"] == report["target_id"]
             and all(_hash(row.get(k)) for k in (
                 "target_id", "signal_id", "data_version", "market_evidence", "calendar_evidence")))
    _require(_stamp(row["observed_at"]) <= _stamp(report["completed_at"]))
    return _accounting(row, account)


def _accounting(row: dict[str, Any], account: dict[str, Any]) -> dict[str, Any]:
    """Project validated receipt metadata with full Decimal fees before truncation."""
    result = {k: row[k] for k in ("session", "observed_at", "target_id")}
    result["data_version_id"] = row["data_version"]
    for key in ("cash", "net_asset_value", "turnover"):
        result[key] = _decimal(row[key], Decimal(0))
    result["forward_return"] = _decimal(row["forward_return"], Decimal(-1))
    scope = set(account["instruments"])

    def quantity(symbol: Any, amount: Any) -> None:
        _require(type(symbol) is str and symbol in scope
                 and type(amount) is int and 0 < amount <= 100_000_000)

    _require(type(row["holdings"]) is dict and type(row["blocked"]) is dict
             and type(row["orders"]) is list and type(row["fills"]) is list)
    holdings, orders, fills, blocked = [], [], [], []
    for symbol, amount in sorted(row["holdings"].items()):
        quantity(symbol, amount)
        holdings.append({"instrument": symbol, "quantity": amount})
    for order in row["orders"]:
        quantity(order["symbol"], order["quantity"])
        _require(order["side"] in {"BUY", "SELL"} and order["status"] in set(OrderStatus))
        orders.append({k: order[k] for k in ("symbol", "side", "quantity", "status", "reason")})
        if order["reason"] is not None:
            _text(order["reason"])
    for fill in row["fills"]:
        quantity(fill["symbol"], fill["quantity"])
        _require(fill["side"] in {"BUY", "SELL"}
                 and Decimal(_decimal(fill["price"], Decimal(0))) > 0)
        _decimal(fill["fee"], Decimal(0))
        _stamp(fill["timestamp"])
        fills.append({**{k: fill[k] for k in ("symbol", "side", "quantity", "timestamp")},
                      "price": _decimal(fill["price"], Decimal(0)),
                      "fee": _decimal(fill["fee"], Decimal(0))})
    for symbol, reason in sorted(row["blocked"].items()):
        _require(symbol in scope)
        blocked.append({"instrument": symbol, "reason": _text(reason)})
    with localcontext() as context:
        context.prec = 220
        result["fees"] = _decimal(str(sum((Decimal(f["fee"]) for f in fills), Decimal(0))),
                                  Decimal(0))
    for key, values, count in (
        ("holdings", holdings, "holding_count"), ("orders", orders, "order_count"),
        ("fills", fills, "fill_count"), ("blocked", blocked, "blocked_count"),
    ):
        result[key], result[count] = values[:DETAIL_LIMIT], len(values)
        result[key + "_truncated"] = len(values) > DETAIL_LIMIT
    return result


def read_view(profile_path: Path | None = None,
              profile_sha256: str | None = None) -> dict[str, Any]:
    """Return a sanitized, signed view; any uncertain evidence hides financial data.

    No execution-context or current-source admission is attempted. Expired pinned
    profiles may describe historical reports; this never grants execution/recovery.
    """
    lifecycle: dict[str, Any] = {
        "state": "NOT_CONFIGURED", "last_report_state": None, "last_report_at": None,
        "process_state": "NOT_STARTED", "terminal_reason": None,
        "reconciliation_required": False,
    }
    result: dict[str, Any] = {**AUTHORITY, "schema_version": SCHEMA,
        "observed_at": _clock().isoformat(), "account": None, "lifecycle": lifecycle,
        "target": None, "latest_completed": None}
    if profile_path is None:
        return signed(result)
    evidence = _Evidence()
    try:
        _require(_hash(profile_sha256))
        profile, account = _account(evidence, profile_path, str(profile_sha256))
        result["account"] = account
        root = Path(profile["run_root"])
        evidence.path(root)
        if not root.exists():
            evidence.absent.append(root)
            lifecycle["state"] = "PREPARED"
        else:
            lifecycle.update(state="REPORTED", process_state="UNKNOWN")
            _run(evidence, root, profile, str(profile_sha256), account, result)
        evidence.finish()
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
        lifecycle.update(state="HALTED" if lifecycle["terminal_reason"] else "EVIDENCE_UNAVAILABLE",
                         process_state="HALTED" if lifecycle["terminal_reason"] else "UNKNOWN",
                         reconciliation_required=True)
        result["latest_completed"] = None
        result["target"] = None
    return signed(result)


def _run(evidence: _Evidence, root: Path, profile: dict[str, Any], identity: str,
         account: dict[str, Any], result: dict[str, Any]) -> None:
    lifecycle = result["lifecycle"]
    entries = {p.name: p for p in evidence.entries(root)}
    terminal = None
    if "owner-terminal.json" in entries:
        terminal = evidence.document(entries["owner-terminal.json"])
        _require(terminal.get("schema_version") == "qtrade.observed-candidate-owner-terminal.v1"
                 and terminal.get("state") == "HALTED"
                 and terminal.get("candidate_id") == account["candidate_id"]
                 and terminal.get("profile_sha256") == identity
                 and terminal.get("automatic_recovery") is False
                 and terminal.get("existing_store_restart_permitted") is False)
        _stamp(terminal["at"])
        lifecycle.update(state="HALTED", process_state="HALTED",
                         terminal_reason=_reason(terminal["reason"]), reconciliation_required=True)
    intent = evidence.document(root / "owner-intent.json")
    _require(intent.get("schema_version") == "qtrade.observed-candidate-owner-intent.v1"
             and intent.get("profile_sha256") == identity
             and intent.get("source_revision") == profile["source_revision"]
             and all(intent.get(k) is False for k in (
                 "existing_store_adoption", "automatic_recovery", "collection_action")))
    previous = _stamp(intent["started_at"])
    observed: dict[str, tuple[str, datetime]] = {}
    reports = evidence.entries(root / "reports") if "reports" in entries else []
    _require(bool(reports) or terminal is not None)
    for number, path in enumerate(reports, 1):
        report = evidence.document(path)
        state = report.get("state")
        _require(state in STATES and path.name == f"{number:08d}-{state}.json"
                 and report.get("schema_version") == "qtrade.observed-candidate-owner-status.v1"
                 and report.get("candidate_id") == account["candidate_id"]
                 and report.get("profile_sha256") == identity
                 and report.get("source_revision") == profile["source_revision"]
                 and type(report.get("running")) is bool
                 and report.get("automatic_recovery") is False
                 and report.get("collection_action") is False)
        at = _stamp(report["at"])
        _require(at >= previous)
        previous = at
        lifecycle.update(last_report_state=state, last_report_at=report["at"])
        detail = report["detail"]
        _require(type(detail) is dict)
        if state == "TARGET_FROZEN_AWAIT_OPEN":
            session = _day(detail["session"])
            target_id = detail.get("target_id")
            _require(target_id is None or _hash(target_id))
            old = result["target"]
            if target_id is not None or old is None or old["session"] != session:
                result["target"] = {"target_id": target_id, "session": session,
                                    "version_binding": None}
        elif state == "OBSERVED":
            session = _day(detail["session"])
            _require(session not in observed and _hash(detail["report_sha256"]))
            observed[session] = detail["report_sha256"], at
        elif state == "HALTED":
            lifecycle.update(state="HALTED", process_state="HALTED",
                             terminal_reason=_reason(detail["reason"]),
                             reconciliation_required=True)
    if terminal is not None:
        _require(_stamp(terminal["at"]) >= previous)
        lifecycle["terminal_reason"] = _reason(terminal["reason"])
    completed: dict[str, dict[str, Any]] = {}
    days = evidence.entries(root / "observations") if "observations" in entries else []
    for directory in days:
        day = _day(directory.name)
        _require({p.name for p in evidence.entries(directory)} == {
            "intent.json", "operator-report.json"})
        receipt_intent = evidence.document(directory / "intent.json")
        _require(receipt_intent.get("schema_version")
                 == "qtrade.observed-candidate-observation-intent.v1"
                 and receipt_intent.get("candidate_id") == account["candidate_id"]
                 and receipt_intent.get("session") == day
                 and receipt_intent.get("account_start_action") is False
                 and receipt_intent.get("account_recovery_action") is False)
        report = evidence.document(directory / "operator-report.json", FILE_LIMIT)
        _require(day in observed and report["evidence_sha256"] == observed[day][0])
        _require(_stamp(receipt_intent["started_at"]) <= _stamp(report["completed_at"])
                 <= observed[day][1])
        completed[day] = _observation(report, account, day)
    _require(set(completed) == set(observed))
    if completed:
        result["latest_completed"] = completed[max(completed)]
    # An operational failure after an earlier good session is not a current valuation.
    if lifecycle["terminal_reason"] not in {None, "OPERATOR_STOP_OR_PROCESS_EXIT"}:
        result["latest_completed"] = None
