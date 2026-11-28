"""Explicit system-knowledge candidates over the unchanged durable Paper engine.

Reuse audit: the legacy candidate validator owns the fixed research contract;
READY readers and the daily collector own immutable inputs and factor arithmetic;
ForwardPaperBook owns portfolio -> risk -> OMS -> execution -> PaperGateway.
This additive contract neither upgrades an old candidate nor adopts an account.
There is no CLI, daemon, model fit, automatic recovery or external gateway here.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import UTC, date, datetime
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from qtrade.domain import RuntimeMode
from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research import candidate_forward as legacy
from qtrade.research import daily_ridge_signal as daily
from qtrade.research import execution_context
from qtrade.research import factor_evaluation as evaluation
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import validate_definition
from qtrade.research.factor_strategy_contract import _SOURCE_FILES as RESEARCH_SOURCES
from qtrade.research.forward_paper import (
    ForwardMarkOnlyTarget,
    ForwardPaperBook,
    ForwardTarget,
    ForwardTopkTarget,
    ObservedSession,
)
from qtrade.research.forward_prediction import next_execution
from qtrade.research.strategy_contract import _admission, ready_dataset, validate_data_binding
from qtrade.research.topk_forward import ALLOCATION, TopkPolicy
from qtrade.research.workflow import canonical, digest

SCHEMA = "qtrade.observed-research-paper-candidate.v3"
STORE_SCHEMA = "qtrade.observed-candidate-paper-store.v1"
TARGET_SCHEMA = "qtrade.observed-candidate-forward-target.v1"
ROW_CLOCKS = daily.ROW_CLOCKS
READY_OBSERVED = daily.READY_OBSERVED
SOURCES = tuple(
    sorted(
        {
            *legacy.SOURCE_FILES,
            *RESEARCH_SOURCES,
            execution_context.SOURCE,
            "src/qtrade/research/observed_candidate.py",
            "scripts/freeze_observed_candidate.py",
            "src/qtrade/research/daily_ridge_signal.py",
            "src/qtrade/research/strategy_contract.py",
            "src/qtrade/research/data_versions.py",
            "src/qtrade/research/qlib_publication.py",
            "src/qtrade/research/workflow.py",
            "src/qtrade/monitoring/data_freshness.py",
        }
    )
)
LIMITATIONS = [
    "EXPLICIT_SYSTEM_BYTES_KNOWLEDGE_NOT_VENDOR_FIRST_PUBLICATION_OR_HISTORICAL_PIT",
    "UNKNOWN_ROW_CLOCKS_REMAIN_NULL_DECLARED_FUTURE_CLOCKS_REJECTED",
    "REGISTERED_SINGLE_FACTOR_COLLECTOR_FLOAT64_SCORES_NO_LABELS_OR_FIT",
    "NEW_ISOLATED_INTERNAL_PAPER_IDENTITY_NO_OLD_ACCOUNT_OR_GRANT_ADOPTION",
    "FRESH_START_ONLY_REOPEN_HALTED_NO_AUTOMATIC_OR_ADAPTER_RECOVERY",
]


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("OBSERVED_CANDIDATE_" + code)


def _clock() -> datetime:
    return datetime.now(UTC)


def _instant(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo is not None and stamp.utcoffset() is not None, "AWARE_CLOCK")
    return stamp


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in SOURCES}


def validate_candidate(value: Any) -> dict[str, Any]:
    value = legacy._checked(value)
    require(
        set(value)
        == {
            *AUTHORITY,
            "schema_version",
            "candidate_nonce",
            "candidate_id",
            "evidence_sha256",
            "created_at",
            "source_revision",
            "base_candidate",
            "knowledge_policy",
            "implementation_sources",
            "execution_context",
            "limitations",
        },
        "CANDIDATE_FIELDS",
    )
    require(
        value["schema_version"] == SCHEMA
        and value["candidate_id"] == legacy.candidate_identity(value),
        "CANDIDATE_IDENTITY",
    )
    base = legacy.validate_candidate(value["base_candidate"], verify_sources=True)
    require(value["knowledge_policy"] in {ROW_CLOCKS, READY_OBSERVED}, "KNOWLEDGE_POLICY")
    require(
        type(value["source_revision"]) is str
        and re.fullmatch(r"[a-f0-9]{40}", value["source_revision"]) is not None,
        "SOURCE_REVISION",
    )
    require(
        type(value["candidate_nonce"]) is str
        and len(value["candidate_nonce"]) == 32
        and all(c in "0123456789abcdef" for c in value["candidate_nonce"]),
        "NONCE",
    )
    require(_instant(base["created_at"]) <= _instant(value["created_at"]), "CANDIDATE_CLOCK")
    require(value["implementation_sources"] == _sources(), "IMPLEMENTATION_CHANGED")
    require(
        execution_context.validate(value["execution_context"]) == execution_context.capture(),
        "EXECUTION_CONTEXT_CHANGED",
    )
    require(value["limitations"] == [*base["limitations"], *LIMITATIONS], "LIMITATIONS")
    return cast(dict[str, Any], value)


def freeze_candidate(
    base_candidate: dict[str, Any], *, source_revision: str, knowledge_policy: str = ROW_CLOCKS
) -> dict[str, Any]:
    """Wrap a separately frozen legacy research contract; never mutate its bytes."""
    legacy._disabled()
    base = legacy.validate_candidate(base_candidate, verify_sources=True)
    body = {
        **AUTHORITY,
        "schema_version": SCHEMA,
        "candidate_nonce": uuid4().hex,
        "created_at": _clock().isoformat(),
        "source_revision": source_revision,
        "base_candidate": json.loads(canonical(base)),
        "knowledge_policy": knowledge_policy,
        "implementation_sources": _sources(),
        "execution_context": execution_context.capture(),
        "limitations": [*base["limitations"], *LIMITATIONS],
    }
    return validate_candidate(signed({**body, "candidate_id": legacy.candidate_identity(body)}))


class ObservedCandidatePaper:
    """Fresh isolated store, explicit one-time start, and no recovery method."""

    def __init__(self, root: Path, candidate_id: str):
        legacy._disabled()
        require(
            root.is_dir() and not any(p.is_symlink() for p in (root, *root.parents)), "STORE_PATH"
        )
        require(
            all(
                not p.is_symlink() and (not p.is_file() or p.stat().st_nlink == 1)
                for p in root.rglob("*")
            ),
            "STORE_ALIAS",
        )
        self.root = root
        self.candidate = validate_candidate(legacy._read(root / "candidate.json"))
        self.owner = legacy._read(root / "owner.json")
        require(
            self.owner.get("schema_version") == STORE_SCHEMA
            and self.owner.get("candidate_id") == candidate_id == self.candidate["candidate_id"]
            and self.owner.get("candidate_sha256") == self.candidate["evidence_sha256"]
            and self.owner.get("existing_account_adoption") is False,
            "STORE_IDENTITY",
        )
        for name in ("forward.sqlite", "operations.sqlite"):
            path = root / "paper" / name
            require(
                path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
                "EXISTING_ISOLATED_DATABASE_REQUIRED",
            )
        self.base = self.candidate["base_candidate"]
        self.book = self._book(root, self.candidate)
        require(
            self.book.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='observed_target_packets'"
            ).fetchone()
            is not None,
            "PACKET_TABLE_REQUIRED",
        )
        self._fresh = False

    @staticmethod
    def _book(root: Path, candidate: dict[str, Any]) -> ForwardPaperBook:
        base = candidate["base_candidate"]
        return ForwardPaperBook(
            root / "paper",
            strategy_id="observed-candidate-" + candidate["candidate_id"],
            mode=RuntimeMode.PAPER,
            opening_cash=Decimal(base["opening_cash"]),
            fees=legacy._fees(base["fees"]),
        )

    @classmethod
    def create(cls, root: Path, candidate: dict[str, Any], *, actor: str) -> ObservedCandidatePaper:
        legacy._disabled()
        candidate = validate_candidate(candidate)
        require(type(actor) is str and 1 <= len(actor.strip()) <= 80, "HUMAN_ACTOR_REQUIRED")
        require(
            not root.exists() and not any(p.is_symlink() for p in (root, *root.parents)),
            "NEW_STORE_REQUIRED",
        )
        require(
            not any(
                (p / marker).exists()
                for p in root.parents
                for marker in (
                    "forward.sqlite",
                    "operations.sqlite",
                    "owner.json",
                    "version.json",
                    "manifest.json",
                )
            ),
            "STORE_OVERLAPS_ACCOUNT_OR_ARCHIVE",
        )
        stamp = _clock()
        require(_instant(candidate["created_at"]) <= stamp, "STORE_CLOCK")
        root.mkdir(parents=True, exist_ok=False)
        legacy._write(root / "candidate.json", candidate)
        legacy._write(
            root / "owner.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": STORE_SCHEMA,
                    "candidate_id": candidate["candidate_id"],
                    "candidate_sha256": candidate["evidence_sha256"],
                    "store_nonce": uuid4().hex,
                    "created_at": stamp.isoformat(),
                    "actor": actor,
                    "existing_account_adoption": False,
                }
            ),
        )
        book = cls._book(root, candidate)
        book.db.execute(
            "CREATE TABLE observed_target_packets "
            "(day TEXT PRIMARY KEY, target_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)"
        )
        book.db.close()
        result = cls(root, candidate["candidate_id"])
        result._fresh = True
        return result

    def _unchanged(self) -> None:
        legacy._disabled()
        require(not (self.root / "freeze-failed.json").exists(), "FAILED_FREEZE_REQUIRES_REVIEW")
        require(
            legacy._read(self.root / "candidate.json") == self.candidate
            and legacy._read(self.root / "owner.json") == self.owner,
            "FROZEN_STORE_CHANGED",
        )
        validate_candidate(self.candidate)

    def _started(self) -> None:
        start = legacy._read(self.root / "started.json")
        require(
            start.get("schema_version") == "qtrade.observed-candidate-start.v1"
            and start.get("candidate_id") == self.candidate["candidate_id"]
            and start.get("store_nonce") == self.owner["store_nonce"]
            and start.get("existing_account_recovery") is False,
            "START_STORE_MISMATCH",
        )

    def start_new(self, *, actor: str) -> None:
        self._unchanged()
        require(type(actor) is str and 1 <= len(actor.strip()) <= 80, "HUMAN_ACTOR_REQUIRED")
        require(
            self._fresh
            and not (self.root / "started.json").exists()
            and not self.book.db.execute("SELECT 1 FROM sessions LIMIT 1").fetchone(),
            "FRESH_ACCOUNT_START_ONLY",
        )
        stamp = _clock()
        require(_instant(self.owner["created_at"]) <= stamp, "START_CLOCK")
        self._fresh = False
        legacy._write(
            self.root / "started.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": "qtrade.observed-candidate-start.v1",
                    "candidate_id": self.candidate["candidate_id"],
                    "store_nonce": self.owner["store_nonce"],
                    "actor": actor,
                    "at": stamp.isoformat(),
                    "request_id": uuid4().hex,
                    "existing_account_recovery": False,
                }
            ),
        )
        try:
            self.book.recover(actor=actor)
        except BaseException:
            self.book.bundle.report_incident("observed candidate initial start incomplete")
            raise

    def _target(self, signal: dict[str, Any]) -> ForwardTarget:
        scores = {symbol: Decimal(value) for symbol, value in signal["scores"].items()}
        require(
            set(scores) <= set(self.base["instruments"])
            and all(v.is_finite() for v in scores.values()),
            "SCORES",
        )
        args = (
            "observed-candidate-" + self.candidate["candidate_id"],
            digest(signal),
            signal["data_binding"]["data_version_id"],
            self.candidate["source_revision"],
            _instant(signal["generated_at"]),
            _instant(signal["execution_at"]),
        )
        limits = tuple(self.candidate["limitations"])
        if not scores:
            return ForwardMarkOnlyTarget(*args, {}, limits)
        if self.base["allocation_method"] == ALLOCATION:
            policy = self.base["topk_policy"]
            return ForwardTopkTarget(
                *args,
                {},
                limits,
                scores=tuple((s, scores[s]) for s in sorted(scores)),
                score_session=date.fromisoformat(signal["data_binding"]["actual_end"]),
                policy=TopkPolicy(**{**policy, "risk_degree": Decimal(policy["risk_degree"])}),
                native_runtime=self.base["native_runtime"],
            )
        chosen = sorted(scores, key=lambda s: (-scores[s], s))[: self.base["topk"]]
        weight = (Decimal(self.base["risk_degree"]) / len(chosen)).quantize(
            Decimal("0.000000000001"), rounding=ROUND_DOWN
        )
        return ForwardTarget(*args, {s: weight for s in chosen}, limits)

    def freeze_daily(
        self, *, version_root: Path, data_database: Path, calendar: Calendar
    ) -> dict[str, Any]:
        self._unchanged()
        started = _clock()
        binding = ready_dataset(version_root, data_database)
        end = binding["actual_end"]
        execution = next_execution(end, calendar)
        day = execution.date().isoformat()
        existing = self.book.db.execute(
            "SELECT 1 FROM observed_target_packets WHERE day=?", (day,)
        ).fetchone()
        if existing:
            packet = self.load_target(day)
            require(packet["signal"]["data_binding"] == binding, "DAILY_VERSION_ALREADY_FROZEN")
            return packet
        require(
            calendar.expected(started, "daily").date().isoformat() == end,
            "LATEST_COMPLETE_DAILY_VERSION_REQUIRED",
        )
        require(
            _instant(self.owner["created_at"]) <= started < execution
            and end > self.base["research_scope_end"],
            "PROSPECTIVE_NEW_SESSION_REQUIRED",
        )
        admission = _admission(data_database, binding["data_version_id"])
        admitted = _instant(admission["version"]["admitted_at"])
        require(admitted <= started, "READY_NOT_YET_KNOWN")
        factor = validate_definition(self.base["research_definition"]["factor_definition"])
        dataset = evaluation._read_dataset(
            version_root,
            data_database,
            self.base["instruments"],
            decisions=[{"session": end, "decision_at": started.isoformat()}],
            required_closes=factor["required_closes"],
            label_horizon=0,
        )
        require(
            dataset["data_binding"] == binding
            and dataset["version_manifest"]["calendar_boundaries"][0] == day,
            "DATA_OR_NEXT_CALENDAR_CHANGED",
        )
        features, ledgers, clocks = daily.collect_features(
            dataset,
            [factor],
            self.base["instruments"],
            started,
            ready_observed_at=(
                admitted if self.candidate["knowledge_policy"] == READY_OBSERVED else None
            ),
        )
        scores = {
            symbol: str(float(features.iloc[index, 0]))
            for index, (_, symbol) in enumerate(features.index)
        }
        computed = _clock()
        names = {f"stocks/{s[2:]}/daily.parquet" for s in self.base["instruments"]}
        names.update({"provider/calendars/day.txt", "provider/instruments/workflow_supported.txt"})
        pins = {name: dataset["version_manifest"]["files"][name] for name in sorted(names)}
        pins["version.json"] = file_hash(version_root / "version.json")
        generated = _clock()
        require(admitted <= started <= computed <= generated < execution, "COMPUTATION_CLOCK")
        signal = {
            "candidate_id": self.candidate["candidate_id"],
            "data_binding": binding,
            "knowledge_policy": self.candidate["knowledge_policy"],
            "ready_admission": admission,
            "calendar_sha256": signed(calendar.document)["evidence_sha256"],
            "started_at": started.isoformat(),
            "computed_at": computed.isoformat(),
            "generated_at": generated.isoformat(),
            "execution_at": execution.isoformat(),
            "input_physical_sha256": pins,
            "dependency_clocks": clocks,
            "factor_admission": ledgers,
            "scores": scores,
            "source_row_publication_clocks_certified": False,
            "label_horizon_sessions": 0,
        }
        target = self._target(signal)

        def recheck() -> None:
            self._unchanged()
            require(
                ready_dataset(version_root, data_database) == binding
                and _admission(data_database, binding["data_version_id"]) == admission
                and all(file_hash(version_root / name) == sha for name, sha in pins.items()),
                "INPUT_CHANGED",
            )

        recheck()
        with self.book._lock:
            self.book.db.execute("BEGIN IMMEDIATE")
            try:
                recheck()
                frozen = _clock()
                require(generated <= frozen < execution, "FREEZE_CLOCK")
                identity = self.book.freeze(target, now=frozen)
                recheck()
                checked = _clock()
                require(frozen <= checked < execution, "COMMIT_CLOCK")
                packet = signed(
                    {
                        **AUTHORITY,
                        "schema_version": TARGET_SCHEMA,
                        "candidate_id": self.candidate["candidate_id"],
                        "candidate_sha256": self.candidate["evidence_sha256"],
                        "signal": signal,
                        "target_id": identity,
                        "forward_target": legacy._primitive(asdict(target)),
                        "frozen_at": frozen.isoformat(),
                        "commit_checked_at": checked.isoformat(),
                    }
                )
                self.book.db.execute(
                    "INSERT INTO observed_target_packets VALUES (?,?,?)",
                    (day, identity, canonical(packet).decode()),
                )
                require(checked <= _clock() < execution, "COMMIT_CLOCK")
                self.book.db.execute("COMMIT")
            except BaseException:
                if self.book.db.in_transaction:
                    self.book.db.execute("ROLLBACK")
                raise
        # A filesystem stall across the deadline must never authorize observation.
        completed = _clock()
        if not checked <= completed < execution:
            self._fresh = False
            self.book.bundle.report_incident("observed candidate freeze completion missed open")
            legacy._write(
                self.root / "freeze-failed.json",
                signed(
                    {
                        **AUTHORITY,
                        "schema_version": "qtrade.observed-candidate-freeze-failure.v1",
                        "target_id": identity,
                        "completed_at": completed.isoformat(),
                        "reason": "COMMIT_COMPLETION_NOT_BEFORE_OPEN",
                        "execution_admitted": False,
                    }
                ),
            )
            raise ValueError("OBSERVED_CANDIDATE_COMMIT_COMPLETION_CLOCK")
        return packet

    def load_target(self, day: str) -> dict[str, Any]:
        self._unchanged()
        require(date.fromisoformat(day).isoformat() == day, "DAY")
        row = self.book.db.execute(
            "SELECT payload FROM observed_target_packets WHERE day=?", (day,)
        ).fetchone()
        require(row is not None, "FROZEN_TARGET_REQUIRED")
        packet = legacy._checked(json.loads(row[0]))
        signal = packet["signal"]
        binding = validate_data_binding(signal["data_binding"])
        target = self._target(signal)
        require(
            packet["schema_version"] == TARGET_SCHEMA
            and packet["candidate_id"] == signal["candidate_id"] == self.candidate["candidate_id"]
            and packet["candidate_sha256"] == self.candidate["evidence_sha256"]
            and signal["knowledge_policy"] == self.candidate["knowledge_policy"]
            and signal["label_horizon_sessions"] == 0
            and signal["source_row_publication_clocks_certified"] is False
            and packet["forward_target"] == legacy._primitive(asdict(target))
            and packet["target_id"] == target.identity
            and target.execution_at.date().isoformat() == day,
            "TARGET_IDENTITY",
        )
        admission = signal["ready_admission"]
        event = legacy._checked(json.loads(admission["event"]["payload"]))
        require(
            event["evidence_sha256"] == admission["event"]["event_id"] == binding["ready_event_id"]
            and event["kind"] == "QLIB_DATA_READY"
            and event["version_id"] == binding["data_version_id"]
            and event["manifest_sha256"]
            == admission["version"]["manifest_sha256"]
            == binding["manifest_sha256"]
            and event["actual_end"] == admission["version"]["actual_end"] == binding["actual_end"]
            and event["admitted_at"] == admission["version"]["admitted_at"],
            "READY_PROOF",
        )
        require(
            _instant(event["admitted_at"])
            <= _instant(signal["started_at"])
            <= _instant(signal["computed_at"])
            <= target.generated_at
            <= _instant(packet["frozen_at"])
            <= _instant(packet["commit_checked_at"])
            < target.execution_at,
            "TARGET_CLOCKS",
        )
        ledger = signal["factor_admission"]
        require(
            len(ledger) == 1
            and ledger[0]["factor_ref"] == self.base["factor_ref"]
            and ledger[0]["knowledge_evidence"] == self.candidate["knowledge_policy"]
            and ledger[0]["eligible_instruments"] == sorted(signal["scores"]),
            "FACTOR_PROOF",
        )
        for symbol in signal["scores"]:
            clocks = signal["dependency_clocks"][symbol]
            require(
                [row["session"] for row in clocks] == ledger[0]["history_sessions"],
                "DEPENDENCY_SESSIONS",
            )
            declared = [
                evaluation._clock(row[key])
                for row in clocks
                for key in ("available_at", "observed_at")
            ]
            require(
                all(
                    clock is None
                    and self.candidate["knowledge_policy"] == READY_OBSERVED
                    or clock is not None
                    and clock <= _instant(signal["started_at"])
                    for clock in declared
                ),
                "DEPENDENCY_CLOCKS",
            )
        frozen = self.book.db.execute(
            "SELECT payload,frozen_at FROM targets WHERE id=?", (target.identity,)
        ).fetchone()
        require(
            frozen is not None
            and legacy._target(json.loads(frozen[0])) == target
            and frozen[1] == packet["frozen_at"],
            "NATIVE_TARGET_CHANGED",
        )
        return packet

    def observe(self, session: ObservedSession) -> dict[str, Any]:
        self._unchanged()
        self._started()
        stamp = _clock()
        packet = self.load_target(session.trading_day.isoformat())
        target = legacy._target(packet["forward_target"])
        old = self.book.db.execute(
            "SELECT status FROM sessions WHERE day=?", (session.trading_day.isoformat(),)
        ).fetchone()
        require(
            old is not None
            and old[0] == "COMPLETE"
            or stamp.astimezone(SHANGHAI).date() == session.trading_day,
            "ACTUAL_EXECUTION_DAY_REQUIRED",
        )
        require(
            packet["signal"]["calendar_sha256"] == session.calendar_evidence
            and packet["signal"]["data_binding"]["actual_end"]
            == session.previous_session.isoformat()
            and target.execution_at == session.open_at,
            "OBSERVED_SESSION_LINEAGE",
        )
        result = self.book.observe(target, session, now=stamp)
        return signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.observed-candidate-observation.v1",
                "candidate_id": self.candidate["candidate_id"],
                "target_id": target.identity,
                "observation": result,
                "model_activation": False,
                "active_model_mutation": False,
                "production_account_admission": False,
            }
        )

    def status(self) -> dict[str, Any]:
        self._unchanged()
        return signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.observed-candidate-status.v1",
                "candidate_id": self.candidate["candidate_id"],
                "mode": "PAPER",
                "running": self.book.bundle.runtime.status.running,
                "risk_state": self.book.bundle.risk.state.value,
                "cash": str(self.book.bundle.ledger.account.cash),
                "holdings": {
                    s: row.quantity
                    for s, row in self.book.bundle.ledger.account.positions.items()
                    if row.quantity
                },
                "sessions": self.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
                "automatic_recovery": False,
            }
        )
