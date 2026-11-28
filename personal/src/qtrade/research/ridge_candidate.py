"""Frozen factor-Ridge candidates over the existing durable Paper Book.

Reuse audit: signal_portfolio verifies the actual model/portfolio archive; daily
Ridge owns feature admission and prediction; ForwardPaperBook owns native Topk,
portfolio -> risk -> OMS -> execution -> PaperGateway and accounting. Only the
new candidate identity, fresh-store lifecycle and atomic evidence envelope live
here. No ACTIVE lookup, fit, old-account adoption, owner loop or gateway exists.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.domain import RuntimeMode
from qtrade.execution import FeeSchedule
from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research import candidate_forward as documents
from qtrade.research import daily_ridge_signal as daily
from qtrade.research import (
    execution_context,
    factor_model_forecast,
    observed_candidate,
    signal_portfolio,
)
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_paper import (
    ForwardMarkOnlyTarget,
    ForwardPaperBook,
    ForwardTarget,
    ForwardTopkTarget,
    ObservedSession,
)
from qtrade.research.forward_prediction import next_execution
from qtrade.research.strategy_contract import _admission, ready_dataset, validate_data_binding
from qtrade.research.topk_forward import LIMITATIONS as TOPK_LIMITATIONS
from qtrade.research.topk_forward import TopkPolicy, native_runtime
from qtrade.research.workflow import canonical, digest

SCHEMA = "qtrade.frozen-ridge-paper-candidate.v1"
TARGET_SCHEMA = "qtrade.frozen-ridge-forward-target.v1"
STORE_SCHEMA = "qtrade.frozen-ridge-paper-store.v1"
SOURCES = tuple(
    sorted(
        {
            *observed_candidate.SOURCES,
            *daily.SOURCES,
            *signal_portfolio.SOURCES,
            "src/qtrade/research/factor_model_forecast.py",
            "src/qtrade/research/ridge_candidate.py",
            "scripts/freeze_ridge_candidate.py",
        }
    )
)
LIMITATIONS = [
    "INTERNAL_ISOLATED_PAPER_ONLY_NO_ACTIVE_OR_PRODUCTION_AUTHORITY",
    "FROZEN_FACTOR_RIDGE_NO_FIT_PICKLE_LOAD_OR_FEATURE_SCOPE_SUBSTITUTION",
    "READY_SYSTEM_KNOWLEDGE_NOT_VENDOR_FIRST_PUBLICATION_OR_CERTIFIED_PIT",
    "NULL_ROW_CLOCKS_REMAIN_NULL_DECLARED_FUTURE_CLOCKS_REJECTED",
    "END_OF_DAY_RAW_OPEN_SIMULATION_NOT_HISTORICAL_QLIB_FILL_PARITY",
    "EXPLICIT_PAPER_CASH_AND_FEES_SEPARATE_FROM_ARCHIVED_QLIB_COSTS",
    "NO_SIGNAL_MARK_ONLY_UNKNOWN_HELD_MARK_OR_CONSTRAINT_REQUIRES_REVIEW",
    "FRESH_START_ONLY_NO_OLD_ACCOUNT_GRANT_OR_AUTOMATIC_RECOVERY",
    *TOPK_LIMITATIONS,
]


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("RIDGE_CANDIDATE_" + code)


def _clock() -> datetime:
    return datetime.now(UTC)


def _instant(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo is not None and stamp.utcoffset() is not None, "AWARE_CLOCK")
    return stamp


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in SOURCES}


def _model(reference: dict[str, Any]) -> dict[str, Any]:
    root = Path(reference["root"])
    manifest, spec = daily._pinned_model(
        root, reference["specification_sha256"], reference["manifest_sha256"]
    )
    require(
        reference["experiment_id"] == manifest["experiment_id"] == spec["experiment_id"],
        "MODEL_IDENTITY",
    )
    parent = Path(spec["parent"]["root"])
    parent_manifest = factor_model_forecast._bound_json(
        parent / "manifest.json", spec["parent"]["manifest_sha256"]
    )
    entry = parent_manifest["specification"]
    parent_spec = factor_model_forecast._bound_json(
        parent / "specification.json", entry["sha256"], entry["bytes"]
    )
    require(digest(parent_spec) == spec["parent"]["specification_sha256"], "PARENT_IDENTITY")
    require(
        reference["instruments"] == parent_spec["request"]["instruments"]
        and len(reference["instruments"]) == 5
        and reference["instruments"] == sorted(set(reference["instruments"]))
        and all(re.fullmatch(r"(?:SH|SZ)\d{6}", s) for s in reference["instruments"]),
        "EXACT_ORIGINAL_FIVE_SCOPE",
    )
    require(
        reference["ordered_factor_refs"] == spec["ordered_factor_refs"]
        and len(spec["ordered_factor_refs"]) == 3,
        "ORDERED_THREE_FEATURES",
    )
    return spec


def validate_candidate(value: Any) -> dict[str, Any]:
    documents._disabled()
    value = documents._checked(value)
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
            "model",
            "research",
            "research_contract",
            "research_scope_end",
            "policy",
            "native_runtime",
            "opening_cash",
            "fees",
            "knowledge_policy",
            "execution_context",
            "implementation_sources",
            "limitations",
        },
        "FIELDS",
    )
    require(
        value["schema_version"] == SCHEMA
        and value["candidate_id"] == documents.candidate_identity(value),
        "IDENTITY",
    )
    require(
        re.fullmatch(r"[a-f0-9]{32}", value["candidate_nonce"]) is not None
        and re.fullmatch(r"[a-f0-9]{40}", value["source_revision"]) is not None,
        "SOURCE_NONCE",
    )
    require(value["implementation_sources"] == _sources(), "SOURCE_CHANGED")
    require(
        execution_context.validate(value["execution_context"]) == execution_context.capture(),
        "EXECUTION_CONTEXT_CHANGED",
    )
    require(
        value["knowledge_policy"] in {daily.ROW_CLOCKS, daily.READY_OBSERVED}, "KNOWLEDGE_POLICY"
    )
    spec = _model(value["model"])
    research = value["research"]
    root = Path(research["root"])
    require(
        file_hash(root / "manifest.json") == research["manifest_sha256"]
        and file_hash(root / "contract.json") == research["contract_sha256"]
        and file_hash(root / "result.json") == research["result_sha256"],
        "RESEARCH_CHANGED",
    )
    manifest = documents._read(root / "manifest.json")
    require(
        manifest["files"]["contract.json"] == research["contract_sha256"]
        and manifest["files"]["result.json"] == research["result_sha256"],
        "RESEARCH_MANIFEST_BINDING",
    )
    contract = documents._read(root / "contract.json")
    result = documents._read(root / "result.json")
    require(
        contract == value["research_contract"]
        and contract["signal_kind"] == result["signal_kind"] == "FACTOR_RIDGE"
        and result["state"] == "COMPLETE_NONPRODUCTION_DIAGNOSTIC"
        and result["contract_sha256"] == contract["evidence_sha256"]
        and contract["model_ref"]["experiment_id"] == spec["experiment_id"]
        and contract["model_ref"]["specification_sha256"] == value["model"]["specification_sha256"]
        and contract["model_ref"]["manifest_sha256"] == value["model"]["manifest_sha256"]
        and contract["instruments"] == value["model"]["instruments"]
        and contract["common_feature_refs"] == spec["ordered_factor_refs"],
        "RIDGE_RESEARCH_BINDING",
    )
    expected_policy = {
        k: contract["portfolio"][k] for k in ("topk", "n_drop", "hold_thresh", "risk_degree")
    }
    require(
        value["policy"] == expected_policy and value["native_runtime"] == native_runtime(),
        "TOPK_RESEARCH_POLICY",
    )
    TopkPolicy(
        **{**value["policy"], "risk_degree": Decimal(value["policy"]["risk_degree"])}
    ).validate()
    require(0 < value["policy"]["topk"] <= 5, "TOPK_SCOPE")
    scope_end = max(
        [row["end"] for row in spec["segments"]]
        + [row["execution_session"] for row in contract["schedule"]]
    )
    require(
        value["research_scope_end"] == scope_end
        and _instant(result["completed_at"]) <= _instant(value["created_at"]),
        "RESEARCH_CLOCK",
    )
    require(
        type(value["opening_cash"]) is str
        and Decimal(value["opening_cash"]).is_finite()
        and Decimal(value["opening_cash"]) > 0,
        "OPENING_CASH",
    )
    documents._fees(value["fees"])
    require(value["limitations"] == [*contract["limitations"], *LIMITATIONS], "LIMITATIONS")
    return dict(value)


def candidate_from_archive(
    *,
    model_root: Path,
    model_specification_sha256: str,
    model_manifest_sha256: str,
    portfolio_root: Path,
    portfolio_manifest_sha256: str,
    opening_cash: Decimal,
    fees: FeeSchedule,
    source_revision: str,
    knowledge_policy: str = daily.ROW_CLOCKS,
) -> dict[str, Any]:
    """Freeze the actual accepted Ridge portfolio, never a fixed-factor surrogate."""
    documents._disabled()
    sources = _sources()
    manifest, spec = daily._pinned_model(
        model_root, model_specification_sha256, model_manifest_sha256
    )
    require(
        file_hash(portfolio_root / "manifest.json") == portfolio_manifest_sha256,
        "PORTFOLIO_MANIFEST_PIN",
    )
    result = signal_portfolio.verify_signal_portfolio(
        portfolio_root,
        parent_root=Path(spec["parent"]["root"]),
        parent_specification_sha256=spec["parent"]["specification_sha256"],
        model_root=model_root,
        model_specification_sha256=model_specification_sha256,
    )
    contract = documents._read(portfolio_root / "contract.json")
    body = {
        **AUTHORITY,
        "schema_version": SCHEMA,
        "candidate_nonce": uuid4().hex,
        "created_at": _clock().isoformat(),
        "source_revision": source_revision,
        "model": {
            "root": str(model_root.resolve()),
            "experiment_id": manifest["experiment_id"],
            "specification_sha256": model_specification_sha256,
            "manifest_sha256": model_manifest_sha256,
            "instruments": contract["instruments"],
            "ordered_factor_refs": spec["ordered_factor_refs"],
        },
        "research": {
            "root": str(portfolio_root.resolve()),
            "manifest_sha256": portfolio_manifest_sha256,
            "contract_sha256": file_hash(portfolio_root / "contract.json"),
            "result_sha256": file_hash(portfolio_root / "result.json"),
        },
        "research_contract": contract,
        "research_scope_end": max(
            [row["end"] for row in spec["segments"]]
            + [row["execution_session"] for row in contract["schedule"]]
        ),
        "policy": {
            k: contract["portfolio"][k] for k in ("topk", "n_drop", "hold_thresh", "risk_degree")
        },
        "native_runtime": native_runtime(),
        "opening_cash": str(opening_cash),
        "fees": documents._fee_document(fees),
        "knowledge_policy": knowledge_policy,
        "execution_context": execution_context.capture(),
        "implementation_sources": sources,
        "limitations": [*contract["limitations"], *LIMITATIONS],
    }
    require(result["contract_sha256"] == contract["evidence_sha256"], "RESEARCH_CHANGED")
    return validate_candidate(signed({**body, "candidate_id": documents.candidate_identity(body)}))


class RidgeCandidatePaper:
    """One fresh isolated Book retained by its caller across sessions; no recovery API."""

    def __init__(self, root: Path, candidate_id: str):
        require(
            root.is_dir()
            and not any(p.is_symlink() for p in (root, *root.parents))
            and all(
                not p.is_symlink() and (not p.is_file() or p.stat().st_nlink == 1)
                for p in root.rglob("*")
            ),
            "STORE_PATH",
        )
        self.root = root
        self.candidate = validate_candidate(documents._read(root / "candidate.json"))
        self.owner = documents._read(root / "owner.json")
        require(
            self.owner["schema_version"] == STORE_SCHEMA
            and self.owner["candidate_id"] == candidate_id == self.candidate["candidate_id"]
            and self.owner["candidate_sha256"] == self.candidate["evidence_sha256"]
            and self.owner["existing_account_adoption"] is False,
            "STORE_IDENTITY",
        )
        require(
            all((root / "paper" / p).is_file() for p in ("forward.sqlite", "operations.sqlite")),
            "EXISTING_BOOK_REQUIRED",
        )
        self.book = self._book(root, self.candidate)
        require(
            self.book.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ridge_target_packets'"
            ).fetchone()
            is not None,
            "PACKET_TABLE_REQUIRED",
        )
        self._fresh = False

    @staticmethod
    def _book(root: Path, candidate: dict[str, Any]) -> ForwardPaperBook:
        return ForwardPaperBook(
            root / "paper",
            strategy_id="ridge-candidate-" + candidate["candidate_id"],
            mode=RuntimeMode.PAPER,
            opening_cash=Decimal(candidate["opening_cash"]),
            fees=documents._fees(candidate["fees"]),
        )

    @classmethod
    def create(cls, root: Path, candidate: dict[str, Any], *, actor: str) -> RidgeCandidatePaper:
        candidate = validate_candidate(candidate)
        require(type(actor) is str and 1 <= len(actor.strip()) <= 80, "HUMAN_ACTOR")
        require(
            not root.exists()
            and not any(p.is_symlink() for p in (root, *root.parents))
            and not any(
                (p / marker).exists()
                for p in root.parents
                for marker in (
                    "forward.sqlite",
                    "operations.sqlite",
                    "owner.json",
                    "manifest.json",
                    "version.json",
                )
            ),
            "NEW_ISOLATED_STORE_REQUIRED",
        )
        require(_instant(candidate["created_at"]) <= _clock(), "STORE_CLOCK")
        root.mkdir(parents=True, exist_ok=False)
        documents._write(root / "candidate.json", candidate)
        documents._write(
            root / "owner.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": STORE_SCHEMA,
                    "candidate_id": candidate["candidate_id"],
                    "candidate_sha256": candidate["evidence_sha256"],
                    "store_nonce": uuid4().hex,
                    "created_at": _clock().isoformat(),
                    "actor": actor,
                    "existing_account_adoption": False,
                }
            ),
        )
        book = cls._book(root, candidate)
        book.db.execute(
            "CREATE TABLE ridge_target_packets "
            "(day TEXT PRIMARY KEY, target_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)"
        )
        book.db.close()
        result = cls(root, candidate["candidate_id"])
        result._fresh = True
        return result

    def _unchanged(self) -> None:
        require(not (self.root / "freeze-failed.json").exists(), "FAILED_FREEZE_REQUIRES_REVIEW")
        require(
            documents._read(self.root / "candidate.json") == self.candidate
            and documents._read(self.root / "owner.json") == self.owner,
            "STORE_CHANGED",
        )
        validate_candidate(self.candidate)

    def _started(self) -> None:
        value = documents._read(self.root / "started.json")
        require(
            value["schema_version"] == "qtrade.frozen-ridge-start.v1"
            and value["candidate_id"] == self.candidate["candidate_id"]
            and value["store_nonce"] == self.owner["store_nonce"]
            and value["existing_account_recovery"] is False,
            "START_IDENTITY",
        )

    def start_new(self, *, actor: str) -> None:
        self._unchanged()
        require(type(actor) is str and 1 <= len(actor.strip()) <= 80, "HUMAN_ACTOR")
        require(
            self._fresh
            and not (self.root / "started.json").exists()
            and not self.book.db.execute("SELECT 1 FROM sessions LIMIT 1").fetchone(),
            "FRESH_START_ONLY",
        )
        stamp = _clock()
        require(_instant(self.owner["created_at"]) <= stamp, "START_CLOCK")
        self._fresh = False
        documents._write(
            self.root / "started.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": "qtrade.frozen-ridge-start.v1",
                    "candidate_id": self.candidate["candidate_id"],
                    "store_nonce": self.owner["store_nonce"],
                    "actor": actor,
                    "at": stamp.isoformat(),
                    "existing_account_recovery": False,
                }
            ),
        )
        try:
            self.book.recover(actor=actor)
        except BaseException:
            self.book.bundle.report_incident("Ridge fresh start incomplete")
            raise

    def _receipt(self, value: Any) -> dict[str, Any]:
        receipt = documents._checked(value)
        model = self.candidate["model"]
        spec = _model(model)
        require(
            receipt["schema_version"]
            == "qtrade.daily-ridge-signal."
            + ("v2" if self.candidate["knowledge_policy"] == daily.READY_OBSERVED else "v1")
            and receipt["model_id"] == model["experiment_id"]
            and receipt["model_specification_sha256"] == model["specification_sha256"]
            and receipt["model_manifest_sha256"] == model["manifest_sha256"]
            and receipt["parent_reference"] == spec["parent"]
            and receipt["instruments"] == model["instruments"]
            and receipt["ordered_factor_refs"] == model["ordered_factor_refs"]
            and receipt["factor_definitions"] == spec["factor_definitions"]
            and receipt["knowledge_policy"] == self.candidate["knowledge_policy"]
            and receipt["feature_columns"] == ["F000", "F001", "F002"]
            and receipt["source_revision"] == self.candidate["source_revision"]
            and receipt["source_sha256"]
            == {k: self.candidate["implementation_sources"][k] for k in daily.SOURCES},
            "RECEIPT_MODEL_BINDING",
        )
        require(
            all(
                receipt[k] is False
                for k in (
                    "new_labels_read",
                    "new_model_or_processor_fit",
                    "portfolio_or_target_created",
                    "paper_admission",
                    "model_activation",
                    "source_row_publication_clocks_certified",
                )
            )
            and receipt["label_horizon_sessions"] == 0,
            "RECEIPT_AUTHORITY",
        )
        binding = validate_data_binding(receipt["data_binding"])
        require(
            binding["actual_end"] == receipt["session"]
            and receipt["session"] > self.candidate["research_scope_end"],
            "RECEIPT_SESSION",
        )
        rows, ledgers = receipt["rows"], receipt["factor_admission"]
        symbols = [r["instrument"] for r in rows]
        complete = set(model["instruments"])
        require(len(ledgers) == 3, "FEATURE_LEDGERS")
        for ref, definition, ledger in zip(
            model["ordered_factor_refs"], spec["factor_definitions"], ledgers, strict=True
        ):
            require(
                ledger["factor_ref"] == ref
                and ledger["knowledge_evidence"] == self.candidate["knowledge_policy"]
                and len(ledger["history_sessions"]) == definition["required_closes"],
                "FEATURE_LEDGER",
            )
            complete &= set(ledger["eligible_instruments"])
        require(
            symbols == sorted(complete)
            and len(symbols) == len(set(symbols))
            and receipt["state"] == ("SCORED" if rows else "NO_SIGNAL"),
            "COMPLETE_FEATURE_SCOPE",
        )
        require(
            all(
                len(r["features"]) == 3
                and all(Decimal(v).is_finite() for v in r["features"])
                and Decimal(r["score"]).is_finite()
                for r in rows
            ),
            "FINITE_SCORES",
        )
        started, completed = _instant(receipt["started_at"]), _instant(receipt["completed_at"])
        require(_instant(receipt["ready_admitted_at"]) <= started <= completed, "RECEIPT_CLOCK")
        for symbol in symbols:
            clocks = receipt["dependency_clocks"][symbol]
            require(
                [r["session"] for r in clocks]
                == max((r["history_sessions"] for r in ledgers), key=len),
                "DEPENDENCY_SESSIONS",
            )
            require(
                all(
                    (v is None and self.candidate["knowledge_policy"] == daily.READY_OBSERVED)
                    or v is not None
                    and _instant(v) <= started
                    for r in clocks
                    for v in (r["available_at"], r["observed_at"])
                ),
                "DEPENDENCY_CLOCK",
            )
        lineage = receipt["forecast_lineage"]
        if rows:
            require(
                lineage["model_id"] == model["experiment_id"]
                and lineage["model_root"] == model["root"]
                and lineage["model_manifest_sha256"] == model["manifest_sha256"]
                and lineage["model_specification_sha256"] == model["specification_sha256"]
                and lineage["ordered_factor_refs"] == model["ordered_factor_refs"]
                and lineage["prediction_rows"] == len(rows)
                and started <= _instant(lineage["computed_at"]) <= completed
                and all(
                    lineage[k] is False
                    for k in (
                        "label_used_for_prediction",
                        "model_fit_performed",
                        "new_processor_fit_performed",
                        "pickle_loaded",
                    )
                ),
                "FORECAST_LINEAGE",
            )
        else:
            require(lineage is None, "NO_SIGNAL_LINEAGE")
        return receipt

    def _target(self, signal: dict[str, Any]) -> ForwardTarget:
        receipt = self._receipt(signal["ridge_receipt"])
        args = (
            "ridge-candidate-" + self.candidate["candidate_id"],
            digest(signal),
            receipt["data_binding"]["data_version_id"],
            self.candidate["source_revision"],
            _instant(signal["generated_at"]),
            _instant(signal["execution_at"]),
        )
        limits = tuple(self.candidate["limitations"])
        if not receipt["rows"]:
            return ForwardMarkOnlyTarget(*args, {}, limits)
        return ForwardTopkTarget(
            *args,
            {},
            limits,
            scores=tuple((r["instrument"], Decimal(r["score"])) for r in receipt["rows"]),
            score_session=date.fromisoformat(receipt["session"]),
            policy=TopkPolicy(
                **{
                    **self.candidate["policy"],
                    "risk_degree": Decimal(self.candidate["policy"]["risk_degree"]),
                }
            ),
            native_runtime=self.candidate["native_runtime"],
        )

    def freeze_daily(
        self, *, version_root: Path, data_database: Path, calendar: Calendar
    ) -> dict[str, Any]:
        self._unchanged()
        require(
            self._fresh
            or (self.root / "started.json").exists()
            and self.book.bundle.runtime.status.running
            and self.book.bundle.risk.state.value == "NORMAL",
            "FRESH_OR_RUNNING_NORMAL_BOOK_REQUIRED",
        )
        started = _clock()
        binding = ready_dataset(version_root, data_database)
        end = binding["actual_end"]
        execution = next_execution(end, calendar)
        day = execution.date().isoformat()
        if self.book.db.execute(
            "SELECT 1 FROM ridge_target_packets WHERE day=?", (day,)
        ).fetchone():
            packet = self.load_target(day)
            require(
                packet["signal"]["ridge_receipt"]["data_binding"] == binding, "DAY_ALREADY_FROZEN"
            )
            return packet
        require(
            calendar.expected(started, "daily").date().isoformat() == end
            and _instant(self.owner["created_at"]) <= started < execution
            and end > self.candidate["research_scope_end"],
            "PROSPECTIVE_LATEST_SESSION",
        )
        admission = _admission(data_database, binding["data_version_id"])
        require(_instant(admission["version"]["admitted_at"]) <= started, "READY_NOT_KNOWN")
        version_sha = file_hash(version_root / "version.json")
        require(
            documents._read(version_root / "version.json")["calendar_boundaries"][0] == day,
            "NEXT_CALENDAR_BOUNDARY",
        )
        model = self.candidate["model"]
        receipt = daily.run_daily_ridge_signal(
            model_root=Path(model["root"]),
            model_specification_sha256=model["specification_sha256"],
            model_manifest_sha256=model["manifest_sha256"],
            version_root=version_root,
            data_database=data_database,
            output_root=self.root / "signals" / uuid4().hex,
            source_revision=self.candidate["source_revision"],
            knowledge_policy=self.candidate["knowledge_policy"],
        )
        self._receipt(receipt)
        generated = _clock()
        require(
            started
            <= _instant(receipt["started_at"])
            <= _instant(receipt["completed_at"])
            <= generated
            < execution
            and receipt["data_binding"] == binding,
            "COMPUTATION_CLOCK",
        )
        signal = {
            "ridge_receipt": receipt,
            "ready_admission": admission,
            "calendar_sha256": signed(calendar.document)["evidence_sha256"],
            "version_file_sha256": version_sha,
            "generated_at": generated.isoformat(),
            "execution_at": execution.isoformat(),
        }
        target = self._target(signal)

        def recheck() -> None:
            self._unchanged()
            require(
                ready_dataset(version_root, data_database) == binding
                and _admission(data_database, binding["data_version_id"]) == admission
                and file_hash(version_root / "version.json") == version_sha
                and all(
                    file_hash(version_root / p) == sha
                    for p, sha in receipt["input_physical_sha256"].items()
                ),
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
                        "forward_target": documents._primitive(asdict(target)),
                        "frozen_at": frozen.isoformat(),
                        "commit_checked_at": checked.isoformat(),
                    }
                )
                self.book.db.execute(
                    "INSERT INTO ridge_target_packets VALUES (?,?,?)",
                    (day, identity, canonical(packet).decode()),
                )
                require(checked <= _clock() < execution, "COMMIT_CLOCK")
                self.book.db.execute("COMMIT")
            except BaseException:
                if self.book.db.in_transaction:
                    self.book.db.execute("ROLLBACK")
                raise
        completed = _clock()
        if not checked <= completed < execution:
            self._fresh = False
            self.book.bundle.report_incident("Ridge target commit completion missed open")
            documents._write(
                self.root / "freeze-failed.json",
                signed(
                    {
                        **AUTHORITY,
                        "schema_version": "qtrade.frozen-ridge-freeze-failure.v1",
                        "target_id": identity,
                        "completed_at": completed.isoformat(),
                        "reason": "COMMIT_COMPLETION_NOT_BEFORE_OPEN",
                        "execution_admitted": False,
                    }
                ),
            )
            raise ValueError("RIDGE_CANDIDATE_COMMIT_COMPLETION_CLOCK")
        return packet

    def load_target(self, day: str) -> dict[str, Any]:
        self._unchanged()
        require(date.fromisoformat(day).isoformat() == day, "DAY")
        row = self.book.db.execute(
            "SELECT payload FROM ridge_target_packets WHERE day=?", (day,)
        ).fetchone()
        require(row is not None, "TARGET_REQUIRED")
        packet = documents._checked(json.loads(row[0]))
        signal = packet["signal"]
        target = self._target(signal)
        receipt = signal["ridge_receipt"]
        binding = receipt["data_binding"]
        admission = signal["ready_admission"]
        event = documents._checked(json.loads(admission["event"]["payload"]))
        require(
            event["evidence_sha256"] == admission["event"]["event_id"] == binding["ready_event_id"]
            and event["kind"] == "QLIB_DATA_READY"
            and event["version_id"] == binding["data_version_id"]
            and event["manifest_sha256"]
            == admission["version"]["manifest_sha256"]
            == binding["manifest_sha256"]
            and event["actual_end"] == admission["version"]["actual_end"] == binding["actual_end"]
            and event["admitted_at"]
            == admission["version"]["admitted_at"]
            == receipt["ready_admitted_at"],
            "READY_PROOF",
        )
        require(
            packet["schema_version"] == TARGET_SCHEMA
            and packet["candidate_id"] == self.candidate["candidate_id"]
            and packet["candidate_sha256"] == self.candidate["evidence_sha256"]
            and packet["forward_target"] == documents._primitive(asdict(target))
            and packet["target_id"] == target.identity
            and target.execution_at.date().isoformat() == day,
            "TARGET_IDENTITY",
        )
        require(
            _instant(receipt["completed_at"])
            <= target.generated_at
            <= _instant(packet["frozen_at"])
            <= _instant(packet["commit_checked_at"])
            < target.execution_at,
            "TARGET_CLOCK",
        )
        frozen = self.book.db.execute(
            "SELECT payload,frozen_at FROM targets WHERE id=?", (target.identity,)
        ).fetchone()
        require(
            frozen is not None
            and documents._target(json.loads(frozen[0])) == target
            and frozen[1] == packet["frozen_at"],
            "BOOK_TARGET_CHANGED",
        )
        return packet

    def observe(self, session: ObservedSession) -> dict[str, Any]:
        self._unchanged()
        self._started()
        stamp = _clock()
        packet = self.load_target(str(session.trading_day))
        target = documents._target(packet["forward_target"])
        old = self.book.db.execute(
            "SELECT status FROM sessions WHERE day=?", (str(session.trading_day),)
        ).fetchone()
        require(
            old is not None
            and old[0] == "COMPLETE"
            or stamp.astimezone(SHANGHAI).date() == session.trading_day,
            "ACTUAL_EXECUTION_DAY",
        )
        require(
            packet["signal"]["calendar_sha256"] == session.calendar_evidence
            and packet["signal"]["ridge_receipt"]["session"] == str(session.previous_session)
            and target.execution_at == session.open_at
            and set(session.securities) == set(self.candidate["model"]["instruments"]),
            "SESSION_LINEAGE",
        )
        return signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.frozen-ridge-observation.v1",
                "candidate_id": self.candidate["candidate_id"],
                "target_id": target.identity,
                "observation": self.book.observe(target, session, now=stamp),
            }
        )

    def status(self) -> dict[str, Any]:
        self._unchanged()
        return signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.frozen-ridge-status.v1",
                "candidate_id": self.candidate["candidate_id"],
                "mode": "PAPER",
                "running": self.book.bundle.runtime.status.running,
                "risk_state": self.book.bundle.risk.state.value,
                "cash": str(self.book.bundle.ledger.account.cash),
                "holdings": {
                    s: p.quantity
                    for s, p in self.book.bundle.ledger.account.positions.items()
                    if p.quantity
                },
                "sessions": self.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
                "automatic_recovery": False,
            }
        )
