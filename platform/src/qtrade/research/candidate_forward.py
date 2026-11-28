"""Frozen independent candidates over the existing durable PAPER account.

Reuse audit: archived research owns provenance, existing factor definitions own
scores, READY/evaluator readers own daily files/clocks, ForwardPaperBook owns
portfolio -> risk -> OMS -> execution -> PaperGateway and durable accounting.
No ACTIVE selection, old account authority, model fit, external order or daemon.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from datetime import UTC, date, datetime
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from qtrade.domain import RuntimeMode
from qtrade.execution import FeeSchedule
from qtrade.execution.paper import CommissionPolicy
from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research.data_versions import file_hash
from qtrade.research.experiment_comparison import ArchiveInput, load_archive
from qtrade.research.factor_evaluation import _known, _price, _read_dataset
from qtrade.research.factor_registry import evaluate_builtin, factor_ref, validate_definition
from qtrade.research.factor_strategy_contract import validate_strategy
from qtrade.research.forward_paper import (
    ForwardMarkOnlyTarget,
    ForwardPaperBook,
    ForwardTarget,
    ForwardTopkTarget,
    ObservedSession,
)
from qtrade.research.forward_prediction import next_execution
from qtrade.research.qlib_publication import verify_signed
from qtrade.research.strategy_contract import _admission, ready_dataset, validate_data_binding
from qtrade.research.topk_forward import ALLOCATION, TopkPolicy, native_runtime
from qtrade.research.topk_forward import LIMITATIONS as TOPK_LIMITATIONS
from qtrade.research.workflow import canonical, digest

SCHEMA = "qtrade.research-paper-candidate.v1"
TOPK_SCHEMA = "qtrade.research-paper-candidate.v2"
STORE_SCHEMA = "qtrade.isolated-candidate-paper-store.v1"
TARGET_SCHEMA = "qtrade.candidate-forward-target.v1"
CANDIDATE_FIELDS = {
    *AUTHORITY,
    "schema_version",
    "candidate_nonce",
    "candidate_id",
    "evidence_sha256",
    "name",
    "created_at",
    "mode",
    "signal_kind",
    "factor_ref",
    "model_ref",
    "processor",
    "research_reference",
    "research_definition",
    "research_data_binding",
    "research_scope_end",
    "research_completed_at",
    "instruments",
    "allocation_method",
    "topk",
    "risk_degree",
    "opening_cash",
    "fees",
    "execution_kind",
    "research_execution_reference",
    "source_revision",
    "implementation_sources",
    "production_account_admission",
    "model_activation",
    "active_model_mutation",
    "limitations",
}
SOURCE_FILES = (
    "src/qtrade/research/candidate_forward.py",
    "scripts/run_candidate_paper.py",
    "src/qtrade/research/forward_paper.py",
    "src/qtrade/research/topk_forward.py",
    "src/qtrade/research/forward_prediction.py",
    "src/qtrade/research/factor_registry.py",
    "src/qtrade/research/factor_evaluation.py",
    "src/qtrade/research/signal_baselines.py",
    "src/qtrade/runtime/paper.py",
    "src/qtrade/execution/paper.py",
    "src/qtrade/service.py",
    "src/qtrade/risk/engine.py",
    "src/qtrade/oms/manager.py",
    "src/qtrade/execution/reservations.py",
    "src/qtrade/accounting/ledger.py",
    "src/qtrade/accounting/sellability.py",
    "src/qtrade/control/runtime.py",
    "src/qtrade/control/readiness.py",
    "src/qtrade/persistence/sqlite.py",
    "src/qtrade/reconciliation/engine.py",
    "src/qtrade/domain/models.py",
)
LIMITATIONS = [
    "INTERNAL_ISOLATED_PAPER_ONLY_NO_PRODUCTION_OR_ACTIVE_AUTHORITY",
    "END_OF_DAY_OBSERVED_OPEN_PRICE_SIMULATION_NOT_REALTIME_EXECUTION",
    "DAILY_READY_VERSION_ADVANCES_CANDIDATE_AND_PROCESSORS_STAY_FIXED",
    "UNKNOWN_LIMIT_ST_SUSPENSION_CORPORATE_ACTION_OR_VOLUME_BLOCKS_ORDERS",
    "NO_SIGNAL_IS_MARK_ONLY_NOT_LIQUIDATION",
    "UNPRICED_HOLDING_HALTS_WITH_NULL_NAV_AND_REQUIRES_HUMAN_MARK_RECONCILIATION",
    "FROZEN_RESEARCH_EXECUTION_SETTINGS_ARE_NOT_FORWARD_CONSTRAINT_CERTIFICATION",
    "FORWARD_TOPK_EQUAL_WEIGHT_IS_NOT_HISTORICAL_TOPK_DROPOUT",
    "RESEARCH_SELECTION_AND_ADJUSTMENT_LIMITATIONS_REMAIN",
    "FACTOR_FEATURE_MODEL_FORWARD_ADAPTER_NOT_IMPLEMENTED",
]


def _limitations(value: dict[str, Any]) -> list[str]:
    if value.get("allocation_method") == ALLOCATION:
        return [item for item in LIMITATIONS
                if item != "FORWARD_TOPK_EQUAL_WEIGHT_IS_NOT_HISTORICAL_TOPK_DROPOUT"] + list(
                    TOPK_LIMITATIONS)
    return LIMITATIONS


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("CANDIDATE_FORWARD_" + code)


def _disabled() -> None:
    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED_REQUIRED"
    )


def _stamp(now: datetime | None) -> datetime:
    value = now or datetime.now(UTC)
    require(value.tzinfo is not None and value.utcoffset() is not None, "AWARE_CLOCK_REQUIRED")
    return value


def _primitive(value: Any) -> Any:
    if isinstance(value, (Decimal, date)):
        return value.isoformat() if isinstance(value, date) else str(value)
    if type(value) is dict:
        return {key: _primitive(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return [_primitive(item) for item in value]
    return value


def _checked(value: Any) -> dict[str, Any]:
    require(type(value) is dict and len(canonical(value)) <= 16_000_000, "DOCUMENT_BOUND")
    verify_signed(value)
    require(
        all(
            type(value.get(key)) is type(expected) and value[key] == expected
            for key, expected in AUTHORITY.items()
        ),
        "AUTHORITY",
    )
    return cast(dict[str, Any], value)


def _read(path: Path) -> dict[str, Any]:
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
        and path.stat().st_size <= 16_000_000,
        "DOCUMENT_PATH",
    )
    return _checked(json.loads(path.read_bytes()))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(canonical(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _sources() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[3]
    return {name: file_hash(repo / name) for name in SOURCE_FILES}


def _fee_document(fees: FeeSchedule) -> dict[str, Any]:
    return cast(dict[str, Any], _primitive(asdict(fees)))


def _fees(value: dict[str, Any]) -> FeeSchedule:
    numeric_fields = {
        "commission_rate",
        "sell_tax_rate",
        "minimum_commission",
        "exchange_handling_rate",
        "regulatory_rate",
        "transfer_rate",
    }
    require(
        type(value) is dict
        and set(value) == {*numeric_fields, "version", "commission_policy", "source_url"},
        "FEE_FIELDS",
    )
    require(
        all(
            type(value[key]) is str and re.fullmatch(r"(?:0|[1-9]\d*)(?:\.\d+)?", value[key])
            for key in numeric_fields
        ),
        "FEE_DECIMAL_STRINGS_REQUIRED",
    )
    numbers = {
        key: Decimal(value[key])
        for key in (
            "commission_rate",
            "sell_tax_rate",
            "minimum_commission",
            "exchange_handling_rate",
            "regulatory_rate",
            "transfer_rate",
        )
    }
    return FeeSchedule(
        value["version"],
        **numbers,
        commission_policy=CommissionPolicy(value["commission_policy"]),
        source_url=value["source_url"],
    )


def candidate_identity(value: dict[str, Any]) -> str:
    return digest(
        {key: item for key, item in value.items() if key not in {"candidate_id", "evidence_sha256"}}
    )


def validate_candidate(value: Any, *, verify_sources: bool = True) -> dict[str, Any]:
    value = _checked(value)
    is_topk = value.get("schema_version") == TOPK_SCHEMA
    require(
        set(value) == CANDIDATE_FIELDS | ({"topk_policy", "native_runtime"} if is_topk else set())
        and value.get("schema_version") in {SCHEMA, TOPK_SCHEMA}
        and value.get("candidate_id") == candidate_identity(value),
        "CANDIDATE_IDENTITY",
    )
    require(
        value.get("mode") == "PAPER"
        and value.get("model_ref") is None
        and value.get("signal_kind") == "FIXED_FACTOR",
        "UNSUPPORTED_MODEL_FORWARD",
    )
    require(
        value.get("model_activation") is False
        and value.get("active_model_mutation") is False
        and value.get("production_account_admission") is False,
        "ISOLATED_ONLY",
    )
    definition = validate_strategy(value["research_definition"])
    require(
        value["factor_ref"] == factor_ref(definition["factor_definition"])
        and value["processor"] == {"kind": "NONE_FIXED_FACTOR", "fitting": False}
        and value["research_scope_end"] >= definition["spec"]["segments"]["test"][1]
        and value["research_execution_reference"] == definition["execution"]
        and definition["factor_definition"]["alias"] in {"momentum20", "lowvol20"},
        "FROZEN_REFERENCES",
    )
    require(
        all(
            type(value[key]) is str and re.fullmatch(r"(?:0|[1-9]\d*)(?:\.\d+)?", value[key])
            for key in ("risk_degree", "opening_cash")
        ),
        "ALLOCATION_DECIMAL_STRINGS_REQUIRED",
    )
    validate_data_binding(value["research_data_binding"])
    require(
        type(value["instruments"]) is list
        and 1 <= len(value["instruments"]) <= 6000
        and value["instruments"] == sorted(set(value["instruments"]))
        and all(
            type(symbol) is str and re.fullmatch(r"(?:SH|SZ)\d{6}", symbol)
            for symbol in value["instruments"]
        ),
        "FROZEN_UNIVERSE",
    )
    require(
        type(value["source_revision"]) is str
        and re.fullmatch(r"[a-f0-9]{40}", value["source_revision"]) is not None
        and type(value["candidate_nonce"]) is str
        and re.fullmatch(r"[a-f0-9]{32}", value["candidate_nonce"]) is not None,
        "SOURCE_OR_NONCE",
    )
    require(
        type(value["topk"]) is int
        and 1 <= value["topk"] <= 100
        and Decimal("0") < Decimal(value["risk_degree"]) <= Decimal("0.95")
        and Decimal(value["opening_cash"]).is_finite()
        and Decimal(value["opening_cash"]) > 0,
        "ALLOCATION",
    )
    require(
        value["allocation_method"] == (ALLOCATION if is_topk else "TOPK_EQUAL_WEIGHT_EVERY_SESSION")
        and value["execution_kind"] == "SIMULATED_END_OF_DAY_OPEN_PRICE"
        and value["limitations"] == _limitations(value),
        "POLICIES",
    )
    if is_topk:
        policy = dict(value["topk_policy"])
        require(set(policy) == {"topk", "n_drop", "hold_thresh", "risk_degree"}, "TOPK_POLICY")
        policy["risk_degree"] = Decimal(policy["risk_degree"])
        TopkPolicy(**policy).validate()
        original = definition["spec"]["portfolio"]
        require(
            value["topk_policy"] == {key: original[key] for key in policy}
            and value["topk"] == policy["topk"]
            and Decimal(value["risk_degree"]) == policy["risk_degree"],
            "TOPK_RESEARCH_POLICY_MISMATCH",
        )
        if verify_sources:
            require(value["native_runtime"] == native_runtime(), "FROZEN_NATIVE_RUNTIME_CHANGED")
    _fees(value["fees"])
    require(datetime.fromisoformat(value["created_at"]).tzinfo is not None, "CANDIDATE_CLOCK")
    completed = datetime.fromisoformat(value["research_completed_at"])
    require(
        completed.tzinfo is not None and completed <= datetime.fromisoformat(value["created_at"]),
        "RESEARCH_MUST_PRECEDE_CANDIDATE",
    )
    if verify_sources:
        require(value["implementation_sources"] == _sources(), "FROZEN_RUNTIME_SOURCE_CHANGED")
    return cast(dict[str, Any], value)


def candidate_from_archive(
    research: ArchiveInput,
    *,
    name: str,
    opening_cash: Decimal,
    fees: FeeSchedule,
    topk: int,
    risk_degree: Decimal,
    source_revision: str,
    now: datetime | None = None,
    allocation_method: str = "TOPK_EQUAL_WEIGHT_EVERY_SESSION",
) -> dict[str, Any]:
    """Freeze a new independent candidate from an accepted exact factor archive.

    Legacy equal weighting remains explicit. The opt-in v2 native Topk path
    freezes the historical selection settings and a separate raw Paper contract.
    """
    _disabled()
    require(allocation_method in {"TOPK_EQUAL_WEIGHT_EVERY_SESSION", ALLOCATION},
            "ALLOCATION_METHOD")
    stamp = _stamp(now)
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,59}", name) is not None
        and re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None,
        "NAME_OR_SOURCE",
    )
    archive = load_archive(research)
    require(
        len(archive["rows"]) == 1 and archive["rows"][0]["state"] == "ACCEPTED_RESEARCH_RESULT",
        "ACCEPTED_FACTOR_RESEARCH_REQUIRED",
    )
    require(
        archive["rows"][0]["archive_kind"] in {"FACTOR_V1", "FACTOR_LONG"},
        "RESEARCH_SIGNAL_FORWARD_ADAPTER_NOT_IMPLEMENTED",
    )
    name_on_disk = (
        "reference-definition.json"
        if archive["rows"][0]["archive_kind"] == "FACTOR_LONG"
        else "strategy-definition.json"
    )
    definition = validate_strategy(json.loads((research.root / name_on_disk).read_bytes()))
    require(
        definition["spec"]["factor_ref"] == archive["rows"][0]["factor_ref"],
        "RESEARCH_FACTOR_RELATION",
    )
    factor = validate_definition(definition["factor_definition"])
    require(factor["alias"] in {"momentum20", "lowvol20"}, "FIXED_FACTOR_PATH_NOT_IMPLEMENTED")
    research_result = _checked(json.loads((research.root / "result.json").read_bytes()))
    completed = datetime.fromisoformat(research_result["completed_at"])
    require(completed.tzinfo is not None and completed <= stamp, "RESEARCH_MUST_PRECEDE_CANDIDATE")
    instruments = archive["rows"][0]["net_contract"]["instruments"]
    require(type(instruments) is list and bool(instruments), "RESEARCH_UNIVERSE_REQUIRED")
    body = {
        **AUTHORITY,
        "schema_version": TOPK_SCHEMA if allocation_method == ALLOCATION else SCHEMA,
        "candidate_nonce": uuid4().hex,
        "name": name,
        "created_at": stamp.isoformat(),
        "mode": "PAPER",
        "signal_kind": "FIXED_FACTOR",
        "factor_ref": factor_ref(factor),
        "model_ref": None,
        "processor": {"kind": "NONE_FIXED_FACTOR", "fitting": False},
        "research_reference": archive["reference"],
        "research_definition": definition,
        "research_data_binding": research_result["data_binding"],
        "research_scope_end": max(
            definition["spec"]["segments"]["test"][1],
            research_result["schedule"][-1]["execution_session"],
        ),
        "research_completed_at": completed.isoformat(),
        "instruments": instruments,
        "allocation_method": allocation_method,
        "topk": topk,
        "risk_degree": str(risk_degree),
        "opening_cash": str(opening_cash),
        "fees": _fee_document(fees),
        "execution_kind": "SIMULATED_END_OF_DAY_OPEN_PRICE",
        "research_execution_reference": definition["execution"],
        "source_revision": source_revision,
        "implementation_sources": _sources(),
        "production_account_admission": False,
        "model_activation": False,
        "active_model_mutation": False,
        "limitations": [],
    }
    if allocation_method == ALLOCATION:
        portfolio = definition["spec"]["portfolio"]
        body["topk_policy"] = {key: portfolio[key]
                               for key in ("topk", "n_drop", "hold_thresh", "risk_degree")}
        body["native_runtime"] = native_runtime()
    body["limitations"] = _limitations(body)
    return validate_candidate(signed({**body, "candidate_id": candidate_identity(body)}))


def _target(payload: dict[str, Any]) -> ForwardTarget:
    fields = dict(payload)
    for key in ("generated_at", "execution_at"):
        fields[key] = datetime.fromisoformat(fields[key])
    fields["weights"] = {symbol: Decimal(weight) for symbol, weight in fields["weights"].items()}
    fields["limitations"] = tuple(fields["limitations"])
    if fields.get("action") == "TOPK_DROPOUT":
        fields["scores"] = tuple((s, Decimal(v)) for s, v in fields["scores"])
        fields["score_session"] = datetime.fromisoformat(fields["score_session"]).date()
        fields["policy"] = TopkPolicy(**{**fields["policy"],
                                         "risk_degree": Decimal(fields["policy"]["risk_degree"])})
        return ForwardTopkTarget(**fields)
    return (
        ForwardMarkOnlyTarget(**fields)
        if fields.get("action") == "MARK_ONLY"
        else ForwardTarget(**fields)
    )


class CandidatePaper:
    """Only a store created by this adapter can be reopened; no account adoption."""

    def __init__(self, root: Path, candidate_id: str):
        _disabled()
        require(not any(part.is_symlink() for part in (root, *root.parents)), "STORE_PATH_ALIAS")
        self.root = root
        require(
            root.is_dir()
            and all(
                not path.is_symlink() and (not path.is_file() or path.stat().st_nlink == 1)
                for path in root.rglob("*")
            ),
            "STORE_FILE_ALIAS",
        )
        self.owner, self.candidate = _read(root / "owner.json"), _read(root / "candidate.json")
        validate_candidate(self.candidate)
        require(
            self.owner.get("schema_version") == STORE_SCHEMA
            and self.owner.get("candidate_id") == candidate_id == self.candidate["candidate_id"]
            and self.owner.get("candidate_sha256") == self.candidate["evidence_sha256"]
            and self.owner.get("mode") == "PAPER",
            "NEW_CANDIDATE_STORE_REQUIRED",
        )
        for name in ("forward.sqlite", "operations.sqlite"):
            path = root / "paper" / name
            require(
                path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
                "ISOLATED_ACCOUNT_DATABASE_REQUIRED",
            )
        self.book = ForwardPaperBook(
            root / "paper",
            strategy_id="candidate-" + candidate_id,
            mode=RuntimeMode.PAPER,
            opening_cash=Decimal(self.candidate["opening_cash"]),
            fees=_fees(self.candidate["fees"]),
        )
        require(
            self.book.db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name='candidate_target_packets'"
            ).fetchone()
            is not None,
            "CANDIDATE_TARGET_STORE_REQUIRED",
        )

    @classmethod
    def create(
        cls, root: Path, candidate: dict[str, Any], *, actor: str, now: datetime | None = None
    ) -> CandidatePaper:
        _disabled()
        stamp = _stamp(now)
        candidate = validate_candidate(candidate)
        require(type(actor) is str and 1 <= len(actor.strip()) <= 80, "HUMAN_ACTOR_REQUIRED")
        require(
            not root.exists() and not any(part.is_symlink() for part in (root, *root.parents)),
            "NEW_STORE_REQUIRED",
        )
        require(
            not any(
                (parent / marker).exists()
                for parent in root.parents
                for marker in (
                    "forward.sqlite",
                    "operations.sqlite",
                    "owner.json",
                    "version.json",
                    "manifest.json",
                )
            ),
            "STORE_MUST_BE_SEPARATE_FROM_EXISTING_ACCOUNT_OR_ARCHIVE",
        )
        require(datetime.fromisoformat(candidate["created_at"]) <= stamp, "STORE_CLOCK")
        root.mkdir(parents=True, exist_ok=False)
        _write(root / "candidate.json", candidate)
        _write(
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
                    "mode": "PAPER",
                    "existing_account_adoption": False,
                }
            ),
        )
        book = ForwardPaperBook(
            root / "paper",
            strategy_id="candidate-" + candidate["candidate_id"],
            mode=RuntimeMode.PAPER,
            opening_cash=Decimal(candidate["opening_cash"]),
            fees=_fees(candidate["fees"]),
        )
        book.db.execute(
            "CREATE TABLE candidate_target_packets "
            "(day TEXT PRIMARY KEY, target_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)"
        )
        book.db.close()
        return cls(root, candidate["candidate_id"])

    def _unchanged(self) -> None:
        _disabled()
        require(
            _read(self.root / "owner.json") == self.owner
            and _read(self.root / "candidate.json") == self.candidate,
            "FROZEN_STORE_CHANGED",
        )
        validate_candidate(self.candidate)

    def start_new(self, *, actor: str, now: datetime | None = None) -> None:
        self._unchanged()
        require(type(actor) is str and 1 <= len(actor.strip()) <= 80, "HUMAN_ACTOR_REQUIRED")
        require(
            not (self.root / "started.json").exists()
            and self.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0,
            "NEW_ACCOUNT_START_ONLY",
        )
        _write(
            self.root / "started.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": "qtrade.candidate-paper-start.v1",
                    "candidate_id": self.candidate["candidate_id"],
                    "store_nonce": self.owner["store_nonce"],
                    "actor": actor,
                    "at": _stamp(now).isoformat(),
                    "request_id": uuid4().hex,
                    "existing_account_recovery": False,
                }
            ),
        )
        try:
            self.book.recover(actor=actor)
        except Exception:
            self.book.bundle.report_incident("candidate initial start did not complete")
            raise

    def _started(self) -> dict[str, Any]:
        require((self.root / "started.json").is_file(), "NEW_ACCOUNT_NOT_STARTED")
        started = _read(self.root / "started.json")
        require(
            started.get("schema_version") == "qtrade.candidate-paper-start.v1"
            and started.get("candidate_id") == self.candidate["candidate_id"]
            and started.get("store_nonce") == self.owner["store_nonce"]
            and started.get("existing_account_recovery") is False,
            "START_GRANT_STORE_MISMATCH",
        )
        return started

    def recover(self, *, actor: str) -> None:
        self._unchanged()
        self._started()
        require(type(actor) is str and 1 <= len(actor.strip()) <= 80, "HUMAN_ACTOR_REQUIRED")
        last = self.book.db.execute(
            "SELECT result FROM sessions ORDER BY day DESC LIMIT 1"
        ).fetchone()
        if last and (last[0] is None or json.loads(last[0])["net_asset_value"] is None):
            self.book.bundle.report_incident("candidate held mark reconciliation still required")
            raise ValueError("CANDIDATE_FORWARD_MARK_RECONCILIATION_REQUIRED")
        self.book.recover(actor=actor)

    def freeze_daily(
        self,
        *,
        version_root: Path,
        data_database: Path,
        calendar: Calendar,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        self._unchanged()
        stamp = _stamp(now)
        binding = ready_dataset(version_root, data_database)
        end = binding["actual_end"]
        require(
            calendar.expected(stamp, "daily").date().isoformat() == end,
            "LATEST_COMPLETE_DAILY_VERSION_REQUIRED",
        )
        execution = next_execution(end, calendar)
        execution_day = execution.date().isoformat()
        if self.book.db.execute(
            "SELECT 1 FROM candidate_target_packets WHERE day=?", (execution_day,)
        ).fetchone():
            packet = self.load_target(execution_day)
            require(packet["data_binding"] == binding, "DAILY_VERSION_ALREADY_FROZEN")
            return packet
        require(
            datetime.fromisoformat(self.owner["created_at"]) <= stamp < execution
            and end > self.candidate["research_scope_end"],
            "PROSPECTIVE_NEW_SESSION_REQUIRED",
        )
        admitted = _admission(data_database, binding["data_version_id"])["version"]["admitted_at"]
        require(datetime.fromisoformat(admitted) <= stamp, "READY_NOT_KNOWN_AT_TARGET_TIME")
        factor = validate_definition(self.candidate["research_definition"]["factor_definition"])
        dataset = _read_dataset(
            version_root,
            data_database,
            self.candidate["instruments"],
            decisions=[{"session": end, "decision_at": stamp.isoformat()}],
            required_closes=factor["required_closes"],
            label_horizon=0,
        )
        boundaries = dataset["version_manifest"]["calendar_boundaries"]
        require(
            bool(boundaries) and boundaries[0] == execution.date().isoformat(),
            "NEXT_SESSION_CALENDAR_MISMATCH",
        )
        sessions = dataset["calendar"][-factor["required_closes"] :]
        require(len(sessions) == factor["required_closes"], "FACTOR_WARMUP_REQUIRED")
        histories, excluded = {}, []
        for instrument in self.candidate["instruments"]:
            rows = [dataset["rows"][instrument].get(day) for day in sessions]
            known, reason = _known([row for row in rows if row is not None], stamp)
            prices = [_price(row) for row in rows]
            qualified = all(
                any(
                    start <= day <= finish
                    for start, finish in dataset["intervals"].get(instrument, [])
                )
                for day in sessions
            )
            if not qualified or any(price is None for price in prices):
                excluded.append(
                    {"instrument": instrument, "reason": "INCOMPLETE_QUALIFIED_CLOSE_GRID"}
                )
            elif not known:
                excluded.append({"instrument": instrument, "reason": reason})
            else:
                histories[instrument] = tuple(cast(Decimal, price) for price in prices)
        scores = evaluate_builtin(factor, histories) if histories else {}
        ordered = sorted(scores, key=lambda symbol: (-scores[symbol], symbol))[
            : self.candidate["topk"]
        ]
        weights = (
            {
                symbol: (Decimal(self.candidate["risk_degree"]) / len(ordered)).quantize(
                    Decimal("0.000000000001"), rounding=ROUND_DOWN
                )
                for symbol in ordered
            }
            if ordered
            else {}
        )
        signal = {
            "candidate_id": self.candidate["candidate_id"],
            "data_binding": binding,
            "calendar_sha256": signed(calendar.document)["evidence_sha256"],
            "generated_at": stamp.isoformat(),
            "execution_at": execution.isoformat(),
            "scores": {symbol: str(value) for symbol, value in scores.items()},
            "excluded": excluded,
        }
        target_type = ForwardTarget if weights else ForwardMarkOnlyTarget
        args = (
            "candidate-" + self.candidate["candidate_id"],
            digest(signal),
            binding["data_version_id"],
            self.candidate["source_revision"],
            stamp,
            execution,
            weights if self.candidate["allocation_method"] != ALLOCATION else {},
            tuple(self.candidate["limitations"]),
        )
        target: ForwardTarget
        if self.candidate["allocation_method"] == ALLOCATION:
            policy = self.candidate["topk_policy"]
            target = ForwardTopkTarget(
                *args, scores=tuple((s, scores[s]) for s in sorted(scores)),
                score_session=datetime.fromisoformat(end).date(),
                policy=TopkPolicy(**{**policy, "risk_degree": Decimal(policy["risk_degree"])}),
                native_runtime=self.candidate["native_runtime"],
            )
        else:
            target = target_type(*args)
        # The existing target and the candidate's evidence packet commit in one
        # SQLite transaction. No file/DB split leaves an unrecoverable half target.
        with self.book._lock:
            self.book.db.execute("BEGIN IMMEDIATE")
            try:
                identity = self.book.freeze(target, now=stamp)
                require(
                    ready_dataset(version_root, data_database) == binding, "DAILY_INPUT_CHANGED"
                )
                packet = signed(
                    {
                        **AUTHORITY,
                        "schema_version": TARGET_SCHEMA,
                        **signal,
                        "target_id": identity,
                        "action": ("TOPK_DROPOUT" if isinstance(target, ForwardTopkTarget)
                                   else "REBALANCE" if weights else "MARK_ONLY"),
                        "forward_target": _primitive(asdict(target)),
                        "candidate_sha256": self.candidate["evidence_sha256"],
                    }
                )
                self.book.db.execute(
                    "INSERT INTO candidate_target_packets VALUES (?,?,?)",
                    (execution_day, identity, canonical(packet).decode()),
                )
                self.book.db.execute("COMMIT")
            except BaseException:
                if self.book.db.in_transaction:
                    self.book.db.execute("ROLLBACK")
                raise
        return packet

    def load_target(self, day: str) -> dict[str, Any]:
        self._unchanged()
        require(re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) is not None, "DAY")
        row = self.book.db.execute(
            "SELECT payload FROM candidate_target_packets WHERE day=?", (day,)
        ).fetchone()
        require(row is not None, "FROZEN_TARGET_REQUIRED")
        packet = _checked(json.loads(row[0]))
        target = _target(packet["forward_target"])
        require(
            packet.get("schema_version") == TARGET_SCHEMA
            and packet.get("candidate_id") == self.candidate["candidate_id"]
            and packet.get("candidate_sha256") == self.candidate["evidence_sha256"]
            and target.identity == packet["target_id"],
            "TARGET_IDENTITY",
        )
        validate_data_binding(packet["data_binding"])
        signal = {
            key: packet[key]
            for key in (
                "candidate_id",
                "data_binding",
                "calendar_sha256",
                "generated_at",
                "execution_at",
                "scores",
                "excluded",
            )
        }
        require(
            target.signal_id == digest(signal)
            and target.strategy_id == "candidate-" + self.candidate["candidate_id"]
            and target.source_revision == self.candidate["source_revision"]
            and target.data_version == packet["data_binding"]["data_version_id"]
            and target.generated_at.isoformat() == packet["generated_at"]
            and target.execution_at.isoformat() == packet["execution_at"]
            and target.execution_at.date().isoformat() == day
            and target.limitations == tuple(self.candidate["limitations"])
            and packet["action"]
            == ("TOPK_DROPOUT" if isinstance(target, ForwardTopkTarget)
                else "MARK_ONLY" if isinstance(target, ForwardMarkOnlyTarget) else "REBALANCE"),
            "TARGET_LINEAGE",
        )
        if isinstance(target, ForwardTopkTarget):
            require(
                self.candidate["allocation_method"] == ALLOCATION
                and target.native_runtime == self.candidate["native_runtime"]
                and _primitive(asdict(target.policy)) == self.candidate["topk_policy"]
                and target.scores == tuple((s, Decimal(packet["scores"][s]))
                                           for s in sorted(packet["scores"]))
                and target.score_session.isoformat() == packet["data_binding"]["actual_end"],
                "TOPK_TARGET_LINEAGE",
            )
        else:
            require(self.candidate["allocation_method"] != ALLOCATION, "TOPK_TARGET_REQUIRED")
        frozen = self.book.db.execute(
            "SELECT payload FROM targets WHERE id=?", (target.identity,)
        ).fetchone()
        require(
            frozen is not None and _target(json.loads(frozen[0])).identity == target.identity,
            "NATIVE_FROZEN_TARGET_REQUIRED",
        )
        return packet

    def observe(self, session: ObservedSession, *, now: datetime | None = None) -> dict[str, Any]:
        self._unchanged()
        stamp = _stamp(now)
        self._started()
        packet = self.load_target(session.trading_day.isoformat())
        existing = self.book.db.execute(
            "SELECT status FROM sessions WHERE day=?", (session.trading_day.isoformat(),)
        ).fetchone()
        require(
            existing is not None
            and existing[0] == "COMPLETE"
            or stamp.astimezone(SHANGHAI).date() == session.trading_day,
            "HISTORICAL_EXECUTION_SESSION_FORBIDDEN",
        )
        require(
            packet["calendar_sha256"] == session.calendar_evidence
            and packet["data_binding"]["actual_end"] == session.previous_session.isoformat()
            and datetime.fromisoformat(packet["execution_at"]) == session.open_at,
            "OBSERVED_SESSION_LINEAGE",
        )
        result = self.book.observe(_target(packet["forward_target"]), session, now=stamp)
        return signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.candidate-paper-observation.v1",
                "candidate_id": self.candidate["candidate_id"],
                "target_id": packet["target_id"],
                "mode": "PAPER",
                "observation": result,
                "model_activation": False,
                "active_model_mutation": False,
            }
        )

    def status(self) -> dict[str, Any]:
        self._unchanged()
        last = self.book.db.execute(
            "SELECT day,result,status FROM sessions ORDER BY day DESC LIMIT 1"
        ).fetchone()
        last_observation = None
        if last:
            value = json.loads(last[1]) if last[1] else {}
            last_observation = {
                "session": last[0],
                "receipt_status": last[2],
                "status": value.get("status"),
                "observed_at": value.get("observed_at"),
                "net_asset_value": value.get("net_asset_value"),
            }
        return signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.candidate-paper-status.v1",
                "candidate_id": self.candidate["candidate_id"],
                "mode": "PAPER",
                "running": self.book.bundle.runtime.status.running,
                "risk_state": self.book.bundle.risk.state.value,
                "cash": str(self.book.bundle.ledger.account.cash),
                "holdings": {
                    symbol: row.quantity
                    for symbol, row in self.book.bundle.ledger.account.positions.items()
                    if row.quantity
                },
                "execution_kind": "SIMULATED_END_OF_DAY_OPEN_PRICE",
                "net_asset_value": None,
                "last_observation": last_observation,
                "sessions": self.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
                "limitations": LIMITATIONS,
            }
        )
