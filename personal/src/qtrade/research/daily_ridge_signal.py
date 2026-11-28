"""Admit one explicit READY day's factors for the existing frozen Ridge predictor.

Reuse audit: READY/evaluator readers own data identity and clocks, the frozen
forecast owns saved transforms, and registered factors own arithmetic. This
receipt grants no candidate, target, account or gateway authority.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_long_evaluation as archive
from qtrade.research import factor_model_forecast as forecast
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_feature_model import verify_model_archive
from qtrade.research.factor_registry import evaluate_builtin, factor_ref, validate_definition
from qtrade.research.strategy_contract import _admission, ready_dataset
from qtrade.research.workflow import digest

SOURCES = ("src/qtrade/research/daily_ridge_signal.py", "scripts/run_daily_ridge_signal.py")
ROW_CLOCKS = "ROW_DUAL_CLOCK"
READY_OBSERVED = "FROZEN_READY_SYSTEM_OBSERVATION"


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("DAILY_RIDGE_SIGNAL_" + code)


def _pinned_model(root: Path, specification_sha256: str, manifest_sha256: str
                  ) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = forecast._bound_json(root / "manifest.json", manifest_sha256)
    require(verify_model_archive(root, specification_sha256=specification_sha256)
            == manifest, "MODEL_CHANGED")
    entry = next(row for row in manifest["files"] if row["path"] == "specification.json")
    return manifest, forecast._bound_json(
        root / "specification.json", entry["sha256"], entry["bytes"])


def collect_features(dataset: dict[str, Any], definitions: list[dict[str, Any]],
                     instruments: list[str], barrier: datetime, *,
                     ready_observed_at: datetime | None = None
                     ) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    """Compute each factor on its own eligible scope before joining complete rows."""
    import pandas as pd  # type: ignore[import-untyped]

    day = dataset["data_binding"]["actual_end"]
    require(ready_observed_at is None or ready_observed_at <= barrier,
            "READY_NOT_YET_KNOWN")
    require(dataset["calendar"][-1] == day, "LAST_SESSION_MISMATCH")
    all_scores, ledgers = [], []
    maximum = max(definition["required_closes"] for definition in definitions)
    history_days = dataset["calendar"][-maximum:]
    clocks = {symbol: [{"session": session,
        **{key: dataset["rows"][symbol].get(session, {}).get(key)
           for key in ("available_at", "observed_at")}} for session in history_days]
        for symbol in instruments}
    for definition in definitions:
        required = definition["required_closes"]
        days = dataset["calendar"][-required:]
        histories, excluded = {}, []
        for symbol in instruments:
            rows = [dataset["rows"][symbol].get(session) for session in days]
            reason = None
            if len(days) != required:
                reason = "INSUFFICIENT_COMMON_CALENDAR_WARMUP"
            elif not all(any(start <= session <= end
                             for start, end in dataset["intervals"].get(symbol, []))
                         for session in days):
                reason = "OUTSIDE_FROZEN_ELIGIBILITY_INTERVAL"
            elif any(row is None or daily._price(row) is None for row in rows):
                reason = "INCOMPLETE_POSITIVE_CLOSE_GRID"
            if reason is None:
                _, reason = daily._known([row for row in rows if row is not None], barrier)
                if reason == "DEPENDENCY_AVAILABILITY_UNKNOWN" and ready_observed_at is not None:
                    # The admitted immutable version proves system knowledge of
                    # these exact bytes. Do not invent row publication clocks.
                    declared = [daily._clock(row.get(key)) for row in rows if row is not None
                                for key in ("available_at", "observed_at")]
                    reason = ("DEPENDENCY_NOT_KNOWN_AT_DECISION"
                              if any(clock is not None and clock > barrier for clock in declared)
                              else None)
            if reason is not None:
                excluded.append({"instrument": symbol, "reason": reason})
            else:
                histories[symbol] = tuple(Decimal(str(row["close"])) for row in rows
                                           if row is not None)
        scores = evaluate_builtin(definition, histories) if histories else {}
        all_scores.append(scores)
        ledgers.append({"factor_ref": factor_ref(definition), "history_sessions": days,
                        "knowledge_evidence": READY_OBSERVED if ready_observed_at else ROW_CLOCKS,
                        "eligible_instruments": sorted(scores), "excluded": excluded})
    complete = sorted(set.intersection(*(set(scores) for scores in all_scores)))
    index = pd.MultiIndex.from_tuples([(pd.Timestamp(day), symbol) for symbol in complete],
                                     names=["datetime", "instrument"])
    features = pd.DataFrame([[float(scores[symbol]) for scores in all_scores]
                             for symbol in complete], index=index,
                            columns=[f"F{i:03d}" for i in range(len(definitions))],
                            dtype="float64")
    return features, ledgers, clocks


def run_daily_ridge_signal(*, model_root: Path, model_specification_sha256: str,
                           model_manifest_sha256: str, version_root: Path,
                           data_database: Path, output_root: Path,
                           source_revision: str,
                           knowledge_policy: str = ROW_CLOCKS) -> dict[str, Any]:
    """No date/clock/scope overrides; explicit historical READY remains research only."""
    daily._disabled()
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    require(knowledge_policy in {ROW_CLOCKS, READY_OBSERVED}, "KNOWLEDGE_POLICY")
    require(not output_root.exists(), "OUTPUT_MUST_BE_NEW")
    started = datetime.now(UTC)
    manifest, spec = _pinned_model(model_root, model_specification_sha256, model_manifest_sha256)
    parent_root = Path(spec["parent"]["root"])
    parent_path = parent_root / "manifest.json"
    parent_manifest = forecast._bound_json(parent_path, spec["parent"]["manifest_sha256"])
    parent_spec = forecast._bound_json(parent_root / "specification.json",
        parent_manifest["specification"]["sha256"], parent_manifest["specification"]["bytes"])
    require(digest(parent_spec) == spec["parent"]["specification_sha256"], "PARENT_SPECIFICATION")
    instruments = parent_spec["request"]["instruments"]
    require(type(instruments) is list and 1 <= len(instruments) <= 891
            and instruments == sorted(set(instruments)), "FROZEN_SCOPE_BOUND")
    definitions = [validate_definition(value) for value in spec["factor_definitions"]]
    require(1 <= len(definitions) <= 4 and [factor_ref(d) for d in definitions]
            == spec["ordered_factor_refs"], "ORDERED_DEFINITIONS")
    binding = ready_dataset(version_root, data_database)
    day = binding["actual_end"]
    train_end = next(row["end"] for row in spec["segments"] if row["name"] == "train")
    scope_end = max(row["end"] for row in spec["segments"])
    require(train_end < day and scope_end < day <= started.astimezone(SHANGHAI).date().isoformat(),
            "NEW_POST_RESEARCH_SESSION_REQUIRED")
    require(datetime.fromisoformat(day + "T15:00:00+08:00") <= started,
            "DAILY_CLOSE_NOT_COMPLETE")
    admission = _admission(data_database, binding["data_version_id"])
    admitted = admission["version"]["admitted_at"]
    require(daily._instant(admitted) <= started, "READY_NOT_YET_KNOWN")
    if knowledge_policy == READY_OBSERVED:
        require(admission["event"]["event_id"] == binding["ready_event_id"]
                and admission["version"]["manifest_sha256"] == binding["manifest_sha256"]
                and admission["version"]["actual_end"] == day,
                "SYSTEM_KNOWLEDGE_READY_BINDING")
    dataset = daily._read_dataset(version_root, data_database, instruments,
        decisions=[{"session": day, "decision_at": started.isoformat()}],
        required_closes=max(d["required_closes"] for d in definitions), label_horizon=0)
    require(dataset["data_binding"] == binding, "READY_CHANGED")
    features, ledgers, clocks = collect_features(dataset, definitions, instruments, started,
        ready_observed_at=daily._instant(admitted) if knowledge_policy == READY_OBSERVED else None)
    prediction = forecast.predict_frozen_ridge(model_root=model_root,
        model_specification_sha256=model_specification_sha256,
        model_manifest_sha256=model_manifest_sha256,
        ordered_factor_refs=spec["ordered_factor_refs"], features=features
    ) if len(features) else None
    repo = Path(__file__).resolve().parents[3]
    sources = {name: file_hash(repo / name) for name in SOURCES}
    physical = {name: checksum for name, checksum in dataset["version_manifest"]["files"].items()
                if name in {f"stocks/{symbol[2:]}/daily.parquet" for symbol in instruments}
                or name in {"provider/calendars/day.txt",
                            "provider/instruments/workflow_supported.txt"}}
    require(len(physical) == len(instruments) + 2, "INPUT_INVENTORY")
    require(file_hash(model_root / "manifest.json") == model_manifest_sha256
            and file_hash(parent_path) == spec["parent"]["manifest_sha256"]
            and ready_dataset(version_root, data_database) == binding
            and _admission(data_database, binding["data_version_id"]) == admission
            and all(file_hash(version_root / name) == checksum
                    for name, checksum in physical.items()),
            "INPUT_CHANGED")
    receipt = signed({**AUTHORITY, "schema_version": "qtrade.daily-ridge-signal."
                      + ("v2" if knowledge_policy == READY_OBSERVED else "v1"),
        "run_id": "daily-ridge-signal-" + uuid4().hex,
        "state": "SCORED" if prediction else "NO_SIGNAL",
        "started_at": started.isoformat(), "completed_at": datetime.now(UTC).isoformat(),
        "session": day, "data_binding": binding, "ready_admitted_at": admitted,
        "knowledge_policy": knowledge_policy,
        "source_row_publication_clocks_certified": False,
        "model_id": spec["experiment_id"], "model_specification_sha256": model_specification_sha256,
        "model_manifest_sha256": model_manifest_sha256, "parent_reference": spec["parent"],
        "model_research_scope_end": scope_end, "train_label_endpoint_upper_bound": train_end,
        "ordered_factor_refs": spec["ordered_factor_refs"], "factor_definitions": definitions,
        "instruments": instruments, "factor_admission": ledgers, "dependency_clocks": clocks,
        "input_physical_sha256": physical, "feature_columns": list(features.columns),
        "rows": [{"instrument": symbol,
                  "features": [str(float(v)) for v in features.loc[(stamp, symbol)]],
                  "score": str(float(prediction["score"].loc[(stamp, symbol)]))}
                 for stamp, symbol in features.index] if prediction else [],
        "forecast_lineage": prediction["lineage"] if prediction else None,
        "source_revision": source_revision, "source_sha256": sources,
        "label_horizon_sessions": 0, "new_labels_read": False,
        "new_model_or_processor_fit": False, "portfolio_or_target_created": False,
        "paper_admission": False, "model_activation": False,
        "limitations": ["EXPLICIT_READY_RESEARCH_ONLY_STALE_VERSION_NOT_FORWARD_ADMISSION",
            "READY_OBSERVATION_PROVES_SYSTEM_BYTES_KNOWLEDGE_NOT_VENDOR_FIRST_PUBLICATION",
            "COMPUTED_NOW_NOT_BACKDATED_HISTORICAL_OR_UNSEEN_PREDICTION",
            "PER_FACTOR_QUALIFIED_SCOPE_BEFORE_COMPLETE_FEATURE_INTERSECTION_NO_IMPUTATION",
            "ORIGINAL_MODEL_SELECTION_SURVIVORSHIP_PIT_AND_VENDOR_LIMITATIONS_RETAINED",
            "ARCHIVE_VERIFIER_REPLAYS_SAVED_TRAIN_STATISTICS_READ_ONLY_NO_NEW_FIT"]})
    output = archive._isolated_output(
        output_root, (repo, model_root, parent_root, version_root, data_database))
    archive._write_json(output / "receipt.json", receipt, 8_000_000)
    return receipt
