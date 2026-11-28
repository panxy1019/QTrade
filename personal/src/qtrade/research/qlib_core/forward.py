"""Independent native-model candidate admission over existing PAPER primitives.

Accepted research history or an independently accepted scope-only signal source
supplies read-only inputs without legacy READY events or certified PIT clocks.
ForwardPaperBook owns account, risk, OMS and ledger actions after explicit
admission; neither input contract grants account authority.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.domain import RuntimeMode
from qtrade.execution import FeeSchedule
from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar
from qtrade.research import candidate_forward as documents
from qtrade.research import combinatorial_data, dynamic_pool, forward_constraints, library_models
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_paper import ForwardMarkOnlyTarget, ForwardPaperBook, ForwardTopkTarget
from qtrade.research.forward_prediction import next_execution
from qtrade.research.qlib_core import data, features, runner
from qtrade.research.qlib_core.contract import inventory, plain_path, read_json, write_once
from qtrade.research.topk_forward import TopkPolicy, native_runtime
from qtrade.research.workflow import digest
from qtrade.risk import KillState

SCHEMA = "qtrade.qlib-core-independent-forward-candidate.v1"
ADMISSION = "NEW_NATIVE_ACCEPTED_DATA_RESEARCH_READINESS"
SCOPE_ADMISSION = "NEW_NATIVE_FORWARD_SCOPE_ONLY_READINESS"
SCOPE_DATA_SCHEMA = "qtrade.qlib-core-forward-scope-data.v1"
TARGET_SCHEMA = "qtrade.qlib-core-prospective-target.v2"
NO_SIGNAL_REASON = "NO_CAUSAL_SCOPE_SCORE_ROWS"
SOURCE_FILES = (
    "src/qtrade/research/qlib_core/forward.py",
    "src/qtrade/research/qlib_core/forward_scope_data.py",
    "src/qtrade/research/natural_status_reader.py",
    "src/qtrade/research/natural_status_projection_core.py",
    "scripts/run_qlib_core_forward.py",
    "scripts/run_qlib_core_forward_observer.py",
    "scripts/collect_qlib_core_forward_signal.py",
    "scripts/collect_qlib_core_forward_raw.py",
    "scripts/collect_qlib_core_forward_status.py",
    "scripts/collect_forward_constraints.py",
    "src/qtrade/research/forward_paper.py",
    "src/qtrade/research/forward_constraints.py",
    "src/qtrade/research/topk_forward.py",
    "src/qtrade/research/candidate_forward.py",
    "src/qtrade/research/forward_prediction.py",
    "scripts/qlib_forward_paper_adapter.py",
)
LIMITATIONS = [
    "NEW_EXPLICIT_ONE_TO_FIVE_MAIN_BOARD_SCOPE_NO_INHERITED_ACCOUNT_AUTHORITY",
    "HISTORICAL_TRAINING_AND_PREVIOUSLY_OBSERVED_RESEARCH_NOT_UNSEEN_TEST",
    "ACCEPTANCE_PROVES_SYSTEM_BYTES_KNOWLEDGE_NOT_HISTORICAL_PIT_OR_VENDOR_FIRST_PUBLICATION",
    "NATIVE9_FROZEN_TRAIN_NORMALIZATION_RESTORE_ONLY_NO_FIT_OR_NEW_LABEL_USE",
    "SCOPE_ONLY_SIGNAL_ACCEPTANCE_DOES_NOT_UPDATE_FULL_RESEARCH_DATA_OR_OLD_READY",
    "TARGET_FILE_IS_NOT_ACCOUNT_START_RISK_APPROVAL_OR_EXECUTED_SESSION",
    "ACTUAL_SAME_DAY_EOD_CONSTRAINT_OVERLAY_REQUIRED_BEFORE_EXISTING_BOOK_OBSERVE",
    "NO_OLD_ACCOUNT_ADOPTION_AUTOMATIC_START_RECOVERY_ACTIVE_OR_LIVE_AUTHORITY",
    "FUTURE_CROSS_DAY_CASH_POSITION_FEES_AGE_AND_EOD_RECONCILIATION_NOT_YET_ACCEPTED",
]


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_CORE_FORWARD_" + code)


def _clock() -> datetime:
    return datetime.now(UTC)


def _instant(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None and result.utcoffset() is not None, "AWARE_CLOCK")
    return result


def _disabled() -> None:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[4]
    return {
        name: file_hash(root / name)
        for name in sorted(set(SOURCE_FILES) | set(runner.SOURCE_FILES))
    }


def _scope(instruments: list[str]) -> list[str]:
    forward_constraints._pilot(instruments)
    require(instruments == sorted(instruments), "SORTED_PREDECLARED_SCOPE")
    return list(instruments)


def _policy(value: dict[str, Any], scope: list[str]) -> TopkPolicy:
    require(
        type(value) is dict and set(value) == {"topk", "n_drop", "hold_thresh", "risk_degree"},
        "EXPLICIT_POLICY",
    )
    result = TopkPolicy(**{**value, "risk_degree": Decimal(str(value["risk_degree"]))})
    result.validate()
    require(result.topk <= len(scope), "POLICY_WITHIN_NEW_SCOPE")
    return result


def _new_root(root: Path, protected: tuple[Path, ...]) -> Path:
    root = plain_path(root, exists=False)
    require(not root.exists() and root.parent.is_dir(), "CREATE_ONLY_ROOT")
    repository = Path(__file__).resolve().parents[4]
    require(
        not any(
            root.is_relative_to(path.resolve()) or path.resolve().is_relative_to(root)
            for path in (repository, *protected)
        ),
        "DISJOINT_ROOT",
    )
    for parent in root.parents:
        require(
            not any(
                (parent / marker).exists()
                for marker in (
                    ".git",
                    "owner.json",
                    "forward.sqlite",
                    "operations.sqlite",
                    "frozen.json",
                    "version.json",
                    "manifest.json",
                    "preparation.json",
                    "input-binding.json",
                )
            ),
            "RETAINED_INPUT_ROOT",
        )
    return root


def _native_reference(root: Path) -> dict[str, Any]:
    """JSON/hash/safe-array admission only; never load Recorder pickle objects."""
    import numpy as np
    import pandas as pd

    root = plain_path(root)
    result = runner.verify_result(root)
    spec = read_json(root / "spec.json")
    frozen = read_json(root / "model/frozen.json")
    frozen = runner.verify_frozen(root / "model", frozen["identity"], result["model_ref"])
    identity = frozen["identity"]
    preparation_path = plain_path(Path(spec["preparation_root"])) / "preparation.json"
    require(
        file_hash(preparation_path)
        == spec["preparation_sha256"]
        == identity["preparation_sha256"],
        "FROZEN_TRAINING_PREPARATION_PIN",
    )
    training_data = read_json(preparation_path)["dataset"]
    require(
        training_data["dataset_id"] == spec["dataset_id"] == identity["dataset_id"]
        and training_data["contract_sha256"]
        == spec["dataset_contract_sha256"]
        == identity["dataset_contract_sha256"],
        "FROZEN_TRAINING_DATA_IDENTITY",
    )
    require(
        spec["feature_set_id"] == identity["feature_set_id"] == "native9", "NATIVE9_CANDIDATE_ONLY"
    )
    require(identity["source_sha256"] == runner.source_hashes(), "MODEL_SOURCE_CHANGED")
    descriptor = features.descriptor("native9")
    refs = dict(zip(descriptor["factor_ids"], descriptor["factor_refs"], strict=True))
    require(
        [refs[name] for name in identity["factor_ids"]] == identity["factor_refs"],
        "NATIVE9_FEATURE_IDENTITY",
    )
    fields = pd.read_parquet(
        root / "inputs/eligibility-labels.parquet",
        columns=["label", "label_endpoint", "score_eligible", "learning_eligible"],
    )
    decisions = fields.index.get_level_values("datetime")
    endpoints = pd.to_datetime(fields["label_endpoint"])
    start, end = identity["segments"]["train"]
    mask = (
        fields["score_eligible"]
        & fields["learning_eligible"]
        & (decisions >= pd.Timestamp(start))
        & (decisions <= pd.Timestamp(end))
        & endpoints.notna()
        & (endpoints.to_numpy() > decisions.to_numpy())
        & endpoints.le(pd.Timestamp(end))
        & np.isfinite(fields["label"].to_numpy())
    )
    processor = read_json(root / "model/processor.json")
    require(
        library_models._index_hash(fields.index[mask]) == identity["fit_index_sha256"]
        and int(mask.sum()) == result["train_rows"] == processor["fit_rows"]
        and processor["validation_in_fit"] is False,
        "MATURE_FROZEN_TRAIN_IDENTITY",
    )
    stages = read_json(root / "resource-stages.json")["stages"]
    stamps = [_instant(item["observed_at"]) for item in stages]
    require(
        bool(stamps)
        and stamps == sorted(stamps)
        and any(
            item["stage"] == "FRESH_PROCESS_NATIVE_RECORDER_NO_FIT_RESTORE_COMPLETE"
            for item in stages
        ),
        "OBSERVED_NATIVE_MODEL_COMPLETION",
    )
    completed = stamps[-1]
    require(
        completed <= _clock() and date.fromisoformat(end) <= completed.astimezone(SHANGHAI).date(),
        "MODEL_COMPLETION_AND_LABEL_MATURITY",
    )
    return {
        "root": str(root),
        "run_id": result["run_id"],
        "model_id": result["model_ref"],
        "result_sha256": file_hash(root / "result.json"),
        "frozen_sha256": file_hash(root / "model/frozen.json"),
        "model_completed_at": completed.isoformat(),
        "algorithm": spec["model_id"],
        "identity": identity,
        "train_label_endpoint_max": str(endpoints[mask].max().date()),
        "research_scope_end": max(bounds[1] for bounds in spec["segments"].values()),
        "training_data_source": training_data,
        "source_revision": read_json(root / "attempt.json")["source_revision"],
    }


def freeze_candidate(
    *,
    run_root: Path,
    instruments: list[str],
    policy: dict[str, Any],
    opening_cash: Decimal,
    fees: FeeSchedule,
    actor: str,
    output: Path,
) -> dict[str, Any]:
    _disabled()
    scope = _scope(instruments)
    selected_policy = _policy(policy, scope)
    require(type(actor) is str and 1 <= len(actor.strip()) <= 80, "HUMAN_SCOPE_DECLARATION")
    require(opening_cash.is_finite() and opening_cash > 0, "POSITIVE_OPENING_CASH")
    require(not output.exists(), "CREATE_ONLY_CANDIDATE")
    output = _new_root(output, (run_root,))
    model = _native_reference(run_root)
    require(not output.is_relative_to(run_root.resolve()), "CANDIDATE_OUTSIDE_RESEARCH_ARCHIVE")
    body = {
        **AUTHORITY,
        "schema_version": SCHEMA,
        "nonce": uuid4().hex,
        "created_at": _clock().isoformat(),
        "actor": actor,
        "scope": scope,
        "scope_authority": "NEW_EXPLICIT_OPERATOR_PREDECLARATION",
        "model": model,
        "policy": documents._primitive(asdict(selected_policy)),
        "opening_cash": str(opening_cash),
        "fees": documents._fee_document(fees),
        "sources": _sources(),
        "live_trading_enabled": False,
        "account_started": False,
        "paper_admission": False,
        "limitations": list(LIMITATIONS),
    }
    result = {**body, "candidate_id": digest(body)}
    write_once(output, result)
    return result


def read_candidate(path: Path) -> dict[str, Any]:
    _disabled()
    value = read_json(path)
    require(
        value.get("schema_version") == SCHEMA
        and value.get("candidate_id")
        == digest({key: item for key, item in value.items() if key != "candidate_id"}),
        "CANDIDATE_IDENTITY",
    )
    require(
        value["sources"] == _sources() and value["limitations"] == LIMITATIONS,
        "CANDIDATE_IMPLEMENTATION_CHANGED",
    )
    require(
        all(
            value.get(key) == expected and type(value.get(key)) is type(expected)
            for key, expected in AUTHORITY.items()
        )
        and value["account_started"] is value["paper_admission"] is False,
        "CANDIDATE_AUTHORITY",
    )
    _scope(value["scope"])
    _policy(value["policy"], value["scope"])
    documents._fees(value["fees"])
    model = _native_reference(Path(value["model"]["root"]))
    require(
        model == value["model"]
        and _instant(model["model_completed_at"]) <= _instant(value["created_at"]) <= _clock(),
        "CANDIDATE_MODEL_CHANGED",
    )
    return value


def _dependency_clocks(root: Path, scope: list[str], now: datetime, end: str) -> dict[str, Any]:
    result = {}
    for symbol in scope:
        vendor = symbol[:2].lower() + "." + symbol[2:]
        for kind in ("raw", "hfq"):
            path = root / "raw" / vendor / (kind + ".json")
            record = read_json(path)
            close = datetime.combine(date.fromisoformat(end), time(15), SHANGHAI)
            require(_instant(record["observed_at"]) >= close, "SOURCE_PRECEDES_SIGNAL_CLOSE")
            entries = [(path, record)]
            entries.extend(
                (root / fragment["path"], read_json(root / fragment["path"]))
                for fragment in record["fragments"]
            )
            for source, entry in entries:
                observed = _instant(entry["observed_at"])
                require(
                    observed <= now and entry.get("historical_available_at") is None,
                    "DEPENDENCY_CLOCK_NOT_YET_KNOWN",
                )
                clocks = {"observed_at": observed.isoformat()}
                for name in ("query_started_at", "system_available_at"):
                    if entry.get(name) is not None:
                        stamp = _instant(entry[name])
                        require(
                            stamp <= now
                            and (
                                stamp <= observed
                                if name == "query_started_at"
                                else observed <= stamp
                            ),
                            "DEPENDENCY_CLOCK_ORDER",
                        )
                        clocks[name] = stamp.isoformat()
                result[source.relative_to(root).as_posix()] = {
                    "sha256": file_hash(source),
                    **clocks,
                    "historical_available_at": None,
                }
    return result


def _signal_source(
    root: Path,
    candidate: dict[str, Any],
    calendar: Calendar,
    now: datetime,
    *,
    admission: bool,
) -> dict[str, Any]:
    """Dispatch explicit contracts; scope-only acceptance never enters research gates."""
    if read_json(root / "contract.json").get("schema_version") == SCOPE_DATA_SCHEMA:
        from qtrade.research.qlib_core import forward_scope_data

        require(forward_scope_data.SCHEMA == SCOPE_DATA_SCHEMA, "SCOPE_DATA_IMPLEMENTATION")
        source = forward_scope_data.load_source(
            root,
            expected_scope=candidate["scope"],
            expected_training_data=candidate["model"]["training_data_source"],
            calendar=calendar,
            now=now,
        )
        proof = source["acceptance"]
        require(
            proof["state"] == "PASSED"
            and proof["scope_signal_only_allowed"] is True
            and proof["formal_experiments_allowed"] is False,
            "SCOPE_ONLY_SIGNAL_ACCEPTANCE_REQUIRED",
        )
        return {**source, "admission_kind": SCOPE_ADMISSION}
    if admission:
        source = data._accepted_source(root)
        clocks = _dependency_clocks(root, candidate["scope"], now, source["sessions"][-1])
    else:
        source = dynamic_pool.load_general_dataset(root, verify_files=False)
        clocks = {}
    return {
        **source,
        "pins": data._data_pins(root),
        "dependency_clocks": clocks,
        "admission_kind": ADMISSION,
    }


def admission_readiness(
    *, candidate_path: Path, dataset_root: Path, calendar: Calendar
) -> dict[str, Any]:
    """Read real accepted bytes and clocks; never publish a READY event or target."""
    candidate = read_candidate(candidate_path)
    now = _clock()
    report: dict[str, Any] = {
        **AUTHORITY,
        "schema_version": "qtrade.qlib-core-forward-readiness.v1",
        "observed_at": now.isoformat(),
        "candidate_id": candidate["candidate_id"],
        "data_admission_kind": ADMISSION,
        "state": "WAITING",
        "reasons": [],
        "target_ready": False,
        "session_execution_ready": False,
        "future_session_accepted": False,
        "data": None,
        "account_started": False,
        "calendar_sha256": digest(calendar.document),
        "limitations": list(LIMITATIONS),
    }
    try:
        root = plain_path(dataset_root)
        if read_json(root / "contract.json").get("schema_version") == SCOPE_DATA_SCHEMA:
            report["data_admission_kind"] = SCOPE_ADMISSION
        accepted = _signal_source(root, candidate, calendar, now, admission=True)
        proof = accepted["acceptance"]
        admitted = _instant(proof["observed_at"])
        require(admitted <= now, "ACCEPTANCE_NOT_YET_KNOWN")
        end = accepted["sessions"][-1]
        execution = next_execution(end, calendar)
        clocks = accepted["dependency_clocks"]
        require(
            all(_instant(item["observed_at"]) <= admitted for item in clocks.values()),
            "ACCEPTANCE_PREDATES_SOURCE_OBSERVATION",
        )
        if accepted["admission_kind"] == SCOPE_ADMISSION:
            require(
                all(
                    _instant(item[name]) <= admitted
                    for item in clocks.values()
                    for name in ("query_started_at", "system_available_at")
                    if item.get(name) is not None
                ),
                "ACCEPTANCE_PREDATES_SOURCE_AVAILABILITY",
            )
        report["data"] = {
            **accepted["pins"],
            "root": str(root),
            "actual_end": end,
            "accepted_at": admitted.isoformat(),
            "dependency_clocks": clocks,
            "historical_available_at": None,
            "legacy_ready_event_created": False,
        }
        report["data_admission_kind"] = accepted["admission_kind"]
        report["execution_at"] = execution.isoformat()
        expected = calendar.expected(now, "daily").date().isoformat()
        if end != expected:
            report["reasons"].append("ACCEPTED_DATA_NOT_LATEST_COMPLETED_SESSION")
        if not all(
            item[:2].lower() + "." + item[2:] in accepted["instruments"]
            for item in candidate["scope"]
        ):
            report["reasons"].append("NEW_SCOPE_NOT_IN_ACCEPTED_DATA")
        if not admitted >= datetime.combine(date.fromisoformat(end), time(15), SHANGHAI):
            report["reasons"].append("ACCEPTANCE_PRECEDES_SIGNAL_CLOSE")
        if (
            not max(
                now,
                _instant(candidate["created_at"]),
                _instant(candidate["model"]["model_completed_at"]),
            )
            < execution
        ):
            report["reasons"].append("PROSPECTIVE_TARGET_FREEZE_WINDOW_PASSED")
        if not candidate["model"]["research_scope_end"] < end:
            report["reasons"].append("SIGNAL_NOT_AFTER_OBSERVED_RESEARCH_SCOPE")
        if calendar.previous(
            execution.astimezone(SHANGHAI).date() - timedelta(days=1)
        ) != date.fromisoformat(end):
            report["reasons"].append("SIGNAL_NOT_PREVIOUS_VERIFIED_SESSION")
        if not report["reasons"]:
            report.update(state="READY_FOR_PROSPECTIVE_TARGET", target_ready=True)
        report["session_wait_reasons"] = [
            "ACTUAL_FUTURE_SESSION_AND_EOD_CONSTRAINTS_NOT_OBSERVED",
            "NEW_ACCOUNT_EXPLICIT_START_AND_RECONCILIATION_REQUIRED",
        ]
    except (ValueError, KeyError, OSError) as error:
        report["state"] = "BLOCKED" if dataset_root.exists() else "WAITING"
        message = str(error)
        report["reasons"].append(
            message
            if re.fullmatch(r"[A-Z][A-Z0-9_]+", message)
            else "ACCEPTED_SOURCE_OR_CLOCK_UNAVAILABLE"
        )
    return {**report, "readiness_id": digest(report)}


def _restore_scores(candidate: dict[str, Any], frame: Any) -> Any:
    """Apply audited native processors and safe native model files; fit is forbidden."""
    import importlib
    from unittest.mock import patch

    import numpy as np
    import pandas as pd

    from qtrade.research.qlib_core.models import TrainOnlyModel, load_native

    require(tuple(__import__("sys").version_info[:2]) == (3, 11), "PYTHON311_REQUIRED")
    model_root = Path(candidate["model"]["root"]) / "model"
    identity = candidate["model"]["identity"]
    require(
        library_models._runtime(candidate["model"]["algorithm"]) == identity["runtime"],
        "FROZEN_NUMERIC_RUNTIME",
    )
    state = library_models._arrays(model_root / "processor-state.npz", {"mean", "scale", "ignore"})
    require(
        all(array.shape == (len(frame.columns),) for array in state.values())
        and np.isfinite(state["mean"]).all()
        and np.isfinite(state["scale"]).all(),
        "RESTORED_PROCESSOR_DIMENSIONS",
    )
    processors = importlib.import_module("qlib.data.dataset.processor")

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise ValueError("QLIB_CORE_FORWARD_FIT_FORBIDDEN")

    with (
        patch.object(processors.ZScoreNorm, "fit", forbidden),
        patch.object(TrainOnlyModel, "fit", forbidden),
        patch.object(library_models, "_fit", forbidden),
    ):
        start, end = identity["segments"]["train"]
        norm = processors.ZScoreNorm(fit_start_time=start, fit_end_time=end, fields_group="feature")
        norm.mean_train, norm.std_train, norm.ignore = (
            state["mean"],
            state["scale"],
            state["ignore"],
        )
        norm.cols = frame.columns.map(lambda name: ("feature", name))
        transformed = norm(pd.concat({"feature": frame.copy()}, axis=1))
        transformed = processors.Fillna(fields_group="feature", fill_value=0)(transformed)
        transformed = transformed["feature"]
        require(np.isfinite(transformed.to_numpy()).all(), "RESTORED_FEATURE_FINITE")

        class FrameDataset:
            def prepare(self, *args: Any, **kwargs: Any) -> Any:
                return transformed

        model = TrainOnlyModel(candidate["model"]["algorithm"])
        model.native = load_native(model_root, model.algorithm, len(frame.columns))
        scores = model.predict(FrameDataset(), segment="forward")
        require(
            model.fit_called is False
            and scores.index.equals(frame.index)
            and np.isfinite(scores.to_numpy()).all(),
            "RESTORE_ONLY_SCORE_GRID",
        )
    return scores


def _scope_signal_inputs(
    dataset_root: Path, symbols: list[str], days: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay only causal source flags; absence of a forecast never reads labels."""
    import pandas as pd

    manifest = read_json(dataset_root / "manifest.json")
    frames, observations, eligible = {}, {}, []
    columns = [
        "date",
        "instrument",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "hfq_open",
        "hfq_high",
        "hfq_low",
        "hfq_close",
        "adjustment_valid",
        "raw_valid",
        "buy_eligible",
        "sell_eligible",
        "score_eligible",
        "source_observed_at",
    ]
    for symbol in symbols:
        vendor = symbol[:2].lower() + "." + symbol[2:]
        name = f"daily/{vendor}.parquet"
        source, pin = dataset_root / name, manifest["files"][name]
        require(
            source.stat().st_size == pin["bytes"] and file_hash(source) == pin["sha256"],
            "CAUSAL_SCOPE_SOURCE_PIN",
        )
        rows = pd.read_parquet(source, columns=columns)
        require(
            rows["date"].tolist() == days and rows["instrument"].eq(vendor).all(),
            "EXPLICIT_CAUSAL_SOURCE_GRID",
        )
        require(
            all(
                pd.api.types.is_bool_dtype(rows[name]) and rows[name].notna().all()
                for name in ("score_eligible", "adjustment_valid")
            ),
            "CAUSAL_SCOPE_BOOLEAN_MASK",
        )
        valid61 = rows["adjustment_valid"].tail(61)
        source_score = bool(rows["score_eligible"].iloc[-1])
        complete61 = len(valid61) == 61 and bool(valid61.all())
        selected = source_score and complete61
        reasons = [] if source_score else ["SOURCE_FORECAST_INELIGIBLE"]
        if not complete61:
            reasons.append("INCOMPLETE_VALID_61_SESSION_HISTORY")
        observed = rows["source_observed_at"].iloc[-1]
        observations[symbol] = {
            "source_daily_pin": pin,
            "source_score_eligible": source_score,
            "history_rows_checked": len(valid61),
            "history_complete61": complete61,
            "selected_for_scoring": selected,
            "exclusion_reasons": reasons,
            "source_observed_at": None if pd.isna(observed) else str(observed),
        }
        if selected:
            eligible.append(symbol)
        require(file_hash(source) == pin["sha256"], "CAUSAL_SCOPE_SOURCE_CHANGED_DURING_READ")
        frames[symbol] = rows
    body = {
        "signal_session": days[-1],
        "scope": list(symbols),
        "eligible_instruments": eligible,
        "instruments": observations,
        "future_label_validity_used": False,
    }
    return frames, {**body, "qualification_id": digest(body)}


def _signal_identity(
    readiness: dict[str, Any], qualification: dict[str, Any], scores: Any, *, mark_only: bool
) -> str:
    if mark_only:
        return digest(
            {
                "readiness_id": readiness["readiness_id"],
                "action": "MARK_ONLY",
                "reason": NO_SIGNAL_REASON,
                "signal_session": qualification["signal_session"],
                "qualification_id": qualification["qualification_id"],
            }
        )
    return digest(
        {
            "readiness_id": readiness["readiness_id"],
            "scores": [
                [str(day.date()), symbol, float(value)] for (day, symbol), value in scores.items()
            ],
        }
    )


def score_prospective_target(
    *, candidate_path: Path, dataset_root: Path, calendar: Calendar, output_root: Path
) -> dict[str, Any]:
    """Freeze a target file for review; no account is opened or given new risk."""
    import numpy as np
    import pandas as pd

    candidate = read_candidate(candidate_path)
    readiness = admission_readiness(
        candidate_path=candidate_path, dataset_root=dataset_root, calendar=calendar
    )
    require(readiness["target_ready"] is True, "TARGET_ADMISSION_WAITING")
    root = _new_root(output_root, (dataset_root, Path(candidate["model"]["root"])))
    data._runtime()
    root.mkdir()
    write_once(root / "input-readiness.json", readiness)
    try:
        accepted = _signal_source(dataset_root, candidate, calendar, _clock(), admission=False)
        require(
            accepted["admission_kind"] == readiness["data_admission_kind"]
            and accepted["pins"]
            == {
                key: readiness["data"][key]
                for key in ("dataset_id", "contract_sha256", "manifest_sha256", "acceptance_sha256")
            },
            "DAILY_ADMISSION_CHANGED",
        )
        days = accepted["sessions"]
        symbols = candidate["scope"]
        source_rows, qualification = _scope_signal_inputs(dataset_root, symbols, days)
        write_once(root / "signal-qualification.json", qualification)
        eligible = qualification["eligible_instruments"]
        index = pd.MultiIndex.from_product(
            [pd.to_datetime([days[-1]]), eligible], names=["datetime", "instrument"]
        )
        if eligible:
            provider = root / "provider"
            combinatorial_data._write_provider_calendars(
                provider,
                days,
                [datetime.fromisoformat(readiness["execution_at"]).date().isoformat()],
            )
            (provider / "instruments").mkdir()
            (provider / "instruments/all.txt").write_text(
                "\n".join(f"{symbol}\t{days[0]}\t{days[-1]}" for symbol in symbols) + "\n",
                encoding="ascii",
            )
            for symbol, rows in source_rows.items():
                combinatorial_data._write_provider_symbol(
                    provider, symbol, combinatorial_data.normalize_quotes(rows, days)
                )
            runner._initialize(provider, root / "tracking")
            frame = features.evaluate(provider, symbols, index, features.descriptor("native9"))
            frame = frame.loc[:, candidate["model"]["identity"]["factor_ids"]]
            require(not np.isinf(frame.to_numpy()).any(), "CAUSAL_FEATURE_VALUES")
            scores = _restore_scores(candidate, frame)
            require(
                scores.index.equals(index)
                and len(scores) > 0
                and np.isfinite(scores.to_numpy()).all(),
                "NONEMPTY_CAUSAL_SCOPE_SCORE_GRID",
            )
        else:
            frame = pd.DataFrame(
                index=index, columns=candidate["model"]["identity"]["factor_ids"], dtype="float64"
            )
            scores = pd.Series(index=index, dtype="float64", name="score")
        generated = _clock()
        execution = _instant(readiness["execution_at"])
        require(generated < execution, "TARGET_COMPUTATION_MISSED_OPEN")
        common = (
            "qlib-core-candidate-" + candidate["candidate_id"],
            _signal_identity(readiness, qualification, scores, mark_only=not eligible),
            readiness["data"]["dataset_id"],
            candidate["model"]["source_revision"],
            generated,
            execution,
            {},
            tuple(LIMITATIONS),
        )
        target = (
            ForwardTopkTarget(
                *common,
                tuple((symbol, Decimal(str(value))) for (_, symbol), value in scores.items()),
                date.fromisoformat(days[-1]),
                _policy(candidate["policy"], symbols),
                native_runtime(),
            )
            if eligible
            else ForwardMarkOnlyTarget(*common)
        )
        target.validate()
        require(
            data._data_pins(dataset_root)
            == {
                key: readiness["data"][key]
                for key in ("dataset_id", "contract_sha256", "manifest_sha256", "acceptance_sha256")
            },
            "DAILY_ADMISSION_CHANGED",
        )
        require(read_candidate(candidate_path) == candidate, "CANDIDATE_CHANGED_DURING_SCORE")
        frame.to_parquet(root / "features.parquet")
        scores.rename("score").to_frame().to_parquet(root / "scores.parquet")
        body = {
            **AUTHORITY,
            "schema_version": TARGET_SCHEMA,
            "state": "FROZEN_TARGET_FILE_NOT_ACCOUNT_ADMISSION",
            "candidate_id": candidate["candidate_id"],
            "created_at": generated.isoformat(),
            "target_id": target.identity,
            "target": documents._primitive(asdict(target)),
            "action": target.action,
            "signal_session": days[-1],
            "no_signal_reason": None if eligible else NO_SIGNAL_REASON,
            "risk_action": "NATIVE_TOPK_POLICY" if eligible else "MARK_ONLY_NO_ORDERS",
            "feature_set_id": "native9",
            "calendar_sha256": readiness["calendar_sha256"],
            "ordered_factor_refs": candidate["model"]["identity"]["factor_refs"],
            "new_labels_read": False,
            "new_model_or_processor_fit": False,
            "account_started": False,
            "book_target_written": False,
            "future_session_accepted": False,
            "limitations": list(LIMITATIONS),
            "files": inventory(root),
        }
        result = {**body, "target_packet_id": digest(body)}
        write_once(root / "target.json", result)
        return result
    except Exception as error:
        write_once(
            root / "failure.json",
            {
                "state": "FAILED_REQUIRES_REVIEW",
                "error_type": type(error).__name__,
                "automatic_retry": False,
                "account_started": False,
                "future_session_accepted": False,
            },
        )
        raise


def create_new_account(*, root: Path, candidate_path: Path, actor: str) -> dict[str, Any]:
    """Create one stopped, independent existing-engine book; never start/recover it."""
    candidate = read_candidate(candidate_path)
    require(type(actor) is str and 1 <= len(actor.strip()) <= 80, "HUMAN_NEW_ACCOUNT_DECLARATION")
    root = _new_root(root, (Path(candidate["model"]["root"]),))
    root.mkdir()
    write_once(root / "candidate.json", candidate)
    owner = {
        **AUTHORITY,
        "schema_version": "qtrade.qlib-core-independent-paper-store.v1",
        "candidate_id": candidate["candidate_id"],
        "created_at": _clock().isoformat(),
        "actor": actor,
        "nonce": uuid4().hex,
        "existing_account_adoption": False,
    }
    write_once(root / "owner.json", owner)
    book = ForwardPaperBook(
        root / "paper",
        strategy_id="qlib-core-candidate-" + candidate["candidate_id"],
        mode=RuntimeMode.PAPER,
        opening_cash=Decimal(candidate["opening_cash"]),
        fees=documents._fees(candidate["fees"]),
    )
    try:
        book.db.execute(
            "CREATE TABLE native_forward_packets "
            "(day TEXT PRIMARY KEY, target_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)"
        )
        require(book.bundle.runtime.status.running is False, "NEW_ACCOUNT_MUST_REMAIN_STOPPED")
        result = {
            "state": "CREATED_NOT_STARTED",
            "candidate_id": candidate["candidate_id"],
            "account_root": str(root),
            "risk_state": book.bundle.risk.state.value,
            "account_started": False,
            "existing_account_recovery": False,
            "future_session_accepted": False,
            "live_trading_enabled": False,
        }
        write_once(root / "creation.json", result)
        return result
    finally:
        book.db.close()


def _constraint_checks(
    session: Any, scope: list[str]
) -> tuple[dict[str, str | None], dict[str, str], dict[str, str]]:
    """Separate missing inputs from known bans without changing executable facts."""
    reasons, inputs, exclusions = {}, {}, {}
    known_bans = {"ST_EXCLUDED", "SUSPENDED", "CORPORATE_ACTION_REQUIRES_RECONCILIATION"}
    for symbol in scope:
        row = session.securities.get(symbol)
        if row is None:
            reasons[symbol] = inputs[symbol] = "MISSING_OBSERVED_SECURITY"
            continue
        reason = "INVALID_TRADING_CONSTRAINTS"
        try:
            reason = row.block_reason()
            if all(type(value) is bool for value in
                   (row.suspended, row.st, row.corporate_action_clear)):
                # Only this disposable validation copy removes known bans. The
                # original session still reaches native Exchange and the Book.
                checked = replace(row, suspended=False, st=False, corporate_action_clear=True)
                missing = checked.block_reason()
            else:
                missing = reason or "UNKNOWN_TRADING_CONSTRAINTS"
        except (AttributeError, TypeError, ArithmeticError):
            missing = "INVALID_TRADING_CONSTRAINTS"
        reasons[symbol] = reason
        if missing:
            inputs[symbol] = missing
        elif reason in known_bans:
            exclusions[symbol] = reason
        elif reason:
            inputs[symbol] = reason
    return reasons, inputs, exclusions


def check_observed_constraints(
    *, candidate_path: Path, calendar: Calendar, request: dict[str, Any]
) -> dict[str, Any]:
    """Reuse actual raw/previous-volume and constraint readers without ledger writes."""
    candidate = read_candidate(candidate_path)
    session, raw_evidence, evidence = _observed_inputs(candidate, calendar, request)
    reasons, inputs, exclusions = _constraint_checks(session, candidate["scope"])
    return {
        **AUTHORITY,
        "schema_version": "qtrade.qlib-core-forward-constraints-check.v1",
        "candidate_id": candidate["candidate_id"],
        "day": str(session.trading_day),
        "state": "WAITING" if inputs else (
            "CONSTRAINT_INPUTS_COMPLETE_WITH_ORDER_EXCLUSIONS" if exclusions
            else "CONSTRAINT_INPUTS_COMPLETE"
        ),
        "security_block_reasons": reasons,
        "input_block_reasons": inputs,
        "order_exclusions": exclusions,
        "raw_evidence": raw_evidence,
        "constraint_evidence": evidence,
        "book_observe_called": False,
        "future_session_accepted": False,
    }


def _observed_inputs(
    candidate: dict[str, Any], calendar: Calendar, request: dict[str, Any]
) -> tuple[Any, Any, Any]:
    from scripts.qlib_forward_paper_adapter import observed_session

    day = date.fromisoformat(request["day"])
    quote_source = request.get("constraint_quote_source", "eastmoney")
    require(
        type(quote_source) is str and quote_source in {"eastmoney", "tencent"},
        "CONSTRAINT_QUOTE_SOURCE",
    )
    require(
        datetime.combine(day, time(9, 30), SHANGHAI) > _instant(candidate["created_at"]),
        "NO_HISTORICAL_SESSION_BACKFILL",
    )
    raw, raw_evidence = observed_session(
        Path(request["store_root"]),
        request["batch_ids"],
        day=day,
        instruments=candidate["scope"],
        calendar=calendar,
        previous_batch_ids=request["previous_batch_ids"],
        now=_clock(),
    )
    session, evidence = forward_constraints.overlay_constraints(
        raw_session=raw,
        quote_source=quote_source,
        constraint_root=Path(request["constraint_root"]),
        constraint_manifest_sha256=request["constraint_manifest_sha256"],
        pilot_instruments=candidate["scope"],
        natural_status_selection=({"candidate_id": candidate["candidate_id"],
                                   "plan": request["natural_status_plan"]}
                                  if "natural_status_plan" in request else None),
        status_records={
            symbol: (Path(item["path"]), item["sha256"])
            for symbol, item in request["status_records"].items()
        },
        now=_clock(),
    )
    return session, raw_evidence, evidence


def _target_packet(
    root: Path, candidate: dict[str, Any], calendar: Calendar
) -> tuple[dict[str, Any], ForwardTopkTarget | ForwardMarkOnlyTarget]:
    import numpy as np
    import pandas as pd

    root = plain_path(root)
    value = read_json(root / "target.json")
    require(
        not (root / "failure.json").exists()
        and value["schema_version"] == TARGET_SCHEMA
        and value["state"] == "FROZEN_TARGET_FILE_NOT_ACCOUNT_ADMISSION"
        and all(
            value.get(key) == expected and type(value.get(key)) is type(expected)
            for key, expected in AUTHORITY.items()
        )
        and value["target_packet_id"]
        == digest({key: item for key, item in value.items() if key != "target_packet_id"})
        and value["files"] == inventory(root, excluded=("target.json",)),
        "TARGET_PACKET_BYTES",
    )
    target = documents._target(value["target"])
    readiness = read_json(root / "input-readiness.json")
    require(
        type(target) in {ForwardTopkTarget, ForwardMarkOnlyTarget}
        and value["candidate_id"] == candidate["candidate_id"]
        and target.identity == value["target_id"]
        and target.strategy_id == "qlib-core-candidate-" + candidate["candidate_id"]
        and target.source_revision == candidate["model"]["source_revision"]
        and target.limitations == tuple(LIMITATIONS)
        and target.weights == {}
        and value["ordered_factor_refs"] == candidate["model"]["identity"]["factor_refs"],
        "TARGET_CANDIDATE_BINDING",
    )
    require(
        value["calendar_sha256"] == readiness["calendar_sha256"] == digest(calendar.document)
        and readiness["candidate_id"] == candidate["candidate_id"]
        and readiness["readiness_id"]
        == digest({key: item for key, item in readiness.items() if key != "readiness_id"})
        and readiness["target_ready"] is True
        and readiness["state"] == "READY_FOR_PROSPECTIVE_TARGET"
        and readiness["data_admission_kind"] in {ADMISSION, SCOPE_ADMISSION}
        and readiness["reasons"] == []
        and target.data_version == readiness["data"]["dataset_id"]
        and value["signal_session"] == readiness["data"]["actual_end"]
        and target.execution_at == next_execution(value["signal_session"], calendar),
        "TARGET_ACCEPTANCE_AND_CALENDAR",
    )
    require(
        max(
            _instant(candidate["created_at"]),
            _instant(candidate["model"]["model_completed_at"]),
            _instant(readiness["data"]["accepted_at"]),
        )
        <= target.generated_at
        < target.execution_at,
        "TARGET_REAL_PROSPECTIVE_CLOCK",
    )
    source = Path(readiness["data"]["root"])
    require(
        data._data_pins(source)
        == {
            key: readiness["data"][key]
            for key in ("dataset_id", "contract_sha256", "manifest_sha256", "acceptance_sha256")
        },
        "TARGET_ACCEPTED_SOURCE_CHANGED",
    )
    source_data = _signal_source(source, candidate, calendar, _clock(), admission=False)
    require(
        source_data["admission_kind"] == readiness["data_admission_kind"]
        and source_data["pins"]
        == {
            key: readiness["data"][key]
            for key in ("dataset_id", "contract_sha256", "manifest_sha256", "acceptance_sha256")
        },
        "TARGET_ACCEPTED_SOURCE_CHANGED",
    )
    if source_data["admission_kind"] == SCOPE_ADMISSION:
        require(
            _instant(source_data["acceptance"]["observed_at"])
            == _instant(readiness["data"]["accepted_at"])
            and source_data["dependency_clocks"] == readiness["data"]["dependency_clocks"],
            "TARGET_SCOPE_ACCEPTANCE_CLOCKS_CHANGED",
        )
    _, qualification = _scope_signal_inputs(source, candidate["scope"], source_data["sessions"])
    require(
        read_json(root / "signal-qualification.json") == qualification
        and qualification["signal_session"] == value["signal_session"],
        "TARGET_CAUSAL_SCOPE_QUALIFICATION",
    )
    frame = pd.read_parquet(root / "features.parquet")
    archived = pd.read_parquet(root / "scores.parquet")
    require(
        archived.columns.tolist() == ["score"]
        and frame.columns.tolist() == candidate["model"]["identity"]["factor_ids"]
        and frame.index.equals(archived.index),
        "TARGET_FEATURE_SCORE_ARTIFACT_GRID",
    )
    eligible = qualification["eligible_instruments"]
    mark_only = type(target) is ForwardMarkOnlyTarget
    expected = pd.MultiIndex.from_product(
        [pd.to_datetime([value["signal_session"]]), eligible], names=["datetime", "instrument"]
    )
    require(
        archived.index.equals(expected)
        and target.signal_id
        == _signal_identity(readiness, qualification, archived["score"], mark_only=mark_only),
        "TARGET_SIGNAL_IDENTITY",
    )
    if mark_only:
        require(
            not eligible
            and frame.empty
            and archived.empty
            and value["action"] == target.action == "MARK_ONLY"
            and value["no_signal_reason"] == NO_SIGNAL_REASON
            and value["risk_action"] == "MARK_ONLY_NO_ORDERS",
            "EXPLICIT_NO_SIGNAL_MARK_ONLY",
        )
    else:
        require(
            bool(eligible)
            and len(archived) > 0
            and np.isfinite(archived["score"].to_numpy()).all()
            and value["action"] == target.action == "TOPK_DROPOUT"
            and value["no_signal_reason"] is None
            and value["risk_action"] == "NATIVE_TOPK_POLICY"
            and documents._primitive(asdict(target.policy)) == candidate["policy"]
            and target.score_session.isoformat() == value["signal_session"]
            and target.scores
            == tuple(
                (symbol, Decimal(str(score))) for (_, symbol), score in archived["score"].items()
            ),
            "NONEMPTY_NATIVE_TOPK_SIGNAL",
        )
    return value, target


class NativeForwardAccount:
    """Thin new-owner/packet adapter; the existing Book owns all account state.

    A bounded caller may keep this object in the same process across sessions.
    Reopening a durable book does not reuse a prior start grant to clear HALT.
    Only an explicit current ``reconcile_actor`` invokes Book's reconciliation.
    """

    def __init__(self, root: Path, candidate_path: Path):
        self.root = plain_path(root)
        self.candidate = read_candidate(candidate_path)
        self.candidate_path = candidate_path
        stored = read_candidate(root / "candidate.json")
        self.owner = read_json(root / "owner.json")
        require(
            stored == self.candidate
            and self.owner["schema_version"] == "qtrade.qlib-core-independent-paper-store.v1"
            and self.owner["candidate_id"] == self.candidate["candidate_id"]
            and self.owner["existing_account_adoption"] is False
            and (root / "creation.json").is_file(),
            "INDEPENDENT_NEW_STORE_OWNER",
        )
        for name in ("forward.sqlite", "operations.sqlite"):
            path = root / "paper" / name
            plain_path(path)
            require(path.is_file() and path.stat().st_nlink == 1, "ORIGINAL_BOOK_DATABASE_REQUIRED")
        self.book = ForwardPaperBook(
            root / "paper",
            strategy_id="qlib-core-candidate-" + self.candidate["candidate_id"],
            mode=RuntimeMode.PAPER,
            opening_cash=Decimal(self.candidate["opening_cash"]),
            fees=documents._fees(self.candidate["fees"]),
        )
        require(
            self.book.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_forward_packets'"
            ).fetchone()
            is not None,
            "NEW_PACKET_STORE",
        )
        require(
            {
                symbol
                for symbol, position in self.book.bundle.ledger.account.positions.items()
                if position.quantity
            }
            <= set(self.candidate["scope"]),
            "ACCOUNT_HOLDING_OUTSIDE_FIXED_SCOPE",
        )

    def close(self) -> None:
        self.book.db.close()

    def _unchanged(self) -> None:
        require(
            read_candidate(self.candidate_path) == self.candidate
            and read_candidate(self.root / "candidate.json") == self.candidate
            and read_json(self.root / "owner.json") == self.owner,
            "ACCOUNT_BINDING_CHANGED",
        )

    def _started(self) -> dict[str, Any]:
        grant = read_json(self.root / "started.json")
        require(
            grant["candidate_id"] == self.candidate["candidate_id"]
            and grant["owner_sha256"] == digest(self.owner)
            and grant["fresh_account_only"] is True,
            "FRESH_START_GRANT",
        )
        return grant

    def start_fresh(self, *, actor: str, dataset_root: Path, calendar: Calendar) -> dict[str, Any]:
        self._unchanged()
        require(type(actor) is str and 1 <= len(actor.strip()) <= 80, "HUMAN_INITIAL_START")
        require(
            not (self.root / "start-intent.json").exists()
            and not (self.root / "started.json").exists()
            and self.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
            and self.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0,
            "FRESH_START_ONLY_NO_OLD_GRANT_OR_SESSION",
        )
        readiness = admission_readiness(
            candidate_path=self.candidate_path, dataset_root=dataset_root, calendar=calendar
        )
        require(readiness["target_ready"] is True, "INITIAL_ADMISSION_WAITING")
        intent = {
            "candidate_id": self.candidate["candidate_id"],
            "actor": actor,
            "owner_sha256": digest(self.owner),
            "at": _clock().isoformat(),
            "fresh_account_only": True,
            "readiness": readiness,
        }
        write_once(self.root / "start-intent.json", intent)
        # This exact fresh account has no session/target/old grant. The existing
        # Book performs the actual initial reconciliation and runtime start.
        self.book.recover(actor=actor)
        grant = {**intent, "state": "EXPLICIT_NEW_ACCOUNT_STARTED"}
        write_once(self.root / "started.json", grant)
        return grant

    def _running(self, reconcile_actor: str | None) -> None:
        self._started()
        if (
            self.book.bundle.runtime.status.running
            and self.book.bundle.risk.state is KillState.NORMAL
        ):
            return
        require(
            type(reconcile_actor) is str and 1 <= len(reconcile_actor.strip()) <= 80,
            "CURRENT_HUMAN_RECONCILIATION_REQUIRED_NO_AUTOMATIC_HALT_RECOVERY",
        )
        previous = self.book.db.execute(
            "SELECT status,result FROM sessions ORDER BY day DESC LIMIT 1"
        ).fetchone()
        require(
            previous is None
            or previous[0] == "COMPLETE"
            and previous[1] is not None
            and json.loads(previous[1])["net_asset_value"] is not None,
            "UNRESOLVED_SESSION_OR_HELD_MARK_REQUIRES_RECONCILIATION",
        )
        record = {
            "candidate_id": self.candidate["candidate_id"],
            "actor": reconcile_actor,
            "at": _clock().isoformat(),
            "explicit_current_action": True,
        }
        path = self.root / "reconciliations" / uuid4().hex
        path.mkdir(parents=True)
        write_once(path / "intent.json", record)
        self.book.recover(actor=reconcile_actor)
        write_once(path / "result.json", {**record, "state": "EXISTING_BOOK_RECONCILIATION_PASSED"})

    def freeze_target(
        self, *, target_root: Path, calendar: Calendar, reconcile_actor: str | None = None
    ) -> dict[str, Any]:
        self._unchanged()
        packet, target = _target_packet(target_root, self.candidate, calendar)
        day = target.execution_at.astimezone(SHANGHAI).date().isoformat()
        existing = self.book.db.execute(
            "SELECT payload FROM native_forward_packets WHERE day=?", (day,)
        ).fetchone()
        if existing:
            retained = json.loads(existing[0])
            require(
                retained["target_packet_id"] == packet["target_packet_id"], "DAY_TARGET_CONFLICT"
            )
            return retained
        require(
            target.generated_at <= _clock() < target.execution_at, "FREEZE_MUST_PRECEDE_REAL_OPEN"
        )
        previous = self.book.db.execute(
            "SELECT day,status,result FROM sessions ORDER BY day DESC LIMIT 1"
        ).fetchone()
        prior_targets = self.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0]
        require(
            previous is None
            and prior_targets == 0
            or previous is not None
            and previous[1] == "COMPLETE"
            and previous[2] is not None
            and json.loads(previous[2])["net_asset_value"] is not None
            and previous[0] == packet["signal_session"],
            "PREVIOUS_FROZEN_SESSION_NOT_RECONCILED_NO_NEW_RISK",
        )
        self._running(reconcile_actor)
        retained = {
            "state": "FROZEN_IN_EXISTING_BOOK",
            "candidate_id": self.candidate["candidate_id"],
            "owner_sha256": digest(self.owner),
            "target_packet_id": packet["target_packet_id"],
            "target_root": str(target_root.resolve()),
            "target_id": target.identity,
            "target": packet["target"],
            "calendar_sha256": packet["calendar_sha256"],
            "frozen_at": _clock().isoformat(),
        }
        with self.book._lock:
            self.book.db.execute("BEGIN IMMEDIATE")
            try:
                require(self.book.freeze(target, now=_clock()) == target.identity, "BOOK_TARGET_ID")
                require(
                    _target_packet(target_root, self.candidate, calendar)[0] == packet,
                    "TARGET_CHANGED_DURING_FREEZE",
                )
                self.book.db.execute(
                    "INSERT INTO native_forward_packets VALUES (?,?,?)",
                    (
                        day,
                        target.identity,
                        json.dumps(retained, sort_keys=True, separators=(",", ":")),
                    ),
                )
                self.book.db.execute("COMMIT")
            except BaseException:
                self.book.db.execute("ROLLBACK")
                raise
        return retained

    def observe(
        self, *, calendar: Calendar, request: dict[str, Any], reconcile_actor: str | None = None
    ) -> dict[str, Any]:
        self._unchanged()
        self._started()
        day = request["day"]
        existing = self.book.db.execute(
            "SELECT status FROM sessions WHERE day=?", (day,)
        ).fetchone()
        require(
            existing is not None
            and existing[0] == "COMPLETE"
            or day == _clock().astimezone(SHANGHAI).date().isoformat(),
            "HISTORICAL_SESSION_BACKFILL_FORBIDDEN",
        )
        row = self.book.db.execute(
            "SELECT payload FROM native_forward_packets WHERE day=?", (day,)
        ).fetchone()
        require(row is not None, "PREOPEN_FROZEN_BOOK_TARGET_REQUIRED")
        packet = json.loads(row[0])
        original, target = _target_packet(Path(packet["target_root"]), self.candidate, calendar)
        require(
            packet["owner_sha256"] == digest(self.owner)
            and packet["target_packet_id"] == original["target_packet_id"]
            and packet["target"] == original["target"]
            and _instant(packet["frozen_at"]) < target.execution_at,
            "FROZEN_ACCOUNT_TARGET_BINDING",
        )
        try:
            session, raw_evidence, constraint_evidence = _observed_inputs(
                self.candidate, calendar, request
            )
        except (ValueError, OSError):
            if any(
                position.quantity for position in self.book.bundle.ledger.account.positions.values()
            ):
                self.book.bundle.report_incident(
                    "native forward held-input facts unavailable; explicit reconciliation required"
                )
            raise
        require(
            session.open_at == target.execution_at
            and session.previous_session.isoformat() == original["signal_session"]
            and session.calendar_evidence == original["calendar_sha256"],
            "ACTUAL_SESSION_LINEAGE",
        )
        blockers, input_blocks, exclusions = _constraint_checks(session, self.candidate["scope"])
        held_reasons = blockers
        if type(target) is ForwardMarkOnlyTarget:
            # Known suspension/ST bans prohibit orders. The existing Book owns
            # their raw-price valuation checks; MARK_ONLY never submits orders.
            held_reasons = {
                symbol: reason
                for symbol, reason in blockers.items()
                if reason not in {"SUSPENDED", "ST_EXCLUDED"}
            }
        held_blocked = any(
            input_blocks.get(symbol) or held_reasons.get(symbol)
            for symbol, position in self.book.bundle.ledger.account.positions.items()
            if position.quantity
        )
        if held_blocked:
            self.book.bundle.report_incident(
                "native forward held constraints incomplete; explicit reconciliation required"
            )
        require(not input_blocks and not held_blocked, "ACTUAL_CONSTRAINTS_INCOMPLETE_WAITING")
        if existing is None:
            self._running(reconcile_actor)
        result = self.book.observe(target, session, now=_clock())
        return {
            **AUTHORITY,
            "schema_version": "qtrade.qlib-core-independent-paper-observation.v1",
            "state": "BOOK_SESSION_OBSERVED",
            "candidate_id": self.candidate["candidate_id"],
            "target_id": target.identity,
            "raw_evidence": raw_evidence,
            "constraint_evidence": constraint_evidence,
            "security_block_reasons": blockers,
            "order_exclusions": exclusions,
            "observation": result,
            "book_observe_called": True,
            "future_session_accepted": False,
            "acceptance_scope": "ONE_BOOK_SESSION_NOT_COMPLETE_MULTIDAY_M5_ACCEPTANCE",
        }
