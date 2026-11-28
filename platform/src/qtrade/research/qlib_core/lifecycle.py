"""Bounded historical RollingGen/OnlineManager validation in a separate registry.

No ACTIVE, account, owner or production rolling policy is read or written. The
native manager trains the actual frozen tasks; its online tags are local to the
new task's tracking store and cannot authorize a PAPER account.
"""

from __future__ import annotations

import os
import re
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import plain_path, read_json, require, write_once
from qtrade.research.workflow import digest


def checked_windows(
    generated: list[dict[str, Any]], observed: list[str], *, max_windows: int
) -> tuple[list[dict[str, list[str]]], list[dict[str, Any]]]:
    """Reject generated future bounds; do not invent a clipped observed window."""
    require(1 <= max_windows <= 12 and bool(observed), "ROLLING_BOUND")
    available = set(observed)
    accepted: list[dict[str, list[str]]] = []
    excluded: list[dict[str, Any]] = []
    previous_end: str | None = None
    for task in generated:
        raw = task["dataset"]["kwargs"]["segments"]
        segments = {
            name: [
                str(bound.date()) if hasattr(bound, "date") else str(bound) for bound in raw[name]
            ]
            for name in ("train", "valid", "test")
        }
        reason = None
        if any(day not in available for bounds in segments.values() for day in bounds):
            reason = "BOUND_OUTSIDE_MATERIALIZED_OBSERVED_DECISIONS"
        elif not (
            segments["train"][0]
            <= segments["train"][1]
            < segments["valid"][0]
            <= segments["valid"][1]
            < segments["test"][0]
            <= segments["test"][1]
        ):
            reason = "OVERLAPPING_OR_EMPTY_SEGMENTS"
        elif previous_end is not None and segments["test"][0] <= previous_end:
            reason = "OVERLAPPING_TEST_WINDOWS"
        if reason:
            excluded.append({"segments": segments, "reason": reason})
        elif len(accepted) < max_windows:
            accepted.append(segments)
            previous_end = segments["test"][1]
        else:
            excluded.append({"segments": segments, "reason": "DECLARED_WINDOW_BUDGET"})
    require(bool(accepted), "NO_ADMITTED_HISTORICAL_WINDOWS")
    return accepted, excluded


def rolling_plan(
    preparation_root: Path, base_spec: dict[str, Any], *, step: int, max_windows: int
) -> dict[str, Any]:
    from importlib import import_module

    from .data import normalize_segments, verify_preparation

    require(base_spec["model_mode"] == "FIT_NEW", "ROLLING_NEW_FITS_REQUIRED")
    require(base_spec.get("model_id") == "ridge", "DECLARED_ROLLING_BASELINE_RIDGE")
    require(2 <= step <= 252, "ROLLING_STEP")
    pin = file_hash(preparation_root / "preparation.json")
    receipt = verify_preparation(preparation_root, pin)
    qlib = import_module("qlib")
    require(qlib.__version__ == "0.9.7", "ROLLING_QLIB097_REQUIRED")
    qlib.init(
        provider_uri=str(preparation_root / receipt["provider_path"]),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    template = {"dataset": {"kwargs": {"segments": normalize_segments(base_spec["segments"])}}}
    generator = import_module("qlib.workflow.task.gen").RollingGen(
        step=step, rtype="sliding", ds_extra_mod_func=None, trunc_days=2
    )
    generated = generator.generate(template)
    windows, excluded = checked_windows(
        generated, receipt["scope"]["decision_sessions"], max_windows=max_windows
    )
    specs = []
    for segments in windows:
        spec = deepcopy(base_spec)
        spec.update(
            segments=segments,
            preparation_root=str(preparation_root),
            preparation_sha256=pin,
            execution_backend="qlib_core",
            portfolio_segments=["test"],
            policy_ids=["topk_dropout"],
        )
        specs.append(spec)
    body = {
        "schema_version": "qtrade.qlib-core-historical-rolling-plan.v1",
        "classification": "HISTORICAL_DEVELOPMENT_NOT_FORWARD_OR_UNSEEN",
        "generator": "qlib.workflow.task.gen.RollingGen",
        "step": step,
        "rtype": "sliding",
        "trunc_days": 2,
        "preparation_sha256": pin,
        "preparation_root": str(preparation_root),
        "base_spec_sha256": digest(base_spec),
        "specs": specs,
        "excluded_generated_windows": excluded,
        "live_trading_enabled": False,
        "active_model_changed": False,
        "paper_admission": False,
        "production_rolling_enabled": False,
    }
    return {**body, "plan_id": digest(body)}


def _one_signal(tree: Any) -> Any:
    """MergeCollector may nest by strategy; this single-strategy audit is closed."""
    frames = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        else:
            frames.append(value)

    visit(tree)
    require(len(frames) == 1 and hasattr(frames[0], "index"), "ONLINE_SIGNAL_CARDINALITY")
    return frames[0]


def validate_experiment_name(name: str) -> None:
    require(
        name.startswith("migration-history-") and len(name) <= 100,
        "ISOLATED_ONLINE_EXPERIMENT_NAME",
    )


def audit_transition(
    records: list[Any],
    online_records: list[Any],
    expected_ids: list[str],
    tracking: Path,
) -> dict[str, Any]:
    """Read actual native statuses/tags and reject cross-store apparent continuity."""
    require(
        bool(expected_ids) and len(expected_ids) == len(set(expected_ids)),
        "ONLINE_EXPECTED_RECORDER_IDS",
    )
    require(
        len(online_records) == 1 and online_records[0].id == expected_ids[-1],
        "ONLINE_CURRENT_EXACTLY_ONE",
    )
    require(
        {rec.id for rec in records} == set(expected_ids) and len(records) == len(expected_ids),
        "ONLINE_REGISTRY_RECORDER_COVERAGE",
    )
    uris, experiments, snapshot = set(), set(), []
    for rec in records:
        require(
            Path(rec.get_local_dir()).resolve().is_relative_to(tracking.resolve()),
            "ONLINE_SINGLE_TRACKING_STORE",
        )
        uris.add(rec.uri)
        actual = rec.client.get_run(rec.id)
        experiments.add(str(actual.info.experiment_id))
        require(actual.info.status == "FINISHED", "ONLINE_NATIVE_RECORDER_NOT_FINISHED")
        expected = "online" if rec.id == expected_ids[-1] else "offline"
        tags = rec.list_tags()
        require(tags.get("online_status") == expected, "ONLINE_PREVIOUS_MODEL_NOT_OFFLINE")
        require(tags.get("train_status") == "end_task_train", "ONLINE_NATIVE_TRAINER_NOT_FINISHED")
        snapshot.append(
            {
                "recorder_id": rec.id,
                "status": actual.info.status,
                "online_status": tags["online_status"],
                "train_status": tags["train_status"],
                "experiment_id": str(actual.info.experiment_id),
                "tracking_uri": rec.uri,
            }
        )
    require(len(uris) == len(experiments) == 1, "ONLINE_SINGLE_REGISTRY")
    return {
        "recorder_id": expected_ids[-1],
        "online_recorder_ids": [expected_ids[-1]],
        "offline_recorder_ids": expected_ids[:-1],
        "recorder_states": snapshot,
        "tracking_uri": next(iter(uris)),
        "experiment_id": next(iter(experiments)),
        "all_recorders_finished": True,
        "exactly_one_current": True,
        "all_previous_really_offline": True,
    }


def _history_projection(manager: Any) -> list[dict[str, Any]]:
    return [
        {
            "time": str(time.isoformat()),
            "strategies": [
                {"name": strategy.name_id, "recorder_ids": [rec.id for rec in records]}
                for strategy, records in mapping.items()
            ],
        }
        for time, mapping in sorted(manager.history.items())
    ]


def audit_cumulative_signals(parts: list[Any], actual: Any) -> None:
    """No overlap, loss, replacement of old values, or fabricated new grid rows."""
    import pandas as pd  # type: ignore[import-untyped]

    expected = pd.concat(parts).sort_index()
    require(
        actual is not None
        and expected.index.is_unique
        and actual.index.is_unique
        and actual.index.equals(expected.index),
        "ONLINE_ACCUMULATED_UNIQUE_SIGNAL_GRID",
    )
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def verify_historical_lifecycle(output: Path) -> dict[str, Any]:
    """Verify the one final seal without loading Qlib, a model or manager pickle."""
    from .runner import inventory

    result = read_json(output / "lifecycle.json")
    body = {key: value for key, value in result.items() if key != "result_sha256"}
    require(
        result.get("schema_version") == "qtrade.qlib-core-historical-lifecycle.v2"
        and result["state"] == "COMPLETE_HISTORICAL_SINGLE_REGISTRY_LIFECYCLE"
        and result["classification"] == "HISTORICAL_DEVELOPMENT_NOT_FORWARD_OR_UNSEEN"
        and result["live_trading_enabled"] is False
        and result["paper_admission"] is False
        and digest(body) == result["result_sha256"],
        "LIFECYCLE_RESULT_IDENTITY",
    )
    require(result["files"] == inventory(output, {"lifecycle.json"}), "LIFECYCLE_SEALED_BYTES")
    seal = read_json(output / "lifecycle-seal.json")
    require(
        seal["tracking_files"] == inventory(output / "tracking")
        and seal["final_recorder_states"] == result["final_recorder_states"]
        and seal["seal_policy"] == "AFTER_ALL_NATIVE_ONLINE_OFFLINE_TRANSITIONS",
        "LIFECYCLE_SINGLE_FINAL_SEAL",
    )
    require(
        len(result["transitions"]) >= 2
        and all(
            row["exactly_one_current"] and row["all_previous_really_offline"]
            for row in result["transitions"]
        ),
        "LIFECYCLE_TRANSITION_COVERAGE",
    )
    return result


def execute_historical_plan(
    plan_path: Path,
    output: Path,
    source_revision: str,
    *,
    prior_component_evidence: Path | None = None,
) -> dict[str, Any]:
    """One shared native store, manager and trainer; seal only after every transition."""
    from qlib.model.trainer import TrainerR  # type: ignore[import-not-found]
    from qlib.workflow.online.manager import OnlineManager  # type: ignore[import-not-found]
    from qlib.workflow.task.utils import list_recorders  # type: ignore[import-not-found]

    from qtrade.research import combinatorial_execution as adapters

    from .data import verify_preparation
    from .lifecycle_records import CurrentWindowCollector, PreparedWindowStrategy
    from .runner import _initialize, compile_task, inventory, source_hashes, validate_selection

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(os.environ.get("PYTHONHASHSEED") == "0", "LIFECYCLE_HASHSEED_ZERO")
    adapters._numeric_environment()
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    plan = read_json(plan_path)
    require(
        plan["plan_id"] == digest({k: v for k, v in plan.items() if k != "plan_id"}),
        "ROLLING_PLAN_IDENTITY",
    )
    require(
        plan["classification"] == "HISTORICAL_DEVELOPMENT_NOT_FORWARD_OR_UNSEEN"
        and plan["paper_admission"] is False
        and plan["live_trading_enabled"] is False
        and plan["production_rolling_enabled"] is False
        and plan["active_model_changed"] is False,
        "ROLLING_AUTHORITY",
    )
    require(2 <= len(plan["specs"]) <= 12, "AT_LEAST_TWO_CONTINUOUS_HISTORICAL_WINDOWS")
    preparation = plain_path(Path(plan["preparation_root"]))
    prepared = verify_preparation(preparation, plan["preparation_sha256"])
    dataset_root = plain_path(Path(prepared["dataset_root"]))
    output = plain_path(output, exists=False)
    repository = Path(__file__).resolve().parents[4]
    require(not output.exists() and output.parent.is_dir(), "ROLLING_CREATE_ONLY_OUTPUT")
    require(
        all(
            not output.is_relative_to(root) and not root.is_relative_to(output)
            for root in (preparation, dataset_root, repository)
        ),
        "ROLLING_DISJOINT_OUTPUT",
    )
    prior = None
    if prior_component_evidence is not None:
        evidence = read_json(prior_component_evidence)
        prior = {
            "file": str(prior_component_evidence),
            "file_sha256": file_hash(prior_component_evidence),
            "reported_state": evidence.get("state"),
            "classification": (
                "CROSS_STORE_COMPONENT_INTEGRATION_ONLY_NOT_SINGLE_REGISTRY_ACCEPTANCE"
            ),
        }
    output.mkdir()
    write_once(output / "plan.json", plan)
    sources = source_hashes()
    write_once(
        output / "attempt.json",
        {
            "plan_id": plan["plan_id"],
            "source_revision": source_revision,
            "sources": sources,
            "state": "ATTEMPTED",
            "automatic_retry": False,
            "tracking_store_policy": "ONE_STORE_FOR_ALL_TRANSITIONS",
        },
    )
    name = "migration-history-" + plan["plan_id"][:24]
    validate_experiment_name(name)
    tracking = output / "tracking"
    transitions, runs, recorder_ids, signal_parts = [], [], [], []
    try:
        # This is the only initialization in the execution driver. Dataset and
        # records read the same immutable Provider without resetting native R.
        _initialize(preparation / prepared["provider_path"], tracking)
        trainer = TrainerR(experiment_name=name, call_in_subproc=False)
        strategy = PreparedWindowStrategy(name)
        manager = OnlineManager(
            strategy, trainer=trainer, begin_time=plan["specs"][0]["segments"]["test"][0]
        )
        manager.status = OnlineManager.STATUS_SIMULATING
        previous_end = None
        for number, raw_spec in enumerate(plan["specs"]):
            spec = validate_selection(raw_spec)
            require(
                spec["model_mode"] == "FIT_NEW"
                and spec["model_id"] == "ridge"
                and Path(spec["preparation_root"]).resolve() == preparation
                and spec["preparation_sha256"] == plan["preparation_sha256"],
                "ONLINE_FROZEN_PREPARATION_AND_MODEL",
            )
            bounds = spec["segments"]["test"]
            require(previous_end is None or previous_end < bounds[0], "ONLINE_WINDOW_ORDER")
            window = output / f"window-{number:02d}"
            window.mkdir()
            task = compile_task(dataset_root, preparation, spec, window, source_revision)
            task["record"] = [
                {
                    "class": "LifecycleExportRecord",
                    "module_path": "qtrade.research.qlib_core.lifecycle_records",
                    "kwargs": {"output_root": str(window)},
                },
                {"class": "SignalRecord", "module_path": "qlib.workflow.record_temp"},
            ]
            write_once(window / "spec.json", spec)
            write_once(window / "task.json", task)
            strategy.pending, strategy.current_bounds = [task], bounds
            if number == 0:
                manager.first_train()
                manager.prepare_signals(prepare_func=_one_signal)
            else:
                manager.routine(bounds[0], signal_kwargs={"prepare_func": _one_signal})
            current = strategy.tool.online_models()
            require(len(current) == 1 and not strategy.pending, "ONLINE_TRAINER_COMPLETION")
            recorder_ids.append(current[0].id)
            snapshot = audit_transition(
                list(list_recorders(name).values()), current, recorder_ids, tracking
            )
            current_signals = CurrentWindowCollector(strategy)()["test"]
            signal_parts.append(current_signals)
            actual = manager.get_signals()
            audit_cumulative_signals(signal_parts, actual)
            require(len(manager.history) == number + 1, "ONLINE_NATIVE_HISTORY_COVERAGE")
            history = _history_projection(manager)
            require(
                all(
                    len(row["strategies"]) == 1
                    and row["strategies"][0]["name"] == name
                    and row["strategies"][0]["recorder_ids"] == [recorder_ids[offset]]
                    for offset, row in enumerate(history)
                ),
                "ONLINE_NATIVE_HISTORY_RECORDERS",
            )
            window_result = read_json(window / "window.json")
            require(
                window_result["recorder_id"] == current[0].id
                and window_result["test_prediction_rows"] == len(current_signals)
                and window_result["fit_called"] is True
                and window_result["validation_in_fit"] is False,
                "ONLINE_WINDOW_RECORD_BINDING",
            )
            snapshot.update(
                test=bounds,
                history_entries=len(manager.history),
                current_prediction_rows=len(current_signals),
                cumulative_prediction_rows=len(actual),
                manager_status=manager.status,
                native_history=history,
                historical_only=True,
            )
            transitions.append(snapshot)
            runs.append(window_result)
            previous_end = bounds[1]
        signals = manager.get_signals()
        signals.to_parquet(output / "signals.parquet")
        write_once(output / "native-history.json", {"history": _history_projection(manager)})
        write_once(output / "transitions.json", {"transitions": transitions})
        # Native manager state is a locally generated trusted artifact, never an
        # external upload or a source for a real account/ACTIVE decision.
        manager.to_pickle(output / "manager.pkl")
        final = audit_transition(
            list(list_recorders(name).values()),
            strategy.tool.online_models(),
            recorder_ids,
            tracking,
        )
        require(
            source_hashes() == sources
            and verify_preparation(preparation, plan["preparation_sha256"])["preparation_id"]
            == prepared["preparation_id"],
            "LIFECYCLE_INPUT_OR_SOURCE_CHANGED",
        )
        write_once(
            output / "lifecycle-seal.json",
            {
                "schema_version": "qtrade.qlib-core-lifecycle-seal.v1",
                "seal_policy": "AFTER_ALL_NATIVE_ONLINE_OFFLINE_TRANSITIONS",
                "tracking_files": inventory(tracking),
                "final_recorder_states": final["recorder_states"],
            },
        )
        result = {
            "schema_version": "qtrade.qlib-core-historical-lifecycle.v2",
            "state": "COMPLETE_HISTORICAL_SINGLE_REGISTRY_LIFECYCLE",
            "plan_id": plan["plan_id"],
            "completed_at": datetime.now(UTC).isoformat(),
            "experiment_name": name,
            "tracking_uri": final["tracking_uri"],
            "experiment_id": final["experiment_id"],
            "single_tracking_store": True,
            "runs": runs,
            "transitions": transitions,
            "final_recorder_states": final["recorder_states"],
            "signal_rows": len(signals),
            "signals_unique_and_cumulative": True,
            "classification": plan["classification"],
            "paper_completed_sessions": None,
            "paper_admission": False,
            "production_rolling_enabled": False,
            "active_model_changed": False,
            "live_trading_enabled": False,
            "portfolio_replay_performed": False,
            "prediction_lifecycle": (
                "NATIVE_SIGNAL_RECORD_TEST_PREDICTIONS_ACCUMULATED_BY_HISTORICAL_ONLINE_MANAGER"
            ),
            "prior_component_evidence": prior,
            "prior_v1_evidence_semantics": (
                "CROSS_STORE_COMPONENT_INTEGRATION_NOT_CONTINUOUS_LIFECYCLE_ACCEPTANCE"
            ),
            "files": inventory(output, {"lifecycle.json"}),
        }
        write_once(output / "lifecycle.json", {**result, "result_sha256": digest(result)})
        return verify_historical_lifecycle(output)
    except Exception as error:
        write_once(
            output / "failure.json",
            {
                "state": "FAILED",
                "plan_id": plan["plan_id"],
                "error_type": type(error).__name__,
                "completed_transitions": transitions,
                "automatic_retry": False,
                "paper_admission": False,
                "live_trading_enabled": False,
            },
        )
        raise
