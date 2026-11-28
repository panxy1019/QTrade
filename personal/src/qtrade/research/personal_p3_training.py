"""Small offline P3 matrix over existing personal preparation and Qlib recipes.

Source/gap audit. The personal task accepts only the old C0 Ridge task. Its
prepared raw features, untransformed labels and causal score grid are reusable.
Qlib components own training, inference and numeric/text model persistence.
This adapter supplies four fixed jobs, explicit historical folds and diagnostics.
vn.py provides execution components, with no feature or train-window interface.
"""

from __future__ import annotations

import json
import multiprocessing
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
import pandas as pd

from qtrade.research import library_models
from qtrade.research.combinatorial_execution import prepare_views
from qtrade.research.data_versions import file_hash
from qtrade.research.personal.preparation import frame_pin
from qtrade.research.qlib_core import components, features, processor_registry
from qtrade.research.qlib_core.contract import read_json, write_once
from qtrade.research.qlib_core.data import normalize_segments
from qtrade.research.qlib_core.execution_alignment import label_descriptor
from qtrade.research.workflow import digest

SCHEMA = "qtrade.personal-p3-models.v1"
MATRIX = {
    "M1": ("native9", "ridge"),
    "M2": ("alpha158", "ridge"),
    "M3": ("native9", "lightgbm"),
    "M4": ("alpha158", "lightgbm"),
}
SOURCES = (
    "src/qtrade/research/personal_p3_training.py",
    "scripts/run_personal_p3_models.py",
    "src/qtrade/research/personal/preparation.py",
    "src/qtrade/research/combinatorial_execution.py",
    "src/qtrade/research/qlib_core/components.py",
    "src/qtrade/research/qlib_core/processor_registry.py",
    "src/qtrade/research/qlib_core/features.py",
    "src/qtrade/research/library_models.py",
)


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_P3_TRAINING_" + reason)


def source_pins() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in SOURCES}


def validate_folds(value: list[dict[str, Any]]) -> list[dict[str, Any]]:
    require(bool(value), "EMPTY_FOLDS")
    result = []
    for row in value:
        identity = row.get("id", "")
        require(identity and identity.replace("-", "").replace("_", "").isalnum(), "FOLD_ID")
        segments = normalize_segments(row["segments"])
        result.append({"id": identity, "segments": segments})
    require(len({row["id"] for row in result}) == len(result), "DUPLICATE_FOLD")
    return result


def quarterly_folds(calendar: list[str], train_start: str,
                    prediction_start: str, prediction_end: str) -> list[dict[str, Any]]:
    """Expanding training, previous calendar quarter validation, fixed quarterly updates.

    Both train and validation endpoints are purged separately. The validation
    quarter is held out of model fitting. Prediction folds never overlap.
    """
    require(calendar == sorted(set(calendar)) and bool(calendar), "CALENDAR")
    require(train_start <= prediction_start <= prediction_end, "ROLLING_DATES")
    dates = pd.DatetimeIndex(pd.to_datetime(calendar))
    periods = pd.period_range(prediction_start, prediction_end, freq="Q")
    result = []
    for quarter in periods:
        previous = quarter - 1
        train_days = dates[(dates >= train_start) & (dates < previous.start_time)]
        valid_days = dates[(dates >= previous.start_time) & (dates <= previous.end_time)]
        test_days = dates[(dates >= max(quarter.start_time, pd.Timestamp(prediction_start)))
                          & (dates <= min(quarter.end_time, pd.Timestamp(prediction_end)))]
        require(len(train_days) > 6 and len(valid_days) > 6 and len(test_days) > 0,
                "ROLLING_INSUFFICIENT_" + str(quarter))
        result.append({"id": str(quarter), "segments": {
            "train": [train_days[0].strftime("%Y-%m-%d"), train_days[-1].strftime("%Y-%m-%d")],
            "valid": [valid_days[0].strftime("%Y-%m-%d"), valid_days[-1].strftime("%Y-%m-%d")],
            "test": [test_days[0].strftime("%Y-%m-%d"), test_days[-1].strftime("%Y-%m-%d")],
        }})
    return validate_folds(result)


def freeze_config(preparation: Path, output: Path,
                  folds: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Freeze before observing new model returns. Existing historical data stays in place."""
    preparation = preparation.resolve()
    parent = read_json(preparation / "market-preparation.json")
    component = preparation / "component-preparation"
    sealed = read_json(component / "prepared-views.json")
    folds = validate_folds(folds or [{"id": "first_round", "segments": sealed["spec"]["segments"]}])
    inputs = [preparation / "market-preparation.json", component / "prepared-views.json",
              component / "frame.parquet", component / "raw-labels.parquet",
              component / "label-endpoints.parquet"]
    body = {
        "schema_version": SCHEMA, "created_at": datetime.now(UTC).isoformat(),
        "preparation_root": str(preparation),
        "parent_preparation_id": parent["market_preparation_id"],
        "inputs_sha256": {str(path): file_hash(path) for path in inputs},
        "folds": folds,
        "matrix": {name: {"feature_set": pair[0], "model": pair[1],
                          "configuration": library_models.configuration(pair[1])}
                   for name, pair in MATRIX.items()},
        "processor_recipe_id": processor_registry.RANK,
        "label": label_descriptor("hfq_next_open_5session_v1"),
        "selection": {
            "primary_period": "valid", "maximum_finalists": 2,
            "order": ["CAUSAL_AND_EXECUTABLE_COMPLETE_LEDGER", "DRAWDOWN_AT_MOST_10_PERCENT",
                      "HIGHER_VALIDATION_NET_PROFIT_CNY", "LOWER_VALIDATION_DRAWDOWN",
                      "HIGHER_WORST_QUARTER_RETURN", "LOWER_FEES", "RIDGE_COMPLEXITY_FIRST"],
            "all_history_previously_observed": True,
            "negative_profit_can_mean_no_qualified_candidate": True,
            "rolling": "QUARTERLY_FINALISTS_PLUS_SAME_FREQUENCY_M1_CONTROL",
        },
        "source_sha256": source_pins(), "live_trading_enabled": False,
        "online_auto_retraining": False,
        "native9_definition": "EXACT_PARENT_RAW_PREPARED_NINE_FIELDS_LEGACY3_PLUS_NATIVE6",
        "limitations": ["UNKNOWN_HISTORICAL_INPUT_ARRIVAL_CLOCKS",
                        "TRAIN_LABEL_IS_CROSS_SECTIONAL_RANK_OF_GROSS_HFQ_OPEN_RETURN",
                        "SCORES_ARE_NOT_CALIBRATED_NET_RETURNS"],
    }
    config = {**body, "config_id": digest(body)}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_once(output, config)
    return config


def load_config(path: Path) -> dict[str, Any]:
    config = read_json(path)
    require(config.get("schema_version") == SCHEMA
            and config.get("config_id") == digest({k: v for k, v in config.items()
                                                  if k != "config_id"}), "CONFIG_ID")
    require(config["source_sha256"] == source_pins(), "SOURCE_CHANGED")
    require(config["live_trading_enabled"] is False
            and config["online_auto_retraining"] is False, "CONTROL_FLAGS")
    validate_folds(config["folds"])
    return config


def alpha158_on_existing_provider(provider: Path, source: Path, parent: dict[str, Any],
                                  index: pd.MultiIndex, *,
                                  definition: dict[str, Any] | None = None
                                  ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reuse Qlib formulas, then apply the existing original-source VWAP validity.

    Alpha158's sole VWAP-dependent field is VWAP0. Evaluating existing $vwap and
    masking that field equals writing the validity-masked $alpha_vwap provider.
    This avoids a second copy of every historical provider shard.
    """
    require(import_module("qlib").__version__ == "0.9.7", "QLIB_VERSION")
    definition = definition or features.descriptor("alpha158")
    dependent = [name for name, expression in zip(definition["factor_ids"],
                                                  definition["expressions"], strict=True)
                 if "$alpha_vwap" in expression]
    require(dependent == ["VWAP0"], "ALPHA_VWAP_DEPENDENCIES")
    effective = {**definition,
                 "expressions": [value.replace("$alpha_vwap", "$vwap")
                                 for value in definition["expressions"]],
                 "required_fields": ["vwap" if name == "alpha_vwap" else name
                                     for name in definition["required_fields"]]}
    import_module("qlib").init(provider_uri=str(provider), region="cn", kernels=2,
                               expression_cache=None, dataset_cache=None,
                               joblib_backend="sequential")
    codes = sorted(index.get_level_values("instrument").unique())
    frame = features.evaluate(provider, codes, index, effective)
    reports = []
    for offset, code in enumerate(codes):
        vendor = code[:2].lower() + "." + code[2:]
        relative = "daily/" + vendor + ".parquet"
        path = source / relative
        require(file_hash(path) == parent["source_original_pins"][relative]["sha256"],
                "VWAP_ORIGINAL_INPUT")
        rows = pd.read_parquet(path)
        require(rows["date"].tolist() == parent["calendar"], "VWAP_CALENDAR")
        valid, report = features._vwap_validity(rows)
        days = pd.DatetimeIndex(pd.to_datetime(rows["date"]))
        valid = pd.Series(valid, index=days)
        selected = frame.index.get_level_values("instrument") == code
        mask = valid.reindex(frame.index.get_level_values("datetime")[selected]).to_numpy()
        require(pd.notna(mask).all(), "VWAP_GRID")
        frame.loc[selected, "VWAP0"] = frame.loc[selected, "VWAP0"].where(mask)
        reports.append({"instrument": code, **report})
        if (offset + 1) % 100 == 0:
            print(f"alpha_vwap_checked={offset + 1}/{len(codes)}", flush=True)
    return frame, {"definition": definition,
                   "provider_adapter": "EXISTING_VWAP_PLUS_ORIGINAL_VALIDITY_MASK_ON_VWAP0",
                   "vwap_source_checks": reports}


def _alpha_part_worker(request: dict[str, Any]) -> dict[str, Any]:
    """Independent process, read-only provider, one disjoint instrument subset."""
    index = pd.read_parquet(request["index_path"], columns=[]).index
    selected = index[index.get_level_values("instrument").isin(request["instruments"])]
    print(f"alpha_worker_started={request['part']} symbols={len(request['instruments'])} "
          f"rows={len(selected)}", flush=True)
    frame, details = alpha158_on_existing_provider(
        Path(request["provider"]), Path(request["source"]), read_json(Path(request["parent"])),
        selected, definition=request["definition"])
    output = Path(request["output"])
    frame.to_parquet(output)
    print(f"alpha_worker_completed={request['part']} rows={len(frame)}", flush=True)
    return {"path": str(output), "sha256": file_hash(output), "rows": len(frame),
            "instruments": request["instruments"],
            "nonfinite_to_missing": frame.attrs.get("nonfinite_to_missing", 0),
            "vwap_source_checks": details["vwap_source_checks"]}


def parallel_alpha158(provider: Path, source: Path, parent_path: Path, index_path: Path,
                      index: pd.MultiIndex, output: Path, workers: int
                      ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reuse exact native evaluation per subset, then require the original full grid."""
    require(type(workers) is int and workers > 0, "FEATURE_WORKERS")
    codes = sorted(index.get_level_values("instrument").unique())
    require(bool(codes), "EMPTY_FEATURE_UNIVERSE")
    worker_count = min(workers, len(codes))
    # Audit the native descriptor once in the parent. The same descriptor travels
    # to every independent child, with no shared Qlib global state or patches.
    definition = features.descriptor("alpha158")
    parts_root = output / "alpha-parts"
    parts_root.mkdir()
    requests = [
        {"part": number, "instruments": subset.tolist(), "provider": str(provider),
         "source": str(source), "parent": str(parent_path), "index_path": str(index_path),
         "definition": definition, "output": str(parts_root / f"part-{number:03d}.parquet")}
        for number, subset in enumerate(np.array_split(codes, worker_count))
    ]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as pool:
        parts = list(pool.map(_alpha_part_worker, requests))
    frames = []
    reports = []
    for part in parts:
        path = Path(part["path"])
        require(file_hash(path) == part["sha256"], "ALPHA_PART_CHANGED")
        frame = pd.read_parquet(path)
        require(frame.columns.tolist() == definition["factor_ids"]
                and len(frame) == part["rows"]
                and sorted(frame.index.get_level_values("instrument").unique())
                == part["instruments"], "ALPHA_PART_GRID")
        frames.append(frame)
        reports.extend(part["vwap_source_checks"])
    result = pd.concat(frames).sort_index()
    require(result.index.is_unique and result.index.equals(index)
            and result.columns.tolist() == definition["factor_ids"], "PARALLEL_FULL_ALPHA_GRID")
    result.attrs["nonfinite_to_missing"] = sum(part["nonfinite_to_missing"] for part in parts)
    return result, {"definition": definition,
                    "provider_adapter": "EXISTING_VWAP_PLUS_ORIGINAL_VALIDITY_MASK_ON_VWAP0",
                    "vwap_source_checks": reports, "worker_count": worker_count,
                    "partition": "DISJOINT_INSTRUMENTS_EACH_WITH_FULL_ORIGINAL_SCORE_TIME_AXIS",
                    "parts": [{k: v for k, v in part.items() if k != "vwap_source_checks"}
                              for part in parts]}


def prepare_features(config_path: Path, output: Path, workers: int = 1) -> dict[str, Any]:
    started = monotonic()
    config = load_config(config_path)
    require(type(workers) is int and workers > 0, "FEATURE_WORKERS")
    for name, pin in config["inputs_sha256"].items():
        require(file_hash(Path(name)) == pin, "PARENT_INPUT_CHANGED")
    output.mkdir(parents=True, exist_ok=False)
    preparation = Path(config["preparation_root"])
    component = preparation / "component-preparation"
    parent = read_json(preparation / "market-preparation.json")
    old = pd.read_parquet(component / "frame.parquet")
    labels = pd.read_parquet(component / "raw-labels.parquet")
    endpoints = pd.read_parquet(component / "label-endpoints.parquet")
    require(old.index.equals(labels.index) and old.index.equals(endpoints.index), "PARENT_GRID")
    native = old["feature"]
    native.to_parquet(output / "native9.parquet")
    pd.concat([labels, endpoints], axis=1).to_parquet(output / "labels.parquet")
    if workers == 1:
        alpha, details = alpha158_on_existing_provider(
            preparation / "feature-provider", Path(parent["source_root"]), parent, old.index)
    else:
        alpha, details = parallel_alpha158(
            preparation / "feature-provider", Path(parent["source_root"]),
            preparation / "market-preparation.json", output / "native9.parquet",
            old.index, output, workers)
    require(alpha.index.equals(native.index), "COMMON_FEATURE_GRID")
    alpha.to_parquet(output / "alpha158.parquet")
    body = {"schema_version": SCHEMA, "config_id": config["config_id"],
            "worker_count": details.get("worker_count", 1),
            "parent_inputs_sha256": config["inputs_sha256"],
            "common_score_rows": len(native), "score_index_sha256": library_models._index_hash(
                native.index), "native9_columns": native.columns.tolist(),
            "alpha158": details,
            "feature_missing": {"native9": missing_summary(native),
                                "alpha158": missing_summary(alpha)},
            "files": {name: file_hash(output / name) for name in
                      ("native9.parquet", "alpha158.parquet", "labels.parquet")},
            "elapsed_seconds": monotonic() - started,
            "calendar": parent["calendar"], "live_trading_enabled": False}
    result = {**body, "feature_preparation_id": digest(body)}
    write_once(output / "features.json", result)
    return result


def missing_summary(frame: pd.DataFrame) -> dict[str, Any]:
    return {"rows": len(frame), "rows_with_missing_feature": int(frame.isna().any(axis=1).sum()),
            "missing_cells_by_feature": {str(k): int(v) for k, v in frame.isna().sum().items()},
            "policy": "TRAIN_ONLY_NATIVE_ZSCORE_THEN_ZERO_FILL_FEATURES"}


def fold_views(factors: pd.DataFrame, labels: pd.DataFrame,
               fold: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    require(factors.index.equals(labels.index), "FEATURE_LABEL_GRID")
    eligibility = pd.Series(True, index=factors.index)
    learning = labels["raw_label"].notna() & labels["label_endpoint"].notna()
    spec = {"factor_ids": factors.columns.tolist(), "segments": fold["segments"],
            "processor_recipe_id": processor_registry.RANK}
    bundle = {"factors": factors, "labels": labels["raw_label"],
              "label_endpoints": labels["label_endpoint"], "score_eligible": eligibility,
              "train_eligible": learning}
    views = prepare_views(bundle, spec)
    for segment, (first, last) in spec["segments"].items():
        days = views["frame"].index.get_level_values("datetime")
        require(((days >= first) & (days <= last)).any(), "EMPTY_SEGMENT_" + segment)
    return views, spec


@contextmanager
def training_recorder(output: Path) -> Iterator[dict[str, str]]:
    """Bind native LightGBM metrics to an explicit local native Qlib Recorder.

    Reuse the prepared-storage explicit MLflow run pattern. Native active fields
    route R.log_metrics without start_run's automatic whole-worktree capture.
    """
    workflow = import_module("qlib.workflow")
    previous = workflow.R._provider
    require(previous is None or previous.exp_manager.active_experiment is None,
            "ACTIVE_RECORDER")
    uri = (output / "mlruns").resolve().as_uri()
    client = import_module("mlflow.tracking").MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment_id = client.create_experiment("personal-p3-offline-model",
                                              artifact_location=(output / "artifacts").as_uri())
    run = client.create_run(experiment_id, tags={"mlflow.runName": output.name})
    recorder = import_module("qlib.workflow.recorder").MLflowRecorder(
        experiment_id, uri, mlflow_run=run)
    manager = import_module("qlib.workflow.expm").MLflowExpManager(uri, "personal-p3-offline-model")
    experiment = import_module("qlib.workflow.exp").MLflowExperiment(
        experiment_id, "personal-p3-offline-model", uri)
    experiment.active_recorder = recorder
    manager.active_experiment = experiment
    workflow.R.register(workflow.QlibRecorder(manager))
    status = "FAILED"
    try:
        yield {"recorder_id": run.info.run_id, "experiment_id": experiment_id,
               "tracking_uri": uri}
        status = "FINISHED"
    finally:
        manager.active_experiment = None
        workflow.R.register(previous)
        client.set_terminated(run.info.run_id, status=status)


def train_model(config_path: Path, feature_root: Path, model_id: str,
                fold_id: str, output: Path) -> dict[str, Any]:
    started = monotonic()
    config = load_config(config_path)
    require(model_id in MATRIX, "MODEL_ID")
    folds = {row["id"]: row for row in config["folds"]}
    require(fold_id in folds, "FOLD_ID")
    receipt = read_json(feature_root / "features.json")
    require(receipt["parent_inputs_sha256"] == config["inputs_sha256"], "FEATURE_INPUTS")
    feature_set, algorithm = MATRIX[model_id]
    for name in (feature_set + ".parquet", "labels.parquet"):
        require(file_hash(feature_root / name) == receipt["files"][name], "FEATURE_BYTES")
    factors = pd.read_parquet(feature_root / (feature_set + ".parquet"))
    labels = pd.read_parquet(feature_root / "labels.parquet")
    views, spec = fold_views(factors, labels, folds[fold_id])
    require(import_module("qlib").__version__ == "0.9.7", "QLIB_VERSION")
    output.mkdir(parents=True, exist_ok=False)
    write_once(output / "attempt.json", {"model_id": model_id, "fold": folds[fold_id],
                                         "config_id": config["config_id"],
                                         "started_at": datetime.now(UTC).isoformat()})
    inference, training, norm = processor_registry.native_datasets(views, spec)
    adapter = components.model(algorithm).adapter
    model = adapter.create()
    history: dict[str, Any] = {}
    fitting = monotonic()
    with training_recorder(output) as recorder_info:
        adapter.fit(model, training, history)
    fit_seconds = monotonic() - fitting
    scores = pd.concat([adapter.predict(model, inference, name).rename("score")
                        for name in ("train", "valid", "test")]).sort_index()
    require(scores.index.equals(views["score_index"])
            and np.isfinite(scores.to_numpy()).all(), "PREDICTION_GRID")
    model_root = output / "model"
    model_root.mkdir()
    exported = adapter.export(model, norm, model_root)
    if algorithm == "lightgbm":
        # The inherited text exporter uses platform newlines. LightGBM's native
        # text parser requires LF for the offsets stored inside tree sections.
        path = model_root / "model.txt"
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    processor = processor_registry.write_state_receipt(norm, model_root, spec,
                                                       views["fit_index_sha256"])
    restored = adapter.load(model_root, len(spec["factor_ids"]))
    restored_inference, _, _ = processor_registry.native_datasets(views, spec, restored=model_root)
    replay = pd.concat([adapter.predict(restored, restored_inference, name).rename("score")
                        for name in ("train", "valid", "test")]).sort_index()
    require(replay.index.equals(scores.index)
            and np.array_equal(replay.to_numpy(), scores.to_numpy()), "SAFE_RESTORE_MISMATCH")
    scores.to_frame().to_parquet(output / "predictions.parquet")
    fit_index = views["fit_frame"].index
    fit_endpoints = views["label_endpoints"].reindex(fit_index)
    body = {"schema_version": SCHEMA, "model_id": model_id, "feature_set_id": feature_set,
            "algorithm": algorithm, "config_id": config["config_id"], "fold": folds[fold_id],
            "feature_preparation_id": receipt["feature_preparation_id"],
            "recorder": recorder_info,
            "model_runtime": {name: import_module(name).__version__
                              for name in ("qlib", "numpy", "pandas", "sklearn", "lightgbm")},
            "configuration": config["matrix"][model_id]["configuration"],
            "label": config["label"], "processor_recipe_id": processor_registry.RANK,
            "feature_order": spec["factor_ids"], "processor_id": processor["receipt_id"],
            "model_export": exported, "model_fit_count": 1, "configuration_count": 1,
            "fit_rows": len(fit_index), "fit_index_sha256": views["fit_index_sha256"],
            "last_fit_signal_session": str(fit_index.get_level_values("datetime").max().date()),
            "last_fit_label_endpoint": str(fit_endpoints.max().date()),
            "prediction_rows": len(scores), "fit_seconds": fit_seconds,
            "elapsed_seconds": monotonic() - started, "safe_restore_predictions_match": True,
            "predictions_sha256": file_hash(output / "predictions.parquet"),
            "feature_missing": missing_summary(factors.reindex(views["score_index"])),
            "feature_values_sha256": frame_pin(factors),
            "live_trading_enabled": False, "online_auto_retraining": False,
            "all_history_previously_observed": True,
            "historical_input_arrival_clocks": "UNKNOWN",
            "source_sha256": config["source_sha256"]}
    result = {**body, "training_id": digest(body)}
    write_once(output / "result.json", result)
    return result


def signal_diagnostics(scores: pd.Series, labels: pd.DataFrame,
                       segments: dict[str, list[str]],
                       calendar: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select heads before inspecting future labels. Preserve missing head labels."""
    require(scores.index.is_unique and scores.index.names == ["datetime", "instrument"]
            and np.isfinite(scores.to_numpy()).all(), "DIAGNOSTIC_SCORE_GRID")
    frame = labels.reindex(scores.index).copy()
    frame["score"] = scores
    rows, stability = [], []
    offsets = {day: i for i, day in enumerate(calendar)}
    for segment, (start, end) in segments.items():
        previous: pd.DataFrame | None = None
        previous_day: str | None = None
        scoped = frame.loc[(frame.index.get_level_values("datetime") >= start)
                           & (frame.index.get_level_values("datetime") <= end)]
        for timestamp, group in scoped.groupby(level="datetime", sort=True):
            day = str(timestamp.date())
            group = group.droplevel("datetime").sort_index()
            ranked = group.sort_values("score", ascending=False, kind="stable")
            endpoint = pd.to_datetime(group["label_endpoint"])
            mature = endpoint.notna() & (endpoint > timestamp) & (endpoint <= pd.Timestamp(end))
            evaluated = group["raw_label"].where(mature)
            finite = evaluated.notna() & np.isfinite(evaluated)
            ic = group.loc[finite, "score"].rank().corr(evaluated.loc[finite].rank())
            for topn in (5, 10, 20):
                head = ranked.head(topn).index
                measured = evaluated.reindex(head)
                count = int(measured.notna().sum())
                rows.append({"segment": segment, "date": day, "topn": topn,
                             "score_rows": len(group), "rank_ic_pairs": int(finite.sum()),
                             "rank_ic": None if pd.isna(ic) else float(ic),
                             "head_selected": len(head), "head_mature_labels": count,
                             "head_missing_labels": len(head) - count,
                             "head_mean_gross_h5": None if not count else float(measured.mean()),
                             "head_positive_fraction": None if not count else
                             float((measured.dropna() > 0).mean()),
                             "evaluation_asof": end})
                if previous is not None and offsets[day] == offsets[previous_day] + 1:
                    old_head = previous.sort_values("score", ascending=False,
                                                   kind="stable").head(topn).index
                    shared = len(set(head) & set(old_head))
                    stability.append({"segment": segment, "date": day, "topn": topn,
                                      "prior_date": previous_day, "retained": shared,
                                      "retained_fraction": shared / len(head)
                                      if len(head) else None})
            previous, previous_day = group, day
    return pd.DataFrame(rows), pd.DataFrame(stability)


def diagnose(config_path: Path, feature_root: Path, run_roots: list[Path],
             output: Path) -> dict[str, Any]:
    config = load_config(config_path)
    require(bool(run_roots), "NO_DIAGNOSTIC_RUNS")
    feature_receipt = read_json(feature_root / "features.json")
    require(file_hash(feature_root / "labels.parquet")
            == feature_receipt["files"]["labels.parquet"],
            "DIAGNOSTIC_LABEL_BYTES")
    labels = pd.read_parquet(feature_root / "labels.parquet")
    common = None
    loaded = []
    for root in run_roots:
        result = read_json(root / "result.json")
        require(result["config_id"] == config["config_id"]
                and file_hash(root / "predictions.parquet") == result["predictions_sha256"],
                "DIAGNOSTIC_RUN_BINDING")
        scores = pd.read_parquet(root / "predictions.parquet")["score"]
        require(not loaded or result["fold"] == loaded[0][0]["fold"],
                "DIAGNOSE_ONE_COMMON_FOLD_AT_A_TIME")
        common = scores.index if common is None else common.intersection(scores.index)
        loaded.append((result, scores))
    require(common is not None and len(common) > 0, "EMPTY_COMMON_DIAGNOSTIC_GRID")
    output.mkdir(parents=True, exist_ok=False)
    all_daily, all_stability, summaries = [], [], []
    for result, scores in loaded:
        daily, stability = signal_diagnostics(scores.reindex(common), labels,
                                               result["fold"]["segments"],
                                               feature_receipt["calendar"])
        for table in (daily, stability):
            table["model_id"] = result["model_id"]
            table["fold_id"] = result["fold"]["id"]
        all_daily.append(daily)
        all_stability.append(stability)
        for (segment, topn), group in daily.groupby(["segment", "topn"]):
            summaries.append({"model_id": result["model_id"], "fold_id": result["fold"]["id"],
                              "segment": segment, "topn": int(topn), "sessions": len(group),
                              "mean_daily_rank_ic": group["rank_ic"].mean(),
                              "mean_head_gross_h5": group["head_mean_gross_h5"].mean(),
                              "head_mature_labels": int(group["head_mature_labels"].sum()),
                              "head_missing_labels": int(group["head_missing_labels"].sum()),
                              "own_score_rows": len(scores), "common_score_rows": len(common),
                              "outside_common_rows": len(scores) - len(common)})
    pd.concat(all_daily, ignore_index=True).to_csv(output / "daily.csv", index=False)
    pd.concat(all_stability, ignore_index=True).to_csv(output / "stability.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    body = {"schema_version": SCHEMA, "config_id": config["config_id"],
            "common_score_rows": len(common),
            "common_score_index_sha256": library_models._index_hash(common),
            "label_definition": config["label"],
            "label_transform": processor_registry.descriptor(processor_registry.RANK),
            "metric_scope": "GROSS_PRICE_WINDOW_WITH_SEGMENT_MATURITY_PURGE",
            "historical_available_at": None, "historical_input_clock_verified": False,
            "executable_coverage": "CAUSAL_PARENT_SCORE_ELIGIBILITY_ONLY_FILLS_REQUIRE_PORTFOLIO",
            "runs": [row[0]["training_id"] for row in loaded], "live_trading_enabled": False}
    write_once(output / "result.json", body)
    return body


def print_result(value: dict[str, Any]) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False), flush=True)
