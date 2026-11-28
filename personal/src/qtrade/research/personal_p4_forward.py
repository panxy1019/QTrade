"""Fixed M4/Q4 Alpha158 inference over already materialized daily observations.

Reuse audit. Qlib owns Alpha158 expressions, float32 provider evaluation,
ZScoreNorm/Fillna and LightGBM text restoration. The P3 daily bundle supplies
causal candidate flags and the original normalization anchor. The existing
forward publisher owns real-clock admission and append-only publication. The
existing Qlib Exchange/Account and RAW/FIFO adapter own downstream execution
and fees for these research-only scores.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from qtrade.research import personal_forward_signals as forward
from qtrade.research.personal_source_observations import (
    clock_now,
    digest,
    publish_once,
    read_pinned,
    require,
    safe_path,
)

POLICY_ID = "P4_M4_S1_MA60"
TRAINING_ID = "3fccd2d8d41f565e2500b93a4901f0dff1fe133d1c0c0ae6e79790adb103e1a4"
MODEL_SHA256 = "53b1cdc01349747b7fe6e628d46ffa7e1b22c160a37db1da777a0ecd2ceff93c"
FEATURE_VERSION = "f7c43dbb7c904a607d21b450c76f0c328f8c627487c0aed4e0e18d54fc3f9932"
MODEL_FILES = ("model.txt", "processor-state.npz", "processor-recipe.json")
FEATURE_COLUMNS = (
    "date", "instrument", "open", "high", "low", "close",
    "hfq_open", "hfq_high", "hfq_low", "hfq_close", "volume", "amount",
    "raw_valid", "adjustment_valid", "buy_eligible", "sell_eligible",
    "candidate", "score_eligible",
)


def _runtime() -> dict[str, str]:
    return {name: import_module(name).__version__
            for name in ("qlib", "numpy", "pandas", "sklearn", "lightgbm")}


def _pin(path: Path) -> str:
    path = safe_path(path)
    require(path.is_file(), "P4_INPUT_FILE")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _definition() -> dict[str, Any]:
    from qtrade.research.qlib_core import features

    value = features.descriptor("alpha158")
    require(value["feature_version"] == FEATURE_VERSION, "P4_ALPHA158_DEFINITION")
    return value


def model_contract(result_path: Path, feature_definition_path: Path) -> dict[str, Any]:
    """Pin the approved saved model and its original feature/processor contracts."""
    result_path = safe_path(result_path)
    root = result_path.parent / "model"
    metadata, result_pin = read_pinned(result_path)
    model = {
        "model_id": "M4-2026Q4",
        "root": str(root),
        "algorithm": "lightgbm",
        "feature_set_id": "alpha158",
        "training_id": TRAINING_ID,
        "last_fit_label_endpoint": "2026-06-30",
        "result_path": str(result_path),
        "result_sha256": result_pin,
        "feature_definition": {
            "path": str(safe_path(feature_definition_path)),
            "sha256": _pin(feature_definition_path),
        },
        "files": {name: _pin(root / name) for name in MODEL_FILES},
    }
    _validate_model(model)
    require(metadata["training_id"] == TRAINING_ID, "P4_FROZEN_TRAINING")
    return model


def _validate_model(model: dict[str, Any]) -> dict[str, Any]:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    require(
        model["model_id"] == "M4-2026Q4"
        and model["algorithm"] == "lightgbm"
        and model["feature_set_id"] == "alpha158"
        and model["training_id"] == TRAINING_ID
        and model["last_fit_label_endpoint"] == "2026-06-30"
        and set(model["files"]) == set(MODEL_FILES)
        and model["files"]["model.txt"] == MODEL_SHA256,
        "P4_FROZEN_MODEL_IDENTITY",
    )
    root = safe_path(Path(model["root"]))
    for name in MODEL_FILES:
        forward._file_pin(root / name, model["files"][name])
    result, _ = read_pinned(Path(model["result_path"]), model["result_sha256"])
    require(
        result["training_id"] == TRAINING_ID
        == digest({key: value for key, value in result.items() if key != "training_id"})
        and result["model_id"] == "M4"
        and result["algorithm"] == "lightgbm"
        and result["feature_set_id"] == "alpha158"
        and result["fold"]["id"] == "2026Q4"
        and result["fold"]["segments"]["train"] == ["2024-01-02", "2026-06-30"]
        and result["fold"]["segments"]["valid"] == ["2026-07-01", "2026-09-30"]
        and result["last_fit_signal_session"] == "2026-06-22"
        and result["last_fit_label_endpoint"] == "2026-06-30"
        and result["processor_recipe_id"] == "zscore_train_cs_rank_label_v1"
        and result["safe_restore_predictions_match"] is True
        and result["live_trading_enabled"] is False
        and result["online_auto_retraining"] is False,
        "P4_FROZEN_TRAINING",
    )
    definition = model["feature_definition"]
    saved, _ = read_pinned(Path(definition["path"]), definition["sha256"])
    require(saved["alpha158"]["definition"] == _definition(), "P4_SAVED_FEATURE_DEFINITION")
    from qtrade.research.qlib_core import processor_registry

    receipt = processor_registry.state_receipt(
        root,
        {"processor_recipe_id": result["processor_recipe_id"],
         "factor_ids": result["feature_order"]},
        result["fit_index_sha256"],
    )
    require(
        receipt["receipt_id"] == result["processor_id"]
        and result["feature_order"] == saved["alpha158"]["definition"]["factor_ids"],
        "P4_PROCESSOR_FEATURE_BINDING",
    )
    return result


def prepare_bundle_features(
    bundle: dict[str, Any], day: str, output: Path
) -> dict[str, Any]:
    """Read an existing P3 bundle without collecting data or changing its provider.

    Only feature columns and causal flags are read from history. Original provider
    fields are checked against the same quote normalization, then copied to a new
    provider where the validated alpha_vwap field can be added create-only.
    """
    import numpy as np
    import pandas as pd

    from qtrade.research.combinatorial_data import normalize_quotes
    from qtrade.research.qlib_core import features

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    now = clock_now()
    require(
        forward.session_time(day, 15) <= forward.timestamp(bundle["observed_at"]) <= now,
        "P4_BUNDLE_AVAILABILITY_CLOCK",
    )
    days = bundle["history_sessions"]
    require(bool(days) and days == sorted(set(days)) and days[-1] == day,
            "P4_CAUSAL_HISTORY_CALENDAR")
    source = safe_path(Path(bundle["feature_provider"]))
    output = safe_path(output)
    require(
        not output.exists() and not output.is_relative_to(source)
        and not source.is_relative_to(output), "P4_FEATURE_OUTPUT_NEW_DISJOINT",
    )
    files = bundle["history_files"]
    require(bool(files) and set(files) == set(bundle["last_rows"]), "P4_BUNDLE_MEMBERS")
    definition = _definition()
    codes = sorted(code.replace(".", "").upper() for code in files)
    require(len(set(codes)) == len(codes), "P4_UNIQUE_MEMBERS")
    output.mkdir(parents=True)
    provider = output / "feature-provider"
    used = {}
    for name in ("calendars/day.txt", "calendars/day_future.txt", "instruments/all.txt"):
        path = safe_path(source / name)
        pin = _pin(path)
        target = provider / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        forward._file_pin(target, pin)
        used[str(path)] = pin
    require((provider / "calendars/day.txt").read_text().splitlines() == days,
            "P4_PROVIDER_OBSERVED_CALENDAR")
    reports, candidates = [], []
    for vendor, history_path in sorted(files.items()):
        code = vendor.replace(".", "").upper()
        history_path = safe_path(Path(history_path))
        history_pin = _pin(history_path)
        daily = pd.read_parquet(history_path, columns=list(FEATURE_COLUMNS))
        require(
            daily["date"].tolist() == sorted(set(daily["date"]))
            and set(daily["date"]) <= set(days)
            and daily["date"].iloc[-1] == day
            and set(daily["instrument"]) == {vendor}, "P4_CAUSAL_HISTORY_GRID",
        )
        last = bundle["last_rows"][vendor]
        observed = daily.iloc[-1]
        require(
            last["date"] == day and last["instrument"] == vendor
            and all(bool(observed[field]) == (last.get(field) is True)
                    for field in ("candidate", "raw_valid", "adjustment_valid", "score_eligible"))
            and (pd.isna(observed["close"]) and pd.isna(last.get("close"))
                 or observed["close"] == last.get("close")), "P4_LAST_ROW_BINDING",
        )
        aligned = daily.set_index("date").reindex(days).rename_axis("date").reset_index()
        aligned["instrument"] = vendor
        quotes = normalize_quotes(aligned, days)
        for field in definition["required_fields"]:
            if field == "alpha_vwap":
                continue
            path = safe_path(source / "features" / code.lower() / (field + ".day.bin"))
            pin = _pin(path)
            expected = np.r_[np.float32(0), quotes["$" + field].to_numpy(dtype="float32")]
            require(pin == hashlib.sha256(expected.astype("<f4").tobytes()).hexdigest(),
                    "P4_PROVIDER_HISTORY_PARITY")
            target = provider / "features" / code.lower() / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            forward._file_pin(target, pin)
            used[str(path)] = pin
        reports.append(features.write_alpha_vwap(provider, code, aligned, days))
        clean = all(last.get(field) is True
                    for field in ("candidate", "raw_valid", "adjustment_valid", "score_eligible"))
        candidates.append({
            "instrument": code, "vendor_instrument": vendor,
            "state": "ELIGIBLE" if clean else "UNKNOWN", "session": day,
            "raw_close": last.get("close") if last.get("raw_valid") is True else None,
            "available_at": bundle["observed_at"],
            "reasons": [] if clean else last.get("exclusion_reasons", []),
            "historical_system_availability_proved": False,
        })
        forward._file_pin(history_path, history_pin)
        used[str(history_path)] = history_pin
    import_module("qlib").init(
        provider_uri=str(provider), region="cn", kernels=1,
        expression_cache=None, dataset_cache=None, joblib_backend="sequential",
    )
    index = pd.MultiIndex.from_product(
        [[pd.Timestamp(day)], codes], names=["datetime", "instrument"]
    )
    frame = features.evaluate(provider, codes, index, definition)
    require(not np.isinf(frame.to_numpy()).any(), "P4_FINITE_OR_MISSING_FEATURES")
    frame.to_parquet(output / "features.parquet")
    publish_once(output / "candidates.json", candidates)
    for path, pin in used.items():
        forward._file_pin(Path(path), pin)
    body = {
        "schema_version": "qtrade.personal-p4-forward-feature-preparation.v1",
        "observed_at": clock_now().isoformat(), "source_available_at": bundle["observed_at"],
        "source_data_pin": bundle["manifest_pin"], "session": day, "rows": len(frame),
        "feature_set_id": "alpha158", "feature_order": definition["factor_ids"],
        "feature_definition": definition, "nonfinite_to_missing": frame.attrs.get(
            "nonfinite_to_missing", 0),
        "vwap_source_checks": reports, "used_inputs": used,
        "files": {name: _pin(output / name) for name in ("features.parquet", "candidates.json")},
        "model_fit_count": 0, "processor_fit_count": 0, "future_label_rows_read": 0,
        "live_trading_enabled": False, "online_auto_retraining": False,
    }
    return publish_once(output / "preparation.json", {**body, "preparation_id": digest(body)})


def prepare_forward_features(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Reuse accepted-source preparation for an independent command-line request."""
    import pandas as pd

    output = safe_path(output)
    require(not output.exists(), "P4_FEATURE_OUTPUT_NEW_DISJOINT")
    prepared = forward.prepare_forward_features(request, output / "native-preparation")
    original, _ = read_pinned(Path(request["data_root"]) / "contract.json",
                              request["contract_sha256"])
    candidates, _ = read_pinned(output / "native-preparation/candidates.json")
    files = {row["vendor_instrument"]:
             str(Path(request["data_root"]) / "daily" / (row["vendor_instrument"] + ".parquet"))
             for row in candidates}
    last = {code: pd.read_parquet(path, columns=list(FEATURE_COLUMNS)).iloc[-1].to_dict()
            for code, path in files.items()}
    # Convert NumPy scalar flags to the JSON bool values supplied by P3 daily.
    for row in last.values():
        for field in ("candidate", "raw_valid", "adjustment_valid", "score_eligible"):
            row[field] = bool(row[field])
    bundle = {
        "feature_provider": str(output / "native-preparation/feature-provider"),
        "history_files": files, "history_sessions": original["sessions"],
        "last_rows": last, "manifest_pin": prepared["source_data_pin"],
        "observed_at": prepared["observed_at"],
    }
    result = prepare_bundle_features(bundle, request["session"], output / "alpha158")
    # Keep the accepted-source lifecycle qualification, including initial listings.
    shutil.copyfile(output / "alpha158/features.parquet", output / "features.parquet")
    forward._file_pin(output / "features.parquet", result["files"]["features.parquet"])
    publish_once(output / "candidates.json", candidates)
    body = {**result, "native_preparation_id": prepared["preparation_id"],
            "files": {**result["files"], "candidates.json": _pin(output / "candidates.json")},
            "feature_path": str(output / "features.parquet"),
            "candidate_path": str(output / "candidates.json")}
    body.pop("preparation_id")
    return publish_once(output / "preparation.json", {**body, "preparation_id": digest(body)})


def predict_frozen(
    request: dict[str, Any], candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Apply the saved native processor and LightGBM text model without fitting."""
    import numpy as np
    import pandas as pd

    from qtrade.research import library_models
    from qtrade.research.qlib_core import components

    metadata = _validate_model(request["model"])
    require(tuple(sys.version_info[:2]) == (3, 11), "P4_PYTHON311_REQUIRED")
    runtime = _runtime()
    require(all(runtime[name] == metadata["model_runtime"][name]
                for name in ("qlib", "numpy", "pandas", "lightgbm")),
            "P4_FROZEN_NUMERIC_RUNTIME")
    close = request["source"]["last_expected_close"]
    require(close >= "2026-10-08", "P4_MODEL_NOT_YET_EFFECTIVE")
    feature = request["features"]
    require(feature["source_data_pin"] == request["source"]["data_pin"], "P4_FEATURE_SOURCE")
    forward._file_pin(Path(feature["path"]), feature["sha256"])
    frame = pd.read_parquet(feature["path"]).astype("float64")
    require(
        frame.index.names == ["datetime", "instrument"] and frame.index.is_unique
        and frame.columns.tolist() == metadata["feature_order"]
        and set(frame.index.get_level_values("datetime")) == {pd.Timestamp(close)}
        and set(frame.index.get_level_values("instrument")) == {r["instrument"] for r in candidates}
        and not np.isinf(frame.to_numpy()).any(), "P4_FEATURE_GRID",
    )
    for row in candidates:
        require(row.get("session", close) == close, "P4_CANDIDATE_SESSION")
        require(forward.session_time(close, 15)
                <= forward.timestamp(row.get("available_at", request["source"]["ready_at"]))
                <= clock_now(), "P4_CANDIDATE_CLOCK")
    root = Path(request["model"]["root"])
    state = library_models._arrays(root / "processor-state.npz", {"mean", "scale", "ignore"})
    require(
        all(value.shape == (158,) for value in state.values())
        and state["ignore"].dtype == bool
        and np.isfinite(state["mean"]).all() and np.isfinite(state["scale"]).all()
        and (state["scale"][~state["ignore"]] > 0).all(), "P4_PROCESSOR_STATE",
    )
    processors = import_module("qlib.data.dataset.processor")
    normalizer = processors.ZScoreNorm(
        fields_group="feature", fit_start_time="2024-01-02", fit_end_time="2026-06-30"
    )
    normalizer.mean_train, normalizer.std_train, normalizer.ignore = (
        state["mean"], state["scale"], state["ignore"]
    )
    normalizer.cols = pd.MultiIndex.from_product([["feature"], frame.columns])
    transformed = normalizer(pd.concat({"feature": frame.copy()}, axis=1))
    transformed = processors.Fillna(fields_group="feature", fill_value=0)(transformed)["feature"]
    require(np.isfinite(transformed.to_numpy()).all(), "P4_TRANSFORMED_FINITE")

    class FrameDataset:
        def prepare(self, *args: Any, **kwargs: Any) -> Any:
            return transformed

    adapter = components.model("lightgbm").adapter
    model = adapter.load(root, 158)
    require(model.model.num_feature() == 158, "P4_MODEL_FEATURE_DIMENSIONS")
    scores = adapter.predict(model, FrameDataset(), "forward")
    require(scores.index.equals(frame.index) and np.isfinite(scores.to_numpy()).all(),
            "P4_SCORE_GRID")
    _validate_model(request["model"])
    forward._file_pin(Path(feature["path"]), feature["sha256"])
    return [{**row, "score": float(scores.loc[(pd.Timestamp(close), row["instrument"])])}
            for row in candidates]


def archive_forward(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Publish through the original source-clock, retry and immutable-key guards."""
    request = {**request, "model": {**request["model"], "inference_runtime": _runtime()}}
    return forward.archive_forward(
        request, output, predictor=predict_frozen, policy_id=POLICY_ID, feature_set_id="alpha158"
    )
