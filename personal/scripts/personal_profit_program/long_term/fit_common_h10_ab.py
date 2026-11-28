"""Fit one frozen H5/H10 offline research arm from common mature keys."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from prepare_common_h10_ab import P3_FEATURES_SHA256, pin, pinned


def predict_scores(adapter, model, inference, first_prior_close):
    validation = adapter.predict(model, inference, "valid")
    prior = validation.loc[validation.index.get_level_values("datetime") == first_prior_close]
    return pd.concat([prior, adapter.predict(model, inference, "test")]).rename("score").sort_index()


def fit_arm(feature_root, common_root, common_pin, fold_id, arm, destination):
    import qlib
    from qtrade.research import library_models
    from qtrade.research.combinatorial_execution import prepare_views
    from qtrade.research.personal.contract import digest
    from qtrade.research.personal_p3_training import training_recorder
    from qtrade.research.qlib_core import components, processor_registry

    if os.environ.get("LIVE_TRADING_ENABLED", "false").lower() != "false" or qlib.__version__ != "0.9.7":
        raise ValueError("The offline Qlib 0.9.7 research runtime is required")
    destination = destination.resolve()
    common = json.loads(pinned(common_root / "common-folds.json", common_pin).read_bytes())
    if (common["schema_version"] != "qtrade.personal-h10-common-folds.v1"
            or common["scope"] != "ARCHIVED_OBSERVED_HISTORY_ONLY"
            or common["inputs_sha256"]["features_receipt"] != P3_FEATURES_SHA256
            or common["lightgbm_parameters"] != library_models.configuration("lightgbm")["parameters"]):
        raise ValueError("The frozen label study inputs or inherited M4 parameters differ")
    fold = next((row for row in common["folds"] if row["id"] == fold_id), None)
    if fold is None:
        raise ValueError(f"Unknown frozen fold: {fold_id}")
    coverage = next(row for row in common["coverage"] if row["id"] == fold_id)
    train_coverage = coverage["segments"]["train"]
    segment_ranges = fold["segments"]
    first_prior_close = pd.Timestamp(coverage["first_prior_close_signal_session"])
    minimum = min(start for start, _ in segment_ranges.values())
    maximum = max(end for _, end in segment_ranges.values())
    filters = [("datetime", ">=", pd.Timestamp(minimum)), ("datetime", "<=", pd.Timestamp(maximum))]
    factors = pd.read_parquet(pinned(feature_root / "alpha158.parquet", common["alpha158_sha256"]),
                              filters=filters)
    column = arm + "_label"
    labels = pd.read_parquet(pinned(common_root / "joint-labels.parquet", common["joint_labels_sha256"]),
                             columns=[column, "joint_endpoint"], filters=filters)
    eligibility = pd.Series(True, index=factors.index)
    spec = {"factor_ids": factors.columns.tolist(), "segments": segment_ranges,
            "processor_recipe_id": processor_registry.RANK if arm == "h5" else processor_registry.DEFAULT}
    bundle = {"factors": factors, "labels": labels[column], "label_endpoints": labels["joint_endpoint"],
              "score_eligible": eligibility, "train_eligible": labels[column].notna()}
    views = prepare_views(bundle, spec)
    if (views["fit_index_sha256"] != train_coverage["common_mature_index_sha256"]
            or len(views["fit_frame"]) != train_coverage["common_mature_rows"]):
        raise ValueError("Native learning mask differs from the frozen common rows")
    del factors, labels, bundle

    destination.mkdir(exist_ok=False)
    started = monotonic()
    source_pins = {"driver": pin(Path(__file__))}
    source_pins.update({
        name: pin(Path(module.__file__))
        for name, module in (("native_models", library_models), ("processors", processor_registry))
    })
    identity = {
        "schema_version": "qtrade.personal-h10-paired-offline-fit.v1",
        "arm": arm,
        "model_id": "H5_MATCHED" if arm == "h5" else "H10_ECONOMIC",
        "fold": fold,
        "scope": common["scope"],
        "common_receipt_sha256": common_pin,
        "alpha158_sha256": common["alpha158_sha256"],
        "joint_labels_sha256": common["joint_labels_sha256"],
        "fit_index_sha256": views["fit_index_sha256"],
        "fit_rows": len(views["fit_frame"]),
        "last_fit_label_endpoint": str(views["label_endpoints"].loc[views["fit_frame"].index].max().date()),
        "processor_recipe_id": spec["processor_recipe_id"],
        "source_sha256": source_pins,
        "lightgbm_parameters": common["lightgbm_parameters"],
        "label_units": "H5_GROSS_HFQ_RETURN_RANK" if arm == "h5" else "RAW_NET_CNY_PER_2500_CNY",
        "live_trading_enabled": False,
        "online_auto_retraining": False,
    }
    write(destination / "attempt.json", identity)

    inference, training, normalizer = processor_registry.native_datasets(views, spec)
    adapter = components.model("lightgbm").adapter
    model = adapter.create()
    fit_start = monotonic()
    with training_recorder(destination) as recorder:
        adapter.fit(model, training, {})
    fit_seconds = monotonic() - fit_start
    scores = predict_scores(adapter, model, inference, first_prior_close)
    test_first, test_last = map(pd.Timestamp, fold["segments"]["test"])
    score_index = views["score_index"]
    score_days = score_index.get_level_values("datetime")
    expected = score_index[((score_days >= test_first) & (score_days <= test_last)) | (score_days == first_prior_close)]
    if not scores.index.equals(expected) or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Native predictions must cover the entire frozen scoring window")
    model_root = destination / "model"
    model_root.mkdir()
    adapter.export(model, normalizer, model_root)
    model_file = model_root / "model.txt"
    model_text = model_file.read_bytes()
    if b"\r\n" in model_text:
        model_file.write_bytes(model_text.replace(b"\r\n", b"\n"))
    processor = processor_registry.write_state_receipt(normalizer, model_root, spec, identity["fit_index_sha256"])
    del inference, training, model

    restored = adapter.load(model_root, len(spec["factor_ids"]))
    restored_inference, _, _ = processor_registry.native_datasets(views, spec, restored=model_root)
    replay = predict_scores(adapter, restored, restored_inference, first_prior_close)
    if not replay.index.equals(scores.index) or not np.array_equal(replay.to_numpy(), scores.to_numpy()):
        raise ValueError("The exported model does not reproduce the native scores")
    prediction = destination / "predictions.parquet"
    scores.to_frame().to_parquet(prediction)
    result = {
        **identity, "recorder": recorder, "model_fit_count": 1, "fit_seconds": fit_seconds,
        "prediction_rows": len(scores),
        "score_index_sha256": library_models._index_hash(scores.index),
        "predictions_sha256": pin(prediction), "model_sha256": pin(model_file),
        "feature_order": spec["factor_ids"], "processor_receipt_id": processor["receipt_id"],
        "features_normalized_on_joint_train_only": True, "safe_restore_predictions_match": True,
        "validation_in_fit": False, "elapsed_seconds": monotonic() - started,
        "historical_pit_certified": False,
        "first_prior_close_signal_session": str(first_prior_close.date()),
    }
    result["training_id"] = digest(result)
    write(destination / "result.json", result)
    return result


def write(path, value):
    with path.open("x", encoding="utf8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "common", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--common-sha256", required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--arm", choices=("h5", "h10"), required=True)
    args = parser.parse_args()
    result = fit_arm(args.features, args.common, args.common_sha256, args.fold, args.arm, args.output)
    print(json.dumps({"arm": result["arm"], "fit_count": result["model_fit_count"], "fit_rows": result["fit_rows"],
                      "prediction_rows": result["prediction_rows"], "predictions_sha256": result["predictions_sha256"]}))


if __name__ == "__main__":
    main()
