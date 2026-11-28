"""Score the admitted 2026Q4 H10 model from the paired M4 Alpha158 input."""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory


POLICY_ID = "H10_ECONOMIC_S1_MA60"
SCOPE = "ARCHIVED_OBSERVED_HISTORY_ONLY"
FOLD = "2026Q4"
COMMON_SHA256 = "0f1328ce3ec422d81920f66942c50a6ba90af8d742c59e6b7a6d0e299a0e89e2"
LABEL_SHA256 = "cba7fb7d98972595658e2ef3dccf6c670f9bf3fc61a23f4cfd780637415af26d"
FIT_DRIVER_SHA256 = "e855cb80dd04f1944fbe8323bbed52f947c04f2f0e29a5b1de2cc496069086ea"
LABEL_CONTRACT = {
    "id": "raw_next_open_10session_net_2500_v1",
    "units": "RAW_NET_CNY_PER_2500_CNY",
    "formula": "(RAW_EXIT_CREDIT_AFTER_FEES - RAW_ENTRY_DEBIT_WITH_FEES + OBSERVED_NET_CASH_ENTITLEMENTS) / 2500",
    "reference_slot_cny": 2500,
    "lot_shares": 100,
    "horizon_sessions": 10,
    "entry_offset_sessions": 1,
    "endpoint_offset_sessions": 11,
    "proven_entry_denial": "CASH_ZERO",
    "unknown_or_unsettled": "NULL_WITH_REASON",
    "historical_label_sha256": LABEL_SHA256,
}


def bind_model(admission_path, admission_pin, assembly_path, common_path, fit_path, feature_definition):
    """Follow the accepted historical path to one previously restored model."""
    from assemble_h10_native_pair import ARMS, FIRST, FOLDS, LAST, normalizer_fingerprint
    from audit_h10_native_pair import historical_gate
    from validate_forward_pair import seal
    from qtrade.research import library_models
    from qtrade.research import personal_p4_forward as p4
    from qtrade.research.personal_source_observations import digest, read_pinned, require, safe_path
    from qtrade.research.qlib_core import processor_registry

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    admission, _ = read_pinned(admission_path, seal(admission_pin))
    require(admission.get("schema_version") == "qtrade.personal-h10-historical-economics.v1"
            and admission.get("state") == "HISTORICAL_PASS_PRESSURE_MEASURED_PENDING_FORWARD"
            and admission.get("scope") == SCOPE and admission.get("sessions") == 440
            and admission.get("reasons") == []
            and all(admission.get(name) is False for name in (
                "historical_pit_certified", "live_trading_enabled", "forward_admitted")),
            "H10_HISTORICAL_PASS_REQUIRED")
    assembly, _ = read_pinned(assembly_path, seal(admission["assembly_sha256"]))
    common, _ = read_pinned(common_path, COMMON_SHA256)
    sessions = assembly["execution_sessions"]
    fps = assembly["common_fit_fingerprints"]
    require(assembly["state"] == "READY_NATIVE_REQUESTS" and assembly["scope"] == SCOPE
            and len(sessions) == 440 and sessions == sorted(set(sessions))
            and (sessions[0], sessions[-1]) == (FIRST, LAST)
            and assembly["paired_existing_model_fit_count"] == 16
            and assembly["common_folds_sha256"] == COMMON_SHA256
            and tuple(row["fold_id"] for row in fps) == FOLDS
            and all(assembly[key] is False for key in ("live_trading_enabled", "online_auto_retraining")),
            "H10_FROZEN_HISTORICAL_ASSEMBLY")
    lanes = admission["lanes"]
    pressure = admission["pressure"]
    references = {"h5": assembly["arms"]["h5"], "matched_m4": assembly["matched_m4"],
                  "archived_m4": assembly["reference_m4"]}
    require(all(lanes[role]["request_sha256"] == ref["request_sha256"]
                for role, ref in {**references, "h10": assembly["arms"]["h10"]}.items())
            and not historical_gate(lanes["h10"]["summary"],
                                    {role: lanes[role]["summary"] for role in references})
            and pressure["slippage_bps_per_side"] == 10
            and all(pressure["lanes"][role]["request_sha256"]
                    == assembly["pressure_requests"][role]["request_sha256"]
                    for role in ("h10", "matched_m4")), "H10_NATIVE_ECONOMICS_BINDING")

    latest = fps[-1]
    fit, fit_pin = read_pinned(fit_path, seal(latest["fit_result_sha256"]["h10"]))
    fold = common["folds"][-1]
    train = common["coverage"][-1]["segments"]["train"]
    definition, _ = read_pinned(Path(feature_definition["path"]), feature_definition["sha256"])
    factor_ids = p4._definition()["factor_ids"]
    require(definition["alpha158"]["definition"] == p4._definition()
            and feature_definition["sha256"] == common["inputs_sha256"]["features_receipt"]
            and fit["feature_order"] == assembly["feature_order"] == factor_ids
            and fit["source_sha256"] == {
                "driver": FIT_DRIVER_SHA256,
                "native_models": p4._pin(Path(library_models.__file__)),
                "processors": p4._pin(Path(processor_registry.__file__)),
            }, "H10_FROZEN_FEATURE_AND_FIT_SOURCE")
    require(fit["schema_version"] == "qtrade.personal-h10-paired-offline-fit.v1"
            and fit["arm"] == "h10" and (fit["model_id"], fit["processor_recipe_id"], fit["label_units"])
            == ARMS["h10"] == ("H10_ECONOMIC", processor_registry.DEFAULT, LABEL_CONTRACT["units"])
            and fit["training_id"] == admission["candidate_training_id"] == latest["training_ids"]["h10"]
            == digest({key: val for key, val in fit.items() if key != "training_id"})
            and fit["fold"] == fold and fold["id"] == latest["fold_id"] == FOLD
            and fit["first_prior_close_signal_session"] == common["coverage"][-1]["first_prior_close_signal_session"]
            and fit["scope"] == SCOPE and fit["common_receipt_sha256"] == COMMON_SHA256
            and fit["alpha158_sha256"] == common["alpha158_sha256"]
            and fit["joint_labels_sha256"] == common["joint_labels_sha256"]
            and common["inputs_sha256"]["h10_labels"] == LABEL_SHA256
            and fit["lightgbm_parameters"] == common["lightgbm_parameters"]
            == library_models.configuration("lightgbm")["parameters"]
            and fit["fit_rows"] == latest["fit_rows"] == train["common_mature_rows"] > 0
            and fit["fit_index_sha256"] == latest["fit_index_sha256"] == train["common_mature_index_sha256"]
            and fold["segments"]["train"][0] < fit["last_fit_label_endpoint"]
            == latest["last_fit_label_endpoint"] <= fold["segments"]["train"][1]
            and type(fit["model_fit_count"]) is int and fit["model_fit_count"] == 1
            and all(fit[key] is True for key in ("safe_restore_predictions_match",
                                                "features_normalized_on_joint_train_only"))
            and all(fit[key] is False for key in ("validation_in_fit", "historical_pit_certified",
                                                 "live_trading_enabled", "online_auto_retraining")),
            "H10_FROZEN_LATEST_FIT_IDENTITY")

    root = safe_path(fit_path).parent / "model"
    files = {name: p4._pin(root / name) for name in p4.MODEL_FILES}
    processor = processor_registry.state_receipt(
        root, {"processor_recipe_id": fit["processor_recipe_id"], "factor_ids": factor_ids}, fit["fit_index_sha256"]
    )
    require(files["model.txt"] == fit["model_sha256"]
            and files["processor-state.npz"] == processor["state_sha256"]
            and processor["receipt_id"] == fit["processor_receipt_id"]
            and normalizer_fingerprint(root.parent, fit, digest) == latest["normalizer_arrays_sha256"],
            "H10_FROZEN_MODEL_BYTES")
    model = {"model_id": "H10_ECONOMIC-" + FOLD, "algorithm": "lightgbm", "feature_set_id": "alpha158",
             "training_id": fit["training_id"], "last_fit_label_endpoint": fit["last_fit_label_endpoint"],
             "result_path": str(safe_path(fit_path)), "result_sha256": fit_pin, "root": str(root), "files": files,
             "feature_definition": feature_definition, "historical_economics_sha256": admission_pin,
             "assembly_sha256": admission["assembly_sha256"], "common_folds_sha256": COMMON_SHA256,
             "label_contract_sha256": digest(LABEL_CONTRACT), "inference_runtime": p4._runtime()}
    return model, fit


def predict_saved(request, candidates, fit, expected_runtime):
    """Use the P4 numerical path with the admitted model and train interval."""
    import numpy as np
    import pandas as pd
    from qtrade.research import library_models, personal_forward_signals as forward, personal_p4_forward as p4
    from qtrade.research.personal_source_observations import clock_now, require
    from qtrade.research.qlib_core import components

    runtime = p4._runtime()
    require(sys.version_info[:2] == (3, 11) and runtime["qlib"] == "0.9.7"
            and all(runtime[name] == expected_runtime[name] for name in ("qlib", "numpy", "pandas", "lightgbm")),
            "H10_FROZEN_NUMERIC_RUNTIME")
    close = request["source"]["last_expected_close"]
    feature = request["features"]
    require(feature["source_data_pin"] == request["source"]["data_pin"], "H10_FEATURE_SOURCE")
    path = Path(feature["path"])
    forward._file_pin(path, feature["sha256"])
    frame = pd.read_parquet(path).astype("float64")
    root = Path(request["model"]["root"])
    files = request["model"]["files"]
    require(frame.index.names == ["datetime", "instrument"] and frame.index.is_unique
            and frame.columns.tolist() == fit["feature_order"] and len(frame.columns) == 158
            and set(frame.index.get_level_values("datetime")) == {pd.Timestamp(close)}
            and set(frame.index.get_level_values("instrument")) == {row["instrument"] for row in candidates}
            and not np.isinf(frame.to_numpy()).any(), "H10_FEATURE_GRID")
    for row in candidates:
        require(row["session"] == close and forward.session_time(close, 15)
                <= forward.timestamp(row["available_at"]) <= clock_now(), "H10_CANDIDATE_CLOCK")
    for name in p4.MODEL_FILES:
        forward._file_pin(root / name, files[name])
    state = library_models._arrays(root / "processor-state.npz", {"mean", "scale", "ignore"})
    require(all(values.shape == (158,) and np.isfinite(values).all() for values in state.values())
            and state["ignore"].dtype == bool and (state["scale"][~state["ignore"]] > 0).all(),
            "H10_PROCESSOR_STATE")
    processors = import_module("qlib.data.dataset.processor")
    start, end = fit["fold"]["segments"]["train"]
    normalizer = processors.ZScoreNorm(fields_group="feature", fit_start_time=start, fit_end_time=end)
    normalizer.mean_train, normalizer.std_train, normalizer.ignore = state["mean"], state["scale"], state["ignore"]
    normalizer.cols = pd.MultiIndex.from_product([["feature"], frame.columns])
    transformed = normalizer(pd.concat({"feature": frame}, axis=1))
    transformed = processors.Fillna(fields_group="feature", fill_value=0)(transformed)["feature"]
    require(np.isfinite(transformed.to_numpy()).all(), "H10_TRANSFORMED_FINITE")

    class FrameDataset:
        def prepare(self, *args, **kwargs):
            return transformed

    adapter = components.model("lightgbm").adapter
    model = adapter.load(root, 158)
    require(model.model.num_feature() == 158, "H10_MODEL_FEATURE_DIMENSIONS")
    scores = adapter.predict(model, FrameDataset(), "forward")
    require(scores.index.equals(frame.index) and np.isfinite(scores.to_numpy()).all(), "H10_SCORE_GRID")
    forward._file_pin(path, feature["sha256"])
    for name in p4.MODEL_FILES:
        forward._file_pin(root / name, files[name])
    return [{**row, "score": float(scores.loc[(pd.Timestamp(close), row["instrument"])])} for row in candidates]


def _require_real_baseline(baseline):
    from qtrade.research.personal_source_observations import require

    risk = baseline.get("risk_observation")
    original = baseline.get("paired_baseline_source")
    require(baseline.get("evidence_kind") == "REAL" and isinstance(risk, dict)
            and {"signal_session", "available_at", "sha256", "source_path", "evidence_id"} <= risk.keys()
            and isinstance(original, dict) and {"path", "sha256"} <= original.keys(),
            "H10_REAL_PAIRED_BASELINE_AND_PINNED_RISK_REQUIRED")


def load_actual_risk(root, expected_sha256):
    from validate_forward_pair import seal
    from qtrade.research.personal.regulatory_risk import RegulatoryEvidence
    from qtrade.research.personal_source_observations import require, safe_path

    evidence = RegulatoryEvidence(safe_path(root), seal(expected_sha256))
    require(evidence.material_kind == "MANUALLY_REVIEWED_ACTUAL_ORIGINALS", "H10_ACTUAL_REGULATORY_EVIDENCE_REQUIRED")
    return evidence


def _qualify_baseline(baseline, sessions):
    from forward_pair_seal import validate_signal
    from qtrade.research import personal_forward_signals as forward, personal_p4_forward as p4
    from qtrade.research.personal_source_observations import clock_now, digest, read_pinned, require

    _require_real_baseline(baseline)
    close, execution = baseline["source"]["last_expected_close"], baseline["effective_session"]
    offset = sessions.index(execution)
    require(offset >= 60 and sessions[offset - 1] == close and execution > "2026-10-29"
            and baseline["key"]["policy_id"] == p4.POLICY_ID and baseline["feature_set_id"] == "alpha158",
            "H10_SHARED_M4_ALPHA158_SESSION")
    context = validate_signal(baseline, close, execution, sessions[offset - 60:offset], "REAL")
    now = clock_now()
    require(forward.session_time(close, 15) <= context["risk_available_at"]
            <= context["decision_available_at"] <= now,
            "H10_SHARED_BASELINE_OR_RISK_CLOCK")
    original = baseline["paired_baseline_source"]
    native, _ = read_pinned(Path(original["path"]), original["sha256"])
    enrichment = {"content_hash", "decision_available_at", "evidence_kind", "risk_observation", "paired_baseline_source"}
    risk = baseline["risk_observation"]
    evidence_path = Path(risk["source_path"])
    evidence = load_actual_risk(evidence_path.parent, risk["sha256"])
    require(native["content_hash"] == digest({k: v for k, v in native.items() if k != "content_hash"})
            and all(native.get(name) is None for name in ("evidence_kind", "risk_observation", "paired_baseline_source"))
            and {k: v for k, v in native.items() if k not in enrichment}
            == {k: v for k, v in baseline.items() if k not in enrichment}
            and evidence_path == evidence.path and risk["evidence_id"] == evidence.identity
            and all(max(forward.timestamp(row.index_observed_at), forward.timestamp(row.notice_observed_at))
                    <= context["risk_available_at"] for row in evidence.publications.entries.values()),
            "H10_SHARED_ORIGINAL_M4_AND_ACTUAL_RISK_BINDING")
    require(all(baseline["source"]["used_inputs"].get(path) == pin
                for path, pin in baseline["market_filter_observation"]["used_inputs"].items()),
            "H10_SHARED_MARKET_INPUT_PINS")
    features = baseline["feature_input"]
    manifest, _ = read_pinned(Path(baseline["source"]["data_root"]) / "manifest.json", context["data_pin"])
    prepared, _ = read_pinned(Path(features["path"]).parent / "preparation.json")
    bound_files = prepared["files"]
    require(manifest["schema_version"] == "qtrade.personal-p3-forward-raw-inputs.v1"
            and manifest["sessions"][-1] == close and manifest["live_trading_enabled"] is False
            and manifest["observed_at"] == prepared["source_available_at"]
            and prepared["schema_version"] == "qtrade.personal-p4-forward-feature-preparation.v1"
            and prepared["preparation_id"] == digest({k: v for k, v in prepared.items() if k != "preparation_id"})
            and prepared["session"] == close and prepared["source_data_pin"] == context["data_pin"]
            and prepared["feature_definition"] == p4._definition()
            and bound_files["features.parquet"] == features["sha256"]
            and bound_files["candidates.json"] == baseline["candidate_input"]["sha256"]
            and forward.session_time(close, 15) <= forward.timestamp(prepared["source_available_at"])
            <= context["ready_at"] and forward.timestamp(prepared["observed_at"])
            <= forward.timestamp(baseline["generated_at"])
            and all(prepared[field] == 0 for field in ("model_fit_count", "processor_fit_count", "future_label_rows_read"))
            and all(baseline["source"]["used_inputs"].get(path) == pin for path, pin in prepared["used_inputs"].items()),
            "H10_SHARED_P4_PREPARATION")
    baseline_fit = p4._validate_model(baseline["model"])
    return context, baseline_fit["model_runtime"]


def _pending_label(sessions, close, execution):
    from qtrade.research.personal_source_observations import digest

    offset = sessions.index(close) + LABEL_CONTRACT["endpoint_offset_sessions"]
    return {**LABEL_CONTRACT, "label_version": digest(LABEL_CONTRACT), "entry_session": execution,
            "endpoint_session": sessions[offset] if offset < len(sessions) else None,
            "state": "WAITING_MATURITY", "values": None}


def _candidate_document(native, baseline, sessions, available_at):
    from qtrade.research.personal_source_observations import digest

    body = {**native, "evidence_kind": baseline["evidence_kind"], "decision_available_at": available_at,
            "processor_recipe_id": "zscore_train_v1",
            "market_filter_observation": baseline["market_filter_observation"],
            "risk_observation": baseline["risk_observation"],
            "label": _pending_label(sessions, baseline["source"]["last_expected_close"], baseline["effective_session"])}
    body.pop("content_hash")
    return {**body, "content_hash": digest(body)}


def score(args):
    from forward_pair_seal import validate_signal
    from validate_forward_pair import seal
    from qtrade.research import personal_forward_signals as forward
    from qtrade.research.personal_source_observations import clock_now, digest, publish_once, read_pinned, require, safe_path

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    baseline, _ = read_pinned(args.baseline, seal(args.baseline_sha256))
    _require_real_baseline(baseline)
    calendar = baseline["calendar_input"]
    sessions = forward.calendar_sessions(read_pinned(Path(calendar["path"]), calendar["sha256"])[0])
    context, expected_runtime = _qualify_baseline(baseline, sessions)
    model, fit = bind_model(args.admission, args.admission_sha256, args.assembly, args.common,
                            args.fit_result, baseline["model"]["feature_definition"])
    execution = baseline["effective_session"]
    source = baseline["source"]
    close = source["last_expected_close"]
    request = {"schema_version": forward.SCHEMA, "policy_id": POLICY_ID, "decision_session": execution,
               "model": model, "features": baseline["feature_input"], "candidates": baseline["candidate_input"],
               "calendar": calendar, "source": source, "paired_baseline_sha256": args.baseline_sha256}
    key = {"model_id": model["model_id"], "data_pin": source["data_pin"],
           "decision_session": execution, "policy_id": POLICY_ID}
    output = safe_path(args.output)
    protected = (args.repo, args.study_scripts, args.fit_result.parent, Path(source["data_root"]),
                 Path(request["features"]["path"]).parent, Path(request["candidates"]["path"]).parent)
    require(not any(output.is_relative_to(path.resolve()) for path in protected), "H10_OUTPUT_MUST_BE_ISOLATED")
    target = output / "signals" / (digest(key) + ".json")
    binding = digest(request)
    deadline = forward.session_time(execution, 9, 15)
    offset = sessions.index(execution)

    def validate_candidate(record):
        qualified = validate_signal(record, close, execution, sessions[offset - 60:offset], "REAL")
        require(record["key"] == key and record["request_binding"] == binding
                and record["model"] == model and record["label"] == _pending_label(sessions, close, execution)
                and record["source"] == source and record["feature_input"] == request["features"]
                and record["calendar_input"] == calendar and record["candidate_input"] == request["candidates"]
                and qualified["eligibility_sha256"] == context["eligibility_sha256"]
                and qualified["candidate_input_sha256"] == context["candidate_input_sha256"]
                and qualified["market_sha256"] == context["market_sha256"]
                and qualified["risk_context_sha256"] == context["risk_context_sha256"]
                and qualified["risk_available_at"] <= qualified["decision_available_at"] < deadline,
                "H10_JOINT_SIGNAL_BINDING_OR_CLOCK")
        return record

    if target.exists():
        return validate_candidate(read_pinned(target)[0]), target
    require(clock_now() < deadline, "H10_JOINT_SEAL_DEADLINE")
    output.mkdir(parents=True, exist_ok=True)
    # The native publisher hardcodes an H5 label. Keep its causal/rank output
    # private until the H10 label and the paired observations have been bound.
    with TemporaryDirectory(prefix=".native-stage-", dir=output) as scratch:
        native = forward.archive_forward(
            request, Path(scratch), predictor=lambda req, rows: predict_saved(req, rows, fit, expected_runtime),
            policy_id=POLICY_ID, feature_set_id="alpha158",
        )
    if native["state"] != "READY":
        return native, None
    read_pinned(args.baseline, args.baseline_sha256)
    record = validate_candidate(_candidate_document(native, baseline, sessions, clock_now().isoformat()))
    return validate_candidate(publish_once(target, record)), target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "study-scripts", "admission", "assembly", "common", "fit-result", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("admission", "baseline"):
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.repo.resolve() / "src"), str(args.study_scripts.resolve()),
                    str(args.study_scripts.resolve() / "forward")]
    try:
        record, target = score(args)
    except (OSError, KeyError, TypeError, ValueError, IndexError, ArithmeticError, ImportError) as error:
        parser.exit(2, str(error) + "\n")
    if target is None:
        parser.exit(2, json.dumps(record) + "\n")
    print(json.dumps({"state": record["state"], "path": str(target), "content_hash": record["content_hash"],
                      "training_id": record["model"]["training_id"], "model_fit_count": record["model_fit_count"],
                      "predictions": len(record["predictions"])}))


if __name__ == "__main__":
    main()
