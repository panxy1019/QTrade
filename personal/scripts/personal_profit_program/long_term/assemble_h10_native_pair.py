"""Assemble isolated P3 requests for H5, H10 and the unchanged M4 scores."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from hashlib import file_digest, sha256 as byte_sha256
from pathlib import Path


FIRST = "2025-01-02"
LAST = "2026-10-29"
FOLDS = tuple(f"{year}Q{quarter}" for year in (2025, 2026) for quarter in range(1, 5))
ARMS = {
    "h5": ("H5_MATCHED", "zscore_train_cs_rank_label_v1", "H5_GROSS_HFQ_RETURN_RANK"),
    "h10": ("H10_ECONOMIC", "zscore_train_v1", "RAW_NET_CNY_PER_2500_CNY"),
}
CHANGED_REQUEST_FIELDS = {"model_id", "prediction_path", "prediction_sha256", "corporate_actions"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(byte_sha256(raw).hexdigest() == expected, f"INPUT_PIN_MISMATCH:{path}")
    return json.loads(raw.decode("utf-8-sig"))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")


def read_index(path, expected):
    import numpy as np
    import pandas as pd

    require(sha256(path) == expected, f"PREDICTION_PIN_MISMATCH:{path}")
    scores = pd.read_parquet(path, columns=["score"])
    index = scores.index
    require(isinstance(index, pd.MultiIndex) and index.names == ["datetime", "instrument"]
            and index.is_unique and index.is_monotonic_increasing and len(index) > 0
            and np.isfinite(scores["score"].to_numpy()).all(), f"INVALID_SCORE_GRID:{path}")
    return index


def check_actions(base, expanded, expanded_sha):
    original = read_json(Path(base["root"]) / "corporate-actions.json", base["sha256"])
    new = read_json(expanded / "corporate-actions.json", expanded_sha)
    for field, key in (("events", "event_id"), ("references", "reference_id")):
        original_by_id = {row[key]: row for row in original[field]}
        expanded_by_id = {row[key]: row for row in new[field]}
        require(len(original[field]) == len(original_by_id) == 47
                and len(new[field]) == len(expanded_by_id) == 49
                and all(expanded_by_id.get(identity) == row for identity, row in original_by_id.items()),
                f"ACTION_EXPANSION_MUST_RETAIN_47_AND_ADD_2:{field}")
    return {"root": str(expanded), "sha256": expanded_sha}


def normalizer_fingerprint(root, fit, digest):
    import numpy as np
    from qtrade.research.library_models import _arrays

    processor = read_json(root / "model" / "processor-recipe.json")
    require(processor["receipt_id"] == fit["processor_receipt_id"]
            == digest({key: val for key, val in processor.items() if key != "receipt_id"})
            and processor["fit_index_sha256"] == fit["fit_index_sha256"]
            and processor["feature_order"] == fit["feature_order"]
            and processor["recipe"]["id"] == fit["processor_recipe_id"], f"PROCESSOR_RECEIPT_BINDING:{root}")
    path = root / "model" / "processor-state.npz"
    require(path.stat().st_size <= 65536 and sha256(path) == processor["state_sha256"],
            f"PROCESSOR_STATE_PIN:{root}")
    checksum = byte_sha256()
    arrays = _arrays(path, {"mean", "scale", "ignore"})
    for name in ("mean", "scale", "ignore"):
        values = arrays[name]
        require(values.shape == (158,) and np.isfinite(values).all()
                and (name != "ignore" or values.dtype == np.bool_), f"PROCESSOR_STATE_VALUES:{root}:{name}")
        checksum.update(values.dtype.str.encode("ascii") + b":" + values.tobytes())
    return checksum.hexdigest()


def paired_models(common, common_pin, calendar, first_pair, remaining, digest):
    paths = {arm: [] for arm in ARMS}
    paired_receipts = []
    feature_order, source_pins = None, None
    require(tuple(fold["id"] for fold in common["folds"]) == FOLDS
            and tuple(row["id"] for row in common["coverage"]) == FOLDS, "ORIGINAL_EIGHT_FOLDS_REQUIRED")
    for fold, coverage in zip(common["folds"], common["coverage"], strict=True):
        fold_id = fold["id"]
        train = coverage["segments"]["train"]
        fold_open = calendar.index(fold["segments"]["test"][0])
        require(fold_open > 0 and calendar[fold_open - 1] == coverage["first_prior_close_signal_session"],
                f"FOLD_PRIOR_CLOSE:{fold_id}")
        records, normalizers, fit_pins = {}, {}, {}
        for arm, (model_id, recipe, units) in ARMS.items():
            root = first_pair / arm if fold_id == FOLDS[0] else remaining / f"{fold_id}-{arm}"
            result_path = root / "result.json"
            fit = read_json(result_path)
            require(fit["schema_version"] == "qtrade.personal-h10-paired-offline-fit.v1"
                    and fit["training_id"] == digest({k: v for k, v in fit.items() if k != "training_id"})
                    and (fit["arm"], fit["model_id"], fit["processor_recipe_id"], fit["label_units"])
                    == (arm, model_id, recipe, units)
                    and fit["fold"] == fold and fit["common_receipt_sha256"] == common_pin
                    and all(fit[name] == common[name] for name in ("scope", "alpha158_sha256",
                                                                   "joint_labels_sha256", "lightgbm_parameters"))
                    and fit["fit_index_sha256"] == train["common_mature_index_sha256"]
                    and fit["fit_rows"] == train["common_mature_rows"] > 0
                    and fit["first_prior_close_signal_session"] == calendar[fold_open - 1]
                    and fold["segments"]["train"][0] < fit["last_fit_label_endpoint"] <= fold["segments"]["train"][1]
                    and type(fit["model_fit_count"]) is int and fit["model_fit_count"] == 1
                    and math.isfinite(fit["fit_seconds"]) and fit["fit_seconds"] >= 0
                    and all(fit[name] is True for name in ("safe_restore_predictions_match",
                                                          "features_normalized_on_joint_train_only"))
                    and all(fit[name] is False for name in ("live_trading_enabled", "online_auto_retraining",
                                                           "validation_in_fit", "historical_pit_certified")),
                    f"FROZEN_FIT_BINDING:{fold_id}:{arm}")
            if feature_order is None:
                feature_order, source_pins = fit["feature_order"], fit["source_sha256"]
            require(len(feature_order) == len(set(feature_order)) == 158
                    and fit["feature_order"] == feature_order and fit["source_sha256"] == source_pins,
                    f"FEATURE_ORDER_OR_MODEL_SOURCE_MISMATCH:{fold_id}:{arm}")
            fit_pins[arm] = sha256(result_path)
            normalizers[arm] = normalizer_fingerprint(root, fit, digest)
            records[arm] = fit
            paths[arm].append(str(root))
        require(normalizers["h5"] == normalizers["h10"]
                and all(records["h5"][field] == records["h10"][field]
                        for field in ("last_fit_label_endpoint", "score_index_sha256", "prediction_rows")),
                f"PAIRED_FIT_FINGERPRINT_OR_SCORE_GRID_MISMATCH:{fold_id}")
        paired_receipts.append({"fold_id": fold_id, "fit_rows": train["common_mature_rows"],
                                "fit_index_sha256": train["common_mature_index_sha256"],
                                "last_fit_label_endpoint": records["h5"]["last_fit_label_endpoint"],
                                "normalizer_arrays_sha256": normalizers["h5"], "fit_result_sha256": fit_pins,
                                "training_ids": {role: record["training_id"] for role, record in records.items()}})
    return paths, paired_receipts, feature_order


def assemble(source, common_path, common_sha, first_pair, remaining, base_path, action_root, action_sha, output):
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE_REQUIRED")
    source, output = source.resolve(), output.resolve()
    base_path, common_path = base_path.resolve(), common_path.resolve()
    first_pair, remaining, action_root = first_pair.resolve(), remaining.resolve(), action_root.resolve()
    require((source / "scripts" / "run_personal_p3_stages.py").is_file(), "P3_SOURCE_ROOT_REQUIRED")
    sys.path[:0] = [str(source / "src"), str(source)]
    from qtrade.research.personal.contract import digest
    from qtrade.research.library_models import _index_hash
    from scripts import run_personal_p3_stages as controller

    require(Path(controller.__file__).resolve() == source / "scripts" / "run_personal_p3_stages.py",
            "P3_MERGE_SOURCE_PATH_MISMATCH")
    common = read_json(common_path, common_sha)
    require(common["schema_version"] == "qtrade.personal-h10-common-folds.v1"
            and common["scope"] == "ARCHIVED_OBSERVED_HISTORY_ONLY"
            and common["live_trading_enabled"] is False and common["actual_fit_count"] == 0,
            "FROZEN_COMMON_FOLDS_REQUIRED")
    base = read_json(base_path)
    require(base["model_id"] == "M4" and base["policy_ids"] == ["S1"]
            and base["market_filter"] is True and base["unknown_bucket_cap"] == "0.50"
            and type(base.get("extra_slippage_bps_per_side", 0)) is int
            and base.get("extra_slippage_bps_per_side", 0) == 0, "ORIGINAL_M4_S1_MA60_REQUEST_REQUIRED")
    preparation_path = Path(base["preparation_root"]).resolve() / "market-preparation.json"
    market_path = Path(base["market_closes_path"]).resolve()
    reference = Path(base["prediction_path"]).resolve()
    inputs = (source, common_path.parent, base_path.parent, first_pair, remaining, action_root,
              preparation_path.parent, market_path.parent, reference.parent,
              Path(base["corporate_actions"]["root"]).resolve(), Path(base["readiness_path"]).resolve())
    require(not output.exists() and all(not output.is_relative_to(path) and not path.is_relative_to(output)
                                        for path in inputs), "FRESH_DISJOINT_OUTPUT_REQUIRED")
    prep = read_json(preparation_path, base["preparation_sha256"])
    require(sha256(market_path) == base["market_closes_sha256"], "ORIGINAL_MA60_SOURCE_PIN")
    calendar = prep["calendar"]
    require(calendar == sorted(set(calendar)) and FIRST in calendar and LAST in calendar,
            "ORIGINAL_MARKET_CALENDAR_REQUIRED")
    first_offset, last_offset = calendar.index(FIRST), calendar.index(LAST)
    sessions = base["execution_sessions"]
    require(first_offset > 0 and len(sessions) == 440 and sessions == calendar[first_offset:last_offset + 1]
            and calendar[first_offset - 1] == "2024-12-31", "ORIGINAL_440_EXECUTION_SESSIONS_REQUIRED")
    reference_index = read_index(reference, base["prediction_sha256"])
    reference_days = [day.date().isoformat() for day in reference_index.get_level_values("datetime").unique()]
    require(reference_days == calendar[first_offset - 1:last_offset], "ORIGINAL_M4_SCORE_CALENDAR")
    expanded = check_actions(base["corporate_actions"], action_root, action_sha)
    paths, fit_receipts, feature_order = paired_models(common, common_sha, calendar, first_pair, remaining, digest)

    output.mkdir(exist_ok=False)
    requests, merged = {}, {}
    for arm, (model_id, _, _) in ARMS.items():
        lane = output / f"merged-{arm}"
        result = controller.merge_quarterly_predictions({"model_id": model_id, "calendar": calendar,
                                                        "execution_sessions": sessions, "fold_roots": paths[arm]}, lane)
        require(result["state"] == "COMPLETED" and result["model_fit_count"] == len(FOLDS), f"P3_MERGE_FAILED:{arm}")
        receipt = read_json(lane / "result.json")
        score_path = lane / "predictions.parquet"
        require(read_index(score_path, receipt["predictions_sha256"]).equals(reference_index),
                f"MERGED_SCORE_KEYS_MUST_EQUAL_ARCHIVED_M4:{arm}")
        requests[arm] = {**base, "model_id": model_id, "prediction_path": str(score_path),
                         "prediction_sha256": receipt["predictions_sha256"], "corporate_actions": expanded}
        merged[arm] = {"merge_id": receipt["merge_id"], "predictions_sha256": receipt["predictions_sha256"],
                       "p3_merge_result_sha256": sha256(lane / "result.json")}
    for arm, request in requests.items():
        require({key for key in base if base[key] != request[key]} <= CHANGED_REQUEST_FIELDS,
                f"UNEXPECTED_NATIVE_REQUEST_DIFFERENCE:{arm}")
        path = output / f"request-{arm}.json"
        write_json(path, request)
        merged[arm].update(request_path=str(path), request_sha256=sha256(path))
    matched_reference = output / "request-m4-matched.json"
    matched_request = {**base, "corporate_actions": expanded}
    write_json(matched_reference, matched_request)
    pressure = {}
    for name, request in (("h10", requests["h10"]), ("matched_m4", matched_request)):
        target = output / f"request-stress-{name.replace('_', '-')}.json"
        write_json(target, {**request, "extra_slippage_bps_per_side": 5})
        pressure[name] = {"request_path": str(target), "request_sha256": sha256(target)}
    result = {
        "state": "READY_NATIVE_REQUESTS", "scope": common["scope"],
        "execution_sessions": sessions, "first_execution_session": FIRST, "last_execution_session": LAST,
        "first_signal_session": reference_days[0], "last_signal_session": reference_days[-1],
        "score_rows_per_arm": len(reference_index), "common_score_index_sha256": _index_hash(reference_index),
        "common_folds_sha256": common_sha, "paired_existing_model_fit_count": len(FOLDS) * len(ARMS),
        "common_fit_fingerprints": fit_receipts, "feature_order": feature_order,
        "p3_merge_source_sha256": sha256(Path(controller.__file__)),
        "economic_terms_sha256": digest({key: value for key, value in base.items() if key not in CHANGED_REQUEST_FIELDS}),
        "shared_preparation_economics_sha256": digest(prep["proposal"]["economics"]),
        "corporate_actions": {**expanded, "event_count": 49, "original_event_count": 47},
        "reference_m4": {"request_path": str(base_path), "request_sha256": sha256(base_path),
                         "prediction_sha256": base["prediction_sha256"], "corporate_actions": base["corporate_actions"]},
        "matched_m4": {"request_path": str(matched_reference), "request_sha256": sha256(matched_reference),
                       "prediction_sha256": base["prediction_sha256"]},
        "pressure_requests": pressure,
        "arms": merged, "new_model_fit_count": 0, "native_replay_count": 0,
        "live_trading_enabled": False, "online_auto_retraining": False,
    }
    write_json(output / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "common", "first-pair", "remaining", "base-request", "actions-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--common-sha256", required=True)
    parser.add_argument("--actions-sha256", required=True)
    args = parser.parse_args()
    result = assemble(args.source, args.common, args.common_sha256, args.first_pair, args.remaining,
                      args.base_request, args.actions_root, args.actions_sha256, args.output)
    print(json.dumps({key: result[key] for key in ("state", "score_rows_per_arm", "common_score_index_sha256",
                                                   "new_model_fit_count", "native_replay_count")}, sort_keys=True))


if __name__ == "__main__":
    main()
