"""Seal common H5/H10 learning keys on the eight original historical folds."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd


P3_FEATURES_SHA256 = "80d15faec5359940b0993accac894bdb4b95f587b2f7265a5b95e4bed37ba292"
P3_FOLDS_SHA256 = "15d2ea96dcb462988e735104714b9f50ff48a64226c6f803e06c0f5b6d08667c"
SEGMENTS = ("train", "valid", "test")


def pin(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def pinned(path, expected):
    if pin(path) != expected:
        raise ValueError(f"Pinned input differs: {path}")
    return path


def label_column(data, name, calendar):
    values = data["raw_label"].astype("float64")
    end = pd.to_datetime(data["label_endpoint"])
    day = data.index.get_level_values("datetime")
    available = values.notna()
    if (not np.isfinite(values[available]).all()
            or not end[available].isin(calendar).all()
            or not (end[available] > day[available]).all()):
        raise ValueError(f"{name} includes a label with an invalid value or maturity")
    return values, end.where(available)


def joint_labels(h5, h10, calendar):
    index = h5.index
    if (not index.equals(h10.index) or not index.is_unique or not index.is_monotonic_increasing
            or index.names != ["datetime", "instrument"]
            or not index.get_level_values("datetime").isin(calendar).all()):
        raise ValueError("Both label sets must preserve the original scoring grid")
    h5_values, h5_end = label_column(h5, "H5", calendar)
    h10_values, h10_end = label_column(h10, "H10", calendar)
    both = h5_values.notna() & h10_values.notna()
    documented_day = (
        pd.to_datetime(h10["label_available_at"], utc=True)
        .dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()
    )
    effective_h10_end = h10_end.where(~(documented_day > h10_end), documented_day)
    endpoint = pd.Series(np.maximum(h5_end.to_numpy(), effective_h10_end.to_numpy()), index=index).where(both)
    return pd.DataFrame({
        "h5_label": h5_values.where(both),
        "h10_label": h10_values.where(both),
        "h5_endpoint": h5_end,
        "h10_endpoint": h10_end,
        "h10_effective_endpoint": effective_h10_end,
        "joint_endpoint": endpoint,
    })


def fold_coverage(labels, status, fold, index_hash):
    days = labels.index.get_level_values("datetime")
    coverage = {}
    for name in SEGMENTS:
        first, last = map(pd.Timestamp, fold["segments"][name])
        selected = (days >= first) & (days <= last)
        part = labels.loc[selected]
        mature = part["joint_endpoint"].notna() & (part["joint_endpoint"] <= last)
        keys = part.index[mature]
        if part.empty or len(keys) == 0:
            raise ValueError(f"No common mature keys in {fold['id']} {name}")
        coverage[name] = {
            "first_signal_session": str(first.date()),
            "last_signal_session": str(last.date()),
            "score_rows": len(part),
            "h5_mature_rows": int((part["h5_endpoint"] <= last).sum()),
            "h10_mature_rows": int((part["h10_effective_endpoint"] <= last).sum()),
            "common_mature_rows": len(keys),
            "common_mature_signal_sessions": int(keys.get_level_values("datetime").nunique()),
            "common_mature_index_sha256": index_hash(keys),
            "h10_states": {str(k): int(v) for k, v in status.loc[selected].value_counts(sort=False).items()},
        }
    return {"id": fold["id"], "segments": coverage}


def prepare(feature_root, h10_path, h10_sha, folds_path, destination):
    from qtrade.research.library_models import _index_hash
    from qtrade.research.personal_p3_training import validate_folds

    feature_receipt_path = pinned(feature_root / "features.json", P3_FEATURES_SHA256)
    feature_receipt = json.loads(feature_receipt_path.read_bytes())
    calendar = pd.DatetimeIndex(feature_receipt["calendar"])
    h5_path = pinned(feature_root / "labels.parquet", feature_receipt["files"]["labels.parquet"])
    h5 = pd.read_parquet(h5_path, columns=["raw_label", "label_endpoint"])
    h10 = pd.read_parquet(pinned(h10_path, h10_sha),
                         columns=["raw_label", "label_endpoint", "label_available_at", "state"])
    if (len(h5) != feature_receipt["common_score_rows"]
            or _index_hash(h5.index) != feature_receipt["score_index_sha256"]):
        raise ValueError("The archived scoring keys differ")
    if h10["state"].isna().any():
        raise ValueError("Each original key requires an explicit label outcome state")
    labels = joint_labels(h5, h10, calendar)
    config = json.loads(pinned(folds_path, P3_FOLDS_SHA256).read_bytes())
    folds = validate_folds(config["folds"])
    coverage = [fold_coverage(labels, h10["state"], fold, _index_hash) for fold in folds]
    for fold, receipt in zip(folds, coverage, strict=True):
        first_execution = calendar.get_loc(pd.Timestamp(fold["segments"]["test"][0]))
        if not first_execution or calendar[first_execution - 1] != pd.Timestamp(fold["segments"]["valid"][1]):
            raise ValueError(f"Prior-close score is outside the original validation tail: {fold['id']}")
        receipt["first_prior_close_signal_session"] = str(calendar[first_execution - 1].date())
    destination.mkdir(exist_ok=False)
    output = destination / "joint-labels.parquet"
    labels.to_parquet(output)
    result = {
        "schema_version": "qtrade.personal-h10-common-folds.v1",
        "scope": "ARCHIVED_OBSERVED_HISTORY_ONLY",
        "historical_pit_certified": False,
        "live_trading_enabled": False,
        "actual_fit_count": 0,
        "online_auto_retraining": False,
        "cohort": "SAME_SCORE_GRID_AND_JOINTLY_MATURE_LEARNING_KEYS",
        "original_scoring_index_sha256": feature_receipt["score_index_sha256"],
        "score_rows": len(h5),
        "alpha158_sha256": feature_receipt["files"]["alpha158.parquet"],
        "lightgbm_parameters": config["matrix"]["M4"]["configuration"]["parameters"],
        "inputs_sha256": {"h5_labels": feature_receipt["files"]["labels.parquet"], "h10_labels": h10_sha,
                          "features_receipt": P3_FEATURES_SHA256, "historical_folds": P3_FOLDS_SHA256},
        "folds": folds,
        "coverage": coverage,
        "joint_labels_sha256": pin(output),
    }
    with (destination / "common-folds.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "h10", "folds", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--h10-sha256", required=True)
    args = parser.parse_args()
    result = prepare(args.features, args.h10, args.h10_sha256, args.folds, args.output)
    print(json.dumps({"score_rows": result["score_rows"], "folds": len(result["folds"]),
                      "joint_labels_sha256": result["joint_labels_sha256"]}))


if __name__ == "__main__":
    main()
