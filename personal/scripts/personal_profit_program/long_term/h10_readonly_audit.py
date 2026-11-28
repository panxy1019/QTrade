"""Check archived M4 input identity, calendar boundaries and daily rank invariance."""

import argparse
import csv
from decimal import Decimal
from hashlib import file_digest
from itertools import combinations, groupby
import json
from pathlib import Path


INPUT_PINS = {
    "feature_receipt": "80d15faec5359940b0993accac894bdb4b95f587b2f7265a5b95e4bed37ba292",
    "quarterly_config": "15d2ea96dcb462988e735104714b9f50ff48a64226c6f803e06c0f5b6d08667c",
    "q4_fit": "928c8e7daea88ca58c9b1af1b30b21186dc718acdbf316ccda02f863b3aa9c31",
    "native_request": "7dd4f728f84ee94b58ec9d772af64ce1c6f28982f08057ab494c02ccb2b28788",
    "native_contract": "f074072944621b94eb83a28af76755562ba4bbf8083eb63bb3f34aa8e110b1a0",
    "review_candidates": "13b76f21e39c04eed654ebd23987da489ca39a1e007b756b1ef4fd97630a6348",
}


def pin(path, name, provenance):
    with path.open("rb") as stream:
        observed = file_digest(stream, "sha256").hexdigest()
    if observed != INPUT_PINS[name]:
        raise ValueError(f"Altered pinned source {path}")
    provenance[path.as_posix()] = observed
    return path


def clock_bounds(calendar, start, end):
    bound = calendar.index(end)
    result = {"start": start, "end": end}
    for name, offset in (("h5", 6), ("h10", 11), ("retry_through_max_holding", 21)):
        last = calendar[bound - offset]
        result[f"last_nominal_signal_for_{name}"] = last if last >= start else None
        result[f"signal_sessions_within_{name}_bound"] = sum(start <= day <= last for day in calendar)
    return result


def check_same_day_rank(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        eligible = [row for row in csv.DictReader(stream) if row["h10_status"] == "VALID"]
    day_count = pair_count = 0
    for _, rows in groupby(eligible, key=lambda item: item["signal"]):
        group = list(rows)
        benchmark, = {Decimal(row["h10_etf"]) for row in group}
        returns = [Decimal(row["h10_gross"]) for row in group]
        day_count += 1
        for left, right in combinations(returns, 2):
            if left - right != (left - benchmark) - (right - benchmark):
                raise ValueError("Common benchmark changed the same-signal spread")
            pair_count += 1
    return {"signal_dates": day_count, "stock_label_rows": len(eligible), "pairwise_spreads_equal": pair_count}


def inspect(repo, archive):
    provenance = {}
    quarter = archive / "quarterly-models-actual-v1"
    native = archive / "completed-research-thin-v1/final-ma60-v2/paths/ma60"
    feature_path = pin(archive / "models-actual-v1/features/features.json", "feature_receipt", provenance)
    features = json.loads(feature_path.read_bytes())
    config = json.loads(pin(quarter / "configuration/config.json", "quarterly_config", provenance).read_bytes())
    fit = json.loads(pin(quarter / "models/M4-2026Q4/result.json", "q4_fit", provenance).read_bytes())
    request = json.loads(pin(native / "request.json", "native_request", provenance).read_bytes())
    contract_path = pin(native / "S1/contract.json", "native_contract", provenance)
    fee_contract = json.loads(contract_path.read_bytes())["fees"]
    days = features["calendar"]
    execution_days = request["execution_sessions"]
    if days != sorted(set(days)) or days[days.index(execution_days[0]):days.index(execution_days[-1]) + 1] != execution_days:
        raise ValueError("Prepared and executed calendar overlap differs")
    segments = fit["fold"]["segments"]
    if fit["config_id"] != config["config_id"] or fit["feature_preparation_id"] != features["feature_preparation_id"]:
        raise ValueError("Quarterly M4 identities differ")
    bounds = {name: clock_bounds(days, *dates) for name, dates in segments.items()}
    if bounds["train"]["last_nominal_signal_for_h5"] != fit["last_fit_signal_session"]:
        raise ValueError("Q4 chart disagrees with the retained last H5 fit signal")
    public = repo / "docs/evidence/personal-return-diagnostic-20261119/review-candidates.csv"
    return {
        "feature_grid_rows": features["common_score_rows"],
        "feature_grid_sha256": features["score_index_sha256"],
        "prepared_feature_sha256": features["files"],
        "prepared_files_in_local_export": {name: (feature_path.parent / name).is_file() for name in features["files"]},
        "prepared_source_inputs": config["inputs_sha256"],
        "quarterly_m4_q4_archived_fit_rows": fit["fit_rows"],
        "quarterly_m4_q4_archived_fit_endpoint": fit["last_fit_label_endpoint"],
        "prepared_calendar": {"sessions": len(days), "first": days[0], "last": days[-1],
                              "verified_overlap_with_native_sessions": len(execution_days)},
        "date_only_ceiling_before_realized_status_or_data_arrival_checks": bounds,
        "fee_contract": fee_contract,
        "same_day_etf_subtraction": check_same_day_rank(pin(public, "review_candidates", provenance)),
        "source_arrival_clock_in_archived_fit": fit["historical_input_arrival_clocks"],
        "live_trading_enabled": False,
        "new_fit_count": 0,
        "input_sha256": provenance,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inspect(args.repo.resolve(), args.archive.resolve())
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"date_only_ceiling": result["date_only_ceiling_before_realized_status_or_data_arrival_checks"],
                      "same_day_etf_subtraction": result["same_day_etf_subtraction"]}, indent=2))
