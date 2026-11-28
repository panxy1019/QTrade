"""Add same-window SH510300 gross H5 excess to saved P4 head diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import write_once

CALENDAR_PIN = "b1f5a2e91626657a6e88589c577b3dfbe28402140ccadb8dc6df088a3d0fa2fe"


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_P4_BENCHMARK_EXCESS_" + reason)


def benchmark_window(*, signal: str, execution: str, evaluation_asof: str,
                     calendar: list[str], offsets: dict[str, int], opens: pd.Series
                     ) -> dict[str, Any]:
    """Use the exact accepted-market offsets t+1 and t+6 before reading prices."""
    require(signal in offsets, "SIGNAL_NOT_IN_ACCEPTED_CALENDAR")
    offset = offsets[signal]
    require(offset + 1 < len(calendar) and calendar[offset + 1] == execution,
            "PRIOR_SIGNAL_EXECUTION_CLOCK")
    endpoint = calendar[offset + 6] if offset + 6 < len(calendar) else None
    result = dict(benchmark_entry_session=execution, benchmark_exit_session=endpoint,
                  benchmark_gross_h5=None, benchmark_label_status="VALID")
    if endpoint is None:
        result["benchmark_label_status"] = "ENDPOINT_OUTSIDE_ACCEPTED_CALENDAR"
        return result
    if endpoint > evaluation_asof:
        result["benchmark_label_status"] = "UNMATURED_AT_EVALUATION_ASOF"
        return result
    prices = opens.reindex(pd.to_datetime([execution, endpoint])).to_numpy(dtype="float64")
    valid = np.isfinite(prices) & (prices > 0)
    if not valid.all():
        result["benchmark_label_status"] = (
            "ENTRY_HFQ_OPEN_MISSING" if not valid[0] else "EXIT_HFQ_OPEN_MISSING")
        return result
    result["benchmark_gross_h5"] = float(prices[1] / prices[0] - 1)
    return result


def enrich(daily: pd.DataFrame, opens: pd.Series, calendar: list[str]) -> pd.DataFrame:
    required = {"session", "signal_session", "evaluation_asof", "period", "cohort", "top_n",
                "risk_accepts_new", "head_mean_gross_h5", "head_evaluated"}
    require(required <= set(daily) and not daily.empty, "SIGNAL_DAILY_COLUMNS")
    require(calendar == sorted(set(calendar)) and bool(calendar), "ACCEPTED_CALENDAR")
    require(isinstance(opens.index, pd.DatetimeIndex) and opens.index.tz is None
            and opens.index.is_unique and opens.index.is_monotonic_increasing
            and opens.index.equals(opens.index.normalize()), "SORTED_BENCHMARK_DATETIME_INDEX")
    require(not daily.duplicated(["session", "cohort", "top_n"]).any(),
            "DUPLICATE_HEAD_OBSERVATION")
    offsets = {day: index for index, day in enumerate(calendar)}
    windows = {}
    values = []
    for row in daily.to_dict("records"):
        key = (row["signal_session"], row["session"], row["evaluation_asof"])
        if key not in windows:
            windows[key] = benchmark_window(
                signal=key[0], execution=key[1], evaluation_asof=key[2],
                calendar=calendar, offsets=offsets, opens=opens)
        values.append(windows[key])
    result = pd.concat([daily.reset_index(drop=True), pd.DataFrame(values)], axis=1)
    result["benchmark_gross_h5"] = pd.to_numeric(result["benchmark_gross_h5"])
    result["head_minus_benchmark_gross_h5"] = (
        result["head_mean_gross_h5"] - result["benchmark_gross_h5"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--signal-daily", type=Path, required=True)
    parser.add_argument("--benchmark-open", type=Path, required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--calendar-sha256", default=CALENDAR_PIN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "NEW_OUTPUT")
    require(file_hash(args.calendar) == args.calendar_sha256, "ACCEPTED_CALENDAR_PIN")
    inputs = {str(path.resolve()): file_hash(path)
              for path in (args.signal_daily, args.benchmark_open, args.calendar)}
    source = pd.read_parquet(args.benchmark_open)
    require(source.columns.tolist() == ["open"], "HFQ_OPEN_COLUMN")
    calendar = json.loads(args.calendar.read_text(encoding="utf-8-sig"))
    daily = enrich(pd.read_csv(args.signal_daily), source["open"], calendar)
    daily.insert(0, "model_id", args.model_id)
    rows = []
    keys = ["model_id", "period", "cohort", "risk_accepts_new", "top_n"]
    for key, group in daily.groupby(keys, sort=True, dropna=False):
        valid = group["head_minus_benchmark_gross_h5"].dropna()
        rows.append(dict(
            zip(keys, key, strict=True), sessions=len(group),
            head_evaluated=int(group["head_evaluated"].sum()),
            benchmark_evaluated=int(group["benchmark_gross_h5"].notna().sum()),
            excess_evaluated=len(valid),
            mean_daily_head_gross_h5=group["head_mean_gross_h5"].mean(),
            mean_daily_benchmark_gross_h5=group["benchmark_gross_h5"].mean(),
            mean_daily_head_minus_benchmark_gross_h5=valid.mean(),
            excess_positive_fraction=valid.gt(0).mean() if len(valid) else None,
        ))
    args.output.mkdir(parents=True)
    daily.to_csv(args.output / "benchmark-excess-daily.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(args.output / "benchmark-excess-summary.csv", index=False,
                             encoding="utf-8-sig")
    require(all(file_hash(Path(path)) == pin for path, pin in inputs.items()), "INPUT_CHANGED")
    result = dict(
        schema_version="qtrade.personal-p4-benchmark-head-excess.v1", state="COMPLETED",
        model_id=args.model_id, rows=len(daily), input_sha256=inputs,
        label="HFQ_OPEN(t+6)/HFQ_OPEN(t+1)-1_ON_ACCEPTED_MARKET_CALENDAR",
        excess="DAILY_HEAD_MEAN_GROSS_H5_MINUS_SAME_WINDOW_ETF_GROSS_H5",
        aggregation="DAILY_EQUAL_MEAN_OVERLAPPING_WINDOWS",
        benchmark_label_status_counts={str(k): int(v) for k, v in
                                       daily["benchmark_label_status"].value_counts().items()},
        actual_fit_count=0, new_economic_paths=0, live_trading_enabled=False,
        limitations=["GROSS_SIGNAL_RETURNS_WITHOUT_FEES_OR_SLIPPAGE",
                     "HEAD_LABEL_MISSINGNESS_RETAINED_FROM_ORIGINAL_DIAGNOSTIC",
                     "OVERLAPPING_WINDOWS_WITHOUT_INDEPENDENT_SAMPLE_CLAIM",
                     "PREVIOUSLY_OBSERVED_HISTORY_AND_RETROSPECTIVE_HFQ_VERSION"],
    )
    write_once(args.output / "result.json", result)
    print(json.dumps(dict(state=result["state"], rows=result["rows"],
                          benchmark_label_status_counts=result["benchmark_label_status_counts"])))


if __name__ == "__main__":
    main()
