"""Read sealed native artifacts using the reviewed score-head calculations."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import UTC, datetime
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any

from scripts.audit_qlib_history_and_heads_20261106 import evaluate_head, mean, read, sha
from qtrade.research.combinatorial_native import execution_schedule
from qtrade.research.qlib_core.execution_alignment import LABEL_HORIZONS, POLICY_HORIZONS, policy_descriptor
from qtrade.research.workflow import digest

KS = (20, 50, 100)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("HEAD_DIAGNOSTIC_" + code)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for k in KS:
        selected = [row for row in rows if row["k"] == k]
        result.append({
            "k": k,
            "decision_dates": len(selected),
            "mature_decision_dates": sum(row["mature_pairs"] > 0 for row in selected),
            "head_evaluated_dates": sum(row["evaluated"] > 0 for row in selected),
            "selected": sum(row["selected"] for row in selected),
            "evaluated": sum(row["evaluated"] for row in selected),
            "missing_or_unmature": sum(row["missing_or_unmature"] for row in selected),
            "mean_head_label": mean(row["head_mean"] for row in selected),
            "mean_head_lift": mean(row["head_lift"] for row in selected),
            "mean_head_new_fraction": mean(row["head_new_fraction"] for row in selected),
            "mean_new_label": mean(row["new_mean"] for row in selected),
            "mean_retained_label": mean(row["retained_mean"] for row in selected),
        })
    return result


def trace_diagnostics(scores: Any, labels: Any, calendar: list[str], bounds: list[str],
                      trace: list[dict[str, Any]], horizon: int,
                      complete: bool, policy_id: str | None = None) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    require(calendar[0] <= bounds[0] <= bounds[1] <= calendar[-1], "SEGMENT_BOUNDS")
    schedule = execution_schedule(calendar, bounds)
    require(len(trace) <= len(schedule), "TRACE_LENGTH")
    require(not complete or len(trace) == len(schedule), "INCOMPLETE_ACCEPTED_TRACE")
    policy = policy_descriptor(policy_id or f"open_aligned_top20_{horizon}session")
    for step, row in enumerate(trace):
        expected = schedule[step]
        require(row["session"] == expected["execution_session"]
                and row["signal_session"] == expected["session"]
                and type(row["rebalance"]) is bool
                and row["rebalance"] == (step % horizon == 0)
                and row["policy_version"] == policy["policy_version"]
                and row["information"] == "PRIOR_SIGNAL_ONLY_NATIVE_SINGLE_SHIFT",
                "NATIVE_DECISION_TRACE")
    for frame in (scores, labels):
        require(frame.index.names == ["datetime", "instrument"]
                and frame.index.is_unique, "INPUT_INDEX")
    require(scores.columns.tolist() == ["score"], "SCORE_COLUMNS")
    require({"label", "label_entry", "label_endpoint"} <= set(labels), "LABEL_COLUMNS")
    require(str(labels["label"].dtype) == "float64", "RAW_FLOAT64_LABEL")
    require(np.isfinite(scores["score"]).all(), "FINITE_SCORES")
    by_day = {str(day.date()): part for day, part in scores.groupby(level="datetime")}
    offsets = {day: i for i, day in enumerate(calendar)}
    previous = {k: set() for k in KS}
    daily = []
    for decision in trace:
        if not decision["rebalance"]:
            continue
        day = decision["signal_session"]
        group = by_day.get(day, scores.iloc[:0])
        ranked = group.droplevel("datetime").reset_index().sort_values(
            ["score", "instrument"], ascending=[False, True], kind="stable")
        members = ranked["instrument"].tolist()
        fields = labels.reindex(group.index)
        offset = offsets[day]
        entry = pd.Timestamp(calendar[offset + 1])
        endpoint = (pd.Timestamp(calendar[offset + horizon + 1])
                    if offset + horizon + 1 < len(calendar) else pd.NaT)
        present = group.index.isin(labels.index)
        require((fields.loc[present, "label_entry"] == entry).all(), "LABEL_ENTRY_SHIFT")
        endpoints = pd.to_datetime(fields["label_endpoint"])
        if pd.isna(endpoint):
            require(endpoints.loc[present].isna().all(), "LABEL_ENDPOINT_SHIFT")
        else:
            require((endpoints.loc[present] == endpoint).all(), "LABEL_ENDPOINT_SHIFT")
        mature = (endpoints.notna() & (endpoints <= pd.Timestamp(bounds[1]))
                  & (endpoints > pd.Timestamp(day)) & np.isfinite(fields["label"]))
        usable = fields.loc[mature, "label"].droplevel("datetime").to_dict()
        all_mean = mean(usable.values())
        for k in KS:
            row = evaluate_head(members, usable, previous[k], k)
            previous[k] = set(row.pop("members"))
            row.update({"k": k, "signal_session": day,
                        "execution_session": decision["session"],
                        "score_rows": len(group), "mature_pairs": len(usable),
                        "missing_or_unmature": row["selected"] - row["evaluated"],
                        "all_mean": all_mean,
                        "head_lift": (row["head_mean"] - all_mean
                                      if row["head_mean"] is not None and all_mean is not None
                                      else None),
                        "head_new_fraction": (row["new_selected"] / row["selected"]
                                              if row["selected"] else None)})
            daily.append(row)
    months: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in daily:
        months[row["signal_session"][:7]].append(row)
    return {
        "state": "FULL_NATIVE_TRACE" if complete else "PARTIAL_REJECTED_NATIVE_TRACE",
        "expected_native_decisions": len(schedule), "observed_native_decisions": len(trace),
        "daily": daily,
        "full_period": summarize(daily) if complete else None,
        "monthly_blocks": {month: summarize(rows) for month, rows in sorted(months.items())}
                          if complete else None,
        "aggregation": "EQUAL_REBALANCE_DATE_WEIGHT_WITH_FINITE_LABEL_COVERAGE",
        "head_is_actual_portfolio": False,
        "membership_uses_future_labels": False,
    }


def financial_projection(slot: dict[str, Any], benchmark: dict[str, Any] | None) -> dict[str, Any]:
    accepted = slot["state"] == "COMPLETE_RESEARCH_ONLY"
    metrics = slot.get("metrics")
    require(accepted or metrics is None, "REJECTED_FINANCIAL_SLOT")
    net = metrics["total_return_net"] if accepted else None
    if net is not None:
        require(math.isfinite(net), "FINITE_NET_RETURN")
    benchmark_net = None
    if benchmark and benchmark["state"] == "COMPLETE_RESEARCH_ONLY":
        # Native comparison includes identical execution interval and account capital.
        if accepted:
            require(benchmark["initial_cash"] == slot["initial_cash"], "BENCHMARK_CAPITAL")
            require(benchmark["sessions"] == slot["sessions"]
                    and benchmark["last_execution_session"] == slot["last_execution_session"],
                    "BENCHMARK_EXECUTION_INTERVAL")
        benchmark_net = benchmark["metrics"]["total_return_net"]
        require(math.isfinite(benchmark_net), "FINITE_BENCHMARK_RETURN")
    return {
        "state": slot["state"], "reason": slot.get("reason"),
        "original_metrics": metrics,
        "original_execution_diagnostics": slot.get("execution_diagnostics"),
        "original_benchmark": benchmark,
        "cash_baseline": {"interest_rate": 0.0, "fees": 0.0, "net_return": 0.0},
        "net_excess_cash": net,
        "net_excess_etf": net - benchmark_net if net is not None and benchmark_net is not None else None,
    }


def audit_run(root: Path, result_sha256: str) -> dict[str, Any]:
    import pandas as pd

    root = root.resolve(strict=True)
    require(sha(root / "result.json") == result_sha256, "EXTERNAL_RESULT_PIN")
    result = read(root / "result.json")
    require(result["result_sha256"] == digest({key: value for key, value in result.items()
                                              if key != "result_sha256"}), "RESULT_DIGEST")
    require(result["live_trading_enabled"] is False and result["execution_backend"] == "qlib_core",
            "NATIVE_RESEARCH_RESULT")
    pins = {str(root / "result.json"): result_sha256}

    def artifact(name: str) -> Path:
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "ARTIFACT_PATH")
        path = root / name
        require(path.resolve(strict=True).is_relative_to(root) and not path.is_symlink(),
                "ARTIFACT_PATH")
        pin = result["files"][name]
        require(path.stat().st_size == pin["bytes"] and sha(path) == pin["sha256"], "ARTIFACT_PIN")
        pins[str(path)] = pin["sha256"]
        return path

    spec = read(artifact("spec.json"))
    require(digest(spec) == result["spec_sha256"], "SPEC_DIGEST")
    require(spec["label_id"] in LABEL_HORIZONS, "OPEN_LABEL")
    horizon = LABEL_HORIZONS[spec["label_id"]]
    preparation_path = Path(spec["preparation_root"]) / "preparation.json"
    require(sha(preparation_path) == spec["preparation_sha256"], "PREPARATION_PIN")
    pins[str(preparation_path)] = spec["preparation_sha256"]
    calendar = read(preparation_path)["calendar"]
    scores = pd.read_parquet(artifact("scores.parquet"))
    labels = pd.read_parquet(artifact("inputs/eligibility-labels.parquet"))
    rows = []
    for slot in result["portfolio_runs"]:
        segment, policy = slot["segment"], slot["policy_id"]
        require(segment in spec["portfolio_segments"]
                and policy in spec.get("policy_ids", [f"open_aligned_top20_{horizon}session"])
                and POLICY_HORIZONS.get(policy) == horizon, "DECLARED_SLOT")
        accepted = slot["state"] == "COMPLETE_RESEARCH_ONLY"
        require(accepted or slot["state"] == "REJECTED", "SLOT_STATE")
        filename = "decisions.json" if accepted else "failed-decisions.json"
        trace = read(artifact(f"portfolios/{segment}-{policy}/{filename}"))["decisions"]
        rows.append({"segment": segment, "policy_id": policy,
                     "diagnostics": trace_diagnostics(scores, labels, calendar,
                         spec["segments"][segment], trace, horizon, accepted, policy),
                     "financial": financial_projection(slot, result["market_benchmarks"].get(segment))})
    require(all(sha(Path(name)) == pin for name, pin in pins.items()), "INPUT_CHANGED_DURING_READ")
    return {"schema": "qtrade.p05-minimal-head-diagnostics.v1",
            "state": "SEALED_ARTIFACT_READONLY_DIAGNOSTIC_COMPLETE",
            "observed_at": datetime.now(UTC).isoformat(), "run_id": result["run_id"],
            "result_sha256": result_sha256, "dataset_id": spec["dataset_id"],
            "valuation_policy": spec.get("valuation_policy", "STRICT_OBSERVED"),
            "history_classification": "ALREADY_OBSERVED_DEVELOPMENT_HISTORY", "k": list(KS),
            "rows": rows, "input_sha256": pins,
            "input_pin_scope": "ONLY_JSON_PARQUET_AND_CALENDAR_READ_BY_THIS_DIAGNOSTIC",
            "model_hydrated": False, "new_fit_predict_portfolio_calls": 0,
            "live_trading_enabled": False, "paper_admission": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--result-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.resolve().is_relative_to(args.run_root.resolve()), "OUTPUT_INSIDE_RUN")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        report = audit_run(args.run_root, args.result_sha256)
        with (args.output / "report.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    except Exception as error:
        with (args.output / "failure.json").open("x", encoding="utf-8") as stream:
            json.dump({"state": "REJECTED_DIAGNOSTIC", "error_type": type(error).__name__,
                       "error": str(error), "new_fit_predict_portfolio_calls": 0}, stream)
        raise
    print(json.dumps({"state": report["state"], "run_id": report["run_id"],
                      "output_sha256": sha(args.output / "report.json")}))


if __name__ == "__main__":
    main()
