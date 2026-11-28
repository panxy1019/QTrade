"""Compare the declared native portfolio pairs and their score-head diagnostics."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import UTC, datetime
import json
from pathlib import Path

from scripts.audit_minimal_heads_20261114 import audit_run, sha
from qtrade.research.qlib_core.execution_alignment import LABEL_HORIZONS, policy_descriptor


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan_path = args.root / "plan.json"
    plan = json.loads(plan_path.read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    rows, cases = [], []
    for case in plan["cases"]:
        run_root = args.root / "runs" / case["id"]
        result_path = run_root / "result.json"
        if not result_path.exists():
            cases.append({"case_id": case["id"], "state": "NO_RESULT"})
            continue
        result = json.loads(result_path.read_bytes())
        report = audit_run(run_root, sha(result_path))
        write_json(args.output / (case["id"] + "-heads.json"), report)
        cases.append({"case_id": case["id"], "run_id": result["run_id"],
                      "state": result["state"], "result_sha256": sha(result_path)})
        selection = case["selection"]
        horizon = LABEL_HORIZONS[selection["label_id"]]
        for slot, head in zip(result["portfolio_runs"], report["rows"], strict=True):
            segment, policy = slot["segment"], slot["policy_id"]
            metrics = slot.get("metrics") or {}
            execution = slot.get("execution_diagnostics") or {}
            benchmark = result["market_benchmarks"].get(segment) or {}
            benchmark_metrics = benchmark.get("metrics") or {}
            full_head = head["diagnostics"]["full_period"]
            top20 = next((row for row in full_head or [] if row["k"] == 20), {})
            rows.append({
                "case_id": case["id"], "run_id": result["run_id"],
                "model": selection["model_id"], "horizon": horizon,
                "segment": segment, "year": selection["segments"][segment][0][:4],
                "policy_id": policy, "n_drop": policy_descriptor(policy)["n_drop"],
                "state": slot["state"], "reason": slot.get("reason"),
                "rejection_session": slot.get("rejection_session"),
                "net_return": metrics.get("total_return_net"),
                "etf_net_return": benchmark_metrics.get("total_return_net"),
                "net_excess_etf": head["financial"]["net_excess_etf"],
                "max_drawdown": metrics.get("max_drawdown"),
                "fees_cny": execution.get("total_fees_cny"),
                "mean_daily_turnover": metrics.get("mean_daily_turnover"),
                "trade_value_cny": execution.get("total_trade_value_cny"),
                "submitted_orders": execution.get("submitted_orders"),
                "head20_gross_label": top20.get("mean_head_label"),
                "head20_gross_lift": top20.get("mean_head_lift"),
                "head20_new_fraction": top20.get("mean_head_new_fraction"),
            })
    pairs = []
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["case_id"], row["segment"])].append(row)
    for (case_id, segment), pair in grouped.items():
        baseline = next(row for row in pair if row["n_drop"] == 20)
        low_drop = next(row for row in pair if row["n_drop"] == 2)
        compared = {"case_id": case_id, "segment": segment,
                    "baseline_state": baseline["state"], "drop2_state": low_drop["state"]}
        for field in ("net_return", "max_drawdown", "fees_cny", "mean_daily_turnover"):
            left, right = baseline[field], low_drop[field]
            compared["drop2_minus_baseline_" + field] = (
                right - left if right is not None and left is not None else None)
        pairs.append(compared)
    candidates = []
    tests = defaultdict(list)
    for row in rows:
        if row["segment"] == "test":
            tests[(row["model"], row["horizon"], row["policy_id"])].append(row)
    for (model, horizon, policy), years in tests.items():
        positive = [row["year"] for row in years if row["net_return"] is not None
                    and row["net_return"] > 0 and row["net_excess_etf"] is not None
                    and row["net_excess_etf"] > 0]
        candidates.append({"model": model, "horizon": horizon, "policy_id": policy,
            "complete_test_years": sum(row["state"] == "COMPLETE_RESEARCH_ONLY" for row in years),
            "positive_net_and_etf_excess_years": positive,
            "meets_declared_profit_goal": len(positive) >= 2})
    report = {"state": "PROFIT_COMPARISON_COMPLETE" if len(rows) == 48 else "PARTIAL_PROFIT_COMPARISON",
        "observed_at": datetime.now(UTC).isoformat(), "plan_sha256": sha(plan_path),
        "cases": cases, "rows": rows, "paired_differences": pairs,
        "candidate_evaluation": candidates,
        "history_classification": plan["history_classification"],
        "historical_pit_certified": False, "live_trading_enabled": False,
        "new_fit_predict_portfolio_calls": 0}
    write_json(args.output / "profit-comparison.json", report)
    if rows:
        with (args.output / "profit-comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"state": report["state"], "portfolio_slots": len(rows),
                      "profit_goal_count": sum(row["meets_declared_profit_goal"] for row in candidates)}))


if __name__ == "__main__":
    main()
