"""Project checksum-verified native reports without invoking a research worker."""
from __future__ import annotations

import hashlib
import io
import math
import re
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY


def project(service: Any, checked: dict[str, Any], segment: str, policy: str) -> dict[str, Any]:
    if segment not in {"valid", "test"} or re.fullmatch(r"[a-z0-9_]{1,64}", policy) is None:
        raise ValueError("CURVE_SELECTION")
    public = checked["result"]
    rows = [row for row in public["portfolio_runs"]
            if row["segment"] == segment and row["policy_id"] == policy]
    if len(rows) != 1:
        raise ValueError("CURVE_SELECTION")
    row = rows[0]
    result: dict[str, Any] = {**AUTHORITY, "schema_version": "qtrade.general-research-curve.v1",
                             "job_id": checked["job_id"], "run_id": checked["run_id"],
                             "profile_sha256": checked["profile_sha256"], "segment": segment,
                             "policy_id": policy, "state": row["state"], "reason": None,
                             "initial_cash": None, "benchmark_reason": None, "points": []}
    if row["state"] == "REJECTED":
        result["reason"] = row.get("reason") or row.get("error_code")
        return result
    if row["state"] != "COMPLETE_RESEARCH_ONLY":
        raise ValueError("CURVE_STATE")
    from qtrade.research.general_research_jobs import algorithm

    root = service.output / checked["job_id"]
    # Original immutable releases predate the per-profile method. Their imported
    # algorithm() remains bound to that original source; this is read-only.
    backend = service.algorithm if hasattr(service, "algorithm") else algorithm
    native = backend().verify_result(root)
    if native["run_id"] != public["run_id"]:
        raise ValueError("CURVE_NATIVE_IDENTITY")

    def report(relative: str, expected: int) -> tuple[list[str], list[float]]:
        import pandas as pd

        pin = native["files"][relative]
        path = root / relative
        if path.is_symlink() or not path.is_file() or not 0 < pin["bytes"] <= 16_000_000:
            raise ValueError("CURVE_REPORT_PATH")
        with path.open("rb") as stream:
            raw = stream.read(16_000_001)
        if len(raw) != pin["bytes"] or hashlib.sha256(raw).hexdigest() != pin["sha256"]:
            raise ValueError("CURVE_REPORT_CHANGED")
        frame = pd.read_parquet(io.BytesIO(raw), columns=["account"])
        if not 1 <= len(frame) <= 5000 or len(frame) != expected or not frame.index.is_unique:
            raise ValueError("CURVE_REPORT_LENGTH")
        days = [str(day.date()) for day in frame.index]
        values = [float(value) for value in frame["account"]]
        if days != sorted(set(days)) or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("CURVE_REPORT_VALUES")
        return days, values

    initial = float(row["initial_cash"])
    if not math.isfinite(initial) or initial <= 0:
        raise ValueError("CURVE_INITIAL_CASH")
    days, equity = report(f"portfolios/{segment}-{policy}/report.parquet", row["sessions"])
    benchmark = public.get("market_benchmarks", {}).get(segment)
    market: list[float | None] = [None] * len(days)
    if benchmark and benchmark.get("state") == "COMPLETE_RESEARCH_ONLY":
        benchmark_days, values = report(f"market-benchmarks/{segment}/report.parquet",
                                        benchmark["sessions"])
        if benchmark_days != days:
            raise ValueError("CURVE_BENCHMARK_DATES")
        market = [value for value in values]
    else:
        result["benchmark_reason"] = "MARKET_BENCHMARK_UNAVAILABLE"
    peak = initial
    for day, value, reference in zip(days, equity, market, strict=True):
        peak = max(peak, value)
        result["points"].append({"date": day, "equity": value, "drawdown": value / peak - 1,
                                 "market_benchmark": reference})
    result.update(state="AVAILABLE", initial_cash=initial)
    return result
