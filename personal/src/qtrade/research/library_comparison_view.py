"""Serve only small, explicitly pinned comparison snapshots; never run algorithms."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import observed_paper_view as documents
from qtrade.research.qlib_publication import verify_signed

SCHEMA = "qtrade.library-comparison-view.v1"
INDEX_SCHEMA = "qtrade.library-comparison-index.v1"
REPORT_SCHEMA = "qtrade.library-comparison-report.v1"
MAX_REPORT_BYTES = 256 * 1024
FACTORS = ("momentum20", "reversal5", "lowvol20", "momentum60", "reversal1", "lowvol10",
           "price_volume_corr20", "liquidity_amount20", "rsv20")
MODELS = ("ridge", "lightgbm", "elasticnet", "xgboost", "catboost")
STRATEGIES = ("topk_dropout", "equal_daily", "score_daily", "inverse_vol_daily",
              "score_capped_daily", "equal_5session", "equal_20session")
METRICS = ("total_return_net", "annual_return_net", "max_drawdown", "mean_daily_turnover",
           "sharpe_net", "benchmark_return", "ic", "rank_ic")


def require(condition: bool) -> None:
    if not condition:
        raise ValueError("LIBRARY_COMPARISON_VIEW_INVALID")


def _finite(value: Any) -> None:
    if type(value) is float:
        require(math.isfinite(value))
    elif type(value) is dict:
        for item in value.values():
            _finite(item)
    elif type(value) is list:
        for item in value:
            _finite(item)


def _number(value: Any, *, nullable: bool = False) -> bool:
    return nullable and value is None or type(value) in {int, float} and math.isfinite(value)


def validate_report(report: dict[str, Any]) -> dict[str, Any]:
    """Check the sealed projection, without loading any source archive or provider."""
    verify_signed(report)
    require(all(type(report.get(k)) is type(v) and report[k] == v
                for k, v in AUTHORITY.items()))
    require(report.get("schema_version") == REPORT_SCHEMA
            and report.get("state") in {"PENDING", "COMPLETE_FROZEN_MATRIX"}
            and report.get("historical_test_observed") is True
            and report.get("unseen_test_claim") is False
            and report.get("ranking_policy")
            == "NO_RANKING_COMPARE_ONLY_WITHIN_COMPATIBLE_GROUP")
    benchmark = report["benchmark"]
    require(type(benchmark["instrument_count"]) is int
            and benchmark["instrument_count"] in {100, 200}
            and type(benchmark["session_count"]) is int and benchmark["session_count"] == 678
            and documents._hash(benchmark["benchmark_id"])
            and documents._hash(benchmark["contract_sha256"]))
    sources, groups = report["sources"], report["groups"]
    require(type(sources) is list and len(sources) <= 14
            and type(groups) is list and len(groups) <= 40)
    source_ids = {row["algorithm_id"] for row in sources}
    require(len(source_ids) == len(sources))
    for row in sources:
        require((row["family"] == "factor" and row["algorithm_id"] in FACTORS
                 or row["family"] == "model" and row["algorithm_id"] in MODELS)
                and row["source_algorithm_label"] in {
                    row["algorithm_id"], row["family"] + "." + row["algorithm_id"]})
    group_ids = {row["comparison_group_id"] for row in groups}
    require(len(group_ids) == len(groups) and all(documents._hash(k) for k in group_ids))
    require(set(report["tables"]) == {"valid", "test"})
    expected = {(algorithm, "topk_dropout", segment) for algorithm in (*FACTORS, *MODELS)
                for segment in ("valid", "test")} | {
                    ("ridge", strategy, segment) for strategy in STRATEGIES
                    for segment in ("valid", "test")}
    cells: set[tuple[str, str, str]] = set()
    for segment, rows in report["tables"].items():
        require(type(rows) is list and len(rows) <= 20)
        for row in rows:
            cell = (row["algorithm_id"], row["strategy_id"], segment)
            require(cell in expected and cell not in cells and row["segment"] == segment
                    and row["algorithm_id"] in source_ids
                    and row["comparison_group_id"] in group_ids
                    and row["performance_rank"] is None
                    and documents._hash(row["manifest_sha256"])
                    and type(row["executed_sessions"]) is int
                    and row["executed_sessions"] == (243 if segment == "valid" else 193)
                    and type(row["metrics"]) is dict and set(row["metrics"]) == set(METRICS)
                    and all(_number(value, nullable=key in {"ic", "rank_ic", "sharpe_net"})
                            for key, value in row["metrics"].items())
                    and _number(row["total_fees"]) and row["total_fees"] >= 0)
            cells.add(cell)
    require(type(report["failed_models"]) is list and len(report["failed_models"]) <= 6)
    for row in report["failed_models"]:
        require(row["algorithm_id"] in (*MODELS, "mlp")
                and row["state"] == "FAILED" and row["metrics"] is None
                and row["score_rows"] is None and row["portfolio_performance"] is None
                and row["performance_rank"] is None)
    complete = report["completion"]
    require(all(type(complete[field]) is int and complete[field] >= 0 for field in (
        "required_sources", "required_unique_portfolios", "verified_sources",
        "verified_unique_portfolios", "duplicate_portfolio_references_reused"))
            and complete["required_sources"] == 14
            and complete["required_unique_portfolios"] == 40
            and complete["verified_sources"] == len(sources)
            and complete["verified_unique_portfolios"] == len(cells)
            and complete["pending_sources"] == sorted(set((*FACTORS, *MODELS)) - source_ids)
            and complete["pending_portfolios"] == [
                {"algorithm_id": algorithm, "strategy_id": strategy, "segment": segment}
                for algorithm, strategy, segment in sorted(expected - cells)]
            and complete["pending_failed_attempts"] == sorted(
                {"mlp"} - {row["algorithm_id"] for row in report["failed_models"]}))
    pending = any(complete[field] for field in (
        "pending_sources", "pending_portfolios", "pending_failed_attempts"))
    require(report["state"] == ("PENDING" if pending else "COMPLETE_FROZEN_MATRIX"))
    _finite(report)
    return report


def read_view(index_path: Path | None = None, index_sha256: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {**AUTHORITY, "schema_version": SCHEMA,
                              "state": "NOT_CONFIGURED", "reports": []}
    if index_path is not None or index_sha256 is not None:
        try:
            require(index_path is not None and documents._hash(index_sha256))
            evidence = documents._Evidence()
            index = evidence.document(index_path, 8192, str(index_sha256))  # type: ignore[arg-type]
            require(index["schema_version"] == INDEX_SCHEMA
                    and type(index["reports"]) is list and 1 <= len(index["reports"]) <= 2)
            reports = []
            for entry in index["reports"]:
                require(set(entry) == {"path", "sha256"} and documents._hash(entry["sha256"]))
                reports.append(validate_report(evidence.document(
                    Path(entry["path"]), MAX_REPORT_BYTES, entry["sha256"])))
            require(len({r["benchmark"]["benchmark_id"] for r in reports}) == len(reports))
            evidence.finish()
            result.update(state="REPORTED", reports=reports)
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
            result.update(state="EVIDENCE_UNAVAILABLE", reports=[])
    return signed({**result, "observed_at": datetime.now(UTC).isoformat()})
