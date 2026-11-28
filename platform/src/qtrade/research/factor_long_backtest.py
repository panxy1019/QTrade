"""One continuous native Qlib account consuming bounded long-factor evidence.

Reuse audit: long evaluation owns chunk/score evidence; the reviewed v1 strategy
supplies settings only; READY owns data admission; execute_native owns the audited
Exchange and held-close rejection; evaluate_metrics owns net-cost analytics.
No old registration scope, v1 schema, score cap, lifecycle or gateway is changed.
Resource limits are checked at stage boundaries; hard interruption requires the
caller's process supervisor. Failed outputs are retained and never reused.
"""

from __future__ import annotations

import ctypes
import gzip
import json
import math
import re
import shutil
import struct
import sys
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import factor_long_evaluation as parent
from qtrade.research import factor_strategy_backtest as native
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_evaluation import _label_policy
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.factor_strategy_contract import validate_strategy
from qtrade.research.qlib_publication import verify_signed
from qtrade.research.strategy_contract import ready_dataset
from qtrade.research.workflow import digest
from scripts.run_factor_strategy_backtest import copy_provider
from scripts.run_qlib_baseline import finite
from scripts.run_qlib_strategy_comparison import evaluate_metrics

CONTRACT_SCHEMA = "qtrade.factor-long-backtest-contract.v1"
RESULT_SCHEMA = "qtrade.factor-long-backtest-result.v1"
ARCHIVE_SCHEMA = "qtrade.factor-long-backtest-archive.v1"
FAILURE_SCHEMA = "qtrade.factor-long-backtest-failure.v1"
SOURCES = tuple(
    sorted(
        {
            *native.SOURCES,
            "src/qtrade/research/factor_long_evaluation.py",
            "scripts/run_factor_long_evaluation.py",
            "src/qtrade/research/factor_long_backtest.py",
            "scripts/run_factor_long_backtest.py",
        }
    )
)
BUDGET_FIELDS = {
    "score_rows",
    "score_bytes",
    "quote_cells",
    "quote_bytes",
    "max_peak_rss_bytes",
    "total_seconds",
    "output_bytes",
    "minimum_free_bytes",
}
POLICIES = {
    "reference_scope": "SETTINGS_ONLY_DOES_NOT_EXTEND_OLD_REGISTRATION",
    "execution_policy": "ONE_CONTINUOUS_QLIB_0_9_7_ACCOUNT_PREVIOUS_SIGNAL_NEXT_SESSION_OPEN",
    "no_signal_policy": "NATIVE_EMPTY_DECISION_KEEP_ACCOUNT_AND_VALUE_HOLDINGS",
    "diagnostic_label": "RAW_CLOSE_TO_CLOSE_NOT_PORTFOLIO_RETURN",
    "labels_used_to_select_or_trade": False,
    "resource_policy": "STAGE_BOUNDARY_CHECKS_EXTERNAL_SUPERVISOR_FOR_HARD_RSS_AND_TIME_LIMITS",
    "original_registration_modified": False,
    "unseen_test_claim": False,
    "paper_admission": False,
    "model_activation": False,
    "benchmark": "CASH_ZERO_REFERENCE",
}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("FACTOR_LONG_BACKTEST_" + code)


def source_snapshot() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in SOURCES}


def _budgets(value: dict[str, Any]) -> dict[str, int]:
    require(
        set(value) == BUDGET_FIELDS
        and all(type(item) is int and item > 0 for item in value.values()),
        "POSITIVE_EXPLICIT_BUDGETS_REQUIRED",
    )
    return dict(value)


def _peak_rss() -> int:
    if sys.platform != "win32":
        import resource

        amount = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(amount if sys.platform == "darwin" else amount * 1024)

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("faults", ctypes.c_ulong),
            ("peak_working_set", ctypes.c_size_t),
            ("working_set", ctypes.c_size_t),
            ("peak_paged", ctypes.c_size_t),
            ("paged", ctypes.c_size_t),
            ("peak_nonpaged", ctypes.c_size_t),
            ("nonpaged", ctypes.c_size_t),
            ("pagefile", ctypes.c_size_t),
            ("peak_pagefile", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    memory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    require(
        bool(memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)),
        "RSS_MEASUREMENT_UNAVAILABLE",
    )
    return int(counters.peak_working_set)


def _resources(output: Path, budgets: dict[str, int], started: float) -> None:
    require(monotonic() - started <= budgets["total_seconds"], "WALL_TIME_BUDGET_EXCEEDED")
    require(_peak_rss() <= budgets["max_peak_rss_bytes"], "PEAK_RSS_BUDGET_EXCEEDED")
    require(
        parent._physical_usage(output) <= budgets["output_bytes"], "OUTPUT_BYTE_BUDGET_EXCEEDED"
    )
    require(
        shutil.disk_usage(output).free >= budgets["minimum_free_bytes"],
        "FREE_SPACE_RESERVE_EXCEEDED",
    )


def _schedule(spec: dict[str, Any]) -> list[dict[str, str]]:
    calendar = spec["calendar"]
    result = []
    for decision in spec["request"]["decisions"]:
        offset = calendar.index(decision["session"])
        require(offset + 1 < len(calendar), "NEXT_EXECUTION_SESSION_MISSING")
        day = calendar[offset + 1]
        instant = datetime.combine(
            date.fromisoformat(day), time(9, 30), timezone(timedelta(hours=8))
        )
        require(
            day <= spec["data_binding"]["actual_end"]
            and datetime.fromisoformat(decision["decision_at"]) < instant,
            "EXECUTION_OUTSIDE_READY_OR_DECISION_CLOCK",
        )
        result.append({**decision, "execution_session": day, "execution_at": instant.isoformat()})
    return result


def _parent_spec(root: Path, manifest: dict[str, Any], expected: str) -> dict[str, Any]:
    spec = parent._read_json(root / "specification.json")
    require(
        manifest["specification_sha256"] == digest(spec) == expected,
        "PARENT_SPECIFICATION_MISMATCH",
    )
    return dict(spec)


def _unchanged_parent(root: Path, manifest: dict[str, Any]) -> None:
    require(
        parent._read_json(root / "manifest.json") == manifest
        and not (root / "failure.json").exists(),
        "PARENT_CHANGED_DURING_RUN",
    )
    entries = [manifest["specification"], manifest["aggregate"]]
    for chunk in manifest["chunks"]:
        entries.extend([chunk["report"], chunk["scores"]])
        require(
            parent._read_json(root / "chunks" / f"{chunk['ordinal']:04d}" / "chunk.json") == chunk,
            "PARENT_CHUNK_CHANGED_DURING_RUN",
        )
    for entry in entries:
        path = root / entry["path"]
        require(
            path.resolve().is_relative_to(root.resolve())
            and not any(p.is_symlink() for p in (path, *path.parents))
            and path.stat().st_size == entry["bytes"]
            and file_hash(path) == entry["sha256"],
            "PARENT_PHYSICAL_INPUT_CHANGED",
        )


def _labels(
    root: Path,
    chunk: dict[str, Any],
    selected: int,
    guard: Callable[[], None],
    provider_inventory: dict[str, str] | None,
) -> dict[tuple[str, str], float]:
    entry = chunk["report"]
    path = root / entry["path"]
    require(
        path.stat().st_size == entry["bytes"] <= parent.MAX_GZIP_BYTES
        and file_hash(path) == entry["sha256"],
        "PARENT_LABEL_REPORT_HASH",
    )
    with gzip.open(path, "rb") as handle:
        raw = handle.read(parent.MAX_REPORT_BYTES + 1)
    require(
        len(raw) == chunk["expanded_report_bytes"] <= parent.MAX_REPORT_BYTES,
        "PARENT_LABEL_REPORT_EXPANSION_BOUND",
    )
    report = json.loads(raw)
    del raw
    guard()
    if provider_inventory is not None:
        require(
            provider_inventory
            == {
                name: checksum
                for name, checksum in report["documents"]["version_manifest"]["files"].items()
                if name.startswith("provider/")
            },
            "PROVIDER_NOT_BOUND_TO_ORIGINAL_READY",
        )
    # Parent verification already replayed this exact report. Labels are read
    # separately here and never filter the compact feature-valid score stream.
    labels = {
        (row["session"], row["instrument"]): float(Decimal(row["raw_label"]))
        if row["raw_label"] is not None
        else math.nan
        for row in report["documents"]["samples"]
        if row["factor_index"] == selected
    }
    del report
    require(file_hash(path) == entry["sha256"], "PARENT_LABEL_REPORT_CHANGED_DURING_READ")
    return labels


def assemble_scores(
    *,
    long_archive: Path,
    manifest: dict[str, Any],
    spec: dict[str, Any],
    factor_ref: dict[str, str],
    budgets: dict[str, int],
    guard: Callable[[], None] = lambda: None,
    provider_inventory: dict[str, str] | None = None,
) -> tuple[Any, Any]:
    """Consume exact Decimal compact scores; preserve signal dates and null labels."""
    import pandas as pd  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    refs = spec["request"]["ordered_factor_refs"]
    require(factor_ref in refs, "FACTOR_NOT_IN_LONG_EXPERIMENT")
    selected = refs.index(factor_ref)
    require(
        len(spec["request"]["instruments"]) * len(spec["request"]["decisions"])
        <= budgets["score_rows"],
        "SCORE_GRID_ROW_BUDGET_EXCEEDED",
    )
    require(
        sum(entry["scores"]["bytes"] for entry in manifest["chunks"]) <= budgets["score_bytes"],
        "COMPACT_INPUT_SCORE_BYTE_BUDGET_EXCEEDED",
    )
    sessions, instruments, values, label_values = [], [], [], []
    for chunk in manifest["chunks"]:
        labels = _labels(long_archive, chunk, selected, guard, provider_inventory)
        entry = chunk["scores"]
        path = long_archive / entry["path"]
        require(
            path.stat().st_size == entry["bytes"] <= parent.MAX_SCORE_BYTES
            and file_hash(path) == entry["sha256"],
            "COMPACT_SCORE_PHYSICAL_HASH",
        )
        parquet = pq.ParquetFile(path)
        require(
            parquet.schema_arrow == parent._score_schema()
            and parquet.metadata.num_rows == chunk["score_rows"],
            "COMPACT_SCORE_SCHEMA",
        )
        for batch in parquet.iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                if row["factor_index"] != selected:
                    continue
                key = (row["session"], row["instrument"])
                number = float(Decimal(row["factor_value"]))
                require(key in labels and math.isfinite(number), "COMPACT_SCORE_VALUE_OR_GRID")
                sessions.append(row["session"])
                instruments.append(row["instrument"])
                values.append(number)
                label_values.append(labels[key])
                require(len(values) <= budgets["score_rows"], "SCORE_ROW_BUDGET_EXCEEDED")
        require(file_hash(path) == entry["sha256"], "COMPACT_SCORE_CHANGED_DURING_READ")
        guard()
    require(bool(values), "NO_FEATURE_VALID_SCORE_IN_WINDOW")
    index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(sessions), instruments], names=["datetime", "instrument"]
    )
    require(not index.has_duplicates, "DUPLICATE_LONG_NATIVE_SCORE")
    prediction = pd.Series(values, index=index, name="score", dtype=float).sort_index()
    diagnostic = pd.Series(label_values, index=index, name="label", dtype=float).sort_index()
    require(
        int(
            prediction.memory_usage(index=True, deep=True)
            + diagnostic.memory_usage(index=True, deep=True)
        )
        <= budgets["score_bytes"],
        "NATIVE_SCORE_BYTE_BUDGET_EXCEEDED",
    )
    guard()
    return prediction, diagnostic


def _metrics(report: Any, prediction: Any, labels: Any) -> tuple[dict[str, Any], list[Any]]:
    if labels.notna().any():
        return evaluate_metrics(report, prediction, labels)
    # Existing analytics couples net returns to having at least one label. For
    # the explicit all-null case use its same net-cost formulas, with no invented
    # label or IC; the account execution remains independent of this diagnostic.
    net = report["return"] - report["cost"]
    equity = (1 + net).cumprod()
    drawdown = equity / equity.cummax().clip(lower=1) - 1
    return {
        "ic": None,
        "rank_ic": None,
        "total_return_net": finite(equity.iloc[-1] - 1),
        "annual_return_net": finite(equity.iloc[-1] ** (252 / len(net)) - 1),
        "max_drawdown": finite(drawdown.min()),
        "mean_daily_turnover": finite(report["turnover"].mean()),
        "sharpe_net": finite(net.mean() / net.std() * math.sqrt(252))
        if len(net) > 1 and net.std()
        else None,
        "benchmark_return": finite((1 + report["bench"]).prod() - 1),
    }, []


def audit_accounting(
    report: Any, positions: list[dict[str, Any]], orders: list[dict[str, Any]], initial_cash: float
) -> dict[str, Any]:
    """Reconcile actual deals to cash, shares, costs, turnover and daily net NAV."""
    days = [str(day.date()) for day in report.index]
    native.validate_portfolio_report(report, days)
    require([row["session"] for row in positions] == days, "ACCOUNTING_POSITION_CALENDAR")
    require(all(order["session"] in days for order in orders), "ACCOUNTING_ORDER_CALENDAR")
    by_day: dict[str, list[dict[str, Any]]] = {day: [] for day in days}
    for order in orders:
        by_day[order["session"]].append(order)
    previous_cash = previous_nav = initial_cash
    previous_holdings: dict[str, float] = {}
    daily_rows = []
    for instant, position in zip(report.index, positions, strict=True):
        day = str(instant.date())
        cash, holdings = previous_cash, dict(previous_holdings)
        fees, traded = [], []
        for order in by_day[day]:
            require(
                order["direction"] in (0, 1)
                and all(
                    math.isfinite(float(order[name])) and order[name] >= 0
                    for name in ("deal_amount", "requested_amount", "trade_value", "fee")
                ),
                "ACCOUNTING_ORDER_VALUES",
            )
            amount, value, fee = order["deal_amount"], order["trade_value"], order["fee"]
            require(
                value == 0
                or (
                    order["price"] is not None
                    and math.isfinite(order["price"])
                    and order["price"] > 0
                    and math.isclose(value, amount * order["price"], rel_tol=1e-9, abs_tol=1e-6)
                ),
                "ACCOUNTING_ORDER_VALUE_PRICE",
            )
            code = order["instrument"]
            sign = 1 if order["direction"] == 1 else -1
            holdings[code] = holdings.get(code, 0.0) + sign * amount
            cash -= sign * value + fee
            fees.append(fee)
            traded.append(value)
        holdings = {code: amount for code, amount in holdings.items() if abs(amount) > 1e-6}
        require(
            set(holdings) == set(position["holdings"])
            and all(
                math.isclose(amount, position["holdings"][code], rel_tol=1e-10, abs_tol=1e-6)
                for code, amount in holdings.items()
            ),
            "ACCOUNTING_SHARE_FLOW",
        )
        require(
            math.isfinite(position["cash"])
            and position["cash"] >= -1e-6
            and math.isclose(cash, position["cash"], rel_tol=1e-10, abs_tol=1e-6),
            "ACCOUNTING_CASH_FLOW",
        )
        prices = position["close_prices"]
        require(
            set(prices) == set(holdings)
            and all(math.isfinite(value) and value > 0 for value in prices.values()),
            "ACCOUNTING_POSITIVE_HELD_CLOSE",
        )
        market_value = math.fsum(position["holdings"][code] * prices[code] for code in holdings)
        nav, row = position["cash"] + market_value, report.loc[instant]
        require(
            math.isclose(market_value, position["market_value"], rel_tol=1e-10, abs_tol=1e-6)
            and math.isclose(nav, position["net_asset_value"], rel_tol=1e-10, abs_tol=1e-6)
            and math.isclose(nav, row["account"], rel_tol=1e-10, abs_tol=1e-6)
            and math.isclose(
                nav, previous_nav * (1 + row["return"] - row["cost"]), rel_tol=1e-10, abs_tol=1e-6
            ),
            "ACCOUNTING_NET_NAV",
        )
        fee, traded_value = math.fsum(fees), math.fsum(traded)
        require(
            math.isclose(fee, row["cost"] * previous_nav, rel_tol=1e-9, abs_tol=1e-6)
            and math.isclose(
                traded_value, row["turnover"] * previous_nav, rel_tol=1e-9, abs_tol=1e-6
            ),
            "ACCOUNTING_COST_OR_TURNOVER",
        )
        daily_rows.append(
            {
                "session": day,
                "opening_cash": previous_cash,
                "closing_cash": position["cash"],
                "opening_nav": previous_nav,
                "closing_nav": nav,
                "fees": fee,
                "traded_value": traded_value,
                "holdings_count": len(holdings),
            }
        )
        previous_cash, previous_nav, previous_holdings = position["cash"], nav, holdings
    return {
        "daily": daily_rows,
        "total_fees": math.fsum(order["fee"] for order in orders),
        "cash_shares_nav_cost_turnover_reconciled": True,
        "engine_account_initializations": 1,
    }


def _save_sources(output: Path, sources: dict[str, str]) -> None:
    root = Path(__file__).resolve().parents[3]
    for name, expected in sources.items():
        raw = (root / name).read_bytes()
        from hashlib import sha256

        require(sha256(raw).hexdigest() == expected, "SOURCE_CHANGED_DURING_SNAPSHOT")
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(raw)


def _audit_holding_steps(
    positions: list[dict[str, Any]], orders: list[dict[str, Any]], steps: list[dict[str, Any]]
) -> None:
    previous: dict[str, int] = {}
    previous_amounts: dict[str, float] = {}
    require(
        [row["session"] for row in steps] == [row["session"] for row in positions],
        "HOLDING_STEP_CALENDAR",
    )
    for position, record in zip(positions, steps, strict=True):
        ages, amounts = dict(previous), dict(previous_amounts)
        for order in (row for row in orders if row["session"] == position["session"]):
            code, amount = order["instrument"], order["deal_amount"]
            amounts[code] = amounts.get(code, 0.0) + (
                amount if order["direction"] == 1 else -amount
            )
            if amounts[code] <= 1e-6:
                ages.pop(code, None)
        expected = {code: ages.get(code, 0) + 1 for code in position["holdings"]}
        require(record["holding_steps"] == expected, "HOLDING_STEPS_NOT_CONTINUOUS")
        previous, previous_amounts = expected, position["holdings"]


def _provider_price(provider: Path, calendar: list[str], code: str, day: str, field: str) -> float:
    path = provider / "features" / code.lower() / (field + ".day.bin")
    require(re.fullmatch(r"(?:SH|SZ)\d{6}", code) is not None, "PROVIDER_QUOTE_INSTRUMENT")
    with path.open("rb") as handle:
        raw = handle.read(4)
        require(len(raw) == 4, "PROVIDER_QUOTE_HEADER")
        first = struct.unpack("<f", raw)[0]
        require(
            math.isfinite(first) and first >= 0 and first == int(first), "PROVIDER_QUOTE_OFFSET"
        )
        offset = calendar.index(day) - int(first)
        require(offset >= 0, "PROVIDER_QUOTE_BEFORE_FIRST_ROW")
        handle.seek(4 * (offset + 1))
        raw = handle.read(4)
        require(len(raw) == 4, "PROVIDER_QUOTE_ROW_MISSING")
        return float(struct.unpack("<f", raw)[0])


def _audit_recorded_prices(
    root: Path, spec: dict[str, Any], positions: list[dict[str, Any]], orders: list[dict[str, Any]]
) -> None:
    calendar = spec["calendar"]
    instruments = set(spec["request"]["instruments"])
    for position in positions:
        require(set(position["holdings"]) <= instruments, "POSITION_OUTSIDE_LONG_UNIVERSE")
        for code, price in position["close_prices"].items():
            actual = _provider_price(
                root / "provider", calendar, code, position["session"], "close"
            )
            require(
                math.isfinite(actual)
                and actual > 0
                and math.isclose(price, actual, rel_tol=1e-10, abs_tol=1e-8),
                "HELD_MARK_NOT_ACTUAL_PROVIDER_CLOSE",
            )
    for order in orders:
        if order["trade_value"] <= 0:
            continue
        actual = _provider_price(
            root / "provider", calendar, order["instrument"], order["session"], "open"
        )
        require(
            math.isfinite(actual)
            and actual > 0
            and math.isclose(order["price"], actual, rel_tol=1e-10, abs_tol=1e-8),
            "DEAL_PRICE_NOT_ACTUAL_PROVIDER_OPEN",
        )


def run_long_backtest(
    *,
    version_root: Path,
    data_database: Path,
    registry: FactorRegistry,
    long_archive: Path,
    long_specification_sha256: str,
    reference_definition: dict[str, Any],
    budgets: dict[str, Any],
    output_root: Path,
    source_revision: str,
) -> dict[str, Any]:
    native.disabled()
    require(registry.read_only, "READ_ONLY_FACTOR_REGISTRY_REQUIRED")
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION_REQUIRED")
    checked = _budgets(budgets)
    output = parent._isolated_output(
        output_root,
        (
            Path(__file__).resolve().parents[3],
            version_root,
            data_database,
            registry.database,
            long_archive,
        ),
    )
    started = monotonic()
    run_id = "factor-long-backtest-" + uuid4().hex
    sources = source_snapshot()
    contract: dict[str, Any] | None = None

    def guard() -> None:
        _resources(output, checked, started)

    parent._write_json(
        output / "intent.json",
        signed(
            {
                **AUTHORITY,
                "schema_version": CONTRACT_SCHEMA,
                "run_id": run_id,
                "source_revision": source_revision,
                "execution_source_sha256": sources,
                "long_specification_sha256": long_specification_sha256,
                "budgets": checked,
                "automatic_retry": False,
                "started_at": datetime.now(UTC).isoformat(),
            }
        ),
    )
    try:
        guard()
        reference = validate_strategy(reference_definition, verify_runtime_source=True)
        manifest = parent.verify_long_archive(
            long_archive, specification_sha256=long_specification_sha256
        )
        spec = _parent_spec(long_archive, manifest, long_specification_sha256)
        binding = ready_dataset(version_root, data_database)
        require(binding == spec["data_binding"], "NEW_LONG_READY_BINDING_MISMATCH")
        reference_factor = reference["spec"]["factor_ref"]
        factor = registry.get(reference_factor)
        require(
            reference_factor in spec["request"]["ordered_factor_refs"]
            and factor
            == reference["factor_definition"]
            == spec["factor_definitions"][
                spec["request"]["ordered_factor_refs"].index(reference_factor)
            ],
            "NEW_LONG_FACTOR_BINDING",
        )
        schedule = _schedule(spec)
        require(
            len(schedule) * len(spec["request"]["instruments"]) * len(native.QUOTE_FIELDS)
            <= checked["quote_cells"],
            "QUOTE_CELL_BUDGET_EXCEEDED",
        )
        guard()
        prediction, labels = assemble_scores(
            long_archive=long_archive,
            manifest=manifest,
            spec=spec,
            factor_ref=reference_factor,
            budgets=checked,
            guard=guard,
        )
        config = native.native_config(reference)
        config["quote_limits"] = {"cells": checked["quote_cells"], "bytes": checked["quote_bytes"]}
        provider_inventory = copy_provider(version_root, output)
        scored_sessions = {str(day.date()) for day in prediction.index.get_level_values("datetime")}
        contract = signed(
            {
                **AUTHORITY,
                **POLICIES,
                "schema_version": CONTRACT_SCHEMA,
                "run_id": run_id,
                "parent_experiment_id": manifest["experiment_id"],
                "parent_specification_sha256": long_specification_sha256,
                "parent_manifest_sha256": file_hash(long_archive / "manifest.json"),
                "data_binding": binding,
                "factor_ref": reference_factor,
                "factor_definition_sha256": digest(factor),
                "reference_settings": {
                    "strategy_id": reference["strategy_id"],
                    "contract_sha256": reference["evidence_sha256"],
                    "evaluation_ref": reference["spec"]["evaluation_ref"],
                    "portfolio": reference["spec"]["portfolio"],
                    "execution": reference["spec"]["execution"],
                    "scope": POLICIES["reference_scope"],
                },
                "source_revision": source_revision,
                "execution_source_sha256": sources,
                "calendar_sha256": spec["calendar_sha256"],
                "schedule": schedule,
                "knowledge_mode": spec["request"]["knowledge_mode"],
                "label_policy": _label_policy(
                    spec["request"]["label_horizon_sessions"], spec["maturity_at"]
                ),
                "native_config": config,
                "budgets": checked,
                "provider_inventory_sha256": digest(provider_inventory),
                "selected_score_rows": len(prediction),
                "no_signal_sessions": [
                    item["session"] for item in schedule if item["session"] not in scored_sessions
                ],
                "limitations": native.LIMITATIONS,
            }
        )
        for name, value in (
            ("contract.json", contract),
            ("reference-definition.json", reference),
            ("factor-definition.json", factor),
            ("provider-inventory.json", provider_inventory),
        ):
            parent._write_json(output / name, value)
        prediction.to_frame().to_parquet(output / "predictions.parquet")
        labels.to_frame().to_parquet(output / "labels.parquet")
        _save_sources(output, sources)
        guard()
        report, positions, packages = native.execute_native(
            output / "provider", spec["request"]["instruments"], schedule, prediction, config
        )
        guard()
        orders = packages.pop("execution_orders")
        holding_steps = packages.pop("holding_steps_by_session")
        packages["execution_orders_sha256"] = digest(orders)
        packages["holding_steps_by_session_sha256"] = digest(holding_steps)
        accounting = audit_accounting(report, positions, orders, config["account"])
        metrics, diagnostics = _metrics(report, prediction, labels)
        report.to_parquet(output / "portfolio-report.parquet")
        for name, artifact in (
            ("positions.json", positions),
            ("execution-orders.json", orders),
            ("holding-steps.json", holding_steps),
            ("accounting.json", accounting),
            ("diagnostics.json", diagnostics),
        ):
            parent._write_json(output / name, artifact)
        _unchanged_parent(long_archive, manifest)
        require(
            ready_dataset(version_root, data_database) == binding
            and registry.get(reference_factor) == factor
            and source_snapshot() == sources
            and all(
                file_hash(output / name) == expected
                for name, expected in provider_inventory.items()
            ),
            "SOURCE_OR_READY_CHANGED_DURING_EXECUTION",
        )
        result = signed(
            {
                **AUTHORITY,
                **POLICIES,
                "schema_version": RESULT_SCHEMA,
                "run_id": run_id,
                "contract_sha256": contract["evidence_sha256"],
                "parent_experiment_id": manifest["experiment_id"],
                "parent_specification_sha256": long_specification_sha256,
                "parent_manifest_sha256": contract["parent_manifest_sha256"],
                "data_binding": binding,
                "factor_ref": reference_factor,
                "execution_source_revision": source_revision,
                "execution_source_sha256": sources,
                "provider_inventory_sha256": digest(provider_inventory),
                "schedule": schedule,
                "executed_sessions": len(report),
                "selected_score_rows": len(prediction),
                "metrics": metrics,
                "total_fees": accounting["total_fees"],
                "native_accounting": {
                    key: value for key, value in accounting.items() if key != "daily"
                },
                "packages": packages,
                "continuous_native_backtest_calls": 1,
                "state": "COMPLETE_NONPRODUCTION_DIAGNOSTIC",
                "limitations": native.LIMITATIONS,
                "elapsed_seconds": monotonic() - started,
                "process_peak_rss_bytes": _peak_rss(),
                "completed_at": datetime.now(UTC).isoformat(),
            }
        )
        parent._write_json(output / "result.json", result)
        archive_manifest = signed(
            {
                **AUTHORITY,
                "schema_version": ARCHIVE_SCHEMA,
                "run_id": run_id,
                "files": {
                    path.relative_to(output).as_posix(): file_hash(path)
                    for path in output.rglob("*")
                    if path.is_file()
                },
            }
        )
        _verify_output(
            output, archive_manifest, long_archive, long_specification_sha256, manifest=manifest
        )
        guard()
        parent._write_json(output / "manifest.json", archive_manifest)
        guard()
        return result
    except Exception as error:
        if (output / "manifest.json").exists():
            (output / "manifest.json").unlink()
        context_sha = None
        if isinstance(error, native.HeldMarkUnavailable):
            rejection = signed(
                {
                    **AUTHORITY,
                    "schema_version": FAILURE_SCHEMA,
                    "run_id": run_id,
                    "contract_sha256": contract["evidence_sha256"] if contract else None,
                    "parent_specification_sha256": long_specification_sha256,
                    "context": error.context,
                    "automatic_retry": False,
                }
            )
            parent._write_json(output / "rejected-execution-context.json", rejection)
            context_sha = rejection["evidence_sha256"]
        parent._write_json(
            output / "failure.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": FAILURE_SCHEMA,
                    "state": "FAILED_NO_ACCEPTED_BACKTEST_RESULT",
                    "run_id": run_id,
                    "contract_sha256": contract["evidence_sha256"] if contract else None,
                    "parent_specification_sha256": long_specification_sha256,
                    "rejected_context_sha256": context_sha,
                    "accepted_nav": None,
                    "error_class": type(error).__name__,
                    "error_code": str(error) if re.fullmatch(r"[A-Z_0-9]+", str(error)) else None,
                    "automatic_retry": False,
                    "failed_at": datetime.now(UTC).isoformat(),
                }
            ),
        )
        raise


def _frame(path: Path, *, rows: int, physical_bytes: int) -> Any:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    require(
        parquet.metadata.num_rows <= rows
        and parquet.metadata.num_columns <= 32
        and sum(
            parquet.metadata.row_group(index).total_byte_size
            for index in range(parquet.metadata.num_row_groups)
        )
        <= physical_bytes,
        "OUTPUT_PARQUET_DECODE_BUDGET",
    )
    return parquet.read().to_pandas()


def _verify_output(
    root: Path,
    archive: dict[str, Any],
    long_archive: Path,
    expected: str,
    *,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    require(not (root / "failure.json").exists(), "FAILED_OUTPUT_NOT_ACCEPTED")
    verify_signed(archive)
    contract = parent._read_json(root / "contract.json")
    result = parent._read_json(root / "result.json")
    for value in (contract, result, archive):
        verify_signed(value)
        require(
            all(
                type(value.get(key)) is type(item) and value.get(key) == item
                for key, item in AUTHORITY.items()
            ),
            "ARCHIVE_AUTHORITY",
        )
    require(
        contract["schema_version"] == CONTRACT_SCHEMA
        and result["schema_version"] == RESULT_SCHEMA
        and archive["schema_version"] == ARCHIVE_SCHEMA
        and archive["run_id"] == result["run_id"] == contract["run_id"]
        and result["contract_sha256"] == contract["evidence_sha256"]
        and result["state"] == "COMPLETE_NONPRODUCTION_DIAGNOSTIC"
        and result["continuous_native_backtest_calls"] == 1
        and result["packages"]["continuous_native_backtest_calls"] == 1
        and result["packages"]["pyqlib"] == "0.9.7"
        and result["packages"]["held_marks_checked_before_account_update"] is True
        and result["limitations"] == contract["limitations"] == native.LIMITATIONS
        and all(
            type(value.get(key)) is type(item) and value.get(key) == item
            for value in (result, contract)
            for key, item in POLICIES.items()
        ),
        "ARCHIVE_SCOPE_OR_CONTRACT",
    )
    budgets = _budgets(contract["budgets"])
    files = archive["files"]
    require(isinstance(files, dict) and 1 <= len(files) <= 50_200, "ARCHIVE_FILE_COUNT_BOUND")
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    require(actual - {"manifest.json"} == set(files), "ARCHIVE_INVENTORY_MISMATCH")
    require(parent._physical_usage(root) <= budgets["output_bytes"], "ARCHIVE_OUTPUT_BYTE_BOUND")
    for name, checksum in files.items():
        path = root / name
        require(
            path.resolve().is_relative_to(root.resolve())
            and not any(p.is_symlink() for p in (path, *path.parents))
            and file_hash(path) == checksum,
            "ARCHIVE_PHYSICAL_HASH",
        )
    if manifest is None:
        manifest = parent.verify_long_archive(long_archive, specification_sha256=expected)
    _unchanged_parent(long_archive, manifest)
    spec = _parent_spec(long_archive, manifest, expected)
    require(
        contract["parent_manifest_sha256"]
        == result["parent_manifest_sha256"]
        == file_hash(long_archive / "manifest.json")
        and contract["parent_experiment_id"]
        == result["parent_experiment_id"]
        == manifest["experiment_id"]
        and contract["parent_specification_sha256"]
        == result["parent_specification_sha256"]
        == expected
        and contract["data_binding"] == result["data_binding"] == spec["data_binding"]
        and contract["schedule"] == result["schedule"] == _schedule(spec)
        and contract["calendar_sha256"] == spec["calendar_sha256"]
        and contract["knowledge_mode"] == spec["request"]["knowledge_mode"]
        and contract["label_policy"]
        == _label_policy(spec["request"]["label_horizon_sessions"], spec["maturity_at"]),
        "LONG_PARENT_BINDING",
    )
    reference = validate_strategy(
        parent._read_json(root / "reference-definition.json"), verify_runtime_source=False
    )
    factor = parent._read_json(root / "factor-definition.json")
    require(
        contract["factor_ref"] == result["factor_ref"] == reference["spec"]["factor_ref"]
        and factor == reference["factor_definition"]
        and digest(factor) == contract["factor_definition_sha256"]
        and contract["reference_settings"]
        == {
            "strategy_id": reference["strategy_id"],
            "contract_sha256": reference["evidence_sha256"],
            "evaluation_ref": reference["spec"]["evaluation_ref"],
            "portfolio": reference["spec"]["portfolio"],
            "execution": reference["spec"]["execution"],
            "scope": POLICIES["reference_scope"],
        },
        "SETTINGS_REFERENCE_MISMATCH",
    )
    # native_config's runtime-source requirement remains on execution. An archive
    # can be verified after a release changes, against its saved source bytes.
    expected_config = native.native_settings_config(
        reference["spec"]["portfolio"], reference["spec"]["execution"]
    )
    expected_config["quote_limits"] = {
        "cells": budgets["quote_cells"],
        "bytes": budgets["quote_bytes"],
    }
    # JSON round trips convert the exchange's two tuples to lists.
    require(
        contract["native_config"] == json.loads(json.dumps(expected_config)),
        "FROZEN_NATIVE_CONFIG_MISMATCH",
    )
    sources = contract["execution_source_sha256"]
    require(
        set(sources) == set(SOURCES)
        and sources == result["execution_source_sha256"]
        and result["execution_source_revision"] == contract["source_revision"]
        and all(file_hash(root / "source" / name) == checksum for name, checksum in sources.items())
        and all(
            sources[name] == checksum for name, checksum in reference["source"]["files"].items()
        ),
        "ARCHIVED_SOURCE_BINDING",
    )
    require(
        all(
            sources["src/qtrade/" + name] == checksum
            for name, checksum in spec["runtime_source_sha256"].items()
        )
        and all(
            sources[name] == checksum for name, checksum in spec["parent_source_sha256"].items()
        ),
        "PARENT_EXECUTION_SOURCE_MISMATCH",
    )
    inventory = parent._read_json(root / "provider-inventory.json")
    require(
        digest(inventory)
        == contract["provider_inventory_sha256"]
        == result["provider_inventory_sha256"]
        and all(
            name.startswith("provider/") and files.get(name) == checksum
            for name, checksum in inventory.items()
        ),
        "PROVIDER_INVENTORY_BINDING",
    )
    prediction, labels = assemble_scores(
        long_archive=long_archive,
        manifest=manifest,
        spec=spec,
        factor_ref=contract["factor_ref"],
        budgets=budgets,
        provider_inventory=inventory,
    )
    saved_prediction = _frame(
        root / "predictions.parquet",
        rows=budgets["score_rows"],
        physical_bytes=budgets["score_bytes"],
    )
    saved_labels = _frame(
        root / "labels.parquet", rows=budgets["score_rows"], physical_bytes=budgets["score_bytes"]
    )
    require(
        list(saved_prediction) == ["score"]
        and list(saved_labels) == ["label"]
        and saved_prediction["score"].equals(prediction)
        and saved_labels["label"].equals(labels)
        and contract["selected_score_rows"] == result["selected_score_rows"] == len(prediction),
        "LONG_SCORE_REPLAY_MISMATCH",
    )
    scored_sessions = {str(day.date()) for day in prediction.index.get_level_values("datetime")}
    require(
        contract["no_signal_sessions"]
        == [
            row["session"] for row in contract["schedule"] if row["session"] not in scored_sessions
        ],
        "NO_SIGNAL_POLICY_REPLAY_MISMATCH",
    )
    report = _frame(root / "portfolio-report.parquet", rows=2520, physical_bytes=16_000_000)
    require(
        [str(day.date()) for day in report.index]
        == [row["execution_session"] for row in contract["schedule"]]
        and len(report) == result["executed_sessions"],
        "EXECUTION_CALENDAR_MISMATCH",
    )
    positions = parent._read_json(root / "positions.json")
    orders = parent._read_json(root / "execution-orders.json")
    steps = parent._read_json(root / "holding-steps.json")
    _audit_holding_steps(positions, orders, steps)
    _audit_recorded_prices(root, spec, positions, orders)
    accounting = audit_accounting(report, positions, orders, contract["native_config"]["account"])
    metrics, diagnostics = _metrics(report, prediction, labels)
    require(
        accounting == parent._read_json(root / "accounting.json")
        and result["total_fees"] == accounting["total_fees"]
        and result["native_accounting"]
        == {key: value for key, value in accounting.items() if key != "daily"}
        and result["metrics"] == metrics
        and parent._read_json(root / "diagnostics.json") == diagnostics
        and result["packages"]["execution_orders_sha256"] == digest(orders)
        and result["packages"]["holding_steps_by_session_sha256"] == digest(steps)
        and [row["session"] for row in steps] == [row["session"] for row in positions]
        and all(
            set(step["holding_steps"]) == set(position["holdings"])
            and all(type(count) is int and count >= 1 for count in step["holding_steps"].values())
            for step, position in zip(steps, positions, strict=True)
        ),
        "NATIVE_ACCOUNTING_OR_METRICS_REPLAY_MISMATCH",
    )
    return dict(result)


def verify_long_backtest(
    root: Path, *, long_archive: Path, long_specification_sha256: str
) -> dict[str, Any]:
    """Verify saved sources, parent evidence, scores, metrics and account identities.

    This does not rerun Qlib or certify historical market/PIT truth. The explicit
    original parent archive remains a required dependency of this small run.
    """
    return _verify_output(
        root, parent._read_json(root / "manifest.json"), long_archive, long_specification_sha256
    )
