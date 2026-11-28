"""Independent continuous native-Qlib portfolios over one explicit benchmark.

The old native engine, Worker, Exchange implementation, source inventories and
account owners are unchanged. Reuse their strict quote/held-mark and complete
cash/share/NAV/fee/turnover/age/recorded-price audits. Only allocation, directional
prior-close order generation and this new versioned research archive are added.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
from datetime import UTC, datetime
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import execution_context
from qtrade.research import factor_long_backtest as replay
from qtrade.research import factor_strategy_backtest as original
from qtrade.research import qlib_benchmark_strategies as strategies
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_publication import verify_signed
from qtrade.research.workflow import canonical, digest

SCHEMA = "qtrade.qlib-benchmark-portfolio.v1"
MAX_FILE_BYTES = 64 * 1024**2
MAX_OUTPUT_BYTES = 256 * 1024**2
MAX_ROWS = 200_000
PROVIDER_FILE_LIMIT = 50_000
PROVIDER_BYTE_LIMIT = 2 * 1024**3
MINIMUM_IC_PAIRS = 30
SOURCES = tuple(
    sorted(
        {
            *replay.SOURCES,
            execution_context.SOURCE,
            "src/qtrade/research/library_benchmark.py",
            "src/qtrade/research/qlib_benchmark_strategies.py",
            "src/qtrade/research/qlib_benchmark_portfolio.py",
            "scripts/run_qlib_benchmark_portfolio.py",
        }
    )
)
LIMITATIONS = [
    *original.LIMITATIONS,
    "EXECUTION_DAY_NATIVE_LIMIT_CAPACITY_LOT_FACTOR_AND_TOPK_OPEN_SIZING_ARE_REPLAY_INFORMATION",
    "WEIGHTED_TARGETS_AND_QUANTITIES_USE_SIGNAL_DAY_CLOSE_NO_STALE_PRICE_FALLBACK",
    "TOPK_ORDINAL_BRIDGE_ONLY_TOTAL_ORDER_TIES_RAW_PREDICTIONS_RETAINED_FOR_IC",
    "WEIGHTED_TOP20_REBALANCE_HAS_NO_DROPOUT_MEMBERSHIP_EQUIVALENCE_CLAIM",
    "UNDERAGE_LOCKS_AND_NATIVE_PARTIAL_FILLS_CAN_CAUSE_REPORTED_TARGET_DEVIATIONS",
    "SINGLE_NAME_CAP_IS_PRIOR_CLOSE_TARGET_NOT_GUARANTEED_REALIZED_NAV_WEIGHT",
    "ALL_DECLARED_STRATEGIES_RETAINED_NO_OBSERVED_TEST_SELECTION",
]


def require(condition: bool, code: str) -> None:
    strategies.require(condition, code)


def _library() -> Any:
    return import_module("qtrade.research.library_benchmark")


def _write(path: Path, value: Any) -> None:
    with path.open("xb") as handle:
        handle.write(canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def _read(path: Path) -> Any:
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_FILE_BYTES,
        "ARCHIVE_DOCUMENT_BOUND",
    )

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        require(len(dict(items)) == len(items), "DUPLICATE_JSON_KEY")
        return dict(items)

    return json.loads(path.read_bytes(), object_pairs_hook=pairs)


def _frame(path: Path) -> Any:
    require(
        path.is_file()
        and path.stat().st_size <= MAX_FILE_BYTES
        and not any(part.is_symlink() for part in (path, *path.parents)),
        "PARQUET_PHYSICAL_BOUND_OR_ALIAS",
    )
    return replay._frame(path, rows=MAX_ROWS, physical_bytes=MAX_FILE_BYTES)


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {name: file_hash(root / name) for name in SOURCES}


def _provider_pins(root: Path) -> dict[str, str]:
    """Bind the original copied binary provider, not just its contract label."""
    manifest = _read(root / "manifest.json")
    verify_signed(manifest)
    entry = manifest["files"]["preparation.json"]
    path = root / "preparation.json"
    require(
        file_hash(path) == entry["sha256"] and path.stat().st_size == entry["bytes"],
        "BENCHMARK_PREPARATION_HASH",
    )
    pins = _read(path)["provider_files"]
    require(
        type(pins) is dict and 1 <= len(pins) <= PROVIDER_FILE_LIMIT, "PROVIDER_INVENTORY_BOUND"
    )
    actual: set[str] = set()
    total_bytes = 0
    for path in (root / "provider").rglob("*"):
        require(not path.is_symlink(), "PROVIDER_PATH_ALIAS")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
            total_bytes += path.stat().st_size
            require(
                len(actual) <= PROVIDER_FILE_LIMIT and total_bytes <= PROVIDER_BYTE_LIMIT,
                "ORIGINAL_PROVIDER_COPY_BUDGET",
            )
    require(set(pins) == actual, "PROVIDER_INVENTORY_DRIFT")
    for name, identity in pins.items():
        target = root / name
        require(
            name.startswith("provider/")
            and target.resolve().is_relative_to(root.resolve())
            and not any(p.is_symlink() for p in (target, *target.parents))
            and file_hash(target) == identity,
            "PROVIDER_BYTES_CHANGED",
        )
    return dict(pins)


def _load(
    benchmark_root: Path, expected: str | None, score_path: Path, segment: str
) -> tuple[dict[str, Any], list[Any], Any, Any, Any]:
    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]

    library = _library()
    contract = library.read_contract(benchmark_root, expected_sha256=expected)
    require(
        contract["portfolio"]
        == {
            "topk": 20,
            "n_drop": 2,
            "hold_thresh": 2,
            "risk_degree": "0.8",
            "initial_cash": "1000000",
        },
        "FROZEN_COMMON_PORTFOLIO",
    )
    require(
        contract["execution"]
        == {
            "buy_cost_bps": "8",
            "sell_cost_bps": "13",
            "min_cost": "5",
            "trade_unit": 100,
            "deal_price": "open",
        },
        "FROZEN_COMMON_EXECUTION",
    )
    schedule = library.schedule(contract, segment)
    require(0 < len(schedule) <= 2520, "EMPTY_OR_UNBOUNDED_EXECUTION_SCHEDULE")
    require(
        all(
            row["session"] < row["execution_session"]
            and datetime.fromisoformat(row["decision_at"])
            < datetime.fromisoformat(row["execution_at"])
            for row in schedule
        ),
        "SIGNAL_EXECUTION_CLOCKS",
    )
    frame = _frame(score_path)
    require(
        list(frame.columns) == ["score"]
        and set(frame.index.names) == {"datetime", "instrument"}
        and not frame.index.has_duplicates
        and str(frame["score"].dtype) == "float64",
        "FROZEN_FLOAT64_SCORE_INDEX",
    )
    score = frame["score"].reorder_levels(["datetime", "instrument"]).sort_index()
    eligible = library.load_eligibility(benchmark_root)
    if hasattr(eligible, "columns"):
        require(len(eligible.columns) == 1, "ELIGIBILITY_SHAPE")
        eligible = eligible.iloc[:, 0]
    eligible = eligible.reorder_levels(["datetime", "instrument"]).sort_index()
    require(eligible.dtype == bool and not eligible.index.has_duplicates, "BOOLEAN_ELIGIBILITY")
    days = pd.to_datetime([row["session"] for row in schedule])
    mask = eligible[eligible.index.get_level_values("datetime").isin(days)]
    expected_index = mask[mask].index
    prediction = score.reindex(expected_index)
    require(
        len(prediction) > 0 and np.isfinite(prediction.to_numpy()).all(),
        "COMPLETE_COMMON_ELIGIBLE_SCORE_GRID_REQUIRED",
    )
    require(
        set(score.index.get_level_values("instrument")) <= set(contract["instruments"]),
        "SCORE_OUTSIDE_BENCHMARK_UNIVERSE",
    )
    prediction.name = "score"
    labels = library.load_labels(benchmark_root)
    if hasattr(labels, "columns"):
        require(len(labels.columns) == 1, "LABEL_SHAPE")
        labels = labels.iloc[:, 0]
    labels = labels.reorder_levels(["datetime", "instrument"]).reindex(prediction.index)
    end = next(row["end"] for row in contract["segments"] if row["name"] == segment)
    purged = {pd.Timestamp(row["session"]) for row in schedule if row["execution_session"] > end}
    labels.loc[labels.index.get_level_values("datetime").isin(purged)] = math.nan
    labels.name = "label"
    raw = library.load_raw_closes(benchmark_root)[["close"]]
    raw = raw.reorder_levels(["datetime", "instrument"]).sort_index()
    require(
        not raw.index.has_duplicates and str(raw["close"].dtype) == "float64",
        "RAW_CLOSE_HISTORY_SHAPE",
    )
    return contract, schedule, prediction, labels, raw


def _execute(
    provider: Path,
    contract: dict[str, Any],
    schedule: list[Any],
    prediction: Any,
    raw: Any,
    strategy_id: str,
) -> tuple[Any, list[Any], dict[str, Any]]:
    import numpy as np
    import pandas as pd

    qlib = import_module("qlib")
    require(qlib.__version__ == "0.9.7", "AUDITED_QLIB_0_9_7_REQUIRED")
    qlib.init(
        provider_uri=str(provider),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    instruments = contract["instruments"]
    days = [row["execution_session"] for row in schedule]
    quote_days = sorted({*days, *(row["session"] for row in schedule)})
    quotes = import_module("qlib.data").D.features(
        instruments, original.QUOTE_FIELDS, start_time=quote_days[0], end_time=quote_days[-1]
    )
    require(
        len(instruments) * len(quote_days) * len(original.QUOTE_FIELDS) <= 4_000_000
        and int(quotes.memory_usage(index=True, deep=True).sum()) <= MAX_FILE_BYTES,
        "QUOTE_BUDGET",
    )
    intervals: dict[str, list[tuple[str, str]]] = {}
    for line in (provider / "instruments/workflow_supported.txt").read_text().splitlines():
        code, start, end = line.split("\t")
        intervals.setdefault(code, []).append((start, end))
    quotes, restrictions = original.restrict_absent_quotes(
        quotes, instruments, quote_days, intervals
    )
    expected_quotes, _ = original.restrict_absent_quotes(
        _library().load_quotes(provider.parent), instruments, quote_days, intervals
    )
    require(
        quotes.index.equals(expected_quotes.index)
        and np.allclose(
            quotes[original.QUOTE_FIELDS].to_numpy(),
            expected_quotes[original.QUOTE_FIELDS].to_numpy(),
            rtol=0,
            atol=0,
            equal_nan=True,
        ),
        "PROVIDER_QUOTE_SNAPSHOT_MISMATCH",
    )
    exchange_module = import_module("qlib.backtest.exchange")
    executor_module = import_module("qlib.backtest.executor")
    execution_orders: list[dict[str, Any]] = []
    decision_audit: list[dict[str, Any]] = []

    exchange_base: Any = exchange_module.Exchange
    executor_base: Any = executor_module.SimulatorExecutor

    class RestrictedExchange(exchange_base):  # type: ignore[misc]
        quote_df: Any

        def get_quote_from_qlib(self) -> None:
            super().get_quote_from_qlib()
            self.quote_df, actual = original.restrict_absent_quotes(
                self.quote_df, instruments, quote_days, intervals
            )
            require(actual == restrictions, "EXCHANGE_RELOAD_RESTRICTION_DRIFT")
            for row in actual:
                self.quote_df.loc[
                    (row["instrument"], pd.Timestamp(row["session"])), ["limit_buy", "limit_sell"]
                ] = True

    class MarkedExecutor(executor_base):  # type: ignore[misc]
        def _collect_data(self, trade_decision: Any, level: int = 0) -> Any:
            result, details = super()._collect_data(trade_decision, level)
            day, _ = self.trade_calendar.get_step_time()
            for order, value, fee, price in result:
                require(
                    all(
                        math.isfinite(float(v)) and v >= 0 for v in (value, fee, order.deal_amount)
                    ),
                    "NONFINITE_NATIVE_DEAL",
                )
                require(
                    value == 0 or math.isfinite(float(price)) and price > 0,
                    "NONFINITE_NATIVE_PRICE",
                )
                execution_orders.append(
                    {
                        "session": str(day.date()),
                        "instrument": order.stock_id,
                        "direction": int(order.direction),
                        "requested_amount": float(order.amount),
                        "deal_amount": float(order.deal_amount),
                        "trade_value": float(value),
                        "fee": float(fee),
                        "price": float(price) if math.isfinite(float(price)) else None,
                        "factor": float(order.factor) if order.factor is not None else None,
                    }
                )
            original.marked_holdings(self.trade_account.current_position, day, quotes)
            return result, details

    exchange = RestrictedExchange(
        start_time=quote_days[0],
        end_time=quote_days[-1],
        codes=instruments,
        subscribe_fields=original.QUOTE_FIELDS,
        freq="day",
        deal_price="open",
        trade_unit=100,
        limit_threshold=("$buy_block", "$sell_block"),
        volume_threshold=("cum", "$capacity"),
        open_cost=0.0008,
        close_cost=0.0013,
        min_cost=5.0,
        impact_cost=0.0,
    )
    strategy = strategies.build_strategy(strategy_id, prediction, quotes, raw, decision_audit)
    try:
        report, positions = import_module("qlib.contrib.evaluate").backtest_daily(
            start_time=days[0],
            end_time=days[-1],
            strategy=strategy,
            account=1_000_000.0,
            benchmark=pd.Series(0.0, index=pd.to_datetime(days)),
            exchange_kwargs={"exchange": exchange},
            executor=MarkedExecutor(
                time_per_step="day", generate_portfolio_metrics=True, trade_type="serial"
            ),
        )
    except original.HeldMarkUnavailable as error:
        error.context.update(execution_orders=execution_orders, decisions=decision_audit)
        raise
    except Exception as error:
        error.qtrade_benchmark_context = {  # type: ignore[attr-defined]
            "execution_orders": execution_orders,
            "decisions": decision_audit,
            "accepted_nav": None,
            "automatic_retry": False,
        }
        raise
    original.validate_portfolio_report(report, days)
    holdings = [
        original.marked_holdings(position, day, quotes) for day, position in positions.items()
    ]
    ages = [
        {
            "session": str(day.date()),
            "holding_steps": {
                code: int(position.get_stock_count(code, bar="day"))
                for code in sorted(position.get_stock_list())
            },
        }
        for day, position in positions.items()
    ]
    packages: dict[str, Any] = {name: version(name) for name in ("pyqlib", "pandas", "numpy")}
    for name in (
        "qlib.contrib.strategy.signal_strategy",
        "qlib.contrib.strategy.order_generator",
        "qlib.backtest.exchange",
        "qlib.backtest.executor",
        "qlib.backtest.account",
        "qlib.backtest.position",
        "qlib.backtest.decision",
    ):
        packages[name + ".source_sha256"] = file_hash(Path(inspect.getfile(import_module(name))))
    packages.update(
        continuous_native_backtest_calls=1,
        engine_account_initializations=1,
        held_marks_checked_before_account_update=True,
        execution_orders=execution_orders,
        holding_steps=ages,
        decisions=decision_audit,
        quote_frame=quotes,
        absent_quote_restrictions=restrictions,
    )
    return report, holdings, packages


def benchmark_metrics(
    report: Any, prediction: Any, labels: Any, purged_sessions: set[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Keep original finance metrics, but enforce the new common30-pair IC policy."""
    import numpy as np
    import pandas as pd

    metrics, _ = replay._metrics(report, prediction, labels)
    days: list[dict[str, Any]] = []
    for day, scores in prediction.groupby(level="datetime", sort=True):
        paired = pd.concat(
            [scores.rename("score"), labels.reindex(scores.index).rename("label")], axis=1
        )
        usable = paired.loc[np.isfinite(paired.to_numpy()).all(axis=1)]
        reason = (
            "SEGMENT_ENDPOINT_PURGED"
            if str(day.date()) in purged_sessions
            else "INSUFFICIENT_PAIRS"
            if len(usable) < MINIMUM_IC_PAIRS
            else "CONSTANT_PREDICTION"
            if usable["score"].nunique() < 2
            else "CONSTANT_LABEL"
            if usable["label"].nunique() < 2
            else None
        )
        ic = float(usable["score"].corr(usable["label"])) if reason is None else None
        rank = (
            float(
                usable["score"].rank(method="average").corr(usable["label"].rank(method="average"))
            )
            if reason is None
            else None
        )
        if reason is None and (
            ic is None or rank is None or not math.isfinite(ic) or not math.isfinite(rank)
        ):
            reason, ic, rank = "NONFINITE_CORRELATION", None, None
        days.append(
            {
                "session": str(day.date()),
                "prediction_rows": len(scores),
                "valid_pairs": len(usable),
                "reason": reason,
                "ic": ic,
                "rank_ic": rank,
            }
        )
    counts = {}
    for key in ("ic", "rank_ic"):
        values = [float(row[key]) for row in days if row[key] is not None]
        metrics[key] = math.fsum(values) / len(values) if values else None
        counts[key + "_valid_days"] = len(values)
    return metrics, {"minimum_pairs": MINIMUM_IC_PAIRS, **counts, "days": days}


def _audit(
    root: Path, benchmark_root: Path, contract: dict[str, Any], bench: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    report = _frame(root / "portfolio-report.parquet")
    positions, orders, ages = (
        _read(root / name)
        for name in ("positions.json", "execution-orders.json", "holding-steps.json")
    )
    original.validate_portfolio_report(
        report, [row["execution_session"] for row in contract["schedule"]]
    )
    replay._audit_holding_steps(positions, orders, ages)
    replay._audit_recorded_prices(
        benchmark_root,
        {"calendar": bench["calendar"], "request": {"instruments": bench["instruments"]}},
        positions,
        orders,
    )
    accounting = replay.audit_accounting(report, positions, orders, 1_000_000.0)
    predictions = _frame(root / "predictions.parquet")["score"]
    labels = _frame(root / "labels.parquet")["label"]
    end = next(row["end"] for row in bench["segments"] if row["name"] == contract["segment"])
    purged = {row["session"] for row in contract["schedule"] if row["execution_session"] > end}
    metrics, diagnostics = benchmark_metrics(report, predictions, labels, purged)
    quotes = _frame(root / "quotes.parquet")
    raw = _frame(root / "raw-closes.parquet")
    quote_days = sorted(
        {
            *(row["session"] for row in contract["schedule"]),
            *(row["execution_session"] for row in contract["schedule"]),
        }
    )
    intervals: dict[str, list[tuple[str, str]]] = {}
    for line in (
        (benchmark_root / "provider/instruments/workflow_supported.txt").read_text().splitlines()
    ):
        code, start, end = line.split("\t")
        intervals.setdefault(code, []).append((start, end))
    expected_quotes, _ = original.restrict_absent_quotes(
        _library().load_quotes(benchmark_root), bench["instruments"], quote_days, intervals
    )
    require(quotes.equals(expected_quotes), "ARCHIVED_QUOTES_NOT_ORIGINAL_BENCHMARK")
    decisions = _read(root / "decisions.json")
    require(
        [row["session"] for row in decisions]
        == [row["execution_session"] for row in contract["schedule"]],
        "DAILY_DECISION_CALENDAR",
    )
    policy = contract["strategy"]
    prior_holdings: dict[str, float] = {}
    prior_cash = 1_000_000.0
    previous_ages: dict[str, int] = {}
    for step, (row, position, decision) in enumerate(zip(ages, positions, decisions, strict=True)):
        scheduled = contract["schedule"][step]
        import pandas as pd

        signal_day = pd.Timestamp(scheduled["session"])
        require(
            decision["signal_session"] == scheduled["session"]
            and decision["rebalance"] == (step % policy["rebalance_sessions"] == 0),
            "DECISION_CAUSAL_SCHEDULE",
        )
        if policy["strategy_id"] != "topk_dropout":
            selected = predictions[predictions.index.get_level_values("datetime") == signal_day]
            if decision["rebalance"] and len(selected):
                weights, evidence = strategies.target_weights(
                    selected.droplevel("datetime"), raw, signal_day, policy["strategy_id"]
                )
                symbols = set(prior_holdings) | set(weights)
                closes = {code: float(quotes.loc[(code, signal_day), "$close"]) for code in symbols}
                plan = strategies.plan_amounts(
                    holdings=prior_holdings,
                    cash=prior_cash,
                    ages=previous_ages,
                    weights=weights,
                    closes=closes,
                )
                require(
                    all(decision.get(key) == value for key, value in {**evidence, **plan}.items()),
                    "PRIOR_ONLY_TARGET_REPLAY",
                )
                expected_intents = {
                    code: amount - prior_holdings.get(code, 0)
                    for code, amount in plan["targets"].items()
                    if abs(amount - prior_holdings.get(code, 0)) > 1e-8
                }
                submitted = [order for order in orders if order["session"] == row["session"]]
                require(
                    len(submitted) == len(expected_intents)
                    and all(
                        order["instrument"] in expected_intents
                        and order["direction"] == int(expected_intents[order["instrument"]] > 0)
                        and math.isclose(
                            order["requested_amount"],
                            abs(expected_intents[order["instrument"]]),
                            rel_tol=1e-12,
                            abs_tol=1e-8,
                        )
                        for order in submitted
                    ),
                    "DIRECTIONAL_NATIVE_ORDER_REPLAY",
                )
            else:
                require(
                    not any(order["session"] == row["session"] for order in orders),
                    "NONREBALANCE_OR_NO_SIGNAL_HAS_ORDERS",
                )
        dealt: dict[str, float] = {}
        for order in orders:
            if order["session"] != row["session"]:
                continue
            value, fee = order["trade_value"], order["fee"]
            expected_fee = (
                max(value * (0.0008 if order["direction"] else 0.0013), 5) if value else 0
            )
            require(math.isclose(fee, expected_fee, rel_tol=1e-9, abs_tol=1e-6), "NATIVE_FEE_RULE")
            if value > 0:
                code = order["instrument"]
                quote = quotes.loc[(code, pd.Timestamp(order["session"]))]
                require(
                    quote["$buy_block" if order["direction"] else "$sell_block"] == 0,
                    "DIRECTIONAL_BLOCK_BYPASSED",
                )
                dealt[code] = dealt.get(code, 0) + order["deal_amount"]
                require(dealt[code] <= float(quote["$capacity"]) + 1e-6, "NATIVE_CAPACITY_BYPASSED")
                if order["direction"] or not math.isclose(
                    order["deal_amount"], prior_holdings.get(code, 0), rel_tol=1e-12, abs_tol=1e-6
                ):
                    lots = order["deal_amount"] * order["factor"] / 100
                    require(
                        math.isclose(lots, round(lots), rel_tol=1e-10, abs_tol=1e-6),
                        "NATIVE_TRADE_UNIT_BYPASSED",
                    )
            if (
                order["session"] == row["session"]
                and order["direction"] == 0
                and order["deal_amount"] > 0
            ):
                require(previous_ages.get(order["instrument"], 0) >= 2, "ACTUAL_UNDERAGE_SELL")
        previous_ages = row["holding_steps"]
        prior_holdings, prior_cash = position["holdings"], position["cash"]
    return accounting, metrics, diagnostics


def run_portfolio(
    *,
    benchmark_root: Path,
    benchmark_sha256: str | None,
    score_path: Path,
    algorithm_id: str,
    strategy_id: str,
    segment: str,
    output_root: Path,
    source_revision: str,
) -> dict[str, Any]:
    """One algorithm/strategy/segment, one new native continuous account, no fitting."""
    original.disabled()
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", algorithm_id) is not None
        and re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None,
        "RUN_IDENTITY",
    )
    policy = strategies.specification(strategy_id)
    require(not output_root.exists(), "OUTPUT_MUST_BE_NEW")
    output_root.mkdir(parents=True, exist_ok=False)
    run_id = "qlib-benchmark-portfolio-" + uuid4().hex
    try:
        context = execution_context.capture()
        sources = _sources()
        bench, schedule, prediction, labels, raw = _load(
            benchmark_root, benchmark_sha256, score_path, segment
        )
        provider_pins = _provider_pins(benchmark_root)
        benchmark_pin, score_pin = (
            file_hash(benchmark_root / "contract.json"),
            file_hash(score_path),
        )
        contract = signed(
            {
                **AUTHORITY,
                "schema_version": SCHEMA,
                "run_id": run_id,
                "benchmark_id": bench["benchmark_id"],
                "benchmark_contract_sha256": benchmark_pin,
                "algorithm_id": algorithm_id,
                "signal_id": score_pin,
                "strategy": policy,
                "segment": segment,
                "schedule": schedule,
                "source_revision": source_revision,
                "execution_source_sha256": sources,
                "execution_context": context,
                "execution": bench["execution"],
                "portfolio": bench["portfolio"],
                "provider_inventory_sha256": digest(provider_pins),
                "diagnostics_policy": {
                    "minimum_ic_pairs": MINIMUM_IC_PAIRS,
                    "label_endpoint": "WITHIN_SEGMENT",
                    "aggregate": "MEAN_VALID_DAYS_ONLY",
                },
                "limitations": LIMITATIONS,
            }
        )
        _write(output_root / "contract.json", contract)
        _write(output_root / "provider-inventory.json", provider_pins)
        prediction.to_frame().to_parquet(output_root / "predictions.parquet")
        strategies.ordinal_signal(prediction).to_frame().to_parquet(
            output_root / "ordinal-selection-signal.parquet"
        )
        labels.to_frame().to_parquet(output_root / "labels.parquet")
        with (
            score_path.open("rb") as source,
            (output_root / "original-score.parquet").open("xb") as target,
        ):
            target.write(source.read(MAX_FILE_BYTES + 1))
        raw.to_parquet(output_root / "raw-closes.parquet")
        replay._save_sources(output_root, sources)
        report, positions, packages = _execute(
            benchmark_root / "provider", bench, schedule, prediction, raw, strategy_id
        )
        report.to_parquet(output_root / "portfolio-report.parquet")
        packages.pop("quote_frame").to_parquet(output_root / "quotes.parquet")
        for name, key in (
            ("execution-orders.json", "execution_orders"),
            ("holding-steps.json", "holding_steps"),
            ("decisions.json", "decisions"),
        ):
            _write(output_root / name, packages.pop(key))
        _write(output_root / "positions.json", positions)
        accounting, metrics, diagnostics = _audit(output_root, benchmark_root, contract, bench)
        _write(output_root / "accounting.json", accounting)
        _write(output_root / "diagnostics.json", diagnostics)
        require(
            sources == _sources()
            and context == execution_context.capture()
            and file_hash(score_path) == score_pin
            and file_hash(output_root / "original-score.parquet") == score_pin,
            "SOURCE_OR_SCORE_CHANGED",
        )
        _library().read_contract(benchmark_root, expected_sha256=benchmark_pin)
        require(provider_pins == _provider_pins(benchmark_root), "PROVIDER_CHANGED_DURING_RUN")
        result = signed(
            {
                **AUTHORITY,
                "schema_version": SCHEMA,
                "run_id": run_id,
                "contract_sha256": contract["evidence_sha256"],
                "benchmark_id": bench["benchmark_id"],
                "algorithm_id": algorithm_id,
                "strategy_id": strategy_id,
                "segment": segment,
                "executed_sessions": len(report),
                "metrics": metrics,
                "total_fees": accounting["total_fees"],
                "packages": packages,
                "state": "COMPLETE_NONPRODUCTION_DIAGNOSTIC",
                "performance_rank": None,
                "limitations": LIMITATIONS,
                "completed_at": datetime.now(UTC).isoformat(),
            }
        )
        _write(output_root / "result.json", result)
        files = {
            path.relative_to(output_root).as_posix(): file_hash(path)
            for path in output_root.rglob("*")
            if path.is_file()
        }
        require(
            sum(path.stat().st_size for path in output_root.rglob("*") if path.is_file())
            <= MAX_OUTPUT_BYTES,
            "OUTPUT_BYTE_BUDGET",
        )
        _write(
            output_root / "manifest.json",
            signed({**AUTHORITY, "schema_version": SCHEMA, "run_id": run_id, "files": files}),
        )
        verify_portfolio(output_root, benchmark_root=benchmark_root)
        return result
    except Exception as error:
        if hasattr(error, "qtrade_benchmark_context"):
            _write(
                output_root / "partial-execution.json",
                signed(
                    {
                        **AUTHORITY,
                        "schema_version": SCHEMA,
                        "run_id": run_id,
                        "context": error.qtrade_benchmark_context,
                    }
                ),
            )
        if isinstance(error, original.HeldMarkUnavailable):
            _write(
                output_root / "rejected-unpriced-holdings.json",
                signed(
                    {
                        **AUTHORITY,
                        "schema_version": SCHEMA,
                        "run_id": run_id,
                        "context": error.context,
                    }
                ),
            )
        _write(
            output_root / "failure.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": SCHEMA,
                    "run_id": run_id,
                    "state": "FAILED_NO_ACCEPTED_BACKTEST_RESULT",
                    "accepted_nav": None,
                    "performance_rank": None,
                    "automatic_retry": False,
                    "error_class": type(error).__name__,
                    "error_code": str(error) if re.fullmatch(r"[A-Z0-9_]+", str(error)) else None,
                    "failed_at": datetime.now(UTC).isoformat(),
                }
            ),
        )
        raise


def verify_portfolio(root: Path, *, benchmark_root: Path) -> dict[str, Any]:
    """Replay physical input, schedule, source and complete accounting guards, without fit."""
    require(not (root / "failure.json").exists(), "FAILED_OUTPUT_NOT_ACCEPTED")
    manifest, contract, result = (
        _read(root / name) for name in ("manifest.json", "contract.json", "result.json")
    )
    for value in (manifest, contract, result):
        verify_signed(value)
        require(
            value["schema_version"] == SCHEMA
            and value["run_id"] == manifest["run_id"]
            and all(
                type(value.get(key)) is type(expected) and value[key] == expected
                for key, expected in AUTHORITY.items()
            ),
            "ARCHIVE_AUTHORITY_OR_IDENTITY",
        )
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    require(
        actual == {*manifest["files"], "manifest.json"} and len(actual) <= 256, "ARCHIVE_INVENTORY"
    )
    require(
        sum(path.stat().st_size for path in root.rglob("*") if path.is_file()) <= MAX_OUTPUT_BYTES,
        "ARCHIVE_BYTE_BUDGET",
    )
    for name, identity in manifest["files"].items():
        path = root / name
        require(
            path.resolve().is_relative_to(root.resolve())
            and not any(item.is_symlink() for item in (path, *path.parents))
            and file_hash(path) == identity,
            "ARCHIVE_PHYSICAL_HASH",
        )
    bench, schedule, prediction, labels, raw = _load(
        benchmark_root,
        contract["benchmark_contract_sha256"],
        root / "original-score.parquet",
        contract["segment"],
    )
    require(
        contract["benchmark_id"] == result["benchmark_id"] == bench["benchmark_id"]
        and contract["strategy"] == strategies.specification(result["strategy_id"])
        and contract["algorithm_id"] == result["algorithm_id"]
        and contract["schedule"] == schedule
        and contract["portfolio"] == bench["portfolio"]
        and contract["execution"] == bench["execution"]
        and contract["limitations"] == result["limitations"] == LIMITATIONS
        and contract["diagnostics_policy"]
        == {
            "minimum_ic_pairs": MINIMUM_IC_PAIRS,
            "label_endpoint": "WITHIN_SEGMENT",
            "aggregate": "MEAN_VALID_DAYS_ONLY",
        }
        and result["contract_sha256"] == contract["evidence_sha256"]
        and contract["signal_id"] == file_hash(root / "original-score.parquet")
        and result["state"] == "COMPLETE_NONPRODUCTION_DIAGNOSTIC"
        and result["performance_rank"] is None,
        "FROZEN_CONTRACT_REPLAY",
    )
    execution_context.validate(contract["execution_context"])
    pins = _provider_pins(benchmark_root)
    require(
        pins == _read(root / "provider-inventory.json")
        and digest(pins) == contract["provider_inventory_sha256"],
        "PROVIDER_INPUT_REPLAY",
    )
    for name, expected in contract["execution_source_sha256"].items():
        require(
            name in SOURCES and file_hash(root / "source" / name) == expected,
            "ARCHIVED_SOURCE_BINDING",
        )
    require(set(contract["execution_source_sha256"]) == set(SOURCES), "SOURCE_SET")
    require(
        _frame(root / "predictions.parquet").iloc[:, 0].equals(prediction)
        and _frame(root / "ordinal-selection-signal.parquet")
        .iloc[:, 0]
        .equals(strategies.ordinal_signal(prediction))
        and _frame(root / "labels.parquet").iloc[:, 0].equals(labels)
        and _frame(root / "raw-closes.parquet").equals(raw),
        "SIGNAL_LABEL_HISTORY_REPLAY",
    )
    accounting, metrics, diagnostics = _audit(root, benchmark_root, contract, bench)
    require(
        accounting == _read(root / "accounting.json")
        and diagnostics == _read(root / "diagnostics.json")
        and metrics == result["metrics"]
        and accounting["total_fees"] == result["total_fees"]
        and result["executed_sessions"] == len(schedule)
        and result["packages"]["continuous_native_backtest_calls"] == 1
        and result["packages"]["engine_account_initializations"] == 1,
        "ACCOUNTING_OR_METRIC_REPLAY",
    )
    return dict(result)
