"""Materialize the new dynamic daily contract without widening old dataset schemas.

Rows are loaded in symbol shards. Native expressions are evaluated in <=100 names
and <=64 sessions; six reviewed Qlib expressions and the original three Decimal
PriceFactorSpec scorers retain their registered numerical semantics. No prices,
volume, future label or eligibility gaps are carried or filled.
"""

from __future__ import annotations

import inspect
import json
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from importlib import import_module
from pathlib import Path
from typing import Any

from qtrade.research import library_factors
from qtrade.research.combinatorial_execution import _write, require
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import factor_ref
from qtrade.research.factors import PriceFactorSpec
from qtrade.research.qlib_adapter import calendar_boundary_tail


def qlib_code(code: str) -> str:
    require(len(code) == 9 and code[:3] in {"sh.", "sz."} and code[3:].isdigit(), "VENDOR_CODE")
    return code[:2].upper() + code[3:]


def _write_provider_calendars(
    provider: Path, calendar: list[str], boundary_sessions: list[str]
) -> None:
    """Keep observations separate from Qlib's known future interval boundaries.

    TradeCalendarManager uses future=True and needs calendar[i+1] to close the
    final observed step. These planned boundaries provide no bars or signals and
    never enter the bundle calendar used to build executable sessions.
    """
    require(
        bool(calendar)
        and calendar == sorted(set(calendar))
        and bool(boundary_sessions)
        and boundary_sessions == sorted(set(boundary_sessions))
        and calendar[-1] < boundary_sessions[0]
        and all(date.fromisoformat(day).isoformat() == day for day in calendar + boundary_sessions),
        "PROVIDER_CALENDAR_BOUNDARIES",
    )
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("\n".join(calendar) + "\n", encoding="ascii")
    (provider / "calendars/day_future.txt").write_text(
        "\n".join(calendar + boundary_sessions) + "\n", encoding="ascii"
    )


def normalize_quotes(daily: Any, calendar: list[str]) -> Any:
    """Normalize by the first positive historical HFQ close, preserving raw-share cash."""
    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]

    require(len(daily["instrument"].unique()) == 1, "ONE_SYMBOL_QUOTE_SHARD")
    rows = daily.copy()
    rows["datetime"] = pd.to_datetime(rows["date"])
    rows = rows.set_index("datetime").reindex(pd.to_datetime(calendar))
    require(not rows.index.has_duplicates, "DUPLICATE_SOURCE_SESSION")
    raw = rows["close"].to_numpy(dtype=float)
    hfq = rows["hfq_close"].to_numpy(dtype=float)
    valid = rows["adjustment_valid"].fillna(False).to_numpy(dtype=bool)
    positive = valid & np.isfinite(hfq) & (hfq > 0) & np.isfinite(raw) & (raw > 0)
    anchor = hfq[np.flatnonzero(positive)[0]] if positive.any() else 1.0
    multiplier = np.where(positive, hfq / raw / anchor, np.nan)
    volume = rows["volume"].to_numpy(dtype=float)
    amount = rows["amount"].to_numpy(dtype=float)
    volume_required = positive.copy()
    if "raw_valid" in rows:
        volume_required |= rows["raw_valid"].fillna(False).to_numpy(dtype=bool)
    require(
        bool(np.all(~volume_required | (np.isfinite(volume) & (volume > 0)))),
        "QUOTE_SOURCE_VOLUME_INVALID",
    )
    values = {
        "$" + name: rows["hfq_" + name].to_numpy(dtype=float) / anchor
        for name in ("open", "high", "low", "close")
    }
    values.update(
        {
            "$volume": volume / multiplier,
            "$amount": amount,
            "$factor": multiplier,
            "$vwap": amount / volume * multiplier,
        }
    )
    # The native provider stores float32. A finite double can overflow there or
    # round to zero; neither is an executable price or raw-share conversion.
    price_fields = ("$open", "$high", "$low", "$close", "$factor")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        provider_prices = np.column_stack([values[name] for name in price_fields]).astype("float32")
        provider_volume = values["$volume"].astype("float32")
    available = positive & np.all(np.isfinite(provider_prices) & (provider_prices > 0), axis=1)
    # Invalid volume must fail explicitly, rather than masquerade as a price gap.
    require(
        bool(np.all(~available | (np.isfinite(provider_volume) & (provider_volume > 0)))),
        "QUOTE_PROVIDER_VOLUME_INVALID",
    )
    for name in ("$open", "$high", "$low", "$close", "$volume", "$amount", "$factor", "$vwap"):
        values[name] = np.where(available, values[name], np.nan)
    previous_volume = np.r_[np.nan, volume[:-1]]
    previous_valid = np.r_[False, available[:-1]]
    capacity = np.where(available & previous_valid, previous_volume * 0.01 / multiplier, 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        provider_capacity = capacity.astype("float32")
    require(
        bool(np.all(np.isfinite(provider_capacity) & (provider_capacity >= 0))),
        "QUOTE_PROVIDER_CAPACITY_INVALID",
    )
    # Both directional controls are explicit on every source calendar row.
    for direction in ("buy", "sell"):
        eligible = rows[direction + "_eligible"].fillna(False).to_numpy(dtype=bool)
        values["$" + direction + "_block"] = (~(available & eligible)).astype(float)
    values["$capacity"] = provider_capacity
    previous_close = np.r_[np.nan, values["$close"][:-1]]
    values["$change"] = values["$close"] / previous_close - 1
    # Qlib's documented binary provider is float32; archive those exact expanded values.
    return (
        pd.DataFrame(values, index=pd.DatetimeIndex(calendar, name="datetime"))
        .astype("float32")
        .astype("float64")
    )


def _write_provider_symbol(provider: Path, code: str, quotes: Any) -> None:
    import numpy as np

    directory = provider / "features" / code.lower()
    directory.mkdir(parents=True)
    for field in quotes.columns:
        np.r_[np.float32(0), quotes[field].to_numpy(dtype="float32")].astype("<f4").tofile(
            directory / (field.removeprefix("$") + ".day.bin")
        )


def legacy_factors(
    daily: Any, calendar: list[str], definitions: list[dict[str, Any]], decisions: list[str]
) -> Any:
    """Original Decimal scorers with exact common exchange-session history."""
    import numpy as np
    import pandas as pd

    rows = daily.set_index("date").reindex(calendar)
    values = []
    for value, valid in zip(rows["hfq_close"], rows["adjustment_valid"], strict=True):
        values.append(
            Decimal(str(value)) if valid is True or isinstance(valid, np.bool_) and valid else None
        )
    positions = {day: i for i, day in enumerate(calendar)}
    result = np.full((len(decisions), len(definitions)), np.nan, dtype="float64")
    context = Context(
        prec=28, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999, capitals=1, clamp=0
    )
    with localcontext(context):
        for column, definition in enumerate(definitions):
            params = definition["parameters"]
            scorer = PriceFactorSpec(params["name"], params["lookback"])
            for row_index, day in enumerate(decisions):
                position = positions[day]
                history = values[max(0, position - scorer.required_closes + 1) : position + 1]
                if len(history) == scorer.required_closes and all(
                    value is not None for value in history
                ):
                    result[row_index, column] = float(
                        scorer.value(tuple(value for value in history if value is not None))
                    )
    return pd.DataFrame(
        result,
        index=pd.DatetimeIndex(decisions, name="datetime"),
        columns=[definition["alias"] for definition in definitions],
    )


def load_combinatorial_bundle(
    dataset_root: Path, spec: dict[str, Any], output: Path, source_revision: str
) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    api = import_module("qtrade.research.dynamic_pool")
    data = api.load_general_dataset(dataset_root)
    require(
        data["dataset_id"] == spec["dataset_id"]
        and data["contract_sha256"] == spec["dataset_contract_sha256"],
        "DATASET_BINDING",
    )
    require(not output.exists(), "MATERIALIZATION_CREATE_ONLY")
    calendar = data["sessions"]
    require(calendar == sorted(set(calendar)), "SOURCE_CALENDAR")
    decisions = [
        day for day in calendar if any(a <= day <= z for a, z in spec["segments"].values())
    ]
    require(bool(decisions), "NO_OBSERVED_DECISION_SESSION")
    # Wiring is bounded before any provider or Qlib expression materialization.
    if spec["wiring_only"]:
        require(
            len(data["instruments"]) <= 100 and len(decisions) * len(data["instruments"]) <= 10000,
            "WIRING_SCOPE",
        )
    output.mkdir()
    provider = output / "provider"
    boundary_source = Path(__file__).resolve().parents[3] / "configs/observer_calendar_2026.json"
    boundary_sessions = calendar_boundary_tail(
        calendar[-1], json.loads(boundary_source.read_bytes())
    )
    _write_provider_calendars(provider, calendar, boundary_sessions)
    (provider / "instruments").mkdir()
    symbols = [qlib_code(code) for code in data["instruments"]]
    (provider / "instruments/all.txt").write_text(
        "\n".join(f"{code}\t{calendar[0]}\t{calendar[-1]}" for code in symbols) + "\n",
        encoding="ascii",
    )
    registry = library_factors.LibraryFactorRegistry(output / "factors.sqlite")
    registry.register_library(source_revision=source_revision, now=datetime.now(UTC))
    definitions_by_alias = {
        item["alias"]: item
        for item in library_factors.library_definitions(source_revision=source_revision)
    }
    definitions = [
        registry.get(factor_ref(definitions_by_alias[alias])) for alias in spec["factor_ids"]
    ]
    old = [item for item in definitions if item["alias"] in library_factors.ALIASES[:3]]
    native_definitions = [
        item for item in definitions if item["alias"] not in library_factors.ALIASES[:3]
    ]
    quote_start = max(0, calendar.index(decisions[0]) - 61)
    quote_end = calendar.index(decisions[-1]) + 2
    quote_days = calendar[quote_start:quote_end]
    factor_parts, daily_parts, quote_parts, status_parts = [], [], [], []
    for offset in range(0, len(data["instruments"]), 100):
        batch = data["instruments"][offset : offset + 100]
        daily = api.load_daily(dataset_root, batch)
        for code, rows in daily.groupby("instrument", sort=True):
            symbol = qlib_code(code)
            rows = rows.sort_values("date")
            require(rows["date"].tolist() == calendar, "SYMBOL_EXPLICIT_SESSION_GRID")
            quotes = normalize_quotes(rows, calendar)
            _write_provider_symbol(provider, symbol, quotes)
            quote = quotes.loc[pd.to_datetime(quote_days)].rename_axis("datetime").copy()
            quote["instrument"] = symbol
            quote_parts.append(quote.reset_index().set_index(["datetime", "instrument"]))
            status = rows.loc[
                rows["date"].isin(quote_days),
                ["date", "candidate", "list_state", "tradestatus", "is_st"],
            ].copy()
            status["datetime"], status["instrument"] = pd.to_datetime(status["date"]), symbol
            status_parts.append(status.drop(columns="date").set_index(["datetime", "instrument"]))
            legacy = legacy_factors(rows, calendar, old, decisions)
            legacy["instrument"] = symbol
            factor_parts.append(legacy.reset_index().set_index(["datetime", "instrument"]))
            # Tighten the data source's warmup to 60 previous plus the current row.
            complete61 = rows["adjustment_valid"].rolling(61, min_periods=61).sum().eq(61)
            retained = rows.loc[
                rows["date"].isin(decisions),
                ["date", "label", "label_endpoint", "score_eligible", "train_eligible"],
            ].copy()
            allowed = complete61.loc[retained.index].to_numpy()
            retained["score_eligible"] &= allowed
            # The source train_eligible is a statistic for its reference 2024
            # segment. General experiments select their own train dates below.
            retained["reference_train_eligible"] = retained["train_eligible"] & allowed
            retained["learning_eligible"] = (
                retained["score_eligible"]
                & np.isfinite(retained["label"].to_numpy(dtype=float))
                & retained["label_endpoint"].notna()
            )
            retained["train_eligible"] = retained["learning_eligible"]
            retained["datetime"], retained["instrument"] = pd.to_datetime(retained["date"]), symbol
            daily_parts.append(retained.drop(columns="date").set_index(["datetime", "instrument"]))
    market_benchmark = None
    benchmark_path = dataset_root / "benchmark/sh.510300.parquet"
    if benchmark_path.is_file():
        benchmark_rows = (
            api.load_benchmark(dataset_root)
            if hasattr(api, "load_benchmark")
            else pd.read_parquet(benchmark_path)
        )
        benchmark_quotes = normalize_quotes(benchmark_rows, calendar)
        _write_provider_symbol(provider, "SH510300", benchmark_quotes)
        with (provider / "instruments/all.txt").open("a", encoding="ascii") as handle:
            handle.write(f"SH510300\t{calendar[0]}\t{calendar[-1]}\n")
        benchmark_quotes = (
            benchmark_quotes.loc[pd.to_datetime(quote_days)].rename_axis("datetime").copy()
        )
        benchmark_quotes["instrument"] = "SH510300"
        benchmark_quotes = benchmark_quotes.reset_index().set_index(["datetime", "instrument"])
        market_benchmark = {
            "provider_root": provider,
            "calendar": calendar,
            "instruments": ["SH510300"],
            "quotes": benchmark_quotes,
            "raw_closes": benchmark_quotes[["$close"]].rename(columns={"$close": "close"}),
            "source_sha256": file_hash(benchmark_path),
            "limitations": [
                "HFQ_VENDOR_ADJUSTMENTS_NOT_INDEPENDENTLY_CERTIFIED",
                "ETF_TRADABLE_HOLDING_NOT_TOTAL_RETURN_INDEX",
            ],
        }
    factors = pd.concat(factor_parts).sort_index()
    fields = pd.concat(daily_parts).sort_index()
    quotes = pd.concat(quote_parts).sort_index()
    execution_status = pd.concat(status_parts).sort_index()
    qlib = import_module("qlib")
    require(qlib.__version__ == "0.9.7", "AUDITED_QLIB_REQUIRED")
    for name, expected in library_factors.NATIVE_SOURCES.items():
        require(
            file_hash(Path(inspect.getfile(import_module(name)))) == expected,
            "AUDITED_EXPRESSION_SOURCE",
        )
    qlib.init(
        provider_uri=str(provider),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    expressions = [item["expression"] for item in native_definitions]
    if expressions:
        chunks = []
        for start in range(0, len(decisions), 64):
            days = decisions[start : start + 64]
            for offset in range(0, len(symbols), 100):
                frame = import_module("qlib.data").D.features(
                    symbols[offset : offset + 100],
                    expressions,
                    start_time=days[0],
                    end_time=days[-1],
                )
                require(frame.index.is_unique, "NATIVE_EXPRESSION_DUPLICATE")
                chunks.append(frame.reorder_levels(["datetime", "instrument"]))
        values = pd.concat(chunks).sort_index().reindex(factors.index)
        values.columns = [item["alias"] for item in native_definitions]
        factors = pd.concat([factors, values], axis=1)
    factors = factors.reindex(columns=spec["factor_ids"])
    require(
        factors.index.equals(fields.index) and not np.isinf(factors.to_numpy()).any(),
        "MATERIALIZED_GRID",
    )
    factors.to_parquet(output / "factors.parquet")
    fields.to_parquet(output / "eligibility-labels.parquet")
    execution_status.to_parquet(output / "execution-status.parquet")
    _write(
        output / "materialization.json",
        {
            "dataset_id": data["dataset_id"],
            "contract_sha256": data["contract_sha256"],
            "manifest_sha256": data["manifest_sha256"],
            "execution_status_sha256": file_hash(output / "execution-status.parquet"),
            "execution_status_basis": "PINNED_DAILY_LISTING_AND_ORIGINAL_VENDOR_TRADESTATUS",
            "factor_ids": spec["factor_ids"],
            "factor_refs": [factor_ref(item) for item in definitions],
            "candidate_rows": len(fields),
            "score_eligible_rows": int(fields["score_eligible"].sum()),
            "warmup_price_points": 61,
            "native_symbol_shard": 100,
            "native_session_chunk": 64,
            "provider_calendar": {
                "observed_sessions": len(calendar),
                "last_observed_session": calendar[-1],
                "planned_boundary_sessions": boundary_sessions,
                "boundary_source_sha256": file_hash(boundary_source),
                "boundaries_in_scores_quotes_labels_or_execution_schedule": False,
            },
            "feature_nan_counts": {
                name: int(factors[name].isna().sum()) for name in factors.columns
            },
            "float32_provider_normalization": "FIRST_HISTORICAL_POSITIVE_HFQ_CLOSE",
            "strategy_close_units": "NORMALIZED_HFQ_PRICE_NOT_RAW_CNY",
            "label_basis": "ORIGINAL_FLOAT64_HFQ_CLOSE_RETURN_NOT_PROVIDER_ROUNDING",
            "future_label_validity_used_for_score_mask": False,
            "last_observed_score_retained_without_inventing_next_execution": True,
        },
    )
    return {
        "provider_root": provider,
        "calendar": calendar,
        "instruments": symbols,
        "factors": factors,
        "factor_refs": [factor_ref(item) for item in definitions],
        "feature_values_sha256": file_hash(output / "factors.parquet"),
        "eligibility_labels_sha256": file_hash(output / "eligibility-labels.parquet"),
        "execution_status_sha256": file_hash(output / "execution-status.parquet"),
        "valuation_controls": execution_status,
        "labels": fields["label"],
        "label_endpoints": fields["label_endpoint"],
        "score_eligible": fields["score_eligible"],
        "train_eligible": fields["train_eligible"],
        "learning_eligible": fields["learning_eligible"],
        "strategy_close_units": "NORMALIZED_HFQ_PRICE_NOT_RAW_CNY",
        "quotes": quotes,
        "raw_closes": quotes[["$close"]].rename(columns={"$close": "close"}),
        "market_benchmark": market_benchmark,
    }
