"""Bounded first200 retrospective public-factor development materialization.

Source/gap audit: reuse the independent dynamic-dataset acceptance and immutable
JSON/hash helpers; keep Provider volumes, feature registries and native tasks out
of this adapter. Window arithmetic is batched per original security; evaluate_factor
is used only for a small deterministic numerical audit, never for every row.
"""

from __future__ import annotations

import os
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from qtrade.research import dynamic_pool
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import public_factors as reference
from qtrade.research.qlib_core.contract import inventory, plain_path, read_json, write_once
from qtrade.research.research_dataset_acceptance import verify_acceptance
from qtrade.research.workflow import digest

SCHEMA = "qtrade.public-factor-materialization.v1"
MEMBERSHIP_RULE = "FIRST200_ORIGINAL_MEMBERSHIP_BEFORE_PRICE_OR_COMPLETENESS_FILTER"
COLUMNS = tuple(
    spec.factor_id for spec in reference.SPECS if spec.factor_id != "turnover_crowding20_low"
)
ATOL, RTOL = 1e-10, 1e-8
DAILY_COLUMNS = (
    "date",
    "instrument",
    "adjustment_valid",
    "volume",
    "amount",
    "hfq_open",
    "hfq_high",
    "hfq_low",
    "hfq_close",
)
SOURCE_FILES = (
    "src/qtrade/research/qlib_core/public_factor_materialization.py",
    "src/qtrade/research/qlib_core/public_factors.py",
    "scripts/materialize_public_factor_reference.py",
    "src/qtrade/research/qlib_core/contract.py",
    "src/qtrade/research/dynamic_pool.py",
    "src/qtrade/research/research_dataset_acceptance.py",
    "src/qtrade/research/data_versions.py",
    "src/qtrade/research/workflow.py",
    "src/qtrade/monitoring/data_freshness.py",
    "src/qtrade/persistence/sqlite.py",
)


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("PUBLIC_MATERIALIZATION_" + code)


def _source_pins() -> dict[str, str]:
    root = Path(__file__).resolve().parents[4]
    return {name: file_hash(root / name) for name in SOURCE_FILES}


def _clock(value: Any) -> datetime:
    result = datetime.fromisoformat(value) if isinstance(value, str) else value
    require(
        isinstance(result, datetime)
        and result.tzinfo is not None
        and result.utcoffset() is not None,
        "AWARE_EVIDENCE_CLOCK",
    )
    return result


def bridge_rows(frame: Any, sessions: list[str], code: str) -> list[dict[str, Any]]:
    """Retain raw shares/CNY and original HFQ values, with no Provider conversion."""
    import numpy as np

    required = {
        "date",
        "instrument",
        "adjustment_valid",
        "volume",
        "amount",
        "hfq_open",
        "hfq_high",
        "hfq_low",
        "hfq_close",
    }
    require(required <= set(frame.columns), "SOURCE_COLUMNS")
    require(frame["instrument"].eq(code).all(), "SOURCE_SYMBOL")
    dates = frame["date"].tolist()
    require(dates == sorted(set(dates)) and set(dates) <= set(sessions), "SOURCE_ROW_ORDER")
    records = []
    for row in frame.loc[:, list(DAILY_COLUMNS)].to_dict("records"):
        flag = row["adjustment_valid"]
        item = {
            "session": row["date"],
            "adjustment_valid": bool(flag) if isinstance(flag, (bool, np.bool_)) else None,
        }
        for name in ("open", "high", "low", "close", "volume", "amount"):
            value = row["hfq_" + name] if name in {"open", "high", "low", "close"} else row[name]
            item[name] = (
                None
                if value is None or value is np.ma.masked
                else float(value)
                if not isinstance(value, (str, bool, np.bool_))
                else value
            )
        # The accepted collector did not collect a verified historical share denominator.
        item["turnover_rate"] = None
        records.append(item)
    return records


def _row_arrays(rows: list[dict[str, Any]], sessions: list[str]) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    reference._index(rows, sessions)
    indexed = {row["session"]: row for row in rows}
    grid = [indexed.get(day) for day in sessions]
    arrays = {
        name: np.array([row.get(name) if row is not None else None for row in grid], dtype=object)
        for name in (*reference.FIELD_UNITS, "adjustment_valid")
    }
    return np.array([row is not None for row in grid]), arrays


def _row_reason(present: Any, arrays: dict[str, Any], fields: tuple[str, ...]) -> Any:
    import numpy as np

    reasons = np.full(len(present), "", dtype=object)
    prices = {"open", "high", "low", "close"} & set(fields)
    reasons[~present] = "MISSING_SESSION"
    if prices:
        valid = np.array([value is True for value in arrays["adjustment_valid"]])
        reasons[(reasons == "") & ~valid] = "ADJUSTMENT_NOT_VALID"
    numbers = {}
    for field in fields:
        source = arrays[field]
        numeric = np.array(
            [not isinstance(value, bool) and isinstance(value, (int, float)) for value in source]
        )
        values = np.array(
            [float(value) if ok else np.nan for value, ok in zip(source, numeric, strict=True)]
        )
        numbers[field] = values
        reasons[(reasons == "") & ~numeric] = "MISSING_OR_NONNUMERIC_" + field.upper()
        valid = np.isfinite(values) & (values >= 0)
        if field != "turnover_rate":
            valid &= values > 0
        reasons[(reasons == "") & ~valid] = "INVALID_" + field.upper()
    if {"high", "low"} <= prices:
        valid = numbers["low"] <= numbers["high"]
        if "close" in prices:
            valid &= (numbers["low"] <= numbers["close"]) & (numbers["close"] <= numbers["high"])
        reasons[(reasons == "") & ~valid] = "INVALID_OHLC_BOUNDS"
    return reasons


def _window_reasons(reasons: Any, required: int, lag: int = 0, recursive: bool = False) -> Any:
    import numpy as np

    count = len(reasons)
    result = np.full(count, "", dtype=object)
    stop = np.arange(count) - lag
    start = np.zeros(count, dtype=int) if recursive else np.arange(count) - required + 1
    bad = np.flatnonzero(reasons != "")
    if len(bad):
        positions = np.searchsorted(bad, np.maximum(start, 0))
        selected = bad[np.minimum(positions, len(bad) - 1)]
        found = (positions < len(bad)) & (selected <= stop)
        result[found] = reasons[selected[found]]
    result[np.arange(count) + 1 < required] = "INSUFFICIENT_COMMON_SESSION_WARMUP"
    return result


def _numeric(arrays: dict[str, Any], name: str) -> Any:
    import numpy as np

    return np.array(
        [
            float(value)
            if not isinstance(value, (str, bool)) and isinstance(value, (int, float))
            else np.nan
            for value in arrays[name]
        ]
    )


def _shift(values: Any, count: int) -> Any:
    import numpy as np

    out = np.full(len(values), np.nan)
    if count < len(values):
        out[count:] = values[:-count] if count else values
    return out


def _market_values(returns: Any, benchmark: Any, residual_momentum: bool) -> tuple[Any, Any]:
    import numpy as np

    count = len(returns)
    width = 80 if residual_momentum else 60
    out, unidentifiable = np.full(count, np.nan), np.zeros(count, dtype=bool)
    if count < width:
        return out, unidentifiable
    y = np.lib.stride_tricks.sliding_window_view(returns, width)
    x = np.lib.stride_tricks.sliding_window_view(benchmark, width)
    calibration_y, calibration_x = y[:, :60], x[:, :60]
    xm, ym = calibration_x.mean(axis=1), calibration_y.mean(axis=1)
    xc, yc = calibration_x - xm[:, None], calibration_y - ym[:, None]
    variance = (xc * xc).sum(axis=1)
    rejected = variance <= 1e-24 * np.maximum(1.0, (calibration_x**2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        beta = (xc * yc).sum(axis=1) / variance
        alpha = ym - beta * xm
        residuals = y - alpha[:, None] - beta[:, None] * x
        values = (
            residuals[:, 60:].sum(axis=1)
            if residual_momentum
            else (-np.sqrt((residuals * residuals).sum(axis=1) / 58))
        )
    out[width - 1 :] = values
    unidentifiable[width - 1 :] = rejected
    if residual_momentum:
        out = _shift(out, 5)
        unidentifiable = _shift(unidentifiable.astype(float), 5) == 1
    return out, unidentifiable


def batch_values(
    rows: list[dict[str, Any]], sessions: list[str], benchmark_rows: list[dict[str, Any]] | None
) -> tuple[Any, Any]:
    """O(sessions * fixed<=80 windows), no per-row traversal of full history."""
    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]

    present, arrays = _row_arrays(rows, sessions)
    values, failures = {}, {}
    fields = {name: _numeric(arrays, name) for name in reference.FIELD_UNITS}
    close = fields["close"]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        returns = close / _shift(close, 1) - 1
    market_returns = benchmark_arrays = benchmark_present = None
    if benchmark_rows is not None:
        benchmark_present, benchmark_arrays = _row_arrays(benchmark_rows, sessions)
        market_close = _numeric(benchmark_arrays, "close")
        with np.errstate(divide="ignore", invalid="ignore"):
            market_returns = market_close / _shift(market_close, 1) - 1

    def rolling(data: Any, width: int) -> Any:
        return pd.Series(data).rolling(width, min_periods=width)

    for spec in reference.SPECS:
        name = spec.factor_id
        reason = _window_reasons(
            _row_reason(present, arrays, spec.fields),
            spec.required_sessions,
            spec.terminal_lag,
            spec.recursive,
        )
        out = np.full(len(sessions), np.nan)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if name == "momentum252_skip21":
                out = _shift(close, 21) / _shift(close, 252) - 1
            elif name == "amihud20":
                out = 1e6 * rolling(np.abs(returns) / fields["amount"], 20).mean().to_numpy()
            elif name == "natr14_low":
                tr = np.maximum.reduce(
                    [
                        fields["high"] - fields["low"],
                        np.abs(fields["high"] - _shift(close, 1)),
                        np.abs(fields["low"] - _shift(close, 1)),
                    ]
                )
                if len(sessions) >= 15:
                    atr = float(np.mean(tr[1:15]))
                    out[14] = -100 * atr / close[14]
                    for i in range(15, len(sessions)):
                        atr = (13 * atr + tr[i]) / 14
                        out[i] = -100 * atr / close[i]
            elif name == "abnormal_volume20":
                out = (
                    fields["volume"] / _shift(rolling(fields["volume"], 20).mean().to_numpy(), 1)
                    - 1
                )
            elif spec.benchmark:
                if benchmark_rows is None:
                    reason[reason == ""] = "REAL_SH510300_BENCHMARK_REQUIRED"
                else:
                    assert benchmark_arrays is not None
                    benchmark_reason = _window_reasons(
                        _row_reason(benchmark_present, benchmark_arrays, ("close",)),
                        spec.required_sessions,
                        spec.terminal_lag,
                    )
                    reason[(reason == "") & (benchmark_reason != "")] = benchmark_reason[
                        (reason == "") & (benchmark_reason != "")
                    ]
                    out, rejected = _market_values(
                        returns, market_returns, name == "residual_momentum20_skip5"
                    )
                    reason[(reason == "") & rejected] = "BENCHMARK_VARIANCE_UNIDENTIFIABLE"
            elif name == "downside_risk20_low":
                out = -np.sqrt(rolling(np.minimum(returns, 0) ** 2, 20).mean().to_numpy())
            elif name == "overnight_reversal20":
                out = -rolling(fields["open"] / _shift(close, 1) - 1, 20).mean().to_numpy()
            elif name == "intraday_momentum20":
                out = rolling(close / fields["open"] - 1, 20).mean().to_numpy()
            elif name == "close_location_flow20":
                span = fields["high"] - fields["low"]
                flow = (2 * close - fields["high"] - fields["low"]) / span * fields["volume"]
                out = (
                    rolling(flow, 20).sum().to_numpy()
                    / rolling(fields["volume"], 20).sum().to_numpy()
                )
                zero = rolling((span == 0).astype(float), 20).sum().to_numpy() > 0
                reason[(reason == "") & zero] = "ZERO_HIGH_LOW_RANGE"
            elif name == "high_proximity252":
                out = close / rolling(close, 252).max().to_numpy() - 1
            else:
                out = -rolling(fields["turnover_rate"], 20).mean().to_numpy()
        reason[(reason == "") & ~np.isfinite(out)] = "NONFINITE_OUTPUT"
        out = np.where(reason == "", out, np.nan)
        values[name], failures[name] = out, reason
    return pd.DataFrame(values), pd.DataFrame(failures)


def _input_snapshot(
    root: Path, manifest: dict[str, Any], names: list[str], audit_asof: datetime
) -> tuple[dict[str, Any], dict[str, str]]:
    pins, clocks = {}, {}
    for name in names:
        require(name in manifest["files"], "INPUT_NOT_MANIFEST_PINNED")
        path = plain_path(root / name)
        require(path.is_relative_to(root) and path.is_file(), "INPUT_PATH")
        pin = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        require(pin == manifest["files"][name], "INPUT_PHYSICAL_PIN")
        pins[name] = pin
        if name.endswith(".json"):
            stamp = _clock(read_json(path)["observed_at"])
            require(stamp <= audit_asof, "INPUT_OBSERVED_AFTER_AUDIT")
            clocks[name] = stamp.isoformat()
    return pins, clocks


def _reference_checks(
    rows: list[dict[str, Any]],
    sessions: list[str],
    values: Any,
    reasons: Any,
    benchmark: list[dict[str, Any]] | None,
    observed: datetime,
    benchmark_observed: datetime | None,
    audit_asof: datetime,
    code: str,
) -> list[dict[str, Any]]:
    import numpy as np

    checks = []
    for spec in reference.SPECS:
        name = spec.factor_id
        finite = np.flatnonzero(np.isfinite(values[name].to_numpy()))
        points = {
            0,
            min(len(sessions) - 1, spec.required_sessions - 1),
            len(sessions) // 2,
            len(sessions) - 1,
        }
        if len(finite):
            points.update(int(finite[i]) for i in (0, len(finite) // 2, len(finite) - 1))
        for i in sorted(points):
            checked = reference.evaluate_factor(
                name,
                rows,
                sessions=sessions,
                decision_session=sessions[i],
                evidence_observed_at=observed,
                audit_asof=audit_asof,
                input_units=reference.FIELD_UNITS,
                benchmark_rows=benchmark,
                benchmark_id="SH510300" if benchmark is not None else None,
                benchmark_evidence_observed_at=benchmark_observed,
            )
            actual = values[name].iloc[i]
            actual = float(actual) if np.isfinite(actual) else None
            expected = checked["value"]
            difference = (
                abs(actual - expected) if actual is not None and expected is not None else None
            )
            passed = (
                (actual is None) == (expected is None)
                and (str(reasons[name].iloc[i]) or None) == checked["reason"]
                and (difference is None or difference <= ATOL + RTOL * abs(expected))
            )
            checks.append(
                {
                    "instrument": code,
                    "session": sessions[i],
                    "factor_id": name,
                    "batch_value": actual,
                    "reference_value": expected,
                    "batch_reason": str(reasons[name].iloc[i]) or None,
                    "reference_reason": checked["reason"],
                    "absolute_difference": difference,
                    "passed": bool(passed),
                }
            )
    return checks


def _admit(
    root: Path, contract_sha256: str, manifest_sha256: str, acceptance_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    for value in (contract_sha256, manifest_sha256, acceptance_sha256):
        require(re.fullmatch(r"[0-9a-f]{64}", value) is not None, "EXPLICIT_PHYSICAL_PINS")
    proof = verify_acceptance(root, acceptance_sha256, contract_sha256)
    require(
        proof["state"] == "PASSED" and proof["formal_experiments_allowed"] is True,
        "FORMAL_PARENT_NOT_ACCEPTED",
    )
    data = dynamic_pool.load_general_dataset(
        root, expected_sha256=manifest_sha256, verify_files=True
    )
    require(
        data["physical_files_verified_in_this_read"] is True
        and data["quality"]["large_run_allowed"] is True
        and data["contract_sha256"] == contract_sha256
        and data["manifest_sha256"] == manifest_sha256,
        "PARENT_BINDING",
    )
    members, sessions = data["instruments"], data["sessions"]
    require(
        len(members) >= 4000
        and len(set(members)) == len(members)
        and proof["instrument_count"] == proof["actual_covered_instruments"] == len(members),
        "FULL_PARENT_COVERAGE",
    )
    require(
        bool(sessions)
        and len(sessions) <= 10000
        and sessions == sorted(set(sessions))
        and proof["rows_checked"] == len(members) * len(sessions),
        "PARENT_CALENDAR",
    )
    return data, proof


def materialize(
    *,
    dataset_root: Path,
    output: Path,
    contract_sha256: str,
    manifest_sha256: str,
    acceptance_sha256: str,
    source_revision: str,
    audit_asof: datetime | None = None,
    scope: str = "first200",
    decision_start: str | None = None,
    decision_end: str | None = None,
) -> dict[str, Any]:
    """Create one new first200 development table; never register or execute research."""
    import numpy as np
    import pandas as pd

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(re.fullmatch(r"[0-9a-f]{40}", source_revision) is not None, "SOURCE_REVISION")
    audit = _clock(audit_asof or datetime.now(UTC))
    root, target = plain_path(dataset_root), plain_path(output, exists=False)
    repository = Path(__file__).resolve().parents[4]
    require(not target.exists() and target.parent.is_dir(), "CREATE_ONLY_OUTPUT")
    for retained in (root, repository):
        require(
            not target.is_relative_to(retained) and not retained.is_relative_to(target),
            "DISJOINT_OUTPUT",
        )
    markers = (
        "preparation.json",
        "materialization.json",
        "spec.json",
        "frozen.json",
        "profile.json",
    )
    require(
        not any((parent / marker).exists() for parent in target.parents for marker in markers),
        "RETAINED_PARENT_OUTPUT",
    )
    data, proof = _admit(root, contract_sha256, manifest_sha256, acceptance_sha256)
    require(_clock(proof["observed_at"]) <= audit, "ACCEPTANCE_OBSERVED_AFTER_AUDIT")
    require(scope in {"first200", "full"}, "MEMBERSHIP_SCOPE")
    selected = data["instruments"][:200] if scope == "first200" else data["instruments"]
    sessions = data["sessions"]
    require((decision_start is None) == (decision_end is None), "BOTH_DECISION_BOUNDS_REQUIRED")
    if decision_start is not None:
        require(
            decision_start in sessions
            and decision_end in sessions
            and decision_start <= decision_end,
            "OBSERVED_DECISION_BOUNDS",
        )
    decisions = [
        day for day in sessions if decision_start is None or decision_start <= day <= decision_end
    ]
    selection_rule = (
        MEMBERSHIP_RULE
        if scope == "first200"
        else "ALL_ORIGINAL_MEMBERS_NO_PRICE_OR_COMPLETENESS_FILTER"
    )
    require(
        all(re.fullmatch(r"(?:sh|sz)\.\d{6}", code) is not None for code in selected),
        "VENDOR_SYMBOL",
    )
    manifest = read_json(root / "manifest.json")
    names = [
        f"{prefix}/{code}/{basis}.json"
        for code in selected
        for prefix, basis in (("raw", "raw"), ("raw", "hfq"))
    ]
    names += [f"daily/{code}.parquet" for code in selected]
    benchmark_exists = (root / "benchmark/sh.510300.parquet").exists()
    if benchmark_exists:
        require(
            proof.get("market_benchmark", {}).get("state") == "SOURCE_RECONSTRUCTION_PASSED"
            and proof["market_benchmark"].get("instrument") == "sh.510300"
            and proof["market_benchmark"].get("rows_checked") == len(sessions),
            "BENCHMARK_INDEPENDENT_ACCEPTANCE",
        )
        names += ["raw/sh.510300/raw.json", "raw/sh.510300/hfq.json", "benchmark/sh.510300.parquet"]
    input_pins, clocks = _input_snapshot(root, manifest, names, audit)
    documents = {
        name: file_hash(root / name)
        for name in ("contract.json", "manifest.json", "quality-acceptance.json")
    }
    sources = _source_pins()
    benchmark, benchmark_observed = None, None
    if benchmark_exists:
        benchmark = bridge_rows(
            pd.read_parquet(root / "benchmark/sh.510300.parquet", columns=list(DAILY_COLUMNS)),
            sessions,
            "sh.510300",
        )
        benchmark_observed = max(
            _clock(clocks[f"raw/sh.510300/{basis}.json"]) for basis in ("raw", "hfq")
        )
    target.mkdir()
    write_once(
        target / "intent.json",
        {
            "schema_version": SCHEMA,
            "source_revision": source_revision,
            "sources": sources,
            "dataset_documents": documents,
            "audit_asof": audit.isoformat(),
            "scope": selection_rule,
            "decision_sessions": decisions,
            "automatic_retry": False,
        },
    )
    parts, reason_parts, checks = [], [], []
    sample_symbols = {selected[i] for i in (0, len(selected) // 2, len(selected) - 1)}
    observed_clocks = {}
    for code in selected:
        rows = bridge_rows(
            pd.read_parquet(root / "daily" / (code + ".parquet"), columns=list(DAILY_COLUMNS)),
            sessions,
            code,
        )
        observed = max(_clock(clocks[f"raw/{code}/{basis}.json"]) for basis in ("raw", "hfq"))
        observed_clocks[code] = observed.isoformat()
        frame, reasons = batch_values(rows, sessions, benchmark)
        if code in sample_symbols:
            checks += _reference_checks(
                rows, sessions, frame, reasons, benchmark, observed, benchmark_observed, audit, code
            )
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(sessions), [code[:2].upper() + code[3:]]],
            names=["datetime", "instrument"],
        )
        frame.index = reasons.index = index
        # All history above participates in warmup; only the predeclared
        # decision window is retained in the training table, never dropna.
        keep = frame.index.get_level_values("datetime").isin(pd.to_datetime(decisions))
        frame, reasons = frame.loc[keep], reasons.loc[keep]
        parts.append(frame.loc[:, list(COLUMNS)])
        reason_parts.append(reasons)
    codes = [code[:2].upper() + code[3:] for code in selected]
    grid = pd.MultiIndex.from_product(
        [pd.to_datetime(decisions), codes], names=["datetime", "instrument"]
    )
    values, reasons = pd.concat(parts).reindex(grid), pd.concat(reason_parts).reindex(grid)
    require(
        values.index.equals(grid)
        and list(values.columns) == list(COLUMNS)
        and len(values) == len(decisions) * len(selected)
        and not np.isinf(values.to_numpy()).any(),
        "COMPLETE_OUTPUT_GRID",
    )
    values.to_parquet(target / "public-features.parquet")
    reasons.to_parquet(target / "candidate-reasons.parquet")
    write_once(
        target / "reference-checks.json",
        {
            "absolute_tolerance": ATOL,
            "relative_tolerance": RTOL,
            "selection": (
                "FIXED_SYMBOL_POSITIONS_0_MIDDLE_LAST_DATES_BOUNDARIES_PLUS_FINITE_QUANTILES"
            ),
            "finite_point_selection_is_not_return_or_effect_selection": True,
            "checks": checks,
        },
    )
    coverage = []
    finite_verified = set()
    for definition in reference.catalog():
        name = definition["factor_id"]
        finite_count = int(np.isfinite(values[name].to_numpy()).sum()) if name in values else 0
        counts = Counter(str(value) for value in reasons[name].tolist() if value)
        own = [row for row in checks if row["factor_id"] == name]
        passed = bool(own) and all(row["passed"] for row in own)
        checked_finite = sum(row["reference_value"] is not None for row in own)
        if passed and checked_finite:
            finite_verified.add(name)
        coverage.append(
            {
                **definition,
                "selectable_column": name in COLUMNS,
                "finite_rows": finite_count,
                "total_grid_rows": len(grid),
                "missing_rows": len(grid) - finite_count,
                "reasons": dict(counts),
                "reference_check_count": len(own),
                "finite_reference_checks": checked_finite,
                "reference_checks_passed": passed,
            }
        )
    after_pins, after_clocks = _input_snapshot(root, manifest, names, audit)
    require(
        after_pins == input_pins
        and after_clocks == clocks
        and _source_pins() == sources
        and documents == {name: file_hash(root / name) for name in documents},
        "INPUT_OR_SOURCE_CHANGED",
    )
    matched = all(row["passed"] for row in checks)
    state = (
        "MATERIALIZED_REFERENCE_CHECKED"
        if matched and len(finite_verified) >= 10
        else "FAILED_REFERENCE_PARITY"
        if not matched
        else "INCOMPLETE_NUMERICAL_COVERAGE"
    )
    try:
        qlib_version = metadata.version("pyqlib")
    except metadata.PackageNotFoundError:
        qlib_version = None
    body = {
        "schema_version": SCHEMA,
        "state": state,
        "runtime": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "installed_pyqlib": qlib_version,
            "qlib_provider_used_for_calculation": False,
        },
        "source_revision": source_revision,
        "sources": sources,
        "dataset_id": data["dataset_id"],
        "dataset_root": str(root),
        "dataset_documents": documents,
        "input_files": input_pins,
        "input_source_clocks": clocks,
        "acceptance_observed_at": proof["observed_at"],
        "security_evidence_observed_at": observed_clocks,
        "benchmark_evidence_observed_at": benchmark_observed.isoformat()
        if benchmark_observed
        else None,
        "audit_asof": audit.isoformat(),
        "completed_at": datetime.now(UTC).isoformat(),
        "membership_rule": selection_rule,
        "scope": scope,
        "source_membership_count": len(data["instruments"]),
        "selected_original_codes": selected,
        "instruments": codes,
        "sessions": sessions,
        "decision_sessions": decisions,
        "grid_rows": len(grid),
        "column_order": list(COLUMNS),
        "coverage": coverage,
        "numeric_validation": {
            "all_checks_passed": matched,
            "finite_verified_factor_count": len(finite_verified),
            "finite_verified_factors": sorted(finite_verified),
            "minimum_required": 10,
            "absolute_tolerance": ATOL,
            "relative_tolerance": RTOL,
        },
        "compute_policy": "ONE_SECURITY_AT_A_TIME_FIXED_MAX80_WINDOW_ARRAYS_ATR_ONE_PASS",
        "input_units": reference.FIELD_UNITS,
        "provider_float32_values_used": False,
        "historical_pit_certified": False,
        "clock_policy": reference.CLOCK_POLICY,
        "input_filled": False,
        "model_fit": False,
        "prediction": False,
        "backtest": False,
        "registry_changed": False,
        "live_trading_enabled": False,
        "paper_admission": False,
        "input_before_after_scope": "CONSUMED_FIRST200_RAW_HFQ_DAILY_BENCHMARK_AND_DOCUMENTS_ONLY",
        "initial_full_parent_manifest_files_verified": True,
        "limitations": [
            "FIRST200_DEVELOPMENT_NOT_FULL4422_FACTOR_ACCEPTANCE",
            "RETROSPECTIVE_SNAPSHOT_NOT_PROSPECTIVE_OR_HISTORICAL_PIT",
            "TWELVE_DEFINITIONS_NOT_TWELVE_INDEPENDENT_ALPHAS",
            "TURNOVER_NOT_COLLECTED_NOT_SELECTABLE",
            "NATR_PREFIX_GAPS_NEVER_RESTART",
            "NO_INFORMATION_INCREMENT_OR_PROFITABILITY_ACCEPTANCE",
        ],
        "files": inventory(target),
    }
    receipt = {**body, "materialization_id": digest(body)}
    write_once(target / "materialization.json", receipt)
    return receipt
