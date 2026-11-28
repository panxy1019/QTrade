"""Explicit, pinned reuse of a physically verified full-scope legacy materialization.

The old archive remains read-only. Provider files are copied, rather than linked,
because new feature fields belong exclusively to the new preparation. Only the
float64 execution quote projection is rebuilt from the accepted source; legacy
factors, labels, qualification masks and their provenance are reused verbatim.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from qtrade.research import combinatorial_data, dynamic_pool, library_factors
from qtrade.research import combinatorial_execution as legacy
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

from .contract import inventory, plain_path, read_json, require, write_once


def validate_reference(
    reference_run: Path,
    expected_result_sha256: str,
    *,
    pins: dict[str, str],
    spec: dict[str, Any],
    scope: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """A result pin is mandatory; matching names or a previous audit is insufficient."""
    require(scope == "full", "REFERENCE_FULL_SCOPE_ONLY")
    require(
        type(expected_result_sha256) is str
        and re.fullmatch(r"[a-f0-9]{64}", expected_result_sha256) is not None,
        "REFERENCE_RESULT_PIN_REQUIRED",
    )
    root = plain_path(reference_run)
    require(file_hash(root / "result.json") == expected_result_sha256, "REFERENCE_RESULT_PIN")
    result = legacy.verify_result(root)
    prior, materialization = (
        read_json(root / "spec.json"),
        read_json(root / "inputs/materialization.json"),
    )
    attempt, frozen = read_json(root / "attempt.json"), read_json(root / "model/frozen.json")
    current = legacy._sources()
    require(
        attempt["sources"] == frozen["identity"]["source_sha256"] == current,
        "REFERENCE_SHARED_ALGORITHM_SOURCE_PINS",
    )
    require(
        attempt["run_id"] == result["run_id"]
        and attempt["spec_sha256"] == result["spec_sha256"] == digest(prior),
        "REFERENCE_ATTEMPT_BINDING",
    )
    require(
        prior["dataset_id"] == materialization["dataset_id"] == pins["dataset_id"]
        and prior["dataset_contract_sha256"]
        == materialization["contract_sha256"]
        == pins["contract_sha256"]
        and materialization["manifest_sha256"] == pins["manifest_sha256"]
        and prior.get("acceptance_sha256") == pins["acceptance_sha256"],
        "REFERENCE_DATASET_BINDING",
    )
    require(prior["segments"] == spec["segments"], "REFERENCE_DECISION_SEGMENTS")
    order = list(library_factors.ALIASES)
    require(
        prior["factor_ids"] == materialization["factor_ids"] == spec["factor_ids"] == order
        and frozen["identity"]["factor_ids"] == order
        and frozen["identity"]["factor_refs"] == materialization["factor_refs"],
        "REFERENCE_ORDERED_NINE_FACTORS",
    )
    require(
        frozen["identity"]["feature_values_sha256"] == file_hash(root / "inputs/factors.parquet")
        and frozen["identity"]["eligibility_labels_sha256"]
        == file_hash(root / "inputs/eligibility-labels.parquet")
        and frozen["identity"]["execution_status_sha256"]
        == file_hash(root / "inputs/execution-status.parquet"),
        "REFERENCE_MATERIALIZED_INPUT_PINS",
    )
    require(
        materialization["strategy_close_units"] == "NORMALIZED_HFQ_PRICE_NOT_RAW_CNY"
        and materialization["future_label_validity_used_for_score_mask"] is False,
        "REFERENCE_NUMERICAL_CONTRACT",
    )
    return root, result, materialization


def load_reference_bundle(
    *,
    dataset_root: Path,
    data: dict[str, Any],
    pins: dict[str, str],
    spec: dict[str, Any],
    reference_run: Path,
    expected_result_sha256: str,
    output: Path,
) -> dict[str, Any]:
    import pandas as pd  # type: ignore[import-untyped]

    root, result, materialization = validate_reference(
        reference_run,
        expected_result_sha256,
        pins=pins,
        spec=spec,
        scope="full",
    )
    target = output / "inputs"
    require(
        not target.exists() and not output.is_relative_to(root) and not root.is_relative_to(output),
        "REFERENCE_DISJOINT_COPY",
    )
    source_inputs = root / "inputs"
    expected = {
        name.removeprefix("inputs/"): value
        for name, value in result["files"].items()
        if name.startswith("inputs/")
    }
    require(bool(expected), "REFERENCE_INPUT_FILES")
    for name, pin in expected.items():
        source, destination = source_inputs / name, target / name
        require(
            not source.is_symlink() and source.is_file() and source.stat().st_nlink == 1,
            "REFERENCE_PLAIN_INPUT_FILE",
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        require(
            destination.stat().st_nlink == 1
            and file_hash(destination) == pin["sha256"]
            and destination.stat().st_size == pin["bytes"],
            "REFERENCE_COPY_BYTES",
        )
    require(inventory(target) == expected, "REFERENCE_COPIED_INPUT_INVENTORY")
    factors = pd.read_parquet(target / "factors.parquet")
    fields = pd.read_parquet(target / "eligibility-labels.parquet")
    controls = pd.read_parquet(target / "execution-status.parquet")
    calendar = data["sessions"]
    decisions = [
        day for day in calendar if any(a <= day <= z for a, z in spec["segments"].values())
    ]
    require(
        bool(decisions)
        and factors.index.equals(fields.index)
        and list(factors.columns) == list(library_factors.ALIASES),
        "REFERENCE_FEATURE_GRID",
    )
    require(
        sorted(set(str(day.date()) for day in factors.index.get_level_values("datetime")))
        == decisions,
        "REFERENCE_OBSERVED_DECISIONS",
    )
    require(
        materialization["provider_calendar"]["observed_sessions"] == len(calendar)
        and materialization["provider_calendar"]["last_observed_session"] == calendar[-1],
        "REFERENCE_PROVIDER_CALENDAR",
    )
    symbols = [combinatorial_data.qlib_code(code) for code in data["instruments"]]
    require(
        set(factors.index.get_level_values("instrument")) == set(symbols),
        "REFERENCE_FULL_MEMBERSHIP",
    )
    quote_start = max(0, calendar.index(decisions[0]) - 61)
    quote_days = calendar[quote_start : calendar.index(decisions[-1]) + 2]
    quote_parts = []
    for offset in range(0, len(data["instruments"]), 100):
        rows = dynamic_pool.load_daily(dataset_root, data["instruments"][offset : offset + 100])
        for code, daily in rows.groupby("instrument", sort=True):
            daily = daily.sort_values("date")
            require(daily["date"].tolist() == calendar, "REFERENCE_SOURCE_SESSION_GRID")
            quotes = combinatorial_data.normalize_quotes(daily, calendar).loc[
                pd.to_datetime(quote_days)
            ]
            quotes = quotes.rename_axis("datetime").copy()
            quotes["instrument"] = combinatorial_data.qlib_code(code)
            quote_parts.append(quotes.reset_index().set_index(["datetime", "instrument"]))
    quotes = pd.concat(quote_parts).sort_index()
    require(quotes.index.equals(controls.index), "REFERENCE_EXECUTION_GRID")
    benchmark = None
    benchmark_path = dataset_root / "benchmark/sh.510300.parquet"
    if benchmark_path.is_file():
        rows = dynamic_pool.load_benchmark(dataset_root)
        benchmark_quotes = combinatorial_data.normalize_quotes(rows, calendar).loc[
            pd.to_datetime(quote_days)
        ]
        benchmark_quotes = benchmark_quotes.rename_axis("datetime").copy()
        benchmark_quotes["instrument"] = "SH510300"
        benchmark_quotes = benchmark_quotes.reset_index().set_index(["datetime", "instrument"])
        benchmark = {
            "provider_root": target / "provider",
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
    evidence = {
        "schema_version": "qtrade.qlib-core-reference-reuse.v1",
        "mode": "INPUT_BYTES_REUSED_NO_FIT",
        "reference_root": str(root),
        "reference_run_id": result["run_id"],
        "reference_result_sha256": expected_result_sha256,
        "reference_spec_sha256": result["spec_sha256"],
        "dataset": pins,
        "copied_inputs_file_count": len(expected),
        "copied_inputs_bytes": sum(row["bytes"] for row in expected.values()),
        "copied_inputs_inventory_sha256": digest(expected),
        "copy_policy": "INDEPENDENT_FILES_NO_HARDLINK_OR_SYMLINK",
        "provider_extensions": "NEW_COPY_ONLY_ORIGINAL_PROVIDER_REMAINS_READ_ONLY",
        "quote_policy": "AUDITED_FLOAT64_NORMALIZE_QUOTES_FROM_SAME_ACCEPTED_DAILY_SOURCE",
        "legacy_factor_computation_performed": False,
        "model_fit_performed": False,
        "prediction_performed": False,
        "portfolio_replay_performed": False,
        "shared_algorithm_sources": legacy._sources(),
    }
    write_once(output / "reference-reuse.json", evidence)
    return {
        "provider_root": target / "provider",
        "calendar": calendar,
        "instruments": symbols,
        "factors": factors,
        "factor_refs": materialization["factor_refs"],
        "labels": fields["label"],
        "label_endpoints": fields["label_endpoint"],
        "score_eligible": fields["score_eligible"],
        "train_eligible": fields["train_eligible"],
        "learning_eligible": fields["learning_eligible"],
        "valuation_controls": controls,
        "quotes": quotes,
        "raw_closes": quotes[["$close"]].rename(columns={"$close": "close"}),
        "strategy_close_units": materialization["strategy_close_units"],
        "market_benchmark": benchmark,
        "reference_reuse": evidence,
        "reference_feature_path": target / "factors.parquet",
    }


def verify_reference_unchanged(evidence: dict[str, Any]) -> None:
    root = Path(evidence["reference_root"])
    require(
        file_hash(root / "result.json") == evidence["reference_result_sha256"],
        "REFERENCE_CHANGED_DURING_PREPARATION",
    )
    result = legacy.verify_result(root)
    require(
        result["run_id"] == evidence["reference_run_id"]
        and result["spec_sha256"] == evidence["reference_spec_sha256"]
        and legacy._sources() == evidence["shared_algorithm_sources"],
        "REFERENCE_CHANGED_DURING_PREPARATION",
    )
