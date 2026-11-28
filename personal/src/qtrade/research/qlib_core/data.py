"""Prepare one immutable Provider/feature snapshot and reuse it for native tasks.

The accepted source is never changed. The 200-stock scope is the first200 fixed
source members, before looking at prices or eligibility; day-local
qualification, gaps, next-close labels and endpoint purging remain unchanged.
"""

from __future__ import annotations

import inspect
import os
import re
import shutil
import sys
from datetime import UTC, date, datetime
from importlib import import_module
from pathlib import Path
from typing import Any

from qtrade.research import combinatorial_data, dynamic_pool, library_factors
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import features
from qtrade.research.qlib_core.contract import (
    SCHEMA,
    inventory,
    plain_path,
    read_json,
    require,
    source_pins,
    write_once,
)
from qtrade.research.workflow import digest

SUBSET_RULE = "FIRST200_IMMUTABLE_SOURCE_MEMBERSHIP_ORDER_BEFORE_PRICE_FILTERING"


def _runtime() -> dict[str, Any]:
    require(sys.version_info[:2] == (3, 11), "PYTHON311_REQUIRED")
    qlib = import_module("qlib")
    require(qlib.__version__ == "0.9.7", "QLIB097_REQUIRED")
    return {"python": sys.version.split()[0], "qlib": qlib.__version__}


def _disabled() -> None:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")


def _initialize_feature_provider(provider: Path, selected_sets: tuple[str, ...]) -> dict[str, Any]:
    """Use Qlib's public per-instrument joblib interface only for preparation."""
    policy = {
        "scope": "FEATURE_PREPARATION_ONLY",
        "kernels": min(8, os.cpu_count() or 1), "joblib_backend": "loky",
        "expression_cache": None, "dataset_cache": None,
        "symbol_shard": 100, "session_chunk": 64,
        "training_numeric_threads_changed": False,
        "native_expression_evaluation_requested": any(name != "legacy9" for name in selected_sets),
    }
    if policy["native_expression_evaluation_requested"]:
        for name, expected in library_factors.NATIVE_SOURCES.items():
            require(file_hash(Path(inspect.getfile(import_module(name)))) == expected,
                    "AUDITED_NATIVE_EXPRESSION_SOURCE")
        import_module("qlib").init(
            provider_uri=str(provider), region="cn", kernels=policy["kernels"],
            expression_cache=None, dataset_cache=None, joblib_backend=policy["joblib_backend"],
        )
    return policy


def normalize_segments(value: Any) -> dict[str, list[str]]:
    if type(value) is list:
        value = {row["name"]: [row["start"], row["end"]] for row in value}
    require(type(value) is dict and set(value) == {"train", "valid", "test"}, "SEGMENTS")
    result = {}
    for name in ("train", "valid", "test"):
        bounds = value[name]
        require(type(bounds) is list and len(bounds) == 2
                and all(type(day) is str and date.fromisoformat(day).isoformat() == day
                        for day in bounds) and bounds[0] <= bounds[1], "SEGMENT_DATES")
        result[name] = list(bounds)
    require(result["train"][1] < result["valid"][0]
            and result["valid"][1] < result["test"][0], "SEGMENT_OVERLAP")
    return result


def select_instruments(instruments: list[str], scope: str) -> list[str]:
    require(scope in {"subset200", "full"}, "SCOPE")
    require(bool(instruments) and len(instruments) == len(set(instruments)), "MEMBERSHIP")
    if scope == "full":
        return list(instruments)
    require(len(instruments) >= 200, "SUBSET200_PARENT_COUNT")
    return list(instruments[:200])


def _data_pins(root: Path) -> dict[str, str]:
    contract = read_json(root / "contract.json")
    return {"dataset_id": contract["dataset_id"],
            "contract_sha256": file_hash(root / "contract.json"),
            "manifest_sha256": file_hash(root / "manifest.json"),
            "acceptance_sha256": file_hash(root / "quality-acceptance.json")}


def _accepted_source(root: Path) -> dict[str, Any]:
    from qtrade.research.research_dataset_acceptance import verify_acceptance

    # Full physical verification is done once at preparation. Model tasks later
    # verify the prepared physical files plus these immutable source document pins.
    data = dynamic_pool.load_general_dataset(root)
    proof = verify_acceptance(root, expected_contract_sha256=data["contract_sha256"])
    require(data["physical_files_verified_in_this_read"] is True
            and data["quality"]["large_run_allowed"] is True
            and proof["state"] == "PASSED" and proof["formal_experiments_allowed"] is True,
            "ACCEPTED_PHYSICAL_SOURCE_REQUIRED")
    require(proof["instrument_count"] == proof["actual_covered_instruments"]
            == len(data["instruments"])
            and proof["rows_checked"] == len(data["instruments"]) * len(data["sessions"]),
            "ACCEPTED_SOURCE_COVERAGE")
    data["acceptance"] = proof
    return data


def _derive_subset(parent: Path, output: Path, data: dict[str, Any],
                   instruments: list[str]) -> tuple[Path, dict[str, Any]]:
    """Copy selected original bytes; derived scope is not a new independent audit."""
    output.mkdir()
    body = {key: value for key, value in data["contract"].items() if key != "dataset_id"}
    body.update(instruments=instruments, target_instruments=len(instruments),
                migration_subset={"parent": _data_pins(parent), "rule": SUBSET_RULE,
                                  "history_completeness_filter": False})
    contract = {**body, "dataset_id": digest(body)}
    write_once(output / "contract.json", contract)
    names = [f"daily/{code}.parquet" for code in instruments]
    if (parent / "benchmark/sh.510300.parquet").is_file():
        names.append("benchmark/sh.510300.parquet")
    for name in names:
        source, target = parent / name, output / name
        require(name in data["manifest_files"], "SUBSET_SOURCE_NOT_PINNED")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        require(file_hash(target) == data["manifest_files"][name]["sha256"], "SUBSET_COPY_CHANGED")
    write_once(output / "manifest.json", {
        "schema_version": "qtrade.dynamic-pool-manifest.v1", "dataset_id": contract["dataset_id"],
        "contract_sha256": file_hash(output / "contract.json"), "files": inventory(output),
        "coverage": {"expected_instruments": len(instruments)},
        "state": "DERIVED_MIGRATION_SUBSET_OF_ACCEPTED_PARENT", "formal_experiments_allowed": False,
        "historical_pit_certified": False,
    })
    return output, contract


def prepare_bundle(*, dataset_root: Path, output: Path, spec: dict[str, Any],
                   source_revision: str, scope: str = "full",
                   feature_set: str = "all", reference_run: Path | None = None,
                   reference_result_sha256: str | None = None) -> dict[str, Any]:
    """Create an immutable reusable snapshot; partial directories require review.

    No fit, prediction, backtest, queue, account or current-pointer write occurs.
    The prepared feature scope is independent of model, policy and cost choices.
    """
    _disabled()
    require((reference_run is None) == (reference_result_sha256 is None),
            "REFERENCE_PATH_AND_RESULT_PIN_REQUIRED_TOGETHER")
    require(reference_run is None or scope == "full", "REFERENCE_FULL_SCOPE_ONLY")
    runtime = _runtime()
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    require(feature_set in {*features.FEATURE_SET_IDS, "all"}, "FEATURE_SET")
    dataset_root, output = plain_path(dataset_root), plain_path(output, exists=False)
    repository = Path(__file__).resolve().parents[4]
    require(not output.exists(), "CREATE_ONLY_PREPARATION")
    require(not output.is_relative_to(dataset_root) and not dataset_root.is_relative_to(output)
            and not output.is_relative_to(repository) and not repository.is_relative_to(output),
            "DISJOINT_PREPARATION_ROOT")
    require(output.parent.is_dir(), "PREPARATION_PARENT_REQUIRED")
    if reference_run is not None:
        reference_root = plain_path(reference_run)
        require(not output.is_relative_to(reference_root)
                and not reference_root.is_relative_to(output), "REFERENCE_DISJOINT_COPY")
    segments = normalize_segments(spec["segments"])
    sources = source_pins()
    data = _accepted_source(dataset_root)
    pins = _data_pins(dataset_root)
    require(spec["dataset_id"] == pins["dataset_id"]
            and spec["dataset_contract_sha256"] == pins["contract_sha256"]
            and spec.get("acceptance_sha256", pins["acceptance_sha256"])
            == pins["acceptance_sha256"], "SOURCE_BINDING")
    observed = data["sessions"]
    require(all(start in observed and end in observed for start, end in segments.values()),
            "SEGMENTS_OBSERVED")
    if scope == "subset200":
        # M1 is a real three-calendar-year research scope, not a tiny wiring test.
        require([date.fromisoformat(segments[name][0]).year
                 for name in ("train", "valid", "test")]
                == list(range(date.fromisoformat(segments["train"][0]).year,
                              date.fromisoformat(segments["train"][0]).year + 3))
                and all(sum(start <= day <= end for day in observed) >= 150
                        for start, end in segments.values()), "THREE_YEAR_SUBSET_REQUIRED")
    instruments = select_instruments(data["instruments"], scope)
    output.mkdir()
    source = dataset_root
    materialized_spec = {**spec, "factor_ids": list(library_factors.ALIASES),
                         "segments": segments, "wiring_only": False}
    if scope == "subset200":
        data["manifest_files"] = read_json(dataset_root / "manifest.json")["files"]
        source, derived = _derive_subset(dataset_root, output / "derived-source", data, instruments)
        materialized_spec.update(dataset_id=derived["dataset_id"],
                                 dataset_contract_sha256=file_hash(source / "contract.json"))
    if reference_run is None:
        bundle = combinatorial_data.load_combinatorial_bundle(
            source, materialized_spec, output / "inputs", source_revision)
    else:
        from .reference import load_reference_bundle

        require(spec["factor_ids"] == list(library_factors.ALIASES),
                "REFERENCE_ORDERED_NINE_FACTORS")
        assert reference_result_sha256 is not None
        bundle = load_reference_bundle(
            dataset_root=dataset_root, data=data, pins=pins, spec=materialized_spec,
            reference_run=reference_run, expected_result_sha256=reference_result_sha256,
            output=output)
    bundle["quotes"].to_parquet(output / "quotes.parquet")
    benchmark = bundle.get("market_benchmark")
    if benchmark is not None:
        benchmark["quotes"].to_parquet(output / "benchmark-quotes.parquet")
    (output / "features").mkdir()
    selected_sets = features.FEATURE_SET_IDS if feature_set == "all" else (feature_set,)
    compute_parallelism = _initialize_feature_provider(bundle["provider_root"], selected_sets)
    definitions = {}
    vwap_checks, failures = [], {}
    for name in selected_sets:
        try:
            definition = features.descriptor(name)
            if name == "alpha158":
                for offset in range(0, len(instruments), 100):
                    rows = dynamic_pool.load_daily(source, instruments[offset:offset + 100])
                    for code, daily in rows.groupby("instrument", sort=True):
                        vwap_checks.append(features.write_alpha_vwap(
                            bundle["provider_root"], combinatorial_data.qlib_code(code),
                            daily.sort_values("date"), observed))
                require(sum(item["valid_observed_rows"] for item in vwap_checks) > 0,
                        "ALPHA158_NO_OBSERVED_VWAP")
            if name == "legacy9":
                frame = bundle["factors"]
                definition["factor_refs"] = bundle["factor_refs"]
            else:
                frame = features.evaluate(bundle["provider_root"], bundle["instruments"],
                                          bundle["factors"].index, definition)
        except ValueError as error:
            if name != "alpha158" or not str(error).startswith("QLIB_CORE_DATA_"):
                raise
            failures[name] = {"state": "REJECTED", "reason": str(error)}
            continue
        destination = output / "features" / (name + ".parquet")
        if name == "legacy9" and "reference_feature_path" in bundle:
            shutil.copyfile(bundle["reference_feature_path"], destination)
        else:
            frame.to_parquet(destination)
        definitions[name] = {**definition, "path": destination.relative_to(output).as_posix(),
                             "rows": len(frame),
                             "feature_nan_counts": {column: int(frame[column].isna().sum())
                                                    for column in frame.columns},
                             "nonfinite_to_missing": frame.attrs.get("nonfinite_to_missing", 0)}
    require(_data_pins(dataset_root) == pins and source_pins() == sources,
            "PREPARATION_INPUT_CHANGED")
    if "reference_reuse" in bundle:
        from .reference import verify_reference_unchanged

        verify_reference_unchanged(bundle["reference_reuse"])
    body = {"schema_version": SCHEMA, "state": "PREPARED_RESEARCH_ONLY",
            "prepared_at": datetime.now(UTC).isoformat(), "dataset": pins,
            "dataset_root": str(dataset_root), "segments": segments,
            "source_revision": source_revision, "sources": sources, "runtime": runtime,
            "reference_reuse": bundle.get("reference_reuse"),
            "compute_parallelism": compute_parallelism,
            "scope": {"id": scope, "instruments": instruments,
                      "instrument_count": len(instruments),
                      "parent_instrument_count": len(data["instruments"]),
                      "selection_rule": SUBSET_RULE if scope == "subset200" else "ALL_MEMBERS",
                      "history_completeness_filter": False,
                      "qualification": "ORIGINAL_EXPLICIT_DYNAMIC_DAILY_MASKS",
                      "decision_sessions": sorted(set(str(day.date()) for day in
                                                       bundle["factors"].index.get_level_values("datetime")))},
            "calendar": bundle["calendar"], "instruments": bundle["instruments"],
            "provider_path": "inputs/provider", "input_path": "inputs",
            "feature_sets": definitions, "feature_set_failures": failures,
            "strategy_close_units": bundle["strategy_close_units"],
            "market_benchmark": None if benchmark is None else {
                "instruments": benchmark["instruments"],
                "source_sha256": benchmark["source_sha256"],
                "limitations": benchmark["limitations"]},
            "vwap_source_checks": vwap_checks,
            "label_basis": "ORIGINAL_FLOAT64_HFQ_CLOSE_RETURN_NOT_PROVIDER_ROUNDING",
            "future_label_validity_used_for_score_mask": False,
            "historical_point_in_time_certified": False, "live_trading_enabled": False,
            "paper_admission": False, "files": inventory(output),
            "limitations": ["RETROSPECTIVE_ACCEPTED_PARENT_NOT_HISTORICAL_PIT",
                            "PREPARATION_NOT_FIT_BACKTEST_OR_FORWARD_ACCEPTANCE",
                            "SUBSET200_CANNOT_SUBSTITUTE_FULL4422_ACCEPTANCE",
                            "NEW_NATIVE9_CHANGES_DECIMAL3_NUMERICAL_SEMANTICS",
                            "ALPHA158_FEATURE_INF_BECOMES_MISSING_BEFORE_TRAIN_ONLY_IMPUTATION"]}
    result = {**body, "preparation_id": digest(body)}
    write_once(output / "preparation.json", result)
    return result


def preparation_root(path: Path) -> Path:
    path = plain_path(path)
    for root in (path, path.parent, path.parent.parent):
        if (root / "preparation.json").is_file():
            return root
    raise ValueError("QLIB_CORE_DATA_PREPARATION_MISSING")


def verify_preparation(root: Path, expected_sha256: str | None = None,
                       dataset_root: Path | None = None, *,
                       verify_files: bool = True) -> dict[str, Any]:
    _disabled()
    root = preparation_root(root)
    path = root / "preparation.json"
    require(expected_sha256 is None or file_hash(path) == expected_sha256, "PREPARATION_PIN")
    value = read_json(path)
    body = {key: item for key, item in value.items() if key != "preparation_id"}
    require(value["schema_version"] == SCHEMA and value["state"] == "PREPARED_RESEARCH_ONLY"
            and digest(body) == value["preparation_id"], "PREPARATION_IDENTITY")
    require(value["live_trading_enabled"] is False and value["paper_admission"] is False,
            "PREPARATION_AUTHORITY")
    source = plain_path(dataset_root or Path(value["dataset_root"]))
    require(str(source) == value["dataset_root"] and _data_pins(source) == value["dataset"],
            "PREPARATION_DATA_BINDING")
    require(source_pins() == value["sources"], "PREPARATION_SOURCE_CHANGED")
    if verify_files:
        require(inventory(root, excluded=("preparation.json",)) == value["files"],
                "PREPARATION_PHYSICAL_CHANGED")
    return value


def feature_spec(spec: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    selected = list(bundle["factors"].columns)
    requested = spec["factor_ids"]
    require(requested == ["Alpha158"] if spec.get("feature_set_id") == "alpha158"
            else bool(requested) and len(requested) == len(set(requested))
            and set(requested) <= set(selected), "SELECTED_FEATURES")
    return {**spec, "factor_ids": selected if requested == ["Alpha158"] else list(requested),
            "segments": normalize_segments(spec["segments"])}


def validate_prepared_segments(segments: Any, receipt: dict[str, Any]) -> dict[str, list[str]]:
    """All requested observed decisions must already exist; never extrapolate."""
    result = normalize_segments(segments)
    available = set(receipt["scope"]["decision_sessions"])
    calendar = receipt["calendar"]
    for start, end in result.values():
        require(calendar[0] <= start <= end <= calendar[-1], "PREPARED_SEGMENTS")
        observed = {day for day in calendar if start <= day <= end}
        require(bool(observed) and observed <= available, "PREPARED_SEGMENTS")
    return result


def load_bundle(dataset_root: Path, provider: Path, spec: dict[str, Any],
                progress: Any = None) -> dict[str, Any]:
    """Read and verify, never rematerialize a Provider or calculate features."""
    import pandas as pd

    root = preparation_root(provider)
    receipt = verify_preparation(root, spec.get("preparation_sha256"), dataset_root)
    require(spec["dataset_id"] == receipt["dataset"]["dataset_id"]
            and spec["dataset_contract_sha256"] == receipt["dataset"]["contract_sha256"],
            "TASK_DATA_BINDING")
    validate_prepared_segments(spec["segments"], receipt)
    name = spec.get("feature_set_id", "legacy9")
    from . import feature_registry

    if name == feature_registry.COMPOSED_ID:
        projected = feature_registry.project(root, receipt, spec)
        definition, factors = projected["feature_definition"], projected["factors"]
        feature_values_path = None
        feature_values_sha256 = projected["feature_values_sha256"]
    else:
        require(name in receipt["feature_sets"], "FEATURE_SET_NOT_PREPARED")
        definition = receipt["feature_sets"][name]
        factors = pd.read_parquet(root / definition["path"])
        feature_values_path = root / definition["path"]
        feature_values_sha256 = file_hash(feature_values_path)
    fields = pd.read_parquet(root / "inputs/eligibility-labels.parquet")
    controls = pd.read_parquet(root / "inputs/execution-status.parquet")
    quotes = pd.read_parquet(root / "quotes.parquet")
    require(factors.index.equals(fields.index)
            and factors.columns.tolist() == definition["factor_ids"], "PREPARED_GRID")
    benchmark = receipt["market_benchmark"]
    if benchmark is not None:
        benchmark_quotes = pd.read_parquet(root / "benchmark-quotes.parquet")
        benchmark = {**benchmark, "provider_root": root / receipt["provider_path"],
                     "calendar": receipt["calendar"], "quotes": benchmark_quotes,
                     "raw_closes": benchmark_quotes[["$close"]].rename(columns={"$close": "close"})}
    bundle = {"provider_root": root / receipt["provider_path"], "preparation_root": root,
              "input_root": root / "inputs", "feature_values_path": feature_values_path,
              "calendar": receipt["calendar"], "instruments": receipt["instruments"],
              "factors": factors, "factor_refs": definition["factor_refs"],
              "feature_values_sha256": feature_values_sha256,
              "eligibility_labels_sha256": file_hash(root / "inputs/eligibility-labels.parquet"),
              "execution_status_sha256": file_hash(root / "inputs/execution-status.parquet"),
              "valuation_controls": controls, "labels": fields["label"],
              "label_endpoints": fields["label_endpoint"],
              "score_eligible": fields["score_eligible"],
              "train_eligible": fields["train_eligible"],
              "learning_eligible": fields["learning_eligible"],
              "strategy_close_units": receipt["strategy_close_units"], "quotes": quotes,
              "raw_closes": quotes[["$close"]].rename(columns={"$close": "close"}),
              "market_benchmark": benchmark, "preparation_id": receipt["preparation_id"]}
    if name == feature_registry.COMPOSED_ID:
        bundle.update(feature_binding=projected["feature_binding"], feature_definition=definition)
    effective = feature_spec(spec, bundle)
    # Preserve requested order and matching references for model identity.
    bundle["factors"] = factors.loc[:, effective["factor_ids"]]
    references = dict(zip(definition["factor_ids"], definition["factor_refs"], strict=True))
    bundle["factor_refs"] = [references[column] for column in effective["factor_ids"]]
    if callable(progress):
        progress("PREPARED_DATA_VERIFIED")
    return bundle


def prepare_views(bundle: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    from qtrade.research.combinatorial_execution import prepare_views as original

    return original(bundle, feature_spec(spec, bundle))


def native_datasets(views: dict[str, Any], spec: dict[str, Any],
                    restored: Path | None = None) -> tuple[Any, Any, Any]:
    from qtrade.research.combinatorial_execution import native_datasets as original

    return original(views, {**spec, "factor_ids": list(views["frame"]["feature"].columns),
                            "segments": normalize_segments(spec["segments"])}, restored)
