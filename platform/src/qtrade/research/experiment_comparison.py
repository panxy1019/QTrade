"""Compare verified explicit research archives without rewriting their results.

Reuse audit: original factor/archive and legacy-comparison verifiers own archive
admission and metric reconstruction. This module supplies multi-run grouping,
portable views and immutable input references. No rerun, registry, fitting,
publication, model control, arbitrary import or gateway is introduced.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Any, cast
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_publication import verify_signed
from qtrade.research.strategy_contract import validate_data_binding
from qtrade.research.workflow import canonical, digest

SCHEMA = "qtrade.research-experiment-comparison.v1"
ARCHIVE_SCHEMA = "qtrade.research-experiment-comparison-archive.v1"
MAX_FILES = 100_000
MAX_FILE_BYTES = 64 * 1024**2
MAX_ARCHIVE_BYTES = 2300 * 1024**2
METRIC_NAMES = ("total_return_net", "annual_return_net", "max_drawdown",
                "mean_daily_turnover", "sharpe_net", "benchmark_return")
SOURCE_FILES = ("src/qtrade/research/experiment_comparison.py",
                "scripts/compare_research_experiments.py")
LIMITATIONS = [
    "RETROSPECTIVE_RESEARCH_NOT_UNSEEN_FORWARD_PERFORMANCE",
    "NO_PIT_SURVIVORSHIP_OR_CORPORATE_ACTION_CERTIFICATION_ADDED",
    "EXACT_PROTOCOL_GROUPS_NO_CROSS_GROUP_PERFORMANCE_RANKING",
    "MISSING_POLICY_FIELDS_NEVER_FILLED_FROM_CURRENT_DEFAULTS",
    "REJECTED_RUNS_HAVE_NO_ACCEPTED_RETURN_OR_PERFORMANCE_RANK",
    "LEGACY_COMPARISON_REUSED_AS_SEPARATE_REFERENCE_WITHOUT_RECOMPUTATION",
    "CHECKSUMS_BIND_INPUT_BYTES_NOT_EXTERNAL_SIGNATURE_OR_BROKER_EVIDENCE",
    "NO_MODEL_ACTIVATION_PAPER_OR_LIVE_AUTHORITY",
]


@dataclass(frozen=True, slots=True)
class ArchiveInput:
    root: Path
    long_archive: Path | None = None
    long_specification_sha256: str | None = None
    model_archive: Path | None = None
    model_specification_sha256: str | None = None


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("EXPERIMENT_COMPARISON_" + code)


def _read(root: Path, name: str, maximum: int = 8_000_000) -> Any:
    path = root / name
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= maximum,
            "DOCUMENT_BOUND_OR_PATH")
    return json.loads(path.read_bytes())


def _checked(value: Any) -> dict[str, Any]:
    require(type(value) is dict, "DOCUMENT_REQUIRED")
    verify_signed(value)
    require(all(type(value.get(key)) is type(expected) and value[key] == expected
                for key, expected in AUTHORITY.items()), "AUTHORITY")
    return cast(dict[str, Any], value)


def _inventory(root: Path) -> dict[str, str]:
    require(root.is_dir() and not any(part.is_symlink() for part in (root, *root.parents)),
            "ARCHIVE_PATH_ALIAS")
    files: dict[str, str] = {}
    total = 0
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "ARCHIVE_PATH_ALIAS")
        if not path.is_file():
            continue
        total += path.stat().st_size
        require(len(files) < MAX_FILES and path.stat().st_size <= MAX_FILE_BYTES
                and total <= MAX_ARCHIVE_BYTES, "ARCHIVE_BOUND")
        files[path.relative_to(root).as_posix()] = file_hash(path)
    require(bool(files), "EMPTY_ARCHIVE")
    return files


def _manifest(root: Path, inventory: dict[str, str]) -> dict[str, Any]:
    manifest = _checked(_read(root, "manifest.json", 16_000_000))
    files = manifest.get("files")
    require(type(files) is dict and set(inventory) == set(files) | {"manifest.json"}
            and all(type(name) is str and not PurePosixPath(name).is_absolute()
                    and ".." not in PurePosixPath(name).parts
                    and inventory.get(name) == expected for name, expected in files.items()),
            "MANIFEST_INVENTORY")
    return manifest


def _number(value: Any) -> str | None:
    if value is None:
        return None
    require(type(value) in (int, float, str) and type(value) is not bool, "NUMERIC_TYPE")
    number = Decimal(str(value))
    require(number.is_finite(), "NONFINITE_NUMBER")
    return format(number.normalize(), "f")


def _portable(value: Any) -> Any:
    """Decimal strings avoid Python/JS exponent and integral-float hash aliases."""
    if type(value) is dict:
        return {key: _portable(item) for key, item in value.items()}
    if type(value) is list:
        return [_portable(item) for item in value]
    if type(value) is tuple:
        return [_portable(item) for item in value]
    if type(value) is float:
        return _number(value)
    return value


def _fees(report: Any, initial_cash: Any) -> tuple[str | None, list[str]]:
    if "total_cost" not in report:
        return None, ["TOTAL_CNY_FEES_NOT_ARCHIVED"]
    values = report["total_cost"].tolist()
    require(values and all(math.isfinite(float(value)) and value >= 0 for value in values),
            "FEE_ACCOUNTING")
    require(all(right >= left for left, right in zip(values, values[1:], strict=False)),
            "FEE_CUMULATIVE_ACCOUNTING")
    limitations = []
    if "account" not in report or initial_cash is None:
        limitations.append("CNY_FEES_REPORT_ONLY_ACCOUNT_RECONCILIATION_UNAVAILABLE")
    else:
        previous_nav, previous_fees = float(initial_cash), 0.0
        for _, row in report.iterrows():
            nav, total_fees = float(row["account"]), float(row["total_cost"])
            require(math.isfinite(nav) and nav > 0 and previous_nav > 0
                    and math.isclose(nav / previous_nav - 1, float(row["return"] - row["cost"]),
                                     rel_tol=1e-8, abs_tol=1e-10)
                    and math.isclose(total_fees - previous_fees, previous_nav * float(row["cost"]),
                                     rel_tol=1e-8, abs_tol=1e-6), "FEE_NAV_RECONCILIATION")
            previous_nav, previous_fees = nav, total_fees
    return _number(values[-1]), limitations


def _net_contract(result: dict[str, Any], definition: dict[str, Any], *,
                  provider: Any, instruments: Any) -> tuple[dict[str, Any], list[str]]:
    execution = definition.get("execution", {})
    packages = result.get("packages", {})
    portfolio = definition.get("portfolio", {})
    native_config = definition.get("native_config")
    source = result.get("execution_source_sha256", {}).get(
        "src/qtrade/research/factor_strategy_backtest.py")
    native_flags = {key: native_config["portfolio"].get(key) if native_config is not None else None
                    for key in ("only_tradable", "forbid_all_trade_at_limit")}
    portfolio_contract = {key: portfolio.get(key) for key in (
        "method", "topk", "n_drop", "hold_thresh", "risk_degree")}
    portfolio_contract.update(native_flags=native_flags,
        native_flags_binding=("EXPLICIT_NATIVE_CONFIG" if native_config is not None
                              else "BOUND_ONLY_BY_IDENTICAL_ARCHIVED_NATIVE_CONFIG_SOURCE"),
        native_config_source_sha256=None if native_config is not None else source)
    contract: dict[str, Any] = {"data_binding": result.get("data_binding"),
        "provider_inventory_sha256": provider, "instruments": instruments,
        "schedule": result.get("schedule"), "benchmark": result.get("benchmark"),
        "portfolio": portfolio_contract,
        "knowledge_mode": result.get("knowledge_mode",
            definition.get("evaluation_context", {}).get("knowledge_mode")),
        "signal_sample_policy": definition.get("signal_sample_policy"),
        "execution": {key: execution.get(key) for key in (
            "frequency", "deal_price", "timing", "trade_unit", "limit_threshold",
            "volume_threshold", "impact_cost", "buy_cost_bps", "sell_cost_bps", "min_cost",
            "initial_cash", "slippage_bps")},
        "held_close_policy": ("REJECT_UNPRICED_HOLDINGS_BEFORE_ACCOUNT_VALUATION"
            if packages.get("held_marks_checked_before_account_update") is True else None),
        "native_runtime": {key: packages.get(key) for key in (
            "pyqlib", "qlib_signal_strategy_source_sha256", "qlib_exchange_source_sha256",
            "qlib_executor_source_sha256", "qlib_account_source_sha256")}}
    if "execution_context_policy" in definition:
        from qtrade.research.execution_context import POLICY, net_policy

        require(definition["execution_context_policy"] == POLICY, "EXECUTION_CONTEXT_POLICY")
        contract["execution_context"] = net_policy(definition["execution_context"])
        # Extend only the new controlled group. Old v1 group identities stay exact.
        contract["native_runtime"].update({key: packages.get(key) for key in (
            "qlib_position_source_sha256", "pandas", "numpy")})
    missing = ["MISSING_" + key.upper() for key, value in contract.items() if value is None]
    missing += ["MISSING_EXECUTION_" + key.upper()
                for key, value in contract["execution"].items() if value is None]
    missing += ["MISSING_RUNTIME_" + key.upper()
                for key, value in contract["native_runtime"].items() if value is None]
    missing += ["MISSING_PORTFOLIO_" + key.upper() for key in (
        "method", "topk", "n_drop", "hold_thresh", "risk_degree")
        if portfolio_contract[key] is None]
    if native_config is None:
        if source is None:
            missing.append("MISSING_PORTFOLIO_NATIVE_CONFIG_SOURCE")
    else:
        missing += ["MISSING_PORTFOLIO_" + key.upper() for key, value in native_flags.items()
                    if value is None]
    if result.get("data_binding") is not None:
        validate_data_binding(result["data_binding"])
    return _portable(contract), sorted(missing)


def _ic_contract(binding: dict[str, Any], label: Any,
                 samples: list[dict[str, Any]]) -> dict[str, Any]:
    require(type(label) is dict, "IC_LABEL_POLICY_REQUIRED")
    fields = ("kind", "formula", "frequency", "horizon_sessions", "entry_offset", "exit_offset",
              "price_basis")
    require(all(key in label for key in fields), "IC_LABEL_POLICY_INCOMPLETE")
    return {"data_binding": binding, "label": {key: label[key] for key in fields},
        "numeric_policy": "NATIVE_FLOAT64_AS_USED_BY_ARCHIVED_IC",
        "sample_grid_sha256": digest([[row["session"], row["instrument"]] for row in samples]),
        "label_values_sha256": digest([[row["session"], row["instrument"],
            _number(float(row["raw_diagnostic_label"]))] for row in samples])}


def _accepted_row(root: Path, result: dict[str, Any], definition: dict[str, Any], *,
                  kind: str, provider: Any, instruments: Any, label: Any,
                  samples: list[dict[str, Any]], prediction_grid: Any = None) -> dict[str, Any]:
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    report = pq.read_table(root / "portfolio-report.parquet").to_pandas()
    source_files = _read(root, "manifest.json", 16_000_000)["files"]
    provider_files = {name: value for name, value in source_files.items()
                      if name.startswith("provider/")}
    require(bool(provider_files), "PROVIDER_INVENTORY_REQUIRED")
    if provider is not None:
        require(provider == digest(provider_files), "PROVIDER_IDENTITY")
    calendar_path = root / "provider/calendars/day.txt"
    require(calendar_path.stat().st_size <= 100_000, "PROVIDER_CALENDAR_BOUND")
    calendar = calendar_path.read_text().splitlines()
    schedule = result["schedule"]
    require(type(schedule) is list and len(schedule) == len(report)
            and [row["execution_session"] for row in schedule]
            == [str(day.date()) for day in report.index], "SCHEDULE_REPORT_CALENDAR")
    for decision in schedule:
        require(set(decision) == {"session", "decision_at", "execution_session", "execution_at"}
                and decision["session"] in calendar and decision["execution_session"] in calendar
                and calendar.index(decision["execution_session"])
                == calendar.index(decision["session"]) + 1, "SIGNAL_EXECUTION_SESSION")
        decision_at = datetime.fromisoformat(decision["decision_at"])
        execution_at = datetime.fromisoformat(decision["execution_at"])
        require(decision_at.tzinfo is not None and execution_at.tzinfo is not None
                and decision_at < execution_at, "SIGNAL_EXECUTION_CLOCK")
    metrics = result["metrics"]
    require(all(key in metrics for key in (*METRIC_NAMES, "ic", "rank_ic")), "METRICS_INCOMPLETE")
    fees, limitations = _fees(report, definition.get("execution", {}).get("initial_cash"))
    if "total_fees" in result:
        require(fees is not None and math.isclose(float(fees), float(result["total_fees"]),
                rel_tol=1e-10, abs_tol=1e-6), "TOTAL_FEES_MISMATCH")
    if "signal_sample_policy" not in definition:
        if prediction_grid is None and (root / "predictions.parquet").is_file():
            prediction = pq.read_table(root / "predictions.parquet").to_pandas().iloc[:, 0]
            prediction_grid = [[str(day.date()), code]
                               for day, code in prediction.sort_index().index]
        definition = {**definition, "signal_sample_policy": {
            "kind": "INDEPENDENT_FEATURE_VALID_GRID_NO_COMMON_PANEL_CLAIM",
            "prediction_sample_grid_sha256": digest(prediction_grid)
                if prediction_grid is not None else None}}
    contract, missing = _net_contract(result, definition, provider=provider,
                                      instruments=instruments)
    if metrics["total_return_net"] is None:
        missing.append("NO_FINITE_ACCEPTED_NET_RETURN")
    return {"row_id": result["run_id"], "run_id": result["run_id"], "archive_kind": kind,
        "state": "ACCEPTED_RESEARCH_RESULT", "performance_rank": None,
        "net_group_id": None, "ic_group_id": None,
        "factor_ref": result.get("factor_ref"), "metrics": {
            key: _number(metrics[key]) for key in METRIC_NAMES},
        "ic": {key: _number(metrics[key]) for key in ("ic", "rank_ic")},
        "ic_sample_count": len(samples),
        "fees_cny": fees, "benchmark": result.get("benchmark"),
        "executed_sessions": len(report),
        "net_contract": contract, "incompatibility_reasons": missing,
        "ic_contract": _ic_contract(result["data_binding"], label, samples),
        "limitations": [*result.get("limitations", []), *limitations]}


def _factor_v1(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from scripts.run_factor_strategy_backtest import verify_archive

    result = verify_archive(root)
    definition = _read(root, "strategy-definition.json")
    scores = _read(root, "scores.json", MAX_FILE_BYTES)
    samples = [row for row in scores["rows"]
               if row["score"] is not None and row["raw_diagnostic_label"] is not None]
    context = definition["evaluation_context"]
    row = _accepted_row(root, result, definition, kind="FACTOR_V1",
        provider=result.get("provider_inventory_sha256"), instruments=context.get("instruments"),
        label=context.get("label"), samples=samples,
        prediction_grid=[[row["session"], row["instrument"]] for row in scores["rows"]
                         if row["score"] is not None])
    return result, [row]


def _factor_long(item: ArchiveInput) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from qtrade.research.factor_long_backtest import verify_long_backtest

    if item.long_archive is None or item.long_specification_sha256 is None:
        raise ValueError("EXPERIMENT_COMPARISON_LONG_PARENT_REFERENCE_REQUIRED")
    result = verify_long_backtest(item.root, long_archive=item.long_archive,
                                 long_specification_sha256=item.long_specification_sha256)
    contract = _checked(_read(item.root, "contract.json"))
    # The long adapter freezes reference settings and its complete execution
    # definition. No missing field is copied from today's v1 defaults.
    definition = _read(item.root, "reference-definition.json")
    definition["native_config"] = contract["native_config"]
    parent_spec = _read(item.long_archive, "specification.json", MAX_FILE_BYTES)
    samples = _long_samples(item.root)
    row = _accepted_row(item.root, result, definition, kind="FACTOR_LONG",
        provider=contract.get("provider_inventory_sha256"),
        instruments=parent_spec["request"].get("instruments"), label=contract.get("label_policy"),
        samples=samples)
    return result, [row]


def _signal(item: ArchiveInput) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from qtrade.research.signal_portfolio import verify_signal_portfolio

    require(item.long_archive is not None and item.long_specification_sha256 is not None,
            "SIGNAL_PARENT_REFERENCE_REQUIRED")
    assert item.long_archive is not None and item.long_specification_sha256 is not None
    result = verify_signal_portfolio(item.root, parent_root=item.long_archive,
        parent_specification_sha256=item.long_specification_sha256,
        model_root=item.model_archive, model_specification_sha256=item.model_specification_sha256)
    contract = _checked(_read(item.root, "contract.json"))
    definition = _read(item.root, "reference-definition.json")
    definition["native_config"] = contract["native_config"]
    if contract["schema_version"] == "qtrade.signal-portfolio-contract.v2":
        definition.update(execution_context_policy=contract["execution_context_policy"],
                          execution_context=contract["execution_context"])
    fields: tuple[str, ...] = (
        "common_feature_policy", "common_feature_refs", "prediction_sample_grid_sha256")
    if contract["signal_kind"] == "QLIB_ALPHA158_LGBM":
        fields = (*fields, "feature_contract", "signal_origin")
    definition["signal_sample_policy"] = {key: contract[key] for key in fields}
    row = _accepted_row(item.root, result, definition, kind="SIGNAL_PORTFOLIO",
        provider=contract["provider_inventory_sha256"], instruments=contract["instruments"],
        label=contract["label_policy"], samples=_long_samples(item.root))
    row.update(signal_kind=contract["signal_kind"], model_ref=contract["model_ref"],
               common_feature_refs=contract["common_feature_refs"],
               range_role=contract["range_role"],
               prediction_sample_grid_sha256=contract["prediction_sample_grid_sha256"])
    if contract["signal_kind"] == "QLIB_ALPHA158_LGBM":
        row.update(feature_contract=contract["feature_contract"],
                   signal_diagnostics=contract["signal_diagnostics"])
    if contract["schema_version"] == "qtrade.signal-portfolio-contract.v2":
        row.update(execution_context_policy=contract["execution_context_policy"],
                   execution_context=contract["execution_context"])
    return result, [row]


def _long_samples(root: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    predictions = pq.read_table(root / "predictions.parquet").to_pandas().iloc[:, 0]
    labels = pq.read_table(root / "labels.parquet").to_pandas().iloc[:, 0]
    joined = predictions.rename("score").to_frame().join(labels.rename("label")).dropna()
    return [{"session": str(day.date()), "instrument": instrument,
             "raw_diagnostic_label": float(row["label"])}
            for (day, instrument), row in joined.sort_index().iterrows()]


def _legacy(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from qtrade.research.strategy_comparison import verify_comparison

    result = verify_comparison(root)
    rows = []
    for name, value in result["strategies"].items():
        rows.append({"row_id": result["comparison_id"] + ":" + name,
            "run_id": result["comparison_id"], "archive_kind": "LEGACY_REFERENCE",
            "strategy_name": name, "state": "LEGACY_REFERENCE", "performance_rank": None,
            "net_group_id": "legacy-" + result["comparison_id"], "ic_group_id": None,
            "metrics": {key: _number(value["metrics"][key]) for key in METRIC_NAMES},
            "ic": {key: _number(value["metrics"][key]) for key in ("ic", "rank_ic")},
            "fees_cny": None, "benchmark": result["bindings"]["protocol"].get("benchmark"),
            "incompatibility_reasons": ["LEGACY_REFERENCE_NOT_NEW_QUALIFIED_DATA_BINDING",
                "LEGACY_HELD_CLOSE_AND_DIAGNOSTIC_LABEL_POLICIES_NOT_REINTERPRETED"],
            "limitations": result["limitations"]})
    return result, rows


def _failed(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    failure = _checked(_read(root, "failure.json"))
    require(failure.get("state") == "FAILED_NO_ACCEPTED_BACKTEST_RESULT"
            and failure.get("automatic_retry") is False, "FAILURE_STATE")
    context = None
    rejected = None
    context_sha = failure.get("rejected_context_sha256")
    require(context_sha is None or (root / "rejected-execution-context.json").is_file(),
            "REJECTED_CONTEXT_REFERENCE")
    if (root / "rejected-execution-context.json").exists():
        rejected = _checked(_read(root, "rejected-execution-context.json"))
        identity_key = "job_id" if "job_id" in failure else "run_id"
        require(type(failure.get(identity_key)) is str
                and rejected.get(identity_key) == failure[identity_key]
                and type(rejected.get("context")) is dict
                and "accepted_nav" in rejected["context"]
                and rejected["context"]["accepted_nav"] is None, "REJECTED_NO_ACCEPTED_NAV")
        if "rejected_context_sha256" in failure:
            require(failure["rejected_context_sha256"] == rejected["evidence_sha256"],
                    "REJECTED_CONTEXT_REFERENCE")
        context = _portable(rejected["context"])
    identity = failure.get("job_id", failure.get("run_id", failure["evidence_sha256"]))
    require(type(identity) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", identity)
            is not None, "FAILURE_IDENTITY")
    error_class = failure.get("error_class")
    require(type(error_class) is str and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,99}", error_class)
            is not None, "FAILURE_REASON")
    metadata: dict[str, Any] = {}
    controlled_context = None
    if failure.get("schema_version") == "qtrade.signal-portfolio-failure.v2":
        from qtrade.research.execution_context import POLICY, validate

        controlled_context = validate(failure.get("execution_context"))
        require(failure.get("execution_context_policy") == POLICY, "EXECUTION_CONTEXT_POLICY")
        if rejected is not None:
            require(rejected.get("execution_context_policy") == POLICY
                    and rejected.get("execution_context") == controlled_context,
                    "FAILURE_EXECUTION_CONTEXT")
        metadata.update(execution_context_policy=POLICY, execution_context=controlled_context)
    contract_sha = failure.get("contract_sha256")
    linked_sha = rejected.get("contract_sha256") if rejected and context_sha is not None else None
    require(contract_sha is None or linked_sha is None or contract_sha == linked_sha,
            "FAILURE_CONTRACT_REFERENCE")
    contract_sha = contract_sha if contract_sha is not None else linked_sha
    if contract_sha is not None:
        schemas = {"qtrade.factor-long-backtest-failure.v1":
                       "qtrade.factor-long-backtest-contract.v1",
                   "qtrade.signal-portfolio-failure.v1": "qtrade.signal-portfolio-contract.v1",
                   "qtrade.signal-portfolio-failure.v2": "qtrade.signal-portfolio-contract.v2"}
        schema = schemas.get(str(failure.get("schema_version")))
        require(schema is not None and type(contract_sha) is str
                and re.fullmatch(r"[a-f0-9]{64}", contract_sha) is not None
                and failure.get("run_id") == identity
                and (linked_sha is None or rejected is not None
                     and rejected.get("schema_version") == failure["schema_version"]),
                "FAILURE_CONTRACT_IDENTITY")
        contract = _checked(_read(root, "contract.json"))
        require(contract.get("schema_version") == schema and contract.get("run_id") == identity
                and contract["evidence_sha256"] == contract_sha, "FAILURE_CONTRACT_REFERENCE")
        if controlled_context is not None:
            require(contract.get("execution_context_policy") == failure["execution_context_policy"]
                    and contract.get("execution_context") == controlled_context,
                    "FAILURE_EXECUTION_CONTEXT")
        metadata.update({key: contract[key] for key in (
            "factor_ref", "model_ref", "signal_kind", "common_feature_refs", "decision_range",
            "range_role", "prediction_sample_grid_sha256") if key in contract})
    return failure, [{"row_id": "failed-" + identity, "run_id": identity,
        **metadata,
        "archive_kind": "FAILED_ARCHIVE", "state": "FAILED_NO_ACCEPTED_BACKTEST_RESULT",
        "performance_rank": None, "net_group_id": None, "ic_group_id": None,
        "metrics": None, "ic": None, "fees_cny": None, "benchmark": None,
        "failure_reason": error_class,
        "rejected_execution_context": context, "incompatibility_reasons": [
            "NO_ACCEPTED_BACKTEST_RESULT"], "limitations": ["NO_RETURN_DRAWDOWN_OR_RANK"]}]


def load_archive(item: ArchiveInput) -> dict[str, Any]:
    """Independently verify an archive and freeze its exact physical inventory."""
    inventory = _inventory(item.root)
    if "failure.json" in inventory:
        result, rows = _failed(item.root)
        kind = "FAILED_ARCHIVE"
    else:
        manifest = _manifest(item.root, inventory)
        kind = str(manifest.get("schema_version"))
        if kind == "qtrade.factor-strategy-backtest-archive.v1":
            result, rows = _factor_v1(item.root)
        elif kind == "qtrade.factor-long-backtest-archive.v1":
            result, rows = _factor_long(item)
        elif kind in {"qtrade.signal-portfolio-archive.v1", "qtrade.signal-portfolio-archive.v2"}:
            result, rows = _signal(item)
        elif kind == "qtrade.strategy-comparison.v1":
            result, rows = _legacy(item.root)
        else:
            raise ValueError("EXPERIMENT_COMPARISON_UNSUPPORTED_ARCHIVE_SCHEMA")
    require(_inventory(item.root) == inventory, "INPUT_CHANGED_DURING_VERIFY")
    identity = result.get("run_id", result.get("comparison_id", result.get("job_id")))
    require(type(identity) is str and 1 <= len(identity) <= 128, "RUN_IDENTITY")
    reference = {"archive_kind": kind, "run_id": identity,
        "manifest_sha256": inventory.get("manifest.json"),
        "inventory_sha256": digest(inventory), "result_sha256": result["evidence_sha256"],
        "files": inventory, "source_manifest_present": "manifest.json" in inventory}
    if item.long_archive is not None:
        reference["long_parent_specification_sha256"] = item.long_specification_sha256
        reference["long_parent_manifest_sha256"] = file_hash(item.long_archive / "manifest.json")
        reference["long_parent_files"] = _inventory(item.long_archive)
    if item.model_archive is not None:
        reference["model_specification_sha256"] = item.model_specification_sha256
        reference["model_files"] = _inventory(item.model_archive)
    return {"reference": reference, "rows": rows}


def group_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Only complete exact contracts share net ranks; IC has its own identity."""
    groups: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["state"] == "LEGACY_REFERENCE":
            identity = row["net_group_id"]
            groups.setdefault(identity, {"group_id": identity, "kind": "LEGACY_REFERENCE",
                "row_ids": [], "ranked": False, "reasons": row["incompatibility_reasons"]})[
                    "row_ids"].append(row["row_id"])
            continue
        if row["state"] != "ACCEPTED_RESEARCH_RESULT":
            continue
        row.update(performance_rank=None, net_group_id=None, ic_group_id=None)
        if row["incompatibility_reasons"]:
            identity = "incompatible-" + digest(row["row_id"])
            group = {"group_id": identity, "kind": "INCOMPATIBLE", "row_ids": [row["row_id"]],
                "ranked": False, "reasons": row["incompatibility_reasons"]}
        else:
            identity = "net-" + digest(row["net_contract"])
            group = groups.get(identity, {"group_id": identity, "kind": "NET_PORTFOLIO",
                "row_ids": [], "ranked": True, "contract": row["net_contract"], "reasons": []})
            group["row_ids"].append(row["row_id"])
            row["net_group_id"] = identity
        groups[identity] = group
        if row["ic_sample_count"] == 0:
            continue
        ic_identity = "ic-" + digest(row["ic_contract"])
        row["ic_group_id"] = ic_identity
        ic_group = groups.setdefault(ic_identity, {"group_id": ic_identity, "kind": "IC_DIAGNOSTIC",
            "row_ids": [], "ranked": False, "contract": row["ic_contract"], "reasons": []})
        ic_group["row_ids"].append(row["row_id"])
    by_id = {row["row_id"]: row for row in rows}
    for group in groups.values():
        if group["kind"] != "NET_PORTFOLIO":
            continue
        ranked = sorted((by_id[key] for key in group["row_ids"]),
            key=lambda row: (-Decimal(row["metrics"]["total_return_net"]), row["row_id"]))
        for rank, row in enumerate(ranked, 1):
            row["performance_rank"] = rank
        group["row_ids"] = [row["row_id"] for row in ranked]
    return sorted(groups.values(), key=lambda row: row["group_id"])


def compatibility_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = []
    accepted = [row for row in rows if row["state"] == "ACCEPTED_RESEARCH_RESULT"]
    for index, left in enumerate(accepted):
        for right in accepted[index + 1:]:
            net_keys = set(left["net_contract"]) | set(right["net_contract"])
            ic_keys = set(left["ic_contract"]) | set(right["ic_contract"])
            net_differences = sorted({*left["incompatibility_reasons"],
                *right["incompatibility_reasons"], *["DIFFERENT_" + key.upper() for key in net_keys
                    if left["net_contract"].get(key) != right["net_contract"].get(key)]})
            ic_differences = sorted("DIFFERENT_" + key.upper() for key in ic_keys
                if left["ic_contract"].get(key) != right["ic_contract"].get(key))
            if left["ic_sample_count"] == 0 or right["ic_sample_count"] == 0:
                ic_differences.append("NO_VALID_IC_PAIRS")
            pairs.append({"left_row_id": left["row_id"], "right_row_id": right["row_id"],
                "net_comparable": not net_differences, "net_differences": net_differences,
                "ic_comparable": not ic_differences, "ic_differences": ic_differences})
    return pairs


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(canonical(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _unchanged(item: ArchiveInput, reference: dict[str, Any]) -> None:
    require(_inventory(item.root) == reference["files"], "INPUT_CHANGED")
    if item.long_archive is not None:
        require(_inventory(item.long_archive) == reference["long_parent_files"],
                "LONG_PARENT_CHANGED")
    if item.model_archive is not None:
        require(_inventory(item.model_archive) == reference["model_files"], "MODEL_ARCHIVE_CHANGED")


def compare_archives(inputs: list[ArchiveInput], *, output: Path,
                     source_revision: str) -> dict[str, Any]:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
            "LIVE_DISABLED_REQUIRED")
    require(type(source_revision) is str and re.fullmatch(r"[a-f0-9]{40}", source_revision)
            is not None and 1 <= len(inputs) <= 100, "INPUT_BOUND_OR_REVISION")
    require(not output.exists()
            and not any(part.is_symlink() for part in (output, *output.parents)),
            "NEW_OUTPUT_REQUIRED")
    protected = [path for item in inputs
                 for path in (item.root, item.long_archive, item.model_archive)
                 if path is not None]
    require(all(not output.resolve().is_relative_to(path.resolve())
                and not path.resolve().is_relative_to(output.resolve()) for path in protected),
            "OUTPUT_OVERLAPS_INPUT")
    archives = [load_archive(item) for item in inputs]
    references = sorted((archive["reference"] for archive in archives),
                        key=lambda row: (row["archive_kind"], row["run_id"]))
    require(len({(row["archive_kind"], row["run_id"]) for row in references}) == len(references),
            "DUPLICATE_RUN")
    rows = [row for archive in archives for row in archive["rows"]]
    groups = group_rows(rows)
    repo = Path(__file__).resolve().parents[3]
    sources = {name: file_hash(repo / name) for name in SOURCE_FILES}
    specification = {"request_id": uuid4().hex, "inputs": references,
        "source_revision": source_revision, "implementation_sources": sources,
        "grouping_policy": "EXACT_NET_PROTOCOL_SEPARATE_LABEL_AND_SAMPLE_GRID_V1"}
    result = signed({**AUTHORITY, "schema_version": SCHEMA,
        "comparison_id": digest(specification), "specification": specification,
        "rows": _portable(sorted(rows, key=lambda row: row["row_id"])), "groups": groups,
        "compatibility_pairs": compatibility_pairs(rows),
        "state": "COMPLETE_RESEARCH_COMPARISON", "limitations": LIMITATIONS,
        "created_at": datetime.now(UTC).isoformat(), "model_activation": False,
        "paper_admission": False, "active_model_mutation": False})
    require(len(canonical(result)) <= 32_000_000, "COMPARISON_BYTE_BOUND")
    for item, archive in zip(inputs, archives, strict=True):
        _unchanged(item, archive["reference"])
    output.mkdir(parents=True, exist_ok=False)
    _write(output / "comparison.json", result)
    for index, reference in enumerate(references):
        _write(output / "inputs" / f"{index:03d}.json", reference)
    for name, expected in sources.items():
        raw = (repo / name).read_bytes()
        require(file_hash(repo / name) == expected, "SOURCE_CHANGED")
        path = output / "source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    for item, archive in zip(inputs, archives, strict=True):
        _unchanged(item, archive["reference"])
    _write(output / "manifest.json", signed({**AUTHORITY, "schema_version": ARCHIVE_SCHEMA,
        "comparison_id": result["comparison_id"], "files": _inventory(output)}))
    try:
        require(verify_comparison_archive(output) == result, "OUTPUT_READBACK")
    except Exception:
        (output / "manifest.json").unlink(missing_ok=True)
        raise
    return result


def verify_comparison_archive(root: Path) -> dict[str, Any]:
    inventory = _inventory(root)
    manifest = _manifest(root, inventory)
    result = _checked(_read(root, "comparison.json", 32_000_000))
    require(manifest.get("schema_version") == ARCHIVE_SCHEMA
            and result.get("schema_version") == SCHEMA
            and result.get("comparison_id") == manifest.get("comparison_id")
            == digest(result["specification"]), "OUTPUT_IDENTITY")
    require(result.get("model_activation") is False and result.get("paper_admission") is False
            and result.get("active_model_mutation") is False, "RESEARCH_ONLY")
    for index, reference in enumerate(result["specification"]["inputs"]):
        require(_read(root, f"inputs/{index:03d}.json", 16_000_000) == reference, "INPUT_REFERENCE")
    for name, expected in result["specification"]["implementation_sources"].items():
        require(name in SOURCE_FILES and file_hash(root / "source" / name) == expected,
                "SOURCE_REFERENCE")
    return result
