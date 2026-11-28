"""Predeclared, isolated factor cost cases over the existing native execution path.

Reuse audit: signal_portfolio owns the bounded parent/grid/label-purge readers;
the original strategy validator still validates the positive-cost reference;
native Qlib owns matching and replay owns cash/holding/price/accounting checks.
Only these three explicit research fee cases are new. Zero fees are a mechanical
counterfactual, never a strategy registration or Paper admission. Old validators,
archives and source fingerprints are not changed by this module.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import execution_context
from qtrade.research import factor_long_backtest as replay
from qtrade.research import factor_long_evaluation as parent
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import signal_portfolio as signal
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.factor_strategy_contract import validate_strategy
from qtrade.research.qlib_publication import verify_signed
from qtrade.research.strategy_contract import ready_dataset
from qtrade.research.workflow import digest
from scripts.run_factor_strategy_backtest import copy_provider

SCHEMA = "qtrade.factor-cost-case.v1"
STUDY_ID = "lowvol-groups-stability-cost-20261029-v1"
CASES = {"zero": ("0", "0", "0"), "baseline": ("8", "13", "5"), "double": ("16", "26", "10")}
SOURCES = ("src/qtrade/research/cost_sensitivity.py", "scripts/run_factor_cost_case.py")
DECLARATION: dict[str, Any] = {
    "specification_sha256": "00f2abc7451de34fcfa7a78b709f08d81f63b8418173e5527175b4000d7ed708",
    "manifest_sha256": "8ef415d89c3ea9549041ab742a8b6179f431194c89bd0f0754957b2ed1b5b6d0",
    "aggregate_sha256": "d54d1a2f944d98bd70f23f9456d5ad1e946dfcb5d09f0f8c2cdce97815d067d5",
    "reference_sha256": "b7696381c1b857e85baa39bf4fdab3bc7a6eee8da6d17391ee76f910f8c272d1",
    "decision_range": ["2026-01-05", "2026-10-23"],
    "common_feature_count": 3,
}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("FACTOR_COST_CASE_" + code)


def settings(reference: dict[str, Any], case_id: str) -> dict[str, Any]:
    """An allowlist, not a general relaxation of the registered strategy contract."""
    reference = validate_strategy(reference)
    require(case_id in CASES, "UNDECLARED_CASE")
    original = reference["spec"]["execution"]
    require(
        tuple(original[key] for key in ("buy_cost_bps", "sell_cost_bps", "min_cost"))
        == CASES["baseline"],
        "ORIGINAL_COST_BASELINE_REQUIRED",
    )
    return {
        **original,
        **dict(zip(("buy_cost_bps", "sell_cost_bps", "min_cost"), CASES[case_id], strict=True)),
    }


def source_snapshot() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    return {
        **signal._execution_sources("FACTOR_PARENT", True),
        **{name: file_hash(root / name) for name in SOURCES},
    }


def _study_selection(selection: dict[str, Any], reference: dict[str, Any], root: Path) -> None:
    """A study identity cannot be reused for a caller's different scope/settings."""
    require(
        selection["parent_specification_sha256"] == DECLARATION["specification_sha256"]
        and file_hash(root / "manifest.json") == DECLARATION["manifest_sha256"]
        and reference["evidence_sha256"] == DECLARATION["reference_sha256"]
        and selection["decision_range"] == DECLARATION["decision_range"],
        "PREDECLARED_STUDY_SCOPE",
    )
    manifest = parent._read_json(root / "manifest.json")
    spec = replay._parent_spec(root, manifest, str(DECLARATION["specification_sha256"]))
    entry = manifest["aggregate"]
    require(
        entry["sha256"] == DECLARATION["aggregate_sha256"]
        and file_hash(root / entry["path"]) == DECLARATION["aggregate_sha256"]
        and selection["factor_ref"] == reference["spec"]["factor_ref"]
        and selection["common_feature_refs"]
        == spec["request"]["ordered_factor_refs"][: int(DECLARATION["common_feature_count"])],
        "PREDECLARED_STUDY_FACTOR_PANEL",
    )


def _inputs(
    contract: dict[str, Any],
    root: Path,
    manifest: dict[str, Any] | None = None,
    inventory: dict[str, str] | None = None,
) -> tuple[Any, ...]:
    return signal._inputs(
        parent_root=root,
        parent_sha=contract["parent_specification_sha256"],
        kind="FACTOR_PARENT",
        factor_ref=contract["factor_ref"],
        common_refs=contract["common_feature_refs"],
        span=contract["decision_range"],
        budgets=replay._budgets(contract["budgets"]),
        model_root=None,
        model_sha=None,
        guard=lambda: None,
        manifest=manifest,
        inventory=inventory,
    )


def verify_case(
    root: Path, *, parent_root: Path, manifest: dict[str, Any] | None = None
) -> dict[str, Any]:
    require(not (root / "failure.json").exists(), "FAILED_CASE_NOT_ACCEPTED")
    archive, contract, result = (
        parent._read_json(root / name) for name in ("manifest.json", "contract.json", "result.json")
    )
    for doc in (archive, contract, result):
        verify_signed(doc)
        require(
            all(
                doc.get(key) == value and type(doc.get(key)) is type(value)
                for key, value in AUTHORITY.items()
            ),
            "AUTHORITY",
        )
        require(doc["schema_version"] == SCHEMA and doc["study_id"] == STUDY_ID, "SCHEMA")
    require(
        archive["run_id"] == contract["run_id"] == result["run_id"]
        and result["contract_sha256"] == contract["evidence_sha256"]
        and result["case_id"] == contract["case_id"]
        and result["state"] == "COMPLETE_NONPRODUCTION_DIAGNOSTIC",
        "RUN_BINDING",
    )
    limits = replay._budgets(contract["budgets"])
    require(parent._physical_usage(root) <= limits["output_bytes"], "OUTPUT_BUDGET")
    files = {
        p.relative_to(root).as_posix(): file_hash(p)
        for p in root.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    require(
        files == archive["files"] and all(not p.is_symlink() for p in root.rglob("*")),
        "PHYSICAL_INVENTORY",
    )
    reference = validate_strategy(parent._read_json(root / "reference-definition.json"))
    _study_selection(contract, reference, parent_root)
    costs = settings(reference, contract["case_id"])
    config = native.native_settings_config(reference["spec"]["portfolio"], costs)
    config["quote_limits"] = {"cells": limits["quote_cells"], "bytes": limits["quote_bytes"]}
    context = execution_context.validate(contract["execution_context"])
    require(
        contract["execution"] == costs
        and digest(contract["native_config"]) == digest(config)
        and contract["reference_settings_sha256"] == reference["evidence_sha256"]
        and result["execution_context"] == context,
        "EXECUTION_REPLAY",
    )
    sources = contract["execution_source_sha256"]
    require(
        set(sources) == set(source_snapshot())
        and all(file_hash(root / "source" / name) == value for name, value in sources.items())
        and all(sources[name] == value for name, value in reference["source"]["files"].items()),
        "SOURCE_BINDING",
    )
    inventory = parent._read_json(root / "provider-inventory.json")
    spec, selected, original, prediction, labels, metadata = _inputs(
        contract, parent_root, manifest, inventory
    )
    require(
        contract["parent_manifest_sha256"] == file_hash(parent_root / "manifest.json")
        and contract["data_binding"] == spec["data_binding"]
        and contract["schedule"] == replay._schedule(selected)
        and contract["metadata"] == metadata
        and all(
            sources["src/qtrade/" + name] == value
            for name, value in spec["runtime_source_sha256"].items()
        )
        and all(sources[name] == value for name, value in spec["parent_source_sha256"].items())
        and contract["provider_inventory_sha256"] == digest(inventory)
        and all(files.get(name) == value for name, value in inventory.items()),
        "PARENT_BINDING",
    )
    for name, series in (("predictions.parquet", prediction), ("labels.parquet", labels)):
        saved = replay._frame(
            root / name, rows=limits["score_rows"], physical_bytes=limits["score_bytes"]
        )
        require(list(saved) == [series.name] and saved.iloc[:, 0].equals(series), "SIGNAL_REPLAY")
    report = replay._frame(root / "portfolio-report.parquet", rows=2520, physical_bytes=16_000_000)
    require(
        [str(day.date()) for day in report.index]
        == [row["execution_session"] for row in contract["schedule"]]
        and len(report) == result["executed_sessions"],
        "SESSION_GRID",
    )
    positions, orders, steps = (
        parent._read_json(root / name)
        for name in ("positions.json", "execution-orders.json", "holding-steps.json")
    )
    replay._audit_holding_steps(positions, orders, steps)
    replay._audit_recorded_prices(root, selected, positions, orders)
    accounting = replay.audit_accounting(report, positions, orders, config["account"])
    metrics, diagnostics = replay._metrics(report, prediction, labels)
    require(
        accounting == parent._read_json(root / "accounting.json")
        and accounting["total_fees"] == result["total_fees"]
        and metrics == result["metrics"]
        and diagnostics == parent._read_json(root / "diagnostics.json")
        and result["selected_score_rows"] == len(prediction)
        and result["packages"]["pyqlib"] == "0.9.7"
        and result["packages"]["continuous_native_backtest_calls"] == 1
        and result["packages"]["held_marks_checked_before_account_update"] is True
        and result["packages"]["execution_orders_sha256"] == digest(orders)
        and result["packages"]["holding_steps_by_session_sha256"] == digest(steps)
        and result["performance_rank"] is None
        and result["net_group_id"] == "cost-" + digest(contract["comparison_contract"])
        and contract["comparison_contract"]
        == {
            "data_binding": spec["data_binding"],
            "schedule": contract["schedule"],
            "instruments": spec["request"]["instruments"],
            "execution": costs,
            "portfolio": reference["spec"]["portfolio"],
            "execution_context": context,
        },
        "ACCOUNTING_OR_METRICS",
    )
    replay._unchanged_parent(parent_root, original)
    return dict(result)


def run_case(
    *,
    version_root: Path,
    data_database: Path,
    registry: FactorRegistry,
    parent_root: Path,
    parent_specification_sha256: str,
    reference_definition: dict[str, Any],
    factor_ref: dict[str, str],
    common_feature_refs: list[dict[str, str]],
    decision_range: list[str],
    budgets: dict[str, Any],
    case_id: str,
    output_root: Path,
    source_revision: str,
) -> dict[str, Any]:
    native.disabled()
    context = execution_context.capture()
    require(
        registry.read_only and re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None,
        "READ_ONLY_REGISTRY_AND_REVISION",
    )
    reference = validate_strategy(reference_definition, verify_runtime_source=True)
    require(reference["spec"]["factor_ref"] == factor_ref, "REFERENCE_FACTOR_BINDING")
    costs = settings(reference, case_id)
    limits = replay._budgets(budgets)
    output = parent._isolated_output(
        output_root,
        (
            Path(__file__).resolve().parents[3],
            version_root,
            data_database,
            registry.database,
            parent_root,
        ),
    )
    started, run_id = monotonic(), "factor-cost-case-" + uuid4().hex
    common = {**AUTHORITY, "schema_version": SCHEMA, "study_id": STUDY_ID, "run_id": run_id}
    contract: dict[str, Any] | None = None
    try:
        sources = source_snapshot()

        def guard() -> None:
            replay._resources(output, limits, started)

        guard()
        selection = {
            "parent_specification_sha256": parent_specification_sha256,
            "factor_ref": factor_ref,
            "common_feature_refs": common_feature_refs,
            "decision_range": decision_range,
            "budgets": limits,
        }
        _study_selection(selection, reference, parent_root)
        spec, selected, manifest, prediction, labels, metadata = _inputs(selection, parent_root)
        require(ready_dataset(version_root, data_database) == spec["data_binding"], "READY_BINDING")
        require(
            all(
                registry.get(ref)
                == spec["factor_definitions"][spec["request"]["ordered_factor_refs"].index(ref)]
                for ref in common_feature_refs
            ),
            "FACTOR_BINDING",
        )
        schedule = replay._schedule(selected)
        require(
            len(schedule) * len(spec["request"]["instruments"]) * len(native.QUOTE_FIELDS)
            <= limits["quote_cells"],
            "QUOTE_BUDGET",
        )
        config = native.native_settings_config(reference["spec"]["portfolio"], costs)
        require(config["portfolio"]["topk"] <= len(spec["request"]["instruments"]), "TOPK")
        config["quote_limits"] = {"cells": limits["quote_cells"], "bytes": limits["quote_bytes"]}
        inventory = copy_provider(version_root, output)
        group = {
            "data_binding": spec["data_binding"],
            "schedule": schedule,
            "instruments": spec["request"]["instruments"],
            "execution": costs,
            "portfolio": reference["spec"]["portfolio"],
            "execution_context": context,
        }
        contract = signed(
            {
                **common,
                **selection,
                "case_id": case_id,
                "execution": costs,
                "metadata": metadata,
                "native_config": config,
                "schedule": schedule,
                "parent_manifest_sha256": file_hash(parent_root / "manifest.json"),
                "data_binding": spec["data_binding"],
                "reference_settings_sha256": reference["evidence_sha256"],
                "execution_context": context,
                "execution_source_sha256": sources,
                "source_revision": source_revision,
                "provider_inventory_sha256": digest(inventory),
                "comparison_contract": group,
                "unseen_test_claim": False,
            }
        )
        for name, value in (
            ("contract.json", contract),
            ("reference-definition.json", reference),
            ("provider-inventory.json", inventory),
        ):
            parent._write_json(output / name, value)
        replay._save_sources(output, sources)
        prediction.to_frame().to_parquet(output / "predictions.parquet")
        labels.to_frame().to_parquet(output / "labels.parquet")
        guard()
        report, positions, packages = native.execute_native(
            output / "provider", spec["request"]["instruments"], schedule, prediction, config
        )
        guard()
        orders, steps = packages.pop("execution_orders"), packages.pop("holding_steps_by_session")
        packages.update(
            execution_orders_sha256=digest(orders), holding_steps_by_session_sha256=digest(steps)
        )
        accounting = replay.audit_accounting(report, positions, orders, config["account"])
        metrics, diagnostics = replay._metrics(report, prediction, labels)
        report.to_parquet(output / "portfolio-report.parquet")
        for name, artifact in (
            ("positions.json", positions),
            ("execution-orders.json", orders),
            ("holding-steps.json", steps),
            ("accounting.json", accounting),
            ("diagnostics.json", diagnostics),
        ):
            parent._write_json(output / name, artifact)
        replay._unchanged_parent(parent_root, manifest)
        require(
            source_snapshot() == sources
            and execution_context.capture() == context
            and ready_dataset(version_root, data_database) == spec["data_binding"],
            "INPUT_CHANGED",
        )
        result = signed(
            {
                **common,
                "state": "COMPLETE_NONPRODUCTION_DIAGNOSTIC",
                "case_id": case_id,
                "contract_sha256": contract["evidence_sha256"],
                "execution_context": context,
                "executed_sessions": len(report),
                "selected_score_rows": len(prediction),
                "metrics": metrics,
                "total_fees": accounting["total_fees"],
                "packages": packages,
                "performance_rank": None,
                "net_group_id": "cost-" + digest(group),
                "elapsed_seconds": monotonic() - started,
                "process_peak_rss_bytes": replay._peak_rss(),
                "completed_at": datetime.now(UTC).isoformat(),
                "limitations": [
                    *native.LIMITATIONS,
                    "OBSERVED_2026_NOT_UNSEEN",
                    "POSTHOC_COMPLETE_UNIVERSE_SURVIVORSHIP_AND_FUTURE_AVAILABILITY_BIAS",
                    "DIFFERENT_FEE_CONTRACTS_NO_CROSS_CASE_PERFORMANCE_RANKING",
                    "EXECUTOR_SUBMITTED_ORDERS_NOT_EVERY_RANKED_CANDIDATE",
                ],
            }
        )
        parent._write_json(output / "result.json", result)
        parent._write_json(
            output / "manifest.json",
            signed(
                {
                    **common,
                    "files": {
                        p.relative_to(output).as_posix(): file_hash(p)
                        for p in output.rglob("*")
                        if p.is_file()
                    },
                }
            ),
        )
        verify_case(output, parent_root=parent_root, manifest=manifest)
        guard()
        return result
    except Exception as error:
        (output / "manifest.json").unlink(missing_ok=True)
        parent._write_json(
            output / "failure.json",
            signed(
                {
                    **common,
                    "case_id": case_id,
                    "state": "FAILED_NO_ACCEPTED_BACKTEST_RESULT",
                    "reason": str(error),
                    "contract_sha256": contract["evidence_sha256"] if contract else None,
                    "execution_context": context,
                    "metrics": None,
                    "performance_rank": None,
                    "unpriced_context": error.context
                    if isinstance(error, native.HeldMarkUnavailable)
                    else None,
                }
            ),
        )
        raise
