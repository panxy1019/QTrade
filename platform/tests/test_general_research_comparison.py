"""Software proofs for fair grouping; synthetic inputs are not native evidence."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_comparison import (
    NATIVE_COMPONENT_EXECUTION_SOURCES,
    NATIVE_EXECUTION_SOURCES,
    archive_contracts,
    comparison_projection,
    display_numbers,
)
from qtrade.research.workflow import digest


@pytest.fixture
def archives(tmp_path: Path):
    source = tmp_path / "inputs"
    (source / "provider/calendars").mkdir(parents=True)
    (source / "provider/calendars/day.txt").write_text("2025-01-02\n2025-01-03\n2025-01-06\n")
    (source / "materialization.json").write_text(json.dumps({
        "dataset_id": "a" * 64, "manifest_sha256": "b" * 64,
        "label_basis": "ORIGINAL_FLOAT64_HFQ_CLOSE_RETURN_NOT_PROVIDER_ROUNDING",
    }))
    (tmp_path / "attempt.json").write_text(json.dumps({"sources": {
        "src/qtrade/research/combinatorial_native.py": "c" * 64,
        "src/qtrade/research/library_models.py": "d" * 64,
    }}))
    index = pd.MultiIndex.from_product([pd.to_datetime(["2025-01-02", "2025-01-03"]),
                                        ["SH600000", "SZ000001"]],
                                       names=["datetime", "instrument"])
    pd.DataFrame({"score": [1., 2., 3., 4.]}, index=index).to_parquet(tmp_path / "scores.parquet")
    spec = {"dataset_contract_sha256": "e" * 64, "acceptance_sha256": "f" * 64,
            "segments": {"valid": ["2025-01-02", "2025-01-03"]}, "wiring_only": False,
            "costs": {"buy_cost_bps": 8., "sell_cost_bps": 13., "min_cost": 5.}}
    row = {"segment": "valid", "policy_id": "topk_dropout", "sessions": 2,
           "state": "COMPLETE_RESEARCH_ONLY",
           "initial_cash": 1_000_000., "native_sources": {"qlib.backtest.exchange": "1" * 64},
           "quote_price_units": "NORMALIZED_HFQ_PRICE_NOT_RAW_CNY",
           "position_amount_units": "NORMALIZED_UNITS_RAW_SHARES_EQUAL_AMOUNT_TIMES_FACTOR",
           "metrics": {"total_return_net": -.1, "sharpe_net": None}}
    result = {"run_id": "synthetic-native", "model_ref": "2" * 64, "portfolio_runs": [row],
              "diagnostics": {"valid": {"ic": None}},
              "market_benchmarks": {"valid": {"state": "COMPLETE_RESEARCH_ONLY",
                                               "instrument": "SH510300",
                                               "source_sha256": "3" * 64,
                                               "initial_cash_fraction": .8,
                                               "policy_id": "market_buy_and_hold"}}}
    return tmp_path, spec, result


def job(result, identity="0", **changes):
    return {"job_id": identity * 32, "run_id": "general-" + identity * 32,
            "state": "COMPLETE", "status": {"state": "COMPLETE"}, "result": result,
            "spec": {"factor_ids": ["lowvol20"], "model_id": "ridge", "model_mode": "FIT_NEW",
                     **changes}}


def test_factor_model_and_policy_are_axes_but_cost_dates_coverage_are_not(archives):
    root, spec, result = archives
    first = archive_contracts(root, result, spec)
    other = copy.deepcopy(result)
    other["portfolio_runs"][0]["policy_id"] = "equal_daily"
    pd.read_parquet(root / "scores.parquet").mul(2).to_parquet(root / "scores.parquet")
    # Real score values and portfolio policy may differ; the common observed grid must not.
    second = archive_contracts(root, other, spec)
    assert first["valid/topk_dropout"] == second["valid/equal_daily"]
    changed = copy.deepcopy(spec)
    changed["costs"]["min_cost"] = 0.
    assert archive_contracts(root, result, changed) != first
    pd.read_parquet(root / "scores.parquet").iloc[:-1].to_parquet(root / "scores.parquet")
    assert archive_contracts(root, result, spec) != first


def test_comparison_keeps_negative_null_and_failure_separate_without_ranking(archives):
    root, spec, result = archives
    result["comparison_contracts"] = archive_contracts(root, result, spec)
    second = copy.deepcopy(result)
    output = comparison_projection([job(result), job(second, "1", model_id="catboost"),
                                    {"job_id": "2" * 32, "run_id": "failed-original",
                                     "state": "FAILED", "status": {"error_code": "REAL_FAILURE"}}])
    assert len(output["groups"]) == 1
    assert len(output["groups"][0]["rows"]) == 2
    assert output["groups"][0]["rows"][0]["metrics"] == {
        "total_return_net": -.1, "sharpe_net": None}
    assert output["groups"][0]["rows"][1]["model_id"] == "catboost"
    assert output["excluded"][0]["metrics"] is None
    assert output["excluded"][0]["status"]["error_code"] == "REAL_FAILURE"
    assert all(row["rank"] is None for row in output["groups"][0]["rows"])


def test_unproven_old_completion_is_excluded_and_tampered_group_rejected(archives):
    root, spec, result = archives
    assert comparison_projection([job(result)])["excluded"][0]["metrics"] is None
    result["comparison_contracts"] = archive_contracts(root, result, spec)
    result["comparison_contracts"]["valid/topk_dropout"]["contract"]["costs"]["min_cost"] = 100.
    with pytest.raises(ValueError, match="CONTRACT_DIGEST"):
        comparison_projection([job(result)])


def test_unmatched_execution_calendar_is_rejected(archives):
    root, spec, result = archives
    result["portfolio_runs"][0]["sessions"] = 1
    with pytest.raises(ValueError, match="EXECUTION_COVERAGE"):
        archive_contracts(root, result, spec)


def test_cost_groups_do_not_rank_together(archives):
    root, spec, result = archives
    first = copy.deepcopy(result)
    first["comparison_contracts"] = archive_contracts(root, first, spec)
    spec["costs"]["min_cost"] = 0.
    result["comparison_contracts"] = archive_contracts(root, result, spec)
    groups = comparison_projection([job(first), job(result, "1")])["groups"]
    assert len(groups) == 2
    assert all(group["group_id"] == digest(group["contract"]) for group in groups)


def test_display_preserves_float_spelling_without_changing_numeric_archives():
    original = {"cash": 1_000_000.0, "zero": 0.0, "tiny": 1e-10, "rows": 4000,
                "metrics": [None, -.123]}
    assert display_numbers(original) == {"cash": "1000000.0", "zero": "0.0", "tiny": "1e-10",
                                         "rows": 4000, "metrics": [None, "-0.123"]}
    assert type(original["cash"]) is float
    with pytest.raises(ValueError, match="NONFINITE"):
        display_numbers(float("nan"))


def test_partial_rejection_does_not_discard_completed_policies_or_supply_zero(archives):
    root, spec, result = archives
    result["portfolio_runs"].append({"segment": "valid", "policy_id": "equal_daily",
                                     "state": "REJECTED", "metrics": None, "accepted_nav": None,
                                     "reason": "HELD_MARK_UNAVAILABLE",
                                     "rejection_session": "2025-01-03"})
    result["comparison_contracts"] = archive_contracts(root, result, spec)
    assert set(result["comparison_contracts"]) == {"valid/topk_dropout"}
    output = comparison_projection([{**job(result), "state": "COMPLETE_WITH_REJECTIONS"}])
    assert len(output["groups"][0]["rows"]) == 1
    assert output["excluded"][0]["policy_id"] == "equal_daily"
    assert output["excluded"][0]["metrics"] is None
    result["portfolio_runs"] = result["portfolio_runs"][1:]
    result["comparison_contracts"] = archive_contracts(root, result, spec)
    output = comparison_projection([{**job(result), "state": "COMPLETE_WITH_REJECTIONS"}])
    assert output["groups"] == [] and len(output["excluded"]) == 1


def test_valuation_contracts_are_incompatible(archives):
    root, spec, result = archives
    strict = archive_contracts(root, result, spec)
    spec["valuation_policy"] = "CONFIRMED_SUSPENSION_LAST_MARK"
    assert archive_contracts(root, result, spec) != strict


@pytest.fixture
def native_archives(archives):
    """Actual native input layout and preparation verifier; no model execution."""
    from qtrade.research.qlib_core.contract import SCHEMA as PREPARATION_SCHEMA
    from qtrade.research.qlib_core.contract import source_pins
    from qtrade.research.qlib_core import components

    root, spec, result = archives
    parent = root / "parent-dataset"
    parent.mkdir()
    for name in ("contract.json", "manifest.json", "quality-acceptance.json"):
        (parent / name).write_text(json.dumps({"dataset_id": "a" * 64, "software_only": True}))
    prepared = root / "shared-preparation"
    (prepared / "inputs").mkdir(parents=True)
    (root / "inputs/provider").rename(prepared / "inputs/provider")
    relative = "inputs/provider/calendars/day.txt"
    calendar = prepared / relative
    dataset = {"dataset_id": "a" * 64,
               "contract_sha256": file_hash(parent / "contract.json"),
               "manifest_sha256": file_hash(parent / "manifest.json"),
               "acceptance_sha256": file_hash(parent / "quality-acceptance.json")}
    body = {"schema_version": PREPARATION_SCHEMA, "state": "PREPARED_RESEARCH_ONLY",
            "dataset_root": str(parent), "dataset": dataset, "sources": source_pins(),
            "provider_path": "inputs/provider", "calendar": calendar.read_text().splitlines(),
            "label_basis": "ORIGINAL_FLOAT64_HFQ_CLOSE_RETURN_NOT_PROVIDER_ROUNDING",
            "live_trading_enabled": False, "paper_admission": False,
            "files": {relative: {"bytes": calendar.stat().st_size, "sha256": file_hash(calendar)}}}
    (prepared / "preparation.json").write_text(json.dumps({**body, "preparation_id": digest(body)}))
    spec.update(dataset_id=dataset["dataset_id"],
                dataset_contract_sha256=dataset["contract_sha256"],
                acceptance_sha256=dataset["acceptance_sha256"],
                preparation_root=str(prepared),
                preparation_sha256=file_hash(prepared / "preparation.json"),
                feature_set_id="native9")
    # The native projection has no manifest field and no private Provider copy.
    materialization = {"schema_version": "qtrade.qlib-core-inputs.v1",
                       "dataset_id": spec["dataset_id"],
                       "contract_sha256": spec["dataset_contract_sha256"],
                       "preparation_sha256": spec["preparation_sha256"],
                       "feature_set_id": "native9",
                       "label_basis": "ORIGINAL_FLOAT64_HFQ_NEXT_CLOSE_RETURN"}
    (root / "inputs/materialization.json").write_text(json.dumps(materialization))
    attempt = json.loads((root / "attempt.json").read_bytes())
    attempt.update(execution_backend="qlib_core", spec_sha256=digest(spec))
    attempt["sources"].update(dict.fromkeys(NATIVE_EXECUTION_SOURCES, "4" * 64))
    attempt["sources"].update(dict.fromkeys(components.source_files(), "7" * 64))
    (root / "attempt.json").write_text(json.dumps(attempt))
    result.update(execution_backend="qlib_core", execution_engine="QLIB_TRAINER_R",
                  feature_set_id="native9", preparation_sha256=spec["preparation_sha256"],
                  spec_sha256=digest(spec))
    return root, spec, result, prepared


def test_native_shared_provider_and_missing_legacy_manifest_project_without_writes(native_archives):
    root, spec, result, prepared = native_archives
    before = {str(path): file_hash(path) for path in root.rglob("*") if path.is_file()}
    assert not (root / "inputs/provider").exists()
    binding = archive_contracts(root, result, spec)["valid/topk_dropout"]
    contract = binding["contract"]
    receipt = json.loads((prepared / "preparation.json").read_bytes())
    assert contract["manifest_sha256"] == receipt["dataset"]["manifest_sha256"]
    assert contract["label_basis"] == "ORIGINAL_FLOAT64_HFQ_NEXT_CLOSE_RETURN"
    assert contract["preparation_label_basis"] == receipt["label_basis"]
    assert contract["execution_backend"] == "qlib_core"
    assert contract["score_rows"] == 4 and contract["sessions"] == 2
    assert set(NATIVE_EXECUTION_SOURCES) <= set(contract["execution_sources"])
    assert binding["group_id"] == digest(contract)
    assert before == {str(path): file_hash(path) for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("target,field", [
    ("materialization", "dataset_id"), ("materialization", "contract_sha256"),
    ("materialization", "preparation_sha256"), ("materialization", "feature_set_id"),
    ("result", "preparation_sha256"), ("result", "feature_set_id"),
    ("result", "spec_sha256"),
])
def test_native_comparison_rejects_cross_bound_inputs(native_archives, target, field):
    root, spec, result, _ = native_archives
    path = root / "inputs/materialization.json"
    value = result if target == "result" else json.loads(path.read_bytes())
    value[field] = "0" * 64
    if target == "materialization":
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="NATIVE_INPUT_BINDING"):
        archive_contracts(root, result, spec)


def test_native_comparison_requires_pinned_preparation_and_physical_calendar(native_archives):
    root, spec, result, prepared = native_archives
    calendar = prepared / "inputs/provider/calendars/day.txt"
    calendar.write_text("2025-01-02\n2025-01-06\n")
    with pytest.raises(ValueError, match="CALENDAR_PHYSICAL_PIN"):
        archive_contracts(root, result, spec)
    (prepared / "preparation.json").write_text("{}")
    with pytest.raises(ValueError, match="PREPARATION_PIN"):
        archive_contracts(root, result, spec)


def test_native_execution_sources_bind_only_released_modules(native_archives):
    root, spec, result, _ = native_archives
    before = archive_contracts(root, result, spec)
    path = root / "attempt.json"
    attempt = json.loads(path.read_bytes())
    attempt["sources"][NATIVE_EXECUTION_SOURCES[0]] = "5" * 64
    path.write_text(json.dumps(attempt))
    assert archive_contracts(root, result, spec) != before
    del attempt["sources"][NATIVE_EXECUTION_SOURCES[0]]
    path.write_text(json.dumps(attempt))
    with pytest.raises(ValueError, match="NATIVE_EXECUTION_SOURCES"):
        archive_contracts(root, result, spec)


@pytest.mark.parametrize("name", NATIVE_COMPONENT_EXECUTION_SOURCES)
def test_native_component_driver_or_directory_pin_changes_comparison(native_archives, name):
    root, spec, result, _ = native_archives
    path = root / "attempt.json"
    attempt = json.loads(path.read_bytes())
    original = archive_contracts(root, result, spec)
    attempt["sources"].update(dict.fromkeys(NATIVE_COMPONENT_EXECUTION_SOURCES, "5" * 64))
    path.write_text(json.dumps(attempt))
    before = archive_contracts(root, result, spec)
    assert before != original
    attempt["sources"][name] = "6" * 64
    path.write_text(json.dumps(attempt))
    assert archive_contracts(root, result, spec) != before
    del attempt["sources"][name]
    path.write_text(json.dumps(attempt))
    with pytest.raises(ValueError, match="NATIVE_COMPONENT_EXECUTION_SOURCES"):
        archive_contracts(root, result, spec)


@pytest.mark.parametrize("directory", ["POLICIES", "MODELS"])
def test_registered_component_source_pins_are_in_common_execution_closure(
    native_archives, monkeypatch, directory,
):
    from dataclasses import replace

    from qtrade.research.qlib_core import components

    root, spec, result, _ = native_archives
    declared = "tests/test_general_research_comparison.py"
    registry = getattr(components, directory)
    first = next(iter(registry))
    monkeypatch.setattr(components, directory, {
        **registry, first: replace(registry[first], source_files=(declared,)),
    })
    path = root / "attempt.json"
    attempt = json.loads(path.read_bytes())
    attempt["sources"].update(dict.fromkeys(NATIVE_COMPONENT_EXECUTION_SOURCES, "5" * 64))
    path.write_text(json.dumps(attempt))
    with pytest.raises(ValueError, match="COMPONENT_SOURCE_PIN"):
        archive_contracts(root, result, spec)
    attempt["sources"][declared] = "6" * 64
    path.write_text(json.dumps(attempt))
    before = archive_contracts(root, result, spec)
    assert before["valid/topk_dropout"]["contract"]["execution_sources"][declared] == "6" * 64
    attempt["sources"][declared] = "7" * 64
    path.write_text(json.dumps(attempt))
    assert archive_contracts(root, result, spec) != before


def test_component_source_declaration_cannot_escape_repository(native_archives, monkeypatch):
    from qtrade.research.qlib_core import components

    root, spec, result, _ = native_archives
    path = root / "attempt.json"
    attempt = json.loads(path.read_bytes())
    attempt["sources"].update(dict.fromkeys(NATIVE_COMPONENT_EXECUTION_SOURCES, "5" * 64))
    path.write_text(json.dumps(attempt))
    monkeypatch.setattr(components, "source_files", lambda: ("C:outside.py",))
    with pytest.raises(ValueError, match="COMPONENT_SOURCE_PATH"):
        archive_contracts(root, result, spec)
