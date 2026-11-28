"""New counterfactual fees keep the registered validator and evidence strict."""

# ruff: noqa: F811 -- shared pytest fixture names.
from __future__ import annotations

import json

import pytest
from test_execution_context import child
from test_factor_long_backtest import budgets, long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_signal_portfolio import portfolio_double
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401

from qtrade.monitoring.data_freshness import signed
from qtrade.research import cost_sensitivity as study
from qtrade.research import factor_strategy_backtest as native
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.factor_strategy_contract import validate_strategy


@pytest.fixture
def declared_case(long_case, monkeypatch):
    """Explicit synthetic declaration, never an executable operator override."""
    case = long_case
    monkeypatch.setattr(
        study,
        "DECLARATION",
        {
            "specification_sha256": case.manifest["specification_sha256"],
            "manifest_sha256": file_hash(case.archive / "manifest.json"),
            "aggregate_sha256": case.manifest["aggregate"]["sha256"],
            "reference_sha256": case.reference["evidence_sha256"],
            "decision_range": [
                case.spec["request"]["decisions"][0]["session"],
                case.spec["request"]["decisions"][-1]["session"],
            ],
            "common_feature_count": 1,
        },
    )
    return case


def test_cost_counterfactual_does_not_relax_old_strategy(long_case):
    original = long_case.reference
    baseline = study.settings(original, "baseline")
    assert baseline == original["spec"]["execution"]
    zero = study.settings(original, "zero")
    assert zero["buy_cost_bps"] == zero["sell_cost_bps"] == zero["min_cost"] == "0"
    changed = json.loads(json.dumps(original))
    changed["spec"]["execution"] = zero
    changed = signed({k: v for k, v in changed.items() if k != "evidence_sha256"})
    with pytest.raises(ValueError):
        validate_strategy(changed)
    with pytest.raises(ValueError, match="UNDECLARED_CASE"):
        study.settings(original, "choose-best")
    assert original["spec"]["execution"]["buy_cost_bps"] == "8"


def test_counterfactual_archive_reconciles_and_rejects_forgery(
    declared_case, tmp_path, monkeypatch
):
    sample = child(
        "import json; from qtrade.research.execution_context import capture;"
        " print(json.dumps(capture()))"
    )
    monkeypatch.setattr(study.execution_context, "capture", lambda: sample)
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    case = declared_case
    output = tmp_path / "cost-baseline"
    args = dict(
        version_root=case.root,
        data_database=case.setup.data.database,
        registry=FactorRegistry(case.setup.data.registry.database, read_only=True),
        parent_root=case.archive,
        parent_specification_sha256=case.manifest["specification_sha256"],
        reference_definition=case.reference,
        factor_ref=case.reference["spec"]["factor_ref"],
        common_feature_refs=[case.reference["spec"]["factor_ref"]],
        decision_range=[
            case.spec["request"]["decisions"][0]["session"],
            case.spec["request"]["decisions"][-1]["session"],
        ],
        budgets=budgets(),
        case_id="baseline",
        output_root=output,
        source_revision="c" * 40,
    )
    result = study.run_case(**args)
    assert result["performance_rank"] is None
    assert study.verify_case(output, parent_root=case.archive) == result
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        study.run_case(**args)
    path = output / "accounting.json"
    doc = json.loads(path.read_bytes())
    doc["total_fees"] = "0"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="PHYSICAL_INVENTORY"):
        study.verify_case(output, parent_root=case.archive)


def test_native_failure_keeps_null_metrics(declared_case, tmp_path, monkeypatch):
    sample = child(
        "import json; from qtrade.research.execution_context import capture;"
        " print(json.dumps(capture()))"
    )
    monkeypatch.setattr(study.execution_context, "capture", lambda: sample)

    def fail(*args):
        raise native.HeldMarkUnavailable({"unpriced_holdings": ["SH600001"]})

    monkeypatch.setattr(native, "execute_native", fail)
    case, output = declared_case, tmp_path / "missing-held-mark"
    with pytest.raises(native.HeldMarkUnavailable):
        study.run_case(
            version_root=case.root,
            data_database=case.setup.data.database,
            registry=FactorRegistry(case.setup.data.registry.database, read_only=True),
            parent_root=case.archive,
            parent_specification_sha256=case.manifest["specification_sha256"],
            reference_definition=case.reference,
            factor_ref=case.reference["spec"]["factor_ref"],
            common_feature_refs=[case.reference["spec"]["factor_ref"]],
            decision_range=[
                case.spec["request"]["decisions"][0]["session"],
                case.spec["request"]["decisions"][-1]["session"],
            ],
            budgets=budgets(),
            case_id="double",
            output_root=output,
            source_revision="c" * 40,
        )
    failure = json.loads((output / "failure.json").read_bytes())
    assert failure["metrics"] is None and failure["performance_rank"] is None
    assert not (output / "manifest.json").exists()
    assert failure["unpriced_context"]["unpriced_holdings"] == ["SH600001"]


@pytest.mark.parametrize("case_id", ["zero", "baseline", "double"])
def test_actual_native_fee_case_and_continuous_account(declared_case, tmp_path, case_id):
    pytest.importorskip("qlib", reason="Actual Qlib 0.9.7 research environment required")
    case = declared_case
    output = tmp_path / ("native-" + case_id)
    result = study.run_case(
        version_root=case.root,
        data_database=case.setup.data.database,
        registry=FactorRegistry(case.setup.data.registry.database, read_only=True),
        parent_root=case.archive,
        parent_specification_sha256=case.manifest["specification_sha256"],
        reference_definition=case.reference,
        factor_ref=case.reference["spec"]["factor_ref"],
        common_feature_refs=[case.reference["spec"]["factor_ref"]],
        decision_range=[
            case.spec["request"]["decisions"][0]["session"],
            case.spec["request"]["decisions"][-1]["session"],
        ],
        budgets=budgets(),
        case_id=case_id,
        output_root=output,
        source_revision="d" * 40,
    )
    assert result["packages"]["continuous_native_backtest_calls"] == 1
    assert (float(result["total_fees"]) == 0) == (case_id == "zero")
    assert study.verify_case(output, parent_root=case.archive) == result


def test_unrelated_parent_cannot_claim_predeclared_lowvol_study(long_case):
    case = long_case
    selection = {
        "parent_specification_sha256": case.manifest["specification_sha256"],
        "decision_range": [
            case.spec["request"]["decisions"][0]["session"],
            case.spec["request"]["decisions"][-1]["session"],
        ],
    }
    with pytest.raises(ValueError, match="PREDECLARED_STUDY_SCOPE"):
        study._study_selection(selection, case.reference, case.archive)
