"""Alpha158 archive boundaries and actual native fit/portfolio/compare integration.

The verifier fixture only tests read-only adapter contracts. The dependency-gated
native tests fit real LightGBM and call the unchanged Qlib/accounting engine.
"""

# ruff: noqa: F811 -- pytest fixture imports intentionally match fixture parameters.
from __future__ import annotations

import importlib.util
import json
import shutil
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from test_factor_long_backtest import budgets, long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_qlib_feature_model import budgets as model_budgets
from test_qlib_feature_model import reseal_manifest, segments, verifier_archive, write  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401

from qtrade.research import experiment_comparison as comparison
from qtrade.research import factor_long_backtest as replay
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import qlib_feature_model as model
from qtrade.research import signal_portfolio as signal
from qtrade.research.workflow import digest


@pytest.fixture
def adapter_archive(verifier_archive):
    """Add adapter metadata to the explicit non-native physical verifier fixture."""
    root, manifest = verifier_archive
    spec = json.loads((root / "specification.json").read_bytes())
    spec.update(experiment_id="verifier-only-not-native", created_at="2026-10-29T00:00:00+00:00",
                instruments=["SH600000", "SH600001"], source_sha256=model._sources(),
                runtime={"sources": model.NATIVE_SOURCES})
    write(root / "specification.json", spec)
    manifest.update(experiment_id=spec["experiment_id"], specification_sha256=digest(spec))
    write(root / "manifest.json", manifest)
    return root, reseal_manifest(root), spec


def inputs(case, **changes):
    root, manifest, spec = case
    return signal._inputs(**{
        "parent_root": root, "parent_sha": manifest["specification_sha256"],
        "kind": model.KIND, "factor_ref": None, "common_refs": [],
        "span": [spec["segments"][-1]["start"], spec["segments"][-1]["end"]],
        "budgets": budgets(), "model_root": root, "model_sha": manifest["specification_sha256"],
        "guard": lambda: None, **changes,
    })


def test_new_kind_keeps_legacy_v1_policy_and_source_names_exact():
    assert signal.POLICIES["signal_allowlist"] == ["FACTOR_PARENT", "FACTOR_RIDGE"]
    assert signal._source_names("FACTOR_PARENT") == signal._source_names("FACTOR_RIDGE")
    assert signal._source_names("FACTOR_PARENT") == signal.SOURCES
    new_source = "src/qtrade/research/qlib_feature_model.py"
    assert new_source not in signal.SOURCES
    assert new_source in signal._source_names(model.KIND)
    assert signal._policies(model.KIND)["signal_allowlist"] == [model.KIND]
    assert signal._policies(model.KIND)["common_feature_policy"] != (
        signal.POLICIES["common_feature_policy"])


@pytest.mark.parametrize("changes", [
    {"model_root": None}, {"model_sha": "c" * 64},
    {"factor_ref": {"factor_id": "not-a-factor"}},
    {"common_refs": [{"factor_id": "not-a-factor"}]},
])
def test_alpha_requires_same_explicit_parent_model_refs_and_no_registry_factors(
    adapter_archive, changes
):
    with pytest.raises(ValueError, match="QLIB_EXACT_MODEL_ORIGIN_REQUIRED"):
        inputs(adapter_archive, **changes)


def test_training_or_cross_segment_scope_cannot_execute(adapter_archive):
    _, _, spec = adapter_archive
    for span in ([spec["segments"][0]["start"], spec["segments"][0]["end"]],
                 [spec["segments"][1]["start"], spec["segments"][2]["end"]]):
        with pytest.raises(ValueError, match="VALID_OR_TEST_RANGE"):
            inputs(adapter_archive, span=span)


def test_labels_do_not_filter_scores_and_constant_prediction_is_disclosed(adapter_archive):
    root, manifest, spec = adapter_archive
    _, neutral, _, prediction, labels, metadata = inputs(adapter_archive)
    assert len(prediction) == 4 and labels.isna().sum() == 2
    assert neutral["execution_scope_origin"] == model.KIND
    assert neutral["request"]["decisions"][0]["decision_at"].endswith("T07:05:00+00:00")
    assert neutral["request"]["knowledge_mode"] == "RETROSPECTIVE_RECONSTRUCTION"
    assert neutral["request"]["ordered_factor_refs"] == metadata["common_feature_refs"] == []
    assert metadata["factor_ref"] is None and metadata["model_ref"]["kind"] == model.KIND
    assert metadata["signal_diagnostics"] == {
        "prediction_unique_values": 1, "cross_sectionally_distinct_sessions": 0,
        "constant_score_tie_ranking": True,
    }
    assert metadata["model_ref"]["all_segment_index_sha256"] == spec["sample_index_sha256"]
    assert metadata["model_ref"]["training_label_endpoint_max"] < metadata["decision_range"][0]
    path = root / "samples-test.parquet"
    frame = pd.read_parquet(path)
    frame.loc[:, "label"] = np.nan
    frame.to_parquet(path, index=False)
    reseal_manifest(root)
    _, _, _, same, null_labels, _ = inputs((root, manifest, spec))
    pd.testing.assert_series_equal(prediction, same)
    assert null_labels.isna().all()
    frame.loc[0, "signal_close"], frame.loc[0, "signal_eligible"] = np.nan, False
    frame.to_parquet(path, index=False)
    reseal_manifest(root)
    assert len(inputs((root, manifest, spec))[3]) == 3  # Actual signal close controls eligibility.


def test_constant_predictions_with_real_labels_produce_null_ic_not_zero(adapter_archive):
    *_, prediction, labels, _ = inputs(adapter_archive)
    report = pd.DataFrame({"return": [0.01, -0.002], "cost": [0.001, 0.0001],
                           "turnover": [0.5, 0.1], "bench": [0.0, 0.0]})
    metrics, _ = replay._metrics(report, prediction, labels)
    assert labels.notna().any()
    assert metrics["ic"] is metrics["rank_ic"] is None
    assert metrics["total_return_net"] is not None


def test_alpha_feature_recipe_is_part_of_net_group_not_empty_factor_refs(adapter_archive):
    metadata = inputs(adapter_archive)[-1]
    definition = {"signal_sample_policy": {
        "common_feature_refs": [], "feature_contract": metadata["feature_contract"]}}
    original, _ = comparison._net_contract({}, definition, provider="a", instruments=[])
    changed = deepcopy(definition)
    changed["signal_sample_policy"]["feature_contract"]["feature_order_sha256"] = "b" * 64
    different, _ = comparison._net_contract({}, changed, provider="a", instruments=[])
    assert digest(original) != digest(different)


def test_alpha_net_feature_contract_ignores_learner_fit_seed_and_learning_labels(adapter_archive):
    spec = adapter_archive[-1]
    original = signal._qlib_feature_contract(spec)
    changed = deepcopy(spec)
    changed["model"].update(lambda_l1=1, loss="a-different-learner", seed=7, num_threads=4)
    changed["fit"]["num_boost_round"] = 30
    changed["recipe_overrides"].update(seed=7, num_threads=4, label="different-learning-label")
    changed["recipe_overrides"]["learn_processors"] = ["DifferentTrainOnlyLabelProcessor"]
    changed["label"] = "different-learning-label"
    changed["official_recipe"]["sha256"] = "d" * 64
    assert signal._qlib_feature_contract(changed) == original
    changed["feature_order"] = list(reversed(spec["feature_order"]))
    assert signal._qlib_feature_contract(changed) != original


NATIVE_AVAILABLE = (importlib.util.find_spec("qlib") is not None
                    and importlib.util.find_spec("lightgbm") is not None)


@pytest.mark.skipif(not NATIVE_AVAILABLE, reason="Real Qlib 0.9.7/LightGBM required; no double")
def test_real_native_alpha_fit_portfolio_strict_accounting_readonly_verify_and_compare(
    long_case, tmp_path
):
    case = long_case
    chosen = segments(case.setup.data.days[20:28])
    archive = tmp_path / "actual-native-alpha-model"
    trained = model.fit_qlib_model(
        version_root=case.root, data_database=case.setup.data.database,
        instruments=case.setup.data.instruments, segments=chosen, budgets=model_budgets(),
        output_root=archive, source_revision="a" * 40)
    output = tmp_path / "actual-native-alpha-portfolio"
    sha = trained["specification_sha256"]
    result = signal.run_signal_portfolio(
        version_root=case.root, data_database=case.setup.data.database, registry=None,
        parent_root=archive, parent_specification_sha256=sha,
        reference_definition=case.reference, signal_kind=model.KIND, factor_ref=None,
        common_feature_refs=[], decision_range=[chosen[2]["start"], chosen[2]["end"]],
        budgets=budgets(), model_root=archive, model_specification_sha256=sha,
        output_root=output, source_revision="b" * 40)
    assert result["executed_sessions"] == 2 and result["selected_score_rows"] == 16
    assert result["packages"]["continuous_native_backtest_calls"] == 1
    assert result["packages"]["held_marks_checked_before_account_update"] is True
    assert result["signal_diagnostics"]["constant_score_tie_ranking"] is True
    assert result["metrics"]["ic"] is result["metrics"]["rank_ic"] is None
    assert "NATIVE_TIE_RANKING_NO_CROSS_SECTIONAL_MODEL_ALPHA_CLAIM" in result["limitations"]
    assert signal.verify_signal_portfolio(
        output, parent_root=archive, parent_specification_sha256=sha,
        model_root=archive, model_specification_sha256=sha) == result
    compared = comparison.compare_archives(
        [comparison.ArchiveInput(output, archive, sha, archive, sha)],
        output=tmp_path / "actual-native-comparison", source_revision="c" * 40)
    row = compared["rows"][0]
    assert row["signal_kind"] == model.KIND and row["common_feature_refs"] == []
    assert row["feature_contract"] == result["feature_contract"]
    assert row["ic"]["ic"] is row["ic"]["rank_ic"] is None
    # Independent actual Qlib fault experiment on a disposable provider copy.
    # Every previously held stock loses the next actual close, outside the
    # restricted interval. No accepted portfolio archive is forged for this run.
    provider = tmp_path / "actual-native-missing-held-close"
    shutil.copytree(output / "provider", provider)
    schedule = result["schedule"]
    calendar = (provider / "calendars/day.txt").read_text().splitlines()
    missing_day = schedule[-1]["execution_session"]
    for path in (provider / "features").rglob("*.day.bin"):
        values = np.fromfile(path, dtype="<f4")
        values[calendar.index(missing_day) + 1] = np.nan
        values.tofile(path)
    supported = provider / "instruments/workflow_supported.txt"
    supported.write_text("".join(
        "\t".join([code, start, schedule[0]["execution_session"]]) + "\n"
        for code, start, _ in (line.split("\t") for line in supported.read_text().splitlines())))
    archived_config = json.loads((output / "contract.json").read_bytes())["native_config"]
    config = native.native_config(case.reference)
    config["quote_limits"] = archived_config["quote_limits"]
    assert digest(config) == digest(archived_config)
    prediction = pd.read_parquet(output / "predictions.parquet")["score"]
    with pytest.raises(native.HeldMarkUnavailable) as rejected:
        native.execute_native(provider, case.setup.data.instruments, schedule, prediction, config)
    assert rejected.value.context["session"] == missing_day
    assert rejected.value.context["holdings"]
    assert rejected.value.context["accepted_nav"] is None
    assert rejected.value.context["price_filled_or_carried"] is False
