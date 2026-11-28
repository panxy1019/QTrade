"""Unified factor/Ridge evidence with real sealed parent/model fixtures."""

# ruff: noqa: F811 -- pytest fixture imports intentionally match fixture parameters.
from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime

import pandas as pd
import pytest
from test_factor_feature_model import PrepareProtocolDouble
from test_factor_long_backtest import backend_double, budgets, long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401

from qtrade.research import experiment_comparison as comparison
from qtrade.research import factor_feature_model as model
from qtrade.research import factor_long_evaluation as evaluation
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import signal_portfolio as signal
from qtrade.research.factor_registry import FactorRegistry


@pytest.fixture
def signal_case(long_case, tmp_path, monkeypatch):
    case = long_case
    days = [row["session"] for row in case.spec["request"]["decisions"]]
    case.refs = case.spec["request"]["ordered_factor_refs"][:3]
    case.segments = [
        {"name": "train", "start": days[0], "end": days[1]},
        {"name": "valid", "start": days[2], "end": days[2]},
        {"name": "test", "start": days[3], "end": days[4]},
    ]
    case.model_root = tmp_path / "fixed-ridge"
    monkeypatch.setattr(
        model,
        "_native_model",
        lambda: (PrepareProtocolDouble(), {"test_double": "NOT_NATIVE_QLIB_EVIDENCE"}),
    )
    case.model_manifest = model.fit_factor_model(
        parent_root=case.archive,
        parent_specification_sha256=case.manifest["specification_sha256"],
        version_root=case.root,
        data_database=case.setup.data.database,
        registry=FactorRegistry(case.setup.data.registry.database, read_only=True),
        ordered_factor_refs=case.refs,
        segments=case.segments,
        budgets={
            "feature_rows": 1000,
            "score_rows": 10000,
            "input_bytes": 100 * 1024**2,
            "max_peak_rss_bytes": 4 * 1024**3,
            "total_seconds": 300,
            "output_bytes": 64 * 1024**2,
            "minimum_free_bytes": 1,
        },
        output_root=case.model_root,
        source_revision="e" * 40,
    )
    return case


def portfolio_double(*args):
    report, positions, packages = backend_double(*args)
    packages.update(
        {
            name: "f" * 64
            for name in (
                "qlib_signal_strategy_source_sha256",
                "qlib_exchange_source_sha256",
                "qlib_executor_source_sha256",
                "qlib_account_source_sha256",
            )
        }
    )
    return report, positions, packages


def run(case, output, *, kind="FACTOR_PARENT", span=None, limits=None, refs=None, reference=None):
    return signal.run_signal_portfolio(
        version_root=case.root,
        data_database=case.setup.data.database,
        registry=FactorRegistry(case.setup.data.registry.database, read_only=True),
        parent_root=case.archive,
        parent_specification_sha256=case.manifest["specification_sha256"],
        reference_definition=reference or case.reference,
        signal_kind=kind,
        factor_ref=case.refs[0] if kind == "FACTOR_PARENT" else None,
        common_feature_refs=refs if refs is not None else case.refs,
        decision_range=span or [case.segments[2]["start"], case.segments[2]["end"]],
        budgets=limits or budgets(),
        model_root=case.model_root if kind == "FACTOR_RIDGE" else None,
        model_specification_sha256=case.model_manifest["specification_sha256"]
        if kind == "FACTOR_RIDGE"
        else None,
        output_root=output,
        source_revision="f" * 40,
    )


def item(case, output, *, model_input=False):
    return comparison.ArchiveInput(
        output,
        case.archive,
        case.manifest["specification_sha256"],
        case.model_root if model_input else None,
        case.model_manifest["specification_sha256"] if model_input else None,
    )


def test_same_range_common_panel_factor_and_ridge_use_same_single_engine(
    signal_case, tmp_path, monkeypatch
):
    case = signal_case
    calls = []

    def execute(*args):
        calls.append(args)
        return portfolio_double(*args)

    monkeypatch.setattr(native, "execute_native", execute)
    fixed = run(case, tmp_path / "factor")
    ridge = run(case, tmp_path / "ridge", kind="FACTOR_RIDGE")
    assert len(calls) == 2 and all(len(call[2]) == 2 for call in calls)
    assert calls[0][3].index.equals(calls[1][3].index)
    original_predictions = pd.read_parquet(case.model_root / "predictions.parquet")
    original_predictions["datetime"] = pd.to_datetime(original_predictions.pop("session"))
    original_predictions.set_index(["datetime", "instrument"], inplace=True)
    expected = original_predictions.loc[original_predictions["segment"] == "test", "prediction"]
    pd.testing.assert_series_equal(calls[1][3], expected.rename("score"))
    assert fixed["prediction_sample_grid_sha256"] == ridge["prediction_sample_grid_sha256"]
    assert fixed["common_feature_refs"] == ridge["common_feature_refs"] == case.refs
    assert ridge["model_ref"]["training_label_endpoint_max"] < ridge["decision_range"][0]
    assert ridge["range_role"] == "POSTHOC_TEST_NOT_UNSEEN"
    assert len(pd.read_parquet(tmp_path / "ridge" / "predictions.parquet")) == 16
    assert pd.read_parquet(tmp_path / "ridge" / "labels.parquet").iloc[:, 0].isna().sum() == 8
    assert (
        signal.verify_signal_portfolio(
            tmp_path / "ridge",
            parent_root=case.archive,
            parent_specification_sha256=case.manifest["specification_sha256"],
            model_root=case.model_root,
            model_specification_sha256=case.model_manifest["specification_sha256"],
        )
        == ridge
    )


def test_common_panel_excludes_long_lookback_gap_from_short_factor_without_refitting(
    long_case, tmp_path
):
    case = long_case
    first = case.setup.data.instruments[0]
    root, _ = case.setup.data.build(
        nonce="different-gap",
        transform=lambda code, index, row: (
            {**row, "available_at": "2099-01-01T00:00:00+00:00"}
            if code == first and index == 10
            else row
        ),
    )
    output = tmp_path / "gap-parent"
    manifest = evaluation.evaluate_long(
        version_root=root,
        data_database=case.setup.data.database,
        registry=FactorRegistry(case.setup.data.registry.database, read_only=True),
        request=case.setup.data.request,
        segments=[
            {
                "name": "diagnostic",
                "start": case.spec["request"]["decisions"][0]["session"],
                "end": case.spec["request"]["decisions"][-1]["session"],
            }
        ],
        budgets={
            "dependency_cells": 1_000_000,
            "chunk_sessions": 2,
            "chunk_seconds": 300,
            "total_seconds": 300,
            "output_bytes": 64 * 1024**2,
            "minimum_free_bytes": 1,
        },
        output_root=output,
        source_revision="a" * 40,
        now=datetime.now(UTC),
    )
    spec = json.loads((output / "specification.json").read_bytes())
    refs = spec["request"]["ordered_factor_refs"][:3]
    span = [spec["request"]["decisions"][0]["session"], spec["request"]["decisions"][-1]["session"]]
    short, _ = signal._factor_panel(
        output, manifest, spec, [refs[1]], refs[1], span, lambda: None, None
    )
    common, _ = signal._factor_panel(
        output, manifest, spec, refs, refs[1], span, lambda: None, None
    )
    assert first in short.index.get_level_values("instrument")
    assert first not in common.index.get_level_values("instrument")
    pd.testing.assert_series_equal(common, short.loc[common.index])


def test_factor_ridge_net_and_ic_groups_match_but_risk_change_does_not(
    signal_case, tmp_path, monkeypatch
):
    case = signal_case
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    run(case, tmp_path / "factor")
    run(case, tmp_path / "ridge", kind="FACTOR_RIDGE")
    changed = deepcopy(case.reference["spec"])
    changed["portfolio"]["risk_degree"] = "0.7"
    different = case.setup.freeze(changed, evidence=case.report)
    run(case, tmp_path / "risk", reference=different)
    result = comparison.compare_archives(
        [
            item(case, tmp_path / "factor"),
            item(case, tmp_path / "ridge", model_input=True),
            item(case, tmp_path / "risk"),
        ],
        output=tmp_path / "comparison",
        source_revision="a" * 40,
    )
    rows = {
        row["signal_kind"]: row
        for row in result["rows"]
        if row["net_contract"]["portfolio"]["risk_degree"] == "0.8"
    }
    assert rows["FACTOR_PARENT"]["net_group_id"] == rows["FACTOR_RIDGE"]["net_group_id"]
    assert rows["FACTOR_PARENT"]["ic_group_id"] == rows["FACTOR_RIDGE"]["ic_group_id"]
    assert rows["FACTOR_RIDGE"]["model_ref"] is not None
    different_row = next(
        row for row in result["rows"] if row["net_contract"]["portfolio"]["risk_degree"] == "0.7"
    )
    assert different_row["net_group_id"] != rows["FACTOR_RIDGE"]["net_group_id"]
    assert "signal_kind" not in rows["FACTOR_PARENT"]["net_contract"]


@pytest.mark.parametrize("kind", ["train", "common_refs", "unknown"])
def test_model_train_range_refs_and_unknown_signal_are_rejected_before_engine(
    signal_case, tmp_path, monkeypatch, kind
):
    case = signal_case

    def forbidden(*args):
        raise AssertionError("engine must not run")

    monkeypatch.setattr(native, "execute_native", forbidden)
    with pytest.raises(ValueError):
        run(
            case,
            tmp_path / kind,
            kind="ARBITRARY" if kind == "unknown" else "FACTOR_RIDGE",
            refs=case.refs[:2] if kind == "common_refs" else None,
            span=[case.segments[0]["start"], case.segments[0]["end"]] if kind == "train" else None,
        )
    assert not (tmp_path / kind / "manifest.json").exists()


def test_valid_selection_with_all_purged_labels_still_executes(signal_case, tmp_path, monkeypatch):
    case = signal_case
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    result = run(
        case,
        tmp_path / "valid",
        kind="FACTOR_RIDGE",
        span=[case.segments[1]["start"], case.segments[1]["end"]],
    )
    assert result["executed_sessions"] == 1 and result["selected_score_rows"] == 8
    assert result["metrics"]["ic"] is result["metrics"]["rank_ic"] is None
    assert result["range_role"] == "VALID_SELECTION_WINDOW"


@pytest.mark.parametrize("field", ["score_rows", "quote_cells", "max_peak_rss_bytes"])
def test_resource_caps_fail_without_engine_retry(signal_case, tmp_path, monkeypatch, field):
    case = signal_case
    calls = []
    monkeypatch.setattr(native, "execute_native", lambda *args: calls.append(args))
    with pytest.raises(ValueError):
        run(case, tmp_path / field, limits=budgets(**{field: 1}))
    assert calls == []
    assert (tmp_path / field / "failure.json").exists()


@pytest.mark.parametrize(
    "name", ["predictions.parquet", "source/src/qtrade/research/signal_portfolio.py"]
)
def test_tampering_is_rejected(signal_case, tmp_path, monkeypatch, name):
    case = signal_case
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    output = tmp_path / "run"
    run(case, output)
    path = output / name
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="ARCHIVE_PHYSICAL_HASH"):
        signal.verify_signal_portfolio(
            output,
            parent_root=case.archive,
            parent_specification_sha256=case.manifest["specification_sha256"],
        )


def test_source_change_and_output_overwrite_rejected(signal_case, tmp_path, monkeypatch):
    case = signal_case
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    output = tmp_path / "good"
    run(case, output)
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        run(case, output)
    original = signal._sources
    calls = []

    def changed():
        value = original()
        calls.append(1)
        if len(calls) > 1:
            value[next(iter(value))] = "0" * 64
        return value

    monkeypatch.setattr(signal, "_sources", changed)
    with pytest.raises(ValueError, match="SOURCE_OR_READY_CHANGED"):
        run(case, tmp_path / "changed")


def test_held_missing_mark_is_rejected_with_bound_exposure(signal_case, tmp_path, monkeypatch):
    case = signal_case

    def rejected(provider, instruments, schedule, prediction, config):
        raise native.HeldMarkUnavailable(
            {
                "session": schedule[0]["execution_session"],
                "cash": 123,
                "holdings": {instruments[0]: 100},
                "accepted_nav": None,
                "price_filled_or_carried": False,
            }
        )

    monkeypatch.setattr(native, "execute_native", rejected)
    with pytest.raises(native.HeldMarkUnavailable):
        run(case, tmp_path / "rejected", kind="FACTOR_RIDGE")
    failure = json.loads((tmp_path / "rejected" / "failure.json").read_bytes())
    context = json.loads((tmp_path / "rejected" / "rejected-execution-context.json").read_bytes())
    assert failure["rejected_context_sha256"] == context["evidence_sha256"]
    assert context["context"]["accepted_nav"] is None and not failure["automatic_retry"]


def test_legacy_native_flags_bind_archived_source_without_guessing_values(signal_case):
    case = signal_case
    packages = {
        "held_marks_checked_before_account_update": True,
        "pyqlib": "0.9.7",
        **{
            key: "f" * 64
            for key in (
                "qlib_signal_strategy_source_sha256",
                "qlib_exchange_source_sha256",
                "qlib_executor_source_sha256",
                "qlib_account_source_sha256",
            )
        },
    }
    result = {
        "data_binding": case.spec["data_binding"],
        "packages": packages,
        "schedule": [],
        "benchmark": "CASH_ZERO_REFERENCE",
        "execution_source_sha256": {"src/qtrade/research/factor_strategy_backtest.py": "a" * 64},
    }
    definition = {**case.reference, "signal_sample_policy": {"kind": "LEGACY"}}
    contract, missing = comparison._net_contract(
        result, definition, provider="b" * 64, instruments=case.setup.data.instruments
    )
    assert contract["portfolio"]["native_flags"]["only_tradable"] is None
    assert contract["portfolio"]["native_config_source_sha256"] == "a" * 64
    assert not any("PORTFOLIO" in reason for reason in missing)
    result["execution_source_sha256"] = {}
    _, missing = comparison._net_contract(
        result, definition, provider="b" * 64, instruments=case.setup.data.instruments
    )
    assert "MISSING_PORTFOLIO_NATIVE_CONFIG_SOURCE" in missing


def test_real_native_same_common_panel_portfolio_adapters(signal_case, tmp_path):
    pytest.importorskip("qlib", reason="Native Qlib absent; no native portfolio acceptance claim")
    case = signal_case
    fixed = run(case, tmp_path / "native-factor")
    ridge = run(case, tmp_path / "native-ridge", kind="FACTOR_RIDGE")
    assert fixed["prediction_sample_grid_sha256"] == ridge["prediction_sample_grid_sha256"]
    assert fixed["executed_sessions"] == ridge["executed_sessions"] == 2
    assert all(
        result["packages"]["continuous_native_backtest_calls"] == 1 for result in (fixed, ridge)
    )
