"""Real archive orchestration; native calculation doubles are explicitly declared.

READY/Registry/long evaluator/model processor/portfolio contracts/comparison are
real. Only Qlib-native fit and execution are replaced on Windows; this does not
claim native Linux acceptance, live or Paper account admission.
"""

# ruff: noqa: F811 -- shared pytest fixture imports match injected parameter names.
from __future__ import annotations

import json
import sys
from copy import deepcopy
from datetime import UTC, datetime

import pytest
from test_factor_feature_model import PrepareProtocolDouble
from test_factor_long_backtest import budgets, long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_signal_portfolio import portfolio_double
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401

from qtrade.research import factor_feature_model as model
from qtrade.research import factor_long_evaluation as evaluation
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import research_experiment as experiment
from qtrade.research.data_versions import file_hash
from qtrade.research.experiment_comparison import verify_comparison_archive
from scripts import run_research_experiment as cli


def selection(case, *, ridge=False):
    days = [row["session"] for row in case.spec["request"]["decisions"]]
    return {
        "mode": "RIDGE" if ridge else "FACTOR_ONLY",
        "request": deepcopy(case.spec["request"]),
        "segments": [
            {"name": "train", "start": days[0], "end": days[1]},
            {"name": "valid", "start": days[2], "end": days[2]},
            {"name": "test", "start": days[3], "end": days[4]},
        ],
        "portfolio_segment": "test",
        "budgets": {
            "evaluation": deepcopy(case.spec["budgets"]),
            "model": {
                "feature_rows": 1000,
                "score_rows": 10000,
                "input_bytes": 100 * 1024**2,
                "max_peak_rss_bytes": 4 * 1024**3,
                "total_seconds": 300,
                "output_bytes": 64 * 1024**2,
                "minimum_free_bytes": 1,
            }
            if ridge
            else None,
            "portfolio": budgets(),
        },
    }


def run(case, output, *, chosen=None, reused=True, **changes):
    arguments = dict(
        version_root=case.root,
        data_database=case.setup.data.database,
        factor_database=case.setup.data.registry.database,
        reference_definition=case.reference,
        selection=chosen or selection(case),
        output_root=output,
        source_revision="e" * 40,
        maturity_at=None if reused else datetime.now(UTC),
        parent_root=case.archive if reused else None,
        parent_specification_sha256=case.manifest["specification_sha256"] if reused else None,
        command=["manual-test-command"],
    )
    return experiment.run_research_experiment(**(arguments | changes))


def test_reuse_real_parent_runs_each_factor_on_common_panel_and_compares(
    long_case, tmp_path, monkeypatch
):
    calls = []

    def execute(*args):
        calls.append(args)
        return portfolio_double(*args)

    monkeypatch.setattr(native, "execute_native", execute)
    monkeypatch.setattr(evaluation, "evaluate_long", lambda **_: pytest.fail("must reuse parent"))
    sources = (
        long_case.setup.data.database,
        long_case.setup.data.registry.database,
        long_case.archive / "manifest.json",
    )
    before = {path: file_hash(path) for path in sources}
    output = tmp_path / "research-workbench"
    result = run(long_case, output)
    assert result["outcome"] == "COMPLETE" and len(calls) == 4
    assert all(call[3].index.equals(calls[0][3].index) for call in calls)
    assert result["stages"][0]["outcome"] == "REUSED"
    assert result["stages"][0]["original_segments"][0]["name"] == "diagnostic"
    assert not (output / "evaluation").exists() and not (output / "model").exists()
    compared = verify_comparison_archive(output / "comparison")
    assert len(compared["rows"]) == 4
    assert len({row["net_group_id"] for row in compared["rows"]}) == 1
    assert all(
        row["archive_kind"] == "SIGNAL_PORTFOLIO" and row["signal_kind"] == "FACTOR_PARENT"
        for row in compared["rows"]
    )
    assert json.loads((output / "orchestration-summary.json").read_bytes()) == result
    assert result["command"] == ["manual-test-command"]
    assert all(file_hash(path) == expected for path, expected in before.items())
    assert all(
        result[key] is False
        for key in ("model_activation", "paper_admission", "active_model_mutation")
    )
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        run(long_case, output)
    assert json.loads((output / "orchestration-summary.json").read_bytes()) == result


def test_new_evaluation_then_fixed_ridge_and_factors_use_real_stage_contracts(
    long_case, tmp_path, monkeypatch
):
    calls = []
    original = evaluation.evaluate_long

    def evaluate(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(evaluation, "evaluate_long", evaluate)
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    monkeypatch.setattr(
        model,
        "_native_model",
        lambda: (PrepareProtocolDouble(), {"test_double": "NOT_NATIVE_QLIB_EVIDENCE"}),
    )
    chosen = selection(long_case, ridge=True)
    chosen["request"]["ordered_factor_refs"] = chosen["request"]["ordered_factor_refs"][:2]
    output = tmp_path / "new-ridge-research"
    result = run(long_case, output, chosen=chosen, reused=False)
    assert result["outcome"] == "COMPLETE" and len(calls) == 1
    assert calls[0]["registry"].read_only and calls[0]["budgets"] == chosen["budgets"]["evaluation"]
    assert {row["stage"] for row in result["stages"]} == {
        "evaluation",
        "model",
        "factor-00",
        "factor-01",
        "ridge",
        "comparison",
    }
    compared = verify_comparison_archive(output / "comparison")
    assert len(compared["rows"]) == 3
    assert len({row["net_group_id"] for row in compared["rows"]}) == 1
    contracts = [
        json.loads((output / name / "contract.json").read_bytes())
        for name in ("factor-00", "factor-01", "ridge")
    ]
    assert len({row["prediction_sample_grid_sha256"] for row in contracts}) == 1
    assert all(
        row["decision_range"] == [chosen["segments"][2][key] for key in ("start", "end")]
        and row["budgets"] == chosen["budgets"]["portfolio"]
        for row in contracts
    )
    assert (
        json.loads((output / "model/specification.json").read_bytes())["model"]["kwargs"]["alpha"]
        == 1.0
    )


@pytest.mark.parametrize("all_rejected", [False, True])
def test_held_mark_failure_is_archived_and_compared_without_return_or_rank(
    long_case, tmp_path, monkeypatch, all_rejected
):
    calls = 0

    def execute(*args):
        nonlocal calls
        calls += 1
        if all_rejected or calls == 1:
            raise native.HeldMarkUnavailable(
                {"accepted_nav": None, "cash": 100, "unpriced_holdings": ["SH600001"]}
            )
        return portfolio_double(*args)

    monkeypatch.setattr(native, "execute_native", execute)
    output = tmp_path / "rejected-experiment"
    result = run(long_case, output)
    assert result["outcome"] == "COMPLETE_WITH_REJECTIONS" and calls == 4
    compared = verify_comparison_archive(output / "comparison")
    failures = [
        row for row in compared["rows"] if row["state"] == "FAILED_NO_ACCEPTED_BACKTEST_RESULT"
    ]
    assert len(failures) == (4 if all_rejected else 1)
    assert all(row["metrics"] is row["performance_rank"] is None for row in failures)
    assert all(row["failure_reason"] == "HeldMarkUnavailable" for row in failures)
    assert (output / "factor-00/rejected-execution-context.json").is_file()


def test_other_stage_failure_stops_preserves_summary_and_never_reuses_failed_output(
    long_case, tmp_path, monkeypatch
):
    def execute(*_):
        raise ValueError("INVALID_NATIVE_SOURCE")

    monkeypatch.setattr(native, "execute_native", execute)
    output = tmp_path / "invalid-stage"
    with pytest.raises(ValueError, match="INVALID_NATIVE_SOURCE"):
        run(long_case, output)
    result = json.loads((output / "orchestration-summary.json").read_bytes())
    assert result["outcome"] == "FAILED"
    assert result["stages"][-1]["stage"] == "factor-00"
    assert (output / "factor-00/failure.json").is_file()
    assert not (output / "factor-01").exists() and not (output / "comparison").exists()
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        run(long_case, output)


@pytest.mark.parametrize("invalid", ["mode", "tuning", "split", "budget", "factor", "source"])
def test_invalid_selection_or_source_fails_before_output_creation(long_case, tmp_path, invalid):
    chosen = selection(long_case)
    reference = deepcopy(long_case.reference)
    if invalid == "mode":
        chosen["mode"] = "AUTOTUNE"
    elif invalid == "tuning":
        chosen["hyperparameters"] = {"alpha": [0.1, 1]}
    elif invalid == "split":
        chosen["segments"].reverse()
    elif invalid == "budget":
        chosen["budgets"]["portfolio"]["score_rows"] = True
    elif invalid == "factor":
        chosen["request"]["ordered_factor_refs"][0]["factor_version"] = "f" * 64
    else:
        reference["source"]["files"] = {}
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        run(long_case, output, chosen=chosen, reference_definition=reference)
    assert not output.exists()


def test_explicit_parent_reference_and_unchanged_archive_are_required(long_case, tmp_path):
    with pytest.raises(ValueError, match="EXACT_REUSE_REFERENCE"):
        run(long_case, tmp_path / "missing-sha", parent_specification_sha256=None)
    score = long_case.archive / long_case.manifest["chunks"][0]["scores"]["path"]
    with score.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError):
        run(long_case, tmp_path / "changed-parent")
    assert not (tmp_path / "changed-parent").exists()


def test_cli_maps_explicit_reuse_and_prints_new_summary(long_case, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    selected, reference, output = (
        tmp_path / "selection.json",
        tmp_path / "reference.json",
        tmp_path / "cli-run",
    )
    selected.write_text(json.dumps(selection(long_case)))
    reference.write_text(json.dumps(long_case.reference))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_research_experiment.py",
            "--version-root",
            str(long_case.root),
            "--data-database",
            str(long_case.setup.data.database),
            "--factor-database",
            str(long_case.setup.data.registry.database),
            "--reference-definition",
            str(reference),
            "--selection",
            str(selected),
            "--output-root",
            str(output),
            "--source-revision",
            "a" * 40,
            "--parent-root",
            str(long_case.archive),
            "--parent-specification-sha256",
            long_case.manifest["specification_sha256"],
        ],
    )
    cli.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed["outcome"] == "COMPLETE" and printed["summary"].endswith(
        "orchestration-summary.json"
    )
    result = json.loads((output / "orchestration-summary.json").read_bytes())
    assert result["command"][0:2] == ["python", "scripts/run_research_experiment.py"]


def test_live_flag_remains_false_and_no_output_is_admitted(long_case, tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE"):
        run(long_case, tmp_path / "live-denied")
    assert not (tmp_path / "live-denied").exists()


def test_reuse_four_factor_parent_with_explicit_three_feature_ridge_subset(
    long_case, tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluation, "evaluate_long", lambda **_: pytest.fail("do not recompute"))
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    monkeypatch.setattr(
        model,
        "_native_model",
        lambda: (PrepareProtocolDouble(), {"test_double": "NOT_NATIVE_QLIB_EVIDENCE"}),
    )
    chosen = selection(long_case, ridge=True)
    original = deepcopy(chosen["request"]["ordered_factor_refs"])
    chosen["request"]["ordered_factor_refs"] = original[:3]
    before = file_hash(long_case.archive / "manifest.json")
    output = tmp_path / "three-features-from-four"
    result = run(long_case, output, chosen=chosen)
    assert result["outcome"] == "COMPLETE"
    assert result["stages"][0]["original_ordered_factor_refs"] == original
    assert result["selection"]["request"]["ordered_factor_refs"] == original[:3]
    assert not (output / "evaluation").exists()
    assert file_hash(long_case.archive / "manifest.json") == before
    compared = verify_comparison_archive(output / "comparison")
    assert len(compared["rows"]) == 4
    assert all(row["common_feature_refs"] == original[:3] for row in compared["rows"])
    assert len({row["net_group_id"] for row in compared["rows"]}) == 1
    assert (
        json.loads((output / "model/specification.json").read_bytes())["ordered_factor_refs"]
        == original[:3]
    )


@pytest.mark.parametrize("changed", ["instruments", "source_revision"])
def test_reuse_subset_may_not_change_any_other_request_scope(long_case, tmp_path, changed):
    chosen = selection(long_case)
    chosen["request"]["ordered_factor_refs"] = chosen["request"]["ordered_factor_refs"][:3]
    chosen["request"][changed] = (
        chosen["request"]["instruments"][:-1] if changed == "instruments" else "f" * 40
    )
    output = tmp_path / "changed-scope"
    with pytest.raises(ValueError, match="REUSE_REQUEST_OR_BINDING_MISMATCH"):
        run(long_case, output, chosen=chosen)
    assert not output.exists()


def test_reuse_subset_still_budgets_the_complete_parent_input(long_case, tmp_path, monkeypatch):
    monkeypatch.setattr(model, "_native_model", lambda: pytest.fail("budget must fail before fit"))
    chosen = selection(long_case, ridge=True)
    chosen["request"]["ordered_factor_refs"] = chosen["request"]["ordered_factor_refs"][:3]
    chosen["budgets"]["model"]["score_rows"] = (
        sum(chunk["score_rows"] for chunk in long_case.manifest["chunks"]) - 1
    )
    output = tmp_path / "whole-parent-budget"
    with pytest.raises(ValueError, match="SCORE_ROW_BUDGET_EXCEEDED"):
        run(long_case, output, chosen=chosen)
    result = json.loads((output / "orchestration-summary.json").read_bytes())
    assert result["outcome"] == "FAILED" and result["stages"][-1]["stage"] == "model"
    assert (output / "model/failure.json").is_file()
