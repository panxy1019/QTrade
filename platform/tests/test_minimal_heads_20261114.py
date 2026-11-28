"""Protect the sealed-run diagnostic's cadence, membership and null semantics."""
from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

from copy import deepcopy
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from scripts import audit_minimal_heads_20261114 as audit
from qtrade.research.qlib_core.execution_alignment import policy_descriptor
from qtrade.research.workflow import digest


def inputs(horizon=5):
    calendar = [str(day.date()) for day in pd.bdate_range("2024-01-25", periods=18)]
    bounds = [calendar[0], calendar[11]]
    index = pd.MultiIndex.from_product([pd.to_datetime(calendar),
        [f"SH{number:06d}" for number in range(101)]], names=["datetime", "instrument"])
    # All ties exercise lexical instrument ordering independently of input order.
    scores = pd.DataFrame({"score": 1.0}, index=index).iloc[::-1]
    labels = pd.DataFrame({"label": 0.1,
                          "label_entry": pd.NaT, "label_endpoint": pd.NaT}, index=index)
    for offset, day in enumerate(calendar):
        labels.loc[pd.Timestamp(day), "label_entry"] = (
            pd.Timestamp(calendar[offset + 1]) if offset + 1 < len(calendar) else pd.NaT)
        labels.loc[pd.Timestamp(day), "label_endpoint"] = (
            pd.Timestamp(calendar[offset + horizon + 1])
            if offset + horizon + 1 < len(calendar) else pd.NaT)
    first = (pd.Timestamp(calendar[0]), "SH000000")
    labels.loc[first, "label"] = np.nan
    trace = [{"session": row["execution_session"], "signal_session": row["session"],
              "rebalance": step % horizon == 0,
              "policy_version": policy_descriptor(
                  f"open_aligned_top20_{horizon}session")["policy_version"],
              "information": "PRIOR_SIGNAL_ONLY_NATIVE_SINGLE_SHIFT"}
             for step, row in enumerate(audit.execution_schedule(calendar, bounds))]
    return scores, labels, calendar, bounds, trace


def test_actual_h5_dates_lexical_ties_no_missing_label_replacement():
    args = inputs()
    result = audit.trace_diagnostics(*args, horizon=5, complete=True)
    daily = result["daily"]
    assert len(daily) == 3 * 3
    assert [row["signal_session"] for row in daily[::3]] == [args[2][i] for i in (0, 5, 10)]
    first = daily[0]
    assert first["selected"] == 20 and first["evaluated"] == 19
    assert first["missing_or_unmature"] == 1
    assert first["new_selected"] == 20
    assert daily[3]["new_selected"] == 0  # Prior native rebalance membership.
    assert daily[-3]["evaluated"] == 0 and daily[-3]["head_lift"] is None
    assert result["full_period"][0]["decision_dates"] == 3
    assert result["full_period"][0]["head_evaluated_dates"] == 2
    assert set(result["monthly_blocks"]) == {"2024-01", "2024-02"}


def test_lexical_member_missing_without_replacement():
    scores, labels, calendar, bounds, trace = inputs()
    labels.loc[(pd.Timestamp(calendar[0]), "SH000020"), "label"] = 100.0
    result = audit.trace_diagnostics(scores, labels, calendar, bounds, trace, 5, True)
    assert result["daily"][0]["head_mean"] == pytest.approx(0.1)
    assert result["daily"][1]["head_mean"] > 0.1


def test_native_decision_with_no_eligible_score_rows_keeps_empty_coverage():
    scores, labels, calendar, bounds, trace = inputs()
    empty_day = pd.Timestamp(calendar[5])
    scores = scores.loc[scores.index.get_level_values("datetime") != empty_day]
    result = audit.trace_diagnostics(scores, labels, calendar, bounds, trace, 5, True)
    empty = result["daily"][3:6]
    assert len(result["daily"]) == 9
    assert all(row["score_rows"] == row["selected"] == row["evaluated"] == 0 for row in empty)
    assert all(row["head_mean"] is row["head_lift"] is row["head_new_fraction"] is None
               for row in empty)
    assert result["full_period"][0]["head_evaluated_dates"] == 1


def test_h1_dates_and_calendar_tail_without_endpoint():
    scores, labels, calendar, bounds, trace = inputs(1)
    bounds[1] = calendar[-1]
    trace = [{"session": row["execution_session"], "signal_session": row["session"],
              "rebalance": True, "policy_version": policy_descriptor(
                  "open_aligned_top20_1session")["policy_version"],
              "information": "PRIOR_SIGNAL_ONLY_NATIVE_SINGLE_SHIFT"}
             for row in audit.execution_schedule(calendar, bounds)]
    result = audit.trace_diagnostics(scores, labels, calendar, bounds, trace, 1, True)
    assert len(result["daily"]) == (len(calendar) - 1) * 3
    assert result["daily"][-1]["evaluated"] == 0


@pytest.mark.parametrize("horizon", [1, 5])
def test_low_drop_policy_uses_its_native_trace_version(horizon):
    args = inputs(horizon)
    baseline = audit.trace_diagnostics(*args, horizon, True)
    policy_id = f"open_aligned_top20_drop2_{horizon}session"
    for row in args[4]:
        row["policy_version"] = policy_descriptor(policy_id)["policy_version"]
    low_drop = audit.trace_diagnostics(*args, horizon, True, policy_id)
    assert low_drop == baseline


@pytest.mark.parametrize("change", ["cadence", "double_shift", "version", "order", "length"])
def test_corrupt_native_trace_refused(change):
    args = list(inputs())
    if change == "cadence":
        args[4][1]["rebalance"] = True
    elif change == "double_shift":
        args[4][0]["signal_session"] = args[2][1]
    elif change == "version":
        args[4][0]["policy_version"] = "0" * 64
    elif change == "order":
        args[4][0], args[4][1] = args[4][1], args[4][0]
    else:
        args[4].pop()
    with pytest.raises(ValueError):
        audit.trace_diagnostics(*args, 5, True)


@pytest.mark.parametrize("column", ["label_entry", "label_endpoint"])
def test_wrong_label_shift_refused(column):
    args = list(inputs())
    args[1].iloc[0, args[1].columns.get_loc(column)] = pd.Timestamp(args[2][0])
    with pytest.raises(ValueError, match="SHIFT"):
        audit.trace_diagnostics(*args, 5, True)


def test_partial_refusal_has_observed_daily_rows_and_null_full_period():
    args = list(inputs())
    args[4] = args[4][:7]
    result = audit.trace_diagnostics(*args, 5, False)
    assert len(result["daily"]) == 6
    assert result["full_period"] is None and result["monthly_blocks"] is None
    projection = audit.financial_projection({"state": "REJECTED", "metrics": None,
        "reason": "HELD_MARK_UNAVAILABLE", "execution_diagnostics": None}, None)
    assert projection["net_excess_cash"] is None and projection["net_excess_etf"] is None
    assert projection["original_metrics"] is None


def test_financial_baseline_uses_original_net_and_matches_capital_interval():
    slot = {"state": "COMPLETE_RESEARCH_ONLY", "initial_cash": 1000000,
            "sessions": 12, "last_execution_session": "2025-01-03",
            "metrics": {"total_return_net": -0.2}}
    benchmark = {**slot, "metrics": {"total_return_net": -0.1}}
    projected = audit.financial_projection(slot, benchmark)
    assert projected["net_excess_cash"] == -0.2
    assert projected["net_excess_etf"] == pytest.approx(-0.1)
    for field in ("initial_cash", "sessions", "last_execution_session"):
        corrupt = deepcopy(benchmark)
        corrupt[field] = "wrong"
        with pytest.raises(ValueError, match="BENCHMARK"):
            audit.financial_projection(slot, corrupt)


def sealed_fixture(tmp_path):
    root = tmp_path / "sealed"
    root.mkdir()
    scores, labels, calendar, bounds, trace = inputs()
    preparation = tmp_path / "preparation"
    preparation.mkdir()
    (preparation / "preparation.json").write_text(json.dumps({"calendar": calendar}))
    policy = "open_aligned_top20_5session"
    spec = {"label_id": "hfq_next_open_5session_v1", "dataset_id": "fixture",
            "preparation_root": str(preparation),
            "preparation_sha256": audit.sha(preparation / "preparation.json"),
            "portfolio_segments": ["test"], "segments": {"test": bounds}}
    (root / "spec.json").write_text(json.dumps(spec))
    scores.to_parquet(root / "scores.parquet")
    (root / "inputs").mkdir()
    labels.to_parquet(root / "inputs/eligibility-labels.parquet")
    portfolio = root / f"portfolios/test-{policy}"
    portfolio.mkdir(parents=True)
    (portfolio / "decisions.json").write_text(json.dumps({"decisions": trace}))
    body = {"run_id": "fixture", "execution_backend": "qlib_core",
        "live_trading_enabled": False, "spec_sha256": digest(spec),
        "portfolio_runs": [{"state": "COMPLETE_RESEARCH_ONLY", "segment": "test",
            "policy_id": policy, "metrics": {"total_return_net": -0.2}}],
        "market_benchmarks": {}, "files": {
            path.relative_to(root).as_posix(): {"sha256": audit.sha(path), "bytes": path.stat().st_size}
            for path in root.rglob("*") if path.is_file()}}
    (root / "result.json").write_text(json.dumps({**body, "result_sha256": digest(body)}))
    return root, audit.sha(root / "result.json")


def test_sealed_run_json_parquet_entry_and_input_pin_tampering(tmp_path):
    root, pin = sealed_fixture(tmp_path)
    result = audit.audit_run(root, pin)
    assert result["state"] == "SEALED_ARTIFACT_READONLY_DIAGNOSTIC_COMPLETE"
    assert result["new_fit_predict_portfolio_calls"] == 0
    with pytest.raises(ValueError, match="EXTERNAL_RESULT_PIN"):
        audit.audit_run(root, "0" * 64)
    with (root / "spec.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="ARTIFACT_PIN"):
        audit.audit_run(root, pin)


def test_cli_refuses_existing_output_and_writes_failure_receipt(tmp_path):
    root, pin = sealed_fixture(tmp_path)
    output = tmp_path / "output"
    command = [sys.executable, "-B", "-m", "scripts.audit_minimal_heads_20261114",
               "--run-root", str(root), "--result-sha256", pin, "--output", str(output)]
    assert subprocess.run(command, capture_output=True).returncode == 0
    assert subprocess.run(command, capture_output=True).returncode != 0
    command[-1] = str(tmp_path / "failure")
    command[command.index("--result-sha256") + 1] = "0" * 64
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert json.loads((tmp_path / "failure/failure.json").read_text())["state"] == "REJECTED_DIAGNOSTIC"


def test_import_does_not_load_qlib():
    process = subprocess.run([sys.executable, "-B", "-c",
        "from scripts import audit_minimal_heads_20261114; import sys; "
        "assert not any(name == 'qlib' or name.startswith('qlib.') for name in sys.modules)"],
        capture_output=True)
    assert process.returncode == 0, process.stderr.decode()
