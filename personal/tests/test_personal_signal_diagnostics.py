"""Regression checks for causal fixed-prediction diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research.personal_signal_diagnostics import (
    HORIZONS, build_candidate_panel, daily_statistics, load_actual_sessions,
    file_pin, open_window_labels, run_diagnostics, summarize_statistics, validate_daily,
)


def example(names: int = 7):
    # Weekends must not shorten the requested common-session horizon.
    calendar = pd.bdate_range("2025-01-02", periods=30).strftime("%Y-%m-%d").tolist()
    codes = [f"SH{600000 + i}" for i in range(names)]
    rows = [{"date": day, "instrument": code, "hfq_open": 10 + step * (i + 1),
             "candidate": True, "adjustment_valid": True, "raw_valid": True,
             "score_eligible": True, "is_st": "0", "tradestatus": "1", "initial_listing": False}
            for step, day in enumerate(calendar) for i, code in enumerate(codes)]
    daily = pd.DataFrame(rows)
    index = pd.MultiIndex.from_product([pd.to_datetime(calendar[:3]), codes], names=["datetime", "instrument"])
    predictions = pd.DataFrame({"score": np.tile(np.arange(names, 0, -1), 3)}, index=index)
    sessions = [{"segment": "valid", "session": calendar[i + 1], "signal_session": calendar[i],
                 "evaluation_asof": calendar[-1], "halt_event_type": "VALUATION_RECONCILIATION_STOP",
                 "halt_phase": "BEFORE_EVENT", "risk_accepts_new": True, "rebalance": i == 0}
                for i in range(3)]
    raw_index = pd.MultiIndex.from_product([pd.to_datetime(calendar), codes], names=["datetime", "instrument"])
    raw = pd.DataFrame({"$open": 10., "$buy_block": 0., "$capacity": 1000.}, index=raw_index)
    return calendar, codes, daily, predictions, sessions, raw


def test_original_h5_function_and_float64_anchor_are_reused_exactly():
    from qtrade.research.qlib_core.execution_alignment import project_symbol
    calendar, codes, daily, *_ = example()
    grid = validate_daily(daily, calendar)
    calculated = open_window_labels(grid, calendar, calendar[0], codes, 5, calendar[-1])
    source = daily.loc[daily.instrument == codes[0]]
    expected = project_symbol(source, calendar, 5).iloc[0]
    assert calculated.loc[codes[0], "label"] == expected["label"]
    assert calculated.loc[codes[0], "label_endpoint"] == calendar[6]
    assert calculated.loc[codes[0], "label_entry"] == calendar[1]


@pytest.mark.parametrize("horizon", HORIZONS)
def test_horizon_counts_sessions_and_maturity(horizon):
    calendar, codes, daily, *_ = example()
    grid = validate_daily(daily, calendar)
    expected = (10 + horizon + 1) / 11 - 1
    label = open_window_labels(grid, calendar, calendar[0], codes, horizon, calendar[-1])
    assert label.loc[codes[0], "label"] == expected
    future = open_window_labels(grid, calendar, calendar[0], codes, horizon, calendar[horizon])
    assert future["label"].isna().all()
    assert set(future["missing_reason"]) == {"UNMATURED_AT_EVALUATION_ASOF"}


def test_calendar_tail_is_visible_and_not_filled():
    calendar, codes, daily, *_ = example()
    result = open_window_labels(validate_daily(daily, calendar), calendar, calendar[-2], codes, 5, calendar[-1])
    assert result["label"].isna().all()
    assert result["missing_reason"].eq("ENDPOINT_OUTSIDE_SOURCE_CALENDAR").all()


def test_suspended_entry_and_exit_missing_are_separate_reasons():
    calendar, codes, daily, *_ = example()
    daily.loc[(daily.date == calendar[1]) & (daily.instrument == codes[0]), "hfq_open"] = np.nan
    daily.loc[(daily.date == calendar[6]) & (daily.instrument == codes[1]), "candidate"] = False
    result = open_window_labels(validate_daily(daily, calendar), calendar, calendar[0], codes, 5, calendar[-1])
    assert result.loc[codes[0], "missing_reason"] == "ENTRY_MISSING_PRICE"
    assert result.loc[codes[1], "missing_reason"] == "EXIT_CANDIDATE_OR_ADJUSTMENT_INVALID"
    assert result.loc[codes[2], "missing_reason"] == "VALID"


def test_missing_intermediate_price_does_not_compress_calendar_or_invent_fill():
    calendar, codes, daily, *_ = example()
    daily.loc[(daily.date == calendar[3]) & (daily.instrument == codes[0]), "hfq_open"] = np.nan
    result = open_window_labels(validate_daily(daily, calendar), calendar, calendar[0], codes, 5, calendar[-1])
    assert result.loc[codes[0], "label"] == 16 / 11 - 1
    with pytest.raises(ValueError, match="EXPLICIT_COMMON_CALENDAR"):
        validate_daily(daily.iloc[1:], calendar)


def test_future_labels_never_change_membership_or_promote_sixth_rank():
    calendar, codes, daily, predictions, sessions, raw = example()
    baseline = build_candidate_panel(predictions, daily, calendar, sessions, raw)
    daily.loc[(daily.date == calendar[6]) & (daily.instrument == codes[0]), "hfq_open"] = np.nan
    changed = build_candidate_panel(predictions, daily, calendar, sessions, raw)
    assert baseline["instrument"].equals(changed["instrument"])
    assert baseline["prior_eligible"].equals(changed["prior_eligible"])
    stats, _ = daily_statistics(changed, sessions, minimum_pairs=2, top_ns=(5,))
    row = stats.loc[(stats.session == calendar[1]) & (stats.horizon_sessions == 5) & (stats.cohort == "SCORE_CANDIDATES")].iloc[0]
    assert row.head_selected == 5
    assert row.head_evaluated == 4
    assert row.rest_evaluated == 2


def test_known_future_arrival_rejected_and_unknown_preserved():
    calendar, _, daily, predictions, sessions, raw = example()
    panel = build_candidate_panel(predictions, daily, calendar, sessions, raw)
    assert set(panel.availability_status) == {"availability_unverified"}
    sessions[0].update(available_at=calendar[1] + "T16:00:00+08:00", decision_at=calendar[1] + "T09:25:00+08:00")
    with pytest.raises(ValueError, match="FUTURE_INFORMATION"):
        build_candidate_panel(predictions, daily, calendar, sessions, raw)


def test_same_day_close_signal_cannot_enter_same_day_open():
    calendar, _, daily, predictions, sessions, raw = example()
    sessions[0]["signal_session"] = calendar[1]
    with pytest.raises(ValueError, match="PRIOR_SESSION_SINGLE_SHIFT"):
        build_candidate_panel(predictions, daily, calendar, sessions, raw)


def test_proxy_does_not_mutate_score_cohort_and_risk_remains_separate():
    calendar, codes, daily, predictions, sessions, raw = example()
    raw.loc[(pd.Timestamp(calendar[1]), codes[0]), "$buy_block"] = 1
    raw.loc[(pd.Timestamp(calendar[1]), codes[1]), "$capacity"] = 99
    sessions[0]["risk_accepts_new"] = False
    panel = build_candidate_panel(predictions, daily, calendar, sessions, raw)
    first = panel.loc[panel.session == calendar[1]]
    assert len(first) == 7
    assert first.prior_eligible.sum() == 7
    assert first.realized_entry_buy_proxy.sum() == 5
    assert not first.actual_parent_new_risk_permitted.any()


def test_ties_and_topn_boundary_are_lexical_with_average_rank_ic():
    _, codes, daily, predictions, sessions, raw = example()
    predictions["score"] = 1.
    panel = build_candidate_panel(predictions, daily, example()[0], sessions, raw)
    stats, stable = daily_statistics(panel, sessions, minimum_pairs=2, top_ns=(5, 20))
    assert stats.rank_ic.isna().all()
    assert stats.rank_ic_status.eq("CONSTANT_RANKS").all()
    assert set(stats.loc[stats.top_n == 5].head_selected) == {5}
    assert set(stats.loc[stats.top_n == 20].head_selected) == {7}
    assert stable.iloc[0].head_entry_rate != stable.iloc[0].head_entry_rate  # first-session NaN
    assert stable.loc[stable.session == sessions[1]["session"], "head_entries"].eq(0).all()
    expected_head = panel.sort_values(["session", "score", "instrument"], ascending=[True, False, True]).iloc[:5]
    assert expected_head.instrument.tolist() == codes[:5]


def test_daily_equal_weights_are_distinct_from_pair_weights():
    rows = [dict(segment="valid", cohort="SCORE_CANDIDATES", horizon_sessions=5, top_n=5,
                 halt_phase="BEFORE_EVENT", rank_ic=ic, valid_pairs=pairs,
                 missing_or_unmature_pairs=0, head_minus_rest_mean_gross_label=spread,
                 head_evaluated=5, head_missing_or_unmature=0)
            for ic, pairs, spread in [(1., 100, .2), (-1., 10, -.1)]]
    summary = summarize_statistics(pd.DataFrame(rows)).iloc[0]
    assert summary.mean_daily_rank_ic == 0
    assert summary.pair_weighted_daily_rank_ic == 90 / 110
    assert summary.mean_daily_head_minus_rest_gross_label == .05


def test_stability_requires_adjacent_actual_sessions_including_empty_scores():
    calendar, _, daily, predictions, sessions, raw = example()
    predictions = predictions.drop(pd.Timestamp(calendar[1]), level="datetime")
    panel = build_candidate_panel(predictions, daily, calendar, sessions, raw)
    stats, stable = daily_statistics(panel, sessions, minimum_pairs=2)
    middle = stable.loc[stable.session == calendar[2]]
    assert middle.head_selected.eq(0).all()
    last = stable.loc[stable.session == calendar[3]]
    assert last.adjacent_common_names.eq(0).all()
    assert stats.loc[stats.session == calendar[2]].valid_pairs.eq(0).all()


def test_completed_close_prefix_ignores_later_incomplete_decisions(tmp_path: Path):
    calendar, _, _, _, sessions, _ = example()
    for segment in ("valid", "test"):
        path = tmp_path / segment
        path.mkdir()
        days = [row["session"] for row in sessions]
        (path / "completed-close-prefix.json").write_text(json.dumps({"native_completed_closes_only": True,
            "positions": [{"session": d} for d in days]}))
        decisions = [{**row, "session": d} for row, d in zip(sessions, days)]
        decisions.append({"session": calendar[4], "signal_session": calendar[3]})
        (path / "decisions.json").write_text(json.dumps({"decisions": decisions}))
        risk = [{"session": d, "stop_new": i > 0, "halted": False, "reason": None} for i, d in enumerate(days)]
        (path / "risk.json").write_text(json.dumps({"observations": risk}))
    actual, evidence = load_actual_sessions(tmp_path, tmp_path, calendar)
    assert len(actual) == 6
    assert evidence["valid"]["completed_sessions"] == 3
    assert actual[1]["halt_phase"] == "EVENT_OR_AFTER"


def test_frozen_files_to_outputs_integration_and_no_overwrite(tmp_path: Path):
    from qtrade.research.personal.contract import digest
    from qtrade.research.qlib_core.execution_alignment import project_symbol
    calendar, codes, daily, predictions, sessions, raw = example()
    parent, preparation = tmp_path / "parent", tmp_path / "preparation"
    parent.mkdir()
    (preparation / "raw-quotes").mkdir(parents=True)
    (preparation / "component-preparation").mkdir()
    daily.to_parquet(preparation / "daily-inputs.parquet", index=False)
    predictions.to_parquet(parent / "predictions.parquet")
    labels = []
    for code in codes:
        raw.xs(code, level="instrument").to_parquet(preparation / "raw-quotes" / f"{code}.parquet")
        values = project_symbol(daily.loc[daily.instrument == code], calendar, 5)[["label"]]
        values["instrument"] = code
        labels.append(values.reset_index().set_index(["datetime", "instrument"]))
    pd.concat(labels).sort_index().rename(columns={"label": "raw_label"}).to_parquet(
        preparation / "component-preparation" / "raw-labels.parquet")
    files = {p.relative_to(preparation).as_posix(): {"sha256": file_pin(p), "bytes": p.stat().st_size}
             for p in preparation.rglob("*") if p.is_file()}
    prep = {"calendar": calendar, "files": files}
    prep["market_preparation_id"] = digest(prep)
    (preparation / "market-preparation.json").write_text(json.dumps(prep))
    task = {"preparation_id": prep["market_preparation_id"], "feature_set_id": "native9", "model_id": "ridge",
            "model_runtime": {"configuration": {"label": "RAW_CLOSE_RETURN_FLOAT64"}}}
    (parent / "task.json").write_text(json.dumps(task))
    (parent / "result.json").write_text(json.dumps({**task, "task_id": digest(task), "model_fit_count": 1,
                                                  "prediction_rows": len(predictions)}))
    for segment in ("valid", "test"):
        path = parent / segment
        path.mkdir()
        decisions = [{**sessions[0], "segment": segment, "session": calendar[i + 1],
                      "signal_session": calendar[i]} for i in range(12)]
        (path / "decisions.json").write_text(json.dumps({"decisions": decisions}))
        (path / "completed-close-prefix.json").write_text(json.dumps({"native_completed_closes_only": True,
            "positions": [{"session": row["session"]} for row in decisions]}))
        (path / "risk.json").write_text(json.dumps({"observations": [{"session": row["session"],
            "stop_new": False, "halted": False, "reason": None} for row in decisions]}))
    arguments = dict(parent_root=parent, trace_root=parent, preparation_root=preparation,
                     output=tmp_path / "outputs", prediction_sha256=file_pin(parent / "predictions.parquet"), minimum_pairs=2)
    result = run_diagnostics(**arguments)
    assert result["model_fit_count_this_stage"] == 0
    assert result["prediction_rows"] == 21
    assert result["evaluated_candidate_rows"] == 42
    assert result["frozen_h5_mature_labels_compared"] == 42
    assert result["live_trading_enabled"] is False
    assert result["paper_enabled"] is False
    assert result["historical_pit_certified"] is False
    assert set(result["output_file_pins"]) == {"candidate-labels.parquet", "daily-ic-and-topn.csv",
        "adjacent-rank-stability.csv", "summary.csv", "session-clocks.json"}
    with pytest.raises(ValueError, match="FRESH_SEPARATE_OUTPUT"):
        run_diagnostics(**arguments)
    # A consistently repinned preparation with a wrong stored H5 target must
    # still fail the independent value comparison against the price projection.
    label_path = preparation / "component-preparation" / "raw-labels.parquet"
    corrupted = pd.read_parquet(label_path)
    corrupted.iloc[0, 0] += .1
    corrupted.to_parquet(label_path)
    prep["files"]["component-preparation/raw-labels.parquet"]["sha256"] = file_pin(label_path)
    prep["market_preparation_id"] = digest({k: v for k, v in prep.items() if k != "market_preparation_id"})
    task["preparation_id"] = prep["market_preparation_id"]
    (preparation / "market-preparation.json").write_text(json.dumps(prep))
    (parent / "task.json").write_text(json.dumps(task))
    (parent / "result.json").write_text(json.dumps({**task, "task_id": digest(task), "model_fit_count": 1,
                                                  "prediction_rows": len(predictions)}))
    arguments["output"] = tmp_path / "corrupt-outputs"
    with pytest.raises(ValueError, match="FROZEN_H5_LABEL_EQUIVALENCE"):
        run_diagnostics(**arguments)
    assert not arguments["output"].exists()
