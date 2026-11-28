"""Boundary counterexamples; only real Qlib runs constitute economic evidence."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_execution as old
from qtrade.research.qlib_core import execution_alignment as alignment
from qtrade.research.qlib_core import label_registry, processor_registry


@pytest.fixture
def prices():
    days = pd.bdate_range("2024-01-02", periods=15).strftime("%Y-%m-%d").tolist()
    frame = pd.DataFrame({"date": days, "hfq_open": np.arange(15, dtype=float)+100.123456789,
                          "candidate": True, "adjustment_valid": True})
    return frame, days


@pytest.mark.parametrize("horizon", [1, 5])
def test_label_starts_next_open_and_exits_after_h_complete_sessions(prices, horizon):
    frame, days = prices
    result = alignment.project_symbol(frame, days, horizon)
    assert result.iloc[0]["label"] == frame.iloc[horizon+1]["hfq_open"]/frame.iloc[1]["hfq_open"]-1
    assert result.iloc[0]["label_entry"] == pd.Timestamp(days[1])
    assert result.iloc[0]["label_endpoint"] == pd.Timestamp(days[horizon+1])
    assert result.iloc[-horizon-1:]["label"].isna().all()
    assert result.iloc[-horizon-1:]["label_endpoint"].isna().all()
    changed = frame.copy()
    changed.loc[0, "hfq_open"] *= 10
    assert alignment.project_symbol(changed, days, horizon).iloc[0]["label"] == result.iloc[0]["label"]


def test_gaps_do_not_compress_time_and_intermediate_is_not_filled(prices):
    frame, days = prices
    baseline = alignment.project_symbol(frame, days, 5)
    frame.loc[3, "hfq_open"] = np.nan
    assert alignment.project_symbol(frame, days, 5).iloc[0]["label"] == baseline.iloc[0]["label"]
    frame.loc[6, "hfq_open"] = np.nan
    missing = alignment.project_symbol(frame, days, 5)
    assert pd.isna(missing.iloc[0]["label"])
    assert missing.iloc[0]["label_endpoint"] == pd.Timestamp(days[6])
    with pytest.raises(ValueError, match="EXPLICIT_SOURCE_CALENDAR"):
        alignment.project_symbol(frame.drop(index=3), days, 5)


@pytest.mark.parametrize("offset", [1, 6])
@pytest.mark.parametrize("key,value", [("candidate", False), ("adjustment_valid", False),
    ("hfq_open", np.nan), ("hfq_open", np.inf), ("hfq_open", 0.0), ("hfq_open", -1.0)])
def test_entry_exit_missing_or_invalid_cannot_create_label(prices, offset, key, value):
    frame, days = prices
    frame.loc[offset, key] = value
    assert pd.isna(alignment.project_symbol(frame, days, 5).iloc[0]["label"])


@pytest.mark.parametrize("value", [True, 0, 2, 6, 1.0, "5"])
def test_closed_horizons(prices, value):
    with pytest.raises(ValueError, match="HORIZON"):
        alignment.project_symbol(*prices, value)


def test_new_horizon_has_extra_entry_day_purge_and_tail_still_scores(prices):
    frame, days = prices
    projected = alignment.project_symbol(frame, days, 5)
    index = pd.MultiIndex.from_product([pd.to_datetime(days), ["SH600000"]],
                                       names=["datetime", "instrument"])
    projected.index = index
    bundle = {"factors": pd.DataFrame({"signal": np.arange(15)}, index=index),
              "labels": projected["label"], "label_endpoints": projected["label_endpoint"],
              "score_eligible": pd.Series(True, index=index),
              "train_eligible": projected["label"].notna(),
              "learning_eligible": projected["label"].notna()}
    spec = {"factor_ids": ["signal"], "segments": {
        "train": [days[0], days[6]], "valid": [days[7], days[9]], "test": [days[10], days[-1]]}}
    views = old.prepare_views(bundle, spec)
    assert len(views["fit_frame"]) == 1  # t+6 matures, t+7 would cross train end
    assert len(views["score_index"]) == 15
    assert views["raw_labels"].tail(6).isna().all()


def test_only_matching_open_policy_is_admitted_and_old_specs_are_unchanged():
    original = {"policy_ids": ["topk_dropout"]}
    before = deepcopy(original)
    assert alignment.validate_selection(original) is None
    assert original == before and alignment.metadata(original) is None
    valid = {"label_id": "hfq_next_open_5session_v1",
             "policy_ids": ["open_aligned_top20_5session"],
             "costs": {"buy_cost_bps": 8, "sell_cost_bps": 13, "min_cost": 5}}
    alignment.validate_selection(valid)
    assert alignment.metadata(valid)["policies"][0]["hold_thresh"] == 5
    for changed in ({"policy_ids": ["open_aligned_top20_1session"]},
                    {"policy_ids": ["topk_dropout"]}, {"label_id": label_registry.FIVE},
                    {"policy_parameters": {"topk_dropout": {"hold_thresh": 2}}}):
        with pytest.raises(ValueError, match="ALIGNMENT_"):
            alignment.validate_selection({**valid, **changed})


@pytest.mark.parametrize("horizon", [1, 5])
def test_low_turnover_policy_changes_only_dropout_count_and_identity(horizon):
    baseline = alignment.policy_descriptor(f"open_aligned_top20_{horizon}session")
    retained = alignment.policy_descriptor(f"open_aligned_top20_drop2_{horizon}session")
    assert baseline["n_drop"] == 20 and retained["n_drop"] == 2
    assert baseline["policy_version"] != retained["policy_version"]
    changed = {key for key in baseline if baseline[key] != retained[key]}
    assert changed == {"id", "n_drop", "policy_version"}
    alignment.validate_selection({
        "label_id": f"hfq_next_open_{horizon}session_v1",
        "policy_ids": [baseline["id"], retained["id"]],
    })


@pytest.mark.parametrize("horizon", [1, 5])
def test_low_turnover_factory_passes_dropout_count_to_native_qlib(horizon, monkeypatch):
    from types import SimpleNamespace
    from qtrade.research import qlib_benchmark_strategies

    class NativeTopk:
        def __init__(self, **kwargs):
            self.settings = kwargs

    modules = {
        "qlib": SimpleNamespace(__version__="0.9.7"),
        "qlib.contrib.strategy.signal_strategy": SimpleNamespace(TopkDropoutStrategy=NativeTopk),
        "qlib.backtest.decision": SimpleNamespace(),
    }
    monkeypatch.setattr(alignment, "import_module", modules.__getitem__)
    monkeypatch.setattr(qlib_benchmark_strategies, "ordinal_signal", lambda scores: scores)
    strategy = alignment.build_strategy(f"open_aligned_top20_drop2_{horizon}session", {}, None, None, [])
    assert strategy.settings["n_drop"] == 2
    assert strategy.settings["topk"] == 20 and strategy.settings["hold_thresh"] == horizon
    assert strategy.settings["risk_degree"] == 0.8


def test_rank_recipe_is_explicit_and_retains_original_feature_normalizer():
    description = processor_registry.descriptor(processor_registry.RANK)
    assert description["normalizer"] == "ZScoreNorm"
    assert description["learn_processors"][-1] == {"class": "CSRankNorm", "fields_group": "label"}
    assert processor_registry.descriptor()["label_normalization"] is None
    assert processor_registry.descriptor(processor_registry.ROBUST)["label_normalization"] is None
    assert label_registry.descriptor()["expression"] == "HFQ_CLOSE(t+1)/HFQ_CLOSE(t)-1"
    assert label_registry.descriptor(label_registry.FIVE)["expression"] == "HFQ_CLOSE(t+5)/HFQ_CLOSE(t)-1"


def order(day, direction, amount, value, fee):
    return {"session": day, "instrument": "SH600000", "direction": direction,
            "deal_amount": amount, "trade_value": value, "fee": fee}


def test_actual_fifo_costs_minimum_and_terminal_censoring(prices):
    _, days = prices
    costs = {"buy_cost_bps": 8, "sell_cost_bps": 13, "min_cost": 5}
    rows = [order(days[0], 1, 100, 1000, 5), order(days[5], 0, 40, 400, 5)]
    audit = alignment.audit_path("open_aligned_top20_5session", days, rows, costs)
    assert audit["total_fees_cny"] == 10
    assert audit["minimum_realized_sessions"] == 5
    assert audit["fraction_closed_exactly_at_label_horizon"] == 1
    assert audit["terminal_right_censored_lots"][0]["normalized_quantity"] == 60
    bad = deepcopy(rows)
    bad[-1]["fee"] = 0.52
    with pytest.raises(ValueError, match="ACTUAL_FILL_FEE"):
        alignment.audit_path("open_aligned_top20_5session", days, bad, costs)
    bad = deepcopy(rows)
    bad[-1]["session"] = days[4]
    with pytest.raises(ValueError, match="OFF_CADENCE_ORDER"):
        alignment.audit_path("open_aligned_top20_5session", days, bad, costs)


def test_t_plus_one_no_same_day_round_trip(prices):
    _, days = prices
    rows = [order(days[0], 1, 100, 1000, 0), order(days[0], 0, 100, 1000, 0)]
    with pytest.raises(ValueError, match="BELOW_MINIMUM_HOLD_OR_T_PLUS_ONE"):
        alignment.audit_path("open_aligned_top20_1session", days, rows,
                             {"buy_cost_bps": 0, "sell_cost_bps": 0, "min_cost": 0})


def test_score_head_coverage_does_not_use_future_missing_labels():
    index = pd.MultiIndex.from_product([pd.to_datetime(["2024-01-02"]), ["A", "B", "C"]],
                                       names=["datetime", "instrument"])
    scores = pd.Series([3.0, 2.0, 1.0], index=index)
    views = {"raw_labels": pd.Series([np.nan, .1, -.1], index=index),
             "label_endpoints": pd.Series(pd.Timestamp("2024-01-04"), index=index)}
    spec = {"label_id": "hfq_next_open_1session_v1",
            "segments": {"train": ["2024-01-02", "2024-01-05"]}}
    row = alignment.signal_diagnostics(scores, views, spec)["segments"]["train"]["daily"][0]
    assert row["head_selected"] == 3 and row["head_evaluated"] == 2
    assert row["head_missing_or_unmature"] == 1
    assert row["head_mean_gross_label"] == 0


def test_native_rank_train_only_and_no_fit_restore_with_state(tmp_path):
    pytest.importorskip("qlib")
    index = pd.MultiIndex.from_product([pd.to_datetime(["2024-01-02", "2024-01-03", "2025-01-02"]),
                                        ["A", "B", "C"]], names=["datetime", "instrument"])
    bundle = {"factors": pd.DataFrame({"x": np.arange(9, dtype=float)}, index=index),
              "labels": pd.Series([-.1, .1, .1, .03, .02, .01, 100, -100, 0], index=index),
              "label_endpoints": pd.Series(pd.to_datetime(["2024-01-03"]*3+
                                                           ["2024-01-04"]*3+["2025-01-03"]*3), index=index),
              "score_eligible": pd.Series(True, index=index),
              "train_eligible": pd.Series(True, index=index),
              "learning_eligible": pd.Series(True, index=index)}
    spec = {"factor_ids": ["x"], "processor_recipe_id": processor_registry.RANK,
            "segments": {"train": ["2024-01-02", "2024-01-04"],
                         "valid": ["2025-01-02", "2025-01-03"],
                         "test": ["2026-01-01", "2026-01-02"]}}
    views = old.prepare_views(bundle, spec)
    inference, training, norm = processor_registry.native_datasets(views, spec)
    learned = training.prepare("train", col_set="label", data_key="learn")
    expected = (views["fit_frame"]["label"].groupby("datetime").rank(pct=True)-.5)*3.46
    np.testing.assert_array_equal(learned.to_numpy(), expected.to_numpy())
    assert norm.mean_train[0] == 2.5
    assert len(inference.prepare("valid", col_set="feature", data_key="infer")) == 3
    np.savez(tmp_path/"processor-state.npz", mean=norm.mean_train, scale=norm.std_train,
             ignore=norm.ignore)
    processor_registry.write_state_receipt(norm, tmp_path, spec, views["fit_index_sha256"])
    restored, _, _ = processor_registry.native_datasets(views, spec, tmp_path)
    pd.testing.assert_frame_equal(inference.prepare("train", col_set="feature", data_key="infer"),
                                  restored.prepare("train", col_set="feature", data_key="infer"))
