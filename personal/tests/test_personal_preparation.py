"""Train-universe and causality integration with existing native Qlib processors."""

import numpy as np
import pandas as pd
import pytest

from qtrade.research.personal.preparation import native_datasets, prepare_personal_views


@pytest.fixture
def source():
    days = pd.bdate_range("2024-01-02", periods=40).strftime("%Y-%m-%d").tolist()
    codes = [f"SH60000{i}" for i in range(7)] + ["SZ300001", "SH688001"]
    index = pd.MultiIndex.from_product([pd.to_datetime(days), codes], names=["datetime", "instrument"]).sort_values()
    factors = pd.DataFrame({"feature_a": np.arange(len(index), dtype=float),
                            "feature_b": np.sin(np.arange(len(index), dtype=float))}, index=index)
    daily = pd.DataFrame([dict(date=day, instrument=code, hfq_open=float(10+i+offset), candidate=True,
        adjustment_valid=True, raw_valid=True, score_eligible=True, is_st="0", tradestatus="1", initial_listing=False)
        for i,code in enumerate(codes) for offset,day in enumerate(days)])
    return dict(factors=factors,daily=daily,calendar=days,
                segments={"train":[days[0],days[19]],"valid":[days[20],days[29]],"test":[days[30],days[-1]]},
                factor_ids=["feature_a","feature_b"],processor_recipe_id="zscore_train_v1")


def test_training_uses_full_mainboard_and_only_purged_train_labels(source):
    result = prepare_personal_views(**source)
    views, receipt = result["views"], result["receipt"]
    assert len(receipt["mainboard_instruments"]) == 7  # Portfolio max5 must not truncate training.
    assert receipt["fit_rows"] == 14*7 and receipt["score_rows"] == 40*7
    assert set(views["fit_frame"].index.get_level_values("instrument")) == set(receipt["mainboard_instruments"])
    assert views["frame"]["label"].loc[pd.IndexSlice[source["segments"]["valid"][0]:, :]].isna().all().all()
    assert receipt["personal_economic_admission"] is receipt["physical_preparation_admission"] is False


def test_future_missing_labels_never_change_current_score_grid(source):
    baseline = prepare_personal_views(**source)
    source["daily"].loc[(source["daily"]["date"]==source["calendar"][6]) &
                       (source["daily"]["instrument"]=="SH600000"),"hfq_open"] = np.nan
    missing = prepare_personal_views(**source)
    assert baseline["views"]["score_index"].equals(missing["views"]["score_index"])
    assert missing["receipt"]["fit_rows"] == baseline["receipt"]["fit_rows"]-2


def test_native_processor_fit_is_train_only_and_test_extremes_do_not_change_state(source):
    pytest.importorskip("qlib")
    baseline = prepare_personal_views(**source)
    _, training, norm = native_datasets(baseline)
    assert len(training.prepare("train",col_set=["feature","label"],data_key="learn")) == 98
    original_mean = norm.mean_train.copy()
    source["factors"].loc[pd.IndexSlice[source["segments"]["valid"][0]:,:],:] = 1e12
    changed = prepare_personal_views(**source)
    _, _, second = native_datasets(changed)
    np.testing.assert_array_equal(original_mean, second.mean_train)


@pytest.mark.parametrize("field",["fit_frame","raw_labels","label_endpoints"])
def test_prepared_view_mutation_cannot_enter_native_dataset(source,field):
    prepared = prepare_personal_views(**source)
    if field == "fit_frame": prepared["views"][field].iloc[0,0] += 1
    elif field == "raw_labels": prepared["views"][field].iloc[0] += 1
    else: prepared["views"][field].iloc[0] += pd.Timedelta(days=1)
    with pytest.raises(ValueError,match="VIEW_MUTATION"):
        native_datasets(prepared)


@pytest.mark.parametrize("case", ["missing_daily_row","reordered_factor_grid","numeric_qualifier"])
def test_ambiguous_source_grids_or_flags_fail_closed(source,case):
    if case == "missing_daily_row": source["daily"] = source["daily"].iloc[1:]
    if case == "reordered_factor_grid": source["factors"] = source["factors"].iloc[::-1]
    if case == "numeric_qualifier": source["daily"]["candidate"] = source["daily"]["candidate"].astype(int)
    with pytest.raises(ValueError): prepare_personal_views(**source)
