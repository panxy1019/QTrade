"""Causal masks, strict identity and native-only engineering integration checks."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_execution as execution
from qtrade.research.combinatorial_data import (
    _write_provider_calendars,
    _write_provider_symbol,
    legacy_factors,
    load_combinatorial_bundle,
    normalize_quotes,
    qlib_code,
)
from qtrade.research.combinatorial_native import (
    _plan_confirmed_halt_budget,
    _ValuationAudit,
    annual_performance,
    execution_schedule,
    run_market_benchmark,
    run_portfolio,
    run_portfolio_attempt,
)
from qtrade.research.data_versions import file_hash
from qtrade.research.factors import PriceFactorSpec
from qtrade.research.library_factors import library_definitions
from qtrade.research.workflow import digest


@pytest.fixture
def sample():
    days = pd.bdate_range("2024-01-02", periods=25).strftime("%Y-%m-%d").tolist()
    symbols = [f"SH600{i:03d}" for i in range(32)]
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(days[:-1]), symbols], names=["datetime", "instrument"]
    )
    random = np.random.default_rng(32)
    factors = pd.DataFrame(
        random.normal(size=(len(index), 9)), index=index, columns=execution.catalog()["factor_ids"]
    )
    labels = factors.iloc[:, 0].mul(0.002).rename("label")
    endpoints = pd.Series(np.repeat(pd.to_datetime(days[1:]), len(symbols)), index=index)
    score = pd.Series(True, index=index)
    train = pd.Series(index.get_level_values("datetime") <= pd.Timestamp(days[7]), index=index)
    spec = {
        "dataset_id": "new-dynamic-fixture",
        "factor_ids": list(factors.columns),
        "model_id": "ridge",
        "policy_ids": ["topk_dropout"],
        "segments": {
            name: [days[start], days[start + 7]]
            for name, start in (("train", 0), ("valid", 8), ("test", 16))
        },
        "portfolio_segments": ["valid", "test"],
        "costs": {"buy_cost_bps": 8, "sell_cost_bps": 13, "min_cost": 5},
        "model_mode": "FIT_NEW",
        "frozen_model_id": None,
        "dataset_contract_sha256": "a" * 64,
        "wiring_only": True,
    }
    bundle = {
        "factors": factors,
        "labels": labels,
        "label_endpoints": endpoints,
        "score_eligible": score,
        "train_eligible": train,
        "calendar": days,
        "instruments": symbols,
        "factor_refs": [],
    }
    return spec, bundle, days


def test_catalog_and_selection_preserve_order_without_alpha158(sample):
    spec, _, _ = sample
    spec["factor_ids"] = ["rsv20", "reversal5", "momentum20"]
    actual = execution.validate_selection(spec)
    assert actual["factor_ids"] == spec["factor_ids"]
    assert len(execution.catalog()["factor_ids"]) == 9
    assert len(execution.catalog()["model_ids"]) == 5
    assert len(execution.catalog()["policy_ids"]) == 7
    assert actual["costs"]["buy_cost_bps"] == 8.0


@pytest.mark.parametrize(
    "change,code",
    [
        ({"factor_ids": ["momentum20", "momentum20"]}, "FACTOR_IDS"),
        ({"factor_ids": ["Alpha158"]}, "FACTOR_IDS"),
        ({"model_mode": "REUSE_FROZEN", "frozen_model_id": None}, "FROZEN_MODEL_ID"),
        ({"unknown": "arbitrary-code"}, "SPEC_FIELDS"),
        ({"wiring_only": "true"}, "WIRING_FLAG"),
        ({"valuation_policy": "FILL_ANY_MISSING_PRICE"}, "VALUATION_POLICY"),
    ],
)
def test_closed_selection_rejects_ambiguous_or_executable_fields(sample, change, code):
    spec, _, _ = sample
    with pytest.raises(ValueError, match="COMBINATORIAL_" + code):
        execution.validate_selection({**spec, **change})


def test_train_endpoint_purge_and_training_qualification_are_separate(sample):
    spec, bundle, days = sample
    bundle["train_eligible"].iloc[0] = False
    views = execution.prepare_views(bundle, spec)
    assert len(views["frame"]) == 24 * 32
    assert len(views["fit_frame"]) == 7 * 32 - 1
    assert views["fit_frame"].index.get_level_values("datetime").max() == pd.Timestamp(days[6])
    assert bundle["factors"].index[0] in views["frame"].index
    assert bundle["factors"].index[0] not in views["fit_frame"].index


def test_selected_2022_training_window_is_independent_of_reference_2024_train_mask(sample):
    spec, bundle, _ = sample
    days = pd.bdate_range("2022-01-04", periods=25).strftime("%Y-%m-%d").tolist()
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(days[:-1]), bundle["instruments"]], names=["datetime", "instrument"]
    )
    for name in ("factors", "labels", "label_endpoints", "score_eligible", "train_eligible"):
        bundle[name].index = index
    bundle["label_endpoints"] = pd.Series(
        np.repeat(pd.to_datetime(days[1:]), len(bundle["instruments"])), index=index
    )
    bundle["reference_train_eligible"] = pd.Series(False, index=index)
    bundle["train_eligible"] = pd.Series(False, index=index)
    bundle["learning_eligible"] = bundle["score_eligible"] & bundle["labels"].notna()
    spec["segments"] = {
        name: [days[start], days[start + 7]]
        for name, start in (("train", 0), ("valid", 8), ("test", 16))
    }
    views = execution.prepare_views(bundle, spec)
    assert len(views["fit_frame"]) == 7 * 32
    dates = views["fit_frame"].index.get_level_values("datetime")
    assert dates.min() == pd.Timestamp(days[0])
    assert dates.max() == pd.Timestamp(days[6])
    assert all(day.year == 2022 for day in dates)


def test_prediction_grid_does_not_depend_on_missing_or_mutated_future_labels(sample):
    spec, bundle, days = sample
    before = execution.prepare_views(bundle, spec)
    test = bundle["labels"].index.get_level_values("datetime") >= pd.Timestamp(days[16])
    bundle["labels"].loc[test] = np.nan
    bundle["label_endpoints"].loc[test] = pd.NaT
    after = execution.prepare_views(bundle, spec)
    assert after["score_index"].equals(before["score_index"])
    pd.testing.assert_frame_equal(after["fit_frame"], before["fit_frame"])
    assert after["score_index"][-1] == bundle["labels"].index[-1]


def test_sparse_dynamic_grid_is_accepted_but_unaligned_or_train_only_rows_reject(sample):
    spec, bundle, _ = sample
    removed = bundle["factors"].index[4]
    for key in ("factors", "labels", "label_endpoints", "score_eligible", "train_eligible"):
        bundle[key] = bundle[key].drop(index=removed)
    assert len(execution.prepare_views(bundle, spec)["score_index"]) == 24 * 32 - 1
    bundle["score_eligible"].iloc[0] = False
    with pytest.raises(ValueError, match="ELIGIBILITY_MASKS"):
        execution.prepare_views(bundle, spec)


def test_missing_factor_values_keep_causal_row_for_train_fitted_imputation(sample):
    spec, bundle, _ = sample
    bundle["factors"].iloc[-1, -1] = np.nan
    views = execution.prepare_views(bundle, spec)
    assert views["score_index"][-1] == bundle["factors"].index[-1]
    assert pd.isna(views["frame"]["feature"].iloc[-1, -1])
    bundle["factors"].iloc[-1, -1] = np.inf
    with pytest.raises(ValueError, match="FINITE_CAUSAL_FEATURES"):
        execution.prepare_views(bundle, spec)


def test_raw_ic_uses_label_endpoints_and_preserves_train_valid_when_test_changes(sample):
    spec, bundle, days = sample
    scores = bundle["factors"].iloc[:, 0].rename("score")
    before = execution.diagnostics(scores, bundle["labels"], bundle["label_endpoints"], spec)
    assert before["valid"]["days"][-1]["valid_pairs"] == 0
    assert before["valid"]["ic"] == pytest.approx(1)
    assert len(before["valid"]["days"][0]["label_return_quintiles"]) == 5
    scores.loc[slice(days[16], None)] *= -100
    bundle["labels"].loc[slice(days[16], None)] = np.nan
    after = execution.diagnostics(scores, bundle["labels"], bundle["label_endpoints"], spec)
    assert before["train"] == after["train"]
    assert before["valid"] == after["valid"]


def _daily(days):
    close = np.arange(len(days), dtype=float) + 10
    return pd.DataFrame(
        {
            "date": days,
            "instrument": "sh.600000",
            "close": close,
            "hfq_close": close * 2,
            "hfq_open": close * 2,
            "hfq_high": close * 2 + 0.1,
            "hfq_low": close * 2 - 0.1,
            "volume": 100000.0,
            "amount": close * 100000,
            "adjustment_valid": True,
            "buy_eligible": True,
            "sell_eligible": True,
        }
    )


def test_normalization_preserves_cash_shares_and_causal_previous_volume():
    days = pd.bdate_range("2024-01-02", periods=4).strftime("%Y-%m-%d").tolist()
    daily = _daily(days)
    quotes = normalize_quotes(daily, days)
    assert qlib_code("sh.600000") == "SH600000"
    assert quotes.iloc[0]["$close"] == 1
    assert quotes.iloc[0]["$capacity"] == 0
    assert quotes.iloc[1]["$capacity"] * quotes.iloc[1]["$factor"] == pytest.approx(1000)
    assert (quotes["$close"] * quotes["$volume"]).to_numpy() == pytest.approx(
        (daily["close"] * daily["volume"]).to_numpy(), rel=2e-7
    )
    changed = daily.copy()
    changed.loc[1, "volume"] *= 50
    changed_quotes = normalize_quotes(changed, days)
    assert changed_quotes.iloc[1]["$capacity"] == quotes.iloc[1]["$capacity"]
    assert changed_quotes.iloc[2]["$capacity"] == pytest.approx(quotes.iloc[2]["$capacity"] * 50)


def test_absent_prices_remain_absent_and_cannot_get_capacity_or_orders():
    days = pd.bdate_range("2024-01-02", periods=4).strftime("%Y-%m-%d").tolist()
    daily = _daily(days)
    daily.loc[1, ["adjustment_valid", "buy_eligible", "sell_eligible"]] = False
    quotes = normalize_quotes(daily, days)
    assert pd.isna(quotes.iloc[1]["$close"])
    assert quotes.iloc[1]["$buy_block"] == quotes.iloc[1]["$sell_block"] == 1
    assert quotes.iloc[1]["$capacity"] == quotes.iloc[2]["$capacity"] == 0


def test_legacy_three_factors_reuse_exact_original_decimal_scorers():
    days = pd.bdate_range("2023-01-02", periods=65).strftime("%Y-%m-%d").tolist()
    rows = _daily(days)
    definitions = list(library_definitions(source_revision="a" * 40)[:3])
    actual = legacy_factors(rows, days, definitions, days[-2:])
    closes = tuple(Decimal(str(value)) for value in rows["hfq_close"])
    for definition in definitions:
        params = definition["parameters"]
        expected = PriceFactorSpec(params["name"], params["lookback"]).value(closes)
        assert actual.loc[pd.Timestamp(days[-1]), definition["alias"]] == float(expected)


def test_schedule_uses_actual_calendar_and_keeps_next_day_outside_segment():
    calendar = ["2024-02-08", "2024-02-19", "2024-02-20", "2024-02-21"]
    result = execution_schedule(calendar, calendar[:2])
    assert result == [
        {"session": calendar[0], "execution_session": calendar[1]},
        {"session": calendar[1], "execution_session": calendar[2]},
    ]


@pytest.mark.parametrize(
    "observed,boundaries",
    [
        (["2024-01-04", "2024-01-05"], ["2024-01-08"]),
        (["2024-02-07", "2024-02-08"], ["2024-02-19"]),
    ],
)
def test_native_calendar_boundaries_do_not_create_observed_or_executable_sessions(
    tmp_path, observed, boundaries
):
    provider = tmp_path / "provider"
    _write_provider_calendars(provider, observed, boundaries)
    assert (provider / "calendars/day.txt").read_text().splitlines() == observed
    assert (provider / "calendars/day_future.txt").read_text().splitlines() == observed + boundaries
    assert execution_schedule(observed, observed) == [
        {"session": observed[0], "execution_session": observed[1]}
    ]


@pytest.mark.skipif(
    importlib.util.find_spec("qlib") is None, reason="Native Qlib 0.9.7 unavailable"
)
@pytest.mark.parametrize(
    "observed,boundaries",
    [
        (["2024-01-04", "2024-01-05"], ["2024-01-08"]),
        (["2024-02-07", "2024-02-08"], ["2024-02-19"]),
    ],
)
def test_real_native_calendar_closes_final_observed_step_across_weekend_or_holiday(
    tmp_path, observed, boundaries
):
    import qlib
    from qlib.backtest.utils import TradeCalendarManager
    from qlib.data import D

    provider = tmp_path / "provider"
    _write_provider_calendars(provider, observed, boundaries)
    qlib.init(provider_uri=str(provider), region="cn", kernels=1)
    calendar = TradeCalendarManager(freq="day", start_time=observed[0], end_time=observed[-1])
    assert calendar.trade_len == len(observed)
    start, end = calendar.get_step_time(len(observed) - 1)
    assert start == pd.Timestamp(observed[-1])
    assert end == pd.Timestamp(boundaries[0]) - pd.Timedelta(seconds=1)
    assert D.calendar().tolist() == pd.to_datetime(observed).tolist()


def test_annual_performance_splits_real_report_without_resetting_any_account():
    report = pd.DataFrame(
        {"return": [0.1, -0.1, 0.2], "cost": [0.001, 0.001, 0.002], "turnover": [0.4, 0.2, 0.3]},
        index=pd.to_datetime(["2024-12-30", "2024-12-31", "2025-01-02"]),
    )
    result = annual_performance(report)
    assert [row["year"] for row in result] == [2024, 2025]
    assert result[0]["total_return_net"] == pytest.approx(1.099 * 0.899 - 1)


def test_frozen_identity_and_artifacts_reject_reordering_and_tampering(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    np.savez(model / "model-state.npz", coefficients=np.ones(3), intercept=0.0)
    identity = {"factor_ids": ["rsv20", "momentum20", "lowvol20"]}
    body = {
        "schema_version": execution.MODEL_SCHEMA,
        "identity": identity,
        "files": execution._inventory(model, {"frozen.json"}),
    }
    frozen = {**body, "model_id": digest(body)}
    execution._write(model / "frozen.json", frozen)
    assert execution._verify_frozen(model, identity, frozen["model_id"]) == frozen
    with pytest.raises(ValueError, match="FROZEN_IDENTITY"):
        execution._verify_frozen(model, {"factor_ids": list(reversed(identity["factor_ids"]))})
    with (model / "model-state.npz").open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="FROZEN_PHYSICAL_BYTES"):
        execution._verify_frozen(model, identity)


def test_formal_run_requires_independent_acceptance_before_data_or_native_access(
    sample, tmp_path, monkeypatch
):
    spec, _, _ = sample
    dataset = tmp_path / "data"
    dataset.mkdir()
    execution._write(dataset / "contract.json", {"fixture": True})
    spec.update(wiring_only=False, dataset_contract_sha256=file_hash(dataset / "contract.json"))
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    output = tmp_path / "attempt"
    with pytest.raises(ValueError, match="INDEPENDENT_ACCEPTANCE_REQUIRED"):
        execution.execute_job(dataset, spec, output, "a" * 40)
    failed = json.loads((output / "failure.json").read_bytes())
    assert failed["metrics"] is failed["accepted_nav"] is None
    assert failed["automatic_retry"] is False
    assert not (output / "result.json").exists()


def test_new_resource_policy_has_no_inherited_cap_and_honors_explicit_operator_budget(monkeypatch):
    from time import monotonic

    for name in ("MAX_SECONDS", "MAX_RSS_BYTES", "MAX_OUTPUT_BYTES"):
        monkeypatch.delenv("QTRADE_COMBINATORIAL_" + name, raising=False)
    policy = execution.resource_policy()
    assert policy["max_seconds"] is policy["max_rss_bytes"] is policy["max_output_bytes"] is None
    execution._guard(monotonic() - 100000)
    monkeypatch.setenv("QTRADE_COMBINATORIAL_MAX_SECONDS", "1")
    with pytest.raises(ValueError, match="TIME_BUDGET"):
        execution._guard(monotonic() - 2)
    monkeypatch.setenv("QTRADE_COMBINATORIAL_MAX_SECONDS", "invalid")
    with pytest.raises(ValueError, match="OPERATOR_BUDGET"):
        execution.resource_policy()


def test_numeric_context_is_fixed_before_import_and_cannot_be_changed_after_import():
    command = """
import json, os
from qtrade.research_startup import configure_numeric_startup
configure_numeric_startup()
from qtrade.research import combinatorial_execution as execution
assert execution._numeric_environment() == {name: '2' for name in execution.NUMERIC_ENV}
import numpy
try:
    configure_numeric_startup()
except ValueError as error:
    assert str(error) == 'COMBINATORIAL_NUMERIC_STARTUP_BEFORE_IMPORT'
else:
    raise AssertionError('late environment mutation must be rejected')
print(json.dumps(execution._numeric_environment(), sort_keys=True))
"""
    env = {**os.environ, **dict.fromkeys(execution.NUMERIC_ENV, "97")}
    result = subprocess.run(
        [sys.executable, "-B", "-c", command], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == dict.fromkeys(execution.NUMERIC_ENV, "2")


def test_portfolio_matrix_retains_rejections_and_refuses_missing_or_invented_metrics(sample):
    spec, _, _ = sample
    spec["policy_ids"] = ["topk_dropout", "equal_20session"]
    rows = [
        {"segment": segment, "policy_id": policy, "state": "COMPLETE_RESEARCH_ONLY", "metrics": {}}
        for segment in spec["portfolio_segments"]
        for policy in spec["policy_ids"]
    ]
    rows[0].update(state="REJECTED", metrics=None, accepted_nav=None)
    assert execution._portfolio_result_state(rows, spec) == "COMPLETE_WITH_REJECTIONS"
    with pytest.raises(ValueError, match="MATRIX_COVERAGE"):
        execution._portfolio_result_state(rows[1:], spec)
    rows[0]["metrics"] = {"total_return_net": 0}
    with pytest.raises(ValueError, match="OUTCOME_METRICS"):
        execution._portfolio_result_state(rows, spec)


def test_portfolio_isolation_does_not_turn_programming_failures_into_data_rejections(
    tmp_path, monkeypatch
):
    from qtrade.research import combinatorial_native

    def broken(*args, **kwargs):
        raise RuntimeError("ENGINE_BUG_MUST_PROPAGATE")

    monkeypatch.setattr(combinatorial_native, "run_portfolio", broken)
    with pytest.raises(RuntimeError, match="ENGINE_BUG_MUST_PROPAGATE"):
        run_portfolio_attempt({}, {}, None, "test", "topk_dropout", tmp_path / "attempt")
    assert not (tmp_path / "attempt").exists()


def test_confirmed_halt_cannot_adopt_an_unverified_initial_position_price():
    from qtrade.research.factor_strategy_backtest import HeldMarkUnavailable

    calendar = ["2024-01-04", "2024-01-05"]
    daily = _daily(calendar)
    daily.loc[1, ["adjustment_valid", "buy_eligible", "sell_eligible"]] = False
    quotes = normalize_quotes(daily, calendar)
    quotes["instrument"] = "SH600000"
    quotes = quotes.reset_index().set_index(["instrument", "datetime"])
    controls = pd.DataFrame(
        {"candidate": True, "list_state": "LISTED", "tradestatus": "0"}, index=quotes.index
    )

    class UnverifiedInitialPosition:
        def get_stock_list(self):
            return ["SH600000"]

        def get_stock_amount(self, code):
            return 100.0

        def get_stock_price(self, code):
            return 1.0

        def get_cash(self):
            return 1000.0

    audit = _ValuationAudit(
        {"calendar": calendar, "valuation_controls": controls},
        quotes, "CONFIRMED_SUSPENSION_LAST_MARK",
    )
    with pytest.raises(HeldMarkUnavailable):
        audit.mark(UnverifiedInitialPosition(), pd.Timestamp(calendar[-1]))
    assert audit.snapshots == {}


def test_confirmed_halt_budget_reserves_existing_value_without_funding_blocked_sales():
    plan = _plan_confirmed_halt_budget(
        holdings={"HALT": 40.0, "LIQUID": 40.0}, cash=20.0,
        ages={"HALT": 10, "LIQUID": 10}, weights={"LIQUID": 1.0},
        closes={"HALT": 1.0, "LIQUID": 1.0}, halt_locked={"HALT"},
    )
    assert plan["targets"] == {"HALT": 40.0, "LIQUID": 40.0}
    assert plan["halt_locked"] == ["HALT"] and plan["underage_locked"] == []
    assert plan["holding_ages"] == {"HALT": 10, "LIQUID": 10}
    assert plan["halt_locked_market_value_cny"] == plan["fixed_market_value_cny"] == 40.0
    assert plan["free_risky_budget_cny"] == 40.0
    assert plan["target_gross_after_age_locks"] == 0.8
    assert plan["unavoidable_target_gross_excess"] == 0.0


@pytest.mark.parametrize("halt,young,cash", [(90.0, 0.0, 10.0), (40.0, 45.0, 15.0)])
def test_confirmed_halt_fixed_budget_excess_never_funds_new_risk(halt, young, cash):
    holdings = {"HALT": halt, **({"YOUNG": young} if young else {})}
    ages = {"HALT": 10, **({"YOUNG": 1} if young else {})}
    plan = _plan_confirmed_halt_budget(
        holdings=holdings, cash=cash, ages=ages, weights={"NEW": 1.0},
        closes=dict.fromkeys({*holdings, "NEW"}, 1.0), halt_locked={"HALT"},
    )
    assert plan["targets"] == {**holdings, "NEW": 0.0}
    assert plan["underage_locked"] == (["YOUNG"] if young else [])
    assert plan["holding_ages"] == ages
    assert plan["free_risky_budget_cny"] == 0.0
    assert plan["target_gross_after_age_locks"] == pytest.approx((halt + young) / 100)
    assert plan["unavoidable_target_gross_excess"] == pytest.approx((halt + young) / 100 - 0.8)


def test_halt_budget_converges_secondary_underage_locks_with_actual_ages():
    ages = {"HALT": 7, "A": 1, "B": 1, "C": 5}
    plan = _plan_confirmed_halt_budget(
        holdings={"HALT": 200.0, "A": 300.0, "B": 250.0, "C": 150.0}, cash=100.0,
        ages=ages, weights={"A": 0.5, "B": 0.35, "C": 0.15},
        closes=dict.fromkeys(ages, 1.0), halt_locked={"HALT"},
    )
    # Reserving the halt first makes B underage; reserving B then makes A
    # underage. Both retain actual shares, leaving only C's free target.
    assert plan["targets"] == pytest.approx({"HALT": 200, "A": 300, "B": 250, "C": 50})
    assert plan["underage_locked"] == ["A", "B"] and plan["halt_locked"] == ["HALT"]
    assert plan["holding_ages"] == ages == {"HALT": 7, "A": 1, "B": 1, "C": 5}
    assert plan["fixed_market_value_cny"] == 750
    assert plan["free_risky_budget_cny"] == 50
    assert plan["target_gross_after_age_locks"] == pytest.approx(0.8)
    assert plan["unavoidable_target_gross_excess"] == pytest.approx(0.0)


def test_no_halt_budget_preserves_original_plan():
    from qtrade.research.qlib_benchmark_strategies import plan_amounts

    inputs = dict(
        holdings={"YOUNG": 40.0, "OLD": 10.0}, cash=50.0,
        ages={"YOUNG": 1, "OLD": 8}, weights={"NEW": 1.0},
        closes={"YOUNG": 1.0, "OLD": 1.0, "NEW": 1.0},
    )
    expected = plan_amounts(**inputs)
    actual = _plan_confirmed_halt_budget(**inputs, halt_locked=set())
    assert {key: actual[key] for key in expected} == expected
    assert actual["halt_locked"] == [] and actual["holding_ages"] == inputs["ages"]


def test_resumed_holding_uses_actual_signal_close_and_releases_halt_budget():
    days = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08"])
    index = pd.MultiIndex.from_product([["HALT", "LIQUID"], days], names=["instrument", "datetime"])
    quotes = pd.DataFrame({"$close": 1.0, "$buy_block": 0.0,
                           "$sell_block": 0.0, "$capacity": 1000.0}, index=index)
    quotes.loc[("HALT", days[1]), ["$close", "$buy_block", "$sell_block", "$capacity"]] = [
        np.nan, 1.0, 1.0, 0.0,
    ]
    quotes.loc[("HALT", days[2]), "$close"] = 2.0
    controls = pd.DataFrame({"candidate": True, "list_state": "LISTED", "tradestatus": "1"},
                            index=index)
    controls.loc[("HALT", days[1]), "tradestatus"] = "0"
    audit = _ValuationAudit(
        {"calendar": days.strftime("%Y-%m-%d").tolist(), "valuation_controls": controls},
        quotes, "CONFIRMED_SUSPENSION_LAST_MARK",
    )

    class Position:
        def get_stock_list(self):
            return ["HALT", "LIQUID"]

        def get_stock_amount(self, code):
            return 40.0

        def get_stock_price(self, code):
            return 1.0

        def get_cash(self):
            return 20.0

    position = Position()
    audit.mark(position, days[0])
    halted_prices, stale = audit.planning_marks(position, days[1], {"HALT", "LIQUID"})
    assert halted_prices["HALT"] == 1.0 and len(stale) == 1
    resumed_prices, stale = audit.planning_marks(position, days[2], {"HALT", "LIQUID"})
    assert resumed_prices["HALT"] == 2.0 and stale == []
    plan = _plan_confirmed_halt_budget(
        holdings={"HALT": 40.0, "LIQUID": 40.0}, cash=20.0,
        ages={"HALT": 10, "LIQUID": 10}, weights={"LIQUID": 1.0},
        closes=resumed_prices, halt_locked={row["instrument"] for row in stale},
    )
    assert plan["prior_nav"] == 140.0
    assert plan["targets"] == {"HALT": 0.0, "LIQUID": 112.0}
    assert plan["halt_locked"] == []
    assert pd.isna(quotes.loc[("HALT", days[1]), "$close"])


@pytest.mark.parametrize("module", ["run_combinatorial_research", "run_general_research"])
def test_cli_and_worker_fix_numeric_context_before_transitive_imports(module):
    command = f"""
import json, runpy, sys
sys.argv = ['{module}', '--help']
try:
    runpy.run_module('scripts.{module}', run_name='__main__')
except SystemExit as error:
    assert error.code == 0
from qtrade.research.combinatorial_execution import _numeric_environment
print(json.dumps(_numeric_environment(), sort_keys=True))
"""
    env = {**os.environ, **dict.fromkeys(execution.NUMERIC_ENV, "97")}
    result = subprocess.run(
        [sys.executable, "-B", "-c", command], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == dict.fromkeys(execution.NUMERIC_ENV, "2")


@pytest.mark.skipif(
    importlib.util.find_spec("qlib") is None, reason="Native Qlib 0.9.7 unavailable"
)
@pytest.mark.parametrize("algorithm", ["ridge", "lightgbm"])
@pytest.mark.parametrize("fit_error", [False, True])
def test_real_native_fit_closes_recorder_before_reinit_and_uses_only_purged_rows(
    sample, tmp_path, monkeypatch, algorithm, fit_error
):
    spec, bundle, _ = sample
    import qlib
    from qlib.workflow import R

    spec["model_id"] = algorithm
    qlib.init(
        region="cn", kernels=1, expression_cache=None, dataset_cache=None,
        exp_manager={"class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
                     "kwargs": {"uri": str(tmp_path / "tracking"),
                                "default_exp_name": "native-recorder-fixture"}},
    )
    bundle["train_eligible"].iloc[0] = False
    bundle["factors"].iloc[0, 0] = 1_000_000
    views = execution.prepare_views(bundle, spec)
    inference, training, norm = execution.native_datasets(views, spec)
    assert norm.mean_train[0] == pytest.approx(views["fit_frame"]["feature"].iloc[:, 0].mean())
    history = {}
    if fit_error:
        def broken_fit(*args, **kwargs):
            raise RuntimeError("FIT_ERROR_MUST_CLOSE_RECORDER")

        monkeypatch.setattr(execution.library_models, "_fit", broken_fit)
        with pytest.raises(RuntimeError, match="FIT_ERROR_MUST_CLOSE_RECORDER"):
            execution._fit_new_model(training, spec, history, "native-recorder-fixture")
        assert R.exp_manager.active_experiment is None
        qlib.init(region="cn", kernels=1, expression_cache=None, dataset_cache=None)
        return
    model = execution._fit_new_model(training, spec, history, "native-recorder-fixture")
    assert R.exp_manager.active_experiment is None
    # This reinitialization raised RecorderInitializationError after native LGB
    # fit implicitly activated R outside an explicit recorder context.
    qlib.init(region="cn", kernels=1, expression_cache=None, dataset_cache=None)
    scores = execution.library_models._predict(model, inference)
    if algorithm == "ridge":
        assert len(model.coef_) == 9
    else:
        assert model.model.num_feature() == 9
        assert len(history["train"]["l2"]) == 100
    assert scores.index.equals(views["score_index"])
    assert np.isfinite(scores).all()


@pytest.mark.skipif(
    importlib.util.find_spec("qlib") is None, reason="Native Qlib 0.9.7 unavailable"
)
def test_real_native_materialization_keeps_named_stock_and_etf_quote_subsets(
    sample, tmp_path, monkeypatch
):
    """Synthetic data adapter fixture exercising the actual pandas/Qlib path."""
    from qtrade.research import dynamic_pool

    spec, _, _ = sample
    calendar = pd.bdate_range(end="2026-10-29", periods=86).strftime("%Y-%m-%d").tolist()
    spec["segments"] = {
        name: [calendar[start], calendar[start + 7]]
        for name, start in (("train", 61), ("valid", 69), ("test", 77))
    }
    daily = _daily(calendar)
    daily["label"] = daily["hfq_close"].shift(-1) / daily["hfq_close"] - 1
    daily["label_endpoint"] = pd.Series(calendar).shift(-1)
    daily["score_eligible"] = daily["train_eligible"] = True
    daily["candidate"], daily["list_state"], daily["tradestatus"], daily["is_st"] = (
        True, "LISTED", "1", "0"
    )
    monkeypatch.setattr(
        dynamic_pool,
        "load_general_dataset",
        lambda _: {
            "dataset_id": spec["dataset_id"],
            "contract_sha256": spec["dataset_contract_sha256"],
            "manifest_sha256": "b" * 64,
            "sessions": calendar,
            "instruments": ["sh.600000"],
        },
    )
    monkeypatch.setattr(dynamic_pool, "load_daily", lambda _root, _batch: daily.copy())
    dataset = tmp_path / "synthetic-dataset"
    benchmark = dataset / "benchmark/sh.510300.parquet"
    benchmark.parent.mkdir(parents=True)
    daily.assign(instrument="sh.510300").to_parquet(benchmark)
    bundle = load_combinatorial_bundle(dataset, spec, tmp_path / "inputs", "a" * 40)
    for key in ("quotes", "raw_closes"):
        assert bundle[key].index.names == ["datetime", "instrument"]
        assert bundle["market_benchmark"][key].index.names == ["datetime", "instrument"]
    assert bundle["quotes"].index.get_level_values("datetime").max() == pd.Timestamp(calendar[-1])
    assert bundle["calendar"] == calendar
    assert bundle["factors"].columns.tolist() == spec["factor_ids"]


@pytest.mark.skipif(
    importlib.util.find_spec("qlib") is None, reason="Native Qlib 0.9.7 unavailable"
)
@pytest.mark.parametrize(
    "policy",
    execution.catalog()["policy_ids"]
    + ["market_buy_and_hold", "market_buy_and_hold_missing_mark"],
)
def test_real_native_policy_chain_uses_one_continuous_account_and_dynamic_execution_controls(
    sample, tmp_path, policy
):
    """Synthetic engineering fixture, explicitly not actual-market research evidence."""
    spec, bundle, days = sample
    missing_held_mark = policy == "market_buy_and_hold_missing_mark"
    if missing_held_mark:
        policy = "market_buy_and_hold"
    if policy == "market_buy_and_hold":
        bundle["instruments"] = bundle["instruments"][1:2]
    history = pd.bdate_range(end=pd.Timestamp(days[0]) - pd.Timedelta(days=1), periods=61)
    calendar = history.strftime("%Y-%m-%d").tolist() + days
    provider = tmp_path / "provider"
    boundaries = pd.bdate_range(start=pd.Timestamp(calendar[-1]) + pd.Timedelta(days=1), periods=3)
    _write_provider_calendars(provider, calendar, boundaries.strftime("%Y-%m-%d").tolist())
    (provider / "instruments").mkdir()
    (provider / "instruments/all.txt").write_text(
        "\n".join(f"{code}\t{calendar[0]}\t{calendar[-1]}" for code in bundle["instruments"]) + "\n"
    )
    quote_parts = []
    for code in bundle["instruments"]:
        daily = _daily(calendar)
        # This code may produce scores but is forbidden to buy on every execution day.
        if policy == "market_buy_and_hold":
            daily["volume"] = 20000000.0
            daily["amount"] = daily["close"] * daily["volume"]
            if missing_held_mark:
                daily.loc[
                    daily["date"] == days[-3],
                    ["adjustment_valid", "buy_eligible", "sell_eligible"],
                ] = False
        elif code == bundle["instruments"][0]:
            daily["buy_eligible"] = False
        quotes = normalize_quotes(daily, calendar)
        _write_provider_symbol(provider, code, quotes)
        quotes["instrument"] = code
        quote_parts.append(quotes.reset_index().set_index(["datetime", "instrument"]))
    quotes = pd.concat(quote_parts).sort_index()
    bundle.update(
        provider_root=provider,
        calendar=calendar,
        quotes=quotes,
        raw_closes=quotes[["$close"]].rename(columns={"$close": "close"}),
    )
    import qlib

    qlib.init(
        provider_uri=str(provider),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    views = execution.prepare_views(bundle, spec)
    inference, training, _ = execution.native_datasets(views, spec)
    model = execution.library_models._model("ridge")
    execution.library_models._fit(model, training, "ridge", {})
    scores = execution.library_models._predict(model, inference)
    scores = scores.loc[scores.index.get_level_values("instrument").isin(bundle["instruments"])]
    output = tmp_path / "native-policy"
    if missing_held_mark:
        from qtrade.research.factor_strategy_backtest import HeldMarkUnavailable

        with pytest.raises(HeldMarkUnavailable, match="HELD_PRICE_MISSING_NO_CARRY"):
            run_portfolio(bundle, spec, scores, "test", policy, output)
        failed = json.loads((output / "failed-valuation.json").read_bytes())
        assert failed["accepted_nav"] is None
        assert failed["price_filled_or_carried"] is False
        assert failed["session"] == days[-3]
        failed_orders = json.loads((output / "failed-execution-orders.json").read_bytes())["orders"]
        assert any(order["deal_amount"] > 0 for order in failed_orders)
        assert not (output / "summary.json").exists()
        rejected = run_portfolio_attempt(
            bundle, spec, scores, "test", policy, tmp_path / "isolated-rejection"
        )
        assert rejected["state"] == "REJECTED"
        assert rejected["metrics"] is rejected["accepted_nav"] is None
        assert rejected["rejection_session"] == days[-3]
        assert len(rejected["failure_artifacts"]) == 3
        return
    result = run_portfolio(bundle, spec, scores, "test", policy, output)
    assert result["engine_account_initializations"] == 1
    assert result["continuous_native_backtest_calls"] == 1
    assert result["cash_shares_nav_cost_turnover_reconciled"] is True
    orders = json.loads((output / "execution-orders.json").read_bytes())["orders"]
    diagnostics = result["execution_diagnostics"]
    assert diagnostics["missing_held_mark_policy"] == "RAISE_HELD_MARK_UNAVAILABLE_NO_CARRY"
    assert diagnostics["submitted_orders"] == len(orders)
    assert diagnostics["total_fees_cny"] == pytest.approx(sum(order["fee"] for order in orders))
    assert diagnostics["total_trade_value_cny"] == pytest.approx(
        sum(order["trade_value"] for order in orders)
    )
    if policy == "market_buy_and_hold":
        fills = [order for order in orders if order["deal_amount"] > 0]
        assert len(fills) == 1 and fills[0]["direction"] == 1
        assert 750000 < fills[0]["trade_value"] <= 800000
        assert fills[0]["fee"] > 0
    else:
        assert not any(
            order["instrument"] == bundle["instruments"][0]
            and order["direction"] == 1
            and order["deal_amount"] > 0
            for order in orders
        )
    assert result["sessions"] == 8


def test_missing_market_benchmark_stays_unknown_and_never_becomes_cash_alpha(sample, tmp_path):
    spec, _, _ = sample
    result = run_market_benchmark(None, spec, "test", tmp_path / "unused")
    assert result["state"] == "UNAVAILABLE"
    assert result["metrics"] is result["alpha"] is None
    assert not (tmp_path / "unused").exists()


@pytest.mark.skipif(
    importlib.util.find_spec("qlib") is None, reason="Native Qlib 0.9.7 unavailable"
)
@pytest.mark.parametrize(
    "case", ["confirmed_resume", "confirmed_terminal", "unknown", "delisted", "weighted_rebalance"]
)
def test_real_native_confirmed_halt_marks_only_existing_positions_without_filling_quotes(
    sample, tmp_path, case
):
    """Synthetic engineering fixture of original Qlib Position/Exchange semantics."""
    from qtrade.research.factor_strategy_backtest import HeldMarkUnavailable

    spec, _, days = sample
    spec["valuation_policy"] = "CONFIRMED_SUSPENSION_LAST_MARK"
    weighted = case == "weighted_rebalance"
    if weighted:
        days = pd.bdate_range("2024-01-02", periods=45).strftime("%Y-%m-%d").tolist()
        spec["segments"]["test"] = [days[16], days[-2]]
    history = pd.bdate_range(end=pd.Timestamp(days[0]) - pd.Timedelta(days=1), periods=61)
    calendar = history.strftime("%Y-%m-%d").tolist() + days
    halts = days[-3:] if case == "confirmed_terminal" else days[19:21]
    if weighted:
        halts = days[35:39]
    daily = _daily(calendar)
    daily["volume"] = 20000000.0
    daily["amount"] = daily["close"] * daily["volume"]
    daily.loc[
        daily["date"].isin(halts), ["adjustment_valid", "buy_eligible", "sell_eligible"]
    ] = False
    quotes = normalize_quotes(daily, calendar)
    provider = tmp_path / "provider"
    boundaries = pd.bdate_range(start=pd.Timestamp(calendar[-1]) + pd.Timedelta(days=1), periods=3)
    _write_provider_calendars(provider, calendar, boundaries.strftime("%Y-%m-%d").tolist())
    (provider / "instruments").mkdir()
    instruments = ["SH600000", "SH600001"] if weighted else ["SH600000"]
    (provider / "instruments/all.txt").write_text(
        "".join(f"{code}\t{calendar[0]}\t{calendar[-1]}\n" for code in instruments)
    )
    _write_provider_symbol(provider, "SH600000", quotes)
    quotes["instrument"] = "SH600000"
    quotes = quotes.reset_index().set_index(["datetime", "instrument"])
    if weighted:
        liquid = _daily(calendar)
        liquid["volume"] = 20000000.0
        liquid["amount"] = liquid["close"] * liquid["volume"]
        liquid_quotes = normalize_quotes(liquid, calendar)
        _write_provider_symbol(provider, "SH600001", liquid_quotes)
        liquid_quotes["instrument"] = "SH600001"
        quotes = pd.concat([
            quotes, liquid_quotes.reset_index().set_index(["datetime", "instrument"])
        ]).sort_index()
    controls = pd.DataFrame(
        {"candidate": True, "list_state": "LISTED", "tradestatus": "1", "is_st": "0"},
        index=quotes.index,
    )
    gap = pd.IndexSlice[pd.to_datetime(halts), ["SH600000"]]
    controls.loc[gap, "tradestatus"] = None if case == "unknown" else "0"
    if case == "delisted":
        controls.loc[gap, "candidate"] = False
        controls.loc[gap, "list_state"] = "DELISTED"
    bundle = {
        "calendar": calendar, "instruments": instruments, "provider_root": provider,
        "quotes": quotes, "raw_closes": quotes[["$close"]].rename(columns={"$close": "close"}),
        "valuation_controls": controls,
    }
    scores = pd.Series(
        1.0, index=pd.MultiIndex.from_product(
            [pd.to_datetime(days[:-1]), instruments], names=["datetime", "instrument"]
        ), name="score",
    )
    if weighted:
        scores = scores.drop(index=[(pd.Timestamp(day), "SH600000") for day in halts])
    output = tmp_path / "halt-policy"
    if case in {"unknown", "delisted"}:
        with pytest.raises(HeldMarkUnavailable):
            run_portfolio(bundle, spec, scores, "test", "market_buy_and_hold", output)
        failed = json.loads((output / "failed-valuation.json").read_bytes())
        assert failed["accepted_nav"] is None and failed["price_filled_or_carried"] is False
        assert not (output / "summary.json").exists()
        return
    result = run_portfolio(
        bundle, spec, scores, "test",
        "equal_20session" if weighted else "market_buy_and_hold", output,
    )
    diagnostics = result["valuation_diagnostics"]
    assert result["execution_diagnostics"]["missing_held_mark_policy"] == (
        "CONFIRMED_SUSPENSION_LAST_MARK_ELSE_RAISE_HELD_MARK_UNAVAILABLE"
    )
    assert result["sessions"] == len(days) - 17
    assert diagnostics["stale_sessions"] == diagnostics["stale_held_rows"] == len(halts)
    assert diagnostics["max_stale_age_sessions"] == len(halts)
    assert diagnostics["max_stale_exposure"] > 0
    assert (diagnostics["terminal_stale_exposure"] > 0) == (case == "confirmed_terminal")
    audit = json.loads((output / "valuation-audit.json").read_bytes())
    stale = [row for row in audit["days"] if row["stale_holdings"]]
    last_actual = calendar[calendar.index(halts[0]) - 1]
    assert [row["stale_holdings"][0]["source_session"] for row in stale] == (
        [last_actual] * len(halts)
    )
    assert [row["stale_holdings"][0]["stale_age_sessions"] for row in stale] == (
        list(range(1, len(halts) + 1))
    )
    assert all(
        row["quote_price_filled"] is row["native_position_price_modified"] is False for row in stale
    )
    report = pd.read_parquet(output / "report.parquet")
    if not weighted:
        assert (report.loc[pd.to_datetime(halts), ["return", "cost"]] == 0).all().all()
    else:
        decisions = json.loads((output / "decisions.json").read_bytes())["decisions"]
        constrained = [row for row in decisions if row.get("confirmed_halt_planning_marks")]
        actual_orders = json.loads((output / "execution-orders.json").read_bytes())["orders"]
        assert constrained
        for decision in constrained:
            assert decision["halt_locked"] == ["SH600000"]
            assert decision["holding_ages"]["SH600000"] >= 2
            assert "SH600000" not in decision["underage_locked"]
            held = next(row for row in stale if row["session"] == decision["session"])
            amount = held["stale_holdings"][0]["amount"]
            assert decision["targets"]["SH600000"] == amount
            assert decision["target_gross_after_age_locks"] <= 0.8 + 1e-10
            assert decision["halt_locked_market_value_cny"] > 0
            assert not any(
                order["instrument"] == "SH600000" and order["session"] == decision["session"]
                for order in actual_orders
            )
    ages = json.loads((output / "holding-steps.json").read_bytes())["ages"]
    assert [row["holding_steps"]["SH600000"] for row in ages] == list(range(1, len(days) - 16))
    assert bundle["quotes"].loc[gap, "$close"].isna().all()
    from qlib.data import D

    observed = D.features(["SH600000"], ["$close"], start_time=halts[0], end_time=halts[-1])
    assert observed.isna().all().all()
