"""Reuse the original ETF source fixture and exercise a real continuous Qlib account."""

from decimal import Decimal

import pandas as pd
import pytest
from test_personal_etf_benchmark import contract_for
from test_personal_etf_benchmark import synthetic as synthetic

from qtrade.research import personal_etf_benchmark as etf
from qtrade.research import personal_p3_benchmark as p3
from qtrade.research.qlib_core.contract import read_json


def execute(case, *, record=False, refresh=False):
    contract = contract_for(case, refresh_source=refresh)
    return p3.run_benchmark(parent_contract=contract, source_path=case["source"],
                            policy_path=case["policy"], official_source_root=case["official_root"],
                            start=case["calendar"][1], end=case["calendar"][10],
                            output=case["root"] / "p3-output", record=record)


def test_half_budget_real_order_precise_slippage_and_continuity(synthetic):
    old_calendar = synthetic["calendar"]
    calendar = ["2025-12-26", "2025-12-29", "2025-12-30", "2025-12-31", "2026-01-02",
                "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09",
                "2026-01-12", "2026-01-13"]
    mapping = dict(zip(old_calendar, calendar, strict=True))
    synthetic["calendar"] = calendar
    for row in synthetic["rows"]:
        row["date"] = mapping[row["date"]]
    for event in synthetic["freeze"]["dividends"]:
        for key in ("publication_date", "record_session", "ex_session", "credit_session"):
            event[key] = mapping[event[key]]
    for window in synthetic["freeze"]["segments"].values():
        window["start"], window["end"] = mapping[window["start"]], mapping[window["end"]]
    result = execute(synthetic, refresh=True)
    root = synthetic["root"] / "p3-output"
    order = read_json(root / "execution-orders.json")["orders"][0]
    daily = pd.read_csv(root / "daily.csv")
    expected_price = Decimal("3.351") * Decimal("1.0005")
    assert Decimal(str(order["price"])) == expected_price
    assert order["trade_value"] + order["fee"] <= 15000
    assert daily.iloc[0]["cash"] >= 15000
    assert daily["raw_units"].nunique() == 1
    assert daily.iloc[-1]["cash"] > daily.iloc[0]["cash"]
    assert daily["cash_credit_cny"].sum() > 0
    assert daily["dividend_receivable_cny"].max() > 0
    assert daily.iloc[-1]["dividend_receivable_cny"] == 0
    assert result["continuous_native_backtest_calls"] == 1
    assert result["engine_account_initializations"] == 1
    assert result["first_execution_session"] < "2026-01-01" < result["last_execution_session"]
    assert result["risk_comparable_to_dynamic_strategy"] is False
    assert result["metrics"]["fills"] == 1
    assert result["model_fit_count"] == 0
    assert p3.POLICY["initial_cash_budget_fraction"] == "0.50"
    assert etf.POLICY["initial_cash_budget_fraction"] == "1"


def test_open_gap_can_only_clip_the_frozen_prior_close_order(synthetic):
    first = synthetic["rows"][1]
    for field in ("open", "high"):
        first[field] = 3.519
        first["hfq_" + field] = 3.519 * first["factor"]
    result = execute(synthetic, refresh=True)
    root = synthetic["root"] / "p3-output"
    order = read_json(root / "execution-orders.json")["orders"][0]
    decisions = read_json(root / "decisions.json")["decisions"]
    assert 0 < order["raw_shares"] < order["requested_raw_shares"]
    assert order["trade_value"] + order["fee"] <= 15000
    assert decisions[0]["prior_close"] == "3.351"
    assert sum(row["initial_order"] for row in decisions) == 1
    assert all(row["requested_raw_shares"] == 0 for row in decisions[1:])
    assert result["metrics"] is not None


def test_rejected_first_entry_remains_cash_with_no_retry(synthetic):
    synthetic["rows"][1]["buy_eligible"] = False
    result = execute(synthetic, refresh=True)
    assert result["state"] == "REJECTED_INITIAL_FILL"
    assert result["metrics"] is result["accepted_nav"] is None
    root = synthetic["root"] / "p3-output"
    orders = read_json(root / "execution-orders.json")["orders"]
    assert len(orders) == 1 and orders[0]["raw_shares"] == orders[0]["fee"] == 0
    assert all(row["cash"] == 30000 and not row["holdings"]
               for row in read_json(root / "positions.json")["positions"])


def test_capacity_and_exact_minimum_fee(synthetic):
    synthetic["rows"][0]["volume"] = 15000.0
    synthetic["rows"][0]["amount"] = 15000.0 * synthetic["rows"][0]["close"]
    execute(synthetic, refresh=True)
    order = read_json(synthetic["root"] / "p3-output/execution-orders.json")["orders"][0]
    assert order["raw_shares"] == 100
    assert order["fee"] == 5
    assert order["trade_value"] == pytest.approx(335.26755)


def test_fixed_budget_solver_and_negative_limit():
    fees = etf._fees(etf.POLICY, "2025-01-02", "2026-10-29")
    price = Decimal("3.351") * Decimal("1.0005")
    assert p3.clipped_units(price, 100, fees, "2025-01-02", Decimal("340.26755")) == 100
    assert p3.clipped_units(price, 100, fees, "2025-01-02", Decimal("340.26754")) == 0
    assert p3.clipped_units(price, 100000, fees, "2025-01-02", Decimal("30000")) < 4500
    with pytest.raises(ValueError, match="PRICE_OR_LIMIT"):
        p3.clipped_units(price, -1, fees, "2025-01-02")


def test_recorder_keeps_new_namespace_and_original_artifact_bytes(synthetic):
    result = execute(synthetic, record=True)
    root = synthetic["root"] / "p3-output"
    recording = read_json(root / "recording.json")
    assert recording["namespace"] == p3.NAMESPACE == result["namespace"]
    assert recording["native_recorder_roundtrip_verified"] is True
    assert read_json(root / "readback/result.json") == result
    client = p3.import_module("mlflow.tracking").MlflowClient(
        tracking_uri=(root / "mlruns").as_uri())
    assert client.get_run(recording["recorder_id"]).data.tags["qtrade.namespace"] == p3.NAMESPACE
