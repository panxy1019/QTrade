"""Controlled execution-boundary probes; these are not real Qlib performance runs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_native as old
from qtrade.research import qlib_benchmark_strategies as old_policies
from qtrade.research.qlib_core import components, portfolio, runner


class PositionProbe:
    def __init__(self, cash, age):
        self.cash, self.age = cash, age

    def get_stock_list(self):
        return ["SH600000"]

    def get_stock_amount(self, code):
        return 100.0

    def get_stock_price(self, code):
        return 10.0

    def get_stock_count(self, code, bar):
        return self.age

    def get_cash(self):
        return self.cash


class ExecutorProbe:
    def __init__(self, **kwargs):
        self.configuration = kwargs
        self.deals = []

    def _collect_data(self, decision, level=0):
        return self.deals, {"test_boundary_probe": True}


@pytest.fixture
def boundary(tmp_path, monkeypatch):
    days = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
    index = pd.MultiIndex.from_product([["SH600000"], days], names=["instrument", "datetime"])
    quotes = pd.DataFrame(10.0, index=index, columns=portfolio.original.QUOTE_FIELDS)
    quotes[["$buy_block", "$sell_block", "$change"]] = 0.0
    quotes["$factor"], quotes["$capacity"] = 1.0, 100000.0
    bundle = {
        "calendar": [str(day.date()) for day in days],
        "instruments": ["SH600000"],
        "quotes": quotes,
        "provider_root": tmp_path / "provider",
        "raw_closes": quotes["$close"].reorder_levels(["datetime", "instrument"]),
    }
    spec = {
        "segments": {"test": ["2025-01-02", "2025-01-03"]},
        "costs": {"buy_cost_bps": 10, "sell_cost_bps": 20, "min_cost": 1},
    }
    scores = pd.Series(1.0, index=index.reorder_levels(["datetime", "instrument"]))
    state = {"cash_delta": 0.0, "second_age": 2, "called": [], "factories": []}

    def factory(identity, selected, observed, closes, decisions):
        state["factories"].append(identity)
        assert selected.index.equals(scores.iloc[:2].index)
        decisions.append({"test_factory_probe": identity})
        return SimpleNamespace(test_factory_probe=identity)

    def exchange(**kwargs):
        assert kwargs["deal_price"] == "open" and kwargs["trade_unit"] == 100
        assert kwargs["limit_threshold"] == ("$buy_block", "$sell_block")
        assert kwargs["volume_threshold"] == ("cum", "$capacity")
        assert kwargs["open_cost"] == 0.001 and kwargs["close_cost"] == 0.002
        return SimpleNamespace(**kwargs)

    def backtest(**kwargs):
        state["called"].append(kwargs["strategy"].test_factory_probe)
        executor = kwargs["executor"]
        assert executor.configuration == {
            "time_per_step": "day",
            "generate_portfolio_metrics": True,
            "trade_type": "serial",
        }
        positions = {}
        for offset, day in enumerate(days[1:]):
            position = PositionProbe(
                998999.0 + state["cash_delta"], 1 if offset == 0 else state["second_age"]
            )
            executor.trade_calendar = SimpleNamespace(get_step_time=lambda day=day: (day, day))
            executor.trade_account = SimpleNamespace(current_position=position)
            order = SimpleNamespace(
                stock_id="SH600000", direction=1, amount=100.0, deal_amount=100.0, factor=1.0
            )
            executor.deals = [(order, 1000.0, 1.0, 10.0)] if offset == 0 else []
            executor._collect_data(None)
            positions[day] = position
        report = pd.DataFrame(
            {
                "account": [999999.0, 999999.0],
                "return": [0.0, 0.0],
                "cost": [0.000001, 0.0],
                "turnover": [0.001, 0.0],
                "bench": [0.0, 0.0],
            },
            index=days[1:],
        )
        return report, positions

    modules = {}
    for name in (
        "qlib",
        "qlib.data",
        "qlib.backtest.executor",
        "qlib.backtest.exchange",
        "qlib.backtest.account",
        "qlib.backtest.position",
        "qlib.backtest.decision",
        "qlib.contrib.evaluate",
    ):
        module = ModuleType(name)
        module.__file__ = __file__
        modules[name] = module
    modules["qlib"].__version__ = "0.9.7"
    modules["qlib"].init = lambda **kwargs: None
    modules["qlib.data"].D = SimpleNamespace(features=lambda *args, **kwargs: quotes.copy())
    modules["qlib.backtest.executor"].SimulatorExecutor = ExecutorProbe
    modules["qlib.backtest.exchange"].Exchange = exchange
    modules["qlib.contrib.evaluate"].backtest_daily = backtest
    monkeypatch.setattr(portfolio, "import_module", modules.__getitem__)
    monkeypatch.setattr(old, "import_module", modules.__getitem__)
    monkeypatch.setattr(old_policies, "build_strategy", factory)
    return SimpleNamespace(
        bundle=bundle,
        spec=spec,
        scores=scores,
        state=state,
        factory=factory,
        modules=modules,
        days=days,
    )


@pytest.mark.parametrize("identity", old_policies.STRATEGIES)
def test_existing_seven_driver_contracts_and_archived_events_match_frozen_adapter(
    boundary, tmp_path, identity
):
    before = deepcopy(boundary.spec)
    expected = old.run_portfolio(
        boundary.bundle, boundary.spec, boundary.scores, "test", identity, tmp_path / "old"
    )
    actual = portfolio.run_portfolio(
        boundary.bundle, boundary.spec, boundary.scores, "test", identity, tmp_path / "native"
    )
    assert actual == expected
    expected_files = {p.name: p.read_bytes() for p in (tmp_path / "old").iterdir()}
    actual_files = {p.name: p.read_bytes() for p in (tmp_path / "native").iterdir()}
    assert actual_files == expected_files
    assert boundary.spec == before
    assert actual["cash_shares_nav_cost_turnover_reconciled"]


def test_controlled_new_policy_executes_native_factory_and_preserves_actual_audits(
    boundary, tmp_path, monkeypatch
):
    component = components.PolicyComponent("test_policy_probe", boundary.factory)
    monkeypatch.setattr(
        components, "POLICIES", {**components.POLICIES, component.identity: component}
    )

    def forbidden(*args, **kwargs):
        pytest.fail("test policy called a historical policy or portfolio dispatcher")

    monkeypatch.setattr(old, "run_portfolio", forbidden)
    monkeypatch.setattr(old_policies, "build_strategy", forbidden)
    monkeypatch.setattr(old_policies, "STRATEGIES", ())
    assert component.identity in runner.catalog()["policy_ids"]
    selected = runner.validate_selection(
        {
            **boundary.spec,
            "dataset_id": "test-only-policy-extension",
            "factor_ids": ["momentum20"],
            "model_id": "ridge",
            "policy_ids": [component.identity],
            "portfolio_segments": ["test"],
            "model_mode": "FIT_NEW",
            "frozen_model_id": None,
            "segments": {
                "train": ["2023-01-01", "2023-12-31"],
                "valid": ["2024-01-01", "2024-12-31"],
                **boundary.spec["segments"],
            },
        }
    )
    assert selected["policy_ids"] == [component.identity]
    result = portfolio.run_portfolio_attempt(
        boundary.bundle,
        boundary.spec,
        boundary.scores,
        "test",
        component.identity,
        tmp_path / "extension",
        strategy_config=component,
    )
    assert boundary.state["called"] == [component.identity]
    assert result["policy_id"] == component.identity
    assert result["cash_shares_nav_cost_turnover_reconciled"] is True
    assert result["execution_diagnostics"]["submitted_orders"] == 1
    assert result["execution_diagnostics"]["total_fees_cny"] == 1.0
    assert result["continuous_native_backtest_calls"] == 1
    assert (tmp_path / "extension/accounting.json").exists()


def test_unregistered_factory_cannot_replace_a_reviewed_policy(boundary, tmp_path):
    registered = components.policy("topk_dropout")
    forged = replace(registered, factory=boundary.factory)
    with pytest.raises(ValueError, match="REGISTERED_STRATEGY_CONFIG"):
        portfolio.run_portfolio(
            boundary.bundle,
            boundary.spec,
            boundary.scores,
            "test",
            "topk_dropout",
            tmp_path / "forged",
            strategy_config=forged,
        )
    assert not (tmp_path / "forged").exists()


@pytest.mark.parametrize(
    "defect, code",
    (
        ("cash", "ACCOUNTING_CASH_FLOW"),
        ("age", "HOLDING_STEPS_NOT_CONTINUOUS"),
        ("buy_block", "INELIGIBLE_NATIVE_FILL"),
        ("provider", "PROVIDER_QUOTE_BYTES"),
    ),
)
def test_native_extension_keeps_quote_direction_cash_and_holding_age_guards(
    boundary, tmp_path, defect, code
):
    if defect == "cash":
        boundary.state["cash_delta"] = 1.0
    elif defect == "age":
        boundary.state["second_age"] = 1
    elif defect == "buy_block":
        boundary.bundle["quotes"].loc[("SH600000", boundary.days[1]), "$buy_block"] = 1.0
    else:
        different = boundary.bundle["quotes"].copy()
        different.iloc[0, 0] += 1.0
        boundary.modules["qlib.data"].D.features = lambda *args, **kwargs: different
    with pytest.raises(ValueError, match=code):
        portfolio.run_portfolio(
            boundary.bundle,
            boundary.spec,
            boundary.scores,
            "test",
            "topk_dropout",
            tmp_path / defect,
        )


def test_missing_held_mark_remains_rejected_with_null_metrics_and_partial_evidence(
    boundary, tmp_path
):
    quotes, last = boundary.bundle["quotes"], ("SH600000", boundary.days[-1])
    quotes.loc[last, ["$open", "$close"]] = np.nan
    quotes.loc[last, ["$buy_block", "$sell_block"]] = 1.0
    quotes.loc[last, "$capacity"] = 0.0
    result = portfolio.run_portfolio_attempt(
        boundary.bundle,
        boundary.spec,
        boundary.scores,
        "test",
        "topk_dropout",
        tmp_path / "rejected",
    )
    assert result["state"] == "REJECTED" and result["reason"] == "HELD_MARK_UNAVAILABLE"
    assert result["accepted_nav"] is result["metrics"] is result["annual_performance"] is None
    assert result["price_filled_or_carried"] is False
    assert (tmp_path / "rejected/failed-execution-orders.json").is_file()
    assert not (tmp_path / "rejected/report.parquet").exists()
