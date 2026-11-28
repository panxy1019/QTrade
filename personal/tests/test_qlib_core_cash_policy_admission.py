"""New policy admission while retaining every old component boundary."""

import pytest

from qtrade.research import combinatorial_execution as historical
from qtrade.research.qlib_core import cash_reserved_turnover, components, runner


def test_cash_constraint_has_its_own_id_and_source_closure_without_mutating_old_policies():
    new = components.policy(cash_reserved_turnover.ID)
    assert new.factory is cash_reserved_turnover.build_strategy
    assert new.requires_buy_cash_reserve and new.requires_planning_marks
    assert new.uses_weight_order_generator
    sources = runner.source_hashes()
    assert set(new.source_files) == {
        "src/qtrade/research/qlib_core/cash_reserved_turnover.py",
        "src/qtrade/research/qlib_core/prior_close_cash_reserve.py",
    }
    assert all(path in sources for path in new.source_files)
    assert cash_reserved_turnover.ID not in historical.policies.STRATEGIES
    for name, old in components.POLICIES.items():
        if name != cash_reserved_turnover.ID:
            assert old.requires_buy_cash_reserve is False
    assert (
        components.policy("turnover_target_10pct").factory
        is components.adaptive_policies.build_strategy
    )


def test_closed_selection_admits_new_policy_without_using_historical_validator(monkeypatch):
    from test_qlib_core_components import spec as spec_fixture

    # Obtain only the existing pure fixture data; no old executor may admit
    # this new controlled policy and no native model is executed by this test.
    spec = spec_fixture.__wrapped__()
    spec["policy_ids"] = [cash_reserved_turnover.ID]

    def forbidden(*args, **kwargs):
        pytest.fail("new component called the historical validator")

    monkeypatch.setattr(historical, "validate_selection", forbidden)
    value = runner.validate_selection(spec)
    assert value["policy_ids"] == [cash_reserved_turnover.ID]
    assert runner.validate_selection(value) == value
    assert cash_reserved_turnover.ID in runner.catalog()["policy_ids"]
