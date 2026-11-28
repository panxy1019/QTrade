import math

import pytest

from qtrade.research.qlib_core.adaptive_policies import IDS, targets


def test_buffer_keeps_rank21_and_uses_no_future_inputs():
    scores = {f"S{i:02}": float(40 - i) for i in range(40)}
    weights, evidence = targets(IDS[0], scores, {"S21": 0.04, "S35": 0.04})
    assert "S21" in weights and "S35" not in weights and len(weights) == 20
    assert math.isclose(sum(weights.values()), 1)
    assert evidence["rank_before_constraints"] == list(scores)[:30]


def test_turnover_interpolation_caps_target_not_realized_fills():
    scores = {f"N{i}": float(i) for i in range(20)}
    current = {f"H{i}": 0.04 for i in range(20)}
    w, e = targets(IDS[2], scores, current)
    assert e["prior_close_l1_nav_target_change"] == pytest.approx(0.10)
    assert sum(w.values()) == pytest.approx(1)
    assert e["risk_budget_override"] is False
    assert e["age_locks_lots_prices_and_execution_may_change_realized_turnover"] is True


def test_risk_budget_has_explicit_priority_over_turnover_if_already_breached():
    w, e = targets(IDS[2], {"NEW": 1.0}, {"OLD": 1.1})
    assert sum(w.values()) <= 1 + 1e-12 and e["risk_budget_override"] is True
    assert e["prior_close_l1_nav_target_change"] > 0.10


def test_cost_hurdle_prefers_marginally_worse_incumbent_and_lexical_ties():
    scores = {f"A{i:02}": 0.0 for i in range(20)}
    scores["HOLD"] = -0.001
    w, e = targets(IDS[1], scores, {"HOLD": 0.04})
    assert "HOLD" in w and "A19" not in w
    assert e["parameters"]["score_hurdle_unit"] == "CLOSE_RETURN_LABEL_NOT_NEXT_OPEN_ALPHA"


@pytest.mark.parametrize("scores,held", [({}, {}), ({"A": math.nan}, {}), ({"A": 1}, {"A": -0.1})])
def test_rejects_invalid_signals_instead_of_zero_ranking(scores, held):
    with pytest.raises(ValueError):
        targets(IDS[0], scores, held)
