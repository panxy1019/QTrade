"""Fixed low-turnover hypotheses over the original Qlib weight-strategy adapter.

Only prior-session targets change. Original order generation, T+1/holding-age
floors, directional eligibility, prices, costs, fills and valuation remain native.
These target constraints are not guarantees about realized next-open turnover.
"""

from __future__ import annotations

import math
from importlib import import_module
from typing import Any

IDS = ("topk_buffer_20_30", "cost_penalized_equal20", "turnover_target_10pct")
ROUND_TRIP_FRACTION = 0.0021


def specification(identity: str) -> dict[str, Any]:
    if identity not in IDS:
        raise ValueError("ADAPTIVE_POLICY_UNKNOWN")
    return {
        "id": identity,
        "topk": 20,
        "risk_degree": 0.8,
        "hold_thresh": 2,
        "rebalance_sessions": 1,
        "rank_exit_buffer": 30 if identity == IDS[0] else None,
        "round_trip_score_hurdle": ROUND_TRIP_FRACTION if identity == IDS[1] else None,
        "prior_close_l1_nav_target_budget": 0.10 if identity == IDS[2] else None,
        "realized_turnover_guaranteed": False,
        "score_hurdle_unit": "CLOSE_RETURN_LABEL_NOT_NEXT_OPEN_ALPHA",
        "industry_size_exposure_constraints": "UNAVAILABLE_WITHOUT_PIT_INPUTS",
    }


def targets(
    identity: str, scores: dict[str, float], current_nav_weights: dict[str, float]
) -> tuple[dict[str, float], dict[str, Any]]:
    spec = specification(identity)
    if not scores or any(
        not isinstance(k, str) or not k or not math.isfinite(v) for k, v in scores.items()
    ):
        raise ValueError("ADAPTIVE_POLICY_FINITE_SCORES_REQUIRED")
    if any(not math.isfinite(v) or v < 0 for v in current_nav_weights.values()):
        raise ValueError("ADAPTIVE_POLICY_INVALID_CURRENT_WEIGHTS")
    ranking = sorted(scores, key=lambda k: (-scores[k], k))
    ordered = ranking
    if identity == IDS[0]:
        keep = [k for k in ranking[:30] if current_nav_weights.get(k, 0) > 0]
        ordered = keep + [k for k in ranking if k not in set(keep)]
    elif identity == IDS[1]:
        ordered = sorted(
            scores,
            key=lambda k: (
                -(scores[k] + (ROUND_TRIP_FRACTION if current_nav_weights.get(k, 0) > 0 else 0)),
                k,
            ),
        )
    selected = ordered[:20]
    desired = {k: 0.8 / len(selected) for k in selected}
    evidence: dict[str, Any] = {
        "parameters": spec,
        "selected": selected,
        "rank_before_constraints": ranking[:30],
    }
    if identity == IDS[2]:
        keys = sorted(set(desired) | set(current_nav_weights))
        current_gross = math.fsum(current_nav_weights.values())
        # Original risk budget wins if market drift has already breached it.
        scale = min(1.0, 0.8 / current_gross) if current_gross else 1.0
        base = {k: current_nav_weights.get(k, 0) * scale for k in keys}
        delta = math.fsum(abs(desired.get(k, 0) - base[k]) for k in keys)
        alpha = min(1.0, 0.10 / delta) if delta else 1.0
        desired = {k: base[k] + alpha * (desired.get(k, 0) - base[k]) for k in keys}
        evidence.update(
            interpolation=alpha,
            risk_budget_override=current_gross > 0.8 + 1e-12,
            current_gross=current_gross,
            prior_close_l1_nav_target_change=math.fsum(
                abs(desired[k] - current_nav_weights.get(k, 0)) for k in keys
            ),
            age_locks_lots_prices_and_execution_may_change_realized_turnover=True,
        )
    if (
        not all(math.isfinite(v) and v >= -1e-15 for v in desired.values())
        or math.fsum(desired.values()) > 0.8 + 1e-12
    ):
        raise ValueError("ADAPTIVE_POLICY_RISK_BUDGET")
    return {k: max(v, 0) / 0.8 for k, v in desired.items()}, evidence


def build_strategy(
    identity: str,
    prediction: Any,
    quotes: Any,
    raw_closes: Any,
    decision_audit: list[dict[str, Any]],
) -> Any:
    specification(identity)
    frozen = import_module("qtrade.research.qlib_benchmark_strategies")
    base = frozen.build_strategy("equal_daily", prediction, quotes, raw_closes, decision_audit)
    cls: Any = type(base)

    class Adaptive(cls):
        _planning_marks: Any = None

        def bind_planning_marks(self, reader: Any) -> None:
            if self._planning_marks is not None or not callable(reader):
                raise ValueError("ADAPTIVE_POLICY_CONTROLLED_VALUATION_BINDING")
            self._planning_marks = reader

        def generate_target_weight_position(
            self, score: Any, current: Any, trade_start_time: Any, trade_end_time: Any
        ) -> Any:
            day, _ = self.trade_calendar.get_step_time(
                self.trade_calendar.get_trade_step(), shift=1
            )
            day = day.normalize()
            if hasattr(score, "columns"):
                score = score.iloc[:, 0]
            available = {str(k): float(v) for k, v in score.items() if math.isfinite(float(v))}
            held = {str(k): float(v) for k, v in current.get_stock_amount_dict().items()}
            if self._planning_marks is None:
                raise ValueError("ADAPTIVE_POLICY_AUDITED_VALUATION_REQUIRED")
            marks, stale = self._planning_marks(current, day, set(held))
            if not all(math.isfinite(v) and v > 0 for v in marks.values()):
                raise ValueError("ADAPTIVE_POLICY_PRIOR_CLOSE_REQUIRED_NO_FALLBACK")
            nav = float(current.get_cash()) + math.fsum(held[k] * marks[k] for k in held)
            if not math.isfinite(nav) or nav <= 0:
                raise ValueError("ADAPTIVE_POLICY_PRIOR_NAV")
            weights, evidence = targets(
                identity, available, {k: held[k] * marks[k] / nav for k in held}
            )
            # Existing confirmed-halt order generation reserves these holdings
            # separately. A carried NAV mark may not authorize a fresh target.
            for row in stale:
                weights.pop(row["instrument"], None)
            evidence["audited_prior_valuation_marks"] = stale
            evidence["halt_age_locks_can_override_target_turnover"] = bool(stale)
            decision_audit[-1].update(evidence)
            return weights

    return Adaptive(
        signal=prediction, risk_degree=0.8, order_generator_cls_or_obj=base.order_generator
    )
