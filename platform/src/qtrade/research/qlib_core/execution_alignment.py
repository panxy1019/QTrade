"""Closed open-to-open targets, native cadence policies and realized-path audits.

Qlib 0.9.7 still owns orders, exchange, cash and positions. A price-window
target is not a fill guarantee. Historical close targets/policies are untouched.
"""

from __future__ import annotations

import math
from collections import deque
from importlib import import_module
from typing import Any

from qtrade.research.workflow import digest

LABEL_HORIZONS = {"hfq_next_open_1session_v1": 1, "hfq_next_open_5session_v1": 5}
POLICY_HORIZONS = {
    "open_aligned_top20_1session": 1,
    "open_aligned_top20_5session": 5,
    "open_aligned_top20_drop2_1session": 1,
    "open_aligned_top20_drop2_5session": 5,
}
POLICY_DROP_COUNTS = {
    "open_aligned_top20_drop2_1session": 2,
    "open_aligned_top20_drop2_5session": 2,
}
SOURCE = "src/qtrade/research/qlib_core/execution_alignment.py"


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("QLIB_CORE_ALIGNMENT_" + code)


def label_descriptor(identity: str) -> dict[str, Any]:
    require(type(identity) is str and identity in LABEL_HORIZONS, "LABEL")
    horizon = LABEL_HORIZONS[identity]
    body = {
        "id": identity,
        "schema_version": "qtrade.qlib-core-open-label.v1",
        "horizon_sessions": horizon,
        "entry_offset_sessions": 1,
        "endpoint_offset_sessions": horizon + 1,
        "expression": f"HFQ_OPEN(t+{horizon + 1})/HFQ_OPEN(t+1)-1",
        "calendar": "COMMON_SOURCE_TRADING_SESSIONS_NOT_NONMISSING_ROWS",
        "price_basis": "ORIGINAL_FLOAT64_HFQ_NOT_NORMALIZED_PROVIDER_FLOAT32",
        "endpoint_eligibility": "ENTRY_AND_EXIT_CANDIDATE_ADJUSTMENT_VALID_FINITE_POSITIVE",
        "intermediate_prices_required": False,
        "price_fill_performed": False,
        "future_label_validity_used_for_score_mask": False,
        "maturity": "ENTRY_AFTER_DECISION_EXIT_AT_OR_BEFORE_SEGMENT_END",
        "execution": "PREVIOUS_SESSION_SIGNAL_NEXT_OPEN_ENTRY_OPEN_EXIT_AFTER_H_SESSIONS",
        "label_basis": f"ORIGINAL_FLOAT64_HFQ_NEXT_OPEN_{horizon}SESSION_OPEN_RETURN",
        "return_type": "GROSS_PRICE_WINDOW_NOT_FILL_OR_NET_RETURN_GUARANTEE",
        "t_plus_one": "EARLIEST_EXIT_NEXT_SESSION_AFTER_ENTRY_NOT_SAME_DAY_CLOSE",
    }
    return {**body, "label_version": digest(body)}


def policy_descriptor(identity: str) -> dict[str, Any]:
    require(type(identity) is str and identity in POLICY_HORIZONS, "POLICY")
    horizon = POLICY_HORIZONS[identity]
    body = {
        "id": identity, "schema_version": "qtrade.qlib-core-open-policy.v1",
        "topk": 20, "n_drop": POLICY_DROP_COUNTS.get(identity, 20),
        "hold_thresh": horizon, "risk_degree": 0.8,
        "rebalance_sessions": horizon,
        "signal_shift": "NATIVE_PREVIOUS_SESSION_ONCE_NO_EXTERNAL_SHIFT",
        "selection": "SCORE_ONLY_ORDINAL_HIGH_FIRST_LEXICAL_TIES",
        "execution": "ORIGINAL_NATIVE_QLIB_EXCHANGE_OPEN",
        "holding": "MINIMUM_AND_CADENCE_NOT_FORCED_LIQUIDATION_AT_H",
        "costs": "NATIVE_ACTUAL_FILL_RATE_OR_MINIMUM_FEE_NOT_SCORE_SUBTRACTION",
        "account_or_live_authority": False,
    }
    return {**body, "policy_version": digest(body)}


def validate_selection(spec: dict[str, Any]) -> None:
    label = spec.get("label_id")
    policies = spec["policy_ids"]
    if label not in LABEL_HORIZONS and not any(p in POLICY_HORIZONS for p in policies):
        return
    require(label in LABEL_HORIZONS, "OPEN_POLICY_REQUIRES_OPEN_LABEL")
    horizon = LABEL_HORIZONS[label]
    require(all(POLICY_HORIZONS.get(p) == horizon for p in policies), "LABEL_POLICY_HORIZON")
    require(not spec.get("policy_parameters"), "FIXED_POLICY_PARAMETERS")


def metadata(spec: dict[str, Any]) -> dict[str, Any] | None:
    if spec.get("label_id") not in LABEL_HORIZONS:
        return None
    validate_selection(spec)
    body = {
        "schema_version": "qtrade.qlib-core-execution-alignment.v1",
        "label": label_descriptor(spec["label_id"]),
        "policies": [policy_descriptor(p) for p in spec["policy_ids"]],
        "costs": spec["costs"],
        "prediction_scale": "RANKING_SCORE_NOT_EXPECTED_CNY_OR_CALIBRATED_NET_RETURN",
        "limits": ["REALIZED_LIFETIME_CAN_EXCEED_LABEL_HORIZON",
                   "TRADABILITY_AND_MISSING_MARKS_STILL_GATED_BY_ORIGINAL_EXCHANGE",
                   "TERMINAL_NAV_IS_MARK_TO_MARKET_NOT_FORCED_EXIT"],
    }
    return {**body, "alignment_version": digest(body)}


def project_symbol(rows: Any, calendar: list[str], horizon: int) -> Any:
    """Future endpoints change labels only; no time compression or price fill."""
    import numpy as np
    import pandas as pd

    require(type(horizon) is int and horizon in (1, 5), "HORIZON")
    require(bool(calendar) and calendar == sorted(set(calendar)), "CALENDAR")
    require(set(("date", "hfq_open", "candidate", "adjustment_valid")) <= set(rows),
            "SOURCE_COLUMNS")
    require(rows["date"].tolist() == calendar, "EXPLICIT_SOURCE_CALENDAR")
    for key in ("candidate", "adjustment_valid"):
        require(str(rows[key].dtype) == "bool" and rows[key].notna().all(), "SOURCE_FLAGS")
    prices = rows["hfq_open"].to_numpy(dtype="float64")
    good = rows["candidate"].to_numpy() & rows["adjustment_valid"].to_numpy()
    good &= np.isfinite(prices) & (prices > 0)
    labels = np.full(len(rows), np.nan)
    entry = np.full(len(rows), np.datetime64("NaT"), dtype="datetime64[ns]")
    endpoint = entry.copy()
    dates = pd.to_datetime(calendar).to_numpy()
    entry[:-1] = dates[1:]
    offset = horizon + 1
    count = max(len(rows) - offset, 0)
    if count:
        endpoint[:count] = dates[offset:]
        valid = good[1:count + 1] & good[offset:]
        labels[:count][valid] = prices[offset:][valid] / prices[1:count + 1][valid] - 1
    require(not np.isinf(labels).any(), "NONFINITE_RETURN")
    return pd.DataFrame({"label": labels, "label_entry": entry, "label_endpoint": endpoint},
                        index=pd.DatetimeIndex(pd.to_datetime(calendar), name="datetime"))


def build_strategy(identity: str, prediction: Any, quotes: Any, raw_closes: Any,
                   decision_audit: list[dict[str, Any]]) -> Any:
    """Only gates decision cadence; native TopkDropout executes all trade logic."""
    from qtrade.research.qlib_benchmark_strategies import ordinal_signal

    require(import_module("qlib").__version__ == "0.9.7", "QLIB097")
    policy = policy_descriptor(identity)
    native = import_module("qlib.contrib.strategy.signal_strategy").TopkDropoutStrategy
    decisions = import_module("qlib.backtest.decision")

    class CadencedNativeTopk(native):  # type: ignore[misc]
        def generate_trade_decision(self, execute_result: Any = None) -> Any:
            step = self.trade_calendar.get_trade_step()
            day, _ = self.trade_calendar.get_step_time(step)
            signal, _ = self.trade_calendar.get_step_time(step, shift=1)
            rebalance = step % policy["rebalance_sessions"] == 0
            decision_audit.append({"session": str(day.date()),
                                   "signal_session": str(signal.date()), "rebalance": rebalance,
                                   "policy_version": policy["policy_version"],
                                   "information": "PRIOR_SIGNAL_ONLY_NATIVE_SINGLE_SHIFT"})
            if not rebalance:
                return decisions.TradeDecisionWO([], self)
            return super().generate_trade_decision(execute_result)

    return CadencedNativeTopk(signal=ordinal_signal(prediction), topk=20, n_drop=policy["n_drop"],
                              hold_thresh=policy["hold_thresh"], risk_degree=0.8,
                              only_tradable=False, forbid_all_trade_at_limit=False)


def audit_path(policy: str, days: list[str], orders: list[dict[str, Any]],
               costs: dict[str, float]) -> dict[str, Any]:
    """Check actual fill cadence, T+1/FIFO intervals and native per-fill costs."""
    horizon = POLICY_HORIZONS[policy]
    require(len(days) == len(set(days)) and days == sorted(days), "EXECUTION_CALENDAR")
    offsets = {day: i for i, day in enumerate(days)}
    lots: dict[str, Any] = {}
    fragments, fills = [], []
    fees = 0.0
    for order in orders:
        step = offsets[order["session"]]
        require(step % horizon == 0, "OFF_CADENCE_ORDER")
        amount, value, fee = (float(order[k]) for k in ("deal_amount", "trade_value", "fee"))
        require(all(math.isfinite(v) and v >= 0 for v in (amount, value, fee)), "FILL_VALUES")
        require(type(order["direction"]) is int and order["direction"] in (0, 1), "DIRECTION")
        rate = costs["buy_cost_bps"] if order["direction"] == 1 else costs["sell_cost_bps"]
        expected = max(value * rate / 10000, costs["min_cost"]) if value > 0 else 0.0
        require(math.isclose(fee, expected, rel_tol=1e-10, abs_tol=1e-8), "ACTUAL_FILL_FEE")
        fees += fee
        if amount == 0:
            continue
        queue = lots.setdefault(order["instrument"], deque())
        if order["direction"] == 1:
            queue.append([step, amount])
        else:
            remaining = amount
            while remaining > 1e-7:
                require(bool(queue), "SELL_WITHOUT_BUY")
                entry, quantity = queue[0]
                duration = step - entry
                require(duration >= horizon, "BELOW_MINIMUM_HOLD_OR_T_PLUS_ONE")
                used = min(remaining, quantity)
                fragments.append({"instrument": order["instrument"], "entry": days[entry],
                                  "exit": order["session"], "sessions": duration,
                                  "normalized_quantity": used})
                remaining -= used
                queue[0][1] -= used
                if queue[0][1] <= 1e-7:
                    queue.popleft()
        fills.append(order)
    terminal = [{"instrument": code, "entry": days[step], "normalized_quantity": quantity,
                 "observed_open_to_terminal_close_sessions": len(days) - 1 - step,
                 "right_censored": True} for code, queue in lots.items() for step, quantity in queue]
    lengths = [row["sessions"] for row in fragments]
    return {"state": "ACTUAL_NATIVE_CADENCE_AGE_AND_FEE_RECONCILED",
            "minimum_and_cadence_sessions": horizon, "filled_orders": len(fills),
            "total_fees_cny": math.fsum(float(row["fee"]) for row in orders),
            "closed_fragments": len(lengths),
            "minimum_realized_sessions": min(lengths) if lengths else None,
            "mean_realized_sessions": math.fsum(lengths) / len(lengths) if lengths else None,
            "fraction_closed_exactly_at_label_horizon":
                sum(value == horizon for value in lengths) / len(lengths) if lengths else None,
            "fifo_closed_intervals": fragments, "terminal_right_censored_lots": terminal,
            "label_horizon_equals_all_realized_lifetimes": False,
            "interpretation": "GROSS_OPEN_WINDOW_TARGET_NOT_TRADE_OR_NET_RETURN_IDENTITY"}


def signal_diagnostics(scores: Any, views: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Choose membership before examining labels, including missing/tail coverage."""
    import numpy as np
    import pandas as pd

    result = {}
    for name, (start, end) in spec["segments"].items():
        series = scores.loc[(scores.index.get_level_values("datetime") >= pd.Timestamp(start)) &
                            (scores.index.get_level_values("datetime") <= pd.Timestamp(end))]
        rows, previous = [], set()
        for day, group in series.groupby(level="datetime", sort=True):
            rank = group.droplevel("datetime").rename("score").reset_index()
            rank = rank.sort_values(["score", "instrument"], ascending=[False, True], kind="stable")
            members = rank["instrument"].iloc[:20].tolist()
            raw = views["raw_labels"].reindex(group.index)
            endpoint = pd.to_datetime(views["label_endpoints"].reindex(group.index))
            mature = endpoint.notna() & (endpoint <= pd.Timestamp(end)) & (endpoint > day)
            valid = np.isfinite(raw.to_numpy()) & mature.to_numpy()
            usable = raw.loc[valid].droplevel("datetime")
            head = usable.reindex(members).dropna()
            rows.append({"session": str(day.date()), "score_rows": len(group),
                         "mature_pairs": int(valid.sum()), "head_selected": len(members),
                         "head_evaluated": len(head), "head_missing_or_unmature": len(members)-len(head),
                         "head_mean_gross_label": float(head.mean()) if len(head) else None,
                         "all_mean_gross_label": float(usable.mean()) if len(usable) else None,
                         "head_minus_all": float(head.mean()-usable.mean()) if len(head) else None,
                         "head_new_fraction": len(set(members)-previous)/len(members)
                         if previous and members else None})
            previous = set(members)
        fields = ("head_mean_gross_label", "all_mean_gross_label", "head_minus_all", "head_new_fraction")
        means = {}
        for field in fields:
            values = [row[field] for row in rows if row[field] is not None]
            means[field] = math.fsum(values)/len(values) if values else None
        result[name] = {"days": len(rows), "means": means, "daily": rows}
    return {"state": "SCORE_ONLY_GROSS_PRICE_WINDOW_DIAGNOSTICS", "head_is_actual_portfolio": False,
            "membership_uses_future_labels": False, "label": label_descriptor(spec["label_id"]),
            "segments": result}
