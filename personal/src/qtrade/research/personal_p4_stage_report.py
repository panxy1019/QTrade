"""Read-only P4 stage research over committed PAPER prefixes and received labels.

Reuse the observation projections and frozen-cohort diagnostics. Cash constraints
follow personal_p4_research.cash_attribution's saved decision and close clocks.
The report reads existing evidence and creates one independent output directory.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Any

from qtrade.research.dynamic_pool import _source_rows, valid_bar
from qtrade.research.personal.contract import digest
from qtrade.research.personal_forward_signals import session_time, timestamp
from qtrade.research.personal_p3_daily import last_closed
from qtrade.research.personal_p3_paper import ACCOUNT_ID, CANDIDATE_ACCOUNT_ID
from qtrade.research.personal_p4_daily import load_config, shared_bundle
from qtrade.research.personal_p4_execution_diagnostics import affordability_h5, execution_rows
from qtrade.research.personal_p4_observation import (
    _comparison,
    _daily,
    _number,
    _signals,
    account_read_only,
)
from qtrade.research.personal_p4_signal_diagnostics import _summary, diagnose_snapshot
from qtrade.research.personal_source_observations import clock_now, read_pinned, require, safe_path

SCHEMA = "qtrade.personal-p4-stage-report.v1"
HEAD_BENCHMARK = "sh.510300"
HISTORICAL_REFERENCES = (
    "research/PERSONAL_P4_FACTOR_FINAL_ATTRIBUTION_20261116.json",
    "research/reversal-repair-v3/summary-base/result.json",
    "research/reversal-repair-v3/stress-selection.json",
)


def _view(snapshot: dict[str, Any], as_of: str, start: str | None) -> dict[str, Any]:
    """Remove later decisions before the shared signal readers associate risk."""
    view = deepcopy(snapshot)
    state = view["state"]
    state["completed_sessions"] = [day for day in state["completed_sessions"] if day <= as_of]
    checkpoint = state.get("checkpoint")
    if checkpoint is not None:
        for key in ("positions", "risk", "decisions", "orders"):
            checkpoint[key] = [row for row in checkpoint[key] if row["session"] <= as_of]
        checkpoint["accounting"]["daily"] = [
            row for row in checkpoint["accounting"].get("daily", []) if row["session"] <= as_of
        ]
    view["intents"] = [row for row in view["intents"] if row["signal_session"] <= as_of
                       and (start is None or row["execution_session"] >= start)]
    return view


def _risk_group(value: Any) -> str:
    return ("ACCEPTS_NEW_RISK" if value is True else
            "BLOCKS_NEW_RISK" if value is False else "DECISION_UNOBSERVED")


def _mean(values: list[float | None]) -> float | None:
    return None if not values or None in values else math.fsum(values) / len(values)


def _benchmark_open(source: Path, session: str, next_session: str | None,
                    intent: dict[str, Any] | None, pins: dict[str, str]) -> dict[str, Any]:
    """Verify the ETF collection bytes bound to the candidate's same-day frozen intent."""
    proof: dict[str, Any] = {"state": "ACCOUNT_ANCHOR_UNAVAILABLE", "hfq_open": None}
    if intent is None or intent["execution_session"] != next_session:
        return proof
    try:
        path = source / "collection" / session / f"{HEAD_BENCHMARK}.json"
        market = intent["market_filter_observation"]
        expected = market["used_inputs"][str(path)]
        require(isinstance(expected, str) and len(expected) == 64
                and all(char in "0123456789abcdef" for char in expected),
                "P4_STAGE_BENCHMARK_ANCHOR_SHA256")
        available, ready = timestamp(market["available_at"]), timestamp(intent["data_ready_at"])
        frozen = timestamp(intent["frozen_at"])
        require(market["signal_session"] == session and market["closes"][-1]["session"] == session
                and session_time(session, 15) <= available <= ready
                <= timestamp(intent["signal_generated_at"]) <= frozen <= clock_now()
                and frozen < session_time(next_session, 9, 30), "P4_STAGE_BENCHMARK_ANCHOR_CLOCK")
        proof.update(state="COLLECTION_UNAVAILABLE", collection_path=str(path),
                     expected_collection_sha256=expected, intent_id=intent["intent_id"],
                     signal_data_sha256=intent["data_pin"])
        record, actual = read_pinned(path)
        pins[str(path)] = actual
        if actual != expected:
            proof["state"] = "COLLECTION_PIN_MISMATCH"
            return proof
        proof["state"] = "HFQ_OPEN_UNAVAILABLE"
        capture = record["observations"]["hfq"]
        require(record["instrument"] == HEAD_BENCHMARK and record["session"] == session
                and record["state"] == "OBSERVED"
                and capture["schema_version"] == "qtrade.dynamic-pool-source.v1",
                "P4_STAGE_BENCHMARK_CAPTURE")
        require(session_time(session, 15) <= timestamp(capture["query_started_at"])
                <= timestamp(capture["observed_at"]) <= timestamp(capture["system_available_at"])
                <= timestamp(record["observed_at"]) <= available, "P4_STAGE_BENCHMARK_CLOCK")
        raw = _source_rows(record["observations"]["raw"], code=HEAD_BENCHMARK,
                           start=session, end=session, adjustflag="3")[session]
        require(raw["tradestatus"] == "1"
                and float(raw["close"]) == float(market["closes"][-1]["close"]),
                "P4_STAGE_BENCHMARK_FROZEN_CLOSE")
        row = _source_rows(capture, code=HEAD_BENCHMARK, start=session, end=session,
                           adjustflag="1").get(session)
        if (row is not None and row["adjustflag"] == "1"
                and row["tradestatus"] == "1" and valid_bar(row)):
            proof.update(state="VERIFIED", hfq_open=float(row["open"]))
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError):
        # An unverified benchmark endpoint cannot support a relative return.
        pass
    return proof


def _add_benchmark(rows: list[dict[str, Any]], source: Path, as_of: str,
                   candidate: dict[str, Any]) -> dict[str, Any]:
    sessions = candidate["config"]["calendar"]
    following = dict(zip(sessions[:-1], sessions[1:], strict=True))
    confirmed = set(candidate["state"]["completed_sessions"])
    intents = defaultdict(list)
    for intent in candidate["intents"]:
        if intent["signal_session"] in confirmed:
            intents[intent["signal_session"]].append(intent)
    evidence, pins = {}, {}
    for row in rows:
        entry, endpoint = row["entry_session"], row["endpoint_session"]
        value = None
        if endpoint is None or entry is None:
            status = "CALENDAR_ENDPOINT_UNKNOWN"
        elif (row["execution_session"] != entry
              or timestamp(row["frozen_at"]) >= session_time(entry, 9, 30)):
            status = "SIGNAL_EXECUTION_WINDOW_MISMATCH"
        elif endpoint > as_of:
            status = "ENDPOINT_NOT_OBSERVED"
        else:
            for day in (entry, endpoint):
                if day not in evidence:
                    choices = intents[day]
                    evidence[day] = _benchmark_open(source, day, following.get(day),
                                                    choices[0] if len(choices) == 1 else None, pins)
            entry_open, exit_open = (evidence[day]["hfq_open"] for day in (entry, endpoint))
            if entry_open is None:
                status = "ENTRY_HFQ_OPEN_UNAVAILABLE"
            elif exit_open is None:
                status = "EXIT_HFQ_OPEN_UNAVAILABLE"
            else:
                value = _number(exit_open / entry_open - 1)
                status = "MATURE" if value is not None else "RETURN_UNAVAILABLE"
        gross = row["gross_h5_return"]
        row.update(benchmark_h5_status=status, benchmark_gross_h5=value,
                   head_minus_benchmark_gross_h5=gross - value if gross is not None
                   and value is not None else None)
    return {"instrument": HEAD_BENCHMARK.replace(".", "").upper(),
            "session_anchors": evidence, "input_sha256": pins}


def _heads(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["account_id"], row["top_n"],
                 _risk_group(row["risk_accepts_new_at_decision"]))].append(row)
    result = []
    for (account, top_n, risk), group in sorted(grouped.items()):
        days = defaultdict(list)
        for row in group:
            days[row["signal_session"]].append(row)
        daily_means, daily_positive, benchmark_means, daily_excess = [], [], [], []
        for day_rows in days.values():
            values = [row["gross_h5_return"] for row in day_rows if row["maturity"] == "MATURE"]
            benchmark = day_rows[0]["benchmark_gross_h5"]
            if benchmark is not None:
                benchmark_means.append(benchmark)
            if values:
                daily_mean = math.fsum(values) / len(values)
                daily_means.append(daily_mean)
                daily_positive.append(sum(value > 0 for value in values) / len(values))
                if benchmark is not None:
                    daily_excess.append(daily_mean - benchmark)
        missing = Counter(row["unavailable_reason"] for row in group
                          if row["maturity"] != "MATURE")
        result.append({
            "account_id": account, "top_n": top_n, "risk_group": risk,
            "signal_start_session": min(days), "signal_end_session": max(days),
            "signal_days": len(days), "defined_head_days": len(daily_means),
            "frozen_head_members": len(group),
            "mature_label_count": sum(row["maturity"] == "MATURE" for row in group),
            "missing_or_unmature_label_count": sum(missing.values()),
            "missing_label_reasons": dict(sorted(missing.items())),
            "mean_daily_head_gross_h5": _mean(daily_means),
            "mean_daily_positive_fraction": _mean(daily_positive),
            "defined_benchmark_days": len(benchmark_means),
            "matched_benchmark_days": len(daily_excess),
            "benchmark_h5_status_counts": dict(Counter(
                day_rows[0]["benchmark_h5_status"] for day_rows in days.values())),
            "mean_daily_benchmark_gross_h5": _mean(benchmark_means),
            "mean_daily_head_minus_benchmark_gross_h5": _mean(daily_excess),
        })
    return result


def _all_cash(position: dict[str, Any]) -> bool | None:
    """Zero equity and zero claims define a cash close; missing claims stay unknown."""
    stock = _number(position.get("market_value"))
    claims = [_number(position.get(key)) for key in (
        "dividend_receivable_cny", "bonus_receivable_value_cny", "settlement_receivable_cny",
    )]
    quantities = position.get("holdings")
    bonus = position.get("bonus_receivable_shares")
    if (stock is not None and stock > 0
            or any(value is not None and value > 0 for value in claims)
            or any(float(value) > 0 for value in (quantities or {}).values())
            or any(float(value) > 0 for value in (bonus or {}).values())):
        return False
    if (stock is None or None in claims or quantities is None
            or bonus is None):
        return None
    return (stock == 0 and all(value == 0 for value in claims)
            and not any(float(value) > 0 for value in quantities.values())
            and not any(float(value) > 0 for value in bonus.values()))


def _cash(snapshot: dict[str, Any], daily: list[dict[str, Any]], start: str | None,
          as_of: str) -> dict[str, Any]:
    """Count observed reasons; overlapping reasons receive no causal P&L allocation."""
    selected = [row for row in daily if start is None or row["session"] >= start]
    days = {row["session"] for row in selected}
    checkpoint = snapshot["state"].get("checkpoint") or {}
    positions = {row["session"]: row for row in checkpoint.get("positions", [])}
    decisions = [row for row in checkpoint.get("decisions", []) if row["session"] in days]
    risks = [row for row in checkpoint.get("risk", []) if row["session"] in days]
    orders = [row for row in checkpoint.get("orders", []) if row["session"] in days]
    cash_flags = {day: _all_cash(positions[day]) for day in sorted(days)}
    trailing = 0
    for value in reversed(list(cash_flags.values())):
        if value is not True:
            break
        trailing += 1
    exclusions, exclusion_days, cash_exclusions = Counter(), defaultdict(set), Counter()
    for decision in decisions:
        for item in decision.get("exclusions", []):
            reason = str(item["reason"])
            exclusions[reason] += 1
            exclusion_days[reason].add(decision["session"])
            if cash_flags[decision["session"]] is True:
                cash_exclusions[reason] += 1
    cash_fraction = [None if row["nav_cny"] is None or row["nav_cny"] <= 0
                     or row["cash_cny"] is None else row["cash_cny"] / row["nav_cny"]
                     for row in selected]
    fees = [_number(row.get("fee")) for row in orders]
    daily_fees = [row["transaction_fees_cny"] for row in selected]
    slippage = [_number(row.get("slippage_cost_cny")) for row in orders]
    blocked = [row for row in decisions if row.get("risk_accepts_new") is False]
    stop = [row for row in risks if row.get("stop_new") is True]
    return {
        "account_id": snapshot["config"]["account_id"],
        "start_session": min(days) if days else None, "end_session": max(days) if days else None,
        "evaluation_asof": as_of, "sessions": len(selected),
        "mean_cash_fraction": _mean(cash_fraction),
        "all_cash_closes": sum(value is True for value in cash_flags.values()),
        "unknown_cash_state_closes": sum(value is None for value in cash_flags.values()),
        "trailing_confirmed_all_cash_closes": trailing,
        "first_stop_new_close": stop[0]["session"] if stop else None,
        "stop_new_closes": len(stop),
        "first_blocked_new_risk_decision": blocked[0]["session"] if blocked else None,
        "blocked_new_risk_decisions": len(blocked),
        "accepts_new_risk_decisions": sum(row.get("risk_accepts_new") is True for row in decisions),
        "unknown_new_risk_decisions": len(days) - sum(
            row.get("risk_accepts_new") in (True, False) for row in decisions),
        "halted_closes": sum(row.get("halted") is True for row in risks),
        "data_pause_closes": sum(row.get("data_pause") is True for row in risks),
        "non_rebalance_decisions": sum(row.get("rebalance") is False for row in decisions),
        "risk_reason_counts": dict(Counter(row["reason"] for row in risks if row.get("reason"))),
        "exclusion_event_counts": dict(sorted(exclusions.items())),
        "exclusion_session_counts": {
            key: len(value) for key, value in sorted(exclusion_days.items())},
        "all_cash_exclusion_event_counts": dict(sorted(cash_exclusions.items())),
        "zero_fill_rejection_counts": dict(Counter(
            str(row["rejection"]) for row in orders
            if row.get("raw_shares") == 0 and row.get("rejection"))),
        "filled_orders": sum(float(row.get("raw_shares", 0)) > 0 for row in orders),
        "transaction_fees_cny": None if None in daily_fees else math.fsum(daily_fees),
        "order_fees_cny": None if None in fees else math.fsum(fees),
        "slippage_cost_cny": None if None in slippage else math.fsum(slippage),
        "attribution_scope": "OBSERVED_OVERLAPPING_REASONS_WITHOUT_COUNTERFACTUAL_PNL_ALLOCATION",
    }


def _holding(snapshot: dict[str, Any], start: str | None, as_of: str) -> dict[str, Any]:
    checkpoint = snapshot["state"].get("checkpoint") or {}
    fifo = checkpoint.get("fifo")
    closed = [] if fifo is None else [row for row in fifo["closed"]
                                      if (start is None or row["exit_session"] >= start)
                                      and row["exit_session"] <= as_of]
    shares = sum(row["raw_shares"] for row in closed)
    return {
        "account_id": snapshot["config"]["account_id"],
        "state": "AVAILABLE" if fifo is not None else "FIFO_UNAVAILABLE",
        "closed_batches": len(closed), "closed_raw_shares": shares,
        "raw_share_weighted_holding_sessions": None if not shares else
        sum(row["raw_shares"] * row["sessions"] for row in closed) / shares,
        "basis": "FULL_ENTRY_TO_EXIT_LIFETIME_FOR_EXITS_IN_REPORT_WINDOW",
    }


def _session_rows(daily: dict[str, list[dict[str, Any]]], heads: list[dict[str, Any]],
                  ic: list[dict[str, Any]], days: list[str]) -> list[dict[str, Any]]:
    result = []
    for account, values in daily.items():
        indexed = {row["session"]: row for row in values}
        for day in days:
            if day not in indexed:
                result.append({"account_id": account, "session": day,
                               "settlement_state": "PENDING", "reason": "NOT_YET_CONFIRMED"})
                continue
            row = indexed[day]
            selected = [head for head in heads if head["account_id"] == account
                        and head["execution_session"] == row["session"]]
            result.append({
                **row, "settlement_state": "SETTLED",
                "top3_mature_labels_asof_report": sum(
                    head["top_n"] == 3 and head["maturity"] == "MATURE"
                    for head in selected),
                "top5_mature_labels_asof_report": sum(
                    head["top_n"] == 5 and head["maturity"] == "MATURE"
                    for head in selected),
                "defined_ic_cohorts_asof_report": sum(
                    item["rank_ic"] is not None
                    for item in ic
                    if item["account_id"] == account
                    and item["execution_session"] == row["session"]),
            })
    return result


def _markdown(result: dict[str, Any]) -> str:
    lines = [f"P4第{result['target_sessions']}会话阶段研究报告", "",
             f"状态为{result['state']}，候选实际已确认{result['actual_completed_sessions']}会话，"
             f"本次报告包含{result['report_sessions']}会话，"
             f"评价截止{result['evaluation_asof']}。", "",
             "逐会话成熟样本数指该执行会话冻结信号cohort截至本报告日可评价的样本。"
             "头部收益和正收益占比先在信号日内计算，再跨日等权平均。H5窗口互相重叠。", "",
             "基准采用SH510300同一交易窗口的后复权开盘收益，超额按两边均有效的信号日等权。"
             "基准价格需要同日候选账户冻结意图中的采集哈希。顺延或开盘后冻结的信号保留毛H5。", "",
             "信号按执行会话不早于候选起点、信号日不晚于报告截止纳入。"
             "末日后待执行意图的决策风险组为DECISION_UNOBSERVED。", "",
             result["comparison"]["initial_holdings_note"], ""]
    execution = result["execution_diagnostics"]["sessions"]
    execution_days = [{**row, **(row["counts"] or {}),
                       "slot_ceiling_cny": row["budget"]["slot_ceiling_cny"]} for row in execution]
    execution_heads = [{"account_id": day["account_id"], "session": day["session"],
                        **row, **row["affordability"], **(row["buy"] or {})}
                       for day in execution for row in day["head"] or []]
    execution_orders = [{"account_id": day["account_id"], "session": day["session"], **order}
                        for day in execution for order in day["orders"] or []]
    mark_changes = [{"account_id": day["account_id"], **mark}
                    for day in execution for mark in day["no_fill_valuation"].get("positions", [])]
    mark_totals = [{"account_id": day["account_id"], "session": day["session"],
                    **day["no_fill_valuation"]} for day in execution
                   if day["settlement_state"] == "SETTLED"
                   and day["no_fill_valuation"]["state"] != "NOT_ZERO_FILLS"]
    tables = (
        ("信号观察窗口", result["account_signal_windows"], (
            "account_id", "signal_start_session", "signal_end_session", "signal_days",
            "head_mature_signal_days", "defined_ic_signal_days")),
        ("同期账户比较", result["comparison"]["accounts"], (
            "account_id", "opening_nav_cny", "closing_nav_cny", "net_profit_cny", "net_return",
            "common_max_drawdown", "account_max_drawdown", "transaction_fees_cny")),
        ("逐会话记录", result["daily_sessions"], (
            "account_id", "session", "settlement_state", "reason",
            "simulated_fill_count", "cash_cny", "stock_exposure",
            "top3_mature_labels_asof_report", "top5_mature_labels_asof_report")),
        ("已收到行情的未确认会话", result["pending_closed_sessions"], (
            "account_id", "session", "settlement_state", "reason")),
        ("冻结头部信号", result["head_summary"], (
            "account_id", "top_n", "risk_group", "defined_head_days", "mature_label_count",
            "mean_daily_head_gross_h5", "mean_daily_positive_fraction", "defined_benchmark_days",
            "matched_benchmark_days",
            "mean_daily_benchmark_gross_h5", "mean_daily_head_minus_benchmark_gross_h5")),
        ("信号到成交", execution_days, (
            "account_id", "signal_session", "session", "settlement_state", "native_rebalance",
            "slot_ceiling_cny", "frozen_slot_head_stocks", "affordable_slot_head_stocks",
            "unaffordable_slot_head_stocks", "unknown_slot_head_stocks", "order_count",
            "filled_order_count", "closing_cash_cny", "closing_holdings")),
        ("头部股票与原生委托", execution_heads, (
            "account_id", "session", "rank", "instrument", "in_slot_head", "prior_raw_close_cny",
            "one_lot_cost_cny", "status", "reason", "native_selected_before_affordability",
            "native_exclusions", "order_count", "filled_order_count")),
        ("实际模拟委托与成交", execution_orders, (
            "account_id", "session", "instrument", "direction", "requested_raw_shares",
            "raw_shares", "price", "trade_value", "fee", "rejection")),
        ("无成交日持仓估值", mark_changes, (
            "account_id", "prior_session", "session", "instrument", "quantity", "quantity_basis",
            "prior_close_mark_cny", "close_mark_cny", "mark_change_cny")),
        ("无成交日净值核对", mark_totals, (
            "account_id", "session", "state", "mark_change_cny", "nav_change_cny",
            "non_mark_nav_change_cny", "cash_change_cny")),
        ("按一手可负担性分组的头部H5", result["execution_diagnostics"]["affordability_h5"], (
            "account_id", "top_n", "risk_group", "affordability", "frozen_stock_signals",
            "mature_stock_signals",
            "pending_stock_signals", "unavailable_stock_signals", "mature_signal_days",
            "mean_daily_gross_h5", "matched_etf_signal_days", "mean_daily_gross_excess_h5")),
        ("全截面Rank IC", result["rank_ic_summary"], (
            "account_id", "cohort", "risk_group", "defined_ic_days", "valid_pairs",
            "missing_label_count", "mean_daily_rank_ic")),
        ("现金与决策约束", result["cash_and_constraints"], (
            "account_id", "all_cash_closes", "unknown_cash_state_closes", "mean_cash_fraction",
            "first_stop_new_close", "stop_new_closes", "first_blocked_new_risk_decision",
            "blocked_new_risk_decisions", "exclusion_event_counts",
            "zero_fill_rejection_counts")),
        ("持有期", result["holding_periods"], (
            "account_id", "state", "closed_batches", "closed_raw_shares",
            "raw_share_weighted_holding_sessions")),
    )
    for title, rows, fields in tables:
        lines.extend([title, "", "| " + " | ".join(fields) + " |",
                      "| " + " | ".join("---" for _ in fields) + " |"])
        for row in rows:
            values = ["待观察" if row.get(key) is None else
                      json.dumps(row[key], ensure_ascii=False, sort_keys=True)
                      for key in fields]
            lines.append("| " + " | ".join(value.replace("|", "\\|") for value in values) + " |")
        lines.append("")
    lines.extend([
        "净收益取期末NAV减实际期初NAV，费用与滑点已包含在NAV中。"
        "原因计数可重叠，描述所存决策和收盘状态。", "",
        "可负担以冻结RAW前收、100股、冻结滑点与买入费用测算。名额上限按股票计数，"
        "实际委托、成交按订单计数。持仓名额、风险、现金裁剪和开盘限制由原生记录另列。"
        "H5组按股票信号列覆盖，按信号日等权，避免把重叠窗口视为独立样本。", "",
        f"历史结论引用状态为{result['historical_context']['state']}。"
        "各来源pin、原账户快照身份、逐日IC及缺标签原因保存在result.json。", "",
        "模型FIT0，处理器FIT0，新增经济实验0。",
    ])
    return "\n".join(lines) + "\n"


def summarize_stage(config_path: Path, config_sha256: str, sessions: int,
                    output: Path) -> dict[str, Any]:
    """Create a new report, bounded by the candidate's Nth committed real session."""
    require(sessions in (5, 10, 20), "P4_STAGE_SESSION_TARGET")
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    config_path, output = safe_path(config_path), safe_path(output)
    raw, config_pin = read_pinned(config_path, config_sha256)
    roots = {key: safe_path(Path(raw[key])) for key in (
        "source_daily_root", "control_paper_root", "paper_root",
    )}
    safe_path(Path(raw["p4_root"]))
    require(not output.exists() and all(
        not left.is_relative_to(right) and not right.is_relative_to(left)
        for left, right in combinations([output, *roots.values()], 2)),
        "P4_STAGE_NEW_DISJOINT_OUTPUT")
    config_inputs = {str(config_path): config_pin}
    for key in ("calendar", "parent_contract", "benchmark_result"):
        path = safe_path(Path(raw[key]["path"]))
        _, pin = read_pinned(path, raw[key]["sha256"])
        require(not path.is_relative_to(output), "P4_STAGE_OUTPUT_INPUT_ALIAS")
        config_inputs[str(path)] = pin
    config = load_config(config_path)
    source = roots["source_daily_root"]
    state_path = source / "state.json"
    source_state, state_pin = read_pinned(state_path)
    source_asof = source_state["last_session"]
    closed = last_closed(config["sessions"], clock_now())
    require(closed is not None and source_asof in config["sessions"] and source_asof <= closed,
            "P4_STAGE_FUTURE_SOURCE")
    bundle = shared_bundle(source, source_asof)
    bundle_root = safe_path(Path(bundle["root"]))
    manifest_path = bundle_root / "manifest.json"
    read_pinned(manifest_path, bundle["manifest_pin"])
    files = {code.replace(".", "").upper(): safe_path(Path(path))
             for code, path in bundle["history_files"].items()}
    require(len(files) == len(bundle["history_files"]), "P4_STAGE_HISTORY_SYMBOLS")
    require(all(not path.is_relative_to(output) for path in files.values()),
            "P4_STAGE_OUTPUT_INPUT_ALIAS")
    snapshots = {account: account_read_only(roots[key], include_settlements=True)
                 for account, key in ((ACCOUNT_ID, "control_paper_root"),
                                      (CANDIDATE_ACCOUNT_ID, "paper_root"))}
    settlements = {account: snapshot.pop("settlements") for account, snapshot in snapshots.items()}
    for account, snapshot in snapshots.items():
        require(snapshot["config"]["account_id"] == account, "P4_STAGE_ACCOUNT_ID")
        require(all(day <= source_asof for day in snapshot["state"]["completed_sessions"]),
                "P4_STAGE_FUTURE_ACCOUNT")
    completed = snapshots[CANDIDATE_ACCOUNT_ID]["state"]["completed_sessions"]
    prefix = completed[:sessions]
    as_of = prefix[-1] if prefix else source_asof
    start = prefix[0] if prefix else snapshots[CANDIDATE_ACCOUNT_ID]["state"].get("start_session")
    views = {account: _view(snapshot, as_of, start) for account, snapshot in snapshots.items()}
    daily = {account: _daily(view, as_of) for account, view in views.items()}
    mature_codes = set()
    for view in views.values():
        calendar = view["config"]["calendar"]
        for intent in view["intents"]:
            offset = calendar.index(intent["signal_session"])
            if offset + 6 < len(calendar) and calendar[offset + 6] <= as_of:
                mature_codes.update(row["instrument"] for row in intent["predictions"])
    usable = {code: path for code, path in files.items()
              if code not in mature_codes or path.is_file()}
    cache, heads, ic = {}, [], []
    for view in views.values():
        heads.extend(_signals(view, usable, as_of, cache))
        ic.extend(diagnose_snapshot(view, usable, as_of, history_cache=cache))
    benchmark = _add_benchmark(heads, source, as_of, views[CANDIDATE_ACCOUNT_ID])
    history = {code: {"path": str(files[code]), "sha256": values[1]}
               for code, values in sorted(cache.items())}
    historical, missing_historical = [], []
    for name in HISTORICAL_REFERENCES:
        path = safe_path(Path(raw["p4_root"]) / name)
        if path.is_file():
            _, pin = read_pinned(path)
            historical.append({"path": str(path), "sha256": pin})
        else:
            missing_historical.append(str(path))
    for path, pin in {**config_inputs, **benchmark["input_sha256"], str(state_path): state_pin,
                      str(manifest_path): bundle["manifest_pin"],
                      **{item["path"]: item["sha256"]
                         for item in [*history.values(), *historical]}}.items():
        require(sha256(Path(path).read_bytes()).hexdigest() == pin, "P4_STAGE_INPUT_CHANGED")
    accounts = {
        account: {"root": str(roots[key]), "snapshot_sha256": digest(snapshots[account]),
                  "account_config_id": digest(snapshots[account]["config"]),
                  "checkpoint_id": snapshots[account]["state"].get("checkpoint_id"),
                  "analysis_view_sha256": digest(views[account]),
                  "analysis_decisions_through": as_of}
        for account, key in ((ACCOUNT_ID, "control_paper_root"),
                             (CANDIDATE_ACCOUNT_ID, "paper_root"))
    }
    windows = []
    for account in views:
        account_ic = [row for row in ic if row["account_id"] == account]
        signal_days = sorted({row["signal_session"] for row in account_ic})
        windows.append({
            "account_id": account, "signal_days": len(signal_days),
            "signal_start_session": signal_days[0] if signal_days else None,
            "signal_end_session": signal_days[-1] if signal_days else None,
            "head_mature_signal_days": len({row["signal_session"] for row in heads
                                            if row["account_id"] == account
                                            and row["maturity"] == "MATURE"}),
            "defined_ic_signal_days": len({row["signal_session"] for row in account_ic
                                           if row["rank_ic"] is not None}),
        })
    report_days = [day for day in config["sessions"] if start and start <= day <= as_of]
    pending_end = as_of if len(completed) >= sessions else source_asof
    if start is not None:
        target_window = config["sessions"][config["sessions"].index(start):][:sessions]
        pending_end = min(pending_end, target_window[-1])
    pending = [
        {"account_id": account, "session": day, "settlement_state": "PENDING",
         "reason": snapshot["state"].get("operational_block") or "NOT_YET_CONFIRMED"}
        for account, snapshot in snapshots.items() for day in config["sessions"]
        if start and start <= day <= pending_end
        and day not in snapshot["state"]["completed_sessions"]]
    execution = [row for account, view in views.items() for row in execution_rows(
        view, daily[account], settlements[account], report_days + [
            entry["session"] for entry in pending if entry["account_id"] == account])]
    body = {
        "schema_version": SCHEMA,
        "state": "COMPLETED" if len(completed) >= sessions else "WAITING",
        "waiting_reason": None if len(completed) >= sessions else "REAL_SESSION_TARGET_NOT_REACHED",
        "target_sessions": sessions, "actual_completed_sessions": len(completed),
        "completion_basis": "CANDIDATE_CONFIRMED_SESSIONS",
        "report_sessions": len(prefix), "remaining_sessions": max(0, sessions - len(completed)),
        "candidate_start_session": start,
        "candidate_stage_end": as_of if len(completed) >= sessions else None,
        "evaluation_asof": as_of, "latest_received_session": source_asof,
        "source_available_at": bundle["observed_at"],
        "source": {"state_path": str(state_path), "state_sha256": state_pin,
                   "manifest_path": str(manifest_path), "manifest_sha256": bundle["manifest_pin"],
                   "bundle_sha256": digest(bundle)},
        "config_inputs": config_inputs, "account_snapshots": accounts,
        "comparison": _comparison(daily),
        "daily_sessions": _session_rows(daily, heads, ic, report_days if prefix else []),
        "pending_closed_sessions": pending,
        "signal_window": {"execution_session_from": start, "signal_session_through": as_of,
                          "future_execution_risk_group": "DECISION_UNOBSERVED"},
        "account_signal_windows": windows,
        "maturity_count_basis": "EXECUTION_SESSION_FROZEN_COHORT_EVALUATED_AT_REPORT_ASOF",
        "head_daily": heads, "head_summary": _heads(heads),
        "head_benchmark": benchmark,
        "execution_diagnostics": {
            "sessions": execution, "affordability_h5": affordability_h5(heads, execution),
            "budget_basis": "PREOPEN_REFERENCE_SLOT_CEILING_ONLY",
            "comparative_h5_basis": "DAILY_EQUAL_MEANS_WITHIN_AFFORDABILITY_GROUP",
            "lot_unit_raw_shares": 100,
        },
        "rank_ic_daily": ic, "rank_ic_summary": _summary(ic),
        "cash_and_constraints": [_cash(view, daily[account], start, as_of)
                                 for account, view in views.items()],
        "holding_periods": [_holding(view, start, as_of) for view in views.values()],
        "history_inputs": history,
        "historical_context": {"state": "ATTACHED" if historical else "NOT_ATTACHED",
                               "references": historical,
                               "missing_references": missing_historical},
        "aggregation": "DAILY_EQUAL_MEANS_OVERLAPPING_H5_WINDOWS",
        "label": "HFQ_OPEN(t+6)/HFQ_OPEN(t+1)-1",
        "model_fit_count": 0, "processor_fit_count": 0, "new_economic_paths": 0,
        "live_trading_enabled": False, "broker_orders_enabled": False,
        "online_auto_retraining": False,
    }
    result = {**body, "report_id": digest(body)}
    output.mkdir(parents=True)
    (output / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n",
        encoding="utf-8")
    (output / "report.md").write_text(_markdown(result), encoding="utf-8")
    return result
