"""Read-only PAPER snapshots and public P4 observation exports.

Reuse audit: the PAPER reader already verifies document and checkpoint digests.
This module invokes those readers inside a SQLite read transaction. It projects
the saved native accounting, decisions and prospective intent order without
opening a writer, rerunning execution or reconstructing an account.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import sqlite3
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import require
from qtrade.research.personal_p3_paper import (
    ACCOUNT_ID,
    CANDIDATE_ACCOUNT_ID,
    _active_intents,
    _configuration,
    _document,
    _state,
)

DAILY_FIELDS = (
    "account_id",
    "session",
    "opening_nav_cny",
    "opening_cash_cny",
    "opening_stock_market_value_cny",
    "nav_cny",
    "cash_cny",
    "stock_market_value_cny",
    "stock_exposure",
    "transaction_fees_cny",
    "cumulative_transaction_fees_cny",
    "drawdown",
    "risk_stop_new",
    "risk_halted",
    "risk_reason",
    "holdings_count",
    "risk_accepts_new_at_decision",
    "target_entry_exposure",
    "mark_only",
    "native_order_count",
    "simulated_fill_count",
    "rejected_order_count",
)
TRADE_FIELDS = (
    "account_id",
    "session",
    "order_id",
    "instrument",
    "direction",
    "requested_raw_shares",
    "raw_shares",
    "price",
    "raw_reference_open",
    "trade_value",
    "fee",
    "slippage_cost_cny",
    "rejection",
    "exit_reason",
)
SIGNAL_FIELDS = (
    "account_id",
    "intent_id",
    "signal_session",
    "execution_session",
    "frozen_at",
    "top_n",
    "rank",
    "instrument",
    "score",
    "entry_session",
    "endpoint_session",
    "evaluation_asof",
    "maturity",
    "unavailable_reason",
    "entry_hfq_open",
    "endpoint_hfq_open",
    "gross_h5_return",
    "risk_accepts_new_at_decision",
    "history_sha256",
)


def account_read_only(root: Path, *, include_settlements: bool = False) -> dict[str, Any]:
    """Return one digest-checked SQLite snapshot, preserving the account files."""
    root = Path(root).resolve()
    path = root / "account.sqlite3"
    require(path.is_file() and not path.is_symlink(), "P4_OBSERVATION_ACCOUNT_REQUIRED")
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        connection.execute("BEGIN")
        state = _state(connection)
        config = _configuration(connection, state)
        require(config is not None, "P4_OBSERVATION_CONFIG_REQUIRED")
        for flag in ("live_trading_enabled", "broker_orders_enabled", "online_auto_retraining"):
            require(config.get(flag) is False, "P4_OBSERVATION_CLOSED_CONTROLS")
        intents = _active_intents(connection, state)
        for intent in intents:
            require(isinstance(intent, dict), "P4_OBSERVATION_ACTIVE_INTENT_REQUIRED")
            require(
                intent["account_id"] == config["account_id"]
                and intent.get("live_trading_enabled") is False,
                "P4_OBSERVATION_INTENT_ACCOUNT",
            )
            require(
                intent["intent_id"]
                == digest({key: value for key, value in intent.items() if key != "intent_id"}),
                "P4_OBSERVATION_INTENT_ID",
            )
        snapshot = {"state": state, "config": config, "intents": intents}
        if include_settlements:
            snapshot["settlements"] = {
                day: receipt for day in state["completed_sessions"]
                if (receipt := _document(connection, "settlement", day)) is not None
            }
        return snapshot
    finally:
        connection.close()


def _number(value: Any) -> float | None:
    if value is None:
        return None
    require(type(value) in (int, float, str), "P4_OBSERVATION_NUMERIC_TYPE")
    result = float(value)
    require(math.isfinite(result), "P4_OBSERVATION_FINITE_NUMBER")
    return result


def _daily(snapshot: dict[str, Any], as_of: str | None) -> list[dict[str, Any]]:
    state, config = snapshot["state"], snapshot["config"]
    checkpoint = state.get("checkpoint")
    completed = state["completed_sessions"]
    require(completed == sorted(set(completed)), "P4_OBSERVATION_COMPLETED_SESSIONS")
    if checkpoint is None:
        require(not completed, "P4_OBSERVATION_CHECKPOINT_REQUIRED")
        return []
    positions, risk_rows = checkpoint["positions"], checkpoint["risk"]
    require(
        [row["session"] for row in positions] == completed == [row["session"] for row in risk_rows],
        "P4_OBSERVATION_NATIVE_CLOCK",
    )
    accounting_rows = checkpoint["accounting"].get("daily", [])
    accounting = {row["session"]: row for row in accounting_rows}
    require(len(accounting) == len(accounting_rows), "P4_OBSERVATION_ACCOUNTING_SESSIONS")
    action_accounting = (
        checkpoint["accounting"].get("schema_version")
        == "qtrade.personal-native-action-accounting.v2"
    )
    decisions = {row["session"]: row for row in checkpoint["decisions"]}
    cumulative_fees: float | None = 0.0
    rows = []
    for index, (position, risk) in enumerate(zip(positions, risk_rows, strict=True)):
        day = position["session"]
        ledger = accounting.get(day, {})
        opening, opening_cash = (
            _number(ledger.get("opening_nav")),
            _number(ledger.get("opening_cash")),
        )
        opening_market = (
            None if opening is None or opening_cash is None else opening - opening_cash
        )
        if action_accounting and ledger:
            # Action v2 records closes. Openings precede this session's credits and trades.
            if index:
                previous = positions[index - 1]
                opening = _number(previous["net_asset_value"])
                opening_cash = _number(previous["cash"])
                opening_market = _number(previous["market_value"])
            else:
                opening = opening_cash = _number(
                    config.get("execution_contract", {}).get("initial_cash_cny")
                )
                opening_market = 0.0 if opening is not None else None
        nav, cash = _number(position["net_asset_value"]), _number(position["cash"])
        market_value, fees = _number(position["market_value"]), _number(ledger.get("fees"))
        cumulative_fees = (
            None if fees is None or cumulative_fees is None else cumulative_fees + fees
        )
        decision = decisions.get(day, {})
        orders = [order for order in checkpoint["orders"] if order["session"] == day]
        if as_of is not None and day > as_of:
            continue
        rows.append(
            {
                "account_id": config["account_id"],
                "session": day,
                "opening_nav_cny": opening,
                "opening_cash_cny": opening_cash,
                "opening_stock_market_value_cny": opening_market,
                "nav_cny": nav,
                "cash_cny": cash,
                "stock_market_value_cny": market_value,
                "stock_exposure": None
                if nav is None or nav <= 0 or market_value is None
                else market_value / nav,
                "transaction_fees_cny": fees,
                "cumulative_transaction_fees_cny": cumulative_fees,
                "drawdown": _number(risk.get("drawdown")),
                "risk_stop_new": risk.get("stop_new"),
                "risk_halted": risk.get("halted"),
                "risk_reason": risk.get("reason"),
                "holdings_count": sum(
                    float(quantity) > 0 for quantity in position["holdings"].values()
                ),
                "risk_accepts_new_at_decision": decision.get("risk_accepts_new"),
                "target_entry_exposure": decision.get("target_entry_exposure"),
                "mark_only": day in state.get("mark_only_sessions", []),
                "native_order_count": len(orders),
                "simulated_fill_count": sum(
                    float(order.get("raw_shares", 0)) > 0 for order in orders
                ),
                "rejected_order_count": sum(bool(order.get("rejection")) for order in orders),
            }
        )
    return rows


def _comparison(daily: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    indexed = {account: {row["session"]: row for row in rows} for account, rows in daily.items()}
    common = sorted(set(indexed[ACCOUNT_ID]) & set(indexed[CANDIDATE_ACCOUNT_ID]))
    result = {
        "schema_version": "qtrade.personal-p4-comparison.v1",
        "state": "WAITING_COMMON_SESSIONS",
        "start_session": common[0] if common else None,
        "end_session": common[-1] if common else None,
        "common_sessions": len(common),
        "accounts": [],
        "initial_holdings_note": (
            "候选从自身首日空仓起步，控制账户可能已有持仓。共同起点股票市值待真实账本核对。"
        ),
    }
    for account in (ACCOUNT_ID, CANDIDATE_ACCOUNT_ID):
        if not common:
            continue
        rows = [indexed[account][day] for day in common]
        opening, closing = rows[0]["opening_nav_cny"], rows[-1]["nav_cny"]
        complete = opening is not None and opening > 0 and closing is not None
        high_water = opening if complete else None
        maximum_drawdown = 0.0 if complete else None
        for row in rows:
            if high_water is None or row["nav_cny"] is None:
                maximum_drawdown = None
                break
            high_water = max(high_water, row["nav_cny"])
            maximum_drawdown = max(maximum_drawdown or 0.0, 1 - row["nav_cny"] / high_water)
        exposures = [row["stock_exposure"] for row in rows]
        fees = [row["transaction_fees_cny"] for row in rows]
        drawdowns = [row["drawdown"] for row in daily[account]]
        result["accounts"].append(
            {
                "account_id": account,
                "opening_nav_cny": opening,
                "opening_stock_market_value_cny": rows[0]["opening_stock_market_value_cny"],
                "closing_nav_cny": closing,
                "net_profit_cny": closing - opening if complete else None,
                "net_return": closing / opening - 1 if complete else None,
                "common_max_drawdown": maximum_drawdown,
                "account_max_drawdown": None if None in drawdowns else max(drawdowns, default=0),
                "mean_stock_exposure": None
                if None in exposures
                else math.fsum(exposures) / len(rows),
                "transaction_fees_cny": None if None in fees else math.fsum(fees),
            }
        )
    if common:
        if all(
            row["opening_nav_cny"] is not None
            and row["opening_nav_cny"] > 0
            and row["closing_nav_cny"] is not None
            for row in result["accounts"]
        ):
            result["state"] = "COMPLETED"
        else:
            result["pending_reason"] = "COMMON_OPENING_OR_CLOSING_NAV_UNAVAILABLE"
        values = [row["opening_stock_market_value_cny"] for row in result["accounts"]]
        shown = ["待核对" if value is None else f"{value:.2f}元" for value in values]
        result["initial_holdings_note"] = (
            f"共同起点前控制股票市值{shown[0]}，候选股票市值{shown[1]}。"
            "两账户各自从3万元起步，候选初始空仓，控制可继承既有持仓。"
        )
    return result


def _signals(
    snapshot: dict[str, Any],
    history_files: dict[str, Any],
    as_of: str | None,
    history_cache: dict[str, Any],
) -> list[dict[str, Any]]:
    config = snapshot["config"]
    calendar = config["calendar"]
    decisions = {
        row["session"]: row
        for row in (snapshot["state"].get("checkpoint") or {}).get("decisions", [])
    }
    rows = []
    for intent in snapshot["intents"]:
        signal = intent["signal_session"]
        if as_of is not None and signal > as_of:
            continue
        require(signal in calendar, "P4_OBSERVATION_SIGNAL_CALENDAR")
        offset = calendar.index(signal)
        entry = calendar[offset + 1] if offset + 1 < len(calendar) else None
        endpoint = calendar[offset + 6] if offset + 6 < len(calendar) else None
        scores = {row["instrument"]: row for row in intent["predictions"]}
        ranked = intent["ranked_eligible_instruments"][:5]
        require(
            len(set(ranked)) == len(ranked)
            and all(code in scores and scores[code]["state"] == "ELIGIBLE" for code in ranked),
            "P4_OBSERVATION_FROZEN_RANKING",
        )
        # Selection is fixed before either endpoint price or maturity is read.
        for top_n in (3, 5):
            for rank, instrument in enumerate(ranked[:top_n], 1):
                label = {
                    "maturity": "NOT_MATURE",
                    "unavailable_reason": "ENDPOINT_NOT_OBSERVED",
                    "entry_hfq_open": None,
                    "endpoint_hfq_open": None,
                    "gross_h5_return": None,
                    "history_sha256": None,
                }
                if endpoint is None:
                    label.update(
                        maturity="UNAVAILABLE", unavailable_reason="CALENDAR_ENDPOINT_UNKNOWN"
                    )
                elif as_of is not None and endpoint <= as_of:
                    label = _mature_label(instrument, entry, endpoint, history_files, history_cache)
                rows.append(
                    {
                        "account_id": config["account_id"],
                        "intent_id": intent["intent_id"],
                        "signal_session": signal,
                        "execution_session": intent["execution_session"],
                        "frozen_at": intent["frozen_at"],
                        "top_n": top_n,
                        "rank": rank,
                        "instrument": instrument,
                        "score": _number(scores[instrument]["score"]),
                        "entry_session": entry,
                        "endpoint_session": endpoint,
                        "evaluation_asof": as_of,
                        "risk_accepts_new_at_decision": decisions.get(
                            intent["execution_session"], {}
                        ).get("risk_accepts_new"),
                        **label,
                    }
                )
    return rows


def _mature_label(
    instrument: str, entry: str, endpoint: str, files: dict[str, Any], cache: dict[str, Any]
) -> dict[str, Any]:
    import pandas as pd

    result = {
        "maturity": "UNAVAILABLE",
        "unavailable_reason": "HISTORY_OR_ENDPOINT_UNAVAILABLE",
        "entry_hfq_open": None,
        "endpoint_hfq_open": None,
        "gross_h5_return": None,
        "history_sha256": None,
    }
    if instrument not in files:
        return result
    if instrument not in cache:
        path = Path(files[instrument])
        pin = sha256(path.read_bytes()).hexdigest()
        frame = pd.read_parquet(path)
        require({"date", "instrument", "hfq_open"} <= set(frame), "P4_OBSERVATION_HISTORY_FIELDS")
        require(
            frame["date"].tolist() == sorted(set(frame["date"]))
            and {str(code).replace(".", "").upper() for code in frame["instrument"]}
            == {instrument},
            "P4_OBSERVATION_HISTORY_GRID",
        )
        require(pin == sha256(path.read_bytes()).hexdigest(), "P4_OBSERVATION_HISTORY_CHANGED")
        cache[instrument] = (frame.set_index("date"), pin)
    frame, pin = cache[instrument]
    result["history_sha256"] = pin
    prices = []
    for day in (entry, endpoint):
        if day not in frame.index:
            return result
        row = frame.loc[day]
        if any(
            pd.isna(row[field]) or not bool(row[field])
            for field in ("raw_valid", "adjustment_valid")
            if field in row
        ):
            return result
        price = row["hfq_open"]
        if pd.isna(price) or not math.isfinite(float(price)) or float(price) <= 0:
            return result
        prices.append(float(price))
    result.update(
        maturity="MATURE",
        unavailable_reason=None,
        entry_hfq_open=prices[0],
        endpoint_hfq_open=prices[1],
        gross_h5_return=prices[1] / prices[0] - 1,
    )
    return result


def _publish(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid4().hex)
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _csv(fields: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _milestones(
    root: Path, daily: dict[str, list[dict[str, Any]]], signals: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    candidate = daily[CANDIDATE_ACCOUNT_ID]
    result = []
    for count in (5, 10, 20):
        path = root / "observation" / f"milestone-{count}.md"
        if len(candidate) >= count and not path.exists():
            prefix = candidate[:count]
            end = prefix[-1]["session"]
            opening, closing = prefix[0]["opening_nav_cny"], prefix[-1]["nav_cny"]
            profit = None if opening is None or closing is None else closing - opening
            fee_values = [row["transaction_fees_cny"] for row in prefix]
            exposure_values = [row["stock_exposure"] for row in prefix]
            drawdowns = [row["drawdown"] for row in prefix]
            fees = "待核对" if None in fee_values else f"{math.fsum(fee_values):.2f}元"
            exposure = (
                "待核对"
                if None in exposure_values
                else f"{math.fsum(exposure_values) / count * 100:.2f}%"
            )
            drawdown = "待核对" if None in drawdowns else f"{max(drawdowns) * 100:.2f}%"
            mature = [
                row
                for row in signals
                if row["maturity"] == "MATURE" and row["endpoint_session"] <= end
            ]
            text = (
                f"# P4第{count}个真实结算会话\n\n"
                f"候选实际前缀为{prefix[0]['session']}至{end}，已结算{count}个会话。\n\n"
                f"候选账本前缀SHA256为 `{digest(prefix)}`。\n\n"
                f"前缀净收益为{'待核对' if profit is None else f'{profit:.2f}元'}。"
                f"累计交易费用{fees}，平均股票暴露{exposure}，最大回撤{drawdown}。"
                f"模拟成交{sum(row['simulated_fill_count'] for row in prefix)}笔。\n\n"
                f"风险停买收盘{sum(bool(row['risk_stop_new']) for row in prefix)}个。\n\n"
                f"截至该前缀末日，Top3成熟头部标签{sum(row['top_n'] == 3 for row in mature)}条，"
                f"Top5成熟头部标签{sum(row['top_n'] == 5 for row in mature)}条。"
                "头部H5为重叠窗口毛收益，实际账户收益含费用与交易限制。\n\n"
                "本报告保存首次发布时的真实结算前缀。首轮完整结论在第20个真实会话结合共同日期与历史对照形成。\n"
            )
            _publish(path, text)
        result.append(
            {
                "sessions": count,
                "state": "COMPLETED" if len(candidate) >= count and path.exists() else "WAITING",
                "report": path.relative_to(root).as_posix()
                if len(candidate) >= count and path.exists()
                else None,
            }
        )
    return result


def publish_observation(
    p4_root: Path,
    control_root: Path,
    candidate_root: Path,
    *,
    history_files: dict[str, Any] | None = None,
    history_sessions: list[str] | None = None,
    as_of_session: str | None = None,
) -> dict[str, Any]:
    """Publish account-specific CSVs, common dates and actual 5/10/20 prefixes."""
    root = Path(p4_root).resolve()
    control_root = Path(control_root).resolve()
    candidate_root = Path(candidate_root).resolve()
    require(
        not root.is_relative_to(control_root) and control_root != candidate_root,
        "P4_OBSERVATION_CONTROL_READ_ONLY",
    )
    snapshots = {
        ACCOUNT_ID: account_read_only(control_root),
        CANDIDATE_ACCOUNT_ID: account_read_only(candidate_root),
    }
    for account, snapshot in snapshots.items():
        require(snapshot["config"]["account_id"] == account, "P4_OBSERVATION_ACCOUNT_ID")
    if history_sessions is not None:
        require(
            history_sessions == sorted(set(history_sessions)), "P4_OBSERVATION_HISTORY_SESSIONS"
        )
    available = [row["state"].get("latest_valid_market_session") for row in snapshots.values()]
    as_of = as_of_session or ((history_sessions or [])[-1] if history_sessions else None)
    as_of = as_of or max((day for day in available if day is not None), default=None)
    if as_of is not None:
        require(date.fromisoformat(as_of).isoformat() == as_of, "P4_OBSERVATION_ASOF")
    files = {code.replace(".", "").upper(): path for code, path in (history_files or {}).items()}
    require(len(files) == len(history_files or {}), "P4_OBSERVATION_HISTORY_SYMBOLS")
    daily = {account: _daily(snapshot, as_of) for account, snapshot in snapshots.items()}
    cache, signals, accounts, exports = {}, {}, [], {}
    for account, directory in ((ACCOUNT_ID, "control"), (CANDIDATE_ACCOUNT_ID, "paper")):
        require((root / directory).resolve() == root / directory, "P4_OBSERVATION_OUTPUT_DIRECTORY")
        snapshot = snapshots[account]
        checkpoint = snapshot["state"].get("checkpoint") or {}
        trades = [
            {**row, "account_id": account}
            for row in checkpoint.get("orders", [])
            if as_of is None or row["session"] <= as_of
        ]
        signals[account] = _signals(snapshot, files, as_of, cache)
        exports[f"{directory}/daily.csv"] = _csv(DAILY_FIELDS, daily[account])
        exports[f"{directory}/trades.csv"] = _csv(TRADE_FIELDS, trades)
        exports[f"{directory}/signals.csv"] = _csv(SIGNAL_FIELDS, signals[account])
        state = snapshot["state"]
        fees = [row["transaction_fees_cny"] for row in daily[account]]
        exposures = [row["stock_exposure"] for row in daily[account]]
        accounts.append(
            {
                "account_id": account,
                "completed_real_sessions": len(daily[account]),
                "valuation_uncertain": state.get("valuation_uncertain", False),
                "operational_block": state.get("operational_block"),
                "last_confirmed_session": daily[account][-1]["session"] if daily[account] else None,
                "checkpoint_id": state.get("checkpoint_id"),
                "account_config_id": digest(snapshot["config"]),
                "transaction_fees_cny": None if None in fees else math.fsum(fees),
                "mean_stock_exposure": None if not exposures or None in exposures
                else math.fsum(exposures) / len(exposures),
                "csv_rows": {
                    "daily": len(daily[account]),
                    "trades": len(trades),
                    "signals": len(signals[account]),
                },
            }
        )
    comparison = _comparison(daily)
    if any(row["valuation_uncertain"] for row in accounts):
        comparison["pending_reason"] = (
            "CURRENT_ACCOUNT_VALUATION_UNCERTAIN_LAST_CONFIRMED_PREFIX_ONLY"
        )
        comparison["initial_holdings_note"] += (
            "当前至少一个账户估值未决，本表截至最后共同已确认会话。"
        )
    result = {
        "schema_version": "qtrade.personal-p4-observation.v1",
        "state": "OBSERVING",
        "observed_at": datetime.now(UTC).isoformat(),
        "as_of_session": as_of,
        "accounts": accounts,
        "comparison": comparison,
        "export_sha256": {
            name: sha256(content.encode("utf-8")).hexdigest() for name, content in exports.items()
        },
        "milestones": _milestones(root, daily, signals[CANDIDATE_ACCOUNT_ID]),
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "online_auto_retraining": False,
    }
    for name, content in exports.items():
        _publish(root / name, content)
    _publish(
        root / "comparison.json",
        json.dumps(comparison, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
    )
    _publish(
        root / "observation.json",
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
    )
    return result
