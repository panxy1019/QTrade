"""Read-only, Decimal-based attribution over completed ForwardPaperBook evidence.

ForwardPaperBook remains the authority for cash, shares and simulated fills.
The adapter reads its saved ObservedSession marks and reconciles the accounting
identity without replaying orders. FeeSchedule supplies ETF cent rounding.
The existing daily adapter supplies the raw/HFQ continuity predicate. See the
P08 implementation note for the vn.py/Qlib source and gap audit.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import UTC, datetime
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from qtrade.domain import Side
from qtrade.execution import FeeSchedule
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

D = Decimal
ZERO = D(0)
CENT = D("0.01")
SCHEMA = "qtrade.paper-profitability.v1"
ETF_CONTRACT = {
    "id": "p08-sh510300-80pct-cash-net-v1",
    "instrument": "SH510300",
    "initial_cash_fraction": "0.8",
    "allocation": "FIRST_COMPLETED_PAPER_SESSION_OPEN_BUY_AND_HOLD",
    "allocation_budget": "INITIAL_CASH_TIMES_0.8_INCLUDING_ENTRY_COMMISSION",
    "rebalance": "NONE",
    "liquidation": "NONE_AT_REPORT_END",
    "lot_size": 100,
    "execution_basis": "OBSERVED_RAW_OPEN_CNY",
    "valuation_basis": "OBSERVED_RAW_CLOSE_CNY",
    "commission_rate": "0.0008",
    "minimum_commission_cny": "5",
    "sell_tax_rate": "0",
    "fee_rounding": "FEE_SCHEDULE_COMPONENT_ROUND_HALF_UP_CENT",
    "cash_return": "0",
    "slippage_bps": "0",
    "corporate_actions": "UNKNOWN_FROM_FIRST_RAW_REFERENCE_OR_HFQ_FACTOR_CHANGE",
    "missing_input": "UNKNOWN_FROM_FIRST_MISSING_SESSION_NO_LATE_START",
    "historical_pit_certified": False,
}
ETF_FEES = FeeSchedule(ETF_CONTRACT["id"], D("0.0008"), ZERO, D("5"))
LIMITATIONS = [
    "DAILY_OPEN_SIMULATION_HAS_NO_INTRADAY_FILL_OR_LIQUIDITY_PROOF",
    "ATTRIBUTION_IS_DESCRIPTIVE_AND_DOES_NOT_IDENTIFY_CAUSAL_SELECTION_ALPHA",
    "CORPORATE_ACTION_CASH_AND_SHARE_EVENTS_REQUIRE_EXPLICIT_RECONCILIATION",
    "ETF_HFQ_IS_A_CONTINUITY_CHECK_RAW_PRICES_DETERMINE_SHARES_AND_NAV",
    "ETF_ISST_FLAG_IS_NOT_A_STOCK_ST_EXCLUSION",
    "PLATFORM_COMPUTE_AND_DATA_COSTS_ARE_UNMEASURED",
]


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes(), parse_float=D)


def _number(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = D(str(value))
    except (ValueError, ArithmeticError):
        return None
    return result if result.is_finite() else None


def _positive(value: Any) -> Decimal | None:
    result = _number(value)
    return result if result is not None and result > 0 else None


def _stamp(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("PAPER_ANALYTICS_TIMEZONE_REQUIRED")
    return result


def _money(value: Decimal | None) -> str | None:
    return format(value, "f") if value is not None else None


def _sum_known(values: Iterable[Decimal | None]) -> Decimal | None:
    rows = list(values)
    return None if any(value is None for value in rows) else sum(rows, ZERO)


def _cent_zero(value: Decimal | None) -> bool:
    return value is not None and value.quantize(CENT, rounding=ROUND_HALF_UP) == ZERO


def _symbol(value: str) -> str:
    return value.replace(".", "").upper()


def _database_path(root: Path, config: dict[str, Any], explicit: Path | None) -> Path | None:
    if explicit is not None:
        if not Path(explicit).is_file():
            raise ValueError("PAPER_ANALYTICS_DATABASE_MISSING")
        return Path(explicit)

    def snapshot_day(path: Path) -> str:
        match = re.search(r"\d{4}-\d{2}-\d{2}", path.parent.name)
        return match.group() if match else ""

    snapshots = sorted(
        (root / "ledger-snapshots").glob("*/forward.sqlite"), key=snapshot_day, reverse=True
    )
    candidates = [root / "forward.sqlite", *snapshots]
    if config.get("runtime_root"):
        candidates.append(Path(config["runtime_root"]) / "forward.sqlite")
    return next((path for path in candidates if path.is_file()), None)


def _load_sessions(
    root: Path, database: Path | None
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    issues: list[str] = []
    targets: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    if database is not None:
        # One read transaction includes the complete-session rows and target pins.
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            for identity, payload, frozen_at in db.execute(
                "SELECT id,payload,frozen_at FROM targets"
            ):
                targets[identity] = {"payload": json.loads(payload), "frozen_at": frozen_at}
            for day, status, result, market in db.execute(
                "SELECT day,status,result,input_payload FROM sessions ORDER BY day"
            ):
                if status != "COMPLETE":
                    issues.append(day + ":" + status)
                    break
                row = json.loads(result, parse_float=D)
                saved = root / "sessions" / (day + ".json")
                if saved.is_file() and _read(saved) != row:
                    raise ValueError("PAPER_ANALYTICS_SESSION_JSON_SQLITE_CONFLICT:" + day)
                records.append({"result": row, "market": json.loads(market, parse_float=D)})
    else:
        state_path = root / "state.json"
        days = (
            _read(state_path).get("completed_sessions", [])
            if state_path.exists()
            else [
                path.stem
                for path in (root / "sessions").glob("*.json")
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.stem)
            ]
        )
        for day in sorted(set(days)):
            records.append({"result": _read(root / "sessions" / (day + ".json")), "market": {}})
    return records, targets, issues


def _session_attribution(
    record: dict[str, Any],
    previous: dict[str, Any] | None,
    initial: Decimal,
    ages: dict[str, int],
    universe: set[str],
    target: dict[str, Any] | None,
    source: dict[str, Any],
) -> dict[str, Any]:
    row, market = record["result"], record["market"]
    day = row["session"]
    previous_row = previous["result"] if previous else {}
    opening_nav = _number(previous_row.get("net_asset_value", initial))
    opening_cash = _number(previous_row.get("cash", initial))
    closing_nav, closing_cash = _number(row["net_asset_value"]), _number(row["cash"])
    beginning = previous_row.get("holdings", {})
    ending = row["holdings"]
    securities = market.get("securities", {})
    prior_marks = previous["market"].get("securities", {}) if previous else {}
    fills = row.get("fills", [])
    fees = _sum_known(_number(fill["fee"]) for fill in fills)
    details, expected_holdings = [], dict(beginning)
    cash_delta = ZERO
    for fill in fills:
        quantity = int(fill["quantity"])
        if fill["side"] not in {"BUY", "SELL"} or quantity <= 0:
            raise ValueError("PAPER_ANALYTICS_INVALID_FILL:" + day)
        delta = quantity if fill["side"] == "BUY" else -quantity
        symbol = fill["symbol"]
        expected_holdings[symbol] = expected_holdings.get(symbol, 0) + delta
        cash_delta -= D(delta) * D(str(fill["price"])) + D(str(fill["fee"]))
    expected_holdings = {
        symbol: quantity for symbol, quantity in expected_holdings.items() if quantity
    }
    symbols = sorted(set(beginning) | set(ending) | {fill["symbol"] for fill in fills})
    for symbol in symbols:
        before, after = beginning.get(symbol, 0), ending.get(symbol, 0)
        mark = securities.get(symbol, {})
        closing = _positive(mark.get("raw_close"))
        prior = _positive(prior_marks.get(symbol, {}).get("raw_close"))
        held_pnl = (
            ZERO
            if not before
            else (
                D(before) * (closing - prior) if closing is not None and prior is not None else None
            )
        )
        own_fills = [fill for fill in fills if fill["symbol"] == symbol]
        trade_pnl = (
            sum(
                (
                    D(fill["quantity"])
                    * (closing - D(str(fill["price"])))
                    * (1 if fill["side"] == "BUY" else -1)
                    for fill in own_fills
                ),
                ZERO,
            )
            if closing is not None
            else ZERO
            if not own_fills
            else None
        )
        own_fees = _sum_known(_number(fill["fee"]) for fill in own_fills)
        price_pnl = _sum_known([held_pnl, trade_pnl])
        net = price_pnl - own_fees if price_pnl is not None and own_fees is not None else None
        corporate_clear = mark.get("corporate_action_clear") is True
        if not corporate_clear and (before or after):
            held_pnl = trade_pnl = price_pnl = net = None
        age_before = ages.get(symbol, 0)
        age_after = age_before + 1 if after else None
        details.append(
            {
                "symbol": symbol,
                "opening_quantity": before,
                "closing_quantity": after,
                "opening_raw_close_cny": _money(prior),
                "closing_raw_close_cny": _money(closing),
                "holding_price_pnl_cny": _money(held_pnl),
                "trade_price_pnl_cny": _money(trade_pnl),
                "price_pnl_cny": _money(price_pnl),
                "fees_cny": _money(own_fees),
                "net_pnl_cny": _money(net),
                "cohort": "RETAINED" if before else "NEW_ENTRY",
                "holding_age_before_sessions": age_before,
                "holding_age_after_sessions": age_after,
                "mark_status": "OBSERVED" if corporate_clear and closing is not None else "UNKNOWN",
                "confirmed_suspension_last_mark": source.get(symbol, {}).get(
                    "confirmed_suspension_last_mark", False
                ),
            }
        )
    ages.clear()
    ages.update(
        {
            item["symbol"]: item["holding_age_after_sessions"]
            for item in details
            if item["closing_quantity"]
        }
    )
    holding_pnl = _sum_known(_number(item["holding_price_pnl_cny"]) for item in details)
    trade_pnl = _sum_known(_number(item["trade_price_pnl_cny"]) for item in details)
    price_pnl = _sum_known([holding_pnl, trade_pnl])
    net_pnl = (
        closing_nav - opening_nav if closing_nav is not None and opening_nav is not None else None
    )
    cash_residual = (
        closing_cash - opening_cash - cash_delta
        if closing_cash is not None and opening_cash is not None
        else None
    )
    marked_value = _sum_known(
        D(quantity) * _positive(securities.get(symbol, {}).get("raw_close"))
        if _positive(securities.get(symbol, {}).get("raw_close")) is not None
        else None
        for symbol, quantity in ending.items()
    )
    nav_residual = (
        closing_nav - closing_cash - marked_value
        if closing_nav is not None and closing_cash is not None and marked_value is not None
        else None
    )
    pnl_residual = (
        net_pnl - price_pnl + fees
        if net_pnl is not None and price_pnl is not None and fees is not None
        else None
    )
    reconciled = (
        expected_holdings == ending
        and _cent_zero(cash_residual)
        and _cent_zero(nav_residual)
        and _cent_zero(pnl_residual)
    )
    payload = target["payload"] if target else {}
    scores = {symbol for symbol, _ in payload.get("scores", [])}
    intents = row.get("order_intents")
    intended_symbols = (
        {item["symbol"] for item in intents}
        if intents is not None
        else set(row.get("target_weights", {}))
    )
    orders, blocked = row.get("orders", []), row.get("blocked", {})
    desired = dict(row.get("target_quantities", {}))
    if intents is not None:
        desired = dict(beginning)
        for intent in intents:
            symbol = intent["symbol"]
            delta = int(intent["quantity"]) * (1 if intent["side"] == "BUY" else -1)
            desired[symbol] = desired.get(symbol, 0) + delta
    deviations = [
        {
            "symbol": symbol,
            "desired_quantity": desired.get(symbol, 0),
            "actual_quantity": ending.get(symbol, 0),
            "difference_quantity": ending.get(symbol, 0) - desired.get(symbol, 0),
        }
        for symbol in sorted(set(desired) | set(ending))
    ]
    filled_by_order: dict[str, int] = {}
    for fill in fills:
        identity = fill["internal_order_id"]
        filled_by_order[identity] = filled_by_order.get(identity, 0) + int(fill["quantity"])
    cohort_pnl = {
        cohort: _money(
            _sum_known(_number(item["net_pnl_cny"]) for item in details if item["cohort"] == cohort)
        )
        for cohort in ("NEW_ENTRY", "RETAINED")
    }
    return {
        "session": day,
        "observed_at": row["observed_at"],
        "paper_status": row.get("status"),
        "evidence": {
            "market_evidence": row.get("market_evidence"),
            "calendar_evidence": row.get("calendar_evidence"),
            "data_version": row.get("data_version"),
            "source_revision": row.get("source_revision"),
        },
        "state": "RECONCILED" if reconciled else "UNKNOWN_OR_UNRECONCILED",
        "opening_nav_cny": _money(opening_nav),
        "closing_nav_cny": _money(closing_nav),
        "opening_cash_cny": _money(opening_cash),
        "closing_cash_cny": _money(closing_cash),
        "net_pnl_cny": _money(net_pnl),
        "price_pnl_cny": _money(price_pnl),
        "holding_price_pnl_cny": _money(holding_pnl),
        "trade_price_pnl_cny": _money(trade_pnl),
        "corporate_action_cashflow_cny": "0" if reconciled else None,
        "fees_cny": _money(fees),
        "daily_net_return": _money(
            net_pnl / opening_nav if net_pnl is not None and opening_nav else None
        ),
        "reconciliation": {
            "cash_residual_cny": _money(cash_residual),
            "nav_residual_cny": _money(nav_residual),
            "pnl_residual_cny": _money(pnl_residual),
            "fill_quantities_match_holdings": expected_holdings == ending,
            "money_comparison": "ROUND_HALF_UP_TO_CENT_ZERO_RESIDUAL",
        },
        "execution": {
            "target_id": row.get("target_id"),
            "frozen_target_count": 1 if target else None,
            "action": payload.get("action"),
            "target_frozen_at": target.get("frozen_at") if target else None,
            "frozen_score_count": len(scores) if target else None,
            "desired_topk": payload.get("policy", {}).get("topk"),
            "order_intent_count": len(intents) if intents is not None else None,
            "submitted_order_count": len(orders),
            "fill_count": len(fills),
            "rejected_order_count": sum(item.get("status") == "REJECTED" for item in orders),
            "unfilled_or_partial_order_count": sum(
                filled_by_order.get(item["order_id"], 0) < int(item["quantity"]) for item in orders
            ),
            "target_quantity_symbol_count": sum(quantity > 0 for quantity in desired.values()),
            "target_vs_actual": deviations,
            "blocked_symbol_count": len(blocked),
            "blocked_intent_count": len(intended_symbols & set(blocked)),
            "blocked": blocked,
        },
        "coverage": {
            "universe_count": len(universe),
            "observed_security_count": len(securities) if market else None,
            "unknown_universe_count": len(universe - set(securities)) if market else None,
            "unknown_frozen_candidate_symbols": sorted(scores - set(securities))
            if market
            else None,
            "unknown_held_symbols": [
                item["symbol"]
                for item in details
                if item["opening_quantity"] and item["mark_status"] == "UNKNOWN"
            ],
        },
        "cohort_net_pnl_cny": cohort_pnl,
        "securities": details,
    }


def _benchmark_document(
    paths: list[Path], reference: dict[str, Any] | None
) -> tuple[dict[str, Any] | None, Path | None]:
    if not reference or not reference.get("source_sha256"):
        return None, None
    for path in paths:
        if path.is_file() and file_hash(path) == reference["source_sha256"]:
            return _read(path), path
    return None, None


def _benchmark_bar(
    document: dict[str, Any], day: str, asof: datetime
) -> tuple[dict[str, Any] | None, str | None]:
    if document.get("state") != "OBSERVED" or _symbol(document.get("instrument", "")) != "SH510300":
        return None, "UNKNOWN_BENCHMARK_OBSERVATION"
    result: dict[str, Any] = {"raw_valid": True}
    for basis in ("raw", "hfq"):
        observation = document.get("observations", {}).get(basis, {})
        rows = [row for row in observation.get("rows", []) if row.get("date") == day]
        if len(rows) != 1 or not observation.get("body_complete"):
            return None, "UNKNOWN_RAW_OR_HFQ_ROW"
        clocks = [
            observation.get("observed_at"),
            observation.get("system_available_at") or observation.get("observed_at"),
        ]
        if any(
            not value or not (_stamp(day + "T15:00:00+08:00") <= _stamp(value) <= asof)
            for value in clocks
        ):
            return None, "BENCHMARK_OUTSIDE_COMPLETED_PAPER_OBSERVATION_CLOCK"
        row = rows[0]
        if _symbol(row.get("code", "")) != "SH510300" or row.get("tradestatus") != "1":
            return None, "BENCHMARK_NOT_OBSERVED_TRADABLE"
        for name in ("open", "close"):
            value = _positive(row.get(name))
            if value is None:
                return None, "UNKNOWN_RAW_OR_HFQ_PRICE"
            result[name if basis == "raw" else "hfq_" + name] = value
        if basis == "raw":
            result["preclose"] = _positive(row.get("preclose"))
            result["volume"] = _positive(row.get("volume"))
    if result["volume"] is None:
        return None, "UNKNOWN_ETF_ENTRY_VOLUME"
    if abs(result["hfq_open"] / result["open"] - result["hfq_close"] / result["close"]) > D(
        "0.000001"
    ):
        return None, "INTRADAY_ADJUSTMENT_BASIS_CHANGE"
    return result, None


def _etf_benchmark(
    root: Path, records: list[dict[str, Any]], initial: Decimal, observations: list[Path]
) -> dict[str, Any]:
    from qtrade.research.daily_top20_paper import observed_action_continuity

    cash, quantity, previous_nav, previous_bar = initial, 0, initial, None
    rows: list[dict[str, Any]] = []
    failure = None
    fees_total = ZERO
    for index, record in enumerate(records):
        result = record["result"]
        day = result["session"]
        reference_path = root / "sessions" / (day + "-benchmark.json")
        reference = _read(reference_path) if reference_path.exists() else None
        document, path = _benchmark_document(observations, reference)
        bar, reason = (
            _benchmark_bar(document, day, _stamp(result["observed_at"]))
            if document
            else (None, "MISSING_PINNED_RAW_HFQ_BENCHMARK_DOCUMENT")
        )
        failure = failure or reason
        if (
            not failure
            and previous_bar is not None
            and observed_action_continuity(previous_bar, bar) is not True
        ):
            failure = "ETF_CORPORATE_ACTION_REQUIRES_RECONCILIATION"
        if failure:
            rows.append(
                {
                    "session": day,
                    "state": "UNKNOWN",
                    "reason": failure,
                    "nav_cny": None,
                    "net_pnl_cny": None,
                    "net_return": None,
                    "daily_net_return": None,
                    "fees_cny": None,
                }
            )
            continue
        fee = ZERO
        if index == 0:
            budget = initial * D(ETF_CONTRACT["initial_cash_fraction"])
            lot = ETF_CONTRACT["lot_size"]
            quantity = (
                int((budget / (bar["open"] * lot)).to_integral_value(rounding=ROUND_DOWN)) * lot
            )
            while quantity and (
                bar["open"] * quantity + ETF_FEES.calculate(Side.BUY, bar["open"], quantity)
                > budget
            ):
                quantity -= lot
            fee = ETF_FEES.calculate(Side.BUY, bar["open"], quantity) if quantity else ZERO
            cash -= bar["open"] * quantity + fee
        nav = cash + bar["close"] * quantity
        fees_total += fee
        rows.append(
            {
                "session": day,
                "state": "OBSERVED_NET_BENCHMARK",
                "source_sha256": file_hash(path),
                "source_path": str(path.resolve()),
                "raw_open_cny": _money(bar["open"]),
                "raw_close_cny": _money(bar["close"]),
                "quantity": quantity,
                "cash_cny": _money(cash),
                "nav_cny": _money(nav),
                "fees_cny": _money(fee),
                "net_pnl_cny": _money(nav - previous_nav),
                "daily_net_return": _money(nav / previous_nav - 1),
                "net_return": _money(nav / initial - 1),
            }
        )
        previous_nav, previous_bar = nav, bar
    return {
        "contract": ETF_CONTRACT,
        "contract_sha256": digest(ETF_CONTRACT),
        "state": "WAITING_REAL_CLOSE"
        if not rows
        else "UNKNOWN"
        if failure
        else "OBSERVED_NET_BENCHMARK",
        "completed_sessions": len(rows),
        "series": rows,
        "fees_cny": _money(fees_total) if not failure else None,
        "net_return": rows[-1]["net_return"] if rows else None,
        "limitations": [
            "NO_BROKER_FEE_SCHEDULE_CERTIFICATION",
            "NO_INTRADAY_EXECUTION_PROOF",
            "CORPORATE_ACTION_EVENT_LEDGER_UNAVAILABLE",
        ],
    }


def build_paper_profitability(
    account_root: Path,
    *,
    forward_database: Path | None = None,
    benchmark_observations: Iterable[Path] = (),
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return a sidecar document. Inputs are read-only and no runtime is started.

    ``benchmark_observations`` contains original benchmark-observation.json files.
    Each file must match the session's existing benchmark source SHA-256. Prices
    observed after that PAPER session's observation cannot enter its report.
    Monetary JSON fields use decimal strings to preserve recorded precision.
    """
    root = Path(account_root)
    config = _read(root / "config.json")
    stamp = now or datetime.now(UTC)
    if stamp.tzinfo is None:
        raise ValueError("PAPER_ANALYTICS_TIMEZONE_REQUIRED")
    initial = _positive(config["opening_cash"])
    if initial is None:
        raise ValueError("PAPER_ANALYTICS_POSITIVE_INITIAL_CASH_REQUIRED")
    database = _database_path(root, config, forward_database)
    records, targets, issues = _load_sessions(root, database)
    completed = []
    for record in records:
        result = record["result"]
        day = result["session"]
        market = record["market"]
        if market and (
            market.get("trading_day") != day
            or _stamp(market["observed_at"]) != _stamp(result["observed_at"])
        ):
            raise ValueError("PAPER_ANALYTICS_MARKET_SESSION_IDENTITY:" + day)
        if config.get("sessions") and day not in config["sessions"]:
            raise ValueError("PAPER_ANALYTICS_SESSION_OUTSIDE_ACCOUNT_WINDOW:" + day)
        close = _stamp(record["market"].get("close_at", day + "T15:00:00+08:00"))
        observed = _stamp(result["observed_at"])
        if not close <= observed <= stamp:
            issues.append(day + ":OUTSIDE_COMPLETED_OBSERVATION_CLOCK")
            break
        if result.get("mode") != "PAPER" or result.get("strategy_id") != config["account_id"]:
            raise ValueError("PAPER_ANALYTICS_ACCOUNT_MODE_IDENTITY")
        if (
            completed
            and record["market"].get("previous_session", completed[-1]["result"]["session"])
            != completed[-1]["result"]["session"]
        ):
            raise ValueError("PAPER_ANALYTICS_MISSING_PREVIOUS_SESSION:" + day)
        completed.append(record)
    ages: dict[str, int] = {}
    daily, previous = [], None
    universe = {_symbol(value) for value in config.get("universe", [])}
    for record in completed:
        result = record["result"]
        path = root / "sessions" / (result["session"] + "-source.json")
        source = _read(path) if path.exists() else {}
        target = targets.get(result.get("target_id"))
        if target is None:
            target_path = root / "targets" / (result["session"] + ".json")
            if target_path.exists():
                target = {"payload": _read(target_path), "frozen_at": None}
        daily.append(
            _session_attribution(record, previous, initial, ages, universe, target, source)
        )
        previous = record
    benchmark_paths = [Path(path) for path in benchmark_observations]
    benchmark = _etf_benchmark(root, completed, initial, benchmark_paths)
    latest_nav = _number(daily[-1]["closing_nav_cny"]) if daily else initial
    net = latest_nav / initial - 1 if latest_nav is not None else None
    net_benchmark = _number(benchmark["net_return"])
    peak, drawdown = initial, ZERO
    for item in daily:
        nav = _number(item["closing_nav_cny"])
        if nav is None:
            drawdown = None
            break
        peak = max(peak, nav)
        drawdown = min(drawdown, nav / peak - 1)
    reviews = []
    for offset in range(0, len(daily), 5):
        group = daily[offset : offset + 5]
        reviews.append(
            {
                "first_session": group[0]["session"],
                "last_session": group[-1]["session"],
                "sessions": len(group),
                "state": "COMPLETE" if len(group) == 5 else "ACCUMULATING",
                **{
                    field: _money(_sum_known(_number(row[field]) for row in group))
                    for field in ("net_pnl_cny", "price_pnl_cny", "fees_cny")
                },
            }
        )
    return {
        "schema_version": SCHEMA,
        "account_id": config["account_id"],
        "generated_at": stamp.isoformat(),
        "state": "UNKNOWN_OR_UNRECONCILED"
        if issues
        else "WAITING_REAL_CLOSE"
        if not daily
        else "RECONCILED"
        if all(row["state"] == "RECONCILED" for row in daily)
        else "UNKNOWN_OR_UNRECONCILED",
        "completed_sessions": len(daily),
        "first_session": config.get("first_session")
        or next(iter(config.get("sessions", [])), None),
        "last_session": daily[-1]["session"] if daily else None,
        "initial_cash_cny": _money(initial),
        "nav_cny": _money(latest_nav),
        "net_pnl_cny": _money(latest_nav - initial) if latest_nav is not None else None,
        "net_return": _money(net),
        "max_drawdown": _money(drawdown),
        "fees_cny": _money(_sum_known(_number(row["fees_cny"]) for row in daily)),
        "price_pnl_cny": _money(_sum_known(_number(row["price_pnl_cny"]) for row in daily)),
        "excess_to_net_etf": _money(net - net_benchmark)
        if net is not None and net_benchmark is not None
        else None,
        "daily": daily,
        "five_session_reviews": reviews,
        "net_etf_benchmark": benchmark,
        "input_issues": issues,
        "forward_database": str(database.resolve()) if database else None,
        "money_encoding": "EXACT_DECIMAL_STRINGS_CNY",
        "platform_operating_cost_cny": None,
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "limitations": LIMITATIONS,
    }
