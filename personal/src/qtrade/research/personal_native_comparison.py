"""Independently reconcile three pinned native paths and their daily differences.

Reuse audit: the sealed economic diagnostics supply the Decimal cash/NAV method.
This reader adds exact daily-grid alignment and actual share reconciliation. It
reads five native artifact types and never invokes a model, provider or gateway.
Original RAW prices, corporate-action terms and risk-policy admission remain
the execution wrapper's separately source-bound checks.
"""

from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
from copy import deepcopy
from datetime import date
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import require
from qtrade.research.qlib_core.contract import plain_path, write_once

SCHEMA = "qtrade.personal-native-three-path-comparison.v1"
SEGMENTS = ("valid", "test")
ROLES = ("parent", "zero", "benchmark")
FILES = (
    "positions.json",
    "execution-orders.json",
    "risk.json",
    "report.parquet",
    "accounting.json",
)
FEE_COMPONENTS = ("commission", "regulatory", "transfer", "stamp", "total")
INITIAL_CASH = Decimal("30000")
ZERO = Decimal(0)
MONEY_TOLERANCE = Decimal("0.000001")
RATIO_TOLERANCE = Decimal("0.0000000001")
RISK_FLAGS = ("warning", "stop_new", "halted", "budget_breached")
BENCHMARK_RISK_MODE = "PASSIVE_BENCHMARK_RISK_OBSERVATION_ONLY"


def _decimal(value: Any) -> Decimal:
    require(type(value) in (str, int, float, Decimal), "NATIVE_COMPARISON_NUMBER")
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("PERSONAL_NATIVE_COMPARISON_NUMBER") from error
    require(result.is_finite(), "NATIVE_COMPARISON_NONFINITE_NUMBER")
    return result


def _close(left: Any, right: Any, tolerance: Decimal = MONEY_TOLERANCE) -> None:
    require(abs(_decimal(left) - _decimal(right)) <= tolerance, "NATIVE_COMPARISON_LEDGER_MISMATCH")


def _json(raw: bytes) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        require(len(pairs) == len(dict(pairs)), "NATIVE_COMPARISON_DUPLICATE_JSON_KEY")
        return dict(pairs)

    def nonfinite(_: str) -> None:
        raise ValueError("PERSONAL_NATIVE_COMPARISON_NONFINITE_JSON")

    value = json.loads(raw, object_pairs_hook=unique, parse_float=Decimal, parse_constant=nonfinite)
    require(type(value) is dict, "NATIVE_COMPARISON_JSON_OBJECT")
    return dict(value)


def _pin(path: Path) -> dict[str, Any]:
    path = plain_path(path)
    require(path.is_file() and path.stat().st_nlink == 1, "NATIVE_COMPARISON_INPUT_FILE")
    return dict(bytes=path.stat().st_size, sha256=file_hash(path))


def _shares(value: Any) -> dict[str, int]:
    require(
        type(value) is dict
        and all(
            type(code) is str
            and re.fullmatch(r"(?:SH|SZ)\d{6}", code) is not None
            and type(quantity) is int
            and quantity > 0
            for code, quantity in value.items()
        ),
        "NATIVE_COMPARISON_RAW_HOLDINGS",
    )
    return dict(value)


def _segment(root: Path, segment: str, pins: dict[str, Any], *, role: str) -> dict[str, Any]:
    import pandas as pd

    documents = {}
    for name in FILES:
        path = root / segment / name
        require(_pin(path) == pins[segment + "/" + name], "NATIVE_COMPARISON_INPUT_PIN")
        if name.endswith(".json"):
            raw = path.read_bytes()
            require(
                dict(bytes=len(raw), sha256=sha256(raw).hexdigest()) == pins[segment + "/" + name],
                "NATIVE_COMPARISON_INPUT_CHANGED",
            )
            documents[name] = _json(raw)
    report = pd.read_parquet(root / segment / "report.parquet")
    require(
        isinstance(report.index, pd.DatetimeIndex)
        and report.index.tz is None
        and not report.index.has_duplicates
        and report.index.is_monotonic_increasing
        and report.index.equals(report.index.normalize())
        and {"account", "return", "cost", "turnover"} <= set(report.columns),
        "NATIVE_COMPARISON_REPORT_GRID",
    )
    positions = documents["positions.json"]["positions"]
    orders = documents["execution-orders.json"]["orders"]
    risk_document = documents["risk.json"]
    risks = risk_document["observations"]
    if role == "benchmark":
        require(
            risk_document.get("mode") == BENCHMARK_RISK_MODE,
            "NATIVE_COMPARISON_BENCHMARK_RISK_MODE",
        )
    accounting = documents["accounting.json"]
    if "schema_version" not in accounting and any(
        "closing_cash" in row for row in accounting["daily"]
    ):
        require(
            accounting.get("cash_shares_nav_cost_turnover_reconciled") is True
            and accounting.get("engine_account_initializations") == 1
            and all(
                {"session", "opening_cash", "closing_cash", "opening_nav", "closing_nav", "fees"}
                <= set(row)
                for row in accounting["daily"]
            ),
            "NATIVE_COMPARISON_LEGACY_ACCOUNTING_FORMAT",
        )
        # The original no-action account predates explicit zero receivable
        # fields. Normalize only that known format in memory. Original bytes
        # and their pins remain the evidence checked above.
        for snapshot, ledger in zip(positions, accounting["daily"], strict=True):
            for field, zero in (
                ("cash_credit_cny", 0),
                ("settlement_cash_credit_cny", 0),
                ("bonus_share_credits", {}),
                ("bonus_receivable_value_cny", 0),
                ("dividend_receivable_cny", 0),
                ("settlement_receivable_cny", 0),
            ):
                recorded = ledger.get(field, zero)
                require(
                    recorded == zero if isinstance(zero, dict) else _decimal(recorded) == 0,
                    "NATIVE_COMPARISON_LEGACY_ACTION_STATE",
                )
            for field, zero in (
                ("bonus_receivable_shares", {}),
                ("bonus_receivable_prices", {}),
                ("bonus_receivable_value_cny", 0),
                ("dividend_receivable_cny", 0),
                ("settlement_receivable_cny", 0),
            ):
                require(snapshot.get(field, zero) == zero, "NATIVE_COMPARISON_LEGACY_ACTION_STATE")
                snapshot[field] = zero
            ledger.update(
                cash_credit_cny="0.00",
                settlement_cash_credit_cny="0.00",
                bonus_share_credits={},
                cash=ledger["closing_cash"],
                nav=ledger["closing_nav"],
                stock_value=snapshot["market_value"],
                bonus_receivable_value_cny="0.00",
                dividend_receivable_cny="0.00",
                settlement_receivable_cny="0.00",
            )
    sessions = [row["session"] for row in positions]
    require(
        bool(sessions)
        and sessions == sorted(set(sessions))
        and all(date.fromisoformat(day).isoformat() == day for day in sessions)
        and all(
            [row["session"] for row in rows] == sessions for rows in (risks, accounting["daily"])
        )
        and [str(day.date()) for day in report.index] == sessions,
        "NATIVE_COMPARISON_DAILY_GRID",
    )
    require(
        type(orders) is list
        and len({row["order_id"] for row in orders}) == len(orders)
        and all(
            type(row["order_id"]) is str and row["order_id"] and row["session"] in sessions
            for row in orders
        )
        and [row["session"] for row in orders] == sorted(row["session"] for row in orders),
        "NATIVE_COMPARISON_ORDER_GRID",
    )
    by_session = defaultdict(list)
    for order in orders:
        by_session[order["session"]].append(order)
    cash, previous_nav, peak = INITIAL_CASH, INITIAL_CASH, INITIAL_CASH
    worst, cumulative_fees, total_turnover = ZERO, ZERO, ZERO
    holdings: dict[str, int] = {}
    previous_risk = dict(stop_new=False, halted=False)
    components = dict.fromkeys(FEE_COMPONENTS, ZERO)
    rows = []
    fill_count, zero_fill_count = 0, 0
    for snapshot, risk, ledger, (_, native) in zip(
        positions, risks, accounting["daily"], report.iterrows(), strict=True
    ):
        native = {key: float(native[key]) for key in ("account", "return", "cost", "turnover")}
        require(
            _decimal(native["cost"]) >= 0 and _decimal(native["turnover"]) >= 0,
            "NATIVE_COMPARISON_REPORT_COST_OR_TURNOVER",
        )
        session = snapshot["session"]
        credit = _decimal(ledger["cash_credit_cny"])
        settlement_credit = _decimal(ledger["settlement_cash_credit_cny"])
        require(credit >= 0 and settlement_credit >= 0, "NATIVE_COMPARISON_CASH_CREDIT")
        cash += credit + settlement_credit
        share_credits = _shares(ledger["bonus_share_credits"])
        for code, quantity in share_credits.items():
            holdings[code] = holdings.get(code, 0) + quantity
        sellable = dict(holdings)
        daily_fees, turnover = ZERO, ZERO
        for order in by_session[session]:
            quantity, direction = order["raw_shares"], order["direction"]
            require(
                type(quantity) is int
                and quantity >= 0
                and type(direction) is int
                and direction in (0, 1),
                "NATIVE_COMPARISON_FILL_QUANTITY",
            )
            value, fee = _decimal(order["trade_value"]), _decimal(order["fee"])
            require(
                value >= 0 and fee >= 0 and set(order["fee_components"]) == set(FEE_COMPONENTS),
                "NATIVE_COMPARISON_FILL_FEE",
            )
            fees = {key: _decimal(amount) for key, amount in order["fee_components"].items()}
            require(
                all(amount >= 0 for amount in fees.values())
                and fees["total"] == fee
                and sum((fees[key] for key in FEE_COMPONENTS[:-1]), ZERO) == fee,
                "NATIVE_COMPARISON_FEE_COMPONENTS",
            )
            require(
                role != "zero" or all(amount == 0 for amount in fees.values()),
                "NATIVE_COMPARISON_ZERO_TRANSACTION_FEES",
            )
            if quantity == 0:
                require(value == fee == 0, "NATIVE_COMPARISON_ZERO_FILL")
                zero_fill_count += 1
            else:
                code = order["instrument"]
                _shares({code: quantity})
                price = _decimal(order["price"])
                require(price > 0 and value == price * quantity, "NATIVE_COMPARISON_RAW_NOTIONAL")
                if direction == 1:
                    require(quantity % 100 == 0, "NATIVE_COMPARISON_BUY_LOT")
                    require(
                        not (previous_risk["stop_new"] or previous_risk["halted"]),
                        "NATIVE_COMPARISON_NEW_RISK_AFTER_STOP",
                    )
                    holdings[code] = holdings.get(code, 0) + quantity
                    cash -= value + fee
                else:
                    require(quantity <= sellable.get(code, 0), "NATIVE_COMPARISON_T1_OR_OVERSELL")
                    sellable[code] -= quantity
                    holdings[code] -= quantity
                    cash += value - fee
                holdings = {code: amount for code, amount in holdings.items() if amount > 0}
                require(cash >= 0 and len(holdings) <= 5, "NATIVE_COMPARISON_CASH_OR_NAMES")
                fill_count += 1
            _close(cash, order["cash_after"])
            daily_fees += fee
            turnover += value
            for key, amount in fees.items():
                components[key] += amount
        require(holdings == _shares(snapshot["holdings"]), "NATIVE_COMPARISON_SHARE_REPLAY")
        require(
            set(snapshot["close_prices"]) == set(holdings), "NATIVE_COMPARISON_CLOSE_PRICE_GRID"
        )
        prices = {code: _decimal(price) for code, price in snapshot["close_prices"].items()}
        require(all(price > 0 for price in prices.values()), "NATIVE_COMPARISON_CLOSE_PRICE")
        market = sum((prices[code] * quantity for code, quantity in holdings.items()), ZERO)
        pending = _shares(snapshot["bonus_receivable_shares"])
        require(
            set(snapshot["bonus_receivable_prices"]) == set(pending),
            "NATIVE_COMPARISON_BONUS_PRICE_GRID",
        )
        bonus_prices = {
            code: _decimal(price) for code, price in snapshot["bonus_receivable_prices"].items()
        }
        require(all(price > 0 for price in bonus_prices.values()), "NATIVE_COMPARISON_BONUS_PRICE")
        bonus = sum((bonus_prices[code] * quantity for code, quantity in pending.items()), ZERO)
        dividend = _decimal(snapshot["dividend_receivable_cny"])
        settlement = _decimal(snapshot["settlement_receivable_cny"])
        receivables = bonus + dividend + settlement
        nav = cash + market + receivables
        require(
            cash >= 0
            and dividend >= 0
            and settlement >= 0
            and nav > 0
            and len(set(holdings) | set(pending)) <= 5,
            "NATIVE_COMPARISON_CLOSE_CAPITAL",
        )
        for actual, recorded in (
            (cash, snapshot["cash"]),
            (cash, ledger["cash"]),
            (market, snapshot["market_value"]),
            (market, ledger["stock_value"]),
            (bonus, snapshot["bonus_receivable_value_cny"]),
            (bonus, ledger["bonus_receivable_value_cny"]),
            (dividend, ledger["dividend_receivable_cny"]),
            (settlement, ledger["settlement_receivable_cny"]),
            (nav, snapshot["net_asset_value"]),
            (nav, ledger["nav"]),
            (nav, risk["nav"]),
            (nav, native["account"]),
            (daily_fees, ledger["fees"]),
            (daily_fees, previous_nav * _decimal(native["cost"])),
            (turnover, previous_nav * _decimal(native["turnover"])),
            (nav, previous_nav * (1 + _decimal(native["return"]) - _decimal(native["cost"]))),
        ):
            _close(actual, recorded)
        peak = max(peak, nav)
        drawdown = 1 - nav / peak
        worst = max(worst, drawdown)
        _close(peak, risk["high_water"])
        _close(drawdown, risk["drawdown"], RATIO_TOLERANCE)
        require(
            all(type(risk[key]) is bool for key in RISK_FLAGS)
            and (risk["reason"] is None or type(risk["reason"]) is str)
            and all(not previous_risk[key] or risk[key] for key in ("stop_new", "halted")),
            "NATIVE_COMPARISON_RISK_STATE",
        )
        observed_budget_exceeded = drawdown >= Decimal("0.10")
        if role == "benchmark":
            require(
                all(risk[key] is False for key in RISK_FLAGS)
                and type(risk.get("observed_drawdown_budget_exceeded")) is bool
                and risk["observed_drawdown_budget_exceeded"] == observed_budget_exceeded,
                "NATIVE_COMPARISON_PASSIVE_BENCHMARK_RISK",
            )
        cumulative_fees += daily_fees
        total_turnover += turnover
        rows.append(
            dict(
                session=session,
                cash_cny=str(cash),
                market_value_cny=str(market),
                receivables_cny=str(receivables),
                nav_cny=str(nav),
                transaction_fees_cny=str(daily_fees),
                cumulative_transaction_fees_cny=str(cumulative_fees),
                turnover_notional_cny=str(turnover),
                cash_fraction=str(cash / nav),
                drawdown=str(drawdown),
                positive_names=len(set(holdings) | set(pending)),
                holdings=dict(holdings),
                pending_share_rights=pending,
                observed_drawdown_budget_exceeded=observed_budget_exceeded,
                **{key: risk[key] for key in (*RISK_FLAGS, "reason")},
            )
        )
        previous_nav, previous_risk = nav, risk
    _close(cumulative_fees, accounting["total_fees"])
    require(role != "zero" or cumulative_fees == 0, "NATIVE_COMPARISON_ZERO_TRANSACTION_FEES")
    summary = dict(
        completed_closes=len(rows),
        first_session=sessions[0],
        last_session=sessions[-1],
        initial_cash_cny=str(INITIAL_CASH),
        final_nav_cny=rows[-1]["nav_cny"],
        total_return=str(previous_nav / INITIAL_CASH - 1),
        maximum_drawdown=str(worst),
        transaction_fees_cny=str(cumulative_fees),
        fee_components_cny={key: str(amount) for key, amount in components.items()},
        turnover_notional_cny=str(total_turnover),
        turnover_over_initial_cash=str(total_turnover / INITIAL_CASH),
        mean_cash_fraction=str(
            sum((_decimal(row["cash_fraction"]) for row in rows), ZERO) / len(rows)
        ),
        maximum_positive_names=max(row["positive_names"] for row in rows),
        all_cash_closes=sum(row["positive_names"] == 0 for row in rows),
        fills=fill_count,
        zero_fill_rejections=zero_fill_count,
        risk_mode=BENCHMARK_RISK_MODE if role == "benchmark" else "PERSONAL_RESEARCH_RISK_STATE",
        first_observed_drawdown_budget_exceeded=next(
            (row["session"] for row in rows if row["observed_drawdown_budget_exceeded"]), None
        ),
        first_risk_observations={
            key: next((row["session"] for row in rows if row[key]), None) for key in RISK_FLAGS
        },
    )
    return dict(rows=rows, summary=summary)


def compare_paths(
    parent_root: Path,
    zero_root: Path,
    benchmark_root: Path,
    output: Path,
    *,
    expected_pins: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Create a fresh, closed three-path comparison from operator-pinned artifacts.

    Each role has exactly valid/test times the five FILES, keyed as segment/name,
    with explicit bytes/SHA256 pins. The outer execution must bind those pins to
    its accepted parent, zero-fee and benchmark runs. Incomplete paths retain
    their original failure/null evidence in that outer execution.
    """
    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
        "NATIVE_COMPARISON_LIVE_FALSE",
    )
    roots = dict(
        zip(
            ROLES,
            (plain_path(parent_root), plain_path(zero_root), plain_path(benchmark_root)),
            strict=True,
        )
    )
    output = plain_path(output, exists=False)
    require(not output.exists() and output.parent.is_dir(), "NATIVE_COMPARISON_FRESH_OUTPUT")
    require(
        all(root.is_dir() for root in roots.values())
        and all(
            not output.is_relative_to(root) and not root.is_relative_to(output)
            for root in roots.values()
        ),
        "NATIVE_COMPARISON_OUTPUT_OVERLAP",
    )
    require(
        all(
            left != right and not left.is_relative_to(right) and not right.is_relative_to(left)
            for index, left in enumerate(roots.values())
            for right in list(roots.values())[index + 1 :]
        ),
        "NATIVE_COMPARISON_DISTINCT_INPUT_ROOTS",
    )
    expected_pins = deepcopy(expected_pins)
    names = {segment + "/" + name for segment in SEGMENTS for name in FILES}
    require(
        type(expected_pins) is dict
        and set(expected_pins) == set(ROLES)
        and all(type(pins) is dict and set(pins) == names for pins in expected_pins.values()),
        "NATIVE_COMPARISON_CLOSED_INPUT_PINS",
    )
    for pins in expected_pins.values():
        require(
            all(
                type(pin) is dict
                and set(pin) == {"bytes", "sha256"}
                and type(pin["bytes"]) is int
                and pin["bytes"] > 0
                and type(pin["sha256"]) is str
                and re.fullmatch(r"[0-9a-f]{64}", pin["sha256"])
                for pin in pins.values()
            ),
            "NATIVE_COMPARISON_PIN_FIELDS",
        )
    summaries, csv_rows = {}, []
    for segment in SEGMENTS:
        paths = {
            role: _segment(root, segment, expected_pins[role], role=role)
            for role, root in roots.items()
        }
        sessions = [row["session"] for row in paths["parent"]["rows"]]
        require(
            all([row["session"] for row in path["rows"]] == sessions for path in paths.values()),
            "NATIVE_COMPARISON_IDENTICAL_EXECUTION_SESSIONS",
        )
        bridge_peak, bridge_worst = INITIAL_CASH, ZERO
        first_differences = {
            role: dict(holdings=None, risk_state=None) for role in ("zero", "benchmark")
        }
        for parent, zero, benchmark in zip(*(paths[role]["rows"] for role in ROLES), strict=True):
            row = dict(segment=segment, session=parent["session"])
            for role, daily in zip(ROLES, (parent, zero, benchmark), strict=True):
                for key, value in daily.items():
                    if key != "session":
                        row[role + "_" + key] = (
                            json.dumps(value, sort_keys=True) if type(value) is dict else value
                        )
            for role, daily in (("zero", zero), ("benchmark", benchmark)):
                row[role + "_minus_parent_nav_cny"] = str(
                    _decimal(daily["nav_cny"]) - _decimal(parent["nav_cny"])
                )
                row[role + "_minus_parent_cash_cny"] = str(
                    _decimal(daily["cash_cny"]) - _decimal(parent["cash_cny"])
                )
                row[role + "_minus_parent_positive_names"] = (
                    daily["positive_names"] - parent["positive_names"]
                )
                row[role + "_minus_parent_raw_holdings"] = json.dumps(
                    {
                        code: daily["holdings"].get(code, 0) - parent["holdings"].get(code, 0)
                        for code in sorted(set(daily["holdings"]) | set(parent["holdings"]))
                        if daily["holdings"].get(code, 0) != parent["holdings"].get(code, 0)
                    },
                    sort_keys=True,
                )
                for kind, keys in (
                    ("holdings", ("holdings", "pending_share_rights")),
                    ("risk_state", (*RISK_FLAGS, "reason")),
                ):
                    differs = any(daily[key] != parent[key] for key in keys)
                    row[role + "_parent_" + kind + "_differ"] = differs
                    if differs and first_differences[role][kind] is None:
                        first_differences[role][kind] = parent["session"]
            bridge = _decimal(parent["nav_cny"]) + _decimal(
                parent["cumulative_transaction_fees_cny"]
            )
            bridge_peak = max(bridge_peak, bridge)
            bridge_worst = max(bridge_worst, 1 - bridge / bridge_peak)
            row["accounting_bridge_nav_cny"] = str(bridge)
            row["accounting_bridge_drawdown"] = str(1 - bridge / bridge_peak)
            row["native_zero_minus_accounting_bridge_nav_cny"] = str(
                _decimal(zero["nav_cny"]) - bridge
            )
            row["parent_minus_benchmark_nav_cny"] = str(
                _decimal(parent["nav_cny"]) - _decimal(benchmark["nav_cny"])
            )
            row["zero_minus_benchmark_nav_cny"] = str(
                _decimal(zero["nav_cny"]) - _decimal(benchmark["nav_cny"])
            )
            csv_rows.append(row)
        summaries[segment] = dict(
            paths={role: path["summary"] for role, path in paths.items()},
            first_difference_sessions=first_differences,
            native_zero_minus_parent_final_nav_cny=row["zero_minus_parent_nav_cny"],
            parent_minus_benchmark_total_return=str(
                (_decimal(parent["nav_cny"]) - _decimal(benchmark["nav_cny"])) / INITIAL_CASH
            ),
            zero_minus_benchmark_total_return=str(
                (_decimal(zero["nav_cny"]) - _decimal(benchmark["nav_cny"])) / INITIAL_CASH
            ),
            accounting_bridge=dict(
                method="SAME_PARENT_FILLS_AND_HOLDINGS_PLUS_CUMULATIVE_TRANSACTION_FEES",
                native_execution_recomputed=False,
                affordability_and_risk_recomputed=False,
                final_nav_cny=str(bridge),
                transaction_fee_addback_cny=parent["cumulative_transaction_fees_cny"],
                total_return=str(bridge / INITIAL_CASH - 1),
                maximum_drawdown=str(bridge_worst),
                native_zero_minus_bridge_final_nav_cny=row[
                    "native_zero_minus_accounting_bridge_nav_cny"
                ],
            ),
        )
    for role, root in roots.items():
        require(
            all(_pin(root / name) == pin for name, pin in expected_pins[role].items()),
            "NATIVE_COMPARISON_INPUT_CHANGED",
        )
    output.mkdir()
    csv_path = output / "daily-comparison.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    report = dict(
        schema_version=SCHEMA,
        state="COMPLETE_PINNED_NATIVE_PATH_COMPARISON",
        input_roots={role: str(root) for role, root in roots.items()},
        input_evidence_pins=expected_pins,
        input_evidence_id=digest(expected_pins),
        initial_cash_cny=str(INITIAL_CASH),
        segments=summaries,
        csv_pin=_pin(csv_path),
        source_sha256={
            "src/qtrade/research/personal_native_comparison.py": file_hash(Path(__file__))
        },
        native_ledger_absolute_tolerance_cny=str(MONEY_TOLERANCE),
        cash_shares_nav_fees_turnover_reconciled=True,
        risk_nav_high_water_drawdown_reconciled=True,
        risk_flags_compared_as_recorded=True,
        risk_policy_recomputed=False,
        raw_price_and_corporate_action_source_audit_performed=False,
        model_called=False,
        personal_economic_admission=False,
        historical_pit_certified=False,
        profit_or_alpha_certified=False,
        paper_admission=False,
        live_trading_enabled=False,
        limitations=[
            "COMPLETE_PATHS_REQUIRED_WITH_IDENTICAL_EXECUTION_SESSIONS",
            "SOURCE_AND_CORPORATE_ACTION_TERMS_REMAIN_OUTER_EXECUTION_CHECKS",
            "FEE_SCHEDULE_TERMS_REMAIN_OUTER_EXECUTION_CHECKS",
            "CLOSE_RISK_OBSERVATIONS_HAVE_NEXT_SESSION_EXECUTION_EFFECT",
            "PASSIVE_BENCHMARK_FLAGS_FOLLOW_ITS_DECLARED_ACTION_POLICY",
            "ALL_2026_IS_PREVIOUSLY_OBSERVED_HISTORY",
        ],
    )
    report["comparison_id"] = digest(report)
    write_once(output / "comparison.json", report)
    return report
