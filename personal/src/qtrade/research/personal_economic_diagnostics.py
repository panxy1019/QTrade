"""Decimal diagnostics of a sealed personal C0 execution path.

Reuse audit: FeeSchedule is the native settlement fee authority. The published
accounting ledger is checked against the same frozen fills and close snapshots.
The existing public-export verifier supplies the original RAW/FIFO audit link.
vn.py account/gateway components do not supply this retrospective provenance.
Adding fees to an unchanged path is an accounting bridge. A native zero-fee
run requires its own execution contract, task and Recorder.
"""

from __future__ import annotations

import csv
import json
import os
import re
import tarfile
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import FeeBand, FeeSchedule, number, require
from qtrade.research.qlib_core.contract import plain_path, write_once

SCHEMA = "qtrade.personal-fixed-path-economic-diagnostics.v1"
SEGMENTS = ("valid", "test")
DOCUMENTS = (
    "contract.json",
    "accounting.json",
    "positions.json",
    "execution-orders.json",
    "risk.json",
    "decisions.json",
    "market-path.json",
)
FEE_COMPONENTS = ("commission", "regulatory", "transfer", "stamp", "total")
ZERO = Decimal(0)
FEN = Decimal("0.01")
NATIVE_TOLERANCE_CNY = Decimal("0.000001")


def _json(raw: bytes, *, decimals: bool = False) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        require(len(items) == len(dict(items)), "ECONOMIC_DIAGNOSTICS_DUPLICATE_JSON_KEY")
        return dict(items)

    def invalid_constant(value: str) -> None:
        raise ValueError("PERSONAL_ECONOMIC_DIAGNOSTICS_NONFINITE_JSON_" + value)

    result = json.loads(
        raw,
        object_pairs_hook=pairs,
        parse_constant=invalid_constant,
        parse_float=Decimal if decimals else float,
    )
    require(type(result) is dict, "ECONOMIC_DIAGNOSTICS_JSON_OBJECT")
    return result


def _pin(path: Path) -> dict[str, Any]:
    return dict(bytes=path.stat().st_size, sha256=file_hash(path))


def _decimal(value: Any) -> Decimal:
    require(type(value) in (str, int, Decimal), "ECONOMIC_DIAGNOSTICS_DECIMAL_INPUT")
    return number(str(value), "ECONOMIC_DIAGNOSTICS_NONNEGATIVE_FINITE_NUMBER")


def _close(left: Decimal, right: Decimal) -> None:
    require(
        abs(left - right) <= NATIVE_TOLERANCE_CNY, "ECONOMIC_DIAGNOSTICS_NATIVE_LEDGER_MISMATCH"
    )


def verify_replay_export(
    export: Path, receipt_path: Path, verification_path: Path
) -> dict[str, Any]:
    """Verify the pinned S5 public archive before interpreting economic records.

    All members are streamed and hashed. Files are never extracted or executed.
    The supplied independent report is the original-audit trust anchor. Its
    identity and archive binding are checked without a private signing key.
    """
    paths = [plain_path(path) for path in (export, receipt_path, verification_path)]
    require(
        all(path.is_file() and path.stat().st_nlink == 1 for path in paths),
        "ECONOMIC_DIAGNOSTICS_INPUT_FILE",
    )
    export, receipt_path, verification_path = paths
    receipt = _json(receipt_path.read_bytes())
    proof = _json(verification_path.read_bytes())
    require(
        proof["schema_version"]
        == "qtrade.personal-s5-real-replay-independent-export-verification.v1"
        and proof["method"] == "EXACT_BYTE_EQUIVALENCE_TO_PREVIOUSLY_INDEPENDENTLY_RECONCILED_C0"
        and proof["verification_id"]
        == digest({k: v for k, v in proof.items() if k != "verification_id"}),
        "ECONOMIC_DIAGNOSTICS_INDEPENDENT_REPORT",
    )
    archive_pin = _pin(export)
    require(
        receipt["exit_code"] == 0
        and archive_pin
        == proof["archive_pin"]
        == {key: receipt[key] for key in ("bytes", "sha256")},
        "ECONOMIC_DIAGNOSTICS_ARCHIVE_PIN",
    )
    require(
        all(
            receipt[key] is False and proof[key] is False
            for key in ("personal_economic_admission", "paper_admission", "live_trading_enabled")
        ),
        "ECONOMIC_DIAGNOSTICS_ADMISSION_FLAGS",
    )
    job_id = receipt["job_id"]
    require(
        type(job_id) is str
        and re.fullmatch(r"[0-9a-f]{32}", job_id) is not None
        and job_id == proof["job_id"],
        "ECONOMIC_DIAGNOSTICS_JOB_ID",
    )
    root = "runtime/runs/" + job_id + "/"
    selected = {"export-pins.json", root + "acceptance.json", root + "result.json"}
    selected.update(root + segment + "/" + name for segment in SEGMENTS for name in DOCUMENTS)
    pins, files, total = {}, {}, 0
    with tarfile.open(export, "r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            require(
                member.isfile()
                and not path.is_absolute()
                and not PureWindowsPath(member.name).drive
                and ".." not in path.parts
                and "\\" not in member.name
                and path.as_posix() == member.name
                and member.name not in pins
                and member.size < 1024**3,
                "ECONOMIC_DIAGNOSTICS_ARCHIVE_MEMBER",
            )
            total += member.size
            require(total < 12 * 1024**3, "ECONOMIC_DIAGNOSTICS_ARCHIVE_SIZE")
            stream = archive.extractfile(member)
            require(stream is not None, "ECONOMIC_DIAGNOSTICS_ARCHIVE_STREAM")
            hashed, size, blocks = sha256(), 0, []
            for block in iter(lambda stream=stream: stream.read(1024**2), b""):
                hashed.update(block)
                size += len(block)
                if member.name in selected:
                    blocks.append(block)
            require(size == member.size, "ECONOMIC_DIAGNOSTICS_ARCHIVE_TRUNCATED")
            pins[member.name] = dict(bytes=size, sha256=hashed.hexdigest())
            if member.name in selected:
                files[member.name] = b"".join(blocks)
    manifest = _json(files.pop("export-pins.json"))
    require(
        set(pins) == set(manifest) | {"export-pins.json"}
        and len(manifest) == receipt["artifacts"] == proof["all_export_pins_verified"]
        and all(pins[name] == expected for name, expected in manifest.items())
        and _pin(export) == archive_pin,
        "ECONOMIC_DIAGNOSTICS_EXPORT_PINS",
    )
    accepted = _json(files.pop(root + "acceptance.json"))
    require(
        accepted["result_id"]
        == receipt["result_id"]
        == proof["result_id"]
        == digest({k: v for k, v in accepted.items() if k != "result_id"})
        and accepted["parent_result_id"] == proof["parent_result_id"]
        and accepted["model_fit_count"] == receipt["model_fit_count"] == 0
        and accepted["live_trading_enabled"] is False
        and set(accepted["segments"]) == set(SEGMENTS),
        "ECONOMIC_DIAGNOSTICS_ACCEPTANCE_BINDING",
    )
    require(
        _json(files.pop(root + "result.json"))
        == {k: v for k, v in accepted.items() if k not in {"result_id", "recorder"}},
        "ECONOMIC_DIAGNOSTICS_RESULT_BINDING",
    )
    require(
        pins[root + "predictions.parquet"]["sha256"]
        == accepted["prediction_sha256"]
        == proof["prediction_sha256"],
        "ECONOMIC_DIAGNOSTICS_PREDICTION_PIN",
    )
    recorder = accepted["recorder"]
    for name, expected in recorder["artifact_sha256"].items():
        copies = [
            root + name,
            root + "readback/" + name,
            root + "artifacts/" + recorder["recorder_id"] + "/artifacts/" + name,
        ]
        require(
            all(
                pins[copy] == pins[copies[0]] and pins[copy]["sha256"] == expected
                for copy in copies
            ),
            "ECONOMIC_DIAGNOSTICS_RECORDER_COPIES",
        )
    require(
        len(recorder["artifact_sha256"])
        == receipt["recorder_triples"]
        == proof["recorder_triples_verified"],
        "ECONOMIC_DIAGNOSTICS_RECORDER_COUNT",
    )
    for segment in SEGMENTS:
        original = accepted["exact_parent_economic_file_sha256"][segment]
        require(
            set(original) == set(proof["economic_comparisons"][segment]["economic_files"])
            and all(
                pins[root + segment + "/" + name]["sha256"] == expected
                for name, expected in original.items()
            )
            and accepted["segments"][segment]["metrics"]
            == proof["economic_comparisons"][segment]["metrics"],
            "ECONOMIC_DIAGNOSTICS_ORIGINAL_ECONOMIC_PINS",
        )
    documents = {}
    for segment in SEGMENTS:
        documents[segment] = {}
        for name in DOCUMENTS:
            value = _json(files.pop(root + segment + "/" + name), decimals=True)
            if name == "decisions.json":
                value = {
                    "decisions": [
                        {
                            key: row[key]
                            for key in (
                                "session",
                                "risk_accepts_new",
                                "rebalance",
                                "orders",
                                "exclusions",
                            )
                        }
                        for row in value["decisions"]
                    ]
                }
            documents[segment][name] = value
    return dict(
        acceptance=accepted,
        documents=documents,
        provenance=dict(
            job_id=job_id,
            export_path=str(export),
            archive_pin=archive_pin,
            receipt_pin=_pin(receipt_path),
            independent_verification_pin=_pin(verification_path),
            independent_verification_id=proof["verification_id"],
            inherited_parent_independent_audit_id=proof["parent_independent_audit_id"],
            all_export_pins_verified=len(manifest),
            recorder_triples_verified=len(recorder["artifact_sha256"]),
            economic_artifact_pins={
                segment + "/" + name: pins[root + segment + "/" + name]
                for segment in SEGMENTS
                for name in DOCUMENTS
            },
            original_raw_price_reaudit_performed=False,
            signature_recomputed_with_private_key=False,
        ),
    )


def _exposure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return dict(
            completed_closes=0,
            mean_cash_fraction=None,
            mean_equity_fraction=None,
            minimum_cash_fraction=None,
            maximum_equity_fraction=None,
            all_cash_closes=0,
        )
    cash = [Decimal(row["cash_fraction"]) for row in rows]
    equity = [Decimal(row["equity_fraction"]) for row in rows]
    return dict(
        completed_closes=len(rows),
        mean_cash_fraction=str(sum(cash, ZERO) / len(rows)),
        mean_equity_fraction=str(sum(equity, ZERO) / len(rows)),
        minimum_cash_fraction=str(min(cash)),
        maximum_equity_fraction=str(max(equity)),
        all_cash_closes=sum(row["all_cash"] for row in rows),
    )


def analyze_segment(documents: dict[str, Any], recorded_metrics: dict[str, Any]) -> dict[str, Any]:
    """Check and summarize a complete path with Decimal cash and fee arithmetic."""
    contract = documents["contract.json"]
    require(
        contract["live_trading_enabled"] is False
        and recorded_metrics is not None
        and documents["market-path.json"]["metrics"] is not None,
        "ECONOMIC_DIAGNOSTICS_COMPLETE_PATH_REQUIRED",
    )
    fee_fields = dict(contract["fees"])
    fee_fields["bands"] = tuple(FeeBand(**band) for band in fee_fields["bands"])
    schedule = FeeSchedule(**fee_fields)
    initial = _decimal(contract["initial_cash_cny"])
    require(initial > 0, "ECONOMIC_DIAGNOSTICS_INITIAL_CASH")
    positions = documents["positions.json"]["positions"]
    risks = documents["risk.json"]["observations"]
    decisions = documents["decisions.json"]["decisions"]
    accounting = documents["accounting.json"]
    sessions = [row["session"] for row in positions]
    require(
        bool(sessions)
        and sessions == sorted(set(sessions))
        and all(
            [row["session"] for row in rows] == sessions
            for rows in (risks, decisions, accounting["daily"])
        )
        and accounting["cash_shares_nav_cost_turnover_reconciled"] is True,
        "ECONOMIC_DIAGNOSTICS_DAILY_GRID",
    )
    decision_by_session = {row["session"]: row for row in decisions}
    orders = documents["execution-orders.json"]["orders"]
    require(
        len({row["order_id"] for row in orders}) == len(orders)
        and all(row["session"] in decision_by_session for row in orders),
        "ECONOMIC_DIAGNOSTICS_ORDER_GRID",
    )
    by_session = defaultdict(list)
    fills = []
    for order in orders:
        require(
            type(order["raw_shares"]) is int
            and order["raw_shares"] >= 0
            and type(order["direction"]) is int
            and order["direction"] in (0, 1),
            "ECONOMIC_DIAGNOSTICS_FILL_QUANTITY",
        )
        value = _decimal(order["trade_value"])
        expected = schedule.calculate(value, order["direction"], order["session"])
        require(
            set(order["fee_components"]) == set(FEE_COMPONENTS)
            and expected
            == {key: _decimal(amount) for key, amount in order["fee_components"].items()}
            and _decimal(order["fee"]) == expected["total"],
            "ECONOMIC_DIAGNOSTICS_FILL_FEE_OR_NOTIONAL",
        )
        if order["raw_shares"] == 0:
            require(value == 0, "ECONOMIC_DIAGNOSTICS_ZERO_FILL_NOTIONAL")
            continue
        require(
            value > 0 and value == _decimal(order["price"]) * order["raw_shares"],
            "ECONOMIC_DIAGNOSTICS_POSITIVE_FILL_VALUE",
        )
        require(
            order["direction"] == 0
            or decision_by_session[order["session"]]["risk_accepts_new"] is True,
            "ECONOMIC_DIAGNOSTICS_NEW_BUY_WHILE_BLOCKED",
        )
        band = next(
            band
            for band in schedule.bands
            if band.effective_from <= order["session"] <= band.effective_until
        )
        proportional = value * Decimal(band.commission_rate)
        rounded = proportional.quantize(FEN, rounding=ROUND_HALF_UP)
        row = dict(
            order_id=order["order_id"],
            session=order["session"],
            instrument=order["instrument"],
            direction=order["direction"],
            raw_shares=order["raw_shares"],
            raw_price_cny=str(_decimal(order["price"])),
            trade_value_cny=str(value),
            commission_rate=band.commission_rate,
            minimum_commission_cny=band.minimum_commission_cny,
            proportional_commission_unrounded_cny=str(proportional),
            proportional_commission_rounded_cny=str(rounded),
            minimum_commission_binding=proportional < Decimal(band.minimum_commission_cny),
            minimum_commission_increment_cny=str(expected["commission"] - rounded),
            fees_fraction_initial_capital=str(expected["total"] / initial),
            fees_fraction_trade_value=str(expected["total"] / value),
            **{key + "_cny": str(expected[key]) for key in FEE_COMPONENTS},
        )
        fills.append(row)
        by_session[order["session"]].append(row)
    daily, cash, prior_nav, peak, bridge_peak, cumulative_fees = (
        [],
        initial,
        initial,
        initial,
        initial,
        ZERO,
    )
    worst, bridge_worst = ZERO, ZERO
    for position, risk, decision, ledger in zip(
        positions, risks, decisions, accounting["daily"], strict=True
    ):
        require(
            type(decision["risk_accepts_new"]) is bool
            and type(decision["rebalance"]) is bool
            and all(type(risk[key]) is bool for key in ("stop_new", "halted", "warning")),
            "ECONOMIC_DIAGNOSTICS_RISK_FLAGS",
        )
        day_fills = by_session[position["session"]]
        buy = sum(
            (Decimal(row["trade_value_cny"]) for row in day_fills if row["direction"] == 1), ZERO
        )
        sell = sum(
            (Decimal(row["trade_value_cny"]) for row in day_fills if row["direction"] == 0), ZERO
        )
        fees = sum((Decimal(row["total_cny"]) for row in day_fills), ZERO)
        cash += (
            sell
            - buy
            - fees
            + _decimal(ledger["cash_credit_cny"])
            + _decimal(ledger["settlement_cash_credit_cny"])
        )
        equity = sum(
            (
                _decimal(position["close_prices"][code]) * quantity
                for code, quantity in position["holdings"].items()
            ),
            ZERO,
        )
        receivables = sum(
            (
                _decimal(position[key])
                for key in (
                    "bonus_receivable_value_cny",
                    "dividend_receivable_cny",
                    "settlement_receivable_cny",
                )
            ),
            ZERO,
        )
        nav = cash + equity + receivables
        require(
            cash >= 0
            and nav > 0
            and len(position["holdings"]) <= contract["max_positive_positions"]
            and all(
                type(quantity) is int and quantity > 0 for quantity in position["holdings"].values()
            ),
            "ECONOMIC_DIAGNOSTICS_CASH_OR_NAV",
        )
        for actual, expected in (
            (cash, position["cash"]),
            (cash, ledger["cash"]),
            (equity, position["market_value"]),
            (nav, position["net_asset_value"]),
            (nav, ledger["nav"]),
            (fees, ledger["fees"]),
            (nav, risk["nav"]),
        ):
            _close(actual, _decimal(expected))
        cumulative_fees += fees
        bridge_nav = nav + cumulative_fees
        peak, bridge_peak = max(peak, nav), max(bridge_peak, bridge_nav)
        worst, bridge_worst = (
            max(worst, 1 - nav / peak),
            max(bridge_worst, 1 - bridge_nav / bridge_peak),
        )
        daily.append(
            dict(
                session=position["session"],
                cash_cny=str(cash),
                equity_cny=str(equity),
                receivables_cny=str(receivables),
                nav_cny=str(nav),
                cash_fraction=str(cash / nav),
                equity_fraction=str(equity / nav),
                all_cash=equity == 0 and receivables == 0,
                holding_names=len(position["holdings"]),
                buy_value_cny=str(buy),
                sell_value_cny=str(sell),
                gross_trade_value_cny=str(buy + sell),
                one_way_turnover_prior_close_nav=str((buy + sell) / prior_nav / 2),
                fees_cny=str(fees),
                cumulative_fees_cny=str(cumulative_fees),
                nav_change_cny=str(nav - prior_nav),
                decision_accepts_new_risk=decision["risk_accepts_new"],
                scheduled_rebalance=decision["rebalance"],
                close_stop_new=risk["stop_new"],
                close_halted=risk["halted"],
                close_warning=risk["warning"],
                close_risk_reason=risk.get("reason"),
                fixed_path_fee_addback_nav_cny=str(bridge_nav),
            )
        )
        prior_nav = nav
    _close(cumulative_fees, _decimal(accounting["total_fees"]))
    _close(cumulative_fees, _decimal(recorded_metrics["total_fees_cny"]))
    _close(prior_nav, _decimal(recorded_metrics["final_nav_cny"]))
    components = {
        key: sum((Decimal(row[key + "_cny"]) for row in fills), ZERO) for key in FEE_COMPONENTS
    }
    gross = sum((Decimal(row["trade_value_cny"]) for row in fills), ZERO)
    groups = {}
    for accepts in (True, False):
        rows = [row for row in daily if row["decision_accepts_new_risk"] is accepts]
        groups["accepts_new_risk" if accepts else "blocks_new_risk"] = dict(
            **_exposure(rows),
            first_session=rows[0]["session"] if rows else None,
            last_session=rows[-1]["session"] if rows else None,
            scheduled_rebalances=sum(row["scheduled_rebalance"] for row in rows),
            observed_nav_change_cny=str(
                sum((Decimal(row["nav_change_cny"]) for row in rows), ZERO)
            ),
            buy_value_cny=str(sum((Decimal(row["buy_value_cny"]) for row in rows), ZERO)),
            sell_value_cny=str(sum((Decimal(row["sell_value_cny"]) for row in rows), ZERO)),
            fees_cny=str(sum((Decimal(row["fees_cny"]) for row in rows), ZERO)),
        )
    first_stop = next((row for row in risks if row["stop_new"]), None)
    summary = dict(
        first_session=sessions[0],
        last_session=sessions[-1],
        initial_capital_cny=str(initial),
        final_nav_cny=str(prior_nav),
        observed_total_return=str(prior_nav / initial - 1),
        maximum_drawdown=str(worst),
        filled_orders=len(fills),
        fee_status=schedule.status,
        risk_status=contract["risk"]["status"],
        fee_contract=contract["fees"],
        risk_contract=contract["risk"],
        fee_components_cny={key: str(value) for key, value in components.items()},
        fees_fraction_initial_capital=str(cumulative_fees / initial),
        fees_fraction_gross_trade_value=str(cumulative_fees / gross) if gross else None,
        minimum_commission_binding_fills=sum(row["minimum_commission_binding"] for row in fills),
        proportional_commission_rounded_cny=str(
            sum((Decimal(row["proportional_commission_rounded_cny"]) for row in fills), ZERO)
        ),
        minimum_commission_increment_cny=str(
            sum((Decimal(row["minimum_commission_increment_cny"]) for row in fills), ZERO)
        ),
        gross_trade_value_cny=str(gross),
        buy_trade_value_cny=str(
            sum((Decimal(row["trade_value_cny"]) for row in fills if row["direction"] == 1), ZERO)
        ),
        sell_trade_value_cny=str(
            sum((Decimal(row["trade_value_cny"]) for row in fills if row["direction"] == 0), ZERO)
        ),
        two_sided_turnover_initial_capital=str(gross / initial),
        one_way_turnover_initial_capital=str(gross / initial / 2),
        summed_daily_one_way_turnover_prior_close_nav=str(
            sum((Decimal(row["one_way_turnover_prior_close_nav"]) for row in daily), ZERO)
        ),
        cash_exposure=_exposure(daily),
        risk_gate_groups=groups,
        first_close_stop_new_session=None if first_stop is None else first_stop["session"],
        first_close_stop_new_reason=None if first_stop is None else first_stop.get("reason"),
        first_close_stop_new_drawdown=None if first_stop is None else first_stop["drawdown"],
        first_blocked_decision_session=groups["blocks_new_risk"]["first_session"],
        stop_new_close_count=sum(row["stop_new"] for row in risks),
        halted_close_count=sum(row["halted"] for row in risks),
        zero_fill_rejection_counts=dict(
            Counter(row["rejection"] for row in orders if row["raw_shares"] == 0)
        ),
        decision_exclusion_counts=dict(
            Counter(item["reason"] for row in decisions for item in row["exclusions"])
        ),
        fixed_path_fee_addback_accounting_bridge=dict(
            final_nav_cny=str(prior_nav + cumulative_fees),
            total_return=str((prior_nav + cumulative_fees) / initial - 1),
            maximum_drawdown=str(bridge_worst),
            fills_and_holdings_frozen=True,
            affordability_and_risk_recomputed=False,
            native_zero_fee_replay_run=False,
        ),
        executable_benchmark=dict(
            state="UNAVAILABLE", identifier=None, total_return=None, excess_return=None
        ),
    )
    return dict(summary=summary, fills=fills, daily=daily)


def run_diagnostics(
    export: Path, receipt: Path, verification: Path, output: Path
) -> dict[str, Any]:
    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
        "ECONOMIC_DIAGNOSTICS_LIVE_DISABLED",
    )
    output = plain_path(output, exists=False)
    require(not output.exists(), "ECONOMIC_DIAGNOSTICS_OUTPUT_EXISTS")
    verified = verify_replay_export(export, receipt, verification)
    accepted = verified["acceptance"]
    analyzed = {
        segment: analyze_segment(
            verified["documents"][segment], accepted["segments"][segment]["metrics"]
        )
        for segment in SEGMENTS
    }
    source_root = Path(__file__).resolve().parents[3]
    sources = [
        "src/qtrade/research/personal_economic_diagnostics.py",
        "src/qtrade/research/personal/fees.py",
        "src/qtrade/research/personal/contract.py",
        "scripts/analyze_personal_economics.py",
    ]
    report = dict(
        schema_version=SCHEMA,
        job_id=verified["provenance"]["job_id"],
        result_id=accepted["result_id"],
        parent_result_id=accepted["parent_result_id"],
        prediction_sha256=accepted["prediction_sha256"],
        provenance=verified["provenance"],
        source_sha256={name: file_hash(source_root / name) for name in sources},
        methodology=dict(
            arithmetic="DECIMAL_FROM_JSON_LEXEMES_AND_FEN_FEE_SCHEDULE",
            native_float_emission_tolerance_cny=str(NATIVE_TOLERANCE_CNY),
            one_way_turnover="SUM_ABSOLUTE_BUY_AND_SELL_NOTIONAL_DIVIDED_BY_TWO_AND_EXPLICIT_DENOMINATOR",
            cash_exposure="UNWEIGHTED_MEAN_OF_COMPLETED_CLOSE_CASH_DIVIDED_BY_NAV",
            stop_new_statistics="OBSERVED_GROUPS_BY_EXECUTION_DECISION_RISK_ACCEPTS_NEW",
            cash_interest_modeled=False,
            stop_new_causal_effect_estimated=False,
        ),
        segments={segment: analyzed[segment]["summary"] for segment in SEGMENTS},
        native_zero_fee_replay_run=False,
        executable_benchmark_admitted=False,
        all_2026_observed=True,
        model_calls=False,
        portfolio_execution=False,
        personal_economic_admission=False,
        paper_admission=False,
        live_trading_enabled=False,
        rolling_enabled=False,
        limitations=[
            "MINIMUM_FEE_AGGREGATION_ROUNDING_AND_RISK_THRESHOLDS_ARE_UNCONFIRMED_RESEARCH_SCENARIOS",
            "FIXED_PATH_FEE_ADDBACK_IS_AN_ACCOUNTING_BRIDGE",
            "NATIVE_ZERO_FEE_REPLAY_REQUIRES_SEPARATE_CONTRACT_TASK_AND_RECORDER",
            "STOP_NEW_GROUP_STATISTICS_DO_NOT_IDENTIFY_CAUSAL_OPPORTUNITY_COST",
            "EXECUTABLE_BENCHMARK_AND_EXCESS_RETURN_UNAVAILABLE",
            "ORIGINAL_RAW_SOURCE_AND_FIFO_AUDIT_INHERITED_BY_PINNED_EXPORT_BYTES",
        ],
    )
    report["diagnostics_id"] = digest(report)
    output.mkdir(parents=True, exist_ok=False)
    for segment in SEGMENTS:
        for key in ("fills", "daily"):
            rows = analyzed[segment][key]
            if rows:
                with (output / (segment + "-" + key + ".csv")).open(
                    "x", encoding="utf-8", newline=""
                ) as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    write_once(output / "economic-diagnostics.json", report)
    return report
