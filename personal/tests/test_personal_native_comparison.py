"""Pinned native comparisons reject coherent-looking ledger and input changes."""

import csv
import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal_native_comparison import FILES, ROLES, SEGMENTS, compare_paths


def write_json(path: Path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def file_pins(root: Path):
    return {
        segment + "/" + name: dict(
            bytes=(root / segment / name).stat().st_size, sha256=file_hash(root / segment / name)
        )
        for segment in SEGMENTS
        for name in FILES
    }


def native_path(
    root: Path, quantity: int, fee: str, *, bonus=False, etf=False, passive=False, shock=False
):
    root.mkdir()
    for segment in SEGMENTS:
        folder = root / segment
        folder.mkdir()
        sessions = (
            ["2025-01-02", "2025-01-03", "2025-01-06"]
            if segment == "valid"
            else ["2026-01-05", "2026-01-06", "2026-01-07"]
        )
        code = "SH510300" if etf else "SH600001"
        prices = [
            Decimal(value)
            for value in (("1.001", "1.002", "1.101") if etf else ("10", "9.90", "10.10"))
        ]
        if shock:
            prices[1] = Decimal("8")
        cash, previous_nav, peak = Decimal("30000"), Decimal("30000"), Decimal("30000")
        positions, orders, observations, daily, reports = [], [], [], [], []
        holdings = 0
        total_fees = Decimal(0)
        for offset, (session, price) in enumerate(zip(sessions, prices, strict=True)):
            share_credit = 100 if bonus and offset == 1 else 0
            holdings += share_credit
            credit = Decimal("7") if offset == 2 else Decimal(0)
            cash += credit
            daily_fee, turnover = Decimal(0), Decimal(0)
            if offset in (0, 2):
                shares = quantity if offset == 0 else holdings
                direction = 1 if offset == 0 else 0
                value, daily_fee = shares * price, Decimal(fee)
                cash += (value if direction == 0 else -value) - daily_fee
                holdings += shares if direction == 1 else -shares
                turnover = value
                orders.append(
                    dict(
                        order_id=session + ":ORDER",
                        session=session,
                        instrument=code,
                        direction=direction,
                        raw_shares=shares,
                        price=str(price),
                        trade_value=str(value),
                        fee=str(daily_fee),
                        cash_after=str(cash),
                        fee_components=dict(
                            commission=str(daily_fee),
                            regulatory="0",
                            transfer="0",
                            stamp="0",
                            total=str(daily_fee),
                        ),
                    )
                )
            market = holdings * price
            receivable = Decimal("7") if offset == 1 else Decimal(0)
            nav = cash + market + receivable
            peak = max(peak, nav)
            positions.append(
                dict(
                    session=session,
                    cash=str(cash),
                    holdings={code: holdings} if holdings else {},
                    close_prices={code: str(price)} if holdings else {},
                    market_value=str(market),
                    net_asset_value=str(nav),
                    dividend_receivable_cny=str(receivable),
                    bonus_receivable_value_cny="0",
                    settlement_receivable_cny="0",
                    bonus_receivable_shares={},
                    bonus_receivable_prices={},
                )
            )
            observations.append(
                dict(
                    session=session,
                    nav=str(nav),
                    high_water=str(peak),
                    drawdown=str(1 - nav / peak),
                    warning=False,
                    stop_new=False,
                    halted=False,
                    budget_breached=False,
                    reason=None,
                )
            )
            if passive:
                observations[-1]["observed_drawdown_budget_exceeded"] = 1 - nav / peak >= Decimal(
                    "0.10"
                )
            daily.append(
                dict(
                    session=session,
                    cash=str(cash),
                    nav=str(nav),
                    stock_value=str(market),
                    fees=str(daily_fee),
                    cash_credit_cny=str(credit),
                    settlement_cash_credit_cny="0",
                    bonus_share_credits={code: share_credit} if share_credit else {},
                    dividend_receivable_cny=str(receivable),
                    bonus_receivable_value_cny="0",
                    settlement_receivable_cny="0",
                )
            )
            reports.append(
                dict(
                    account=float(nav),
                    cost=float(daily_fee / previous_nav),
                    turnover=float(turnover / previous_nav),
                    **{"return": float((nav - previous_nav + daily_fee) / previous_nav)},
                )
            )
            previous_nav = nav
            total_fees += daily_fee
        risk_document = dict(observations=observations)
        if passive:
            risk_document["mode"] = "PASSIVE_BENCHMARK_RISK_OBSERVATION_ONLY"
        for name, value in {
            "positions.json": dict(positions=positions),
            "execution-orders.json": dict(orders=orders),
            "risk.json": risk_document,
            "accounting.json": dict(daily=daily, total_fees=str(total_fees)),
        }.items():
            write_json(folder / name, value)
        pd.DataFrame(reports, index=pd.DatetimeIndex(sessions, name="datetime")).to_parquet(
            folder / "report.parquet"
        )


def three_paths(tmp_path, **kwargs):
    roots = {role: tmp_path / role for role in ROLES}
    for role, quantity, fee in (
        ("parent", 1000, "5"),
        ("zero", 1100, "0"),
        ("benchmark", 2000, "5"),
    ):
        native_path(roots[role], quantity, fee, passive=role == "benchmark", **kwargs)
    pins = {role: file_pins(root) for role, root in roots.items()}
    return roots, pins


def compare(roots, pins, output):
    return compare_paths(*(roots[role] for role in ROLES), output, expected_pins=pins)


def modify(root, name, update):
    path = root / "valid" / name
    value = json.loads(path.read_bytes())
    update(value)
    write_json(path, value)


def test_complete_pinned_paths_reconcile_actual_zero_and_separate_accounting_bridge(
    tmp_path, monkeypatch
):
    roots, pins = three_paths(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("COMPARISON_MUST_ONLY_READ_NATIVE_ARTIFACTS")

    monkeypatch.setattr("qtrade.research.qlib_core.components.model", forbidden)
    result = compare(roots, pins, tmp_path / "comparison")
    assert result["comparison_id"] == digest(
        {key: value for key, value in result.items() if key != "comparison_id"}
    )
    assert result["input_evidence_pins"] == pins
    assert result["input_evidence_id"] == digest(pins)
    assert result["cash_shares_nav_fees_turnover_reconciled"] is True
    assert (
        result["risk_policy_recomputed"]
        is result["model_called"]
        is result["personal_economic_admission"]
        is False
    )
    for segment in SEGMENTS:
        summary = result["segments"][segment]
        assert summary["paths"]["parent"]["final_nav_cny"] == "30097.00"
        assert summary["paths"]["zero"]["final_nav_cny"] == "30117.00"
        assert summary["paths"]["zero"]["transaction_fees_cny"] == "0"
        assert summary["native_zero_minus_parent_final_nav_cny"] == "20.00"
        assert summary["accounting_bridge"]["final_nav_cny"] == "30107.00"
        assert summary["accounting_bridge"]["native_zero_minus_bridge_final_nav_cny"] == "10.00"
        assert summary["accounting_bridge"]["native_execution_recomputed"] is False
        assert (
            summary["first_difference_sessions"]["zero"]["holdings"]
            == summary["paths"]["parent"]["first_session"]
        )
    rows = list(
        csv.DictReader((tmp_path / "comparison/daily-comparison.csv").open(encoding="utf-8"))
    )
    assert len(rows) == 6 and rows[0]["segment"] == "valid"
    assert rows[0]["parent_positive_names"] == "1"
    assert json.loads(rows[0]["zero_minus_parent_raw_holdings"]) == {"SH600001": 100}
    assert Decimal(rows[-1]["zero_minus_benchmark_nav_cny"]) == Decimal("-80")
    csv_path = tmp_path / "comparison/daily-comparison.csv"
    assert result["csv_pin"] == dict(bytes=csv_path.stat().st_size, sha256=file_hash(csv_path))


def test_bonus_share_credit_and_three_decimal_etf_prices_preserve_exact_notional(tmp_path):
    roots, pins = three_paths(tmp_path, bonus=True, etf=True)
    result = compare(roots, pins, tmp_path / "comparison")
    assert result["segments"]["valid"]["paths"]["zero"]["final_nav_cny"] == "30227.100"


def test_passive_benchmark_retains_observed_drawdown_breach_with_fixed_action_flags(tmp_path):
    roots, pins = three_paths(tmp_path, shock=True)
    result = compare(roots, pins, tmp_path / "comparison")
    benchmark = result["segments"]["valid"]["paths"]["benchmark"]
    assert Decimal(benchmark["maximum_drawdown"]) > Decimal("0.10")
    assert benchmark["first_observed_drawdown_budget_exceeded"] == "2025-01-03"
    assert benchmark["first_risk_observations"]["budget_breached"] is None


@pytest.mark.parametrize("change", ["missing_mode", "action_flag", "false_observation"])
def test_passive_benchmark_mode_actions_and_drawdown_observations_are_bound(tmp_path, change):
    roots, pins = three_paths(tmp_path, shock=True)
    if change == "missing_mode":
        modify(roots["benchmark"], "risk.json", lambda doc: doc.pop("mode"))
    elif change == "action_flag":
        modify(
            roots["benchmark"],
            "risk.json",
            lambda doc: doc["observations"][0].update(stop_new=True),
        )
    else:
        modify(
            roots["benchmark"],
            "risk.json",
            lambda doc: doc["observations"][1].update(observed_drawdown_budget_exceeded=False),
        )
    pins["benchmark"] = file_pins(roots["benchmark"])
    with pytest.raises(ValueError, match="BENCHMARK_RISK"):
        compare(roots, pins, tmp_path / "comparison")


def test_recorded_risk_state_differences_and_zero_fill_receipts_are_retained(tmp_path):
    roots, pins = three_paths(tmp_path)
    root = roots["parent"]

    def risk_change(doc):
        for row in doc["observations"][1:]:
            row.update(halted=True, reason="SOURCE_REVIEW_REQUIRED")

    modify(root, "risk.json", risk_change)

    def zero_receipt(doc):
        row = deepcopy(doc["orders"][0])
        row.update(order_id="ZERO_RECEIPT", raw_shares=0, trade_value="0", fee="0")
        row["fee_components"] = dict.fromkeys(row["fee_components"], "0")
        doc["orders"].insert(1, row)

    modify(root, "execution-orders.json", zero_receipt)
    pins["parent"] = file_pins(root)
    result = compare(roots, pins, tmp_path / "comparison")
    valid = result["segments"]["valid"]
    assert valid["first_difference_sessions"]["zero"]["risk_state"] == "2025-01-03"
    assert valid["paths"]["parent"]["first_risk_observations"]["halted"] == "2025-01-03"
    assert valid["paths"]["parent"]["zero_fill_rejections"] == 1


@pytest.mark.parametrize(
    "change",
    [
        "cash",
        "shares",
        "nav",
        "risk_drawdown",
        "high_water",
        "cost",
        "turnover",
        "share_credit",
        "fees",
    ],
)
def test_resealed_inconsistent_native_values_cannot_pass_independent_recomputation(
    tmp_path, change
):
    roots, pins = three_paths(tmp_path)
    root = roots["parent"]
    if change == "cash":
        modify(root, "positions.json", lambda doc: doc["positions"][0].update(cash="25000"))
    elif change == "shares":
        modify(
            root,
            "positions.json",
            lambda doc: doc["positions"][0]["holdings"].update(SH600001=1100),
        )
    elif change == "nav":
        modify(
            root, "positions.json", lambda doc: doc["positions"][0].update(net_asset_value="32000")
        )
    elif change == "risk_drawdown":
        modify(root, "risk.json", lambda doc: doc["observations"][0].update(drawdown="0.5"))
    elif change == "high_water":
        modify(root, "risk.json", lambda doc: doc["observations"][0].update(high_water="40000"))
    elif change in {"cost", "turnover"}:
        path = root / "valid/report.parquet"
        report = pd.read_parquet(path)
        report.loc[report.index[0], change] = 0.5
        report.to_parquet(path)
    elif change == "share_credit":
        modify(
            root,
            "accounting.json",
            lambda doc: doc["daily"][0]["bonus_share_credits"].update(SH600001=100),
        )
    else:
        modify(root, "accounting.json", lambda doc: doc.update(total_fees="0"))
    pins["parent"] = file_pins(root)
    with pytest.raises(ValueError, match="NATIVE_COMPARISON_"):
        compare(roots, pins, tmp_path / "forbidden-output")
    assert not (tmp_path / "forbidden-output").exists()


def test_synchronized_cash_nav_ledger_and_report_edits_still_reject_without_actual_trade_cash(
    tmp_path,
):
    roots, pins = three_paths(tmp_path)
    root = roots["parent"]
    modify(
        root,
        "positions.json",
        lambda doc: doc["positions"][0].update(cash="20095", net_asset_value="30095"),
    )
    modify(root, "accounting.json", lambda doc: doc["daily"][0].update(cash="20095", nav="30095"))
    modify(
        root,
        "risk.json",
        lambda doc: doc["observations"][0].update(nav="30095", high_water="30095", drawdown="0"),
    )
    path = root / "valid/report.parquet"
    report = pd.read_parquet(path)
    report.iloc[0, report.columns.get_loc("account")] = 30095
    report.iloc[0, report.columns.get_loc("return")] = 100 / 30000
    report.to_parquet(path)
    pins["parent"] = file_pins(root)
    with pytest.raises(ValueError, match="LEDGER_MISMATCH"):
        compare(roots, pins, tmp_path / "comparison")


@pytest.mark.parametrize(
    "change",
    [
        "nonzero_fee",
        "odd_buy",
        "same_day_sell",
        "duplicate_order",
        "risk_reset",
        "new_risk_after_stop",
    ],
)
def test_native_fee_lot_t1_order_and_sticky_risk_guards(tmp_path, change):
    roots, pins = three_paths(tmp_path)
    root = roots["zero"]
    if change == "nonzero_fee":

        def update(doc):
            doc["orders"][0]["fee"] = "0.01"
            doc["orders"][0]["fee_components"].update(commission="0.01", total="0.01")

        modify(root, "execution-orders.json", update)
    elif change == "odd_buy":
        modify(
            root,
            "execution-orders.json",
            lambda doc: doc["orders"][0].update(raw_shares=1101, trade_value="11010"),
        )
    elif change in {"same_day_sell", "new_risk_after_stop", "duplicate_order"}:

        def update(doc):
            extra = deepcopy(doc["orders"][0])
            if change != "duplicate_order":
                extra.update(order_id="EXTRA", raw_shares=100, trade_value="1000")
            if change == "same_day_sell":
                extra["direction"] = 0
            if change == "new_risk_after_stop":
                extra["session"] = "2025-01-03"
            doc["orders"].insert(1, extra)

        modify(root, "execution-orders.json", update)
    if change in {"risk_reset", "new_risk_after_stop"}:
        modify(root, "risk.json", lambda doc: doc["observations"][0].update(stop_new=True))
    pins["zero"] = file_pins(root)
    with pytest.raises(ValueError, match="NATIVE_COMPARISON_"):
        compare(roots, pins, tmp_path / "comparison")


@pytest.mark.parametrize(
    "change",
    ["changed_bytes", "different_dates", "missing_file", "extra_pin", "reused_root", "live"],
)
def test_closed_pins_exact_dates_and_live_false_fail_before_output(tmp_path, monkeypatch, change):
    roots, pins = three_paths(tmp_path)
    if change == "changed_bytes":
        with (roots["zero"] / "valid/positions.json").open("ab") as stream:
            stream.write(b" ")
    elif change == "different_dates":
        for name, key in (
            ("positions.json", "positions"),
            ("risk.json", "observations"),
            ("accounting.json", "daily"),
        ):
            modify(
                roots["zero"], name, lambda doc, key=key: doc[key][1].update(session="2025-01-04")
            )
        path = roots["zero"] / "valid/report.parquet"
        report = pd.read_parquet(path)
        report.index = pd.DatetimeIndex(["2025-01-02", "2025-01-04", "2025-01-06"])
        report.to_parquet(path)
        pins["zero"] = file_pins(roots["zero"])
    elif change == "missing_file":
        (roots["zero"] / "valid/report.parquet").unlink()
    elif change == "extra_pin":
        pins["zero"]["valid/extra.json"] = dict(bytes=1, sha256="0" * 64)
    elif change == "reused_root":
        roots["zero"] = roots["parent"]
    else:
        monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError):
        compare(roots, pins, tmp_path / "forbidden-output")
    assert not (tmp_path / "forbidden-output").exists()


def test_unknown_infinite_and_duplicate_json_values_cannot_be_resealed(tmp_path):
    roots, pins = three_paths(tmp_path)
    path = roots["parent"] / "valid/positions.json"
    path.write_bytes(b'{"positions":[],"positions":[NaN]}')
    pins["parent"] = file_pins(roots["parent"])
    with pytest.raises(ValueError):
        compare(roots, pins, tmp_path / "comparison")


def test_output_must_be_fresh_and_disjoint_from_retained_inputs(tmp_path):
    roots, pins = three_paths(tmp_path)
    with pytest.raises(ValueError, match="OUTPUT_OVERLAP"):
        compare(roots, pins, roots["parent"] / "comparison")
    output = tmp_path / "comparison"
    output.mkdir()
    with pytest.raises(ValueError, match="FRESH_OUTPUT"):
        compare(roots, pins, output)
