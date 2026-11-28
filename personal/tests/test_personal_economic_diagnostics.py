"""Fixed-path accounting, stop-new decision clocks and sealed-export failures."""

import json
import tarfile
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest

from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import FeeBand, FeeSchedule
from qtrade.research.personal_economic_diagnostics import (
    DOCUMENTS,
    analyze_segment,
    run_diagnostics,
    verify_replay_export,
)


def path_documents(*, buy_price="10", sell_price="10.10", shares=600):
    schedule = FeeSchedule(
        status="RESEARCH_SCENARIO",
        aggregation="PER_EXECUTION_FILL",
        rounding="EACH_COMPONENT_HALF_UP_FEN",
        historical_basis="CURRENT_SCENARIO_REPLAY",
        bands=(
            FeeBand(
                effective_from="2025-01-01",
                effective_until="2026-12-31",
                commission_rate="0.0005",
                minimum_commission_cny="5.00",
                commission_includes_regulatory_fees=True,
                additional_regulatory_rate="0",
                transfer_rate="0.00001",
                sell_stamp_rate="0.0005",
            ),
        ),
    )
    sessions = ["2026-01-05", "2026-01-06"]
    contract = dict(
        initial_cash_cny="30000",
        live_trading_enabled=False,
        max_positive_positions=5,
        fees=schedule.descriptor(),
        risk=dict(status="RESEARCH_SCENARIO", stop_new_drawdown="0.07"),
    )
    orders, positions, daily, risks, decisions = [], [], [], [], []
    cash, total = Decimal("30000"), Decimal(0)
    for day, price, direction in zip(sessions, (buy_price, sell_price), (1, 0), strict=True):
        value = Decimal(price) * shares
        components = schedule.calculate(value, direction, day)
        cash += (value if direction == 0 else -value) - components["total"]
        equity = value if direction == 1 else Decimal(0)
        nav = cash + equity
        total += components["total"]
        orders.append(
            dict(
                order_id=day + ":ORDER",
                session=day,
                instrument="SH600001",
                direction=direction,
                raw_shares=shares,
                trade_value=str(value),
                price=price,
                fee=str(components["total"]),
                fee_components={key: str(value) for key, value in components.items()},
                rejection=None,
            )
        )
        positions.append(
            dict(
                session=day,
                cash=str(cash),
                market_value=str(equity),
                net_asset_value=str(nav),
                holdings={"SH600001": shares} if direction == 1 else {},
                close_prices={"SH600001": price} if direction == 1 else {},
                bonus_receivable_value_cny="0",
                dividend_receivable_cny="0",
                settlement_receivable_cny="0",
            )
        )
        daily.append(
            dict(
                session=day,
                cash=str(cash),
                nav=str(nav),
                fees=str(components["total"]),
                cash_credit_cny="0.00",
                settlement_cash_credit_cny="0.00",
            )
        )
        risks.append(
            dict(
                session=day,
                nav=str(nav),
                stop_new=True,
                halted=False,
                warning=False,
                reason=None,
                drawdown="0.07",
            )
        )
        decisions.append(
            dict(
                session=day,
                risk_accepts_new=direction == 1,
                rebalance=True,
                orders=[orders[-1]["order_id"]],
                exclusions=[],
            )
        )
    metrics = dict(
        final_nav_cny=str(nav), total_fees_cny=str(total), total_return=float(nav / 30000 - 1)
    )
    return {
        "contract.json": contract,
        "positions.json": {"positions": positions},
        "execution-orders.json": {"orders": orders},
        "risk.json": {"observations": risks},
        "decisions.json": {"decisions": decisions},
        "market-path.json": {"metrics": metrics},
        "accounting.json": dict(
            daily=daily, total_fees=str(total), cash_shares_nav_cost_turnover_reconciled=True
        ),
    }, metrics


def raw_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def byte_pin(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def sealed_export(
    tmp_path: Path, *, invalid_manifest=False, unsafe_member=False, bad_recorder=False
):
    documents, metrics = path_documents()
    job_id = "1" * 32
    root = "runtime/runs/" + job_id + "/"
    artifacts = {
        segment + "/" + name: raw_json(documents[name])
        for segment in ("valid", "test")
        for name in DOCUMENTS
    }
    artifacts["predictions.parquet"] = b"fixed forecast placeholder for software tests"
    files = {}
    for name, raw in artifacts.items():
        for prefix in (root, root + "readback/", root + "artifacts/recorder/artifacts/"):
            files[prefix + name] = raw
    recorder_pins = {name: byte_pin(raw)["sha256"] for name, raw in artifacts.items()}
    if bad_recorder:
        recorder_pins["valid/positions.json"] = "f" * 64
    accepted = dict(
        parent_result_id="2" * 64,
        model_fit_count=0,
        live_trading_enabled=False,
        prediction_sha256=byte_pin(artifacts["predictions.parquet"])["sha256"],
        segments={segment: dict(metrics=metrics) for segment in ("valid", "test")},
        recorder=dict(recorder_id="recorder", artifact_sha256=recorder_pins),
        exact_parent_economic_file_sha256={
            segment: {
                name: byte_pin(artifacts[segment + "/" + name])["sha256"] for name in DOCUMENTS
            }
            for segment in ("valid", "test")
        },
    )
    accepted["result_id"] = digest(accepted)
    files[root + "acceptance.json"] = raw_json(accepted)
    files[root + "result.json"] = raw_json(
        {k: v for k, v in accepted.items() if k not in {"recorder", "result_id"}}
    )
    manifest = {name: byte_pin(raw) for name, raw in files.items()}
    if invalid_manifest:
        manifest[root + "valid/positions.json"]["sha256"] = "0" * 64
    files["export-pins.json"] = raw_json(manifest)
    if unsafe_member:
        files["../escape.json"] = b"{}"
    export = tmp_path / "public-export.tar.gz"
    with tarfile.open(export, "x:gz") as archive:
        for name, raw in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            archive.addfile(member, BytesIO(raw))
    pin = byte_pin(export.read_bytes())
    receipt = dict(
        exit_code=0,
        job_id=job_id,
        result_id=accepted["result_id"],
        **pin,
        artifacts=len(manifest),
        recorder_triples=len(artifacts),
        model_fit_count=0,
        personal_economic_admission=False,
        paper_admission=False,
        live_trading_enabled=False,
    )
    proof = dict(
        schema_version="qtrade.personal-s5-real-replay-independent-export-verification.v1",
        method="EXACT_BYTE_EQUIVALENCE_TO_PREVIOUSLY_INDEPENDENTLY_RECONCILED_C0",
        job_id=job_id,
        result_id=accepted["result_id"],
        parent_result_id=accepted["parent_result_id"],
        archive_pin=pin,
        all_export_pins_verified=len(manifest),
        recorder_triples_verified=len(artifacts),
        prediction_sha256=accepted["prediction_sha256"],
        parent_independent_audit_id="3" * 64,
        personal_economic_admission=False,
        paper_admission=False,
        live_trading_enabled=False,
        economic_comparisons={
            segment: dict(economic_files=list(DOCUMENTS), metrics=metrics)
            for segment in ("valid", "test")
        },
    )
    proof["verification_id"] = digest(proof)
    receipt_path = tmp_path / "real-replay-export-done.json"
    proof_path = tmp_path / "real-replay-independent-verification.json"
    receipt_path.write_bytes(raw_json(receipt))
    proof_path.write_bytes(raw_json(proof))
    return export, receipt_path, proof_path


def test_exact_fee_floor_tax_turnover_cash_and_accounting_bridge():
    documents, metrics = path_documents()
    analyzed = analyze_segment(documents, metrics)
    summary = analyzed["summary"]
    assert summary["fee_components_cny"] == dict(
        commission="10.00", regulatory="0.00", transfer="0.12", stamp="3.03", total="13.15"
    )
    assert summary["minimum_commission_binding_fills"] == 2
    assert summary["minimum_commission_increment_cny"] == "3.97"
    assert summary["proportional_commission_rounded_cny"] == "6.03"
    assert Decimal(summary["fees_fraction_initial_capital"]) == Decimal("13.15") / 30000
    assert Decimal(summary["gross_trade_value_cny"]) == 12060
    assert Decimal(summary["one_way_turnover_initial_capital"]) == Decimal("0.201")
    assert Decimal(summary["final_nav_cny"]) == Decimal("30046.85")
    bridge = summary["fixed_path_fee_addback_accounting_bridge"]
    assert Decimal(bridge["final_nav_cny"]) == 30060
    assert (
        bridge["affordability_and_risk_recomputed"] is bridge["native_zero_fee_replay_run"] is False
    )
    assert summary["executable_benchmark"]["total_return"] is None
    expected_cash = (Decimal("23994.94") / Decimal("29994.94") + 1) / 2
    assert Decimal(summary["cash_exposure"]["mean_cash_fraction"]) == expected_cash
    assert summary["cash_exposure"]["all_cash_closes"] == 1


def test_close_trigger_does_not_retroactively_block_same_day_buy():
    documents, metrics = path_documents()
    summary = analyze_segment(documents, metrics)["summary"]
    assert summary["first_close_stop_new_session"] == "2026-01-05"
    assert summary["first_blocked_decision_session"] == "2026-01-06"
    blocked = summary["risk_gate_groups"]["blocks_new_risk"]
    assert blocked["completed_closes"] == 1
    assert Decimal(blocked["buy_value_cny"]) == 0
    assert Decimal(blocked["sell_value_cny"]) == 6060
    documents["decisions.json"]["decisions"][0]["risk_accepts_new"] = False
    with pytest.raises(ValueError, match="NEW_BUY_WHILE_BLOCKED"):
        analyze_segment(documents, metrics)


@pytest.mark.parametrize(
    ("buy_price", "sell_price", "binding", "commission"),
    [
        ("100", "100", 0, "10.00"),
        ("100.10", "100.20", 0, "10.02"),
        ("99.99", "99.99", 2, "10.00"),
    ],
)
def test_minimum_binding_is_compared_before_component_half_up(
    buy_price, sell_price, binding, commission
):
    documents, metrics = path_documents(buy_price=buy_price, sell_price=sell_price, shares=100)
    summary = analyze_segment(documents, metrics)["summary"]
    assert summary["minimum_commission_binding_fills"] == binding
    assert summary["fee_components_cny"]["commission"] == commission
    if buy_price == "99.99":
        assert summary["minimum_commission_increment_cny"] == "0.00"


def test_native_float_emission_noise_does_not_accumulate_in_decimal_cash():
    documents, metrics = path_documents()
    for row in documents["positions.json"]["positions"]:
        for key in ("cash", "net_asset_value"):
            row[key] = str(Decimal(row[key]) + Decimal("0.00000000003"))
    summary = analyze_segment(documents, metrics)["summary"]
    assert Decimal(summary["final_nav_cny"]) == Decimal("30046.85")
    documents["positions.json"]["positions"][-1]["cash"] = "30046.86"
    with pytest.raises(ValueError, match="NATIVE_LEDGER_MISMATCH"):
        analyze_segment(documents, metrics)


def test_zero_fill_is_unbilled_and_retained_in_rejection_count():
    documents, metrics = path_documents()
    rejected = deepcopy(documents["execution-orders.json"]["orders"][0])
    rejected.update(
        order_id="zero",
        raw_shares=0,
        trade_value="0",
        price=None,
        fee="0",
        rejection="NATIVE_TRADABILITY_BLOCK",
    )
    rejected["fee_components"] = {key: "0.00" for key in rejected["fee_components"]}
    documents["execution-orders.json"]["orders"].append(rejected)
    summary = analyze_segment(documents, metrics)["summary"]
    assert summary["filled_orders"] == 2
    assert summary["zero_fill_rejection_counts"] == {"NATIVE_TRADABILITY_BLOCK": 1}


@pytest.mark.parametrize("change", ["fee", "notional", "partial", "risk_grid"])
def test_invalid_fee_notional_or_incomplete_path_is_rejected(change):
    documents, metrics = path_documents()
    if change == "fee":
        documents["execution-orders.json"]["orders"][0]["fee_components"]["commission"] = "4.00"
    elif change == "notional":
        documents["execution-orders.json"]["orders"][0]["trade_value"] = "6000.01"
    elif change == "partial":
        documents["market-path.json"]["metrics"] = None
    else:
        documents["risk.json"]["observations"].pop()
    with pytest.raises(ValueError):
        analyze_segment(documents, metrics)


def test_export_full_inventory_recorder_copies_and_create_only_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    paths = sealed_export(tmp_path)
    verified = verify_replay_export(*paths)
    assert verified["provenance"]["all_export_pins_verified"] == 47
    assert verified["provenance"]["recorder_triples_verified"] == 15
    output = tmp_path / "diagnostics"
    report = run_diagnostics(*paths, output)
    assert report["diagnostics_id"] == digest(
        {k: v for k, v in report.items() if k != "diagnostics_id"}
    )
    assert report["native_zero_fee_replay_run"] is report["portfolio_execution"] is False
    assert (
        report["personal_economic_admission"]
        is report["paper_admission"]
        is report["live_trading_enabled"]
        is False
    )
    assert {path.name for path in output.iterdir()} == {
        "economic-diagnostics.json",
        "valid-fills.csv",
        "valid-daily.csv",
        "test-fills.csv",
        "test-daily.csv",
    }
    with pytest.raises(ValueError, match="OUTPUT_EXISTS"):
        run_diagnostics(*paths, output)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"invalid_manifest": True}, "EXPORT_PINS"),
        ({"unsafe_member": True}, "ARCHIVE_MEMBER"),
        ({"bad_recorder": True}, "RECORDER_COPIES"),
    ],
)
def test_resealed_export_internal_failures_are_rejected(tmp_path, kwargs, error):
    with pytest.raises(ValueError, match=error):
        verify_replay_export(*sealed_export(tmp_path, **kwargs))
    assert not (tmp_path.parent / "escape.json").exists()


def test_archive_mutation_and_independent_report_mutation_are_rejected(tmp_path):
    paths = sealed_export(tmp_path)
    original = paths[0].read_bytes()
    paths[0].write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="ARCHIVE_PIN"):
        verify_replay_export(*paths)
    paths[0].write_bytes(original)
    proof = json.loads(paths[2].read_bytes())
    proof["parent_result_id"] = "f" * 64
    paths[2].write_bytes(raw_json(proof))
    with pytest.raises(ValueError, match="INDEPENDENT_REPORT"):
        verify_replay_export(*paths)


def test_live_enabled_environment_rejected_before_output(tmp_path, monkeypatch):
    paths = sealed_export(tmp_path)
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="LIVE_DISABLED"):
        run_diagnostics(*paths, output)
    assert not output.exists()
