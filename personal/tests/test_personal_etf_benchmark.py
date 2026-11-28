"""Synthetic ETF contracts and real Qlib accounts, without strategy evidence."""

import json
import subprocess
import sys
from copy import deepcopy
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal_etf_benchmark import (
    CODE,
    NAMESPACE,
    POLICY,
    REQUIRED_SOURCES,
    RISK_MODE,
    _audit_segment,
    _audit_source,
    _exchange_class,
    _fees,
    _prepare_provider,
    _risk_observations,
    affordable_units,
    create_contract,
    maximum_buy_price,
    run_benchmark,
)


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


@pytest.fixture
def synthetic(tmp_path):
    pytest.importorskip("qlib", reason="real Qlib0.9.7 required")
    import pandas as pd

    calendar = [
        "2024-12-31",
        "2025-01-02",
        "2025-01-03",
        "2025-01-06",
        "2025-01-07",
        "2025-01-08",
        "2025-01-09",
        "2025-01-10",
        "2025-01-13",
        "2025-01-14",
        "2025-01-15",
        "2025-01-16",
    ]
    source_root = tmp_path / "source"
    source_root.mkdir()
    official_root = tmp_path / "official-fixture"
    official_root.mkdir()
    official = {}
    for identity in sorted(REQUIRED_SOURCES | {"DIVIDEND_2025", "DIVIDEND_2026"}):
        path = official_root / (identity + ".txt")
        path.write_text("SYNTHETIC SOFTWARE FIXTURE " + identity + "\n", encoding="utf-8")
        official[identity] = {
            "path": path.name,
            "url": "https://www.sse.com.cn/synthetic-fixture/" + identity,
            "sha256": file_hash(path),
            "bytes": path.stat().st_size,
        }
    dividends = [
        {
            "event_id": "SYNTHETIC_A",
            "instrument": CODE,
            "publication_date": "2024-12-31",
            "record_session": calendar[2],
            "ex_session": calendar[3],
            "credit_session": calendar[5],
            "gross_cash_per_unit": "0.088",
            "tax_per_unit": "0",
            "source_id": "DIVIDEND_2025",
        },
        {
            "event_id": "SYNTHETIC_B",
            "instrument": CODE,
            "publication_date": "2025-01-08",
            "record_session": calendar[7],
            "ex_session": calendar[8],
            "credit_session": calendar[10],
            "gross_cash_per_unit": "0.123",
            "tax_per_unit": "0",
            "source_id": "DIVIDEND_2026",
        },
    ]
    rows = []
    previous_close = Decimal("3.351")
    factor = 1.0
    for session in calendar:
        event = next((event for event in dividends if event["ex_session"] == session), None)
        cash = Decimal(0) if event is None else Decimal(event["gross_cash_per_unit"])
        preclose = previous_close - cash
        if event is not None:
            factor *= float(previous_close / preclose)
        row = {
            "date": session,
            "instrument": "sh.510300",
            "raw_valid": True,
            "tradestatus": "1",
            "t_plus_one": True,
            "execution_admitted": False,
            "historical_pit_certified": False,
            "buy_eligible": True,
            "sell_eligible": True,
            "factor": factor,
            "volume": 10_000_000.0,
            "amount": float(preclose * 10_000_000),
            "preclose": float(preclose),
            "limit_up": float(
                (preclose * Decimal("1.10")).quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
            ),
            "limit_down": float(
                (preclose * Decimal(".90")).quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
            ),
        }
        for field in ("open", "high", "low", "close"):
            row[field] = float(preclose)
            row["hfq_" + field] = float(preclose) * factor
        rows.append(row)
        previous_close = preclose
    source = source_root / "synthetic-etf.parquet"
    pd.DataFrame(rows).to_parquet(source, index=False)
    policy = source_root / "synthetic-policy.json"
    freeze = {
        "schema_version": "qtrade.personal-p1-etf-policy-freeze.v1",
        "purpose": "PREVIOUSLY_OBSERVED_HISTORY_RESEARCH_SCENARIO",
        "benchmark_results_computed": False,
        "historical_pit_certified": False,
        "live_trading_enabled": False,
        "source_pin": {"sha256": file_hash(source), "bytes": source.stat().st_size},
        "segments": {
            "valid": {"start": calendar[1], "end": calendar[5], "sessions": 5},
            "test": {"start": calendar[6], "end": calendar[10], "sessions": 5},
        },
        "policy": deepcopy(POLICY),
        "official_sources": official,
        "dividends": dividends,
        "parent_prediction_sha256": "0" * 64,
    }
    write_json(policy, freeze)
    return {
        "root": tmp_path,
        "rows": rows,
        "source": source,
        "policy": policy,
        "official_root": official_root,
        "freeze": freeze,
        "calendar": calendar,
    }


def contract_for(case, *, refresh_source=False):
    if refresh_source:
        import pandas as pd

        pd.DataFrame(case["rows"]).to_parquet(case["source"], index=False)
        case["freeze"]["source_pin"] = {
            "sha256": file_hash(case["source"]),
            "bytes": case["source"].stat().st_size,
        }
        write_json(case["policy"], case["freeze"])
    return create_contract(
        source_path=case["source"],
        policy_path=case["policy"],
        expected_policy_sha256=file_hash(case["policy"]),
    )


def execute(case, contract=None, *, record=False):
    return run_benchmark(
        contract=contract or contract_for(case),
        source_path=case["source"],
        policy_path=case["policy"],
        official_source_root=case["official_root"],
        output=case["root"] / "output",
        record=record,
    )


def read_case(case, segment, name):
    return json.loads((case["root"] / "output" / segment / name).read_text(encoding="utf-8"))


def test_mill_price_and_upper_price_half_up_are_exact():
    assert maximum_buy_price("3.355") == Decimal("3.691")
    assert maximum_buy_price("3.351") == Decimal("3.686")
    with pytest.raises(ValueError, match="ORIGINAL_MILL_PRICE"):
        maximum_buy_price("3.3511")


@pytest.mark.parametrize("cash,expected", [("340.10", 100), ("340.09", 0), ("5", 0)])
def test_exact_cash_minimum_and_mill_price_affordability(cash, expected):
    fees = _fees(POLICY, "2025-01-02", "2026-10-29")
    assert (
        affordable_units(cash=cash, price="3.351", raw_limit=100, fees=fees, session="2025-01-02")
        == expected
    )
    assert fees.calculate("6000", 1, "2025-01-02") == {
        "commission": Decimal("5.00"),
        "regulatory": Decimal("0.00"),
        "transfer": Decimal("0.00"),
        "stamp": Decimal("0.00"),
        "total": Decimal("5.00"),
    }


def test_native_accounts_dividend_receivables_and_no_reinvestment(synthetic):
    result = execute(synthetic)
    assert result["state"] == "COMPLETED" and result["model_fit_count"] == 0
    for segment in ("valid", "test"):
        rows = read_case(synthetic, segment, "positions.json")["positions"]
        orders = read_case(synthetic, segment, "execution-orders.json")["orders"]
        assert len(rows) == 5 and len(orders) == 1
        units = orders[0]["raw_shares"]
        assert units == orders[0]["requested_raw_shares"] and units % 100 == 0
        assert all(row["holdings"] == {CODE: units} for row in rows)
        assert rows[0]["cash"] > 0 and rows[-1]["cash"] > rows[0]["cash"]
        assert Decimal(rows[2]["dividend_receivable_cny"]) > 0
        assert Decimal(rows[4]["dividend_receivable_cny"]) == 0
        assert rows[2]["cash"] == rows[0]["cash"]
        assert all(
            row["net_asset_value"] == pytest.approx(rows[0]["net_asset_value"], abs=1e-8)
            for row in rows
        )
        assert rows[-1]["holdings"] == rows[0]["holdings"]
        accounting = read_case(synthetic, segment, "accounting.json")
        assert accounting["cash_raw_units_dividends_native_report_reconciled"] is True
        assert sum(Decimal(row["cash_credit_cny"]) for row in accounting["daily"]) > 0
    assert result["segments"]["valid"]["engine_account_initializations"] == 1
    assert result["segments"]["test"]["engine_account_initializations"] == 1


def test_native_capacity_partial_fill_uses_one_legal_lot_and_exact_minimum(synthetic):
    synthetic["rows"][0]["volume"] = 15000.0
    synthetic["rows"][0]["amount"] = 15000.0 * synthetic["rows"][0]["close"]
    result = execute(synthetic, contract_for(synthetic, refresh_source=True))
    assert result["state"] == "COMPLETED"
    order = read_case(synthetic, "valid", "execution-orders.json")["orders"][0]
    assert order["raw_shares"] == 100 < order["requested_raw_shares"]
    assert order["trade_value"] == 335.1 and order["fee"] == 5.0
    assert order["price"] == 3.351 and order["factor"] == 1.0


def test_first_session_rejection_preserves_null_and_never_enters_later(synthetic):
    synthetic["rows"][1]["buy_eligible"] = False
    result = execute(synthetic, contract_for(synthetic, refresh_source=True))
    valid = result["segments"]["valid"]
    assert result["state"] == "COMPLETED_WITH_REJECTIONS"
    assert valid["state"] == "REJECTED_INITIAL_FILL" and valid["metrics"] is None
    assert valid["accepted_nav"] is None
    orders = read_case(synthetic, "valid", "execution-orders.json")["orders"]
    assert len(orders) == 1 and orders[0]["raw_shares"] == 0 and orders[0]["fee"] == 0
    assert all(
        row["holdings"] == {}
        for row in read_case(synthetic, "valid", "positions.json")["positions"]
    )


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ("off_tick", "ORIGINAL_MILL_PRICE"),
        ("missing_raw", "SOURCE_RAW_TRADING_STATUS"),
        ("unexplained_factor", "UNEXPLAINED_OR_MISSING_FACTOR_CHANGE"),
        ("wrong_ex_date", "DIVIDEND_CALENDAR"),
    ],
)
def test_invalid_sources_reject_with_retained_failure(synthetic, mutation, reason):
    if mutation == "off_tick":
        synthetic["rows"][1]["open"] = 3.3511
    elif mutation == "missing_raw":
        synthetic["rows"][1]["raw_valid"] = False
    elif mutation == "unexplained_factor":
        synthetic["rows"][1]["factor"] = 1.02
        for field in ("open", "high", "low", "close"):
            synthetic["rows"][1]["hfq_" + field] = synthetic["rows"][1][field] * 1.02
    else:
        synthetic["freeze"]["dividends"][0]["ex_session"] = synthetic["calendar"][4]
    contract = contract_for(synthetic, refresh_source=True)
    with pytest.raises(ValueError, match=reason):
        execute(synthetic, contract)
    failure = json.loads((synthetic["root"] / "output/failure.json").read_text(encoding="utf-8"))
    assert failure["metrics"] is None and failure["accepted_nav"] is None


def test_native_source_and_official_physical_pins_are_checked_before_output(synthetic):
    contract = contract_for(synthetic)
    contract["native_source_sha256"]["qlib.backtest.exchange"] = "f" * 64
    with pytest.raises(ValueError, match="CONTRACT_IDENTITY_OR_SOURCE"):
        execute(synthetic, contract)
    assert not (synthetic["root"] / "output").exists()
    contract = contract_for(synthetic)
    entry = next(iter(synthetic["freeze"]["official_sources"].values()))
    (synthetic["official_root"] / entry["path"]).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="OFFICIAL_SOURCE_PHYSICAL_PIN"):
        execute(synthetic, contract)


def test_runtime_versions_and_provider_recorder_source_pins_are_bound(synthetic):
    contract = contract_for(synthetic)
    assert set(contract["runtime"]["versions"]) == {
        "python",
        "qlib",
        "numpy",
        "pandas",
        "pyarrow",
        "mlflow",
    }
    assert contract["runtime"]["versions"]["qlib"] == "0.9.7"
    assert {
        "qlib.contrib.evaluate",
        "qlib.data.data",
        "qlib.data.storage.file_storage",
        "qlib.workflow.recorder",
        "pandas.io.parquet",
        "pyarrow.parquet.core",
    } <= set(contract["runtime"]["source_sha256"])
    contract["runtime"]["source_sha256"]["qlib.workflow.recorder"] = "f" * 64
    with pytest.raises(ValueError, match="CONTRACT_IDENTITY_OR_SOURCE"):
        execute(synthetic, contract)
    assert not (synthetic["root"] / "output").exists()


def test_native_gap_guard_and_second_order_rejection_keep_cash_and_fifo(synthetic):
    import pandas as pd
    import qlib
    from qlib.backtest.decision import Order
    from qlib.backtest.position import Position

    from qtrade.research.personal.exchange import FifoLedger

    contract = contract_for(synthetic)
    frame, _ = _audit_source(contract, synthetic["source"])
    runtime = synthetic["root"] / "direct-native-fixture"
    runtime.mkdir()
    provider, quotes = _prepare_provider(frame, synthetic["calendar"], runtime)
    qlib.init(
        provider_uri=str(provider),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    first = synthetic["calendar"][1]
    ledger = FifoLedger(synthetic["calendar"])
    exchange = _exchange_class(
        frame,
        quotes,
        _fees(POLICY, first, synthetic["calendar"][10]),
        first,
        Decimal("3.350"),
        ledger,
    )(
        start_time=frame.index[0],
        end_time=frame.index[-1],
        codes=[CODE],
        subscribe_fields=list(quotes.columns),
        freq="day",
        deal_price="open",
        trade_unit=100,
        limit_threshold=("$buy_block", "$sell_block"),
        volume_threshold=("cum", "$capacity"),
        open_cost=0.0,
        close_cost=0.0,
        min_cost=0.0,
        impact_cost=0.0,
    )
    position = Position(cash=30000)
    order = Order(
        stock_id=CODE,
        amount=100,
        direction=Order.BUY,
        start_time=pd.Timestamp(first),
        end_time=pd.Timestamp(first),
    )
    order.benchmark_order_id = first + ":INITIAL_BUY"
    assert exchange.deal_order(order, position=position)[:2] == (0.0, 0.0)
    assert exchange.events[0]["rejection"] == "EXECUTION_GAP_ABOVE_PREDECLARED_PRICE"
    assert position.get_cash() == 30000 and not ledger.names()
    with pytest.raises(ValueError, match="SINGLE_INITIAL_BUY_ONLY"):
        exchange.deal_order(order, position=position)


def test_native_interval_requires_an_observed_following_calendar_session(synthetic):
    synthetic["rows"] = synthetic["rows"][:-1]
    with pytest.raises(ValueError, match="COMPLETE_EXECUTION_WINDOW"):
        contract_for(synthetic, refresh_source=True)


def test_risk_budget_boundary_uses_exact_reconciled_nav():
    positions = [
        {"session": "2025-01-02", "net_asset_value": 30000.0},
        {"session": "2025-01-03", "net_asset_value": 27000.000000000004},
    ]
    daily = [
        {"session": "2025-01-02", "nav": "30000.00"},
        {"session": "2025-01-03", "nav": "27000.00"},
    ]
    risk = _risk_observations(positions, daily)
    assert Decimal(risk["observations"][1]["drawdown"]) == Decimal("0.10")
    assert risk["observations"][1]["observed_drawdown_budget_exceeded"] is True


def test_native_files_feed_independent_comparison(synthetic):
    from qtrade.research.personal_native_comparison import FILES, _pin, _segment

    execute(synthetic)
    output = synthetic["root"] / "output"
    pins = {
        segment + "/" + name: _pin(output / segment / name)
        for segment in ("valid", "test")
        for name in FILES
    }
    for segment in ("valid", "test"):
        replayed = _segment(output, segment, pins, role="benchmark")
        assert replayed["summary"]["completed_closes"] == 5
        assert replayed["summary"]["risk_mode"] == RISK_MODE


def test_serialized_contract_runs_normal_native_entry(synthetic):
    contract = contract_for(synthetic)
    path = synthetic["source"].parent / "contract.json"
    write_json(path, contract)
    restored = json.loads(path.read_text(encoding="utf-8"))
    assert type(restored["fees"]["bands"]) is list
    result = execute(synthetic, restored)
    assert result["state"] == "COMPLETED"
    assert result["contract_id"] == contract["contract_id"]


def test_cli_cross_process_contract_scope_acceptance_and_recorder(synthetic):
    from qtrade.research.personal.contract import digest

    contract = contract_for(synthetic)
    contract_path = synthetic["source"].parent / "contract-cli.json"
    write_json(contract_path, contract)
    runtime = synthetic["root"] / "cli-runtime"
    protected = synthetic["root"] / "protected-original"
    runtime.mkdir()
    protected.mkdir()
    scope_path = synthetic["source"].parent / "scope.json"
    scope = {
        "schema_version": "qtrade.personal-etf-benchmark-scope.v1",
        "runtime_root": str(runtime),
        "read_only_roots": [str(synthetic["source"].parent), str(synthetic["official_root"])],
        "protected_roots": [str(protected)],
    }
    write_json(scope_path, scope)
    script = Path(__file__).resolve().parents[1] / "scripts/run_personal_etf_benchmark.py"
    output = runtime / "benchmark"
    command = [
        sys.executable,
        "-B",
        str(script),
        "--scope",
        str(scope_path),
        "--scope-sha256",
        file_hash(scope_path),
        "--source",
        str(synthetic["source"]),
        "--policy",
        str(synthetic["policy"]),
        "--policy-sha256",
        file_hash(synthetic["policy"]),
        "--contract",
        str(contract_path),
        "--contract-sha256",
        file_hash(contract_path),
        "--official-source-root",
        str(synthetic["official_root"]),
        "--output",
        str(output),
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    response = json.loads(completed.stdout.strip().splitlines()[-1])
    accepted = json.loads((output / "acceptance.json").read_text(encoding="utf-8"))
    assert response["result_id"] == accepted["result_id"]
    assert accepted["result_id"] == digest(
        {key: value for key, value in accepted.items() if key != "result_id"}
    )
    assert accepted["contract_id"] == contract["contract_id"]
    assert accepted["contract_sha256"] == file_hash(contract_path)
    assert accepted["policy_sha256"] == file_hash(synthetic["policy"])
    assert accepted["entry_source_sha256"] == {
        "scripts/run_personal_etf_benchmark.py": file_hash(script)
    }
    assert accepted["model_fit_count"] == 0
    recording = accepted["recorder"]
    assert recording["native_recorder_roundtrip_verified"] is True
    for name, pin in recording["artifact_sha256"].items():
        for path in (
            output / name,
            output / "readback" / name,
            output / "artifacts" / recording["recorder_id"] / "artifacts" / name,
        ):
            assert file_hash(path) == pin


def test_independent_audit_rejects_changed_native_turnover(synthetic):
    import pandas as pd

    execute(synthetic)
    contract = contract_for(synthetic)
    frame, _ = _audit_source(contract, synthetic["source"])
    report = pd.read_parquet(synthetic["root"] / "output/valid/report.parquet")
    report.iloc[0, report.columns.get_loc("turnover")] += 0.001
    with pytest.raises(ValueError, match="INDEPENDENT_NATIVE_REPORT"):
        _audit_segment(
            frame,
            contract["execution_segments"]["valid"],
            read_case(synthetic, "valid", "positions.json")["positions"],
            read_case(synthetic, "valid", "execution-orders.json")["orders"],
            contract["dividends"],
            report,
        )


def test_other_allocations_and_stock_tax_import_are_rejected(synthetic):
    synthetic["freeze"]["policy"]["initial_cash_budget_fraction"] = "0.50"
    write_json(synthetic["policy"], synthetic["freeze"])
    with pytest.raises(ValueError, match="FROZEN_PASSIVE_POLICY"):
        contract_for(synthetic)
    synthetic["freeze"]["policy"] = deepcopy(POLICY)
    synthetic["freeze"]["policy"]["fees"]["sell_stamp_rate"] = "0.0005"
    write_json(synthetic["policy"], synthetic["freeze"])
    with pytest.raises(ValueError, match="FROZEN_PASSIVE_POLICY"):
        contract_for(synthetic)


def test_unadjusted_prices_and_dividends_have_one_economic_effect(synthetic):
    contract = contract_for(synthetic)
    frame, audit = _audit_source(contract, synthetic["source"])
    assert len(audit["factor_changes"]) == 2
    assert audit["hfq_used_for_execution_or_valuation"] is False
    assert frame.loc[synthetic["calendar"][3], "preclose"] == pytest.approx(3.351 - 0.088)
    assert frame.loc[synthetic["calendar"][8], "preclose"] == pytest.approx(3.351 - 0.088 - 0.123)


def test_drawdown_observation_has_no_passive_trading_action(synthetic):
    prior = Decimal("3.351")
    factor = 1.0
    by_ex = {event["ex_session"]: event for event in synthetic["freeze"]["dividends"]}
    for offset, row in enumerate(synthetic["rows"]):
        event = by_ex.get(row["date"])
        cash = Decimal(0) if event is None else Decimal(event["gross_cash_per_unit"])
        preclose = prior - cash
        if event is not None:
            factor *= float(prior / preclose)
        close = (preclose * (Decimal(".93") if offset else Decimal(1))).quantize(
            Decimal(".001"), rounding=ROUND_HALF_UP
        )
        row.update(
            preclose=float(preclose),
            factor=factor,
            limit_up=float(
                (preclose * Decimal("1.1")).quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
            ),
            limit_down=float(
                (preclose * Decimal(".9")).quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
            ),
            amount=float(close * Decimal(str(row["volume"]))),
        )
        for field in ("open", "high", "low", "close"):
            row[field], row["hfq_" + field] = float(close), float(close) * factor
        prior = close
    execute(synthetic, contract_for(synthetic, refresh_source=True))
    for segment in ("valid", "test"):
        risk = read_case(synthetic, segment, "risk.json")
        assert risk["mode"] == RISK_MODE
        assert any(row["observed_drawdown_budget_exceeded"] for row in risk["observations"])
        assert all(
            not row[field]
            for row in risk["observations"]
            for field in ("warning", "stop_new", "halted", "budget_breached")
        )
        assert len(read_case(synthetic, segment, "execution-orders.json")["orders"]) == 1


def test_recorder_etf_identity_and_three_copies(synthetic):
    result = execute(synthetic, record=True)
    assert result["state"] == "COMPLETED"
    output = synthetic["root"] / "output"
    recording = json.loads((output / "recording.json").read_text(encoding="utf-8"))
    assert (
        recording["namespace"] == NAMESPACE
        and recording["native_recorder_roundtrip_verified"] is True
    )
    for name, pin in recording["artifact_sha256"].items():
        assert file_hash(output / name) == file_hash(output / "readback" / name) == pin
        assert (
            file_hash(output / "artifacts" / recording["recorder_id"] / "artifacts" / name) == pin
        )
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=(output / "mlruns").as_uri())
    run = client.get_run(recording["recorder_id"])
    assert run.data.tags["mlflow.runName"] == "observed-history-sh510300-passive-buy-and-hold"
    assert run.data.tags["qtrade.model_fit_count"] == "0"
