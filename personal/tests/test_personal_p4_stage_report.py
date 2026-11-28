"""Stage CLI boundaries over digest-checked synthetic SQLite books and HFQ history."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest
from test_personal_contract import software_contract
from test_personal_p3_paper import stamp
from test_personal_p4_observation import calendar, make_account, update_state

from qtrade.research import personal_p4_daily as daily
from qtrade.research import personal_p4_stage_report as stage
from qtrade.research.dynamic_pool import FIELDS
from qtrade.research.personal.contract import digest
from qtrade.research.personal_p3_paper import ACCOUNT_ID, CANDIDATE_ACCOUNT_ID
from qtrade.research.personal_p3_strategy import P3Policy, p3_contract


def reference(path):
    return {"path": str(path), "sha256": daily._pin(path)["sha256"]}


def file_state(roots):
    return {str(path): (path.read_bytes(), path.stat().st_mtime_ns)
            for root in roots for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def report_context(tmp_path, monkeypatch):
    def create(count=20, control_count=22):
        p4 = tmp_path / "p4"
        source, control, candidate = tmp_path / "shared", tmp_path / "control", p4 / "paper"
        make_account(control, ACCOUNT_ID, count=control_count, start=1)
        make_account(candidate, CANDIDATE_ACCOUNT_ID, count=count, start=3)
        update_state(candidate, lambda value: value.update(start_session=calendar()[3]))
        folder = source / "snapshots" / calendar()[25] / "accepted"
        files = {}
        for number in range(1, 7):
            code = f"SH60000{number}"
            path = folder / "history" / (code + ".parquet")
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"date": calendar(), "instrument": code, "hfq_open": 10.0,
                          "raw_valid": True, "adjustment_valid": True}).to_parquet(path)
            files[code] = str(path)
        daily._write(folder / "manifest.json", {"sessions": calendar()[:26]})
        daily._write(folder / "bundle.json", {
            "root": str(folder), "history_files": files,
            "manifest_pin": daily._pin(folder / "manifest.json")["sha256"],
            "observed_at": calendar()[25] + "T18:00:00+08:00",
        })
        daily._write(source / "state.json", {
            "last_session": calendar()[25], "history_files": files,
        })
        daily._write(tmp_path / "calendar.json", calendar())
        daily._write(tmp_path / "contract.json", software_contract().descriptor())
        daily._write(tmp_path / "benchmark-result.json", {"state": "SYNTHETIC_READ_ONLY_INPUT"})
        config = {
            "schema_version": daily.SCHEMA, "p4_root": str(p4),
            "paper_root": str(candidate), "control_paper_root": str(control),
            "runtime_root": str(p4 / "daily"), "source_daily_root": str(source),
            "calendar": reference(tmp_path / "calendar.json"),
            "parent_contract": reference(tmp_path / "contract.json"),
            "benchmark_result": reference(tmp_path / "benchmark-result.json"),
            "live_trading_enabled": False, "broker_orders_enabled": False,
            "online_auto_retraining": False,
        }
        config_path = tmp_path / "config.json"
        daily._write(config_path, config)
        for module in (stage, daily):
            monkeypatch.setattr(module, "clock_now", lambda: stamp("2024-01-26T21:00:00"))
        return config, config_path, daily._pin(config_path)["sha256"], files
    return create


def add_intent(root, signal_day, execution_day, **fields):
    with sqlite3.connect(root / "account.sqlite3") as connection:
        value = json.loads(connection.execute(
            "SELECT body FROM documents WHERE kind='intent' LIMIT 1").fetchone()[0])
        value.update(signal_session=signal_day, execution_session=execution_day,
                     frozen_at=signal_day + "T20:00:00+08:00")
        value.update(fields)
        value.pop("intent_id")
        value["intent_id"] = digest(value)
        connection.execute("INSERT INTO documents VALUES (?,?,?,?)", (
            "intent", execution_day, json.dumps(value), digest(value)))


def collect_benchmark(source, session, opening, *, row_flag="1", session_clock="17:00:02"):
    code = "sh.510300"
    row = dict(date=session, code=code, open=str(opening), high="100", low="1", close="30",
               preclose="30", volume="100", amount="10000", adjustflag=row_flag,
               tradestatus="1", isST="1")
    capture = {
        "schema_version": "qtrade.dynamic-pool-source.v1",
        "request": dict(code=code, fields=FIELDS, start_date=session, end_date=session,
                        frequency="d", adjustflag="1"),
        "sdk_error_code": "0", "historical_pit_certified": False, "body_complete": True,
        "query_started_at": f"{session}T17:00:00+08:00", "rows": [row],
        "observed_at": f"{session}T17:00:01+08:00",
        "system_available_at": f"{session}T{session_clock}+08:00",
    }
    path = source / "collection" / session / f"{code}.json"
    daily._write(path, {
        "instrument": code, "session": session, "state": "OBSERVED",
        "observed_at": f"{session}T17:00:03+08:00",
        "observations": {"hfq": capture,
                         "raw": {**capture, "request": {**capture["request"], "adjustflag": "3"},
                                 "rows": [{**row, "open": "5", "adjustflag": "3"}]}},
    })
    return path


def bind_benchmark(root, path, session):
    add_intent(root, session, calendar()[calendar().index(session) + 1],
               data_pin="a" * 64, data_ready_at=f"{session}T18:00:00+08:00",
               signal_generated_at=f"{session}T19:00:00+08:00", market_filter_observation={
                   "signal_session": session, "available_at": f"{session}T17:00:03+08:00",
                   "closes": [{"session": session, "close": 30.0}],
                   "used_inputs": {str(path): reference(path)["sha256"]},
               })


def execution_fixture(config, *, late_receipt=False, faulty_mark=False):
    root = Path(config["paper_root"])
    signal, first, second, future = calendar()[2:6]
    policy = P3Policy("S1", market_filter=True)
    contract = p3_contract(software_contract(), policy, unknown_bucket_cap="0.50").descriptor()
    with sqlite3.connect(root / "account.sqlite3") as connection:
        book = json.loads(connection.execute(
            "SELECT body FROM documents WHERE kind='config'").fetchone()[0])
        book.update(execution_contract=contract, policy=policy.descriptor(),
                    created_at=f"{signal}T16:00:00+08:00")
        connection.execute("UPDATE documents SET body=?,sha256=? WHERE kind='config'",
                           (json.dumps(book), digest(book)))
        first_intent = json.loads(connection.execute(
            "SELECT body FROM documents WHERE kind='intent'").fetchone()[0])
        connection.execute("DELETE FROM documents WHERE kind='intent'")
        for inform, trade in ((signal, first), (first, second), (second, future)):
            avail = f"{inform}T18:00:00+08:00"
            predictions = [dict(row, session=inform, available_at=avail, raw_close=price)
                           for row, price in zip(first_intent["predictions"],
                                                 (7.2, 28.4, 40.6, 12, 13, 14), strict=True)]
            if trade == future:
                predictions[0]["available_at"] = f"{trade}T10:00:00+08:00"
                predictions[1]["session"] = signal
            intent = {**first_intent, "predictions": predictions, "signal_session": inform,
                      "execution_session": trade, "account_config_id": digest(book),
                      "prior_checkpoint_id": None if trade == first else digest(inform),
                      "policy": policy.descriptor(), "data_ready_at": avail,
                      "signal_generated_at": f"{inform}T20:30:00+08:00",
                      "frozen_at": f"{inform}T21:00:00+08:00",
                      "market_filter_observation": {"signal_session": inform,
                                                    "target_entry_exposure": "0.25",
                                                    "available_at": avail}}
            intent.pop("intent_id")
            intent["intent_id"] = digest(intent)
            connection.execute("INSERT INTO documents VALUES (?,?,?,?)", (
                "intent", trade, json.dumps(intent), digest(intent)))
        for index, day in enumerate((first, second), 1):
            committed = f"{day}T{'22' if late_receipt else '19'}:00:00+08:00"
            receipt = {"execution_sessions": [first, second][:index],
                       "market_observed_at": f"{day}T18:00:00+08:00",
                       "ledger_calculated_at": committed, "checkpoint_id": digest(day)}
            connection.execute("INSERT INTO documents VALUES (?,?,?,?)", (
                "settlement", day, json.dumps(receipt), digest(receipt)))

    def facts(value):
        checkpoint = value["checkpoint"]
        checkpoint["summary"] = {"source_raw_share_mapping_id": "a" * 64}
        checkpoint["accounting"]["schema_version"] = "qtrade.personal-native-action-accounting.v2"
        for index, (close, market_value, nav) in enumerate(((7.10, 2130, 29951.48),
                                                           (6.95, 2085, 29906.48))):
            checkpoint["positions"][index].update(
                holdings={"SH600001": 300}, close_prices={"SH600001": close}, cash=27821.48,
                market_value=market_value, net_asset_value=nav)
        if faulty_mark:
            checkpoint["positions"][1]["close_prices"] = {}
        checkpoint["orders"] = [{"session": first, "instrument": "SH600001", "direction": 1,
                                 "order_id": f"{first}:BUY:SH600001", "requested_raw_shares": 300,
                                 "raw_shares": 300, "price": 7.245, "trade_value": 2173.50,
                                 "fee": 5.02, "rejection": None}]
        checkpoint["decisions"][0].update(rebalance=True, score_selected_before_affordability=[
            "SH600001", "SH600002", "SH600003"], exclusions=[
                {"instrument": name, "reason": "PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE"}
                for name in ("SH600002", "SH600003")])
        checkpoint["decisions"][1].update(rebalance=False, exclusions=[])

    update_state(root, facts)
    return first, second, future


def test_execution_diagnostics_reconcile_head_lots_and_zero_fill_marks(report_context, tmp_path):
    config, path, pin, _ = report_context(count=2, control_count=4)
    first, second, next_session = execution_fixture(config)
    output = tmp_path / "execution"
    result = stage.summarize_stage(path, pin, 5, output)
    rows = {row["session"]: row for row in result["execution_diagnostics"]["sessions"]
            if row["account_id"] == CANDIDATE_ACCOUNT_ID}
    placed, holding, pending = rows[first], rows[second], rows[next_session]
    assert placed["budget"]["slot_ceiling_cny"] == 2500
    assert placed["frozen_slot_head_stocks"] == 3 and placed["affordable_slot_head_stocks"] == 1
    assert placed["unaffordable_slot_head_stocks"] == 2 and placed["unknown_slot_head_stocks"] == 0
    assert [row["affordability"]["prior_raw_close_cny"] for row in placed["head"][:3]] == [
        7.2, 28.4, 40.6]
    assert placed["head"][0]["affordability"]["one_lot_cost_cny"] == pytest.approx(725.37)
    assert placed["head"][1]["native_exclusions"] == ["PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE"]
    assert placed["counts"] == {"order_count": 1, "filled_order_count": 1}
    assert placed["orders"][0]["raw_shares"] == 300 and placed["orders"][0]["price"] == 7.245
    assert holding["counts"] == {"order_count": 0, "filled_order_count": 0}
    assert holding["budget"]["basis"] == "PRIOR_CLOSE_SETTLEMENT_BEFORE_INTENT_FREEZE"
    assert holding["native_rebalance"] is False
    assert holding["closing_cash_cny"] == 27821.48
    assert holding["closing_holdings"] == {"SH600001": 300}
    mark = holding["no_fill_valuation"]
    assert mark["state"] == "RECONCILED_MARK_CHANGE"
    assert mark["mark_change_cny"] == mark["nav_change_cny"] == -45
    assert mark["non_mark_nav_change_cny"] == 0
    assert mark["positions"][0] == {"instrument": "SH600001", "quantity": 300,
                                    "quantity_basis": "RAW_SHARES", "prior_session": first,
                                    "session": second, "prior_close_mark_cny": 7.10,
                                    "close_mark_cny": 6.95, "mark_change_cny": -45}
    assert pending["settlement_state"] == "UNCONFIRMED"
    assert pending["counts"] is pending["orders"] is pending["closing_holdings"] is None
    pending_prices = [row["affordability"]["prior_raw_close_cny"] for row in pending["head"][:2]]
    assert pending_prices == [None, None]
    assert pending["unknown_slot_head_stocks"] == 2
    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "无成交日持仓估值" in markdown and "7.2" in markdown and "-45.0" in markdown


def test_late_nav_or_missing_mark_stays_unknown(report_context, tmp_path):
    config, path, pin, _ = report_context(count=2, control_count=4)
    _, second, _ = execution_fixture(config, late_receipt=True, faulty_mark=True)
    result = stage.summarize_stage(path, pin, 5, tmp_path / "missing-execution")
    row = next(row for row in result["execution_diagnostics"]["sessions"]
               if row["account_id"] == CANDIDATE_ACCOUNT_ID and row["session"] == second)
    assert row["budget"]["status"] == "PRIOR_NAV_AVAILABILITY_UNVERIFIED"
    assert row["head"][0]["affordability"]["prior_raw_close_cny"] == 7.2
    assert row["head"][0]["affordability"]["one_lot_cost_cny"] == pytest.approx(725.37)
    assert row["affordable_slot_head_stocks"] == 0 and row["unknown_slot_head_stocks"] == 3
    assert row["no_fill_valuation"] == {"state": "CONFIRMED_CLOSE_MARK_UNAVAILABLE"}


def test_ten_session_report_compares_only_mature_affordability_groups(report_context, tmp_path):
    config, path, pin, files = report_context(count=10, control_count=12)
    first, _, _ = execution_fixture(config)
    endpoint = calendar()[calendar().index(first) + 5]
    for number, filename in enumerate(files.values(), 1):
        frame = pd.read_parquet(filename)
        frame.loc[frame["date"] == endpoint, "hfq_open"] = {1: 11, 2: 9, 3: 8}.get(number, 10)
        frame.to_parquet(filename)
    result = stage.summarize_stage(path, pin, 10, tmp_path / "ten-execution")
    rows = {row["affordability"]: row for row in result["execution_diagnostics"]["affordability_h5"]
            if row["account_id"] == CANDIDATE_ACCOUNT_ID and row["top_n"] == 3
            and row["risk_group"] == "ACCEPTS_NEW_RISK"}
    positive = rows["AFFORDABLE_AT_SLOT_CEILING"]
    negative = rows["UNAFFORDABLE_AT_SLOT_CEILING"]
    assert positive["mature_stock_signals"] == 1 and positive["mature_signal_days"] == 1
    assert positive["mean_daily_gross_h5"] == pytest.approx(0.1)
    assert negative["mature_stock_signals"] == 2 and negative["mature_signal_days"] == 1
    assert negative["mean_daily_gross_h5"] == pytest.approx(-0.15)
    assert positive["matched_etf_signal_days"] == negative["matched_etf_signal_days"] == 0


def test_normal_cli_waits_at_one_session_preserves_inputs_and_repeats_identically(
    report_context, tmp_path, monkeypatch, capsys,
):
    from scripts.summarize_personal_p4_stage import main

    config, path, pin, _ = report_context(count=1, control_count=3)
    roots = [Path(config[key]) for key in (
        "source_daily_root", "control_paper_root", "paper_root")]
    before = file_state(roots)

    def forbidden(*args, **kwargs):
        raise AssertionError("no cohort endpoint has matured at this one-session prefix")

    monkeypatch.setattr(pd, "read_parquet", forbidden)
    monkeypatch.setattr(stage, "_benchmark_open", forbidden)
    output = tmp_path / "preview"
    monkeypatch.setattr(sys, "argv", ["summarize_personal_p4_stage.py", "--config", str(path),
                                     "--config-sha256", pin, "--sessions", "5",
                                     "--output", str(output)])
    main()
    stdout = json.loads(capsys.readouterr().out)
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert stdout["state"] == result["state"] == "WAITING"
    assert result["actual_completed_sessions"] == result["report_sessions"] == 1
    assert result["evaluation_asof"] == calendar()[3]
    assert result["candidate_stage_end"] is None and result["remaining_sessions"] == 4
    assert result["history_inputs"] == {}
    assert result["head_benchmark"] == {"instrument": "SH510300", "input_sha256": {},
                                        "session_anchors": {}}
    assert {row["benchmark_h5_status"] for row in result["head_daily"]} == {"ENDPOINT_NOT_OBSERVED"}
    assert result["historical_context"]["state"] == "NOT_ATTACHED"
    assert result["model_fit_count"] == result["processor_fit_count"] == 0
    repeated = stage.summarize_stage(path, pin, 5, tmp_path / "preview-again")
    assert repeated == result
    assert (output / "report.md").read_bytes() == (
        tmp_path / "preview-again/report.md").read_bytes()
    saved = file_state([output])
    with pytest.raises(ValueError, match="NEW_DISJOINT_OUTPUT"):
        stage.summarize_stage(path, pin, 5, output)
    assert file_state([output]) == saved
    assert file_state(roots) == before


def test_stage_five_cuts_later_risk_orders_labels_and_keeps_actual_common_start(
    report_context, tmp_path,
):
    config, path, pin, _ = report_context()
    candidate, control = Path(config["paper_root"]), Path(config["control_paper_root"])
    end = calendar()[7]
    add_intent(candidate, end, calendar()[8])
    add_intent(control, calendar()[3], calendar()[4])

    def add_future(value):
        value["checkpoint"]["decisions"][5]["exclusions"] = [{"reason": "FUTURE_REASON"}]
        value["checkpoint"]["orders"][5]["fee"] = 99999
        value["checkpoint"]["risk"][5]["reason"] = "FUTURE_RISK"

    update_state(candidate, add_future)
    result = stage.summarize_stage(path, pin, 5, tmp_path / "stage-five")
    assert result["state"] == "COMPLETED" and result["actual_completed_sessions"] == 20
    assert result["evaluation_asof"] == result["candidate_stage_end"] == end
    assert all(row["session"] <= end for row in result["daily_sessions"])
    assert len(result["daily_sessions"]) == 10
    future = [row for row in result["rank_ic_daily"] if row["signal_session"] == end]
    assert len(future) == 2 and all(row["risk_group"] == "DECISION_UNOBSERVED" for row in future)
    assert all(row["valid_pairs"] == 0 for row in result["rank_ic_daily"])
    assert result["history_inputs"] == {}
    assert all("FUTURE_REASON" not in row["exclusion_event_counts"]
               and "FUTURE_RISK" not in row["risk_reason_counts"]
               for row in result["cash_and_constraints"])
    comparison = result["comparison"]
    assert comparison["common_sessions"] == 5 and comparison["start_session"] == calendar()[3]
    by_account = {row["account_id"]: row for row in comparison["accounts"]}
    assert by_account[ACCOUNT_ID]["opening_nav_cny"] == 30010
    assert by_account[CANDIDATE_ACCOUNT_ID]["opening_nav_cny"] == 30000
    assert by_account[ACCOUNT_ID]["opening_stock_market_value_cny"] == 5000
    assert by_account[CANDIDATE_ACCOUNT_ID]["opening_stock_market_value_cny"] == 0
    assert "控制股票市值5000.00元" in comparison["initial_holdings_note"]


def test_mature_head_days_are_equal_weighted_and_missing_prices_keep_frozen_members(
    report_context, tmp_path, monkeypatch,
):
    config, path, pin, files = report_context(count=10, control_count=12)
    root = Path(config["paper_root"])
    source = Path(config["source_daily_root"])
    add_intent(root, calendar()[12], calendar()[13])
    update_state(root, lambda value: value["checkpoint"]["decisions"][1].update(
        risk_accepts_new=True))
    for code, filename in files.items():
        frame = pd.read_parquet(filename)
        number = int(code[-1])
        first = {1: 11, 2: 9, 3: None}.get(number, 10)
        frame.loc[frame["date"] == calendar()[8], "hfq_open"] = first
        frame.loc[frame["date"] == calendar()[9], "hfq_open"] = 12 if number <= 3 else 10
        frame.to_parquet(filename)
    accepted, unused = [], []
    for day, opening in ((3, 10), (4, 20), (8, 10.5), (9, 18), (13, 35), (18, 35)):
        session = calendar()[day]
        observed = collect_benchmark(source, session, opening)
        bind_benchmark(root, observed, session)
        (accepted if day <= 9 else unused).append(observed)
    read_pinned = stage.read_pinned

    def guard_future(file, *args):
        assert file not in unused
        return read_pinned(file, *args)

    monkeypatch.setattr(stage, "read_pinned", guard_future)
    before = file_state([source])
    result = stage.summarize_stage(path, pin, 10, tmp_path / "stage-ten")
    summary = next(row for row in result["head_summary"]
                   if row["account_id"] == CANDIDATE_ACCOUNT_ID and row["top_n"] == 3
                   and row["risk_group"] == "ACCEPTS_NEW_RISK")
    assert summary["frozen_head_members"] == 6 and summary["mature_label_count"] == 5
    assert summary["mean_daily_head_gross_h5"] == pytest.approx(0.1)
    assert summary["mean_daily_positive_fraction"] == pytest.approx(0.75)
    assert summary["defined_benchmark_days"] == summary["matched_benchmark_days"] == 2
    assert summary["mean_daily_benchmark_gross_h5"] == pytest.approx(-0.025)
    assert summary["mean_daily_head_minus_benchmark_gross_h5"] == pytest.approx(0.125)
    assert summary["benchmark_h5_status_counts"] == {"MATURE": 2}
    benchmark_pins = result["head_benchmark"]["input_sha256"]
    for observation in accepted:
        assert benchmark_pins[str(observation)] == reference(observation)["sha256"]
    anchors = result["head_benchmark"]["session_anchors"]
    assert calendar()[13] not in anchors and calendar()[18] not in anchors
    assert anchors[calendar()[8]]["state"] == "VERIFIED"
    assert anchors[calendar()[8]]["intent_id"] and anchors[calendar()[8]]["hfq_open"] == 10.5
    missing = [row for row in result["head_daily"] if row["maturity"] == "UNAVAILABLE"]
    assert any(row["benchmark_gross_h5"] == pytest.approx(0.05)
               and row["head_minus_benchmark_gross_h5"] is None for row in missing)
    assert file_state([source]) == before
    markdown = (tmp_path / "stage-ten/report.md").read_text(encoding="utf-8")
    assert "SH510300" in markdown and "mean_daily_head_minus_benchmark_gross_h5" in markdown
    assert len(result["history_inputs"]) == 6
    assert all(row["endpoint_session"] <= result["evaluation_asof"]
               for row in result["head_daily"] if row["maturity"] == "MATURE")
    assert {row["cohort"] for row in result["rank_ic_summary"]} == {
        "ALL_SCORED", "FROZEN_ELIGIBLE"}


@pytest.mark.parametrize(("invalid", "state"), [
    (None, "COLLECTION_UNAVAILABLE"),
    ({"row_flag": "3"}, "HFQ_OPEN_UNAVAILABLE"),
    ({"session_clock": "23:00:00"}, "HFQ_OPEN_UNAVAILABLE"),
])
def test_mature_cohort_keeps_unverified_benchmark_missing(report_context, tmp_path, invalid, state):
    config, path, pin, _ = report_context(count=10, control_count=12)
    source, root = Path(config["source_daily_root"]), Path(config["paper_root"])
    entry, endpoint = calendar()[3], calendar()[8]
    bind_benchmark(root, collect_benchmark(source, entry, 10), entry)
    close_capture = collect_benchmark(source, endpoint, 11, **(invalid or {}))
    bind_benchmark(root, close_capture, endpoint)
    if invalid is None:
        close_capture.unlink()
    result = stage.summarize_stage(path, pin, 10, tmp_path / "unverified-benchmark")
    first_cohort = [row for row in result["head_daily"] if row["entry_session"] == entry]
    assert first_cohort
    assert all(row["maturity"] == "MATURE" and row["benchmark_gross_h5"] is None
               and row["head_minus_benchmark_gross_h5"] is None for row in first_cohort)
    statuses = {row["benchmark_h5_status"] for row in first_cohort}
    assert statuses == {"EXIT_HFQ_OPEN_UNAVAILABLE"}
    assert result["head_benchmark"]["session_anchors"][endpoint]["state"] == state
    assert all(row["matched_benchmark_days"] == 0
               and row["mean_daily_head_minus_benchmark_gross_h5"] is None
               for row in result["head_summary"])


@pytest.mark.parametrize("bound", [False, True])
def test_benchmark_ignores_unbound_snapshots_and_detects_legitimate_price_replacement(
    report_context, tmp_path, monkeypatch, bound,
):
    config, path, pin, _ = report_context(count=10, control_count=12)
    source, root = Path(config["source_daily_root"]), Path(config["paper_root"])
    entry, endpoint = calendar()[3], calendar()[8]
    bind_benchmark(root, collect_benchmark(source, entry, 10), entry)
    original = collect_benchmark(source, endpoint, 11)
    expected = reference(original)["sha256"]
    if bound:
        bind_benchmark(root, original, endpoint)
    replacement = collect_benchmark(source, endpoint, 19)
    actual = reference(replacement)["sha256"]
    assert expected != actual

    for index, name in enumerate(("accepted-looking", "pending-retry")):
        shadow = source / "snapshots" / endpoint / name
        daily._write(shadow / "manifest.json", {"sessions": [endpoint]})
        daily._write(shadow / "bundle.json", {
            "root": str(shadow), "manifest_pin": reference(shadow / "manifest.json")["sha256"],
            "observed_at": f"{endpoint}T18:0{index}:00+08:00",
        })
        daily._write(shadow / "benchmark-observation.json", daily._read(replacement))

    read_pinned = stage.read_pinned

    def guard_unanchored(file, *args):
        assert file.name != "benchmark-observation.json"
        assert bound or file != replacement
        return read_pinned(file, *args)

    monkeypatch.setattr(stage, "read_pinned", guard_unanchored)
    result = stage.summarize_stage(path, pin, 10, tmp_path / "substitution")
    benchmark = result["head_benchmark"]
    proof = benchmark["session_anchors"][endpoint]
    assert proof["hfq_open"] is None
    if bound:
        assert proof["state"] == "COLLECTION_PIN_MISMATCH"
        assert proof["expected_collection_sha256"] == expected
        assert benchmark["input_sha256"][str(replacement)] == actual
    else:
        assert proof["state"] == "ACCOUNT_ANCHOR_UNAVAILABLE"
        assert str(replacement) not in benchmark["input_sha256"]
    assert all(row["benchmark_gross_h5"] is None for row in result["head_daily"]
               if row["entry_session"] == entry)


@pytest.mark.parametrize("rescheduled", [False, True])
def test_c0_late_freeze_keeps_gross_without_benchmark(report_context, tmp_path, rescheduled):
    config, path, pin, _ = report_context(count=10, control_count=12)
    source, root = Path(config["source_daily_root"]), Path(config["paper_root"])
    signal, entry, endpoint = calendar()[3], calendar()[4], calendar()[9]
    for session, opening in ((entry, 10), (endpoint, 11)):
        bind_benchmark(root, collect_benchmark(source, session, opening), session)
    control = Path(config["control_paper_root"])
    add_intent(control, signal, calendar()[5] if rescheduled else entry,
               frozen_at=f"{entry}T10:30:00+08:00")
    result = stage.summarize_stage(path, pin, 10, tmp_path / "late")
    cohort = [row for row in result["head_daily"]
              if row["account_id"] == ACCOUNT_ID and row["signal_session"] == signal]
    assert cohort
    assert all(row["maturity"] == "MATURE" and row["gross_h5_return"] == 0
               and row["benchmark_gross_h5"] is None for row in cohort)
    assert {row["benchmark_h5_status"] for row in cohort} == {"SIGNAL_EXECUTION_WINDOW_MISMATCH"}
    anchors = result["head_benchmark"]["session_anchors"]
    assert entry not in anchors and endpoint not in anchors


def test_cash_reasons_keep_decision_close_clocks_missing_values_and_lot_exclusions(
    report_context, tmp_path,
):
    config, path, pin, _ = report_context(count=5, control_count=7)

    def facts(value):
        checkpoint = value["checkpoint"]
        for position in checkpoint["positions"]:
            position.update(market_value=0, holdings={}, dividend_receivable_cny=0,
                            settlement_receivable_cny=0, bonus_receivable_value_cny=0,
                            bonus_receivable_shares={})
        checkpoint["positions"][1]["dividend_receivable_cny"] = 20
        checkpoint["positions"][2].pop("dividend_receivable_cny")
        checkpoint["decisions"][0].update(
            risk_accepts_new=True, rebalance=True, held_names=["A", "B", "C"], reserved_names=[],
            exclusions=[{"reason": "HELD_OR_RESERVED_NAME_LIMIT"},
                        {"reason": "PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE"},
                        {"reason": "PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE"}])
        checkpoint["risk"][0].update(stop_new=True, reason="CLOSE_STOP")
        checkpoint["decisions"][1].update(risk_accepts_new=False, rebalance=False)
        checkpoint["orders"][1].update(raw_shares=0, rejection="RAW_LIMIT", fee=0)
        checkpoint["accounting"]["daily"][2].pop("fees")

    update_state(Path(config["paper_root"]), facts)
    result = stage.summarize_stage(path, pin, 5, tmp_path / "cash")
    cash = next(row for row in result["cash_and_constraints"]
                if row["account_id"] == CANDIDATE_ACCOUNT_ID)
    assert cash["all_cash_closes"] == 3 and cash["unknown_cash_state_closes"] == 1
    assert cash["first_stop_new_close"] == calendar()[3]
    assert cash["first_blocked_new_risk_decision"] == calendar()[4]
    assert cash["exclusion_event_counts"]["PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE"] == 2
    assert cash["exclusion_session_counts"]["PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE"] == 1
    assert cash["all_cash_exclusion_event_counts"]["HELD_OR_RESERVED_NAME_LIMIT"] == 1
    assert cash["zero_fill_rejection_counts"] == {"RAW_LIMIT": 1}
    assert cash["transaction_fees_cny"] is None and cash["slippage_cost_cny"] is None
    assert stage._all_cash({"market_value": 2344, "holdings": {"SH600613": 400}}) is False


@pytest.mark.parametrize("target", ["source_daily_root", "paper_root", "control_paper_root"])
def test_output_cannot_overlap_any_input_root(report_context, target):
    config, path, pin, _ = report_context(count=1)
    root = Path(config[target])
    before = file_state([root])
    with pytest.raises(ValueError, match="NEW_DISJOINT_OUTPUT"):
        stage.summarize_stage(path, pin, 5, root / "new-report")
    assert file_state([root]) == before


def test_wrong_config_pin_or_future_source_is_rejected_before_publication(
    report_context, tmp_path,
):
    config, path, pin, _ = report_context(count=1)
    with pytest.raises(ValueError, match="INPUT_PIN"):
        stage.summarize_stage(path, "0" * 64, 5, tmp_path / "wrong-pin")
    source_state = Path(config["source_daily_root"]) / "state.json"
    state = daily._read(source_state)
    state["last_session"] = calendar()[26]
    daily._write(source_state, state)
    with pytest.raises(ValueError, match="FUTURE_SOURCE"):
        stage.summarize_stage(path, pin, 5, tmp_path / "future")
    assert not (tmp_path / "wrong-pin").exists() and not (tmp_path / "future").exists()


def test_zero_sessions_keeps_frozen_start_pending_and_historical_references_are_pinned(
    report_context, tmp_path,
):
    config, path, pin, _ = report_context(count=0)
    historical = Path(config["p4_root"]) / stage.HISTORICAL_REFERENCES[0]
    daily._write(historical, {"state": "COMPLETED", "new_stress_economic_paths": 0})
    result = stage.summarize_stage(path, pin, 5, tmp_path / "zero")
    assert result["state"] == "WAITING" and result["report_sessions"] == 0
    pending = [row for row in result["pending_closed_sessions"]
               if row["account_id"] == CANDIDATE_ACCOUNT_ID]
    assert [row["session"] for row in pending] == calendar()[3:8]
    assert result["historical_context"]["references"] == [reference(historical)]


def test_completed_stage_ignores_later_pending_and_future_fifo_closures(report_context, tmp_path):
    config, path, pin, _ = report_context(count=5, control_count=7)

    def lots(value):
        value["checkpoint"]["fifo"] = {"closed": [
            {"entry_session": calendar()[0], "exit_session": calendar()[5],
             "raw_shares": 100, "sessions": 5},
            {"entry_session": calendar()[1], "exit_session": calendar()[6],
             "raw_shares": 300, "sessions": 5},
            {"entry_session": calendar()[2], "exit_session": calendar()[20],
             "raw_shares": 900, "sessions": 18},
        ]}

    update_state(Path(config["paper_root"]), lots)
    result = stage.summarize_stage(path, pin, 5, tmp_path / "fixed-five")
    assert result["pending_closed_sessions"] == []
    holding = next(row for row in result["holding_periods"]
                   if row["account_id"] == CANDIDATE_ACCOUNT_ID)
    assert holding["closed_batches"] == 2 and holding["closed_raw_shares"] == 400
    assert holding["raw_share_weighted_holding_sessions"] == 5
