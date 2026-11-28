"""Use synthetic fills and actual isolated native Qlib software accounts only."""

from __future__ import annotations

import copy
from decimal import Decimal
import json
from pathlib import Path
import sys

import pytest


STUDY = Path(__file__).resolve().parents[1] / "scripts/personal_profit_program/long_term"
sys.path[:0] = [str(STUDY / "forward"), str(STUDY)]

from attribute_forward_window import attribute_forward_window, lane_attribution, pair_delta
from export_forward_pair_ledgers import export_ledgers
from forward_attribution_benchmark import INSTRUMENT, SCHEMA, VENDOR, benchmark_openings, prepare_benchmark_source
from prove_terminal_disposition import file_pin
from test_forward_label_endpoints import fake_capture
from validate_forward_pair import InvalidEvidence, ROLES, local_time

from qtrade.research import dynamic_pool as pool


DAYS = ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"]
NEXT = "2026-11-09"
A, B = "SH600000", "SH600001"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value).encode()
    path.write_bytes(data)
    return file_pin(data)


def match_published_manifest(request):
    source = request["native_request"]
    reference = source["source_manifest"]
    path = Path(source["source_root"]) / reference["path"]
    archive = json.loads(path.read_bytes())
    reference["sha256"] = write(path, {**archive, "live_trading_enabled": False})
    return request


def fill(day, code, raw, quantity, direction):
    mark = Decimal(raw)
    price = mark * (Decimal("1.0005") if direction == 1 else Decimal("0.9995"))
    return {"session": day, "instrument": code, "order_id": f"{day}:{code}:{direction}", "direction": direction,
            "factor": 1.0, "raw_shares": quantity, "minimum_holding_age": 1, "fee": "5.00",
            "fee_components": {"commission": "5", "regulatory": "0", "stamp": "0", "transfer": "0", "total": "5"},
            "slippage_cost_cny": str(abs(price - mark) * quantity), "trade_value": str(price * quantity), "price": str(price),
            "raw_reference_open": raw, "execution_price_basis": "RAW_OPEN_ADVERSE_RESEARCH_SLIPPAGE"}


def dividend(event, code, record, ex, credit):
    return {"event_id": event, "instrument": code, "record_session": record, "ex_session": ex,
            "credit_session": credit, "action_type": "CASH_DIVIDEND", "gross_cash_per_raw_share": ".10",
            "tax_per_raw_share_scenario": ".02"}


def batches_fixture(tmp):
    paid = dividend("paid-inside", A, DAYS[1], DAYS[2], DAYS[3])
    after_cutoff = dividend("paid-after-cutoff", B, DAYS[3], DAYS[4], NEXT)
    archive = tmp / "corporate-actions.json"
    action_pin = write(archive, {"events": [paid, after_cutoff], "files": {}})
    request = {"native_request": {"corporate_actions": {"root": str(tmp), "sha256": action_pin}}}
    orders = [fill(DAYS[0], A, "10", 200, 1), fill(DAYS[2], A, "12", 100, 0),
              fill(DAYS[2], B, "8", 100, 1), fill(DAYS[3], A, "11", 100, 0)]
    cash = Decimal("30000")
    holdings, positions, daily, decisions, projection = {}, [], [], [], []
    for idx, day in enumerate(DAYS):
        paid_cash = Decimal(16 if idx == 3 else 0)
        right = Decimal({2: 16, 4: 8}.get(idx, 0))
        cash += paid_cash
        today = [row for row in orders if row["session"] == day]
        for row in today:
            code, sign = row["instrument"], 1 if row["direction"] == 1 else -1
            cash -= sign * Decimal(row["trade_value"]) + Decimal(row["fee"])
            shares = holdings.get(code, 0) + sign * row["raw_shares"]
            if shares:
                holdings[code] = shares
            else:
                holdings.pop(code)
        prices = {code: "9.00" if code == B else "11.00" for code in holdings}
        equity = sum((Decimal(prices[code]) * amount for code, amount in holdings.items()), Decimal(0))
        fees = sum((Decimal(row["fee"]) for row in today), Decimal(0))
        nav = cash + equity + right
        position = {"session": day, "holdings": dict(holdings), "close_prices": prices, "cash": str(cash),
                    "market_value": str(equity), "net_asset_value": str(nav), "dividend_receivable_cny": str(right),
                    "bonus_receivable_value_cny": "0", "settlement_receivable_cny": "0", "bonus_receivable_shares": {},
                    "bonus_receivable_prices": {}}
        positions.append(position)
        daily.append({**position, "cash_credit_cny": str(paid_cash), "settlement_cash_credit_cny": "0", "bonus_share_credits": {}})
        decisions.append({"session": day, "orders": [row["order_id"] for row in today], "exclusions": [],
                          "regulatory_ranked_mainboard_candidates": [A, B], "target_entry_exposure": ".50"})
        projection.append({"session": day, "nav_cny": str(nav), "cash_cny": str(cash), "stock_market_value_cny": str(equity),
                           "receivables_cny": str(right), "transaction_fees_cny": str(fees), "holdings_count": len(holdings),
                           "slippage_cost_cny": str(sum((Decimal(row["slippage_cost_cny"]) for row in today), Decimal(0))),
                           "intent_sha256": "a" * 64, "settlement_sha256": "b" * 64})
    closed = [{"instrument": A, "entry_session": DAYS[0], "exit_session": DAYS[idx], "raw_shares": 100, "sessions": idx}
              for idx in (2, 3)]
    opened = [{"instrument": B, "entry_session": DAYS[2], "raw_shares": 100, "observed_sessions": 2, "right_censored": True}]
    native = {"positions": positions, "orders": orders, "decisions": decisions,
              "accounting": {"daily": daily, "total_cash_dividend_credits": "16", "total_final_settlement_cash_credits": "0"},
              "fifo": {"closed": closed, "right_censored": opened, "action_credits": []},
              "summary": {"cash_action_evidence_sha256": action_pin}}
    etf = {DAYS[0]: "4.0", DAYS[2]: "4.4"}
    benchmark = {"sessions": {day: {"state": "OBSERVED"} if day in etf else
                              {"state": "UNAVAILABLE", "reason": "ETF_HFQ_OBSERVATION_UNAVAILABLE"} for day in DAYS}}
    return native, {"rows": projection}, etf, benchmark, request


def test_matched_gross_costs_paid_credits_and_fixed_window_concentration(tmp_path):
    native, ledger, etf, benchmark, request = batches_fixture(tmp_path)
    result, detail = lane_attribution(native, ledger, DAYS, etf, benchmark, request)
    whole, matched = result["whole_account"], result["matched_closed"]
    assert whole["terminal_nav_cny"] == Decimal(ledger["rows"][-1]["nav_cny"])
    assert whole["cash_counterfactual_net_cny"] == 0 and whole["terminal_receivables_cny"] == 8
    assert whole["paid_dividends_cny"] == 16 and whole["paid_dividends_attributed_cny"] == 16
    assert whole["brokerage_fees_cny"] == 20 and whole["slippage_cny"] == Decimal("2.55")
    assert matched["batches"] == 1 and matched["all_closed_batches"] == 2
    assert matched["matched_fraction_of_known_closed_entry_debit"] == Decimal("0.5")
    assert matched["entry_debit_cny"] == Decimal("1003.0") and matched["etf_market_pnl_cny"] == Decimal("100.30")
    assert matched["raw_price_pnl_cny"] == 200 and matched["gross_price_less_etf_cny"] == Decimal("99.70")
    assert matched["stock_net_less_etf_plus_allocated_dividend_cny"] == Decimal("99.10")
    assert result["open_exposure"]["native_stock_mark_cny"] == 900
    assert whole["net_less_etf_gross_if_all_stock_batches_matched_cny"] is None
    assert detail["batches"][1]["benchmark_capture_reasons"] == {"exit": "ETF_HFQ_OBSERVATION_UNAVAILABLE"}
    assert detail["paid_dividend_events"][-1]["state"] == "CREDIT_AFTER_CONFIRMED_WINDOW"
    assert detail["paid_dividend_events"][-1]["account_paid_cny"] == 0
    axes = result["concentration"]["stock_net_plus_allocated_paid_dividends"]
    assert axes["by_security"]["best_positive_group"]["instrument"] == A
    assert axes["by_entry_session"]["best_positive_group"]["entry_session"] == DAYS[0]
    assert axes["by_security"]["after_removing_best_positive_group_cny"] == Decimal("94.60")
    candidate = copy.deepcopy(result)
    candidate["whole_account"]["slippage_cny"] += 5
    candidate["whole_account"]["native_net_cny"] -= 5
    pair = pair_delta(result, candidate)
    assert pair["native_net_candidate_less_baseline_cny"] == -5
    assert pair["contributions_to_native_net_difference_cny"]["slippage_cny"] == -5


def collection_receipt(root, day, *, include_hfq=True, bad_hfq_flag=False, premature=False):
    kinds = (("raw", "3"), ("hfq", "1")) if include_hfq else (("raw", "3"),)
    captures, pins = {}, {"raw_success_sha256": None, "hfq_success_sha256": None}
    for kind, flag in kinds:
        payload = fake_capture(root, day, VENDOR, kind, flag, 4.0, premature=premature and kind == "hfq")
        witness = root / day / "captures" / VENDOR / kind / "attempts" / (payload["attempt_id"] + ".receipt.json")
        if bad_hfq_flag and kind == "hfq":
            payload["rows"][0]["adjustflag"] = "3"
            receipt = json.loads(witness.read_bytes())
            write(witness, {**receipt, "source_content_sha256": pool.digest(payload)})
        captures[kind], pins[kind + "_success_sha256"] = payload, file_pin(witness.read_bytes())
    capture = root / day / (VENDOR + ".json")
    pin = write(capture, {"state": "OBSERVED", "session": day, "instrument": VENDOR, "observations": captures,
                          "observed_at": local_time(day, 17).isoformat()})
    return capture, {"capture_sha256": pin, **pins}


def benchmark_input(tmp, execution, protocol_pin, request, modes=None):
    collection = tmp / "collection"
    collection.mkdir(parents=True)
    modes = {} if modes is None else modes
    sessions, records = {}, {}
    for day in execution:
        if modes.get(day) is None and day in modes:
            sessions[day] = None
        else:
            records[day], sessions[day] = collection_receipt(collection, day, **modes.get(day, {}))
    file = tmp / "benchmark-source.json"
    body = {"schema_version": SCHEMA, "instrument": INSTRUMENT, "evidence_kind": "SYNTHETIC",
            "protocol_sha256": protocol_pin, "market_snapshot_sha256": request["native_request"]["source_manifest"]["sha256"],
            "collection_root": str(collection), "sessions": sessions}
    return file, write(file, body), records


def test_proved_missing_benchmark_paths_keep_specific_reasons_and_detect_tamper(tmp_path):
    calendar = ["2026-10-30", *DAYS]
    market = tmp_path / "raw" / "manifest.json"
    observed = local_time(DAYS[-1], 18).isoformat()
    market_pin = write(market, {"schema_version": "qtrade.personal-p3-forward-raw-inputs.v1", "live_trading_enabled": False,
                                "observed_at": observed, "sessions": calendar})
    request = {"native_request": {"source_root": str(market.parent), "source_manifest": {"path": market.name, "sha256": market_pin}}}
    protocol_pin = "c" * 64
    registration = {"protocol_sha256": protocol_pin, "protocol": {"evidence_kind": "SYNTHETIC"}}
    joint = {"market_snapshot_sha256": market_pin, "market_observed_at": observed}
    benchmark, pin, captures = benchmark_input(tmp_path / "benchmark", DAYS, protocol_pin, request,
        {DAYS[0]: None, DAYS[1]: {"include_hfq": False}, DAYS[2]: {"bad_hfq_flag": True}, DAYS[3]: {"premature": True}})
    now = local_time(DAYS[-1], 20)
    opens, report, _ = benchmark_openings(benchmark, pin, registration, calendar, DAYS, request, joint, now)
    assert opens == {DAYS[-1]: "4.0"}
    assert [row.get("reason") for row in report["sessions"].values()] == [
        "ETF_DAILY_CAPTURE_NOT_RETAINED", "ETF_HFQ_OBSERVATION_UNAVAILABLE", "ETF_HFQ_ADJUSTMENT_UNVERIFIED",
        "CAPTURE_CLOCK_OUTSIDE_POST_OPEN_OBSERVED_WINDOW", None]
    captures[DAYS[-1]].write_bytes(captures[DAYS[-1]].read_bytes() + b" ")
    with pytest.raises(InvalidEvidence, match="LABEL_INPUT_PIN"):
        benchmark_openings(benchmark, pin, registration, calendar, DAYS, request, joint, now)


def test_qlib_verified_base_and_pressure_histories_stay_frozen(monkeypatch, tmp_path):
    pytest.importorskip("qlib")
    from test_personal_long_term_forward_pair import (
        DAYS as BOOK_DAYS, SECOND, START, pair, proof_data, raw_pair_request, register, regulatory_bundle,
        replay_pressure, signals_for, stamp,
    )

    first, first_calendar = proof_data(tmp_path, BOOK_DAYS[:-1])
    root, signals = register(tmp_path, first)
    pair.freeze_pair(root, first, signals, now=stamp(START + "T09:14:00"))
    regulatory, *_ = regulatory_bundle(tmp_path, code="SH600999")
    first_request = match_published_manifest(raw_pair_request(tmp_path / "first-close", root, first, first_calendar, [START], regulatory))
    assert pair.settle_pair(root, first, first_request, now=stamp(START + "T20:00:00"))["state"] == "SETTLED"
    expanded = tmp_path / "calendar-append"
    expanded.mkdir()
    proof, calendar = proof_data(expanded, BOOK_DAYS, first.proof_sha256)
    pair.freeze_pair(root, proof, signals_for(BOOK_DAYS, SECOND), now=stamp(SECOND + "T09:14:00"))
    execution = [START, SECOND]
    request = match_published_manifest(raw_pair_request(tmp_path / "second-close", root, proof, calendar, execution, regulatory))
    assert pair.settle_pair(root, proof, request, now=stamp(SECOND + "T20:00:00"))["state"] == "SETTLED"
    window_request = tmp_path / "window-request.json"
    write(window_request, request)
    pressure = tmp_path / "stress" / "pressure-replay.json"
    replay = replay_pressure(root, proof, request, pressure.parent, now=stamp(SECOND + "T21:00:00"))
    stress_pin = file_pin(pressure.read_bytes())
    economic = tmp_path / "economic"
    export_ledgers(root, pressure, stress_pin, economic)
    export_pin = file_pin((economic / "export.json").read_bytes())
    benchmark, benchmark_pin, _ = benchmark_input(tmp_path / "benchmarks", execution, replay["protocol_sha256"], request,
                                                  {SECOND: {"include_hfq": False}})
    captured = tmp_path / "derived-benchmark.json"
    collection = Path(json.loads(benchmark.read_bytes())["collection_root"])
    with pytest.raises(InvalidEvidence, match="ETF_PREPARE_FIXED_60_REQUIRED"):
        prepare_benchmark_source(root, window_request, collection, captured)
    monkeypatch.setattr("forward_attribution_benchmark.SESSIONS", 2)
    source = prepare_benchmark_source(root, window_request, collection, captured)
    assert source["captures_retained"] == 2 and source["benchmark_source_sha256"] == file_pin(captured.read_bytes())
    assert json.loads(captured.read_bytes()) == json.loads(benchmark.read_bytes())
    args = (root, economic, export_pin, pressure, stress_pin, window_request, benchmark, benchmark_pin)
    with pytest.raises(InvalidEvidence, match="FIXED_60_AND_ORIGINAL_PRESSURE_REQUIRED"):
        attribute_forward_window(*args, tmp_path / "too-short")

    # Run linked source/account verification on physically produced Qlib receipts at a synthetic width.
    monkeypatch.setattr("attribute_forward_window.SESSIONS", 2)
    destination = tmp_path / "attribution"
    sources = {path: file_pin(path.read_bytes()) for folder in (root, pressure.parent, economic, benchmark.parent)
               for path in folder.rglob("*") if path.is_file()}
    result = attribute_forward_window(*args, destination)
    assert result["evidence_kind"] == "SYNTHETIC" and result["benchmark_observed_sessions"] == 1
    assert result["accounting_bridge_reconciled"] is True and result["benchmark_coverage_state"] == "PARTIAL"
    assert result["window_sessions"] == execution and result["economic_cutoff_session"] == SECOND
    assert sources == {path: file_pin(path.read_bytes()) for path in sources}
    for role in ROLES:
        book = result["accounts"][role]
        ledger = json.loads((economic / f"{role}.json").read_bytes())
        assert book["whole_account"]["terminal_nav_cny"] == ledger["rows"][-1]["nav_cny"]
        assert book["open_exposure"]["batches"] == 3 and book["matched_closed"]["batches"] == 0
        assert file_pin((destination / book["receipt_path"]).read_bytes()) == book["receipt_sha256"]
    fraud = pressure.parent / "stress_candidate" / "fifo.json"
    fraud.write_bytes(fraud.read_bytes() + b" ")
    with pytest.raises(InvalidEvidence, match="ARTIFACT_BYTES_CHANGED"):
        attribute_forward_window(*args, tmp_path / "pin-failure")
    assert not (tmp_path / "pin-failure").exists()
