"""Boundary inventory tests on synthetic rights and two Qlib 0.9.7 software closes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/personal_profit_program/long_term/forward"))

from export_forward_pair_ledgers import export_ledgers
from prove_terminal_disposition import file_pin, prove_terminal_disposition, verify_terminal_disposition
from terminal_fifo import CANCELLATION, evaluate_native_disposition
from validate_forward_pair import ROLES, InvalidEvidence


DAYS = ("2026-12-30", "2026-12-31", "2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07")
ENTER, BOUNDARY, EARLY, MIDDLE, LATE, FINAL = DAYS
NAME = "SH600000"


def lot(day, count, *, event=None, unlock=None):
    return {"instrument": NAME, "entry_session": day, "raw_shares": count, "right_censored": True,
            **({"action_event_id": event, "tradable_session": unlock} if event else {})}


def exit_row(entry, day, count, *, event=None, unlock=None, cancellation=None):
    row = lot(entry, count, event=event, unlock=unlock)
    del row["right_censored"]
    return {**row, "exit_session": day, **({"exit_reason": CANCELLATION, "event_id": cancellation} if cancellation else {})}


def native(end, holdings, open_lots=(), exits=(), *, rights=None, bonus_events=()):
    rights = {} if rights is None else rights
    positions, daily = [], []
    for day in DAYS[:DAYS.index(end) + 1]:
        count = holdings.get(day, 0)
        item = rights.get(day, {})
        cash, settle = item.get("dividend_receivable", 0), item.get("settlement_receivable", 0)
        bonus, bonus_credits = item.get("bonus_receivable_shares", 0), item.get("bonus_credit", 0)
        position = {"session": day, "holdings": {NAME: count} if count else {},
                    "close_prices": {NAME: 10} if count else {}, "dividend_receivable_cny": cash,
                    "settlement_receivable_cny": settle, "bonus_receivable_value_cny": bonus * 10,
                    "bonus_receivable_shares": {NAME: bonus} if bonus else {}, "bonus_receivable_prices": {NAME: 10} if bonus else {}}
        positions.append(position)
        daily.append({**position, "cash_credit_cny": item.get("dividend_credit", 0),
                      "settlement_cash_credit_cny": item.get("settlement_credit", 0),
                      "bonus_share_credits": {NAME: bonus_credits} if bonus_credits else {}})
    return {"positions": positions, "accounting": {"daily": daily},
            "fifo": {"closed": list(exits), "right_censored": list(open_lots), "action_credits": list(bonus_events)}}


def dividend(event, record, ex, due):
    return {"event_id": event, "instrument": NAME, "record_session": record, "ex_session": ex, "credit_session": due,
            "action_type": "CASH_DIVIDEND", "gross_cash_per_raw_share": ".10", "tax_per_raw_share_scenario": ".02"}


def test_partial_exit_same_symbol_reentry_keeps_the_exact_boundary_lot():
    holdings = {ENTER: 200, BOUNDARY: 200, EARLY: 100, MIDDLE: 200, LATE: 100}
    window = native(BOUNDARY, holdings, [lot(ENTER, 200)])
    first_sale = exit_row(ENTER, EARLY, 100)
    partial = native(MIDDLE, holdings, [lot(ENTER, 100), lot(MIDDLE, 100)], [first_sale])
    open_result = evaluate_native_disposition(window, partial, {})
    assert open_result["reconciled"]
    assert open_result["unresolved_boundary_positions"] == 1
    assert open_result["remaining_boundary_lots"] == [lot(ENTER, 100)]
    assert open_result["post_boundary_new_lots"] == [lot(MIDDLE, 100)]
    complete = native(LATE, holdings, [lot(MIDDLE, 100)], [first_sale, exit_row(ENTER, LATE, 100)])
    closed_result = evaluate_native_disposition(window, complete, {})
    assert closed_result["reconciled"] and closed_result["unresolved_boundary_positions"] == 0
    assert closed_result["post_boundary_new_lots"] == [lot(MIDDLE, 100)]


def test_dividend_is_retained_after_sale_and_new_lots_dont_masquerade_as_old_claims():
    actions = {"original": dividend("original", BOUNDARY, EARLY, LATE),
               "new": dividend("new", MIDDLE, LATE, FINAL)}
    rights = {EARLY: {"dividend_receivable": 8}, MIDDLE: {"dividend_receivable": 8},
              LATE: {"dividend_credit": 8, "dividend_receivable": 8}, FINAL: {"dividend_credit": 8}}
    holdings = {ENTER: 100, BOUNDARY: 100, MIDDLE: 100, LATE: 100, FINAL: 100}
    window = native(BOUNDARY, holdings, [lot(ENTER, 100)], rights=rights)
    sales = [exit_row(ENTER, EARLY, 100)]
    middle = native(MIDDLE, holdings, [lot(MIDDLE, 100)], sales, rights=rights)
    pending = evaluate_native_disposition(window, middle, actions)
    assert pending["unresolved_boundary_positions"] == 0
    assert pending["unresolved_boundary_receivables_cny"] == "8.00"
    assert [item["event_id"] for item in pending["unresolved_rights"]] == ["original"]
    after_credit = native(LATE, holdings, [lot(MIDDLE, 100)], sales, rights=rights)
    closed = evaluate_native_disposition(window, after_credit, actions)
    assert closed["unresolved_boundary_receivables_cny"] == "0" and closed["unresolved_rights"] == []
    assert [record["event_id"] for record in closed["posted_boundary_rights"]] == ["original"]
    after_credit["accounting"]["daily"][-1]["cash_credit_cny"] = 0
    with pytest.raises(InvalidEvidence, match="NATIVE_RIGHTS_CASH_OR_MARK_MISMATCH"):
        evaluate_native_disposition(window, after_credit, actions)


def test_bonus_receivable_can_turn_into_an_aged_lot_after_boundary_was_flat():
    event = {"event_id": "bonus", "instrument": NAME, "action_type": "BONUS_SHARES", "record_session": ENTER,
             "ex_session": BOUNDARY, "credit_session": EARLY, "tradable_session": MIDDLE,
             "share_multiplier_numerator": 11, "share_multiplier_denominator": 10}
    actions = {"bonus": event}
    credits = [{"event_id": "bonus", "instrument": NAME, "credit_session": EARLY, "tradable_session": MIDDLE,
                "raw_shares": 10, "source_entry_sessions": [ENTER]}]
    rights = {BOUNDARY: {"bonus_receivable_shares": 10}, EARLY: {"bonus_credit": 10}}
    holdings = {ENTER: 100, EARLY: 10}
    sales = [exit_row(ENTER, BOUNDARY, 100)]
    window = native(BOUNDARY, holdings, exits=sales, rights=rights)
    early = native(EARLY, holdings, [lot(ENTER, 10, event="bonus", unlock=MIDDLE)], sales, rights=rights, bonus_events=credits)
    pending = evaluate_native_disposition(window, early, actions)
    assert pending["unresolved_boundary_positions"] == 0
    assert pending["unresolved_boundary_receivables_cny"] == "100"
    assert pending["unresolved_rights"][0]["kind"] == "CREDITED_BOUNDARY_RIGHT_SHARES_OPEN"
    assert pending["posted_boundary_rights"][0]["boundary_raw_shares_open"] == 10
    nailed = native(MIDDLE, holdings, exits=[*sales, exit_row(ENTER, MIDDLE, 10, event="bonus", unlock=MIDDLE)],
                    rights=rights, bonus_events=credits)
    assert evaluate_native_disposition(window, nailed, actions)["unresolved_rights"] == []
    nailed["fifo"]["closed"][-1]["action_event_id"] = "unrelated"
    with pytest.raises(InvalidEvidence, match="UNKNOWN_BOUNDARY_DESCENDANT"):
        evaluate_native_disposition(window, nailed, actions)


def test_final_cash_conversion_needs_source_and_credit_before_clearing_boundary():
    event = {"event_id": "cancel", "instrument": NAME, "conversion_session": EARLY, "cash_credit_session": MIDDLE,
             "final_net_cash_per_raw_share": "2.10", "final_rights": "FINAL_NET_CASH_AND_NO_REMAINING_SECURITY_RIGHTS"}
    holdings = {ENTER: 100, BOUNDARY: 100}
    rights = {EARLY: {"settlement_receivable": 210}, MIDDLE: {"settlement_credit": 210}}
    window = native(BOUNDARY, holdings, [lot(ENTER, 100)], rights=rights)
    sales = [exit_row(ENTER, EARLY, 100, cancellation="cancel")]
    early = native(EARLY, holdings, exits=sales, rights=rights)
    assert not evaluate_native_disposition(window, early, {})["reconciled"]
    pending = evaluate_native_disposition(window, early, {}, cancellations={"cancel": event})
    assert pending["unresolved_boundary_positions"] == 0 and pending["unresolved_boundary_receivables_cny"] == "210.00"
    middle = native(MIDDLE, holdings, exits=sales, rights=rights)
    disposed = evaluate_native_disposition(window, middle, {}, cancellations={"cancel": event})
    assert disposed["reconciled"] and disposed["unresolved_rights"] == []
    assert disposed["posted_boundary_rights"][0]["native_event_cash_credit_cny"] == "210.00"


def write_json(path, value):
    data = json.dumps(value).encode()
    path.write_bytes(data)
    return file_pin(data)


def test_native_software_receipts_with_fixed_window_guard_and_distinct_tail_replay(monkeypatch, tmp_path):
    pytest.importorskip("qlib")
    from test_personal_long_term_forward_pair import (
        DAYS as NATIVE_DAYS, SECOND, START, pair, proof_data, raw_pair_request, register, regulatory_bundle,
        replay_pressure, signals_for, stamp,
    )

    first, first_calendar = proof_data(tmp_path, NATIVE_DAYS[:-1])
    root, signals = register(tmp_path, first)
    pair.freeze_pair(root, first, signals, now=stamp(START + "T09:14:00"))
    regulatory, *_ = regulatory_bundle(tmp_path, code="SH600999")
    close = raw_pair_request(tmp_path / "first-close", root, first, first_calendar, [START], regulatory)
    assert pair.settle_pair(root, first, close, now=stamp(START + "T20:00:00"))["state"] == "SETTLED"
    request = tmp_path / "window-request.json"
    write_json(request, close)
    window_pressure = tmp_path / "fixed" / "pressure-replay.json"
    replay_pressure(root, first, close, window_pressure.parent, now=stamp(START + "T21:00:00"))
    pin = file_pin(window_pressure.read_bytes())
    export = tmp_path / "economic-export"
    export_ledgers(root, window_pressure, pin, export)
    export_pin = file_pin((export / "export.json").read_bytes())
    arguments = (root, export, export_pin, window_pressure, pin, request)
    with pytest.raises(InvalidEvidence, match="FIXED_60_REQUIRED"):
        prove_terminal_disposition(*arguments, tmp_path / "too-short")

    calendar = tmp_path / "calendar-append"
    calendar.mkdir()
    latest, latest_calendar = proof_data(calendar, NATIVE_DAYS, first.proof_sha256)
    pair.freeze_pair(root, latest, signals_for(NATIVE_DAYS, SECOND), now=stamp(SECOND + "T09:14:00"))
    later = raw_pair_request(tmp_path / "second-close", root, latest, latest_calendar, [START, SECOND], regulatory)
    assert pair.settle_pair(root, latest, later, now=stamp(SECOND + "T20:00:00"))["state"] == "SETTLED"
    tail_req = tmp_path / "tail-request.json"
    write_json(tail_req, later)
    tail = tmp_path / "tail" / "pressure-replay.json"
    monkeypatch.setattr("replay_forward_pressure.SESSIONS", 1)
    replay = replay_pressure(root, latest, later, tail.parent, now=stamp(SECOND + "T21:00:00"),
                             window_manifest=window_pressure, window_sha256=pin)
    tail_pin = file_pin(tail.read_bytes())
    inputs = {path: file_pin(path.read_bytes()) for folder in (root, export, window_pressure.parent, tail.parent)
              for path in folder.rglob("*") if path.is_file()}

    # Exercise exactly the same linkage against physically produced one/two-session software artifacts.
    monkeypatch.setattr("prove_terminal_disposition.SESSIONS", 1)
    destination = tmp_path / "terminal-proof"
    base_kwargs = {"tail_request": tail_req, "tail_calendar_proof_sha256": latest.proof_sha256}
    first_proof = prove_terminal_disposition(*arguments, tmp_path / "baseline-only-tail", **base_kwargs)
    assert first_proof["accounts"]["stress_baseline"]["terminal_disposition"]["settled_through_session"] == START
    result = prove_terminal_disposition(*arguments, destination, **base_kwargs,
        tail_pressure_manifest=tail, tail_pressure_sha256=tail_pin)
    assert result["evidence_kind"] == "SYNTHETIC" and result["state"] == "WAITING"
    assert result["window_sessions"] == [START] and result["evaluation_through_session"] == SECOND
    assert {path: file_pin(path.read_bytes()) for path in inputs} == inputs
    for role in ROLES:
        entry = result["accounts"][role]
        verdict = entry["terminal_disposition"]
        receipt = (destination / verdict["settlement_path"]).read_bytes()
        assert file_pin(receipt) == verdict["settlement_sha256"]
        audit = json.loads(receipt)
        assert verdict["settled_through_session"] == SECOND and verdict["unresolved_boundary_positions"] == 3
        assert audit["ledger_sha256"] == inputs[export / f"{role}.json"]
        assert audit["boundary_intent_sha256"] == json.loads((export / f"{role}.json").read_bytes())["rows"][0]["intent_sha256"]
    result_pin = file_pin((destination / "terminal-disposition.json").read_bytes())
    verify_args = {**base_kwargs, "tail_pressure_manifest": tail, "tail_pressure_sha256": tail_pin}
    assert verify_terminal_disposition(*arguments, destination, result_pin, **verify_args) == result
    receipt = destination / "receipts/terminal/baseline.json"
    receipt.write_bytes(receipt.read_bytes() + b" ")
    with pytest.raises(InvalidEvidence, match="PROOF_ARTIFACT_CHANGED"):
        verify_terminal_disposition(*arguments, destination, result_pin, **verify_args)
    altered_pin = write_json(tail, {**replay, "window_pressure_sha256": "0" * 64})
    with pytest.raises(InvalidEvidence, match="PRESSURE_TAIL_BINDING"):
        prove_terminal_disposition(*arguments, tmp_path / "bad-tail", **base_kwargs,
            tail_pressure_manifest=tail, tail_pressure_sha256=altered_pin)
