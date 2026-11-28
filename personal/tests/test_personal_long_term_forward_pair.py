"""Exercise both independent native books on synthetic correctly bound RAW bars."""

import copy
import json
import sys
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/personal_profit_program/long_term/forward"))
import run_forward_pair as pair
from forward_day_input_pins import CalendarProof
from forward_regulatory_schedule import regulatory_schedule
from prove_forward_calendar import calendar_prefixes
from replay_forward_pressure import replay_pressure
from test_forward_pair_seal import rehash, synthetic_signal
from test_personal_p3_paper import _logical_bytes, raw_request, stamp
from test_personal_p4_paper import DAYS, contract_for
from test_personal_regulatory_risk import regulatory_bundle

from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest
from qtrade.research.personal.exchange import native_source_fingerprint
from qtrade.research.personal.regulatory_risk import RegulatoryEvidence, RegulatoryGuard


START = "2026-11-16"
SECOND = "2026-11-17"
CODES = [f"SH60000{index}" for index in range(4)]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")
    return sha256(path.read_bytes()).hexdigest()


def proof_data(tmp, days, parent=None):
    path = tmp / "observer-calendar.json"
    raw = {
        "valid_from": days[0], "valid_through": days[-1], "timezone": "Asia/Shanghai",
        "sources": ["https://www.sse.com.cn/synthetic-test", "https://www.szse.cn/synthetic-test"],
        "weekday_closures": [], "limitation": "SYNTHETIC_SOFTWARE_TEST",
    }
    expected = write_json(path, raw)
    sessions, prefixes = calendar_prefixes(raw)
    assert sessions == days
    proof = CalendarProof(
        tuple(sessions), {row["date"]: (row["previous_open_session"], row["prefix_sha256"])
                          for row in prefixes if row["state"] == "OPEN"},
        expected, digest(["SYNTHETIC-PROOF", expected]), parent, "SYNTHETIC",
    )
    return proof, path


def signals_for(calendar, day):
    signals = {role: synthetic_signal(calendar, day, role) for role in pair.ROLES}
    for role, signal in signals.items():
        template = signal["predictions"][0]
        signal["predictions"] = [
            {**template, "instrument": code, "raw_close": 10.01,
             "score": 4 - index if role == "baseline" else index + 1,
             "rank": index + 1 if role == "baseline" else len(CODES) - index}
            for index, code in enumerate(CODES)
        ]
        rehash(signal)
    return signals


def register(tmp_path, proof):
    root = tmp_path / "isolated-pair"
    contract = replace(contract_for(), native_source_sha256=native_source_fingerprint())
    signals = signals_for(list(proof.sessions), START)
    protocol = {
        "schema_version": pair.PROTOCOL_SCHEMA, "evidence_kind": "SYNTHETIC", "start_session": START,
        "frozen_at": "2026-11-13T20:00:00+08:00", "max_positions": 3,
        "matching_terms_sha256": digest(contract.descriptor()),
        "account_ids": {role: "personal-long-term-example-" + role.replace("_", "-")
                        for role in (*pair.ROLES, "stress_baseline", "stress_candidate")},
        **{f"{role}_strategy_sha256": digest({"model": paper._public_model(value),
                                              "policy": pair.POLICY.descriptor()})
           for role, value in signals.items()},
    }
    assert pair.initialize_pair(root, protocol, digest(protocol), proof, signals, contract,
                                now=stamp("2026-11-15T18:00:00"))["state"] == "REGISTERED"
    return root, signals


def raw_pair_request(folder, root, proof, calendar_path, execution, regulatory=None):
    source = raw_request(root / "baseline", folder)
    source_root = Path(source["source_root"])
    manifest_path = source_root / source["source_manifest"]["path"]
    manifest = json.loads(manifest_path.read_bytes())
    sample = json.loads((source_root / manifest["daily_files"]["SH600000"]).read_bytes())[0]
    dates = [proof.sessions[proof.sessions.index(START)-1], *execution]
    for code in CODES:
        name = f"daily/{code}.json"
        path = source_root / name
        pin = write_json(path, [{**sample, "date": day, "instrument": code} for day in dates])
        manifest["daily_files"][code] = name
        manifest["files"][name] = {"bytes": path.stat().st_size, "sha256": pin}
    manifest.update(sessions=dates, instruments=CODES, observed_at=execution[-1] + "T18:00:00+08:00",
                    master={code: {"ipoDate": "2000-01-01", "type": "1"} for code in CODES})
    market_file = folder / "bench-close.parquet"
    closing_days = proof.sessions[:proof.sessions.index(execution[-1]) + 1]
    pd.DataFrame({"close": 5.14}, index=pd.DatetimeIndex(closing_days)).to_parquet(market_file)
    market = {"path": str(market_file), "sha256": sha256(market_file.read_bytes()).hexdigest()}
    archive = folder / "actions"
    archive.mkdir()
    action_pin = write_json(archive / "corporate-actions.json", {
        "schema_version": "qtrade.personal-corporate-actions.v1", "purpose": "SOFTWARE_VALIDATION_ONLY",
        "price_basis": "RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES",
        "tax_policy": "EXPLICIT_PER_EVENT_RESEARCH_SCENARIO_NOT_PERSONAL_TAX_VERIFICATION",
        "events": [], "files": {},
    })
    manifest["action_validation_calendar"] = {
        "market_closes": market, "observer_calendar": {"path": str(calendar_path),
                                                       "sha256": proof.observer_calendar_sha256},
        "history_source_pins": {str(calendar_path): proof.observer_calendar_sha256},
    }
    source["source_manifest"]["sha256"] = write_json(manifest_path, manifest)
    source.update(market_closes=market, corporate_actions={"root": str(archive), "sha256": action_pin},
                  execution_sessions=execution)
    if regulatory is not None:
        source["regulatory_risk"] = {"root": str(regulatory.parent),
                                     "sha256": sha256(regulatory.read_bytes()).hexdigest()}
    request = {"schema_version": "qtrade.personal-p3-paper-settlement-request.v1",
               "market_observed_at": manifest["observed_at"], "native_request": source}
    args = paper._forward_native_request(root / "baseline", source, request["market_observed_at"])
    provider = args["provider_root"]
    (provider / "calendars").mkdir(parents=True)
    for name in ("day.txt", "day_future.txt"):
        (provider / "calendars" / name).write_text("\n".join(proof.sessions) + "\n")
    (provider / "instruments").mkdir()
    for name in ("all.txt", "workflow_supported.txt"):
        (provider / "instruments" / name).write_text(
            "".join(f"{code}\t{proof.sessions[0]}\t{proof.sessions[-1]}\n" for code in CODES)
        )
    for code in CODES:
        output = provider / "features" / code.lower()
        output.mkdir(parents=True)
        shard = args["quotes"].xs(code, level="instrument")
        for field in shard:
            values = np.asarray([proof.sessions.index(dates[0]), *shard[field]], dtype="<f4")
            values.tofile(output / (field[1:] + ".day.bin"))
    return request


def test_joined_book_recovers_candidate_intent_only_from_earlier_seal(tmp_path):
    proof, _ = proof_data(tmp_path, DAYS)
    root, signals = register(tmp_path, proof)
    native_freeze = paper.freeze_intent

    with pytest.raises(ValueError, match="MISSING_PROSPECTIVE_SEAL"):
        pair.freeze_pair(root, proof, resume_session=START, now=stamp(START + "T09:13:00"))

    def stop_between_arms(lane, signal, **kw):
        if lane.name == "candidate":
            raise ConnectionError("SYNTHETIC_PROCESS_INTERRUPTION")
        return native_freeze(lane, signal, **kw)

    with patch.object(paper, "freeze_intent", side_effect=stop_between_arms):
        with pytest.raises(ConnectionError):
            pair.freeze_pair(root, proof, signals, now=stamp(START + "T09:14:00"))
    left = paper.paired_account_snapshot(root / "baseline", START)
    assert left["intent"]["frozen_at"] == START + "T09:14:00+08:00"
    assert paper.paired_account_snapshot(root / "candidate", START)["intent"] is None
    with patch.object(pair, "regulatory_schedule", side_effect=AssertionError("must use the original seal")):
        both = pair.freeze_pair(root, proof, resume_session=START, now=stamp(START + "T10:00:00"))
    right = paper.paired_account_snapshot(root / "candidate", START)
    assert right["intent"]["frozen_at"] == left["intent"]["frozen_at"]
    assert left["intent"]["joint_seal_sha256"] == right["intent"]["joint_seal_sha256"] == both["joint_seal_sha256"]
    changed = copy.deepcopy(signals)
    changed["candidate"]["predictions"][0]["score"] = 7
    rehash(changed["candidate"])
    with pytest.raises(ValueError, match="EXISTING_SIGNAL_CHANGED"):
        pair.freeze_pair(root, proof, changed, now=stamp(START + "T10:10:00"))


def test_two_native_qlib_books_recover_split_close_and_append_calendar(tmp_path):
    pytest.importorskip("qlib")
    old, old_path = proof_data(tmp_path, DAYS[:-1])
    root, signals = register(tmp_path, old)
    pair.freeze_pair(root, old, signals, now=stamp(START + "T09:14:00"))
    regulatory, *_ = regulatory_bundle(tmp_path, code="SH600999")
    first = raw_pair_request(tmp_path / "first-close", root, old, old_path, [START], regulatory)
    native_settle = paper.settle_account

    def stop_between_arms(lane, **kw):
        if lane.name == "candidate":
            raise ConnectionError("SYNTHETIC_PROCESS_INTERRUPTION")
        return native_settle(lane, **kw)

    with patch.object(paper, "settle_account", side_effect=stop_between_arms):
        with pytest.raises(ConnectionError):
            pair.settle_pair(root, old, first, now=stamp(START + "T20:00:00"))
    baseline_before = _logical_bytes(root / "baseline")
    reserved = copy.deepcopy(first)
    reserved["market_observed_at"] = START + "T19:00:00+08:00"
    with pytest.raises(ValueError, match="CANNOT_CHANGE_SETTLEMENT_REQUEST"):
        pair.settle_pair(root, old, reserved, now=stamp(START + "T20:01:00"))
    both = pair.settle_pair(root, old, first, now=stamp(START + "T20:02:00"))
    assert both["state"] == "SETTLED" and both["evidence_kind"] == "SYNTHETIC"
    assert _logical_bytes(root / "baseline") == baseline_before
    states = {role: paper.status(root / role) for role in pair.ROLES}
    for role in pair.ROLES:
        view = states[role]
        assert view["completed_real_sessions"] == 1 and view["simulated_fill_count"] == 3
        assert Decimal(str(view["transaction_fees_cny"])) > 0
        assert view["cash_cny"] + view["stock_market_value_cny"] == pytest.approx(view["nav_cny"])
        assert all(row["raw_shares"] % 100 == 0 for row in view["fifo"]["right_censored"])
    assert set(states["baseline"]["holdings"]) == set(CODES[:3])
    assert set(states["candidate"]["holdings"]) == set(CODES[1:])
    assert pair.settle_pair(root, old, first, now=stamp(START + "T20:04:00")) == both

    larger_dir = tmp_path / "calendar-append"
    larger_dir.mkdir()
    current, current_path = proof_data(larger_dir, DAYS, old.proof_sha256)
    pair.freeze_pair(root, current, signals_for(DAYS, SECOND), now=stamp(SECOND + "T09:14:00"))
    second = raw_pair_request(tmp_path / "second-close", root, current, current_path, [START, SECOND], regulatory)
    newer = pair.settle_pair(root, current, second, now=stamp(SECOND + "T20:00:00"))
    assert newer["state"] == "SETTLED" and newer["completed_sessions"] == [START, SECOND]
    for role in pair.ROLES:
        old_receipt = paper.paired_account_snapshot(root / role, START)["settlement"]
        assert digest(old_receipt) == both["native_settlement_sha256"][role]
        current_status = paper.status(root / role)
        assert current_status["mark_only_session_count"] == 0
        assert current_status["simulated_fill_count"] == states[role]["simulated_fill_count"]
    assert paper.paired_account_snapshot(root / "baseline", SECOND)["settlement"]["paired_calendar"] == DAYS

    original_databases = {role: (root / role / "account.sqlite3").read_bytes()
                          for role in ("control", *pair.ROLES)}
    after_close = stamp(SECOND + "T21:00:00")
    unregistered = replace(current, proof_sha256=digest("unregistered-calendar"))
    with pytest.raises(ValueError, match="APPROVED_CALENDAR_REQUIRED"):
        replay_pressure(root, unregistered, second, tmp_path / "pressure", now=after_close)
    altered = {**second, "market_observed_at": SECOND + "T19:00:00+08:00"}
    with pytest.raises(ValueError, match="REQUEST_MUST_MATCH_ACCEPTED_CLOSE"):
        replay_pressure(root, current, altered, tmp_path / "pressure", now=after_close)
    assert not (tmp_path / "pressure").exists()

    report = replay_pressure(root, current, second, tmp_path / "pressure", now=after_close)
    assert report["evidence_kind"] == "SYNTHETIC"
    assert report["execution_sessions"] == [START, SECOND]
    assert report["slippage_bps_per_side"] == 10
    for role in pair.ROLES:
        row = report["roles"]["stress_" + role]
        assert row["base_settlement_sha256"] == {
            START: both["native_settlement_sha256"][role],
            SECOND: newer["native_settlement_sha256"][role],
        }
        status = paper.paired_account_snapshot(root / role, SECOND)
        assert row["original_intent_ids"][SECOND] == status["intent"]["intent_id"]
        orders = paper._native_documents(tmp_path / "pressure" / row["native_output_relative"])["orders"]
        fills = [order for order in orders if order["raw_shares"] > 0]
        base_output = root / role / status["settlement"]["native_output_relative"]
        base_fills = [order for order in paper._native_documents(base_output)["orders"] if order["raw_shares"] > 0]
        assert len(fills) == len(base_fills) == 3
        assert {order["slippage_bps_per_side"] for order in fills} == {10}
        assert sum(order["slippage_cost_cny"] for order in fills) == pytest.approx(
            2 * sum(order["slippage_cost_cny"] for order in base_fills)
        )
    original_prefix = replay_pressure(root, old, first, tmp_path / "pressure-first", now=after_close)
    assert original_prefix["execution_sessions"] == [START]
    assert {role: (root / role / "account.sqlite3").read_bytes() for role in original_databases} == original_databases


def test_missing_next_approved_session_waits_before_qlib_and_reservation(tmp_path):
    proof, _ = proof_data(tmp_path, DAYS[:-2])
    root, signals = register(tmp_path, proof)
    pair.freeze_pair(root, proof, signals, now=stamp(START + "T09:14:00"))
    request = {"schema_version": "qtrade.personal-p3-paper-settlement-request.v1",
               "market_observed_at": START + "T18:00:00+08:00",
               "native_request": {"kind": "DAILY_FORWARD_RAW", "execution_sessions": [START]}}
    with patch.object(paper, "_forward_native_request", side_effect=AssertionError("must not load")):
        assert pair.settle_pair(root, proof, request, now=stamp(START + "T20:00:00"))["state"] == (
            "WAITING_NEXT_APPROVED_SESSION"
        )
    assert all(paper.paired_account_snapshot(root / role)["completed_sessions"] == [] for role in pair.ROLES)
    with pair._control(root) as (_, connection):
        assert paper._document(connection, "settlement-request", START) is None


def test_appended_regulatory_observation_never_rewrites_earlier_native_fills(tmp_path):
    pytest.importorskip("qlib")
    first_proof, first_calendar = proof_data(tmp_path, DAYS[:-1])
    root, signals = register(tmp_path, first_proof)
    first_path, *_ = regulatory_bundle(tmp_path, code=CODES[0])
    newer_root = tmp_path / "newer-archive"
    newer_root.mkdir()
    second_path, archive, *_ = regulatory_bundle(
        newer_root, day="2026-11-13", code=CODES[1], captured_at=START + "T19:00:00+08:00",
    )
    archive["events"][0]["event_id"] = "synthetic-later-verified-notice"
    write_json(second_path, archive)

    def pinned_signals(values, path):
        pin = sha256(path.read_bytes()).hexdigest()
        evidence = RegulatoryEvidence(path.parent, pin)
        for signal in values.values():
            signal["risk_observation"].update(sha256=pin, source_path=str(path), evidence_id=evidence.identity)
            rehash(signal)
        return values

    with pytest.raises(ValueError, match="NOTICE_OBSERVED_AFTER_SEAL"):
        pair.freeze_pair(root, first_proof, pinned_signals(copy.deepcopy(signals), second_path),
                         now=stamp(START + "T09:14:00"))
    first_signals = pinned_signals(signals, first_path)
    pair.freeze_pair(root, first_proof, first_signals, now=stamp(START + "T09:14:00"))
    first = raw_pair_request(tmp_path / "first", root, first_proof, first_calendar, [START], first_path)
    initial = pair.settle_pair(root, first_proof, first, now=stamp(START + "T20:00:00"))
    assert initial["state"] == "SETTLED"
    original = paper.paired_account_snapshot(root / "baseline", START)["settlement"]
    original_native = paper._native_documents(root / "baseline" / original["native_output_relative"])
    assert CODES[0] not in original_native["positions"][-1]["holdings"]
    assert CODES[1] in original_native["positions"][-1]["holdings"]

    appended_calendar = tmp_path / "calendar-append"
    appended_calendar.mkdir()
    proof, calendar_path = proof_data(appended_calendar, DAYS, first_proof.proof_sha256)
    second_signals = pinned_signals(signals_for(DAYS, SECOND), second_path)
    pair.freeze_pair(root, proof, second_signals, now=stamp(SECOND + "T09:14:00"))
    days = [START, SECOND]
    rolling = raw_pair_request(tmp_path / "second", root, proof, calendar_path, days, second_path)
    observed = stamp(SECOND + "T20:00:00")
    mismatched = copy.deepcopy(rolling)
    mismatched["native_request"]["regulatory_risk"] = first["native_request"]["regulatory_risk"]
    with pytest.raises(ValueError, match="CLOSE_REPLACES_SEALED_ARCHIVE"):
        pair.settle_pair(root, proof, mismatched, now=observed)
    latest = pair.settle_pair(root, proof, rolling, now=observed)
    assert latest["state"] == "SETTLED" and latest["completed_sessions"] == days
    assert paper.paired_account_snapshot(root / "baseline", START)["settlement"] == original
    receipt = paper.paired_account_snapshot(root / "baseline", SECOND)["settlement"]
    native = paper._native_documents(root / "baseline" / receipt["native_output_relative"])
    assert native["positions"][0] == original_native["positions"][0]
    assert native["positions"][-1]["holdings"] == original_native["positions"][0]["holdings"]
    assert native["summary"]["regulatory_checks_reconciled"] is True

    observations = {START: first_signals["baseline"]["risk_observation"],
                    SECOND: second_signals["baseline"]["risk_observation"]}
    schedule = regulatory_schedule(observations, "SYNTHETIC")
    prior = RegulatoryGuard(schedule, DAYS[:-1], [START])
    entire = RegulatoryGuard(schedule, DAYS, days)
    assert prior.identity == original_native["summary"]["regulatory_guard_id"]
    assert entire.identity == native["summary"]["regulatory_guard_id"]
    assert not entire.check(CODES[1], START, "DIRECT_BUY")["blocked"]
    assert entire.check(CODES[0], SECOND, "DIRECT_BUY")["blocked"]
    assert entire.check(CODES[1], SECOND, "DIRECT_BUY")["blocked"]
    after_close = stamp(SECOND + "T21:00:00")
    original_stress = tmp_path / "pressure-window"
    tail_stress = tmp_path / "pressure-tail"
    original_databases = {(root / role / "account.sqlite3"): (root / role / "account.sqlite3").read_bytes()
                          for role in ("control", *pair.ROLES)}
    with patch("replay_forward_pressure.SESSIONS", 1):
        window = replay_pressure(root, first_proof, first, original_stress, now=after_close)
        window_manifest = original_stress / "pressure-replay.json"
        window_pin = sha256(window_manifest.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match="FIXED_WINDOW_REQUIRED"):
            replay_pressure(root, proof, rolling, tail_stress, now=after_close,
                            window_manifest=window_manifest, window_sha256="0" * 64)
        assert not tail_stress.exists()
        stress = replay_pressure(root, proof, rolling, tail_stress, now=after_close,
                                 window_manifest=window_manifest, window_sha256=window_pin)
    assert stress["execution_sessions"] == days and window["execution_sessions"] == [START]
    assert stress["evidence_kind"] == window["evidence_kind"] == "SYNTHETIC"
    assert stress["window_pressure_sha256"] == sha256(window_manifest.read_bytes()).hexdigest() == window_pin
    assert stress["window_prefix_native_reconciled"] is True
    assert {path: path.read_bytes() for path in original_databases} == original_databases


def test_real_candidate_requires_correct_training_id_horizon_and_measured_pressure():
    training_id, pin = digest("frozen-test-training"), digest("test-economic-proof")
    models = {"candidate": {"training_id": training_id}}
    protocol = {"evidence_kind": "REAL", "historical_economics_sha256": pin,
                "candidate_label_horizon_sessions": 10}
    proof = {"schema_version": "qtrade.personal-h10-historical-economics.v1",
             "state": "HISTORICAL_PASS_PRESSURE_MEASURED_PENDING_FORWARD", "sessions": 440,
             "reasons": [], "candidate_training_id": training_id, "pressure": {"slippage_bps_per_side": 10}}
    pair._require_admission(protocol, models, proof, pin)
    with pytest.raises(ValueError, match="MATCHING_HISTORICAL_ADMISSION"):
        pair._require_admission({**protocol, "candidate_label_horizon_sessions": 5}, models, proof, pin)
    with pytest.raises(ValueError, match="MATCHING_HISTORICAL_ADMISSION"):
        pair._require_admission(protocol, models, {**proof, "candidate_training_id": digest("other")}, pin)
    with pytest.raises(ValueError, match="MATCHING_HISTORICAL_ADMISSION"):
        pair._require_admission(protocol, models, {**proof, "pressure": {}}, pin)
