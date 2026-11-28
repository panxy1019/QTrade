"""Exercise source selection and cutoff behavior on explicitly synthetic archives."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/personal_profit_program/long_term/forward"))
from discover_paired_signal_inputs import discover
from test_personal_long_term_forward_pair import DAYS, START, pair, proof_data, register, stamp, write_json

from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest
from qtrade.research.personal_forward_signals import SCHEMA
from qtrade.research.personal_p4_forward import POLICY_ID, TRAINING_ID


SIGNAL = "2026-11-13"


def shared_release(root, version, hour):
    data = root / "snapshots" / SIGNAL / version
    quotes = data / "daily" / "SH600000.parquet"
    quotes.parent.mkdir(parents=True)
    quotes.write_bytes(b"synthetic path marker")
    observed = f"{SIGNAL}T{hour:02d}:00:00+08:00"
    manifest_pin = write_json(data / "manifest.json", {
        "schema_version": "qtrade.personal-p3-forward-raw-inputs.v1",
        "sessions": [SIGNAL], "observed_at": observed, "live_trading_enabled": False,
        "fixture_evidence": "SYNTHETIC",
    })
    file = data / "bundle.json"
    pin = write_json(file, {"root": str(data), "observed_at": observed, "manifest_pin": manifest_pin})
    write_json(root / "state.json", {"last_session": SIGNAL, "history_files": {"SH600000": str(quotes)}})
    return data, manifest_pin, {"path": str(file), "sha256": pin}


def native_m4(root, calendar, calendar_pin, data, pin, hour):
    published = root / "signal-requests" / SIGNAL
    published.mkdir(parents=True, exist_ok=True)
    ready = f"{SIGNAL}T{hour:02d}:00:00+08:00"
    body = {
        "schema_version": SCHEMA, "state": "READY", "effective_session": START,
        "key": {"policy_id": POLICY_ID}, "model": {"training_id": TRAINING_ID},
        "source": {"state": "READY/FRESH", "data_root": str(data), "data_pin": pin,
                   "last_expected_close": SIGNAL, "ready_at": ready},
        "generated_at": ready, "decision_available_at": ready,
        "model_fit_count": 0, "processor_fit_count": 0,
        "paper_admission": False, "execution_admitted": False, "pickle_loaded": False,
        "live_trading_enabled": False, "rolling_enabled": False,
        "market_filter_observation": {"signal_session": SIGNAL},
        "calendar_input": {"path": str(calendar), "sha256": calendar_pin},
    }
    checksum = digest(body)
    path = published / (checksum + "-decision.json")
    file_pin = write_json(path, {**body, "content_hash": checksum})
    return checksum, {"path": str(path), "sha256": file_pin}


def test_locator_reuses_original_p4_release_and_binds_ambiguity_to_readonly_intent(tmp_path):
    proof, calendar = proof_data(tmp_path, DAYS)
    shared, p4_root = tmp_path / "shared", tmp_path / "p4" / "daily"
    moment = stamp(SIGNAL + "T23:00:00")
    assert discover(proof, shared, p4_root, now=moment)["state"] == "WAITING_SHARED_PRIOR_CLOSE"
    old, old_pin, original_bundle = shared_release(shared, "first", 17)
    assert discover(proof, shared, p4_root, now=moment)["state"] == "WAITING_P4_DECISION"
    current, current_pin, _ = shared_release(shared, "revised", 20)
    expected, expected_file = native_m4(p4_root, calendar, proof.observer_calendar_sha256, old, old_pin, 18)
    initial = discover(proof, shared, p4_root, now=moment)
    assert initial["state"] == "ORIGINAL_INPUTS_LOCATED" and initial["evidence_kind"] == "SYNTHETIC"
    assert initial["shared_close_bundle"] == original_bundle and initial["p4_decision"] == expected_file
    other, _ = native_m4(p4_root, calendar, proof.observer_calendar_sha256, current, current_pin, 21)
    pending = discover(proof, shared, p4_root, now=moment)
    assert pending["state"] == "WAITING_UNIQUE_P4_DECISION"
    assert pending["matching_content_sha256"] == sorted([expected, other])

    account = p4_root.parent / "paper"
    with paper._transaction(account) as connection:
        paper._save(connection, {})
        paper._put_document(connection, "config", "account", {"account_id": paper.CANDIDATE_ACCOUNT_ID})
        paper._put_document(connection, "intent", START, {"signal_session": SIGNAL, "signal_content_hash": expected})
    database = account / "account.sqlite3"
    before = database.read_bytes()
    found = discover(proof, shared, p4_root, p4_account=account, now=moment)
    assert found == initial
    assert database.read_bytes() == before


def test_registered_pair_cannot_skip_missed_open_and_exposes_existing_seal(tmp_path):
    pytest.importorskip("qlib")
    proof, _ = proof_data(tmp_path, DAYS)
    root, signals = register(tmp_path, proof)
    base = [proof, tmp_path / "unused-shared-root", tmp_path / "unused-daily-root"]
    database = root / "control" / "account.sqlite3"
    before = database.read_bytes()
    missed = discover(*base, pair_root=root, now=stamp(START + "T09:15:00"))
    assert missed["state"] == "MISSED_JOINT_CUTOFF" and missed["execution_session"] == START
    assert database.read_bytes() == before
    seal = pair.freeze_pair(root, proof, signals, now=stamp(START + "T09:14:00"))
    after = database.read_bytes()
    recovered = discover(*base, pair_root=root, now=stamp(START + "T16:00:00"))
    assert recovered["state"] == "EXISTING_JOINT_SEAL"
    assert recovered["joint_seal_sha256"] == seal["joint_seal_sha256"]
    assert database.read_bytes() == after
