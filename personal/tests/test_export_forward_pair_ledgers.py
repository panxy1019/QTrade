"""Project only synthetic, isolated Qlib books and pressure replay fixtures."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import sys
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/personal_profit_program/long_term/forward"))

from export_forward_pair_ledgers import export_ledgers
from forward_pair_seal import read_seal
from validate_forward_pair import ROLES, InvalidEvidence, instant


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def native_fixture(tmp_path_factory):
    pytest.importorskip("qlib")
    from test_personal_long_term_forward_pair import (
        DAYS, SECOND, START, pair, proof_data, raw_pair_request, register, regulatory_bundle,
        replay_pressure, signals_for, stamp,
    )

    work = tmp_path_factory.mktemp("synthetic_native_pair_projection")
    first, first_path = proof_data(work, DAYS[:-1])
    book, signals = register(work, first)
    pair.freeze_pair(book, first, signals, now=stamp(START + "T09:14:00"))
    regulatory, *_ = regulatory_bundle(work, code="SH600999")
    first_request = raw_pair_request(work / "first-close", book, first, first_path, [START], regulatory)
    assert pair.settle_pair(book, first, first_request, now=stamp(START + "T20:00:00"))["state"] == "SETTLED"
    calendar = work / "calendar-append"
    calendar.mkdir()
    second, second_path = proof_data(calendar, DAYS, first.proof_sha256)
    pair.freeze_pair(book, second, signals_for(DAYS, SECOND), now=stamp(SECOND + "T09:14:00"))
    second_request = raw_pair_request(work / "second-close", book, second, second_path, [START, SECOND], regulatory)
    assert pair.settle_pair(book, second, second_request, now=stamp(SECOND + "T20:00:00"))["state"] == "SETTLED"
    result = replay_pressure(book, second, second_request, work / "pressure", now=stamp(SECOND + "T21:00:00"))
    assert result["evidence_kind"] == "SYNTHETIC"
    return book, work / "pressure" / "pressure-replay.json"


def test_projects_native_costs_and_shared_clocks_with_raw_receipts(native_fixture, tmp_path):
    book, manifest = native_fixture
    source = {path: sha(path) for folder in (book, manifest.parent) for path in folder.rglob("*") if path.is_file()}
    replay = json.loads(manifest.read_bytes())
    destination = tmp_path / "four-ledgers"
    export = export_ledgers(book, manifest, source[manifest], destination)
    assert export["state"] == "PROJECTED"
    assert export["evidence_kind"] == "SYNTHETIC"
    assert export["verifier_state_without_endpoints"] == "WAITING"
    assert export["execution_sessions"] == replay["execution_sessions"]
    assert {path: sha(path) for path in source} == source
    assert json.loads((destination / "export.json").read_bytes()) == export
    assert {file: sha(destination / file) for file in export["files_sha256"]} == export["files_sha256"]
    ledgers = {role: json.loads((destination / f"{role}.json").read_bytes()) for role in ROLES}
    for index, day in enumerate(export["execution_sessions"]):
        rows = {role: ledger["rows"][index] for role, ledger in ledgers.items()}
        joint = read_seal(book / "seals", day, protocol_pin=export["protocol_sha256"])
        for field in ("source_ready_at", "decision_ready_at", "decision_snapshot_sha256", "joint_seal_sha256",
                      "market_observed_at", "market_snapshot_sha256"):
            assert len({row[field] for row in rows.values()}) == 1
        expected_ready = max(instant(joint["source_ready_at"]),
                             *(instant(signal["decision_available_at"]) for signal in joint["signals"].values()),
                             *(instant(signal["risk_observation"]["available_at"]) for signal in joint["signals"].values()))
        assert instant(rows["baseline"]["decision_ready_at"]) == expected_ready
        assert instant(rows["baseline"]["source_ready_at"]) < expected_ready
        for role, row in rows.items():
            assert row["session"] == day
            artifact = destination / row["settlement_receipt_relative"]
            assert sha(artifact) == row["settlement_sha256"]
            if role.startswith("stress_"):
                original = rows[replay["roles"][role]["source_role"]]
                derived = json.loads(artifact.read_bytes())
                assert row["settled_at"] == replay["replayed_at"] != original["settled_at"]
                assert row["intent_sha256"] == derived["original_intent_id"] == original["intent_sha256"]
                assert row["intent_frozen_at"] == original["intent_frozen_at"]
                assert derived["base_settlement_sha256"] == original["settlement_sha256"]
                assert derived["native_input_id"] == replay["roles"][role]["native_input_ids"][day]
                assert Decimal(row["slippage_cost_cny"]) == pytest.approx(2 * Decimal(original["slippage_cost_cny"]))
            else:
                assert row["settlement_sha256"] == replay["roles"]["stress_" + role]["base_settlement_sha256"][day]
                assert row["settled_at"] == json.loads(artifact.read_bytes())["ledger_calculated_at"]


@pytest.mark.parametrize("side", ["baseline", "stress_candidate"])
def test_changed_native_file_bytes_are_rejected(native_fixture, tmp_path, side):
    original_book, original_manifest = native_fixture
    book, pressure = tmp_path / "book", tmp_path / "pressure"
    shutil.copytree(original_book, book)
    shutil.copytree(original_manifest.parent, pressure)
    folder = book / side if side == "baseline" else pressure / side
    target = next(folder.rglob("positions.json"))
    target.write_bytes(target.read_bytes() + b" ")
    manifest = pressure / original_manifest.name
    destination = tmp_path / "output"
    with pytest.raises(InvalidEvidence, match="FORWARD_EXPORT_ARTIFACT_BYTES_CHANGED"):
        export_ledgers(book, manifest, sha(manifest), destination)
    assert not destination.exists()


@pytest.mark.parametrize(("field", "reason"), [
    ("source_request_sha256", "FORWARD_EXPORT_PRESSURE_SOURCE_REQUEST"),
    ("calendar_proof_sha256", "FORWARD_EXPORT_APPROVED_CALENDAR_PROOF_REQUIRED"),
    ("replayed_at", "FORWARD_EXPORT_MARKET_OR_REPLAY_CLOCK"),
    ("slippage_bps_per_side", "FORWARD_EXPORT_PRESSURE_SCHEMA"),
    ("original_intent_ids", "FORWARD_EXPORT_PRESSURE_ORIGIN_MISMATCH"),
    ("base_settlement_sha256", "FORWARD_EXPORT_PRESSURE_ORIGIN_MISMATCH"),
    ("native_input_ids", "FORWARD_EXPORT_PRESSURE_ORIGIN_MISMATCH"),
])
def test_repinned_manifest_cannot_replace_causal_evidence(native_fixture, tmp_path, field, reason):
    book, original_manifest = native_fixture
    manifest = tmp_path / "pressure" / original_manifest.name
    shutil.copytree(original_manifest.parent, manifest.parent)
    value = json.loads(manifest.read_bytes())
    if field in {"original_intent_ids", "base_settlement_sha256", "native_input_ids"}:
        value["roles"]["stress_baseline"][field][value["execution_sessions"][0]] = "0" * 64
    else:
        value[field] = {"replayed_at": "2026-11-14T15:01:00+08:00", "slippage_bps_per_side": 5}.get(field, "0" * 64)
    manifest.write_text(json.dumps(value), encoding="utf-8")
    destination = tmp_path / "output"
    with pytest.raises(InvalidEvidence, match=reason):
        export_ledgers(book, manifest, sha(manifest), destination)
    assert not destination.exists()


def test_native_books_without_joint_commit_cannot_be_exported(native_fixture, tmp_path):
    original_book, manifest = native_fixture
    book = tmp_path / "book"
    shutil.copytree(original_book, book)
    final_day = json.loads(manifest.read_bytes())["execution_sessions"][-1]
    with closing(sqlite3.connect(book / "control" / "account.sqlite3")) as connection, connection:
        connection.execute("DELETE FROM documents WHERE kind='joint-settlement' AND key=?", (final_day,))
    destination = tmp_path / "output"
    with pytest.raises(InvalidEvidence, match="FORWARD_EXPORT_JOINT_SETTLEMENT_MISSING_OR_CHANGED"):
        export_ledgers(book, manifest, sha(manifest), destination)
    assert not destination.exists()
