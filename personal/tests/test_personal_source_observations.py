"""Minimal lifecycle states and one-read pointer/snapshot binding."""

from __future__ import annotations

import hashlib
import json

from qtrade.research import personal_source_observations as source


def test_pointer_change_and_unknown_writer_are_preserved(tmp_path):
    current = tmp_path / "CURRENT.json"
    current.write_text('{"version":"old"}')
    raw = current.read_bytes()
    first = source.observe_pointer(current, tmp_path / "observations")
    assert first["writer_id"] == "UNKNOWN"
    assert first["new_pin"] == hashlib.sha256(raw).hexdigest()
    assert current.read_bytes() == raw
    previous = tmp_path / "observations" / (first["observation_id"] + ".json")
    current.write_text('{"version":"new"}')
    second = source.observe_pointer(current, tmp_path / "observations", previous)
    assert second["previous_pin"] == first["new_pin"]
    assert second["transition"] == "CHANGED"
    assert second["automatic_upgrade_admitted"] is False
    assert first["snapshot"]["value"]["version"] == "old"


def test_snapshot_resolves_only_once(tmp_path, monkeypatch):
    current = tmp_path / "CURRENT.json"
    current.write_text('{"version":"fixed"}')
    original = source.read_pinned
    reads = []

    def read(*args, **kwargs):
        reads.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(source, "read_pinned", read)
    snapshot = source.resolve_source_pin(current)
    current.write_text('{"version":"later"}')
    assert reads == [current]
    assert snapshot["value"]["version"] == "fixed"


def test_unknown_source_does_not_imply_suspension():
    row = dict(instrument="sz.002731", session="2026-11-13", ipo_date="2014-11-04")
    result = source.classify_member(row, {}, "2026-11-14T00:00:00+00:00")
    assert result["state"] == "UNKNOWN"
    assert result["tradestatus"] is None
    exclusions = {
        ("sz.002731", "2026-11-13"): {"reason_code": "OFFICIAL_DELISTING_EFFECTIVE_SESSION"}
    }
    corrected = source.classify_member(row, exclusions, "2026-11-14T00:00:00+00:00")
    assert corrected["state"] == "INELIGIBLE"
    assert corrected["published_at"] is None
    assert corrected["historical_system_availability_proved"] is False


def test_three_member_states():
    base = dict(
        instrument="sh.600000",
        session="2026-11-13",
        raw_source_present="True",
        raw_tradestatus_lexeme="1",
        raw_isST_lexeme="0",
        panel_buy_eligible="True",
        raw_open_lexeme="10",
        raw_high_lexeme="11",
        raw_low_lexeme="9",
        raw_close_lexeme="10",
    )
    assert source.classify_member(base, {}, "now")["state"] == "ELIGIBLE"
    assert (
        source.classify_member({**base, "raw_tradestatus_lexeme": "0"}, {}, "now")["state"]
        == "INELIGIBLE"
    )
    assert (
        source.classify_member({**base, "raw_source_present": "False"}, {}, "now")["state"]
        == "UNKNOWN"
    )


def test_existing_accepted_nov13_counts_are_reused(tmp_path):
    from pathlib import Path

    evidence = (
        Path(__file__).resolve().parents[1] / "docs/evidence/personal-30k-close-data-20261113"
    )
    result = source.observe_lifecycle(
        evidence / "mainboard-latest.csv", evidence / "lifecycle-observation.json", tmp_path
    )
    assert result["fixed_mainboard_members"] == 2759
    assert result["effective_members"] == 2604
    assert result["frozen_master_counts"]["RAW_DAILY"] == 10419
    assert result["frozen_master_expected_active_member_sessions"] == 10420
    assert result["current_snapshot_expected_active_member_sessions"] == 10419
    cuihua = next(row for row in result["members"] if row["instrument"] == "sz.002731")
    assert cuihua["state"] == "INELIGIBLE"
    assert sum(result["state_counts"].values()) == 2759
    committed = json.loads((tmp_path / (result["observation_id"] + ".json")).read_bytes())
    assert committed == result
