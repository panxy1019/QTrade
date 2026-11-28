import json
from datetime import timedelta
from pathlib import Path

import pytest

import screen_persistence as screen


DAYS = ("2026-11-23", "2026-11-24", "2026-12-01")
NAMES = ["SH600001", "SH600002", "SZ000001"]
AFTER = screen.local(DAYS[2], 19)


def write_seal(directory, names=NAMES, kept=None, **changes):
    seal = {"schema": "qtrade.persistence-preopen-seal.v1", "state": "SEALED",
            "signal_date": DAYS[0], "protocol_sha256": screen.PROTOCOL_SHA,
            "sealed_at": screen.local(DAYS[0], 19).isoformat(),
            "source_record": {}, "current_head": [{"instrument": code} for code in names],
            "kept": [names[0]] if kept is None else kept, **changes}
    seal["seal_sha256"] = screen.canonical_hash(seal)
    path = directory / (DAYS[0] + ".json")
    path.write_text(json.dumps(seal), encoding="utf8")
    return path


class Markets:
    def stock_returns(self, names, entry, endpoint):
        assert (entry, endpoint) == DAYS[1:]
        assert names == NAMES
        return {"state":"OBSERVED", "values": {n:{"state":"OBSERVED_H5","value":r}
                                               for n,r in zip(names, (0.09,-0.03,0.06))}}

    def etf_return(self, entry, endpoint):
        return {"state":"MATURE", "gross": 0.03}


def test_one_retained_slot_earns_one_third_and_cash_zero(tmp_path):
    write_seal(tmp_path)
    row = screen.session_row(DAYS, tmp_path, AFTER, Markets())
    assert row["state"] == "MATURE"
    assert row["baseline_gross"] == pytest.approx(0.04)
    assert row["treatment_gross"] == pytest.approx(0.03)
    assert row["relative_gross"] == pytest.approx(-0.01)
    assert row["removed_slots"] == 2 and row["cash_gross"] == 0
    assert row["baseline_minus_same_exposure_etf"] == pytest.approx(0.01)
    assert row["treatment_minus_same_exposure_etf"] == pytest.approx(0.02)


@pytest.mark.parametrize("kept,expected", [([], 0.0), (NAMES, 0.04)])
def test_cash_only_and_full_head(tmp_path, kept, expected):
    write_seal(tmp_path, kept=kept)
    row = screen.session_row(DAYS, tmp_path, AFTER, Markets())
    assert row["treatment_gross"] == pytest.approx(expected)


def test_missing_etf_does_not_change_primary(tmp_path):
    write_seal(tmp_path)
    sources = Markets()
    sources.etf_return = lambda *_: {"state":"ETF_ENDPOINT_UNAVAILABLE"}
    row = screen.session_row(DAYS, tmp_path, AFTER, sources)
    assert row["state"] == "MATURE" and row["etf"]["state"] == "ETF_ENDPOINT_UNAVAILABLE"
    assert "treatment_minus_same_exposure_etf" not in row


def test_all_baseline_endpoints_needed_even_for_removed_slot(tmp_path):
    write_seal(tmp_path)
    sources = Markets()
    saved = sources.stock_returns(NAMES, *DAYS[1:])
    saved["values"][NAMES[2]] = {"state":"WAITING_SOURCE", "value":None}
    sources.stock_returns = lambda *_: saved
    row = screen.session_row(DAYS, tmp_path, AFTER, sources)
    assert row["state"] == "INCOMPLETE_STOCK_ENDPOINTS" and "treatment_gross" not in row


def test_missing_waiting_and_immature_separate(tmp_path):
    assert screen.session_row(DAYS, tmp_path, screen.local(DAYS[0], 8), None)["state"] == "WAITING_SEAL"
    assert screen.session_row(DAYS, tmp_path, screen.local(DAYS[1], 9,30), None)["state"] == "MISSING_SEAL"
    write_seal(tmp_path)
    assert screen.session_row(DAYS, tmp_path, screen.local(DAYS[2], 14,59), None)["state"] == "NOT_MATURE"
    sources = Markets()
    sources.stock_returns = lambda *_: {"state":"WAITING_MARKET_PUBLICATION"}
    assert screen.session_row(DAYS, tmp_path, AFTER, sources)["state"] == "WAITING_MARKET_PUBLICATION"


def test_rejects_modified_seal_wrong_protocol_cutoff_and_short_head(tmp_path):
    path = write_seal(tmp_path)
    seal = json.loads(path.read_bytes())
    seal["kept"] = []
    path.write_text(json.dumps(seal))
    assert screen.session_row(DAYS,tmp_path,AFTER,None)["reason"] == "SEAL_HASH_MISMATCH"
    write_seal(tmp_path, protocol_sha256="0"*64)
    assert screen.session_row(DAYS,tmp_path,AFTER,None)["reason"] == "SEAL_BINDING"
    write_seal(tmp_path, sealed_at=screen.local(DAYS[1],9,30).isoformat())
    assert screen.session_row(DAYS,tmp_path,AFTER,None)["reason"] == "SEAL_CLOCK"
    write_seal(tmp_path,names=NAMES[:2])
    assert screen.session_row(DAYS,tmp_path,AFTER,None)["state"] == "INSUFFICIENT_HEAD"


def make_rows():
    return [{"signal_date": (screen.local("2026-11-23",15) + timedelta(days=i)).date().isoformat(),
             "state":"MATURE", "baseline_gross":0.01, "treatment_gross":0.02,
             "relative_gross":0.01, "removed_slots":1, "etf":{"state":"UNAVAILABLE"}}
            for i in range(20)]


def test_full_coverage_and_both_halves():
    rows = make_rows()
    result = screen.aggregate(rows)
    assert result["decision"] == "ADVANCE_TO_SEPARATE_NATIVE_STUDY"
    assert result["halves"][1]["sessions"] == 10 and result["best_contribution_date"] == rows[0]["signal_date"]
    assert result["relative_sum_without_best"] == pytest.approx(0.19)
    rows[3] = {"signal_date":rows[3]["signal_date"], "state":"MISSING_SEAL"}
    incomplete = screen.aggregate(rows)
    assert incomplete["decision"] == "INSUFFICIENT_EVIDENCE" and incomplete["full_sample"] is None


def test_remove_best_day_prevents_return_promotion():
    rows = make_rows()
    for r in rows:
        r["relative_gross"] = -0.01
    rows[0]["relative_gross"] = 0.40
    rows[10]["relative_gross"] = 0.10
    result = screen.aggregate(rows)
    assert result["screen_conditions"]["positive_relative_each_half"]
    assert result["best_contribution_date"] == rows[0]["signal_date"]
    assert result["relative_sum_without_best"] == pytest.approx(-0.08)
    assert result["decision"] == "REJECT"


def test_original_protocol_and_file_hash(tmp_path):
    protocol = Path(__file__).with_name("discovery-protocol.json")
    original = screen.read_pin(protocol,screen.PROTOCOL_SHA)
    assert original["signal_sessions"] == 20
    wrong = tmp_path / "mutated.json"
    wrong.write_bytes(protocol.read_bytes() + b" ")
    with pytest.raises(ValueError,match="FILE_HASH_MISMATCH"):
        screen.read_pin(wrong,screen.PROTOCOL_SHA)


def test_collector_enrollment_source_consistency_and_conflicting_disposition(tmp_path):
    from capture_persistence import signed, LAG_SCHEMA, SEAL_SCHEMA
    seals = tmp_path / "seals"
    seals.mkdir()
    day, entry, endpoint = DAYS
    when = screen.local(day, 19).isoformat()
    head = [{"instrument":code} for code in NAMES]
    prior = {"signal_session":"2026-11-20", "file_sha256":"a"*64, "top3":head}
    enrollment = signed({"schema":LAG_SCHEMA,"state":"ENROLLED","signal_date":prior["signal_session"],
                         "sealed_at":when,"protocol_sha256":screen.PROTOCOL_SHA,
                         "source_record":{"state":"LAG_VERIFIED","mode":"lag","protocol_sha256":screen.PROTOCOL_SHA,
                                          "prior":prior,"counts_as_new_signal":False,"read_at":when}}, "lag_sha256")
    (tmp_path / "enrollment.json").write_text(json.dumps(enrollment))
    current = {"signal_session":day,"file_sha256":"b"*64,"top3":head}
    observed = {"number":1,"signal_session":day,"prior_signal_session":prior["signal_session"],"entry_session":entry,
                "endpoint_session":endpoint,"opens_at":screen.local(day,15).isoformat(),
                "deadline_at":screen.local(entry,9,30).isoformat(),"state":"READY_TO_SEAL","mode":"observe",
                "protocol_sha256":screen.PROTOCOL_SHA,"current":current,"prior":prior,"read_at":when,
                "read_completed_at":when,"baseline_top3":NAMES,"retained":NAMES}
    doc = {"schema":SEAL_SCHEMA,"state":"SEALED","signal_date":day,"protocol_sha256":screen.PROTOCOL_SHA,
           "current_head":head,"kept":NAMES,"sealed_at":when,"source_record":observed}
    target = seals / (day + ".json")
    target.write_text(json.dumps(signed(doc,"seal_sha256")))
    assert screen.read_window([DAYS],tmp_path,AFTER,Markets())[0]["state"] == "MATURE"
    target.write_text(json.dumps(signed({**doc, "kept":[]}, "seal_sha256")))
    assert screen.read_window([DAYS],tmp_path,AFTER,Markets())[0]["reason"] == "signal_projection"
    target.write_text(json.dumps(signed(doc,"seal_sha256")))
    (tmp_path/"missing").mkdir()
    (tmp_path/"missing"/target.name).write_text("{}")
    assert screen.read_window([DAYS],tmp_path,AFTER,Markets())[0]["reason"] == "CONFLICTING_MISSING_AND_SEAL"
