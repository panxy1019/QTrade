from __future__ import annotations

import copy
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from qtrade.research import dynamic_pool as pool


def fixture(*, count: int = 8, lookback: int = 2) -> tuple[dict, dict, dict, dict]:
    days = [str(date(2024, 12, 23) + timedelta(days=i)) for i in range(count)]
    contract = pool.build_contract(
        master_sha256="a" * 64,
        calendar_sha256="b" * 64,
        instruments=["sh.600000"],
        sessions=days,
        start=days[0],
        end=days[-1],
        feature_lookback_sessions=lookback,
    )
    master = {
        "code": "sh.600000",
        "ipoDate": "1999-11-10",
        "outDate": "",
        "type": "1",
        "status": "1",
    }
    clock = datetime.now(UTC).isoformat()
    records = []
    for flag, scale in [("3", 1), ("1", 2)]:
        rows = [
            {
                "date": day,
                "code": "sh.600000",
                "open": str(10 * scale),
                "high": str(10.5 * scale),
                "low": str(9.5 * scale),
                "close": str(10 * scale),
                "preclose": str(10 * scale),
                "volume": "10000",
                "amount": "100000",
                "adjustflag": flag,
                "tradestatus": "1",
                "isST": "0",
            }
            for day in days
        ]
        records.append(
            {
                "request": {
                    "code": "sh.600000",
                    "fields": pool.FIELDS,
                    "start_date": days[0],
                    "end_date": days[-1],
                    "frequency": "d",
                    "adjustflag": flag,
                },
                "rows": rows,
                "query_started_at": clock,
                "observed_at": clock,
                "historical_available_at": None,
                "historical_pit_certified": False,
                "sdk_error_code": "0",
                "body_complete": True,
            }
        )
    return contract, master, *records


def test_selection_uses_master_lifecycle_and_keeps_delisted_without_price_screen() -> None:
    rows = [
        {
            "code": code,
            "type": "1",
            "ipoDate": "2010-01-01",
            "outDate": out,
            "status": "0" if out else "1",
        }
        for code, out in [
            ("sh.600000", "2024-01-03"),
            ("sz.000001", ""),
            ("sh.600001", "2010-02-02"),
        ]
    ]
    codes, stats = pool.select_universe(rows, start="2020-01-01", end="2026-10-29", count=2)
    assert set(codes) == {"sh.600000", "sz.000001"}
    assert stats["selected_delisted"] == 1
    assert (
        pool.select_universe(list(reversed(rows)), start="2020-01-01", end="2026-10-29", count=2)[0]
        == codes
    )


def test_missing_history_not_removed_and_feature_needs_current_plus_lookback() -> None:
    contract, master, raw, hfq = fixture()
    rows = pool.build_daily(contract, master, raw, hfq)
    assert [r["feature_valid"] for r in rows[:4]] == [False, False, True, True]
    raw["rows"].pop(3)
    rows = pool.build_daily(contract, master, raw, hfq)
    assert len(rows) == len(contract["sessions"])
    assert rows[3]["candidate"] and rows[3]["close"] is None
    assert "RAW_OBSERVATION_MISSING" in rows[3]["exclusion_reasons"]
    assert not any(r["score_eligible"] for r in rows[3:6])
    assert rows[6]["score_eligible"]


def test_future_missing_label_never_changes_score_mask_and_train_is_purged() -> None:
    contract, master, raw, hfq = fixture(count=12)
    baseline = pool.build_daily(contract, master, raw, hfq)
    raw2, hfq2 = copy.deepcopy(raw), copy.deepcopy(hfq)
    raw2["rows"].pop(9)
    hfq2["rows"].pop(9)
    changed = pool.build_daily(contract, master, raw2, hfq2)
    assert baseline[8]["score_eligible"] == changed[8]["score_eligible"] is True
    assert baseline[8]["label_eligible"] and not changed[8]["label_eligible"]
    assert not baseline[8]["train_eligible"]  # Dec31 -> Jan1 endpoint purge
    assert baseline[7]["train_eligible"]
    assert not baseline[9]["train_eligible"]  # outside train


def test_suspend_and_st_are_dynamic_no_repeated_valuation_or_label_fill() -> None:
    contract, master, raw, hfq = fixture()
    raw["rows"][3]["tradestatus"] = "0"
    raw["rows"][4]["isST"] = "1"
    rows = pool.build_daily(contract, master, raw, hfq)
    assert not rows[3]["valuation_eligible"] and rows[3]["close"] is None
    assert rows[4]["valuation_eligible"] and not rows[4]["score_eligible"]
    assert not rows[2]["label_eligible"]
    assert "SUSPENDED" in rows[3]["exclusion_reasons"]
    assert "ST_EXCLUDED" in rows[4]["exclusion_reasons"]


def test_listing_and_outdate_are_half_open_and_no_global_survivor_mask() -> None:
    contract, master, raw, hfq = fixture()
    master["ipoDate"], master["outDate"] = contract["sessions"][1], contract["sessions"][6]
    rows = pool.build_daily(contract, master, raw, hfq)
    assert rows[0]["list_state"] == "PRE_IPO"
    assert rows[5]["candidate"] and not rows[6]["candidate"]
    assert rows[6]["list_state"] == "DELISTED"
    assert not rows[5]["label_eligible"]


def test_limits_use_effective_dates_and_board_rules() -> None:
    def limits(code: str, day: str, st: str) -> tuple:
        return pool.price_limits(
            code, day, preclose="10", is_st=st, ipo_date="2010-01-01", listing_session_age=20
        )

    assert limits("sh.600000", "2026-07-03", "1")[:2] == (10.5, 9.5)
    assert limits("sh.600000", "2026-07-06", "1")[:2] == (11, 9)
    assert limits("sz.300001", "2020-08-21", "0")[:2] == (11, 9)
    assert limits("sz.300001", "2020-08-24", "1")[:2] == (12, 8)
    assert limits("sh.688001", "2024-01-01", "0")[:2] == (12, 8)
    assert limits("sh.600000", "2024-01-01", "")[0] is None


def test_open_only_limit_gate_does_not_use_later_intraday_touch() -> None:
    contract, master, raw, hfq = fixture()
    raw["rows"][3]["high"] = "11"
    hfq["rows"][3]["high"] = "22"
    rows = pool.build_daily(contract, master, raw, hfq)
    assert rows[3]["buy_eligible"]  # opens10; afternoon high11 is not an opening block
    raw["rows"][3]["open"] = "11"
    hfq["rows"][3]["open"] = "22"
    assert not pool.build_daily(contract, master, raw, hfq)[3]["buy_eligible"]


@pytest.mark.parametrize("mutation", ["duplicate", "flag", "clock", "pit"])
def test_source_identity_and_clocks_fail_closed(mutation: str) -> None:
    contract, master, raw, hfq = fixture()
    if mutation == "duplicate":
        raw["rows"].append(raw["rows"][0])
    elif mutation == "flag":
        raw["rows"][0]["adjustflag"] = "2"
    elif mutation == "clock":
        raw["observed_at"] = "2020-01-01"
    else:
        raw["historical_available_at"] = "2020-01-01"
    with pytest.raises(ValueError, match="DYNAMIC_POOL"):
        pool.build_daily(contract, master, raw, hfq)


def test_adjustment_conflict_blocks_features_without_destroying_raw_valuation() -> None:
    contract, master, raw, hfq = fixture()
    hfq["rows"][3]["open"] = "21"
    rows = pool.build_daily(contract, master, raw, hfq)
    assert not rows[3]["adjustment_valid"] and rows[3]["valuation_eligible"]
    assert rows[3]["factor"] is None


def test_vendor_hfq_raw_flag_is_preserved_and_not_invented_as_factor_one() -> None:
    contract, master, raw, hfq = fixture(count=70, lookback=60)
    hfq["rows"][3]["adjustflag"] = "3"
    rows = pool.build_daily(contract, master, raw, hfq)
    assert hfq["rows"][3]["adjustflag"] == "3"
    assert rows[3]["valuation_eligible"] and not rows[3]["adjustment_valid"]
    assert rows[3]["factor"] is None and rows[3]["hfq_close"] is None
    assert "HFQ_RETURNED_RAW_FLAG_UNCERTIFIED" in rows[3]["exclusion_reasons"]
    assert not any(r["score_eligible"] for r in rows[3:64])
    assert rows[64]["score_eligible"]


def test_manifest_counts_actual_nonempty_prices_and_tampering_rejected(tmp_path: Path) -> None:
    contract, master, raw, hfq = fixture()
    pool.write_json(tmp_path / "contract.json", contract)
    pool.write_json(tmp_path / "master.json", {"rows": [master]})
    pool.write_json(tmp_path / "raw/sh.600000/raw.json", raw)
    pool.write_json(tmp_path / "raw/sh.600000/hfq.json", hfq)
    pool.materialize_symbol(tmp_path, "sh.600000")
    sealed = pool.seal_manifest(tmp_path)
    assert sealed["coverage"]["actual_raw_instruments"] == 1
    assert sealed["formal_experiments_allowed"] is False
    view = pool.load_general_dataset(tmp_path, pool.file_hash(tmp_path / "manifest.json"))
    assert view["quality"]["state"] == "PHYSICAL_COMPLETE_PENDING_INDEPENDENT_ACCEPTANCE"
    assert view["quality"]["large_run_allowed"] is False
    pool.write_json(tmp_path / "quality-acceptance.json", {})
    with pytest.raises(ValueError, match="ACCEPTANCE_SEAL_INVALID"):
        pool.load_general_dataset(tmp_path)
    (tmp_path / "quality-acceptance.json").unlink()
    (tmp_path / "raw/sh.600000/raw.json").write_text("{}")
    light = pool.load_general_dataset(tmp_path, verify_files=False)
    assert light["verification_mode"] == "MANIFEST_PINS_ONLY"
    assert light["physical_files_verified_in_this_read"] is False
    with pytest.raises(ValueError, match="PHYSICAL_FILE_MISMATCH"):
        pool.load_general_dataset(tmp_path)
