from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy
import hashlib
import json
from pathlib import Path

import pytest

from qtrade.research import dynamic_pool as pool
from scripts import diagnose_saved_daily_pairs_20261109 as diagnostic

CODE = "sz.002433"
CLOCK = "2026-11-05T10:00:00+00:00"


def record(start: str, end: str, flag: str = "3", rows=None) -> dict:
    return {
        "request": {
            "code": CODE,
            "fields": pool.FIELDS,
            "start_date": start,
            "end_date": end,
            "frequency": "d",
            "adjustflag": flag,
        },
        "rows": [] if rows is None else rows,
        "fields": pool.FIELDS.split(","),
        "query_started_at": CLOCK,
        "observed_at": CLOCK,
        "historical_available_at": None,
        "historical_pit_certified": False,
        "sdk_error_code": "0",
        "body_complete": True,
        "transport_diagnostics": "",
        "sdk_terminal_page_rows": len(rows or []),
        "sdk_page_size": 1000,
    }


def inputs(tmp_path: Path) -> tuple[Path, Path, dict, list]:
    source, output = tmp_path / "input", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    contract = {"start": "2025-01-01", "end": "2026-11-06"}
    selection = []
    for year, end in ((2025, "2025-12-31"), (2026, "2026-11-06")):
        raw = json.dumps(record(f"{year}-01-01", end)).encode()
        path = source / f"{year}.json"
        path.write_bytes(raw)
        selection.append(
            {
                "input_path": path.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "original_path": f"candidates/{CODE}/001/overlap/{year}.json",
            }
        )
    return source, output, contract, selection


def test_assembly_preserves_original_capture_bytes_and_source_clock(tmp_path):
    source, output, contract, selection = inputs(tmp_path)
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    result = diagnostic.assemble_saved_basis(source, output, CODE, "raw", contract, selection)
    assert result["observed_at"] == CLOCK and result["historical_available_at"] is None
    assert result["assembly"] == "CONCATENATE_ALL_REQUESTED_ANNUAL_FRAGMENTS_NO_PRICE_FILL"
    assert result["rows"] == []
    for year in (2025, 2026):
        assert (output / f"fragments/{CODE}/raw/{year}.json").read_bytes() == before[f"{year}.json"]
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before


def test_changed_capture_pin_is_rejected(tmp_path):
    source, output, contract, selection = inputs(tmp_path)
    (source / "2025.json").write_text("{}")
    with pytest.raises(ValueError, match="SAVED_FRAGMENT_PIN_CHANGED"):
        diagnostic.assemble_saved_basis(source, output, CODE, "raw", contract, selection)


@pytest.mark.parametrize("mutation", ["incomplete", "historical_clock", "wrong_basis"])
def test_invalid_bound_capture_is_rejected_even_with_matching_bytes_pin(tmp_path, mutation):
    source, output, contract, selection = inputs(tmp_path)
    path = source / "2025.json"
    value = json.loads(path.read_bytes())
    if mutation == "incomplete":
        value["body_complete"] = False
    elif mutation == "historical_clock":
        value["historical_available_at"] = "2020-01-01T00:00:00+00:00"
    else:
        value["request"]["adjustflag"] = "1"
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    selection[0]["sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        diagnostic.assemble_saved_basis(source, output, CODE, "raw", contract, selection)


def test_missing_annual_window_is_rejected(tmp_path):
    source, output, contract, selection = inputs(tmp_path)
    with pytest.raises(ValueError, match="SAVED_ANNUAL_WINDOWS_REQUIRED"):
        diagnostic.assemble_saved_basis(source, output, CODE, "raw", contract, selection[:1])


def test_input_path_escape_is_rejected(tmp_path):
    source, output, contract, selection = inputs(tmp_path)
    selection[0]["input_path"] = "../outside.json"
    with pytest.raises(ValueError, match="SAVED_INPUT_PATH_ESCAPE"):
        diagnostic.assemble_saved_basis(source, output, CODE, "raw", contract, selection)


def test_existing_output_is_never_overwritten(tmp_path):
    source, output, contract, selection = inputs(tmp_path)
    target = output / f"fragments/{CODE}/raw/2025.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"preserved")
    with pytest.raises(FileExistsError):
        diagnostic.assemble_saved_basis(source, output, CODE, "raw", contract, selection)
    assert target.read_bytes() == b"preserved"


def daily_fixture():
    contract = {
        "start": "2024-01-02",
        "end": "2024-01-03",
        "sessions": ["2024-01-02", "2024-01-03"],
        "feature_lookback_sessions": 0,
        "segments": [{"name": "train", "start": "2024-01-02", "end": "2024-01-03"}],
    }
    security = {"code": CODE, "ipoDate": "2010-06-18", "outDate": "2024-01-03"}
    row = dict(
        zip(
            pool.FIELDS.split(","),
            ["2024-01-02", CODE, "10", "11", "9", "10", "10", "100", "1000", "3", "1", "0"],
            strict=True,
        )
    )
    adjusted = {**row, "adjustflag": "1", "open": "20", "high": "22", "low": "18", "close": "20"}
    raw = record(contract["start"], contract["end"], rows=[row])
    hfq = record(contract["start"], contract["end"], "1", [adjusted])
    materialized = pool.build_daily(contract, security, raw, hfq)
    return contract, security, {row["date"]: row}, {adjusted["date"]: adjusted}, materialized


def test_independent_checks_accept_bound_history_and_null_post_delisting_row():
    contract, security, raw, hfq, rows = daily_fixture()
    result = diagnostic.verify_daily_rows(rows, raw, hfq, security, contract)
    assert result["rows_checked"] == 2 and result["post_outdate_rows"] == 1
    assert rows[-1]["open"] is None and rows[-1]["candidate"] is False


@pytest.mark.parametrize("mutation", ["filled_price", "candidate", "authority"])
def test_independent_checks_reject_post_delisting_fill_or_authority(tmp_path, mutation):
    contract, security, raw, hfq, original = daily_fixture()
    rows = copy.deepcopy(original)
    if mutation == "filled_price":
        rows[-1]["open"] = 10.0
    elif mutation == "candidate":
        rows[-1]["candidate"] = True
    else:
        rows[-1]["execution_admitted"] = True
    with pytest.raises(ValueError):
        diagnostic.verify_daily_rows(rows, raw, hfq, security, contract)
