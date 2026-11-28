from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qtrade.research import dynamic_pool as pool
from qtrade.research import research_dataset_acceptance as quality


def _fixture(root: Path) -> tuple[dict, list[dict]]:
    days = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(70)]
    observed = datetime.now(UTC).isoformat()
    basic = {"code": "sh.600000", "type": "1", "ipoDate": "1999-11-10", "outDate": ""}
    master = {"observed_at": observed, "historical_available_at": None, "rows": [basic]}
    calendar = {
        "observed_at": observed,
        "historical_available_at": None,
        "rows": [{"calendar_date": day, "is_trading_day": "1"} for day in days],
    }
    root.mkdir()
    pool.write_json(root / "master.json", master)
    pool.write_json(root / "calendar.json", calendar)
    contract = pool.build_contract(
        master_sha256=pool.file_hash(root / "master.json"),
        calendar_sha256=pool.file_hash(root / "calendar.json"),
        instruments=[basic["code"]],
        sessions=days,
        start=days[0],
        end=days[-1],
    )
    pool.write_json(root / "contract.json", contract)
    pool.write_json(root / "universe.json", {"instruments": [basic["code"]]})
    source_rows = [
        {
            "date": day,
            "code": basic["code"],
            "open": "10",
            "high": "10.1",
            "low": "9.9",
            "close": "10",
            "preclose": "10",
            "volume": "100000",
            "amount": "1000000",
            "tradestatus": "1",
            "isST": "0",
        }
        for day in days
    ]
    for kind, flag in (("raw", "3"), ("hfq", "1")):
        document = {
            "observed_at": observed,
            "query_started_at": observed,
            "historical_available_at": None,
            "historical_pit_certified": False,
            "sdk_error_code": "0",
            "body_complete": True,
            "request": {
                "code": basic["code"],
                "fields": pool.FIELDS,
                "start_date": days[0],
                "end_date": days[-1],
                "frequency": "d",
                "adjustflag": flag,
            },
            "rows": [{**row, "adjustflag": flag} for row in source_rows],
        }
        fragment = {
            **document,
            "sdk_terminal_page_rows": len(source_rows),
            "sdk_page_size": 1000,
            "transport_diagnostics": "",
        }
        path = root / "fragments" / basic["code"] / kind / "2024.json"
        pool.write_json(path, fragment)
        document.update(
            {
                "assembly": "CONCATENATE_ALL_REQUESTED_ANNUAL_FRAGMENTS_NO_PRICE_FILL",
                "fragments": [
                    {
                        "path": path.relative_to(root).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": pool.file_hash(path),
                        "start": days[0],
                        "end": days[-1],
                        "observed_at": observed,
                        "body_complete": True,
                    }
                ],
            }
        )
        pool.write_json(root / "raw" / basic["code"] / f"{kind}.json", document)
    pool.materialize_symbol(root, basic["code"])
    pool.seal_manifest(root)
    rows = pq.read_table(root / "daily/sh.600000.parquet").to_pylist()
    return contract, rows


def _add_benchmark(root: Path) -> None:
    for kind in ("raw", "hfq"):
        original = root / "raw/sh.600000" / (kind + ".json")
        source = json.loads(original.read_bytes())
        source["request"]["code"] = "sh.510300"
        for row in source["rows"]:
            row["code"] = "sh.510300"
            row["isST"] = "1"  # Vendor ETF field is inapplicable, not an equity ST filter.
        fragment = json.loads((root / source["fragments"][0]["path"]).read_bytes())
        fragment["request"] = source["request"]
        fragment["rows"] = source["rows"]
        path = root / "fragments/sh.510300" / kind / "2024.json"
        pool.write_json(path, fragment)
        source["fragments"][0].update(path=path.relative_to(root).as_posix(),
                                      bytes=path.stat().st_size, sha256=pool.file_hash(path))
        pool.write_json(root / "raw/sh.510300" / (kind + ".json"), source)
    pool.materialize_benchmark(root)
    (root / "manifest.json").unlink()
    pool.seal_manifest(root)


def test_independent_etf_reconstruction_is_separate_from_stock_count(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _fixture(root)
    _add_benchmark(root)
    result = quality.audit_dataset(root, wiring_only=True)
    assert result["instrument_count"] == result["actual_covered_instruments"] == 1
    assert result["market_benchmark"]["state"] == "SOURCE_RECONSTRUCTION_PASSED"
    assert result["market_benchmark"]["valid_adjusted_rows"] == 70


def test_resealed_benchmark_price_cannot_bypass_independent_acceptance(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _fixture(root)
    _add_benchmark(root)
    path = root / "benchmark/sh.510300.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[65]["hfq_open"] += 1
    pq.write_table(pa.Table.from_pylist(rows), path)
    (root / "manifest.json").unlink()
    pool.seal_manifest(root)
    with pytest.raises(ValueError, match="ADJUSTED_PRICE_WAS_CHANGED_OR_FILLED"):
        quality.audit_dataset(root, wiring_only=True)


@pytest.mark.parametrize("field,value", [("tradestatus", "0"), ("is_st", "1")])
def test_daily_status_cannot_be_invented_to_allow_carried_marks(
    tmp_path: Path, field: str, value: str,
) -> None:
    root = tmp_path / "dataset"
    _, rows = _fixture(root)
    rows[65][field] = value
    _replace_daily_and_reseal(root, rows)
    with pytest.raises(ValueError, match="SOURCE_STATUS_WAS_CHANGED_OR_INVENTED"):
        quality.audit_dataset(root, wiring_only=True)


def _replace_daily_and_reseal(root: Path, rows: list[dict]) -> None:
    pq.write_table(
        pa.Table.from_pylist(rows, schema=pool.parquet_schema()), root / "daily/sh.600000.parquet"
    )
    (root / "manifest.json").unlink()
    pool.seal_manifest(root)


def _prewindow_listing_fixture(root: Path, days_before_start: int) -> list[dict]:
    """Rebuild software fixture metadata; never adapt actual market evidence."""
    contract, _ = _fixture(root)
    master = pool.read_json(root / "master.json")
    master["rows"][0]["ipoDate"] = (
        date.fromisoformat(contract["sessions"][0]) - timedelta(days=days_before_start)
    ).isoformat()
    pool.write_json(root / "master.json", master, immutable=False)
    contract["master_sha256"] = pool.file_hash(root / "master.json")
    contract["dataset_id"] = pool.digest(
        {key: value for key, value in contract.items() if key != "dataset_id"}
    )
    pool.write_json(root / "contract.json", contract, immutable=False)
    (root / "daily/sh.600000.parquet").unlink()
    pool.materialize_symbol(root, "sh.600000")
    (root / "manifest.json").unlink()
    pool.seal_manifest(root)
    return pq.read_table(root / "daily/sh.600000.parquet").to_pylist()


@pytest.mark.parametrize("days_before_start", [1, 7, 29, 30, 31, 365])
def test_prewindow_listing_uses_conservative_calendar_age_boundary(
    tmp_path: Path, days_before_start: int,
) -> None:
    root = tmp_path / "dataset"
    rows = _prewindow_listing_fixture(root, days_before_start)
    if days_before_start < 30:
        assert all(row["limit_up"] is None and row["limit_down"] is None for row in rows[:5])
        assert all("IPO_FIRST_FIVE_SESSIONS_UNMODELED" in row["exclusion_reasons"]
                   and not row["buy_eligible"] and not row["sell_eligible"] for row in rows[:5])
    else:
        assert rows[0]["limit_up"] == 11 and rows[0]["limit_down"] == 9
    assert rows[5]["limit_up"] == 11 and rows[5]["limit_down"] == 9
    value = quality.audit_dataset(root, wiring_only=True)
    assert value["state"] == "WIRING_ONLY" and not value["formal_experiments_allowed"]


@pytest.mark.parametrize("changed_day", [0, 4, 5, 65])
def test_prewindow_listing_still_rejects_invented_or_wrong_limits(
    tmp_path: Path, changed_day: int,
) -> None:
    root = tmp_path / "dataset"
    rows = _prewindow_listing_fixture(root, days_before_start=7)
    rows[changed_day]["limit_up"] = 11 if changed_day < 5 else 12
    rows[changed_day]["limit_down"] = 9
    _replace_daily_and_reseal(root, rows)
    with pytest.raises(ValueError, match="HISTORICAL_PRICE_LIMIT_RULE_DRIFT"):
        quality.audit_dataset(root, wiring_only=True)


def test_small_wiring_acceptance_cannot_authorize_formal_pool(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _fixture(root)
    value = quality.audit_dataset(root, wiring_only=True)
    assert value["state"] == "WIRING_ONLY"
    assert value["actual_covered_instruments"] == 1
    assert value["formal_experiments_allowed"] is False
    assert value["daily_counts"][-1]["score_eligible"] == 1
    assert value["daily_counts"][-1]["train_eligible"] == 0
    with pytest.raises(ValueError, match="FORMAL_DATASET_NOT_ACCEPTED"):
        quality.require_acceptance(root, value["acceptance_sha256"], value["contract_sha256"])


def test_resealed_early_feature_cannot_pass_temporal_audit(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _, rows = _fixture(root)
    rows[59]["feature_valid"] = True
    _replace_daily_and_reseal(root, rows)
    with pytest.raises(ValueError, match="FEATURE_HISTORY_LOOKAHEAD_OR_INSUFFICIENT"):
        quality.audit_dataset(root, wiring_only=True)


def test_resealed_filled_price_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _, rows = _fixture(root)
    rows[65]["close"] = 10.5
    _replace_daily_and_reseal(root, rows)
    with pytest.raises(ValueError, match="RAW_PRICE_OR_VOLUME_WAS_CHANGED_OR_FILLED"):
        quality.audit_dataset(root, wiring_only=True)


@pytest.mark.parametrize("field", ["open", "high", "low", "close"])
def test_resealed_adjusted_ohlc_cannot_differ_from_hfq_source(tmp_path: Path, field: str) -> None:
    root = tmp_path / "dataset"
    _, rows = _fixture(root)
    rows[65]["hfq_" + field] += 0.1
    _replace_daily_and_reseal(root, rows)
    with pytest.raises(ValueError, match="ADJUSTED_PRICE_WAS_CHANGED_OR_FILLED"):
        quality.audit_dataset(root, wiring_only=True)


@pytest.mark.parametrize("field", ["hfq_open", "factor", "close"])
def test_invalid_prices_must_remain_null(field: str) -> None:
    row = {"raw_valid": False, "adjustment_valid": False, field: 1.0}
    with pytest.raises(ValueError, match="WAS_CHANGED_OR_FILLED|FACTOR_WAS_FILLED"):
        quality._materialized_prices(row, None, None)


def test_score_day_does_not_require_future_label(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _, rows = _fixture(root)
    assert rows[-1]["score_eligible"] is True
    assert rows[-1]["label_eligible"] is False
    rows[-1]["score_eligible"] = False
    _replace_daily_and_reseal(root, rows)
    with pytest.raises(ValueError, match="SCORE_MASK_USES_FUTURE_LABEL_OR_STATUS"):
        quality.audit_dataset(root, wiring_only=True)


def test_resealed_cross_boundary_train_label_rejected(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _, rows = _fixture(root)
    rows[-1]["train_eligible"] = True
    _replace_daily_and_reseal(root, rows)
    with pytest.raises(ValueError, match="TRAIN_PURGE_OR_ELIGIBILITY_DRIFT"):
        quality.audit_dataset(root, wiring_only=True)


def test_changed_physical_data_after_acceptance_cannot_execute(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _fixture(root)
    value = quality.audit_dataset(root, minimum_instruments=1)
    with (root / "raw/sh.600000/raw.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="DATASET_PHYSICAL_FILE_MISMATCH"):
        quality.require_acceptance(root, value["acceptance_sha256"], value["contract_sha256"])


def test_contract_pin_is_physical_not_parsed_json(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _fixture(root)
    value = quality.audit_dataset(root, wiring_only=True)
    contract_path = root / "contract.json"
    body = json.loads(contract_path.read_bytes())
    contract_path.write_text(json.dumps(body, indent=4), encoding="utf-8")
    with pytest.raises(ValueError, match="ACCEPTANCE_CONTRACT_PHYSICAL_PIN_MISMATCH"):
        quality.verify_acceptance(root, value["acceptance_sha256"], value["contract_sha256"])


def test_success_code_with_unfinished_page_cannot_pass(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _fixture(root)
    fragment_path = root / "fragments/sh.600000/raw/2024.json"
    fragment = json.loads(fragment_path.read_bytes())
    fragment["sdk_terminal_page_rows"] = fragment["sdk_page_size"]
    fragment_path.write_text(json.dumps(fragment), encoding="utf-8")
    source_path = root / "raw/sh.600000/raw.json"
    source = json.loads(source_path.read_bytes())
    source["fragments"][0].update(
        bytes=fragment_path.stat().st_size, sha256=pool.file_hash(fragment_path)
    )
    source_path.write_text(json.dumps(source), encoding="utf-8")
    (root / "manifest.json").unlink()
    pool.seal_manifest(root)
    with pytest.raises(ValueError, match="SOURCE_FRAGMENT_TRANSPORT_INCOMPLETE"):
        quality.audit_dataset(root, wiring_only=True)


def test_later_intraday_touch_cannot_block_valid_open(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _, rows = _fixture(root)
    rows[65]["buy_eligible"] = False
    rows[65]["exclusion_reasons"].append("LIMIT_UP_TOUCHED_CONSERVATIVE_BUY_BLOCK")
    _replace_daily_and_reseal(root, rows)
    with pytest.raises(
        ValueError, match="OPEN_EXECUTION_USES_FUTURE_INTRADAY_PRICES_OR_WRONG_RULE"
    ):
        quality.audit_dataset(root, wiring_only=True)
