from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow.parquet as pq
import pytest

from qtrade.research import dynamic_pool as pool
from qtrade.research import unified_daily_data as daily
from qtrade.research.research_dataset_acceptance import audit_dataset
from scripts import extend_dynamic_pool as command
from scripts.collect_dynamic_pool import capture_partitioned

BASE_DAYS = ["2025-12-30", "2025-12-31", "2026-10-28", "2026-10-29"]
NEW_DAYS = [*BASE_DAYS, "2026-10-30", "2026-11-02"]
STOCK = "sh.600000"
ADDED = "sz.000001"
ETF = "sh.510300"


def reference(rows: list[dict], request: dict | None = None) -> dict:
    clock = datetime.now(UTC).isoformat()
    return {"rows": rows, "request": request or {}, "query_started_at": clock,
            "observed_at": clock, "system_available_at": clock, "historical_available_at": None,
            "historical_pit_certified": False, "sdk_error_code": "0", "body_complete": True,
            "transport_diagnostics": ""}


def calendar(end: str, sessions: list[str]) -> dict:
    start = BASE_DAYS[0]
    days = [(date.fromisoformat(start) + timedelta(days=i)).isoformat()
            for i in range((date.fromisoformat(end) - date.fromisoformat(start)).days + 1)]
    return reference([{"calendar_date": day, "is_trading_day": str(int(day in sessions))}
                      for day in days], {"start_date": start, "end_date": end})


def master(codes: list[str]) -> dict:
    return reference([{"code": code, "type": "2" if code == ETF else "1",
                       "ipoDate": "1999-11-10", "outDate": "", "status": "1"}
                      for code in codes])


def price_rows(code: str, flag: str, days: list[str], *, revised: bool = False) -> list[dict]:
    scale = 2 if flag == "1" else 1
    if revised and flag == "1":
        scale *= 2
    return [{"date": day, "code": code, "open": str(10 * scale),
             "high": str(10.5 * scale), "low": str(9.5 * scale), "close": str(10 * scale),
             "preclose": str(10 * scale), "volume": "10000", "amount": "100000",
             "adjustflag": flag, "tradestatus": "1", "isST": "0"} for day in days]


class Result:
    fields = pool.FIELDS.split(",")
    error_code = "0"
    per_page_count = "1000"
    data: list = []

    def __init__(self, records: list[dict]):
        self.values = iter(records)

    def next(self) -> bool:
        self.current = next(self.values, None)
        return self.current is not None

    def get_row_data(self) -> list[str]:
        return [self.current[field] for field in self.fields]


def vendor(days: list[str], *, revised: bool = False, fail: str | None = None) -> Any:
    calls = []

    def query(**request: str) -> Result:
        calls.append(request)
        if request["code"] == fail:
            raise RuntimeError("network token=private-value")
        rows = price_rows(request["code"], request["adjustflag"], days, revised=revised)
        return Result([row for row in rows
                       if request["start_date"] <= row["date"] <= request["end_date"]])

    return SimpleNamespace(query_history_k_data_plus=query, calls=calls)


@pytest.fixture
def case(tmp_path: Path) -> dict:
    base, output = tmp_path / "base", tmp_path / "successor"
    base.mkdir()
    pool.write_json(base / "master.json", master([STOCK, ETF]))
    pool.write_json(base / "calendar.json", calendar(BASE_DAYS[-1], BASE_DAYS))
    contract = pool.build_contract(
        master_sha256=pool.file_hash(base / "master.json"),
        calendar_sha256=pool.file_hash(base / "calendar.json"), instruments=[STOCK],
        sessions=BASE_DAYS, start=BASE_DAYS[0], end=BASE_DAYS[-1], feature_lookback_sessions=60,
    )
    pool.write_json(base / "contract.json", contract)
    pool.write_json(base / "universe.json", {"instruments": [STOCK]})
    source = vendor(BASE_DAYS)
    for code in (STOCK, ETF):
        for kind, flag in daily.KINDS:
            record = capture_partitioned(source, {
                "code": code, "fields": pool.FIELDS, "start_date": BASE_DAYS[0],
                "end_date": BASE_DAYS[-1], "frequency": "d", "adjustflag": flag,
            }, root=base, basis=kind)
            pool.write_json(base / "raw" / code / f"{kind}.json", record)
    pool.materialize_symbol(base, STOCK)
    pool.materialize_benchmark(base)
    pool.seal_manifest(base)
    audit_dataset(base, minimum_instruments=1)
    legacy = tmp_path / "legacy.json"
    pool.write_json(legacy, {"securities": [
        {"symbol": "600000", "exchange": "SSE", "security_type": "STOCK", "in_target": True},
        {"symbol": "000001", "exchange": "SZSE", "security_type": "STOCK", "in_target": True},
        {"symbol": "510300", "exchange": "SSE", "security_type": "ETF", "in_target": True},
        {"symbol": "159915", "exchange": "SZSE", "security_type": "ETF", "in_target": True},
        {"symbol": "600002", "exchange": "SSE", "security_type": "STOCK", "in_target": False,
         "legacy_sources": ["old-observer"]},
    ]})
    return {"base_root": base, "output_root": output, "legacy_catalogue_path": legacy,
            "master_record": master([STOCK, ADDED, ETF]),
            "calendar_record": calendar(NEW_DAYS[-1], NEW_DAYS), "end": NEW_DAYS[-1],
            "base_manifest_sha256": pool.file_hash(base / "manifest.json"),
            "base_acceptance_sha256": pool.file_hash(base / "quality-acceptance.json")}


def test_union_uses_only_target_stocks_and_etfs_are_separate(case: dict) -> None:
    plan = daily.initialize_extension(**case)
    root = case["output_root"]
    assert daily.validate_extension_membership(root) == [STOCK, ADDED]
    assert plan["new_sessions"] == ["2026-10-30", "2026-11-02"]
    assert plan["catalog"]["overlap_count"] == 1
    assert plan["catalog"]["legacy_inactive_count"] == 1
    assert plan["catalog"]["legacy_prices_imported"] is False
    assert plan["catalog"]["market_instruments"] == [
        {"instrument": ETF, "coverage": "PLANNED_DAILY_BENCHMARK"},
        {"instrument": "sz.159915", "coverage": "CATALOGUED_NOT_PLANNED"},
    ]
    contract = pool.read_json(root / "contract.json")
    assert contract["segments"] == pool.read_json(case["base_root"] / "contract.json")["segments"]
    assert contract["historical_available_at"] is None
    assert contract["live_trading_enabled"] is False


def test_membership_auditor_reopens_external_inputs(case: dict) -> None:
    daily.initialize_extension(**case)
    source = case["legacy_catalogue_path"]
    original = source.read_bytes()
    source.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="LEGACY_SOURCE_CHANGED"):
        daily.validate_extension_membership(case["output_root"])


@pytest.mark.parametrize("change", ["missing_calendar_day", "calendar_revision", "missing_master",
                                   "future_clock", "invented_pit", "unaccepted_base"])
def test_initialization_rejects_incomplete_or_false_references(case: dict, change: str) -> None:
    if change == "missing_calendar_day":
        case["calendar_record"]["rows"].pop(1)
    elif change == "calendar_revision":
        case["calendar_record"]["rows"][0]["is_trading_day"] = "0"
    elif change == "missing_master":
        case["master_record"]["rows"].pop(1)
    elif change == "future_clock":
        case["master_record"]["observed_at"] = "2099-01-01T00:00:00+00:00"
    elif change == "invented_pit":
        case["master_record"]["historical_available_at"] = "2020-01-01T00:00:00+00:00"
    else:
        case["base_acceptance_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        daily.initialize_extension(**case)
    assert not case["output_root"].exists()


def test_reuses_exact_prior_year_and_refetches_terminal_year_pair(case: dict) -> None:
    before = {p: pool.file_hash(p) for p in case["base_root"].rglob("*") if p.is_file()}
    daily.initialize_extension(**case)
    source, root = vendor(NEW_DAYS), case["output_root"]
    receipt = daily.extend_symbol(root, STOCK, capture_partitioned=capture_partitioned,
                                   vendor=source)
    assert receipt["state"] == "SUCCEEDED", receipt
    assert receipt["source_policy"] == "VERIFIED_ANNUAL_REUSE"
    assert len(source.calls) == 2
    assert {call["start_date"] for call in source.calls} == {"2026-01-01"}
    for kind, _ in daily.KINDS:
        old = case["base_root"] / "fragments" / STOCK / kind / "2025.json"
        new = root / "fragments" / STOCK / kind / "2025.json"
        assert old.read_bytes() == new.read_bytes()
    assert all(pool.file_hash(path) == old_hash for path, old_hash in before.items())
    rows = pq.read_table(root / "daily" / f"{STOCK}.parquet").to_pylist()
    assert [row["date"] for row in rows] == NEW_DAYS
    assert rows[-1]["historical_pit_certified"] is False
    assert rows[-1]["train_eligible"] is False
    assert rows[-1]["label"] is None


def test_changed_hfq_anchor_forces_full_pair_without_rescaling(case: dict) -> None:
    daily.initialize_extension(**case)
    source, root = vendor(NEW_DAYS, revised=True), case["output_root"]
    receipt = daily.extend_symbol(root, STOCK, capture_partitioned=capture_partitioned,
                                   vendor=source)
    assert receipt["state"] == "SUCCEEDED", receipt
    assert receipt["source_policy"] == "FULL_HISTORY_PAIR"
    assert not receipt["overlap_exact"] and receipt["reused_fragments"] == []
    assert len(source.calls) == 6  # terminal-year pair, then both complete annual histories
    assert pool.read_json(root / "raw" / STOCK / "hfq.json")["rows"][0]["close"] == "40"
    old_hfq = pool.read_json(case["base_root"] / "raw" / STOCK / "hfq.json")
    assert old_hfq["rows"][0]["close"] == "20"


def test_legacy_only_symbol_has_no_unverified_history_reuse(case: dict) -> None:
    daily.initialize_extension(**case)
    source, root = vendor(NEW_DAYS), case["output_root"]
    receipt = daily.extend_symbol(root, ADDED, capture_partitioned=capture_partitioned,
                                   vendor=source)
    assert receipt["state"] == "SUCCEEDED", receipt
    assert receipt["source_policy"] == "FULL_HISTORY_PAIR" and len(source.calls) == 4


def test_failure_is_explicit_bounded_and_cannot_seal(case: dict) -> None:
    daily.initialize_extension(**case)
    source, root = vendor(NEW_DAYS, fail=STOCK), case["output_root"]
    receipt = daily.extend_symbol(root, STOCK, capture_partitioned=capture_partitioned,
                                   vendor=source)
    assert receipt["state"] == "FAILED" and receipt["error_type"] == "RuntimeError"
    assert "private-value" not in str(receipt)
    assert not (root / "raw" / STOCK / "raw.json").exists()
    with pytest.raises(ValueError, match="ATTEMPTS_EXHAUSTED"):
        daily.extend_symbol(root, STOCK, capture_partitioned=capture_partitioned, vendor=source)
    assert len(source.calls) == 1
    with pytest.raises(ValueError, match="INCOMPLETE_CANNOT_SEAL"):
        daily.seal_extension(root)
    assert not (root / "manifest.json").exists()


def test_finite_batch_seals_but_never_advances_current(case: dict) -> None:
    daily.initialize_extension(**case)
    root, source = case["output_root"], vendor(NEW_DAYS)
    first = command.collect_extension_batch(root, source, batch_size=1)
    assert first["progress"]["completed"] == 1 and first["status"] == "IN_PROGRESS"
    result = command.collect_extension_batch(root, source, batch_size=2)
    assert result["status"] == "READY_FOR_SEAL" and result["progress"]["total"] == 3
    sealed = daily.seal_extension(root)
    assert sealed["status"] == "READY_FOR_AUDIT"
    assert not sealed["formal_experiments_allowed"]
    assert not (root.parent / "public" / "current.json").exists()
    with pytest.raises(ValueError, match="SEALED_ROOT_IMMUTABLE"):
        daily.extend_symbol(root, STOCK, capture_partitioned=capture_partitioned, vendor=source)


def test_existing_old_auditor_still_rejects_union_by_default(case: dict) -> None:
    daily.initialize_extension(**case)
    root = case["output_root"]
    command.collect_extension_batch(root, vendor(NEW_DAYS), batch_size=3)
    daily.seal_extension(root)
    with pytest.raises(ValueError, match="UNIFIED_EXTENSION_EXPLICIT_AUDIT_REQUIRED"):
        audit_dataset(root, minimum_instruments=1)
    acceptance = audit_dataset(root, minimum_instruments=1, allow_unified_extension=True)
    assert acceptance["state"] == "PASSED" and acceptance["actual_covered_instruments"] == 2


def test_live_env_cannot_initialize(case: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_MUST_REMAIN_FALSE"):
        daily.initialize_extension(**case)


def test_partial_symbol_commit_is_quarantined_and_retry_is_bounded(
    case: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    daily.initialize_extension(**case)
    root, source = case["output_root"], vendor(NEW_DAYS)
    done = daily.extend_symbol(root, STOCK, capture_partitioned=capture_partitioned,
                                vendor=source, maximum_attempts=3)
    assert done["state"] == "SUCCEEDED"
    finished_bytes = (root / "daily" / f"{STOCK}.parquet").read_bytes()
    original = pool.materialize_symbol

    def crash_after_parquet(dataset: Path, code: str) -> dict:
        original(dataset, code)
        raise SystemExit("simulated abrupt process exit")

    monkeypatch.setattr(pool, "materialize_symbol", crash_after_parquet)
    with pytest.raises(SystemExit):
        daily.extend_symbol(root, ADDED, capture_partitioned=capture_partitioned,
                            vendor=source, maximum_attempts=3)
    assert (root / "daily" / f"{ADDED}.parquet").exists()
    monkeypatch.setattr(pool, "materialize_symbol", original)
    repaired = daily.extend_symbol(root, ADDED, capture_partitioned=capture_partitioned,
                                    vendor=source, maximum_attempts=3)
    assert repaired["state"] == "SUCCEEDED" and repaired["attempt"] == 2
    uncertain = pool.read_json(root / "symbol-attempts" / ADDED / "001.json")
    assert uncertain["state"] == "UNCERTAIN"
    recovered = root / "recovery" / ADDED / "001"
    assert (recovered / "raw" / "raw.json").exists()
    assert (recovered / "fragments" / "raw" / "2025.json").exists()
    assert (recovered / "daily.parquet").exists()
    assert (root / "daily" / f"{STOCK}.parquet").read_bytes() == finished_bytes
    count = len(source.calls)
    assert daily.extend_symbol(root, ADDED, capture_partitioned=capture_partitioned,
                               vendor=source, maximum_attempts=3) == repaired
    assert len(source.calls) == count


def test_failed_materialization_is_retained_and_new_attempt_can_finish(
    case: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    daily.initialize_extension(**case)
    root, source = case["output_root"], vendor(NEW_DAYS)
    original = pool.materialize_symbol
    monkeypatch.setattr(pool, "materialize_symbol", lambda *_: (_ for _ in ()).throw(
        ValueError("SIMULATED_MATERIALIZE_FAILURE")))
    failed = daily.extend_symbol(root, STOCK, capture_partitioned=capture_partitioned,
                                  vendor=source, maximum_attempts=2)
    assert failed["state"] == "FAILED" and failed["recovery_paths"]
    assert not (root / "raw" / STOCK).exists()
    monkeypatch.setattr(pool, "materialize_symbol", original)
    retried = daily.extend_symbol(root, STOCK, capture_partitioned=capture_partitioned,
                                   vendor=source, maximum_attempts=2)
    assert retried["state"] == "SUCCEEDED" and retried["attempt"] == 2


def test_batch_stops_after_poisoned_vendor_socket(case: dict) -> None:
    daily.initialize_extension(**case)
    root, source = case["output_root"], vendor(NEW_DAYS, fail=ETF)
    result = command.collect_extension_batch(root, source, batch_size=3, maximum_attempts=3)
    assert len(source.calls) == 1 and len(result["batch_attempts"]) == 1
    assert result["batch_attempts"][0]["state"] == "FAILED"
    assert result["status"] == "IN_PROGRESS"


def test_reference_full_terminal_page_remains_failed_evidence(tmp_path: Path) -> None:
    response = Result([])
    response.data = [None] * 1000
    source = SimpleNamespace(query_stock_basic=lambda: response)
    with pytest.raises(ValueError, match="REFERENCE_NOT_COMPLETE"):
        command.capture_reference(source, operation="query_stock_basic", request={},
                                  evidence_root=tmp_path)
    evidence = pool.read_json(tmp_path / "query_stock_basic.json")
    assert evidence["body_complete"] is False and evidence["sdk_terminal_page_rows"] == 1000
