"""Offline source, scope and immutable-cache checks for the personal data entry."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_unified_daily_data import Result, price_rows, vendor

from qtrade.research import dynamic_pool as pool
from qtrade.research import research_dataset_acceptance as acceptance
from qtrade.research import unified_daily_data as daily
from scripts import sync_personal_daily_data as sync
from scripts.collect_dynamic_pool import capture_partitioned

STOCK = "sh.600000"
BASE_DAYS = [(date(2026, 8, 3) + timedelta(days=offset)).isoformat()
             for offset in range((date(2026, 11, 9) - date(2026, 8, 3)).days + 1)
             if (date(2026, 8, 3) + timedelta(days=offset)).weekday() < 5]
ADDED_DAYS = ["2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13"]
ALL_DAYS = [*BASE_DAYS, *ADDED_DAYS]


@pytest.mark.parametrize(("code", "expected"), [
    ("sh.600000", True), ("sh.601000", True), ("sh.603000", True), ("sh.605000", True),
    ("sz.000001", True), ("sz.001001", True), ("sz.002001", True), ("sz.003001", True),
    ("sz.300001", False), ("sh.688001", False), ("sh.510300", False),
    ("sh.000001", False), ("sz.600000", False), ("sh.000002", False),
    ("sh.602000", False), ("sh.604000", False), ("sh.606000", False),
    ("sz.004000", False), ("sz.009000", False),
])
def test_mainboard_uses_exchange_and_board(code: str, expected: bool) -> None:
    assert sync.mainboard(code) is expected


def complete_reference() -> dict:
    clock = datetime.now(UTC).isoformat()
    return {
        "source": "BaoStock query_trade_dates", "request": {"end_date": "2026-11-13"},
        "query_started_at": clock, "observed_at": clock, "system_available_at": clock,
        "historical_available_at": None, "historical_pit_certified": False,
        "sdk_error_code": "0", "body_complete": True, "transport_diagnostics": "",
        "sdk_terminal_page_rows": 4, "sdk_page_size": 200,
    }


@pytest.mark.parametrize("change", ["full_page", "diagnostics", "error", "pit", "wrong_source"])
def test_reference_transport_rejections(change: str) -> None:
    record = complete_reference()
    if change == "full_page":
        record["sdk_terminal_page_rows"] = 200
    elif change == "diagnostics":
        record["transport_diagnostics"] = "timeout"
    elif change == "error":
        record["sdk_error_code"] = "1"
    elif change == "pit":
        record["historical_available_at"] = record["observed_at"]
    else:
        record["source"] = "BaoStock query_all_stock"
    with pytest.raises(ValueError):
        sync.reference_complete(record, "query_trade_dates", {"end_date": "2026-11-13"})


@pytest.fixture
def cache_root(tmp_path: Path) -> Path:
    base, root = tmp_path / "base", tmp_path / "personal"
    for folder in (base, root):
        pool.write_json(folder / "contract.json", {"dataset_id": str(folder)})
    pool.write_json(base / "manifest.json", {"files": {"raw/example": {"sha256": "a" * 64}}})
    pool.write_json(root / "master.json", {"rows": [{"code": "sh.600000"}]})
    pool.write_json(root / "extension-plan.json", {
        "base_root": str(base), "base_pins": {
            name: daily.pin(base / name) for name in ("contract.json", "manifest.json")
        },
    })
    return root


def test_metadata_cache_returns_original_values_and_restores_reader(cache_root: Path) -> None:
    path = cache_root.parent / "base" / "manifest.json"
    original = pool.read_json
    expected = original(path)
    with sync.metadata_cache(cache_root) as statistics:
        assert pool.read_json(path) == expected
        assert pool.read_json(path) == expected
        assert statistics["hits"] == 2
        assert pool.read_json(cache_root / "extension-plan.json")["base_root"] == str(path.parent)
    assert pool.read_json is original


@pytest.mark.parametrize("change", ["source", "object"])
def test_metadata_cache_rejects_tampering(cache_root: Path, change: str) -> None:
    path = cache_root.parent / "base" / "manifest.json"
    original = pool.read_json
    with pytest.raises(ValueError, match="CACHE_.*_CHANGED"), sync.metadata_cache(cache_root):
        if change == "source":
            path.write_bytes(path.read_bytes() + b" ")
            pool.read_json(path)
        else:
            pool.read_json(path)["files"].clear()
    assert pool.read_json is original


def test_live_flag_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_MUST_REMAIN_FALSE"):
        sync.data_only()


def calendar_record(end: str, sessions: list[str]) -> dict:
    record = complete_reference()
    record["request"] = {"start_date": BASE_DAYS[0], "end_date": end}
    start = date.fromisoformat(BASE_DAYS[0])
    days = [(start + timedelta(days=offset)).isoformat()
            for offset in range((date.fromisoformat(end) - start).days + 1)]
    record["rows"] = [{"calendar_date": day, "is_trading_day": str(int(day in sessions))}
                      for day in days]
    record["sdk_terminal_page_rows"] = len(days)
    return record


@pytest.fixture
def snapshot_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    base = tmp_path / "accepted-base"
    fragments, basic_rows = [], []
    for code in (STOCK, sync.BENCHMARK):
        record = complete_reference()
        record.update(source="BaoStock query_stock_basic", request={"code": code},
                      sdk_terminal_page_rows=1, rows=[{
                          "code": code, "code_name": "synthetic", "ipoDate": "1999-11-10",
                          "outDate": "", "type": "2" if code == sync.BENCHMARK else "1",
                          "status": "1",
                      }])
        name = f"metadata/stock-basic/{code}.json"
        pool.write_json(base / name, record)
        fragments.append({"code": code, "path": name, **daily.pin(base / name)})
        basic_rows.extend(record["rows"])
    master = complete_reference()
    master.update(source="BaoStock complete exact-code security queries", request={},
                  rows=basic_rows, fragments=fragments,
                  assembly="ALL_EXPLICIT_UNIFIED_MEMBERS_COMPLETE_INDIVIDUAL_RESPONSES")
    pool.write_json(base / "master.json", master)
    pool.write_json(base / "calendar.json", calendar_record(BASE_DAYS[-1], BASE_DAYS))
    contract = pool.build_contract(
        master_sha256=pool.file_hash(base / "master.json"),
        calendar_sha256=pool.file_hash(base / "calendar.json"), instruments=[STOCK],
        sessions=BASE_DAYS, start=BASE_DAYS[0], end=BASE_DAYS[-1],
        feature_lookback_sessions=60,
    )
    pool.write_json(base / "contract.json", contract)
    pool.write_json(base / "universe.json", {"instruments": [STOCK]})
    source = vendor(BASE_DAYS)
    for code in (STOCK, sync.BENCHMARK):
        for kind, flag in daily.KINDS:
            record = capture_partitioned(source, {
                "code": code, "fields": pool.FIELDS, "start_date": BASE_DAYS[0],
                "end_date": BASE_DAYS[-1], "frequency": "d", "adjustflag": flag,
            }, root=base, basis=kind)
            pool.write_json(base / "raw" / code / f"{kind}.json", record)
    pool.materialize_symbol(base, STOCK)
    pool.materialize_benchmark(base)
    pool.seal_manifest(base)
    assert acceptance.audit_dataset(base, minimum_instruments=1)["state"] == "PASSED"
    legacy = tmp_path / "legacy.json"
    pool.write_json(legacy, {"securities": [
        {"symbol": "600000", "exchange": "SSE", "security_type": "STOCK", "in_target": True},
        {"symbol": "510300", "exchange": "SSE", "security_type": "ETF", "in_target": True},
    ]})
    calendar = tmp_path / "observations" / "query_trade_dates.json"
    pool.write_json(calendar, calendar_record(ADDED_DAYS[-1], ALL_DAYS))
    return {"root": tmp_path / "personal", "base_root": base, "legacy_catalogue": legacy,
            "base_manifest_sha256": pool.file_hash(base / "manifest.json"),
            "base_acceptance_sha256": pool.file_hash(base / "quality-acceptance.json"),
            "master_record": base / "master.json", "calendar_record": calendar,
            "calendar_sha256": pool.file_hash(calendar), "end": ADDED_DAYS[-1],
            "attempt_id": "offline-init"}


def tree_pins(root: Path) -> dict:
    return {str(path.relative_to(root)): daily.pin(path)
            for path in root.rglob("*") if path.is_file()}


def test_four_day_snapshot_init_collect_seal_audit_preserves_base(snapshot_case: dict) -> None:
    base = snapshot_case["base_root"]
    old_pins = tree_pins(base)
    initial = sync.initialize(**snapshot_case)
    root = snapshot_case["root"]
    assert initial["progress"]["total"] == 2
    assert initial["scope"]["input_mainboard_stocks"] == 1
    assert initial["scope"]["benchmark_in_stock_count"] is False
    assert daily.pin(root / "master.json") == daily.pin(base / "master.json")
    assert pool.read_json(root / "extension-plan.json")["new_sessions"] == ADDED_DAYS
    assert pool.read_json(root / "contract.json")["segments"] == pool.read_json(
        base / "contract.json"
    )["segments"]
    collected = sync.collect(root, vendor(ALL_DAYS), batch_size=10, maximum_attempts=3)
    assert collected["status"] == "READY_FOR_SEAL"
    assert collected["metadata_cache"]["hits"] > 0
    assert collected["batch_attempts"][0]["overlap_exact"] is True
    daily.seal_extension(root, maximum_attempts=3)
    result = sync.audit(root, root.parent / "strict.json")
    assert result["status"] == "QUALIFIED"
    assert result["session_coverage"]["new_sessions"] == ADDED_DAYS
    assert result["head_published"] is False
    accepted = pool.read_json(root / "quality-acceptance.json")
    assert accepted["master_policy"] == sync.MASTER_POLICY
    assert accepted["historical_pit_certified"] is False
    assert sync.audit(root, root.parent / "unused-strict.json")["acceptance_sha256"] == (
        result["acceptance_sha256"]
    )
    assert not (root.parent / "unused-strict.json").exists()
    assert tree_pins(base) == old_pins
    assert not (root / "public").exists()


def test_revised_adjustment_uses_original_full_pair_fallback(snapshot_case: dict) -> None:
    sync.initialize(**snapshot_case)
    root = snapshot_case["root"]
    result = sync.collect(root, vendor(ALL_DAYS, revised=True), batch_size=10, maximum_attempts=3)
    assert result["status"] == "READY_FOR_SEAL"
    assert all(row["source_policy"] == "FULL_HISTORY_PAIR" for row in result["batch_attempts"])
    assert all(row["overlap_exact"] is False for row in result["batch_attempts"])


def test_failed_symbol_receipt_is_retained_then_bounded_retry_succeeds(snapshot_case: dict) -> None:
    sync.initialize(**snapshot_case)
    root = snapshot_case["root"]
    first = sync.collect(root, vendor(ALL_DAYS, fail=STOCK), batch_size=10, maximum_attempts=3)
    assert first["status"] == "RETRY_REQUIRED"
    failed_path = root / "symbol-attempts" / STOCK / "001.json"
    failed_bytes = failed_path.read_bytes()
    assert b"private-value" not in failed_bytes
    second = sync.collect(root, vendor(ALL_DAYS), batch_size=10, maximum_attempts=3)
    assert second["status"] == "READY_FOR_SEAL"
    assert failed_path.read_bytes() == failed_bytes
    assert (root / "symbol-attempts" / STOCK / "002.json").exists()


def test_changed_master_copy_is_rejected_before_initialization(snapshot_case: dict) -> None:
    changed = snapshot_case["root"].parent / "changed-master.json"
    changed.write_bytes(snapshot_case["master_record"].read_bytes() + b" ")
    snapshot_case["master_record"] = changed
    with pytest.raises(ValueError, match="FROZEN_MASTER_CHANGED"):
        sync.initialize(**snapshot_case)
    assert not snapshot_case["root"].exists()


def day_specific_vendor(*, suspend: bool) -> SimpleNamespace:
    def query(**request: str) -> Result:
        records = price_rows(request["code"], request["adjustflag"], ALL_DAYS)
        if request["code"] == STOCK:
            if suspend:
                for row in records:
                    if row["date"] == ADDED_DAYS[1]:
                        row["tradestatus"] = "0"
            else:
                records = [row for row in records if row["date"] != ADDED_DAYS[1]]
        return Result([row for row in records
                       if request["start_date"] <= row["date"] <= request["end_date"]])
    return SimpleNamespace(query_history_k_data_plus=query)


@pytest.mark.parametrize("suspend", [False, True])
def test_each_added_day_requires_observation_or_confirmed_suspension(
    snapshot_case: dict, suspend: bool,
) -> None:
    sync.initialize(**snapshot_case)
    root = snapshot_case["root"]
    sync.collect(root, day_specific_vendor(suspend=suspend), batch_size=10, maximum_attempts=3)
    daily.seal_extension(root, maximum_attempts=3)
    result = sync.audit(root, root.parent / "strict.json")
    assert result["status"] == "BLOCKED"
    coverage = result["session_coverage"]["mainboard_daily_counts"][1]
    assert coverage["date"] == ADDED_DAYS[1]
    assert coverage["passed"] is suspend
    assert coverage["suspended_count"] == int(suspend)
    assert not (root / "quality-acceptance.json").exists()


def test_cli_init_collect_seal_audit_and_sealed_collection_rejection(
    snapshot_case: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    root = snapshot_case["root"]
    folder = root.parent
    common = ["sync_personal_daily_data", "--root", str(root),
              "--writer-lease-path", str(folder / "local" / "writer.lock")]
    initialization = []
    for key in ("base_root", "legacy_catalogue", "base_manifest_sha256", "base_acceptance_sha256",
                "master_record", "calendar_record", "calendar_sha256", "end", "attempt_id"):
        initialization.extend(["--" + key.replace("_", "-"), str(snapshot_case[key])])
    monkeypatch.setattr(sys, "argv", [*common, "--mode", "init", *initialization,
                                    "--result", str(folder / "init.json")])
    sync.main()
    source = vendor(ALL_DAYS)
    imports = []

    def import_vendor(name: str) -> SimpleNamespace:
        imports.append(name)
        assert name == "baostock"
        return source

    monkeypatch.setattr(sync.importlib, "import_module", import_vendor)
    monkeypatch.setattr(sync, "data_vendor_session", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(sys, "argv", [*common, "--mode", "collect", "--batch-size", "10",
                                    "--vendor-lease-path", str(folder / "local" / "vendor.lock"),
                                    "--result", str(folder / "collect.json")])
    sync.main()
    assert imports == ["baostock"]
    for mode in ("progress", "seal", "audit"):
        monkeypatch.setattr(sys, "argv", [*common, "--mode", mode,
                                        "--result", str(folder / (mode + ".json"))])
        sync.main()
    assert pool.read_json(folder / "audit.json")["status"] == "QUALIFIED"
    old_files = tree_pins(root)
    monkeypatch.setattr(sys, "argv", [*common, "--mode", "collect",
                                    "--vendor-lease-path", str(folder / "local" / "vendor.lock"),
                                    "--result", str(folder / "collect-sealed.json")])
    with pytest.raises(ValueError, match="SEALED_ROOT_IMMUTABLE"):
        sync.main()
    assert imports == ["baostock"]
    assert tree_pins(root) == old_files
    assert "QUALIFIED" in capsys.readouterr().out


@pytest.mark.parametrize("change", ["policy", "scope", "clock", "calendar"])
def test_frozen_source_contract_rejects_changed_provenance(
    snapshot_case: dict, change: str,
) -> None:
    sync.initialize(**snapshot_case)
    root = snapshot_case["root"]
    path = root / "metadata-source.json"
    document = pool.read_json(path)
    if change == "policy":
        document["master_policy"] = "TODAY_MASTER"
    elif change == "scope":
        document["scope"]["full_current_market_coverage"] = True
    elif change == "clock":
        document["retained_master_clocks"]["observed_at"] = "2026-11-13T01:00:00+00:00"
    else:
        (root / "calendar.json").write_bytes((root / "calendar.json").read_bytes() + b" ")
    document["evidence_sha256"] = pool.digest(
        {key: value for key, value in document.items() if key != "evidence_sha256"}
    )
    path.unlink()
    pool.write_json(path, document)
    with pytest.raises(ValueError):
        sync.verify_source(root)
