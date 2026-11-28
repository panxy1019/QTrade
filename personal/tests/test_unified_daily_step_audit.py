from __future__ import annotations

import math
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qtrade.research import dynamic_pool as pool
from qtrade.research import unified_daily_data as daily
from scripts import step_unified_daily_data as step
from scripts.audit_unified_daily_data import current_session_quality, verify_scoped_master
from scripts.extend_dynamic_pool import capture_reference
from scripts.step_unified_daily_data import service_catalog, version_root


def write_rows(root: Path, rows: list[dict]) -> list[str]:
    codes = []
    for index, row in enumerate(rows):
        code = f"sh.{600000 + index}"
        path = root / "daily" / (code + ".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist([{
            "date": "2026-11-02", "candidate": True, "tradestatus": "1",
            "raw_valid": True, "adjustment_valid": True, **row,
        }]), path)
        codes.append(code)
    return codes


def test_latest_day_coverage_counts_confirmed_suspension_not_missing(tmp_path: Path) -> None:
    codes = write_rows(tmp_path, [{}, {"tradestatus": "0", "raw_valid": False,
                                       "adjustment_valid": False},
                                  {"candidate": False, "tradestatus": None}])
    result = current_session_quality(tmp_path, codes, "2026-11-02")
    assert result["passed"] and result["candidate_count"] == 2
    assert result["suspended_count"] == 1
    assert result["missing_status_symbols"] == []


def test_one_fresh_stock_cannot_qualify_a_stale_market(tmp_path: Path) -> None:
    codes = write_rows(tmp_path, [{}, {"tradestatus": None, "raw_valid": False,
                                       "adjustment_valid": False}])
    result = current_session_quality(tmp_path, codes, "2026-11-02")
    assert not result["passed"]
    assert result["missing_status_symbols"] == [codes[1]]
    assert result["source_status_observation_fraction"] == 0.5


@pytest.mark.parametrize("minimum", [0, 0.98, 1.1, math.nan, math.inf])
def test_coverage_policy_cannot_be_silently_weakened(tmp_path: Path, minimum: float) -> None:
    with pytest.raises(ValueError, match="COVERAGE_POLICY_INVALID"):
        current_session_quality(tmp_path, [], "2026-11-02", minimum)


def test_current_row_must_actually_reach_target(tmp_path: Path) -> None:
    codes = write_rows(tmp_path, [{"date": "2026-10-30"}])
    with pytest.raises(ValueError, match="TARGET_ROW_MISSING"):
        current_session_quality(tmp_path, codes, "2026-11-02")


def test_catalogue_never_counts_etfs_as_stock_directory(tmp_path: Path) -> None:
    path = tmp_path / "legacy.json"
    path.write_text('{"master":{"securities":[{"security_type":"STOCK"},'
                    '{"security_type":"ETF"},{"security_type":"STOCK"}]}}')
    result = service_catalog({"universe_count": 1}, path)
    assert result["directory_count"] == 2 and result["planned_count"] == 1


def test_version_path_rejects_noncanonical_day(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        version_root(tmp_path, "2026-11-02/../../other")


def test_scoped_master_batches_cache_complete_queries_and_independent_readback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, service = tmp_path / "base", tmp_path / "service"
    pool.write_json(base / "contract.json", {"instruments": ["sh.600000"]})
    legacy = tmp_path / "legacy.json"
    pool.write_json(legacy, {"securities": [
        {"code": "sz.000001", "security_type": "STOCK", "in_target": True},
    ]})
    calls = []
    monkeypatch.setattr(step, "data_vendor_session", lambda *a, **k: nullcontext())

    def capture(_vendor, *, operation, request, evidence_root):
        calls.append(request["code"])
        clock = datetime.now(UTC).isoformat()
        value = {"request": request, "rows": [{"code": request["code"], "status": "1"}],
                 "historical_available_at": None, "historical_pit_certified": False,
                 "sdk_error_code": "0", "body_complete": True, "transport_diagnostics": "",
                 "query_started_at": clock, "observed_at": clock, "system_available_at": clock,
                 "sdk_terminal_page_rows": 1, "sdk_page_size": 200}
        pool.write_json(evidence_root / (operation + ".json"), value)
        return value

    monkeypatch.setattr(step, "capture_reference", capture)
    result, progress = step.scoped_metadata_batch(service, base, legacy, object(),
                                                  tmp_path / "lease", 1)
    assert result is None and progress["progress"]["completed"] == 1
    result, progress = step.scoped_metadata_batch(service, base, legacy, object(),
                                                  tmp_path / "lease", 3)
    assert result is not None and progress["progress"]["completed"] == 3
    assert calls == ["sh.600000", "sz.000001", "sh.510300"]
    root = tmp_path / "version"
    files = {}
    for fragment in result["fragments"]:
        path = root / fragment["path"]
        physical = {key: fragment[key] for key in ("sha256", "bytes")}
        daily.copy_exact(Path(fragment["cache_path"]), path, physical)
        files[fragment["path"]] = physical
    pool.write_json(root / "manifest.json", {"files": files})
    pool.write_json(root / "master.json", result)
    verify_scoped_master(root, ["sh.600000", "sz.000001"])
    result["rows"][0]["status"] = "0"
    pool.write_json(root / "master.json", result, immutable=False)
    with pytest.raises(ValueError, match="ASSEMBLY_CHANGED_ROWS"):
        verify_scoped_master(root, ["sh.600000", "sz.000001"])


def test_failed_metadata_keeps_partial_evidence_and_does_not_claim_complete(tmp_path: Path) -> None:
    class Broken:
        error_code, fields, data, per_page_count = "0", ["code"], [["sh.600000"]], "200"

        def __init__(self):
            self.count = 0

        def next(self):
            self.count += 1
            if self.count > 1:
                raise RuntimeError("untrusted network exception with secret")
            return True

        def get_row_data(self):
            return ["sh.600000"]

    with pytest.raises(RuntimeError):
        capture_reference(SimpleNamespace(query_stock_basic=Broken), operation="query_stock_basic",
                          request={}, evidence_root=tmp_path)
    captured = pool.read_json(tmp_path / "query_stock_basic.json")
    assert captured["body_complete"] is False
    assert captured["rows"] == [{"code": "sh.600000"}]
    assert "secret" not in (tmp_path / "query_stock_basic.json").read_text()
