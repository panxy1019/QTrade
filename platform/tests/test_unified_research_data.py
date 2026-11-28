"""Software fixtures exercise pinning and missing-value behavior, not data acceptance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from qtrade.api.unified_research_data import create_unified_research_data_router
from qtrade.research import unified_research_data as views
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical, digest


def put(path: Path, value: dict[str, Any]) -> None:
    path.write_bytes(canonical(value))


@pytest.fixture
def sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "service"
    version = root / "versions" / "2026-11-02"
    (version / "daily").mkdir(parents=True)
    codes = [f"sh.{600000 + i:06d}" for i in range(4422)]
    dates = ["2026-10-30", "2026-11-02"]
    body = {"schema_version": "qtrade.dynamic-pool.v1", "instruments": codes, "sessions": dates}
    contract = {**body, "dataset_id": digest(body)}
    put(version / "contract.json", contract)
    put(
        version / "master.json",
        {
            "rows": [
                {
                    "code": c,
                    "code_name": "sample" if i == 0 else c,
                    "ipoDate": "2000-01-01",
                    "outDate": "",
                }
                for i, c in enumerate(codes)
            ]
        },
    )
    row = {
        "instrument": codes[0],
        "date": dates[0],
        "candidate": True,
        "list_state": "LISTED",
        "tradestatus": "1",
        "is_st": "0",
        "raw_valid": True,
        "adjustment_valid": True,
        "feature_valid": True,
        "score_eligible": True,
        "train_eligible": False,
        "buy_eligible": True,
        "sell_eligible": True,
        "limit_up": 11.0,
        "limit_down": 9.0,
        "limit_rule": "NORMAL",
        "t_plus_one": True,
        "sell_requires_previous_session_position": True,
        "exclusion_reasons": [],
        "open": 10.0,
        "high": 10.0,
        "low": 10.0,
        "close": 10.0,
        "volume": 100.0,
        "amount": 1000.0,
        "hfq_open": 20.0,
        "hfq_high": 20.0,
        "hfq_low": 20.0,
        "hfq_close": 20.0,
    }
    missing = {
        **row,
        "date": dates[1],
        "tradestatus": "0",
        "raw_valid": False,
        "adjustment_valid": False,
        "score_eligible": False,
        "buy_eligible": False,
        "sell_eligible": False,
        "exclusion_reasons": ["SUSPENDED"],
        **{
            k: None
            for k in (
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
                "hfq_open",
                "hfq_high",
                "hfq_low",
                "hfq_close",
            )
        },
    }
    pq.write_table(
        pa.Table.from_pylist([row, missing]), version / "daily" / (codes[0] + ".parquet")
    )
    names = ["contract.json", "master.json", "daily/" + codes[0] + ".parquet"]
    files = {
        n: {"bytes": (version / n).stat().st_size, "sha256": file_hash(version / n)} for n in names
    }
    manifest = {
        "schema_version": "qtrade.dynamic-pool-manifest.v1",
        "dataset_id": contract["dataset_id"],
        "contract_sha256": file_hash(version / "contract.json"),
        "files": files,
    }
    put(version / "manifest.json", manifest)
    session_quality = {
        "passed": True,
        "target_day": dates[-1],
        "classification": "FULL_REQUEST_COVERAGE_WITH_EXPLICIT_DAY_LOCAL_EXCLUSIONS",
        "candidate_count": 1,
        "source_status_observed_count": 1,
        "suspended_count": 1,
        "price_pair_or_confirmed_suspension_count": 1,
        "source_status_observation_fraction": 1.0,
        "price_pair_or_suspension_fraction": 1.0,
        "minimum_fraction": 0.99,
        "missing_status_symbols": [],
        "missing_price_basis_symbols": [],
    }
    counts = {
        "date": dates[-1],
        "candidate": 1,
        "score_eligible": 0,
        "buy_eligible": 0,
        "sell_eligible": 0,
    }
    accepted = {
        "schema_version": "qtrade.dynamic-pool-acceptance.v1",
        "dataset_id": contract["dataset_id"],
        "contract_sha256": manifest["contract_sha256"],
        "manifest_sha256": file_hash(version / "manifest.json"),
        "state": "PASSED",
        "formal_experiments_allowed": True,
        "instrument_count": 4422,
        "actual_covered_instruments": 4422,
        "last_session": dates[-1],
        "daily_counts": [counts],
        "current_session_quality": session_quality,
        "live_trading_enabled": False,
        "account_action": False,
        "historical_pit_certified": False,
    }
    put(version / "quality-acceptance.json", {**accepted, "evidence_sha256": digest(accepted)})
    current = {
        "version_id": contract["dataset_id"],
        "data_end": dates[-1],
        "universe_count": 4422,
        "contract_sha256": manifest["contract_sha256"],
        "manifest_sha256": file_hash(version / "manifest.json"),
        "acceptance_sha256": file_hash(version / "quality-acceptance.json"),
        "daily_counts": {
            "candidates": 1,
            "score_eligible": 0,
            "buy_eligible": 0,
            "sell_eligible": 0,
        },
        "current_session_quality": views.data_service._session_quality(
            session_quality, 4422, dates[-1]
        ),
    }
    monkeypatch.setattr(
        views.data_service, "snapshot", lambda root: {"data_state": "CURRENT", "current": current}
    )
    return root, current


def test_queries_use_pinned_rows_and_keep_missing_values(
    sample: tuple[Path, dict[str, Any]],
) -> None:
    data = views.accepted_current(sample[0])
    stocks = views.securities(data, "sample", 0, 10)
    assert stocks["total"] == 1 and stocks["items"][0]["instrument"] == "SH600000"
    assert stocks["items"][0]["exclusion_reasons"] == ["SUSPENDED"]
    raw = views.bars(data, "SH600000", "raw", None, None, 20)["items"]
    hfq = views.bars(data, "sh.600000", "hfq", None, None, 20)["items"]
    assert raw[0]["close"] == 10 and hfq[0]["close"] == 20
    assert raw[1]["close"] is None and hfq[1]["close"] is None
    assert views.quality(data)["state"] == "PASSED"


def test_corrupt_selected_file_and_changed_acceptance_fail_closed(
    sample: tuple[Path, dict[str, Any]],
) -> None:
    data = views.accepted_current(sample[0])
    (data["root"] / "daily/sh.600000.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="PHYSICAL_FILE_MISMATCH"):
        views.bars(data, "SH600000", "raw", None, None, 10)
    (data["root"] / "quality-acceptance.json").write_text("{}")
    with pytest.raises(ValueError):
        views.accepted_current(sample[0])


def test_http_rejects_outside_pool_and_reports_unavailable(
    sample: tuple[Path, dict[str, Any]],
) -> None:
    app = FastAPI()
    app.include_router(create_unified_research_data_router(sample[0]), prefix="/api")
    client = TestClient(app)
    assert client.get("/api/research/data/summary").json()["universe_count"] == 4422
    assert (
        client.get("/api/research/data/bars", params={"instrument": "SH510300"}).status_code == 400
    )
    (sample[0] / "versions/2026-11-02/contract.json").write_text("{}")
    assert client.get("/api/research/data/summary").status_code == 503


def test_public_counts_must_match_the_accepted_quality(sample: tuple[Path, dict[str, Any]]) -> None:
    sample[1]["daily_counts"]["score_eligible"] = 1
    with pytest.raises(ValueError, match="QUALITY_BINDING_MISMATCH"):
        views.accepted_current(sample[0])
