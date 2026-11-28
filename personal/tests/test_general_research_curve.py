"""Curve projection reads only the verified native report bytes."""
from __future__ import annotations

from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest

from qtrade.research import general_research_jobs as jobs
from scripts.general_research_curve import project


def test_curve_uses_real_account_values_and_rejects_changed_report(tmp_path, monkeypatch):
    root = tmp_path / ("1" * 32)
    reports = root / "portfolios" / "test-equal_20session"
    reports.mkdir(parents=True)
    path = reports / "report.parquet"
    pd.DataFrame({"account": [101.0, 90.0, 110.0]},
                 index=pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06"]))\
        .to_parquet(path)
    raw = path.read_bytes()
    native = {"run_id": "native", "files": {"portfolios/test-equal_20session/report.parquet": {
        "bytes": len(raw), "sha256": sha256(raw).hexdigest()}}}
    monkeypatch.setattr(jobs, "algorithm", lambda: SimpleNamespace(verify_result=lambda _: native))
    row = {"segment": "test", "policy_id": "equal_20session", "state": "COMPLETE_RESEARCH_ONLY",
           "initial_cash": 100, "sessions": 3}
    checked = {"job_id": root.name, "run_id": "queue-run", "profile_sha256": "a" * 64,
               "result": {"run_id": "native", "portfolio_runs": [row], "market_benchmarks": {}}}
    service = SimpleNamespace(output=tmp_path, algorithm=jobs.algorithm)
    result = project(service, checked, "test", "equal_20session")
    assert project(SimpleNamespace(output=tmp_path), checked, "test", "equal_20session") == result
    assert result["state"] == "AVAILABLE" and result["benchmark_reason"]
    assert [x["equity"] for x in result["points"]] == [101, 90, 110]
    assert result["points"][1]["drawdown"] == pytest.approx(90 / 101 - 1)
    assert all(x["market_benchmark"] is None for x in result["points"])
    path.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="CURVE_REPORT_CHANGED"):
        project(service, checked, "test", "equal_20session")
    row.update(state="REJECTED", reason="HELD_MARK_UNAVAILABLE")
    rejected = project(service, checked, "test", "equal_20session")
    assert rejected["points"] == [] and rejected["reason"] == "HELD_MARK_UNAVAILABLE"
