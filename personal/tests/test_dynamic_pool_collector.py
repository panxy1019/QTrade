from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtrade.research import dynamic_pool as pool
from scripts import collect_dynamic_pool as collector
from scripts.collect_dynamic_pool import capture, capture_partitioned, yearly_requests


class Result:
    def __init__(self, *, terminal_full: bool = False, diagnostics: bool = False):
        self.error_code = "0"
        self.fields = pool.FIELDS.split(",")
        self.data = [None] * (1000 if terminal_full else 0)
        self.per_page_count = "1000"
        self.diagnostics = diagnostics

    def next(self) -> bool:
        if self.diagnostics:
            print("timed out")
        return False


def request() -> dict[str, str]:
    return {
        "code": "sh.600000",
        "fields": pool.FIELDS,
        "start_date": "2024-12-30",
        "end_date": "2025-01-03",
        "frequency": "d",
        "adjustflag": "3",
    }


@pytest.mark.parametrize("kind", ["terminal_full", "diagnostics"])
def test_sdk_success_code_cannot_hide_transport_truncation(tmp_path: Path, kind: str) -> None:
    vendor = SimpleNamespace(query_history_k_data_plus=lambda **_: Result(**{kind: True}))
    with pytest.raises(ValueError, match="TERMINAL_PAGE_INCOMPLETE"):
        capture(vendor, request(), root=tmp_path)
    receipt = pool.read_json(next((tmp_path / "attempts").glob("*.receipt.json")))
    saved = pool.read_json(next((tmp_path / "attempts").glob("*.capture.json")))
    assert receipt["state"] == "FAILED" and saved["body_complete"] is False
    assert saved["sdk_error_code"] == "0"


def test_annual_requests_cover_exact_bounds_and_empty_success_is_not_timeout(
    tmp_path: Path,
) -> None:
    parts = yearly_requests(request())
    assert [(r["start_date"], r["end_date"]) for r in parts] == [
        ("2024-12-30", "2024-12-31"),
        ("2025-01-01", "2025-01-03"),
    ]
    calls = []

    def query(**kwargs: str) -> Result:
        calls.append(kwargs)
        return Result()

    aggregate = capture_partitioned(
        SimpleNamespace(query_history_k_data_plus=query), request(), root=tmp_path, basis="raw"
    )
    assert len(calls) == 2 and aggregate["body_complete"] and aggregate["rows"] == []
    assert pool.verify_fragments(tmp_path, aggregate) == 0
    # Reuse is exact and does not requery an empty but successful year.
    capture_partitioned(
        SimpleNamespace(query_history_k_data_plus=query), request(), root=tmp_path, basis="raw"
    )
    assert len(calls) == 2
    aggregate["rows"] = [{"fabricated": True}]
    with pytest.raises(ValueError, match="REASSEMBLY_MISMATCH"):
        pool.verify_fragments(tmp_path, aggregate)


def test_transient_anonymous_login_releases_shared_lease_and_retains_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace = []
    results = iter([SimpleNamespace(error_code="10002007"), SimpleNamespace(error_code="0")])

    @contextmanager
    def lease():
        trace.append("enter")
        try:
            yield
        finally:
            trace.append("exit")

    def pause(_: int) -> None:
        assert trace[-1] == "exit"
        trace.append("pause")

    monkeypatch.setattr(collector, "baostock_session", lease)
    monkeypatch.setattr(collector.time, "sleep", pause)
    vendor = SimpleNamespace(login=lambda: next(results), logout=lambda: None)
    with collector.session(vendor, root=tmp_path):
        trace.append("queried")
    attempts = [pool.read_json(p) for p in (tmp_path / "session-attempts").glob("*.json")]
    assert sorted(r["state"] for r in attempts) == ["FAILED", "SUCCEEDED"]
    assert trace == ["enter", "exit", "pause", "enter", "queried", "exit"]
