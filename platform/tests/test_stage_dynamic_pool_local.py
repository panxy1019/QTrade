from __future__ import annotations

from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtrade.research.dynamic_pool import file_hash
from scripts.stage_dynamic_pool_local import (
    CountedHistoryClient,
    LocalSessions,
    local_vendor_lease,
    request_window_wait,
    retain_reference,
    verified_pairs,
)


def test_local_lease_blocks_second_downloader_and_releases(tmp_path: Path) -> None:
    path = tmp_path / "session.lock"
    with local_vendor_lease(path), pytest.raises(OSError), local_vendor_lease(path):
        pytest.fail("a second downloader acquired the same lease")
    with local_vendor_lease(path):
        pass
    assert path.read_bytes() == b"0"


def test_reference_retains_exact_bytes_and_never_replaces_conflict(tmp_path: Path) -> None:
    source, target = tmp_path / "original.json", tmp_path / "target.json"
    source.write_bytes(b'{"contract":"original"}\r\n')
    retain_reference(source, target, file_hash(source))
    assert target.read_bytes() == source.read_bytes()
    retain_reference(source, target, file_hash(source))
    target.write_bytes(b"existing-conflict")
    with pytest.raises(ValueError, match="EXISTING_REFERENCE_MISMATCH"):
        retain_reference(source, target, file_hash(source))
    assert target.read_bytes() == b"existing-conflict"


def test_wrong_contract_pin_rejected_without_output(tmp_path: Path) -> None:
    source, target = tmp_path / "original.json", tmp_path / "target.json"
    source.write_bytes(b"original")
    with pytest.raises(ValueError, match="REFERENCE_PIN_MISMATCH"):
        retain_reference(source, target, "0" * 64)
    assert not target.exists()


def test_request_budget_waits_until_enough_calls_expire() -> None:
    timestamps = deque([100.0, 200.0, 300.0, 400.0])
    assert request_window_wait(timestamps, 2, 86000, limit=4) == 600
    assert request_window_wait(timestamps, 2, 86600, limit=4) == 0
    assert list(timestamps) == [300, 400]
    with pytest.raises(ValueError, match="REQUEST_RESERVATION_INVALID"):
        request_window_wait(timestamps, 5, 86600, limit=4)


def test_history_counter_forwards_request_and_real_response_unchanged() -> None:
    calls = []
    response = object()

    def query(**request):
        calls.append(request)
        return response

    timestamps = deque()
    client = CountedHistoryClient(SimpleNamespace(query_history_k_data_plus=query), timestamps)
    assert client.query_history_k_data_plus(code="sh.600000") is response
    assert calls == [{"code": "sh.600000"}] and len(timestamps) == 1


def test_session_replacement_closes_old_connection_first(tmp_path: Path) -> None:
    calls = []

    def login():
        calls.append("login")
        return SimpleNamespace(error_code="0")

    sessions = LocalSessions(SimpleNamespace(login=login, logout=lambda: calls.append("logout")),
                             tmp_path, lambda *args, **kwargs: None)
    sessions.open()
    sessions.open()
    sessions.close()
    sessions.close()
    assert calls == ["login", "logout", "login", "logout"]
    assert len(list((tmp_path / "logins").glob("*.json"))) == 2


def test_login_denial_keeps_actual_vendor_code_and_does_not_retry(tmp_path: Path) -> None:
    from scripts.collect_pit_evidence import VendorQueryError

    sessions = LocalSessions(SimpleNamespace(login=lambda: SimpleNamespace(error_code="10001011")),
                             tmp_path, lambda *args, **kwargs: None)
    with pytest.raises(VendorQueryError) as error:
        sessions.open()
    assert error.value.vendor_code == "10001011"
    assert not sessions.active and sessions.logins == 1


def test_cached_pair_with_invalid_source_cannot_count_as_completed(tmp_path: Path) -> None:
    folder = tmp_path / "raw/sh.600000"
    folder.mkdir(parents=True)
    for name in ("raw.json", "hfq.json"):
        (folder / name).write_bytes(b"{}")
    with pytest.raises(ValueError, match="SOURCE_BINDING_INVALID"):
        verified_pairs(tmp_path, ["sh.600000"], {"start": "2024-01-01", "end": "2024-12-31"})
    assert (folder / "raw.json").read_bytes() == b"{}"
