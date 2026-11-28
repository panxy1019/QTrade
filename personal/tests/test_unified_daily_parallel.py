"""Offline DATA parallel guards; full Linux IPC evidence lives in the separate v2 package.

These tests use synthetic calls and private temporary files, never SDK sessions,
production leases, publication, accounts or market data.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import parallel_unified_daily_data as parallel
from scripts import step_unified_daily_data as step


@pytest.fixture(autouse=True)
def offline_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")

    def deny(*args, **kwargs):
        raise AssertionError("OFFLINE_TEST_NETWORK_FORBIDDEN")

    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)


@pytest.mark.parametrize("workers", [2, 4])
@pytest.mark.parametrize("batch_size", [1, 6, 20])
def test_groups_keep_original_total_batch_and_mutually_exclusive_owners(
    workers: int,
    batch_size: int,
) -> None:
    pending = [f"sh.{600000 + number}" for number in range(23)]
    original = pending.copy()
    selected, groups = parallel.partition(pending, batch_size, workers)
    flattened = [code for group in groups for code in group]

    assert selected == original[:batch_size]
    assert len(flattened) == len(set(flattened)) == batch_size
    assert set(flattened) == set(selected)
    assert len(groups) <= workers and all(groups)
    assert all(group == sorted(group, key=original.index) for group in groups)
    assert pending == original


def test_failed_symbol_retires_only_its_socket_without_retry(tmp_path: Path) -> None:
    first, other = object(), object()
    capture = object()
    calls = []
    failed_group = ["sh.600000", "sh.600001", "sh.600002"]
    independent_group = ["sz.000001", "sz.000002"]

    def extend(root, code, *, capture_partitioned, vendor, maximum_attempts):
        assert root == tmp_path
        assert capture_partitioned is capture
        assert maximum_attempts == 3
        calls.append((vendor, code))
        return {"code": code, "state": "FAILED" if code == failed_group[1] else "SUCCEEDED"}

    daily = SimpleNamespace(extend_symbol=extend)
    extension = SimpleNamespace(capture_partitioned=capture)
    stopped = parallel.run_assigned(daily, extension, first, tmp_path, failed_group, 3)
    completed = parallel.run_assigned(daily, extension, other, tmp_path, independent_group, 3)

    assert calls == [(first, code) for code in failed_group[:2]] + [
        (other, code) for code in independent_group
    ]
    assert stopped == [
        {"code": failed_group[0], "state": "SUCCEEDED"},
        {"code": failed_group[1], "state": "FAILED"},
    ]
    assert completed == [{"code": code, "state": "SUCCEEDED"} for code in independent_group]


@pytest.fixture
def guarded_step(monkeypatch: pytest.MonkeyPatch):
    """Exercise the real entry point, making every later side effect a failure."""
    effects = []

    def forbidden(*args, **kwargs):
        effects.append("CONFIG_SDK_OR_INITIALIZATION")
        raise AssertionError("PREFLIGHT_DID_NOT_RUN_FIRST")

    monkeypatch.setattr(step, "pool", SimpleNamespace(read_json=forbidden))
    monkeypatch.setattr(step, "importlib", SimpleNamespace(import_module=forbidden))
    monkeypatch.setattr(step, "version_root", forbidden)
    monkeypatch.setattr(step, "scoped_metadata_batch", forbidden)
    monkeypatch.setattr(step, "sync_metadata", forbidden)
    monkeypatch.setattr(step, "socket", SimpleNamespace(setdefaulttimeout=forbidden))
    # Only pure guard tests simulate a Linux leader. Actual flock tests below
    # run only on Linux and do not substitute OS lock/FD operations.
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "getpgrp", os.getpid, raising=False)
    return effects


@pytest.mark.parametrize("missing", ["writer_path", "inherited_fd", "outer_request"])
def test_new_root_rejected_before_config_sdk_or_initialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    guarded_step,
    missing: str,
) -> None:
    root = tmp_path / "new-service"
    writer = tmp_path / "fixture-writer.lock"
    kwargs = {"workers": 2}
    error, match = ValueError, "PARALLEL_REQUIRES_LINUX_INHERITED_WRITER"
    if missing != "writer_path":
        kwargs["writer_lock_path"] = writer
        if missing == "inherited_fd":

            def lost(_path):
                raise ValueError("UNIFIED_PARALLEL_ONE_ACTUALLY_INHERITED_WRITER_FD_REQUIRED")

            monkeypatch.setattr(parallel, "inherited_writer_fd", lost)
            match = "ACTUALLY_INHERITED_WRITER_FD_REQUIRED"
        else:
            monkeypatch.setattr(parallel, "inherited_writer_fd", lambda _path: 7319)
            error, match = FileNotFoundError, None

    with pytest.raises(error, match=match):
        step.run_step(root, "2026-11-05", 20, "fixture-attempt", **kwargs)

    assert guarded_step == []
    assert not root.exists() and not writer.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("phase", "AUDIT"),
        ("timeout_seconds", True),
        ("timeout_seconds", 601),
        ("attempt_id", "different-attempt"),
        ("target_day", "2026-11-04"),
        ("started_at", "FUTURE"),
        ("started_at", "EXPIRED"),
    ],
)
def test_invalid_outer_request_rejected_before_config_sdk_or_initialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    guarded_step,
    field: str,
    value,
) -> None:
    request_path = tmp_path / "attempts/fixture-attempt/request.json"
    request_path.parent.mkdir(parents=True)
    now = datetime.now(UTC)
    if field == "started_at":
        offset = timedelta(seconds=10 if value == "FUTURE" else -601)
        value = (now + offset).isoformat()
    request = {
        "attempt_id": "fixture-attempt",
        "target_day": "2026-11-05",
        "phase": "COLLECT",
        "timeout_seconds": 600,
        "started_at": now.isoformat(),
        field: value,
    }
    request_path.write_text(json.dumps(request), encoding="utf-8")
    before = request_path.read_bytes()
    monkeypatch.setattr(parallel, "inherited_writer_fd", lambda _path: 7319)

    with pytest.raises(ValueError, match="UNIFIED_PARALLEL_"):
        step.run_step(
            tmp_path,
            "2026-11-05",
            20,
            "fixture-attempt",
            workers=2,
            writer_lock_path=tmp_path / "fixture-writer.lock",
        )

    assert guarded_step == []
    assert request_path.read_bytes() == before
    assert sorted(tmp_path.rglob("*")) == [
        request_path.parent.parent,
        request_path.parent,
        request_path,
    ]


@pytest.mark.skipif(sys.platform != "linux", reason="requires real Linux /proc and flock")
def test_missing_inherited_writer_fd_cannot_be_replaced(tmp_path: Path) -> None:
    writer = tmp_path / "fixture-writer.lock"
    writer.touch()
    with pytest.raises(ValueError, match="ONE_ACTUALLY_INHERITED_WRITER_FD_REQUIRED"):
        parallel.inherited_writer_fd(writer)


@pytest.mark.skipif(sys.platform != "linux", reason="requires real Linux flock open descriptions")
def test_same_inode_new_fd_cannot_impersonate_locked_description(tmp_path: Path) -> None:
    import fcntl

    writer = tmp_path / "fixture-writer.lock"
    owner = os.open(writer, os.O_CREAT | os.O_RDWR, 0o600)
    forged = None
    try:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner_identity = parallel.locked_fd_identity(owner, writer)
        forged = os.open(writer, os.O_RDWR)
        os.set_inheritable(forged, True)
        assert parallel.fd_identity(forged, writer) == owner_identity
        with pytest.raises(BlockingIOError):
            parallel.locked_fd_identity(forged, writer)
        assert parallel.locked_fd_identity(owner, writer) == owner_identity
    finally:
        if forged is not None:
            os.close(forged)
        os.close(owner)

    # A rejection must neither unlock nor damage the owner; final close releases it.
    with writer.open("r+") as check:
        fcntl.flock(check.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
