"""Offline coordinator/source guards with synthetic SDK and IPC substitutions."""

from __future__ import annotations

import json
import os
import sys
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_personal_daily_sync import ALL_DAYS, day_specific_vendor, vendor
from test_personal_daily_sync import snapshot_case as snapshot_case

from qtrade.research import dynamic_pool as pool
from qtrade.research import unified_daily_data as daily
from scripts import extend_dynamic_pool as extension
from scripts import parallel_unified_daily_data as parallel
from scripts import sync_personal_daily_data as sync


@pytest.fixture
def linux_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "getpgrp", os.getpid, raising=False)
    monkeypatch.setattr(parallel, "inherited_writer_fd", lambda path: 222)


@pytest.mark.parametrize(("field", "value"), [
    ("root", "wrong-root"), ("phase", "AUDIT"), ("timeout_seconds", True),
    ("timeout_seconds", 601), ("attempt_id", "different"),
    ("started_at", "future"), ("started_at", "expired"), ("live_trading_enabled", True),
])
def test_personal_parallel_preflight_requires_original_bound_request(
    tmp_path: Path, linux_guards, field: str, value,
) -> None:
    request = {
        "schema_version": "qtrade.personal-daily-parallel-request.v1", "attempt_id": "batch1",
        "root": str(tmp_path), "phase": "COLLECT", "timeout_seconds": 600,
        "live_trading_enabled": False, "started_at": datetime.now(UTC).isoformat(),
    }
    if field == "started_at":
        offset = timedelta(seconds=1 if value == "future" else -601)
        value = (datetime.now(UTC) + offset).isoformat()
    request[field] = value
    path = tmp_path / "personal-parallel-requests" / "batch1" / "request.json"
    pool.write_json(path, request)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        sync.parallel_preflight(tmp_path, "batch1", tmp_path / "writer.lock")
    assert path.read_bytes() == before


@pytest.mark.parametrize("changed", ["shortened", "removed", "duplicate", "base_end"])
def test_added_session_plan_cannot_shrink_four_day_audit(snapshot_case: dict, changed: str) -> None:
    sync.initialize(**snapshot_case)
    root = snapshot_case["root"]
    path = root / "extension-plan.json"
    plan = pool.read_json(path)
    if changed == "shortened":
        plan["new_sessions"] = ["2026-11-13"]
    elif changed == "removed":
        plan["new_sessions"] = []
    elif changed == "duplicate":
        plan["new_sessions"].append(plan["new_sessions"][-1])
    else:
        plan["base_end"] = "2026-11-12"
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="ADDED_SESSION_PLAN_CHANGED"):
        sync.session_coverage(root, ["sh.600000"])
    with pytest.raises(ValueError, match="ADDED_SESSION_PLAN_CHANGED"):
        sync.verify_source(root)


@pytest.mark.parametrize("location", ["base", "snapshot"])
@pytest.mark.parametrize("alias", [False, True])
def test_writer_and_vendor_leases_cannot_mutate_immutable_data(
    snapshot_case: dict, location: str, alias: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = snapshot_case["root"]
    sync.initialize(**snapshot_case)
    destination = snapshot_case["base_root"] if location == "base" else root
    requested = (destination.parent / "local" / ".." / destination.name
                 if alias else destination)
    for option in ("--writer-lease-path", "--vendor-lease-path"):
        writer = requested / "new.lock" if option == "--writer-lease-path" else (
            root.parent / "local" / "writer.lock"
        )
        vendor_path = requested / "new.lock" if option == "--vendor-lease-path" else (
            root.parent / "local" / "vendor.lock"
        )
        monkeypatch.setattr(sys, "argv", ["sync-personal", "--root", str(root),
            "--mode", "collect", "--writer-lease-path", str(writer),
            "--vendor-lease-path", str(vendor_path), "--result", str(root.parent / "unused.json")])
        error = "LEASE_PATH_ALIAS" if alias else "EXTERNAL_LEASE_REQUIRED"
        with pytest.raises(ValueError, match=error):
            sync.main()
        assert not (destination / "new.lock").exists()


def test_shortened_plan_after_collection_and_seal_cannot_qualify(snapshot_case: dict) -> None:
    sync.initialize(**snapshot_case)
    root = snapshot_case["root"]
    sync.collect(root, day_specific_vendor(suspend=False), batch_size=10, maximum_attempts=3)
    path = root / "extension-plan.json"
    plan = pool.read_json(path)
    plan["new_sessions"] = ["2026-11-13"]
    path.write_text(json.dumps(plan), encoding="utf-8")
    daily.seal_extension(root, maximum_attempts=3)
    with pytest.raises(ValueError, match="ADDED_SESSION_PLAN_CHANGED"):
        sync.audit(root, root.parent / "strict.json")
    assert not (root / "quality-acceptance.json").exists()


@pytest.mark.parametrize("location", ["base", "snapshot"])
@pytest.mark.parametrize("alias", [False, True])
def test_result_cannot_write_immutable_data_with_parent_components(
    snapshot_case: dict, location: str, alias: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync.initialize(**snapshot_case)
    root = snapshot_case["root"]
    destination = snapshot_case["base_root"] if location == "base" else root
    requested = (destination.parent / "local" / ".." / destination.name
                 if alias else destination)
    monkeypatch.setattr(sys, "argv", ["sync-personal", "--root", str(root), "--mode", "progress",
        "--writer-lease-path", str(root.parent / "local" / "writer.lock"),
        "--result", str(requested / "new-result.json")])
    error = "RESULT_PATH_ALIAS" if alias else "NEW_EXTERNAL_RESULT_REQUIRED"
    with pytest.raises(ValueError, match=error):
        sync.main()
    assert not (destination / "new-result.json").exists()


def test_direct_audit_receipt_stays_outside_accepted_base(snapshot_case: dict) -> None:
    sync.initialize(**snapshot_case)
    root = snapshot_case["root"]
    sync.collect(root, vendor(ALL_DAYS), batch_size=10, maximum_attempts=3)
    daily.seal_extension(root, maximum_attempts=3)
    destination = snapshot_case["base_root"] / "new-strict.json"
    with pytest.raises(ValueError, match="NEW_EXTERNAL_AUDIT_RECEIPT_REQUIRED"):
        sync.audit(root, destination)
    assert not destination.exists()


@pytest.fixture
def coordinator(snapshot_case: dict, linux_guards, monkeypatch: pytest.MonkeyPatch) -> dict:
    sync.initialize(**snapshot_case)
    root = snapshot_case["root"]
    source = vendor(ALL_DAYS)
    captured = {}
    monkeypatch.setattr(parallel, "imports", lambda: (pool, daily, extension))
    monkeypatch.setattr(parallel, "vendor_lease", lambda path: nullcontext(111))
    monkeypatch.setattr(parallel, "fd_identity", lambda fd, path: {
        "path": str(path), "device": 1, "inode": fd,
    })

    def spawn(path: Path, request: dict, vendor_fd: int, writer_fd: int, deadline: float) -> dict:
        assert vendor_fd == 111 and writer_fd == 222
        assert request["personal_sync_source_sha256"] == pool.file_hash(Path(sync.__file__))
        assert request["module_sha256"] == pool.file_hash(Path(parallel.__file__))
        captured.update(path=path, request=request)
        returncodes = []
        for index, codes in enumerate(request["groups"]):
            attempted = parallel.run_assigned(daily, extension, source, root, codes, 3)
            assert all(row["state"] == "SUCCEEDED" for row in attempted)
            daily._write_receipt(path.parent / f"worker-{index}" / "result.json", {
                "state": "WORKER_COMPLETED", "assigned_codes": codes,
                "attempted_codes": [row["code"] for row in attempted],
            })
            returncodes.append(0)
        return {"timed_out": False, "returncodes": returncodes}

    monkeypatch.setattr(parallel, "spawn_groups", spawn)
    return {"root": root, "source": source, "captured": captured,
            "writer_lock_path": root.parent / "local" / "writer.lock",
            "vendor_lease_path": root.parent / "local" / "vendor.lock"}


def run_coordinator(case: dict, attempt_id: str) -> dict:
    return sync.collect_parallel(
        case["root"], vendor_lease_path=case["vendor_lease_path"],
        writer_lock_path=case["writer_lock_path"], batch_size=100,
        maximum_attempts=3, attempt_id=attempt_id,
    )


def test_personal_data_root_reuses_original_coordinator_and_actual_receipts(
    coordinator: dict,
) -> None:
    result = run_coordinator(coordinator, "batch1")
    assert coordinator["root"].name == "personal"
    assert result["status"] == "READY_FOR_SEAL"
    assert result["parallel_batch"]["new_actual_receipt_count"] == 2
    assert result["head_published"] is False
    request = coordinator["captured"]["request"]
    assert request["workers"] == 4
    assert sorted(code for group in request["groups"] for code in group) == sorted(
        request["selected_codes"]
    )
    with pytest.raises(FileExistsError):
        run_coordinator(coordinator, "batch1")


def test_parallel_resume_reuses_committed_success(coordinator: dict) -> None:
    root = coordinator["root"]
    first = sync.collect(root, coordinator["source"], batch_size=1, maximum_attempts=3)
    assert first["progress"]["completed"] == 1
    previous = root / "symbol-attempts" / "sh.510300" / "001.json"
    old_pin = daily.pin(previous)
    before = len(coordinator["source"].calls)
    result = run_coordinator(coordinator, "batch1")
    assert result["status"] == "READY_FOR_SEAL"
    assert daily.pin(previous) == old_pin
    assert result["parallel_batch"]["new_actual_receipt_count"] == 1
    assert all(call["code"] == "sh.600000" for call in coordinator["source"].calls[before:])


@pytest.mark.parametrize("missing_pin", [False, True])
def test_worker_rejects_personal_source_change_before_sdk(
    coordinator: dict, monkeypatch: pytest.MonkeyPatch, missing_pin: bool,
) -> None:
    run_coordinator(coordinator, "batch1")
    path = coordinator["captured"]["path"]
    request = pool.read_json(path)
    if missing_pin:
        del request["personal_sync_source_sha256"]
    else:
        request["personal_sync_source_sha256"] = "0" * 64
    path.write_text(json.dumps(request), encoding="utf-8")
    monkeypatch.setattr(parallel, "arm_worker", lambda *args: None)
    monkeypatch.setattr(os, "get_inheritable", lambda fd: True)
    monkeypatch.setattr(parallel, "locked_fd_identity", lambda fd, ignored: request[
        "vendor_lease" if fd == 111 else "writer_lease"
    ])
    with pytest.raises(ValueError, match="PERSONAL_SOURCE_CHANGED"):
        parallel.worker(path, parallel.sha(path), 0, 111, 222, request["parent_pid"],
                        request["pgid"], request["worker_deadline_at"])


def test_personal_worker_import_must_share_frozen_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel.importlib, "import_module", lambda name: SimpleNamespace(
        __file__=str(Path(sync.__file__).parent.parent / "wrong.py")
    ))
    with pytest.raises(ValueError, match="PERSONAL_SOURCE_IMPORT_ORIGIN_CHANGED"):
        parallel.personal_module()
