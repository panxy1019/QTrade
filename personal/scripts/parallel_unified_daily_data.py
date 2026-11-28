"""DATA-only bounded exec workers; original data math and durable receipts reused.

The coordinator owns the global vendor lease. Its same open description and the
original Service's inherited writer FD remain open in every exec worker. Workers
stay in the original process group, arm Linux PDEATHSIG, and never retry a socket.
This module neither seals, audits, publishes, nor grants account authority.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext, suppress
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

SCHEMA = "qtrade.unified-daily-parallel-batch.v1"
SOCKET_SECONDS, OUTER_SECONDS, CLEANUP_SECONDS = 30, 600, 15


def require(value, code):
    if not value:
        raise ValueError("UNIFIED_PARALLEL_" + code)


def stamp(text):
    value = datetime.fromisoformat(text)
    require(value.tzinfo is not None, "AWARE_CLOCK_REQUIRED")
    return value.astimezone(UTC)


def plain(path):
    require(
        path.is_absolute()
        and ".." not in path.parts
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "PLAIN_ABSOLUTE_PATH_REQUIRED",
    )


def sha(path):
    plain(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def partition(pending, batch_size, workers):
    require(type(workers) is int and workers in {2, 4}, "WORKER_BOUND")
    require(type(batch_size) is int and 1 <= batch_size <= 100, "BATCH_BOUND")
    require(
        type(pending) is list
        and len(pending) == len(set(pending))
        and all(
            type(code) is str and re.fullmatch(r"(?:sh|sz)\.[0-9]{6}", code)
            for code in pending
        ),
        "UNIQUE_PENDING_CODES_REQUIRED",
    )
    selected = pending[:batch_size]
    return selected, [
        selected[index::workers] for index in range(min(workers, len(selected)))
    ]


def imports():
    base = Path(__file__).resolve().parents[1]
    modules = []
    for name, relative in (
        ("qtrade.research.dynamic_pool", "src/qtrade/research/dynamic_pool.py"),
        (
            "qtrade.research.unified_daily_data",
            "src/qtrade/research/unified_daily_data.py",
        ),
        ("scripts.extend_dynamic_pool", "scripts/extend_dynamic_pool.py"),
    ):
        module = importlib.import_module(name)
        require(
            Path(module.__file__).resolve() == base / relative,
            "SOURCE_IMPORT_ORIGIN_CHANGED",
        )
        modules.append(module)
    return modules


@contextmanager
def vendor_lease(path):
    import fcntl

    plain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        # Never LOCK_UN a shared open description while an unreaped worker may
        # still hold it. The last close releases it, including after parent death.
        os.close(fd)


def fd_identity(fd, path):
    plain(path)
    value, physical = os.fstat(fd), path.stat()
    require(
        (value.st_dev, value.st_ino) == (physical.st_dev, physical.st_ino),
        "LEASE_FD_IDENTITY_CHANGED",
    )
    return {"path": str(path), "device": value.st_dev, "inode": value.st_ino}


def inherited_writer_fd(path):
    """Find only by fstat identity: never open a substitute or print other FDs."""

    plain(path)
    physical = path.stat()
    matches = []
    for name in os.listdir("/proc/self/fd"):
        try:
            fd = int(name)
            value = os.fstat(fd)
        except (OSError, ValueError):
            continue
        if (value.st_dev, value.st_ino) == (physical.st_dev, physical.st_ino):
            matches.append(fd)
    require(
        len(matches) == 1 and os.get_inheritable(matches[0]),
        "ONE_ACTUALLY_INHERITED_WRITER_FD_REQUIRED",
    )
    fd = matches[0]
    locked_fd_identity(fd, path)
    return fd


def locked_fd_identity(fd, path):
    """Same inode alone is insufficient: verify the inherited lock description."""
    import fcntl

    identity = fd_identity(fd, path)
    # An independent description must conflict; then this inherited description
    # must already be the owner. Do not silently replace a lost inherited lease.
    check = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ValueError("UNIFIED_PARALLEL_LEASE_DESCRIPTION_NOT_LOCKED")
    finally:
        os.close(check)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return identity


def parallel_preflight(service_root, target_day, attempt_id, writer_lock_path):
    """Read-only and stdlib-only; call before any metadata/SDK/write operation."""
    require(
        sys.platform == "linux"
        and os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
        "LINUX_DATA_ONLY_REQUIRED",
    )
    require(
        writer_lock_path is not None and os.getpgrp() == os.getpid(),
        "BOUNDED_LEADER_AND_WRITER_PATH_REQUIRED",
    )
    plain(service_root)
    require(
        date.fromisoformat(target_day).isoformat() == target_day
        and re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", attempt_id),
        "OUTER_ARGUMENTS_INVALID",
    )
    writer_fd = inherited_writer_fd(writer_lock_path)
    path = service_root / "attempts" / attempt_id / "request.json"
    plain(path)
    require(path.stat().st_size <= 4_000_000, "BOUNDED_OUTER_REQUEST_REQUIRED")
    outer = json.loads(path.read_bytes())
    require(
        outer.get("attempt_id") == attempt_id
        and outer.get("target_day") == target_day
        and outer.get("phase") == "COLLECT"
        and type(outer.get("timeout_seconds")) is int
        and outer["timeout_seconds"] == OUTER_SECONDS,
        "ORIGINAL_600S_REQUEST_REQUIRED",
    )
    started, now = stamp(outer["started_at"]), datetime.now(UTC)
    deadline = started + timedelta(seconds=OUTER_SECONDS)
    require(
        started <= now
        and CLEANUP_SECONDS < (deadline - now).total_seconds() <= OUTER_SECONDS,
        "NO_TIME_FOR_BOUNDED_BATCH",
    )
    return writer_fd, deadline


def arm_worker(parent_pid, pgid, deadline):
    require(sys.platform == "linux", "LINUX_WORKER_REQUIRED")
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    require(libc.prctl(1, signal.SIGKILL, 0, 0, 0) == 0, "PDEATHSIG_FAILED")
    # Covers parent death before prctl, while interpreter startup was in flight.
    require(
        os.getppid() == parent_pid and os.getpgrp() == pgid,
        "PARENT_OR_PROCESS_GROUP_CHANGED",
    )
    remaining = (stamp(deadline) - datetime.now(UTC)).total_seconds()
    require(0 < remaining <= OUTER_SECONDS, "WORKER_DEADLINE_EXPIRED")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(math.ceil(remaining))


def assignment(value):
    require(
        value.get("schema_version") == SCHEMA
        and value.get("live_trading_enabled") is False,
        "ASSIGNMENT_SCHEMA",
    )
    selected, groups = partition(
        value["selected_codes"], value["batch_size"], value["workers"]
    )
    require(
        selected == value["selected_codes"]
        and groups == value["groups"]
        and bool(selected),
        "ASSIGNMENT_OVERLAP_OR_WIDENING",
    )
    require(
        type(value["maximum_attempts"]) is int and 1 <= value["maximum_attempts"] <= 5,
        "ATTEMPT_BOUND",
    )
    require(
        type(value["parent_pid"]) is int and value["pgid"] == value["parent_pid"],
        "ORIGINAL_GROUP_LEADER_REQUIRED",
    )
    root = Path(value["root"])
    plain(root)
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", value["attempt_id"]), "ATTEMPT_ID")
    return root, groups


def personal_module():
    module = importlib.import_module("scripts.sync_personal_daily_data")
    require(
        Path(module.__file__).resolve() == Path(__file__).resolve().with_name(
            "sync_personal_daily_data.py"
        ),
        "PERSONAL_SOURCE_IMPORT_ORIGIN_CHANGED",
    )
    return module


def run_assigned(daily, extension, vendor, root, codes, maximum_attempts):
    """No retry or global recovery here: each code has exactly one owner."""
    context = nullcontext()
    if (root / "metadata-source.json").is_file():
        personal = personal_module()
        personal.verify_source(root)
        context = personal.metadata_cache(root)
    attempted = []
    with context:
        for code in codes:
            receipt = daily.extend_symbol(
                root,
                code,
                capture_partitioned=extension.capture_partitioned,
                vendor=vendor,
                maximum_attempts=maximum_attempts,
            )
            attempted.append(receipt)
            if receipt["state"] != "SUCCEEDED":
                break  # This process's SDK socket is retired after the first failure.
    return attempted


def worker(
    request_path, request_sha, index, vendor_fd, writer_fd, parent_pid, pgid, deadline
):
    require(
        sys.platform == "linux"
        and os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
        "LINUX_DATA_ONLY_REQUIRED",
    )
    # Arm before request NFS reads; argv fields must then match the pinned request.
    arm_worker(parent_pid, pgid, deadline)
    require(sha(request_path) == request_sha, "REQUEST_BYTES_CHANGED")
    request = json.loads(request_path.read_bytes())
    root, groups = assignment(request)
    require(
        request["parent_pid"] == parent_pid
        and request["pgid"] == pgid
        and request["worker_deadline_at"] == deadline,
        "WORKER_PARENT_ARGUMENT_CHANGED",
    )
    require(
        0 <= index < len(groups)
        and request["module_sha256"] == sha(Path(__file__).resolve()),
        "WORKER_OR_SOURCE_CHANGED",
    )
    require(
        request_path
        == root / "parallel-batches" / request["attempt_id"] / "request.json",
        "REQUEST_PATH_CHANGED",
    )
    for fd, kind in ((vendor_fd, "vendor"), (writer_fd, "writer")):
        require(os.get_inheritable(fd), "LEASE_FD_NOT_INHERITED")
        require(
            locked_fd_identity(fd, Path(request[kind + "_lease"]["path"]))
            == request[kind + "_lease"],
            "INHERITED_LEASE_CHANGED",
        )
    pool, daily, extension = imports()
    require(
        pool.file_hash(root / "contract.json") == request["contract_sha256"],
        "CONTRACT_CHANGED",
    )
    if (root / "metadata-source.json").is_file():
        require(request.get("personal_sync_source_sha256")
                == sha(Path(personal_module().__file__).resolve()), "PERSONAL_SOURCE_CHANGED")
    folder = request_path.parent / f"worker-{index}"
    result = {
        "schema_version": SCHEMA,
        "worker_index": index,
        "assigned_codes": groups[index],
        "pid": os.getpid(),
        "parent_pid": os.getppid(),
        "pgid": os.getpgrp(),
        "started_at": datetime.now(UTC).isoformat(),
        "state": "WORKER_ERROR",
        "attempted_codes": [],
        "live_trading_enabled": False,
    }
    try:
        socket.setdefaulttimeout(SOCKET_SECONDS)
        vendor = importlib.import_module("baostock")
        # The coordinator/global FD excludes all unrelated users. This private
        # per-worker lease reuses the existing login/logout/receipt code unchanged.
        local_lease = (
            Path(request["vendor_lease"]["path"]).parent
            / "parallel-session-leases"
            / request["attempt_id"]
            / f"{index}.lock"
        )
        with extension.data_vendor_session(vendor, root=root, lease_path=local_lease):
            attempted = run_assigned(
                daily,
                extension,
                vendor,
                root,
                groups[index],
                request["maximum_attempts"],
            )
            result["attempted_codes"] = [row["code"] for row in attempted]
            result["state"] = (
                "WORKER_COMPLETED"
                if all(row["state"] == "SUCCEEDED" for row in attempted)
                else "WORKER_STOPPED_AFTER_SYMBOL_FAILURE"
            )
    except Exception as error:
        result["error_type"] = type(error).__name__
        message = str(error)
        result["error_code"] = (
            message if re.fullmatch(r"[A-Z][A-Z0-9_]+", message) else None
        )
    result["finished_at"] = datetime.now(UTC).isoformat()
    daily._write_receipt(folder / "result.json", result)
    return 0 if result["state"] == "WORKER_COMPLETED" else 1


def stop_children(children, seconds=8):
    limit = time.monotonic() + seconds
    for child in children:
        if child.poll() is None:
            with suppress(ProcessLookupError):
                child.terminate()
    for child in children:
        try:
            child.wait(timeout=max(0, min(0.5, limit - time.monotonic())))
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                child.kill()
    for child in children:
        child.wait(timeout=max(0.01, limit - time.monotonic()))


@contextmanager
def cleanup_signals():
    def interrupted(number, frame):
        raise InterruptedError("UNIFIED_PARALLEL_COORDINATOR_SIGNAL")

    previous = {
        number: signal.signal(number, interrupted)
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM)
    }
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def spawn_groups(request_path, request, vendor_fd, writer_fd, monotonic_deadline):
    children, streams = [], []
    timed_out = False
    try:
        with cleanup_signals():
            for index in range(len(request["groups"])):
                if time.monotonic() >= monotonic_deadline:
                    timed_out = True
                    break
                stream = (request_path.parent / f"worker-{index}.log").open("xb")
                streams.append(stream)
                children.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-B",
                            "-m",
                            "scripts.parallel_unified_daily_data",
                            "--worker-request",
                            str(request_path),
                            "--request-sha256",
                            sha(request_path),
                            "--worker-index",
                            str(index),
                            "--vendor-fd",
                            str(vendor_fd),
                            "--writer-fd",
                            str(writer_fd),
                            "--expected-parent",
                            str(request["parent_pid"]),
                            "--expected-pgid",
                            str(request["pgid"]),
                            "--deadline-at",
                            request["worker_deadline_at"],
                        ],
                        cwd=Path(__file__).resolve().parents[1],
                        stdin=subprocess.DEVNULL,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        pass_fds=(vendor_fd, writer_fd),
                        start_new_session=False,
                        env={
                            **os.environ,
                            "LIVE_TRADING_ENABLED": "false",
                            "PYTHONDONTWRITEBYTECODE": "1",
                        },
                    )
                )
            while any(child.poll() is None for child in children):
                if time.monotonic() >= monotonic_deadline:
                    timed_out = True
                    break
                time.sleep(0.05)
    finally:
        stop_children(children)
        for stream in streams:
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
    return {
        "timed_out": timed_out,
        "returncodes": [child.returncode for child in children],
    }


def collect_parallel_batch(
    root,
    *,
    lease_path,
    writer_lock_path,
    batch_size,
    maximum_attempts,
    workers,
    attempt_id,
):
    require(
        sys.platform == "linux"
        and os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
        "LINUX_DATA_ONLY_REQUIRED",
    )
    partition([], batch_size, workers)
    require(
        type(maximum_attempts) is int and 1 <= maximum_attempts <= 5, "ATTEMPT_BOUND"
    )
    personal = personal_module() if (root / "metadata-source.json").is_file() else None
    if personal is None:
        writer_fd, outer_deadline = parallel_preflight(
            root.parents[1], root.name, attempt_id, writer_lock_path
        )
    else:
        writer_fd, outer_deadline = personal.parallel_preflight(root, attempt_id, writer_lock_path)
    require(
        not (root / "parallel-batches" / attempt_id / "request.json").exists(),
        "BATCH_ID_ALREADY_USED",
    )
    pool, daily, extension = imports()
    with vendor_lease(lease_path) as vendor_fd:
        daily.validate_extension_membership(root)
        # All recovery is under the global lease: an old descendant still holding
        # its inherited FD cannot race a new coordinator quarantining its output.
        if not (root / "manifest.json").exists() and (root / "candidates").exists():
            allowed = set(pool.read_json(root / "contract.json")["instruments"]) | {
                "sh.510300"
            }
            for candidate in (root / "candidates").iterdir():
                require(
                    candidate.name in allowed
                    and not candidate.is_symlink()
                    and candidate.is_dir(),
                    "UNPLANNED_CANDIDATE",
                )
                daily.recover_incomplete_symbol(root, candidate.name)
        progress = daily.extension_progress(root, maximum_attempts=maximum_attempts)
        target = root.name if personal is None else pool.read_json(root / "contract.json")["end"]
        require(progress["data_end"] == target, "VERSION_DATE_CHANGED")
        if progress["status"] != "IN_PROGRESS":
            return progress
        selected, groups = partition(progress["pending_symbols"], batch_size, workers)
        require(bool(groups), "NONEMPTY_BATCH_REQUIRED")
        before = {
            str(path): daily.pin(path)
            for code in selected
            for path in daily._receipts(root, code)
        }
        remaining = (outer_deadline - datetime.now(UTC)).total_seconds()
        require(
            CLEANUP_SECONDS < remaining <= OUTER_SECONDS, "NO_TIME_FOR_BOUNDED_BATCH"
        )
        monotonic_deadline = time.monotonic() + remaining - CLEANUP_SECONDS
        request = {
            "schema_version": SCHEMA,
            "root": str(root),
            "attempt_id": attempt_id,
            "selected_codes": selected,
            "groups": groups,
            "workers": workers,
            "batch_size": batch_size,
            "maximum_attempts": maximum_attempts,
            "parent_pid": os.getpid(),
            "pgid": os.getpgrp(),
            "contract_sha256": pool.file_hash(root / "contract.json"),
            "module_sha256": sha(Path(__file__).resolve()),
            "vendor_lease": fd_identity(vendor_fd, lease_path),
            "writer_lease": fd_identity(writer_fd, writer_lock_path),
            "worker_deadline_at": (outer_deadline - timedelta(seconds=5)).isoformat(),
            "live_trading_enabled": False,
            "source_math_changed": False,
        }
        if personal is not None:
            request["personal_sync_source_sha256"] = sha(Path(personal.__file__).resolve())
        assignment(request)
        folder = root / "parallel-batches" / attempt_id
        daily._write_receipt(folder / "request.json", request)
        outcome = spawn_groups(
            folder / "request.json", request, vendor_fd, writer_fd, monotonic_deadline
        )
        require(
            all(daily.pin(Path(name)) == value for name, value in before.items()),
            "PRIOR_RECEIPT_CHANGED",
        )
        attempted = []
        for code in selected:
            added = [
                path for path in daily._receipts(root, code) if str(path) not in before
            ]
            require(len(added) <= 1, "MORE_THAN_ONE_ATTEMPT_PER_ASSIGNED_CODE")
            for path in added:
                receipt = pool.read_json(path)
                require(receipt.get("code") == code, "ACTUAL_RECEIPT_CODE_CHANGED")
                attempted.append(receipt)
        progress = daily.extension_progress(root, maximum_attempts=maximum_attempts)
        failed = outcome["timed_out"] or any(
            code != 0 for code in outcome["returncodes"]
        )
        for index, returncode in enumerate(outcome["returncodes"]):
            path = folder / f"worker-{index}" / "result.json"
            if returncode == 0:
                result = pool.read_json(path)
                require(
                    result.get("state") == "WORKER_COMPLETED"
                    and result.get("assigned_codes") == groups[index]
                    and result.get("attempted_codes") == groups[index],
                    "WORKER_SUCCESS_NOT_PHYSICAL",
                )
                require(
                    all(
                        any(
                            receipt["code"] == code and receipt["state"] == "SUCCEEDED"
                            for receipt in attempted
                        )
                        for code in groups[index]
                    ),
                    "SUCCESSFUL_WORKER_MISSING_ACTUAL_RECEIPT",
                )
        outcome.update(
            {
                "schema_version": SCHEMA,
                "request_sha256": sha(folder / "request.json"),
                "new_actual_receipt_count": len(attempted),
                "live_trading_enabled": False,
            }
        )
        daily._write_receipt(folder / "result.json", outcome)
        progress["batch_attempts"] = attempted
        progress["parallel_batch"] = outcome
        if failed and progress["status"] != "BLOCKED":
            progress["status"] = "RETRY_REQUIRED"
            progress["error_code"] = (
                "PARALLEL_WORKER_TIMEOUT"
                if outcome["timed_out"]
                else "PARALLEL_WORKER_FAILED"
            )
        return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-request", type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--worker-index", type=int, required=True)
    parser.add_argument("--vendor-fd", type=int, required=True)
    parser.add_argument("--writer-fd", type=int, required=True)
    parser.add_argument("--expected-parent", type=int, required=True)
    parser.add_argument("--expected-pgid", type=int, required=True)
    parser.add_argument("--deadline-at", required=True)
    args = parser.parse_args()
    return worker(
        args.worker_request,
        args.request_sha256,
        args.worker_index,
        args.vendor_fd,
        args.writer_fd,
        args.expected_parent,
        args.expected_pgid,
        args.deadline_at,
    )


if __name__ == "__main__":
    raise SystemExit(main())
