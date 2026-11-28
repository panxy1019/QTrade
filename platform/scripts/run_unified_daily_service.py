"""Single-writer, bounded post-close collection; this grants no trading authority.

Reuse/gap audit: Calendar supplies the verified horizon and 16:30 Shanghai cutoff;
atomic_json supplies durable publications; the existing Qlib service supplies the
child/flock pattern. Its missed-session/forward admission rule cannot be reused:
this independent data service must backfill every missing session in order. vn.py
gateways provide neither immutable research acceptance nor this data-only schedule.
Commands are explicit argv arrays, never shell text. Only an independent auditor's
QUALIFIED result with physical pins may replace current.json.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from typing import Any, BinaryIO
from urllib.parse import urlsplit
from uuid import uuid4

from qtrade.monitoring.data_freshness import Calendar
from scripts.atomic_json import write_json_atomic

REPO = Path(__file__).resolve().parents[1]
PREFIX = "qtrade.unified-daily."
AUTHORITY = {
    "mode": "data_only", "live_trading_enabled": False,
    "historical_pit_certified": False, "external_order_transmission": False,
    "paper_authority": False,
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    if os.name != "nt":
        write_json_atomic(path, value)
        return
    # Windows has no directory fsync. Production uses the unchanged Linux writer.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write((json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or path.stat().st_size > 4_000_000:
        raise ValueError("SERVICE_JSON_PATH_OR_SIZE_INVALID")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("SERVICE_JSON_OBJECT_REQUIRED")
    return value


def instant(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("SERVICE_AWARE_CLOCK_REQUIRED")
    return result.astimezone(UTC)


def require_local_lock_root(path: Path) -> None:
    """Do not silently relocate a singleton flock onto an NFS/service mount."""
    if os.name == "nt":
        return
    mounts = Path("/proc/self/mountinfo")
    if not mounts.is_file():
        raise ValueError("SERVICE_LOCAL_LOCK_FILESYSTEM_UNVERIFIABLE")
    candidates = []
    for line in mounts.read_text(encoding="utf-8").splitlines():
        left, right = line.split(" - ", 1)
        fields = left.split()
        mount = Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), fields[4]))
        if path.resolve().is_relative_to(mount):
            candidates.append((len(str(mount)), right.split()[0]))
    filesystem = max(candidates)[1] if candidates else "unknown"
    if (filesystem == "unknown" or filesystem.startswith(("nfs", "cifs", "smb", "ceph",
                                                          "9p", "gluster", "fuse"))):
        raise ValueError("SERVICE_LOCAL_LOCK_FILESYSTEM_REQUIRED")


@contextlib.contextmanager
def writer_lease(path: Path) -> Iterator[BinaryIO]:
    """Reuse the local downloader's Windows lease; Linux always uses flock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield handle
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield handle


def next_missing(calendar: Calendar, after: str, now: datetime) -> str | None:
    """The earliest missing closed session, including missed historical sessions."""
    if now.tzinfo is None:
        raise ValueError("SERVICE_AWARE_CLOCK_REQUIRED")
    last = date.fromisoformat(after)
    if not calendar.is_open(last):
        raise ValueError("SERVICE_BASELINE_TRADING_SESSION_REQUIRED")
    expected = calendar.expected(now, "daily").date()
    if last > expected:
        raise ValueError("SERVICE_CURRENT_AHEAD_OF_CLOSED_SESSION")
    candidate = last + timedelta(days=1)
    while candidate <= expected:
        if calendar.is_open(candidate):
            return candidate.isoformat()
        candidate += timedelta(days=1)
    return None


def exchange_source(source: Any) -> bool:
    if not isinstance(source, str):
        return False
    try:
        parsed = urlsplit(source)
        return (parsed.scheme == "https" and parsed.hostname in {
            "sse.com.cn", "www.sse.com.cn", "szse.cn", "www.szse.cn",
        } and parsed.username is None and parsed.password is None
                and parsed.port in {None, 443})
    except ValueError:
        return False


def load_config(path: Path) -> dict[str, Any]:
    value = read_json(path)
    if value.get("schema_version") != PREFIX + "config.v1":
        raise ValueError("SERVICE_CONFIG_SCHEMA_INVALID")
    for name in ("command_argv", "audit_argv"):
        args = value.get(name)
        if (not isinstance(args, list) or not args or len(args) > 100
                or any(not isinstance(arg, str) or not arg or len(arg) > 8000 for arg in args)):
            raise ValueError("SERVICE_ARGV_INVALID")
    bounds = {
        "batch_size": (1, 100, 20), "heartbeat_seconds": (1, 20, 10),
        "step_timeout_seconds": (1, 3600, 600),
        "audit_timeout_seconds": (1, 14400, 3600),
        "backoff_initial_seconds": (1, 3600, 60),
        "backoff_max_seconds": (1, 86400, 3600),
        "max_consecutive_failures": (1, 10, 3),
        "max_stagnant_batches": (1, 10, 3), "batch_interval_seconds": (0, 300, 1),
    }
    for key, (minimum, maximum, default) in bounds.items():
        value.setdefault(key, default)
        if type(value[key]) is not int or not minimum <= value[key] <= maximum:
            raise ValueError("SERVICE_CONFIG_BOUNDS_INVALID")
    calendar_path = Path(value["calendar_path"])
    if not calendar_path.is_absolute() or file_hash(calendar_path) != value["calendar_sha256"]:
        raise ValueError("SERVICE_CALENDAR_PIN_INVALID")
    calendar = Calendar(calendar_path)
    sources = calendar.document.get("sources", [])
    if (calendar.document.get("timezone") != "Asia/Shanghai"
            or not isinstance(sources, list) or not sources
            or not all(exchange_source(source) for source in sources)):
        raise ValueError("SERVICE_EXCHANGE_CALENDAR_SOURCE_REQUIRED")
    date.fromisoformat(value["start_after"])
    return value


class Service:
    def __init__(self, root: Path, runtime: Path, config: dict[str, Any], *,
                 lease: BinaryIO | None = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(UTC)):
        self.root, self.runtime = root.resolve(), runtime.resolve()
        if self.root == self.runtime or self.runtime.is_relative_to(self.root):
            raise ValueError("SERVICE_LOCK_REQUIRES_SEPARATE_LOCAL_RUNTIME")
        self.config, self.lease, self.clock = config, lease, clock
        self.public = self.root / "public"
        self.state_path = self.root / "schedule/state.json"
        self.calendar = Calendar(Path(config["calendar_path"]))
        self.stop = Event()
        self.state = (read_json(self.state_path) if self.state_path.exists() else {
            "schema_version": PREFIX + "schedule.v1", "config_sha256": identity(config),
            "attempt_total": 0, "targets": {}, "active_attempt": None,
            "last_observed_at": None, "last_error": None, "progress": {},
        })
        if self.state.get("config_sha256") != identity(config):
            raise ValueError("SERVICE_PERSISTED_CONFIG_CHANGED")
        self.recover_publication()
        self.current = (read_json(self.public / "current.json")
                        if (self.public / "current.json").exists() else None)
        if self.current is not None:
            catalog_path = self.public / "catalog.json"
            if (self.current.get("schema_version") != PREFIX + "current.v1"
                    or any(self.current.get(key) != value for key, value in AUTHORITY.items())
                    or file_hash(catalog_path) != self.current.get("catalog_sha256")):
                raise ValueError("SERVICE_RETAINED_CURRENT_BINDING_INVALID")
            self.qualified({"status": "QUALIFIED", "target_day": self.current["data_end"],
                            "current": self.current, "catalog": read_json(catalog_path)},
                           self.current["data_end"])

    def now(self) -> datetime:
        value = self.clock()
        if value.tzinfo is None:
            raise ValueError("SERVICE_AWARE_CLOCK_REQUIRED")
        value = value.astimezone(UTC)
        previous = self.state.get("last_observed_at")
        if previous and value < instant(previous):
            raise ValueError("SERVICE_WALL_CLOCK_REGRESSION")
        self.state["last_observed_at"] = value.isoformat()
        return value

    def save(self) -> None:
        write_json(self.state_path, self.state)

    def health(self, state: str, *, target: str | None = None,
               child_pid: int | None = None) -> dict[str, Any]:
        now = self.now()
        record = self.state["targets"].get(target, {})
        current = self.current
        value = {
            **AUTHORITY, "schema_version": PREFIX + "health.v1",
            "service": "unified-stock-daily", "state": state,
            "heartbeat_at": now.isoformat(), "generated_at": now.isoformat(),
            "heartbeat_ttl_seconds": 60, "target_day": target,
            "expected_complete_day": self.calendar.expected(now, "daily").date().isoformat(),
            "baseline_data_end": self.config["start_after"],
            "last_qualified_day": current["data_end"] if current else None,
            "current_version_id": current["version_id"] if current else None,
            "universe_count": current["universe_count"] if current else None,
            "qualification": "QUALIFIED_CURRENT" if current else "NO_QUALIFIED_CURRENT",
            "attempt_total": self.state["attempt_total"],
            "target_attempts": record.get("attempts", 0),
            "consecutive_failures": record.get("failures", 0),
            "failure_events_since_progress_fix": record.get("failure_events_since_progress_fix"),
            "failure_events_since_progress_fix_started_at": record.get(
                "failure_events_since_progress_fix_started_at"),
            "partial_progress_events_since_progress_fix": record.get(
                "partial_progress_events_since_progress_fix"),
            "failure_event_counter_scope": "PHYSICAL_SYMBOL_PROGRESS_FIX_EVENTS_ONLY",
            "last_attempt_id": self.state.get("last_attempt_id"), "child_pid": child_pid,
            "retry_not_before": record.get("retry_not_before"),
            "last_error": self.state.get("last_error"),
            "progress": self.state.get("progress", {}),
            "operation": "RETROSPECTIVE_DATA_EXTENSION",
        }
        write_json(self.public / "health.json", value)
        self.save()
        return value

    def recover_publication(self) -> None:
        path = self.root / "schedule/publication.json"
        if not path.exists():
            return
        transaction = read_json(path)
        current_path, catalog_path = self.public / "current.json", self.public / "catalog.json"
        actual = file_hash(current_path) if current_path.exists() else None
        if actual == transaction["new_current_sha256"]:
            write_json(catalog_path, transaction["new_catalog"])
        elif actual == transaction["old_current_sha256"]:
            if transaction["old_catalog"] is None:
                catalog_path.unlink(missing_ok=True)
            else:
                write_json(catalog_path, transaction["old_catalog"])
        else:
            raise ValueError("SERVICE_PUBLICATION_RECOVERY_CAS_FAILED")
        path.unlink()

    def qualified(self, result: dict[str, Any], target: str
                  ) -> tuple[dict[str, Any], dict[str, Any]]:
        current, catalog = result["current"], result["catalog"]
        if (result.get("status") != "QUALIFIED" or result.get("target_day") != target
                or current.get("data_end") != target
                or type(current.get("universe_count")) is not int
                or current["universe_count"] < 1
                or current["universe_count"] != catalog.get("universe_count")
                or not isinstance(current.get("version_id"), str) or not current["version_id"]
                or not isinstance(catalog.get("sources"), list)
                or not re.fullmatch(r"[0-9a-f]{64}", catalog.get("members_sha256", ""))):
            raise ValueError("SERVICE_QUALIFIED_IDENTITY_INVALID")
        if instant(current["qualified_at"]) > self.now():
            raise ValueError("SERVICE_FUTURE_QUALIFICATION_CLOCK")
        dataset = Path(current["dataset_root"])
        if not dataset.is_absolute() or not dataset.resolve().is_relative_to(self.root):
            raise ValueError("SERVICE_QUALIFIED_ROOT_OUTSIDE_SERVICE")
        for kind in ("manifest", "acceptance", "contract"):
            path = Path(current[kind + "_path"])
            if (not path.is_absolute() or not path.resolve().is_relative_to(dataset.resolve())
                    or path.is_symlink() or any(parent.is_symlink() for parent in path.parents)
                    or file_hash(path) != current[kind + "_sha256"]):
                raise ValueError("SERVICE_QUALIFIED_PHYSICAL_PIN_MISMATCH")
        acceptance = read_json(Path(current["acceptance_path"]))
        if (acceptance.get("state") != "PASSED"
                or acceptance.get("formal_experiments_allowed") is not True
                or acceptance.get("historical_pit_certified") is not False
                or acceptance.get("manifest_sha256") != current["manifest_sha256"]
                or acceptance.get("contract_sha256") != current["contract_sha256"]):
            raise ValueError("SERVICE_INDEPENDENT_ACCEPTANCE_REQUIRED")
        current = {**current, **AUTHORITY, "schema_version": PREFIX + "current.v1"}
        catalog = {**catalog, **AUTHORITY, "schema_version": PREFIX + "catalog.v1",
                   "version_id": current["version_id"], "data_end": target,
                   "generated_at": current["qualified_at"],
                   "qualification": "INDEPENDENTLY_ACCEPTED"}
        return current, catalog

    def publish(self, result: dict[str, Any], target: str) -> None:
        current, catalog = self.qualified(result, target)
        current_path, catalog_path = self.public / "current.json", self.public / "catalog.json"
        old_hash = file_hash(current_path) if current_path.exists() else None
        if (read_json(current_path) if current_path.exists() else None) != self.current:
            raise ValueError("SERVICE_CURRENT_HEAD_CAS_FAILED")
        pending = self.root / "schedule/pending-catalog.json"
        write_json(pending, catalog)
        current["catalog_sha256"] = file_hash(pending)
        next_path = self.root / "schedule/pending-current.json"
        write_json(next_path, current)
        transaction = {
            "old_current_sha256": old_hash,
            "new_current_sha256": file_hash(next_path), "new_catalog": catalog,
            "old_catalog": read_json(catalog_path) if catalog_path.exists() else None,
        }
        intent = self.root / "schedule/publication.json"
        write_json(intent, transaction)
        if (file_hash(current_path) if current_path.exists() else None) != old_hash:
            raise ValueError("SERVICE_CURRENT_HEAD_CAS_FAILED")
        try:
            write_json(catalog_path, catalog)
            write_json(current_path, current)  # Commit: the head is always written last.
            self.current = current
            intent.unlink()
        except OSError:
            self.recover_publication()
            self.current = read_json(current_path) if current_path.exists() else None
            raise

    def collection_checkpoint(self, target: str) -> dict[str, Any] | None:
        """Read immutable successful receipts, never trust a child's progress count.

        Metadata initialization has no stable version yet and receives no symbol
        progress credit. Full source/Parquet quality remains the independent
        sealing and audit gate; this check is only bounded scheduling evidence.
        """
        from qtrade.research import unified_daily_data as daily

        root = self.root / "versions" / target
        if not root.exists():
            return None
        if any(path.is_symlink() for path in (root, *root.parents)):
            raise ValueError("SERVICE_CHECKPOINT_PATH_ALIAS")
        contract = read_json(root / "contract.json")
        instruments = contract["instruments"]
        codes = ["sh.510300", *instruments]
        if (contract["end"] != target or contract["sessions"][-1] != target
                or type(instruments) is not list or len(codes) != len(set(codes))
                or any(type(code) is not str or re.fullmatch(r"(?:sh|sz)\.[0-9]{6}", code)
                       is None for code in codes)
                or daily.pool.digest({k: v for k, v in contract.items() if k != "dataset_id"})
                != contract["dataset_id"]):
            raise ValueError("SERVICE_CHECKPOINT_TARGET_CONTRACT")
        maximum = self.config.get("max_attempts_per_symbol", 3)
        if type(maximum) is not int or not 1 <= maximum <= 5:
            raise ValueError("SERVICE_CHECKPOINT_ATTEMPT_BOUND")
        progress = daily.extension_progress(root, maximum_attempts=maximum)["progress"]
        completed = {}
        for code in codes:
            for path in daily._receipts(root, code):
                receipt = read_json(path)
                if receipt.get("state") != "SUCCEEDED":
                    continue
                if (code in completed or receipt.get("code") != code
                        or type(receipt.get("attempt")) is not int
                        or receipt["attempt"] != int(path.stem)
                        or not 1 <= receipt["attempt"] <= maximum
                        or receipt.get("source_policy") not in {
                            "VERIFIED_ANNUAL_REUSE", "FULL_HISTORY_PAIR"}
                        or any(p.is_symlink() for p in (path, *path.parents))):
                    raise ValueError("SERVICE_CHECKPOINT_RECEIPT_IDENTITY")
                completed[code] = {"path": path.relative_to(root).as_posix(),
                                   "sha256": file_hash(path)}
        if progress["completed"] != len(completed) or progress["total"] != len(codes):
            raise ValueError("SERVICE_CHECKPOINT_PHYSICAL_COUNT")
        checkpoint = {"target_day": target, "dataset_id": contract["dataset_id"],
                      "contract_sha256": file_hash(root / "contract.json"),
                      "total": len(codes), "completed": completed, "failed": progress["failed"]}
        saved = self.state["targets"][target].get("symbol_checkpoint")
        if saved is not None and (any(saved[key] != checkpoint[key] for key in (
                "target_day", "dataset_id", "contract_sha256", "total"))
                or saved["completed"] > len(completed)
                or saved["completed"] == len(completed)
                and saved["receipts_sha256"] != identity(completed)):
            raise ValueError("SERVICE_CHECKPOINT_PERSISTED_REGRESSION")
        return checkpoint

    def checkpoint_progress(self, target: str, before: dict[str, Any] | None,
                            after: dict[str, Any] | None, result: dict[str, Any]) -> bool:
        """Credit only new same-contract physical commits; never qualify a dataset."""
        if after is None:
            return False
        binding = ("target_day", "dataset_id", "contract_sha256", "total")
        if before is not None and any(before[key] != after[key] for key in binding):
            raise ValueError("SERVICE_CHECKPOINT_CONTRACT_CHANGED")
        prior = before["completed"] if before is not None else {}
        if any(after["completed"].get(code) != pin for code, pin in prior.items()):
            raise ValueError("SERVICE_CHECKPOINT_SUCCESS_REMOVED_OR_CHANGED")
        summary = {key: after[key] for key in binding}
        summary.update(completed=len(after["completed"]),
                       receipts_sha256=identity(after["completed"]))
        saved = self.state["targets"][target].get("symbol_checkpoint")
        if saved is not None and (any(saved[key] != summary[key] for key in binding)
                or saved["completed"] > summary["completed"]
                or saved["completed"] == summary["completed"]
                and saved["receipts_sha256"] != summary["receipts_sha256"]):
            raise ValueError("SERVICE_CHECKPOINT_PERSISTED_REGRESSION")
        progress = result.get("progress", {})
        if (result.get("target_day") != target or result.get("data_end") != target
                or result.get("dataset_id") != after["dataset_id"]
                or result.get("dataset_root") != str((self.root / "versions" / target).resolve())
                or any(type(progress.get(key)) is not int
                       for key in ("completed", "total", "failed"))
                or (progress["completed"], progress["total"], progress["failed"])
                != (summary["completed"], summary["total"], after["failed"])):
            raise ValueError("SERVICE_CHECKPOINT_CHILD_PROGRESS_MISMATCH")
        root = self.root / "versions" / target
        contract = read_json(root / "contract.json")
        from qtrade.research import dynamic_pool as pool

        for code in after["completed"].keys() - prior.keys():
            receipt = read_json(root / after["completed"][code]["path"])
            for basis, flag in (("raw", "3"), ("hfq", "1")):
                path = root / "raw" / code / (basis + ".json")
                if any(p.is_symlink() for p in (path, *path.parents)):
                    raise ValueError("SERVICE_CHECKPOINT_SOURCE_ALIAS")
                source = read_json(path)
                pool._source_rows(source, code=code, start=contract["start"],
                                  end=target, adjustflag=flag)
                if (type(receipt["source_rows"][basis]) is not int
                        or receipt["source_rows"][basis] != len(source["rows"])):
                    raise ValueError("SERVICE_CHECKPOINT_SOURCE_ROW_COUNT")
            output = root / ("benchmark" if code == "sh.510300" else "daily") / (code + ".parquet")
            if (not output.is_file() or output.stat().st_size == 0
                    or any(p.is_symlink() for p in (output, *output.parents))):
                raise ValueError("SERVICE_CHECKPOINT_MATERIALIZATION_MISSING")
        self.state["targets"][target]["symbol_checkpoint"] = summary
        return len(after["completed"]) > len(prior)

    def fail(self, target: str, code: str, attempt_id: str, *, progressed: bool = False) -> None:
        now = self.now()
        record = self.state["targets"].setdefault(target, {})
        # Legacy lifetime failures cannot be recovered from its consecutive
        # counter. Keep that observation explicit, and count every new event.
        record.setdefault("legacy_consecutive_failures_at_progress_fix", record.get("failures", 0))
        record.setdefault("failure_events_since_progress_fix_started_at", now.isoformat())
        record["failure_events_since_progress_fix"] = record.get(
            "failure_events_since_progress_fix", 0) + 1
        if progressed:
            record["partial_progress_events_since_progress_fix"] = record.get(
                "partial_progress_events_since_progress_fix", 0) + 1
        record["failures"] = 0 if progressed else record.get("failures", 0) + 1
        delay = min(self.config["backoff_max_seconds"],
                    self.config["backoff_initial_seconds"] * 2 ** max(0, record["failures"] - 1))
        record["retry_not_before"] = (now + timedelta(seconds=delay)).isoformat()
        record["blocked"] = (record.get("blocked", False)
                             or record["failures"] >= self.config["max_consecutive_failures"])
        self.state["last_error"] = {"code": code, "attempt_id": attempt_id,
                                    "at": now.isoformat(), "physical_symbol_progress": progressed}
        self.state["active_attempt"] = None
        self.save()

    def recover_interrupted(self) -> None:
        active = self.state.get("active_attempt")
        if active:
            # The inherited flock excludes recovery while the old child still runs.
            # Unknown end/returncode stays unknown; no synthetic success or heartbeat.
            write_json(self.root / "attempts" / active["attempt_id"] / "recovered.json", {
                "status": "INTERRUPTED_OUTCOME_UNKNOWN", "observed_at": self.now().isoformat(),
                "original_attempt": active, "returncode": None,
            })
            self.fail(active["target_day"], "INTERRUPTED_OUTCOME_UNKNOWN", active["attempt_id"])

    def child(self, target: str, phase: str) -> dict[str, Any]:
        record = self.state["targets"].setdefault(target, {})
        attempt_id = uuid4().hex
        folder = self.root / "attempts" / attempt_id
        folder.mkdir(parents=True)
        result_path = folder / "result.json"
        template = {"service_root": str(self.root), "target_day": target,
                    "batch_size": str(self.config["batch_size"]), "attempt_id": attempt_id,
                    "result_path": str(result_path),
                    "current_path": str(self.public / "current.json")}
        command = [arg.format_map(template) for arg in self.config[
            "audit_argv" if phase == "AUDIT" else "command_argv"]]
        timeout = self.config["audit_timeout_seconds" if phase == "AUDIT"
                              else "step_timeout_seconds"]
        started = self.now()
        attempt = {"attempt_id": attempt_id, "target_day": target, "phase": phase,
                   "started_at": started.isoformat(), "argv": command,
                   "timeout_seconds": timeout}
        write_json(folder / "request.json", attempt)
        self.state["attempt_total"] += 1
        self.state["last_attempt_id"] = attempt_id
        self.state["active_attempt"] = attempt
        record["attempts"] = record.get("attempts", 0) + 1
        record["retry_not_before"] = (started + timedelta(
            seconds=timeout + self.config["backoff_initial_seconds"])).isoformat()
        self.save()  # Persist a bounded retry deadline before attempting to spawn.
        began = time.monotonic()
        child = None
        outcome = "COMPLETED"
        failure = None
        try:
            kwargs: dict[str, Any] = {"start_new_session": os.name != "nt"}
            if os.name != "nt" and self.lease is not None:
                kwargs["pass_fds"] = (self.lease.fileno(),)
            with (folder / "output.log").open("xb") as output:
                launch = (command if os.name == "nt" else [
                    sys.executable, "-m", "scripts.run_unified_daily_service",
                    "--bounded-exec", str(folder / "request.json")])
                child = subprocess.Popen(launch,
                    cwd=REPO, env={**os.environ, "LIVE_TRADING_ENABLED": "false",
                                   "PYTHONPATH": str(REPO / "src")},
                    stdout=output, stderr=subprocess.STDOUT, **kwargs)
                while child.poll() is None:
                    self.health("RUNNING", target=target, child_pid=child.pid)
                    remaining = timeout - (time.monotonic() - began)
                    if remaining <= 0 or self.stop.is_set():
                        outcome = "TIMEOUT" if remaining <= 0 else "STOP_REQUESTED"
                        break
                    self.stop.wait(min(self.config["heartbeat_seconds"], remaining))
                if (os.name != "nt" and child.returncode == -signal.SIGALRM
                        and time.monotonic() - began >= timeout):
                    outcome = "TIMEOUT"
        except BaseException as error:
            outcome = "SPAWN_FAILED" if child is None else "PARENT_ERROR"
            failure = {"exception_type": type(error).__name__,
                       "errno": getattr(error, "errno", None)}
            raise
        finally:
            if child is not None and child.poll() is None:
                if outcome == "COMPLETED":
                    outcome = "PARENT_ERROR"
                terminate_child(child)
            write_json(folder / "outcome.json", {
                "attempt_id": attempt_id, "status": outcome,
                "returncode": child.returncode if child else None,
                "failure": failure,
                "observed_end_at": self.clock().isoformat(),
                "elapsed_monotonic_seconds": time.monotonic() - began,
            })
        if outcome != "COMPLETED":
            raise ValueError("SERVICE_CHILD_" + outcome)
        if child is None or child.returncode != 0:
            raise ValueError("SERVICE_CHILD_NONZERO_EXIT")
        result = read_json(result_path)
        if result.get("target_day") != target:
            raise ValueError("SERVICE_CHILD_TARGET_MISMATCH")
        return result

    def cycle(self) -> dict[str, Any]:
        if os.environ.get("LIVE_TRADING_ENABLED", "false").strip().lower() != "false":
            raise ValueError("LIVE_TRADING_MUST_REMAIN_DISABLED")
        after = self.current["data_end"] if self.current else self.config["start_after"]
        target = next_missing(self.calendar, after, self.now())
        if target is None:
            return self.health("WAITING")
        record = self.state["targets"].setdefault(target, {})
        if record.get("blocked"):
            return self.health("BLOCKED", target=target)
        if record.get("retry_not_before") and self.now() < instant(record["retry_not_before"]):
            return self.health("RETRY_WAIT", target=target)
        try:
            phase = record.get("phase", "COLLECT")
            checkpoint = self.collection_checkpoint(target) if phase == "COLLECT" else None
            result = self.child(target, phase)
            status = result.get("status")
            progressed = False
            if phase == "COLLECT" and status in {"IN_PROGRESS", "RETRY_REQUIRED"}:
                progressed = self.checkpoint_progress(
                    target, checkpoint, self.collection_checkpoint(target), result)
            if isinstance(result.get("progress"), dict):
                self.state["progress"] = result["progress"]
            if phase == "AUDIT":
                if status != "QUALIFIED":
                    raise ValueError("SERVICE_AUDITOR_DID_NOT_QUALIFY")
                self.publish(result, target)
                record["completed_at"] = self.now().isoformat()
            elif status == "READY_FOR_AUDIT":
                record["phase"] = "AUDIT"
            elif status == "IN_PROGRESS":
                progress_hash = (record["symbol_checkpoint"]["receipts_sha256"]
                                 if record.get("symbol_checkpoint") is not None
                                 else identity(result.get("progress", {})))
                stagnant = record.get("stagnant_batches", 0) + 1 if record.get(
                    "progress_sha256") == progress_hash else 0
                record.update(progress_sha256=progress_hash, stagnant_batches=stagnant)
                if stagnant >= self.config["max_stagnant_batches"]:
                    record["blocked"] = True
                    raise ValueError("SERVICE_NO_PROGRESS_LIMIT")
            elif status == "BLOCKED":
                record["blocked"] = True
                code = result.get("error_code", "SERVICE_CORE_BLOCKED")
                raise ValueError(code if isinstance(code, str) and re.fullmatch(
                    r"[A-Z][A-Z0-9_]{0,99}", code) else "SERVICE_CORE_BLOCKED")
            elif status == "RETRY_REQUIRED":
                code = result.get("error_code", "SERVICE_CORE_RETRY_REQUIRED")
                if progressed:
                    self.fail(target, code if isinstance(code, str) and re.fullmatch(
                        r"[A-Z][A-Z0-9_]{0,99}", code) else "SERVICE_CORE_RETRY_REQUIRED",
                        self.state.get("last_attempt_id", "not-started"), progressed=True)
                    return self.health("RETRY_WAIT", target=target)
                raise ValueError(code if isinstance(code, str) and re.fullmatch(
                    r"[A-Z][A-Z0-9_]{0,99}", code) else "SERVICE_CORE_RETRY_REQUIRED")
            else:
                raise ValueError("SERVICE_COLLECTOR_RESULT_INVALID")
            record["failures"] = 0
            record["retry_not_before"] = None
            self.state["active_attempt"] = None
            self.save()
            return self.health("WAITING" if status == "QUALIFIED" else "RUNNING", target=target)
        except (OSError, ValueError, KeyError, TypeError) as error:
            code = str(error)
            if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,99}", code):
                code = "SERVICE_ATTEMPT_FAILED"
            self.fail(target, code, self.state.get("last_attempt_id", "not-started"))
            return self.health("BLOCKED" if record.get("blocked") else "RETRY_WAIT", target=target)


def terminate_child(child: subprocess.Popen[Any]) -> None:
    with contextlib.suppress(ProcessLookupError):
        if os.name == "nt":
            child.terminate()
        else:
            os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            if os.name == "nt":
                child.kill()
            else:
                os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=5)


def bounded_exec(path: Path) -> None:
    """The Linux alarm survives exec and parent death; the inherited lease survives too."""
    request = read_json(path)
    os.environ["LIVE_TRADING_ENABLED"] = "false"
    if os.name != "nt":
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(math.ceil(request["timeout_seconds"]))
    os.execvpe(request["argv"][0], request["argv"], os.environ)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounded-exec", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--service-root", type=Path)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--initialize-from", type=Path,
                        help="One-time install of an independently QUALIFIED result")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--serve", action="store_true")
    args = parser.parse_args(argv)
    if args.bounded_exec:
        bounded_exec(args.bounded_exec)
        return 1
    if (not all((args.service_root, args.runtime_root, args.config))
            or not (args.once or args.serve)):
        parser.error("--service-root, --runtime-root, --config and --once/--serve are required")
    if os.environ.get("LIVE_TRADING_ENABLED", "false").strip().lower() != "false":
        raise ValueError("LIVE_TRADING_MUST_REMAIN_DISABLED")
    config = load_config(args.config)
    require_local_lock_root(args.runtime_root)
    with writer_lease(args.runtime_root / "unified-daily.lock") as lease:
        service = Service(args.service_root, args.runtime_root, config, lease=lease)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: service.stop.set())
        service.recover_interrupted()
        if args.initialize_from:
            if service.current is not None:
                raise ValueError("SERVICE_INITIAL_CURRENT_ALREADY_EXISTS")
            result = read_json(args.initialize_from)
            target = result["target_day"]
            if target > service.calendar.expected(service.now(), "daily").date().isoformat():
                raise ValueError("SERVICE_INITIAL_CURRENT_NOT_CLOSED")
            service.publish(result, target)
        while not service.stop.is_set():
            health = service.cycle()
            if args.once:
                print(json.dumps(health, ensure_ascii=False))
                return 1 if health["state"] == "BLOCKED" else 0
            delay = (config["batch_interval_seconds"] if health["state"] == "RUNNING"
                     else config["heartbeat_seconds"])
            service.stop.wait(delay)
        service.health("STOPPED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
