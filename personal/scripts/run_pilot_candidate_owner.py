"""Opt-in fresh isolated PAPER owner over explicit read-only operator selections.

Reuse audit: CandidatePaper alone owns candidate admission, fresh start, daily
targets and durable accounting. observe_pilot joins existing raw/constraint
readers. This owner only retains that same Book, holds a Linux local flock,
waits for operator-pinned inputs and halts on exit. It never adopts an existing
store, resolves ACTIVE/latest, collects facts, recovers or transmits orders.

CLI: python -B -m scripts.run_pilot_candidate_owner --profile /absolute/profile.json
     --profile-sha256 <physical SHA256> --initialize-new-store
Profile and daily selection schemas are the exact field sets below. Prepare
only; running this command explicitly creates/starts a new internal PAPER store.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from threading import Event
from typing import Any

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research import candidate_forward as candidates
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_constraints import _pilot
from qtrade.research.forward_prediction import next_execution
from qtrade.research.workflow import digest
from scripts import run_pilot_candidate_observe as observation

MINIMUM_FREE_BYTES = 100 * 1024**3
PROFILE_SCHEMA = "qtrade.pilot-candidate-owner-profile.v1"
READY_SCHEMA = "qtrade.pilot-candidate-ready-selection.v1"
EOD_SCHEMA = "qtrade.pilot-candidate-eod-selection.v1"
PROFILE_FIELDS = {
    *AUTHORITY,
    "schema_version",
    "evidence_sha256",
    "candidate_path",
    "candidate_file_sha256",
    "candidate_id",
    "candidate_sha256",
    "instruments",
    "instruments_sha256",
    "source_revision",
    "implementation_sources",
    "run_root",
    "local_lock_root",
    "data_database",
    "version_base",
    "raw_store",
    "calendar_path",
    "calendar_file_sha256",
    "selection_root",
    "constraint_base",
    "status_base",
    "actor",
    "expires_at",
    "poll_seconds",
    "ready_deadline_minutes_before_open",
    "eod_deadline_local",
}
SELECTION_FIELDS = {
    *AUTHORITY,
    "schema_version",
    "evidence_sha256",
    "candidate_id",
    "candidate_sha256",
    "instruments_sha256",
    "session",
    "selected_at",
}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("PILOT_OWNER_" + code)


def _clock() -> datetime:
    return datetime.now(UTC)


def _instant(value: Any) -> datetime:
    require(type(value) is str, "AWARE_CLOCK_REQUIRED")
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo is not None and stamp.utcoffset() is not None, "AWARE_CLOCK_REQUIRED")
    return stamp


def _sources() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[1]
    require(Path(candidates.__file__).resolve().parents[3] == repo, "IMPORTED_RELEASE_MISMATCH")
    return {
        **candidates._sources(),
        **observation._sources(),
        "scripts/run_pilot_candidate_owner.py": file_hash(Path(__file__).resolve()),
    }


def _document(path: Path, identity: str | None = None) -> dict[str, Any]:
    observation._path(path)
    require(path.stat().st_size <= 64_000, "OPERATOR_DOCUMENT_BOUND")
    before = file_hash(path)
    require(
        identity is None or observation._hash(identity) and before == identity,
        "OPERATOR_DOCUMENT_CHANGED",
    )
    value = candidates._checked(json.loads(path.read_bytes()))
    require(file_hash(path) == before, "OPERATOR_DOCUMENT_CHANGED")
    return value


def _candidate(path: Path, identity: str) -> dict[str, Any]:
    # Frozen candidates embed their accepted research evidence and can exceed
    # operator-selection sizes. Keep the existing candidate reader's 16 MB
    # ceiling, signature/authority/path checks instead of widening _document.
    observation._path(path)
    require(
        observation._hash(identity) and file_hash(path) == identity, "FROZEN_CANDIDATE_FILE_CHANGED"
    )
    value = candidates._read(path)
    require(file_hash(path) == identity, "FROZEN_CANDIDATE_FILE_CHANGED")
    return value


def _inside(path: Path, base: Path, *, directory: bool = False) -> Path:
    path = observation._path(path, directory=directory)
    require(path.is_relative_to(base) and path != base, "INPUT_OUTSIDE_FIXED_BASE")
    return path


def load_profile(path: Path, identity: str) -> dict[str, Any]:
    value = _document(path, identity)
    require(
        set(value) == PROFILE_FIELDS and value["schema_version"] == PROFILE_SCHEMA, "PROFILE_FIELDS"
    )
    require(
        re.fullmatch(r"[0-9a-f]{40}", value["source_revision"]) is not None,
        "RELEASE_REVISION_REQUIRED",
    )
    require(value["implementation_sources"] == _sources(), "RELEASE_SOURCE_CHANGED")
    candidate_path = observation._path(Path(value["candidate_path"]))
    candidate = _candidate(candidate_path, value["candidate_file_sha256"])
    candidates.validate_candidate(candidate)
    _pilot(candidate["instruments"])
    require(
        candidate["candidate_id"] == value["candidate_id"]
        and candidate["evidence_sha256"] == value["candidate_sha256"]
        and candidate["instruments"] == value["instruments"]
        and digest(candidate["instruments"]) == value["instruments_sha256"],
        "FROZEN_CANDIDATE_AND_FULL_SCOPE_REQUIRED",
    )
    require(
        type(value["actor"]) is str and 1 <= len(value["actor"].strip()) <= 80,
        "HUMAN_ACTOR_REQUIRED",
    )
    require(
        type(value["poll_seconds"]) is int
        and 1 <= value["poll_seconds"] <= 60
        and type(value["ready_deadline_minutes_before_open"]) is int
        and 1 <= value["ready_deadline_minutes_before_open"] <= 120,
        "POLL_OR_DEADLINE_BOUND",
    )
    deadline = time.fromisoformat(value["eod_deadline_local"])
    require(
        deadline.tzinfo is None and time(16, 30) <= deadline <= time(23, 30),
        "SAME_DAY_EOD_DEADLINE_REQUIRED",
    )
    require(_clock() < _instant(value["expires_at"]), "PROFILE_EXPIRED")
    for key in (
        "local_lock_root",
        "version_base",
        "raw_store",
        "selection_root",
        "constraint_base",
        "status_base",
    ):
        observation._path(Path(value[key]), directory=True)
    for key in ("data_database", "calendar_path"):
        observation._path(Path(value[key]))
    require(
        file_hash(Path(value["calendar_path"])) == value["calendar_file_sha256"], "CALENDAR_CHANGED"
    )
    run = Path(value["run_root"])
    require(
        run.is_absolute()
        and not run.exists()
        and not any(p.is_symlink() for p in (run, *run.parents)),
        "FRESH_RUN_REQUIRED",
    )
    protected = [
        Path(value[key])
        for key in (
            "candidate_path",
            "local_lock_root",
            "data_database",
            "version_base",
            "raw_store",
            "calendar_path",
            "selection_root",
            "constraint_base",
            "status_base",
        )
    ]
    protected += [path, Path(__file__).resolve().parents[1]]
    require(
        not any(
            run.resolve() == p.resolve()
            or run.resolve().is_relative_to(p.resolve())
            or p.resolve().is_relative_to(run.resolve())
            for p in protected
        ),
        "ISOLATED_RUN_REQUIRED",
    )
    return value


@contextmanager
def _lease(profile: dict[str, Any]) -> Iterator[None]:
    # Operator must place local_lock_root on container-local storage, not NFS.
    require(os.name == "posix", "LINUX_LOCAL_FLOCK_REQUIRED")
    fcntl = importlib.import_module("fcntl")
    path = Path(profile["local_lock_root"]) / (profile["candidate_id"] + ".lock")
    flags = os.O_RDWR | os.O_CREAT | importlib.import_module("os").O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        require(os.fstat(descriptor).st_nlink == 1, "LOCK_ALIAS")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(descriptor)


class PilotOwner:
    """One same-process fresh Book. Construct only while holding its owner lease."""

    def __init__(self, profile: dict[str, Any], profile_path: Path, profile_sha256: str):
        self.profile, self.profile_path, self.profile_sha256 = profile, profile_path, profile_sha256
        self.root = Path(profile["run_root"])
        self.calendar_path = Path(profile["calendar_path"])
        self.calendar = Calendar(self.calendar_path)
        self.pins: dict[Path, str] = {}
        self.sequence = 0
        self.last_state: tuple[str, str] | None = None
        self.book: candidates.CandidatePaper | None = None
        self.closed = False
        self._free()
        require(not self.root.exists(), "FRESH_RUN_REQUIRED")
        self.root.mkdir(parents=True, exist_ok=False)
        candidates._write(
            self.root / "owner-intent.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": "qtrade.pilot-candidate-owner-intent.v1",
                    "profile_sha256": profile_sha256,
                    "profile": profile,
                    "pid": os.getpid(),
                    "started_at": _clock().isoformat(),
                    "existing_store_adoption": False,
                    "automatic_recovery": False,
                    "collection_action": False,
                }
            ),
        )
        try:
            candidate = _candidate(
                Path(profile["candidate_path"]), profile["candidate_file_sha256"]
            )
            self.book = candidates.CandidatePaper.create(
                self.root / "book", candidate, actor=profile["actor"], now=_clock()
            )
            self.book.start_new(actor=profile["actor"], now=_clock())
            self._state("STARTED_FRESH", {})
        except BaseException:
            self.close("INITIALIZATION_FAILED")
            raise

    def _free(self) -> None:
        probe = self.root if self.root.exists() else self.root.parent
        while not probe.exists():
            probe = probe.parent
        require(shutil.disk_usage(probe).free >= MINIMUM_FREE_BYTES, "NFS_RESERVE_100_GIB_REQUIRED")

    def _state(self, state: str, detail: dict[str, Any]) -> dict[str, Any]:
        assert self.book is not None
        key = state, digest(detail)
        report = signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.pilot-candidate-owner-status.v1",
                "state": state,
                "at": _clock().isoformat(),
                "detail": detail,
                "candidate_id": self.profile["candidate_id"],
                "instruments": self.profile["instruments"],
                "profile_sha256": self.profile_sha256,
                "source_revision": self.profile["source_revision"],
                "candidate_source_revision": self.book.candidate["source_revision"],
                "running": self.book.book.bundle.runtime.status.running,
                "risk_state": self.book.book.bundle.risk.state.value,
                "collection_action": False,
                "automatic_recovery": False,
            }
        )
        if key != self.last_state:
            self.sequence += 1
            candidates._write(self.root / "reports" / f"{self.sequence:08d}-{state}.json", report)
            self.last_state = key
        return report

    def _unchanged(self) -> None:
        require(
            os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
            "LIVE_DISABLED_REQUIRED",
        )
        require(
            file_hash(self.profile_path) == self.profile_sha256
            and _sources() == self.profile["implementation_sources"]
            and file_hash(self.calendar_path) == self.profile["calendar_file_sha256"]
            and file_hash(Path(self.profile["candidate_path"]))
            == self.profile["candidate_file_sha256"]
            and all(file_hash(path) == sha for path, sha in self.pins.items()),
            "PINNED_OPERATOR_INPUT_OR_SOURCE_CHANGED",
        )
        require(_clock() < _instant(self.profile["expires_at"]), "PROFILE_EXPIRED")
        self._free()
        assert self.book is not None
        self.book._unchanged()
        bundle = self.book.book.bundle
        require(
            bundle.runtime.status.running and bundle.risk.state.value == "NORMAL",
            "RUNNING_NORMAL_BOOK_REQUIRED_NO_RECOVERY",
        )
        # Waiting reads account health without changing its journal. The existing
        # ForwardPaperBook.observe renews readiness only for a running NORMAL
        # Book immediately before observation; no waiting-loop recovery/start.

    def _selection(self, kind: str, day: date, extra: set[str]) -> dict[str, Any] | None:
        path = Path(self.profile["selection_root"]) / kind / (day.isoformat() + ".json")
        if not path.exists():
            return None
        before = file_hash(observation._path(path))
        value = _document(path, before)
        require(
            set(value) == SELECTION_FIELDS | extra
            and value["schema_version"] == (READY_SCHEMA if kind == "ready" else EOD_SCHEMA)
            and value["candidate_id"] == self.profile["candidate_id"]
            and value["candidate_sha256"] == self.profile["candidate_sha256"]
            and value["instruments_sha256"] == self.profile["instruments_sha256"]
            and value["session"] == day.isoformat()
            and _instant(value["selected_at"]) <= _clock(),
            "SELECTION_IDENTITY_OR_CLOCK",
        )
        self.pins[path] = before
        return value

    def cycle(self) -> dict[str, Any]:
        try:
            return self._cycle()
        except BaseException as error:
            try:
                self._state(
                    "BLOCKED_REQUIRES_HUMAN_RECONCILIATION",
                    {
                        "error_class": type(error).__name__,
                        "error_code": str(error)
                        if re.fullmatch(r"[A-Z_0-9]+", str(error))
                        else None,
                    },
                )
            finally:
                self.close("BLOCKED_REQUIRES_HUMAN_RECONCILIATION")
            raise

    def _cycle(self) -> dict[str, Any]:
        self._unchanged()
        assert self.book is not None
        now = _clock()
        today = now.astimezone(SHANGHAI).date()
        self.calendar.is_open(today)
        outstanding = self.book.book.db.execute(
            "SELECT p.day FROM candidate_target_packets p LEFT JOIN sessions s ON p.day=s.day "
            "WHERE s.day IS NULL OR s.status!='COMPLETE' ORDER BY p.day LIMIT 1"
        ).fetchone()
        if outstanding:
            target_day = date.fromisoformat(outstanding[0])
            require(target_day >= today, "MISSED_ACTUAL_DAY_OBSERVATION")
            if target_day > today:
                return self._state("TARGET_FROZEN_AWAIT_OPEN", {"session": str(target_day)})
            if now < datetime.combine(today, time(16, 30), SHANGHAI):
                return self._state("AWAIT_ACTUAL_EOD", {"session": str(today)})
            deadline = datetime.combine(
                today, time.fromisoformat(self.profile["eod_deadline_local"]), SHANGHAI
            )
            require(now < deadline, "EOD_INPUT_DEADLINE_EXCEEDED")
            value = self._selection(
                "eod",
                today,
                {
                    "batch_ids",
                    "previous_batch_ids",
                    "constraint_root",
                    "constraint_manifest_sha256",
                    "status_records",
                },
            )
            if value is None:
                require(now < deadline, "EOD_INPUT_DEADLINE_EXCEEDED")
                return self._state(
                    "WAITING_EOD_INPUTS", {"session": str(today), "deadline": deadline.isoformat()}
                )
            require(
                _instant(value["selected_at"]).astimezone(SHANGHAI).date() == today,
                "ACTUAL_SAME_DAY_EOD_SELECTION_REQUIRED",
            )
            root = _inside(
                Path(value["constraint_root"]),
                Path(self.profile["constraint_base"]),
                directory=True,
            )
            require(
                observation._hash(value["constraint_manifest_sha256"]),
                "CONSTRAINT_REFERENCE_FIELDS",
            )
            self.pins[root / "manifest.json"] = value["constraint_manifest_sha256"]
            require(
                type(value["status_records"]) is dict
                and set(value["status_records"]) == set(self.profile["instruments"]),
                "FULL_PILOT_STATUS_SCOPE_REQUIRED",
            )
            statuses = {}
            for code, entry in value["status_records"].items():
                require(
                    type(entry) is dict
                    and set(entry) == {"path", "sha256"}
                    and observation._hash(entry["sha256"]),
                    "STATUS_REFERENCE_FIELDS",
                )
                path = _inside(Path(entry["path"]), Path(self.profile["status_base"]))
                statuses[code] = (path, entry["sha256"])
                self.pins[path] = entry["sha256"]
            result = observation.observe_pilot(
                self.book,
                day=today,
                calendar_path=self.calendar_path,
                raw_store=Path(self.profile["raw_store"]),
                batch_ids=value["batch_ids"],
                previous_batch_ids=value["previous_batch_ids"],
                constraint_root=root,
                constraint_manifest_sha256=value["constraint_manifest_sha256"],
                status_records=statuses,
                output_root=self.root / "observations" / str(today),
            )
            require(result["state"] == "OBSERVED", "OBSERVATION_NOT_ACCEPTED")
            self._unchanged()
            return self._state(
                "OBSERVED", {"session": str(today), "report_sha256": result["evidence_sha256"]}
            )
        # A COMPLETE session never calls observe again. Each READY selection is
        # named by the actual calendar's expected complete session, not a head.
        end = self.calendar.expected(now, "daily").date()
        execution = next_execution(str(end), self.calendar)
        if execution <= now:
            require(
                self.book.book.db.execute("SELECT 1 FROM sessions LIMIT 1").fetchone() is None,
                "MISSED_PROSPECTIVE_TARGET",
            )
            return self._state(
                "WAITING_NEXT_READY",
                {"expected_end": str(today), "reason": "NEXT_DAILY_CLOSE_NOT_COMPLETE"},
            )
        deadline = execution - timedelta(minutes=self.profile["ready_deadline_minutes_before_open"])
        require(now < deadline, "READY_INPUT_DEADLINE_EXCEEDED")
        value = self._selection("ready", end, {"version_id", "version_manifest_file_sha256"})
        if value is None:
            require(now < deadline, "READY_INPUT_DEADLINE_EXCEEDED")
            return self._state(
                "WAITING_NEXT_READY", {"expected_end": str(end), "deadline": deadline.isoformat()}
            )
        require(
            observation._hash(value["version_id"])
            and observation._hash(value["version_manifest_file_sha256"]),
            "READY_REFERENCE_FIELDS",
        )
        version = _inside(
            Path(self.profile["version_base"]) / value["version_id"],
            Path(self.profile["version_base"]),
            directory=True,
        )
        manifest = observation._path(version / "version.json")
        require(
            file_hash(manifest) == value["version_manifest_file_sha256"], "READY_MANIFEST_CHANGED"
        )
        self.pins[manifest] = value["version_manifest_file_sha256"]
        packet = self.book.freeze_daily(
            version_root=version,
            data_database=Path(self.profile["data_database"]),
            calendar=self.calendar,
            now=_clock(),
        )
        require(
            packet["data_binding"]["actual_end"] == str(end)
            and datetime.fromisoformat(packet["execution_at"]) > _clock()
            and set(packet["scores"]) == set(self.profile["instruments"])
            and not packet["excluded"],
            "FUTURE_TARGET_REQUIRED",
        )
        self._unchanged()
        return self._state(
            "TARGET_FROZEN_AWAIT_OPEN",
            {
                "session": datetime.fromisoformat(packet["execution_at"]).date().isoformat(),
                "target_id": packet["target_id"],
                "packet_sha256": packet["evidence_sha256"],
            },
        )

    def close(self, reason: str) -> None:
        if self.closed:
            return
        if self.book is not None:
            try:
                self.book.book.bundle.runtime.kill(actor="isolated-pilot-owner", reason=reason)
                self._state("HALTED", {"reason": reason})
            finally:
                self.book.book.db.close()
                self.closed = True
        else:
            self.closed = True
        candidates._write(
            self.root / "owner-terminal.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": "qtrade.pilot-candidate-owner-terminal.v1",
                    "state": "HALTED",
                    "reason": reason,
                    "at": _clock().isoformat(),
                    "candidate_id": self.profile["candidate_id"],
                    "profile_sha256": self.profile_sha256,
                    "automatic_recovery": False,
                    "existing_store_restart_permitted": False,
                }
            ),
        )


def run_owner(profile_path: Path, profile_sha256: str, *, stop: Event) -> None:
    profile = load_profile(profile_path, profile_sha256)
    with _lease(profile):
        require(not Path(profile["run_root"]).exists(), "FRESH_RUN_REQUIRED")
        owner = PilotOwner(profile, profile_path, profile_sha256)
        try:
            while not stop.is_set():
                owner.cycle()
                stop.wait(profile["poll_seconds"])
        finally:
            owner.close("OPERATOR_STOP_OR_PROCESS_EXIT")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--profile-sha256", required=True)
    parser.add_argument("--initialize-new-store", action="store_true", required=True)
    args = parser.parse_args()
    stop = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    try:
        run_owner(args.profile, args.profile_sha256, stop=stop)
    except Exception as error:
        print(
            json.dumps(
                {
                    "state": "BLOCKED",
                    "error_class": type(error).__name__,
                    "error_code": str(error) if re.fullmatch(r"[A-Z_0-9]+", str(error)) else None,
                },
                sort_keys=True,
            )
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
