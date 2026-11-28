"""Fresh v3 Paper owner; explicit sealed inputs, no adoption or automatic recovery.

Profile fields reuse the original bounded operator vocabulary under a new schema.
Prepare a signed profile with implementation_sources=_sources(). The function
seal_selection(profile_path, sha256, kind, session, fields) is the manual
create-only input preparation API: explicit version/batch/status references only.
It validates real readers without creating an account. No ACTIVE/head scan occurs.

Running the CLI with --initialize-new-store explicitly creates and starts a fresh
internal Paper account. Never run it merely to prepare or inspect artifacts.
"""

from __future__ import annotations

import argparse
import re
import shutil
import signal
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from threading import Event
from typing import Any

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research import candidate_forward as documents
from qtrade.research import observed_candidate as candidates
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_constraints import _pilot
from qtrade.research.forward_prediction import next_execution
from qtrade.research.strategy_contract import ready_dataset
from qtrade.research.workflow import digest
from scripts import observed_candidate_inputs as inputs
from scripts import run_pilot_candidate_observe as paths
from scripts import run_pilot_candidate_owner as helpers

PROFILE_SCHEMA = "qtrade.observed-candidate-owner-profile.v1"
READY_SCHEMA = "qtrade.observed-candidate-ready-selection.v1"
EOD_SCHEMA = "qtrade.observed-candidate-eod-selection.v1"
READY_FIELDS = {"version_id", "version_manifest_file_sha256"}
EOD_FIELDS = {
    "batch_ids",
    "previous_batch_ids",
    "constraint_root",
    "constraint_manifest_sha256",
    "status_records",
}
SELECTION_FIELDS = helpers.SELECTION_FIELDS | {"profile_sha256"}
MINIMUM_FREE_BYTES = 100 * 1024**3


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("OBSERVED_OWNER_" + code)


def _clock() -> datetime:
    return datetime.now(UTC)


def _sources() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[1]
    require(
        Path(candidates.__file__).resolve().parents[3] == repo
        and all(
            module.__file__ is not None and Path(module.__file__).resolve().parents[1] == repo
            for module in (inputs, helpers, paths)
        ),
        "IMPORTED_RELEASE_MISMATCH",
    )
    return {
        **inputs._sources(),
        "scripts/run_pilot_candidate_owner.py": file_hash(Path(helpers.__file__).resolve()),
        "scripts/run_observed_candidate_owner.py": file_hash(Path(__file__).resolve()),
    }


def _profile(path: Path, identity: str) -> tuple[dict[str, Any], dict[str, Any]]:
    documents._disabled()
    p = helpers._document(path, identity)
    require(set(p) == helpers.PROFILE_FIELDS and p["schema_version"] == PROFILE_SCHEMA, "PROFILE")
    require(
        type(p["source_revision"]) is str
        and re.fullmatch(r"[a-f0-9]{40}", p["source_revision"]) is not None,
        "RELEASE_REVISION",
    )
    require(p["implementation_sources"] == _sources(), "RELEASE_SOURCE_CHANGED")
    candidate = helpers._candidate(Path(p["candidate_path"]), p["candidate_file_sha256"])
    candidates.validate_candidate(candidate)
    pilot = candidate["base_candidate"]["instruments"]
    _pilot(pilot)
    require(
        len(pilot) == 5
        and p["instruments"] == pilot
        and p["instruments_sha256"] == digest(pilot)
        and p["candidate_id"] == candidate["candidate_id"]
        and p["candidate_sha256"] == candidate["evidence_sha256"],
        "FIXED_FIVE_CANDIDATE",
    )
    require(type(p["actor"]) is str and 1 <= len(p["actor"].strip()) <= 80, "HUMAN_ACTOR")
    require(
        type(p["poll_seconds"]) is int
        and 1 <= p["poll_seconds"] <= 60
        and type(p["ready_deadline_minutes_before_open"]) is int
        and 1 <= p["ready_deadline_minutes_before_open"] <= 120,
        "POLL_OR_DEADLINE",
    )
    deadline = time.fromisoformat(p["eod_deadline_local"])
    require(deadline.tzinfo is None and time(16, 30) <= deadline <= time(23, 30), "EOD_DEADLINE")
    require(_clock() < helpers._instant(p["expires_at"]), "PROFILE_EXPIRED")
    for key in (
        "local_lock_root",
        "version_base",
        "raw_store",
        "selection_root",
        "constraint_base",
        "status_base",
    ):
        paths._path(Path(p[key]), directory=True)
    for key in ("data_database", "calendar_path"):
        paths._path(Path(p[key]))
    require(file_hash(Path(p["calendar_path"])) == p["calendar_file_sha256"], "CALENDAR_CHANGED")
    run = Path(p["run_root"])
    require(run.is_absolute() and not any(q.is_symlink() for q in (run, *run.parents)), "RUN_PATH")
    protected = [
        Path(p[key])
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
    ] + [path, Path(__file__).resolve().parents[1]]
    require(
        not any(
            run.resolve() == q.resolve()
            or run.resolve().is_relative_to(q.resolve())
            or q.resolve().is_relative_to(run.resolve())
            for q in protected
        ),
        "ISOLATED_RUN_REQUIRED",
    )
    return p, candidate


def load_profile(path: Path, identity: str) -> dict[str, Any]:
    p, _ = _profile(path, identity)
    require(not Path(p["run_root"]).exists(), "FRESH_RUN_REQUIRED")
    return p


def _deadline(p: dict[str, Any], day: date) -> datetime:
    return datetime.combine(day, time.fromisoformat(p["eod_deadline_local"]), SHANGHAI)


def _ready(p: dict[str, Any], value: dict[str, Any], day: date) -> Path:
    require(
        paths._hash(value["version_id"]) and paths._hash(value["version_manifest_file_sha256"]),
        "READY_REFERENCES",
    )
    root = helpers._inside(
        Path(p["version_base"]) / value["version_id"], Path(p["version_base"]), directory=True
    )
    require(
        file_hash(root / "version.json") == value["version_manifest_file_sha256"],
        "READY_MANIFEST_CHANGED",
    )
    require(ready_dataset(root, Path(p["data_database"]))["actual_end"] == str(day), "READY_DAY")
    return root


def _eod(p: dict[str, Any], value: dict[str, Any], day: date) -> dict[str, Any]:
    root = helpers._inside(
        Path(value["constraint_root"]), Path(p["constraint_base"]), directory=True
    )
    require(
        type(value["status_records"]) is dict
        and set(value["status_records"]) == set(p["instruments"]),
        "FULL_STATUS_SCOPE",
    )
    statuses = {}
    for code, row in value["status_records"].items():
        require(
            type(row) is dict and set(row) == {"path", "sha256"} and paths._hash(row["sha256"]),
            "STATUS_REFERENCE",
        )
        statuses[code] = (helpers._inside(Path(row["path"]), Path(p["status_base"])), row["sha256"])
    return {
        "day": day,
        "deadline": _deadline(p, day),
        "calendar_path": Path(p["calendar_path"]),
        "raw_store": Path(p["raw_store"]),
        "batch_ids": value["batch_ids"],
        "previous_batch_ids": value["previous_batch_ids"],
        "constraint_root": root,
        "constraint_manifest_sha256": value["constraint_manifest_sha256"],
        "status_records": statuses,
    }


def seal_selection(
    profile_path: Path, profile_sha256: str, *, kind: str, session: date, fields: dict[str, Any]
) -> dict[str, Any]:
    """Manual preparation API; full real-reader validation, no account action."""
    p, candidate = _profile(profile_path, profile_sha256)
    require(
        kind in {"ready", "eod"}
        and set(fields) == (READY_FIELDS if kind == "ready" else EOD_FIELDS),
        "SELECTION_FIELDS",
    )
    now, calendar = _clock(), Calendar(Path(p["calendar_path"]))
    if kind == "ready":
        deadline = next_execution(str(session), calendar) - timedelta(
            minutes=p["ready_deadline_minutes_before_open"]
        )
        require(
            calendar.expected(now, "daily").date() == session and now < deadline,
            "PROSPECTIVE_READY_DEADLINE",
        )
        _ready(p, fields, session)
    else:
        require(
            session == now.astimezone(SHANGHAI).date()
            and calendar.expected(now, "daily").date() == session,
            "ACTUAL_EOD_SELECTION",
        )
        deadline = _deadline(p, session)
        inputs.read_inputs(candidate=candidate, **_eod(p, fields, session))
    require(
        _clock() < deadline and _profile(profile_path, profile_sha256)[0] == p,
        "SEAL_DEADLINE_OR_PROFILE_CHANGED",
    )
    value = signed(
        {
            **AUTHORITY,
            "schema_version": READY_SCHEMA if kind == "ready" else EOD_SCHEMA,
            "profile_sha256": profile_sha256,
            "candidate_id": p["candidate_id"],
            "candidate_sha256": p["candidate_sha256"],
            "instruments_sha256": p["instruments_sha256"],
            "session": str(session),
            "selected_at": _clock().isoformat(),
            **fields,
        }
    )
    path = Path(p["selection_root"]) / kind / (str(session) + ".json")
    require(
        not path.exists() and not any(q.is_symlink() for q in (path, *path.parents)),
        "SELECTION_MUST_BE_NEW",
    )
    documents._write(path, value)
    return value


class ObservedOwner:
    """Construct under the local owner lease; retain one Book for the whole run."""

    def __init__(self, profile: dict[str, Any], profile_path: Path, profile_sha256: str):
        self.profile, self.path, self.sha = profile, profile_path, profile_sha256
        self.root = Path(profile["run_root"])
        self.calendar = Calendar(Path(profile["calendar_path"]))
        self.book: candidates.ObservedCandidatePaper | None = None
        self.pins: dict[Path, str] = {}
        self.sequence, self.last_state, self.closed = 0, "", False
        require(load_profile(profile_path, profile_sha256) == profile, "PROFILE_CHANGED")
        self._free()
        self.root.mkdir(parents=True, exist_ok=False)
        documents._write(
            self.root / "owner-intent.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": "qtrade.observed-candidate-owner-intent.v1",
                    "profile_sha256": profile_sha256,
                    "source_revision": profile["source_revision"],
                    "started_at": _clock().isoformat(),
                    "existing_store_adoption": False,
                    "automatic_recovery": False,
                    "collection_action": False,
                }
            ),
        )
        try:
            candidate = helpers._candidate(
                Path(profile["candidate_path"]), profile["candidate_file_sha256"]
            )
            self.book = candidates.ObservedCandidatePaper.create(
                self.root / "book", candidate, actor=profile["actor"]
            )
            self.book.start_new(actor=profile["actor"])
            self._state("STARTED_FRESH", {})
        except BaseException:
            self.close("INITIALIZATION_FAILED")
            raise

    def _free(self) -> None:
        probe = self.root
        while not probe.exists():
            probe = probe.parent
        require(shutil.disk_usage(probe).free >= MINIMUM_FREE_BYTES, "RESERVE_100_GIB_REQUIRED")

    def _state(self, state: str, detail: dict[str, Any]) -> dict[str, Any]:
        report = signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.observed-candidate-owner-status.v1",
                "state": state,
                "at": _clock().isoformat(),
                "detail": detail,
                "candidate_id": self.profile["candidate_id"],
                "profile_sha256": self.sha,
                "source_revision": self.profile["source_revision"],
                "running": bool(self.book and self.book.book.bundle.runtime.status.running),
                "automatic_recovery": False,
                "collection_action": False,
            }
        )
        key = digest([state, detail])
        if key != self.last_state:
            self.sequence += 1
            documents._write(self.root / "reports" / f"{self.sequence:08d}-{state}.json", report)
            self.last_state = key
        return report

    def _health(self) -> None:
        require(not self.closed, "OWNER_CLOSED")
        require(
            helpers._document(self.path, self.sha) == self.profile
            and _sources() == self.profile["implementation_sources"]
            and file_hash(Path(self.profile["calendar_path"]))
            == self.profile["calendar_file_sha256"]
            and file_hash(Path(self.profile["candidate_path"]))
            == self.profile["candidate_file_sha256"]
            and all(file_hash(p) == sha for p, sha in self.pins.items()),
            "PINNED_INPUT_CHANGED",
        )
        require(_clock() < helpers._instant(self.profile["expires_at"]), "PROFILE_EXPIRED")
        self._free()
        assert self.book is not None
        self.book._unchanged()
        require(
            self.book.book.bundle.runtime.status.running
            and self.book.book.bundle.risk.state.value == "NORMAL",
            "NO_AUTOMATIC_RECOVERY",
        )

    def _selection(self, kind: str, day: date) -> dict[str, Any] | None:
        path = Path(self.profile["selection_root"]) / kind / (str(day) + ".json")
        if not path.exists():
            return None
        sha = file_hash(paths._path(path))
        value = helpers._document(path, sha)
        require(
            set(value) == SELECTION_FIELDS | (READY_FIELDS if kind == "ready" else EOD_FIELDS)
            and value["schema_version"] == (READY_SCHEMA if kind == "ready" else EOD_SCHEMA)
            and value["profile_sha256"] == self.sha
            and value["candidate_id"] == self.profile["candidate_id"]
            and value["candidate_sha256"] == self.profile["candidate_sha256"]
            and value["instruments_sha256"] == self.profile["instruments_sha256"]
            and value["session"] == str(day)
            and helpers._instant(value["selected_at"]) <= _clock(),
            "SELECTION_IDENTITY",
        )
        self.pins[path] = sha
        return value

    def cycle(self) -> dict[str, Any]:
        try:
            return self._cycle()
        except BaseException:
            self.close("BLOCKED_REQUIRES_HUMAN_RECONCILIATION")
            raise

    def _cycle(self) -> dict[str, Any]:
        self._health()
        assert self.book is not None
        p, now = self.profile, _clock()
        today = now.astimezone(SHANGHAI).date()
        outstanding = self.book.book.db.execute(
            "SELECT p.day FROM observed_target_packets p LEFT JOIN sessions s ON p.day=s.day "
            "WHERE s.day IS NULL OR s.status!='COMPLETE' ORDER BY p.day LIMIT 1"
        ).fetchone()
        if outstanding:
            target_day = date.fromisoformat(outstanding[0])
            require(target_day >= today, "MISSED_ACTUAL_DAY_OBSERVATION")
            if target_day > today:
                return self._state("TARGET_FROZEN_AWAIT_OPEN", {"session": str(target_day)})
            if now < datetime.combine(today, time(16, 30), SHANGHAI):
                return self._state("AWAIT_ACTUAL_EOD", {"session": str(today)})
            require(now < _deadline(p, today), "EOD_INPUT_DEADLINE_EXCEEDED")
            value = self._selection("eod", today)
            if value is None:
                return self._state("WAITING_EOD_INPUTS", {"session": str(today)})
            require(
                helpers._instant(value["selected_at"]).astimezone(SHANGHAI).date() == today,
                "SAME_DAY_EOD_SELECTION_REQUIRED",
            )
            values = _eod(p, value, today)
            for path, sha in values["status_records"].values():
                self.pins[path] = sha
            self.pins[values["constraint_root"] / "manifest.json"] = value[
                "constraint_manifest_sha256"
            ]
            result = inputs.observe_day(
                self.book, output_root=self.root / "observations" / str(today), **values
            )
            self._health()
            return self._state(
                "OBSERVED", {"session": str(today), "report_sha256": result["evidence_sha256"]}
            )
        end = self.calendar.expected(now, "daily").date()
        execution = next_execution(str(end), self.calendar)
        if execution <= now:
            require(
                not self.book.book.db.execute("SELECT 1 FROM sessions LIMIT 1").fetchone(),
                "MISSED_PROSPECTIVE_TARGET",
            )
            return self._state("WAITING_NEXT_READY", {"expected_end": str(today)})
        deadline = execution - timedelta(minutes=p["ready_deadline_minutes_before_open"])
        require(now < deadline, "READY_INPUT_DEADLINE_EXCEEDED")
        value = self._selection("ready", end)
        if value is None:
            return self._state("WAITING_NEXT_READY", {"expected_end": str(end)})
        version = _ready(p, value, end)
        self.pins[version / "version.json"] = value["version_manifest_file_sha256"]
        packet = self.book.freeze_daily(
            version_root=version, data_database=Path(p["data_database"]), calendar=self.calendar
        )
        require(
            packet["signal"]["data_binding"]["actual_end"] == str(end)
            and helpers._instant(packet["signal"]["execution_at"]) > _clock()
            and _clock() < deadline,
            "PROSPECTIVE_TARGET_DEADLINE",
        )
        self._health()
        return self._state(
            "TARGET_FROZEN_AWAIT_OPEN",
            {"session": str(execution.date()), "target_id": packet["target_id"]},
        )

    def close(self, reason: str) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.book:
                self.book.book.bundle.runtime.kill(actor="observed-candidate-owner", reason=reason)
                self._state("HALTED", {"reason": reason})
        finally:
            if self.book:
                self.book.book.db.close()
            documents._write(
                self.root / "owner-terminal.json",
                signed(
                    {
                        **AUTHORITY,
                        "schema_version": "qtrade.observed-candidate-owner-terminal.v1",
                        "state": "HALTED",
                        "candidate_id": self.profile["candidate_id"],
                        "profile_sha256": self.sha,
                        "reason": reason,
                        "at": _clock().isoformat(),
                        "automatic_recovery": False,
                        "existing_store_restart_permitted": False,
                    }
                ),
            )


def run_owner(profile_path: Path, profile_sha256: str, *, stop: Event) -> None:
    if stop.is_set():
        return
    profile = load_profile(profile_path, profile_sha256)
    with helpers._lease(profile):
        if stop.is_set():
            return
        owner = ObservedOwner(profile, profile_path, profile_sha256)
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
        print(type(error).__name__)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
