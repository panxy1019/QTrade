"""Seal operator selections from existing inputs without opening an account.

Reuse audit: the owner schema owns selection fields; existing READY admission,
raw replay, recent-status and constraint readers own input validation. This
script only selects explicit immutable evidence and writes one create-only
selection. It never constructs a writer catalog/queue/Book or collects facts.

Use --profile ABS --profile-sha256 SHA followed by:
  ready [--version-id ID]
  eod --current-version-root ABS --previous-version-root ABS
      --constraint-root ABS --constraint-manifest-sha256 SHA
      --status-dataset ABS --status-dataset-sha256 SHA
Dates come from the actual calendar/UTC clock. No historical clock override.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research import candidate_forward as candidates
from qtrade.research.data_versions import SCHEMA, content_id, file_hash
from qtrade.research.forward_constraints import _pilot, overlay_constraints
from qtrade.research.forward_prediction import next_execution
from qtrade.research.strategy_contract import _admission, supported_universe
from qtrade.research.workflow import digest
from scripts import run_pilot_candidate_observe as observation
from scripts import run_pilot_candidate_owner as owner
from scripts.collect_recent_status import verified_recent, window_scope
from scripts.qlib_forward_paper_adapter import observed_session
from scripts.unified_store import UnifiedBatchStore


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("PILOT_INPUTS_" + code)


def _clock() -> datetime:
    return datetime.now(UTC)


class Inputs:
    """One read-only preparation attempt; no account/store lifecycle methods."""

    def __init__(self, profile_path: Path, profile_sha256: str):
        self.profile = owner._document(profile_path, profile_sha256)
        p = self.profile
        require(
            set(p) == owner.PROFILE_FIELDS and p["schema_version"] == owner.PROFILE_SCHEMA,
            "PROFILE_FIELDS",
        )
        require(
            os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
            "LIVE_DISABLED_REQUIRED",
        )
        require(p["implementation_sources"] == owner._sources(), "RELEASE_SOURCE_CHANGED")
        require(
            re.fullmatch(r"[0-9a-f]{40}", p["source_revision"]) is not None,
            "RELEASE_REVISION_REQUIRED",
        )
        require(
            type(p["actor"]) is str and 1 <= len(p["actor"].strip()) <= 80,
            "HUMAN_ACTOR_REQUIRED",
        )
        require(
            type(p["ready_deadline_minutes_before_open"]) is int
            and 1 <= p["ready_deadline_minutes_before_open"] <= 120,
            "READY_DEADLINE_BOUND",
        )
        deadline = time.fromisoformat(p["eod_deadline_local"])
        require(
            deadline.tzinfo is None and time(16, 30) <= deadline <= time(23, 30),
            "SAME_DAY_EOD_DEADLINE_REQUIRED",
        )
        require(_clock() < owner._instant(p["expires_at"]), "PROFILE_EXPIRED")
        candidate = owner._candidate(Path(p["candidate_path"]), p["candidate_file_sha256"])
        candidates.validate_candidate(candidate)
        _pilot(candidate["instruments"])
        require(
            candidate["candidate_id"] == p["candidate_id"]
            and candidate["evidence_sha256"] == p["candidate_sha256"]
            and candidate["instruments"] == p["instruments"]
            and digest(p["instruments"]) == p["instruments_sha256"],
            "FIXED_FULL_PILOT_REQUIRED",
        )
        self.profile_sha256 = profile_sha256
        self.pins = {
            profile_path: profile_sha256,
            Path(p["candidate_path"]): p["candidate_file_sha256"],
            Path(__file__).resolve(): file_hash(Path(__file__).resolve()),
        }
        self.admissions: dict[str, dict[str, Any]] = {}
        for name in (
            "selection_root",
            "version_base",
            "raw_store",
            "constraint_base",
            "status_base",
        ):
            observation._path(Path(p[name]), directory=True)
        observation._path(Path(p["data_database"]))
        self.calendar_path = Path(p["calendar_path"])
        self._bound(self.calendar_path, p["calendar_file_sha256"], 1_000_000)
        self.calendar = Calendar(self.calendar_path)
        selection = Path(p["selection_root"]).resolve()
        protected = [
            profile_path,
            Path(__file__).resolve().parents[1],
            *(
                Path(p[name])
                for name in (
                    "candidate_path",
                    "calendar_path",
                    "data_database",
                    "version_base",
                    "raw_store",
                    "constraint_base",
                    "status_base",
                    "run_root",
                    "local_lock_root",
                )
            ),
        ]
        require(
            not any(
                selection == path.resolve()
                or selection.is_relative_to(path.resolve())
                or path.resolve().is_relative_to(selection)
                for path in protected
            ),
            "ISOLATED_SELECTION_ROOT_REQUIRED",
        )

    def _bound(self, path: Path, sha: str, maximum: int = 16_000_000) -> bytes:
        observation._path(path)
        require(observation._hash(sha) and path.stat().st_size <= maximum, "INPUT_HASH_OR_BOUND")
        raw = path.read_bytes()
        require(file_hash(path) == sha and len(raw) <= maximum, "PINNED_INPUT_CHANGED")
        require(sha256(raw).hexdigest() == sha, "PINNED_INPUT_CHANGED")
        self.pins[path] = sha
        return raw

    def _version(self, root: Path, day: str) -> dict[str, Any]:
        root = owner._inside(root, Path(self.profile["version_base"]), directory=True)
        require(
            root.parent == Path(self.profile["version_base"]).resolve()
            and observation._hash(root.name),
            "EXPLICIT_VERSION_ROOT_REQUIRED",
        )
        manifest = root / "version.json"
        observation._path(manifest)
        value = candidates._checked(json.loads(self._bound(manifest, file_hash(manifest))))
        require(
            value.get("schema_version") == SCHEMA
            and value.get("frequency") == "day"
            and value.get("state") == "RESEARCH_READY_QUALIFIED_SUBSET"
            and value.get("historical_pit_certified") is False
            and value.get("external_execution_ready") is False
            and value.get("version_id")
            == root.name
            == content_id(value["files"], value["bindings"])
            and value.get("actual_end") == day,
            "READY_METADATA_REQUIRED",
        )
        admission = _admission(Path(self.profile["data_database"]), root.name)
        row = admission["version"]
        event = candidates._checked(json.loads(admission["event"]["payload"]))
        require(
            row["manifest_sha256"] == event["manifest_sha256"] == value["evidence_sha256"]
            and row["actual_end"] == event["actual_end"] == day
            and event["version_id"] == root.name
            and event["kind"] == "QLIB_DATA_READY"
            and event["evidence_sha256"] == admission["event"]["event_id"]
            and row["admitted_at"] == event["admitted_at"]
            and owner._instant(value["created_at"])
            <= owner._instant(row["admitted_at"])
            <= _clock(),
            "READY_ADMISSION_CHANGED",
        )
        pilot = set(self.profile["instruments"])
        require(
            {code[2:] for code in pilot} <= set(value["current_symbols"])
            and not {code[2:] for code in pilot} & set(value["blocked_symbols"]),
            "FULL_PILOT_CURRENT_READY_REQUIRED",
        )
        self._bound(
            root / "provider/instruments/workflow_supported.txt",
            value["files"]["provider/instruments/workflow_supported.txt"],
            2_000_000,
        )
        require(pilot <= set(supported_universe(root)), "FULL_PILOT_SUPPORTED_READY_REQUIRED")
        self.admissions[root.name] = admission
        return value

    def _seal(self, kind: str, day: str, extra: dict[str, Any]) -> dict[str, Any]:
        p = self.profile
        require(
            p["implementation_sources"] == owner._sources()
            and all(file_hash(path) == sha for path, sha in self.pins.items())
            and all(
                _admission(Path(p["data_database"]), identity) == before
                for identity, before in self.admissions.items()
            ),
            "INPUT_CHANGED_BEFORE_SEAL",
        )
        require(_clock() < owner._instant(p["expires_at"]), "PROFILE_EXPIRED")
        now = _clock()
        expected = (
            self.calendar.expected(now, "daily").date()
            if kind == "ready"
            else now.astimezone(SHANGHAI).date()
        )
        require(str(expected) == day, "ACTUAL_SESSION_CHANGED")
        require(
            os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
            "LIVE_DISABLED_REQUIRED",
        )
        if kind == "ready":
            deadline = next_execution(day, self.calendar) - timedelta(
                minutes=p["ready_deadline_minutes_before_open"]
            )
        else:
            require(
                self.calendar.is_open(expected)
                and self.calendar.expected(now, "daily").date() == expected,
                "ACTUAL_SAME_DAY_EOD_REQUIRED",
            )
            deadline = datetime.combine(
                expected, time.fromisoformat(p["eod_deadline_local"]), SHANGHAI
            )
        require(now < deadline, "SELECTION_DEADLINE_PASSED_BEFORE_SEAL")
        value = signed(
            {
                **AUTHORITY,
                "schema_version": owner.READY_SCHEMA if kind == "ready" else owner.EOD_SCHEMA,
                "candidate_id": p["candidate_id"],
                "candidate_sha256": p["candidate_sha256"],
                "instruments_sha256": p["instruments_sha256"],
                "session": day,
                "selected_at": now.isoformat(),
                **extra,
            }
        )
        path = Path(p["selection_root"]) / kind / (day + ".json")
        require(
            not path.exists() and not any(part.is_symlink() for part in (path, *path.parents)),
            "SELECTION_MUST_BE_NEW",
        )
        candidates._write(path, value)
        return {
            "state": "SEALED_SELECTION",
            "kind": kind,
            "session": day,
            "path": str(path),
            "file_sha256": file_hash(path),
            "evidence_sha256": value["evidence_sha256"],
            "profile_sha256": self.profile_sha256,
            "account_action": False,
            "collection_action": False,
            "provider_files_verified": False,
        }

    def ready(self, version_id: str | None = None) -> dict[str, Any]:
        now = _clock()
        day = str(self.calendar.expected(now, "daily").date())
        deadline = next_execution(day, self.calendar) - timedelta(
            minutes=self.profile["ready_deadline_minutes_before_open"]
        )
        require(now < deadline, "PROSPECTIVE_READY_DEADLINE_PASSED")
        if version_id is None:
            database = observation._path(Path(self.profile["data_database"]))
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=3)) as c:
                c.execute("PRAGMA query_only=ON")
                c.execute("BEGIN")
                rows = c.execute(
                    "SELECT version_id FROM data_versions WHERE actual_end=? "
                    "ORDER BY version_id LIMIT 2",
                    (day,),
                ).fetchall()
            require(len(rows) == 1, "UNIQUE_DAY_READY_REQUIRED_NO_LATEST")
            version_id = rows[0][0]
        require(observation._hash(version_id), "EXPLICIT_VERSION_ID_REQUIRED")
        root = Path(self.profile["version_base"]) / str(version_id)
        self._version(root, day)
        return self._seal(
            "ready",
            day,
            {
                "version_id": version_id,
                "version_manifest_file_sha256": self.pins[root / "version.json"],
            },
        )

    def _batches(
        self, root: Path, version: dict[str, Any], day: str, cutoff: datetime
    ) -> list[str]:
        request = candidates._checked(
            json.loads(
                self._bound(
                    root / "preparation-request.json", version["files"]["preparation-request.json"]
                )
            )
        )
        universe = version["bindings"]["observation_universe_version"]
        require(
            request["day"] == day
            and request["universe_version"] == universe
            and request["evidence_sha256"] == version["bindings"]["preparation_sha256"],
            "PREPARATION_BINDING_REQUIRED",
        )
        symbols = {code[2:] for code in self.profile["instruments"]}
        require(
            symbols <= set(request["batches"])
            and not symbols & set(request["excluded_current_inputs"]),
            "FULL_PILOT_PREPARATION_REQUIRED",
        )
        identities = sorted({request["batches"][symbol] for symbol in symbols})
        store = UnifiedBatchStore(Path(self.profile["raw_store"]))
        for identity in identities:
            require(re.fullmatch(r"[a-f0-9]{32}", identity) is not None, "BATCH_ID_REQUIRED")
            path = store.batch_path(identity)
            pinned = candidates._checked(json.loads(self._bound(path, file_hash(path), 1_000_000)))
            manifest = store.load(identity)
            close_at = datetime.combine(datetime.fromisoformat(day).date(), time(15), SHANGHAI)
            require(
                manifest == pinned
                and manifest["evidence_sha256"] == request["batch_manifests"][identity]
                and manifest["spec"]["frequency"] == "day"
                and manifest["spec"]["universe_version"] == universe
                and datetime.fromisoformat(manifest["spec"]["target_end"]) == close_at
                and close_at <= owner._instant(manifest["completed_at"]) <= cutoff
                and manifest["normalized"] is not None,
                "RAW_PREPARATION_RECEIPT_CHANGED",
            )
            selected = {symbol for symbol in symbols if request["batches"][symbol] == identity}
            require(
                all(
                    manifest["outcomes"][s]["state"] == "SUCCEEDED"
                    and manifest["outcomes"][s]["missing_amount_bars"] == 0
                    for s in selected
                ),
                "FULL_PILOT_RAW_OUTCOMES_REQUIRED",
            )
            for field in ("raw", "normalized"):
                ref = manifest[field]
                blob = observation._path(store._blob_path(ref["sha256"], ref["suffix"]))
                self.pins[blob] = ref["sha256"]
        return identities

    def eod(
        self,
        *,
        current_version_root: Path,
        previous_version_root: Path,
        constraint_root: Path,
        constraint_manifest_sha256: str,
        status_dataset: Path,
        status_dataset_sha256: str,
    ) -> dict[str, Any]:
        p, now = self.profile, _clock()
        day = now.astimezone(SHANGHAI).date()
        require(
            self.calendar.is_open(day)
            and self.calendar.expected(now, "daily").date() == day
            and now < datetime.combine(day, time.fromisoformat(p["eod_deadline_local"]), SHANGHAI),
            "ACTUAL_SAME_DAY_EOD_DEADLINE_REQUIRED",
        )
        previous = self.calendar.previous(day - timedelta(days=1))
        current_version = self._version(current_version_root, str(day))
        previous_version = self._version(previous_version_root, str(previous))
        require(
            current_version["bindings"]["observation_universe_version"]
            == previous_version["bindings"]["observation_universe_version"],
            "MATCHING_PREVIOUS_UNIVERSE_REQUIRED",
        )
        batch_ids = self._batches(current_version_root, current_version, str(day), now)
        previous_ids = self._batches(
            previous_version_root,
            previous_version,
            str(previous),
            datetime.combine(day, time(9, 30), SHANGHAI) - timedelta(microseconds=1),
        )
        dataset = candidates._checked(
            json.loads(self._bound(status_dataset, status_dataset_sha256))
        )
        scope = window_scope(dataset, self.calendar, now)
        require(
            scope["end"] == str(day)
            and {code[2:] for code in p["instruments"]} <= {r["symbol"] for r in dataset["stocks"]},
            "PINNED_STATUS_DATASET_SCOPE_REQUIRED",
        )
        folder = Path(p["status_base"]) / "windows" / digest(scope) / "status"
        statuses = {}
        for code in p["instruments"]:
            path = owner._inside(folder / (code[2:] + ".json"), Path(p["status_base"]))
            sha = file_hash(path)
            self._bound(path, sha, 2_000_000)
            verified_recent(path, scope, now)
            statuses[code] = path, sha
        constraint_root = owner._inside(constraint_root, Path(p["constraint_base"]), directory=True)
        self._bound(constraint_root / "manifest.json", constraint_manifest_sha256)
        raw, _ = observed_session(
            Path(p["raw_store"]),
            batch_ids,
            day=day,
            instruments=p["instruments"],
            calendar=self.calendar,
            now=now,
            previous_batch_ids=previous_ids,
        )
        require(set(raw.securities) == set(p["instruments"]), "FULL_PILOT_RAW_REQUIRED")
        market, overlay = overlay_constraints(
            raw_session=raw,
            constraint_root=constraint_root,
            constraint_manifest_sha256=constraint_manifest_sha256,
            pilot_instruments=p["instruments"],
            status_records=statuses,
            now=now,
        )
        require(
            set(overlay["facts"]) == set(p["instruments"])
            and all(
                r.suspended is not None
                and r.st is not None
                and r.corporate_action_clear is True
                and r.upper_limit is not None
                and r.lower_limit is not None
                and r.previous_session_volume is not None
                and r.previous_session_volume > 0
                for r in market.securities.values()
            ),
            "FULL_KNOWN_PILOT_CONSTRAINTS_REQUIRED",
        )
        return self._seal(
            "eod",
            str(day),
            {
                "batch_ids": batch_ids,
                "previous_batch_ids": previous_ids,
                "constraint_root": str(constraint_root),
                "constraint_manifest_sha256": constraint_manifest_sha256,
                "status_records": {
                    code: {"path": str(path), "sha256": sha}
                    for code, (path, sha) in statuses.items()
                },
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--profile-sha256", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ready").add_argument("--version-id")
    eod = commands.add_parser("eod")
    for name in (
        "current-version-root",
        "previous-version-root",
        "constraint-root",
        "status-dataset",
    ):
        eod.add_argument("--" + name, type=Path, required=True)
    for name in ("constraint-manifest-sha256", "status-dataset-sha256"):
        eod.add_argument("--" + name, required=True)
    args = parser.parse_args()
    try:
        inputs = Inputs(args.profile, args.profile_sha256)
        result = (
            inputs.ready(args.version_id)
            if args.command == "ready"
            else inputs.eod(
                current_version_root=args.current_version_root,
                previous_version_root=args.previous_version_root,
                constraint_root=args.constraint_root,
                constraint_manifest_sha256=args.constraint_manifest_sha256,
                status_dataset=args.status_dataset,
                status_dataset_sha256=args.status_dataset_sha256,
            )
        )
        print(json.dumps(result, sort_keys=True))
    except Exception as error:
        print(
            json.dumps(
                {
                    "state": "BLOCKED",
                    "error_class": type(error).__name__,
                    "error_code": str(error) if re.fullmatch(r"[A-Z_0-9]+", str(error)) else None,
                    "account_action": False,
                    "collection_action": False,
                },
                sort_keys=True,
            )
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
