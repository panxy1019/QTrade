"""Frozen Ridge same-day input join, using the original raw and constraint readers.

No account construction, source collection or recovery occurs in this module.
All references are explicit; callers keep the same running Ridge Book. Vendor bytes,
status observations and yesterday's volume retain their original reader gates.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research import candidate_forward as documents
from qtrade.research import factor_long_evaluation as archive
from qtrade.research import ridge_candidate as candidates
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_constraints import _pilot, overlay_constraints
from qtrade.research.forward_paper import ObservedSession
from scripts import run_pilot_candidate_observe as helpers
from scripts.qlib_forward_paper_adapter import observed_session


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("RIDGE_INPUTS_" + code)


def _clock() -> datetime:
    return datetime.now(UTC)


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    require(
        Path(candidates.__file__).resolve().parents[3] == root
        and Path(helpers.__file__).resolve().parents[1] == root,
        "IMPORTED_RELEASE_MISMATCH",
    )
    return {
        **candidates._sources(),
        **helpers._sources(),
        "scripts/ridge_candidate_inputs.py": file_hash(Path(__file__).resolve()),
    }


def read_inputs(
    *,
    candidate: dict[str, Any],
    day: date,
    deadline: datetime,
    calendar_path: Path,
    raw_store: Path,
    batch_ids: list[str],
    previous_batch_ids: list[str],
    constraint_root: Path,
    constraint_manifest_sha256: str,
    status_records: dict[str, tuple[Path, str]],
) -> tuple[ObservedSession, dict[str, Any]]:
    documents._disabled()
    candidates.validate_candidate(candidate)
    pilot = candidate["model"]["instruments"]
    _pilot(pilot)
    require(len(pilot) == 5, "EXACT_FIVE_SCOPE_REQUIRED")
    started, sources = _clock(), _sources()
    calendar_path = helpers._path(calendar_path)
    raw_store = helpers._path(raw_store, directory=True)
    constraint_root = helpers._path(constraint_root, directory=True)
    calendar = Calendar(calendar_path)
    require(
        deadline.tzinfo is not None
        and deadline.astimezone(SHANGHAI).date() == day
        and time(16, 30) <= deadline.astimezone(SHANGHAI).time() <= time(23, 30),
        "DEADLINE",
    )
    require(
        started.astimezone(SHANGHAI).date() == day
        and calendar.is_open(day)
        and datetime.combine(day, time(15), SHANGHAI) <= started < deadline,
        "ACTUAL_SAME_DAY_EOD_REQUIRED",
    )
    require(type(status_records) is dict and set(status_records) == set(pilot), "FULL_STATUS_SCOPE")
    require(helpers._hash(constraint_manifest_sha256), "CONSTRAINT_HASH")
    pins = {
        calendar_path: file_hash(calendar_path),
        constraint_root / "manifest.json": constraint_manifest_sha256,
    }
    for entry in status_records.values():
        require(
            type(entry) is tuple
            and len(entry) == 2
            and isinstance(entry[0], Path)
            and helpers._hash(entry[1]),
            "STATUS_REFERENCE",
        )
        pins[helpers._path(entry[0])] = entry[1]
    for ids in (batch_ids, previous_batch_ids):
        require(
            type(ids) is list
            and 1 <= len(ids) <= 300
            and len(ids) == len(set(ids))
            and all(type(i) is str and re.fullmatch(r"[a-f0-9]{32}", i) for i in ids),
            "EXPLICIT_BATCH_REFERENCES",
        )
    raw, raw_evidence = observed_session(
        raw_store,
        batch_ids,
        day=day,
        instruments=pilot,
        calendar=calendar,
        now=started,
        previous_batch_ids=previous_batch_ids,
    )
    require(set(raw.securities) == set(pilot), "FULL_RAW_SCOPE")
    market, overlay = overlay_constraints(
        raw_session=raw,
        constraint_root=constraint_root,
        constraint_manifest_sha256=constraint_manifest_sha256,
        pilot_instruments=pilot,
        status_records=status_records,
        now=started,
    )
    require(set(market.securities) == set(overlay["facts"]) == set(pilot), "FULL_OVERLAY_SCOPE")
    require(
        all(
            row.suspended is not None
            and row.st is not None
            and row.corporate_action_clear is True
            and row.upper_limit is not None
            and row.lower_limit is not None
            and row.previous_session_volume is not None
            and row.previous_session_volume > 0
            and bool(row.evidence_id)
            for row in market.securities.values()
        ),
        "KNOWN_PILOT_CONSTRAINTS_REQUIRED",
    )
    clocks = helpers._constraint_clocks(constraint_root, constraint_manifest_sha256, status_records)
    require(
        _sources() == sources and all(file_hash(p) == sha for p, sha in pins.items()),
        "INPUT_OR_SOURCE_CHANGED",
    )
    completed = _clock()
    require(started <= completed < deadline, "INPUT_JOIN_DEADLINE")
    return market, signed(
        {
            **AUTHORITY,
            "schema_version": "qtrade.ridge-candidate-inputs.v1",
            "candidate_id": candidate["candidate_id"],
            "session": str(day),
            "started_at": started.isoformat(),
            "completed_at": completed.isoformat(),
            "raw_evidence": raw_evidence,
            "constraint_overlay": overlay,
            "constraint_clocks": clocks,
            "implementation_sources": sources,
            "input_file_sha256": {str(p): sha for p, sha in pins.items()},
            "collection_action": False,
            "account_action": False,
        }
    )


def observe_day(
    book: candidates.RidgeCandidatePaper, *, output_root: Path, **inputs: Any
) -> dict[str, Any]:
    """Only a running same-process Book; failure halts without automatic retry."""
    require(isinstance(book, candidates.RidgeCandidatePaper), "RIDGE_BOOK_REQUIRED")
    book._unchanged()
    book._started()
    require(
        book.book.bundle.runtime.status.running and book.book.bundle.risk.state.value == "NORMAL",
        "RUNNING_NORMAL_BOOK_REQUIRED",
    )
    protected = (
        Path(__file__).resolve().parents[1],
        book.root,
        inputs["raw_store"],
        inputs["constraint_root"],
        inputs["calendar_path"],
        *(row[0] for row in inputs["status_records"].values()),
    )
    output = archive._isolated_output(output_root, protected)
    documents._write(
        output / "intent.json",
        signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.ridge-candidate-observation-intent.v1",
                "candidate_id": book.candidate["candidate_id"],
                "session": str(inputs["day"]),
                "started_at": _clock().isoformat(),
                "account_start_action": False,
                "account_recovery_action": False,
            }
        ),
    )
    observed = False
    try:
        packet = book.load_target(str(inputs["day"]))
        documents._write(output / "original-target.json", packet)
        market, proof = read_inputs(candidate=book.candidate, **inputs)
        signal = packet["signal"]
        require(
            signal["calendar_sha256"] == market.calendar_evidence
            and signal["ridge_receipt"]["data_binding"]["actual_end"]
            == str(market.previous_session)
            and set(book.status()["holdings"]) <= set(book.candidate["model"]["instruments"]),
            "TARGET_AND_MARKET_LINEAGE",
        )
        require(_clock() < inputs["deadline"], "OBSERVATION_DEADLINE")
        result = book.observe(market)
        observed = True
        documents._write(output / "original-observation.json", result)
        require(
            _sources() == proof["implementation_sources"]
            and all(
                file_hash(Path(path)) == sha for path, sha in proof["input_file_sha256"].items()
            ),
            "INPUT_OR_SOURCE_CHANGED_AFTER_OBSERVATION",
        )
        completed = _clock()
        require(
            completed.astimezone(SHANGHAI).date() == inputs["day"]
            and completed < inputs["deadline"],
            "OBSERVATION_COMPLETION_DEADLINE",
        )
        state = result["observation"]["status"]
        require(
            state in {"PAPER_OBSERVED", "PAPER_MARK_ONLY"}
            and book.book.bundle.risk.state.value == "NORMAL",
            "OBSERVATION_HALTED",
        )
        report = signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.ridge-candidate-observation-report.v1",
                "state": "OBSERVED",
                "candidate_id": book.candidate["candidate_id"],
                "target_id": packet["target_id"],
                "packet_sha256": packet["evidence_sha256"],
                "inputs": proof,
                "observation": result,
                "completed_at": completed.isoformat(),
                "account_start_action": False,
                "account_recovery_action": False,
            }
        )
        documents._write(output / "operator-report.json", report)
        return report
    except BaseException as error:
        book.book.bundle.report_incident("Ridge candidate input join or execution failed")
        documents._write(
            output / "operator-report.json",
            signed(
                {
                    **AUTHORITY,
                    "schema_version": "qtrade.ridge-candidate-observation-report.v1",
                    "state": "BLOCKED_REQUIRES_HUMAN_RECONCILIATION",
                    "error_class": type(error).__name__,
                    "accounting_observation_may_have_completed": observed,
                    "completed_at": _clock().isoformat(),
                }
            ),
        )
        raise
