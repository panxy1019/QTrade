"""Create immutable daily successors of an accepted retrospective dataset.

Only membership is imported from the legacy catalogue. Its prices never silently
replace the accepted base. This module grants no model, Paper or live authority.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from qtrade.research import dynamic_pool as pool

BASE_REFERENCES = ("contract.json", "manifest.json", "quality-acceptance.json")
KINDS = (("raw", "3"), ("hfq", "1"))


def _write_receipt(path: Path, value: dict[str, Any]) -> None:
    """Only a complete fsynced inode may become an immutable receipt/manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                                delete=False) as handle:
            temporary = Path(handle.name)
            handle.write((json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        _sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _sync_directory(path: Path) -> None:
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _sync_committed(paths: list[Path]) -> None:
    for path in paths:
        with path.open("r+b") as stream:
            os.fsync(stream.fileno())
    if os.name != "nt":
        for parent in {path.parent for path in paths}:
            descriptor = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("UNIFIED_DAILY_" + reason)


def pin(path: Path) -> dict[str, Any]:
    _require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
             "REGULAR_FILE_REQUIRED")
    return {"sha256": pool.file_hash(path), "bytes": path.stat().st_size}


def copy_exact(source: Path, target: Path, expected: dict[str, Any]) -> None:
    _require(pin(source) == expected, "SOURCE_PIN_CHANGED")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with source.open("rb") as incoming, NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as outgoing:
            temporary = Path(outgoing.name)
            for block in iter(lambda: incoming.read(1024 * 1024), b""):
                outgoing.write(block)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        _require(pin(source) == expected and pin(temporary) == expected, "COPY_OR_SOURCE_CHANGED")
        os.link(temporary, target)  # Create-only: never replace an accepted/source inode.
        _sync_directory(target.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def normalize_code(value: str) -> str:
    text = value.strip().lower()
    for pattern in (r"(sh|sz)\.?([0-9]{6})", r"([0-9]{6})\.(sh|sz)"):
        matched = re.fullmatch(pattern, text)
        if matched:
            left, right = matched.groups()
            return f"{left}.{right}" if left in {"sh", "sz"} else f"{right}.{left}"
    raise ValueError("UNIFIED_DAILY_SECURITY_CODE_INVALID")


def legacy_membership(document: dict[str, Any]) -> dict[str, Any]:
    """The full master is a catalogue, not permission to download every member."""
    rows = document.get("securities", document.get("master", {}).get("securities"))
    _require(isinstance(rows, list) and bool(rows), "LEGACY_CATALOGUE_REQUIRED")
    stocks, market, all_codes, inactive = set(), set(), set(), set()
    for row in rows:
        _require(isinstance(row, dict), "LEGACY_SECURITY_INVALID")
        identity = str(row.get("instrument_id", row.get("code", "")))
        if row.get("in_target") is not True and identity:
            _require(identity not in all_codes, "LEGACY_DUPLICATE_SECURITY")
            all_codes.add(identity)
            inactive.add(identity)
            continue
        symbol = str(row.get("code", row.get("symbol", "")))
        if re.fullmatch(r"[0-9]{6}", symbol):
            market_id = {"SSE": "sh", "SZSE": "sz"}.get(row.get("exchange"))
            _require(market_id is not None, "LEGACY_EXCHANGE_REQUIRED")
            symbol = f"{market_id}.{symbol}"
        code = normalize_code(symbol)
        _require(code not in all_codes, "LEGACY_DUPLICATE_SECURITY")
        all_codes.add(code)
        if row.get("in_target") is not True:
            inactive.add(code)
            continue
        kind = row.get("security_type")
        if kind == "STOCK":
            _require(code.startswith(("sh.60", "sh.68", "sz.00", "sz.30")),
                     "LEGACY_NON_A_SHARE_STOCK")
            stocks.add(code)
        elif kind == "ETF":
            market.add(code)
    return {"stocks": sorted(stocks), "market_instruments": sorted(market),
            "catalogue_count": len(all_codes), "inactive_count": len(inactive)}


def _verify_base(base: Path, manifest_sha256: str, acceptance_sha256: str) -> dict[str, Any]:
    contract = pool.read_json(base / "contract.json")
    manifest, accepted = (pool.read_json(base / name)
                          for name in ("manifest.json", "quality-acceptance.json"))
    _require(pin(base / "manifest.json")["sha256"] == manifest_sha256
             and pin(base / "quality-acceptance.json")["sha256"] == acceptance_sha256,
             "BASE_PHYSICAL_PINS_INVALID")
    _require(contract.get("schema_version") == pool.SCHEMA
             and manifest.get("schema_version") == "qtrade.dynamic-pool-manifest.v1"
             and accepted.get("schema_version") == "qtrade.dynamic-pool-acceptance.v1"
             and contract.get("dataset_id") == pool.digest(
        {key: value for key, value in contract.items() if key != "dataset_id"}),
        "BASE_DATASET_ID_INVALID")
    _require(manifest.get("dataset_id") == contract["dataset_id"]
             and manifest.get("contract_sha256") == pin(base / "contract.json")["sha256"]
             and accepted.get("dataset_id") == contract["dataset_id"]
             and accepted.get("contract_sha256") == manifest["contract_sha256"]
             and accepted.get("manifest_sha256") == manifest_sha256
             and accepted.get("evidence_sha256") == pool.digest(
                 {k: v for k, v in accepted.items() if k != "evidence_sha256"})
             and accepted.get("state") == "PASSED"
             and accepted.get("formal_experiments_allowed") is True,
             "BASE_NOT_INDEPENDENTLY_ACCEPTED")
    for document in (contract, accepted):
        _require(document.get("historical_pit_certified") is False
                 and document.get("live_trading_enabled") is False, "BASE_AUTHORITY_INVALID")
    _require(contract.get("execution_admitted") is False
             and accepted.get("account_action") is False, "BASE_AUTHORITY_INVALID")
    for name, field in (("master.json", "master_sha256"),
                        ("calendar.json", "calendar_sha256")):
        _require(pin(base / name)["sha256"] == contract[field], "BASE_REFERENCE_PIN_INVALID")
    codes = contract.get("instruments", [])
    _require(bool(codes) and len(codes) == len(set(codes))
             and all(normalize_code(code) == code for code in codes), "BASE_UNIVERSE_INVALID")
    return contract


def _observed_reference(record: dict[str, Any]) -> None:
    _require(record.get("historical_available_at") is None
             and record.get("historical_pit_certified") is False
             and record.get("sdk_error_code") == "0"
             and record.get("body_complete") is True
             and record.get("transport_diagnostics") == "", "REFERENCE_NOT_COMPLETE")
    start, observed, available = (pool._clock(record[key]) for key in
                                  ("query_started_at", "observed_at", "system_available_at"))
    _require(start <= observed <= available, "REFERENCE_CLOCK_ORDER_INVALID")


def validate_extension_membership(root: Path) -> list[str]:
    """Recompute membership from physically pinned external source documents.

    An independent auditor can call this; plan lists are not membership evidence.
    The original accepted base and legacy source must remain retained.
    """
    plan = pool.read_json(root / "extension-plan.json")
    base = Path(plan["base_root"])
    for name, expected in plan["base_pins"].items():
        _require(pin(base / name) == expected, "BASE_SOURCE_CHANGED")
    base_contract = _verify_base(base, plan["base_pins"]["manifest.json"]["sha256"],
                                 plan["base_pins"]["quality-acceptance.json"]["sha256"])
    source = Path(plan["legacy_catalogue"]["path"])
    _require(pin(source) == plan["legacy_catalogue"]["pin"], "LEGACY_SOURCE_CHANGED")
    members = legacy_membership(pool.read_json(source))
    expected = sorted(set(base_contract["instruments"]) | set(members["stocks"]))
    contract = pool.read_json(root / "contract.json")
    universe = pool.read_json(root / "universe.json")
    _require(expected == contract.get("instruments") == universe.get("instruments")
             and pool.digest(expected) == plan.get("members_sha256")
             and contract.get("selection", {}).get("order") == "SORTED_UNION_FROZEN_MEMBERSHIP",
             "UNION_MEMBERSHIP_DRIFT")
    return expected


def initialize_extension(
    *, base_root: Path, output_root: Path, legacy_catalogue_path: Path,
    master_record: dict[str, Any], calendar_record: dict[str, Any], end: str,
    base_manifest_sha256: str, base_acceptance_sha256: str,
) -> dict[str, Any]:
    _require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
             "LIVE_MUST_REMAIN_FALSE")
    _require(not any(p.is_symlink() for p in
                     (base_root, output_root, legacy_catalogue_path)), "SYMLINK_FORBIDDEN")
    base, output = base_root.resolve(), output_root.resolve()
    _require(base != output and not base.is_relative_to(output)
             and not output.is_relative_to(base), "ROOTS_MUST_BE_DISJOINT")
    _require(not output.exists(), "NEW_OUTPUT_REQUIRED")
    contract = _verify_base(base, base_manifest_sha256, base_acceptance_sha256)
    date.fromisoformat(end)
    _require(contract["end"] < end, "END_MUST_EXTEND_ACCEPTED_BASE")
    for reference in (master_record, calendar_record):
        _observed_reference(reference)
    _require(master_record.get("request") == {}, "MASTER_REQUEST_INVALID")
    _require(calendar_record.get("request") == {"start_date": contract["start"],
                                               "end_date": end}, "CALENDAR_REQUEST_INVALID")
    dates = calendar_record["rows"]
    expected_dates = [(date.fromisoformat(contract["start"]) + timedelta(days=i)).isoformat()
                      for i in range((date.fromisoformat(end)
                                      - date.fromisoformat(contract["start"])).days + 1)]
    _require([r.get("calendar_date") for r in dates] == expected_dates
             and all(r.get("is_trading_day") in {"0", "1"} for r in dates),
             "CALENDAR_GAPS_OR_INVALID_ROWS")
    sessions = [r["calendar_date"] for r in dates if r["is_trading_day"] == "1"]
    _require(sessions[-1] == end and [d for d in sessions if d <= contract["end"]]
             == contract["sessions"], "BASE_CALENDAR_REVISION_OR_TARGET_NOT_SESSION")
    legacy_pin = pin(legacy_catalogue_path)
    legacy = legacy_membership(pool.read_json(legacy_catalogue_path))
    members = sorted(set(contract["instruments"]) | set(legacy["stocks"]))
    master_codes = [r["code"] for r in master_record["rows"]]
    _require(len(master_codes) == len(set(master_codes)) and set(members).issubset(master_codes),
             "CURRENT_MASTER_MISSING_OR_DUPLICATE_MEMBERS")
    output.mkdir(parents=True, exist_ok=False)
    pool.write_json(output / "master.json", master_record)
    pool.write_json(output / "calendar.json", calendar_record)
    market = sorted(set(legacy["market_instruments"]) | {"sh.510300"})
    catalog = {
        "universe_count": len(members), "union_count": len(members),
        "overlap_count": len(set(contract["instruments"]) & set(legacy["stocks"])),
        "members_sha256": pool.digest(members),
        "sources": [{"id": "accepted_base", "count": len(contract["instruments"])},
                    {"id": "legacy_target_stocks", "count": len(legacy["stocks"])}],
        "legacy_catalogue_count": legacy["catalogue_count"],
        "legacy_inactive_count": legacy["inactive_count"],
        "market_instruments": [{"instrument": code,
                                "coverage": "PLANNED_DAILY_BENCHMARK" if code == "sh.510300"
                                else "CATALOGUED_NOT_PLANNED"} for code in market],
        "benchmark": {"code": "sh.510300", "separate_from_stock_count": True},
        "legacy_prices_imported": False,
    }
    pool.write_json(output / "universe.json", {"instruments": members, **catalog,
                                              "selection_before_history_fetch": True})
    successor = pool.build_contract(
        master_sha256=pool.file_hash(output / "master.json"),
        calendar_sha256=pool.file_hash(output / "calendar.json"),
        instruments=members, sessions=sessions, start=contract["start"], end=end,
        feature_lookback_sessions=contract["feature_lookback_sessions"],
    )
    successor["selection"] = {
        "order": "SORTED_UNION_FROZEN_MEMBERSHIP", "include_delisted": True,
        "no_history_completeness_filter": True, "members_sha256": pool.digest(members),
        "source_policy": "ACCEPTED_BASE_PRICES_LEGACY_MEMBERSHIP_ONLY",
    }
    # The original research experiment endpoints stay frozen; later sessions are
    # collected data, not an automatic extension of its observed-test segment.
    successor["segments"] = contract["segments"]
    successor["dataset_id"] = pool.digest({k: v for k, v in successor.items()
                                           if k != "dataset_id"})
    pool.write_json(output / "contract.json", successor)
    plan = {
        "schema_version": "qtrade.unified-daily-extension.v1", "base_root": str(base),
        "base_pins": {name: pin(base / name) for name in BASE_REFERENCES},
        "legacy_catalogue": {"path": str(legacy_catalogue_path.resolve()), "pin": legacy_pin},
        "base_end": contract["end"], "refresh_from_year": int(contract["end"][:4]),
        "new_sessions": [day for day in sessions if day > contract["end"]],
        "members_sha256": pool.digest(members), "catalog": catalog,
        "price_policy": "REUSE_PRIOR_ANNUAL_BYTES_REFRESH_TERMINAL_YEAR_VERIFY_EXACT_OVERLAP"
                        "_ELSE_FULL_HISTORY_PAIR",
        "historical_available_at": None, "historical_pit_certified": False,
        "execution_admitted": False, "live_trading_enabled": False,
        "created_at": datetime.now(UTC).isoformat(),
    }
    pool.write_json(output / "extension-plan.json", plan)
    validate_extension_membership(output)
    return plan


def _base_pair(base: Path, code: str, contract: dict[str, Any],
               manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    pair = {}
    for kind, flag in KINDS:
        name = f"raw/{code}/{kind}.json"
        record = pool.read_json(base / name)
        _require(pin(base / name) == manifest["files"].get(name), "BASE_SOURCE_PIN_INVALID")
        pool._source_rows(record, code=code, start=contract["start"], end=contract["end"],
                          adjustflag=flag)
        pool.verify_fragments(base, record)
        for fragment in record["fragments"]:
            name = fragment["path"]
            _require(pin(base / name) == manifest["files"].get(name),
                     "BASE_FRAGMENT_NOT_PINNED")
        pair[kind] = record
    return pair


def _overlap_identical(old: dict[str, Any], new: dict[str, Any],
                       start: str, end: str) -> bool:
    before = [row for row in old["rows"] if start <= row["date"] <= end]
    after = [row for row in new["rows"] if start <= row["date"] <= end]
    # Empty/dead histories provide no adjustment anchor. They use a full pair.
    return before == after and any(pool.valid_bar(row) for row in before)


def _receipts(root: Path, code: str) -> list[Path]:
    return sorted((root / "symbol-attempts" / code).glob("[0-9][0-9][0-9].json"))


def _quarantine_partial(root: Path, code: str, number: int) -> list[str]:
    """Retain only this unfinished new-version symbol; never delete source data."""
    destination = root / "recovery" / code / f"{number:03d}"
    moves = [(root / "raw" / code, destination / "raw"),
             (root / "fragments" / code, destination / "fragments"),
             (root / "daily" / f"{code}.parquet", destination / "daily.parquet")]
    if code == "sh.510300":
        moves.append((root / "benchmark" / "sh.510300.parquet",
                      destination / "benchmark.parquet"))
    retained = []
    for source, target in moves:
        if not source.exists():
            if target.exists():
                retained.append(target.relative_to(root).as_posix())
            continue
        _require(not source.is_symlink() and source.resolve().is_relative_to(root.resolve())
                 and target.resolve().is_relative_to(root.resolve())
                 and not target.exists(), "RECOVERY_PATH_CONFLICT")
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        retained.append(target.relative_to(root).as_posix())
    return retained


def recover_incomplete_symbol(root: Path, code: str) -> None:
    """Convert a crash without a terminal receipt to a consumed uncertain attempt."""
    receipts = [pool.read_json(path) for path in _receipts(root, code)]
    if any(receipt.get("state") == "SUCCEEDED" for receipt in receipts):
        return
    candidates = sorted((root / "candidates" / code).glob("[0-9][0-9][0-9]"))
    for candidate in candidates:
        number = int(candidate.name)
        receipt_path = root / "symbol-attempts" / code / f"{number:03d}.json"
        if not receipt_path.exists():
            retained = _quarantine_partial(root, code, number)
            _write_receipt(receipt_path, {
                "code": code, "attempt": number, "state": "UNCERTAIN",
                "error_code": "PROCESS_EXIT_WITHOUT_TERMINAL_RECEIPT",
                "recovery_paths": retained, "observed_at": datetime.now(UTC).isoformat(),
            })


def extend_symbol(root: Path, code: str, *,
                  capture_partitioned: Callable[..., dict[str, Any]], vendor: Any,
                  maximum_attempts: int = 1) -> dict[str, Any]:
    """One bounded attempt; all failures and both candidate histories survive."""
    _require(1 <= maximum_attempts <= 999, "ATTEMPT_BOUND_INVALID")
    _require(not (root / "manifest.json").exists(), "SEALED_ROOT_IMMUTABLE")
    contract, plan = (pool.read_json(root / name)
                       for name in ("contract.json", "extension-plan.json"))
    _require(code in [*contract["instruments"], "sh.510300"], "SYMBOL_OUTSIDE_PLAN")
    _require(normalize_code(code) == code, "SECURITY_CODE_INVALID")
    recover_incomplete_symbol(root, code)
    previous = _receipts(root, code)
    for path in previous:
        receipt = pool.read_json(path)
        if receipt.get("state") == "SUCCEEDED":
            return dict(receipt)
    _require(len(previous) < maximum_attempts, "SYMBOL_ATTEMPTS_EXHAUSTED")
    number = len(previous) + 1
    attempt_root = root / "candidates" / code / f"{number:03d}"
    _require(not attempt_root.exists(), "ATTEMPT_DIRECTORY_CONFLICT")
    attempt_root.mkdir(parents=True)
    base = Path(plan["base_root"])
    receipt: dict[str, Any] = {"code": code, "attempt": number, "started_at":
                              datetime.now(UTC).isoformat(), "state": "FAILED"}
    try:
        base_contract = pool.read_json(base / "contract.json")
        base_manifest = pool.read_json(base / "manifest.json")
        reusable = code in [*base_contract["instruments"], "sh.510300"]
        pair = _base_pair(base, code, base_contract, base_manifest) if reusable else {}
        selected = attempt_root / "overlap"
        reused = []
        if reusable:
            for kind, _ in KINDS:
                for fragment in pair[kind]["fragments"]:
                    if int(fragment["start"][:4]) < plan["refresh_from_year"]:
                        name = fragment["path"]
                        copy_exact(base / name, selected / name, base_manifest["files"][name])
                        reused.append({"path": name, **base_manifest["files"][name]})

        def capture_pair(destination: Path) -> dict[str, dict[str, Any]]:
            result = {}
            for kind, flag in KINDS:
                request = {"code": code, "fields": pool.FIELDS,
                           "start_date": contract["start"], "end_date": contract["end"],
                           "frequency": "d", "adjustflag": flag}
                record = capture_partitioned(vendor, request, root=destination, basis=kind)
                pool._source_rows(record, code=code, start=contract["start"],
                                  end=contract["end"], adjustflag=flag)
                pool.verify_fragments(destination, record)
                result[kind] = record
            return result

        captured = capture_pair(selected)
        anchor_start = max(contract["start"], f"{plan['refresh_from_year']}-01-01")
        receipt["overlap_checks"] = {}
        if reusable:
            for kind, _ in KINDS:
                before = [r for r in pair[kind]["rows"]
                          if anchor_start <= r["date"] <= plan["base_end"]]
                after = [r for r in captured[kind]["rows"]
                         if anchor_start <= r["date"] <= plan["base_end"]]
                receipt["overlap_checks"][kind] = {
                    "base_rows": len(before), "new_rows": len(after),
                    "base_rows_sha256": pool.digest(before), "new_rows_sha256": pool.digest(after),
                    "exact_equal": before == after,
                }
        consistent = reusable and all(_overlap_identical(pair[kind], captured[kind],
                                                       anchor_start, plan["base_end"])
                                      for kind, _ in KINDS)
        receipt["overlap_exact"] = bool(consistent)
        receipt["source_policy"] = "VERIFIED_ANNUAL_REUSE" if consistent else "FULL_HISTORY_PAIR"
        if reusable and not consistent:
            selected = attempt_root / "full-history"
            captured = capture_pair(selected)
            reused = []
        receipt["reused_fragments"] = reused
        # Commit neither basis until both pass validation. A crash during commit
        # remains uncertain and cannot silently reuse the same version/attempt.
        committed = []
        for kind, _ in KINDS:
            for fragment in captured[kind]["fragments"]:
                name = fragment["path"]
                copy_exact(selected / name, root / name, pin(selected / name))
                committed.append(root / name)
            raw_path = root / "raw" / code / f"{kind}.json"
            pool.write_json(raw_path, captured[kind])
            committed.append(raw_path)
        if code == "sh.510300":
            pool.materialize_benchmark(root)
        else:
            pool.materialize_symbol(root, code)
        committed.append(root / ("benchmark" if code == "sh.510300" else "daily")
                         / f"{code}.parquet")
        _sync_committed(committed)
        receipt.update({"state": "SUCCEEDED", "source_rows":
                        {kind: len(captured[kind]["rows"]) for kind, _ in KINDS},
                        "new_session_rows": {
                            kind: sum(row["date"] in plan["new_sessions"]
                                      for row in captured[kind]["rows"])
                            for kind, _ in KINDS}})
    except Exception as error:
        # Network exception text can contain secrets. Preserve only a type and
        # our own static validation code; actual public captures remain on disk.
        message = str(error)
        receipt["error_type"] = type(error).__name__
        receipt["error_code"] = message if re.fullmatch(r"[A-Z][A-Z0-9_]+", message) else None
        receipt["recovery_paths"] = _quarantine_partial(root, code, number)
    receipt["finished_at"] = datetime.now(UTC).isoformat()
    _write_receipt(root / "symbol-attempts" / code / f"{number:03d}.json", receipt)
    return receipt


def extension_progress(root: Path, *, maximum_attempts: int = 1) -> dict[str, Any]:
    contract, plan = (pool.read_json(root / name)
                       for name in ("contract.json", "extension-plan.json"))
    codes = ["sh.510300", *contract["instruments"]]
    completed, failed, pending = [], [], []
    for code in codes:
        receipts = [pool.read_json(path) for path in _receipts(root, code)]
        attempts = {r["attempt"] for r in receipts}
        attempts.update(int(path.name) for path in
                        (root / "candidates" / code).glob("[0-9][0-9][0-9]"))
        if any(r.get("state") == "SUCCEEDED" for r in receipts):
            completed.append(code)
        elif len(attempts) >= maximum_attempts:
            failed.append(code)
        else:
            pending.append(code)
    status = "IN_PROGRESS" if pending else "BLOCKED" if failed else "READY_FOR_SEAL"
    if (root / "manifest.json").exists():
        status = "READY_FOR_AUDIT" if not failed and not pending else "BLOCKED"
    return {"status": status, "dataset_root": str(root.resolve()),
            "dataset_id": contract["dataset_id"], "data_end": contract["end"],
            "progress": {"completed": len(completed), "total": len(codes),
                         "failed": len(failed), "phase": status},
            "failed_symbols": failed, "pending_symbols": pending, "catalog": plan["catalog"],
            "formal_experiments_allowed": False, "live_trading_enabled": False}


def seal_extension(root: Path, *, maximum_attempts: int = 1) -> dict[str, Any]:
    validate_extension_membership(root)
    progress = extension_progress(root, maximum_attempts=maximum_attempts)
    _require(progress["status"] == "READY_FOR_SEAL", "INCOMPLETE_CANNOT_SEAL")
    pool.seal_manifest(root, manifest_writer=_write_receipt)
    return extension_progress(root, maximum_attempts=maximum_attempts)
