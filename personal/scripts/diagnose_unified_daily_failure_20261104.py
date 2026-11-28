"""Read existing daily failure evidence; never log in, collect, recover or publish.

No production module is imported. Receipt counts describe checkpoints, not
independent data-quality acceptance. The output is stdout unless a new path
outside the service tree is explicitly supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = "qtrade.unified-daily-failure-diagnosis.v1"
SOURCE_FILES = (
    "scripts/run_unified_daily_service.py",
    "scripts/step_unified_daily_data.py",
    "scripts/extend_dynamic_pool.py",
    "scripts/collect_dynamic_pool.py",
    "scripts/collect_pit_evidence.py",
    "src/qtrade/research/unified_daily_data.py",
)
CODE = re.compile(r"(?:sh|sz)\.[0-9]{6}")
ATTEMPT = re.compile(r"[a-f0-9]{32}")


def require(value: Any, reason: str) -> None:
    if not value:
        raise ValueError("DAILY_DIAG_" + reason)


def file_pin(path: Path) -> dict[str, Any]:
    require(path.suffix in {".json", ".py", ".log"}, "FILE_KIND")
    require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
            "REGULAR_UNALIASED_FILE_REQUIRED")
    before = path.stat()
    require(before.st_nlink == 1 and before.st_size <= 16_000_000, "FILE_BOUND")
    raw = path.read_bytes()
    after = path.stat()
    require(len(raw) == before.st_size and all(
        getattr(before, key) == getattr(after, key) for key in (
            "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")), "CHANGED_DURING_READ")
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


class Reader:
    def __init__(self, root: Path):
        require(root.is_absolute() and root.is_dir()
                and not any(p.is_symlink() for p in (root, *root.parents)), "ROOT")
        self.root = root
        self.pins: dict[str, dict[str, Any]] = {}

    def document(self, relative: str) -> dict[str, Any]:
        path = self.root / relative
        require(path.resolve().is_relative_to(self.root.resolve()), "PATH_ESCAPE")
        pin = file_pin(path)
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pin["sha256"], "CHANGED_BETWEEN_READS")
        value = json.loads(raw)
        require(type(value) is dict, "JSON_OBJECT")
        self.pins[relative] = pin
        return value

    def exists(self, relative: str) -> bool:
        return (self.root / relative).is_file()


def diagnostics_flags(value: Any) -> dict[str, Any]:
    """Do not echo arbitrary transport text, URLs, session IDs or credentials."""
    text = value if isinstance(value, str) else ""
    lower = text.lower()
    return {"nonempty": bool(text), "characters": len(text),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "timeout_observed": any(word in lower for word in ("timeout", "timed out", "超时")),
            "empty_receive_observed": any(word in lower for word in (
                "receive empty", "recv empty", "empty data", "receive message is empty")),
            "connection_observed": any(word in lower for word in (
                "connection", "socket", "连接"))}


def numeric_code(value: Any) -> str | None:
    return str(value) if re.fullmatch(r"[0-9]{1,12}", str(value)) else None


def query_evidence(reader: Reader, version: str, failure: dict[str, Any]) -> list[dict[str, Any]]:
    code, number = failure["code"], failure["attempt"]
    require(type(code) is str and CODE.fullmatch(code) and type(number) is int
            and 1 <= number <= 999, "FAILED_SYMBOL_IDENTITY")
    original = reader.document(f"{version}/symbol-attempts/{code}/{number:03d}.json")
    require(original == failure, "ORIGINAL_SYMBOL_RECEIPT_BINDING")
    prefix = f"{version}/candidates/{code}/{number:03d}"
    candidate = reader.root / prefix
    require(candidate.is_dir() and not candidate.is_symlink(), "CANDIDATE_REQUIRED")
    paths = sorted(candidate.glob("*/attempts/*.receipt.json"))
    require(len(paths) <= 100, "CANDIDATE_QUERY_BOUND")
    queries = []
    for path in paths:
        name = path.relative_to(reader.root).as_posix()
        receipt = reader.document(name)
        if receipt.get("state") != "FAILED":
            continue
        request = receipt["request"]
        # Frozen unified_daily_data.KINDS: raw=3, HFQ=1. QFQ=2 is not this contract.
        require(request.get("code") == code and request.get("adjustflag") in {"1", "3"}
                and request.get("frequency") == "d", "QUERY_SYMBOL_BASIS")
        identifier = receipt["attempt_id"]
        require(type(identifier) is str and ATTEMPT.fullmatch(identifier), "QUERY_ATTEMPT_ID")
        capture_name = path.with_name(identifier + ".capture.json").relative_to(
            reader.root).as_posix()
        capture = reader.document(capture_name)
        request_name = path.with_name(identifier + ".request.json").relative_to(
            reader.root).as_posix()
        original_request = reader.document(request_name)
        require(capture.get("attempt_id") == identifier
                and original_request.get("attempt_id") == identifier
                and capture["request"] == request == original_request["request"]
                and capture.get("body_complete") is False, "QUERY_CAPTURE_BINDING")
        queries.append({"receipt": name, "capture": capture_name, "request_file": request_name,
                        "request": request, "error_type": receipt.get("error_type"),
                        "vendor_code": numeric_code(receipt.get("vendor_code")),
                        "sdk_error_code": numeric_code(capture.get("sdk_error_code")),
                        "body_complete": False, "partial_rows": len(capture["rows"]),
                        "finished_at": receipt.get("finished_at"),
                        "transport": diagnostics_flags(capture.get("transport_diagnostics"))})
    require(bool(queries) or failure.get("error_code") != "VENDOR_QUERY_FAILED",
            "VENDOR_FAILURE_WITHOUT_ORIGINAL_QUERY_EVIDENCE")
    return queries


def checkpoint_counts(reader: Reader, version: str, maximum: int) -> dict[str, Any]:
    """Mirror extension_progress without importing its mutating recovery functions."""
    contract = reader.document(version + "/contract.json")
    codes = ["sh.510300", *contract["instruments"]]
    require(len(codes) == len(set(codes)) and all(CODE.fullmatch(code) for code in codes),
            "MEMBERSHIP")
    completed, failed, pending = [], [], []
    for code in codes:
        receipts = sorted((reader.root / version / "symbol-attempts" / code).glob(
            "[0-9][0-9][0-9].json"))
        require(len(receipts) <= 999, "SYMBOL_ATTEMPT_BOUND")
        records = [reader.document(path.relative_to(reader.root).as_posix()) for path in receipts]
        numbers = {record["attempt"] for record in records}
        candidate = reader.root / version / "candidates" / code
        numbers.update(int(path.name) for path in candidate.glob("[0-9][0-9][0-9]"))
        require(all(record.get("code") == code and type(record.get("attempt")) is int
                    for record in records), "SYMBOL_RECEIPT_IDENTITY")
        if any(record.get("state") == "SUCCEEDED" for record in records):
            completed.append(code)
        elif len(numbers) >= maximum:
            failed.append(code)
        else:
            pending.append(code)
    return {"completed": len(completed), "failed": len(failed), "pending": len(pending),
            "total": len(codes), "failed_symbols": failed, "first_pending_symbols": pending[:10],
            "receipt_status": ("IN_PROGRESS" if pending else
                               "BLOCKED" if failed else "READY_FOR_SEAL"),
            "manifest_exists": reader.exists(version + "/manifest.json"),
            "interpretation": "RECEIPT_CHECKPOINT_COUNTS_NOT_INDEPENDENT_DATA_ACCEPTANCE"}


def process_identity(pid: int, proc: Path = Path("/proc")) -> dict[str, Any] | None:
    path = proc / str(pid) / "stat"
    if not path.is_file():
        return None
    raw = path.read_text()
    fields = raw[raw.rfind(")") + 2:].split()
    require(raw.startswith(str(pid) + " (") and len(fields) >= 20, "PROCESS_STAT")
    return {"pid": pid, "state": fields[0], "ppid": int(fields[1]), "start": fields[19]}


def diagnose(root: Path, target: str, *, source: Path | None = None,
             owner_pid: int | None = None, owner_start: str | None = None) -> dict[str, Any]:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(datetime.fromisoformat(target).date().isoformat() == target, "TARGET_DAY")
    reader = Reader(root)
    config = reader.document("config.json")
    state = reader.document("schedule/state.json")
    health = reader.document("public/health.json")
    current = reader.document("public/current.json")
    maximum = config.get("max_attempts_per_symbol", 3)
    require(type(maximum) is int and 1 <= maximum <= 5, "ORIGINAL_SYMBOL_BOUND")
    version = "versions/" + target
    counts = checkpoint_counts(reader, version, maximum)
    # Only public service attempt paths are inspected; no account or SQLite reads.
    paths = sorted((root / "attempts").glob("*/request.json"))
    require(len(paths) <= 10_000, "SERVICE_ATTEMPT_BOUND")
    attempts = []
    for path in paths:
        request_name = path.relative_to(root).as_posix()
        request = reader.document(request_name)
        if request.get("target_day") != target:
            continue
        identifier = request["attempt_id"]
        require(ATTEMPT.fullmatch(identifier) and path.parent.name == identifier,
                "SERVICE_ATTEMPT_ID")
        folder = "attempts/" + identifier
        outcome = reader.document(folder + "/outcome.json") if reader.exists(
            folder + "/outcome.json") else None
        result = reader.document(folder + "/result.json") if reader.exists(
            folder + "/result.json") else None
        failures = [row for row in result.get("batch_attempts", [])
                    if row.get("state") != "SUCCEEDED"] if result else []
        is_failure = (bool(failures) or result is not None and result.get("status") in {
            "RETRY_REQUIRED", "BLOCKED"} or outcome is not None and (
                outcome.get("status") != "COMPLETED" or outcome.get("returncode") != 0))
        if is_failure:
            attempts.append({"attempt_id": identifier, "started_at": request["started_at"],
                             "phase": request["phase"], "outcome": outcome,
                             "result_status": result.get("status") if result else None,
                             "error_code": result.get("error_code") if result else None,
                             "progress": result.get("progress") if result else None,
                             "symbol_failures": failures})
    attempts.sort(key=lambda row: (row["started_at"], row["attempt_id"]))
    latest = attempts[-3:]
    for attempt in latest:
        log_name = "attempts/" + attempt["attempt_id"] + "/output.log"
        if reader.exists(log_name):
            path = reader.root / log_name
            pin = file_pin(path)
            reader.pins[log_name] = pin
            with path.open("rb") as handle:
                handle.seek(max(0, pin["bytes"] - 16_384))
                tail = handle.read(16_384).decode("utf-8", errors="replace")
            attempt["trace_static_errors"] = re.findall(
                r"(?m)^([A-Za-z_][A-Za-z0-9_.]*Error): ([A-Z][A-Z0-9_]{0,160})$", tail)
        for failure in attempt["symbol_failures"]:
            failure["queries"] = query_evidence(reader, version, failure)
    owner = process_identity(owner_pid) if owner_pid is not None else None
    if owner_start is not None:
        require(owner_pid is not None and owner is not None and owner["start"] == owner_start,
                "EXACT_DATA_OWNER_CHANGED")
    sources = {name: file_pin(source / name) for name in SOURCE_FILES} if source else {}
    observed_codes = sorted({
        query["sdk_error_code"] for attempt in latest for failure in attempt["symbol_failures"]
        for query in failure["queries"] if query["sdk_error_code"] is not None})
    before_semantic = {key: state.get(key) for key in (
        "config_sha256", "targets", "active_attempt", "last_attempt_id", "progress",
        "recovery_windows")}
    after = reader.document("schedule/state.json")
    after_semantic = {key: after.get(key) for key in before_semantic}
    return {"schema_version": SCHEMA, "state": "READ_ONLY_EXISTING_FAILURE_EVIDENCE",
            "observed_at": datetime.now(UTC).isoformat(), "target_day": target,
            "current_data_end": current["data_end"], "health": {key: health.get(key) for key in (
                "state", "heartbeat_at", "target_day", "target_attempts", "consecutive_failures",
                "last_error", "progress")}, "target_state": state.get("targets", {}).get(target),
            "recovery_windows": state.get("recovery_windows", []), "data_owner": owner,
            "semantic_state_stable_during_read": before_semantic == after_semantic,
            "checkpoint_counts": counts, "last_three_failed_service_attempts": latest,
            "observed_sdk_error_codes": observed_codes,
            "vendor_code_meaning": None,
            "vendor_code_meaning_requires_sdk_or_official_evidence": True,
            "source_pins": sources, "input_pins": reader.pins,
            "vendor_login_count": 0, "vendor_query_count": 0, "recovery_performed": False,
            "publication_performed": False, "sqlite_open_count": 0,
            "data_quality_accepted": False, "financial_metrics": None,
            "live_trading_enabled": False}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-root", type=Path, required=True)
    parser.add_argument("--target-day", required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--owner-pid", type=int)
    parser.add_argument("--owner-start")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output:
        require(args.output.is_absolute()
                and not args.output.resolve().is_relative_to(args.service_root.resolve())
                and not args.output.exists()
                and not any(p.is_symlink() for p in args.output.parents), "NEW_EXTERNAL_OUTPUT")
    report = diagnose(args.service_root, args.target_day, source=args.source_root,
                      owner_pid=args.owner_pid, owner_start=args.owner_start)
    raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.output:
        with args.output.open("xb") as handle:
            handle.write(raw)
        print(json.dumps({"output": str(args.output), "bytes": len(raw),
                          "sha256": hashlib.sha256(raw).hexdigest(), "state": report["state"]}))
    else:
        print(raw.decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
