"""One fresh independent PAPER book, one process, at most two real future sessions.

This finite operator-invoked observer never reopens a started book, retries a
collector, reconciles HALT, changes a clock, or publishes READY/ACTIVE/current.
Network collectors use the existing data interpreter; scoring uses Qlib Python.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime, timedelta
from datetime import time as day_time
from pathlib import Path, PurePosixPath
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RAW_SCHEMA = "qtrade.qlib-core-independent-forward-raw.v1"


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError("QLIB_CORE_OBSERVER_" + reason)


def _clock() -> datetime:
    return datetime.now(UTC)


def _status_source_options(args: argparse.Namespace) -> tuple[str, Path | None, str | None]:
    """Preserve legacy programmatic Namespace callers without the new CLI fields."""
    mode = getattr(args, "status_source_mode", "legacy")
    require(mode in {"legacy", "natural-qualified"}, "EXPLICIT_STATUS_SOURCE_MODE")
    return (mode, getattr(args, "natural_status_plan", None),
            getattr(args, "natural_status_plan_sha256", None))


def _pin(path: Path) -> dict[str, Any]:
    from qtrade.research.data_versions import file_hash
    from qtrade.research.qlib_core.contract import plain_path

    path = plain_path(path)
    require(path.is_file(), "INPUT_FILE_REQUIRED")
    return {"path": str(path), "sha256": file_hash(path), "bytes": path.stat().st_size}


def _literal_sources(name: str) -> tuple[str, ...]:
    """Read trusted collector metadata without importing its API-only environment."""
    from qtrade.research.qlib_core.contract import plain_path

    path = plain_path(REPO / name)
    require(path.is_relative_to(REPO) and path.is_file(), "SOURCE_CATALOG_PATH")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        definitions = [node for node in tree.body if isinstance(node, ast.Assign)
                       and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                       and node.targets[0].id == "SOURCES"]
        writes = [node for node in ast.walk(tree) if isinstance(node, ast.Name)
                  and node.id == "SOURCES" and not isinstance(node.ctx, ast.Load)]
        require(len(definitions) == len(writes) == 1, "SINGLE_LITERAL_SOURCE_CATALOG")
        require(not any(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "SOURCES"
            or isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
            and node.value.id == "SOURCES" and not isinstance(node.ctx, ast.Load)
            for node in ast.walk(tree)
        ), "SINGLE_LITERAL_SOURCE_CATALOG")
        value = ast.literal_eval(definitions[0].value)
    except (SyntaxError, TypeError, ValueError):
        raise ValueError("QLIB_CORE_OBSERVER_SINGLE_LITERAL_SOURCE_CATALOG") from None
    require(type(value) is tuple and bool(value)
            and all(type(item) is str for item in value), "LITERAL_SOURCE_NAMES")
    require(len(set(value)) == len(value), "DUPLICATE_SOURCE_NAMES")
    for item in value:
        relative = PurePosixPath(item)
        require(not relative.is_absolute() and item == relative.as_posix()
                and ".." not in relative.parts and ":" not in item and "\\" not in item
                and relative.suffix == ".py", "SAFE_SOURCE_NAME")
        target = plain_path(REPO / item)
        require(target.is_relative_to(REPO) and target.is_file(), "SOURCE_FILE_REQUIRED")
    return value


def _sources() -> dict[str, str]:
    from qtrade.research.data_versions import file_hash
    from qtrade.research.qlib_core import forward

    names = set(forward._sources()) | set(_literal_sources(
        "scripts/collect_qlib_core_forward_raw.py")) | set(_literal_sources(
        "scripts/collect_qlib_core_forward_status.py")) | {
        "scripts/run_qlib_core_forward_observer.py", "scripts/collect_forward_constraints.py",
        "src/qtrade/research/natural_status_reader.py",
        "src/qtrade/research/natural_status_projection_core.py",
    }
    return {name: file_hash(REPO / name) for name in sorted(names)}


def _raw_report(path: Path, scope: list[str]) -> dict[str, Any]:
    from qtrade.research.qlib_core.contract import inventory, read_json
    from qtrade.research.workflow import digest

    value = read_json(path)
    declared = value.get("instruments")
    nested = value.get("scope", {}).get("instruments")
    require(declared is not None or nested is not None, "RAW_SCOPE_REQUIRED")
    require((declared is None or declared == scope) and (nested is None or nested == scope),
            "RAW_SCOPE_CHANGED")
    require(value["schema_version"] == RAW_SCHEMA
            and value["state"] == "FULL_SCOPE_RAW_BASELINE_AVAILABLE"
            and value["full_scope_reader_usable"] is True
            and value["report_id"] == digest({k: v for k, v in value.items() if k != "report_id"})
            and value["files"] == inventory(path.parent, excluded=("report.json",)),
            "RAW_REPORT_BYTES_OR_STATE")
    return value


def _combined_store(reports: list[dict[str, Any]], output: Path) -> None:
    """Copy only original batch/blob bytes; preserve every source receipt clock."""
    from qtrade.research.qlib_core.contract import plain_path, write_once
    from scripts.unified_store import UnifiedBatchStore

    output.mkdir()
    lineage = []
    for report in reports:
        store = UnifiedBatchStore(plain_path(Path(report["store_root"])))
        batch = report["batch_id"]
        require(_pin(store.batch_path(batch))["sha256"] == report["batch_manifest_sha256"],
                "ORIGINAL_BATCH_MANIFEST_CHANGED")
        manifest = store.load(batch)  # Full physical source verification, no reconstruction.
        paths = [store.batch_path(batch)]
        paths += [store._blob_path(ref["sha256"], ref["suffix"])
                  for ref in (manifest["raw"], manifest["normalized"]) if ref is not None]
        for source in paths:
            pin = _pin(source)
            target = output / source.relative_to(store.root)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                require(_pin(target)["sha256"] == pin["sha256"], "STORE_COPY_CONFLICT")
            else:
                with target.open("xb") as stream:
                    stream.write(source.read_bytes())
                require(_pin(target)["sha256"] == pin["sha256"], "STORE_COPY_CHANGED")
            require(_pin(source) == pin, "ORIGINAL_RAW_CHANGED_DURING_COPY")
            lineage.append(pin)
        require(UnifiedBatchStore(output).load(batch) == manifest, "COMBINED_BATCH_CHANGED")
    write_once(output / "copy-lineage.json", {"original_files": lineage,
               "byte_copy_only": True, "source_clocks_rewritten": False})


def _child(args: argparse.Namespace, name: str, interpreter: Path, module: str,
           arguments: list[str], expiry: datetime) -> None:
    from qtrade.research.qlib_core.contract import write_once

    require(module in {"scripts.run_qlib_core_forward", "scripts.collect_forward_constraints",
            "scripts.collect_qlib_core_forward_raw", "scripts.collect_qlib_core_forward_status",
            "scripts.collect_qlib_core_forward_signal"}, "CONTROLLED_CHILD_MODULE")
    remaining = (expiry - _clock()).total_seconds()
    require(remaining > 0, "EXPIRED")
    env = {key: os.environ[key] for key in ("PATH", "LC_ALL", "LANG", "TZ",
           "QTRADE_AKSHARE_NONCOMMERCIAL_ACK", "QTRADE_RESEARCH_DEPENDENCY_ROOT",
           "QTRADE_RESEARCH_DEPENDENCY_MANIFEST_SHA256") if key in os.environ}
    env.update(LIVE_TRADING_ENABLED="false", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONHASHSEED="0", PYTHONPATH=str(REPO / "src") + os.pathsep + str(REPO),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    command = [str(interpreter), "-B", "-P", "-m", module, *arguments]
    log = args.output_root / "children"
    write_once(log / (name + ".intent.json"), {"argv": command, "at": _clock().isoformat(),
               "automatic_retry": False})
    with (log / (name + ".stdout.log")).open("xb") as stdout, \
            (log / (name + ".stderr.log")).open("xb") as stderr:
        result = subprocess.run(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                stdout=stdout, stderr=stderr, timeout=min(1200, remaining),
                                check=False)
    write_once(log / (name + ".exit.json"), {"returncode": result.returncode,
               "at": _clock().isoformat(), "automatic_retry": False})
    require(result.returncode == 0, "CHILD_FAILED_" + name.upper().replace("-", "_"))


def run(args: argparse.Namespace) -> dict[str, Any]:
    from qtrade.market_data.akshare import SHANGHAI
    from qtrade.monitoring.data_freshness import Calendar
    from qtrade.research.qlib_core import forward
    from qtrade.research.qlib_core.contract import read_json, write_once
    from qtrade.risk import KillState

    status_source_mode, natural_status_plan, natural_status_plan_sha256 = _status_source_options(args)
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(not args.account_root.exists() and not args.output_root.exists(), "CREATE_ONLY_ROOT")
    require(re.fullmatch(r"[a-f0-9]{40}", args.source_revision) is not None, "SOURCE_REVISION")
    require(args.qlib_python.resolve() == Path(sys.executable).resolve(), "QLIB_PARENT_REQUIRED")
    expiry = datetime.fromisoformat(args.expires_at)
    now = _clock()
    require(expiry.tzinfo is not None and now < expiry <= now + timedelta(days=7), "FINITE_EXPIRY")
    require(_pin(args.candidate)["sha256"] == args.candidate_sha256, "CANDIDATE_PIN")
    require(_pin(args.calendar)["sha256"] == args.calendar_sha256, "CALENDAR_PIN")
    require(_pin(args.baseline_report)["sha256"] == args.baseline_report_sha256, "BASELINE_PIN")
    candidate = forward.read_candidate(args.candidate)
    scope = candidate["scope"]
    require(len(scope) == 5, "CURRENT_SCOPE_COLLECTOR_REQUIRES_FIVE")
    calendar = Calendar(args.calendar)
    readiness = forward.admission_readiness(
        candidate_path=args.candidate, dataset_root=args.initial_dataset_root, calendar=calendar)
    require(readiness["target_ready"] is True, "INITIAL_ADMISSION_WAITING")
    first_open = datetime.fromisoformat(readiness["execution_at"])
    second_open = forward.next_execution(
        first_open.astimezone(SHANGHAI).date().isoformat(), calendar)
    days = [stamp.astimezone(SHANGHAI).date() for stamp in (first_open, second_open)]
    require(now < first_open and datetime.combine(days[-1], day_time(16, 35), SHANGHAI)
            < expiry <= datetime.combine(days[-1] + timedelta(days=1), day_time(), SHANGHAI),
            "TWO_FUTURE_SESSIONS_WITH_SAME_DAY_EXPIRY")
    natural_plan_ref = None
    if status_source_mode == "natural-qualified":
        require(natural_status_plan is not None and natural_status_plan_sha256 is not None,
                "EXPLICIT_NATURAL_STATUS_PLAN_REQUIRED")
        from qtrade.research.natural_status_reader import validate_plan
        natural_plan_ref = _pin(natural_status_plan)
        require(natural_plan_ref["sha256"] == natural_status_plan_sha256, "NATURAL_STATUS_PLAN_PIN")
        natural_plan = validate_plan(path=natural_status_plan,
            expected={key: natural_plan_ref[key] for key in ("bytes", "sha256")}, now=now,
            candidate_id=candidate["candidate_id"], scope=scope, days=[str(day) for day in days],
            account_root=args.account_root, observer_root=args.output_root)
        require(natural_plan["calendar"]["path"] == str(args.calendar)
                and natural_plan["calendar"]["sha256"] == args.calendar_sha256
                and all(datetime.fromisoformat(item["input_deadline"]) < expiry
                        for item in natural_plan["sessions"]), "NATURAL_STATUS_CALENDAR_OR_EXPIRY")
    else:
        require(natural_status_plan is None and natural_status_plan_sha256 is None,
                "LEGACY_STATUS_NO_NATURAL_PLAN")
    baseline = _raw_report(args.baseline_report, scope)
    require(baseline["day"] == readiness["data"]["actual_end"]
            and baseline["calendar_sha256"] == args.calendar_sha256
            and datetime.fromisoformat(baseline["finished_at"]) < first_open,
            "PREOPEN_PREVIOUS_RAW_BASELINE")
    protected = (args.candidate, args.calendar, args.base_root, args.initial_dataset_root,
                 args.baseline_report.parent, args.lease_path)
    args.output_root = forward._new_root(args.output_root, (*protected, args.account_root))
    args.account_root = forward._new_root(args.account_root, (*protected, args.output_root))
    sources = _sources()
    executables = {key: str(getattr(args, key).resolve())
                   for key in ("qlib_python", "data_python")}
    inputs = [_pin(path) for path in (args.candidate, args.calendar, args.baseline_report,
              args.lease_path, args.qlib_python.resolve(), args.data_python.resolve())]
    if natural_plan_ref is not None:
        inputs.append(natural_plan_ref)
    for root in (args.base_root, args.initial_dataset_root):
        inputs.extend(_pin(root / name) for name in (
            "contract.json", "manifest.json", "quality-acceptance.json"))
    args.output_root.mkdir()  # Exclusive run claim; no resume, overwrite or old-book adoption.
    (args.output_root / "children").mkdir()
    plan = {"schema_version": "qtrade.qlib-core-forward-observer.v1", "max_sessions": 2,
            "days": [str(day) for day in days], "expires_at": expiry.isoformat(),
            "configuration": {key: str(value) for key, value in vars(args).items()},
            "candidate_id": candidate["candidate_id"], "inputs": inputs, "sources": sources,
            "executable_bindings": executables,
            "live_trading_enabled": False, "automatic_recovery": False, "automatic_retry": False,
            "classification": "NEW_INDEPENDENT_ENGINEERING_PILOT_NOT_ORIGINAL_ACCOUNTS"}
    write_once(args.output_root / "plan.json", plan)
    plan_pin = _pin(args.output_root / "plan.json")
    account = None
    observed = []

    def guard() -> None:
        require(_clock() < expiry, "EXPIRED")
        require(_sources() == sources and _pin(Path(plan_pin["path"])) == plan_pin
                and all(str(getattr(args, key).resolve()) == target
                        for key, target in executables.items())
                and all(_pin(Path(pin["path"])) == pin for pin in inputs),
                "SOURCE_OR_INPUT_CHANGED")
        if account is not None:
            require(account.book.bundle.runtime.status.running
                    and account.book.bundle.risk.state is KillState.NORMAL,
                    "RUNTIME_HALTED_NO_RECOVERY")

    def score(root: Path, target: Path, name: str) -> None:
        guard()
        _child(args, name, args.qlib_python, "scripts.run_qlib_core_forward", [
            "score-target", "--candidate", str(args.candidate), "--calendar", str(args.calendar),
            "--dataset-root", str(root), "--output", str(target)], expiry)
        guard()

    try:
        initial_target = args.output_root / "initial-target"
        score(args.initial_dataset_root, initial_target, "initial-score")
        forward.create_new_account(
            root=args.account_root, candidate_path=args.candidate, actor=args.actor)
        account = forward.NativeForwardAccount(args.account_root, args.candidate)
        account.start_fresh(
            actor=args.actor, dataset_root=args.initial_dataset_root, calendar=calendar)
        guard()
        account.freeze_target(target_root=initial_target, calendar=calendar)
        for index, day in enumerate(days):
            close = datetime.combine(day, day_time(16, 35), SHANGHAI)
            while _clock() < close:
                guard()
                time.sleep(min(30, max(0, (close - _clock()).total_seconds())))
            guard()
            require(_clock().astimezone(SHANGHAI).date() == day, "NO_HISTORICAL_OBSERVE")
            case = args.output_root / str(day)
            case.mkdir()
            common = [argument for code in scope for argument in ("--instrument", code)]
            # Two bounded HTTP attempts only; no collector, job or Book replay.
            for name, module, extra in (
                ("raw", "scripts.collect_qlib_core_forward_raw",
                 ["--source-revision", args.source_revision]),
                ("status", "scripts.collect_qlib_core_forward_status",
                 ["--source-revision", args.source_revision, "--lease-path", str(args.lease_path)]),
                ("constraints", "scripts.collect_forward_constraints",
                 ["--session", str(day), "--quote-source", "tencent", "--http-attempts", "2"]),
            ):
                if name == "status" and natural_plan_ref is not None:
                    continue  # Explicit contract branch; no anonymous status fallback.
                guard()
                _child(args, str(day) + "-" + name, args.data_python, module,
                       [*common, "--calendar", str(args.calendar), "--output-root",
                        str(case / name), *extra], expiry)
                guard()
            current = _raw_report(case / "raw/report.json", scope)
            require(current["day"] == str(day), "RAW_NOT_TODAY")
            _combined_store([baseline, current], case / "combined-store")
            if natural_plan_ref is None:
                status_records = read_json(case / "status/report.json")["status_records"]
            else:
                from qtrade.research.natural_status_reader import bind_status_source
                while True:
                    guard()
                    status_source = bind_status_source(path=natural_status_plan,
                        expected={key: natural_plan_ref[key] for key in ("bytes", "sha256")},
                        session=str(day), now=_clock())
                    if status_source["state"] == "STATUS_SOURCE_CHECKS_PASSED_NOT_ACCOUNT_ADMISSION":
                        status_root = case / "natural-status-references"
                        status_root.mkdir()
                        status_records = {}
                        for code, reference in status_source["status_references"].items():
                            path = status_root / (code + ".json")
                            write_once(path, reference)  # New reference schema, no vendor receipt claim.
                            status_records[code] = _pin(path)
                        break
                    require(status_source["state"] == "WAITING_FOR_PREDECLARED_NATURAL_QUALIFIED_SOURCE",
                            "NATURAL_STATUS_SOURCE_REJECTED")
                    time.sleep(5)  # Deadline is checked by the reader on each bounded wait.
            request = {"day": str(day), "store_root": str(case / "combined-store"),
                "batch_ids": [current["batch_id"]], "previous_batch_ids": [baseline["batch_id"]],
                "constraint_root": str(case / "constraints"),
                "constraint_quote_source": "tencent",
                "constraint_manifest_sha256": _pin(case / "constraints/manifest.json")["sha256"],
                "status_records": status_records,
                **({"natural_status_plan": natural_plan_ref} if natural_plan_ref is not None else {})}
            write_once(case / "observe-request.json", request)
            checked = forward.check_observed_constraints(
                candidate_path=args.candidate, calendar=calendar, request=request)
            write_once(case / "constraint-check.json", checked)
            require(checked["state"] in {
                "CONSTRAINT_INPUTS_COMPLETE", "CONSTRAINT_INPUTS_COMPLETE_WITH_ORDER_EXCLUSIONS",
            }, "SOURCE_CONSTRAINTS_WAITING")
            guard()
            row = account.book.db.execute(
                "SELECT COUNT(*) FROM sessions WHERE day=?", (str(day),)).fetchone()
            require(row[0] == 0, "NO_SESSION_REPLAY")
            result = account.observe(calendar=calendar, request=request)
            write_once(case / "observation.json", result)
            completed = account.book.db.execute(
                "SELECT status FROM sessions WHERE day=?", (str(day),)).fetchone()
            require(completed == ("COMPLETE",)
                    and result["observation"]["status"] in {"PAPER_OBSERVED", "PAPER_MARK_ONLY"}
                    and result["observation"]["net_asset_value"] is not None, "UNRESOLVED_SESSION")
            observed.append(str(day))
            guard()
            if index == 0:
                signal_root, target_root = case / "next-signal", case / "next-target"
                guard()
                if natural_plan_ref is None:
                    _child(args, str(day) + "-signal", args.data_python,
                        "scripts.collect_qlib_core_forward_signal", [*common, "--base-root",
                        str(args.base_root), "--collect-metadata", "--calendar", str(args.calendar),
                        "--source-revision", args.source_revision, "--lease-path", str(args.lease_path),
                        "--output-root", str(signal_root)], expiry)
                else:
                    # Same qualified dataset already pinned/replayed by status binding.
                    # Reuse forward._signal_source's existing full-dataset admission.
                    signal_root = Path(next(item["dataset_root"] for item in natural_plan["sessions"]
                                            if item["session"] == str(day)))
                score(signal_root, target_root, str(day) + "-score")
                account.freeze_target(target_root=target_root, calendar=calendar)
                baseline = current
        result = {"state": "BOUNDED_TWO_SESSIONS_OBSERVED_REQUIRES_ACCEPTANCE_REVIEW",
                  "observed_sessions": observed, "account_root": str(args.account_root),
                  "future_session_accepted": False, "live_trading_enabled": False}
        write_once(args.output_root / "result.json", result)
        return result
    except BaseException as error:
        if account is not None:
            account.book.bundle.report_incident(
                "bounded native observer stopped; explicit review required")
        write_once(args.output_root / "failure.json", {"state": "STOPPED_REQUIRES_HUMAN_REVIEW",
            "error_type": type(error).__name__, "observed_sessions": observed,
            "traceback": traceback.format_exc(), "automatic_retry": False,
            "automatic_recovery": False, "future_session_accepted": False})
        raise
    finally:
        if account is not None:
            try:
                account.book.bundle.runtime.stop(actor=args.actor)
            finally:
                account.close()


def main() -> None:
    from qtrade.research_startup import configure_numeric_startup

    configure_numeric_startup()
    require(sys.version_info[:2] == (3, 11), "AUDITED_QLIB_PYTHON_311_REQUIRED")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "calendar", "initial-dataset-root", "base-root", "baseline-report",
                 "account-root", "output-root", "data-python", "qlib-python", "lease-path"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("candidate-sha256", "calendar-sha256", "baseline-report-sha256",
                 "source-revision", "expires-at", "actor"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--status-source-mode", choices=("legacy", "natural-qualified"), default="legacy")
    parser.add_argument("--natural-status-plan", type=Path)
    parser.add_argument("--natural-status-plan-sha256")
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
