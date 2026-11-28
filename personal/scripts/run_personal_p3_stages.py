"""Run isolated P3 initial portfolios and provisional analysis from frozen fits.

Use QPY to launch this file on the research host. Every invocation requires a
fresh output directory. Models are consumed from their actual completed results.
No model fit, SSH, gateway connection or service change occurs in the initial
stage. Separate children retain independent native accounts and dependency I/O.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

MODEL_IDS = ("M1", "M2", "M3", "M4")
SCHEMA = "qtrade.personal-p3-actual-stage-controller.v1"


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_P3_CONTROLLER_" + reason)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def now() -> str:
    return datetime.now(UTC).isoformat()


def resource_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def runtime_resources(
    proc_root: Path = Path("/proc"), cgroup_root: Path = Path("/sys/fs/cgroup")
) -> dict:
    """Record visible process-cgroup quotas and usage without host-memory sizing."""
    membership_text = resource_text(proc_root / "self" / "cgroup")
    membership = {}
    for line in (membership_text or "").splitlines():
        fields = line.split(":", 2)
        if len(fields) == 3:
            membership[fields[1]] = fields[2]
    mounts = []
    for line in (resource_text(proc_root / "self" / "mountinfo") or "").splitlines():
        parts = line.split(" - ", 1)
        if len(parts) != 2:
            continue
        left, right = parts[0].split(), parts[1].split()
        if len(left) >= 5 and len(right) >= 3 and right[0] in {"cgroup", "cgroup2"}:
            mounts.append(
                (right[0], PurePosixPath(left[3]), Path(left[4]), set(right[2].split(",")))
            )
    if not mounts:
        if (cgroup_root / "memory.max").is_file() or (cgroup_root / "cgroup.controllers").is_file():
            mounts.append(("cgroup2", PurePosixPath("/"), cgroup_root, set()))
        else:
            for name in ("memory", "cpu", "cpu,cpuacct", "cpuset"):
                path = cgroup_root / name
                if path.is_dir():
                    mounts.append(("cgroup", PurePosixPath("/"), path, set(name.split(","))))
    records, seen = [], set()
    for version, mount_root, mount_point, controllers in mounts:
        group = (
            membership.get("")
            if version == "cgroup2"
            else next(
                (value for key, value in membership.items() if set(key.split(",")) & controllers),
                None,
            )
        )
        try:
            relative = PurePosixPath(group or "/").relative_to(mount_root)
            path = mount_point.joinpath(*relative.parts)
            if not path.resolve().is_relative_to(mount_point.resolve()):
                path = mount_point
        except ValueError:
            path = mount_point
        while path.is_relative_to(mount_point):
            key = (version, str(path))
            if key not in seen:
                fields = (
                    (
                        "memory.max",
                        "memory.current",
                        "memory.events",
                        "cpu.max",
                        "cpu.stat",
                        "cpuset.cpus",
                        "cpuset.cpus.effective",
                    )
                    if version == "cgroup2"
                    else (
                        "memory.limit_in_bytes",
                        "memory.usage_in_bytes",
                        "memory.failcnt",
                        "cpu.cfs_quota_us",
                        "cpu.cfs_period_us",
                        "cpu.stat",
                        "cpuset.cpus",
                        "cpuset.effective_cpus",
                    )
                )
                values = {name: resource_text(path / name) for name in fields}
                if any(value is not None for value in values.values()):
                    records.append(
                        dict(
                            version=version,
                            path=str(path),
                            mount_root=str(mount_root),
                            process_group=group,
                            values=values,
                        )
                    )
                seen.add(key)
            if path == mount_point:
                break
            path = path.parent
    memory_limits, cpu_quotas = [], []
    for record in records:
        values = record["values"]
        limit = values.get("memory.max") or values.get("memory.limit_in_bytes")
        if limit is not None and limit.isdecimal() and 0 < int(limit) < 2**60:
            memory_limits.append(int(limit))
        quota_fields = (values.get("cpu.max") or "").split()
        if len(quota_fields) == 2:
            quota, period = quota_fields
        else:
            quota = values.get("cpu.cfs_quota_us") or ""
            period = values.get("cpu.cfs_period_us") or ""
        if quota.isdecimal() and period.isdecimal() and int(period) > 0:
            cpu_quotas.append(int(quota) / int(period))
    return dict(
        schema_version="qtrade.process-cgroup-resources.v1",
        captured_at=now(),
        pid=os.getpid(),
        platform=sys.platform,
        process_cgroup=membership_text,
        records=records,
        state="CAPTURED" if records else "CGROUP_FILES_UNAVAILABLE",
        memory_limit_bytes_min_visible=min(memory_limits) if memory_limits else None,
        cpu_quota_cores_min_visible=min(cpu_quotas) if cpu_quotas else None,
        usage_scope="PROCESS_CGROUP_SHARED_GROUP_USAGE",
        parallelism_auto_scaled=False,
    )


def create_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def process_ticks(pid: int) -> str | None:
    stat = Path(f"/proc/{pid}/stat")
    return stat.read_text().split(") ", 1)[1].split()[19] if stat.is_file() else None


def find_parent(p2_root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    exported = p2_root / "inputs" / "parent"
    if (exported / "task.json").is_file():
        return exported.resolve()
    reference = p2_root / "parent-reference.json"
    require(reference.is_file(), "SUPPLY_PARENT_ROOT")
    return Path(read_json(reference)["output_root"]).resolve()


def make_initial_requests(args: argparse.Namespace) -> dict[str, Any]:
    """Create pinned requests without importing numeric or dependency libraries."""
    source, p2_root = args.source.resolve(), args.p2_root.resolve()
    models, output = args.models_root.resolve(), args.output.resolve()
    parent = find_parent(p2_root, args.parent_root)
    task = read_json(parent / "task.json")
    preparation = (args.preparation_root or Path(task["preparation_root"])).resolve()
    readiness_path = (args.readiness_path or p2_root / "readiness-basis.json.gz").resolve()
    manifest_path = preparation / "market-preparation.json"
    manifest = read_json(manifest_path)
    require(manifest["market_preparation_id"] == task["preparation_id"], "PARENT_PREPARATION_ID")
    require(not output.exists(), "OUTPUT_MUST_BE_NEW")
    require(source.is_dir() and args.qpy.is_file(), "SOURCE_AND_QPY")
    for retained in (source, p2_root, models, parent, preparation):
        require(
            not output.is_relative_to(retained) and not retained.is_relative_to(output),
            "OUTPUT_INPUT_OVERLAP",
        )
    calendar = manifest["calendar"]
    sessions = [day for day in calendar if args.start <= day <= args.end]
    require(
        sessions and sessions[0] == args.start and sessions[-1] == args.end,
        "EXACT_EXECUTION_BOUNDARIES",
    )
    offsets = [calendar.index(day) for day in sessions]
    require(
        offsets[0] > 0 and offsets == list(range(offsets[0], offsets[-1] + 1)),
        "CONTINUOUS_EXECUTION_CALENDAR",
    )
    raw = readiness_path.read_bytes()
    basis = gzip.decompress(raw) if readiness_path.suffix == ".gz" else raw
    corporate_actions = task.get("corporate_actions")
    override = None
    override_argument = getattr(args, "corporate_actions_json", None)
    if override_argument is not None:
        override_path = override_argument.resolve()
        descriptor = read_json(override_path)
        require(
            type(descriptor) is dict and set(descriptor) == {"root", "sha256"},
            "CORPORATE_ACTIONS_DESCRIPTOR_FIELDS",
        )
        require(
            type(descriptor["root"]) is str
            and Path(descriptor["root"]).is_absolute()
            and type(descriptor["sha256"]) is str
            and len(descriptor["sha256"]) == 64
            and all(character in "0123456789abcdef" for character in descriptor["sha256"]),
            "CORPORATE_ACTIONS_DESCRIPTOR_VALUES",
        )
        corporate_actions = descriptor
        override = dict(
            path=str(override_path), sha256=sha256(override_path), descriptor=descriptor
        )
    common = dict(
        preparation_root=str(preparation),
        preparation_sha256=sha256(manifest_path),
        readiness_path=str(readiness_path),
        readiness_sha256=hashlib.sha256(basis).hexdigest(),
        execution_sessions=sessions,
        policy_ids=["S0"],
        unknown_bucket_cap="0.50",
        holding_policy=task.get("holding_policy"),
        corporate_actions=corporate_actions,
        regulatory_risk=task.get("regulatory_risk"),
    )
    requests, model_inputs = {}, {}
    for model_id in MODEL_IDS:
        run = models / model_id
        result = read_json(run / "result.json")
        predictions = run / "predictions.parquet"
        require(
            result["model_id"] == model_id
            and result["live_trading_enabled"] is False
            and result["safe_restore_predictions_match"] is True
            and result["last_fit_label_endpoint"] < sessions[0],
            "MODEL_CLOCK_OR_IDENTITY",
        )
        require(sha256(predictions) == result["predictions_sha256"], "MODEL_PREDICTION_PIN")
        requests[model_id] = {
            **common,
            "model_id": model_id,
            "prediction_path": str(predictions),
            "prediction_sha256": result["predictions_sha256"],
        }
        model_inputs[model_id] = dict(
            result_path=str(run / "result.json"),
            result_sha256=sha256(run / "result.json"),
            predictions_sha256=result["predictions_sha256"],
            training_id=result["training_id"],
            model_fit_count=result["model_fit_count"],
        )
    predictions = parent / "predictions.parquet"
    requests["C0_ANCHOR"] = {
        **common,
        "model_id": "C0_SIGNAL_P3_S0",
        "prediction_path": str(predictions),
        "prediction_sha256": sha256(predictions),
    }
    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_MUST_BE_FALSE"
    )
    output.mkdir(parents=True)
    for name in ("requests", "jobs", "logs", "runtime", "paths"):
        (output / name).mkdir()
    read_only = sorted(
        set(
            map(
                str, (p2_root, models, parent, preparation, Path(manifest["proposal"]["data_root"]))
            )
        )
    )
    jobs = []
    for name, request in requests.items():
        request_path = output / "requests" / (name + ".json")
        create_json(request_path, request)
        job = dict(
            name=name,
            operation="portfolio",
            source=str(source),
            request=str(request_path),
            request_sha256=sha256(request_path),
            output=str(output / "paths" / name),
            runtime=str(output / "runtime" / name),
            read_only_roots=read_only,
            protected_roots=[str(source)],
            expected_result="acceptance.json",
        )
        job_path = output / "jobs" / (name + ".json")
        create_json(job_path, job)
        jobs.append(dict(name=name, job_path=str(job_path)))
    plan = dict(
        schema_version=SCHEMA,
        stage="INITIAL_S0",
        created_at=now(),
        controller_sha256=sha256(Path(__file__).resolve()),
        source=str(source),
        qpy=str(args.qpy.resolve()),
        p2_root=str(p2_root),
        models_root=str(models),
        parent_root=str(parent),
        preparation_root=str(preparation),
        output=str(output),
        execution_first=sessions[0],
        execution_last=sessions[-1],
        execution_sessions=len(sessions),
        valid_end=args.valid_end,
        parallelism=args.parallel,
        runtime_resources=runtime_resources(),
        jobs=jobs,
        model_inputs=model_inputs,
        common_request=common,
        corporate_actions_override=override,
        initial_model_fit_count=sum(row["model_fit_count"] for row in model_inputs.values()),
        new_model_fits_in_this_stage=0,
        account_initializations_planned=len(jobs),
        live_trading_enabled=False,
        broker_orders_enabled=False,
        automatic_job_retries=False,
    )
    create_json(output / "plan.json", plan)
    return plan


def run_worker(job_path: Path) -> None:
    """Isolate dependency I/O before imports and execute exactly one frozen job."""
    job = read_json(job_path)
    source, runtime = Path(job["source"]), Path(job["runtime"])
    runtime.mkdir(exist_ok=False)
    create_json(runtime / "resources-start.json", runtime_resources())
    try:
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(source), str(source / "src"), str(source / "tests")]
        from scripts.run_personal_worker import isolate_environment

        require("numpy" not in sys.modules and "qtrade" not in sys.modules, "EARLY_NUMERIC_IMPORT")
        isolate_environment(
            dict(
                runtime_root=str(runtime),
                read_only_roots=job["read_only_roots"],
                protected_roots=job["protected_roots"],
            ),
            source,
        )
        request = Path(job["request"])
        require(sha256(request) == job["request_sha256"], "FROZEN_REQUEST_CHANGED")
        payload = read_json(request)
        if job["operation"] == "portfolio":
            from qtrade.research.personal_p3_execution import run_portfolios

            result = run_portfolios(payload, Path(job["output"]))
            receipt = dict(state=result["state"], result_id=result["result_id"])
        elif job["operation"] == "analysis":
            from qtrade.research.personal_p3_analysis import analyze_runs

            result = analyze_runs(
                payload,
                Path(job["output"]),
                valid_start=job["valid_start"],
                valid_end=job["valid_end"],
            )
            receipt = dict(
                state=result["state"],
                analysis_id=result["analysis_id"],
                selection=result["selection"],
            )
        elif job["operation"] == "freeze-quarterly":
            from qtrade.research.personal_p3_training import freeze_config, quarterly_folds

            preparation = Path(payload["preparation_root"])
            calendar = read_json(preparation / "market-preparation.json")["calendar"]
            folds = quarterly_folds(
                calendar, payload["train_start"], payload["start"], payload["end"]
            )
            require(len(folds) == 8, "EIGHT_QUARTERLY_FOLDS_REQUIRED")
            target = Path(job["output"])
            target.mkdir()
            result = freeze_config(preparation, target / "config.json", folds)
            receipt = dict(state="COMPLETED", config_id=result["config_id"], folds=len(folds))
        elif job["operation"] == "train-fold":
            from qtrade.research.personal_p3_training import train_model

            result = train_model(
                Path(payload["config_path"]),
                Path(payload["features_root"]),
                payload["model_id"],
                payload["fold_id"],
                Path(job["output"]),
            )
            receipt = dict(
                state="COMPLETED",
                training_id=result["training_id"],
                model_fit_count=result["model_fit_count"],
            )
        elif job["operation"] == "merge-quarterly":
            receipt = merge_quarterly_predictions(payload, Path(job["output"]))
        elif job["operation"] == "summarize":
            receipt = summarize_paths(payload, Path(job["output"]))
        else:
            raise ValueError("PERSONAL_P3_CONTROLLER_UNKNOWN_OPERATION")
        print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)
    finally:
        create_json(runtime / "resources-finish.json", runtime_resources())


def run_jobs(plan: dict[str, Any], jobs: list[dict[str, Any]], status: dict[str, Any]) -> None:
    output = Path(plan["output"])
    pending, running = list(jobs), {}

    def persist() -> None:
        status["updated_at"] = now()
        atomic_json(output / "status.json", status)

    while pending or running:
        while pending and len(running) < plan["parallelism"]:
            item = pending.pop(0)
            name, job_path = item["name"], Path(item["job_path"])
            job = read_json(job_path)
            command = [
                plan["qpy"],
                "-u",
                "-B",
                str(Path(__file__).resolve()),
                "worker",
                "--job",
                str(job_path),
            ]
            with (
                (output / "logs" / (name + "-stdout.log")).open("x") as out,
                (output / "logs" / (name + "-stderr.log")).open("x") as err,
            ):
                child = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                )
            status["jobs"][name] = dict(
                state="RUNNING",
                started_at=now(),
                pid=child.pid,
                startticks=process_ticks(child.pid),
                command=command,
                output=job["output"],
            )
            running[name] = (child, job)
            persist()
        for name, (child, job) in list(running.items()):
            code = child.poll()
            if code is None:
                continue
            result_path = Path(job["output"]) / job["expected_result"]
            successful = code == 0 and result_path.is_file()
            status["jobs"][name].update(
                state="COMPLETED" if successful else "FAILED",
                exit_code=code,
                completed_at=now(),
                result_path=str(result_path),
                result_sha256=sha256(result_path) if successful else None,
            )
            create_json(output / "jobs" / (name + "-done.json"), status["jobs"][name])
            del running[name]
            persist()
        if running:
            time.sleep(5)


def execute_initial(plan: dict[str, Any]) -> dict[str, Any]:
    output = Path(plan["output"])
    status = dict(
        schema_version=SCHEMA,
        stage="INITIAL_S0_RUNNING",
        started_at=now(),
        controller_pid=os.getpid(),
        controller_startticks=process_ticks(os.getpid()),
        jobs={},
        live_trading_enabled=False,
        broker_orders_enabled=False,
        automatic_job_retries=False,
        runtime_resources=runtime_resources(),
    )
    atomic_json(output / "status.json", status)
    run_jobs(plan, plan["jobs"], status)
    runs = []
    for model_id in MODEL_IDS:
        job = status["jobs"][model_id]
        row = dict(
            model_id=model_id,
            model_result_path=plan["model_inputs"][model_id]["result_path"],
            portfolio_root=str(output / "paths" / model_id),
            state=job["state"],
        )
        if job["state"] != "COMPLETED":
            failure = output / "paths" / model_id / "S0" / "failure.json"
            rejection = output / "paths" / model_id / "S0" / "rejection.json"
            problem = (
                read_json(rejection)
                if rejection.is_file()
                else read_json(failure)
                if failure.is_file()
                else {}
            )
            row["reason"] = (
                problem.get("reason") or problem.get("error") or "INSPECT_PERSISTED_STDERR"
            )
            row["model_fit_count"] = plan["model_inputs"][model_id]["model_fit_count"]
        runs.append(row)
    request = output / "requests" / "analysis.json"
    create_json(request, runs)
    job = dict(
        name="analysis",
        operation="analysis",
        source=plan["source"],
        request=str(request),
        request_sha256=sha256(request),
        output=str(output / "analysis"),
        runtime=str(output / "runtime" / "analysis"),
        read_only_roots=[plan["p2_root"], plan["models_root"], str(output / "paths")],
        protected_roots=[plan["source"]],
        expected_result="result.json",
        valid_start=plan["execution_first"],
        valid_end=plan["valid_end"],
    )
    job_path = output / "jobs" / "analysis.json"
    create_json(job_path, job)
    status["stage"] = "INITIAL_ANALYSIS_RUNNING"
    run_jobs(plan, [dict(name="analysis", job_path=str(job_path))], status)
    failures = [name for name, row in status["jobs"].items() if row["state"] != "COMPLETED"]
    status.update(
        stage="INITIAL_COMPLETE" if not failures else "INITIAL_REVIEW_REQUIRED",
        completed_at=now(),
        failed_jobs=failures,
        selection_path=str(output / "analysis" / "selection.json"),
        anchor_acceptance=str(output / "paths" / "C0_ANCHOR" / "acceptance.json"),
    )
    atomic_json(output / "status.json", status)
    create_json(output / "done.json", status)
    return status


def stage_job(
    plan: dict,
    name: str,
    operation: str,
    payload: dict,
    target: Path,
    *,
    expected_result: str = "result.json",
) -> dict:
    output = Path(plan["output"])
    request_path = output / "requests" / (name + ".json")
    create_json(request_path, payload)
    job = dict(
        name=name,
        operation=operation,
        source=plan["source"],
        request=str(request_path),
        request_sha256=sha256(request_path),
        output=str(target),
        runtime=str(output / "runtime" / name),
        read_only_roots=plan["read_only_roots"],
        protected_roots=[plan["source"]],
        expected_result=expected_result,
    )
    job_path = output / "jobs" / (name + ".json")
    create_json(job_path, job)
    return dict(name=name, job_path=str(job_path))


def merge_quarterly_predictions(payload: dict, output: Path) -> dict:
    """Assign each next-open decision its own fold's prior-close prediction."""
    import numpy as np
    import pandas as pd

    from qtrade.research.personal.contract import digest

    calendar, sessions = payload["calendar"], payload["execution_sessions"]
    offsets = {day: index for index, day in enumerate(calendar)}
    blocks, receipts, assigned = [], [], []
    for root_text in payload["fold_roots"]:
        root = Path(root_text)
        result = read_json(root / "result.json")
        require(
            result["model_id"] == payload["model_id"]
            and result["safe_restore_predictions_match"] is True
            and result["live_trading_enabled"] is False,
            "QUARTERLY_MODEL_IDENTITY",
        )
        require(
            sha256(root / "predictions.parquet") == result["predictions_sha256"],
            "QUARTERLY_PREDICTION_PIN",
        )
        first, last = result["fold"]["segments"]["test"]
        execution = [day for day in sessions if first <= day <= last]
        require(
            bool(execution) and result["last_fit_label_endpoint"] < execution[0],
            "QUARTERLY_FOLD_CLOCK",
        )
        signal_days = [calendar[offsets[day] - 1] for day in execution]
        predictions = pd.read_parquet(root / "predictions.parquet")
        signal_index = predictions.index.get_level_values("datetime")
        block = predictions.loc[signal_index.isin(pd.to_datetime(signal_days)), ["score"]]
        require(
            set(str(day.date()) for day in block.index.get_level_values("datetime"))
            == set(signal_days)
            and not block.index.has_duplicates
            and np.isfinite(block["score"]).all(),
            "QUARTERLY_PRIOR_SIGNAL_COVERAGE",
        )
        blocks.append(block)
        assigned.extend(execution)
        receipts.append(
            dict(
                fold=result["fold"],
                training_id=result["training_id"],
                result_sha256=sha256(root / "result.json"),
                prediction_sha256=result["predictions_sha256"],
                first_execution_session=execution[0],
                last_execution_session=execution[-1],
                first_signal_session=signal_days[0],
                last_signal_session=signal_days[-1],
                last_fit_label_endpoint=result["last_fit_label_endpoint"],
                model_fit_count=result["model_fit_count"],
                fit_seconds=result["fit_seconds"],
            )
        )
    require(assigned == sessions, "QUARTERLY_COMPLETE_NONOVERLAPPING_EXECUTION_COVERAGE")
    merged = pd.concat(blocks).sort_index()
    require(not merged.index.has_duplicates, "QUARTERLY_DUPLICATE_SIGNAL")
    output.mkdir()
    merged.to_parquet(output / "predictions.parquet")
    result = dict(
        schema_version="qtrade.personal-p3-quarterly-predictions.v1",
        state="COMPLETED",
        model_id=payload["model_id"],
        folds=receipts,
        prediction_rows=len(merged),
        model_fit_count=sum(row["model_fit_count"] for row in receipts),
        fit_seconds=sum(row["fit_seconds"] for row in receipts),
        predictions_sha256=sha256(output / "predictions.parquet"),
        first_execution_session=sessions[0],
        last_execution_session=sessions[-1],
        first_signal_session=str(merged.index.get_level_values("datetime").min().date()),
        clock_mode="EACH_EXECUTION_SESSION_USES_ITS_QUARTER_FOLD_PRIOR_CLOSE_SCORE",
        history_previously_observed=True,
        online_auto_retraining=False,
        live_trading_enabled=False,
    )
    result["merge_id"] = digest(result)
    create_json(output / "result.json", result)
    return dict(
        state="COMPLETED", merge_id=result["merge_id"], model_fit_count=result["model_fit_count"]
    )


def economic_fingerprint(path: Path) -> str:
    from qtrade.research.personal.contract import digest

    fields = (
        "session",
        "instrument",
        "direction",
        "raw_shares",
        "trade_value",
        "fee",
        "cash_after",
    )
    return digest(
        dict(
            positions=read_json(path / "positions.json"),
            risk=read_json(path / "risk.json"),
            fifo=read_json(path / "fifo.json"),
            orders=[
                {key: row[key] for key in fields}
                for row in read_json(path / "execution-orders.json")["orders"]
            ],
        )
    )


def summarize_paths(payload: dict, output: Path) -> dict:
    """Read rolling or stress ledgers without interpreting them as new fits."""
    from decimal import Decimal

    from qtrade.research.personal.contract import digest
    from qtrade.research.personal_native_comparison import FILES, _pin, _segment
    from qtrade.research.personal_p3_analysis import (
        _write_csv,
        closed_contributions,
        period_metrics,
    )

    metrics, daily, trades, runs, contributions = [], [], [], [], {}
    fingerprints = {}
    for run in payload["runs"]:
        root = Path(run["portfolio_root"])
        accepted = read_json(root / "acceptance.json")
        require(
            accepted["result_id"] == digest({k: v for k, v in accepted.items() if k != "result_id"})
            and accepted["continuous_account"] is True
            and accepted["engine_account_initializations_per_path"] == 1
            and accepted["live_trading_enabled"] is False,
            "SUMMARY_NATIVE_ACCOUNT_IDENTITY",
        )
        runs.append(
            dict(
                model_id=run["model_id"],
                state="COMPLETED",
                role=run["role"],
                portfolio_root=str(root),
                acceptance_id=accepted["result_id"],
            )
        )
        for policy_id, detail in accepted["policies"].items():
            path = root / policy_id
            fingerprints[(str(root), policy_id)] = economic_fingerprint(path)
            for name in (*FILES, "fifo.json"):
                require(
                    sha256(path / name) == detail["recorder"]["artifact_sha256"][name],
                    "SUMMARY_RECORDER_INPUT_PIN",
                )
            checked = _segment(
                root,
                policy_id,
                {policy_id + "/" + name: _pin(path / name) for name in FILES},
                role="parent",
            )
            risks = read_json(path / "risk.json")["observations"]
            snapshots = read_json(path / "positions.json")["positions"]
            for row, risk, snapshot in zip(checked["rows"], risks, snapshots, strict=True):
                row["stock_exposure_fraction"] = str(
                    (
                        Decimal(row["market_value_cny"])
                        + Decimal(str(snapshot.get("bonus_receivable_value_cny", 0)))
                    )
                    / Decimal(row["nav_cny"])
                )
                row["data_pause"] = risk.get("data_pause", False)
                daily.append(
                    dict(
                        model_id=run["model_id"],
                        policy_id=policy_id,
                        role=run["role"],
                        **{
                            k: v
                            for k, v in row.items()
                            if k not in {"holdings", "pending_share_rights"}
                        },
                    )
                )
            orders = read_json(path / "execution-orders.json")["orders"]
            fifo = read_json(path / "fifo.json")
            accounting = read_json(path / "accounting.json")["daily"]
            trades.extend(
                dict(model_id=run["model_id"], policy_id=policy_id, role=run["role"], **row)
                for row in orders
            )
            contributions[run["model_id"] + ":" + policy_id + ":" + run["role"]] = (
                closed_contributions(
                    [row["session"] for row in checked["rows"]], orders, accounting, fifo
                )
            )
            for period, subset in (
                ("continuous", checked["rows"]),
                ("valid", [r for r in checked["rows"] if r["session"] <= payload["valid_end"]]),
                ("test", [r for r in checked["rows"] if r["session"] > payload["valid_end"]]),
            ):
                opening = (
                    Decimal("30000")
                    if period != "test"
                    else Decimal(
                        next(
                            row["nav_cny"]
                            for row in reversed(checked["rows"])
                            if row["session"] <= payload["valid_end"]
                        )
                    )
                )
                metrics.append(
                    dict(
                        model_id=run["model_id"],
                        policy_id=policy_id,
                        role=run["role"],
                        period=period,
                        portfolio_root=str(root),
                        **period_metrics(subset, orders, fifo["closed"], opening_nav=opening),
                    )
                )
    baseline = payload.get("baseline_path")
    external_baseline = None if baseline is None else economic_fingerprint(Path(baseline))
    for row in metrics:
        own = fingerprints[(row["portfolio_root"], row["policy_id"])]
        reference = external_baseline or fingerprints.get((row["portfolio_root"], "S0"))
        row["economic_path_status"] = (
            "REFERENCE"
            if row["policy_id"] == "S0" and baseline is None
            else "NO_OP"
            if own == reference
            else "EXECUTED"
        )
    output.mkdir()
    for name, rows in (
        ("p3_metrics.csv", metrics),
        ("p3_daily.csv", daily),
        ("p3_trades.csv", trades),
        ("p3_runs.csv", runs),
    ):
        _write_csv(output / name, rows)
    create_json(output / "closed-fifo-contributions.json", contributions)
    result = dict(
        schema_version="qtrade.personal-p3-controlled-path-summary.v1",
        state="COMPLETED",
        metrics=metrics,
        runs=runs,
        final_candidate_decided=False,
        actual_fit_count=payload.get("actual_fit_count"),
        live_trading_enabled=False,
    )
    result["summary_id"] = digest(result)
    create_json(output / "result.json", result)
    return dict(state="COMPLETED", summary_id=result["summary_id"])


def make_followup_plan(args: argparse.Namespace, stage: str, initial: dict) -> dict:
    output, source = args.output.resolve(), args.source.resolve()
    require(
        not output.exists() and args.qpy.is_file() and source.is_dir(), "FRESH_FOLLOWUP_AND_RUNTIME"
    )
    require(not output.is_relative_to(source), "FOLLOWUP_SOURCE_OVERLAP")
    for key in ("p2_root", "models_root", "parent_root", "preparation_root", "output"):
        retained = Path(initial[key])
        require(
            not output.is_relative_to(retained) and not retained.is_relative_to(output),
            "FOLLOWUP_INPUT_OVERLAP",
        )
    output.mkdir(parents=True)
    for name in ("requests", "jobs", "logs", "runtime", "models", "merged", "paths"):
        (output / name).mkdir()
    return dict(
        schema_version=SCHEMA,
        stage=stage,
        source=str(source),
        qpy=str(args.qpy.resolve()),
        output=str(output),
        parallelism=args.parallel,
        runtime_resources=runtime_resources(),
        initial_root=initial["output"],
        controller_sha256=sha256(Path(__file__).resolve()),
        common_request=initial["common_request"],
        execution_first=initial["execution_first"],
        execution_last=initial["execution_last"],
        valid_end=initial["valid_end"],
        models_root=initial["models_root"],
        read_only_roots=[
            initial["p2_root"],
            initial["models_root"],
            initial["parent_root"],
            initial["preparation_root"],
            initial["output"],
        ],
        live_trading_enabled=False,
        broker_orders_enabled=False,
        automatic_job_retries=False,
    )


def run_quarterly(args: argparse.Namespace) -> dict:
    initial = read_json(args.initial_root.resolve() / "plan.json")
    selection_path = args.initial_root.resolve() / "analysis" / "selection.json"
    selection = read_json(selection_path)
    finalists = selection["research_finalists"]
    require(
        0 < len(finalists) <= 2 and set(finalists) <= set(MODEL_IDS), "BOUNDED_RESEARCH_FINALISTS"
    )
    models = list(dict.fromkeys(finalists + selection["rolling_control_models"]))
    require(set(models) <= set(MODEL_IDS) and "M1" in models, "QUARTERLY_M1_CONTROL")
    plan = make_followup_plan(args, "QUARTERLY", initial)
    output = Path(plan["output"])
    plan.update(
        research_finalists=finalists,
        rolling_models=models,
        selection_sha256=sha256(selection_path),
        maximum_planned_model_fits=len(models) * 8,
    )
    create_json(output / "plan.json", plan)
    status = dict(
        stage="QUARTERLY_CONFIG",
        jobs={},
        started_at=now(),
        live_trading_enabled=False,
        output=str(output),
        controller_pid=os.getpid(),
        controller_startticks=process_ticks(os.getpid()),
        controller_sha256=plan["controller_sha256"],
        runtime_resources=runtime_resources(),
    )
    freeze_job = stage_job(
        plan,
        "freeze-quarterly",
        "freeze-quarterly",
        dict(
            preparation_root=initial["preparation_root"],
            train_start="2024-01-02",
            start=initial["execution_first"],
            end=initial["execution_last"],
        ),
        output / "configuration",
        expected_result="config.json",
    )
    run_jobs(plan, [freeze_job], status)
    require(status["jobs"]["freeze-quarterly"]["state"] == "COMPLETED", "QUARTERLY_CONFIG_FAILED")
    config_path = output / "configuration" / "config.json"
    config = read_json(config_path)
    training_jobs = []
    for model_id in models:
        for fold in config["folds"]:
            name = model_id + "-" + fold["id"]
            training_jobs.append(
                stage_job(
                    plan,
                    name,
                    "train-fold",
                    dict(
                        model_id=model_id,
                        fold_id=fold["id"],
                        config_path=str(config_path),
                        features_root=str(Path(initial["models_root"]) / "features"),
                    ),
                    output / "models" / name,
                )
            )
    status["stage"] = "QUARTERLY_FITTING"
    run_jobs(plan, training_jobs, status)
    manifest = read_json(Path(initial["preparation_root"]) / "market-preparation.json")
    merging_jobs = []
    for model_id in models:
        names = [model_id + "-" + fold["id"] for fold in config["folds"]]
        if not all(status["jobs"][name]["state"] == "COMPLETED" for name in names):
            continue
        merging_jobs.append(
            stage_job(
                plan,
                "merge-" + model_id,
                "merge-quarterly",
                dict(
                    model_id=model_id,
                    calendar=manifest["calendar"],
                    execution_sessions=initial["common_request"]["execution_sessions"],
                    fold_roots=[str(output / "models" / name) for name in names],
                ),
                output / "merged" / model_id,
            )
        )
    status["stage"] = "QUARTERLY_MERGING"
    run_jobs(plan, merging_jobs, status)
    portfolio_jobs, summaries = [], []
    for model_id in models:
        if status["jobs"].get("merge-" + model_id, {}).get("state") != "COMPLETED":
            continue
        merged = output / "merged" / model_id
        policies = ["S0", "S1", "S2"] if model_id in finalists else ["S0"]
        request = {
            **initial["common_request"],
            "model_id": model_id,
            "policy_ids": policies,
            "prediction_path": str(merged / "predictions.parquet"),
            "prediction_sha256": read_json(merged / "result.json")["predictions_sha256"],
        }
        portfolio_jobs.append(
            stage_job(
                plan,
                "portfolios-" + model_id,
                "portfolio",
                request,
                output / "paths" / model_id,
                expected_result="acceptance.json",
            )
        )
        summaries.append(
            dict(
                model_id=model_id,
                portfolio_root=str(output / "paths" / model_id),
                role="FINALIST" if model_id in finalists else "SAME_FREQUENCY_M1_CONTROL",
            )
        )
    status["stage"] = "QUARTERLY_PORTFOLIOS"
    run_jobs(plan, portfolio_jobs, status)
    summaries = [
        row
        for row in summaries
        if status["jobs"]["portfolios-" + row["model_id"]]["state"] == "COMPLETED"
    ]
    fit_count = sum(
        read_json(output / "models" / job["name"] / "result.json")["model_fit_count"]
        for job in training_jobs
        if status["jobs"][job["name"]]["state"] == "COMPLETED"
    )
    summary_job = stage_job(
        plan,
        "summary",
        "summarize",
        dict(runs=summaries, valid_end=initial["valid_end"], actual_fit_count=fit_count),
        output / "summary",
    )
    run_jobs(plan, [summary_job], status)
    failures = [name for name, row in status["jobs"].items() if row["state"] != "COMPLETED"]
    status.update(
        stage="QUARTERLY_COMPLETE" if not failures else "QUARTERLY_REVIEW_REQUIRED",
        actual_successful_model_fit_count=fit_count,
        failed_jobs=failures,
        completed_at=now(),
        summary_path=str(output / "summary" / "result.json"),
        final_candidate_decided=False,
    )
    atomic_json(output / "status.json", status)
    create_json(output / "done.json", status)
    return status


def run_stress(args: argparse.Namespace) -> dict:
    quarterly = read_json(args.quarterly_root.resolve() / "plan.json")
    initial = read_json(Path(quarterly["initial_root"]) / "plan.json")
    require(args.model in quarterly["research_finalists"], "STRESS_FINALIST_REQUIRED")
    require(
        not args.output.resolve().is_relative_to(args.quarterly_root.resolve())
        and not args.quarterly_root.resolve().is_relative_to(args.output.resolve()),
        "STRESS_INPUT_OVERLAP",
    )
    plan = make_followup_plan(args, "FINALIST_FIXED_COST_STRESS", initial)
    plan["read_only_roots"].append(str(args.quarterly_root.resolve()))
    output = Path(plan["output"])
    merged = args.quarterly_root.resolve() / "merged" / args.model
    merged_receipt = read_json(merged / "result.json")
    require(
        sha256(merged / "predictions.parquet") == merged_receipt["predictions_sha256"],
        "STRESS_SAME_FROZEN_PREDICTIONS",
    )
    plan.update(
        model_id=args.model,
        policy_id=args.policy,
        quarterly_root=str(args.quarterly_root.resolve()),
        extra_bps_per_side=[5, 10],
    )
    create_json(output / "plan.json", plan)
    jobs, runs = [], []
    for extra in (5, 10):
        name = "extra-" + str(extra) + "bp"
        request = {
            **initial["common_request"],
            "model_id": args.model,
            "policy_ids": [args.policy],
            "prediction_path": str(merged / "predictions.parquet"),
            "prediction_sha256": merged_receipt["predictions_sha256"],
            "extra_slippage_bps_per_side": extra,
        }
        jobs.append(
            stage_job(
                plan,
                name,
                "portfolio",
                request,
                output / "paths" / name,
                expected_result="acceptance.json",
            )
        )
        runs.append(
            dict(
                model_id=args.model,
                portfolio_root=str(output / "paths" / name),
                role="EXTRA_" + str(extra) + "BP_PER_SIDE",
            )
        )
    status = dict(
        stage="FIXED_COST_STRESS_RUNNING",
        jobs={},
        started_at=now(),
        live_trading_enabled=False,
        output=str(output),
        controller_pid=os.getpid(),
        controller_startticks=process_ticks(os.getpid()),
        controller_sha256=plan["controller_sha256"],
        runtime_resources=runtime_resources(),
    )
    run_jobs(plan, jobs, status)
    runs = [
        row
        for row, job in zip(runs, jobs, strict=True)
        if status["jobs"][job["name"]]["state"] == "COMPLETED"
    ]
    summary_job = stage_job(
        plan,
        "summary",
        "summarize",
        dict(
            runs=runs,
            valid_end=initial["valid_end"],
            actual_fit_count=0,
            baseline_path=str(args.quarterly_root.resolve() / "paths" / args.model / args.policy),
        ),
        output / "summary",
    )
    run_jobs(plan, [summary_job], status)
    failures = [name for name, row in status["jobs"].items() if row["state"] != "COMPLETED"]
    status.update(
        stage="FIXED_COST_STRESS_COMPLETE" if not failures else "FIXED_COST_STRESS_REVIEW_REQUIRED",
        failed_jobs=failures,
        completed_at=now(),
        final_candidate_decided=False,
    )
    atomic_json(output / "status.json", status)
    create_json(output / "done.json", status)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("--job", type=Path, required=True)
    for name in ("plan-initial", "initial"):
        stage = commands.add_parser(name)
        stage.add_argument("--source", type=Path, required=True)
        stage.add_argument("--qpy", type=Path, required=True)
        stage.add_argument("--p2-root", type=Path, required=True)
        stage.add_argument("--models-root", type=Path, required=True)
        stage.add_argument("--output", type=Path, required=True)
        stage.add_argument("--parent-root", type=Path)
        stage.add_argument("--preparation-root", type=Path)
        stage.add_argument("--readiness-path", type=Path)
        stage.add_argument("--corporate-actions-json", type=Path)
        stage.add_argument("--start", default="2025-01-02")
        stage.add_argument("--end", default="2026-10-29")
        stage.add_argument("--valid-end", default="2025-12-31")
        stage.add_argument("--parallel", type=int, choices=(1, 2, 3, 4, 5), default=1)
    for name in ("quarterly", "stress"):
        stage = commands.add_parser(name)
        stage.add_argument("--source", type=Path, required=True)
        stage.add_argument("--qpy", type=Path, required=True)
        stage.add_argument("--output", type=Path, required=True)
        stage.add_argument("--parallel", type=int, choices=(1, 2, 3), default=1)
        if name == "quarterly":
            stage.add_argument("--initial-root", type=Path, required=True)
        else:
            stage.add_argument("--quarterly-root", type=Path, required=True)
            stage.add_argument("--model", choices=MODEL_IDS, required=True)
            stage.add_argument("--policy", choices=("S0", "S1", "S2"), required=True)
    args = parser.parse_args()
    if args.command == "worker":
        run_worker(args.job.resolve())
        return
    if args.command == "quarterly":
        result = run_quarterly(args)
    elif args.command == "stress":
        result = run_stress(args)
    else:
        plan = make_initial_requests(args)
        result = execute_initial(plan) if args.command == "initial" else plan
    print(
        json.dumps(
            {key: result.get(key) for key in ("stage", "output", "failed_jobs", "selection_path")},
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )
    if result.get("failed_jobs"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
