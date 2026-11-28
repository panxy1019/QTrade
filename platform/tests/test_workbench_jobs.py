"""Real READY/Registry/orchestrator with declared native portfolio doubles.

Linux-only supervisor tests use real small subprocesses, independent from Qlib.
They do not claim actual Qlib or cluster execution acceptance.
"""

# ruff: noqa: F811 -- shared pytest fixture names are injected parameters.
from __future__ import annotations

import json
import sys
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from test_factor_feature_model import PrepareProtocolDouble
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_research_experiment import selection
from test_signal_portfolio import portfolio_double
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401

from qtrade.research import factor_feature_model as model
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import research_experiment as experiment
from qtrade.research import workbench_jobs as jobs
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal, unseal

SECRET = "test-only-workbench-signing-secret-40-chars"


@pytest.fixture
def workbench_case(long_case, tmp_path):
    chosen = selection(long_case, ridge=True)
    request = deepcopy(long_case.spec["request"])
    profile = {
        "schema_version": jobs.SCHEMA,
        "profile_id": "synthetic-independent-research",
        "enabled": True,
        "source_revision": request["source_revision"],
        "runtime_source_sha256": jobs.runtime_source_sha256(),
        "data_database": str(long_case.setup.data.database.resolve()),
        "factor_database": str(long_case.setup.data.registry.database.resolve()),
        "reference_definition": long_case.reference,
        "research_python": str(Path(sys.executable)),
        "research_python_sha256": jobs.file_hash(Path(sys.executable)),
        "spool_root": str(tmp_path / "independent-spool"),
        "output_root": str(tmp_path / "independent-results"),
        "budgets": chosen["budgets"],
        "hard_limits": {
            "seconds": 600,
            "rss_bytes": 4 * 1024**3,
            "output_bytes": 100 * 1024**2,
            "minimum_free_bytes": 1,
        },
        "factor_refs": request["ordered_factor_refs"],
        "datasets": [
            {
                "id": "synthetic-ready",
                "label": "Synthetic READY panel - not market evidence",
                "version_root": str(long_case.root.resolve()),
                "data_binding": long_case.spec["data_binding"],
                "request": request,
                "maturity_at": long_case.spec["maturity_at"],
                "parent": {
                    "root": str(long_case.archive.resolve()),
                    "specification_sha256": long_case.manifest["specification_sha256"],
                },
                "instruments_sha256": digest(request["instruments"]),
                "limitations": ["SYNTHETIC_TEST_DATA_NOT_MARKET_EVIDENCE"],
            }
        ],
    }
    service = jobs.Workbench(profile)
    body = {
        "catalog_sha256": service.catalog()["catalog_sha256"],
        "job_id": "a" * 32,
        "spec": {
            "data_id": "synthetic-ready",
            "factor_ids": list(service.factors)[:2],
            "model_id": "factor-only",
            "segments": chosen["segments"],
            "portfolio_segment": "test",
        },
    }
    return service, profile, body, long_case


def test_real_native_catalog_is_path_free_and_uses_registered_exact_refs(workbench_case):
    service, profile, body, _ = workbench_case
    catalog = service.catalog()
    encoded = json.dumps(catalog)
    assert catalog["enabled"] and catalog["worker_state"] == "UNKNOWN"
    assert catalog["models"][1]["id"] == "factor-feature-ridge-alpha1"
    for key in ("spool_root", "output_root", "version_root", "data_database", "research_python"):
        assert profile[key] not in encoded if key in profile else key not in encoded
    assert catalog["factors"][0]["ref"] == profile["factor_refs"][0]
    chosen, _ = service.selection(body["spec"])
    assert len(chosen["request"]["ordered_factor_refs"]) == 2
    assert chosen["mode"] == "FACTOR_ONLY" and chosen["budgets"]["model"] is None
    ridge, _ = service.selection({**body["spec"], "model_id": "factor-feature-ridge-alpha1"})
    assert ridge["mode"] == "RIDGE" and ridge["budgets"]["model"] == profile["budgets"]["model"]


@pytest.mark.parametrize(
    "change",
    [
        {"command": "whoami"},
        {"version_root": "../../private"},
        {"data_id": "../../private"},
        {"factor_ids": ["../../private"]},
        {"model_id": "os.system"},
        {"portfolio_segment": "train"},
    ],
)
def test_browser_never_selects_paths_commands_or_unapproved_components(workbench_case, change):
    service, _, body, _ = workbench_case
    with pytest.raises((ValueError, TypeError)):
        service.submit(
            {**body, "spec": {**body["spec"], **change}}, actor="operator", secret=SECRET
        )
    assert not service.spool.exists()


def test_submit_is_signed_idempotent_and_conflicting_id_is_never_rebound(workbench_case):
    service, _, body, _ = workbench_case
    first = service.submit(body, actor="operator", secret=SECRET)
    assert first["state"] == "QUEUED"
    request = service.spool / body["job_id"] / "request.json"
    original = request.read_bytes()
    assert unseal(json.loads(original), SECRET)["actor"] == "operator"
    assert service.submit(body, actor="operator", secret=SECRET) == first
    assert request.read_bytes() == original
    with pytest.raises(ValueError, match="IDEMPOTENCY_CONFLICT"):
        service.submit(
            {**body, "spec": {**body["spec"], "factor_ids": body["spec"]["factor_ids"][:1]}},
            actor="operator",
            secret=SECRET,
        )
    assert request.read_bytes() == original


def test_stale_catalog_source_ready_binding_and_universe_hash_fail_closed(
    workbench_case, monkeypatch
):
    service, profile, body, _ = workbench_case
    with pytest.raises(ValueError, match="STALE_CATALOG"):
        service.submit({**body, "catalog_sha256": "0" * 64}, actor="operator", secret=SECRET)
    altered = deepcopy(profile)
    altered["datasets"][0]["instruments_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="APPROVED_UNIVERSE_HASH"):
        jobs.Workbench(altered)
    altered = deepcopy(profile)
    altered["datasets"][0]["data_binding"]["actual_end"] = "2001-01-01"
    with pytest.raises(ValueError, match="READY_BINDING_CHANGED"):
        jobs.Workbench(altered)
    altered = deepcopy(profile)
    altered["research_python_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="RESEARCH_PYTHON_CHANGED"):
        jobs.Workbench(altered)
    monkeypatch.setattr(jobs, "runtime_source_sha256", lambda: "0" * 64)
    with pytest.raises(ValueError, match="RUNTIME_SOURCE_CHANGED"):
        service.submit(body, actor="operator", secret=SECRET)


def test_dates_are_chosen_only_from_approved_sessions_and_new_scope_is_explicit(workbench_case):
    service, _, body, _ = workbench_case
    invalid = deepcopy(body["spec"])
    invalid["segments"][2]["end"] = "2099-01-01"
    with pytest.raises(ValueError):
        service.selection(invalid)
    invalid = deepcopy(body["spec"])
    invalid["segments"][1]["start"] = invalid["segments"][0]["end"]
    with pytest.raises(ValueError, match="PARTITION"):
        service.selection(invalid)


def test_worker_revision_and_original_request_revision_remain_distinct(workbench_case):
    _, profile, _, _ = workbench_case
    profile["source_revision"] = "f" * 40
    service = jobs.Workbench(profile)
    catalog = service.catalog()
    assert catalog["source_revision"] == "f" * 40
    assert (
        catalog["datasets"][0]["evaluation_request_source_revision"]
        == (profile["datasets"][0]["request"]["source_revision"])
    )
    assert (
        catalog["datasets"][0]["evaluation_request_source_revision"] != catalog["source_revision"]
    )


def test_job_cap_counts_only_job_ids_and_keeps_existing_idempotence(workbench_case):
    service, _, body, _ = workbench_case
    service.submit(body, actor="operator", secret=SECRET)
    for index in range(999):
        (service.spool / format(index, "032x")).mkdir()
    (service.spool / "operator-evidence.json").write_text("non-job evidence")
    assert service.submit(body, actor="operator", secret=SECRET)["state"] == "QUEUED"
    with pytest.raises(ValueError, match="JOB_STORAGE_CAP_REACHED"):
        service.submit({**body, "job_id": "b" * 32}, actor="operator", secret=SECRET)
    assert not (service.spool / ("b" * 32)).exists()
    assert not (service.spool / "submission-lock.json").exists()


def test_worker_rechecks_runtime_after_process_completion(workbench_case, monkeypatch):
    service, _, body, _ = workbench_case
    service.submit(body, actor="operator", secret=SECRET)

    def drift(*args, **kwargs):
        monkeypatch.setattr(jobs, "runtime_source_sha256", lambda: "0" * 64)
        return {"returncode": 0, "error": None}

    monkeypatch.setattr(jobs, "supervise", drift)
    failed = jobs.worker_once(service, secret=SECRET)
    assert failed["state"] == "FAILED"
    assert failed["status"]["error_code"] == "WORKBENCH_RUNTIME_SOURCE_CHANGED"


@pytest.mark.parametrize("ridge", [False, True])
def test_worker_runs_real_pipeline_and_serves_verified_comparison_without_private_roots(
    workbench_case,
    monkeypatch,
    ridge,
):
    service, _, body, _ = workbench_case
    if ridge:
        body["spec"]["model_id"] = "factor-feature-ridge-alpha1"
    service.submit(body, actor="operator", secret=SECRET)
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    monkeypatch.setattr(
        model,
        "_native_model",
        lambda: (PrepareProtocolDouble(), {"test_double": "NOT_NATIVE_QLIB_EVIDENCE"}),
    )
    calls = []

    def execute(command, **kwargs):
        # Declared native double: call the real orchestration in-process. Real
        # external supervisor behavior is tested separately below on Linux.
        calls.append(command)

        def value(flag):
            return command[command.index(flag) + 1]

        experiment.run_research_experiment(
            version_root=Path(value("--version-root")),
            data_database=Path(value("--data-database")),
            factor_database=Path(value("--factor-database")),
            reference_definition=json.loads(Path(value("--reference-definition")).read_bytes()),
            selection=json.loads(Path(value("--selection")).read_bytes()),
            output_root=Path(value("--output-root")),
            source_revision=value("--source-revision"),
            maturity_at=datetime.fromisoformat(value("--maturity-at")),
            parent_root=Path(value("--parent-root")) if "--parent-root" in command else None,
            parent_specification_sha256=value("--parent-specification-sha256")
            if "--parent-root" in command
            else None,
            command=command,
        )
        return {"returncode": 0, "error": None, "peak_rss_bytes": 1, "elapsed_seconds": 0.1}

    monkeypatch.setattr(jobs, "supervise", execute)
    completed = jobs.worker_once(service, secret=SECRET)
    assert completed["state"] == "COMPLETE", completed["status"]
    assert len(calls) == 1 and "--parent-root" in calls[0]
    result = service.result(body["job_id"], secret=SECRET)
    assert len(result["comparison"]["rows"]) == (3 if ridge else 2)
    assert all(row["state"] == "ACCEPTED_RESEARCH_RESULT" for row in result["comparison"]["rows"])
    assert all(row["fees_cny"] is not None for row in result["comparison"]["rows"])
    assert all(row["benchmark"] == "CASH_ZERO_REFERENCE" for row in result["comparison"]["rows"])
    assert str(service.output) not in json.dumps(result)
    fixture_path = service.spool.parent / "workbench-ui-fixture.json"
    from qtrade.monitoring.data_freshness import signed

    fixture_path.write_text(
        json.dumps(
            {
                "catalog": signed(service.catalog()),
                "body": body,
                "job": signed(completed),
                "result": signed(result),
            },
            ensure_ascii=False,
        )
    )
    print("WORKBENCH_UI_FIXTURE=" + str(fixture_path))
    assert jobs.worker_once(service, secret=SECRET) is None
    assert len(calls) == 1
    path = service.output / body["job_id"] / "comparison/comparison.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        service.result(body["job_id"], secret=SECRET)


def test_failed_worker_preserves_output_and_never_replays_running_or_failed(
    workbench_case, monkeypatch
):
    service, _, body, _ = workbench_case
    service.submit(body, actor="operator", secret=SECRET)

    def failure(command, **kwargs):
        kwargs["output"].mkdir()
        (kwargs["output"] / "original-failure.txt").write_text("original failure retained")
        return {"returncode": -9, "error": "HARD_RSS_BUDGET_EXCEEDED"}

    monkeypatch.setattr(jobs, "supervise", failure)
    terminal = jobs.worker_once(service, secret=SECRET)
    assert terminal["state"] == "FAILED"
    assert terminal["status"]["error_code"] == "WORKBENCH_HARD_RSS_BUDGET_EXCEEDED"
    assert (service.output / body["job_id"] / "original-failure.txt").is_file()
    assert jobs.worker_once(service, secret=SECRET) is None
    next_body = {**body, "job_id": "b" * 32}
    service.submit(next_body, actor="operator", secret=SECRET)
    root = service.spool / next_body["job_id"]
    request = unseal(jobs._read(root / "request.json"), SECRET)
    jobs._write(
        root / "claim.json",
        seal(
            {
                "job_id": root.name,
                "request_sha256": digest(request),
                "claimed_at": datetime.now(UTC).isoformat(),
            },
            SECRET,
        ),
    )
    assert jobs.worker_once(service, secret=SECRET) is None
    assert service.job(root.name, secret=SECRET)["state"].startswith("RUNNING_REQUIRES")


def test_worker_rejects_expired_or_tampered_authority_without_replay(workbench_case, monkeypatch):
    service, _, body, _ = workbench_case
    service.submit(body, actor="operator", secret=SECRET)
    root = service.spool / body["job_id"]
    request = unseal(jobs._read(root / "request.json"), SECRET)
    request["submitted_at"] = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    request["expires_at"] = (
        datetime.fromisoformat(request["submitted_at"]) + timedelta(hours=1)
    ).isoformat()
    (root / "request.json").write_bytes(jobs.canonical(seal(request, SECRET)))
    monkeypatch.setattr(
        jobs, "supervise", lambda *a, **k: pytest.fail("expired job cannot execute")
    )
    terminal = jobs.worker_once(service, secret=SECRET)
    assert terminal["status"]["error_code"] == "WORKBENCH_SUBMISSION_AUTHORIZATION_EXPIRED"
    assert jobs.worker_once(service, secret=SECRET) is None
    service.submit({**body, "job_id": "b" * 32}, actor="operator", secret=SECRET)
    bad = service.spool / ("b" * 32) / "request.json"
    value = json.loads(bad.read_bytes())
    value["actor"] = "tampered"
    bad.write_text(json.dumps(value))
    assert jobs.worker_once(service, secret=SECRET)["state"] == "REJECTED_INVALID_REQUEST"
    assert jobs.worker_once(service, secret=SECRET) is None


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="real Linux process-group supervisor"
)
@pytest.mark.parametrize(
    "program,limits,expected",
    [
        ("import time;time.sleep(30)", {"seconds": 1}, "HARD_TIME_BUDGET_EXCEEDED"),
        (
            "import time;x=bytearray(128*1024**2);time.sleep(30)",
            {"rss_bytes": 32 * 1024**2},
            "HARD_RSS_BUDGET_EXCEEDED",
        ),
        (
            "import sys,time;sys.stdout.write('x'*100000);sys.stdout.flush();time.sleep(30)",
            {"output_bytes": 1000},
            "HARD_OUTPUT_BUDGET_EXCEEDED",
        ),
    ],
)
def test_real_small_process_hard_budgets(tmp_path, program, limits, expected):
    result = jobs.supervise(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        log=tmp_path / "child.log",
        output=tmp_path / "unused-output",
        limits={
            "seconds": 10,
            "rss_bytes": 256 * 1024**2,
            "output_bytes": 1024**2,
            "minimum_free_bytes": 1,
            **limits,
        },
    )
    assert result["error"] == expected
    assert result["returncode"] != 0
    assert result["elapsed_seconds"] < 8


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="real Linux child import isolation"
)
def test_real_child_uses_release_src_and_does_not_inherit_credentials(tmp_path, monkeypatch):
    repo = Path(jobs.__file__).resolve().parents[3]
    monkeypatch.setenv("QTRADE_RESEARCH_WORKBENCH_SECRET", "test-only-must-not-reach-child")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-only-must-not-reach-child")
    monkeypatch.setenv("PYTHONPATH", "/test-only-poisoned-import-path")
    program = (
        "import json,os,qtrade;print(json.dumps({'origin':qtrade.__file__,"
        "'secret':os.environ.get('QTRADE_RESEARCH_WORKBENCH_SECRET'),"
        "'cloud':os.environ.get('AWS_SECRET_ACCESS_KEY'),"
        "'live':os.environ['LIVE_TRADING_ENABLED'],"
        "'hash_seed':os.environ['PYTHONHASHSEED'],"
        "'hash_randomization':__import__('sys').flags.hash_randomization,"
        "'execution_policy':os.environ['QTRADE_RESEARCH_EXECUTION_CONTEXT']}))"
    )
    log = tmp_path / "origin.log"
    result = jobs.supervise(
        [sys.executable, "-c", program],
        cwd=repo,
        log=log,
        output=tmp_path / "unused",
        limits={
            "seconds": 10,
            "rss_bytes": 256 * 1024**2,
            "output_bytes": 1024**2,
            "minimum_free_bytes": 1,
        },
    )
    assert result["returncode"] == 0 and result["error"] is None
    observed = json.loads(log.read_bytes())
    assert Path(observed["origin"]).is_relative_to(repo / "src")
    assert observed["secret"] is None and observed["cloud"] is None and observed["live"] == "false"
    assert observed["hash_seed"] == "0" and observed["hash_randomization"] == 0
    assert observed["execution_policy"] == jobs.execution_context.POLICY


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="real Linux fast subprocess")
def test_fast_child_cannot_escape_final_output_budget(tmp_path, monkeypatch):
    original = jobs.subprocess.Popen

    def already_finished(*args, **kwargs):
        child = original(*args, **kwargs)
        child.wait(timeout=10)
        return child

    monkeypatch.setattr(jobs.subprocess, "Popen", already_finished)
    result = jobs.supervise(
        [sys.executable, "-c", "print('x'*10000)"],
        cwd=tmp_path,
        log=tmp_path / "fast.log",
        output=tmp_path / "unused",
        limits={
            "seconds": 10,
            "rss_bytes": 256 * 1024**2,
            "output_bytes": 1000,
            "minimum_free_bytes": 1,
        },
    )
    assert result["returncode"] == 0 and result["error"] == "HARD_OUTPUT_BUDGET_EXCEEDED"
