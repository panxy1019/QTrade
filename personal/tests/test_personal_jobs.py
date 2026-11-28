"""Signed isolated personal spool: native task, replay, cancellation, tampering."""

import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading

import pytest

pytest.importorskip("qlib")

from qtrade.research.personal.jobs import PersonalQueue
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import write_once
from test_personal_h5_task import task_case as task_case
from test_personal_native_execution import market as market, native as native
from test_personal_prepared_storage import storage as storage


def queue_for(scope,secret=None,name="spool",runs="runs"):
    return PersonalQueue(scope.runtime_root/name,scope.runtime_root/runs,scope,secret or secrets.token_urlsafe(48))


def test_signed_personal_request_runs_native_task_once_and_result_bytes_are_verified(task_case):
    task,scope = task_case
    queue = queue_for(scope)
    job = queue.submit(task)
    assert job["state"] == "QUEUED"
    assert queue.submit(task)["job_id"] == job["job_id"]
    assert queue.worker_once()["state"] == "COMPLETED"
    result = queue.result(job["job_id"])
    assert result["capital_cny"] == "30000" and result["model_fit_count"] == 1
    assert result["recorder"]["native_recorder_roundtrip_verified"] is True
    assert queue.worker_once() is None
    (queue.runs/job["job_id"]/"predictions.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError,match="RESULT_BYTES_CHANGED"):
        queue.result(job["job_id"])


def test_foreign_queue_identity_secret_and_modified_task_are_rejected(task_case):
    task,scope = task_case
    secret = secrets.token_urlsafe(48)
    first = queue_for(scope,secret=secret)
    job = first.submit(task)
    with pytest.raises(ValueError,match="SIGNATURE_MISMATCH"):
        queue_for(scope,secret=secrets.token_urlsafe(48))
    second = queue_for(scope,secret=secret,name="other-spool",runs="other-runs")
    destination = second.spool/job["job_id"]
    destination.mkdir()
    shutil.copyfile(first.spool/job["job_id"]/"request.json",destination/"request.json")
    with pytest.raises(ValueError,match="FOREIGN_AUDIENCE"):
        second.request(job["job_id"])
    path = first.spool/job["job_id"]/"request.json"
    value = json.loads(path.read_text())
    value["task"]["economics"]["initial_cash_cny"] = "1000000"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match="SIGNATURE_MISMATCH"):
        first.worker_once()


def test_cancelled_or_previously_claimed_task_never_starts_or_replays(task_case):
    task,scope = task_case
    queue = queue_for(scope)
    job = queue.submit(task)
    queue.cancel(job["job_id"])
    assert queue.worker_once()["state"] == "CANCELLED"
    assert not (queue.runs/job["job_id"]).exists() and queue.worker_once() is None
    with pytest.raises(ValueError,match="RESULT_NOT_COMPLETE"):
        queue.result(job["job_id"])
    other = queue_for(scope,name="other-spool",runs="other-runs")
    claimed = other.submit(task)
    write_once(other.spool/claimed["job_id"]/"claim.json",other._signed({"job_id":claimed["job_id"],"task_id":claimed["task_id"]}))
    assert other.status(claimed["job_id"])["state"] == "CLAIMED" and other.worker_once() is None


def test_copied_queue_identity_and_nonqueue_directory_cannot_be_used(task_case):
    _,scope = task_case
    secret = secrets.token_urlsafe(48)
    queue = queue_for(scope,secret=secret)
    clone = scope.runtime_root/"cloned-spool"
    shutil.copytree(queue.spool,clone)
    with pytest.raises(ValueError,match="QUEUE_IDENTITY"):
        queue_for(scope,secret=secret,name="cloned-spool",runs="cloned-runs")
    with pytest.raises(ValueError,match="EXISTING_NON_QUEUE"):
        queue_for(scope,name="prep",runs="new-runs")


@pytest.mark.parametrize("poisoned_root",["protected_roots","read_only_roots"])
def test_dedicated_cli_worker_clears_inherited_service_env_and_never_persists_secret(task_case,poisoned_root):
    task,scope = task_case
    queue = queue_for(scope)
    job = queue.submit(task)
    worker_scope = scope.runtime_root/"worker-scope.json"
    write_once(worker_scope,dict(schema_version="qtrade.personal-software-worker-scope.v1",runtime_root=str(scope.runtime_root),
        read_only_roots=[str(p) for p in scope.read_only_roots],protected_roots=[str(p) for p in scope.protected_roots]))
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ,PYTHONPATH=str(root/"src"),QTRADE_RESEARCH_QUEUE_SECRET="untrusted-inherited-context",
                       LIVE_TRADING_ENABLED="true",MLFLOW_TRACKING_URI="http://127.0.0.1:1")
    forbidden = getattr(scope,poisoned_root)[0]/"inherited-dependency-writes"
    environment.update({name:str(forbidden/name) for name in
        ("MPLCONFIGDIR","HOME","USERPROFILE","APPDATA","LOCALAPPDATA","XDG_CACHE_HOME",
         "XDG_CONFIG_HOME","XDG_DATA_HOME","TMP","TEMP","TMPDIR","JOBLIB_TEMP_FOLDER")})
    result = subprocess.run([sys.executable,"-B",str(root/"scripts/run_personal_worker.py"),"--scope",str(worker_scope),
        "--scope-sha256",file_hash(worker_scope),"--spool",str(queue.spool),"--runs",str(queue.runs),
        "--operation","work-once"],input=queue.secret+"\n",text=True,capture_output=True,env=environment,timeout=80)
    assert result.returncode == 0,result.stderr[-1800:]
    report = json.loads(result.stdout.splitlines()[-1])
    assert report["result"]["state"] == "COMPLETED" and report["live_trading_enabled"] is False
    assert queue.result(job["job_id"])["model_fit_count"] == 1
    assert not forbidden.exists(),"worker wrote into an inherited cache/home/temp path"
    assert queue.secret not in result.stdout+result.stderr
    for path in scope.runtime_root.rglob("*"):
        if path.is_file() and path.stat().st_size < 2_000_000:
            assert queue.secret.encode() not in path.read_bytes()


def test_changed_input_fails_before_execution_without_automatic_replay(task_case):
    task,scope = task_case
    queue = queue_for(scope)
    job = queue.submit(task)
    (Path(task["execution_root"])/"quotes.parquet").write_bytes(b"changed input")
    assert queue.worker_once()["state"] == "FAILED"
    assert not (queue.runs/job["job_id"]).exists() and queue.worker_once() is None
    failure = queue._read(queue.spool/job["job_id"]/"completion.json")
    assert failure["automatic_replay_allowed"] is False


def test_cancel_before_publication_retains_artifacts_but_does_not_publish_result(task_case,monkeypatch):
    from qtrade.research.personal import jobs

    task,scope = task_case
    queue = queue_for(scope)
    job = queue.submit(task)
    original = jobs.run_task
    def cancel_after_compute(*args):
        result = original(*args)
        queue.cancel(job["job_id"])
        return result
    monkeypatch.setattr(jobs,"run_task",cancel_after_compute)
    assert queue.worker_once()["state"] == "CANCELLED"
    assert (queue.runs/job["job_id"]/"acceptance.json").is_file()
    with pytest.raises(ValueError,match="RESULT_NOT_COMPLETE"):
        queue.result(job["job_id"])


def test_paused_cancel_write_cannot_turn_publication_into_permanent_failure(task_case,monkeypatch):
    from qtrade.research.personal import jobs
    from qtrade.research.workflow import canonical

    task,scope = task_case
    queue = queue_for(scope)
    job = queue.submit(task)
    entered,release = threading.Event(),threading.Event()
    errors,threads = [],[]
    original_write,original_run = jobs.write_once,jobs.run_task
    def paused_cancel_write(path,value):
        if value.get("decision") == "CANCEL":
            with path.open("xb") as stream:
                entered.set()
                if not release.wait(30):
                    raise TimeoutError("test cancellation write was not released")
                stream.write(canonical(value)+b"\n")
                stream.flush()
                os.fsync(stream.fileno())
        else:
            original_write(path,value)
    def cancel():
        try:
            queue.cancel(job["job_id"])
        except Exception as error:
            errors.append(error)
    def run_with_paused_cancel(*args):
        result = original_run(*args)
        thread = threading.Thread(target=cancel)
        threads.append(thread)
        thread.start()
        assert entered.wait(15),"cancellation did not reach its file write"
        return result
    monkeypatch.setattr(jobs,"write_once",paused_cancel_write)
    monkeypatch.setattr(jobs,"run_task",run_with_paused_cancel)
    try:
        state = queue.worker_once()["state"]
    finally:
        release.set()
        for thread in threads:
            thread.join(15)
            assert not thread.is_alive()
    assert state in {"COMPLETED","CANCELLED"}
    assert queue.worker_once() is None
    if state == "COMPLETED":
        assert queue.result(job["job_id"])["model_fit_count"] == 1
        assert len(errors) == 1 and "PUBLICATION_ALREADY_COMMITTED" in str(errors[0])
    else:
        assert errors == []
        with pytest.raises(ValueError,match="RESULT_NOT_COMPLETE"):
            queue.result(job["job_id"])
