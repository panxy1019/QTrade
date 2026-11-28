"""Isolated HTTP/lifecycle boundaries; worker and research pipeline are explicit doubles."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from qtrade.api import research_local as local
from qtrade.api import research_workbench as api
from qtrade.research.data_versions import file_hash
from scripts import run_research_workbench_loop as loop
from scripts import serve_research_workbench as serve


@pytest.fixture
def app_case(tmp_path, monkeypatch):
    """Fake worker process and model execution; actual HTTP auth/cookie/origin code."""
    profile = tmp_path / "operator-profile.json"
    profile.write_text('{"scope":"TEST_PROTOCOL_DOUBLE"}')
    static = tmp_path / "web"
    static.mkdir()
    (static / "index.html").write_text("<html>SYNTHETIC_LOCAL_SERVICE</html>")
    password = "test-only-local-service-password-never-real"
    salt = b"test-only-salt-16"
    expected = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100000).hex()
    for key, value in {"LIVE_TRADING_ENABLED": "false", "QTRADE_RESEARCH_USER": "test-operator",
        "QTRADE_RESEARCH_WORKBENCH_PROFILE": str(profile),
        "QTRADE_RESEARCH_WORKBENCH_SECRET": "test-workbench-secret-not-real-32chars",
        "QTRADE_RESEARCH_SESSION_KEY": "test-session-secret-not-real-32chars",
        "QTRADE_RESEARCH_PASSWORD_HASH": "$".join(
            ("pbkdf2_sha256", "100000", salt.hex(), expected)),
        "QTRADE_RESEARCH_ORIGIN": "http://localhost:8112"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("QTRADE_PAPER_ACCOUNT_INDEX", raising=False)
    monkeypatch.delenv("QTRADE_PAPER_ACCOUNT_INDEX_SHA256", raising=False)
    for key in ("QTRADE_FACTOR_DIAGNOSTICS_INDEX", "QTRADE_FACTOR_DIAGNOSTICS_INDEX_SHA256",
                "QTRADE_PREDECLARED_STUDY_INDEX", "QTRADE_PREDECLARED_STUDY_INDEX_SHA256"):
        monkeypatch.delenv(key, raising=False)
    submitted, spawned = [], []

    class Service:
        def catalog(self):
            return {"enabled": True, "scope": "PIPELINE_PROTOCOL_DOUBLE"}

        def jobs(self, **kwargs):
            return []

        def submit(self, body, **kwargs):
            submitted.append((body, kwargs["actor"]))
            return {"job_id": body["job_id"], "state": "QUEUED"}

    class Worker:
        def __init__(self, command, **kwargs):
            self.command, self.kwargs, self.returncode = command, kwargs, None
            self.signals = []
            spawned.append(self)

        def poll(self):
            return self.returncode

        def send_signal(self, value):
            self.signals.append(value)
            self.returncode = 0

        def wait(self, **kwargs):
            assert kwargs["timeout"] == 20
            return self.returncode

    monkeypatch.setattr(api, "_service", lambda: (Service(), "test-only-signing-secret"))
    monkeypatch.setattr(local, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    monkeypatch.setattr(local.subprocess, "Popen", Worker)
    app = local.create_app(static_root=static, profile_path=profile,
                           worker_log=tmp_path / "private-worker.log", poll_seconds=1)
    return SimpleNamespace(app=app, profile=profile, password=password, submitted=submitted,
                           spawned=spawned, static=static)


def login(client, case):
    response = client.post("/api/research/workbench/login", json={
        "user": "test-operator", "password": case.password})
    assert response.status_code == 200
    cookie = response.headers["set-cookie"]
    assert "Secure" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie


def test_real_http_auth_origin_static_and_restricted_routes(app_case):
    with TestClient(app_case.app, base_url="https://localhost:8112") as client:
        client.headers["origin"] = "http://localhost:8112"
        assert client.get("/").text == "<html>SYNTHETIC_LOCAL_SERVICE</html>"
        assert client.get("/api/research/local-service").json()["worker_process_running"] is True
        assert client.get("/api/research/workbench/jobs").status_code == 401
        unavailable = client.get("/api/research/paper-accounts")
        assert unavailable.status_code == 401
        assert unavailable.headers["cache-control"] == "no-store"
        assert client.get("/api/research/catalog").json()["datasets"] == []
        for path in ["/api/models/activate", "/api/paper/recover", "/api/research/submit"]:
            assert client.post(path, json={}).status_code in {404, 405}
        login(client, app_case)
        accounts = client.get("/api/research/paper-accounts")
        assert accounts.status_code == 200 and accounts.json()["accounts"] == []
        assert accounts.headers["cache-control"] == "no-store"
        assert client.post("/api/research/paper-accounts", json={}).status_code == 405
        assert client.get("/api/research/paper-accounts?path=private").status_code == 422
        assert client.get("/api/research/session").json()["authenticated"] is True
        assert client.get("/api/research/workbench/jobs").json()["jobs"] == []
        body = {"job_id": "a" * 32}
        assert client.post("/api/research/workbench/jobs", json=body).status_code == 202
        assert app_case.submitted == [(body, "test-operator")]
        client.headers["origin"] = "http://other.invalid"
        assert client.post("/api/research/workbench/jobs", json=body).status_code == 403
        assert len(app_case.submitted) == 1
        assert client.get("/", headers={"host": "other.invalid"}).status_code == 400
    worker = app_case.spawned[0]
    assert worker.signals == [signal.SIGINT]
    assert worker.kwargs["start_new_session"] is True
    assert "QTRADE_RESEARCH_PASSWORD_HASH" not in worker.kwargs["env"]
    assert "QTRADE_RESEARCH_SESSION_KEY" not in worker.kwargs["env"]
    assert worker.kwargs["env"]["LIVE_TRADING_ENABLED"] == "false"


def test_stopped_worker_blocks_new_jobs_without_restart_or_replay(app_case):
    with TestClient(app_case.app, base_url="https://localhost:8112") as client:
        client.headers["origin"] = "http://localhost:8112"
        login(client, app_case)
        app_case.spawned[0].returncode = 1
        assert client.post("/api/research/workbench/jobs", json={}).status_code == 503
        assert client.get("/api/research/local-service").json()["worker_process_running"] is False
        assert app_case.submitted == [] and len(app_case.spawned) == 1


def test_added_research_views_are_mounted_authenticated_and_get_only(app_case):
    paths = ["/api/research/paper-feedback", "/api/research/factor-diagnostics",
             "/api/research/predeclared-studies"]
    with TestClient(app_case.app, base_url="https://localhost:8112") as client:
        client.headers["origin"] = "http://localhost:8112"
        for path in paths:
            denied = client.get(path)
            assert denied.status_code == 401 and denied.headers["cache-control"] == "no-store"
        login(client, app_case)
        for path in paths:
            reply = client.get(path)
            assert reply.status_code == 200 and reply.headers["cache-control"] == "no-store"
            assert reply.json()["live_trading_enabled"] is False
            assert client.post(path, json={}).status_code == 405
            assert client.get(path + "?path=other").status_code == 422
        assert app_case.submitted == []


def test_changed_private_profile_blocks_api_instead_of_reloading_new_authority(app_case):
    with TestClient(app_case.app, base_url="https://localhost:8112") as client:
        app_case.profile.write_text("CHANGED_OPERATOR_PROFILE")
        assert client.get("/api/research/workbench").status_code == 503
        assert client.post("/api/research/workbench/jobs", json={}).status_code == 503
        assert app_case.submitted == []


def test_uncertain_worker_exit_is_retained_without_forced_recovery():
    class Stuck:
        def poll(self):
            return None

        def send_signal(self, value):
            assert value == signal.SIGINT

        def wait(self, **kwargs):
            raise subprocess.TimeoutExpired("protocol-double", 20)

    with pytest.raises(RuntimeError, match="EXIT_UNCERTAIN_RECONCILE_REQUIRED"):
        local.stop_worker(Stuck())


def test_serial_loop_loads_once_and_never_changes_existing_once_semantics(monkeypatch, tmp_path):
    events = []
    service = object()
    monkeypatch.setenv("QTRADE_RESEARCH_WORKBENCH_SECRET", "test-only-signing-secret-32chars-long")
    monkeypatch.setattr(loop, "load_profile", lambda path: events.append("load") or service)

    def once(value, **kwargs):
        assert value is service
        events.append("once")
        if events.count("once") == 2:
            raise KeyboardInterrupt
        return {"job_id": "a" * 32, "state": "COMPLETE"}

    monkeypatch.setattr(loop, "worker_once", once)
    with pytest.raises(KeyboardInterrupt):
        loop.run(tmp_path / "profile", poll_seconds=1)
    assert events == ["load", "once", "once"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="actual POSIX private file mode")
def test_configure_requires_exact_private_file_and_profile_hash(tmp_path, monkeypatch):
    profile, secret, static = tmp_path / "profile.json", tmp_path / "secret.json", tmp_path / "web"
    profile.write_text('{"scope":"TEST_PROTOCOL_DOUBLE"}')
    static.mkdir()
    (static / "index.html").write_text("synthetic build")
    values = {"QTRADE_RESEARCH_WORKBENCH_SECRET": "test-only-worker-key-32chars-long",
        "QTRADE_RESEARCH_SESSION_KEY": "test-only-session-key-32chars-long",
        "QTRADE_RESEARCH_USER": "test-operator",
        "QTRADE_RESEARCH_PASSWORD_HASH": "pbkdf2_sha256$100000$" + "a" * 32 + "$" + "b" * 64}
    secret.write_text(json.dumps(values))
    secret.chmod(0o600)
    args = dict(profile=profile, profile_sha256=file_hash(profile), secrets_file=secret,
                static_root=static, origin="http://localhost:8112")
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    for key in values:
        monkeypatch.setenv(key, "placeholder-before-private-config-test")
    monkeypatch.setenv("QTRADE_OBSERVED_PAPER_PROFILE", "test-only-previous-config")
    monkeypatch.setenv("QTRADE_OBSERVED_PAPER_PROFILE_SHA256", "test-only-previous-pin")
    monkeypatch.setenv("QTRADE_PAPER_ACCOUNT_INDEX", "test-only-previous-index")
    monkeypatch.setenv("QTRADE_PAPER_ACCOUNT_INDEX_SHA256", "test-only-previous-index-pin")
    with pytest.raises(ValueError, match="PROFILE_PHYSICAL_HASH"):
        serve.configure(**{**args, "profile_sha256": "0" * 64})
    secret.chmod(0o644)
    with pytest.raises(ValueError, match="PRIVATE_SECRETS_FILE_REQUIRED"):
        serve.configure(**args)
    secret.chmod(0o600)
    serve.configure(**args)
    assert "QTRADE_OBSERVED_PAPER_PROFILE" not in os.environ
    assert "QTRADE_PAPER_ACCOUNT_INDEX" not in os.environ
    assert "QTRADE_PAPER_ACCOUNT_INDEX_SHA256" not in os.environ
    assert local.worker_environment(tmp_path)["LIVE_TRADING_ENABLED"] == "false"
    observer = tmp_path / "observed-profile.json"
    observer.write_text('{"scope":"READ_ONLY_PROFILE_PROTOCOL_DOUBLE"}')
    with pytest.raises(ValueError, match="PROFILE_PAIR_REQUIRED"):
        serve.configure(**args, observed_paper_profile=observer)
    with pytest.raises(ValueError, match="PROFILE_PIN_REQUIRED"):
        serve.configure(**args, observed_paper_profile=observer,
                        observed_paper_profile_sha256="0" * 64)
    serve.configure(**args, observed_paper_profile=observer,
                    observed_paper_profile_sha256=file_hash(observer))
    assert os.environ["QTRADE_OBSERVED_PAPER_PROFILE_SHA256"] == file_hash(observer)
    assert "QTRADE_OBSERVED_PAPER_PROFILE" not in local.worker_environment(tmp_path)
    index = tmp_path / "paper-account-index.json"
    index.write_text('{"scope":"READ_ONLY_ACCOUNT_INDEX_PROTOCOL_DOUBLE"}')
    with pytest.raises(ValueError, match="INDEX_PAIR_REQUIRED"):
        serve.configure(**args, paper_account_index=index)
    with pytest.raises(ValueError, match="INDEX_PIN_REQUIRED"):
        serve.configure(**args, paper_account_index=index, paper_account_index_sha256="0" * 64)
    exposed = static / "private-index.json"
    exposed.write_bytes(index.read_bytes())
    with pytest.raises(ValueError, match="INDEX_PIN_REQUIRED"):
        serve.configure(**args, paper_account_index=exposed,
                        paper_account_index_sha256=file_hash(exposed))
    serve.configure(**args, paper_account_index=index, paper_account_index_sha256=file_hash(index))
    assert os.environ["QTRADE_PAPER_ACCOUNT_INDEX"] == str(index)
    assert os.environ["QTRADE_PAPER_ACCOUNT_INDEX_SHA256"] == file_hash(index)
    assert "QTRADE_PAPER_ACCOUNT_INDEX" not in local.worker_environment(tmp_path)
    assert "QTRADE_PAPER_ACCOUNT_INDEX_SHA256" not in local.worker_environment(tmp_path)
    with pytest.raises(ValueError, match="LOCAL_ORIGIN_REQUIRED"):
        serve.configure(**{**args, "origin": "http://external.invalid"})


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="actual POSIX worker shutdown")
def test_sigterm_loop_cleans_its_real_supervised_child_without_restart(tmp_path):
    """The job source is a protocol double; both OS processes and cleanup are real."""
    root = Path(__file__).resolve().parents[1]
    child_pid = tmp_path / "owned-child.pid"
    bootstrap = tmp_path / "worker-bootstrap.py"
    program = f"import os,time;open({str(child_pid)!r},'w').write(str(os.getpid()));time.sleep(60)"
    bootstrap.write_text(
        "import sys\nfrom pathlib import Path\n"
        "from scripts import run_research_workbench_loop as loop\n"
        "from qtrade.research.workbench_jobs import supervise\n"
        "loop.load_profile=lambda path:object()\n"
        "def once(*args,**kwargs):\n"
        f" supervise([sys.executable,'-B','-P','-c',{program!r}],cwd=Path({str(root)!r}),"
        f"log=Path({str(tmp_path / 'owned.log')!r}),output=Path({str(tmp_path / 'output')!r}),"
        "limits={'seconds':90,'rss_bytes':268435456,'output_bytes':1000000,"
        "'minimum_free_bytes':1})\n"
        "loop.worker_once=once\n"
        f"sys.argv=['worker','--profile',{str(tmp_path / 'synthetic-profile')!r}]\n"
        "loop.main()\n", encoding="utf-8")
    environment = {"PATH": "/usr/bin:/bin", "LIVE_TRADING_ENABLED": "false",
        "PYTHONPATH": str(root / "src") + ":" + str(root),
        "QTRADE_RESEARCH_WORKBENCH_SECRET": "test-only-worker-key-never-real-32chars"}
    with (tmp_path / "worker.log").open("wb") as log:
        worker = subprocess.Popen([sys.executable, "-B", "-P", str(bootstrap)], env=environment,
            cwd=root, stdout=log, stderr=log, start_new_session=True)
        try:
            deadline = time.monotonic() + 15
            while not child_pid.exists() and time.monotonic() < deadline:
                assert worker.poll() is None
                time.sleep(0.05)
            assert child_pid.exists()
            pid = int(child_pid.read_text())
            worker.send_signal(signal.SIGTERM)
            assert worker.wait(timeout=15) == 0
            assert not Path(f"/proc/{pid}").exists()
            assert "STOPPED_NO_AUTOMATIC_REPLAY" in (tmp_path / "worker.log").read_text()
        finally:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGINT)
                worker.wait(timeout=15)
