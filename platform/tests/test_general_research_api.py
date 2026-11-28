"""Same-origin API contracts; no native fit is claimed by these software tests."""

# ruff: noqa: F811 -- imported pytest fixture is injected by parameter name.
from __future__ import annotations

import asyncio
import hashlib
import json
import threading

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_general_research_jobs import (  # noqa: F401
    SECRET,
    general_case,
    native_analysis_case,
    submit,
)

from qtrade.api import general_research as api
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import signed
from qtrade.research import general_research_jobs as queue


def test_blocked_submission_keeps_health_and_session_responsive(monkeypatch):
    """Admission I/O runs off the ASGI loop; this is no native execution claim."""
    entered, release = threading.Event(), threading.Event()
    calls = []
    body = {"job_id": "0" * 32}
    receipt = {"job_id": body["job_id"], "state": "QUEUED"}

    class BlockingService:
        def submit(self, value, *, actor, secret):
            calls.append((value, actor, secret))
            entered.set()
            assert release.wait(timeout=5), "test did not release admission"
            return receipt

    monkeypatch.setattr(api, "service", lambda: (BlockingService(), SECRET))
    monkeypatch.setattr(auth, "actor", lambda request: "unit-test")
    monkeypatch.setenv("QTRADE_RESEARCH_ORIGIN", "https://unit-test.invalid")
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    app.add_api_route("/api/research/session", auth.session, methods=["GET"])

    @app.get("/api/research/general/health")
    def health():
        return {"healthy": True}

    async def concurrent_requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="https://unit-test.invalid") as client:
            posting = asyncio.create_task(client.post(
                "/api/research/general/jobs", json=body,
                headers={"origin": "https://unit-test.invalid"},
            ))
            try:
                assert await asyncio.to_thread(entered.wait, 1)
                assert not posting.done()
                health_response, session_response = await asyncio.wait_for(asyncio.gather(
                    client.get("/api/research/general/health"),
                    client.get("/api/research/session"),
                ), timeout=1)
                assert health_response.status_code == session_response.status_code == 200
                assert health_response.json() == {"healthy": True}
                assert session_response.json()["authenticated"] is True
                assert session_response.json()["user"] == "unit-test"
                assert not posting.done() and not release.is_set()
                release.set()
                response = await asyncio.wait_for(posting, timeout=1)
                assert response.status_code == 202
                assert response.headers["cache-control"] == "no-store"
                assert response.json() == api.signed(receipt)
                assert calls == [(body, "unit-test", SECRET)]
            finally:
                release.set()
                await asyncio.gather(posting, return_exceptions=True)

    asyncio.run(concurrent_requests())


@pytest.mark.parametrize("error,status", [
    (ValueError("GENERAL_RESEARCH_STALE_CATALOG"), 409),
    (ValueError("INVALID_SELECTION"), 422),
    (KeyError("selection"), 422),
    (TypeError("selection"), 422),
    (OSError("storage unavailable"), 503),
])
def test_threaded_submit_preserves_error_mapping(monkeypatch, error, status):
    class RejectingService:
        def submit(self, body, *, actor, secret):
            raise error

    monkeypatch.setattr(api, "service", lambda: (RejectingService(), SECRET))
    monkeypatch.setattr(auth, "actor", lambda request: "unit-test")
    monkeypatch.setenv("QTRADE_RESEARCH_ORIGIN", "https://unit-test.invalid")
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    with TestClient(app, base_url="https://unit-test.invalid") as client:
        response = client.post("/api/research/general/jobs", json={},
                               headers={"origin": "https://unit-test.invalid"})
    assert response.status_code == status
    assert "storage unavailable" not in response.text


def test_general_api_auth_csrf_idempotency_and_result_gate(general_case, monkeypatch):
    service, _, body, _, _ = general_case
    monkeypatch.setattr(api, "service", lambda: (service, SECRET))
    monkeypatch.setenv("QTRADE_GENERAL_RESEARCH_PROFILE", "unit-test-present")
    monkeypatch.setenv("QTRADE_RESEARCH_USER", "unit-test")
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "unit-test-session-key" * 2)
    monkeypatch.setenv("QTRADE_RESEARCH_ORIGIN", "https://unit-test.invalid")
    password, salt = "unit-test-long-password", "01" * 16
    password_hash = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 100000)
    monkeypatch.setenv("QTRADE_RESEARCH_PASSWORD_HASH", "$".join((
        "pbkdf2_sha256", "100000", salt, password_hash.hex(),
    )))
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    with TestClient(app, base_url="https://unit-test.invalid") as client:
        path = "/api/research/general"
        client.headers["origin"] = "https://unit-test.invalid"
        assert client.post(path + "/jobs", json=body).status_code == 401
        assert client.get(path + "/jobs").status_code == 401
        assert client.get(path + "/comparison").status_code == 401
        assert client.post(path + "/login", json={"user": "unit-test", "password": password},
                           headers={"origin": "https://wrong.invalid"}).status_code == 403
        response = client.post(path + "/login", json={"user": "unit-test", "password": password})
        assert response.status_code == 200
        assert "Secure" in response.headers["set-cookie"]
        assert "HttpOnly" in response.headers["set-cookie"]
        assert auth.COOKIE in client.cookies
        first = client.post(path + "/jobs", json=body)
        assert first.status_code == 202
        assert first.headers["cache-control"] == "no-store"
        assert client.post(path + "/jobs", json=body).json() == first.json()
        listed = client.get(path + "/jobs").json()
        assert listed["jobs"] == [signed(service.job(body["job_id"], secret=SECRET))]
        assert client.get(path + "/jobs/" + body["job_id"] + "/result").status_code == 409
        comparison = client.get(path + "/comparison")
        assert comparison.status_code == 200
        assert comparison.headers["cache-control"] == "no-store"
        assert comparison.json()["groups"] == []
        assert comparison.json()["excluded"][0]["metrics"] is None
        for action in ("activate", "paper", "accounts", "recovery", "cancel"):
            assert client.post(path + "/" + action, json={}).status_code == 404


def test_worker_environment_never_inherits_http_credentials(monkeypatch, tmp_path):
    from qtrade.api.general_research_local import worker_environment

    monkeypatch.setenv("QTRADE_GENERAL_RESEARCH_SECRET", SECRET)
    monkeypatch.setenv("QTRADE_RESEARCH_PASSWORD_HASH", "private-password-hash")
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "private-session-key")
    monkeypatch.setenv("UNRELATED_SECRET", "private")
    monkeypatch.setenv(queue.ANALYSIS_ROOT_ENV, str(tmp_path / "unverified-analysis"))
    monkeypatch.setenv("QTRADE_COMBINATORIAL_MAX_SECONDS", "3600")
    monkeypatch.delenv("QTRADE_COMBINATORIAL_MAX_RSS_BYTES", raising=False)
    monkeypatch.delenv("QTRADE_COMBINATORIAL_MAX_OUTPUT_BYTES", raising=False)
    environment = worker_environment(tmp_path)
    assert environment["LIVE_TRADING_ENABLED"] == "false"
    assert environment["PYTHONHASHSEED"] == "0"
    assert environment["QTRADE_GENERAL_RESEARCH_SECRET"] == SECRET
    assert environment["QTRADE_COMBINATORIAL_MAX_SECONDS"] == "3600"
    assert "QTRADE_COMBINATORIAL_MAX_RSS_BYTES" not in environment
    assert "QTRADE_COMBINATORIAL_MAX_OUTPUT_BYTES" not in environment
    assert queue.ANALYSIS_ROOT_ENV not in environment
    approved = tmp_path / "operator-approved-analysis"
    assert worker_environment(tmp_path, analysis_root=approved)[queue.ANALYSIS_ROOT_ENV] == str(
        approved)
    assert not any(key in environment for key in (
        "QTRADE_RESEARCH_PASSWORD_HASH", "QTRADE_RESEARCH_SESSION_KEY", "UNRELATED_SECRET",
    ))


def completed_client(case, monkeypatch):
    """Bypass only HTTP login, which the authentication test above exercises."""
    service = native_analysis_case(case)
    submit(case)
    assert queue.worker_once(service, secret=SECRET)["state"] == "COMPLETE"
    monkeypatch.setattr(api, "service", lambda: (service, SECRET))
    monkeypatch.setattr(auth, "actor", lambda request: "unit-test")
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    return service, TestClient(app), "/api/research/general/jobs/" + case[2]["job_id"] + "/result"


def test_result_adds_explicit_unconfigured_view_inside_original_signature(
    general_case, monkeypatch,
):
    service, client, path = completed_client(general_case, monkeypatch)
    response = client.get(path)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    value = response.json()
    view = value["analysis"]
    assert view["state"] == "NOT_CONFIGURED"
    assert view["job_id"] == value["job_id"] and view["source_run_id"] == value["result"]["run_id"]
    assert view["profile_sha256"] == value["profile_sha256"] == service.profile_sha256
    assert view["factor_summary"] == view["daily_eligibility"] == []
    assert view["metrics"] is view["rank"] is None
    assert value["result"]["state"] == "COMPLETE_RESEARCH_ONLY"
    checked = service.result(general_case[2]["job_id"], secret=SECRET)
    assert value == api.signed({**checked, "analysis": view})


def test_result_verifies_native_before_reading_configured_failure_view(
    general_case, monkeypatch, tmp_path,
):
    from qtrade.research import general_research_analysis as analysis

    service, client, path = completed_client(general_case, monkeypatch)
    root = tmp_path / "operator-analysis"
    monkeypatch.setenv(queue.ANALYSIS_ROOT_ENV, str(root))
    actual_result = service.result
    order = []

    def verified(identity, *, secret):
        value = actual_result(identity, secret=secret)
        order.append("native-verified")
        return value

    def read(instance, checked, configured, *, secret):
        assert order == ["native-verified"] and instance is service
        assert configured == root and secret == SECRET
        order.append("analysis-read")
        value = analysis._base(checked, "FAILED")
        value["error_code"] = "EXECUTION_FAILED"
        return value

    monkeypatch.setattr(service, "result", verified)
    monkeypatch.setattr(analysis, "read_job_analysis", read)
    # URL query values never select a filesystem path; configuration is operator-owned.
    response = client.get(path, params={"analysis_root": str(service.output)})
    assert response.status_code == 200 and order == ["native-verified", "analysis-read"]
    value = response.json()
    assert value["analysis"]["state"] == "FAILED" and value["analysis"]["metrics"] is None
    assert value["state"] == "COMPLETE" and value["result"]["prediction_rows"] == 3
    assert not root.exists()


def test_result_does_not_read_analysis_when_native_hmac_projection_is_changed(
    general_case, monkeypatch,
):
    from qtrade.research import general_research_analysis as analysis

    service, client, path = completed_client(general_case, monkeypatch)
    result = service.spool / general_case[2]["job_id"] / "queue-result.json"
    result.write_text(json.dumps({**queue.read_json(result), "prediction_rows": 999}))

    def forbidden(*args, **kwargs):
        pytest.fail("analysis must follow successful native verification")

    monkeypatch.setattr(analysis, "read_job_analysis", forbidden)
    assert client.get(path).status_code == 503


def test_service_rejects_static_analysis_overlap_before_worker_or_log_creation(
    general_case, monkeypatch, tmp_path,
):
    from qtrade.api import general_research_local as local

    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(general_case[1]))
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("unit-test")
    log = tmp_path / "worker.log"
    monkeypatch.setenv("QTRADE_RESEARCH_ORIGIN", "http://localhost:8113")
    monkeypatch.setenv(queue.ANALYSIS_ROOT_ENV, str(static / "analysis"))

    def forbidden(*args, **kwargs):
        pytest.fail("bad analysis root must fail before starting a worker")

    monkeypatch.setattr(local.subprocess, "Popen", forbidden)
    with pytest.raises(ValueError, match="DISJOINT_OUTPUT"):
        local.create_app(static_root=static, profile_path=profile, worker_log=log)
    assert not log.exists() and not (static / "analysis").exists()


def test_browser_origin_can_differ_from_remote_listener_without_weakening_csrf(
    general_case, monkeypatch, tmp_path,
):
    import json

    import pytest

    from qtrade.research.data_versions import file_hash
    from scripts.serve_general_research import configure

    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(general_case[1]))
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("unit test")
    secrets_file = tmp_path / "secrets.json"
    values = {"QTRADE_GENERAL_RESEARCH_SECRET": SECRET,
              "QTRADE_RESEARCH_SESSION_KEY": "unit-test-session-key" * 2,
              "QTRADE_RESEARCH_PASSWORD_HASH": "pbkdf2_sha256$100000$" + "01" * 16
              + "$" + "02" * 32, "QTRADE_RESEARCH_USER": "unit-test"}
    secrets_file.write_text(json.dumps(values))
    secrets_file.chmod(0o600)
    for name in (*values, "QTRADE_GENERAL_RESEARCH_PROFILE", "QTRADE_RESEARCH_ORIGIN",
                 "LIVE_TRADING_ENABLED"):
        monkeypatch.setenv(name, "false" if name == "LIVE_TRADING_ENABLED" else "old")
    configure(profile=profile, profile_sha256=file_hash(profile), secrets_file=secrets_file,
              static_root=static, port=43529, browser_origin="http://localhost:8113")
    import os

    assert os.environ["QTRADE_RESEARCH_ORIGIN"] == "http://localhost:8113"
    for origin in ("https://external.invalid", "http://localhost:8112", "http://localhost:8113/x",
                   "http://localhost:8113@external.invalid"):
        with pytest.raises(ValueError, match="BROWSER_LOOPBACK_ORIGIN_REQUIRED"):
            configure(profile=profile, profile_sha256=file_hash(profile), secrets_file=secrets_file,
                      static_root=static, port=43529, browser_origin=origin)
