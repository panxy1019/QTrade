"""Same-origin protected native jobs with no Git credentials or public catalog."""

# ruff: noqa: F811 -- shared pytest fixture imports match injected parameter names.
from __future__ import annotations

import hashlib
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401
from test_workbench_jobs import SECRET, workbench_case  # noqa: F401

from qtrade.api import research_workbench as api
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import signed


@pytest.fixture
def workbench_client(workbench_case, tmp_path, monkeypatch):
    service, profile, body, _ = workbench_case
    path = tmp_path / "private-operator-profile.json"
    path.write_text(json.dumps(profile))
    password = "test-only-long-research-password"
    salt = "02" * 16
    password_hash = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 100000)
    monkeypatch.setenv(
        "QTRADE_RESEARCH_PASSWORD_HASH",
        "$".join(("pbkdf2_sha256", "100000", salt, password_hash.hex())),
    )
    monkeypatch.setenv("QTRADE_RESEARCH_USER", "test-operator")
    monkeypatch.setenv("QTRADE_RESEARCH_ORIGIN", "https://research.example.invalid")
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "test-only-session-key" * 2)
    monkeypatch.setenv("QTRADE_RESEARCH_WORKBENCH_PROFILE", str(path))
    monkeypatch.setenv("QTRADE_RESEARCH_WORKBENCH_SECRET", SECRET)
    for name in ("QUEUE_SECRET", "QUEUE_KEY", "GITHUB_HOST_KEY"):
        monkeypatch.delenv("QTRADE_RESEARCH_" + name, raising=False)
    monkeypatch.setattr(auth, "read_public", lambda *a, **k: pytest.fail("no public catalog"))
    monkeypatch.setattr(auth.GitQueue, "from_environment", lambda: pytest.fail("no Git queue"))
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app, base_url="https://research.example.invalid") as client:
        client.headers["origin"] = "https://research.example.invalid"
        yield client, service, body, password, path


def login(case):
    client, _, _, password, _ = case
    response = client.post(
        "/research/workbench/login",
        json={
            "user": "test-operator",
            "password": password,
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "Secure" in response.headers["set-cookie"]
    return client


def test_unconfigured_catalog_is_disabled_without_reading_inputs(monkeypatch):
    monkeypatch.delenv("QTRADE_RESEARCH_WORKBENCH_PROFILE", raising=False)
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app) as client:
        response = client.get("/research/workbench")
    assert response.status_code == 200 and response.json()["enabled"] is False
    assert response.json() == signed(
        {key: value for key, value in response.json().items() if key != "evidence_sha256"}
    )


def test_auth_origin_password_and_signed_local_catalog_without_git_keys(workbench_client):
    client, service, body, password, _ = workbench_client
    response = client.get("/research/workbench")
    assert response.status_code == 200, response.text
    assert response.json() == signed(service.catalog())
    assert str(service.spool) not in response.text
    assert client.post("/research/workbench/jobs", json=body).status_code == 401
    assert client.get("/research/workbench/jobs").status_code == 401
    assert (
        client.post(
            "/research/workbench/login",
            json={
                "user": "test-operator",
                "password": password,
            },
            headers={"origin": "https://untrusted.invalid"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/research/workbench/login",
            json={
                "user": "test-operator",
                "password": password + "wrong",
            },
        ).status_code
        == 401
    )
    login(workbench_client)
    assert (
        client.post(
            "/research/workbench/jobs", json=body, headers={"origin": "https://untrusted.invalid"}
        ).status_code
        == 403
    )
    assert not service.spool.exists()


def test_authenticated_submit_list_poll_result_and_idempotency_are_protected(workbench_client):
    client, service, body, _, _ = workbench_client
    login(workbench_client)
    first = client.post("/research/workbench/jobs", json=body)
    assert first.status_code == 202, first.text
    assert first.json()["state"] == "QUEUED"
    assert first.json() == signed(service.job(body["job_id"], secret=SECRET))
    assert client.post("/research/workbench/jobs", json=body).json() == first.json()
    assert client.get("/research/workbench/jobs").json()["jobs"][0]["job_id"] == body["job_id"]
    polled = client.get("/research/workbench/jobs/" + body["job_id"])
    assert polled.status_code == 200 and polled.json() == first.json()
    assert client.get("/research/workbench/jobs/" + body["job_id"] + "/result").status_code == 409
    assert (
        client.post(
            "/research/workbench/jobs",
            json={
                **body,
                "catalog_sha256": "0" * 64,
            },
        ).status_code
        == 409
    )
    changed = {**body, "spec": {**body["spec"], "factor_ids": body["spec"]["factor_ids"][:1]}}
    assert client.post("/research/workbench/jobs", json=changed).status_code == 409
    assert client.get("/research/workbench/jobs/" + "0" * 32).status_code == 404


def test_unknown_fields_payload_bound_and_profile_drift_reject_without_execution(
    workbench_client,
    monkeypatch,
):
    client, service, body, _, path = workbench_client
    login(workbench_client)
    assert (
        client.post("/research/workbench/jobs", json={**body, "actor": "forged"}).status_code == 422
    )
    assert (
        client.post(
            "/research/workbench/jobs",
            json={
                **body,
                "spec": {**body["spec"], "output_root": "../../private"},
            },
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/research/workbench/jobs",
            json={
                **body,
                "padding": "x" * 17000,
            },
        ).status_code
        == 413
    )
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    assert client.post("/research/workbench/jobs", json=body).status_code == 503
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    profile = json.loads(path.read_bytes())
    profile["runtime_source_sha256"] = "0" * 64
    path.write_text(json.dumps(profile))
    response = client.post("/research/workbench/jobs", json=body)
    assert response.status_code == 503 and str(service.spool) not in response.text
    assert not service.spool.exists()


def test_repeated_catalog_and_status_poll_reuse_profile_admission(workbench_client, monkeypatch):
    client, service, body, _, _ = workbench_client
    from qtrade.research import workbench_jobs

    api._loaded_profile.cache_clear()
    original = workbench_jobs.ready_dataset
    calls = []

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(workbench_jobs, "ready_dataset", counted)
    assert client.get("/research/workbench").status_code == 200
    assert len(calls) == 1
    assert client.get("/research/workbench").status_code == 200
    assert len(calls) == 1
    login(workbench_client)
    assert client.post("/research/workbench/jobs", json=body).status_code == 202
    assert len(calls) == 2  # New submission re-verifies READY after cached admission.
    for _ in range(3):
        assert client.get("/research/workbench/jobs").status_code == 200
        assert client.get("/research/workbench/jobs/" + body["job_id"]).status_code == 200
    assert len(calls) == 2
    assert service.job(body["job_id"], secret=SECRET)["state"] == "QUEUED"
