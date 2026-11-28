"""Actual read-only HTTP routing and existing credential policy; no worker fixture."""

import hashlib
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from qtrade.api.library_preview import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setenv("QTRADE_RESEARCH_ORIGIN", "http://localhost:8112")
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "synthetic-session-fixture-" * 2)
    monkeypatch.setenv("QTRADE_RESEARCH_USER", "synthetic-user")
    salt = "00" * 16
    digest = hashlib.pbkdf2_hmac("sha256", b"synthetic-password-only", bytes.fromhex(salt),
                               100000).hex()
    monkeypatch.setenv("QTRADE_RESEARCH_PASSWORD_HASH", f"pbkdf2_sha256$100000${salt}${digest}")
    monkeypatch.delenv("QTRADE_LIBRARY_COMPARISON_INDEX", raising=False)
    monkeypatch.delenv("QTRADE_LIBRARY_COMPARISON_INDEX_SHA256", raising=False)
    (tmp_path / "index.html").write_text("<html>synthetic static preview</html>")
    with (
        patch("subprocess.Popen", side_effect=AssertionError("WORKER_FORBIDDEN")),
        TestClient(create_app(static_root=tmp_path), base_url="https://localhost") as test,
    ):
        yield test


def test_preview_authentication_and_reads_do_not_require_an_execution_profile(client):
    assert client.get("/api/research/library-comparisons").status_code == 401
    body = {"user": "synthetic-user", "password": "synthetic-password-only"}
    assert client.post("/api/research/login", json=body).status_code == 403
    response = client.post("/api/research/login", json=body,
                           headers={"origin": "http://localhost:8112"})
    assert response.status_code == 200
    assert "httponly" in response.headers["set-cookie"].lower()
    assert client.get("/api/research/session").json()["scope"] == "FROZEN_LIBRARY_REPORTS_ONLY"
    report = client.get("/api/research/library-comparisons")
    assert report.status_code == 200 and report.json()["state"] == "NOT_CONFIGURED"
    assert report.headers["cache-control"] == "no-store"
    assert client.get("/api/research/catalog").json()["worker"]["state"] == (
        "FROZEN_LIBRARY_REPORTS_ONLY")


@pytest.mark.parametrize("path", ["workbench/jobs", "model/activate", "paper/targets"])
def test_preview_has_no_execution_or_control_routes(client, path):
    assert client.post("/api/research/" + path, json={}).status_code in {404, 405}
