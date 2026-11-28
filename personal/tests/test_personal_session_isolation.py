"""HTTP login/logout and token isolation with synthetic in-process identities."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from qtrade.api import general_research as general
from qtrade.api import research_workflow as auth

ORIGIN = "https://session-test.invalid"
USER = "synthetic-session-user"
PASSWORD = "synthetic-session-password"
KEY = "synthetic-session-key-for-unit-tests-" * 2
PERSONAL_COOKIE = "qtrade_personal_research_session"


@pytest.fixture
def session_case(monkeypatch):
    salt = "01" * 16
    encoded = hashlib.pbkdf2_hmac("sha256", PASSWORD.encode(), bytes.fromhex(salt), 100000).hex()
    values = {
        "USER": USER, "SESSION_KEY": KEY, "PASSWORD_HASH": f"pbkdf2_sha256$100000${salt}${encoded}",
        "ORIGIN": ORIGIN, "QUEUE_KEY": "synthetic-unused", "QUEUE_SECRET": "synthetic-unused",
        "GITHUB_HOST_KEY": "synthetic-unused", "QUEUE_GITHUB_REPOSITORY": "qtrade-fixtures/queue",
    }
    for name, value in values.items():
        monkeypatch.setenv("QTRADE_RESEARCH_" + name, value)
    monkeypatch.delenv("QTRADE_RESEARCH_COOKIE_NAME", raising=False)
    monkeypatch.delenv("QTRADE_RESEARCH_SESSION_AUDIENCE", raising=False)
    monkeypatch.setattr(general, "service", lambda: (object(), "synthetic-unused"))
    app = FastAPI()
    app.add_api_route("/login", general.login, methods=["POST"])
    app.add_api_route("/legacy-login", auth.login, methods=["POST"])
    app.add_api_route("/logout", auth.logout, methods=["POST"])
    app.add_api_route("/session", auth.session, methods=["GET"])
    with TestClient(app, base_url=ORIGIN) as client:
        client.headers["origin"] = ORIGIN
        yield client


def token_request(name, token):
    return Request({"type": "http", "headers": [(b"cookie", f"{name}={token}".encode())]})


def test_unset_namespace_preserves_exact_legacy_token_and_cookie(session_case):
    expires = int(time.time()) + 3600
    payload = base64.urlsafe_b64encode(json.dumps({
        "user": USER, "expires": expires,
    }).encode()).decode()
    expected = payload + "." + hmac.new(KEY.encode(), payload.encode(), hashlib.sha256).hexdigest()
    assert auth.cookie_name() == auth.COOKIE == "qtrade_research_session"
    assert auth._session(USER, expires) == expected
    assert auth.actor(token_request(auth.COOKIE, expected)) == USER


@pytest.mark.parametrize("route", ["/login", "/legacy-login"])
def test_both_logins_and_logout_use_the_validated_personal_cookie(session_case, monkeypatch, route):
    monkeypatch.setenv("QTRADE_RESEARCH_COOKIE_NAME", PERSONAL_COOKIE)
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_AUDIENCE", "qtrade.personal.unit-test")
    response = session_case.post(route, json={"user": USER, "password": PASSWORD})
    assert response.status_code == 200
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(PERSONAL_COOKIE + "=")
    assert "Secure" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert auth.COOKIE not in session_case.cookies
    assert session_case.get("/session").json()["authenticated"] is True
    response = session_case.post("/logout", json={})
    assert response.status_code == 200
    assert response.headers["set-cookie"].startswith(PERSONAL_COOKIE + "=")
    assert session_case.get("/session").json()["authenticated"] is False


def test_cookie_jar_keeps_both_sessions_and_logout_does_not_delete_the_other(
    session_case, monkeypatch,
):
    body = {"user": USER, "password": PASSWORD}
    assert session_case.post("/login", json=body).status_code == 200
    old_token = session_case.cookies[auth.COOKIE]
    monkeypatch.setenv("QTRADE_RESEARCH_COOKIE_NAME", PERSONAL_COOKIE)
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_AUDIENCE", "qtrade.personal.unit-test")
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", KEY + "personal")
    assert session_case.post("/login", json=body).status_code == 200
    assert auth.COOKIE in session_case.cookies and PERSONAL_COOKIE in session_case.cookies
    assert session_case.get("/session").json()["authenticated"] is True
    assert session_case.post("/logout", json={}).status_code == 200
    assert session_case.cookies[auth.COOKIE] == old_token
    monkeypatch.delenv("QTRADE_RESEARCH_COOKIE_NAME")
    monkeypatch.delenv("QTRADE_RESEARCH_SESSION_AUDIENCE")
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", KEY)
    assert session_case.get("/session").json()["authenticated"] is True


def test_audience_cross_rejects_even_if_key_or_cookie_is_misconfigured_identically(
    session_case, monkeypatch,
):
    old = auth._session(USER, int(time.time()) + 3600)
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_AUDIENCE", "qtrade.personal.unit-test")
    with pytest.raises(HTTPException) as rejected:
        auth.actor(token_request(auth.COOKIE, old))
    assert rejected.value.status_code == 401
    personal = auth._session(USER, int(time.time()) + 3600)
    assert auth.actor(token_request(auth.COOKIE, personal)) == USER
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_AUDIENCE", "qtrade.other.unit-test")
    with pytest.raises(HTTPException) as rejected:
        auth.actor(token_request(auth.COOKIE, personal))
    assert rejected.value.status_code == 401
    monkeypatch.delenv("QTRADE_RESEARCH_SESSION_AUDIENCE")
    with pytest.raises(HTTPException) as rejected:
        auth.actor(token_request(auth.COOKIE, personal))
    assert rejected.value.status_code == 401


def test_distinct_keys_reject_an_otherwise_matching_audience(session_case, monkeypatch):
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_AUDIENCE", "qtrade.personal.unit-test")
    token = auth._session(USER, int(time.time()) + 3600)
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", KEY + "different")
    with pytest.raises(HTTPException) as rejected:
        auth.actor(token_request(auth.COOKIE, token))
    assert rejected.value.status_code == 401


@pytest.mark.parametrize("name,value", [
    ("QTRADE_RESEARCH_COOKIE_NAME", "bad;name"),
    ("QTRADE_RESEARCH_COOKIE_NAME", ""),
    ("QTRADE_RESEARCH_SESSION_AUDIENCE", ""),
    ("QTRADE_RESEARCH_SESSION_AUDIENCE", "bad audience"),
])
def test_invalid_session_configuration_fails_closed(session_case, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert session_case.post("/login", json={"user": USER, "password": PASSWORD}).status_code == 503


@pytest.mark.parametrize("payload", [[], None, "invalid", {"user": USER}])
def test_malformed_session_is_unauthenticated_without_a_server_error(session_case, payload):
    token = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode() + ".synthetic"
    with pytest.raises(HTTPException) as rejected:
        auth.actor(token_request(auth.COOKIE, token))
    assert rejected.value.status_code == 401


def test_same_origin_and_expiry_remain_required(session_case, monkeypatch):
    monkeypatch.setenv("QTRADE_RESEARCH_COOKIE_NAME", PERSONAL_COOKIE)
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_AUDIENCE", "qtrade.personal.unit-test")
    assert session_case.post("/login", json={"user": USER, "password": PASSWORD},
                             headers={"origin": "https://wrong.invalid"}).status_code == 403
    expired = auth._session(USER, int(time.time()) - 1)
    with pytest.raises(HTTPException) as rejected:
        auth.actor(token_request(PERSONAL_COOKIE, expired))
    assert rejected.value.status_code == 401
