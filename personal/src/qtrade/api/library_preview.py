"""Loopback preview of frozen research results, with no worker or action routes."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from qtrade.api import library_comparison
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.research.workflow import capabilities


def create_app(*, static_root: Path) -> FastAPI:
    if os.environ.get("LIVE_TRADING_ENABLED", "false").lower() != "false":
        raise ValueError("LIBRARY_PREVIEW_REQUIRES_LIVE_DISABLED")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.include_router(library_comparison.router, prefix="/api")

    @app.get("/api/research/catalog")
    def catalog(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return {**AUTHORITY, **capabilities(), "datasets": [], "experiments": [],
                "schema_version": "qtrade.research-workflow.v1",
                "publication_available": False, "worker_fresh": False,
                "worker": {"state": "FROZEN_LIBRARY_REPORTS_ONLY"}}

    @app.get("/api/research/session")
    def session(request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            user: str | None = auth.actor(request)
        except HTTPException:
            user = None
        return {"configured": all(os.environ.get(key) for key in (
                    "QTRADE_RESEARCH_USER", "QTRADE_RESEARCH_PASSWORD_HASH",
                    "QTRADE_RESEARCH_SESSION_KEY")),
                "authenticated": user is not None, "user": user,
                "scope": "FROZEN_LIBRARY_REPORTS_ONLY", "external_order_transmission": False}

    @app.post("/api/research/login")
    async def login(request: Request, response: Response) -> dict[str, Any]:
        # Reuse the existing same-origin body/session/PBKDF2 policy. No profile,
        # queue key or worker secret is loaded or granted by this preview.
        body = await auth._body(request, 1500)
        if set(body) != {"user", "password"}:
            raise HTTPException(422, "研究登录字段无效")
        user, password = body["user"], body["password"]
        valid = type(password) is str and 16 <= len(password) <= 256
        try:
            algorithm, rounds, salt, expected = os.environ[
                "QTRADE_RESEARCH_PASSWORD_HASH"].split("$")
            if algorithm != "pbkdf2_sha256" or not 100_000 <= int(rounds) <= 500_000:
                raise ValueError("PASSWORD_CONFIGURATION")
            supplied = hashlib.pbkdf2_hmac(
                "sha256", (password if valid else "invalid").encode(), bytes.fromhex(salt),
                int(rounds)).hex()
        except (ValueError, KeyError):
            raise HTTPException(503, "研究登录配置无效") from None
        if not (valid and hmac.compare_digest(supplied, expected)
                and user == os.environ.get("QTRADE_RESEARCH_USER")):
            raise HTTPException(401, "研究账户或密码错误")
        response.set_cookie(auth.COOKIE, auth._session(user, int(time.time()) + 8 * 3600),
                            max_age=8 * 3600, secure=True, httponly=True,
                            samesite="strict", path="/")
        response.headers["Cache-Control"] = "no-store"
        return {"authenticated": True, "user": user, "scope": "FROZEN_LIBRARY_REPORTS_ONLY"}

    app.add_api_route("/api/research/logout", auth.logout, methods=["POST"])
    app.mount("/", StaticFiles(directory=str(static_root), html=True), name="web")
    return app
