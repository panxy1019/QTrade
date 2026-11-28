"""Isolated loopback research app over existing auth, jobs and comparison readers."""
from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from qtrade.api import (
    factor_diagnostics,
    library_comparison,
    observed_paper,
    paper_accounts,
    predeclared_studies,
    research_platform,
    research_workbench,
)
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research.data_versions import file_hash
from qtrade.research.platform_catalog import build_platform_catalog
from qtrade.research.workbench_jobs import _path, require
from qtrade.research.workflow import capabilities


def worker_environment(repo: Path) -> dict[str, str]:
    """The worker needs its queue signing key, never HTTP/session/password keys."""
    return {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "LANG": "C.UTF-8",
        "LIVE_TRADING_ENABLED": "false", "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
        "PYTHONPATH": str(repo / "src") + os.pathsep + str(repo),
        "QTRADE_RESEARCH_WORKBENCH_SECRET": os.environ["QTRADE_RESEARCH_WORKBENCH_SECRET"]}


def stop_worker(worker: subprocess.Popen[bytes]) -> None:
    if worker.poll() is not None:
        return
    worker.send_signal(signal.SIGINT)
    try:
        worker.wait(timeout=20)
    except subprocess.TimeoutExpired:
        # Do not kill an uncertain parent and leave a separately grouped Qlib
        # child orphaned, and do not restart/reclaim its consumed request.
        raise RuntimeError("LOCAL_RESEARCH_WORKER_EXIT_UNCERTAIN_RECONCILE_REQUIRED") from None


def create_app(*, static_root: Path, profile_path: Path, worker_log: Path,
               poll_seconds: int = 5) -> FastAPI:
    require(sys.platform.startswith("linux"), "LOCAL_SERVICE_REQUIRES_LINUX")
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
            "LIVE_DISABLED_REQUIRED")
    require(1 <= poll_seconds <= 60, "WORKER_POLL_BOUND")
    require(os.environ.get("QTRADE_RESEARCH_ORIGIN", "").startswith("http://localhost:"),
            "LOCAL_ORIGIN_REQUIRED")
    repo = Path(__file__).resolve().parents[3]
    profile_sha256 = file_hash(_path(str(profile_path)))
    _path(str(worker_log), exists=False)
    require(not worker_log.resolve().is_relative_to(static_root.resolve())
            and not worker_log.resolve().is_relative_to(repo), "PRIVATE_WORKER_LOG_REQUIRED")
    worker: subprocess.Popen[bytes] | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal worker
        # Full operator/READY admission completes before accepting requests.
        await asyncio.to_thread(research_workbench._service)
        with worker_log.open("xb") as log:
            worker = subprocess.Popen([sys.executable, "-B", "-P", "-m",
                "scripts.run_research_workbench_loop", "--profile", str(profile_path),
                "--poll-seconds", str(poll_seconds)], cwd=repo, env=worker_environment(repo),
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            try:
                yield
            finally:
                await asyncio.to_thread(stop_worker, worker)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def require_worker(request: Request,
                             call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        from fastapi.responses import JSONResponse

        try:
            unchanged = file_hash(profile_path) == profile_sha256
        except OSError:
            unchanged = False
        if request.url.path.startswith("/api/") and not unchanged:
            return JSONResponse({"detail": "研究配置已变化；请操作员重新核对"}, status_code=503)
        if (request.method == "POST" and request.url.path == "/api/research/workbench/jobs"
                and (worker is None or worker.poll() is not None)):
            return JSONResponse({"detail": "研究执行器已停止；不接受新任务"}, status_code=503)
        return await call_next(request)

    app.include_router(research_workbench.router, prefix="/api")
    app.include_router(observed_paper.router, prefix="/api")
    app.include_router(paper_accounts.router, prefix="/api")
    app.include_router(factor_diagnostics.router, prefix="/api")
    app.include_router(predeclared_studies.router, prefix="/api")
    app.include_router(library_comparison.router, prefix="/api")

    @app.get("/api/research/session")
    def session(request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            user: str | None = auth.actor(request)
        except HTTPException:
            user = None
        return {"configured": True, "authenticated": user is not None, "user": user,
                "scope": "ISOLATED_RESEARCH_JOBS_ONLY", "external_order_transmission": False}

    app.add_api_route("/api/research/logout", auth.logout, methods=["POST"])

    @app.get("/api/research/catalog")
    def workflow(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return {**AUTHORITY, **capabilities(), "datasets": [],
                "schema_version": "qtrade.research-workflow.v1",
                "publication_available": False, "worker_fresh": False,
                "worker": {"state": "INDEPENDENT_LOCAL_WORKBENCH"}, "experiments": []}

    @app.get("/api/research/platform")
    def library(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return signed({**AUTHORITY, "schema_version": "qtrade.research-platform.v1",
                       "catalog": build_platform_catalog()})

    app.add_api_route("/api/research/platform/experiments", research_platform.experiments,
                      methods=["GET"])

    @app.get("/api/research/local-service")
    def health(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return signed({**AUTHORITY, "scope": "ISOLATED_RESEARCH_JOBS_ONLY",
            "observed_at": datetime.now(UTC).isoformat(),
            "worker_process_running": worker is not None and worker.poll() is None,
            "no_automatic_claim_replay": True, "paper_admission": False,
            "model_activation": False})

    app.mount("/", StaticFiles(directory=str(static_root), html=True), name="web")
    return app
