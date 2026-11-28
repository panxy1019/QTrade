"""Loopback-only general research service with an independent serial worker."""

from __future__ import annotations

import asyncio
import os
import re
import signal
import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from qtrade.api import (
    data_service,
    general_research,
    general_research_archive,
    library_comparison,
    paper_accounts,
)
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_jobs import (
    ANALYSIS_ROOT_ENV,
    configured_analysis_root,
    load_profile,
    plain_path,
    read_json,
    require,
)
from qtrade.research.workflow import capabilities


def worker_environment(repo: Path, *, analysis_root: Path | None = None) -> dict[str, str]:
    result = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C.UTF-8",
              "LANG": "C.UTF-8", "LIVE_TRADING_ENABLED": "false", "PYTHONNOUSERSITE": "1",
              "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
              "PYTHONPATH": str(repo / "src") + os.pathsep + str(repo),
              "QTRADE_GENERAL_RESEARCH_SECRET": os.environ["QTRADE_GENERAL_RESEARCH_SECRET"]}
    for name in ("QTRADE_RESEARCH_DEPENDENCY_ROOT",
                 "QTRADE_RESEARCH_DEPENDENCY_MANIFEST_SHA256",
                 "QTRADE_COMBINATORIAL_MAX_SECONDS", "QTRADE_COMBINATORIAL_MAX_RSS_BYTES",
                 "QTRADE_COMBINATORIAL_MAX_OUTPUT_BYTES"):
        if name in os.environ:
            result[name] = os.environ[name]
    if analysis_root is not None:
        result[ANALYSIS_ROOT_ENV] = str(analysis_root)
    return result


def create_app(*, static_root: Path, profile_path: Path, worker_log: Path,
               poll_seconds: int = 5) -> FastAPI:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(1 <= poll_seconds <= 60, "POLL_SECONDS")
    require(re.fullmatch(r"http://(?:localhost|127\.0\.0\.1):[1-9][0-9]{0,4}",
                         os.environ.get("QTRADE_RESEARCH_ORIGIN", "")) is not None,
            "LOCAL_ORIGIN")
    static_root = plain_path(str(static_root))
    profile_path = plain_path(str(profile_path))
    worker_log = plain_path(str(worker_log), exists=False)
    repo = Path(__file__).resolve().parents[3]
    for private in (profile_path, worker_log):
        require(not private.is_relative_to(static_root)
                and not private.is_relative_to(repo), "PRIVATE_SERVICE_FILES")
    instance = load_profile(profile_path)
    instance.require_write_backend()
    archive_storage: tuple[Path, ...] = ()
    for archive_context in general_research_archive.contexts():
        archive_source = plain_path(archive_context["source_root"])
        archive_profile = plain_path(archive_context["profile_path"])
        old_profile = read_json(archive_profile)
        archive_storage += tuple(plain_path(old_profile[key], exists=False)
                                 for key in ("spool_root", "output_root"))
        old_analysis = archive_context["analysis_root"]
        if old_analysis:
            archive_storage += (plain_path(old_analysis, exists=False),)
        for private in (archive_source, archive_profile):
            require(not private.is_relative_to(static_root)
                    and not static_root.is_relative_to(private), "PRIVATE_ARCHIVE_FILES")
        require(archive_profile != profile_path, "DISTINCT_ARCHIVE_PROFILE")
    if os.environ.get(general_research_archive.CONTEXTS_ENV):
        contexts_file = plain_path(os.environ[general_research_archive.CONTEXTS_ENV])
        require(not contexts_file.is_relative_to(static_root), "PRIVATE_ARCHIVE_FILES")
    protected_roots = (static_root, profile_path, worker_log)
    analysis_root = configured_analysis_root(instance, protected_roots=protected_roots)
    current_storage: tuple[Path, ...] = (instance.spool, instance.output, static_root)
    if analysis_root is not None:
        current_storage += (analysis_root,)
    for old in archive_storage:
        for current in current_storage:
            require(not old.is_relative_to(current) and not current.is_relative_to(old),
                    "DISTINCT_ARCHIVE_STORAGE")
    for private in (instance.spool, instance.output):
        require(not private.is_relative_to(static_root)
                and not static_root.is_relative_to(private), "PRIVATE_JOB_STORAGE")
    profile_sha256 = file_hash(profile_path)
    worker: subprocess.Popen[bytes] | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal worker
        await asyncio.to_thread(general_research.service)
        with worker_log.open("xb") as log:
            worker = subprocess.Popen([
                str(instance.python), "-B", "-P", "-m", "scripts.run_general_research",
                "--profile", str(profile_path), "--poll-seconds", str(poll_seconds),
            ], cwd=repo, env=worker_environment(repo, analysis_root=analysis_root),
                stdin=subprocess.DEVNULL,
                stdout=log, stderr=log, start_new_session=True)
            try:
                yield
            finally:
                if worker.poll() is None:
                    # Interrupt the whole isolated group. Consumed claims remain
                    # consumed; shutdown never resubmits or reclaims a task.
                    if os.name == "posix":
                        os.killpg(worker.pid, signal.SIGINT)  # type: ignore[attr-defined]
                    else:
                        worker.terminate()
                    try:
                        await asyncio.to_thread(worker.wait, timeout=30)
                    except subprocess.TimeoutExpired:
                        raise RuntimeError("GENERAL_RESEARCH_RECONCILIATION_REQUIRED") from None

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.general_research_protected_roots = protected_roots
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def admission(request: Request,
                        call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if request.url.path.startswith("/api/"):
            try:
                unchanged = file_hash(profile_path) == profile_sha256
            except OSError:
                unchanged = False
            if not unchanged:
                return JSONResponse({"detail": "研究配置已变化；请操作员核对"}, status_code=503)
        if (request.method == "POST" and request.url.path == "/api/research/general/jobs"
                and (worker is None or worker.poll() is not None)):
            return JSONResponse({"detail": "独立执行器未运行；不接受新研究任务"}, status_code=503)
        return await call_next(request)

    app.include_router(general_research.router, prefix="/api")
    app.include_router(library_comparison.router, prefix="/api")
    app.include_router(data_service.router, prefix="/api")
    daily_root = os.environ.get("QTRADE_UNIFIED_DAILY_ROOT")
    if daily_root:
        from qtrade.api.unified_research_data import create_unified_research_data_router

        app.include_router(create_unified_research_data_router(plain_path(daily_root)),
                           prefix="/api")
    # The historical account index is an operator-pinned, authenticated GET only
    # view. An absent index means unknown, not a verified empty account list.
    def account_index_required(request: Request) -> None:
        auth.actor(request)
        if not os.environ.get("QTRADE_PAPER_ACCOUNT_INDEX") or not os.environ.get(
            "QTRADE_PAPER_ACCOUNT_INDEX_SHA256"
        ):
            raise HTTPException(503, "模拟账户只读索引未配置；请操作员核对原账户证据")

    from fastapi import Depends

    app.include_router(paper_accounts.router, prefix="/api",
                       dependencies=[Depends(account_index_required)])
    app.add_api_route("/api/research/login", general_research.login, methods=["POST"])
    app.add_api_route("/api/research/logout", auth.logout, methods=["POST"])

    @app.get("/api/research/session")
    def session(request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            user: str | None = auth.actor(request)
        except HTTPException:
            user = None
        return {"configured": True, "authenticated": user is not None, "user": user,
                "scope": "ISOLATED_GENERAL_RESEARCH", "external_order_transmission": False}

    @app.get("/api/research/catalog")
    def catalog(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return {**AUTHORITY, **capabilities(), "datasets": [], "experiments": [],
                "schema_version": "qtrade.research-workflow.v1", "publication_available": False,
                "worker_fresh": False, "worker": {"state": "ISOLATED_GENERAL_RESEARCH"}}

    @app.get("/api/research/general/health")
    def health(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return signed({**AUTHORITY, "scope": "ISOLATED_GENERAL_RESEARCH",
                       "observed_at": datetime.now(UTC).isoformat(),
                       "worker_process_running": worker is not None and worker.poll() is None,
                       "model_activation": False, "paper_admission": False,
                       "no_automatic_claim_replay": True})

    app.mount("/", StaticFiles(directory=str(static_root), html=True), name="web")
    return app
