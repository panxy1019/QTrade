"""Protected opt-in native workbench; no Git/publication or production queue."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response

from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research.workbench_jobs import Workbench, _read, load_profile, require
from qtrade.research.workflow import digest

router = APIRouter(prefix="/research/workbench")
_profile_load_lock = Lock()


@lru_cache(maxsize=2)
def _loaded_profile(path: str, profile_sha256: str) -> Workbench:
    service = load_profile(Path(path))
    require(service.profile_sha256 == profile_sha256, "PROFILE_CHANGED_DURING_LOAD")
    return service


def _service() -> tuple[Workbench, str]:
    path = os.environ.get("QTRADE_RESEARCH_WORKBENCH_PROFILE", "")
    secret = os.environ.get("QTRADE_RESEARCH_WORKBENCH_SECRET", "")
    if not path or len(secret) < 32:
        raise HTTPException(503, "独立研究工作台尚未启用")
    try:
        # Polling reads only this small private configuration and runtime bytes.
        # Full READY verification runs on initial admission, each new submission,
        # worker admission and in the unchanged research pipeline itself.
        profile_sha256 = digest(_read(Path(path)))
        with _profile_load_lock:
            service = _loaded_profile(path, profile_sha256)
        service._source()
        return service, secret
    except (ValueError, RuntimeError, OSError, KeyError, TypeError):
        raise HTTPException(503, "操作员研究配置、READY 数据或运行源码校验失败") from None


@router.get("")
def catalog(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    if not os.environ.get("QTRADE_RESEARCH_WORKBENCH_PROFILE"):
        return signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.research-workbench-catalog.v1",
                "enabled": False,
                "reason": "OPERATOR_PROFILE_NOT_CONFIGURED",
            }
        )
    service, _ = _service()
    return signed(service.catalog())


@router.post("/login")
async def login(request: Request, response: Response) -> dict[str, Any]:
    """Same account/session policy without requiring unrelated Git SSH credentials."""
    body = await auth._body(request, 1500)
    # Merely validate the opt-in settings here. Login does not parse expensive
    # READY archives; profile admission/submission performs full validation.
    if (
        not os.environ.get("QTRADE_RESEARCH_WORKBENCH_PROFILE")
        or len(os.environ.get("QTRADE_RESEARCH_WORKBENCH_SECRET", "")) < 32
    ):
        raise HTTPException(503, "独立研究工作台尚未启用")
    if set(body) != {"user", "password"}:
        raise HTTPException(422, "研究登录字段无效")
    user, password = body["user"], body["password"]
    valid = type(password) is str and 16 <= len(password) <= 256
    try:
        algorithm, rounds, salt, expected = os.environ["QTRADE_RESEARCH_PASSWORD_HASH"].split("$")
        if algorithm != "pbkdf2_sha256" or not 100_000 <= int(rounds) <= 500_000:
            raise ValueError("PASSWORD_CONFIGURATION")
        supplied = hashlib.pbkdf2_hmac(
            "sha256", (password if valid else "invalid").encode(), bytes.fromhex(salt), int(rounds)
        ).hex()
        valid = (
            valid
            and hmac.compare_digest(supplied, expected)
            and (user == os.environ.get("QTRADE_RESEARCH_USER", ""))
        )
    except (ValueError, KeyError):
        raise HTTPException(503, "研究登录配置无效") from None
    if not valid:
        raise HTTPException(401, "研究账户或密码错误")
    response.set_cookie(
        auth.COOKIE,
        auth._session(user, int(time.time()) + 8 * 3600),
        max_age=8 * 3600,
        secure=True,
        httponly=True,
        samesite="strict",
        path="/",
    )
    response.headers["Cache-Control"] = "no-store"
    return {"authenticated": True, "user": user, "scope": "RESEARCH_JOBS_ONLY"}


@router.post("/jobs", status_code=202)
async def submit(request: Request, response: Response) -> dict[str, Any]:
    user = auth.actor(request)
    body = await auth._body(request)
    response.headers["Cache-Control"] = "no-store"
    service, secret = _service()
    try:
        return signed(service.submit(body, actor=user, secret=secret))
    except ValueError as error:
        if str(error) in {"WORKBENCH_STALE_CATALOG", "WORKBENCH_IDEMPOTENCY_CONFLICT"}:
            raise HTTPException(409, "目录已变化或任务 ID 已绑定其他选择") from None
        raise HTTPException(422, "数据、因子、模型、日期或任务 ID 与批准配置不匹配") from None
    except (KeyError, TypeError):
        raise HTTPException(422, "研究选择字段无效") from None
    except OSError:
        raise HTTPException(503, "研究任务存储不可用；保留原任务，请核验后重试同一 ID") from None


@router.get("/jobs")
def jobs(request: Request, response: Response) -> dict[str, Any]:
    auth.actor(request)
    response.headers["Cache-Control"] = "no-store"
    service, secret = _service()
    try:
        return signed({**AUTHORITY, "jobs": service.jobs(secret=secret)})
    except (ValueError, KeyError, TypeError, OSError):
        raise HTTPException(503, "研究任务证据校验失败") from None


@router.get("/jobs/{job_id}")
def job(job_id: str, request: Request, response: Response) -> dict[str, Any]:
    auth.actor(request)
    response.headers["Cache-Control"] = "no-store"
    service, secret = _service()
    try:
        return signed(service.job(job_id, secret=secret))
    except (ValueError, KeyError, TypeError, OSError):
        raise HTTPException(404, "任务不存在或证据不可核验") from None


@router.get("/jobs/{job_id}/result")
def result(job_id: str, request: Request, response: Response) -> dict[str, Any]:
    auth.actor(request)
    response.headers["Cache-Control"] = "no-store"
    service, secret = _service()
    try:
        return signed(service.result(job_id, secret=secret))
    except ValueError as error:
        if str(error) == "WORKBENCH_RESULT_NOT_COMPLETE":
            raise HTTPException(409, "任务尚无已核验的完成结果，请读取任务状态") from None
        raise HTTPException(503, "研究结果证据校验失败") from None
    except (KeyError, TypeError, OSError):
        raise HTTPException(503, "研究结果不可核验") from None
