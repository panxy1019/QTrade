"""Protected independent general research API; no model/account action routes."""

from __future__ import annotations

import hashlib
import hmac
import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from qtrade.api import general_research_archive as archive
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.monitoring.data_freshness import signed as sign_document
from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_comparison import display_numbers
from qtrade.research.general_research_jobs import (
    GeneralResearch,
    configured_analysis_root,
    load_profile,
    read_json,
    safe_error,
)
from qtrade.research.workflow import digest

router = APIRouter(prefix="/research/general")


def signed(value: dict[str, Any]) -> dict[str, Any]:
    return sign_document(dict(display_numbers(value)))


def _archive_job(value: dict[str, Any], profile: str) -> dict[str, Any]:
    """Add current-service delivery scope; preserve every original queue fact."""
    if value["profile_sha256"] != profile:
        raise ValueError("ARCHIVE_JOB_PROFILE_MISMATCH")
    return {**value, "archive_context": {"read_only": True,
        "eligible_for_current_worker": False, "source_profile_sha256": profile}}


def _archived_jobs() -> list[dict[str, Any]]:
    profiles = set()
    for context in archive.contexts():
        path = Path(context["profile_path"])
        profile = digest(read_json(path))
        if file_hash(path) != context["profile_sha256"]:
            raise ValueError("ARCHIVE_PROFILE_PIN")
        profiles.add(profile)
    rows = archive.read("jobs")
    if not isinstance(rows, list) or len({row["job_id"] for row in rows}) != len(rows):
        raise ValueError("ARCHIVE_JOBS")
    result = []
    for row in rows:
        if row["profile_sha256"] not in profiles:
            raise ValueError("ARCHIVE_JOB_PROFILE_MISMATCH")
        result.append(_archive_job(row, row["profile_sha256"]))
    return result


@lru_cache(maxsize=2)
def _loaded(path: str, expected: str) -> GeneralResearch:
    service = load_profile(Path(path))
    if service.profile_sha256 != expected:
        raise ValueError("GENERAL_RESEARCH_PROFILE_CHANGED")
    return service


def service() -> tuple[GeneralResearch, str]:
    path = os.environ.get("QTRADE_GENERAL_RESEARCH_PROFILE", "")
    secret = os.environ.get("QTRADE_GENERAL_RESEARCH_SECRET", "")
    if not path or len(secret) < 32:
        raise HTTPException(503, "通用研究任务入口尚未启用")
    try:
        result = _loaded(path, digest(read_json(Path(path))))
        result.source()
        configured_analysis_root(result)
        return result, secret
    except (ValueError, OSError, KeyError, TypeError):
        raise HTTPException(503, "通用研究配置或执行源码不可核验") from None


@router.get("")
def catalog(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    if not os.environ.get("QTRADE_GENERAL_RESEARCH_PROFILE"):
        return signed({**AUTHORITY, "schema_version": "qtrade.general-research-catalog.v1",
                       "enabled": False, "reason": "OPERATOR_PROFILE_NOT_CONFIGURED"})
    instance, _ = service()
    try:
        return signed(instance.catalog())
    except (ValueError, OSError, KeyError, TypeError, ImportError):
        raise HTTPException(503, "通用研究目录不可核验") from None


@router.post("/login")
async def login(request: Request, response: Response) -> dict[str, Any]:
    body = await auth._body(request, 1500)
    service()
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
            int(rounds),
        ).hex()
    except (ValueError, KeyError):
        raise HTTPException(503, "研究登录配置无效") from None
    if not (valid and hmac.compare_digest(supplied, expected)
            and user == os.environ.get("QTRADE_RESEARCH_USER")):
        raise HTTPException(401, "研究账户或密码错误")
    response.set_cookie(auth.cookie_name(), auth._session(user, int(time.time()) + 8 * 3600),
                        max_age=8 * 3600, secure=True, httponly=True, samesite="strict", path="/")
    response.headers["Cache-Control"] = "no-store"
    return {"authenticated": True, "user": user, "scope": "ISOLATED_GENERAL_RESEARCH"}


@router.post("/jobs", status_code=202)
async def submit(request: Request, response: Response) -> dict[str, Any]:
    actor = auth.actor(request)
    body = await auth._body(request)
    response.headers["Cache-Control"] = "no-store"
    instance, secret = service()
    try:
        value = await run_in_threadpool(instance.submit, body, actor=actor, secret=secret)
        return signed(value)
    except ValueError as error:
        code = safe_error(error)
        status = 409 if code in {
            "GENERAL_RESEARCH_STALE_CATALOG", "GENERAL_RESEARCH_IDEMPOTENCY_CONFLICT",
            "GENERAL_RESEARCH_SUBMISSION_CONCURRENT_RETRY_SAME_ID",
        } else 422
        raise HTTPException(status, {
            "message": "研究选择未通过验收；未启动实验", "code": code,
        }) from None
    except (KeyError, TypeError):
        raise HTTPException(422, "研究选择字段无效") from None
    except OSError:
        raise HTTPException(503, "任务存储不可用；保留同一任务ID，核验后再提交") from None


@router.get("/jobs")
def jobs(request: Request, response: Response) -> dict[str, Any]:
    auth.actor(request)
    response.headers["Cache-Control"] = "no-store"
    instance, secret = service()
    try:
        rows = instance.jobs(secret=secret)
        if archive.configured():
            old = _archived_jobs()
            if (not isinstance(old, list)
                    or len({row["job_id"] for row in rows + old}) != len(rows + old)):
                raise ValueError("ARCHIVE_JOB_COLLISION")
            rows = sorted(rows + old, key=lambda row: row["submitted_at"], reverse=True)
        return signed({**AUTHORITY, "jobs": [signed(row) for row in rows]})
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        raise HTTPException(503, "任务证据不可核验") from None


@router.get("/jobs/{identity}")
def job(identity: str, request: Request, response: Response) -> dict[str, Any]:
    auth.actor(request)
    response.headers["Cache-Control"] = "no-store"
    instance, secret = service()
    try:
        if archive.configured():
            rows = instance.jobs(secret=secret)
            old = _archived_jobs()
            current_ids = {row["job_id"] for row in rows}
            old_profiles = {row["job_id"]: row["profile_sha256"] for row in old}
            old_ids = set(old_profiles)
            if current_ids & old_ids:
                raise ValueError("ARCHIVE_JOB_COLLISION")
            if identity in old_ids:
                return signed(_archive_job(archive.read("job", identity), old_profiles[identity]))
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        raise HTTPException(503, "历史任务证据不可核验；请操作员检查原归档") from None
    try:
        return signed(instance.job(identity, secret=secret))
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        raise HTTPException(404, "任务不存在或证据不可核验") from None


@router.get("/comparison")
def comparison(request: Request, response: Response) -> dict[str, Any]:
    auth.actor(request)
    response.headers["Cache-Control"] = "no-store"
    instance, secret = service()
    try:
        value = instance.comparison(secret=secret)
        if archive.configured():
            current_ids = {row["job_id"] for row in instance.jobs(secret=secret)}
            old_profiles = {row["job_id"]: row["profile_sha256"] for row in _archived_jobs()}
            old_ids = set(old_profiles)
            if current_ids & old_ids:
                raise ValueError("ARCHIVE_JOB_COLLISION")
            old = archive.read("comparison")
            groups = {row["group_id"]: row for row in value["groups"]}
            for group in old["groups"]:
                existing = groups.get(group["group_id"])
                if existing is None:
                    value["groups"].append(group)
                    groups[group["group_id"]] = group
                elif existing["contract"] == group["contract"]:
                    existing["rows"].extend(group["rows"])
                else:
                    raise ValueError("ARCHIVE_COMPARISON_COLLISION")
            value["excluded"].extend({**row, "archive_context": {
                "read_only": True, "eligible_for_current_worker": False,
                "source_profile_sha256": old_profiles[row["job_id"]],
            }} for row in old["excluded"])
        return signed(value)
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        raise HTTPException(503, "实验比较证据不可核验") from None


@router.get("/archive/models")
def archive_models(request: Request, response: Response) -> dict[str, Any]:
    auth.actor(request)
    response.headers["Cache-Control"] = "no-store"
    try:
        if not archive.configured():
            raise ValueError("ARCHIVE_NOT_CONFIGURED")
        return signed({**AUTHORITY, **archive.read("models")})
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        raise HTTPException(503, "历史模型证据不可核验；请操作员检查原归档") from None


@router.get("/jobs/{identity}/result")
def result(identity: str, request: Request, response: Response) -> dict[str, Any]:
    auth.actor(request)
    response.headers["Cache-Control"] = "no-store"
    instance, secret = service()
    try:
        if archive.configured():
            current_ids = {row["job_id"] for row in instance.jobs(secret=secret)}
            old_ids = {row["job_id"] for row in archive.read("jobs")}
            if current_ids & old_ids:
                raise ValueError("ARCHIVE_JOB_COLLISION")
            if identity in old_ids:
                return signed(archive.read("result", identity))
        checked = instance.result(identity, secret=secret)
        from qtrade.research.general_research_analysis import read_job_analysis

        protected = getattr(request.app.state, "general_research_protected_roots", ())
        root = configured_analysis_root(instance, protected_roots=protected)
        return signed({**checked, "analysis": read_job_analysis(
            instance, checked, root, secret=secret)})
    except ValueError as error:
        if str(error) == "GENERAL_RESEARCH_RESULT_NOT_COMPLETE":
            raise HTTPException(409, "任务尚无已核验完成结果；请查看真实状态与失败诊断") from None
        raise HTTPException(503, "完成结果证据不可核验") from None
    except (OSError, KeyError, TypeError, subprocess.SubprocessError):
        raise HTTPException(503, "完成结果不可核验") from None


@router.get("/jobs/{identity}/curve")
def curve(identity: str, segment: str, policy: str, request: Request,
          response: Response) -> dict[str, Any]:
    auth.actor(request)
    response.headers["Cache-Control"] = "no-store"
    instance, secret = service()
    try:
        if archive.configured():
            current_ids = {row["job_id"] for row in instance.jobs(secret=secret)}
            old_ids = {row["job_id"] for row in archive.read("jobs")}
            if current_ids & old_ids:
                raise ValueError("ARCHIVE_JOB_COLLISION")
            if identity in old_ids:
                return signed(archive.read("curve", identity, segment, policy))
        from scripts.general_research_curve import project

        checked = instance.result(identity, secret=secret)
        return signed(project(instance, checked, segment, policy))
    except ValueError as error:
        if str(error) == "GENERAL_RESEARCH_RESULT_NOT_COMPLETE":
            raise HTTPException(409, "任务尚无已核验完成结果") from None
        raise HTTPException(503, "净值时序证据不可核验；请核对任务和组合选择") from None
    except (OSError, KeyError, TypeError, subprocess.SubprocessError):
        raise HTTPException(503, "净值时序证据不可核验") from None
