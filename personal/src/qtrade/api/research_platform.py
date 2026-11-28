"""Research component discovery and immutable plan previews over existing sources."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response

from qtrade.api import research_workflow
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research.experiment_plan import freeze_experiment_plan
from qtrade.research.platform_catalog import build_platform_catalog
from qtrade.research.platform_experiments import UnapprovedArchive, platform_experiments

router = APIRouter(prefix="/research/platform")


def _catalog() -> dict[str, Any]:
    # Reuse the bounded, integrity-checked sources used by the existing forms.
    # Availability of a publication is separate from the worker's submission gate.
    workflow = research_workflow.catalog(Response())
    try:
        factors = research_workflow._factor_catalog()
    except HTTPException:
        factors = None
    try:
        return build_platform_catalog(factor_catalog=factors, workflow_catalog=workflow)
    except (ValueError, KeyError, TypeError):
        raise HTTPException(503, "研究组件目录校验失败，请等待有效目录") from None


@router.get("")
def platform(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return signed({
        **AUTHORITY,
        "schema_version": "qtrade.research-platform.v1",
        "catalog": _catalog(),
    })


@router.post("/plan-preview")
async def plan_preview(request: Request, response: Response) -> dict[str, Any]:
    research_workflow.actor(request)
    response.headers["Cache-Control"] = "no-store"
    body = await research_workflow._body(request)
    if set(body) != {"catalog_sha256", "spec"}:
        raise HTTPException(422, "实验计划需要目录指纹和完整规格")
    catalog = _catalog()
    if body["catalog_sha256"] != catalog["catalog_sha256"]:
        raise HTTPException(409, "研究目录已变化，请重新载入并预览")
    try:
        plan = freeze_experiment_plan(body["spec"], catalog)
    except (ValueError, KeyError, TypeError):
        raise HTTPException(422, "实验计划与数据、组件或执行合同不匹配") from None
    return signed({
        **AUTHORITY,
        "schema_version": "qtrade.research-platform-plan-preview.v1",
        "catalog_sha256": catalog["catalog_sha256"],
        "plan": plan,
    })


@router.get("/experiments")
def experiments(response: Response, archive_id: str | None = Query(
    default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$"
)) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    try:
        return platform_experiments(archive_id)
    except UnapprovedArchive:
        raise HTTPException(404, "研究归档未获批准或不在当前索引中") from None
