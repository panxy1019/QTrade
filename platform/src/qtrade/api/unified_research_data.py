"""Read-only HTTP projection of accepted unified research data."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Response

from qtrade.research import unified_research_data as data


def create_unified_research_data_router(data_root: Path) -> APIRouter:
    router = APIRouter(prefix="/research/data")

    def run(
        response: Response, action: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            return action(data.accepted_current(data_root))
        except (ValueError, OSError, KeyError, TypeError, ImportError) as error:
            code = str(error)
            if code in {
                "UNIFIED_RESEARCH_DATA_INSTRUMENT_INVALID",
                "UNIFIED_RESEARCH_DATA_INSTRUMENT_OUTSIDE_UNIVERSE",
                "UNIFIED_RESEARCH_DATA_ADJUST_INVALID",
                "UNIFIED_RESEARCH_DATA_DATE_INVALID",
                "UNIFIED_RESEARCH_DATA_DATE_RANGE_INVALID",
            }:
                raise HTTPException(status_code=400, detail=code) from error
            raise HTTPException(status_code=503, detail="ACCEPTED_DATA_UNAVAILABLE") from error

    @router.get("/summary")
    def summary(response: Response) -> dict[str, Any]:
        return run(response, data.summary)

    @router.get("/quality")
    def quality(response: Response) -> dict[str, Any]:
        return run(response, data.quality)

    @router.get("/securities")
    def securities(
        response: Response,
        query: str = Query("", max_length=80),
        offset: int = Query(0, ge=0),
        limit: int = Query(20, ge=1, le=100),
    ) -> dict[str, Any]:
        return run(response, lambda value: data.securities(value, query, offset, limit))

    @router.get("/bars")
    def bars(
        response: Response,
        instrument: str = Query(..., max_length=16),
        adjust: str = Query("raw"),
        start: str | None = None,
        end: str | None = None,
        limit: int = Query(250, ge=1, le=2000),
    ) -> dict[str, Any]:
        return run(response, lambda value: data.bars(value, instrument, adjust, start, end, limit))

    return router
