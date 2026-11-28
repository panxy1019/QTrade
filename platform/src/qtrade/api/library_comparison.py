"""Authenticated GET-only comparison snapshot reader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response

from qtrade.api import research_workflow as auth
from qtrade.research.library_comparison_view import read_view

router = APIRouter(prefix="/research")
NO_STORE = {"Cache-Control": "no-store"}


@router.get("/library-comparisons")
def comparisons(request: Request, response: Response) -> dict[str, Any]:
    response.headers.update(NO_STORE)
    try:
        auth.actor(request)
    except HTTPException as error:
        raise HTTPException(error.status_code, error.detail, headers=NO_STORE) from None
    if request.query_params:
        raise HTTPException(422, "LIBRARY_COMPARISON_QUERY_NOT_SUPPORTED", headers=NO_STORE)
    path = os.environ.get("QTRADE_LIBRARY_COMPARISON_INDEX", "")
    identity = os.environ.get("QTRADE_LIBRARY_COMPARISON_INDEX_SHA256", "")
    if bool(path) != bool(identity):
        raise HTTPException(503, "LIBRARY_COMPARISON_CONFIGURATION_UNAVAILABLE", headers=NO_STORE)
    return read_view(Path(path) if path else None, identity or None)
