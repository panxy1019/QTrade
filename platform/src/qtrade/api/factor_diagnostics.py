"""Authenticated GET-only view of explicitly pinned lowvol diagnostics."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response

from qtrade.api import research_workflow as auth
from qtrade.research.factor_diagnostics_view import read_view

router = APIRouter(prefix="/research")
_NO_STORE = {"Cache-Control": "no-store"}


@router.get("/factor-diagnostics")
def factor_diagnostics(request: Request, response: Response) -> dict[str, Any]:
    response.headers.update(_NO_STORE)
    try:
        auth.actor(request)
    except HTTPException as error:
        raise HTTPException(error.status_code, error.detail,
                            headers={**(error.headers or {}), **_NO_STORE}) from None
    if request.query_params:
        raise HTTPException(422, "FACTOR_DIAGNOSTICS_QUERY_NOT_SUPPORTED", headers=_NO_STORE)
    path = os.environ.get("QTRADE_FACTOR_DIAGNOSTICS_INDEX", "")
    identity = os.environ.get("QTRADE_FACTOR_DIAGNOSTICS_INDEX_SHA256", "")
    if bool(path) != bool(identity):
        raise HTTPException(503, "FACTOR_DIAGNOSTICS_CONFIGURATION_UNAVAILABLE", headers=_NO_STORE)
    return read_view(Path(path) if path else None, identity or None)
