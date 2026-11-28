"""Authenticated GET-only projection of an operator-pinned small study report."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response

from qtrade.api import research_workflow as auth
from qtrade.research.predeclared_studies import read_view

router = APIRouter(prefix="/research")
_NO_STORE = {"Cache-Control": "no-store"}


@router.get("/predeclared-studies")
def predeclared_studies(request: Request, response: Response) -> dict[str, Any]:
    response.headers.update(_NO_STORE)
    try:
        auth.actor(request)
    except HTTPException as error:
        raise HTTPException(
            error.status_code, error.detail, headers={**(error.headers or {}), **_NO_STORE}
        ) from None
    if request.query_params:
        raise HTTPException(422, "PREDECLARED_STUDIES_QUERY_NOT_SUPPORTED", headers=_NO_STORE)
    path = os.environ.get("QTRADE_PREDECLARED_STUDY_INDEX", "")
    identity = os.environ.get("QTRADE_PREDECLARED_STUDY_INDEX_SHA256", "")
    if bool(path) != bool(identity):
        raise HTTPException(503, "PREDECLARED_STUDIES_CONFIGURATION_UNAVAILABLE", headers=_NO_STORE)
    return read_view(Path(path) if path else None, identity or None)
