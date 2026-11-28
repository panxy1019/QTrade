"""Authenticated GET-only multi-account documents; no owner controls."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response

from qtrade.api import research_workflow as auth
from qtrade.research.paper_accounts import read_view
from qtrade.research.paper_feedback import read_view as read_feedback

router = APIRouter(prefix="/research")
_NO_STORE = {"Cache-Control": "no-store"}


@router.get("/paper-accounts")
def paper_accounts(request: Request, response: Response) -> dict[str, Any]:
    response.headers.update(_NO_STORE)
    try:
        auth.actor(request)
    except HTTPException as error:
        raise HTTPException(error.status_code, error.detail,
                            headers={**(error.headers or {}), **_NO_STORE}) from None
    if request.query_params:
        raise HTTPException(422, "PAPER_ACCOUNTS_QUERY_NOT_SUPPORTED", headers=_NO_STORE)
    path = os.environ.get("QTRADE_PAPER_ACCOUNT_INDEX", "")
    identity = os.environ.get("QTRADE_PAPER_ACCOUNT_INDEX_SHA256", "")
    if bool(path) != bool(identity):
        raise HTTPException(503, "PAPER_ACCOUNTS_CONFIGURATION_UNAVAILABLE", headers=_NO_STORE)
    try:
        return read_view(Path(path) if path else None, identity or None)
    except ValueError:
        raise HTTPException(503, "PAPER_ACCOUNTS_CONFIGURATION_UNAVAILABLE",
                            headers=_NO_STORE) from None


@router.get("/paper-feedback")
def paper_feedback(request: Request, response: Response) -> dict[str, Any]:
    """A separate versioned observation contract; never account or research writes."""
    response.headers.update(_NO_STORE)
    try:
        auth.actor(request)
    except HTTPException as error:
        raise HTTPException(error.status_code, error.detail,
                            headers={**(error.headers or {}), **_NO_STORE}) from None
    if request.query_params:
        raise HTTPException(422, "PAPER_FEEDBACK_QUERY_NOT_SUPPORTED", headers=_NO_STORE)
    path = os.environ.get("QTRADE_PAPER_ACCOUNT_INDEX", "")
    identity = os.environ.get("QTRADE_PAPER_ACCOUNT_INDEX_SHA256", "")
    if bool(path) != bool(identity):
        raise HTTPException(503, "PAPER_FEEDBACK_CONFIGURATION_UNAVAILABLE", headers=_NO_STORE)
    try:
        return read_feedback(Path(path) if path else None, identity or None)
    except ValueError:
        raise HTTPException(503, "PAPER_FEEDBACK_CONFIGURATION_UNAVAILABLE",
                            headers=_NO_STORE) from None
