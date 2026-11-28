from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from test_qlib_workflow import client as client

from qtrade.api import research_platform as api
from qtrade.api import research_workflow as workflow
from qtrade.monitoring.data_freshness import signed


@pytest.fixture
def platform_client(client, monkeypatch):
    http, password = client
    http.app.include_router(api.router)
    source = json.loads(Path("tests/fixtures/factor_strategy_register_v1.json").read_bytes())
    reads: list[tuple[str, dict]] = []

    def read_public(path, **kwargs):
        reads.append((path, kwargs))
        if path == "factor-catalog.json":
            return source["catalog"]
        raise OSError("test-only-unavailable-workflow")

    def no_queue():
        pytest.fail("A plan preview must not access the execution queue")

    monkeypatch.setattr(workflow, "read_public", read_public)
    monkeypatch.setattr(workflow.GitQueue, "from_environment", no_queue)
    return http, password, source, reads


def login(value):
    http, password, *_ = value
    assert http.post("/research/login", json={
        "user": "research-test", "password": password,
    }).status_code == 200
    return http


def preview_body(http):
    catalog = http.get("/research/platform").json()["catalog"]
    return {"catalog_sha256": catalog["catalog_sha256"], "spec": catalog["plan_defaults"][0]}


def test_catalog_reuses_bounded_factor_source_without_requiring_workflow(platform_client):
    http, _, _, reads = platform_client
    result = http.get("/research/platform")
    assert result.status_code == 200, result.text
    assert result.headers["cache-control"] == "no-store"
    value = result.json()
    assert value["schema_version"] == "qtrade.research-platform.v1"
    assert value["live_trading_enabled"] is False
    assert value["external_order_transmission"] is False
    assert value == signed({k: v for k, v in value.items() if k != "evidence_sha256"})
    assert value["catalog"]["plan_defaults"]
    assert ("factor-catalog.json", {"maximum": 1_000_000}) in reads


def test_preview_auth_origin_bounds_and_immutable_plan(platform_client):
    http, *_ = platform_client
    body = preview_body(http)
    assert http.post("/research/platform/plan-preview", json=body).status_code == 401
    login(platform_client)
    assert http.post("/research/platform/plan-preview", json=body, headers={
        "origin": "https://untrusted.invalid",
    }).status_code == 403
    assert http.post("/research/platform/plan-preview", json={
        **body, "padding": "x" * 17000,
    }).status_code == 413
    assert http.post("/research/platform/plan-preview", json={
        **body, "actor": "forged",
    }).status_code == 422
    first = http.post("/research/platform/plan-preview", json=body)
    assert first.status_code == 200, first.text
    assert first.headers["cache-control"] == "no-store"
    value = first.json()
    assert value["schema_version"] == "qtrade.research-platform-plan-preview.v1"
    assert value["catalog_sha256"] == body["catalog_sha256"]
    assert value["live_trading_enabled"] is False
    assert value["external_order_transmission"] is False
    second = http.post("/research/platform/plan-preview", json=body)
    assert second.status_code == 200 and second.json() == value


def test_preview_rejects_changed_catalog_and_unbound_spec(platform_client):
    http = login(platform_client)
    body = preview_body(http)
    assert http.post("/research/platform/plan-preview", json={
        **body, "catalog_sha256": "0" * 64,
    }).status_code == 409
    invalid = deepcopy(body)
    invalid["spec"]["command"] = "forbidden"
    result = http.post("/research/platform/plan-preview", json=invalid)
    assert result.status_code == 422
    assert "command" not in result.text


def test_heartbeat_does_not_invalidate_a_frozen_plan(platform_client):
    http = login(platform_client)
    body = preview_body(http)
    source = platform_client[2]
    source["catalog"]["worker"]["heartbeat_at"] = "2026-10-29T01:00:00+00:00"
    source["catalog"] = signed({
        k: v for k, v in source["catalog"].items() if k != "evidence_sha256"
    })
    assert http.post("/research/platform/plan-preview", json=body).status_code == 200


def test_unavailable_publications_still_expose_component_capabilities(platform_client, monkeypatch):
    http, *_ = platform_client

    def unavailable(*args, **kwargs):
        raise OSError("test-only-no-publication")

    monkeypatch.setattr(workflow, "read_public", unavailable)
    response = http.get("/research/platform")
    assert response.status_code == 200, response.text
    assert response.json()["catalog"]["plan_defaults"] == []
