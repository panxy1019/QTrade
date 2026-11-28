"""Read-only HTTP/projection checks on builder-produced engineering evidence.

The benchmark/score archives are synthetic format fixtures, not native research
acceptance. Only the actual offline builder and small report reader are exercised.
"""

from __future__ import annotations

import json
import sqlite3
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_library_comparison import (
    add_factor,
    add_failed,
    add_portfolio,
    build,
    fixture,  # noqa: F401
    write,
)

from qtrade.api import library_comparison as api
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import factor_library_evaluation as factors
from qtrade.research import library_comparison as builder
from qtrade.research import library_comparison_view as view
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical

pytestmark = pytest.mark.parametrize("fixture", [(100, 678)], indirect=True)


@pytest.fixture
def prepared(fixture, monkeypatch):  # noqa: F811
    p = fixture
    add_factor(p, "momentum20")["algorithm_id"] = "factor.momentum20"
    add_portfolio(p, "momentum20", driver_label="factor.momentum20")
    add_portfolio(p, "momentum20", segment="test", driver_label="factor.momentum20")
    add_failed(p, "mlp")
    report = build(p)
    index_path = p.tmp / "private-reader-index.json"

    def pin(value):
        # signed uses normal JSON floats; canonical rejects NaN before disk I/O.
        p.output.write_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False).encode())
        index_pin = write(index_path, signed({**AUTHORITY, "schema_version": view.INDEX_SCHEMA,
                                             "reports": [{"path": str(p.output),
                                                          "sha256": file_hash(p.output)}]}))
        return index_pin

    identity = pin(report)
    assert p.output.read_bytes() == canonical(report)

    def forbidden(*args, **kwargs):
        pytest.fail("Heavy archive/research/account operation on read-only GET")

    monkeypatch.setattr(builder, "build_comparison", forbidden)
    monkeypatch.setattr(factors, "read_library_scores", forbidden)
    monkeypatch.setattr(factors, "verify_library_archive", forbidden)
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    return SimpleNamespace(p=p, report=report, index=index_path, identity=identity, pin=pin)


def test_builder_report_float_roundtrip_pins_and_semantic_errors_fail_closed(prepared, monkeypatch):
    case = prepared
    read_paths = []
    original = view.documents._Evidence.raw

    def tracked(evidence, path, maximum):
        read_paths.append(path)
        return original(evidence, path, maximum)

    monkeypatch.setattr(view.documents._Evidence, "raw", tracked)
    result = view.read_view(case.index, case.identity)
    assert result["state"] == "REPORTED" and result["reports"] == [case.report]
    metric = result["reports"][0]["tables"]["valid"][0]["metrics"]["total_return_net"]
    assert type(metric) is float and metric == 0.05
    assert set(read_paths) == {case.index, case.p.output}
    assert str(case.p.tmp) not in json.dumps(result)
    assert view.read_view(case.index, "f" * 64)["state"] == "EVIDENCE_UNAVAILABLE"
    case.p.output.write_bytes(b"{}")
    assert view.read_view(case.index, case.identity)["state"] == "EVIDENCE_UNAVAILABLE"
    for fault in ("counter", "nan", "infinity", "metric_string", "matrix", "algorithm", "seal"):
        body = deepcopy(case.report)
        body.pop("evidence_sha256")
        if fault == "counter":
            body["completion"]["verified_sources"] = 14
        elif fault in {"nan", "infinity", "metric_string"}:
            body["tables"]["valid"][0]["metrics"]["total_return_net"] = {
                "nan": float("nan"), "infinity": float("inf"), "metric_string": "NaN"}[fault]
        elif fault == "matrix":
            body["completion"]["pending_portfolios"] = []
        elif fault == "algorithm":
            body["sources"][0]["algorithm_id"] = "unreviewed_factor"
        changed = signed(body)
        if fault == "seal":
            changed["evidence_sha256"] = "a" * 64
        identity = case.pin(changed)
        assert view.read_view(case.index, identity)["state"] == "EVIDENCE_UNAVAILABLE", fault


def test_get_auth_fixed_pin_no_query_post_405_and_unknown_evidence(prepared, monkeypatch):
    case = prepared
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "comparison-engineering-key" * 3)
    monkeypatch.setenv("QTRADE_RESEARCH_USER", "comparison-reader")
    for name in ("QTRADE_LIBRARY_COMPARISON_INDEX", "QTRADE_LIBRARY_COMPARISON_INDEX_SHA256"):
        monkeypatch.delenv(name, raising=False)
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    route = "/api/research/library-comparisons"
    with TestClient(app, base_url="https://localhost") as client:
        response = client.get(route)
        assert response.status_code == 401 and response.headers["cache-control"] == "no-store"
        client.cookies.set(auth.COOKIE, auth._session("comparison-reader", int(time.time()) + 60))
        assert client.get(route).json()["state"] == "NOT_CONFIGURED"
        monkeypatch.setenv("QTRADE_LIBRARY_COMPARISON_INDEX", str(case.index))
        assert client.get(route).status_code == 503
        monkeypatch.setenv("QTRADE_LIBRARY_COMPARISON_INDEX_SHA256", case.identity)
        response = client.get(route)
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert response.json()["state"] == "REPORTED" and str(case.p.tmp) not in response.text
        assert client.get(route + "?index=/private/other").status_code == 422
        assert client.post(route).status_code == 405
        case.index.write_bytes(b"{}")
        assert client.get(route).json()["state"] == "EVIDENCE_UNAVAILABLE"
