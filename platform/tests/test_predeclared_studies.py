"""Small pinned report projection; result numbers here are labelled synthetic."""

from __future__ import annotations

import json
import sqlite3
import time
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from qtrade.api import predeclared_studies as api
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import observed_paper_view as documents
from qtrade.research import predeclared_studies as studies
from qtrade.research.workflow import canonical


def seal(value):
    return signed({key: item for key, item in value.items() if key != "evidence_sha256"})


def synthetic_report():
    return signed(
        {
            **AUTHORITY,
            "schema_version": studies.REPORT_SCHEMA,
            "collected_at": "2026-10-30T01:00:00+08:00",
            "source": {
                "revision": "a" * 40,
                "pins": [
                    {"role": role, "identity": role + "-synthetic-label", "sha256": identity}
                    for role, identity in studies.REQUIRED_PINS.items()
                ],
            },
            "costs": [
                {
                    "case_id": case,
                    "fees": {"buy_bps": buy, "sell_bps": sell, "min_cost": minimum},
                    "state": "ACCEPTED",
                    "run_id": "synthetic-cost-" + case,
                    "manifest_sha256": "b" * 64,
                    "net_group_id": "net-" + str(index) * 64,
                    "metrics": {
                        "total_return_net": "-0.03",
                        "max_drawdown": "-0.08",
                        "mean_daily_turnover": "0.1",
                        "total_fees": str(index * 100),
                    },
                    "executed_sessions": 193,
                    "failure_reason": None,
                    "performance_rank": None,
                }
                for index, (case, buy, sell, minimum) in enumerate(studies.FEES)
            ],
            "alpha": {
                "recipe_id": studies.RECIPE,
                "model_id": "synthetic-new-alpha-model",
                "specification_sha256": "c" * 64,
                "manifest_sha256": "d" * 64,
                "train_fit_rows": 3100,
                "train_prediction_unique": 1,
                "learned_label_std": "0.999",
                "valid_prediction_unique": 1,
                "valid_ic": None,
                "valid_rank_ic": None,
                "valid_portfolio": {
                    "total_return_net": "-0.02",
                    "max_drawdown": "-0.05",
                    "mean_daily_turnover": "0.04",
                    "total_fees": "1000",
                },
                "valid_sessions": 16,
                "restore_valid_max_diff": "0",
                "restore_test_max_diff": "0",
                "test_used_for_selection": False,
                "constant_prediction": True,
            },
            "limitations": sorted(studies.REQUIRED_LIMITATIONS),
        }
    )


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "_clock", lambda: datetime(2026, 10, 30, tzinfo=UTC))
    report_path, index_path = tmp_path / "private-report.json", tmp_path / "private-index.json"
    report_path.write_bytes(canonical(synthetic_report()))
    index = signed(
        {
            **AUTHORITY,
            "schema_version": studies.INDEX_SCHEMA,
            "report_path": str(report_path),
            "report_sha256": sha256(report_path.read_bytes()).hexdigest(),
        }
    )
    index_path.write_bytes(canonical(index))
    return index_path, sha256(index_path.read_bytes()).hexdigest(), report_path


def test_pinned_exact_small_report_no_db_or_extra_files(pinned, monkeypatch):
    path, identity, report = pinned
    before = {item: item.read_bytes() for item in path.parent.iterdir() if item.is_file()}

    def forbidden(*args, **kwargs):
        pytest.fail("study read-only view attempted database access")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    result = studies.read_view(path, identity)
    assert result["state"] == "REPORTED"
    assert result["report"] == json.loads(report.read_bytes())
    assert result["report"]["alpha"]["valid_ic"] is None
    assert all(row["performance_rank"] is None for row in result["report"]["costs"])
    assert path.parent.as_posix() not in json.dumps(result)
    assert str(path.parent) not in json.dumps(result)
    assert before == {item: item.read_bytes() for item in path.parent.iterdir() if item.is_file()}
    assert result == seal(result)


def test_no_configuration_and_unknown_alpha_do_not_become_zeros(pinned):
    assert studies.read_view()["state"] == "NOT_CONFIGURED"
    assert studies.read_view()["report"] is None
    value = synthetic_report()
    value["alpha"] = None
    assert studies.validate_report(seal(value))["alpha"] is None
    for state in ("PENDING", "FAILED"):
        value["costs"][2].update(
            state=state,
            metrics={key: None for key in studies.METRICS},
            executed_sessions=None,
            failure_reason="ARCHIVE_REJECTED" if state == "FAILED" else None,
        )
        checked = studies.validate_report(seal(value))
        assert checked["costs"][2]["metrics"]["total_return_net"] is None


@pytest.mark.parametrize(
    "fault",
    [
        "physical-index",
        "physical-report",
        "future",
        "cost-order",
        "fees",
        "shared-net-group",
        "rank",
        "failed-metrics",
        "pin",
        "source-path",
        "bool-row-count",
        "constant-ic",
        "constant-unique",
        "test-selection",
        "unknown-field",
        "duplicate-json",
        "oversize",
        "missing-report",
        "unlimited-file",
        "unlisted-limit",
    ],
)
def test_failed_read_hides_entire_report_without_previous_success(pinned, fault):
    path, identity, report_path = pinned
    assert studies.read_view(path, identity)["state"] == "REPORTED"
    value = deepcopy(synthetic_report())
    if fault == "physical-index":
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "physical-report":
        report_path.write_bytes(report_path.read_bytes() + b" ")
    elif fault == "future":
        value["collected_at"] = "2099-01-01T00:00:00Z"
    elif fault == "cost-order":
        value["costs"].reverse()
    elif fault == "fees":
        value["costs"][0]["fees"]["buy_bps"] = "8"
    elif fault == "shared-net-group":
        value["costs"][1]["net_group_id"] = value["costs"][0]["net_group_id"]
    elif fault == "rank":
        value["costs"][0]["performance_rank"] = 1
    elif fault == "failed-metrics":
        value["costs"][0]["state"] = "FAILED"
    elif fault == "pin":
        value["source"]["pins"][0]["sha256"] = "0" * 64
    elif fault == "source-path":
        value["source"]["pins"][0]["identity"] = "/private/archive"
    elif fault == "bool-row-count":
        value["alpha"]["train_fit_rows"] = True
    elif fault == "constant-ic":
        value["alpha"]["valid_ic"] = "0"
    elif fault == "constant-unique":
        value["alpha"]["train_prediction_unique"] = 2
    elif fault == "test-selection":
        value["alpha"]["test_used_for_selection"] = True
    elif fault == "unknown-field":
        value["private_path"] = "/private/archive"
    elif fault == "duplicate-json":
        report_path.write_bytes(b'{"alpha":null,"alpha":null}')
    elif fault == "oversize":
        report_path.write_bytes(b" " * (studies.REPORT_LIMIT + 1))
    elif fault == "missing-report":
        report_path.unlink()
    elif fault == "unlimited-file":
        value["alpha"]["valid_portfolio"]["total_fees"] = "1" * 201
    else:
        value["limitations"].pop()
    if fault not in {
        "physical-index",
        "physical-report",
        "duplicate-json",
        "oversize",
        "missing-report",
    }:
        report_path.write_bytes(canonical(seal(value)))
        index = json.loads(path.read_bytes())
        index["report_sha256"] = sha256(report_path.read_bytes()).hexdigest()
        path.write_bytes(canonical(seal(index)))
        identity = sha256(path.read_bytes()).hexdigest()
    result = studies.read_view(path, identity)
    assert result["state"] == "EVIDENCE_UNAVAILABLE" and result["report"] is None
    assert str(path.parent) not in json.dumps(result)


def test_fixed_get_api_auth_no_store_query_refusal(pinned, monkeypatch):
    path, identity, _report = pinned
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "test-only-key" * 5)
    monkeypatch.setenv("QTRADE_RESEARCH_USER", "study-reader")
    monkeypatch.delenv("QTRADE_PREDECLARED_STUDY_INDEX", raising=False)
    monkeypatch.delenv("QTRADE_PREDECLARED_STUDY_INDEX_SHA256", raising=False)
    endpoint = "/api/research/predeclared-studies"
    with TestClient(app, base_url="https://localhost") as client:
        reply = client.get(endpoint)
        assert reply.status_code == 401 and reply.headers["cache-control"] == "no-store"
        client.cookies.set(auth.COOKIE, auth._session("study-reader", int(time.time()) + 60))
        assert client.get(endpoint).json()["state"] == "NOT_CONFIGURED"
        monkeypatch.setenv("QTRADE_PREDECLARED_STUDY_INDEX", str(path))
        assert client.get(endpoint).status_code == 503
        monkeypatch.setenv("QTRADE_PREDECLARED_STUDY_INDEX_SHA256", identity)
        reply = client.get(endpoint)
        assert reply.status_code == 200 and reply.headers["cache-control"] == "no-store"
        assert reply.json()["state"] == "REPORTED" and str(path.parent) not in reply.text
        assert client.get(endpoint + "?report_path=/private").status_code == 422
        assert client.post(endpoint).status_code == 405
