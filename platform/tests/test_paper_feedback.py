"""Read-only feedback over whole original-format receipts, never live accounts."""

# ruff: noqa: F811 -- original owner fixtures are intentionally reused.
from __future__ import annotations

import json
import time
from copy import deepcopy

import pytest
import test_paper_accounts as original
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_paper_accounts import (  # noqa: F401
    base_factor_data,
    factor_data,
    factor_profile,
    long_case,
    pilot_case,
    prepared,
    ridge_case,
    ridge_profile,
    signal_case,
    storage_env,
    strategy_data,
)

from qtrade.api import paper_accounts as api
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import observed_paper_view as old
from qtrade.research import paper_feedback as feedback
from qtrade.research.data_versions import file_hash


@pytest.fixture
def descriptive(prepared):
    """Explicit descriptive document double; not executable candidate authority."""
    p = prepared
    execution = {
        "frequency": "day",
        "deal_price": "open",
        "timing": "PREVIOUS_SIGNAL_NEXT_SESSION_OPEN",
        "buy_cost_bps": "3",
        "sell_cost_bps": "13",
        "min_cost": "5",
        "initial_cash": "1000000",
    }
    definition = signed(
        {
            **AUTHORITY,
            "schema_version": "qtrade.factor-strategy-definition.v1",
            "spec": {
                "factor_ref": p.candidate["base_candidate"]["factor_ref"],
                "segments": {"test": ["2026-09-01", "2026-09-30"]},
            },
            "execution": execution,
            "portfolio": {"topk": 2, "n_drop": 1, "hold_thresh": 1, "risk_degree": "0.8"},
        }
    )
    base = original.factor_view.identified(
        {
            **p.candidate["base_candidate"],
            "research_definition": definition,
            "research_execution_reference": execution,
            "research_reference": {
                "run_id": "original-lowvol-run",
                "files": {"contract.json": "e" * 64},
            },
            "research_data_binding": {"data_version_id": "f" * 64},
            "topk_policy": {"topk": 2, "n_drop": 1, "hold_thresh": 1, "risk_degree": "0.8"},
            "fees": {
                "commission_rate": "0.0003",
                "minimum_commission": "5",
                "sell_tax_rate": "0.001",
            },
        }
    )
    candidate = original.factor_view.identified({**p.candidate, "base_candidate": base})
    original.factor_view.replace(p.path.parent / "candidate.json", candidate)
    profile = {
        **p.profile,
        "candidate_file_sha256": file_hash(p.path.parent / "candidate.json"),
        "candidate_id": candidate["candidate_id"],
        "candidate_sha256": candidate["evidence_sha256"],
    }
    original.factor_view.replace(p.path, profile)
    p.candidate, p.profile, p.sha = candidate, profile, file_hash(p.path)
    return p


def read(p):
    return feedback.read_account("FIXED_FACTOR", p.path, p.sha)


def test_no_sessions_have_null_metrics_and_original_contracts_no_catalog(descriptive, monkeypatch):
    p = descriptive
    before = {path: path.read_bytes() for path in p.path.parent.rglob("*") if path.is_file()}
    with monkeypatch.context() as context:
        original.blocked_read(context)
        result = read(p)
    assert result["state"] == "NO_COMPLETED_SESSIONS"
    assert result["completed_sessions"] == 0 and result["performance"] is None
    assert result["sessions"] == []
    contract = result["contract_comparison"]
    assert contract["source"]["reference_id"] == "original-lowvol-run"
    rows = {r["dimension"]: r for r in contract["rows"]}
    assert rows["EXECUTION_DATES"]["backtest"] is None
    assert rows["REFERENCE_TEST_SEGMENT"]["backtest"] == "2026-09-01 .. 2026-09-30"
    assert "sell_tax_rate=0.001" in rows["FEES"]["forward"]
    assert "buy_cost_bps=3" in rows["FEES"]["backtest"]
    assert contract["performance_ranking_allowed"] is contract["arithmetic_gap_is_alpha"] is False
    assert before == {
        path: path.read_bytes() for path in p.path.parent.rglob("*") if path.is_file()
    }
    assert str(p.path.parent) not in json.dumps(result)


def test_all_receipts_sum_before_detail_truncation_and_drawdown(descriptive, monkeypatch):
    p = descriptive
    original.factor_view.start(p)
    original.factor_view.observation(p, count=51)
    second = original.factor_view.observation(p, "2026-10-30", count=2)
    second["observation"]["observation"].update(
        net_asset_value="9000",
        forward_return=str(original.old.Decimal("9000") / original.old.Decimal("9999.9") - 1),
    )
    second["observation"]["observation"]["blocked"] = {
        original.factor_view.SYMBOLS[2]: "MISSING_MARKET"
    }
    second["observation"] = original.factor_view.seal(second["observation"])
    original.factor_view.replace(p.root / "observations/2026-10-30/operator-report.json", second)
    newest = sorted((p.root / "reports").iterdir())[-1]
    original.reseal(
        newest,
        {
            "detail": {
                "session": "2026-10-30",
                "report_sha256": json.loads(
                    (p.root / "observations/2026-10-30/operator-report.json").read_bytes()
                )["evidence_sha256"],
            }
        },
    )
    with monkeypatch.context() as context:
        original.blocked_read(context)
        result = read(p)
    assert result["state"] == "REPORTED" and result["completed_sessions"] == 2
    metrics = result["performance"]
    assert metrics["total_fees"] == "5.3" and metrics["fill_count"] == 53
    assert metrics["cumulative_return"] == "-0.1" and metrics["max_drawdown"] == "-0.1"
    assert metrics["rejected_order_count"] == 2 and metrics["missing_price_count"] == 1
    assert metrics["sum_daily_turnover"] == "0.2"
    assert metrics["first_session"] == "2026-10-29" and metrics["last_session"] == "2026-10-30"
    assert result["sessions"][0]["fill_count"] == 51


@pytest.mark.parametrize("observed_at", ["2026-10-29T08:00:00+00:00", "2026-10-29T16:00:00+08:00"])
def test_receipt_session_uses_shanghai_conversion_not_added_hours(descriptive, observed_at):
    p = descriptive
    original.factor_view.start(p)
    report = original.factor_view.observation(p)
    report["observation"]["observation"]["observed_at"] = observed_at
    report["observation"] = original.factor_view.seal(report["observation"])
    report = original.factor_view.seal(report)
    original.factor_view.replace(p.root / "observations/2026-10-29/operator-report.json", report)
    original.reseal(
        sorted((p.root / "reports").iterdir())[-1],
        {"detail": {"session": "2026-10-29", "report_sha256": report["evidence_sha256"]}},
    )
    result = read(p)
    assert result["state"] == "REPORTED"
    assert result["completed_sessions"] == 1
    assert result["sessions"][0]["session"] == "2026-10-29"


@pytest.mark.parametrize("fault", ["partial", "failed", "future", "discontinuity", "contract"])
def test_failure_hides_all_cumulative_metrics_no_older_fallback(descriptive, fault):
    p = descriptive
    original.factor_view.start(p)
    original.factor_view.observation(p)
    assert read(p)["performance"] is not None
    if fault == "partial":
        original.factor_view.write(
            p.root / "observations/2026-10-30/intent.json", signed({**AUTHORITY})
        )
    elif fault == "failed":
        original.factor_view.terminal(p, "FAILED_REQUIRES_RECONCILIATION")
    elif fault == "future":
        original.reseal(
            sorted((p.root / "reports").iterdir())[-1], {"at": "2099-01-01T00:00:00+00:00"}
        )
    elif fault == "discontinuity":
        original.factor_view.observation(
            p, "2026-10-30"
        )  # stale repeated daily loss contradicts NAV
    else:
        candidate = deepcopy(p.candidate)
        candidate["base_candidate"]["research_definition"]["execution"]["buy_cost_bps"] = "9"
        original.factor_view.replace(p.path.parent / "candidate.json", candidate)
    result = read(p)
    assert result["state"] == "EVIDENCE_UNAVAILABLE"
    assert (
        result["performance"]
        is result["completed_sessions"]
        is result["contract_comparison"]
        is None
    )
    assert result["sessions"] == [] and result["account_view"]["latest_completed"] is None


@pytest.mark.parametrize("family", ["factor", "ridge"])
def test_actual_owner_export_composition_without_db_or_admission(request, monkeypatch, family):
    p = request.getfixturevalue(family + "_profile")
    owner = original.factor_owner if family == "factor" else original.ridge_owner
    kind = "FIXED_FACTOR" if family == "factor" else "FACTOR_RIDGE"
    if family == "ridge":
        owner.choose_candidate(p, owner.candidates.daily.ROW_CLOCKS)
    monkeypatch.setattr(old, "_clock", lambda: p.clock[0])
    engine = owner.fresh(p)
    try:
        owner.ready(
            p, p.case.version if family == "factor" else p.version, owner.inputs.date(2026, 11, 2)
        )
        engine.cycle()
        with monkeypatch.context() as context:
            original.blocked_read(context)
            waiting = feedback.read_account(kind, p.path, p.sha)
        assert waiting["state"] == "NO_COMPLETED_SESSIONS", waiting
        p.clock[0] = original.factor_owner.fixtures.CLOCK
        owner.eod(p, original.factor_owner.fixtures.DAY)
        engine.cycle()
        before = {path: path.read_bytes() for path in engine.root.rglob("*") if path.is_file()}
        with monkeypatch.context() as context:
            original.blocked_read(context)
            result = feedback.read_account(kind, p.path, p.sha)
        assert result["state"] == "REPORTED", result
        assert result["completed_sessions"] == 1
        assert (
            result["performance"]["net_asset_value"]
            == result["account_view"]["latest_completed"]["net_asset_value"]
        )
        assert before == {
            path: path.read_bytes() for path in engine.root.rglob("*") if path.is_file()
        }
        if family == "ridge":
            assert (
                result["contract_comparison"]["source"]["kind"]
                == "EMBEDDED_SIGNED_PORTFOLIO_CONTRACT"
            )
            assert result["contract_comparison"]["rows"][2]["backtest"] is not None
    finally:
        engine.close("OPERATOR_STOP_OR_PROCESS_EXIT")


def test_feedback_api_is_authenticated_get_only_no_store_and_uses_pinned_index(
    tmp_path, descriptive, monkeypatch
):
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "test-only-session-key" * 3)
    monkeypatch.setenv("QTRADE_RESEARCH_USER", "reader-test")
    monkeypatch.delenv("QTRADE_PAPER_ACCOUNT_INDEX", raising=False)
    monkeypatch.delenv("QTRADE_PAPER_ACCOUNT_INDEX_SHA256", raising=False)
    endpoint = "/api/research/paper-feedback"
    with TestClient(app, base_url="https://localhost") as client:
        assert client.get(endpoint).status_code == 401
        client.cookies.set(auth.COOKIE, auth._session("reader-test", int(time.time()) + 60))
        assert client.get(endpoint).json()["accounts"] == []
        path, identity = original.index(tmp_path, [original.entry(descriptive)])
        monkeypatch.setenv("QTRADE_PAPER_ACCOUNT_INDEX", str(path))
        assert client.get(endpoint).status_code == 503
        monkeypatch.setenv("QTRADE_PAPER_ACCOUNT_INDEX_SHA256", identity)
        response = client.get(endpoint)
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert response.json()["accounts"][0]["feedback"]["completed_sessions"] == 0
        assert str(tmp_path) not in response.text
        assert client.get(endpoint + "?path=/private").status_code == 422
        assert client.post(endpoint).status_code == 405
