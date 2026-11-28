"""Multi-account reader over both original owners' synthetic complete exports.

Existing fixtures use real frozen candidates, raw readers, signed READY events,
and durable Paper accounting; upstream HTTP/model fit remain labelled doubles.
Reading the resulting evidence is forbidden from opening any database or Book.
"""

# ruff: noqa: F811 -- imported pytest fixtures intentionally match injected names.
from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import UTC, datetime

import pytest
import test_observed_candidate_owner as factor_owner
import test_observed_paper_view as factor_view
import test_ridge_candidate_owner as ridge_owner
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_observed_candidate_owner import profile as factor_profile  # noqa: F401
from test_observed_paper_view import prepared  # noqa: F401
from test_pilot_candidate_observe import case as pilot_case  # noqa: F401
from test_ridge_candidate import (  # noqa: F401
    base_factor_data,
    factor_data,
    long_case,
    signal_case,
    strategy_data,
)
from test_ridge_candidate import case as ridge_case  # noqa: F401
from test_ridge_candidate_owner import profile as ridge_profile  # noqa: F401
from test_unified_store import store as storage_env  # noqa: F401

from qtrade.api import paper_accounts as api
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import execution_context
from qtrade.research import observed_paper_view as old
from qtrade.research import paper_accounts as view
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical


@pytest.fixture(autouse=True)
def historical_research_clock(monkeypatch):
    """Synthetic research precedes the fixture's fixed November 2/3 PAPER events."""
    import test_factor_long_backtest as long_fixture
    import test_pilot_candidate_observe as pilot_fixture
    import test_signal_portfolio as signal_fixture
    import test_step2_factor_contract_independent as factor_fixture

    from qtrade.research import (
        data_versions,
        factor_evaluation,
        factor_long_backtest,
        library_models,
        signal_portfolio,
        strategy_contract,
    )

    class HistoricalClock(datetime):
        @classmethod
        def now(cls, tz=None):
            value = datetime(2026, 11, 1, 12, tzinfo=UTC)
            return value if tz is None else value.astimezone(tz)

    for module in (long_fixture, pilot_fixture, signal_fixture, factor_fixture, data_versions,
                   factor_evaluation, factor_long_backtest, library_models, signal_portfolio,
                   strategy_contract):
        monkeypatch.setattr(module, "datetime", HistoricalClock)


def index(tmp_path, rows):
    path = tmp_path / "private-account-index.json"
    path.write_bytes(canonical(signed({**AUTHORITY, "schema_version": view.INDEX_SCHEMA,
                                     "accounts": rows})))
    return path, file_hash(path)


def entry(profile, name="lowvol", kind="FIXED_FACTOR"):
    return {"id": name, "label": "低波账户" if kind == "FIXED_FACTOR" else "Ridge 账户",
            "kind": kind, "profile_path": str(profile.path), "profile_sha256": profile.sha}


def reseal(path, changes):
    value = json.loads(path.read_bytes()) | changes
    value.pop("evidence_sha256", None)
    path.write_bytes(canonical(signed(value)))


def blocked_read(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("read-only view invoked execution, context capture or database access")
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setattr(factor_owner.candidates, "validate_candidate", forbidden)
    monkeypatch.setattr(ridge_owner.candidates, "validate_candidate", forbidden)
    monkeypatch.setattr(execution_context, "capture", forbidden)


@pytest.mark.parametrize("family", ["factor", "ridge"])
def test_original_owners_full_reports_read_only_and_new_seals(request, monkeypatch, family):
    p = request.getfixturevalue(family + "_profile")
    owner = factor_owner if family == "factor" else ridge_owner
    kind = "FIXED_FACTOR" if family == "factor" else "FACTOR_RIDGE"
    if family == "ridge":
        owner.choose_candidate(p, owner.candidates.daily.ROW_CLOCKS)
    monkeypatch.setattr(old, "_clock", lambda: p.clock[0])
    prepared_view = view.read_account(kind, p.path, p.sha)
    assert prepared_view["lifecycle"]["state"] == "PREPARED"
    assert prepared_view["latest_completed"] is None
    engine = owner.fresh(p)
    try:
        version = p.case.version if family == "factor" else p.version
        owner.ready(p, version, owner.inputs.date(2026, 11, 2))
        assert engine.cycle()["state"] == "TARGET_FROZEN_AWAIT_OPEN"
        waiting = view.read_account(kind, p.path, p.sha)
        assert waiting["lifecycle"]["process_state"] == "UNKNOWN"
        assert waiting["latest_completed"] is None
        if family == "ridge":
            packet = json.loads((engine.root / "targets/2026-11-03.json").read_bytes())
            binding = waiting["target"]["version_binding"]
            assert binding["packet_sha256"] == packet["evidence_sha256"]
            assert binding["data_version_id"] == packet["forward_target"]["data_version"]
            assert waiting["target"]["target_id"] == packet["target_id"]
            assert waiting["account"]["factor_ref"] is None
            assert waiting["account"]["model_ref"]["ordered_factor_refs"] == p.case.frozen[
                "model"]["ordered_factor_refs"]
        else:
            assert waiting["target"]["version_binding"] is None
        p.clock[0] = factor_owner.fixtures.CLOCK
        owner.eod(p, factor_owner.fixtures.DAY)
        assert engine.cycle()["state"] == "OBSERVED"
        report_path = engine.root / "observations/2026-11-03/operator-report.json"
        original = json.loads(report_path.read_bytes())
        before = {path: path.read_bytes() for path in engine.root.rglob("*") if path.is_file()}
        with monkeypatch.context() as context:
            blocked_read(context)
            result = view.read_account(kind, p.path, p.sha)
        assert result["schema_version"] == view.ACCOUNT_SCHEMA
        assert result == factor_view.seal(result)
        assert result["evidence_sha256"] != original["evidence_sha256"]
        actual, expected = result["latest_completed"], original["observation"]["observation"]
        assert actual is not None
        for key in ("cash", "net_asset_value", "turnover", "forward_return", "target_id"):
            assert actual[key] == expected[key]
        assert str(p.path.parent) not in json.dumps(result)
        assert before == {path: path.read_bytes() for path in engine.root.rglob("*")
                          if path.is_file()}
    finally:
        engine.close("OPERATOR_STOP_OR_PROCESS_EXIT")


def test_scored_original_ridge_packet_binding_and_original_corruption(ridge_profile, monkeypatch):
    p = ridge_profile
    monkeypatch.setattr(old, "_clock", lambda: p.clock[0])
    engine = ridge_owner.fresh(p)
    try:
        ridge_owner.ready(p, p.version, ridge_owner.inputs.date(2026, 11, 2))
        assert engine.cycle()["state"] == "TARGET_FROZEN_AWAIT_OPEN"
        path = engine.root / "targets/2026-11-03.json"
        packet = json.loads(path.read_bytes())
        assert packet["signal"]["ridge_receipt"]["state"] == "SCORED"
        with monkeypatch.context() as context:
            blocked_read(context)
            result = view.read_account("FACTOR_RIDGE", p.path, p.sha)
        assert result["target"]["version_binding"]["actual_end"] == "2026-11-02"
        assert result["target"]["target_id"] == packet["target_id"]
        reseal(path, {"target_id": "0" * 64})
        failed = view.read_account("FACTOR_RIDGE", p.path, p.sha)
        assert failed["target"] is failed["latest_completed"] is None
        assert failed["lifecycle"]["state"] == "EVIDENCE_UNAVAILABLE"
    finally:
        engine.close("OPERATOR_STOP_OR_PROCESS_EXIT")


@pytest.mark.parametrize("fault", ["partial", "future", "failed", "different-original"])
def test_ridge_latest_bad_evidence_never_falls_back(ridge_profile, monkeypatch, fault):
    p = ridge_profile
    ridge_owner.choose_candidate(p, ridge_owner.candidates.daily.ROW_CLOCKS)
    monkeypatch.setattr(old, "_clock", lambda: p.clock[0])
    engine = ridge_owner.fresh(p)
    try:
        ridge_owner.ready(p, p.version, ridge_owner.inputs.date(2026, 11, 2))
        engine.cycle()
        p.clock[0] = factor_owner.fixtures.CLOCK
        ridge_owner.eod(p, factor_owner.fixtures.DAY)
        engine.cycle()
        folder = engine.root / "observations/2026-11-03"
        assert view.read_account("FACTOR_RIDGE", p.path, p.sha)["latest_completed"] is not None
        if fault == "partial":
            (folder / "original-observation.json").unlink()
        elif fault == "future":
            latest = sorted((engine.root / "reports").iterdir())[-1]
            reseal(latest, {"at": "2099-01-01T00:00:00+00:00"})
        elif fault == "failed":
            reseal(folder / "operator-report.json",
                   {"state": "BLOCKED_REQUIRES_HUMAN_RECONCILIATION"})
        else:
            original = json.loads((folder / "original-observation.json").read_bytes())
            original["observation"]["cash"] = "123"
            reseal(folder / "original-observation.json", original)
        result = view.read_account("FACTOR_RIDGE", p.path, p.sha)
        assert result["latest_completed"] is result["target"] is None
        assert result["lifecycle"]["reconciliation_required"] is True
    finally:
        engine.close("OPERATOR_STOP_OR_PROCESS_EXIT")


def test_index_two_families_isolates_bad_profile_and_rejects_family_substitution(
    tmp_path, prepared, ridge_profile, monkeypatch
):
    rows = [entry(prepared), entry(ridge_profile, "ridge", "FACTOR_RIDGE")]
    path, identity = index(tmp_path, rows)
    with monkeypatch.context() as context:
        blocked_read(context)
        result = view.read_view(path, identity)
    assert [r["view"]["account"]["signal_kind"] for r in result["accounts"]] == [
        "FIXED_FACTOR", "FACTOR_RIDGE"]
    rows[1]["profile_sha256"] = "0" * 64
    result = view.read_view(*index(tmp_path, rows))
    assert result["accounts"][0]["view"]["lifecycle"]["state"] == "PREPARED"
    assert result["accounts"][1]["view"]["account"] is None
    rows[1] = entry(ridge_profile, "ridge", "FIXED_FACTOR")
    result = view.read_view(*index(tmp_path, rows))
    assert result["accounts"][1]["view"]["account"] is None
    assert view.read_account("FACTOR_RIDGE", prepared.path, prepared.sha)["account"] is None
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.parametrize("fault", ["duplicate", "limit", "label-path", "relative", "unknown",
                                 "physical", "authority", "duplicate-json", "oversize"])
def test_index_rejects_untrusted_shape_or_bytes(tmp_path, prepared, fault):
    rows = [entry(prepared)]
    if fault == "duplicate":
        rows *= 2
    elif fault == "limit":
        rows = [entry(prepared, "account" + str(i)) for i in range(11)]
    elif fault == "label-path":
        rows[0]["label"] = "C:\\secret"
    elif fault == "relative":
        rows[0]["profile_path"] = "profile.json"
    elif fault == "unknown":
        rows[0]["kind"] = "AUTO"
    path, identity = index(tmp_path, rows)
    if fault == "physical":
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "authority":
        reseal(path, {"live_trading_enabled": True})
        identity = file_hash(path)
    elif fault == "duplicate-json":
        path.write_bytes(b'{"accounts":[],"accounts":[]}')
        identity = file_hash(path)
    elif fault == "oversize":
        path.write_bytes(b" " * (view.INDEX_LIMIT + 1))
        identity = file_hash(path)
    with pytest.raises(ValueError, match="^PAPER_ACCOUNTS_CONFIGURATION_UNAVAILABLE$"):
        view.read_view(path, identity)


def test_index_hardlink_and_changed_profile_are_unknown(tmp_path, prepared):
    path, identity = index(tmp_path, [entry(prepared)])
    os.link(path, tmp_path / "alias.json")
    with pytest.raises(ValueError, match="PAPER_ACCOUNTS_CONFIGURATION_UNAVAILABLE"):
        view.read_view(path, identity)
    (tmp_path / "alias.json").unlink()
    prepared.path.write_bytes(prepared.path.read_bytes() + b" ")
    result = view.read_view(path, identity)
    assert result["accounts"][0]["view"]["lifecycle"]["state"] == "EVIDENCE_UNAVAILABLE"


def test_api_auth_no_store_query_and_fixed_configuration(tmp_path, prepared, monkeypatch):
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "test-only-session-key" * 3)
    monkeypatch.setenv("QTRADE_RESEARCH_USER", "reader-test")
    monkeypatch.delenv("QTRADE_PAPER_ACCOUNT_INDEX", raising=False)
    monkeypatch.delenv("QTRADE_PAPER_ACCOUNT_INDEX_SHA256", raising=False)
    endpoint = "/api/research/paper-accounts"
    with TestClient(app, base_url="https://localhost") as client:
        response = client.get(endpoint)
        assert response.status_code == 401 and response.headers["cache-control"] == "no-store"
        client.cookies.set(auth.COOKIE, auth._session("reader-test", int(time.time()) + 60))
        assert client.get(endpoint).json()["accounts"] == []
        path, identity = index(tmp_path, [entry(prepared)])
        monkeypatch.setenv("QTRADE_PAPER_ACCOUNT_INDEX", str(path))
        assert client.get(endpoint).status_code == 503
        monkeypatch.setenv("QTRADE_PAPER_ACCOUNT_INDEX_SHA256", identity)
        response = client.get(endpoint)
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert response.json()["accounts"][0]["view"]["schema_version"] == view.ACCOUNT_SCHEMA
        assert str(tmp_path) not in response.text
        assert client.get(endpoint + "?profile_path=/private/other").status_code == 422
        assert client.post(endpoint).status_code == 405
