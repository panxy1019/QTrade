"""Read-only projection/API over synthetic original-format owner evidence.

The final composition test also consumes original reports from the real owner,
raw readers and durable Book with synthetic market/clocks; no future admission.
"""

# ruff: noqa: F811 -- imported fixture names are injected by pytest.
from __future__ import annotations

import json
import os
import sqlite3
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_observed_candidate_owner as owner_fixtures
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_observed_candidate_owner import profile as owner_profile  # noqa: F401
from test_pilot_candidate_observe import case as pilot_case  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401
from test_unified_store import store as storage_env  # noqa: F401

from qtrade.api import observed_paper as api
from qtrade.api import research_workflow as auth
from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import observed_paper_view as view
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical, digest

SYMBOLS = ["SH600000", "SH600036", "SH601318", "SZ000001", "SZ000002"]


def seal(value):
    return signed({k: v for k, v in value.items() if k != "evidence_sha256"})


def identified(value):
    body = {k: v for k, v in value.items() if k not in {"candidate_id", "evidence_sha256"}}
    return signed({**body, "candidate_id": digest(body)})


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(canonical(value))
    return value


def replace(path, value):
    path.write_bytes(canonical(seal(value)))


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    # Pure descriptive artifacts: these are not claimed as executable candidates.
    monkeypatch.setattr(view, "_clock", lambda: datetime(2026, 10, 31, 12, tzinfo=UTC))
    base = identified({**AUTHORITY, "schema_version": "qtrade.research-paper-candidate.v2",
        "signal_kind": "FIXED_FACTOR", "model_ref": None, "instruments": SYMBOLS,
        "opening_cash": "10000", "factor_ref": {"factor_id": "qtrade.factor.lowvol20",
            "factor_version": "c" * 64, "definition_sha256": "d" * 64},
        "private_fixture_path": str(tmp_path / "private-research")})
    candidate = identified({**AUTHORITY,
        "schema_version": "qtrade.observed-research-paper-candidate.v3",
        "base_candidate": base, "source_revision": "a" * 40,
        "knowledge_policy": "FROZEN_READY_SYSTEM_OBSERVATION",
        "execution_context": {"not_the_reader_startup_context": True}})
    candidate_path = tmp_path / "candidate.json"
    write(candidate_path, candidate)
    profile = signed({**AUTHORITY,
        "schema_version": "qtrade.observed-candidate-owner-profile.v1",
        "candidate_path": str(candidate_path), "candidate_file_sha256": file_hash(candidate_path),
        "candidate_id": candidate["candidate_id"], "candidate_sha256": candidate["evidence_sha256"],
        "source_revision": "b" * 40, "run_root": str(tmp_path / "owner-run"),
        "instruments": SYMBOLS, "instruments_sha256": digest(SYMBOLS),
        "expires_at": "2020-01-01T00:00:00+00:00"})
    path = tmp_path / "profile.json"
    write(path, profile)
    return SimpleNamespace(path=path, sha=file_hash(path), profile=profile,
                           candidate=candidate, root=Path(profile["run_root"]))


def state(p, name, detail, at):
    root = p.root / "reports"
    number = len(list(root.iterdir())) + 1 if root.exists() else 1
    return write(root / f"{number:08d}-{name}.json", signed({**AUTHORITY,
        "schema_version": "qtrade.observed-candidate-owner-status.v1", "state": name,
        "at": at, "detail": detail, "candidate_id": p.candidate["candidate_id"],
        "profile_sha256": p.sha, "source_revision": p.profile["source_revision"],
        "running": name != "HALTED", "automatic_recovery": False, "collection_action": False}))


def start(p):
    write(p.root / "owner-intent.json", signed({**AUTHORITY,
        "schema_version": "qtrade.observed-candidate-owner-intent.v1",
        "profile_sha256": p.sha, "source_revision": p.profile["source_revision"],
        "started_at": "2026-10-28T06:00:00+00:00", "existing_store_adoption": False,
        "automatic_recovery": False, "collection_action": False}))
    state(p, "STARTED_FRESH", {}, "2026-10-28T06:01:00+00:00")


def observation(p, day="2026-10-29", count=1, mark_only=False):
    root = p.root / "observations" / day
    write(root / "intent.json", signed({**AUTHORITY,
        "schema_version": "qtrade.observed-candidate-observation-intent.v1",
        "candidate_id": p.candidate["candidate_id"], "session": day,
        "started_at": day + "T07:58:00+00:00", "account_start_action": False,
        "account_recovery_action": False}))
    fills = [] if mark_only else [{"symbol": SYMBOLS[0], "side": "BUY", "quantity": 100,
        "price": "10", "fee": "0.1", "timestamp": day + "T08:00:00+00:00",
        "internal_order_id": "private-not-projected"} for _ in range(count)]
    proof = signed({**AUTHORITY, "schema_version": "qtrade.observed-candidate-inputs.v1",
        "candidate_id": p.candidate["candidate_id"], "session": day,
        "started_at": day + "T07:59:00+00:00", "completed_at": day + "T08:00:00+00:00",
        "collection_action": False, "account_action": False,
        "input_file_sha256": {"/private/raw/data.parquet": "a" * 64}})
    receipt = {"schema_version": 1, "mode": "PAPER",
        "status": "PAPER_MARK_ONLY" if mark_only else "PAPER_OBSERVED",
        "strategy_id": "observed-candidate-" + p.candidate["candidate_id"],
        "source_revision": p.candidate["source_revision"], "session": day,
        "observed_at": day + "T08:00:00+00:00", "target_id": "1" * 64,
        "signal_id": "2" * 64, "data_version": "3" * 64,
        "market_evidence": "4" * 64, "calendar_evidence": "5" * 64,
        "LIVE_TRADING_ENABLED": False, "execution_kind": "SIMULATED_END_OF_DAY_OPEN_PRICE",
        "cash": "8999.9", "net_asset_value": "9999.9", "forward_return": "-0.00001",
        "turnover": "0" if mark_only else "0.1", "holdings": {SYMBOLS[0]: 100},
        "orders": [] if mark_only else [{"symbol": SYMBOLS[1], "side": "BUY", "quantity": 100,
            "status": "RISK_REJECTED", "reason": "insufficient cash", "order_id": "private-id"}],
        "fills": fills, "blocked": {SYMBOLS[2]: "UNKNOWN_TRADING_CONSTRAINTS"}}
    envelope = signed({**AUTHORITY, "schema_version": "qtrade.observed-candidate-observation.v1",
        "candidate_id": p.candidate["candidate_id"], "target_id": receipt["target_id"],
        "observation": receipt, "model_activation": False, "active_model_mutation": False,
        "production_account_admission": False})
    report = write(root / "operator-report.json", signed({**AUTHORITY,
        "schema_version": "qtrade.observed-candidate-observation-report.v1", "state": "OBSERVED",
        "candidate_id": p.candidate["candidate_id"], "target_id": receipt["target_id"],
        "packet_sha256": "6" * 64, "inputs": proof, "observation": envelope,
        "completed_at": day + "T08:01:00+00:00", "account_start_action": False,
        "account_recovery_action": False}))
    state(p, "OBSERVED", {"session": day, "report_sha256": report["evidence_sha256"]},
          day + "T08:02:00+00:00")
    return report


def terminal(p, reason="OPERATOR_STOP_OR_PROCESS_EXIT", at="2026-10-30T09:00:00+00:00"):
    return write(p.root / "owner-terminal.json", signed({**AUTHORITY,
        "schema_version": "qtrade.observed-candidate-owner-terminal.v1", "state": "HALTED",
        "candidate_id": p.candidate["candidate_id"], "profile_sha256": p.sha,
        "reason": reason, "at": at, "automatic_recovery": False,
        "existing_store_restart_permitted": False}))


def project(p):
    return view.read_view(p.path, p.sha)


def test_unconfigured_and_prepared_never_create_run_or_infer_balances(prepared, monkeypatch):
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: pytest.fail("SQLite opened"))
    assert view.read_view()["lifecycle"]["state"] == "NOT_CONFIGURED"
    reply = project(prepared)
    assert reply == seal(reply)
    assert reply["lifecycle"] == {"state": "PREPARED", "last_report_state": None,
        "last_report_at": None, "process_state": "NOT_STARTED", "terminal_reason": None,
        "reconciliation_required": False}
    assert reply["account"]["planned_initial_cash"] == "10000"
    assert reply["account"]["model_ref"] is None
    assert reply["latest_completed"] is None and reply["target"] is None
    assert not prepared.root.exists()
    assert str(prepared.path.parent) not in json.dumps(reply)
    assert "private" not in json.dumps(reply)


def test_waiting_reports_never_claim_alive_and_target_binding_is_explicit_unknown(prepared):
    p = prepared
    start(p)
    state(p, "TARGET_FROZEN_AWAIT_OPEN", {"session": "2026-10-29", "target_id": "1" * 64},
          "2026-10-28T07:00:00+00:00")
    state(p, "TARGET_FROZEN_AWAIT_OPEN", {"session": "2026-10-29"},
          "2026-10-28T08:00:00+00:00")
    reply = project(p)
    assert reply["lifecycle"]["state"] == "REPORTED"
    assert reply["lifecycle"]["process_state"] == "UNKNOWN"
    assert reply["latest_completed"] is None
    assert reply["target"] == {"session": "2026-10-29", "target_id": "1" * 64,
                               "version_binding": None}


def test_two_receipts_use_latest_whole_session_and_sum_all_fees_before_truncation(prepared):
    p = prepared
    start(p)
    observation(p)
    observation(p, "2026-10-30", count=51)
    before = {path: path.read_bytes() for path in p.root.rglob("*") if path.is_file()}
    reply = project(p)
    latest = reply["latest_completed"]
    assert latest is not None
    assert latest["session"] == "2026-10-30" and latest["fees"] == "5.1"
    assert latest["fill_count"] == 51 and len(latest["fills"]) == 50
    assert latest["fills_truncated"] is True
    assert latest["holdings"] == [{"instrument": SYMBOLS[0], "quantity": 100}]
    assert latest["orders"][0]["reason"] == "insufficient cash"
    assert set(latest["orders"][0]) == {"symbol", "side", "quantity", "status", "reason"}
    assert set(latest["fills"][0]) == {"symbol", "side", "quantity", "price", "fee", "timestamp"}
    assert "private" not in json.dumps(reply)
    assert before == {path: path.read_bytes() for path in p.root.rglob("*") if path.is_file()}


def test_mark_only_and_orderly_terminal_keep_dated_completed_receipt(prepared):
    start(prepared)
    observation(prepared, mark_only=True)
    terminal(prepared)
    reply = project(prepared)
    assert reply["lifecycle"]["state"] == reply["lifecycle"]["process_state"] == "HALTED"
    assert reply["lifecycle"]["reconciliation_required"] is True
    latest = reply["latest_completed"]
    assert latest["fees"] == "0" and latest["turnover"] == "0"
    assert latest["orders"] == latest["fills"] == []
    assert latest["holdings"] == [{"instrument": SYMBOLS[0], "quantity": 100}]


def test_decimal_projection_normalizes_exponents_without_changing_signed_source(prepared):
    p = prepared
    start(p)
    report = observation(p)
    body = report["observation"]["observation"]
    body.update(cash="8.9999E+3", net_asset_value="9.9999E+3", turnover="0E+1")
    body["fills"][0].update(price="1E+1", fee="1E-1")
    report["observation"] = seal(report["observation"])
    report = seal(report)
    path = p.root / "observations" / "2026-10-29" / "operator-report.json"
    replace(path, report)
    status_path = sorted((p.root / "reports").iterdir())[-1]
    status = json.loads(status_path.read_bytes())
    status["detail"]["report_sha256"] = report["evidence_sha256"]
    replace(status_path, status)
    before = path.read_bytes()
    latest = project(p)["latest_completed"]
    assert latest["cash"] == "8999.9" and latest["net_asset_value"] == "9999.9"
    assert latest["turnover"] == "0" and latest["fees"] == "0.1"
    assert latest["fills"][0]["price"] == "10" and latest["fills"][0]["fee"] == "0.1"
    assert path.read_bytes() == before


@pytest.mark.parametrize("value", ["1E+1000000000", "0E+1000000000", "1E-1000000000"])
def test_decimal_rejects_extreme_exponents_before_formatting(value):
    with pytest.raises(ValueError, match="EVIDENCE_INVALID"):
        view._decimal(value)


def test_corrupt_latest_transition_does_not_fall_back_to_older_valid_status(prepared):
    p = prepared
    start(p)
    observation(p)
    write(p.root / "reports" / "00000003-WAITING_NEXT_READY.json", {})
    reply = project(p)
    assert reply["latest_completed"] is None
    assert reply["lifecycle"]["state"] == "EVIDENCE_UNAVAILABLE"
    terminal(p, "BLOCKED_REQUIRES_HUMAN_RECONCILIATION")
    assert project(p)["lifecycle"]["state"] == "HALTED"


def test_terminal_reason_never_exposes_private_absolute_path(prepared):
    start(prepared)
    terminal(prepared, "/private/account-path")
    reply = project(prepared)
    assert reply["lifecycle"]["terminal_reason"] == "OWNER_HALTED"
    assert "/private" not in json.dumps(reply)


@pytest.mark.parametrize("fault", ["half-written", "cross-candidate", "nested-seal", "wrong-link",
                                 "missing-receipt", "invalid-money", "unknown-scope"])
def test_bad_latest_evidence_hides_all_current_financials(prepared, fault):
    p = prepared
    start(p)
    observation(p)
    report = observation(p, "2026-10-30")
    path = p.root / "observations" / "2026-10-30" / "operator-report.json"
    if fault == "half-written":
        path.write_text('{"schema_version":')
    elif fault == "missing-receipt":
        path.unlink()
    else:
        if fault == "cross-candidate":
            report["candidate_id"] = "f" * 64
        elif fault == "nested-seal":
            report["observation"]["model_activation"] = True
        elif fault in {"invalid-money", "unknown-scope"}:
            body = report["observation"]["observation"]
            if fault == "invalid-money":
                body["cash"] = "NaN"
            else:
                body["holdings"] = {"SH600999": 100}
            report["observation"] = seal(report["observation"])
        report = seal(report)
        replace(path, report)
        status_path = sorted((p.root / "reports").iterdir())[-1]
        status = json.loads(status_path.read_bytes())
        status["detail"]["report_sha256"] = "e" * 64 if fault == "wrong-link" \
            else report["evidence_sha256"]
        replace(status_path, status)
    reply = project(p)
    assert reply["latest_completed"] is None
    assert reply["lifecycle"]["state"] == "EVIDENCE_UNAVAILABLE"
    assert reply["lifecycle"]["reconciliation_required"] is True


def test_declared_future_report_never_appears_as_a_completed_actual_session(prepared):
    p = prepared
    start(p)
    observation(p, "2026-11-02")
    reply = project(p)
    assert reply["latest_completed"] is None
    assert reply["lifecycle"]["state"] == "EVIDENCE_UNAVAILABLE"


def test_failed_or_incomplete_observation_and_terminal_override_old_success(prepared):
    p = prepared
    start(p)
    observation(p)
    root = p.root / "observations" / "2026-10-30"
    write(root / "intent.json", signed({**AUTHORITY,
        "schema_version": "qtrade.observed-candidate-observation-intent.v1",
        "candidate_id": p.candidate["candidate_id"], "session": "2026-10-30",
        "started_at": "2026-10-30T07:00:00+00:00", "account_start_action": False,
        "account_recovery_action": False}))
    assert project(p)["latest_completed"] is None
    write(root / "operator-report.json", signed({**AUTHORITY,
        "schema_version": "qtrade.observed-candidate-observation-report.v1",
        "state": "BLOCKED_REQUIRES_HUMAN_RECONCILIATION", "error_class": "ValueError",
        "accounting_observation_may_have_completed": True,
        "completed_at": "2026-10-30T08:00:00+00:00"}))
    terminal(p, "BLOCKED_REQUIRES_HUMAN_RECONCILIATION")
    reply = project(p)
    assert reply["latest_completed"] is None
    assert reply["lifecycle"]["state"] == "HALTED"
    assert reply["lifecycle"]["terminal_reason"] == "BLOCKED_REQUIRES_HUMAN_RECONCILIATION"
    assert reply["lifecycle"]["reconciliation_required"] is True


@pytest.mark.parametrize("fault", ["profile-hash", "profile-seal", "candidate-file", "identity",
                                 "authority", "relinked-base"])
def test_prepared_physical_seal_identity_and_authority_are_required(prepared, fault):
    p = prepared
    if fault == "profile-hash":
        p.sha = "0" * 64
    elif fault == "profile-seal":
        p.profile["source_revision"] = "e" * 40
        p.path.write_bytes(canonical(p.profile))
        p.sha = file_hash(p.path)
    else:
        candidate_path = Path(p.profile["candidate_path"])
        value = deepcopy(p.candidate)
        if fault == "candidate-file":
            candidate_path.write_bytes(candidate_path.read_bytes() + b" ")
        else:
            if fault == "identity":
                value["candidate_id"] = "0" * 64
                value = seal(value)
            elif fault == "authority":
                value = identified({**value, "live_trading_enabled": True})
            else:
                value["base_candidate"]["opening_cash"] = "20000"
                value["base_candidate"] = seal(value["base_candidate"])
                value = identified(value)
            candidate_path.write_bytes(canonical(value))
            p.profile.update(candidate_file_sha256=file_hash(candidate_path),
                candidate_id=value["candidate_id"], candidate_sha256=value["evidence_sha256"])
            replace(p.path, p.profile)
            p.sha = file_hash(p.path)
    reply = project(p)
    assert reply["account"] is None and reply["latest_completed"] is None
    assert reply["lifecycle"]["state"] == "EVIDENCE_UNAVAILABLE"


def test_read_bounds_and_changed_evidence_fail_closed(prepared, monkeypatch):
    p = prepared
    start(p)
    observation(p)
    original = view._Evidence.raw
    changed = False

    def raw(self, path, maximum):
        nonlocal changed
        result = original(self, path, maximum)
        if path.name == "operator-report.json" and not changed:
            changed = True
            path.write_bytes(result + b" ")
        return result

    monkeypatch.setattr(view._Evidence, "raw", raw)
    assert project(p)["lifecycle"]["state"] == "EVIDENCE_UNAVAILABLE"
    monkeypatch.setattr(view._Evidence, "raw", original)
    monkeypatch.setattr(view, "ENTRY_LIMIT", 1)
    assert project(p)["lifecycle"]["state"] == "EVIDENCE_UNAVAILABLE"


def test_hardlinked_evidence_is_not_admitted(prepared):
    p = prepared
    alias = p.path.parent / "alias.json"
    try:
        os.link(p.path, alias)
    except OSError:
        pytest.skip("hardlinks unavailable on this filesystem")
    assert project(p)["lifecycle"]["state"] == "EVIDENCE_UNAVAILABLE"


def test_symlinked_profile_is_not_admitted(prepared):
    alias = prepared.path.parent / "symlink.json"
    try:
        alias.symlink_to(prepared.path)
    except OSError:
        pytest.skip("creating actual symlinks requires host filesystem permission")
    assert view.read_view(alias, prepared.sha)["lifecycle"]["state"] == "EVIDENCE_UNAVAILABLE"


def test_authenticated_get_only_api_uses_fixed_configuration_and_sanitizes_failures(
    prepared, monkeypatch
):
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "synthetic-reader-session-key-32chars")
    monkeypatch.setenv("QTRADE_RESEARCH_USER", "reader-test")
    monkeypatch.delenv("QTRADE_OBSERVED_PAPER_PROFILE", raising=False)
    monkeypatch.delenv("QTRADE_OBSERVED_PAPER_PROFILE_SHA256", raising=False)
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    with TestClient(app, base_url="https://localhost") as client:
        endpoint = "/api/research/observed-paper"
        response = client.get(endpoint)
        assert response.status_code == 401 and response.headers["cache-control"] == "no-store"
        client.cookies.set(auth.COOKIE, auth._session("reader-test", int(time.time()) + 60))
        assert client.get(endpoint).json()["lifecycle"]["state"] == "NOT_CONFIGURED"
        monkeypatch.setenv("QTRADE_OBSERVED_PAPER_PROFILE", str(prepared.path))
        response = client.get(endpoint)
        assert response.status_code == 503 and str(prepared.path) not in response.text
        monkeypatch.setenv("QTRADE_OBSERVED_PAPER_PROFILE_SHA256", prepared.sha)
        response = client.get(endpoint)
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert response.json()["lifecycle"]["state"] == "PREPARED"
        assert str(prepared.path) not in response.text
        assert client.get(endpoint + "?profile=/private/other").status_code == 422
        assert client.post(endpoint).status_code == 405
        assert not prepared.root.exists()


def test_original_owner_reports_compose_without_executor_context_or_database_reads(
    owner_profile, monkeypatch
):
    p = owner_profile
    monkeypatch.setattr(view, "_clock", lambda: p.clock[0])
    engine = owner_fixtures.fresh(p)
    try:
        owner_fixtures.ready(p, p.case.version, owner_fixtures.fixtures.DAY.replace(day=2))
        assert engine.cycle()["state"] == "TARGET_FROZEN_AWAIT_OPEN"
        p.clock[0] = owner_fixtures.fixtures.CLOCK
        owner_fixtures.eod(p, owner_fixtures.fixtures.DAY)
        assert engine.cycle()["state"] == "OBSERVED"
        original = json.loads((engine.root / "observations" / str(owner_fixtures.fixtures.DAY)
                               / "operator-report.json").read_bytes())
        with monkeypatch.context() as context:
            context.setattr(sqlite3, "connect", lambda *a, **k: pytest.fail("SQLite opened"))
            context.setattr(owner_fixtures.candidates, "validate_candidate",
                            lambda *a, **k: pytest.fail("execution admission invoked"))
            reply = view.read_view(p.path, p.sha)
        expected = original["observation"]["observation"]
        actual = reply["latest_completed"]
        assert actual is not None
        assert (actual["cash"], actual["net_asset_value"], actual["turnover"]) == (
            expected["cash"], expected["net_asset_value"], expected["turnover"])
        assert reply["lifecycle"]["process_state"] == "UNKNOWN"
        assert reply["target"]["version_binding"] is None
        assert str(engine.root) not in json.dumps(reply)
    finally:
        engine.close("OPERATOR_STOP_OR_PROCESS_EXIT")
