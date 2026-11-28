from __future__ import annotations

import json
import time

import pytest

from qtrade.research.personal_p3_web import (
    CANDIDATE_ACCOUNT,
    CONTROL_ACCOUNT,
    public_status,
    research_progress,
)

AUTHENTICATED_PATHS = [
    "status", "metrics.csv", "daily.csv", "trades.csv",
    *[f"accounts/{account}/{name}.csv" for account in (CONTROL_ACCOUNT, CANDIDATE_ACCOUNT)
      for name in ("daily", "trades", "signals")],
]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def paper():
    return {
        "schema_version": "qtrade.personal-p3-paper-status.v1",
        "paper_enabled": True,
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "online_auto_retraining": False,
        "cash_cny": 30000,
        "nav_cny": 30000,
        "net_profit_cny": 0,
        "net_return": 0,
        "max_drawdown": 0,
        "completed_real_sessions": 0,
        "simulated_fill_count": 0,
        "next_action": {"state": "WAITING_FOR_SESSION_DATA", "session": "2026-11-16"},
    }


def test_missing_paper_has_no_demo_account(tmp_path):
    result = public_status(tmp_path)
    assert result["paper"] is None
    assert result["research"]["trained_model_count"] == 0


def test_real_waiting_account_and_unknown_nav_are_preserved(tmp_path):
    value = paper()
    value.update(nav_cny=None, net_profit_cny=None, net_return=None)
    write(tmp_path / "paper/status.json", value)
    result = public_status(tmp_path)
    assert result["paper"]["nav_cny"] is None
    assert result["paper"]["simulated_fill_count"] == 0
    assert result["paper"]["next_action"]["session"] == "2026-11-16"


@pytest.mark.parametrize(
    "field,value",
    [
        ("live_trading_enabled", True),
        ("broker_orders_enabled", True),
        ("online_auto_retraining", True),
        ("cash_cny", float("nan")),
    ],
)
def test_controls_and_nonfinite_values_are_rejected(tmp_path, field, value):
    record = paper()
    record[field] = value
    write(tmp_path / "paper/status.json", record)
    with pytest.raises(ValueError):
        public_status(tmp_path)


def test_training_completion_requires_actual_result(tmp_path):
    write(
        tmp_path / "initial-model-status.json",
        {"phase": "train-M1", "jobs": {"train-M1": {"state": "COMPLETED"}}},
    )
    assert research_progress(tmp_path)["trained_model_count"] == 0
    write(tmp_path / "models/M1/result.json", {"model_fit_count": 1})
    assert research_progress(tmp_path)["trained_model_count"] == 1


def test_static_fallback_cannot_hide_status_or_not_ready_download(tmp_path):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from starlette.staticfiles import StaticFiles

    from qtrade.research.personal_p3_web import install_routes

    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("personal app", encoding="utf-8")
    app = fastapi.FastAPI()
    app.mount("/", StaticFiles(directory=web, html=True))
    install_routes(app, tmp_path, authorize=lambda: "explicit-test-actor")
    client = TestClient(app)
    assert client.get("/api/personal-p3/status").json()["paper"] is None
    assert client.get("/api/personal-p3/metrics.csv").status_code == 404
    (tmp_path / "p3_metrics.csv").write_bytes(b"model,return\nM1,0\n")
    response = client.get("/api/personal-p3/metrics.csv")
    assert response.status_code == 200
    assert response.content == b"model,return\nM1,0\n"


@pytest.fixture
def authenticated_routes(tmp_path, monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from starlette.staticfiles import StaticFiles

    from qtrade.api import research_workflow as auth
    from qtrade.research.personal_p3_web import DOWNLOADS, install_routes

    # Synthetic credentials exercise the existing cookie implementation.
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "p3-auth-fixture-only-" * 3)
    monkeypatch.setenv("QTRADE_RESEARCH_USER", "p3-fixture-user")
    monkeypatch.setenv("QTRADE_RESEARCH_COOKIE_NAME", "qtrade_personal_fixture_session")
    monkeypatch.setenv("QTRADE_RESEARCH_SESSION_AUDIENCE", "personal-p3-fixture")
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("personal app", encoding="utf-8")
    write(tmp_path / "paper/status.json", paper())
    for name in DOWNLOADS.values():
        (tmp_path / name).write_bytes(b"model,return\nM1,0\n")
    p4_root = tmp_path / "p4"
    for account in ("control", "paper"):
        for name in ("daily", "trades", "signals"):
            path = p4_root / account / (name + ".csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"model,return\nM1,0\n")
    app = fastapi.FastAPI()
    app.mount("/", StaticFiles(directory=web, html=True))
    install_routes(app, tmp_path, authorize=auth.actor, p4_root=p4_root)
    return TestClient(app), auth


@pytest.mark.parametrize("name", AUTHENTICATED_PATHS)
def test_p3_routes_require_existing_authenticated_cookie(authenticated_routes, name):
    client, _ = authenticated_routes
    response = client.get("/api/personal-p3/" + name)
    assert response.status_code == 401
    assert response.json() == {"detail": "请先登录研究账户"}


@pytest.mark.parametrize("name", AUTHENTICATED_PATHS)
def test_p3_routes_reject_wrong_audience(authenticated_routes, monkeypatch, name):
    client, auth = authenticated_routes
    with monkeypatch.context() as foreign:
        foreign.setenv("QTRADE_RESEARCH_SESSION_AUDIENCE", "foreign-research-fixture")
        token = auth._session("p3-fixture-user", int(time.time()) + 3600)
    client.cookies.set(auth.cookie_name(), token)
    response = client.get("/api/personal-p3/" + name)
    assert response.status_code == 401


@pytest.mark.parametrize("name", AUTHENTICATED_PATHS)
def test_p3_routes_accept_existing_cookie(authenticated_routes, name):
    client, auth = authenticated_routes
    token = auth._session("p3-fixture-user", int(time.time()) + 3600)
    client.cookies.set(auth.cookie_name(), token)
    response = client.get("/api/personal-p3/" + name)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    if name == "status":
        assert response.json()["paper"]["cash_cny"] == 30000
    else:
        assert response.content == b"model,return\nM1,0\n"


def test_p3_routes_require_explicit_authorizer(tmp_path):
    fastapi = pytest.importorskip("fastapi")
    from qtrade.research.personal_p3_web import install_routes

    with pytest.raises(TypeError, match="authorize"):
        install_routes(fastapi.FastAPI(), tmp_path)


def daily():
    return {
        "schema_version": "qtrade.personal-p3-daily-status.v1",
        "observed_at": "2026-11-16T15:22:00+08:00",
        "state": "WAITING_REAL_CLOSE",
        "last_source_session": "2026-11-13",
        "target_closed_session": "2026-11-13",
        "next_session": "2026-11-16",
        "next_collection_at": "2026-11-16T16:30:00+08:00",
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "online_auto_retraining": False,
    }


def test_missing_daily_has_no_inferred_freshness(tmp_path):
    write(tmp_path / "paper/status.json", paper())
    result = public_status(tmp_path)
    assert result["daily"] is None
    assert result["paper"]["cash_cny"] == 30000


def test_daily_projection_is_read_only_and_omits_internal_fields(tmp_path, monkeypatch):
    import sqlite3

    def forbidden_connection(*args, **kwargs):
        raise AssertionError("The public view must not open the account")

    monkeypatch.setattr(sqlite3, "connect", forbidden_connection)
    value = daily()
    value.update(runtime_root="PRIVATE_ROOT_SENTINEL", pid=123, source_sha256="SHA_SENTINEL",
                 signal={"root": "PRIVATE_SIGNAL_SENTINEL"}, reason="PRIVATE_ERROR_SENTINEL")
    write(tmp_path / "daily/status.json", value)
    write(tmp_path / "paper/status.json", paper())
    before = (tmp_path / "daily/status.json").read_bytes()
    projected = public_status(tmp_path)["daily"]
    assert projected == {
        "schema_version": value["schema_version"],
        "observed_at": value["observed_at"],
        "state": "WAITING_REAL_CLOSE",
        "last_source_session": "2026-11-13",
        "target_closed_session": "2026-11-13",
        "session": None,
        "next_session": "2026-11-16",
        "next_collection_at": "2026-11-16T16:30:00+08:00",
        "last_completed_coverage": None,
    }
    assert "SENTINEL" not in json.dumps(projected)
    assert (tmp_path / "daily/status.json").read_bytes() == before
    assert not (tmp_path / "paper/account.sqlite3").exists()


@pytest.mark.parametrize("state,observed", [
    ("COLLECTING_ACTUAL_DAILY_DATA", 90), ("SESSION_COMPLETE", 99),
    ("SESSION_COMPLETE", 100), ("ACCOUNT_RECONCILIATION_REQUIRED", 99),
])
def test_daily_actual_counts_are_preserved_without_a_completeness_claim(tmp_path, state, observed):
    value = daily()
    value.update(state=state, session="2026-11-16", target_closed_session="2026-11-16",
                 attempted_symbols=100, observed_symbols=observed, total_symbols=100)
    write(tmp_path / "daily/status.json", value)
    projected = public_status(tmp_path)["daily"]
    assert projected["state"] == state
    assert projected["observed_symbols"] == observed
    assert projected["attempted_symbols"] == projected["total_symbols"] == 100
    assert "freshness" not in projected and "coverage_state" not in projected


def test_unrecognised_daily_state_is_unknown(tmp_path):
    value = daily()
    value["state"] = "UNRECOGNISED_INTERNAL_STATE"
    write(tmp_path / "daily/status.json", value)
    assert public_status(tmp_path)["daily"]["state"] == "UNKNOWN"


@pytest.mark.parametrize("state,reason,expected", [
    ("WAITING_SOURCE", "DATA_FRESH_TARGET_DAY_ACCEPTANCE_PENDING",
     "DATA_FRESH_TARGET_DAY_ACCEPTANCE_PENDING"),
    ("RETRYING_DATA_OR_ACCOUNT", "UNIFIED_DAILY_ANONYMOUS_VENDOR_LOGIN_FAILED",
     "UNIFIED_DAILY_ANONYMOUS_VENDOR_LOGIN_FAILED"),
    ("RETRYING_DATA_OR_ACCOUNT", "PRIVATE_ERROR_SENTINEL", None),
    ("WAITING_REAL_CLOSE", "UNIFIED_DAILY_ANONYMOUS_VENDOR_LOGIN_FAILED", None),
])
def test_close_projection_exposes_only_recognised_source_reasons(tmp_path, state, reason, expected):
    write(tmp_path / "daily/status.json", {**daily(), "state": state, "reason": reason})
    projected = public_status(tmp_path)["daily"]
    assert projected["state"] == state
    assert projected.get("reason") == expected


@pytest.mark.parametrize("field,value", [
    ("schema_version", "other-schema"), ("live_trading_enabled", True),
    ("broker_orders_enabled", True), ("online_auto_retraining", True),
    ("observed_at", "2026-11-16T15:22:00"), ("observed_at", "bad-clock"),
    ("last_source_session", "2026-02-30"), ("target_closed_session", "20261116"),
    ("next_collection_at", "2026-11-16T16:30:00"),
    ("attempted_symbols", -1), ("observed_symbols", True), ("total_symbols", 1.5),
])
def test_invalid_daily_projection_is_rejected(tmp_path, field, value):
    record = daily()
    record[field] = value
    write(tmp_path / "daily/status.json", record)
    with pytest.raises(ValueError):
        public_status(tmp_path)


@pytest.mark.parametrize("attempted,observed,total", [(4, 3, 2), (1, 2, 3), (None, 4, 3)])
def test_daily_count_order_is_checked(tmp_path, attempted, observed, total):
    value = daily()
    value.update(observed_symbols=observed, total_symbols=total)
    if attempted is not None:
        value["attempted_symbols"] = attempted
    write(tmp_path / "daily/status.json", value)
    with pytest.raises(ValueError, match="COUNT_ORDER"):
        public_status(tmp_path)


def completed_snapshot(root):
    snapshot = root / "daily/snapshots/2026-11-16/receipt-v1"
    write(root / "daily/state.json", {
        "last_session": "2026-11-16",
        "history_files": {"sh.600000": str(snapshot / "history/sh.600000.parquet")},
    })
    write(snapshot / "manifest.json", {
        "schema_version": "qtrade.personal-p3-forward-raw-inputs.v1",
        "sessions": ["2026-11-13", "2026-11-16"],
        "actual_observed_symbols": 94,
        "expected_symbols": 100,
        "observed_at": "2026-11-16T18:25:00+08:00",
        "private_field": "PRIVATE_MANIFEST_SENTINEL",
    })
    return snapshot


def test_waiting_daily_keeps_completed_snapshot_coverage_read_only(tmp_path, monkeypatch):
    import sqlite3

    def forbidden_account(*args, **kwargs):
        raise AssertionError("Coverage projection must only read the published JSON files")

    monkeypatch.setattr(sqlite3, "connect", forbidden_account)
    monkeypatch.setattr("qtrade.research.personal_p3_paper.status", forbidden_account)
    completed_snapshot(tmp_path)
    account = paper()
    account.update(completed_real_sessions=1, simulated_fill_count=5)
    write(tmp_path / "paper/status.json", account)
    value = daily()
    value.update(last_source_session="2026-11-16", target_closed_session="2026-11-16",
                 next_session="2026-11-17", next_collection_at="2026-11-17T16:30:00+08:00")
    write(tmp_path / "daily/status.json", value)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    result = public_status(tmp_path)
    assert result["daily"]["state"] == "WAITING_REAL_CLOSE"
    assert "observed_symbols" not in result["daily"]
    assert result["daily"]["last_completed_coverage"] == {
        "session": "2026-11-16",
        "actual_observed_symbols": 94,
        "expected_symbols": 100,
        "observed_at": "2026-11-16T18:25:00+08:00",
    }
    assert "SENTINEL" not in json.dumps(result["daily"])
    assert result["paper"]["completed_real_sessions"] == 1
    assert result["paper"]["simulated_fill_count"] == 5
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


def test_snapshot_published_before_heartbeat_keeps_both_dates(tmp_path):
    completed_snapshot(tmp_path)
    write(tmp_path / "daily/status.json", {
        **daily(), "state": "SESSION_COMPLETE", "session": "2026-11-16",
        "target_closed_session": "2026-11-16",
    })
    value = public_status(tmp_path)["daily"]
    assert value["last_source_session"] == "2026-11-13"
    assert value["last_completed_coverage"]["session"] == "2026-11-16"


@pytest.mark.parametrize("missing", ["state", "manifest"])
def test_missing_completed_coverage_stays_unknown(tmp_path, missing):
    snapshot = completed_snapshot(tmp_path)
    path = tmp_path / "daily/state.json" if missing == "state" else snapshot / "manifest.json"
    path.unlink()
    write(tmp_path / "daily/status.json", daily())
    assert public_status(tmp_path)["daily"]["last_completed_coverage"] is None


@pytest.mark.parametrize("history", [
    "outside/2026-11-16/receipt-v1/history/sh.600000.parquet",
    "daily/snapshots/2026-11-13/receipt-v1/history/sh.600000.parquet",
])
def test_completed_coverage_rejects_other_snapshot_paths(tmp_path, history):
    completed_snapshot(tmp_path)
    write(tmp_path / "daily/state.json", {
        "last_session": "2026-11-16", "history_files": {"sh.600000": str(tmp_path / history)},
    })
    write(tmp_path / "daily/status.json", daily())
    assert public_status(tmp_path)["daily"]["last_completed_coverage"] is None


@pytest.mark.parametrize("field,value", [
    ("sessions", ["2026-11-13"]), ("actual_observed_symbols", True),
    ("actual_observed_symbols", -1), ("actual_observed_symbols", 101),
    ("expected_symbols", 0), ("observed_at", "bad-clock"),
    ("observed_at", "2026-11-16T18:25:00"),
])
def test_invalid_completed_manifest_stays_unknown(tmp_path, field, value):
    snapshot = completed_snapshot(tmp_path)
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    manifest[field] = value
    write(snapshot / "manifest.json", manifest)
    write(tmp_path / "daily/status.json", daily())
    assert public_status(tmp_path)["daily"]["last_completed_coverage"] is None


def comparison():
    return {
        "schema_version": "qtrade.personal-p4-comparison.v1",
        "state": "COMPLETED", "start_session": "2026-11-17", "end_session": "2026-11-17",
        "common_sessions": 1, "initial_holdings_note": "控制已有持仓，候选从空仓起步。",
        "accounts": [{
            "account_id": account, "opening_nav_cny": 30000,
            "opening_stock_market_value_cny": value,
            "closing_nav_cny": 29990, "net_profit_cny": -10, "net_return": -10 / 30000,
            "common_max_drawdown": 10 / 30000, "account_max_drawdown": 0.01,
            "mean_stock_exposure": 0.25, "transaction_fees_cny": 10,
            "private_field": "PRIVATE_COMPARISON_SENTINEL",
        } for account, value in [(CONTROL_ACCOUNT, 12500), (CANDIDATE_ACCOUNT, 0)]],
        "private_field": "PRIVATE_COMPARISON_SENTINEL",
    }


def test_two_account_publication_is_read_only_and_preserves_control(tmp_path, monkeypatch):
    import sqlite3

    def forbidden_account(*args, **kwargs):
        raise AssertionError("Account views only consume published documents")

    monkeypatch.setattr(sqlite3, "connect", forbidden_account)
    p3_root, p4_root = tmp_path / "p3", tmp_path / "p4"
    control, candidate = paper(), {**paper(), "account_id": CANDIDATE_ACCOUNT, "cash_cny": 25000}
    write(p3_root / "paper/status.json", control)
    write(p4_root / "paper/status.json", candidate)
    write(p3_root / "daily/status.json", daily())
    write(p4_root / "daily/status.json", {**daily(), "next_session": "2026-11-17"})
    write(p4_root / "comparison.json", comparison())
    write(p4_root / "research-view.json", {
        "stage": "PREPARING", "metrics": [], "candidate_decision": "待实际历史结果",
        "runtime_root": "PRIVATE_RESEARCH_SENTINEL",
    })
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    result = public_status(p3_root, p4_root)
    assert result["paper"] == control
    assert [(row["account_id"], row["cash_cny"]) for row in result["accounts"]] == [
        (CONTROL_ACCOUNT, 30000), (CANDIDATE_ACCOUNT, 25000),
    ]
    assert result["candidate_daily"]["next_session"] == "2026-11-17"
    assert result["daily"]["next_session"] == "2026-11-16"
    assert result["comparison"]["accounts"][1]["opening_stock_market_value_cny"] == 0
    assert "SENTINEL" not in json.dumps(result)
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


def test_missing_candidate_does_not_invent_account_or_comparison(tmp_path):
    write(tmp_path / "p3/paper/status.json", paper())
    result = public_status(tmp_path / "p3", tmp_path / "p4")
    assert [row["account_id"] for row in result["accounts"]] == [CONTROL_ACCOUNT]
    assert result["candidate_daily"] is result["comparison"] is result["p4_research"] is None


@pytest.mark.parametrize("field,value", [
    ("account_id", CONTROL_ACCOUNT), ("account_id", "unknown-account"),
    ("live_trading_enabled", True), ("broker_orders_enabled", True),
    ("online_auto_retraining", True), ("transaction_fees_cny", float("nan")),
])
def test_candidate_identity_and_controls_are_enforced(tmp_path, field, value):
    candidate = {**paper(), "account_id": CANDIDATE_ACCOUNT, field: value}
    write(tmp_path / "p4/paper/status.json", candidate)
    with pytest.raises(ValueError):
        public_status(tmp_path / "p3", tmp_path / "p4")


def test_candidate_requires_its_published_identity_and_separate_root(tmp_path):
    write(tmp_path / "p4/paper/status.json", paper())
    with pytest.raises(ValueError, match="ACCOUNT_ID"):
        public_status(tmp_path / "p3", tmp_path / "p4")
    with pytest.raises(ValueError, match="ROOT_ISOLATION"):
        public_status(tmp_path / "p3", tmp_path / "p3")


@pytest.mark.parametrize("delta", [
    {"common_sessions": 0}, {"start_session": "2026-02-30"}, {"accounts": []},
    {"state": "UNRECOGNIZED"}, {"initial_holdings_note": None},
])
def test_invalid_common_period_is_rejected(tmp_path, delta):
    write(tmp_path / "p4/comparison.json", {**comparison(), **delta})
    with pytest.raises(ValueError):
        public_status(tmp_path / "p3", tmp_path / "p4")


def test_account_exports_select_only_the_known_account_and_file(tmp_path):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from qtrade.research.personal_p3_web import install_routes

    p3_root, p4_root = tmp_path / "p3", tmp_path / "p4"
    for directory, data in [("control", b"CONTROL\n"), ("paper", b"CANDIDATE\n")]:
        path = p4_root / directory / "daily.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    app = fastapi.FastAPI()
    install_routes(app, p3_root, p4_root=p4_root, authorize=lambda: "synthetic-actor")
    client = TestClient(app)
    for account, data in [(CONTROL_ACCOUNT, b"CONTROL\n"), (CANDIDATE_ACCOUNT, b"CANDIDATE\n")]:
        response = client.get(f"/api/personal-p3/accounts/{account}/daily.csv")
        assert response.status_code == 200 and response.content == data
        assert f'{account}-daily.csv' in response.headers["content-disposition"]
        assert response.headers["cache-control"] == "no-store"
    for path in ["unknown/daily.csv", f"{CANDIDATE_ACCOUNT}/status.json",
                 f"{CANDIDATE_ACCOUNT}/missing.csv", f"{CANDIDATE_ACCOUNT}/trades.csv"]:
        assert client.get("/api/personal-p3/accounts/" + path).status_code == 404


@pytest.mark.parametrize("account,directory", [
    (CONTROL_ACCOUNT, "control"), (CANDIDATE_ACCOUNT, "paper"),
])
def test_account_csv_replacement_keeps_body_and_content_length_consistent(
    tmp_path, account, directory,
):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from qtrade.research.personal_p3_web import install_routes

    p3_root, p4_root = tmp_path / "p3", tmp_path / "p4"
    path = p4_root / directory / "daily.csv"
    path.parent.mkdir(parents=True)
    before, after = b"old\n", b"session,nav_cny\n2026-11-17,30001.0\n"
    path.write_bytes(before)
    replacement = path.with_name(".daily.csv.next")
    replacement.write_bytes(after)
    app = fastapi.FastAPI()
    install_routes(app, p3_root, p4_root=p4_root, authorize=lambda: "synthetic-actor")
    replacements = []

    async def replacing_app(scope, receive, send):
        async def replace_after_headers(message):
            if message["type"] == "http.response.start" and not replacements:
                replacement.replace(path)
                replacements.append(True)
            await send(message)

        await app(scope, receive, replace_after_headers)

    client = TestClient(replacing_app)
    url = f"/api/personal-p3/accounts/{account}/daily.csv"
    response = client.get(url)
    assert replacements == [True] and path.read_bytes() == after
    assert response.status_code == 200 and response.content == before
    assert int(response.headers["content-length"]) == len(response.content)
    assert response.headers["content-disposition"] == f'attachment; filename="{account}-daily.csv"'
    assert response.headers["cache-control"] == "no-store"
    subsequent = client.get(url)
    assert subsequent.content == after
    assert int(subsequent.headers["content-length"]) == len(after)


def observation_summary():
    return {
        "account_id": CONTROL_ACCOUNT, "account_config_id": "a" * 64,
        "completed_real_sessions": 1, "last_confirmed_session": "2026-11-16",
        "transaction_fees_cny": 25.13, "mean_stock_exposure": 0.41622727168738627,
    }


def publish_metric_fixture(tmp_path, *, summary=None, control=None, extra=None):
    control = control or {
        **paper(), "account_id": CONTROL_ACCOUNT, "account_config_id": "a" * 64,
        "completed_real_sessions": 1, "last_processed_session": "2026-11-16",
    }
    write(tmp_path / "p3/paper/status.json", control)
    write(tmp_path / "p4/observation.json", {
        "schema_version": "qtrade.personal-p4-observation.v1",
        "accounts": [observation_summary() if summary is None else summary],
        "live_trading_enabled": False, "broker_orders_enabled": False,
        "online_auto_retraining": False, **(extra or {}),
    })
    return control


def test_confirmed_observation_supplements_old_control_metrics_read_only(tmp_path, monkeypatch):
    import sqlite3

    def forbidden(*args, **kwargs):
        raise AssertionError("Metric supplementation must only consume published JSON")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    control = publish_metric_fixture(tmp_path)
    before = {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    result = public_status(tmp_path / "p3", tmp_path / "p4")
    assert result["paper"] == control
    assert result["accounts"][0]["transaction_fees_cny"] == 25.13
    assert result["accounts"][0]["mean_stock_exposure"] == 0.41622727168738627
    assert {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()} == before


def test_csv_publication_requires_the_matching_confirmed_prefix(tmp_path):
    summary = {**observation_summary(), "csv_rows": {"daily": 1, "trades": 5, "signals": 8}}
    control = publish_metric_fixture(tmp_path, summary=summary)
    root, observation = tmp_path / "p3", tmp_path / "p4"
    assert public_status(root, observation)["accounts"][0]["csv_through_session"] == "2026-11-16"
    write(root / "paper/status.json", {
        **control, "last_processed_session": "2026-11-17", "completed_real_sessions": 2,
    })
    assert "csv_through_session" not in public_status(root, observation)["accounts"][0]


@pytest.mark.parametrize("delta", [
    {"account_id": CANDIDATE_ACCOUNT}, {"account_config_id": "b" * 64},
    {"completed_real_sessions": 0}, {"completed_real_sessions": True},
    {"last_confirmed_session": "2026-11-13"}, {"last_confirmed_session": None},
    {"transaction_fees_cny": "25.13", "mean_stock_exposure": float("nan")},
])
def test_mismatched_or_invalid_observation_metrics_are_ignored(tmp_path, delta):
    publish_metric_fixture(tmp_path, summary={**observation_summary(), **delta})
    result = public_status(tmp_path / "p3", tmp_path / "p4")["accounts"][0]
    assert "transaction_fees_cny" not in result
    assert "mean_stock_exposure" not in result


@pytest.mark.parametrize("extra", [
    {"schema_version": "unknown"}, {"live_trading_enabled": True},
    {"accounts": [observation_summary(), observation_summary()]},
])
def test_untrusted_or_duplicate_observation_projection_cannot_fill_metrics(tmp_path, extra):
    publish_metric_fixture(tmp_path, extra=extra)
    result = public_status(tmp_path / "p3", tmp_path / "p4")["accounts"][0]
    assert "transaction_fees_cny" not in result


def test_native_metrics_remain_authoritative_and_missing_config_never_matches(tmp_path):
    control = {**paper(), "account_id": CONTROL_ACCOUNT, "account_config_id": "a" * 64,
               "completed_real_sessions": 1, "last_processed_session": "2026-11-16",
               "transaction_fees_cny": 26, "mean_stock_exposure": 0.4}
    publish_metric_fixture(tmp_path, control=control)
    result = public_status(tmp_path / "p3", tmp_path / "p4")["accounts"][0]
    assert result["transaction_fees_cny"] == 26 and result["mean_stock_exposure"] == 0.4
    control.pop("account_config_id")
    control.pop("transaction_fees_cny")
    control.pop("mean_stock_exposure")
    publish_metric_fixture(tmp_path, control=control)
    result = public_status(tmp_path / "p3", tmp_path / "p4")["accounts"][0]
    assert "transaction_fees_cny" not in result


def test_unstarted_candidate_supplements_zero_fees_and_unknown_mean(tmp_path):
    candidate = {**paper(), "account_id": CANDIDATE_ACCOUNT, "account_config_id": "b" * 64,
                 "last_processed_session": None}
    write(tmp_path / "p4/paper/status.json", candidate)
    write(tmp_path / "p4/observation.json", {
        "schema_version": "qtrade.personal-p4-observation.v1",
        "live_trading_enabled": False, "broker_orders_enabled": False,
        "online_auto_retraining": False,
        "accounts": [{"account_id": CANDIDATE_ACCOUNT, "account_config_id": "b" * 64,
                      "completed_real_sessions": 0, "last_confirmed_session": None,
                      "transaction_fees_cny": 0, "mean_stock_exposure": None}],
    })
    result = public_status(tmp_path / "p3", tmp_path / "p4")["accounts"][0]
    assert result["transaction_fees_cny"] == 0
    assert result["mean_stock_exposure"] is None


def published_coverage():
    return {"session": "2026-11-16", "actual_observed_symbols": 94,
            "expected_symbols": 100, "observed_at": "2026-11-16T18:25:00+08:00"}


def test_published_candidate_coverage_keeps_source_date_separate_from_account_session(tmp_path):
    write(tmp_path / "p4/paper/status.json", {**paper(), "account_id": CANDIDATE_ACCOUNT})
    write(tmp_path / "p4/daily/status.json", {
        **daily(), "last_source_session": "2026-11-16", "observed_symbols": 94,
        "total_symbols": 100,
        "last_completed_coverage": {**published_coverage(), "private_path": "PRIVATE_SENTINEL"},
    })
    result = public_status(tmp_path / "p3", tmp_path / "p4")
    assert result["candidate_daily"]["last_completed_coverage"] == published_coverage()
    assert result["candidate_daily"]["session"] is None
    assert result["accounts"][0]["completed_real_sessions"] == 0
    assert "SENTINEL" not in json.dumps(result)


@pytest.mark.parametrize("delta", [
    {"session": "2026-02-30"}, {"session": "2026-11-17"},
    {"actual_observed_symbols": True}, {"actual_observed_symbols": 101},
    {"expected_symbols": 0}, {"observed_at": "2026-11-16T18:25:00"},
])
def test_invalid_published_completed_coverage_is_rejected(tmp_path, delta):
    write(tmp_path / "daily/status.json", {
        **daily(), "last_source_session": "2026-11-16",
        "last_completed_coverage": {**published_coverage(), **delta},
    })
    with pytest.raises(ValueError):
        public_status(tmp_path)
