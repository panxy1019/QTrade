import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from qtrade.api import data_service as api

NOW = datetime(2026, 11, 2, 10, tzinfo=UTC)


def publish(root, name, value):
    raw = json.dumps({**api.AUTHORITY, "schema_version": f"qtrade.unified-daily.{name}.v1",
                      **value}).encode()
    (root / f"{name}.json").write_bytes(raw)
    return sha256(raw).hexdigest()


@pytest.fixture
def public(tmp_path):
    tmp_path = tmp_path / "public"
    tmp_path.mkdir()
    catalog_hash = publish(tmp_path, "catalog", {"universe_count": 4422, "directory_count": 5564,
                           "members_sha256": "d"*64, "sources": [],
                           "version_id": "new-qualified", "data_end": "2026-11-02"})
    publish(tmp_path, "current", {"version_id": "new-qualified", "data_end": "2026-11-02",
            "qualified_at": NOW.isoformat(), "universe_count": 4422,
            "catalog_sha256": catalog_hash, "manifest_sha256": "a"*64,
            "acceptance_sha256": "b"*64, "contract_sha256": "c"*64,
            "dataset_root": "/not-readable", "extra": "not-published"})
    publish(tmp_path, "health", {"service": "unified-stock-daily", "state": "WAITING",
            "generated_at": NOW.isoformat(), "heartbeat_at": NOW.isoformat(),
            "heartbeat_ttl_seconds": 60, "target_day": "2026-11-02",
            "expected_complete_day": "2026-11-02",
            "last_qualified_day": "2026-11-02", "current_version_id": "new-qualified",
            "attempt_total": 1, "target_attempts": 1, "consecutive_failures": 0,
            "mode": "data_only", "live_trading_enabled": False,
            "historical_pit_certified": False})
    return tmp_path


def test_readonly_pins_and_no_dataset_path_following(public):
    value = api.snapshot(public, now=NOW)
    assert value["heartbeat"]["state"] == "FRESH" and value["data_state"] == "CURRENT"
    assert value["catalog"]["universe_count"] == 4422
    assert not value["issues"] and "dataset_root" not in value["current"]
    assert "extra" not in value["current"]
    assert api.snapshot(public, now=NOW + timedelta(seconds=61))["heartbeat"]["state"] == "STALE"


def test_missing_initial_head_is_not_green_even_if_collector_running(public):
    (public / "current.json").unlink()
    (public / "catalog.json").unlink()
    value = api.snapshot(public, now=NOW)
    assert value["data_state"] == "NO_QUALIFIED_CURRENT"
    assert value["current"] is None and value["catalog"] is None
    assert value["issues"] == ["CURRENT_MISSING", "CATALOG_MISSING"]


@pytest.mark.parametrize("change", ["hash", "count", "version", "day", "future", "authority",
                                     "malformed", "relative"])
def test_invalid_or_unbound_publications_are_explicit(public, change):
    if change == "relative":
        assert api.snapshot(type(public)("public"), now=NOW)["issues"] == [
            "PUBLIC_ROOT_UNCONFIGURED"]
        return
    name = "catalog" if change in {"hash", "count"} else "health"
    path = public / f"{name}.json"
    value = json.loads(path.read_bytes())
    if change == "hash":
        path.write_bytes(path.read_bytes() + b"\n")
    elif change == "malformed":
        path.write_text("not json")
    else:
        value.update({"count": {"universe_count": 4421}, "version": {"current_version_id": "old"},
                      "day": {"last_qualified_day": "2026-10-29"},
                      "future": {"heartbeat_at": (NOW + timedelta(seconds=1)).isoformat()},
                      "authority": {"live_trading_enabled": True}}[change])
        path.write_text(json.dumps(value))
    result = api.snapshot(public, now=NOW)
    assert result["data_state"] == "UNVERIFIED" and result["issues"]
    if name == "health" and change in {"future", "authority", "malformed"}:
        assert result["heartbeat"]["state"] == "UNKNOWN"


def test_new_target_keeps_old_accepted_head_explicitly_behind(public):
    path = public / "health.json"
    value = json.loads(path.read_bytes())
    value["expected_complete_day"] = "2026-11-03"
    path.write_text(json.dumps(value))
    result = api.snapshot(public, now=NOW)
    assert result["data_state"] == "BEHIND_TARGET"
    assert result["current"]["version_id"] == "new-qualified"


@pytest.mark.parametrize("key,value", [("universe_count", 4421), ("version_id", "other"),
                                      ("data_end", "2026-10-29")])
def test_catalog_identity_must_match_even_with_updated_physical_hash(public, key, value):
    catalog_path, current_path = public / "catalog.json", public / "current.json"
    catalog = json.loads(catalog_path.read_bytes())
    catalog[key] = value
    catalog_path.write_text(json.dumps(catalog))
    current = json.loads(current_path.read_bytes())
    current["catalog_sha256"] = sha256(catalog_path.read_bytes()).hexdigest()
    current_path.write_text(json.dumps(current))
    result = api.snapshot(public, now=NOW)
    assert result["data_state"] == "UNVERIFIED"
    assert result["issues"] == ["CURRENT_CATALOG_MISMATCH"]


def test_unqualified_planned_progress_is_not_an_accepted_count(public):
    (public / "current.json").unlink()
    (public / "catalog.json").unlink()
    path = public / "health.json"
    health = json.loads(path.read_bytes())
    health.update(current_version_id=None, last_qualified_day=None, progress={
        "completed": 20, "total": 4423, "failed": 1, "planned_stock_count": 4422,
        "directory_stock_count": 5564, "benchmark_count": 1})
    path.write_text(json.dumps(health))
    result = api.snapshot(public, now=NOW)
    assert result["health"]["progress"]["planned_stock_count"] == 4422
    assert result["data_state"] == "NO_QUALIFIED_CURRENT" and result["current"] is None


@pytest.mark.parametrize("reported,binding", [(None, "UNBOUND"),
    ("2026-11-01", "OTHER_DAY"), ("2026-11-02", "CURRENT_TARGET")])
def test_progress_needs_its_own_day_binding(public, reported, binding):
    path = public / "health.json"
    health = json.loads(path.read_bytes())
    health.update(state="BLOCKED", progress_target_day=reported,
                  progress={"completed": 4423, "total": 4423, "phase": "QUALIFIED"})
    path.write_text(json.dumps(health))
    result = api.snapshot(public, now=NOW)
    assert result["progress_view"]["binding"] == binding
    assert result["progress_view"]["last_reported"]["completed"] == 4423
    assert (result["progress_view"]["current"] is not None) == (binding == "CURRENT_TARGET")
    assert result["health"]["state"] == "BLOCKED"


def test_invalid_progress_day_does_not_pass_public_health(public):
    path = public / "health.json"
    health = json.loads(path.read_bytes())
    health["progress_target_day"] = "2026-02-30"
    path.write_text(json.dumps(health))
    assert api.snapshot(public, now=NOW)["health"] is None


def checkpoint(public, *, completed=65, day="2026-11-02"):
    value = {"schema_version": "qtrade.unified-daily.schedule.v1",
             "last_observed_at": NOW.isoformat(), "targets": {day: {"symbol_checkpoint": {
                 "target_day": day, "dataset_id": "a" * 64, "contract_sha256": "b" * 64,
                 "receipts_sha256": "c" * 64, "completed": completed, "total": 4423}}}}
    path = public.parent / "schedule/state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path, value


def test_dated_checkpoint_supplies_current_counts_and_preserves_unbound_health(public):
    path = public / "health.json"
    health = json.loads(path.read_bytes())
    health["progress"] = {"completed": 4423, "total": 4423, "phase": "QUALIFIED"}
    path.write_text(json.dumps(health))
    state, _ = checkpoint(public)
    before = {item: item.read_bytes() for item in [path, state, public / "current.json", public / "catalog.json"]}
    value = api.snapshot(public, now=NOW)
    assert value["health"]["progress_target_day"] == "2026-11-02"
    assert value["progress_view"]["current"] == {"completed": 65, "total": 4423, "phase": None}
    assert value["progress_view"]["last_reported"] == {"completed": 4423, "total": 4423, "phase": "QUALIFIED"}
    assert value["progress_view"]["last_reported_day"] is None
    assert value["health"]["progress_last_reported_day"] is None
    assert value["health"]["progress_source"] == "SCHEDULE_SYMBOL_CHECKPOINT"
    assert value["health"]["progress_source_sha256"] == sha256(state.read_bytes()).hexdigest()
    assert value["data_state"] == "CURRENT"
    assert all(item.read_bytes() == raw for item, raw in before.items())


def test_zero_completed_is_a_valid_dated_checkpoint(public):
    checkpoint(public, completed=0)
    value = api.snapshot(public, now=NOW)
    assert value["progress_view"]["binding"] == "CURRENT_TARGET"
    assert value["progress_view"]["current"]["completed"] == 0


@pytest.mark.parametrize("change", ["old_day", "wrong_key_day", "missing", "partial", "schema",
                                   "future", "bad_hash", "negative", "over_total", "empty_total",
                                   "malformed", "oversized"])
def test_invalid_or_old_checkpoint_preserves_unknown_progress_date(public, change):
    path, value = checkpoint(public)
    report = value["targets"]["2026-11-02"]["symbol_checkpoint"]
    if change == "old_day":
        value["targets"] = {"2026-11-01": {"symbol_checkpoint": {**report, "target_day": "2026-11-01"}}}
    elif change == "wrong_key_day":
        report["target_day"] = "2026-11-01"
    elif change == "partial":
        del report["receipts_sha256"]
    elif change == "schema":
        value["schema_version"] = "old"
    elif change == "future":
        value["last_observed_at"] = (NOW + timedelta(seconds=1)).isoformat()
    elif change == "bad_hash":
        report["contract_sha256"] = "unknown"
    elif change == "negative":
        report["completed"] = -1
    elif change == "over_total":
        report["completed"] = 4424
    elif change == "empty_total":
        report.update(total=0, completed=0)
    path.write_text(json.dumps(value))
    if change == "missing":
        path.unlink()
    elif change == "malformed":
        path.write_text("{")
    elif change == "oversized":
        path.write_bytes(b" " * (api.LIMIT + 1))
    result = api.snapshot(public, now=NOW)
    assert result["health"] is not None
    assert result["progress_view"]["binding"] == "UNBOUND"
    assert result["progress_view"]["current"] is None
    assert "progress_source" not in result["health"]


def test_existing_explicit_health_binding_retains_original_progress(public):
    path = public / "health.json"
    health = json.loads(path.read_bytes())
    health.update(progress_target_day="2026-11-02", progress={"completed": 70, "total": 4423, "phase": "IN_PROGRESS"})
    path.write_text(json.dumps(health))
    checkpoint(public, completed=65)
    value = api.snapshot(public, now=NOW)
    assert value["progress_view"]["current"]["completed"] == 70
    assert value["progress_view"]["last_reported"]["completed"] == 70
    assert value["progress_view"]["last_reported_day"] == "2026-11-02"
    assert "progress_source" not in value["health"]


def test_day_rollover_never_relabels_prior_checkpoint(public):
    checkpoint(public)
    path = public / "health.json"
    health = json.loads(path.read_bytes())
    health.update(target_day="2026-11-03", expected_complete_day="2026-11-03")
    path.write_text(json.dumps(health))
    value = api.snapshot(public, now=NOW)
    assert value["progress_view"]["binding"] == "UNBOUND"
    assert value["progress_view"]["current"] is None


def test_dated_checkpoint_is_delivered_through_normal_http_entry(public, monkeypatch):
    checkpoint(public, completed=125)
    monkeypatch.setenv(api.PUBLIC_ROOT_ENV, str(public))
    app = FastAPI()
    app.include_router(api.router)
    response = TestClient(app).get("/data-service")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    value = response.json()
    assert value["health"]["progress_target_day"] == "2026-11-02"
    assert value["health"]["progress"]["completed"] == 125
    assert value["progress_view"]["binding"] == "CURRENT_TARGET"


def test_bounded_read_and_route_no_store_no_write(public, monkeypatch):
    (public / "catalog.json").write_bytes(b" " * (api.LIMIT + 1))
    monkeypatch.setenv(api.PUBLIC_ROOT_ENV, str(public))
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)
    response = client.get("/data-service")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.json()["files"]["catalog"]["state"] == "INVALID"
    assert client.post("/data-service", json={}).status_code == 405
    monkeypatch.delenv(api.PUBLIC_ROOT_ENV)
    assert client.get("/data-service").json()["issues"] == ["PUBLIC_ROOT_UNCONFIGURED"]


def test_vercel_route_is_mounted_without_cdn_cache_or_fallback(monkeypatch):
    from qtrade.api.vercel import app

    monkeypatch.delenv(api.PUBLIC_ROOT_ENV, raising=False)
    response = TestClient(app).get("/api?route=/data-service")
    assert response.status_code == 200
    assert response.json()["issues"] == ["PUBLIC_ROOT_UNCONFIGURED"]
    assert response.headers["cache-control"] == "no-store"
    assert "vercel-cdn-cache-control" not in response.headers


def quality():
    return {"candidate_count": 100, "source_status_observed_count": 99, "suspended_count": 2,
            "price_pair_or_confirmed_suspension_count": 99,
            "source_status_observation_fraction": 0.99, "price_pair_or_suspension_fraction": 0.99,
            "minimum_fraction": 0.99, "missing_status_symbols": ["sh.600001"],
            "missing_price_basis_symbols": ["sh.600002"], "passed": True,
            "classification": "FULL_REQUEST_COVERAGE_WITH_EXPLICIT_DAY_LOCAL_EXCLUSIONS"}


def test_candidate_alias_and_quality_summary_preserve_explicit_gaps(public):
    path = public / "current.json"
    current = json.loads(path.read_bytes())
    current.update(daily_counts={"candidate": 100, "score_eligible": 97},
                   current_session_quality=quality())
    path.write_text(json.dumps(current))
    result = api.snapshot(public, now=NOW)
    assert result["data_state"] == "CURRENT"
    assert result["current"]["daily_counts"] == {"candidates": 100, "score_eligible": 97}
    q = result["current"]["current_session_quality"]
    assert q["missing_status_count"] == q["missing_price_basis_count"] == 1
    assert "missing_status_symbols" not in q and "missing_price_basis_symbols" not in q


@pytest.mark.parametrize("change", [{"source_status_observation_fraction": float("nan")},
    {"source_status_observation_fraction": True}, {"passed": 1}, {"passed": False},
    {"minimum_fraction": 0.98}, {"price_pair_or_suspension_fraction": 1},
    {"missing_status_symbols": []}])
def test_invalid_day_quality_is_not_shown_as_qualified(public, change):
    path = public / "current.json"
    current = json.loads(path.read_bytes())
    current["current_session_quality"] = {**quality(), **change}
    path.write_text(json.dumps(current))
    result = api.snapshot(public, now=NOW)
    assert result["files"]["current"]["state"] == "INVALID"
    assert result["data_state"] == "UNVERIFIED" and result["current"] is None


def test_conflicting_candidate_alias_is_invalid(public):
    path = public / "current.json"
    current = json.loads(path.read_bytes())
    current["daily_counts"] = {"candidate": 100, "candidates": 101}
    path.write_text(json.dumps(current))
    assert api.snapshot(public, now=NOW)["files"]["current"]["state"] == "INVALID"


@pytest.mark.parametrize("state", ["WAITING_VENDOR", "WAITING_SOURCE", "WAITING_DAILY_BUDGET",
                                 "BLOCKED_PROVIDER_OR_TRANSPORT_STOP"])
def test_continuous_wait_states_keep_readable_qualified_head(public, state):
    path = public / "health.json"
    health = json.loads(path.read_bytes())
    health["state"] = state
    path.write_text(json.dumps(health))
    result = api.snapshot(public, now=NOW)
    assert result["health"]["state"] == state
    assert result["heartbeat"]["state"] == "FRESH"
    assert result["data_state"] == "CURRENT"
    assert not result["issues"]


@pytest.mark.parametrize("state", sorted(api.CALENDAR_BOUNDARY_STATES))
def test_calendar_boundary_keeps_head_and_unknown_expected_day(public, state):
    path = public / "health.json"
    health = json.loads(path.read_bytes())
    health.update(state=state, target_day=None, expected_complete_day=None)
    path.write_text(json.dumps(health))
    result = api.snapshot(public, now=NOW)
    assert result["data_state"] == "CALENDAR_UNAVAILABLE"
    assert result["health"]["expected_complete_day"] is None
    assert result["current"]["data_end"] == "2026-11-02"
    assert result["catalog"]["universe_count"] == 4422
    assert result["heartbeat"]["state"] == "FRESH"
    assert not result["issues"]


def test_ordinary_wait_still_requires_expected_day(public):
    path = public / "health.json"
    health = json.loads(path.read_bytes())
    health["expected_complete_day"] = None
    path.write_text(json.dumps(health))
    result = api.snapshot(public, now=NOW)
    assert result["health"] is None
    assert result["data_state"] == "UNVERIFIED"
