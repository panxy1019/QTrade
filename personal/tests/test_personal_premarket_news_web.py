import json
import os
from datetime import datetime
from pathlib import Path
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.staticfiles import StaticFiles

from qtrade.api import research_workflow as auth
from qtrade.research.personal_p3_web import install_routes
from qtrade.research.personal_premarket_news_web import NEWS_PATH, news_view, install_news_route


ITEM_ID = "a" * 64
NOW = datetime.fromisoformat("2023-02-01T09:15:00+08:00")


def snapshot():
    return {
        "schema_version": "qtrade.personal-premarket-news.v1",
        "session": "2023-02-01",
        "status": "PARTIAL",
        "window_start": "2023-01-31T15:00:00+08:00",
        "cutoff_at": "2023-02-01T08:52:00+08:00",
        "observed_at": "2023-02-01T08:52:00+08:00",
        "decision_deadline_at": "2023-02-01T09:00:00+08:00",
        "collection_mode": "SCHEDULED",
        "point_in_time_at_cutoff": True,
        "advisory_only": True,
        "headlines_truncated": 0,
        "sources": [
            {"id": "test", "label": "合成来源", "url": "https://news.example.org/feed", "status": "OK",
             "observed_at": "2023-02-01T08:51:00+08:00", "fetched_count": 2,
             "in_window_count": 1, "undated_count": 0, "error_code": None},
            {"id": "failing", "label": "失败来源", "url": "https://other.example.org/feed", "status": "FAILED",
             "observed_at": None, "fetched_count": 0, "in_window_count": 0, "undated_count": 0,
             "error_code": "NETWORK_TIMEOUT"},
        ],
        "items": [
            {"id": ITEM_ID, "title": "<strong>合成公告</strong><script>隐藏内容</script>", "source_id": "test",
             "url": "https://news.example.org/notice", "published_at": "2023-01-31T22:50:00+08:00",
             "first_observed_at": "2023-02-01T08:51:00+08:00", "topics": ["macro"],
             "risk_tags": ["政策事件"], "unused_storage_path": "/private/irrelevant"},
        ],
        "topics": [{"id": "macro", "label": "宏观政策", "count": 1, "item_ids": [ITEM_ID]}],
    }


def write(root: Path, value: dict):
    pending = root / "new.json"
    pending.write_text(json.dumps(value), encoding="utf8")
    pending.replace(root / "latest.json")


def health(root: Path, **changes):
    data = {
        "status": "MISSED_WINDOW",
        "observed_at": "2023-02-01T09:14:50+08:00",
        "calendar_sha256": "c" * 64,
        "calendar_valid_through": "2023-12-31",
        "missed_session": "2023-02-01",
        "next_collection_at": "2023-02-02T08:50:00+08:00",
        "target_session": "2023-02-02",
        **changes,
    }
    (root / "health.json").write_text(json.dumps(data), encoding="utf8")


def test_missed_window_is_distinct_even_without_a_snapshot(tmp_path):
    health(tmp_path, private_path="/private/not-public")
    view = news_view(tmp_path, now=NOW)
    assert view["state"] == "WAITING" and view["snapshot"] is None
    assert view["schedule"] == {
        "state": "MISSED_WINDOW",
        "observed_at": "2023-02-01T09:14:50+08:00",
        "calendar_valid_through": "2023-12-31",
        "missed_session": "2023-02-01",
        "next_collection_at": "2023-02-02T08:50:00+08:00",
        "target_session": "2023-02-02",
    }
    write(tmp_path, snapshot())
    assert news_view(tmp_path, now=NOW)["schedule"] is None  # concurrent publish wins
    health(tmp_path, observed_at="2023-02-02T09:14:50+08:00", missed_session="2023-02-02",
           next_collection_at="2023-02-03T08:50:00+08:00", target_session="2023-02-03")
    view = news_view(tmp_path, now=datetime.fromisoformat("2023-02-02T09:15:00+08:00"))
    assert view["snapshot"]["freshness"] == "HISTORICAL"
    assert view["schedule"]["missed_session"] == "2023-02-02"


def test_sealed_schedule_requires_a_matching_current_snapshot(tmp_path):
    health(tmp_path, status="SEALED", last_sealed_session="2023-02-01")
    assert news_view(tmp_path, now=NOW)["schedule"] is None
    write(tmp_path, snapshot())
    assert news_view(tmp_path, now=NOW)["schedule"]["state"] == "SEALED"
    health(tmp_path, status="SEALED", last_sealed_session="2023-01-31")
    assert news_view(tmp_path, now=NOW)["schedule"] is None


def test_due_claim_expires_at_deadline_before_next_heartbeat(tmp_path):
    health(tmp_path, status="DUE", observed_at="2023-02-01T08:59:59+08:00",
           next_collection_at="2023-02-01T08:50:00+08:00", target_session="2023-02-01")
    view = news_view(tmp_path, now=datetime.fromisoformat("2023-02-01T09:00:00+08:00"))
    assert view["state"] == "WAITING" and view["schedule"] is None


@pytest.mark.parametrize(("state", "clock", "next_day"), [
    ("WAITING_FOR_COLLECTION", "08:49:15", "2023-02-01"),
    ("DUE", "08:50:15", "2023-02-01"),
    ("NO_CONFIRMED_SESSION", "09:15:00", "2023-02-02"),
    ("CALENDAR_OUTSIDE_COVERAGE", "09:15:00", None),
])
def test_current_schedule_projects_only_valid_time_and_horizon(tmp_path, state, clock, next_day):
    observed = "2023-02-01T" + clock + "+08:00"
    health(tmp_path, status=state, observed_at=observed, target_session=next_day,
           next_collection_at=f"{next_day}T08:50:00+08:00" if next_day else None,
           calendar_valid_through="2023-12-31" if next_day else "2023-01-31")
    projection = news_view(tmp_path, now=datetime.fromisoformat(observed))["schedule"]
    assert projection["state"] == state
    assert projection["target_session"] == next_day
    assert projection["missed_session"] is None


@pytest.mark.parametrize("changes", [
    {"observed_at": "2023-02-01T09:13:29+08:00"},
    {"observed_at": "2023-02-01T09:16:00+08:00"},
    {"observed_at": "2023-02-01T09:14:59"},
    {"target_session": "2023-02-03"},
    {"next_collection_at": "2023-02-02T08:49:00+08:00"},
    {"missed_session": "2023-01-31"},
    {"status": ["SEALED"]},
    {"status": "CALENDAR_OUTSIDE_COVERAGE"},
    {"calendar_sha256": "file:///not-a-pin"},
])
def test_stale_malformed_or_inconsistent_health_does_not_mask_snapshot(tmp_path, changes):
    health(tmp_path, **changes)
    assert news_view(tmp_path, now=NOW)["schedule"] is None
    write(tmp_path, snapshot())
    view = news_view(tmp_path, now=NOW)
    assert view["state"] == "READY" and view["schedule"] is None


def test_corrupt_oversized_and_linked_health_are_ignored(tmp_path):
    write(tmp_path, snapshot())
    path = tmp_path / "health.json"
    for content in ("not JSON", '{"status": "DUE", "status": "SEALED"}', " " * 4097):
        path.write_text(content, encoding="utf8")
        assert news_view(tmp_path, now=NOW)["schedule"] is None
    health(tmp_path, observed_at="2023-02-02T09:14:50+08:00", missed_session="2023-02-02",
           next_collection_at="2023-02-03T08:50:00+08:00", target_session="2023-02-03")
    tomorrow = datetime.fromisoformat("2023-02-02T09:15:00+08:00")
    assert news_view(tmp_path, now=tomorrow)["schedule"]["state"] == "MISSED_WINDOW"
    supplied = tmp_path / "unrelated.json"
    path.rename(supplied)
    os.link(supplied, path)
    assert news_view(tmp_path, now=tomorrow)["schedule"] is None
    path.unlink()
    try:
        path.symlink_to(supplied)
    except OSError:
        return  # The platform may require privileges to create symlinks.
    assert news_view(tmp_path, now=tomorrow)["schedule"] is None


def test_news_projection_preserves_source_clocks_and_read_only_links(tmp_path):
    value = snapshot()
    value["sources"][0].update(out_of_scope_count=1)
    write(tmp_path, value)
    result = news_view(tmp_path, now=NOW)["snapshot"]
    assert result["freshness"] == "CURRENT"
    assert result["status"] == "PARTIAL"
    assert result["topics"][0]["count"] == 1
    assert result["sources"][1]["error_code"] == "NETWORK_TIMEOUT"
    assert result["sources"][0]["out_of_scope_count"] == 1
    assert result["sources"][1]["out_of_scope_count"] is None
    assert result["items"][0]["title"] == "合成公告"
    assert result["items"][0]["url"] == "https://news.example.org/notice"
    assert result["items"][0]["published_at"] == "2023-01-31T22:50:00+08:00"
    assert result["items"][0]["first_observed_at"] == "2023-02-01T08:51:00+08:00"
    assert "unused_storage_path" not in result["items"][0]


@pytest.mark.parametrize("url", [
    "javascript:alert(1)",
    "http://news.example.org/notice",
    "https://news.example.org.evil.example/path",
    "https://user@news.example.org/path",
    "https://news.example.org\\evil.example/path",
])
def test_invalid_or_cross_origin_item_link_is_omitted(tmp_path, url):
    value = snapshot()
    value["items"][0]["url"] = url
    write(tmp_path, value)
    assert news_view(tmp_path, now=NOW)["snapshot"]["items"][0]["url"] is None


def test_missing_not_configured_and_historical_are_distinct(tmp_path):
    assert news_view(None, now=NOW)["state"] == "NOT_CONFIGURED"
    assert news_view(tmp_path, now=NOW)["state"] == "WAITING"
    write(tmp_path, snapshot())
    historical = news_view(tmp_path, now=datetime.fromisoformat("2023-02-02T08:15:00+08:00"))["snapshot"]
    assert historical["session"] == "2023-02-01" and historical["freshness"] == "HISTORICAL"


def test_retrospective_probe_keeps_its_late_observation_clock(tmp_path):
    value = snapshot()
    value.update(collection_mode="PROBE", point_in_time_at_cutoff=False, observed_at="2023-02-01T18:30:00+08:00",
                 cutoff_at=value["decision_deadline_at"])
    value["items"][0].update(first_observed_at=value["observed_at"])
    write(tmp_path, value)
    assert news_view(tmp_path, now=datetime.fromisoformat("2023-02-01T18:40:00+08:00"))["snapshot"]["freshness"] == "PROBE"


@pytest.mark.parametrize("bad_clock", [
    "2023-01-31",
    "2023-01-31T18:00:00",
    "2023-02-01T09:10:00+08:00",
])
def test_undated_naive_and_post_cutoff_items_rejected(tmp_path, bad_clock):
    value = snapshot()
    value["items"][0]["published_at"] = bad_clock
    write(tmp_path, value)
    with pytest.raises(ValueError):
        news_view(tmp_path, now=NOW)


def test_pending_publication_and_duplicate_keys_fail_validation(tmp_path):
    write(tmp_path, snapshot())
    with pytest.raises(ValueError):
        news_view(tmp_path, now=datetime.fromisoformat("2023-02-01T08:15:00+08:00"))
    (tmp_path / "latest.json").write_text('{"session": "2023-02-01","session": "2023-02-02"}', encoding="utf8")
    with pytest.raises(ValueError):
        news_view(tmp_path, now=NOW)


def test_truncation_changes_coverage_even_if_sources_succeed(tmp_path):
    value = snapshot()
    value["sources"] = value["sources"][:1]
    value["headlines_truncated"] = 1
    write(tmp_path, value)
    assert news_view(tmp_path, now=NOW)["snapshot"]["status"] == "PARTIAL"


def test_auth_and_static_mount_with_atomic_news_replacement(tmp_path, monkeypatch):
    app = FastAPI()
    static, p3, news = (tmp_path / subdir for subdir in ("static", "p3", "news"))
    for path in (static, p3, news):
        path.mkdir()
    (static / "index.html").write_text("original personal page", encoding="utf8")
    app.mount("/", StaticFiles(directory=static, html=True))
    install_routes(app, p3, authorize=auth.actor)
    install_news_route(app, news, authorize=auth.actor, isolated_from=(static, p3))
    with TestClient(app) as client:
        assert client.get(NEWS_PATH).status_code == 401
        monkeypatch.setenv("QTRADE_RESEARCH_USER", "NEWS_UI_TEST_ONLY")
        monkeypatch.setenv("QTRADE_RESEARCH_COOKIE_NAME", "news_ui_test_cookie")
        monkeypatch.setenv("QTRADE_RESEARCH_SESSION_AUDIENCE", "news-ui-test")
        monkeypatch.setenv("QTRADE_RESEARCH_SESSION_KEY", "TEST_ONLY".ljust(40, "_"))
        client.cookies.set(auth.cookie_name(), auth._session("NEWS_UI_TEST_ONLY", int(time.time()) + 60))

        assert client.get(NEWS_PATH).json()["state"] == "WAITING"
        value = snapshot()
        write(news, value)
        first = client.get(NEWS_PATH)
        assert first.headers["Cache-Control"] == "no-store"
        assert first.json()["snapshot"]["items"][0]["title"] == "合成公告"
        value["items"][0]["title"] = "另一份完整快照"
        write(news, value)
        assert client.get(NEWS_PATH).json()["snapshot"]["items"][0]["title"] == "另一份完整快照"
        assert client.get("/api/personal-p3/status").json()["paper"] is None
        assert client.get("/api/personal-p3/metrics.csv").status_code == 404
        assert client.get("/").text == "original personal page"

        (news / "latest.json").write_text("not JSON", encoding="utf8")
        error = client.get(NEWS_PATH)
        assert error.status_code == 503 and error.json() == {"detail": "NEWS_SNAPSHOT_UNAVAILABLE"}
        assert error.headers["Cache-Control"] == "no-store"


def test_refuses_parent_or_nested_runtime_and_latest_hardlink(tmp_path):
    protected = tmp_path / "account"
    protected.mkdir()
    with pytest.raises(ValueError, match="ISOLATION"):
        install_news_route(FastAPI(), tmp_path, authorize=lambda: "test", isolated_from=(protected,))
    with pytest.raises(ValueError, match="ISOLATION"):
        install_news_route(FastAPI(), protected / "news", authorize=lambda: "test", isolated_from=(protected,))
    news = tmp_path / "news"
    news.mkdir()
    original = protected / "snapshot.json"
    original.write_text(json.dumps(snapshot()), encoding="utf8")
    os.link(original, news / "latest.json")
    with pytest.raises(ValueError, match="NEWS_FILE_TYPE"):
        news_view(news, now=NOW)
