"""Project the separate premarket collector's latest snapshot as read-only JSON."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Callable
from unicodedata import category
from urllib.parse import urlsplit

from qtrade.research.personal.identity import disjoint
from qtrade.research.qlib_core.contract import plain_path


VIEW_SCHEMA = "qtrade.personal-premarket-news-view.v1"
SNAPSHOT_SCHEMA = "qtrade.personal-premarket-news.v1"
NEWS_PATH = "/api/personal-research/premarket-news"
SHANGHAI = timezone(timedelta(hours=8))
MAX_BYTES = 512 * 1024
HEALTH_MAX_BYTES = 4096
HEALTH_MAX_AGE = timedelta(seconds=90)
COLLECTION_START = time(8, 50)
COLLECTION_DEADLINE = time(9)
SCHEDULE_STATES = {
    "WAITING_FOR_COLLECTION", "DUE", "MISSED_WINDOW", "SEALED",
    "NO_CONFIRMED_SESSION", "CALENDAR_OUTSIDE_COVERAGE",
}


class _PlainText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.hidden = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == self.hidden:
            self.hidden = None

    def handle_data(self, data: str) -> None:
        if self.hidden is None:
            self.parts.append(data)


def _text(value: Any, limit: int) -> str:
    if type(value) is not str or len(value) > 4096:
        raise ValueError("NEWS_TEXT")
    parser = _PlainText()
    parser.feed(value)
    parser.close()
    safe = "".join(char for char in " ".join(parser.parts)
                   if category(char) not in {"Cc", "Cf", "Cs"} or char.isspace())
    safe = " ".join(safe.split())
    if not safe:
        raise ValueError("NEWS_EMPTY_TEXT")
    return safe[:limit]


def _https(value: Any, host: str | None = None) -> str | None:
    if type(value) is not str or len(value) > 2048 or "\\" in value or any(
        char.isspace() or category(char) in {"Cc", "Cf", "Cs"} for char in value
    ):
        return None
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname or ""
        if (
            parsed.scheme != "https"
            or not re.fullmatch(r"[a-z0-9.-]+\.[a-z][a-z0-9-]*", hostname)
            or parsed.netloc.lower() not in {hostname, hostname + ":443"}
            or (host is not None and host != hostname)
        ):
            return None
    except ValueError:
        return None
    return value


def _object(value: Any) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError("NEWS_OBJECT")
    return value


def _list(value: Any, limit: int) -> list[Any]:
    if type(value) is not list or len(value) > limit:
        raise ValueError("NEWS_LIST")
    return value


def _clock(value: Any) -> datetime:
    if type(value) is not str or len(value) > 48 or "T" not in value:
        raise ValueError("NEWS_CLOCK")
    moment = datetime.fromisoformat(value)
    if moment.utcoffset() is None:
        raise ValueError("NEWS_CLOCK_ZONE")
    return moment.astimezone(SHANGHAI)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("NEWS_DUPLICATE_FIELD")
    return value


def _open_fixed_file(root: Path, name: str) -> int:
    path = root / name
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if os.name == "posix":
        # Open the fixed leaf relative to the directory descriptor. A replaced
        # JSON artifact yields one complete old or new file, with no alias follow.
        directory = os.open(root, flags | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            return os.open(path.name, flags | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
        finally:
            os.close(directory)
    plain_path(path, exists=False)
    return os.open(path, flags)


def _read_fixed_file(root: Path, name: str, max_bytes: int) -> dict[str, Any] | None:
    if plain_path(root, exists=False) != root:
        raise ValueError("NEWS_ROOT_CHANGED")
    try:
        descriptor = _open_fixed_file(root, name)
    except FileNotFoundError:
        return None
    with os.fdopen(descriptor, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        # The collector can unlink the previously opened inode via replace.
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink > 1:
            raise ValueError("NEWS_FILE_TYPE")
        if not 0 < metadata.st_size <= max_bytes:
            raise ValueError("NEWS_FILE_BYTES")
        payload = stream.read(max_bytes + 1)
        if len(payload) != metadata.st_size:
            raise ValueError("NEWS_FILE_CHANGED")
    return _object(json.loads(payload, object_pairs_hook=_unique))


def _day(value: Any) -> date:
    if type(value) is not str or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("NEWS_SCHEDULE_DATE")
    return date.fromisoformat(value)


def _schedule(root: Path, now: datetime, current_snapshot: bool) -> dict[str, Any] | None:
    try:
        raw = _read_fixed_file(root, "health.json", HEALTH_MAX_BYTES)
        if raw is None or raw["status"] not in SCHEDULE_STATES:
            return None
        status, observed = raw["status"], _clock(raw["observed_at"])
        today = now.date()
        horizon = _day(raw["calendar_valid_through"])
        if (observed.date() != today or not timedelta(0) <= now - observed <= HEALTH_MAX_AGE
                or not re.fullmatch(r"[a-f0-9]{64}", raw["calendar_sha256"])):
            return None
        next_at = _clock(raw["next_collection_at"]) if raw["next_collection_at"] is not None else None
        target = _day(raw["target_session"]) if raw["target_session"] is not None else None
        if (next_at is None) != (target is None) or (next_at is not None and (
                target != next_at.date() or target.weekday() >= 5 or not today <= target <= horizon
                or next_at.time() != COLLECTION_START)):
            return None
        if status == "CALENDAR_OUTSIDE_COVERAGE":
            if today <= horizon or next_at is not None:
                return None
        elif today > horizon:
            return None
        if status in {"WAITING_FOR_COLLECTION", "DUE", "MISSED_WINDOW", "SEALED"} and today.weekday() >= 5:
            return None
        if status == "WAITING_FOR_COLLECTION" and (now.time() >= COLLECTION_START or target != today):
            return None
        if status == "DUE" and (target != today or not COLLECTION_START <= observed.time()
                                <= now.time() < COLLECTION_DEADLINE):
            return None
        if status == "MISSED_WINDOW" and (observed.time() < COLLECTION_DEADLINE
                or _day(raw["missed_session"]) != today or current_snapshot):
            return None
        if status == "SEALED" and (not current_snapshot or observed.time() < COLLECTION_START
                                   or _day(raw["last_sealed_session"]) != today):
            return None
        if status in {"SEALED", "MISSED_WINDOW", "NO_CONFIRMED_SESSION"} and target == today:
            return None
        return {"state": status, "observed_at": observed.isoformat(),
                "next_collection_at": next_at.isoformat() if next_at is not None else None,
                "target_session": target.isoformat() if target is not None else None,
                "missed_session": today.isoformat() if status == "MISSED_WINDOW" else None,
                "calendar_valid_through": horizon.isoformat()}
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        # The optional schedule never masks a valid archived snapshot.
        return None


def _source(value: Any, snapshot_observed: datetime) -> dict[str, Any]:
    row = _object(value)
    key = row["id"]
    status = row["status"]
    if type(key) is not str or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", key):
        raise ValueError("NEWS_SOURCE_ID")
    if status not in ("OK", "PARTIAL", "FAILED"):
        raise ValueError("NEWS_SOURCE_STATUS")
    observed = _clock(row["observed_at"]) if row["observed_at"] is not None else None
    counts = {name: row[name] for name in ("fetched_count", "in_window_count", "undated_count")}
    outside = row.get("out_of_scope_count")
    if observed is not None and observed > snapshot_observed:
        raise ValueError("NEWS_SOURCE_CLOCK")
    if any(type(number) is not int or not 0 <= number <= 100000 for number in counts.values()):
        raise ValueError("NEWS_SOURCE_COUNT")
    if outside is not None and (type(outside) is not int or not 0 <= outside <= 100000):
        raise ValueError("NEWS_SOURCE_COUNT")
    if counts["in_window_count"] + counts["undated_count"] + (outside or 0) > counts["fetched_count"]:
        raise ValueError("NEWS_SOURCE_COUNT_ORDER")
    return {
        "id": key,
        "label": _text(row["label"], 120),
        "url": _https(row["url"]),
        "status": status,
        "observed_at": observed.isoformat() if observed is not None else None,
        **counts,
        "out_of_scope_count": outside,
        "error_code": _text(row["error_code"], 120) if row["error_code"] is not None else None,
    }


def _item(value: Any, sources: dict[str, dict[str, Any]], start: datetime, cutoff: datetime,
          snapshot_observed: datetime) -> dict[str, Any]:
    row = _object(value)
    key, source_id = row["id"], row["source_id"]
    if type(key) is not str or not re.fullmatch(r"[a-f0-9]{64}", key) or source_id not in sources:
        raise ValueError("NEWS_ITEM_ID")
    published, observed = _clock(row["published_at"]), _clock(row["first_observed_at"])
    if not (start <= published <= cutoff and published <= observed <= snapshot_observed):
        raise ValueError("NEWS_ITEM_CLOCK")
    source_url = sources[source_id]["url"]
    return {
        "id": key,
        "source_id": source_id,
        "title": _text(row["title"], 320),
        "url": _https(row["url"], urlsplit(source_url).hostname) if source_url else None,
        "published_at": published.isoformat(),
        "first_observed_at": observed.isoformat(),
        "topics": [_text(tag, 100) for tag in _list(row["topics"], 18)],
        "risk_tags": [_text(tag, 100) for tag in _list(row["risk_tags"], 18)],
    }


def _topic(value: Any, item_ids: set[str]) -> dict[str, Any]:
    row = _object(value)
    ids = _list(row["item_ids"], 80)
    if (len(ids) != len(set(ids)) or not set(ids) <= item_ids
            or type(row["count"]) is not int or row["count"] != len(ids)):
        raise ValueError("NEWS_TOPIC_COUNT")
    return {"id": _text(row["id"], 100), "label": _text(row["label"], 100),
            "count": len(ids), "item_ids": ids}


def news_view(root: Path | None, *, now: datetime) -> dict[str, Any]:
    """Read and bound public fields. Server time never substitutes a source clock."""
    if now.utcoffset() is None:
        raise ValueError("NEWS_API_CLOCK")
    now = now.astimezone(SHANGHAI)
    view = {"schema_version": VIEW_SCHEMA, "as_of": now.isoformat(), "snapshot": None,
            "schedule": None}
    if root is None:
        return {**view, "state": "NOT_CONFIGURED"}
    raw = _read_fixed_file(root, "latest.json", MAX_BYTES)
    if raw is None:
        return {**view, "state": "WAITING", "schedule": _schedule(root, now, False)}
    if raw["schema_version"] != SNAPSHOT_SCHEMA:
        raise ValueError("NEWS_SCHEMA")

    session = date.fromisoformat(raw["session"])
    start, cutoff, observed, deadline = (
        _clock(raw[name]) for name in ("window_start", "cutoff_at", "observed_at", "decision_deadline_at")
    )
    mode = raw["collection_mode"]
    if (mode not in ("PROBE", "SCHEDULED") or not start <= cutoff == min(observed, deadline) or observed > now
            or session != deadline.date() or deadline.time() >= time(9, 30)
            or start.date() >= session or (mode == "SCHEDULED" and (observed.date() != session or observed >= deadline))
            or raw["advisory_only"] is not True or raw["point_in_time_at_cutoff"] is not (mode == "SCHEDULED")):
        raise ValueError("NEWS_SNAPSHOT_CLOCK")
    freshness = "PROBE" if mode == "PROBE" else "CURRENT" if session == now.date() else "HISTORICAL"

    sources = [_source(row, observed) for row in _list(raw["sources"], 8)]
    source_index = {row["id"]: row for row in sources}
    if not sources or len(source_index) != len(sources):
        raise ValueError("NEWS_SOURCE_SET")
    statuses = {row["status"] for row in sources}
    truncated = raw["headlines_truncated"]
    if type(truncated) is not int or not 0 <= truncated <= 100000:
        raise ValueError("NEWS_TRUNCATION")
    status = "UNAVAILABLE" if statuses == {"FAILED"} else "PARTIAL"
    if statuses == {"OK"} and not truncated:
        status = "COMPLETE"
    if raw["status"] != status:
        raise ValueError("NEWS_COVERAGE")
    items = [_item(row, source_index, start, cutoff, observed) for row in _list(raw["items"], 80)]
    item_ids = {row["id"] for row in items}
    if len(item_ids) != len(items) or any(source_index[row["source_id"]]["status"] == "FAILED" for row in items):
        raise ValueError("NEWS_ITEM_SET")
    topics = [_topic(row, item_ids) for row in _list(raw["topics"], 18)]
    if len({row["id"] for row in topics}) != len(topics):
        raise ValueError("NEWS_TOPIC_SET")
    return {
        **view,
        "state": "READY",
        "schedule": _schedule(root, now, freshness == "CURRENT"),
        "snapshot": {
            "session": session.isoformat(),
            "status": status,
            "freshness": freshness,
            "collection_mode": mode,
            "window_start": start.isoformat(),
            "cutoff_at": cutoff.isoformat(),
            "observed_at": observed.isoformat(),
            "decision_deadline_at": deadline.isoformat(),
            "headlines_truncated": truncated,
            "sources": sources,
            "items": items,
            "topics": topics,
        },
    }


def install_news_route(app: Any, root: Path | None, *, authorize: Callable[..., str],
                       isolated_from: tuple[Path, ...] = ()) -> None:
    """Mount the authenticated view with an operator-provided separate root."""
    from fastapi import Depends
    from fastapi.responses import JSONResponse
    from starlette.routing import Mount

    if root is not None:
        root = plain_path(root, exists=False)
        if (root.exists() and not root.is_dir()) or not all(disjoint(root, path.resolve()) for path in isolated_from):
            raise ValueError("NEWS_ROOT_ISOLATION")

    @app.get(NEWS_PATH, dependencies=[Depends(authorize)])
    def premarket_news():
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        try:
            return JSONResponse(news_view(root, now=datetime.now(SHANGHAI)), headers=headers)
        except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
            return JSONResponse({"detail": "NEWS_SNAPSHOT_UNAVAILABLE"}, status_code=503, headers=headers)

    route = app.router.routes.pop()
    static_index = next((index for index, old in enumerate(app.router.routes)
                         if isinstance(old, Mount) and old.path in ("", "/")), len(app.router.routes))
    app.router.routes.insert(static_index, route)
