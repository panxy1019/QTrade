"""Independent, read-only news snapshots for the personal QTrade research page."""

import argparse
import json
import os
import re
import tempfile
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time as wall_time, timedelta
from hashlib import sha256
from pathlib import Path

from premarket_sources import SHANGHAI, SOURCES, collect_source

SCHEMA = "qtrade.personal-premarket-news.v1"
COLLECTION_START = wall_time(8, 50)
DECISION_DEADLINE = wall_time(9)
MAX_ITEMS = 80
MAX_SNAPSHOT_BYTES = 512 * 1024

TOPICS = (
    ("domestic", "国内政经", r"国务院|商务部|人民银行|证监会|中国"),
    ("money", "货币与流动性", r"美联储|货币政策|利率|降准|逆回购|monetary policy|\bFOMC\b|federal open market committee|interest rates"),
    ("economy", "宏观数据", r"通胀|就业|\bCPI\b|\bPPI\b|\bGDP\b|inflation|employment|economic indicators"),
    ("trade", "贸易与出口", r"关税|出口管制|反倾销|贸易|经贸|tariffs?|export controls?|trade policy"),
    ("regulation", "监管与披露", r"证券|监管|监管政策|上市公司|securities|regulatory|regulation"),
    ("chips", "半导体与元器件", r"半导体|芯片|集成电路|元器件|semiconductors?|integrated circuits?"),
    ("communications", "通信", r"通信|卫星互联网|5G|telecommunications?"),
    ("materials", "有色与黄金", r"有色|稀土|黄金|铜矿|锂矿|rare earths?|copper|\bgold\b"),
    ("energy", "新能源、锂电与光伏", r"新能源|锂电|光伏|储能|动力电池|solar|photovoltaic|lithium|energy storage"),
    ("defense", "军工", r"军工|武器装备|国防工业|defen[cs]e industry"),
    ("media", "传媒", r"传媒|出版|广播电视|网络游戏|media sector|broadcasting"),
    ("technology", "科技与人工智能", r"人工智能|算力|大模型|artificial intelligence|\bAI\b"),
    ("geopolitics", "国际关系与经贸", r"亚太经合组织|\bAPEC\b|元首|会见.{0,16}总统|经贸对话|geopolitics|diplomacy"),
    ("international", "国际官方发布", r""),
    ("other", "其他官方消息", r""),
)
TOPIC_LABELS = {topic: label for topic, label, _ in TOPICS}
RISK_TAGS = (
    ("贸易政策变化", r"关税|反制|制裁|反倾销|出口管制|tariffs?|sanctions?|export controls?"),
    ("监管公告", r"立案|调查|处罚|退市|停牌|enforcement action|investigation|delisting"),
    ("利率或政策事件", r"利率决议|降息|加息|降准|货币政策|\bFOMC\b|federal open market committee|monetary policy"),
)


def china_now():
    return datetime.now(SHANGHAI)


def stamp(day, clock):
    return datetime.combine(day, clock, tzinfo=SHANGHAI)


def iso(instant):
    return instant.isoformat(timespec="microseconds")


def normalized_date(value):
    if not isinstance(value, str):
        raise ValueError("Date must use YYYY-MM-DD")
    parsed = date.fromisoformat(value)
    if value != parsed.isoformat():
        raise ValueError("Date must use YYYY-MM-DD")
    return parsed


@dataclass(frozen=True)
class Calendar:
    valid_from: date
    valid_through: date
    sessions: tuple
    sha256: str

    def window(self, session):
        offset = self.sessions.index(session)
        if offset == 0:
            raise ValueError("Previous trading day is outside verified calendar coverage")
        previous = self.sessions[offset - 1]
        return stamp(previous, wall_time(15)), stamp(session, DECISION_DEADLINE)

    def next_at(self, now):
        return next((stamp(day, COLLECTION_START) for day in self.sessions[1:]
                     if stamp(day, COLLECTION_START) >= now), None)


def load_calendar(path, expected_sha256):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("Trading calendar SHA256 mismatch")
    data = json.loads(raw)
    if data.get("timezone") != "Asia/Shanghai":
        raise ValueError("Trading calendar timezone must be Asia/Shanghai")
    first = normalized_date(data["valid_from"])
    last = normalized_date(data["valid_through"])
    closures = {normalized_date(day) for day in data["weekday_closures"]}
    if first >= last or not all(first <= day <= last and day.weekday() < 5 for day in closures):
        raise ValueError("Invalid calendar horizon or closure dates")
    sessions = tuple(
        day for offset in range((last - first).days + 1)
        if (day := first + timedelta(days=offset)).weekday() < 5 and day not in closures
    )
    if len(sessions) < 2:
        raise ValueError("Trading calendar has no complete overnight window")
    return Calendar(first, last, sessions, digest)


def classify(title, source_id):
    topics = [topic for topic, _, pattern in TOPICS if pattern and re.search(pattern, title, re.I)]
    if not topics:
        topics = ["international" if source_id.startswith(("fed_", "bls_")) else "other"]
    risks = [tag for tag, pattern in RISK_TAGS if re.search(pattern, title, re.I)]
    return topics, risks


def title_key(title, published):
    text = unicodedata.normalize("NFKC", title).casefold()
    return published.date(), "".join(ch for ch in text if ch.isalnum()) or text


def snapshot(calendar, session, mode, now=china_now, collector=collect_source):
    window_start, deadline = calendar.window(session)
    started = now()
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        captures = list(pool.map(lambda source: collector(source, window_start, deadline), SOURCES))
    observed = now()
    cutoff = min(observed, deadline)
    if cutoff < window_start:
        raise ValueError("The requested source window has not started")
    if mode == "SCHEDULED" and not stamp(session, COLLECTION_START) <= started <= observed < deadline:
        return None

    source_rows, entries = [], []
    for source, records in captures:
        if source["observed_at"] and datetime.fromisoformat(source["observed_at"]) > observed:
            raise ValueError("Observation clock moved backwards during the fetch")
        source_rows.append(source)
        entries.extend(record for record in records
                       if window_start <= record["published"] <= min(cutoff, record["observed"])
                       and record["observed"] <= observed)
    # Take the first observation for a duplicate. Sort the retained headlines by publication time.
    by_url, by_title = set(), set()
    items = []
    for record in sorted(entries, key=lambda item: (item["observed"], item["source_id"], item["url"])):
        key = title_key(record["title"], record["published"])
        if record["url"] in by_url or key in by_title:
            by_url.add(record["url"])
            by_title.add(key)
            continue
        by_url.add(record["url"])
        by_title.add(key)
        topics, risks = classify(record["title"], record["source_id"])
        item_id = sha256(f'{record["url"]}\n{iso(record["published"])}'.encode("utf-8")).hexdigest()
        items.append({
            "id": item_id,
            "source_id": record["source_id"],
            "title": record["title"],
            "url": record["url"],
            "published_at": iso(record["published"]),
            "first_observed_at": iso(record["observed"]),
            "source_timestamp": record["source_timestamp"],
            "timestamp_basis": record["timestamp_basis"],
            "publisher": record["publisher"],
            "article_sha256": record.get("article_sha256"),
            "topics": topics,
            "risk_tags": risks,
        })
    items.sort(key=lambda item: (item["published_at"], item["id"]), reverse=True)
    duplicate_count = len(entries) - len(items)
    dropped_count = max(0, len(items) - MAX_ITEMS)
    items = items[:MAX_ITEMS]
    topic_items = defaultdict(list)
    for item in items:
        for topic in item["topics"]:
            topic_items[topic].append(item["id"])
    topics = [{"id": topic, "label": TOPIC_LABELS[topic], "count": len(ids), "item_ids": ids}
              for topic, ids in sorted(topic_items.items(), key=lambda pair: (-len(pair[1]), pair[0]))]
    if all(source["status"] == "FAILED" for source in source_rows):
        status = "UNAVAILABLE"
    elif dropped_count or any(source["status"] != "OK" for source in source_rows):
        status = "PARTIAL"
    else:
        status = "COMPLETE"
    return {
        "schema_version": SCHEMA,
        "session": session.isoformat(),
        "status": status,
        "window_start": iso(window_start),
        "cutoff_at": iso(cutoff),
        "observed_at": iso(observed),
        "collection_started_at": iso(started),
        "decision_deadline_at": iso(deadline),
        "collection_mode": mode,
        "point_in_time_at_cutoff": mode == "SCHEDULED",
        "advisory_only": True,
        "calendar_sha256": calendar.sha256,
        "tagging_method": "TITLE_KEYWORDS_V1",
        "duplicates_removed": duplicate_count,
        "headlines_truncated": dropped_count,
        "sources": source_rows,
        "items": items,
        "topics": topics,
    }


def json_bytes(data):
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if len(raw) > MAX_SNAPSHOT_BYTES:
        raise ValueError("News artifact exceeds supported size")
    return raw


def atomic_write(path, raw, immutable=False):
    # Write and sync the complete bytes in the destination directory before exposing any file.
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-news-")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        if immutable:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_sealed(path, calendar):
    if path.is_symlink():
        raise ValueError("Sealed news snapshots must be regular files")
    raw = path.read_bytes()
    if len(raw) > MAX_SNAPSHOT_BYTES:
        raise ValueError("Sealed news snapshot exceeds supported size")
    data = json.loads(raw)
    session = normalized_date(path.stem)
    calendar_pin = data.get("calendar_sha256", "")
    if not isinstance(calendar_pin, str) or not re.fullmatch(r"[a-f0-9]{64}", calendar_pin):
        raise ValueError("Sealed news calendar identity is invalid")
    if (data.get("schema_version") != SCHEMA or data.get("collection_mode") != "SCHEDULED"
            or data.get("session") != path.stem):
        raise ValueError("Sealed news snapshot identity mismatch")
    if session >= calendar.valid_from or calendar_pin == calendar.sha256:
        window_start, deadline = calendar.window(session)
        if (data.get("window_start") != iso(window_start)
                or data.get("decision_deadline_at") != iso(deadline)):
            raise ValueError("Sealed news window differs from the verified calendar")
    observed = datetime.fromisoformat(data["observed_at"])
    if not stamp(session, COLLECTION_START) <= observed < stamp(session, DECISION_DEADLINE):
        raise ValueError("Sealed news snapshot observation is outside the publication window")
    return raw


def refresh_latest(runtime, sealed, calendar):
    raw = read_sealed(sealed, calendar)
    latest = runtime / "latest.json"
    if latest.is_file() and not latest.is_symlink():
        prior = latest.read_bytes()
        if prior == raw:
            return
        try:
            if normalized_date(json.loads(prior)["session"]) > normalized_date(sealed.stem):
                return
        except (ValueError, KeyError, TypeError):
            pass
    atomic_write(latest, raw)


def publish(runtime, result, calendar):
    sealed = runtime / "snapshots" / f'{result["session"]}.json'
    raw = json_bytes(result)
    try:
        atomic_write(sealed, raw, immutable=True)
    except FileExistsError:
        pass
    refresh_latest(runtime, sealed, calendar)


def scheduler_status(runtime, calendar, now):
    today = now.date()
    next_run = calendar.next_at(now)
    info = {
        "observed_at": iso(now), "calendar_sha256": calendar.sha256,
        "calendar_valid_through": calendar.valid_through.isoformat(),
        "next_collection_at": iso(next_run) if next_run else None,
        "target_session": next_run.date().isoformat() if next_run else None,
    }
    if not calendar.valid_from <= today <= calendar.valid_through:
        return {**info, "status": "CALENDAR_OUTSIDE_COVERAGE"}
    if today not in calendar.sessions[1:]:
        return {**info, "status": "NO_CONFIRMED_SESSION"}
    sealed = runtime / "snapshots" / f"{today}.json"
    if sealed.is_file():
        return {**info, "status": "SEALED", "last_sealed_session": today.isoformat()}
    if now < stamp(today, COLLECTION_START):
        return {**info, "status": "WAITING_FOR_COLLECTION"}
    if now >= stamp(today, DECISION_DEADLINE):
        return {**info, "status": "MISSED_WINDOW", "missed_session": today.isoformat()}
    return {**info, "status": "DUE", "target_session": today.isoformat(),
            "next_collection_at": iso(stamp(today, COLLECTION_START))}


def run_once(runtime, calendar, now=china_now, capture=snapshot):
    directory = runtime / "snapshots"
    directory.mkdir(parents=True, exist_ok=True)
    current = scheduler_status(runtime, calendar, now())
    if current["status"] == "DUE":
        session = normalized_date(current["target_session"])
        result = capture(calendar, session, "SCHEDULED", now=now)
        if result:
            publish(runtime, result, calendar)
        current = scheduler_status(runtime, calendar, now())
    # Heal a crash between the write-once snapshot and the public pointer.
    snapshots = sorted(directory.glob("????-??-??.json"))
    if snapshots:
        refresh_latest(runtime, snapshots[-1], calendar)
        current["last_sealed_session"] = snapshots[-1].stem
    atomic_write(runtime / "health.json", json_bytes(current))
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("serve", "run-once", "status", "probe"):
        command = subparsers.add_parser(name)
        command.add_argument("--calendar", type=Path, required=True)
        command.add_argument("--calendar-sha256", required=True)
        if name == "probe":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--session", type=normalized_date)
        else:
            command.add_argument("--runtime", type=Path, required=True)
    settings = parser.parse_args()
    try:
        calendar = load_calendar(settings.calendar, settings.calendar_sha256.lower())
        if settings.command == "probe":
            if settings.output.name in {"latest.json", "health.json"} or settings.output.parent.name == "snapshots":
                raise ValueError("Probe output requires a separate evidence path")
            now = china_now()
            upcoming = calendar.next_at(now)
            session = settings.session or (upcoming.date() if upcoming else None)
            if session is None or calendar.window(session)[0] > now:
                raise ValueError("No started overnight window for the probe")
            result = snapshot(calendar, session, "PROBE")
            atomic_write(settings.output, json_bytes(result), immutable=True)
            print(json.dumps({key: result[key] for key in ("session", "observed_at", "status", "collection_mode")}))
        elif settings.command == "status":
            print(json.dumps(scheduler_status(settings.runtime, calendar, china_now())))
        elif settings.command == "run-once":
            print(json.dumps(run_once(settings.runtime, calendar)))
        else:
            prior = None
            while True:
                state = run_once(settings.runtime, calendar)
                signature = (state["status"], state["target_session"], state.get("last_sealed_session"))
                if signature != prior:
                    print(json.dumps(state), flush=True)
                    prior = signature
                time.sleep(20)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"premarket news: {error}\n")


if __name__ == "__main__":
    main()
