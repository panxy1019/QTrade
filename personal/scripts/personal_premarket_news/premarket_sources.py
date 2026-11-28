"""Small adapters for official, publicly accessible news and release indexes."""

import html
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from http.client import HTTPException
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from xml.etree import ElementTree

SHANGHAI = timezone(timedelta(hours=8), "Asia/Shanghai")
MAX_BODY = 2_000_000
MAX_DETAILS = 32
REQUEST_TIMEOUT = 6


@dataclass(frozen=True)
class Source:
    id: str
    label: str
    url: str
    format: str

    @property
    def host(self):
        return urlsplit(self.url).hostname


SOURCES = (
    Source("gov_news", "中国政府网要闻", "https://www.gov.cn/yaowen/liebiao/YAOWENLIEBIAO.json", "gov"),
    Source("mofcom_policy", "商务部政策发布", "https://www.mofcom.gov.cn/zcfb/", "mofcom"),
    Source("fed_press", "美联储新闻稿", "https://www.federalreserve.gov/feeds/press_all.xml", "rss"),
    Source("fed_speeches", "美联储讲话与证词", "https://www.federalreserve.gov/feeds/speeches_and_testimony.xml", "rss"),
    Source("bls_latest", "美国劳工统计局指标速览", "https://www.bls.gov/feed/bls_latest.rss", "rss"),
)


class SourceError(ValueError):
    pass


def clean_url(url, source):
    if not isinstance(url, str) or not url.strip() or len(url) > 1024:
        raise SourceError("INVALID_URL")
    if "\\" in url or any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise SourceError("INVALID_URL")
    try:
        parts = urlsplit(urljoin(source.url, url.strip()))
        valid = (
            parts.scheme == "https" and parts.hostname == source.host
            and parts.username is None and parts.password is None
            and parts.port in (None, 443)
        )
    except ValueError as error:
        raise SourceError("INVALID_URL") from error
    if not valid:
        raise SourceError("OFFICIAL_HOST_REQUIRED")
    return urlunsplit(("https", source.host, parts.path or "/", parts.query, ""))


class SameSourceRedirect(HTTPRedirectHandler):
    def __init__(self, source):
        self.source = source

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, clean_url(newurl, self.source))


def fetch(source, url):
    url = clean_url(url, source)
    request = Request(url, headers={
        "User-Agent": "QTrade-Personal-Research/1.0",
        "Accept": "application/json, application/rss+xml, application/xml, text/html, */*;q=0.1",
        "Cache-Control": "no-cache",
    })
    opener = build_opener(SameSourceRedirect(source))
    try:
        with opener.open(request, timeout=REQUEST_TIMEOUT) as response:
            if response.status != 200:
                raise SourceError(f"HTTP_{response.status}")
            clean_url(response.geturl(), source)
            body = response.read(MAX_BODY + 1)
    except HTTPError as error:
        raise SourceError(f"HTTP_{error.code}") from error
    except (URLError, OSError, HTTPException) as error:
        reason = getattr(error, "reason", error)
        if isinstance(reason, TimeoutError):
            raise SourceError("NETWORK_TIMEOUT") from error
        if "SSL" in str(reason).upper() or "CERTIFICATE" in str(reason).upper():
            raise SourceError("TLS_ERROR") from error
        raise SourceError("NETWORK_ERROR") from error
    if not body or len(body) > MAX_BODY:
        raise SourceError("RESPONSE_SIZE_INVALID")
    return body, datetime.now(SHANGHAI)


def clean_title(value):
    if not isinstance(value, str):
        return ""
    value = html.unescape(value)
    value = "".join(ch for ch in value if not unicodedata.category(ch).startswith("C") or ch.isspace())
    return " ".join(value.split())[:256].strip()


def rss_publication(value):
    if not value or not re.search(r"\b\d{2}:\d{2}(?::\d{2})?\b", value):
        return None
    try:
        stamp = parsedate_to_datetime(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return stamp.astimezone(SHANGHAI) if stamp.utcoffset() is not None else None


def rss_records(body):
    # The feeds advertise RSS 2.0. Reject embedded declarations and entities.
    text = body.decode("utf-8-sig")
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", text, re.IGNORECASE):
        raise SourceError("XML_DECLARATION_REFUSED")
    root = ElementTree.fromstring(text)
    if root.tag != "rss" or root.find("./channel/title") is None:
        raise SourceError("UNRECOGNIZED_RSS")
    records = []
    for item in root.findall("./channel/item"):
        time_value = (item.findtext("pubDate") or "").strip()
        stamp = rss_publication(time_value)
        records.append({
            "title": item.findtext("title"), "url": item.findtext("link"),
            "published": stamp, "source_timestamp": time_value[:56],
            "timestamp_basis": "RSS_PUBDATE", "publisher": None,
        })
    return records


class ArticleTime(HTMLParser):
    """Read the visible publication block, ignoring unrelated page metadata."""

    def __init__(self, css_class):
        super().__init__(convert_charrefs=True)
        self.css_class = css_class
        self.blocks = []
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        if tag != "div":
            return
        if self.depth:
            self.depth += 1
        elif self.css_class in (dict(attrs).get("class") or "").split():
            self.blocks.append([])
            self.depth = 1

    def handle_endtag(self, tag):
        if tag == "div" and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if self.depth:
            self.blocks[-1].append(data)


def article_timestamp(body, css_class, expected_day):
    parser = ArticleTime(css_class)
    parser.feed(body.decode("utf-8-sig"))
    if len(parser.blocks) != 1:
        return None, "", None
    block = " ".join(" ".join(parser.blocks[0]).split())
    matches = re.findall(r"\b(\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?)\b", block)
    if len(set(matches)) != 1:
        return None, "", None
    value = matches[0]
    try:
        stamp = datetime.fromisoformat(value).replace(tzinfo=SHANGHAI)
    except ValueError:
        return None, "", None
    if stamp.date() != expected_day:
        return None, "", None
    publisher = re.search(r"来源[：:]\s*([^\s：:]+)", block)
    return stamp, value, clean_title(publisher[1])[:80] if publisher else None


def gov_index(body):
    rows = json.loads(body.decode("utf-8-sig"))
    if not isinstance(rows, list) or not rows or any(
        not isinstance(row, dict) or not {"URL", "TITLE", "DOCRELPUBTIME"} <= row.keys() for row in rows
    ):
        raise SourceError("UNRECOGNIZED_GOV_INDEX")
    return [(row["TITLE"], row["URL"], row["DOCRELPUBTIME"]) for row in rows]


def mofcom_index(body):
    text = body.decode("utf-8-sig")
    # The official policy index displays each row as a link followed by a date.
    section = re.search(r'<ul\s+class="policy-list\s[^"]*">(.*?)</ul>', text, re.DOTALL)
    if not section:
        raise SourceError("UNRECOGNIZED_MOFCOM_INDEX")
    rows = re.findall(
        r'<a\s+href="([^"]+)"[^>]*>([^<]+)</a>\s*<span>\s*(\d{4}-\d{2}-\d{2})\s*</span>',
        section[1],
    )
    if not rows:
        raise SourceError("UNRECOGNIZED_MOFCOM_INDEX")
    return [(title, html.unescape(url), day) for url, title, day in rows]


def indexed_details(source, body, window_start, deadline, transport):
    if source.format == "gov":
        rows, css_class = gov_index(body), "pages-date"
        path_match = re.compile(r"/(?:yaowen|zhengce)/.*?/content_\d+\.htm")
    else:
        rows, css_class = mofcom_index(body), "at-left"
        path_match = re.compile(r"/zcfb/[^?#]+/art_\w+\.html")

    eligible, recorded, elapsed, problems = [], set(), [], []
    undated = outside_scope = 0
    for title, url, day in rows:
        try:
            day = date.fromisoformat(day)
        except (TypeError, ValueError):
            undated += 1
            continue
        elapsed.append(day)
        if not window_start.date() <= day <= deadline.date():
            continue
        try:
            url = clean_url(url, source)
        except SourceError:
            outside_scope += 1
            continue
        if not path_match.fullmatch(urlsplit(url).path):
            outside_scope += 1
            continue
        if url not in recorded:
            eligible.append((day, title, url))
            recorded.add(url)

    if (elapsed and min(elapsed) > window_start.date()) or len(eligible) > MAX_DETAILS:
        problems.append("INDEX_WINDOW_INCOMPLETE")
    # Retain the source's order within each day if a busy window reaches the limit.
    eligible.sort(key=lambda row: row[0], reverse=True)

    def detail(entry):
        day, title, url = entry
        try:
            payload, observed = transport(source, url)
            stamp, native_value, publisher = article_timestamp(payload, css_class, day)
            return {
                "title": title, "url": url, "published": stamp, "observed": observed,
                "source_timestamp": native_value, "timestamp_basis": "ARTICLE_PUBLICATION_BLOCK",
                "publisher": publisher, "article_sha256": sha256(payload).hexdigest(),
            }, None
        except SourceError as error:
            return None, str(error)
        except (ValueError, UnicodeError, ElementTree.ParseError):
            return None, "ARTICLE_PARSE_ERROR"

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(detail, eligible[:MAX_DETAILS]))
    entries = []
    for entry, error in results:
        if error:
            problems.append(error)
        elif entry["published"] is None:
            undated += 1
        else:
            entries.append(entry)
    latest_index_day = max(elapsed).isoformat() if elapsed else None
    return entries, len(rows), undated, outside_scope, problems, latest_index_day


def collect_source(source, window_start, deadline, transport=fetch):
    metadata = {
        "id": source.id, "label": source.label, "url": source.url, "status": "FAILED",
        "observed_at": None, "fetched_count": 0, "in_window_count": 0, "undated_count": 0,
        "out_of_scope_count": 0, "error_code": None, "response_sha256": None,
        "newest_index_date": None, "newest_parsed_publication_at": None,
    }
    try:
        body, observed = transport(source, source.url)
        metadata["observed_at"] = observed.isoformat(timespec="microseconds")
        metadata["response_sha256"] = sha256(body).hexdigest()
        if source.format == "rss":
            records = rss_records(body)
            count, undated, outside, problems = len(records), 0, 0, []
            for record in records:
                record["observed"] = observed
        else:
            records, count, undated, outside, problems, index_day = indexed_details(
                source, body, window_start, deadline, transport,
            )
            metadata["newest_index_date"] = index_day
        metadata["fetched_count"] = count
        valid = []
        for record in records:
            if record["published"] is None:
                undated += 1
                continue
            if not window_start <= record["published"] <= min(deadline, record["observed"]):
                # Future-stamped entries cannot establish publication by this capture.
                if record["published"] > record["observed"]:
                    problems.append("FUTURE_PUBLICATION_CLOCK")
                continue
            title = clean_title(record["title"])
            try:
                url = clean_url(record["url"], source)
            except SourceError:
                outside += 1
                continue
            if not title:
                problems.append("MISSING_HEADLINE")
                continue
            valid.append({**record, "source_id": source.id, "title": title, "url": url})
        if records:
            latest_observation = max(record["observed"] for record in records)
            metadata["observed_at"] = max(observed, latest_observation).isoformat(timespec="microseconds")
        published = [row["published"] for row in records if row["published"] is not None
                     and row["published"] <= row["observed"]]
        if published:
            metadata["newest_parsed_publication_at"] = max(published).isoformat(timespec="microseconds")
        if undated:
            problems.append("PUBLICATION_CLOCK_MISSING")
        metadata.update(
            status="PARTIAL" if problems else "OK", in_window_count=len(valid),
            undated_count=undated, out_of_scope_count=outside,
            error_code=problems[0] if problems else None,
        )
        return metadata, valid
    except SourceError as error:
        metadata["error_code"] = str(error)
    except (ValueError, TypeError, KeyError, ElementTree.ParseError):
        metadata["error_code"] = "SOURCE_PARSE_ERROR"
    return metadata, []
