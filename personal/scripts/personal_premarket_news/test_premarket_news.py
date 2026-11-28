import json
import tempfile
import unittest
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

import premarket_news as news
import premarket_sources as sources


def clock(value):
    return datetime.fromisoformat(value).replace(tzinfo=sources.SHANGHAI)


def calendar_document(**overrides):
    return {
        "timezone": "Asia/Shanghai",
        "valid_from": "2026-11-13",
        "valid_through": "2026-11-24",
        "weekday_closures": ["2026-11-18"],
        **overrides,
    }


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.runtime = self.root / "runtime"
        self.day = date(2026, 11, 16)
        self.start = clock("2026-11-13 15:00")
        self.due = clock("2026-11-16 08:50:12")
        self.calendar = self.load(calendar_document())

    def load(self, document):
        path = self.root / "calendar.json"
        data = json.dumps(document).encode()
        path.write_bytes(data)
        return news.load_calendar(path, sha256(data).hexdigest())

    def capturer(self, statuses=None):
        def collector(source, start, deadline):
            return {
                "id": source.id, "observed_at": self.due.isoformat(),
                "status": (statuses or {}).get(source.id, "OK"),
            }, []

        def capture(calendar, session, mode, now):
            return news.snapshot(calendar, session, mode, now=now, collector=collector)

        return capture

    def test_weekend_and_holiday_use_previous_trading_close(self):
        self.assertEqual(self.calendar.window(self.day)[0], self.start)
        self.assertEqual(self.calendar.window(date(2026, 11, 19))[0], clock("2026-11-17 15:00"))
        self.assertEqual(self.calendar.window(date(2026, 11, 24))[1], clock("2026-11-24 09:00"))
        with self.assertRaises(ValueError):
            self.calendar.window(date(2026, 11, 25))

    def test_pin_fails_before_parsing(self):
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            news.load_calendar(self.root / "calendar.json", "forged")

    def test_scheduler_outside_coverage_and_holiday(self):
        health = news.scheduler_status(self.runtime, self.calendar, clock("2026-11-25 08:55"))
        self.assertEqual(health["status"], "CALENDAR_OUTSIDE_COVERAGE")
        self.assertIsNone(health["next_collection_at"])
        health = news.scheduler_status(self.runtime, self.calendar, clock("2026-11-18 08:55"))
        self.assertEqual(health["status"], "NO_CONFIRMED_SESSION")
        self.assertEqual(health["target_session"], "2026-11-19")

    def test_outside_capture_time_does_not_fetch_or_publish(self):
        for time in ("2026-11-16 08:49:59", "2026-11-16 09:00", "2026-11-16 11:00"):
            health = news.run_once(self.runtime, self.calendar, lambda: clock(time),
                                   capture=mock.Mock(side_effect=AssertionError("unexpected fetch")))
            self.assertIn(health["status"], {"MISSED_WINDOW", "WAITING_FOR_COLLECTION"})
            self.assertFalse((self.runtime / "latest.json").exists())

    def test_slow_capture_is_not_rewritten_as_premarket(self):
        observed = iter((self.due, clock("2026-11-16 09:00:01")))
        result = self.capturer()(self.calendar, self.day, "SCHEDULED", now=lambda: next(observed))
        self.assertIsNone(result)

    def test_normal_entry_seal_idempotence_and_pointer_repair(self):
        news.run_once(self.runtime, self.calendar, lambda: self.due, capture=self.capturer())
        latest = self.runtime / "latest.json"
        sealed = self.runtime / "snapshots/2026-11-16.json"
        first = sealed.read_bytes()
        self.assertEqual(latest.read_bytes(), first)
        self.assertNotEqual(latest.stat().st_ino, sealed.stat().st_ino)
        latest.write_text("{damaged")
        news.run_once(self.runtime, self.calendar, lambda: self.due,
                      capture=mock.Mock(side_effect=AssertionError("unexpected second fetch")))
        self.assertEqual(latest.read_bytes(), first)
        parsed = json.loads(first)
        self.assertEqual(parsed["status"], "COMPLETE")
        self.assertEqual(parsed["items"], [])
        self.assertEqual(parsed["observed_at"], parsed["cutoff_at"])
        # A pinned successor calendar can extend the horizon without rewriting the archive.
        extended = self.load(calendar_document(valid_through="2026-11-27"))
        news.run_once(self.runtime, extended, lambda: clock("2026-11-17 08:30"))
        self.assertEqual(latest.read_bytes(), first)

    def test_distinguish_partial_and_all_source_failure(self):
        failed = {source.id: "FAILED" for source in sources.SOURCES}
        for statuses, reason in (({"gov_news": "FAILED"}, "PARTIAL"), (failed, "UNAVAILABLE")):
            result = self.capturer(statuses)(self.calendar, self.day, "SCHEDULED", now=lambda: self.due)
            self.assertEqual(result["status"], reason)
            self.assertEqual(result["items"], [])

    def test_dedupe_times_topics_and_prospective_audit(self):
        earlier = clock("2026-11-16 08:50:01")
        later = clock("2026-11-16 08:50:05")

        def collector(source, start, deadline):
            records = []
            if source.id in ("fed_press", "fed_speeches"):
                observed = earlier if source.id == "fed_speeches" else later
                records = [
                    self.record(source, "Federal Open Market Committee", "/same.htm", self.start, observed),
                    self.record(source, "Federal Open Market Committee!", "/dup.htm", self.start, observed),
                    self.record(source, "Future tariff", "/future.htm", self.due, observed),
                ]
            return {"id": source.id, "observed_at": later.isoformat(), "status": "OK"}, records

        result = news.snapshot(self.calendar, self.day, "SCHEDULED", now=lambda: self.due, collector=collector)
        item, = result["items"]
        self.assertEqual(item["first_observed_at"], news.iso(earlier))
        self.assertEqual(item["source_id"], "fed_speeches")
        self.assertEqual(item["topics"], ["money"])
        self.assertIn("利率或政策事件", item["risk_tags"])
        self.assertTrue(result["point_in_time_at_cutoff"])
        self.assertTrue(result["advisory_only"])
        self.assertEqual(result["duplicates_removed"], 3)
        self.assertEqual(result["topics"][0]["item_ids"], [item["id"]])

    def test_probe_keeps_real_later_observation(self):
        after_open = lambda: clock("2026-11-16 15:41")
        result = self.capturer()(self.calendar, self.day, "PROBE", now=after_open)
        self.assertEqual(result["cutoff_at"], news.iso(clock("2026-11-16 09:00")))
        self.assertEqual(result["observed_at"], news.iso(after_open()))
        self.assertFalse(result["point_in_time_at_cutoff"])

    @staticmethod
    def record(source, title, link, published, observed):
        return {
            "source_id": source.id, "title": title, "url": source.url + link,
            "published": published, "observed": observed, "source_timestamp": "original",
            "timestamp_basis": "RSS_PUBDATE", "publisher": None,
        }


class SourceTest(unittest.TestCase):
    def test_rss_uses_real_offset_and_rejects_date_only_or_naive(self):
        self.assertEqual(sources.rss_publication("Wed, 18 Nov 2026 14:00:00 -0500"),
                         clock("2026-11-19 03:00"))
        self.assertIsNone(sources.rss_publication("Wed, 18 Nov 2026"))
        self.assertIsNone(sources.rss_publication("Wed, 18 Nov 2026 14:00:00 -0000"))

    def test_rejects_xml_entity_or_cross_host_links(self):
        with self.assertRaisesRegex(sources.SourceError, "XML_DECLARATION_REFUSED"):
            sources.rss_records(b'<!DOCTYPE rss [<!ENTITY x SYSTEM "https://evil.invalid">]><rss />')
        for victim in ("http://www.gov.cn/x", "https://user@www.gov.cn/x", "//other.test/evil", "javascript:alert(1)"):
            with self.assertRaises(sources.SourceError):
                sources.clean_url(victim, sources.SOURCES[0])

    def test_fails_closed_for_http_access_denied(self):
        with mock.patch("premarket_sources.build_opener") as opener:
            opener.return_value.open.side_effect = HTTPError("test", 403, "Forbidden", {}, None)
            result, items = sources.collect_source(sources.SOURCES[0], clock("2026-11-13 15:00"),
                                                   clock("2026-11-16 09:00"))
        self.assertEqual((result["status"], result["error_code"], items), ("FAILED", "HTTP_403", []))

    def test_article_date_comes_from_visible_publication_block(self):
        article = ('<meta name="others" content="2026-11-16 23:18:20">'
                   '<div class="pages-date">2026-11-16 08:05<span>来源：测试机构</span></div>')
        stamp, original, publisher = sources.article_timestamp(article.encode(), "pages-date", date(2026, 11, 16))
        self.assertEqual(stamp, clock("2026-11-16 08:05"))
        self.assertEqual(original, "2026-11-16 08:05")
        self.assertEqual(publisher, "测试机构")
        article = article.replace("2026-11-16 08:05", "2026-11-16")
        self.assertIsNone(sources.article_timestamp(article.encode(), "pages-date", date(2026, 11, 16))[0])

    def test_date_only_and_broken_html_mark_partial(self):
        source = sources.SOURCES[0]
        index = [
            {"TITLE": "半导体", "URL": "/yaowen/liebiao/202611/content_1.htm", "DOCRELPUBTIME": "2026-11-16"},
            {"TITLE": "Earlier", "URL": "/yaowen/liebiao/202611/content_2.htm", "DOCRELPUBTIME": "2026-11-12"},
        ]
        observed = clock("2026-11-16 08:50")

        def transport(_, url):
            if url == source.url:
                return json.dumps(index).encode(), observed
            return b'<div class="pages-date">2026-11-16</div>', observed

        meta, records = sources.collect_source(source, clock("2026-11-13 15:00"), clock("2026-11-16 09:00"), transport)
        self.assertEqual((meta["status"], meta["error_code"], meta["undated_count"], records),
                         ("PARTIAL", "PUBLICATION_CLOCK_MISSING", 1, []))


if __name__ == "__main__":
    unittest.main()
