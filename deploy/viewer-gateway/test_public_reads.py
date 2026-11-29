"""Exercise the optional public view through the actual Caddy process."""

import json
import os
import unittest

from public_reads import (
    DATA_STATUS,
    SCHEMAS,
    TOP20_PROFIT,
    TOP20_STATUS,
    WORKBENCH,
    handler,
    project,
)
from render_gateway import render_gateway
from test_gateway import (
    HOST,
    ORIGIN,
    OriginPortal,
    gateway,
    portal,
    random_account,
    request,
)

CATALOG = "/api/research/general"
SESSION = "/api/research/session"
DATA_SECURITIES = "/api/research/data/securities"
DASHBOARD = "/dashboards/"
PERSONAL_METRICS = "/dashboards/api/personal"
STUDY_PAGE = "/research/personal/"
STUDY_CATALOG = "/research/personal/api/catalog"
STUDY_JOBS = "/research/personal/api/jobs"
STUDY_JOB = STUDY_JOBS + "/" + "a" * 32
STUDY_CANCEL = STUDY_JOB + "/cancel"
PUBLIC_EXPORT = "/research/personal/api/exports/p1_daily_comparison"
PRIVATE_EXPORT = "/research/personal/private/downloads/p4-trades"
STUDY_SCENARIOS = "/research/personal/api/scenarios"
GUEST_COOKIE = "qtrade_public_paper_research"
GUEST_TAG = f"{GUEST_COOKIE}={'d' * 64}"
SIMULATION = {"live_trading_enabled": False, "broker_orders_enabled": False}
CATALOG_RAW = (
    b'{ "schema_version": "qtrade.general-research-catalog.v1",\n'
    b'  "external_order_transmission": false, "live_trading_enabled": false }'
)


class ProjectedOrigin(OriginPortal):
    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == CATALOG:
            raw = CATALOG_RAW
        elif path == DATA_STATUS:
            raw = json.dumps(
                {
                    "schema_version": SCHEMAS[path],
                    "external_order_transmission": False,
                    "live_trading_enabled": False,
                    "data_state": "CURRENT",
                    "files": {"health": {"path": "/srv/private/status.json"}},
                }
            ).encode()
        elif path == TOP20_STATUS:
            raw = json.dumps(
                {
                    "schema_version": SCHEMAS[path],
                    **SIMULATION,
                    "holdings": {"SH600001": 100},
                }
            ).encode()
        elif path == TOP20_PROFIT:
            raw = json.dumps(
                {
                    "schema_version": SCHEMAS[path],
                    **SIMULATION,
                    "forward_database": "/srv/private/simulation.sqlite",
                    "net_pnl_cny": "123.45",
                    "net_etf_benchmark": {
                        "series": [
                            {
                                "net_return": "0.02",
                                "source_path": "/srv/private/marks.json",
                            }
                        ]
                    },
                }
            ).encode()
        elif path == DATA_SECURITIES:
            raw = json.dumps({"target": self.path, "cookie": self.headers.get("Cookie")}).encode()
            if self.headers.get("Cookie") is None:
                raw = json.dumps({"items": [], "data_end": "2026-11-27"}).encode()
        else:
            super().do_GET()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Set-Cookie", "not_public=fixture")
        self.end_headers()
        self.wfile.write(raw)


def viewer_projection(upstream):
    class Projection(handler(upstream)):
        def study_or_page(self):
            raw = json.dumps(
                {
                    "path": self.path,
                    "method": self.command,
                    "projection": True,
                    "cookie": self.headers.get("Cookie"),
                    "origin": self.headers.get("Origin"),
                    "marker": self.headers.get("X-QTrade-Public-Study"),
                    "owner_marker": self.headers.get("X-QTrade-Research-Owner"),
                    "authorization": "Authorization" in self.headers,
                    "host": self.headers.get("Host"),
                }
            ).encode()
            self.send_response(202 if self.command == "POST" else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if self.path != STUDY_SCENARIOS:
                self.send_header(
                    "Set-Cookie",
                    GUEST_TAG + f"; Path={STUDY_JOBS}; Secure; HttpOnly; SameSite=Strict",
                )
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(raw)

        def read_or_project(self):
            if self.path in {
                "/",
                "/index.html",
                DASHBOARD,
                PERSONAL_METRICS,
                STUDY_PAGE,
                STUDY_CATALOG,
                STUDY_JOBS,
                STUDY_JOB,
                WORKBENCH,
                PUBLIC_EXPORT,
                PRIVATE_EXPORT,
            }:
                self.study_or_page()
            else:
                self.read_public()

        def do_POST(self):
            if self.path in {STUDY_JOBS, STUDY_SCENARIOS, STUDY_CANCEL}:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.study_or_page()
            else:
                self.deny_write()

        do_GET = do_HEAD = read_or_project

    return Projection


class PublicReadsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.caddy = os.environ.get("QTRADE_CADDY", "caddy")
        digest, cls.invitee = random_account(cls.caddy, "invitee")
        owner_digest, cls.owner = random_account(cls.caddy, "owner")
        cls.accounts = {"invitee": digest, "owner": owner_digest}
        cls.origin = cls.enterClassContext(portal(ProjectedOrigin))
        cls.projector = cls.enterClassContext(portal(viewer_projection(cls.origin)))
        cls.gateway = cls.enterClassContext(
            gateway(
                cls.caddy,
                cls.accounts,
                cls.origin,
                public_readonly=True,
                public_json_port=cls.projector,
            )
        )

    def call(self, path="/", method="GET", **options):
        return request(self.gateway, path, method, **options)

    def test_public_pages_load_without_a_challenge_or_forwarding_cookies(self):
        for path in (
            "/",
            "/index.html",
            "/assets/index-4xufgGBa.js",
            DASHBOARD,
            PERSONAL_METRICS,
            STUDY_PAGE,
            STUDY_CATALOG,
            WORKBENCH,
            PUBLIC_EXPORT,
        ):
            with self.subTest(path=path):
                status, headers, raw = self.call(path, extra={"Cookie": "fixture=private"})
                self.assertEqual(status, 200)
                self.assertIsNone(headers.get("WWW-Authenticate"))
                self.assertEqual(headers.get("Cache-Control"), "private, no-store")
                self.assertIsNone(headers.get("Set-Cookie"))
                content = json.loads(raw)
                self.assertIsNone(content["cookie"])
                self.assertEqual(bool(content.get("projection")), not path.startswith("/assets/"))
        self.assertEqual(self.call("/", "HEAD")[2], b"")
        self.assertEqual(self.call("/", edge_https=False)[0], 403)
        loopback = {"host": f"127.0.0.1:{self.gateway}", "edge_https": False}
        self.assertEqual(self.call("/", **loopback)[0], 200)
        self.assertEqual(self.call("/", **loopback, extra={"Cf-Ray": "spoof"})[0], 421)

    def test_public_data_and_top20_project_private_locations(self):
        for route in (DATA_STATUS, TOP20_STATUS, TOP20_PROFIT):
            code, headers, raw = self.call(route, extra={"Cookie": "fixture=private"})
            self.assertEqual(code, 200)
            self.assertIsNone(headers.get("Set-Cookie"))
            self.assertNotIn(b"/srv/private/", raw)
            document = json.loads(raw)
            if route == DATA_STATUS:
                self.assertNotIn("files", document)
                self.assertEqual(document["data_state"], "CURRENT")
            elif route == TOP20_PROFIT:
                self.assertNotIn("forward_database", document)
                series = document["net_etf_benchmark"]["series"]
                self.assertEqual(series, [{"net_return": "0.02"}])
                self.assertEqual(document["net_pnl_cny"], "123.45")
            else:
                self.assertEqual(document["holdings"], {"SH600001": 100})
        self.assertEqual(self.call(CATALOG)[2], CATALOG_RAW)

    def test_unapproved_redirects_and_api_routes_stay_restricted(self):
        code, headers, _ = self.call("/?access=invited")
        self.assertEqual(code, 401)
        self.assertTrue(headers.get("WWW-Authenticate", "").startswith("Basic realm="))
        self.assertEqual(self.call("/index.html?access=invited")[0], 401)
        code, headers, _ = self.call("/?access=invited", authorization=self.invitee)
        self.assertEqual((code, headers.get("Location")), (303, "/#/research"))
        for path in (
            "/api/personal-research/session",
            "/api/personal-p3/summary",
            "/api/research/general/jobs",
            "/api/research/paper-accounts",
            "/api/research/general/archive/models",
            "/api/%72esearch/session",
        ):
            with self.subTest(path=path):
                code, headers, _ = self.call(path)
                self.assertEqual(code, 401)
                self.assertIsNone(headers.get("WWW-Authenticate"))
        self.assertEqual(
            self.call("/api/personal-research/session", authorization=self.invitee)[0], 200
        )
        self.assertEqual(self.call("/dashboards/personal/assets/native-abc12345.js")[0], 401)
        self.assertEqual(self.call("/assets/config.json")[0], 401)
        self.assertEqual(self.call("/assets/index-4xufgGBa.js.map")[0], 401)

    def test_legacy_dashboard_routes_redirect_to_unified_sections(self):
        for path, target in (
            ("/dashboards", DASHBOARD),
            ("/dashboards/top20", DASHBOARD + "#top20"),
            ("/dashboards/top20/", DASHBOARD + "#top20"),
            ("/dashboards/personal", DASHBOARD + "#personal"),
            ("/dashboards/personal/", DASHBOARD + "#personal"),
            ("/research/personal", STUDY_PAGE),
        ):
            with self.subTest(path=path):
                code, headers, _ = self.call(path)
                self.assertEqual((code, headers.get("Location")), (308, target))
                self.assertIsNone(headers.get("WWW-Authenticate"))

    def test_public_study_jobs_read_forwards_only_the_visitor_cookie(self):
        extra = {
            "Cookie": f"qtrade_research_session=fixture; {GUEST_TAG}",
            "X-QTrade-Public-Study": "forged",
        }
        code, headers, raw = self.call(STUDY_JOBS, authorization=self.invitee, extra=extra)
        self.assertEqual(code, 200)
        self.assertTrue(headers.get("Set-Cookie", "").startswith(GUEST_TAG))
        result = json.loads(raw)
        self.assertEqual(result["cookie"], GUEST_TAG)
        self.assertIsNone(result["marker"])
        self.assertFalse(result["authorization"])
        code, headers, raw = self.call(STUDY_JOB, extra=extra)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["cookie"], GUEST_TAG)
        self.assertIsNone(headers.get("Set-Cookie"))

    def test_public_study_submits_only_on_exact_approved_route_and_origin(self):
        extra = {
            "Content-Type": "application/json",
            "X-QTrade-Public-Study": "forged",
            "Cookie": f"qtrade_personal30k_s5_session=fixture; {GUEST_TAG}",
        }
        code, _, raw = self.call(
            STUDY_JOBS, "POST", origin=ORIGIN, extra=extra, body=b"{}", authorization=self.invitee
        )
        self.assertEqual(code, 202)
        result = json.loads(raw)
        self.assertEqual(result["origin"], f"http://127.0.0.1:{self.projector}")
        self.assertEqual(result["marker"], "same-origin-v1")
        self.assertEqual(result["cookie"], GUEST_TAG)
        self.assertFalse(result["authorization"])
        for host in (f"localhost:{self.gateway}", f"127.0.0.1:{self.gateway}"):
            code, _, _ = self.call(
                STUDY_JOBS,
                "POST",
                host=host,
                edge_https=False,
                origin=f"http://{host}",
                extra=extra,
                body=b"{}",
            )
            self.assertEqual(code, 202)
        for route in (
            STUDY_JOBS + "/",
            STUDY_JOBS + "?extra=1",
            STUDY_JOB,
            "/api/personal-research/jobs",
            "/api/orders/cancel",
        ):
            self.assertEqual(
                self.call(route, "POST", origin=ORIGIN, extra=extra, body=b"{}")[0], 405
            )
        self.assertEqual(self.call(STUDY_JOBS + "/" + "A" * 32)[0], 404)
        self.assertEqual(self.call(STUDY_JOB + "?extra=1")[0], 404)

    def test_public_study_rejects_wrong_origin_content_type_and_length(self):
        extra = {"Content-Type": "application/json", "X-QTrade-Public-Study": "same-origin-v1"}
        for origin in (
            None,
            "https://foreign.example.test",
            ORIGIN + ", https://foreign.example.test",
        ):
            self.assertEqual(
                self.call(STUDY_JOBS, "POST", origin=origin, extra=extra, body=b"{}")[0], 403
            )
        self.assertEqual(
            self.call(
                STUDY_JOBS,
                "POST",
                origin=ORIGIN,
                extra={**extra, "Sec-Fetch-Site": "cross-site"},
                body=b"{}",
            )[0],
            403,
        )
        self.assertEqual(
            self.call(
                STUDY_JOBS, "POST", origin=ORIGIN, extra={"Content-Type": "text/plain"}, body=b"{}"
            )[0],
            415,
        )
        for invalid in (b"", b"x" * 1025):
            self.assertEqual(
                self.call(STUDY_JOBS, "POST", origin=ORIGIN, extra=extra, body=invalid)[0], 413
            )

    def test_public_scenarios_use_the_same_narrow_submission_boundary(self):
        args = {"body": b"{}", "extra": {"Content-Type": "application/json"}}
        code, headers, raw = self.call(STUDY_SCENARIOS, "POST", origin=ORIGIN, **args)
        self.assertEqual(code, 202)
        self.assertIsNone(headers.get("Set-Cookie"))
        self.assertEqual(json.loads(raw)["marker"], "same-origin-v1")
        self.assertEqual(
            self.call(STUDY_SCENARIOS, "POST", origin="https://foreign.example.test", **args)[0],
            403,
        )
        self.assertEqual(
            self.call(STUDY_SCENARIOS + "?task=fixture", "POST", origin=ORIGIN, **args)[0], 405
        )
        self.assertEqual(self.call(STUDY_SCENARIOS)[0], 404)

    def test_cancel_uses_same_origin_and_only_the_browser_job_cookie(self):
        extra = {"Content-Type": "application/json", "Cookie": f"native=ignored; {GUEST_TAG}"}
        code, _, raw = self.call(STUDY_CANCEL, "POST", origin=ORIGIN, extra=extra, body=b"{}")
        self.assertEqual(code, 202)
        data = json.loads(raw)
        self.assertEqual(data["cookie"], GUEST_TAG)
        self.assertEqual(data["marker"], "same-origin-v1")
        self.assertEqual(self.call(STUDY_CANCEL, "POST", extra=extra, body=b"{}")[0], 403)
        self.assertEqual(self.call(STUDY_CANCEL + "?x=1", "POST", origin=ORIGIN, extra=extra, body=b"{}")[0], 405)
        self.assertEqual(self.call(STUDY_CANCEL)[0], 404)

    def test_research_originals_only_use_the_authenticated_owner_boundary(self):
        extra = {"X-QTrade-Research-Owner": "verified", "Cookie": GUEST_TAG}
        self.assertEqual(self.call(PRIVATE_EXPORT, extra=extra)[0], 401)
        self.assertEqual(self.call(PRIVATE_EXPORT, extra=extra, authorization=self.invitee)[0], 403)
        code, headers, raw = self.call(PRIVATE_EXPORT, extra=extra, authorization=self.owner)
        self.assertEqual(code, 200)
        self.assertEqual(headers.get("Cache-Control"), "private, no-store")
        data = json.loads(raw)
        self.assertEqual(data["owner_marker"], "verified")
        self.assertIsNone(data["cookie"])
        self.assertFalse(data["authorization"])

    def test_public_session_is_unauthenticated_even_if_a_native_cookie_was_sent(self):
        code, headers, raw = self.call(SESSION, extra={"Cookie": "qtrade_research_session=fixture"})
        self.assertEqual(code, 200)
        self.assertIsNone(headers.get("WWW-Authenticate"))
        session = json.loads(raw)
        self.assertIs(session["configured"], False)
        self.assertIs(session["authenticated"], False)

        code, _, raw = self.call(
            SESSION,
            authorization=self.invitee,
            extra={"Cookie": "qtrade_research_session=fixture"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["cookie"], "qtrade_research_session=fixture")

    def test_no_extra_writes_and_native_login_requires_an_invitation(self):
        for route in (
            "/",
            "/api/research/general/jobs",
            "/api/system/recover",
            "/api/orders/cancel",
            TOP20_PROFIT,
        ):
            for auth in (None, self.invitee):
                self.assertEqual(self.call(route, "POST", authorization=auth, body=b"{}")[0], 405)
        args = {
            "origin": ORIGIN,
            "body": b"{}",
            "extra": {"Content-Type": "application/json"},
        }
        self.assertEqual(self.call("/api/research/login", "POST", **args)[0], 401)
        self.assertEqual(
            self.call("/api/research/login", "POST", authorization=self.invitee, **args)[0],
            200,
        )

    def test_public_json_rejects_unreviewed_queries_and_paths(self):
        self.assertEqual(self.call(DATA_SECURITIES + "?query=&offset=0&limit=20")[0], 200)
        self.assertEqual(self.call(DATA_SECURITIES + "?file=fixture")[0], 400)
        self.assertEqual(self.call(DATA_SECURITIES + "?offset=1&offset=2")[0], 400)
        self.assertEqual(self.call(TOP20_PROFIT + "?query=widget")[0], 400)
        self.assertEqual(request(self.projector, "/api/research/general/jobs")[0], 404)
        self.assertEqual(request(self.projector, TOP20_PROFIT, "POST")[0], 405)

    def test_unexpected_internal_fields_and_authority_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "Protected location"):
            project(
                CATALOG,
                CATALOG_RAW.rstrip(b"}") + b', "diagnostic": "read /srv/private/key"}',
            )
        with self.assertRaisesRegex(ValueError, "Unexpected trading authority"):
            project(
                CATALOG,
                CATALOG_RAW.replace(
                    b'"live_trading_enabled": false', b'"live_trading_enabled": true'
                ),
            )
        with self.assertRaisesRegex(ValueError, "distinct JSON loopback port"):
            render_gateway(
                self.accounts,
                public_host=HOST,
                public_readonly=True,
                public_json_port=8140,
            )
        with self.assertRaisesRegex(ValueError, "require an HTTPS hostname"):
            render_gateway(self.accounts, public_readonly=True)


if __name__ == "__main__":
    unittest.main()
