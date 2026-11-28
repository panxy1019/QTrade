"""Exercise the optional public view through the actual Caddy process."""

import json
import os
import unittest

from public_reads import (
    DATA_STATUS,
    SCHEMAS,
    TOP20_PROFIT,
    TOP20_STATUS,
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


class PublicReadsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.caddy = os.environ.get("QTRADE_CADDY", "caddy")
        digest, cls.invitee = random_account(cls.caddy, "invitee")
        cls.accounts = {"invitee": digest}
        cls.origin = cls.enterClassContext(portal(ProjectedOrigin))
        cls.projector = cls.enterClassContext(portal(handler(cls.origin)))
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
            "/dashboards/top20/",
        ):
            with self.subTest(path=path):
                status, headers, raw = self.call(path, extra={"Cookie": "fixture=private"})
                self.assertEqual(status, 200)
                self.assertIsNone(headers.get("WWW-Authenticate"))
                self.assertEqual(headers.get("Cache-Control"), "private, no-store")
                self.assertIsNone(json.loads(raw)["cookie"])
        self.assertEqual(self.call("/", "HEAD")[2], b"")
        self.assertEqual(self.call("/", edge_https=False)[0], 403)
        loopback = {"host": f"127.0.0.1:{self.gateway}", "edge_https": False}
        self.assertEqual(self.call("/", **loopback)[0], 401)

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
        code, headers, _ = self.call("/dashboards/personal/")
        self.assertEqual((code, headers.get("Location")), (303, "/?access=invited"))
        code, headers, _ = self.call("/?access=invited")
        self.assertEqual(code, 401)
        self.assertTrue(headers.get("WWW-Authenticate", "").startswith("Basic realm="))
        code, headers, _ = self.call("/?access=invited", authorization=self.invitee)
        self.assertEqual((code, headers.get("Location")), (303, "/dashboards/personal/"))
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
        for path in ("/dashboards/personal/", "/api/personal-research/session"):
            self.assertEqual(self.call(path, authorization=self.invitee)[0], 200)
        self.assertEqual(self.call("/assets/config.json")[0], 401)
        self.assertEqual(self.call("/assets/index-4xufgGBa.js.map")[0], 401)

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
