"""Run the production Caddy template against an isolated loopback portal."""

import base64
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager, redirect_stdout
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import manage_accounts
from render_gateway import load_accounts, render_gateway

HOST = "portal.example.test"
ORIGIN = "https://" + HOST


class OriginPortal(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def read(self):
        data = {
            "method": self.command,
            "path": self.path,
            "host": self.headers.get("Host"),
            "origin": self.headers.get("Origin"),
            "cookie": self.headers.get("Cookie"),
            "credentials_received": "Authorization" in self.headers,
            "identity_received": "Cf-Access-Jwt-Assertion" in self.headers,
            "spoof_received": "X-Http-Method-Override" in self.headers,
        }
        body = json.dumps(data).encode()
        self.send_response(308 if self.path == "/redirect" else 200)
        if self.path == "/redirect":
            self.send_header("Location", "http://" + self.headers["Host"] + "/dashboards/top20/")
        if self.command == "POST":
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_header(
                "Set-Cookie", "qtrade_research_session=fixture; HttpOnly; Path=/; SameSite=lax"
            )
            self.send_header(
                "Set-Cookie",
                "qtrade_personal30k_s5_session=; Domain=example.test; "
                "Max-Age=0; Path=/; SameSite=lax; Secure",
            )
        self.send_header("Cache-Control", "public, max-age=600")
        self.send_header("Cloudflare-CDN-Cache-Control", "public, max-age=600")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    do_GET = do_HEAD = do_POST = read


@contextmanager
def portal(handler=OriginPortal):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def request(
    port,
    path="/",
    method="GET",
    *,
    authorization=None,
    host=HOST,
    edge_https=True,
    origin=None,
    extra=None,
    body=None,
):
    fields = {"Host": host}
    if edge_https:
        fields["X-Forwarded-Proto"] = "https"
    if authorization is not None:
        fields["Authorization"] = authorization
    if origin is not None:
        fields["Origin"] = origin
    fields.update(extra or {})
    connection = HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        connection.request(method, path, body, fields)
        with connection.getresponse() as response:
            return response.status, response.headers, response.read()
    finally:
        connection.close()


@contextmanager
def gateway(caddy, accounts, upstream, domain=HOST, **options):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / "Caddyfile"
        config.write_text(
            render_gateway(accounts, port, upstream, domain, **options), encoding="utf-8"
        )
        command = [caddy, "run", "--config", str(config), "--adapter", "caddyfile"]
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    if request(
                        port, "/_qtrade/logout", host=f"127.0.0.1:{port}", edge_https=False
                    )[0] == 401:
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("Isolated Caddy did not start with the generated configuration")
            yield port
        finally:
            process.terminate()
            process.wait(timeout=5)


def random_account(caddy, user):
    password = secrets.token_urlsafe(32)
    command = [caddy, "hash-password", "--algorithm", "bcrypt", "--bcrypt-cost", "10"]
    digest = subprocess.check_output(command, input=password + "\n", text=True).strip()
    auth = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()
    return digest, auth


class GatewayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.caddy = os.environ.get("QTRADE_CADDY", "caddy")
        owner_digest, cls.owner_auth = random_account(cls.caddy, "owner")
        guest_digest, cls.guest_auth = random_account(cls.caddy, "guest")
        cls.accounts = {"owner": owner_digest, "guest": guest_digest}
        origin_portal = portal()
        cls.upstream = origin_portal.__enter__()
        cls.addClassCleanup(origin_portal.__exit__, None, None, None)
        proxy = gateway(cls.caddy, cls.accounts, cls.upstream)
        cls.port = proxy.__enter__()
        cls.addClassCleanup(proxy.__exit__, None, None, None)

    def call(self, path, method="GET", **kwargs):
        kwargs.setdefault("authorization", self.owner_auth)
        return request(self.port, path, method, **kwargs)

    def post(self, path, **kwargs):
        kwargs.setdefault("origin", ORIGIN)
        kwargs.setdefault("extra", {"Content-Type": "application/json"})
        kwargs.setdefault("body", b"{}")
        return self.call(path, "POST", **kwargs)

    def test_authentication_covers_html_assets_and_all_data(self):
        for route in (
            "/",
            "/assets/app.js",
            "/api/data-service",
            "/dashboards/top20/api/profitability",
            "/dashboards/personal/",
            "/api/personal-research/session",
            "/_qtrade/logout",
        ):
            with self.subTest(route=route):
                code, headers, body = request(self.port, route)
                self.assertEqual(code, 401)
                self.assertTrue(headers.get("WWW-Authenticate", "").startswith("Basic realm="))
                self.assertEqual(headers.get("Cache-Control"), "private, no-store")
                self.assertNotIn(b"credentials_received", body)

    def test_other_hostname_and_plain_http_never_challenge(self):
        for kwargs, expected in [
            ({"host": "unknown.example.test"}, 421),
            ({"edge_https": False}, 403),
        ]:
            code, headers, _ = request(self.port, **kwargs)
            self.assertEqual(code, expected)
            self.assertIsNone(headers.get("WWW-Authenticate"))

    def test_owner_and_guest_can_read_and_wrong_credentials_are_rejected(self):
        for auth in (self.owner_auth, self.guest_auth):
            code, headers, body = self.call("/api/data-service?limit=2", authorization=auth)
            self.assertEqual(code, 200)
            self.assertEqual(headers.get("Cache-Control"), "private, no-store")
            self.assertIsNone(headers.get("Cloudflare-CDN-Cache-Control"))
            self.assertIsNone(headers.get("Access-Control-Allow-Origin"))
            self.assertEqual(headers.get("X-Frame-Options"), "DENY")
            self.assertIn("max-age=", headers.get("Strict-Transport-Security", ""))
            self.assertEqual(json.loads(body)["path"], "/api/data-service?limit=2")
        self.assertEqual(
            request(
                self.port, authorization="Basic " + base64.b64encode(b"owner:incorrect").decode()
            )[0],
            401,
        )

    def test_read_forwards_native_cookie_without_forwarding_either_origin_or_auth(self):
        code, _, body = self.call(
            "/api/personal-research/session",
            origin="https://unknown.example.test",
            extra={
                "Cookie": "qtrade_personal30k_s5_session=fixture",
                "Cf-Access-Jwt-Assertion": "untrusted",
                "X-HTTP-Method-Override": "POST",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(
            json.loads(body),
            {
                "method": "GET",
                "path": "/api/personal-research/session",
                "host": f"127.0.0.1:{self.upstream}",
                "origin": None,
                "cookie": "qtrade_personal30k_s5_session=fixture",
                "credentials_received": False,
                "identity_received": False,
                "spoof_received": False,
            },
        )

    def test_head_and_redirect_are_preserved(self):
        code, _, body = self.call("/", "HEAD")
        self.assertEqual((code, body), (200, b""))
        code, headers, _ = self.call("/redirect")
        self.assertEqual((code, headers.get("Location")), (308, "/dashboards/top20/"))

    def test_native_auth_uses_loopback_origin_and_preserves_secure_cookie_expiry(self):
        for path in (
            "/api/research/login",
            "/api/research/general/login",
            "/api/research/logout",
            "/api/personal-research/login",
            "/api/personal-research/logout",
        ):
            with self.subTest(path=path):
                code, headers, body = self.post(path)
                self.assertEqual(code, 200)
                received = json.loads(body)
                self.assertEqual(received["origin"], f"http://127.0.0.1:{self.upstream}")
                self.assertEqual(received["path"], path)
                self.assertFalse(received["credentials_received"])
                primary, revoked = headers.get_all("Set-Cookie")
                for field in (primary, revoked):
                    self.assertIn("; Secure; HttpOnly; SameSite=Strict", field)
                    self.assertNotIn("Domain=", field)
                    self.assertEqual(field.count("SameSite="), 1)
                self.assertIn("Max-Age=0", revoked)

    def test_native_auth_rejects_cross_origin_missing_origin_and_unsupported_body(self):
        path = "/api/research/login"
        for kwargs, expected in [
            ({"origin": None}, 403),
            ({"origin": "https://foreign.example.test"}, 403),
            ({"origin": f"{ORIGIN}, https://foreign.example.test"}, 403),
            ({"extra": {"Content-Type": "application/json", "Sec-Fetch-Site": "same-site"}}, 403),
            ({"extra": {"Content-Type": "text/plain"}}, 415),
            ({"body": b"a" * 8193}, 413),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(self.post(path, **kwargs)[0], expected)

    def test_portfolio_and_research_writes_are_blocked(self):
        for path in (
            "/api/research/general/jobs",
            "/api/personal-research/jobs",
            "/api/system/recover",
            "/api/orders/cancel",
            "/api/research/login/",
            "/api/research/login?extra=1",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.post(path)[0], 405)
        self.assertEqual(self.call("/", "PUT")[0], 405)
        self.assertEqual(self.call("/api/data-service", "OPTIONS")[0], 405)

    def test_browser_logout_confirmation_and_origin_guard(self):
        code, headers, body = self.call("/_qtrade/logout")
        self.assertEqual(code, 200)
        self.assertIsNone(headers.get("Clear-Site-Data"))
        self.assertIn(b'<form method="post"', body)
        code, headers, _ = self.post(
            "/_qtrade/logout",
            extra={"Content-Type": "application/x-www-form-urlencoded"},
            body=b"confirm=1",
        )
        self.assertEqual((code, headers.get("Clear-Site-Data")), (200, '"cookies"'))
        code, headers, _ = self.post("/_qtrade/logout", origin="https://foreign.example.test")
        self.assertEqual(code, 403)
        self.assertIsNone(headers.get("Clear-Site-Data"))

    def test_bootstrap_has_no_public_access_and_revoked_guest_cannot_read(self):
        with gateway(
            self.caddy, {"owner": self.accounts["owner"]}, self.upstream, domain=""
        ) as port:
            self.assertEqual(request(port, authorization=self.owner_auth)[0], 421)
            local = {"host": f"127.0.0.1:{port}", "edge_https": False}
            self.assertEqual(
                request(port, authorization=self.owner_auth, extra={"CF-Ray": "edge"}, **local)[0],
                421,
            )
            self.assertEqual(request(port, authorization=self.owner_auth, **local)[0], 200)
            self.assertEqual(request(port, authorization=self.guest_auth, **local)[0], 401)
            self.assertEqual(
                request(
                    port,
                    "/api/research/login",
                    "POST",
                    authorization=self.owner_auth,
                    origin=f"http://127.0.0.1:{port}",
                    body=b"{}",
                    **local,
                )[0],
                403,
            )

    def test_renderer_rejects_empty_and_invalid_configuration(self):
        with self.assertRaises(ValueError):
            render_gateway({})
        with self.assertRaises(ValueError):
            render_gateway(self.accounts, public_host="https://portal.example.test/")
        with self.assertRaises(ValueError):
            render_gateway(self.accounts, port=8140, upstream=8140)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "accounts.json"
            path.write_text('{"owner":"a","owner":"b"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate account"):
                load_accounts(path)

    def test_account_manager_adds_and_revokes_an_invitee(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "accounts.json"
            path.write_text(json.dumps({"owner": self.accounts["owner"]}), encoding="utf-8")
            password = secrets.token_urlsafe(32)
            account_args = ["manage_accounts.py", "--accounts", str(path)]
            with (
                patch.object(sys, "argv", account_args + ["set", "invitee", "--caddy", self.caddy]),
                patch("manage_accounts.getpass.getpass", side_effect=[password, password]),
                redirect_stdout(StringIO()),
            ):
                manage_accounts.main()
            accounts = load_accounts(path)
            self.assertEqual(set(accounts), {"owner", "invitee"})
            self.assertFalse(password in path.read_text(encoding="utf-8"))

            authorization = "Basic " + base64.b64encode(f"invitee:{password}".encode()).decode()
            with gateway(self.caddy, accounts, self.upstream) as port:
                self.assertEqual(request(port, authorization=authorization)[0], 200)

            with (
                patch.object(sys, "argv", account_args + ["list"]),
                redirect_stdout(StringIO()) as output,
            ):
                manage_accounts.main()
            self.assertEqual(output.getvalue().splitlines(), ["invitee", "owner"])
            with (
                patch.object(sys, "argv", account_args + ["remove", "invitee"]),
                redirect_stdout(StringIO()),
            ):
                manage_accounts.main()
            self.assertEqual(set(load_accounts(path)), {"owner"})


if __name__ == "__main__":
    unittest.main()
