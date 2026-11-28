from contextlib import closing, contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from scripts import serve_qtrade_portal as portal


@contextmanager
def serve(handler, **attributes):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        vars(server).update(attributes)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()


def call(port, path, method="GET", **headers):
    with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
        conn.request(method, path, "{}" if method == "POST" else None,
                     headers={"Host": f"localhost:{port}", **headers})
        with conn.getresponse() as response:
            return response.status, response.read()


class OriginalPage(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/":
            raw = self.server.original_index
        else:
            raw = (self.path + "|" + self.headers.get("Cookie", "")).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        raw = (self.headers.get("Origin", "") + "|" + self.headers.get("Cookie", "")).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test_main_and_native_dashboards_share_an_entry(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_bytes(b"QTrade workspace")
    top20 = b"<body><script>fetch('/api/status');fetch('/api/profitability')</script></body>"
    personal = b'<body><script src="/assets/personal.js"></script></body>'
    with serve(OriginalPage, original_index=b"original main") as main_port, \
         serve(OriginalPage, original_index=top20) as top_port, \
         serve(OriginalPage, original_index=personal) as personal_port:
        monkeypatch.setattr(portal, "MAIN", (main_port, portal.MAIN[1], portal.MAIN[2]))
        monkeypatch.setattr(portal, "TOP20", (top_port, portal.TOP20[1], None))
        monkeypatch.setattr(portal, "PERSONAL", (personal_port, portal.PERSONAL[1], portal.PERSONAL[2]))
        with serve(portal.PortalHandler, static_root=tmp_path) as port:
            assert call(port, "/") == (200, b"QTrade workspace")
            assert call(port, "/api/data-service") == (200, b"/api/data-service|")
            assert call(port, "/dashboards/top20")[0] == 308
            status, content = call(port, "/dashboards/top20/")
            assert status == 200 and b"/dashboards/top20/api/profitability" in content
            assert b'href="/#/paper"' in content
            assert call(port, "/dashboards/top20/api/status", Cookie="qtrade_research_session=demo") == (
                200, b"/api/status|"
            )
            status, content = call(port, "/dashboards/personal/")
            assert status == 200 and b"/dashboards/personal/assets/personal.js" in content
            assert call(port, "/dashboards/personal/assets/personal.js") == (200, b"/assets/personal.js|")
            assert call(port, "/dashboards/unknown/")[0] == 404


def test_portal_keeps_original_cookie_scopes_and_checks_browser_origin(tmp_path, monkeypatch):
    main_cookie, personal_cookie = portal.MAIN[2], portal.PERSONAL[2]
    both = main_cookie + "=workspace; " + personal_cookie + "=personal"
    with serve(OriginalPage, original_index=b"main") as main_port, \
         serve(OriginalPage, original_index=b"personal") as personal_port:
        monkeypatch.setattr(portal, "MAIN", (main_port, portal.MAIN[1], main_cookie))
        monkeypatch.setattr(portal, "PERSONAL", (personal_port, portal.PERSONAL[1], personal_cookie))
        with serve(portal.PortalHandler, static_root=tmp_path) as port:
            assert call(port, "/api/research/session", Cookie=both) == (
                200, ("/api/research/session|" + main_cookie + "=workspace").encode()
            )
            assert call(port, "/api/personal-research/session", Cookie=both) == (
                200, ("/api/personal-research/session|" + personal_cookie + "=personal").encode()
            )
            assert call(port, "/api/personal-research/login", "POST", Origin="https://example.test")[0] == 403
            assert call(port, "/api/personal-research/login", "POST", Origin=f"http://localhost:{port}",
                        Cookie=both) == (200, (portal.PERSONAL[1] + "|" + personal_cookie + "=personal").encode())
            assert call(port, "/dashboards/top20/api/status", "POST", Origin=f"http://localhost:{port}")[0] == 405
