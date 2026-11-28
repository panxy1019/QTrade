"""Serve the QTrade desktop workbench and its existing account dashboards."""

from argparse import ArgumentParser
from http.client import HTTPConnection, HTTPException
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import Path
import re
from shutil import copyfileobj
from urllib.parse import unquote, urlsplit


MAIN = (0, "http://localhost:8000", "qtrade_research_session")
PERSONAL = (0, "http://localhost:8001", "qtrade_personal_session")
TOP20 = (0, "http://localhost:8002", None)
ASSET = re.compile(r"/assets/[A-Za-z0-9_.-]+")
DESKTOP_BOOKMARK_HOSTS = {"localhost:8140", "127.0.0.1:8140"}
REQUEST_HEADERS = ("Accept", "Content-Type", "If-None-Match", "If-Modified-Since", "Range")
SKIPPED_RESPONSE_HEADERS = {"connection", "keep-alive", "proxy-authenticate",
                            "proxy-authorization", "te", "trailer", "transfer-encoding",
                            "upgrade", "server", "date"}
BACK_LINK = (
    '<nav aria-label="QTrade 导航" style="padding:10px 20px;background:#141c2b;'
    'font:14px system-ui"><a style="color:#a5d0ff" href="/#/paper">返回模拟交易</a></nav>'
).encode("utf-8")


def native_page(body, service):
    if body.count(b"<body>") != 1:
        raise ValueError("Dashboard document has no single body")
    if service == TOP20:
        for suffix in (b"status", b"profitability"):
            original = b"'/api/" + suffix + b"'"
            if body.count(original) != 1:
                raise ValueError("Top20 dashboard API path changed")
            body = body.replace(original, b"'/dashboards/top20/api/" + suffix + b"'")
    else:
        body = body.replace(b'="/assets/', b'="/dashboards/personal/assets/')
    return body.replace(b"<body>", b"<body>" + BACK_LINK, 1)


class PortalHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Authentication bodies, cookies and URLs are not needed in service logs.
        return

    def do_GET(self):
        self.dispatch()

    def do_HEAD(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def desktop_dashboard_port(self):
        if self.headers.get("Host") in DESKTOP_BOOKMARK_HOSTS:
            return getattr(self.server, "desktop_dashboard_port", None)
        return None

    def dispatch(self):
        host = self.headers.get("Host", "")
        local_hosts = {f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}"}
        if getattr(self.server, "desktop_dashboard_port", None) is not None:
            local_hosts |= DESKTOP_BOOKMARK_HOSTS
        if host not in local_hosts:
            self.send_error(400, "QTrade desktop origin required")
            return
        raw = self.path
        if not raw.startswith("/") or raw.startswith("//"):
            self.send_error(400, "Invalid portal path")
            return
        path = raw.partition("?")[0]
        decoded = unquote(path)
        if "\\" in decoded or "\x00" in decoded or any(p in {".", ".."} for p in decoded.split("/")):
            self.send_error(400, "Invalid portal path")
            return
        reading = self.command in ("GET", "HEAD")
        if not reading and self.headers.get("Origin") != "http://" + host:
            self.send_error(403, "QTrade desktop origin required")
            return

        if path in ("/dashboards/top20", "/dashboards/personal") and reading:
            self.send_response(308)
            self.send_header("Location", path + "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path.startswith("/dashboards/"):
            if not reading:
                self.send_error(405)
            elif path in ("/dashboards/top20/", "/dashboards/personal/"):
                self.relay(TOP20 if path == "/dashboards/top20/" else PERSONAL, "/", page=True)
            elif path in ("/dashboards/top20/api/status", "/dashboards/top20/api/profitability"):
                self.relay(TOP20, raw.removeprefix("/dashboards/top20"))
            elif path.startswith("/dashboards/personal/assets/") and ASSET.fullmatch(
                path.removeprefix("/dashboards/personal")
            ):
                self.relay(PERSONAL, raw.removeprefix("/dashboards/personal"))
            else:
                self.send_error(404)
            return
        if path == "/api/personal-research" or path.startswith(("/api/personal-research/", "/api/personal-p3/")):
            self.relay(PERSONAL, raw)
            return

        if reading:
            if path in ("/", "/index.html"):
                self.static_file("index.html")
                return
            if ASSET.fullmatch(path) and (self.server.static_root / path[1:]).is_file():
                self.static_file(path[1:])
                return
        self.relay(MAIN, raw)

    def static_file(self, name):
        path = self.server.static_root / name
        try:
            with path.open("rb") as stream:
                viewer_port = self.desktop_dashboard_port()
                body = (desktop_bookmark_page(stream.read(), viewer_port)
                        if name == "index.html" and viewer_port is not None else None)
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(len(body) if body is not None else path.stat().st_size))
                self.send_header("Cache-Control", "no-store" if name == "index.html" else "public, max-age=31536000, immutable")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                if self.command == "GET":
                    if body is None:
                        copyfileobj(stream, self.wfile, 65536)
                    else:
                        self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def relay(self, service, target, page=False):
        port, origin, cookie_name = service
        if not port:
            self.send_error(503, "QTrade upstream not configured")
            return
        headers = {name: self.headers[name] for name in REQUEST_HEADERS if name in self.headers}
        headers["Host"] = urlsplit(origin).netloc
        body = None
        if self.command == "POST":
            length = self.headers.get("Content-Length", "0")
            if not length.isdecimal() or self.headers.get("Transfer-Encoding"):
                self.send_error(400, "Invalid request body length")
                return
            if int(length) > 8 * 1024 * 1024:
                self.send_error(413)
                return
            body = self.rfile.read(int(length))
            headers["Origin"] = origin
        if cookie_name:
            try:
                cookies = SimpleCookie(self.headers.get("Cookie", ""))
            except CookieError:
                self.send_error(400, "Malformed session cookie")
                return
            if cookie_name in cookies:
                headers["Cookie"] = cookie_name + "=" + cookies[cookie_name].coded_value
        upstream = HTTPConnection("127.0.0.1", port, timeout=30)
        started = False
        try:
            # The same-origin request is verified above before translating to the original service origin.
            upstream.request("GET" if page else self.command, target, body=body, headers=headers)
            with upstream.getresponse() as response:
                modified = native_page(response.read(2 * 1024 * 1024), service) if page and response.status == 200 else None
                viewer_port = self.desktop_dashboard_port()
                if modified is not None and viewer_port is not None:
                    anchor = "#top20" if service == TOP20 else "#personal"
                    modified = desktop_bookmark_page(modified, viewer_port, anchor)
                self.send_response(response.status)
                started = True
                for name, value in response.getheaders():
                    lower = name.lower()
                    if lower in SKIPPED_RESPONSE_HEADERS:
                        continue
                    if lower == "set-cookie" and (not cookie_name or not value.startswith(cookie_name + "=")):
                        continue
                    if modified is not None and lower in {"content-length", "etag", "cache-control"}:
                        continue
                    if lower == "location" and value.startswith(origin + "/"):
                        value = value.removeprefix(origin)
                    self.send_header(name, value)
                if modified is not None:
                    self.send_header("Content-Length", str(len(modified)))
                    self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if self.command != "HEAD":
                    if modified is not None:
                        self.wfile.write(modified)
                    else:
                        copyfileobj(response, self.wfile, 65536)
        except (OSError, HTTPException, ValueError):
            if started:
                self.close_connection = True
            else:
                self.send_error(502, "QTrade upstream unavailable")
        finally:
            upstream.close()


def desktop_bookmark_page(body, viewer_port, anchor=""):
    if body.count(b"<head>") != 1:
        return body
    empty_hash = " && !here.hash" if not anchor else ""
    script = (
        '<script id="qtrade-desktop-bookmark">(()=>{const here=window.location;'
        'if(here.protocol==="http:" && here.port==="8140" && '
        '(here.hostname==="localhost" || here.hostname==="127.0.0.1")'
        + empty_hash + ') here.replace("http://"+here.hostname+":'
        + str(viewer_port) + '/dashboards/' + anchor + '");})();</script>'
    ).encode("ascii")
    return body.replace(b"<head>", b"<head>" + script, 1)


def tcp_port(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise ValueError("TCP port out of range")
    return port


def main():
    global MAIN, PERSONAL, TOP20
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--static-root", type=Path, required=True)
    parser.add_argument("--port", type=tcp_port, default=8008)
    parser.add_argument("--desktop-dashboard-port", type=tcp_port)
    parser.add_argument("--platform-port", type=tcp_port)
    parser.add_argument("--platform-origin-port", type=tcp_port)
    parser.add_argument("--personal-port", type=tcp_port)
    parser.add_argument("--personal-origin-port", type=tcp_port)
    parser.add_argument("--personal-cookie", default=PERSONAL[2])
    parser.add_argument("--top20-port", type=tcp_port)
    args = parser.parse_args()
    if args.desktop_dashboard_port == 8140:
        parser.error("Desktop dashboard port must differ from 8140")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", args.personal_cookie) or args.personal_cookie == MAIN[2]:
        parser.error("Personal session cookie must have a distinct valid name")
    if args.platform_port:
        origin = args.platform_origin_port or args.platform_port
        MAIN = (args.platform_port, f"http://localhost:{origin}", MAIN[2])
    if args.personal_port:
        origin = args.personal_origin_port or args.personal_port
        PERSONAL = (args.personal_port, f"http://localhost:{origin}", args.personal_cookie)
    if args.top20_port:
        TOP20 = (args.top20_port, f"http://localhost:{args.top20_port}", None)
    static_root = args.static_root.resolve(strict=True)
    if not (static_root / "index.html").is_file():
        parser.error("No built QTrade index in static root")
    with ThreadingHTTPServer(("127.0.0.1", args.port), PortalHandler) as server:
        server.static_root = static_root
        server.desktop_dashboard_port = args.desktop_dashboard_port
        server.serve_forever()


if __name__ == "__main__":
    main()
