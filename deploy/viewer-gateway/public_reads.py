"""Project the approved public JSON routes from the existing loopback QTrade portal."""

import argparse
import json
import re
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl

from personal_portal import CANCEL_PATH, PortalError
from personal_scenario import simulate

ASSETS = Path(__file__).resolve().parent
PERSONAL_METRICS = "/dashboards/api/personal"
STUDY_API = "/research/personal/api/"
SCENARIOS = STUDY_API + "scenarios"
WORKBENCH = STUDY_API + "workbench"
SEALED_DOWNLOAD = re.compile(re.escape(STUDY_API) + r"exports/([a-z0-9_]{1,48})")
PRIVATE_DOWNLOAD = re.compile(r"/research/personal/private/downloads/([a-z0-9-]{1,48})")
PUBLIC_PAGES = {
    "/dashboards/": "dashboard.html",
    "/research/personal/": "personal_research.html",
}
DATA_STATUS = "/api/data-service"
DATA_ROOT = "/api/research/data/"
TOP20_STATUS = "/dashboards/top20/api/status"
TOP20_PROFIT = "/dashboards/top20/api/profitability"
SCHEMAS = {
    DATA_STATUS: "qtrade.unified-daily-status.v1",
    "/api/research/catalog": "qtrade.research-workflow.v1",
    "/api/research/general": "qtrade.general-research-catalog.v1",
    TOP20_STATUS: "qtrade.top20-paper-status.v1",
    TOP20_PROFIT: "qtrade.paper-profitability.v1",
}
QUERY_FIELDS = {
    DATA_ROOT + "bars": {"instrument", "adjust", "start", "end", "limit"},
    DATA_ROOT + "securities": {"query", "offset", "limit"},
}
PUBLIC_JSON_ROUTES = (
    *SCHEMAS,
    "/api/research/general/health",
    DATA_ROOT + "summary",
    DATA_ROOT + "quality",
    *QUERY_FIELDS,
)
MAX_BODY = 8 * 1024 * 1024
PRIVATE_FIELDS = {
    "access_token",
    "account_root",
    "api_key",
    "authorization",
    "cookie",
    "database_path",
    "file_path",
    "files",
    "forward_database",
    "local_path",
    "password",
    "password_hash",
    "private_key",
    "profile_path",
    "runtime_root",
    "secret",
    "secret_key",
    "session_key",
    "source_path",
    "source_root",
    "ssh_host",
    "ssh_key",
    "token",
}
PRIVATE_LOCATION = re.compile(
    r"(?i)(?:^|\s)(?:[a-z]:[\\/]|[/\\][^\s]|(?:file|ssh|sftp):|git@)|://[^/\s]+@"
)


def check_public(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in PRIVATE_FIELDS or PRIVATE_LOCATION.search(key):
                raise ValueError("Protected metadata in public response")
            check_public(child)
    elif isinstance(value, list):
        for child in value:
            check_public(child)
    elif isinstance(value, str) and PRIVATE_LOCATION.search(value):
        raise ValueError("Protected location in public response")


def project(path: str, raw: bytes) -> bytes:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TypeError("Public response must be a JSON object")
    if path in SCHEMAS and value.get("schema_version") != SCHEMAS[path]:
        raise ValueError("Unexpected public response schema")
    if path in {TOP20_STATUS, TOP20_PROFIT}:
        if (
            value.get("broker_orders_enabled") is not False
            or value.get("live_trading_enabled") is not False
        ):
            raise ValueError("Top20 is not an approved simulation response")
    elif not path.startswith(DATA_ROOT) and (
        value.get("external_order_transmission") is not False
        or value.get("live_trading_enabled") is not False
    ):
        raise ValueError("Unexpected trading authority in public response")

    if path == DATA_STATUS:
        value.pop("files", None)
    elif path == TOP20_STATUS:
        if value.get("error") is not None:
            value["error"] = {"message": "当前数据源暂不可用。"}
    elif path == TOP20_PROFIT:
        value.pop("forward_database", None)
        for point in value["net_etf_benchmark"]["series"]:
            point.pop("source_path", None)

    check_public(value)
    if path in {DATA_STATUS, TOP20_STATUS, TOP20_PROFIT}:
        return json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    # The research workbench verifies the checksums carried by these documents.
    return raw


def public_target(target: str) -> tuple[str, str]:
    path, _, query = target.partition("?")
    if path not in PUBLIC_JSON_ROUTES:
        raise LookupError("Route is outside the public projection")
    if len(query) > 2048:
        raise ValueError("Query is too long")
    pairs = parse_qsl(
        query, keep_blank_values=True, strict_parsing=True, max_num_fields=5
    )
    names = {name for name, _ in pairs}
    if len(pairs) != len(names) or not names <= QUERY_FIELDS.get(path, set()):
        raise ValueError("Unsupported public query")
    return path, f"{path}?{query}" if query else path


def handler(upstream: int, personal=None, workbench=None):
    class PublicReads(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(
            self,
            status: int,
            payload: bytes,
            mime="application/json; charset=utf-8",
            headers=(),
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in headers:
                if name.lower() in {"set-cookie", "content-disposition", "x-artifact-sha256"}:
                    self.send_header(name, value)
            self.send_header("Content-Length", str(len(payload)))
            try:
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(payload)
            except ConnectionError:
                # A navigation or client timeout can close the request while reading the source.
                pass

        def read_public(self) -> None:
            if self.path in PUBLIC_PAGES:
                try:
                    content = (ASSETS / PUBLIC_PAGES[self.path]).read_bytes()
                except OSError:
                    self.reply(503, b'{"detail":"Page unavailable"}')
                    return
                self.reply(200, content, "text/html; charset=utf-8")
                return
            if self.path.partition("?")[0] in {"/", "/index.html"}:
                self.main_page()
                return
            if self.path == WORKBENCH or SEALED_DOWNLOAD.fullmatch(self.path) or PRIVATE_DOWNLOAD.fullmatch(self.path):
                self.workbench_request()
                return
            if self.path == PERSONAL_METRICS or self.path.startswith(STUDY_API):
                self.personal_request()
                return
            try:
                path, target = public_target(self.path)
            except LookupError:
                self.reply(404, b'{"detail":"Not a public read route"}')
                return
            except ValueError:
                self.reply(400, b'{"detail":"Unsupported public query"}')
                return
            if self.headers.get("Content-Length", "0") != "0" or self.headers.get(
                "Transfer-Encoding"
            ):
                self.reply(400, b'{"detail":"Public read cannot carry a body"}')
                return

            connection = HTTPConnection("127.0.0.1", upstream, timeout=15)
            try:
                connection.request(
                    "GET", target, headers={"Accept": "application/json"}
                )
                with connection.getresponse() as response:
                    status = response.status
                    if status == 200:
                        if response.headers.get_content_type() != "application/json":
                            raise ValueError("Expected upstream JSON")
                        raw = response.read(MAX_BODY + 1)
                        if len(raw) > MAX_BODY:
                            raise ValueError("Oversized public response")
                        payload = project(path, raw)
                    elif status in {400, 404, 422, 503}:
                        payload = (
                            b'{"detail":"Public data is unavailable for this request"}'
                        )
                    else:
                        raise ValueError(
                            "Unexpected status for an approved public route"
                        )
            except (
                HTTPException,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                RecursionError,
            ):
                status, payload = (
                    502,
                    b'{"detail":"Public response could not be verified"}',
                )
            finally:
                connection.close()
            self.reply(status, payload)

        def workbench_request(self):
            from personal_workbench import READ_ERRORS

            private = PRIVATE_DOWNLOAD.fullmatch(self.path)
            if private and self.headers.get("X-QTrade-Research-Owner") != "verified":
                self.reply(403, b'{"detail":"Owner access required"}')
                return
            if workbench is None:
                self.reply(503, b'{"detail":"Research workbench source not configured"}')
                return
            try:
                if self.path == WORKBENCH:
                    data = json.dumps(workbench.snapshot(), ensure_ascii=False, allow_nan=False).encode()
                    self.reply(200, data)
                    return
                if private:
                    name, payload, digest = workbench.private_download(private.group(1))
                else:
                    name, payload, digest = workbench.sealed_download(SEALED_DOWNLOAD.fullmatch(self.path).group(1))
                headers = [("Content-Disposition", f'attachment; filename="{name}"')]
                if digest:
                    headers.append(("X-Artifact-SHA256", digest))
                mime = "text/csv; charset=utf-8" if name.endswith(".csv") else "application/octet-stream"
                self.reply(200, payload, mime, headers)
            except PortalError as exc:
                self.reply(exc.status, json.dumps({"detail": exc.detail}, ensure_ascii=False).encode())
            except READ_ERRORS:
                self.reply(502, b'{"detail":"Research evidence could not be verified"}')

        def main_page(self):
            # Fragments are only visible to the browser. Existing /#/data and /#/research links
            # still need the native SPA; the bare host opens the unified dashboard.
            connection = HTTPConnection("127.0.0.1", upstream, timeout=10)
            try:
                connection.request("GET", "/")
                with connection.getresponse() as res:
                    html = res.read(1024 * 1024 + 1)
                    if (
                        res.status != 200
                        or b"<head>" not in html
                        or len(html) > 1024 * 1024
                    ):
                        raise ValueError("Missing portal index")
                entry = b'<script>if(!location.hash||location.hash==="#/"){location.replace("/dashboards/")}</script>'
                self.reply(
                    200,
                    html.replace(b"<head>", b"<head>" + entry, 1),
                    "text/html; charset=utf-8",
                )
            except (HTTPException, OSError, ValueError):
                self.reply(503, b'{"detail":"Main portal unavailable"}')
            finally:
                connection.close()

        def personal_request(self):
            if personal is None:
                self.reply(503, b'{"detail":"Personal source not configured"}')
                return
            body = b""
            if self.command == "POST":
                expected_origin = f"http://127.0.0.1:{self.server.server_port}"
                if (
                    self.headers.get("Origin") != expected_origin
                    or self.headers.get("X-QTrade-Public-Study") != "same-origin-v1"
                ):
                    self.reply(403, b'{"detail":"Same-origin study required"}')
                    return
                length = self.headers.get("Content-Length", "")
                if (
                    self.headers.get_content_type() != "application/json"
                    or not length.isascii()
                    or not length.isdigit()
                    or len(length) > 4
                    or not 0 < int(length) <= 8192
                    or self.headers.get("Transfer-Encoding")
                ):
                    self.reply(400, b'{"detail":"Expected a JSON study request"}')
                    return
                body = self.rfile.read(int(length))
            if self.path == SCENARIOS:
                if self.command != "POST":
                    self.reply(405, b'{"detail":"POST a scenario"}')
                    return
                status, metrics, _ = personal.handle(
                    "GET", PERSONAL_METRICS, {}, lambda: b""
                )
                if status != 200:
                    self.reply(status, metrics)
                    return
                try:
                    result = simulate(json.loads(metrics), json.loads(body))
                    self.reply(200, json.dumps(result).encode())
                except (ValueError, LookupError) as exc:
                    self.reply(
                        503 if isinstance(exc, LookupError) else 400,
                        json.dumps({"detail": str(exc)}).encode(),
                    )
                return
            status, payload, extra = personal.handle(
                self.command, self.path, self.headers, lambda: body
            )
            self.reply(status, payload, headers=extra)

        def do_POST(self):
            if self.path in (STUDY_API + "jobs", SCENARIOS) or CANCEL_PATH.fullmatch(self.path):
                self.personal_request()
            else:
                self.deny_write()

        def deny_write(self) -> None:
            self.reply(405, b'{"detail":"Public reads only"}')

        do_GET = do_HEAD = read_public
        do_PUT = do_PATCH = do_DELETE = do_OPTIONS = deny_write

    return PublicReads


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-port", type=int, default=18142)
    parser.add_argument("--upstream-port", type=int, default=8140)
    parser.add_argument("--personal-credentials", type=Path)
    parser.add_argument("--personal-evidence-port", type=int)
    parser.add_argument("--archive-job", action="append", default=[])
    args = parser.parse_args()
    if not (
        1024 <= args.listen_port <= 65535
        and 1024 <= args.upstream_port <= 65535
        and args.listen_port != args.upstream_port
    ):
        parser.error("Use distinct loopback ports from 1024 to 65535")
    if args.personal_evidence_port is not None and (
        not 1024 <= args.personal_evidence_port <= 65535
        or args.personal_evidence_port in {args.listen_port, args.upstream_port}
    ):
        parser.error("Use a distinct loopback port for sealed research")
    if any(not re.fullmatch(r"[0-9a-f]{32}", job) for job in args.archive_job):
        parser.error("Use original archived job identifiers")
    personal = None
    workbench = None
    if args.personal_credentials is not None:
        from personal_portal import PersonalPortal
        from personal_workbench import PersonalWorkbench

        personal = PersonalPortal(args.upstream_port, args.personal_credentials)
        workbench = PersonalWorkbench(personal, args.personal_evidence_port, args.archive_job)
    with ThreadingHTTPServer(
        ("127.0.0.1", args.listen_port), handler(args.upstream_port, personal, workbench)
    ) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
