"""Project the approved public JSON routes from the existing loopback QTrade portal."""

import argparse
import json
import re
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl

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
        raise ValueError("Public response must be a JSON object")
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
    pairs = parse_qsl(query, keep_blank_values=True, strict_parsing=True, max_num_fields=5)
    names = {name for name, _ in pairs}
    if len(pairs) != len(names) or not names <= QUERY_FIELDS.get(path, set()):
        raise ValueError("Unsupported public query")
    return path, f"{path}?{query}" if query else path


def handler(upstream: int):
    class PublicReads(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, status: int, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

        def read_public(self) -> None:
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
                connection.request("GET", target, headers={"Accept": "application/json"})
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
                        payload = b'{"detail":"Public data is unavailable for this request"}'
                    else:
                        raise ValueError("Unexpected status for an approved public route")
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

        def deny_write(self) -> None:
            self.reply(405, b'{"detail":"Public reads only"}')

        do_GET = do_HEAD = read_public
        do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = deny_write

    return PublicReads


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-port", type=int, default=18142)
    parser.add_argument("--upstream-port", type=int, default=8140)
    args = parser.parse_args()
    if not (
        1024 <= args.listen_port <= 65535
        and 1024 <= args.upstream_port <= 65535
        and args.listen_port != args.upstream_port
    ):
        parser.error("Use distinct loopback ports from 1024 to 65535")
    with ThreadingHTTPServer(
        ("127.0.0.1", args.listen_port), handler(args.upstream_port)
    ) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
