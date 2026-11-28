"""Serve the existing PAPER account and its read-only profitability analysis."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from qtrade.research.paper_profitability import build_paper_profitability


def benchmark_observations(account_root: Path) -> list[Path]:
    config = json.loads((account_root / 'config.json').read_bytes())
    state_path = account_root / 'state.json'
    state = json.loads(state_path.read_bytes()) if state_path.exists() else {}
    snapshots = Path(config['shared_daily_root']) / 'snapshots'
    return sorted(path for day in state.get('completed_sessions', [])
                  for path in (snapshots / day).glob('*/benchmark-observation.json'))


def make_handler(account_root: Path, page: Path):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            try:
                if route == '/api/status':
                    body = (account_root / 'status.json').read_bytes()
                    content_type = 'application/json; charset=utf-8'
                elif route == '/api/profitability':
                    config = json.loads((account_root / 'config.json').read_bytes())
                    runtime_root = config.get('runtime_root')
                    database = Path(runtime_root) / 'forward.sqlite' if runtime_root else None
                    if database is not None and not database.is_file():
                        database = None
                    report = build_paper_profitability(
                        account_root, forward_database=database,
                        benchmark_observations=benchmark_observations(account_root))
                    body = json.dumps(report, ensure_ascii=False, allow_nan=False).encode('utf-8')
                    content_type = 'application/json; charset=utf-8'
                elif route == '/':
                    body = page.read_bytes()
                    content_type = 'text/html; charset=utf-8'
                else:
                    self.send_error(404)
                    return
            except Exception:
                body = json.dumps({'state': 'READ_ONLY_REPORT_UNAVAILABLE'}).encode('utf-8')
                self.send_response(503)
                content_type = 'application/json; charset=utf-8'
            else:
                self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--page', type=Path, default=Path(__file__).resolve().parents[1] / 'web/top20-paper.html')
    args = parser.parse_args()
    if os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() != 'false':
        raise ValueError('PAPER_ANALYTICS_LIVE_MUST_REMAIN_DISABLED')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(args.root, args.page))
    server.serve_forever()


if __name__ == '__main__':
    main()
