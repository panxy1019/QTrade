"""Create, explicitly start, or view the independent Top20 PAPER account."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import time

from qtrade.research.daily_top20_paper import DailyTop20Paper, create, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('create','run','serve','status'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--request',type=Path)
    parser.add_argument('--actor')
    parser.add_argument('--port',type=int)
    args = parser.parse_args()
    if os.environ.get('LIVE_TRADING_ENABLED','false').lower() != 'false':
        raise ValueError('TOP20_LIVE_MUST_REMAIN_DISABLED')
    if args.action == 'create':
        if args.request is None or not args.actor:
            parser.error('create requires --request and --actor')
        config = create(args.root,read(args.request),args.actor)
        print(json.dumps({'state':'NEW_TOP20_PAPER_CREATED','profile_id':config['profile_id'],
            'universe_count':len(config['universe']),'first_session':config['sessions'][0]}))
    elif args.action == 'status':
        print(json.dumps(read(args.root/'status.json')))
    elif args.action == 'run':
        if not args.actor:
            parser.error('run requires the explicit start or reconciliation actor')
        account = DailyTop20Paper(args.root,actor=args.actor)
        while True:
            try:
                status = account.tick()
            except Exception as error:
                account.book.bundle.report_incident('Top20 PAPER requires reconciliation')
                account.phase = 'HALTED_RECONCILIATION_REQUIRED'
                status = account.publish_status({'type':type(error).__name__,'message':str(error)})
                account.snapshot('interrupted-'+str(time.time_ns()))
                print(json.dumps(status),flush=True)
                raise
            if status['state'] == 'PAPER_WINDOW_COMPLETE':
                break
            time.sleep(30)
    else:
        page = Path(__file__).resolve().parents[1]/'web/top20-paper.html'
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.split('?',1)[0] == '/api/status':
                    body = (args.root/'status.json').read_bytes()
                    content_type = 'application/json; charset=utf-8'
                elif self.path == '/':
                    body = page.read_bytes()
                    content_type = 'text/html; charset=utf-8'
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type',content_type)
                self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self,*args):
                pass
        if args.port is None:
            parser.error("--port is required to serve a Top20 account")
        ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__ == '__main__':
    main()
