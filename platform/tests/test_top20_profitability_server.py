"""Exercise the read-only HTTP entry points used by the PAPER page."""
from contextlib import closing, contextmanager
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import tempfile
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from scripts.serve_top20_paper_profitability import make_handler
import test_paper_profitability as profitability_fixture


@contextmanager
def running_server(root):
    page = root / 'page.html'
    page.write_text('<h1>PAPER</h1>', encoding='utf-8')
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(root, page))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield 'http://127.0.0.1:' + str(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class ProfitabilityServerTests(unittest.TestCase):
    def test_http_uses_completed_live_ledger_when_archive_is_still_empty(self):
        fixture = profitability_fixture.PaperProfitabilityTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        config = {**fixture.config, 'shared_daily_root': str(fixture.root.parent / 'daily')}
        (fixture.root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
        archived = fixture.root / 'ledger-snapshots' / 'target-2026-11-18' / 'forward.sqlite'
        archived.parent.mkdir(parents=True)
        with closing(sqlite3.connect(archived)) as destination:
            fixture.book.db.backup(destination)
        fixture.observe()
        self.assertEqual(fixture.report()['completed_sessions'], 0)
        with running_server(fixture.root) as address:
            with urlopen(address + '/api/profitability') as response:
                report = json.load(response)
            self.assertEqual(report['completed_sessions'], 1)
            self.assertEqual(report['last_session'], '2026-11-17')
            self.assertEqual(
                report['forward_database'],
                str((fixture.database_root / 'forward.sqlite').resolve()),
            )
            config.pop('runtime_root')
            (fixture.root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
            with urlopen(address + '/api/profitability') as response:
                archived_report = json.load(response)
            self.assertEqual(archived_report['completed_sessions'], 0)
            self.assertEqual(archived_report['forward_database'], str(archived.resolve()))

    def test_pending_account_and_report_have_no_completed_return_points(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {
                'account_id': 'test-paper', 'profile_id': 'test-profile',
                'opening_cash': '1000000', 'runtime_root': str(root / 'ledger'),
                'shared_daily_root': str(root / 'daily'), 'first_session': '2026-11-17',
                'sessions': ['2026-11-17'],
            }
            status = {'account_id': 'test-paper', 'completed_sessions': 0, 'state': 'WAITING_REAL_CLOSE'}
            (root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
            (root / 'status.json').write_text(json.dumps(status), encoding='utf-8')
            before = (root / 'config.json').read_bytes(), (root / 'status.json').read_bytes()
            with running_server(root) as address:
                with urlopen(address + '/api/status') as response:
                    self.assertEqual(json.load(response), status)
                with urlopen(address + '/api/profitability') as response:
                    report = json.load(response)
                self.assertEqual(report['completed_sessions'], 0)
                self.assertEqual(report['daily'], [])
                self.assertEqual(report['net_etf_benchmark']['series'], [])
                self.assertIsNone(report['net_etf_benchmark']['net_return'])
                with self.assertRaises(HTTPError) as error:
                    urlopen(address + '/config.json')
                self.assertEqual(error.exception.code, 404)
                error.exception.close()
            self.assertEqual(before, ((root / 'config.json').read_bytes(), (root / 'status.json').read_bytes()))
            self.assertFalse((root / 'ledger').exists())


if __name__ == '__main__':
    unittest.main()
