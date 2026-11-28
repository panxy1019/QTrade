import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

from personal_scenario import simulate
from public_reads import PERSONAL_METRICS, SCENARIOS, handler


def snapshot():
    account = {
        "status": {"last_session": "2024-06-14"},
        "profitability": {
            "latest_nav_cny": "12345.60",
            "stock_market_value_cny": "1500",
        },
    }
    return {"accounts": {"p4": account}}


class PersonalScenarioTests(unittest.TestCase):
    def test_uniform_shock_only_revalues_the_settled_stock_sleeve(self):
        result = simulate(snapshot(), {"account": "p4", "shock_percent": -5})
        self.assertEqual(result["scenario_pnl_cny"], "-75")
        self.assertEqual(result["scenario_nav_cny"], "12270.60")
        self.assertEqual(result["session"], "2024-06-14")

    def test_unknown_and_unverified_values_never_become_zero(self):
        book = snapshot()
        book["accounts"]["p4"]["profitability"]["latest_nav_cny"] = None
        with self.assertRaises(LookupError):
            simulate(book, {"account": "p4", "shock_percent": 0})
        for shock in (True, -101, 101):
            with self.assertRaises(ValueError):
                simulate(book, {"account": "p4", "shock_percent": shock})

    def test_anonymous_scenario_submission_through_projection(self):
        class Personal:
            def handle(self, method, path, headers, read_body):
                assert (method, path) == ("GET", PERSONAL_METRICS)
                return 200, json.dumps(snapshot()).encode(), []

        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(8140, Personal()))
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        portal = HTTPConnection("127.0.0.1", server.server_port, timeout=4)
        self.addCleanup(portal.close)
        data = json.dumps({"account": "p4", "shock_percent": 5})
        headers = {
            "Origin": f"http://127.0.0.1:{server.server_port}",
            "Content-Type": "application/json",
        }
        portal.request("POST", SCENARIOS, data, headers)
        response = portal.getresponse()
        self.assertEqual(response.status, 403)
        response.read()
        headers["X-QTrade-Public-Study"] = "same-origin-v1"
        portal.request("POST", SCENARIOS, data, headers)
        response = portal.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.load(response)["scenario_nav_cny"], "12420.60")
