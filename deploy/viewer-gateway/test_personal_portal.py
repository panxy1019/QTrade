"""Exercise the public personal adapter with a pinned native contract fixture."""

import csv
import io
import json
import secrets
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from personal_portal import (
    ACCOUNT_STATUS,
    ACCOUNTS,
    BROWSER_COOKIE,
    CATALOG_PATH,
    JOBS_PATH,
    NATIVE_COOKIE,
    NATIVE_ROOT,
    PAPER_PATH,
    TEMPLATE_ID,
    PersonalPortal,
)

SIMULATION = {
    "live_trading_enabled": False,
    "broker_orders_enabled": False,
    "online_auto_retraining": False,
}
RESEARCH = {
    "live_trading_enabled": False,
    "external_order_transmission": False,
    "paper_admission": False,
}
ORIGIN_HEADERS = {
    "Host": "127.0.0.1:18142",
    "Origin": "http://127.0.0.1:18142",
    "X-QTrade-Public-Study": "same-origin-v1",
    "Content-Type": "application/json",
}
SOURCE_PATH = "/private/regulatory-result.json"
DATE = "2026-11-20"
OBSERVED = "2026-11-28T10:00:00+08:00"


def native_account(account_id):
    return {
        "account_id": account_id,
        "schema_version": "qtrade.personal-p3-paper-status.v1",
        "mode": "DAILY_DELAYED_SETTLEMENT_SIMULATION",
        "paper_enabled": True,
        **SIMULATION,
        "start_session": DATE,
        "last_processed_session": DATE,
        "completed_real_sessions": 1,
        "csv_through_session": DATE,
        "cash_cny": 15000,
        "last_confirmed_nav_cny": 29500,
        "nav_cny": None,
        "stock_market_value_cny": None,
        "transaction_fees_cny": 5,
        "max_drawdown": ".02",
        "valuation_uncertain": True,
        "operational_block": {
            "state": "SETTLEMENT_REQUIRES_RECONCILIATION",
            "path": SOURCE_PATH,
        },
        "next_action": {
            "state": "WAITING_SESSION_MARKET_DATA",
            "session": "2026-11-23",
            "intent_id": "a" * 64,
            "source_signal_session": DATE,
        },
        "holdings": {"SH600000": 200},
        "source_path": SOURCE_PATH,
    }


def native_csv(account, session=DATE):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        (
            "account_id",
            "session",
            "opening_nav_cny",
            "nav_cny",
            "cash_cny",
            "stock_market_value_cny",
            "transaction_fees_cny",
            "drawdown",
            "source_path",
        )
    )
    writer.writerow(
        (account, session, "30000", "29500", "15000", "14500", "5", ".02", SOURCE_PATH)
    )
    return output.getvalue().encode()


class FakePersonalPortal(PersonalPortal):
    def __init__(self, credential_file):
        super().__init__(8140, credential_file)
        self.calls = []
        self.login_count = 0
        self.jobs = {}
        self.halted = False
        self.live = False
        self.reject_cookie_once = False
        self.bad_csv_binding = False
        self.lose_submit_once = False
        self.token = secrets.token_hex(24)
        self.cancelled = set()

    @staticmethod
    def response(value, status=200, attr=None):
        return status, json.dumps(value).encode(), attr

    def _request(
        self, method, path, *, body=None, cookie=None, content_type="application/json"
    ):
        self.calls.append((method, path))
        if path == NATIVE_ROOT + "/health" and method == "GET":
            return self.response(
                {
                    "schema_version": "qtrade.personal-worker-health.v1",
                    **RESEARCH,
                    "state": "HALTED" if self.halted else "READY",
                    "queue_halted": self.halted,
                    "ready": not self.halted,
                }
            )
        if path == NATIVE_ROOT + "/login" and method == "POST":
            document = json.loads(body)
            if set(document) != {"user", "password"} or cookie is not None:
                return self.response({}, 401)
            self.login_count += 1
            return self.response(
                {**RESEARCH, "authenticated": True},
                attr=f"{NATIVE_COOKIE}={self.token}; Path=/; HttpOnly",
            )
        if cookie != f"{NATIVE_COOKIE}={self.token}" or self.reject_cookie_once:
            self.reject_cookie_once = False
            return self.response({}, 401)
        if path == ACCOUNT_STATUS and method == "GET":
            flags = {**SIMULATION, "live_trading_enabled": self.live}
            return self.response(
                {
                    "schema_version": "qtrade.personal-p3-view.v1",
                    "observed_at": OBSERVED,
                    "flags": flags,
                    "accounts": [native_account(key) for key in ACCOUNTS.values()],
                    "owner_private": SOURCE_PATH,
                }
            )
        for account in ACCOUNTS.values():
            if (
                path == f"/api/personal-p3/accounts/{account}/daily.csv"
                and method == "GET"
            ):
                return (
                    200,
                    native_csv(ACCOUNTS["p4"] if self.bad_csv_binding else account),
                    None,
                )
        if path == NATIVE_ROOT + "/jobs" and method == "POST":
            request = json.loads(body)
            if request.get("template_id") != TEMPLATE_ID or set(request) != {
                "template_id",
                "idempotency_key",
            }:
                return self.response({}, 422)
            key = request["idempotency_key"]
            native_id = self.jobs.setdefault(key, secrets.token_hex(16))
            if self.lose_submit_once:
                self.lose_submit_once = False
                raise OSError("response lost after native acceptance")
            return self.response(
                {
                    "job_id": native_id,
                    "template_id": TEMPLATE_ID,
                    "state": "PENDING_VALIDATION",
                    "source_path": SOURCE_PATH,
                    **RESEARCH,
                },
                202,
            )
        if method == "POST" and path.endswith("/cancel"):
            job_id = path.removeprefix(NATIVE_ROOT + "/jobs/").removesuffix("/cancel")
            if job_id in self.jobs.values() and body == b"{}":
                self.cancelled.add(job_id)
                return self.response({
                    **RESEARCH, "job_id": job_id, "template_id": TEMPLATE_ID, "state": "CANCELLED",
                })
        if path.startswith(NATIVE_ROOT + "/jobs/") and method == "GET":
            job_id = path.removeprefix(NATIVE_ROOT + "/jobs/")
            if job_id in self.jobs.values():
                return self.response(
                    {
                        "schema_version": "qtrade.personal-regulatory-job.v1",
                        **RESEARCH,
                        "submitted_at": OBSERVED,
                        "detail": None,
                        "job": {
                            "job_id": job_id,
                            "template_id": TEMPLATE_ID,
                            "state": "CANCELLED" if job_id in self.cancelled else "RUNNING",
                            **RESEARCH,
                        },
                    }
                )
        return self.response({}, 404)


class PersonalPortalTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(folder) / "test-identity.json"
        path.write_text(
            json.dumps({"user": "test-user", "password": secrets.token_urlsafe(24)})
        )
        self.portal = FakePersonalPortal(path)

    def get(self, path, cookie=None):
        return self.call("GET", path, cookie=cookie)

    def post(self, body=b"{}", *, cookie=None, header_overrides=None):
        return self.call("POST", JOBS_PATH, body, cookie, header_overrides)

    def call(self, method, path, body=b"", cookie=None, header_overrides=None):
        headers = dict(ORIGIN_HEADERS)
        if cookie:
            headers["Cookie"] = cookie
        headers.update(header_overrides or {})
        status, raw, extra = self.portal.handle(method, path, headers, lambda: body)
        return status, json.loads(raw), extra

    def browser(self):
        code, data, headers = self.get(JOBS_PATH)
        self.assertEqual(code, 200)
        self.assertEqual(data["jobs"], [])
        self.assertEqual(len(headers), 1)
        name, value = headers[0]
        self.assertEqual(name, "Set-Cookie")
        self.assertIn("Secure; HttpOnly; SameSite=Strict", value)
        cookie = value.partition(";")[0]
        self.assertRegex(cookie, rf"^{BROWSER_COOKIE}=[a-f0-9]{{64}}$")
        return cookie

    def test_equity_is_bound_to_native_settled_prefix_and_privacy_whitelist(self):
        code, value, response_headers = self.get(PAPER_PATH, "native_cookie=ignored")
        self.assertEqual(code, 200)
        self.assertEqual(response_headers, [])
        self.assertNotIn(SOURCE_PATH, json.dumps(value))
        self.assertFalse(value["live_trading_enabled"])
        self.assertEqual(set(value["accounts"]), {"c0", "p4"})
        for account in value["accounts"].values():
            self.assertEqual(
                account["status"]["state"], "SETTLEMENT_REQUIRES_RECONCILIATION"
            )
            self.assertEqual(account["status"]["last_session"], DATE)
            self.assertTrue(account["status"]["valuation_uncertain"])
            self.assertEqual(account["profitability"]["latest_nav_cny"], "29500")
            self.assertEqual(
                account["profitability"]["stock_market_value_cny"], "14500"
            )
            self.assertEqual(account["profitability"]["net_pnl_cny"], "-500")
            self.assertEqual(
                account["profitability"]["account_series"][0]["fees_cny"], "5"
            )
            self.assertIsNone(account["profitability"]["net_etf_benchmark"])
            self.assertEqual(
                account["holdings"],
                [{"instrument": "SH600000", "quantity": 200, "market_value_cny": None}],
            )
        self.assertEqual(self.portal.login_count, 1)

    def test_wrong_account_csv_never_supplies_history(self):
        self.portal.bad_csv_binding = True
        code, value, _ = self.get(PAPER_PATH)
        self.assertEqual(code, 200)
        account = value["accounts"]["c0"]
        self.assertEqual(account["profitability"]["account_series"], [])
        self.assertIsNone(account["profitability"]["stock_market_value_cny"])

    def test_no_public_projection_when_native_live_flag_is_on(self):
        self.portal.live = True
        self.assertEqual(self.get(PAPER_PATH)[0], 503)
        self.assertNotIn(
            ("GET", "/api/personal-p3/accounts/" + ACCOUNTS["p4"] + "/daily.csv"),
            self.portal.calls,
        )

    def test_expired_upstream_cookie_refreshed_server_side(self):
        self.assertEqual(self.get(PAPER_PATH)[0], 200)
        self.portal.reject_cookie_once = True
        status, _, headers = self.get(PAPER_PATH)
        self.assertEqual(status, 200)
        self.assertEqual(headers, [])
        self.assertEqual(self.portal.login_count, 2)

    def test_halted_queue_has_no_public_submission_side_effect(self):
        self.portal.halted = True
        cookie = self.browser()
        status, result, _ = self.get(CATALOG_PATH)
        self.assertEqual(status, 200)
        self.assertFalse(result["available"])
        self.assertEqual(result["state"], "HALTED")
        self.assertEqual(self.post(cookie=cookie)[0], 503)
        self.assertEqual(self.portal.login_count, 0)
        self.assertNotIn(("POST", NATIVE_ROOT + "/jobs"), self.portal.calls)

    def test_routes_and_body_are_closed(self):
        cookie = self.browser()
        self.assertEqual(self.post()[0], 428)
        self.assertEqual(
            self.post(
                cookie=cookie, header_overrides={"Origin": "https://other.example"}
            )[0],
            403,
        )
        self.assertEqual(
            self.post(cookie=cookie, header_overrides={"X-QTrade-Public-Study": ""})[0],
            403,
        )
        self.assertEqual(
            self.post(b'{"template_id":"custom-model"}', cookie=cookie)[0], 422
        )
        self.assertEqual(self.post(b'{"file":"/tmp/job"}', cookie=cookie)[0], 422)
        duplicate = json.dumps(TEMPLATE_ID).encode()
        self.assertEqual(
            self.post(
                b'{"template_id":' + duplicate + b',"template_id":' + duplicate + b"}",
                cookie=cookie,
            )[0],
            400,
        )
        self.assertEqual(self.get(JOBS_PATH + "?any=1", cookie)[0], 400)
        self.assertEqual(self.get(NATIVE_ROOT + "/jobs", cookie)[0], 404)
        self.assertEqual(self.call("DELETE", JOBS_PATH, cookie=cookie)[0], 405)
        self.assertEqual(self.portal.calls, [])

    def test_same_browser_tabs_share_the_idempotent_run_and_isolate_others(self):
        first, second = self.browser(), self.browser()
        with ThreadPoolExecutor(max_workers=2) as executor:
            result_a, result_b = list(
                executor.map(lambda _: self.post(cookie=first), (1, 2))
            )
        self.assertEqual(result_a[0], 202)
        self.assertEqual(result_b[0], 202)
        job = result_a[1]["job"]["id"]
        self.assertEqual(result_b[1]["job"]["id"], job)
        self.assertEqual(self.portal.calls.count(("POST", NATIVE_ROOT + "/jobs")), 1)
        owned = self.get(JOBS_PATH, first)
        self.assertEqual(owned[1]["jobs"][0]["id"], job)
        self.assertEqual(self.get(JOBS_PATH + "/" + job, second)[0], 404)
        self.assertEqual(self.get(JOBS_PATH, second)[1]["jobs"], [])
        native_id = next(iter(self.portal.jobs.values()))
        self.assertNotIn(native_id, json.dumps(owned))
        self.assertEqual(self.get(JOBS_PATH + "/" + native_id, first)[0], 404)
        self.assertEqual(self.get(JOBS_PATH + "/" + job, first)[0], 200)
        forged = first[:-1] + ("0" if first[-1] != "0" else "1")
        self.assertEqual(self.get(JOBS_PATH + "/" + job, forged)[0], 404)

    def test_submit_after_uncertain_response_uses_native_same_key(self):
        cookie = self.browser()
        self.portal.lose_submit_once = True
        self.assertEqual(self.post(cookie=cookie)[0], 503)
        self.assertEqual(self.get(JOBS_PATH, cookie)[1]["jobs"], [])
        status, public, _ = self.post(cookie=cookie)
        self.assertEqual(status, 202)
        self.assertEqual(len(self.portal.jobs), 1)
        self.assertEqual(public["job"]["id"], next(iter(self.portal.jobs)))

    def test_cancel_only_reaches_same_browser_owned_nonterminal_job(self):
        owned, other = self.browser(), self.browser()
        _, created, _ = self.post(cookie=owned)
        route = JOBS_PATH + "/" + created["job"]["id"] + "/cancel"
        for cookie in (None, other):
            self.assertEqual(self.call("POST", route, b"{}", cookie)[0], 404)
        self.assertEqual(self.call("POST", route, b'{"x":1}', owned)[0], 422)
        self.assertEqual(self.call("POST", route, b"{}", owned, {"Origin": "https://elsewhere.test"})[0], 403)
        self.assertEqual(self.get(route, owned)[0], 405)
        self.assertEqual(self.portal.cancelled, set())
        for _ in range(2):
            code, value, _ = self.call("POST", route, b"{}", owned)
            self.assertEqual((code, value["job"]["state"]), (200, "CANCELLED"))
        native_id, = self.portal.jobs.values()
        self.assertEqual(self.portal.calls.count(("POST", NATIVE_ROOT + "/jobs/" + native_id + "/cancel")), 1)


if __name__ == "__main__":
    unittest.main()
