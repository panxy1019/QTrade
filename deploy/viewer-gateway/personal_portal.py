"""Expose settled personal PAPER data and the existing closed replay template."""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import re
import secrets
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from http.client import HTTPConnection, HTTPException
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from threading import Lock

PAPER_PATH = "/dashboards/api/personal"
CATALOG_PATH = "/research/personal/api/catalog"
JOBS_PATH = "/research/personal/api/jobs"
JOB_PATH = re.compile(re.escape(JOBS_PATH) + r"/([0-9a-f]{32})")
CANCEL_PATH = re.compile(JOB_PATH.pattern + "/cancel")
BROWSER_COOKIE = "qtrade_public_paper_research"
NATIVE_COOKIE = "qtrade_personal30k_s5_session"
TEMPLATE_ID = "C0_REGULATORY_RIDGE_H5_EXACT_PARENT"
NATIVE_ROOT = "/api/personal-research"
ACCOUNT_STATUS = "/api/personal-p3/status"
ACCOUNTS = {"p4": "personal-p4-m4-s1-ma60", "c0": "personal-p3-c0-signal-s0"}
MAX_RESPONSE = 4 * 1024 * 1024
SESSION_SECONDS = 8 * 3600
MAX_TRACKED_JOBS = 128
MAX_PENDING_JOBS = 4
TERMINAL = {"COMPLETED", "CANCELLED", "REJECTED", "FAILED"}
JOB_STATES = TERMINAL | {
    "PENDING_VALIDATION",
    "VALIDATING",
    "RUNNING",
    "CANCEL_REQUESTED",
}


class PortalError(Exception):
    """A fixed, visitor-facing message and HTTP status."""

    def __init__(self, status: int, detail: str):
        self.status, self.detail = status, detail
        super().__init__(detail)


def personal_route(target: str) -> bool:
    path = target.partition("?")[0]
    return (
        path in {PAPER_PATH, CATALOG_PATH, JOBS_PATH}
        or JOB_PATH.fullmatch(path) is not None
        or CANCEL_PATH.fullmatch(path) is not None
    )


def object_value(value) -> dict:
    if type(value) is not dict:
        raise ValueError("Expected a data object")
    return value


def no_authority(value: dict, *required: str) -> None:
    fields = {
        "live_trading_enabled",
        "broker_orders_enabled",
        "external_order_transmission",
        "paper_admission",
        "personal_economic_admission",
        "online_auto_retraining",
    }
    if any(value.get(key) is not False for key in required) or any(
        value[key] is not False for key in fields & value.keys()
    ):
        raise ValueError("Unexpected account authority")


def day(value) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Invalid session date")
    return date.fromisoformat(value).isoformat()


def timestamp(value) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not 20 <= len(value) <= 40:
        raise ValueError("Invalid timestamp")
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("Timestamp requires a zone")
    return result.isoformat()


def number(value) -> Decimal | None:
    if value is None or value == "":
        return None
    if type(value) not in (Decimal, float, int, str) or len(str(value)) > 80:
        raise ValueError("Invalid decimal metric")
    result = Decimal(str(value))
    if not result.is_finite() or not -100 <= result.adjusted() <= 18:
        raise ValueError("Invalid decimal metric")
    return result


def decimal_text(value) -> str | None:
    result = number(value)
    return None if result is None else format(result, "f")


def count(value) -> int:
    if type(value) is not int or not 0 <= value < (1 << 53):
        raise ValueError("Invalid account count")
    return value


def account_history(raw: bytes, account: dict) -> list[dict]:
    """Bind the separate CSV to the settled prefix advertised by native status."""
    account_id = account["account_id"]
    completed = count(account["completed_real_sessions"])
    last_session = day(account.get("last_processed_session"))
    if not completed or day(account.get("csv_through_session")) != last_session:
        return []
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    required = {
        "account_id",
        "session",
        "opening_nav_cny",
        "nav_cny",
        "cash_cny",
        "stock_market_value_cny",
        "transaction_fees_cny",
        "drawdown",
    }
    fields = reader.fieldnames or []
    if not required <= set(fields) or len(fields) != len(set(fields)):
        return []
    rows = []
    for source in reader:
        session = day(source["session"])
        if (
            len(rows) == completed
            or source["account_id"] != account_id
            or not session
            or (rows and session <= rows[-1]["session"])
        ):
            return []
        opening, nav = number(source["opening_nav_cny"]), number(source["nav_cny"])
        if opening is None or opening <= 0 or nav is None:
            return []
        row = {
            "session": session,
            "opening_nav_cny": decimal_text(opening),
            "nav_cny": decimal_text(nav),
            "cash_cny": decimal_text(source["cash_cny"]),
            "stock_market_value_cny": decimal_text(source["stock_market_value_cny"]),
            "fees_cny": decimal_text(source["transaction_fees_cny"]),
            "drawdown": decimal_text(source["drawdown"]),
        }
        baseline = number(rows[0]["opening_nav_cny"]) if rows else opening
        row["net_return"] = decimal_text(nav / baseline - 1)
        rows.append(row)
    confirmed_nav = number(
        account.get("last_confirmed_nav_cny", account.get("nav_cny"))
    )
    if (
        len(rows) != completed
        or rows[-1]["session"] != last_session
        or confirmed_nav is None
        or abs(number(rows[-1]["nav_cny"]) - confirmed_nav) > Decimal("0.000001")
    ):
        return []
    return rows


def project_account(
    account: dict, source: dict, history: list[dict], observed_at: str
) -> dict:
    if (
        account.get("schema_version") != "qtrade.personal-p3-paper-status.v1"
        or account.get("mode") != "DAILY_DELAYED_SETTLEMENT_SIMULATION"
        or account.get("paper_enabled") is not True
    ):
        raise ValueError("Expected a personal simulation account")
    no_authority(
        account,
        "live_trading_enabled",
        "broker_orders_enabled",
        "online_auto_retraining",
    )
    next_action = object_value(account.get("next_action") or {})
    block = object_value(account.get("operational_block") or {})
    raw_state = block.get("state") or next_action.get("state") or "UNKNOWN"
    state = (
        raw_state
        if isinstance(raw_state, str) and re.fullmatch(r"[A-Z][A-Z_]{1,58}", raw_state)
        else "UNKNOWN"
    )
    last = history[-1] if history else {}
    nav = number(account.get("last_confirmed_nav_cny"))
    if nav is None:
        nav = number(account.get("nav_cny"))
    baseline = number(history[0]["opening_nav_cny"]) if history else None
    today_open = number(last.get("opening_nav_cny"))
    holdings = object_value(account.get("holdings"))
    position_rows = []
    for instrument, quantity in sorted(holdings.items()):
        if not re.fullmatch(r"(?:SH|SZ)\d{6}", instrument) or count(quantity) == 0:
            raise ValueError("Invalid holding")
        position_rows.append(
            {"instrument": instrument, "quantity": quantity, "market_value_cny": None}
        )
    return {
        "status": {
            "first_session": day(account.get("start_session")),
            "last_session": day(account.get("last_processed_session")),
            "next_session": day(
                next_action.get("session") or account.get("next_execution_session")
            ),
            "source_data_session": day(
                next_action.get("source_signal_session")
                or account.get("latest_valid_market_session")
                or source.get("last_source_session")
            ),
            "target_frozen": bool(
                next_action.get("intent_id") and next_action.get("session")
            ),
            "completed_sessions": count(account["completed_real_sessions"]),
            "observed_at": observed_at,
            "state": state,
            "valuation_uncertain": account.get("valuation_uncertain") is True,
            "broker_orders_enabled": False,
            "live_trading_enabled": False,
        },
        "profitability": {
            "latest_nav_cny": decimal_text(nav),
            "stock_market_value_cny": decimal_text(
                last.get("stock_market_value_cny")
                if last
                else account.get("stock_market_value_cny")
            ),
            "cash_cny": decimal_text(
                last.get("cash_cny") if last else account.get("cash_cny")
            ),
            "opening_nav_cny": decimal_text(baseline),
            "net_pnl_cny": decimal_text(
                nav - baseline
                if nav is not None and baseline is not None
                else account.get("net_profit_cny")
            ),
            "today_pnl_cny": decimal_text(
                nav - today_open if nav is not None and today_open is not None else None
            ),
            "net_return": decimal_text(
                nav / baseline - 1
                if nav is not None and baseline is not None
                else account.get("net_return")
            ),
            "fees_cny": decimal_text(account.get("transaction_fees_cny")),
            "max_drawdown": decimal_text(account.get("max_drawdown")),
            "account_series": history,
            "net_etf_benchmark": None,
        },
        "holdings": position_rows,
    }


@dataclass
class BrowserJob:
    public_id: str
    expires_at: int
    native_id: str | None = None
    submitted_at: str | None = None
    state: str | None = None
    terminal_reason: str | None = None


class PersonalPortal:
    matches = staticmethod(personal_route)

    def __init__(self, upstream: int, credentials_path: Path | None):
        self.upstream = upstream
        self.credentials_path = (
            Path(credentials_path) if credentials_path is not None else None
        )
        self.origin = f"http://localhost:{upstream}"
        self._native_cookie = None
        self._login_lock = Lock()
        self._jobs_lock = Lock()
        self._signing_key = secrets.token_bytes(32)
        self._jobs: dict[str, BrowserJob] = {}

    def _request(
        self, method, path, *, body=None, cookie=None, content_type="application/json"
    ):
        headers = {"Accept": content_type, "Host": f"localhost:{self.upstream}"}
        if cookie:
            headers["Cookie"] = cookie
        if body is not None:
            headers.update({"Content-Type": "application/json", "Origin": self.origin})
        connection = HTTPConnection("127.0.0.1", self.upstream, timeout=20)
        try:
            connection.request(method, path, body=body, headers=headers)
            with connection.getresponse() as response:
                if response.status not in {200, 202}:
                    return response.status, b"", None
                if response.headers.get_content_type() != content_type:
                    raise ValueError("Unexpected personal service media type")
                raw = response.read(MAX_RESPONSE + 1)
                if len(raw) > MAX_RESPONSE:
                    raise ValueError("Oversized personal service response")
                return response.status, raw, response.getheader("Set-Cookie")
        finally:
            connection.close()

    def _session(self, rejected=None):
        with self._login_lock:
            if self._native_cookie and self._native_cookie != rejected:
                return self._native_cookie
            if self.credentials_path is None:
                raise PortalError(503, "个人数据服务暂不可用。")
            with self.credentials_path.open("rb") as stream:
                raw = stream.read(4097)
            values = object_value(json.loads(raw.decode("utf-8-sig")))
            user, password = values.get("user"), values.get("password")
            if (
                len(raw) > 4096
                or not isinstance(user, str)
                or not 1 <= len(user) <= 100
                or (not isinstance(password, str) or not 16 <= len(password) <= 256)
            ):
                raise ValueError("Invalid personal service credentials")
            status, raw, header = self._request(
                "POST",
                NATIVE_ROOT + "/login",
                body=json.dumps({"user": user, "password": password}).encode(),
            )
            if status != 200 or not header:
                raise PortalError(503, "个人数据服务暂不可用。")
            result = object_value(json.loads(raw))
            no_authority(
                result,
                "live_trading_enabled",
                "external_order_transmission",
                "paper_admission",
            )
            if result.get("authenticated") is not True:
                raise ValueError("Personal session was not authenticated")
            cookies = SimpleCookie()
            cookies.load(header)
            token = cookies.get(NATIVE_COOKIE)
            if not token or not re.fullmatch(r"[A-Za-z0-9_.=-]{24,2048}", token.value):
                raise ValueError("Invalid personal service session")
            self._native_cookie = f"{NATIVE_COOKIE}={token.value}"
            return self._native_cookie

    def _private(self, method, path, *, body=None, content_type="application/json"):
        cookie = self._session()
        kwargs = {"body": body, "content_type": content_type}
        status, raw, _ = self._request(method, path, cookie=cookie, **kwargs)
        if status == 401:
            status, raw, _ = self._request(
                method, path, cookie=self._session(cookie), **kwargs
            )
        return status, raw

    def _paper(self):
        status, raw = self._private("GET", ACCOUNT_STATUS)
        if status != 200:
            raise PortalError(503, "个人模拟账本暂不可用。")
        source = object_value(json.loads(raw, parse_float=Decimal))
        if source.get("schema_version") != "qtrade.personal-p3-view.v1":
            raise ValueError("Invalid personal account source")
        no_authority(
            object_value(source["flags"]),
            "live_trading_enabled",
            "broker_orders_enabled",
        )
        observed_at = timestamp(source["observed_at"])
        if not observed_at or type(source.get("accounts")) is not list:
            raise ValueError("Personal account observation unavailable")
        accounts = {}
        for key, account_id in ACCOUNTS.items():
            matches = [
                item
                for item in source["accounts"]
                if object_value(item).get("account_id") == account_id
            ]
            if len(matches) != 1:
                raise ValueError("Personal account identity mismatch")
            account = matches[0]
            history = []
            if account.get("csv_through_session") and account[
                "csv_through_session"
            ] == account.get("last_processed_session"):
                code, data = self._private(
                    "GET",
                    f"/api/personal-p3/accounts/{account_id}/daily.csv",
                    content_type="text/csv",
                )
                if code == 200:
                    history = account_history(data, account)
            daily = object_value(
                source.get("candidate_daily" if key == "p4" else "daily") or {}
            )
            accounts[key] = project_account(account, daily, history, observed_at)
        return {
            "schema_version": "qtrade.public-personal-paper.v1",
            "observed_at": observed_at,
            "mode": "PAPER",
            "accounts": accounts,
            "live_trading_enabled": False,
            "broker_orders_enabled": False,
        }

    def _catalog(self):
        status, raw, _ = self._request("GET", NATIVE_ROOT + "/health")
        if status != 200:
            raise PortalError(503, "个人研究状态暂不可用。")
        native = object_value(json.loads(raw))
        no_authority(
            native,
            "live_trading_enabled",
            "external_order_transmission",
            "paper_admission",
        )
        state = native.get("state")
        if (
            native.get("schema_version") != "qtrade.personal-worker-health.v1"
            or state not in {"OFFLINE", "READY", "HALTED", "RECONCILIATION_REQUIRED"}
            or type(native.get("ready")) is not bool
            or type(native.get("queue_halted")) is not bool
        ):
            raise ValueError("Unknown personal research state")
        available = (
            state == "READY"
            and native["ready"]
            and not native["queue_halted"]
            and self.credentials_path is not None
        )
        return {
            "schema_version": "qtrade.public-personal-research-catalog.v1",
            "template": {"id": TEMPLATE_ID, "label": "C0 冻结预测重放"},
            "available": available,
            "state": state,
            "queue_halted": native["queue_halted"],
            "diagnostic_only": True,
            "live_trading_enabled": False,
        }

    def _signature(self, identity: str) -> str:
        return hmac.new(
            self._signing_key, identity.encode("ascii"), hashlib.sha256
        ).hexdigest()[:32]

    def _browser(self, headers):
        cookies = SimpleCookie()
        cookies.load(headers.get("Cookie", ""))
        item = cookies.get(BROWSER_COOKIE)
        if not item or not re.fullmatch(r"[0-9a-f]{64}", item.value):
            return None
        identity, signature = item.value[:32], item.value[32:]
        age = int(time.time()) - int(identity[:8], 16)
        return (
            identity
            if 0 <= age < SESSION_SECONDS
            and hmac.compare_digest(signature, self._signature(identity))
            else None
        )

    def _issue_cookie(self) -> tuple[str, str]:
        identity = f"{int(time.time()):08x}" + secrets.token_hex(12)
        return (
            "Set-Cookie",
            (
                f"{BROWSER_COOKIE}={identity}{self._signature(identity)}; Path={JOBS_PATH}; "
                f"Max-Age={SESSION_SECONDS}; Secure; HttpOnly; SameSite=Strict"
            ),
        )

    def _record(self, job: BrowserJob, native: dict):
        if (
            native.get("template_id") != TEMPLATE_ID
            or native.get("state") not in JOB_STATES
        ):
            raise ValueError("Unrecognized native research job")
        no_authority(native, "live_trading_enabled", "paper_admission")
        native_id = native.get("job_id")
        if not isinstance(native_id, str) or not re.fullmatch(
            r"[0-9a-f]{32}", native_id
        ):
            raise ValueError("Unexpected native research job ID")
        if job.native_id is not None and job.native_id != native_id:
            raise ValueError("Native research job changed")
        job.native_id, job.state = native_id, native["state"]

    def _job_data(self, job: BrowserJob):
        status, raw = self._private("GET", NATIVE_ROOT + "/jobs/" + job.native_id)
        if status != 200:
            raise PortalError(503, "该研究任务状态暂不可用。")
        native = object_value(json.loads(raw, parse_float=Decimal))
        no_authority(
            native,
            "live_trading_enabled",
            "external_order_transmission",
            "paper_admission",
        )
        if native.get("schema_version") != "qtrade.personal-regulatory-job.v1":
            raise ValueError("Unknown native study detail")
        self._record(job, object_value(native["job"]))
        job.submitted_at = timestamp(native.get("submitted_at")) or job.submitted_at
        reason = native.get("terminal_reason")
        job.terminal_reason = (
            reason if isinstance(reason, str) and re.fullmatch(r"[A-Z][A-Z_0-9]{1,127}", reason) else None
        )
        result = None
        if job.state == "COMPLETED":
            detail = object_value(native["detail"])
            no_authority(
                detail,
                "live_trading_enabled",
                "external_order_transmission",
                "paper_admission",
            )
            if (
                detail.get("schema_version")
                != "qtrade.personal-regulatory-diagnostic-view.v1"
            ):
                raise ValueError("Unknown native study result")
            result = {}
            segments = object_value(detail["segments"])
            for name in ("valid", "test"):
                segment = object_value(segments[name])
                metrics = segment.get("full_period_metrics") or {}
                result[name] = {
                    "completed_closes": count(segment["completed_closes"]),
                    "filled_orders": count(segment["filled_orders"]),
                    "filled_fees_cny": decimal_text(segment["filled_fees_cny"]),
                    "net_return": decimal_text(metrics.get("total_return")),
                    "maximum_drawdown": decimal_text(metrics.get("maximum_drawdown")),
                    "completed_prefix_only": segment.get("completed_prefix_only") is True,
                }
        return self._view_job(job, result)

    @staticmethod
    def _view_job(job: BrowserJob, result=None):
        return {
            "id": job.public_id,
            "state": job.state,
            "submitted_at": job.submitted_at,
            "terminal_reason": job.terminal_reason,
            "result": result,
        }

    @staticmethod
    def _study_json(headers, read_body):
        host = headers.get("Host", "")
        if (
            not re.fullmatch(r"127\.0\.0\.1:[1-9]\d{0,4}", host)
            or headers.get("Origin") != "http://" + host
            or headers.get("X-QTrade-Public-Study") != "same-origin-v1"
        ):
            raise PortalError(403, "该请求需要从本研究页提交。")
        mime = headers.get("Content-Type", "").lower().split(";")[0].strip()
        if mime != "application/json":
            raise PortalError(415, "请发送 JSON 研究请求。")
        body = read_body()
        if not isinstance(body, bytes) or not 1 <= len(body) <= 1024:
            raise PortalError(400, "研究请求格式无效。")
        try:

            def unique(items):
                if len(dict(items)) != len(items):
                    raise ValueError("Duplicate field")
                return dict(items)

            document = json.loads(body, object_pairs_hook=unique)
        except (UnicodeError, ValueError, RecursionError):
            raise PortalError(400, "研究请求格式无效。") from None
        return document

    def _submit(self, headers, read_body):
        document = self._study_json(headers, read_body)
        if type(document) is not dict or document not in (
            {},
            {"template_id": TEMPLATE_ID},
        ):
            raise PortalError(422, "请选择已开放的固定研究模板。")
        identity = self._browser(headers)
        if identity is None:
            raise PortalError(428, "请先在本页读取研究任务。")
        with self._jobs_lock:
            job = self._jobs.get(identity)
            if job is not None and job.native_id is not None:
                return self._job_data(job)
            if not self._catalog()["available"]:
                raise PortalError(503, "原生个人研究队列暂停或离线。")
            now = int(time.time())
            for key, old in list(self._jobs.items()):
                if old.expires_at <= now and old.state in TERMINAL:
                    del self._jobs[key]
            if job is None:
                pending = [
                    item for item in self._jobs.values() if item.state not in TERMINAL
                ]
                if len(pending) >= MAX_PENDING_JOBS:
                    for other in pending:
                        if other.native_id is not None:
                            self._job_data(other)
                    pending = [item for item in pending if item.state not in TERMINAL]
                if (
                    len(self._jobs) >= MAX_TRACKED_JOBS
                    or len(pending) >= MAX_PENDING_JOBS
                ):
                    raise PortalError(429, "公开研究队列繁忙，请稍后再试。")
                job = BrowserJob(
                    secrets.token_hex(16), int(identity[:8], 16) + SESSION_SECONDS
                )
                self._jobs[identity] = job
            status, raw = self._private(
                "POST",
                NATIVE_ROOT + "/jobs",
                body=json.dumps(
                    {"template_id": TEMPLATE_ID, "idempotency_key": job.public_id}
                ).encode(),
            )
            if status not in {200, 202}:
                if status in {409, 503}:
                    job.state = "REJECTED"
                    raise PortalError(status, "原生研究暂不能接受任务。")
                raise PortalError(503, "尚未确认研究提交，可用同一浏览器重试。")
            data = object_value(json.loads(raw))
            no_authority(
                data,
                "live_trading_enabled",
                "external_order_transmission",
                "paper_admission",
            )
            self._record(job, data)
            job.submitted_at = datetime.now(timezone.utc).isoformat()
            return self._view_job(job)

    def _cancel(self, public_id, headers, read_body):
        if self._study_json(headers, read_body) != {}:
            raise PortalError(422, "取消请求不接受参数。")
        identity = self._browser(headers)
        with self._jobs_lock:
            job = self._jobs.get(identity)
            if job is None or job.native_id is None or job.public_id != public_id:
                raise PortalError(404, "未找到该浏览器的研究任务。")
            before = self._job_data(job)
            if job.state in TERMINAL or job.state == "CANCEL_REQUESTED":
                return before
            status, raw = self._private(
                "POST", NATIVE_ROOT + "/jobs/" + job.native_id + "/cancel", body=b"{}"
            )
            if status == 409:  # The worker may have finished between the two requests.
                updated = self._job_data(job)
                if job.state in TERMINAL or job.state == "CANCEL_REQUESTED":
                    return updated
                raise PortalError(409, "原研究队列未确认取消。")
            if status not in {200, 202}:
                raise PortalError(503, "尚未确认取消，可刷新任务状态。")
            result = object_value(json.loads(raw))
            no_authority(result, "live_trading_enabled", "external_order_transmission", "paper_admission")
            self._record(job, result)
            return self._view_job(job)

    def handle(self, method, target, headers, read_body):
        path, suffix, _ = target.partition("?")
        status, extra = 200, []
        try:
            if not personal_route(path):
                raise PortalError(404, "未找到公开入口。")
            if suffix:
                raise PortalError(400, "此入口不接受查询参数。")
            if method == "POST" and path == JOBS_PATH:
                result = {
                    "schema_version": "qtrade.public-personal-research-job.v1",
                    "job": self._submit(headers, read_body),
                }
                status = 202
            elif method == "POST" and (cancel := CANCEL_PATH.fullmatch(path)):
                result = {
                    "schema_version": "qtrade.public-personal-research-job.v1",
                    "job": self._cancel(cancel.group(1), headers, read_body),
                }
            elif method not in {"GET", "HEAD"} or CANCEL_PATH.fullmatch(path):
                raise PortalError(405, "此入口不支持该方法。")
            elif path == PAPER_PATH:
                result = self._paper()
            elif path == CATALOG_PATH:
                result = self._catalog()
            else:
                identity = self._browser(headers)
                with self._jobs_lock:
                    job = self._jobs.get(identity)
                    if path == JOBS_PATH:
                        if identity is None and method == "GET":
                            extra.append(self._issue_cookie())
                        result = {
                            "schema_version": "qtrade.public-personal-research-jobs.v1",
                            "jobs": [self._job_data(job)]
                            if job and job.native_id
                            else [],
                        }
                    elif (
                        job
                        and job.native_id
                        and JOB_PATH.fullmatch(path).group(1) == job.public_id
                    ):
                        result = {
                            "schema_version": "qtrade.public-personal-research-job.v1",
                            "job": self._job_data(job),
                        }
                    else:
                        raise PortalError(404, "未找到该浏览器的研究任务。")
        except PortalError as error:
            status, result = error.status, {"detail": error.detail}
        except CookieError:
            status, result = 400, {"detail": "浏览器研究标识格式无效。"}
        except (
            OSError,
            HTTPException,
            ValueError,
            TypeError,
            InvalidOperation,
            KeyError,
            AttributeError,
            RecursionError,
        ):
            status, result = 503, {"detail": "个人公开数据暂不可用。"}
        return (
            status,
            json.dumps(
                result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode(),
            extra,
        )
