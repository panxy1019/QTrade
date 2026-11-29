"""Read the original personal research, news and PAPER operations into one view."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from personal_portal import (
    ACCOUNT_STATUS,
    ACCOUNTS,
    NATIVE_ROOT,
    PortalError,
    no_authority,
)
from personal_research_snapshot import WORKBENCH_SCHEMA, collect, get_document, legacy_job
from public_reads import check_public

SEALED_ROOT = "/research-evidence/"
SEALED_FILES = {
    "p1_daily_comparison": "p1-daily-comparison.csv",
    "p2_strategy_comparison": "p2-strategy-comparison.csv",
    "p2_daily_attribution": "p2-daily-attribution.csv",
    "p2_stop_periods": "p2-stop-periods.csv",
    "signal_quality_summary": "signal-quality-summary.csv",
}
SEALED_RESULTS = {
    "c0_paid", "native_zero", "etf_benchmark", "PARENT_C0", "BUFFER_ONLY",
    "COST_GATE_ONLY", "BUFFER_PLUS_COST",
}
PRIVATE_CSV = {
    **{f"p3-{name}": f"/api/personal-p3/{name}.csv" for name in ("metrics", "daily", "trades")},
    **{
        f"{alias}-{name}": f"/api/personal-p3/accounts/{account}/{name}.csv"
        for alias, account in ACCOUNTS.items()
        for name in ("daily", "trades", "signals")
    },
}
REPLAY_FILES = {
    "replay-acceptance": "acceptance.json",
    "replay-predictions": "predictions.parquet",
    **{
        f"replay-{window}-{name}": f"{window}/{name}.json"
        for window in ("valid", "test")
        for name in ("positions", "execution-orders")
    },
}
ACCOUNT_FIELDS = (
    "strategy_label", "last_processed_session", "csv_through_session",
    "latest_valid_market_session", "latest_signal_generated_at", "updated_at",
    "last_confirmed_nav_cny", "completed_real_sessions", "native_order_count",
    "frozen_intent_count", "simulated_fill_count", "stock_exposure",
    "mean_stock_exposure", "valuation_uncertain",
)
DAILY_FIELDS = (
    "state", "reason", "observed_at", "last_source_session", "target_closed_session",
    "session", "next_session", "next_collection_at", "attempted_symbols",
    "observed_symbols", "total_symbols",
)
SOURCE_FIELDS = (
    "data_kind", "source_id", "coverage_state", "freshness", "latest_available_session",
    "latest_complete_session", "reason_codes",
)
READ_ERRORS = (PortalError, HTTPException, OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError)
SEALED_LIMIT = 1024 * 1024
ARTIFACT_LIMIT = 64 * 1024 * 1024


def fields(source, names):
    return {name: source.get(name) for name in names}


def safe_link(value):
    url = urlsplit(value)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
        return None
    return value


def operations(source):
    no_authority(source["flags"], "live_trading_enabled", "broker_orders_enabled")
    output = {}
    for alias, account_id in ACCOUNTS.items():
        account, = (row for row in source["accounts"] if row["account_id"] == account_id)
        no_authority(account, "live_trading_enabled", "broker_orders_enabled")
        if account["paper_enabled"] is not True:
            raise ValueError("Expected a PAPER account")
        daily = source.get("candidate_daily" if alias == "p4" else "daily") or {}
        coverage = daily.get("last_completed_coverage") or {}
        output[alias] = {
            **fields(account, ACCOUNT_FIELDS),
            "data": fields(daily, DAILY_FIELDS),
            "coverage": fields(coverage, ("session", "actual_observed_symbols", "expected_symbols", "observed_at")),
            "risk": fields(account.get("risk") or {}, (
                "warning", "stop_new", "halted", "data_pause", "reason", "data_pause_reason", "session",
            )),
            "next_action": fields(account.get("next_action") or {}, (
                "state", "session", "intent_generated_at", "source_signal_session", "reason",
            )),
            "operational_block": fields(account.get("operational_block") or {}, ("state", "reason", "session")),
            "rejections": [
                fields(row, ("session", "instrument", "side", "reason", "reason_code", "status"))
                for row in account.get("latest_execution_rejections") or []
            ],
        }
        for field in ("last_confirmed_nav_cny", "stock_exposure", "mean_stock_exposure"):
            if output[alias][field] is not None:
                output[alias][field] = str(output[alias][field])
    return {"observed_at": source["observed_at"], "accounts": output}


def data_receipt(raw):
    no_authority(raw, "live_trading_enabled", "external_order_transmission", "paper_admission")
    return {
        **fields(raw, (
            "receipt_state", "requested_target_session", "expected_target_session", "coverage_state",
            "freshness", "observed_at", "checked_at", "reason_codes",
        )),
        "sources": [
            {**fields(row, SOURCE_FIELDS), "coverage": fields(row.get("coverage") or {}, (
                "covered", "expected", "missing", "failed", "unit",
            ))}
            for row in raw["sources"]
        ],
    }


def premarket(raw):
    result = {
        **fields(raw, ("as_of", "state")),
        "schedule": fields(raw.get("schedule") or {}, (
            "state", "next_collection_at", "target_session", "missed_session", "calendar_valid_through",
        )),
        "snapshot": None,
    }
    if snapshot := raw.get("snapshot"):
        result["snapshot"] = {
            **fields(snapshot, (
                "session", "status", "freshness", "collection_mode", "window_start", "cutoff_at",
                "observed_at", "decision_deadline_at", "headlines_truncated",
            )),
            "sources": [fields(row, (
                "id", "label", "status", "observed_at", "fetched_count", "in_window_count",
                "undated_count", "out_of_scope_count", "error_code",
            )) for row in snapshot["sources"]],
            "items": [
                {**fields(row, ("source_id", "title", "published_at", "first_observed_at", "topics", "risk_tags")),
                 "url": safe_link(row["url"])}
                for row in snapshot["items"]
            ],
            "topics": [fields(row, ("label", "count")) for row in snapshot["topics"]],
        }
    return result


def read_attachment(port, path, limit, headers=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=16)
    try:
        connection.request("GET", path, headers=headers or {})
        with connection.getresponse() as response:
            if response.status != 200:
                return response.status, None, None, None
            payload = response.read(limit + 1)
            if len(payload) > limit:
                raise ValueError("Oversized attachment")
            return 200, payload, response.headers.get_content_type(), response.getheader("X-Artifact-SHA256")
    finally:
        connection.close()


def verified(payload, digest):
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Attachment needs an original digest")
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Attachment hash mismatch")
    return digest


class PersonalWorkbench:
    def __init__(self, portal, evidence_port=None, archive_ids=()):
        self.portal = portal
        self.evidence_port = evidence_port
        self.archive_ids = tuple(archive_ids)
        self._cache_lock = Lock()
        self._cache_until = 0
        self._snapshot = None

    def _manifest(self):
        if self.evidence_port is None:
            raise PortalError(503, "封存报告源未配置。")
        code, payload, _, _ = read_attachment(self.evidence_port, SEALED_ROOT + "manifest.json", SEALED_LIMIT)
        if code != 200:
            raise ValueError("Missing sealed research manifest")
        manifest = json.loads(payload)
        if manifest["schema_version"] != "qtrade.personal-sealed-research-manifest.v1":
            raise ValueError("Unexpected sealed research manifest")
        return manifest

    def _sealed_file(self, pin, filename):
        if pin["path"] != filename or type(pin["bytes"]) is not int or not 0 < pin["bytes"] <= SEALED_LIMIT:
            raise ValueError("Unexpected sealed attachment")
        code, payload, _, _ = read_attachment(self.evidence_port, SEALED_ROOT + filename, pin["bytes"])
        if code != 200 or len(payload) != pin["bytes"]:
            raise ValueError("Sealed attachment size mismatch")
        return payload, verified(payload, pin["sha256"])

    def _sealed(self):
        manifest = self._manifest()
        payload, _ = self._sealed_file(manifest["report"], "report-summary.json")
        report = json.loads(payload)
        if report["schema_version"] != "qtrade.personal-sealed-research-results.v1":
            raise ValueError("Unexpected sealed research report")
        no_authority(report, "live_trading_enabled", "paper_admission")
        if set(report["segments"]) != {"valid", "test"} or any(
            len(segment["results"]) != len(SEALED_RESULTS)
            or {row["id"] for row in segment["results"]} != SEALED_RESULTS
            for segment in report["segments"].values()
        ):
            raise ValueError("Sealed report windows do not match")
        report["downloads"] = [
            alias for alias, name in SEALED_FILES.items()
            if manifest["downloads"].get(alias, {}).get("path") == name
        ]
        return report

    @staticmethod
    def _section(read):
        try:
            value = read()
            check_public(value)
            return value
        except READ_ERRORS:
            return None

    def _research_and_operations(self):
        try:
            source = get_document(self.portal, ACCOUNT_STATUS, "qtrade.personal-p3-view.v1")
        except READ_ERRORS:
            return None, None
        return (
            self._section(lambda: collect(self.portal, source=source, archive_ids=self.archive_ids)),
            self._section(lambda: operations(source)),
        )

    def snapshot(self):
        with self._cache_lock:
            if monotonic() < self._cache_until:
                return self._snapshot
            with ThreadPoolExecutor(max_workers=4) as executor:
                research = executor.submit(self._research_and_operations)
                sealed = executor.submit(self._section, self._sealed)
                news = executor.submit(self._section, lambda: premarket(get_document(
                    self.portal, NATIVE_ROOT + "/premarket-news", "qtrade.personal-premarket-news-view.v1",
                )))
                receipts = executor.submit(self._section, lambda: data_receipt(get_document(
                    self.portal, NATIVE_ROOT + "/data-status", "qtrade.personal-data-status-response.v1",
                )))
                archive, paper = research.result()
                self._snapshot = {
                    "schema_version": WORKBENCH_SCHEMA,
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "archive": archive,
                    "sealed": sealed.result(),
                    "news": news.result(),
                    "receipts": receipts.result(),
                    "operations": paper,
                }
            self._cache_until = monotonic() + 25
            return self._snapshot

    def sealed_download(self, alias):
        filename = SEALED_FILES.get(alias)
        if filename is None:
            raise PortalError(404, "未找到封存下载。")
        raw, digest = self._sealed_file(self._manifest()["downloads"][alias], filename)
        return filename, raw, digest

    def private_download(self, alias):
        if alias in PRIVATE_CSV:
            status, payload = self.portal._private("GET", PRIVATE_CSV[alias], content_type="text/csv")
            if status != 200:
                raise PortalError(404 if status == 404 else 503, "原始 CSV 暂不可用。")
            return alias + ".csv", payload, None
        if alias not in REPLAY_FILES:
            raise PortalError(404, "未找到研究证据。")
        job_id = next((
            job for job in self.archive_ids if legacy_job(self.portal, job)["job"]["state"] == "COMPLETED"
        ), None)
        if job_id is None:
            raise PortalError(404, "暂无已确认的重放原件。")
        name = REPLAY_FILES[alias]
        path = f"{NATIVE_ROOT}/jobs/{job_id}/artifacts/{name}"
        cookie = self.portal._session()
        headers = {"Host": f"localhost:{self.portal.upstream}", "Cookie": cookie}
        code, raw, mime, digest = read_attachment(self.portal.upstream, path, ARTIFACT_LIMIT, headers)
        if code == 401:
            headers["Cookie"] = self.portal._session(cookie)
            code, raw, mime, digest = read_attachment(self.portal.upstream, path, ARTIFACT_LIMIT, headers)
        if code != 200 or mime != "application/octet-stream":
            raise PortalError(404 if code == 404 else 503, "重放原件暂不可用。")
        return name.replace("/", "-"), raw, verified(raw, digest)
