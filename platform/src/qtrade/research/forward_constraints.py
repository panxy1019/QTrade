"""Bounded EOD venue-fact receipts for an explicitly frozen main-board pilot.

Reuse audit: the existing raw adapter owns price replay and previous-volume
clocks; recent-status owns decoded BaoStock day flags; ForwardPaperBook owns all
execution gates. This overlay only supplies same-session facts. Target/features
and previous volume must already be known before open. Facts collected after
close support only the declared EOD open-price simulation, never real-time fills.
CNinfo completeness means these three successful vendor queries, not all-market
corporate-action, historical PIT, or account admission certification.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research import factor_long_evaluation as archive
from qtrade.research.forward_paper import ObservedSession
from qtrade.research.pit_quality import status_quality
from scripts.collect_pit_evidence import FIELDS

SCHEMA = "qtrade.pilot-eod-constraint-receipts.v1"
TENCENT_SCHEMA = "qtrade.pilot-eod-constraint-receipts.v2"
TENCENT_AUDIT = (
    "https://github.com/shidenggui/easyquotation/blob/master/easyquotation/tencent.py"
)
MAX_BODY = 2_000_000
KINDS = ("quote", "dividend", "share_changes", "rights")
PRICE_FIELDS = "f57,f58,f59,f43,f44,f45,f46,f47,f48,f51,f52,f60,f86"
SOURCE_AUDIT = {
    "quote": "https://github.com/akfamily/akshare/blob/main/akshare/stock/quote/stock_ask_bid_em.py",
    "dividend": "https://github.com/akfamily/akshare/blob/main/akshare/stock/issue/stock_dividend_cninfo.py",
    "share_changes": "https://github.com/akfamily/akshare/blob/main/akshare/stock/finance/stock_share_changes_cninfo.py",
    "rights": "https://github.com/akfamily/akshare/blob/main/akshare/stock/finance/stock_allotment_cninfo.py",
}


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("FORWARD_CONSTRAINT_" + code)


def _now() -> datetime:
    return datetime.now(UTC)


def _pilot(instruments: list[str]) -> None:
    require(
        isinstance(instruments, list)
        and 1 <= len(instruments) <= 5
        and all(
            isinstance(code, str) and re.fullmatch(r"(?:SH60[0135]|SZ00[0123])\d{3}", code)
            for code in instruments
        )
        and len(set(instruments)) == len(instruments),
        "EXPLICIT_ONE_TO_FIVE_MAIN_BOARD_INSTRUMENTS_REQUIRED",
    )


def _requests(
    code: str, day: date, previous: date, *, quote_source: str = "eastmoney"
) -> dict[str, tuple[str, str]]:
    require(quote_source in {"eastmoney", "tencent"}, "EXPLICIT_QUOTE_SOURCE_REQUIRED")
    symbol = code[2:]
    params = {
        "quote": (
            "https://push2.eastmoney.com/api/qt/stock/get",
            {
                "fltt": "2",
                "invt": "2",
                "fields": PRICE_FIELDS,
                "secid": ("1." if code.startswith("SH") else "0.") + symbol,
            },
        ),
        "dividend": ("https://webapi.cninfo.com.cn/api/sysapi/p_sysapi1139", {"scode": symbol}),
        "share_changes": (
            "https://webapi.cninfo.com.cn/api/stock/p_stock2215",
            {
                "scode": symbol,
                "sdate": (previous + timedelta(days=1)).isoformat(),
                "edate": day.isoformat(),
            },
        ),
        # Fetch every implementation plan: the API's date filter is not proven
        # to mean effective date. Any nonempty plan remains blocked for review.
        "rights": (
            "https://webapi.cninfo.com.cn/api/stock/p_stock2232",
            {"scode": symbol, "sdate": "1970-01-01", "edate": day.isoformat()},
        ),
    }
    result = {
        kind: ("GET" if kind == "quote" else "POST", url + "?" + urllib.parse.urlencode(query))
        for kind, (url, query) in params.items()
    }
    if quote_source == "tencent":
        result["quote"] = ("GET", "https://qt.gtimg.cn/q=" + code.lower())
    return result


def _quote_value(body: bytes, code: str, source: str) -> dict[str, Any]:
    """Decode real source bytes into the existing internal quote field contract.

    Tencent's explicit fields47/48 are venue limits, not a computed percentage.
    The projection exists only in memory; the stored body/URL is always Tencent's
    genuine GBK response, never a manufactured Eastmoney response or receipt.
    """
    if source == "eastmoney":
        return cast(dict[str, Any], json.loads(body, parse_float=Decimal))
    require(source == "tencent", "EXPLICIT_QUOTE_SOURCE_REQUIRED")
    match = re.fullmatch(
        r'\s*v_' + re.escape(code.lower()) + r'="([^"\r\n]*)";\s*', body.decode("gbk")
    )
    require(match is not None, "TENCENT_SINGLE_EXACT_SYMBOL_WRAPPER")
    fields = cast(re.Match[str], match).group(1).split("~")
    require(len(fields) >= 50 and fields[2] == code[2:]
            and re.fullmatch(r"[0-9]{14}", fields[30]) is not None,
            "TENCENT_FIELDS_IDENTITY_OR_TIME")
    selected = {"f43": 3, "f60": 4, "f46": 5, "f51": 47, "f52": 48}
    require(all(re.fullmatch(r"[0-9]+\.[0-9]{2}", fields[index]) is not None
                and Decimal(fields[index]) > 0 for index in selected.values()),
            "TENCENT_EXPLICIT_CENT_PRICES_REQUIRED")
    observed_quote = datetime.strptime(fields[30], "%Y%m%d%H%M%S").replace(tzinfo=SHANGHAI)
    return {"rc": 0, "data": {
        "f57": fields[2], "f59": 2, "f86": int(observed_quote.timestamp()),
        **{name: Decimal(fields[index]) for name, index in selected.items()},
    }}


def _public_timestamp_header() -> str:
    import base64

    from cryptography.hazmat.primitives import padding
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    # Published AKShare cninfo.js request encoding, not a user credential.
    public_key = b"1234567887654321"
    padder = padding.PKCS7(128).padder()
    payload = padder.update(str(int(_now().timestamp())).encode()) + padder.finalize()
    encryptor = Cipher(algorithms.AES(public_key), modes.CBC(public_key)).encryptor()
    return base64.b64encode(encryptor.update(payload) + encryptor.finalize()).decode()


def _fetch(method: str, url: str) -> tuple[bytes, dict[str, Any]]:
    headers = {"User-Agent": "Mozilla/5.0 QTrade-readonly-EOD-pilot"}
    if url.startswith("https://qt.gtimg.cn/q="):
        headers["Referer"] = "https://gu.qq.com/"
    if method == "POST":
        headers.update(
            {
                "Accept-Enckey": _public_timestamp_header(),
                "Origin": "https://webapi.cninfo.com.cn",
                "Referer": "https://webapi.cninfo.com.cn/",
                "X-Requested-With": "XMLHttpRequest",
            }
        )
    started = _now()
    body, status, failure = b"", None, None
    try:
        request = urllib.request.Request(
            url, method=method, headers=headers, data=b"" if method == "POST" else None
        )
        with urllib.request.urlopen(request, timeout=8) as response:
            status, body = response.status, response.read(MAX_BODY + 1)
    except urllib.error.HTTPError as error:
        status, body, failure = error.code, error.read(MAX_BODY + 1), type(error).__name__
    except (OSError, ValueError) as error:
        failure = type(error).__name__
    require(len(body) <= MAX_BODY, "PUBLIC_RESPONSE_BYTE_BOUND")
    return body, {
        "method": method,
        "url": url,
        "requested_at": started.isoformat(),
        "observed_at": _now().isoformat(),
        "http_status": status,
        "error_type": failure,
        "request_header_names": sorted(headers),
        "account_credentials_used": False,
    }


def collect_constraints(
    *, instruments: list[str], session: date, calendar: Calendar, output_root: Path,
    quote_source: str = "eastmoney", http_attempts: int = 1,
) -> dict[str, Any]:
    """One collection; optional Tencent-only bounded transport attempts, no replay."""
    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED_REQUIRED"
    )
    _pilot(instruments)
    require(quote_source in {"eastmoney", "tencent"}, "EXPLICIT_QUOTE_SOURCE_REQUIRED")
    require(type(http_attempts) is int and http_attempts in {1, 2}
            and (quote_source == "tencent" or http_attempts == 1),
            "TENCENT_ONLY_ONE_OR_TWO_HTTP_ATTEMPTS")
    now = _now()
    require(
        session == now.astimezone(SHANGHAI).date()
        and calendar.is_open(session)
        and now >= datetime.combine(session, time(15), SHANGHAI),
        "ACTUAL_SAME_DAY_EOD_REQUIRED",
    )
    previous = calendar.previous(session - timedelta(days=1))
    require(
        not any(
            part.casefold() in {"lake", "provider", "versions", "forward-research"}
            for part in output_root.resolve().parts
        ),
        "ISOLATED_RESEARCH_OUTPUT_REQUIRED",
    )
    output = archive._isolated_output(output_root, (Path(__file__).resolve().parents[3],))
    try:
        entries, attempts = [], {}
        for code in instruments:
            for kind, (method, url) in _requests(
                code, session, previous, quote_source=quote_source
            ).items():
                name = code + "-" + kind
                refs = []
                for ordinal in range(1, http_attempts + 1):
                    body, receipt = _fetch(method, url)
                    if http_attempts == 2:
                        attempt_name = name + ".attempt-" + str(ordinal)
                        with (output / (attempt_name + ".body")).open("xb") as handle:
                            handle.write(body)
                        archive._write_json(output / (attempt_name + ".json"), {
                            **receipt, "instrument": code, "kind": kind,
                            "body": archive._file_entry(output / (attempt_name + ".body"), output),
                        })
                        refs.append(archive._file_entry(output / (attempt_name + ".json"), output))
                    if http_attempts == 1 or not _transient_transport(receipt, body):
                        break
                if http_attempts == 2:
                    attempts[name] = refs
                with (output / (name + ".body")).open("xb") as handle:
                    handle.write(body)
                receipt = {
                    **receipt,
                    "instrument": code,
                    "kind": kind,
                    "body": archive._file_entry(output / (name + ".body"), output),
                }
                archive._write_json(output / (name + ".json"), receipt)
                entries.append(archive._file_entry(output / (name + ".json"), output))
        manifest = {
            **AUTHORITY,
            "schema_version": SCHEMA if quote_source == "eastmoney" else TENCENT_SCHEMA,
            "instruments": instruments,
            "session": session.isoformat(),
            "previous_session": previous.isoformat(),
            "collected_at": _now().isoformat(),
            "clock_policy": "EOD_VENUE_FACTS_NOT_PREOPEN_DECISION_KNOWLEDGE",
            "scope": "THREE_CNINFO_QUERIES_VENDOR_SCOPE_NOT_GLOBAL_ACTION_OR_PIT_CERTIFICATION",
            "source_audit": SOURCE_AUDIT,
            "receipts": entries,
            "account_started": False,
            "production_admission": False,
        }
        if quote_source == "tencent":
            manifest.update(quote_source="tencent", source_audit={
                **SOURCE_AUDIT, "quote": TENCENT_AUDIT,
            })
        if http_attempts == 2:
            manifest.update(http_attempts=2, transport_attempts=attempts)
        archive._write_json(output / "manifest.json", manifest)
        return manifest
    except Exception as error:
        archive._write_json(
            output / "failure.json",
            {
                "schema_version": SCHEMA if quote_source == "eastmoney" else TENCENT_SCHEMA,
                "state": "FAILED",
                "error_type": type(error).__name__,
                "code": str(error)[:200],
            },
        )
        raise


def _bound(path: Path, expected: str, maximum: int) -> bytes:
    require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "REGULAR_RECEIPT_REQUIRED",
    )
    with path.open("rb") as handle:
        raw = handle.read(maximum + 1)
    require(
        len(raw) <= maximum and sha256(raw).hexdigest() == expected, "PINNED_RECEIPT_BYTES_CHANGED"
    )
    return raw


def _transient_transport(receipt: dict[str, Any], body: bytes) -> bool:
    """Never retry authorization, challenge, malformed success or business facts."""
    for encoding in ("utf-8", "gb18030"):
        text = body.decode(encoding, errors="ignore").casefold()
        if any(token in text for token in (
            "captcha", "验证码", "人机验证", "访问验证",
            "verify you are human", "security challenge",
        )):
            return False
    return type(receipt["http_status"]) is int and receipt["http_status"] in {502, 503, 504} or (
        receipt["http_status"] is None and not body and receipt["error_type"] in {
            "URLError", "TimeoutError", "RemoteDisconnected", "ConnectionResetError",
            "ConnectionAbortedError", "ConnectionRefusedError", "BrokenPipeError",
            "ConnectionError",
        }
    )


def _verify_transport_attempts(
    root: Path, name: str, selected: dict[str, Any], refs: list[dict[str, Any]],
    *, close_at: datetime, collected: datetime,
) -> None:
    require(type(refs) is list and 1 <= len(refs) <= 2, "HTTP_ATTEMPT_BOUND")
    previous, final, final_body = close_at, None, b""
    for ordinal, ref in enumerate(refs, 1):
        attempt_name = name + ".attempt-" + str(ordinal)
        require(ref["path"] == attempt_name + ".json", "HTTP_ATTEMPT_RECEIPT_PATH")
        raw = _bound(root / ref["path"], ref["sha256"], MAX_BODY)
        require(len(raw) == ref["bytes"], "HTTP_ATTEMPT_RECEIPT_BYTES")
        receipt = json.loads(raw)
        started, observed = (datetime.fromisoformat(receipt[key]) for key in
                             ("requested_at", "observed_at"))
        require(all(receipt.get(key) == selected.get(key) for key in
                    ("instrument", "kind", "method", "url"))
                and receipt.get("account_credentials_used") is False
                and started.tzinfo is not None and observed.tzinfo is not None
                and previous <= started <= observed <= collected,
                "HTTP_ATTEMPT_REQUEST_OR_CLOCK")
        body_ref = receipt["body"]
        require(body_ref["path"] == attempt_name + ".body"
                and 0 <= body_ref["bytes"] <= MAX_BODY, "HTTP_ATTEMPT_BODY_PATH")
        body = _bound(root / body_ref["path"], body_ref["sha256"], MAX_BODY)
        require(len(body) == body_ref["bytes"], "HTTP_ATTEMPT_BODY_BYTES")
        require(ordinal == len(refs) or _transient_transport(receipt, body),
                "HTTP_ATTEMPT_NOT_TRANSIENT_NO_RETRY")
        previous, final, final_body = observed, receipt, body
    require(final is not None
            and {key: value for key, value in final.items() if key != "body"}
            == {key: value for key, value in selected.items() if key != "body"}
            and selected["body"]["sha256"] == sha256(final_body).hexdigest()
            and selected["body"]["bytes"] == len(final_body), "HTTP_SELECTED_ATTEMPT_LINEAGE")


def _day(value: Any) -> date:
    require(isinstance(value, str), "EXPLICIT_EFFECTIVE_DATE_REQUIRED")
    result = date.fromisoformat(value)
    require(result.isoformat() == value, "CANONICAL_EFFECTIVE_DATE_REQUIRED")
    return result


def _price(value: Any) -> Decimal:
    require(type(value) in (int, float, str, Decimal), "EXPLICIT_FINITE_RAW_PRICE_REQUIRED")
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("FORWARD_CONSTRAINT_EXPLICIT_FINITE_RAW_PRICE_REQUIRED") from None
    require(number.is_finite() and number > 0, "EXPLICIT_FINITE_RAW_PRICE_REQUIRED")
    return number


def _complete(value: dict[str, Any]) -> list[dict[str, Any]]:
    rows = value.get("records")
    require(
        type(value.get("resultcode")) is int
        and value["resultcode"] == 200
        and value.get("resultmsg") == "success"
        and isinstance(rows, list)
        and type(value.get("total")) is int
        and type(value.get("count")) is int
        and 0 <= value["total"] == value["count"] == len(rows) <= 5000
        and all(isinstance(row, dict) for row in rows)
        and all(
            type(value.get(key, 1)) is int and value.get(key, 1) == 1
            for key in ("pages", "totalPages", "totalpages")
        ),
        "INCOMPLETE_OR_PAGINATED_ACTION_QUERY",
    )
    return cast(list[dict[str, Any]], rows)


def _action_clear(
    values: dict[str, Any], previous: date, session: date, symbol: str
) -> tuple[bool, str]:
    dividends, changes, rights = (
        _complete(values[kind]) for kind in ("dividend", "share_changes", "rights")
    )
    effective = False
    for row in dividends:
        # An undated implementation is ambiguity, not evidence of no event.
        exdate = _day(row.get("F020D"))
        effective |= previous < exdate <= session
        for name in ("F018D", "F023D", "F025D"):
            if row.get(name) is not None:
                effective |= previous < _day(row[name]) <= session
    for row in changes:
        require(row.get("SECCODE") == symbol, "ACTION_SYMBOL_MISMATCH")
        require(previous < _day(row.get("VARYDATE")) <= session, "ACTION_EFFECTIVE_SCOPE_MISMATCH")
        effective = True
    if rights:
        require(all(row.get("SECCODE") == symbol for row in rights), "ACTION_SYMBOL_MISMATCH")
        return False, "RIGHTS_PLAN_EFFECTIVE_DATES_REQUIRE_RECONCILIATION"
    return (
        (False, "EFFECTIVE_ACTION_REQUIRES_RECONCILIATION")
        if effective
        else (True, "NO_EFFECTIVE_EVENT_IN_THREE_COMPLETE_VENDOR_QUERIES")
    )


def overlay_constraints(
    *,
    raw_session: ObservedSession,
    constraint_root: Path,
    constraint_manifest_sha256: str,
    pilot_instruments: list[str],
    status_records: dict[str, tuple[Path, str]],
    now: datetime | None = None,
    quote_source: str = "eastmoney",
    natural_status_selection: dict[str, Any] | None = None,
) -> tuple[ObservedSession, dict[str, Any]]:
    """Join explicit same-day facts; preserve actual observation times and raw prices.

    status_records maps instrument to (explicit existing recent-status file,
    physical SHA256). No latest pointer is resolved here. The caller must freeze
    this pilot subset before its target; the overlay never changes a candidate.
    """
    _pilot(pilot_instruments)
    require(quote_source in {"eastmoney", "tencent"}, "EXPLICIT_QUOTE_SOURCE_REQUIRED")
    schema = SCHEMA if quote_source == "eastmoney" else TENCENT_SCHEMA
    stamp = now or _now()
    raw_session.validate(stamp)
    manifest = json.loads(
        _bound(
            constraint_root / "manifest.json", constraint_manifest_sha256, archive.MAX_PARENT_BYTES
        )
    )
    require(
        not (constraint_root / "failure.json").exists()
        and manifest.get("schema_version") == schema
        and (manifest.get("quote_source", "eastmoney") == quote_source)
        and manifest.get("account_started") is False
        and manifest.get("production_admission") is False
        and manifest.get("clock_policy") == "EOD_VENUE_FACTS_NOT_PREOPEN_DECISION_KNOWLEDGE"
        and all(type(manifest.get(k)) is type(v) and manifest[k] == v for k, v in AUTHORITY.items())
        and manifest.get("instruments") == pilot_instruments
        and manifest.get("session") == raw_session.trading_day.isoformat()
        and manifest.get("previous_session") == raw_session.previous_session.isoformat()
        and set(raw_session.securities) <= set(pilot_instruments)
        and set(status_records) == set(pilot_instruments),
        "PILOT_SESSION_OR_SCOPE_MISMATCH",
    )
    collected = datetime.fromisoformat(manifest["collected_at"])
    require(
        collected.tzinfo is not None and raw_session.close_at <= collected <= stamp,
        "ACTUAL_COLLECTION_CLOCK_INVALID",
    )
    require(
        raw_session.trading_day == stamp.astimezone(SHANGHAI).date(),
        "HISTORICAL_OR_FUTURE_OVERLAY_FORBIDDEN",
    )
    expected = {code + "-" + kind + ".json" for code in pilot_instruments for kind in KINDS}
    require(
        len(manifest["receipts"]) == len(expected)
        and {entry["path"] for entry in manifest["receipts"]} == expected,
        "RECEIPT_SCOPE_MISMATCH",
    )
    receipts = {entry["path"]: entry for entry in manifest["receipts"]}
    attempts = manifest.get("transport_attempts")
    if "http_attempts" in manifest or attempts is not None:
        require(quote_source == "tencent" and type(manifest.get("http_attempts")) is int
                and manifest["http_attempts"] == 2 and type(attempts) is dict
                and set(attempts) == {name.removesuffix(".json") for name in expected},
                "EXPLICIT_HTTP_ATTEMPT_SCOPE")
    securities, facts, observations = dict(raw_session.securities), {}, [raw_session.observed_at]
    for code in pilot_instruments:
        values, source_observed = {}, {}
        for kind, (method, url) in _requests(
            code, raw_session.trading_day, raw_session.previous_session, quote_source=quote_source
        ).items():
            name = code + "-" + kind
            ref = receipts[name + ".json"]
            receipt_bytes = _bound(constraint_root / ref["path"], ref["sha256"], MAX_BODY)
            require(len(receipt_bytes) == ref["bytes"], "RECEIPT_BYTE_COUNT_MISMATCH")
            receipt = json.loads(receipt_bytes)
            if attempts is not None:
                _verify_transport_attempts(constraint_root, name, receipt, attempts[name],
                                           close_at=raw_session.close_at, collected=collected)
            started, observed = (
                datetime.fromisoformat(receipt[key]) for key in ("requested_at", "observed_at")
            )
            require(
                receipt.get("instrument") == code
                and receipt.get("kind") == kind
                and receipt.get("method") == method
                and receipt.get("url") == url
                and receipt.get("http_status") == 200
                and receipt.get("error_type") is None
                and receipt.get("account_credentials_used") is False
                and started.tzinfo is not None
                and observed.tzinfo is not None
                and raw_session.close_at <= started <= observed <= collected,
                "SOURCE_RECEIPT_REQUEST_STATUS_OR_CLOCK_INVALID",
            )
            body = receipt["body"]
            require(
                body["path"] == name + ".body" and 0 < body["bytes"] <= MAX_BODY,
                "SOURCE_BODY_BOUND_OR_PATH",
            )
            body_bytes = _bound(constraint_root / body["path"], body["sha256"], MAX_BODY)
            require(len(body_bytes) == body["bytes"], "RECEIPT_BYTE_COUNT_MISMATCH")
            values[kind] = (
                _quote_value(body_bytes, code, quote_source)
                if kind == "quote" else json.loads(body_bytes, parse_float=Decimal)
            )
            source_observed[kind] = observed
            observations.append(observed)
        quote = values["quote"]
        require(
            type(quote.get("rc")) is int
            and quote["rc"] == 0
            and isinstance(quote.get("data"), dict),
            "QUOTE_SOURCE_FAILURE",
        )
        quote = quote["data"]
        require(
            {"f57", "f59", "f86", "f51", "f52", "f46", "f43", "f60"} <= set(quote)
            and quote.get("f57") == code[2:]
            and type(quote.get("f59")) is int
            and quote["f59"] == 2
            and type(quote.get("f86")) is int,
            "QUOTE_IDENTITY_PRECISION_OR_TIME_INVALID",
        )
        quote_time = datetime.fromtimestamp(quote["f86"], UTC)
        require(
            raw_session.close_at <= quote_time <= source_observed["quote"] <= stamp
            and quote_time.astimezone(SHANGHAI).date() == raw_session.trading_day,
            "QUOTE_EXECUTION_SESSION_MISMATCH",
        )
        path, identity = status_records[code]
        status = json.loads(_bound(path, identity, MAX_BODY))
        status_provenance = None
        if status.get("schema_version") == "qtrade.qlib-core-natural-status-reference.v1":
            require(natural_status_selection is not None, "NATURAL_STATUS_EXPLICIT_SELECTION_REQUIRED")
            from qtrade.research.natural_status_reader import read_reference

            natural = read_reference(reference=status, instrument=code, scope=pilot_instruments,
                session=raw_session.trading_day, close_at=raw_session.close_at, now=stamp,
                selection=natural_status_selection)
            status_provenance = natural["provenance"]
            # Explicit in-memory overlay facts; never a re-signed recent-status document.
            status = {"rows": [natural["row"]]}
            observed = natural["observed_at"]
            observations.extend([natural["available_at"], natural["accepted_at"]])
        else:
            require(natural_status_selection is None, "NATURAL_STATUS_REFERENCE_SCHEMA_REQUIRED")
            require(
                signed({k: v for k, v in status.items() if k != "evidence_sha256"}) == status
                and all(type(status.get(k)) is type(v) and status[k] == v for k, v in AUTHORITY.items())
                and status.get("schema_version") == "qtrade.recent-status-observation.v1"
                and status.get("symbol") == code[2:]
                and status.get("sdk_error_code") == "0"
                and status.get("raw_transport_bytes_captured") is False
                and status.get("requested_days_complete") is True
                and status.get("request", {}).get("code")
                == ("sh." if code.startswith("SH") else "sz.") + code[2:]
                and status["request"].get("fields") == FIELDS
                and status["request"].get("adjustflag") == "3"
                and status.get("sdk_fields") == FIELDS.split(","),
                "RECENT_STATUS_BINDING_INVALID",
            )
            status_quality(status, code[2:], stamp)
            observed = datetime.fromisoformat(status["observed_at"])
            query_started = datetime.fromisoformat(status["query_started_at"])
            require(
                observed.tzinfo is not None
                and query_started.tzinfo is not None
                and raw_session.close_at <= query_started <= observed <= stamp
                and observed.astimezone(SHANGHAI).date() == raw_session.trading_day
                and status.get("system_available_at") == status["observed_at"],
                "STATUS_OBSERVATION_CLOCK_INVALID",
            )
        rows = [r for r in status["rows"] if r["date"] == raw_session.trading_day.isoformat()]
        require(
            len(rows) == 1
            and rows[0].get("tradestatus") in {"0", "1"}
            and rows[0].get("isST") in {"0", "1"},
            "EXPLICIT_SAME_DAY_FLAGS_REQUIRED",
        )
        observations.append(observed)
        clear, reason = _action_clear(
            values, raw_session.previous_session, raw_session.trading_day, code[2:]
        )
        if code not in securities:
            facts[code] = {"reason": "RAW_PRICE_MISSING_NO_FILL_OR_IMPUTATION"}
            continue
        row, security = rows[0], securities[code]
        upper, lower = (_price(quote[key]) for key in ("f51", "f52"))
        require(
            upper.is_finite()
            and lower.is_finite()
            and 0 < lower < upper
            and abs(security.raw_open - _price(quote["f46"])) <= Decimal("0.011")
            and abs(security.raw_close - _price(quote["f43"])) <= Decimal("0.011")
            and abs(Decimal(row["preclose"]) - _price(quote["f60"])) <= Decimal("0.011")
            and abs(security.raw_open - Decimal(row["open"])) <= Decimal("0.011")
            and abs(security.raw_close - Decimal(row["close"])) <= Decimal("0.011")
            and Decimal(row["volume"]) == security.volume,
            "RAW_PRICE_OR_STATE_SOURCE_CONFLICT",
        )
        evidence = signed(
            {
                "manifest_sha256": constraint_manifest_sha256,
                "status_physical_sha256": identity,
                "instrument": code,
                "session": raw_session.trading_day.isoformat(),
                "action_result": reason,
                **({"status_provenance": status_provenance} if status_provenance else {}),
            }
        )
        require(
            all(
                old is None or old == new
                for old, new in (
                    (security.suspended, row["tradestatus"] == "0"),
                    (security.st, row["isST"] == "1"),
                    (security.upper_limit, upper),
                    (security.lower_limit, lower),
                    (security.corporate_action_clear, clear),
                )
            ),
            "EXISTING_CONSTRAINT_SOURCE_CONFLICT",
        )
        securities[code] = replace(
            security,
            suspended=row["tradestatus"] == "0",
            st=row["isST"] == "1",
            upper_limit=upper,
            lower_limit=lower,
            corporate_action_clear=clear,
            evidence_id=evidence["evidence_sha256"],
        )
        facts[code] = evidence
    evidence = signed(
        {
            **AUTHORITY,
            "schema_version": schema,
            "manifest_sha256": constraint_manifest_sha256,
            "raw_market_evidence": raw_session.market_evidence,
            "facts": facts,
            "clock_policy": (
                "EOD_VENUE_FACTS_ACTUAL_CLOCK_TARGET_AND_PREVIOUS_VOLUME_PREOPEN_SEPARATE"
            ),
            "source_scope": "THREE_VENDOR_ACTION_QUERIES_NOT_GLOBAL_ACTION_OR_PIT_CERTIFICATION",
            "account_started": False,
            "production_admission": False,
        }
    )
    if quote_source == "tencent":
        evidence = signed({**{k: v for k, v in evidence.items() if k != "evidence_sha256"},
                           "quote_source": "tencent"})
    result = replace(
        raw_session,
        observed_at=max(observations),
        securities=securities,
        market_evidence=evidence["evidence_sha256"],
    )
    result.validate(stamp)
    return result, evidence
