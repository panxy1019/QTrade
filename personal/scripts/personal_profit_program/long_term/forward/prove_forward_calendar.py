"""Prove an append-only SSE/SZSE calendar and export the paired-session axis."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit


SEED_SHA256 = "c9de9c436286a67d231a01a2c0ee9927f196b93cff326bd1bea851e2e91a24d9"
PROOF_SCHEMA = "qtrade.personal-forward-calendar-proof.v1"
APPROVAL_SCHEMA = "qtrade.personal-forward-calendar-approval.v1"
PREFIX_SCHEMA = "qtrade.personal-forward-calendar-prefix.v1"
SHANGHAI = timezone(timedelta(hours=8))
DAY = timedelta(days=1)
BASE_FILE = "observer-calendar.json"
SESSIONS_FILE = "calendar-sessions.json"
PREFIX_FILE = "calendar-prefixes.json"
PROOF_FILE = "calendar-proof.json"
EXCHANGES = {"SSE": "sse.com.cn", "SZSE": "szse.cn"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique_object(pairs):
    value = dict(pairs)
    require(len(value) == len(pairs), "DUPLICATE_JSON_KEY")
    return value


def load_pinned(path, pin):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "INPUT_SHA256_MISMATCH")
    return raw, json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"


def digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def iso_date(value):
    parsed = date.fromisoformat(value)
    require(parsed.isoformat() == value, "CANONICAL_DATE_REQUIRED")
    return parsed


def instant(value):
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() is not None, "TIMEZONE_REQUIRED")
    return parsed


def exchange_for(url):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    require(parsed.scheme == "https" and parsed.username is None and parsed.password is None
            and parsed.port in (None, 443) and parsed.path not in ("", "/")
            and not parsed.fragment, "OFFICIAL_EXCHANGE_HTTPS_NOTICE_REQUIRED")
    for exchange, domain in EXCHANGES.items():
        if host == domain or host.endswith("." + domain):
            return exchange
    raise ValueError("OFFICIAL_EXCHANGE_NOTICE_HOST_REQUIRED")


def calendar_prefixes(calendar):
    """Project the existing observer calendar semantics and hash every dated status."""
    require(set(calendar) == {"valid_from", "valid_through", "timezone", "sources", "weekday_closures", "limitation"}
            and calendar["timezone"] == "Asia/Shanghai", "OBSERVER_CALENDAR_FORMAT_REQUIRED")
    start, end = (iso_date(calendar[field]) for field in ("valid_from", "valid_through"))
    require(start <= end, "CALENDAR_DATE_ORDER")
    sources = calendar["sources"]
    require(type(sources) is list and len(sources) == len(set(sources))
            and {exchange_for(url) for url in sources} == set(EXCHANGES), "CALENDAR_NEEDS_BOTH_EXCHANGE_SOURCES")
    closures = calendar["weekday_closures"]
    require(type(closures) is list and len(closures) == len(set(closures)), "UNIQUE_WEEKDAY_CLOSURE_LIST_REQUIRED")
    closed = {iso_date(day) for day in closures}
    require(all(start <= day <= end and day.weekday() < 5 for day in closed), "INVALID_WEEKDAY_CLOSURE")
    prefix = digest({"schema_version": PREFIX_SCHEMA, "timezone": calendar["timezone"], "valid_from": start.isoformat()})
    sessions, rows = [], []
    for offset in range((end - start).days + 1):
        day = start + offset * DAY
        session = day.isoformat()
        state = "WEEKEND_CLOSED" if day.weekday() >= 5 else "WEEKDAY_CLOSED" if day in closed else "OPEN"
        previous_open = sessions[-1] if sessions else None
        if state == "OPEN":
            sessions.append(session)
        prefix = digest({"previous_prefix_sha256": prefix, "date": session, "state": state})
        rows.append({"date": session, "state": state, "trading_sessions_through_date": len(sessions),
                     "previous_open_session": previous_open, "prefix_sha256": prefix})
    return sessions, rows


def approval_record(path, pin, source_calendar, base_pin, next_calendar, next_pin,
                    kind, added_sessions, now, previous_approval):
    _, approved = load_pinned(path, pin)
    append_from = (iso_date(source_calendar["valid_through"]) + DAY).isoformat()
    require(approved["schema_version"] == APPROVAL_SCHEMA and approved["evidence_kind"] == kind
            and approved["state"] == "APPROVED" and isinstance(approved["approval_id"], str)
            and bool(approved["approval_id"].strip()) and approved["base_calendar_sha256"] == base_pin
            and approved["extended_calendar_sha256"] == next_pin and approved["append_from"] == append_from
            and approved["append_through"] == next_calendar["valid_through"], "APPROVAL_CALENDAR_BINDING")
    approved_at = instant(approved["approved_at"])
    require(approved_at <= now and (previous_approval is None or approved_at >= previous_approval),
            "APPROVAL_CLOCK_INVALID")
    if added_sessions:
        first_open = datetime.combine(iso_date(added_sessions[0]), time(9, 15), SHANGHAI)
        require(approved_at < first_open, "APPROVAL_AFTER_FIRST_APPENDED_OPENING_CUTOFF")

    records = approved["official_notices"]
    require(type(records) is list and bool(records), "OFFICIAL_NOTICE_ARCHIVES_REQUIRED")
    authorized_urls, exchanges = set(), set()
    for record in records:
        url = record["url"]
        exchange = exchange_for(url)
        require(record["exchange"] == exchange and url in next_calendar["sources"]
                and url not in authorized_urls, "OFFICIAL_NOTICE_URL_BINDING")
        notice = (path.parent / record["document"]).resolve()
        require(not Path(record["document"]).is_absolute() and notice.is_relative_to(path.parent)
                and notice.is_file(), "OFFICIAL_NOTICE_PATH")
        require(instant(record["observed_at"]) <= approved_at, "OFFICIAL_NOTICE_OBSERVED_AFTER_APPROVAL")
        content = notice.read_bytes()
        require(bool(content) and sha256(content).hexdigest() == record["sha256"], "OFFICIAL_NOTICE_SHA256_MISMATCH")
        authorized_urls.add(url)
        exchanges.add(exchange)
    previous_urls, next_urls = set(source_calendar["sources"]), set(next_calendar["sources"])
    require(exchanges == set(EXCHANGES) and previous_urls <= next_urls
            and (next_urls - previous_urls) <= authorized_urls, "BOTH_EXCHANGES_AND_SOURCE_HISTORY_REQUIRED")
    return {"approval_id": approved["approval_id"], "approval_path": str(path), "approval_sha256": pin,
            "approved_at": approved["approved_at"],
            "append_from": append_from, "append_through": approved["append_through"],
            "first_appended_session": added_sessions[0] if added_sessions else None,
            "appended_sessions": len(added_sessions), "official_notices": records}


def prove(base, base_pin, output, *, extension=None, approval=None, approval_pin=None,
          prior_proof=None, prior_proof_pin=None, synthetic=False, now=None):
    """Use an independently accepted seed or parent proof and emit only fresh files."""
    kind = "SYNTHETIC" if synthetic else "REAL"
    now = datetime.now(timezone.utc) if now is None else now
    require(now.utcoffset() is not None, "TIMEZONE_REQUIRED")
    require((extension is None and approval is None and approval_pin is None)
            or (extension is not None and approval is not None and approval_pin is not None),
            "EXTENSION_REQUIRES_PINNED_APPROVAL")
    require((prior_proof is None) == (prior_proof_pin is None), "PARENT_PROOF_REQUIRES_SHA256")
    base, output = base.resolve(), output.resolve()
    extension = extension.resolve() if extension is not None else None
    approval = approval.resolve() if approval is not None else None
    prior_proof = prior_proof.resolve() if prior_proof is not None else None
    require(not output.exists() and all(not output.is_relative_to(path.parent)
                                        and not path.is_relative_to(output)
                                        for path in (base, extension, approval, prior_proof) if path is not None),
            "FRESH_DISJOINT_PROOF_OUTPUT_REQUIRED")
    base_raw, previous = load_pinned(base, base_pin)
    old_sessions, old_rows = calendar_prefixes(previous)
    root_pin = base_pin
    previous_approval = None
    if prior_proof is None:
        require(synthetic or base_pin == SEED_SHA256, "ACCEPTED_2026_SEED_OR_PINNED_PARENT_PROOF_REQUIRED")
    else:
        _, parent = load_pinned(prior_proof, prior_proof_pin)
        root_pin = parent["initial_seed_sha256"]
        require(parent["schema_version"] == PROOF_SCHEMA and parent["evidence_kind"] == kind
                and parent["state"] in {"VERIFIED_BASE", "APPROVED_APPEND"}
                and (synthetic or root_pin == SEED_SHA256)
                and parent["output_sha256"][BASE_FILE] == base_pin
                and parent["verified_from"] == previous["valid_from"]
                and parent["verified_through"] == previous["valid_through"]
                and parent["terminal_prefix_sha256"] == old_rows[-1]["prefix_sha256"], "PARENT_PROOF_BASE_BINDING")
        if parent["last_approval_at"] is not None:
            previous_approval = instant(parent["last_approval_at"])
            require(previous_approval <= now, "PARENT_APPROVAL_CLOCK_INVALID")

    raw, calendar, sessions, rows = base_raw, previous, old_sessions, old_rows
    approved_extension = None
    if extension is not None:
        raw = extension.read_bytes()
        next_pin = sha256(raw).hexdigest()
        calendar = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object)
        sessions, rows = calendar_prefixes(calendar)
        require(calendar["valid_from"] == previous["valid_from"] and len(rows) > len(old_rows),
                "EXTENSION_MUST_KEEP_START_AND_INCREASE_HORIZON")
        require(rows[:len(old_rows)] == old_rows and sessions[:len(old_sessions)] == old_sessions,
                "CERTIFIED_SESSION_OR_CLOSURE_CHANGED")
        approved_extension = approval_record(approval, approval_pin, previous, base_pin, calendar, next_pin,
                                             kind, sessions[len(old_sessions):], now, previous_approval)
    files = {BASE_FILE: raw, SESSIONS_FILE: json_bytes(sessions), PREFIX_FILE: json_bytes(rows)}
    proof = {
        "schema_version": PROOF_SCHEMA,
        "state": "APPROVED_APPEND" if approved_extension else "VERIFIED_BASE",
        "evidence_kind": kind,
        "initial_seed_sha256": root_pin,
        "input_base_sha256": base_pin,
        "parent_proof_sha256": prior_proof_pin,
        "verified_from": calendar["valid_from"],
        "verified_through": calendar["valid_through"],
        "calendar_days": len(rows),
        "trading_sessions": len(sessions),
        "weekday_closures": sum(row["state"] == "WEEKDAY_CLOSED" for row in rows),
        "weekend_closures": sum(row["state"] == "WEEKEND_CLOSED" for row in rows),
        "retained_base_dates": len(old_rows),
        "retained_base_sessions": len(old_sessions),
        "retained_base_terminal_prefix_sha256": old_rows[-1]["prefix_sha256"],
        "terminal_prefix_sha256": rows[-1]["prefix_sha256"],
        "approved_extension": approved_extension,
        "last_approval_at": approved_extension["approved_at"] if approved_extension
        else previous_approval.isoformat() if previous_approval else None,
        "output_sha256": {name: sha256(data).hexdigest() for name, data in files.items()},
    }
    output.mkdir(exist_ok=False)
    for name, data in {**files, PROOF_FILE: json_bytes(proof)}.items():
        with (output / name).open("xb") as stream:
            stream.write(data)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--base-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extension", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--prior-proof", type=Path)
    parser.add_argument("--prior-proof-sha256")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    try:
        proof = prove(args.base, args.base_sha256, args.output, extension=args.extension,
                      approval=args.approval, approval_pin=args.approval_sha256, prior_proof=args.prior_proof,
                      prior_proof_pin=args.prior_proof_sha256, synthetic=args.synthetic)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"CALENDAR_PROOF_REJECTED: {error}\n")
    print(json.dumps({field: proof[field] for field in ("state", "evidence_kind", "verified_through",
                                                       "trading_sessions", "output_sha256")}, sort_keys=True))


if __name__ == "__main__":
    main()
