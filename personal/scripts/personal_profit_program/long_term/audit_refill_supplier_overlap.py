"""Cross-check prior M4 review marks against retained BaoStock annual responses."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

from qtrade.research.dynamic_pool import FIELDS, _source_rows, valid_bar, verify_fragments

REVIEW_PIN = "13b76f21e39c04eed654ebd23987da489ca39a1e007b756b1ef4fd97630a6348"
CONTRACT_PIN = "0c4e88e995afe52be87cf999750fa8a22e7b6cb99f8b41ec4386a300befe0c57"
CAPTURE_INDEX_PIN = "0d4db1b5104bbe576dfb1e2907516fd33158de4f8c339852875d5adcebe5c065"
BENCHMARK = "SH510300"
FLAGS = {"raw": "3", "hfq": "1"}
RETURN_TOLERANCE = Decimal("1e-12")
HORIZONS = (5, 10)
FIELD_TOLERANCES = {
    "prior_raw_close_cny": Decimal(0),
    "entry_raw_open_cny": Decimal(0),
    "h5_gross": RETURN_TOLERANCE,
    "h10_gross": RETURN_TOLERANCE,
    "h5_etf": RETURN_TOLERANCE,
    "h10_etf": RETURN_TOLERANCE,
}
QuoteRows = dict[tuple[str, str], dict[str, dict[str, str]]]


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def finite_decimal(value: str) -> Decimal:
    result = Decimal(value)
    require(result.is_finite(), "Expected a finite quote or return")
    return result


def vendor_code(instrument: str) -> str:
    return f"{instrument[:2].lower()}.{instrument[2:]}"


def load_quotes(
    payload: Path, contract: dict[str, Any], names: set[str], dates: set[str]
) -> tuple[QuoteRows, dict[str, Any]]:
    quotes: QuoteRows = {}
    pins: dict[str, str] = {}
    observed = []
    annual_fragments = 0
    contract_names = set(contract["instruments"]) | {contract["benchmark"]["code"]}
    for instrument in sorted(names | {BENCHMARK}):
        code = vendor_code(instrument)
        for basis, flag in FLAGS.items():
            path = payload / "raw" / code / f"{basis}.json"
            if not path.is_file():
                continue
            require(code in contract_names, f"Unexpected capture instrument {instrument}")
            blob = path.read_bytes()
            record = json.loads(blob)
            rows = _source_rows(
                record, code=code, start=contract["start"], end=contract["end"], adjustflag=flag
            )
            require(verify_fragments(payload, record) == len(rows), f"Capture differs: {path}")
            quotes[instrument, basis] = {day: row for day, row in rows.items() if day in dates}
            pins[path.relative_to(payload).as_posix()] = sha256(blob).hexdigest()
            observed.append(datetime.fromisoformat(record["observed_at"]))
            annual_fragments += len(record["fragments"])
    index_json = json.dumps(pins, sort_keys=True, separators=(",", ":"))
    index_hash = sha256(index_json.encode()).hexdigest()
    require(index_hash == CAPTURE_INDEX_PIN, "Retained capture index has changed")
    return quotes, {
        "aggregate_files": len(pins),
        "annual_fragments_verified": annual_fragments,
        "aggregate_sha256_by_payload_relative_path": pins,
        "aggregate_index_sha256": index_hash,
        "aggregate_observed_at_min": min(observed).isoformat(),
        "aggregate_observed_at_max": max(observed).isoformat(),
        "missing_contract_instruments": sorted(
            name for name in names if vendor_code(name) not in contract_names
        ),
    }


def quote(
    quotes: QuoteRows, instrument: str, day: str, basis: str, field: str
) -> tuple[Decimal | None, str | None]:
    rows = quotes.get((instrument, basis))
    if rows is None:
        return None, "CAPTURE_INSTRUMENT_MISSING"
    row = rows.get(day)
    if row is None:
        return None, "DAILY_ROW_MISSING"
    if row["tradestatus"] != "1":
        return None, "DAILY_ROW_NOT_TRADED"
    if row["adjustflag"] != FLAGS[basis]:
        return None, "DAILY_ROW_ADJUSTFLAG_MISMATCH"
    if not valid_bar(row):
        return None, "DAILY_BAR_INVALID"
    return finite_decimal(row[field]), None


def compare(rows: list[dict[str, str]], quotes: QuoteRows, calendar: list[str]) -> dict[str, Any]:
    offsets = {day: i for i, day in enumerate(calendar)}
    deltas: dict[str, list[tuple[Decimal, str, str]]] = {field: [] for field in FIELD_TOLERANCES}
    missing: dict[str, Counter[str]] = {field: Counter() for field in FIELD_TOLERANCES}
    missing_raw_entries = []

    def compare_value(
        row: dict[str, str], field: str, value: Decimal | None, reason: str | None
    ) -> None:
        if value is None:
            require(reason is not None, f"Missing comparison reason for {field}")
            missing[field][str(reason)] += 1
        else:
            delta = abs(value - finite_decimal(row[field]))
            deltas[field].append((delta, row["session"], row["instrument"]))

    for row in rows:
        day, prior, instrument = row["session"], row["signal"], row["instrument"]
        offset = offsets[day]
        require(offset > 0 and calendar[offset - 1] == prior, f"Preceding session differs: {day}")
        for field, date, mark in (
            ("prior_raw_close_cny", prior, "close"),
            ("entry_raw_open_cny", day, "open"),
        ):
            value, why = quote(quotes, instrument, date, "raw", mark)
            compare_value(row, field, value, why)
            if field == "entry_raw_open_cny" and why is not None:
                missing_raw_entries.append(
                    {"session": day, "instrument": instrument, "reason": why}
                )
        for horizon in HORIZONS:
            prefix = f"h{horizon}"
            endpoint = row[f"{prefix}_endpoint"]
            if offset + horizon < len(calendar):
                require(calendar[offset + horizon] == endpoint, f"{prefix} clock differs: {day}")
            else:
                require(
                    row[f"{prefix}_status"] == "OUTSIDE_REPORT_WINDOW", f"Unbound {prefix}: {day}"
                )
            for field, name in ((f"{prefix}_gross", instrument), (f"{prefix}_etf", BENCHMARK)):
                if row[field] == "":
                    missing[field][f"FROZEN_{row[f'{prefix}_status']}"] += 1
                    continue
                entry, entry_why = quote(quotes, name, day, "hfq", "open")
                exit_open, exit_why = quote(quotes, name, endpoint, "hfq", "open")
                gross = (
                    exit_open / entry - 1 if entry is not None and exit_open is not None else None
                )
                compare_value(row, field, gross, entry_why or exit_why)

    fields = {}
    for field, tolerance in FIELD_TOLERANCES.items():
        values = deltas[field]
        require(
            len(values) + sum(missing[field].values()) == len(rows),
            f"Incomplete comparison: {field}",
        )
        max_delta = max((delta for delta, _, _ in values), default=None)
        fields[field] = {
            "compared": len(values),
            "matched": sum(delta <= tolerance for delta, _, _ in values),
            "absolute_tolerance": str(tolerance),
            "max_absolute_difference": str(max_delta) if max_delta is not None else None,
            "missing_by_reason": dict(missing[field]),
            "mismatched_keys": [
                {"session": day, "instrument": name, "absolute_difference": str(delta)}
                for delta, day, name in values
                if delta > tolerance
            ],
        }
    return {"fields": fields, "missing_raw_entry_keys": missing_raw_entries}


def audit(review: Path, capture: Path) -> dict[str, Any]:
    review_data = review.read_bytes()
    contract_data = (capture / "reference" / "contract.json").read_bytes()
    require(sha256(review_data).hexdigest() == REVIEW_PIN, "Frozen M4 review CSV pin differs")
    require(sha256(contract_data).hexdigest() == CONTRACT_PIN, "BaoStock contract pin differs")
    contract = json.loads(contract_data)
    rows = list(csv.DictReader(io.StringIO(review_data.decode("utf-8-sig"), newline="")))
    sessions = {row["session"] for row in rows}
    names = {row["instrument"] for row in rows}
    keys = {(row["session"], row["instrument"]) for row in rows}
    require(
        len(sessions) == 44 and len(rows) == len(keys) == 220,
        "Expected the original 44-session top-five review",
    )
    date_fields = ("session", "signal", "h5_endpoint", "h10_endpoint")
    dates = {row[field] for row in rows for field in date_fields}
    quotes, provenance = load_quotes(capture / "payload", contract, names, dates)
    return {
        "scope": "ARCHIVED_M4_REVIEW_BAOSTOCK_DAILY_QUOTE_OVERLAP",
        "input_sha256": {
            "review_candidates_csv": REVIEW_PIN,
            "capture_contract_json": CONTRACT_PIN,
        },
        "frozen_review_rows": len(rows),
        "frozen_review_sessions": len(sessions),
        "frozen_review_instruments": len(names),
        "capture_fields": FIELDS.split(","),
        "capture_price_basis": contract["price_basis"],
        "capture_knowledge_mode": contract["knowledge_mode"],
        "capture_limitations": contract["limitations"],
        "historical_available_at": contract["historical_available_at"],
        "historical_pit_certified": contract["historical_pit_certified"],
        "execution_admitted": contract["execution_admitted"],
        "live_trading_enabled": contract["live_trading_enabled"],
        "capture": provenance,
        **compare(rows, quotes, contract["sessions"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("review", "capture", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.review, args.capture)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
