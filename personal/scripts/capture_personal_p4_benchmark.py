"""Capture one anonymous SH510300 RAW/HFQ window for P4 research inputs."""

from __future__ import annotations

import argparse
import importlib
import os
import socket
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from qtrade.research import dynamic_pool as pool
from scripts.collect_dynamic_pool import capture
from scripts.extend_dynamic_pool import data_vendor_session

CODE = "sh.510300"


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_P4_BENCHMARK_" + reason)


def validate_capture(record: dict[str, Any], *, start: str, end: str,
                     adjustflag: str) -> list[dict[str, str]]:
    """Check the actual capture contract, including the SDK's final short page."""
    pool._source_rows(record, code=CODE, start=start, end=end, adjustflag=adjustflag)
    require(record["fields"] == pool.FIELDS.split(","), "CAPTURE_FIELDS")
    terminal, page_size = record.get("sdk_terminal_page_rows"), record.get("sdk_page_size")
    require(type(terminal) is int and type(page_size) is int
            and page_size > 0 and 0 <= terminal < page_size, "TERMINAL_PAGE_INCOMPLETE")
    rows = record["rows"]
    require(bool(rows) and rows[-1]["date"] == end, "END_SESSION_NOT_RETURNED")
    # BaoStock reports ETF isST=1. That stock-only field remains source evidence.
    valid = [row for row in rows if row["tradestatus"] == "1" and pool.valid_bar(row)]
    require(len(valid) >= 60 and valid[-1]["date"] == end, "SIXTY_CLOSED_VALID_BARS")
    return valid


def project_captures(raw: dict, hfq: dict, *, start: str, end: str,
                     output: Path) -> dict[str, Any]:
    """Preserve RAW close and HFQ open exactly as observed in the two captures."""
    import pandas as pd

    raw_rows = validate_capture(raw, start=start, end=end, adjustflag="3")
    hfq_rows = validate_capture(hfq, start=start, end=end, adjustflag="1")
    raw_dates, hfq_dates = ([row["date"] for row in rows] for rows in (raw_rows, hfq_rows))
    require(raw_dates == hfq_dates, "RAW_HFQ_VALID_SESSION_MISMATCH")
    index = pd.DatetimeIndex(pd.to_datetime(raw_dates), name="datetime")
    close_path, open_path = output / "market-closes.parquet", output / "hfq-open.parquet"
    require(not close_path.exists() and not open_path.exists(), "PROJECTION_ALREADY_EXISTS")
    pd.DataFrame({"close": [float(row["close"]) for row in raw_rows]}, index=index).to_parquet(
        close_path)
    pd.DataFrame({"open": [float(row["open"]) for row in hfq_rows]}, index=index).to_parquet(
        open_path)
    return dict(
        projected_rows=len(index), first_session=raw_dates[0], last_session=raw_dates[-1],
        raw_observed_rows=len(raw["rows"]), hfq_observed_rows=len(hfq["rows"]),
        raw_excluded_invalid_bars=len(raw["rows"]) - len(raw_rows),
        hfq_excluded_invalid_bars=len(hfq["rows"]) - len(hfq_rows),
        etf_isST_applicable=False,
        observed_raw_isST_values=sorted({row["isST"] for row in raw["rows"]}),
        observed_hfq_isST_values=sorted({row["isST"] for row in hfq["rows"]}),
        same_raw_hfq_sessions=True,
        projection_sha256={path.name: pool.file_hash(path) for path in (close_path, open_path)},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-10-01")
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lease-path", type=Path,
                        default=Path("runtime/data/baostock-session.lock"))
    args = parser.parse_args()
    first, last = date.fromisoformat(args.start), date.fromisoformat(args.end)
    local_now = datetime.now(UTC).astimezone(timezone(timedelta(hours=8)))
    require(first <= last <= local_now.date(), "CLOSED_DATE_RANGE")
    require(last < local_now.date() or local_now.hour >= 15, "END_SESSION_NOT_CLOSED")
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false",
            "LIVE_MUST_REMAIN_FALSE")
    output = args.output.resolve()
    require(not output.exists(), "OUTPUT_MUST_BE_NEW")
    vendor = importlib.import_module("baostock")
    require(getattr(vendor, "__version__", None) in {"0.9.3", "00.9.30"},
            "BAOSTOCK_093_REQUIRED")
    output.mkdir(parents=True)
    started = datetime.now(UTC).isoformat()
    request = dict(code=CODE, fields=pool.FIELDS, start_date=args.start, end_date=args.end,
                   frequency="d")
    pool.write_json(output / "request.json", dict(
        schema_version="qtrade.personal-p4-benchmark-capture.v1", started_at=started,
        start=args.start, end=args.end, code=CODE, sdk_version=vendor.__version__,
        lease_path=str(args.lease_path), live_trading_enabled=False,
        requests={"raw": dict(request, adjustflag="3"), "hfq": dict(request, adjustflag="1")},
    ))
    previous_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(30)
    try:
        captures = {}
        with data_vendor_session(vendor, root=output, lease_path=args.lease_path):
            for name, adjustflag in (("raw", "3"), ("hfq", "1")):
                record = capture(vendor, dict(request, adjustflag=adjustflag), root=output)
                pool.write_json(output / (name + "-capture.json"), record)
                captures[name] = record
        projection = project_captures(captures["raw"], captures["hfq"],
                                      start=args.start, end=args.end, output=output)
        sources = [Path(__file__), Path(__file__).with_name("collect_dynamic_pool.py"),
                   Path(__file__).with_name("extend_dynamic_pool.py")]
        result = dict(
            schema_version="qtrade.personal-p4-benchmark-capture.v1", state="COMPLETED",
            code=CODE, started_at=started, completed_at=datetime.now(UTC).isoformat(),
            sdk_version=vendor.__version__, **projection,
            capture_sha256={name: pool.file_hash(output / (name + "-capture.json"))
                            for name in captures},
            source_sha256={path.name: pool.file_hash(path) for path in sources},
            historical_available_at=None, historical_pit_certified=False,
            historical_use="PREVIOUSLY_OBSERVED_RESEARCH_WITH_ACTUAL_CAPTURE_CLOCK",
            raw_transport_bytes_captured=False, actual_fit_count=0,
            live_trading_enabled=False, broker_orders_enabled=False,
        )
        pool.write_json(output / "result.json", result)
    except Exception as error:
        public_reason = str(error)
        if not public_reason.startswith(("PERSONAL_P4_BENCHMARK_", "DYNAMIC_POOL_")):
            public_reason = "CAPTURE_FAILED"
        pool.write_json(output / "failure.json", dict(
            state="FAILED", error_type=type(error).__name__,
            reason=public_reason,
            failed_at=datetime.now(UTC).isoformat(), live_trading_enabled=False,
        ))
        raise
    finally:
        socket.setdefaulttimeout(previous_timeout)
    print(pool.digest(result), flush=True)


if __name__ == "__main__":
    main()
