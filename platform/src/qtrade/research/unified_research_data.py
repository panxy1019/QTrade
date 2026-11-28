"""Read-only views of the independently accepted unified daily stock data.

The existing dynamic-pool acceptance and materialization contracts remain the
source of truth. Only selected parquet files are read, after their manifest pins
are checked; no provider, account or execution capability is introduced.
"""

from __future__ import annotations

import json
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from qtrade.api import data_service
from qtrade.research.data_versions import file_hash
from qtrade.research.research_dataset_acceptance import verify_acceptance
from qtrade.research.workflow import digest


def _require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("UNIFIED_RESEARCH_DATA_" + code)


def _json(path: Path) -> dict[str, Any]:
    _require(path.is_file() and not path.is_symlink(), "DOCUMENT_MISSING")
    value = json.loads(path.read_bytes())
    _require(type(value) is dict, "DOCUMENT_INVALID")
    return value


def _pinned(root: Path, name: str, files: dict[str, Any]) -> Path:
    path = root / name
    pin = files.get(name)
    _require(
        isinstance(pin, dict)
        and not any(
            p.is_symlink() for p in (path, *path.parents) if p != root and p.is_relative_to(root)
        )
        and path.is_file()
        and path.resolve().is_relative_to(root)
        and path.stat().st_size == pin.get("bytes")
        and file_hash(path) == pin.get("sha256"),
        "PHYSICAL_FILE_MISMATCH",
    )
    return path


@lru_cache(maxsize=4)
def _manifest(root_text: str, expected_hash: str) -> dict[str, Any]:
    root = Path(root_text)
    path = root / "manifest.json"
    _require(
        not path.is_symlink() and path.is_file() and file_hash(path) == expected_hash,
        "MANIFEST_MISMATCH",
    )
    manifest = _json(path)
    _require(
        manifest.get("schema_version") == "qtrade.dynamic-pool-manifest.v1"
        and isinstance(manifest.get("files"), dict),
        "MANIFEST_INVALID",
    )
    return manifest


def accepted_current(service_root: Path) -> dict[str, Any]:
    """Bind publication, sealed acceptance and the accepted dataset identity."""
    _require(service_root.is_absolute(), "ROOT_NOT_ABSOLUTE")
    root = service_root.resolve(strict=True)
    status = data_service.snapshot(root / "public")
    _require(status["data_state"] == "CURRENT", "CURRENT_UNAVAILABLE")
    current = status["current"]
    day = current["data_end"]
    _require(date.fromisoformat(day).isoformat() == day, "DATE_INVALID")
    dataset = root / "versions" / day
    _require(
        not dataset.is_symlink() and dataset.resolve().parent == root / "versions",
        "DATASET_PATH_INVALID",
    )
    dataset = dataset.resolve(strict=True)
    accepted = verify_acceptance(dataset, current["acceptance_sha256"], current["contract_sha256"])
    manifest = _manifest(str(dataset), current["manifest_sha256"])
    contract = _json(_pinned(dataset, "contract.json", manifest["files"]))
    instruments, sessions = contract.get("instruments"), contract.get("sessions")
    _require(
        accepted.get("state") == "PASSED"
        and accepted.get("formal_experiments_allowed") is True
        and accepted.get("historical_pit_certified") is False
        and current["universe_count"] == 4422
        and type(instruments) is list
        and len(instruments) == len(set(instruments)) == 4422
        and type(sessions) is list
        and sessions
        and sessions[-1] == day
        and accepted.get("instrument_count") == accepted.get("actual_covered_instruments") == 4422
        and accepted.get("last_session") == day
        and contract.get("dataset_id") == accepted.get("dataset_id") == current["version_id"]
        and digest({k: v for k, v in contract.items() if k != "dataset_id"})
        == current["version_id"]
        and manifest.get("dataset_id") == current["version_id"]
        and manifest.get("contract_sha256") == current["contract_sha256"],
        "IDENTITY_MISMATCH",
    )
    counts = accepted["daily_counts"][-1]
    _require(
        counts.get("date") == day
        and all(
            current["daily_counts"].get(public) == counts.get(accepted_key)
            for public, accepted_key in (
                ("candidates", "candidate"),
                ("score_eligible", "score_eligible"),
                ("buy_eligible", "buy_eligible"),
                ("sell_eligible", "sell_eligible"),
            )
        )
        and data_service._session_quality(accepted.get("current_session_quality"), 4422, day)
        == current["current_session_quality"],
        "QUALITY_BINDING_MISMATCH",
    )
    return {
        "root": dataset,
        "current": current,
        "accepted": accepted,
        "contract": contract,
        "manifest": manifest,
        "status": status,
    }


def summary(data: dict[str, Any]) -> dict[str, Any]:
    current = data["current"]
    return {
        "version_id": current["version_id"],
        "data_end": current["data_end"],
        "universe_count": current["universe_count"],
        "qualification": "CURRENT",
        "historical_pit_certified": False,
        "daily_counts": current["daily_counts"],
        "benchmark": {"instrument": "SH510300", "separate_from_stock_count": True},
    }


def quality(data: dict[str, Any]) -> dict[str, Any]:
    accepted, current = data["accepted"], data["current"]
    counts = accepted["daily_counts"][-1]
    _require(counts.get("date") == current["data_end"], "QUALITY_DATE_MISMATCH")
    return {
        "data_end": current["data_end"],
        "state": accepted["state"],
        "historical_pit_certified": False,
        "daily_counts": counts,
        "current_session_quality": current["current_session_quality"],
    }


def _master(data: dict[str, Any]) -> list[dict[str, Any]]:
    value = _json(_pinned(data["root"], "master.json", data["manifest"]["files"]))
    rows = value.get("rows")
    _require(type(rows) is list and all(type(row) is dict for row in rows), "MASTER_INVALID")
    by_code = {row.get("code"): row for row in rows}
    members = data["contract"]["instruments"]
    _require(
        len(by_code) == len(rows) and all(code in by_code for code in members), "MASTER_MEMBERS"
    )
    return [by_code[code] for code in members]


def _code(instrument: str) -> str:
    normalized = instrument.strip().lower().replace(".", "")
    _require(re.fullmatch(r"(?:sh|sz)\d{6}", normalized) is not None, "INSTRUMENT_INVALID")
    return normalized[:2] + "." + normalized[2:]


def _daily(data: dict[str, Any], code: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    _require(code in data["contract"]["instruments"], "INSTRUMENT_OUTSIDE_UNIVERSE")
    path = _pinned(data["root"], "daily/" + code + ".parquet", data["manifest"]["files"])
    rows = pq.read_table(path).to_pylist()
    _require(
        [r.get("date") for r in rows] == data["contract"]["sessions"]
        and all(r.get("instrument") == code for r in rows),
        "DAILY_IDENTITY_MISMATCH",
    )
    return rows


def _projection(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "date",
        "candidate",
        "list_state",
        "tradestatus",
        "is_st",
        "raw_valid",
        "adjustment_valid",
        "feature_valid",
        "score_eligible",
        "train_eligible",
        "buy_eligible",
        "sell_eligible",
        "limit_up",
        "limit_down",
        "limit_rule",
        "t_plus_one",
        "sell_requires_previous_session_position",
        "exclusion_reasons",
    )
    return {key: row[key] for key in keys}


def securities(data: dict[str, Any], query: str, offset: int, limit: int) -> dict[str, Any]:
    needle = query.strip().lower().replace(".", "")
    matches = [
        r
        for r in _master(data)
        if needle in str(r["code"]).replace(".", "").lower()
        or needle in str(r.get("code_name", "")).lower()
    ]
    items = []
    for item in matches[offset : offset + limit]:
        code = item["code"]
        row = _daily(data, code)[-1]
        items.append(
            {
                "instrument": code.replace(".", "").upper(),
                "name": item.get("code_name") or None,
                "ipo_date": item.get("ipoDate") or None,
                "delist_date": item.get("outDate") or None,
                **_projection(row),
            }
        )
    return {
        "items": items,
        "total": len(matches),
        "offset": offset,
        "limit": limit,
        "data_end": data["current"]["data_end"],
    }


def bars(
    data: dict[str, Any],
    instrument: str,
    adjust: str,
    start: str | None,
    end: str | None,
    limit: int,
) -> dict[str, Any]:
    code = _code(instrument)
    _require(adjust in {"raw", "hfq"}, "ADJUST_INVALID")
    for day in (start, end):
        if day is not None:
            try:
                valid = date.fromisoformat(day).isoformat() == day
            except ValueError:
                valid = False
            _require(valid, "DATE_INVALID")
    _require(start is None or end is None or start <= end, "DATE_RANGE_INVALID")
    rows = [
        r
        for r in _daily(data, code)
        if (start is None or r["date"] >= start) and (end is None or r["date"] <= end)
    ][-limit:]
    prefix = "" if adjust == "raw" else "hfq_"
    items = [
        {
            **_projection(row),
            **{key: row[prefix + key] for key in ("open", "high", "low", "close")},
            "volume": row["volume"],
            "amount": row["amount"],
        }
        for row in rows
    ]
    return {
        "instrument": code.replace(".", "").upper(),
        "adjust": adjust,
        "data_end": data["current"]["data_end"],
        "items": items,
    }
