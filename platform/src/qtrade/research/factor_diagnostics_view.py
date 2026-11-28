"""Bounded display of an explicitly pinned frozen lowvol report.

Source/gap audit: vn.py has no reader for these factor-long evidence contracts.
The original evaluator and archive verifier remain the offline authorities;
this reader checks only the small exported report and operator pins. No archive
discovery, database, Book, fit, execution or new archive/PIT certification occurs.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, cast

from qtrade.monitoring.data_freshness import AUTHORITY, signed

SCHEMA = "qtrade.factor-diagnostics-view.v1"
REPORT_SCHEMA = "qtrade.lowvol-diagnostics-report.v1"
INDEX_SCHEMA = "qtrade.factor-diagnostics-index.v1"
REPORT_LIMIT = 256 * 1024
PIN_FIELDS = ("specification_sha256", "manifest_file_sha256", "aggregate_file_sha256")
ALIASES = {0: "momentum20", 1: "reversal5", 2: "lowvol20", 3: "multifactor_equal_rank"}
LIMITATIONS = [
    "POSTHOC_COMPLETE795_SURVIVORSHIP_AND_FUTURE_AVAILABILITY_BIAS",
    "OBSERVED_HISTORICAL_TEST_NOT_UNSEEN",
    "CLOSE_LABEL_GROUP_SPREAD_IS_NOT_EXECUTABLE_NET_RETURN",
    "FIXED_BLOCKS_FROM_ALL678_START_NOT_ALIGNED_TO_SPLITS_OR_MARKET_REGIMES",
    "REPORT_PIN_CHECK_IS_NOT_NEW_FULL_ARCHIVE_OR_PIT_CERTIFICATION",
]
SEGMENTS = {
    "train": ("2024-01-02", "2024-12-31", 242),
    "valid": ("2025-01-02", "2025-12-31", 243),
    "test": ("2026-01-05", "2026-10-23", 193),
}


def require(condition: bool) -> None:
    if not condition:
        raise ValueError("FACTOR_DIAGNOSTICS_INVALID_EVIDENCE")


def _keys(value: Any, fields: tuple[str, ...] | list[str]) -> None:
    require(type(value) is dict and set(value) == set(fields))


def _hash(value: Any) -> bool:
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _integer(value: Any, maximum: int = 1_000_000) -> bool:
    return type(value) is int and 0 <= value <= maximum


def _number(value: Any, lower: Decimal | None = None, upper: Decimal | None = None) -> None:
    require(type(value) is str and len(value) <= 100)
    try:
        parsed = Decimal(value)
        require(parsed.is_finite() and (lower is None or parsed >= lower)
                and (upper is None or parsed <= upper))
    except InvalidOperation:
        raise ValueError("FACTOR_DIAGNOSTICS_INVALID_EVIDENCE") from None


def _optional_number(value: Any, lower: int | None = None, upper: int | None = None) -> None:
    if value is not None:
        _number(value, Decimal(lower) if lower is not None else None,
                Decimal(upper) if upper is not None else None)


def _day(value: Any) -> None:
    require(type(value) is str and len(value) == 10
            and date.fromisoformat(value).isoformat() == value)


def _pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
    require(len({key for key, _ in values}) == len(values))
    return dict(values)


def read_pinned(path: Path, identity: str, limit: int) -> dict[str, Any]:
    """No unbounded read or path/symlink substitution; compare the exact read bytes."""
    require(_hash(identity) and path.is_absolute())
    require(not any(part.is_symlink() for part in (path, *path.parents)))
    require(path.is_file() and path.stat().st_size <= limit)
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    require(len(raw) <= limit and hashlib.sha256(raw).hexdigest() == identity)
    value = json.loads(raw, object_pairs_hook=_pairs,
                       parse_constant=lambda _: require(False))
    require(type(value) is dict)
    return cast(dict[str, Any], value)


def _series(value: Any, maximum: int) -> None:
    _keys(value, ["valid_days", "mean", "sample_std_ddof1", "ir", "ir_reason",
                  "positive_fraction"])
    require(_integer(value["valid_days"], maximum))
    for name in ("mean", "sample_std_ddof1", "ir", "positive_fraction"):
        _optional_number(value[name], 0 if name in {"sample_std_ddof1", "positive_fraction"}
                         else None, 1 if name == "positive_fraction" else None)
    require(value["ir_reason"] in {None, "INSUFFICIENT_DAYS", "ZERO_SAMPLE_STANDARD_DEVIATION"})
    require((value["mean"] is None) == (value["valid_days"] == 0))
    require((value["ir"] is None) == (value["ir_reason"] is not None))
    _optional_number(value["mean"], -1, 1)


def _summary(value: Any, days: int) -> None:
    _keys(value, ["requested_days", "ic", "rank_ic", "mean_group_spread",
                  "mean_top_group_turnover", "valid_pairs", "candidate_pairs"])
    require(type(value["requested_days"]) is int and value["requested_days"] == days)
    require(_integer(value["candidate_pairs"], days * 795)
            and _integer(value["valid_pairs"], value["candidate_pairs"]))
    for key in ("ic", "rank_ic"):
        _series(value[key], days)
    _optional_number(value["mean_group_spread"])
    _optional_number(value["mean_top_group_turnover"], 0, 1)


def validate_report(value: dict[str, Any], pins: dict[str, str]) -> dict[str, Any]:
    """Validate this one frozen study; unknown/missing fields cannot become zero."""
    _keys(pins, PIN_FIELDS)
    require(all(_hash(item) for item in pins.values()))
    _keys(value, ["schema_version", "source", "data_version_id", "instrument_count",
                  "session_count", "factor_alias", "global_summary", "segments",
                  "stability_blocks", "correlations", "groups", "limitations"])
    require(value["schema_version"] == REPORT_SCHEMA and value["factor_alias"] == "lowvol20")
    _keys(value["source"], [*PIN_FIELDS, "extraction_file_sha256", "verification"])
    require(all(value["source"][key] == pins[key] for key in PIN_FIELDS))
    require(_hash(value["source"]["extraction_file_sha256"]))
    require(value["source"]["verification"] in {
        "PINNED_PRIOR_EXTRACTION", "OFFLINE_FULL_ARCHIVE_VERIFIED",
    })
    require(_hash(value["data_version_id"]) and type(value["instrument_count"]) is int
            and value["instrument_count"] == 795 and type(value["session_count"]) is int
            and value["session_count"] == 678 and value["limitations"] == LIMITATIONS)
    _summary(value["global_summary"], 678)
    require(type(value["segments"]) is list and len(value["segments"]) == 3)
    for row, (name, (start, end, days)) in zip(value["segments"], SEGMENTS.items(), strict=True):
        _keys(row, ["name", "start", "end", "summary"])
        require((row["name"], row["start"], row["end"]) == (name, start, end))
        _summary(row["summary"], days)
    blocks = value["stability_blocks"]
    require(type(blocks) is list and len(blocks) == 68)
    previous = ""
    for index, row in enumerate(blocks):
        _keys(row, ["start", "end", *value["global_summary"]])
        _day(row["start"])
        _day(row["end"])
        require(previous < row["start"] <= row["end"])
        previous = row["end"]
        _summary({key: item for key, item in row.items() if key not in {"start", "end"}},
                 8 if index == 67 else 10)
    require(blocks[0]["start"] == "2024-01-02" and blocks[-1]["end"] == "2026-10-23")
    require(type(value["correlations"]) is list and len(value["correlations"]) == 3)
    for row, alias in zip(value["correlations"], (ALIASES[i] for i in (0, 1, 3)), strict=True):
        _keys(row, ["other_factor_alias", "pearson", "spearman"])
        require(row["other_factor_alias"] == alias)
        _series(row["pearson"], 678)
        _series(row["spearman"], 678)
    groups = value["groups"]
    if groups is None:
        require(value["source"]["verification"] == "PINNED_PRIOR_EXTRACTION")
    else:
        require(value["source"]["verification"] == "OFFLINE_FULL_ARCHIVE_VERIFIED")
        require(type(groups) is list and len(groups) == 15)
        for index, row in enumerate(groups):
            _keys(row, ["segment", "group", "valid_days", "sample_count", "mean_daily_label",
                        "median_sample_label", "p05_sample_label", "p95_sample_label",
                        "max_abs_sample"])
            name = list(SEGMENTS)[index // 5]
            require(row["segment"] == name and type(row["group"]) is int
                    and row["group"] == index % 5 + 1
                    and _integer(row["valid_days"], SEGMENTS[name][2])
                    and _integer(row["sample_count"], 795 * row["valid_days"]))
            require((row["sample_count"] == 0) == (row["valid_days"] == 0))
            for field in ("mean_daily_label", "median_sample_label", "p05_sample_label",
                          "p95_sample_label"):
                _optional_number(row[field])
                require((row[field] is None) == (row["sample_count"] == 0))
            sample = row["max_abs_sample"]
            if row["sample_count"]:
                _keys(sample, ["session", "instrument", "raw_label"])
                _day(sample["session"])
                require(SEGMENTS[name][0] <= sample["session"] <= SEGMENTS[name][1]
                        and type(sample["instrument"]) is str
                        and re.fullmatch(r"(?:SH|SZ)\d{6}", sample["instrument"]) is not None)
                _number(sample["raw_label"])
                require(Decimal(row["p05_sample_label"]) <= Decimal(row["median_sample_label"])
                        <= Decimal(row["p95_sample_label"]))
            else:
                require(sample is None)
        for segment in value["segments"]:
            rows = [row for row in groups if row["segment"] == segment["name"]]
            require(sum(row["sample_count"] for row in rows)
                    == segment["summary"]["valid_pairs"]
                    and len({row["valid_days"] for row in rows}) == 1)
    return value


def read_view(index_path: Path | None, index_sha256: str | None) -> dict[str, Any]:
    """Current read status over dated frozen research; no process/account action."""
    state, report = "NOT_CONFIGURED", None
    if index_path is not None or index_sha256 is not None:
        try:
            if index_path is None or index_sha256 is None:
                raise ValueError("FACTOR_DIAGNOSTICS_INVALID_CONFIGURATION")
            index = read_pinned(index_path, index_sha256, 8192)
            _keys(index, ["schema_version", "report_path", "report_sha256", "source_pins"])
            require(index["schema_version"] == INDEX_SCHEMA
                    and type(index["report_path"]) is str and len(index["report_path"]) <= 4096)
            frozen = read_pinned(Path(index["report_path"]), index["report_sha256"], REPORT_LIMIT)
            report = validate_report(frozen, index["source_pins"])
            state = "REPORTED"
        except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
            state, report = "EVIDENCE_UNAVAILABLE", None
    return signed({**AUTHORITY, "schema_version": SCHEMA,
                   "observed_at": datetime.now(UTC).isoformat(), "state": state,
                   "report": report, "full_archive_reverified_in_this_read": False,
                   "portfolio_execution_turnover": None,
                   "portfolio_execution_turnover_reason": "NO_PINNED_PORTFOLIO_REPORT"})
