"""Count existing next-open H5 label availability, without fitting or scoring."""

from __future__ import annotations

from bisect import bisect_left
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import execution_alignment
from qtrade.research.qlib_core.contract import plain_path, read_json
from qtrade.research.unified_research_data import _pinned

from .contract import digest, mainboard_code
from .data_audit import SCHEMA, canonical_day, source_pins as coverage_source_pins
from .fees import require


def count_symbol(rows: Any, calendar: list[str], segments: dict[str, list[str]], *,
                 ipo_date: str | None) -> tuple[Any, dict[str, Any]]:
    """Future label availability never changes the decision eligibility mask."""
    import numpy as np
    import pandas as pd

    projection = execution_alignment.project_symbol(rows, calendar, 5)
    for name in ("score_eligible", "raw_valid"):
        require(str(rows[name].dtype) == "bool" and rows[name].notna().all(), "H5_AUDIT_FLAGS")
    qualified = (rows["score_eligible"].to_numpy() & rows["candidate"].to_numpy() &
                 rows["adjustment_valid"].to_numpy() & rows["raw_valid"].to_numpy() &
                 (rows["is_st"].to_numpy() == "0") & (rows["tradestatus"].to_numpy() == "1"))
    if ipo_date:
        canonical_day(ipo_date)
        if ipo_date >= calendar[0]:
            qualified &= np.arange(len(calendar)) - bisect_left(calendar, ipo_date) >= 5
    dates = pd.DatetimeIndex(projection.index)
    finite = np.isfinite(projection["label"].to_numpy())
    endpoint = pd.DatetimeIndex(projection["label_endpoint"])
    values = {}
    for name, (start, end) in segments.items():
        in_segment = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        selected = qualified & in_segment
        within = endpoint <= pd.Timestamp(end)
        values[name] = {
            "qualified_decision_rows": int(selected.sum()),
            "finite_h5_labels_before_purge": int((selected & finite).sum()),
            "learning_rows_after_endpoint_purge": int((selected & finite & within).sum()),
            "finite_labels_crossing_segment_end": int((selected & finite & ~within).sum()),
            "missing_entry_or_exit_price_labels": int((selected & ~finite & endpoint.notna()).sum()),
            "endpoint_outside_source_calendar": int((selected & endpoint.isna()).sum()),
        }
        require(values[name]["qualified_decision_rows"] == sum(values[name][k] for k in (
            "learning_rows_after_endpoint_purge", "finite_labels_crossing_segment_end",
            "missing_entry_or_exit_price_labels", "endpoint_outside_source_calendar")), "H5_AUDIT_PARTITION")
    flags = pd.DataFrame({"qualified_decision": qualified, "finite_h5_label": qualified & finite,
                          "missing_endpoint_prices": qualified & ~finite & endpoint.notna(),
                          "outside_calendar": qualified & endpoint.isna()}, index=dates)
    return flags, values


def audit_h5(base_audit_path: Path, expected_sha256: str) -> dict[str, Any]:
    import pandas as pd

    base_audit_path = plain_path(base_audit_path)
    require(file_hash(base_audit_path) == expected_sha256, "H5_AUDIT_BASE_PIN")
    base = read_json(base_audit_path)
    require(base.get("schema_version") == SCHEMA and
            base.get("audit_id") == digest({k:v for k,v in base.items() if k != "audit_id"}) and
            base.get("status") == "RETROSPECTIVE_COVERAGE_MEASURED_NOT_ADMITTED", "H5_AUDIT_BASE_IDENTITY")
    source = Path(__file__).resolve().parents[4]
    require(base["source_sha256"] == coverage_source_pins(), "H5_AUDIT_REUSED_SOURCE_CHANGED")
    root = plain_path(Path(base["dataset_root"]))
    for name, pin in base["snapshot_pins"].items():
        require(file_hash(plain_path(root/name)) == pin, "H5_AUDIT_SNAPSHOT_PIN")
    contract = read_json(root/"contract.json")
    master = read_json(_pinned(root, "master.json", base["physical_files_checked"]))
    members = {row["code"]: row for row in master["rows"]}
    selected = [c for c in contract["instruments"] if mainboard_code(c.replace('.', '').upper()) and
                members[c].get("type") == "1"]
    expected_names = {f"daily/{c}.parquet" for c in selected}
    require(expected_names == {n for n in base["physical_files_checked"] if n.startswith("daily/")} and
            len(selected) == base["mainboard_stock_instruments"], "H5_AUDIT_FULL_PARENT_SCOPE")
    calendar = contract["sessions"]
    require(base["audited_sessions"] == len(calendar) and
            [r["date"] for r in base["daily_counts"]] == calendar, "H5_AUDIT_REQUIRES_FULL_CALENDAR_BASE")
    segments = {row["name"]:[row["start"],row["end"]] for row in contract["segments"]}
    require(set(segments) == {"train", "valid", "test"} and
            all(canonical_day(start) <= canonical_day(end) for start,end in segments.values()) and
            segments["train"][1] < segments["valid"][0] <= segments["valid"][1] < segments["test"][0],
            "H5_AUDIT_SEGMENTS")
    total = None
    counts: dict[str, dict[str, int]] = {name:{} for name in segments}
    for code in selected:
        name = f"daily/{code}.parquet"
        path = plain_path(_pinned(root,name,base["physical_files_checked"]))
        rows = pd.read_parquet(path,columns=["date","instrument","hfq_open","candidate","adjustment_valid",
                                           "score_eligible","raw_valid","is_st","tradestatus"])
        require((rows["instrument"] == code).all(), "H5_AUDIT_INSTRUMENT")
        flags, result = count_symbol(rows, calendar, segments, ipo_date=members[code].get("ipoDate"))
        flags = flags.astype("int64")
        total = flags if total is None else total.add(flags)
        for segment, values in result.items():
            for key,value in values.items():
                counts[segment][key] = counts[segment].get(key,0) + value
        _pinned(root,name,base["physical_files_checked"])
    require(total is not None, "H5_AUDIT_NO_MAINBOARD_STOCKS")
    for name,pin in base["snapshot_pins"].items():
        require(file_hash(root/name) == pin, "H5_AUDIT_SNAPSHOT_CHANGED")
    require(file_hash(base_audit_path) == expected_sha256, "H5_AUDIT_BASE_CHANGED")
    daily = [{"date":str(day.date()), **{k:int(v) for k,v in row.items()}} for day,row in total.iterrows()]
    used_sources = ("src/qtrade/research/personal/label_audit.py", "scripts/audit_personal_h5_labels.py",
                    "src/qtrade/research/qlib_core/execution_alignment.py")
    body = {"schema_version":"qtrade.personal-h5-label-audit.v1", "status":"H5_ENDPOINT_COVERAGE_MEASURED_NOT_ADMITTED",
            "base_audit_sha256":expected_sha256,"base_audit_id":base["audit_id"],
            "request":{"dataset_root":str(root),"theme_evidence_root":None},
            "scope":base["scope"],"mainboard_stock_instruments":len(selected),"audited_sessions":len(calendar),
            "snapshot_pins":base["snapshot_pins"],"segments":segments,"segment_counts":counts,"daily_counts":daily,
            "label":execution_alignment.label_descriptor("hfq_next_open_5session_v1"),
            "source_sha256":{**base["source_sha256"],**{p:file_hash(source/p) for p in used_sources}},
            "historical_pit_certified":False,"personal_economic_admission":False,"research_submission_allowed":False,
            "trained_or_predicted":False,"market_research_run":False,"live_trading_enabled":False,
            "limitations":["ENDPOINT_COUNTS_NOT_CONTINUOUS_HELD_POSITION_VALUATION",
                           "INTERMEDIATE_GAPS_ARE_NOT_FILLED_OR_REQUIRED_BY_EXISTING_LABEL",
                           "LEARNING_MASK_NEVER_CHANGES_DECISION_SCORE_MASK",
                           "EXISTING_VALID_NULL_PORTFOLIO_RESULTS_NOT_REPAIRED_OR_OVERWRITTEN",
                           "ALL_2026_REMAINS_PREVIOUSLY_OBSERVED_HISTORY",
                           "H5_TARGET_CLOCK_AND_DATA_COUNTS_NOT_FIT_MODEL_OR_ECONOMIC_ADMISSION"]}
    return {**body,"audit_id":digest(body)}
