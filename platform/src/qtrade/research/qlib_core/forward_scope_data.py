"""Independent five-stock, forward-only signal data; never full-market admission.

Reuse audit: accepted source pins and selected physical history are retained;
dynamic_pool owns raw/HFQ validation and daily qualification, and the original
Provider normalization owns the anchor. No old acceptance/READY/head is written.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar
from qtrade.research import combinatorial_data
from qtrade.research import dynamic_pool as pool
from qtrade.research import unified_daily_data as daily
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_constraints import _pilot
from qtrade.research.qlib_core.contract import inventory, plain_path, read_json, write_once
from qtrade.research.research_dataset_acceptance import verify_acceptance
from qtrade.research.workflow import digest

SCHEMA = "qtrade.qlib-core-forward-scope-data.v1"
SOURCE_KIND = "qlib-core-forward-scope-only-v1"
SOURCES = (
    "src/qtrade/research/qlib_core/forward_scope_data.py",
    "scripts/collect_qlib_core_forward_signal.py",
    "scripts/collect_qlib_core_forward_status.py",
    "scripts/collect_dynamic_pool.py",
    "scripts/collect_pit_evidence.py",
    "scripts/extend_dynamic_pool.py",
    "src/qtrade/research/dynamic_pool.py",
    "src/qtrade/research/unified_daily_data.py",
    "src/qtrade/research/research_dataset_acceptance.py",
    "src/qtrade/research/combinatorial_data.py",
    "src/qtrade/research/qlib_core/contract.py",
    "src/qtrade/research/data_versions.py",
    "src/qtrade/research/workflow.py",
    "src/qtrade/monitoring/data_freshness.py",
    "src/qtrade/research/forward_constraints.py",
    "src/qtrade/market_data/akshare.py",
)
PIN_KEYS = ("dataset_id", "contract_sha256", "manifest_sha256", "acceptance_sha256")
FORWARD_COLUMNS = (
    "date",
    "instrument",
    "candidate",
    "list_state",
    "tradestatus",
    "is_st",
    "raw_valid",
    "adjustment_valid",
    "feature_valid",
    "score_eligible",
    "valuation_eligible",
    "buy_eligible",
    "sell_eligible",
    "exclusion_reasons",
    "factor",
    "limit_up",
    "limit_down",
    "limit_rule",
    "t_plus_one",
    "sell_requires_previous_session_position",
    "execution_admitted",
    "source_observed_at",
    "historical_available_at",
    "historical_pit_certified",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "hfq_open",
    "hfq_high",
    "hfq_low",
    "hfq_close",
)
LIMITATIONS = [
    "FIVE_PREDECLARED_STOCK_SIGNAL_INPUTS_ONLY_NOT_FULL_MARKET_OR_FORMAL_RESEARCH_ACCEPTANCE",
    "OBSERVED_BACKFILL_KNOWN_AT_CAPTURE_NOT_HISTORICAL_PIT_OR_FIRST_PUBLICATION",
    "VENDOR_HFQ_NOT_INDEPENDENT_CORPORATE_ACTION_CERTIFICATION_NO_REVISION_ALIGNMENT",
    "FULL_ORIGINAL_HISTORY_ANCHOR_PRESERVED_NO_MODEL_OR_PROCESSOR_FIT_NO_NEW_LABEL_USE",
    "SOURCE_COMPLETENESS_IS_NOT_PRICE_VALIDITY_ALL_EXCLUSIONS_RETAINED_NO_FILL",
    "NEXT_SESSION_RAW_STATUS_ACTION_LIMIT_AND_PREVIOUS_VOLUME_GATES_STILL_REQUIRED",
    "NO_READY_NO_CURRENT_NO_OWNER_NO_ACCOUNT_OR_LIVE_AUTHORITY",
]


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError("QLIB_CORE_SCOPE_DATA_" + reason)


def _clock() -> datetime:
    return datetime.now(UTC)


def source_pins() -> dict[str, str]:
    repository = Path(__file__).resolve().parents[4]
    return {name: file_hash(repository / name) for name in SOURCES}


def _scope(scope: list[str]) -> None:
    _pilot(scope)
    require(len(scope) == 5 and scope == sorted(scope), "EXACT_FIVE_SORTED_MAIN_BOARD_SCOPE")


def _instant(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo is not None and stamp.utcoffset() is not None, "AWARE_SOURCE_CLOCK")
    return stamp


def _checked(root: Path, name: str, pin: dict[str, Any]) -> Path:
    path = plain_path(root / name)
    require(
        path.is_relative_to(root) and path.is_file() and path.stat().st_nlink == 1,
        "PHYSICAL_SOURCE_PATH",
    )
    require(daily.pin(path) == pin, "PHYSICAL_SOURCE_PIN_CHANGED")
    return path


def _training_pins(root: Path) -> dict[str, str]:
    contract = read_json(root / "contract.json")
    return {
        "dataset_id": contract["dataset_id"],
        "contract_sha256": file_hash(root / "contract.json"),
        "manifest_sha256": file_hash(root / "manifest.json"),
        "acceptance_sha256": file_hash(root / "quality-acceptance.json"),
    }


def _clocks(record: dict[str, Any], now: datetime) -> dict[str, Any]:
    start, observed, available = (
        _instant(record[key]) for key in ("query_started_at", "observed_at", "system_available_at")
    )
    require(start <= observed <= available <= now, "SOURCE_CLOCK_ORDER")
    require(
        record.get("historical_available_at") is None
        and record.get("historical_pit_certified") is False,
        "NO_INVENTED_HISTORICAL_PIT",
    )
    return {
        "query_started_at": start.isoformat(),
        "observed_at": observed.isoformat(),
        "system_available_at": available.isoformat(),
        "historical_available_at": None,
    }


def _recent(calendar: Calendar, end: str) -> list[str]:
    day = date.fromisoformat(end)
    require(calendar.is_open(day), "SIGNAL_IS_REAL_SESSION")
    days = [day]
    for _ in range(60):
        days.append(calendar.previous(days[-1] - timedelta(days=1)))
    return [str(day) for day in reversed(days)]


def prepare_inputs(
    *,
    root: Path,
    base_root: Path,
    scope: list[str],
    metadata_refs: dict[str, dict[str, Any]],
    calendar: Calendar,
    now: datetime,
    source_revision: str,
) -> dict[str, Any]:
    """Copy only pinned original bytes before the caller may spend any SDK call."""
    _scope(scope)
    root, base_root = plain_path(root), plain_path(base_root)
    require(
        {path.name for path in root.iterdir()}
        <= {"sdk.json", "session-attempts", "metadata-captures"},
        "NEW_OUTPUT_WITH_ONLY_CURRENT_SESSION_CAPTURES_REQUIRED",
    )
    require(now.tzinfo is not None, "AWARE_SOURCE_CLOCK")
    day = now.astimezone(SHANGHAI).date()
    require(
        calendar.is_open(day) and now >= datetime.combine(day, time(16, 30), SHANGHAI),
        "ACTUAL_TODAY_COMPLETED_SESSION",
    )
    base = pool.load_general_dataset(base_root, verify_files=False)
    proof = verify_acceptance(base_root)
    require(
        base["quality"]["large_run_allowed"] is True
        and proof["state"] == "PASSED"
        and proof["formal_experiments_allowed"] is True
        and proof["actual_covered_instruments"]
        == proof["instrument_count"]
        == len(base["instruments"])
        and len(base["instruments"]) >= 4000,
        "ORIGINAL_ACCEPTED_TRAINING_BASE",
    )
    require(base["sessions"][-1] < str(day), "NO_HISTORICAL_OR_BASE_DAY_REPLAY")
    require(_instant(proof["observed_at"]) <= now, "BASE_ACCEPTANCE_NOT_YET_KNOWN")
    vendors = [code[:2].lower() + "." + code[2:] for code in scope]
    require(
        set(vendors) <= set(base["instruments"]) and set(metadata_refs) == set(scope),
        "EXACT_SCOPE_AND_METADATA",
    )
    fresh_days = _recent(calendar, str(day))
    require(fresh_days[0] <= base["sessions"][-1], "ORIGINAL_BASE_TOO_OLD_FOR_OVERLAP")
    new_days, cursor = [], date.fromisoformat(base["sessions"][-1]) + timedelta(days=1)
    while cursor <= day:
        if calendar.is_open(cursor):
            new_days.append(str(cursor))
        cursor += timedelta(days=1)
    require(set(new_days) <= set(fresh_days), "UNOBSERVED_EXTENSION_GAP")
    manifest = read_json(base_root / "manifest.json")
    master = read_json(_checked(base_root, "master.json", manifest["files"]["master.json"]))
    securities = {row["code"]: row for row in master["rows"]}
    names = {"contract.json", "manifest.json", "quality-acceptance.json", "master.json"}
    for vendor in vendors:
        for kind in ("raw", "hfq"):
            name = f"raw/{vendor}/{kind}.json"
            record = read_json(_checked(base_root, name, manifest["files"][name]))
            pool.verify_fragments(base_root, record)
            names.add(name)
            names.update(fragment["path"] for fragment in record["fragments"])
        names.add(f"daily/{vendor}.parquet")
    base_files = {}
    for name in sorted(names):
        pin = daily.pin(base_root / name)
        if name in manifest["files"]:
            require(pin == manifest["files"][name], "ORIGINAL_BASE_PIN_CHANGED")
        daily.copy_exact(base_root / name, root / "base" / name, pin)
        base_files[name] = pin
    metadata = {}
    for code, vendor in zip(scope, vendors, strict=True):
        ref = metadata_refs[code]
        source = plain_path(Path(ref["path"]))
        require(
            daily.pin(source) == {"bytes": ref["bytes"], "sha256": ref["sha256"]},
            "CURRENT_METADATA_PHYSICAL_PIN",
        )
        record = read_json(source)
        _clocks(record, now)
        daily._observed_reference(record)
        require(
            record.get("source") == "BaoStock query_stock_basic"
            and record.get("request") == {"code": vendor}
            and len(record.get("rows", [])) == 1
            and _instant(record["observed_at"]).astimezone(SHANGHAI).date() == day,
            "ACTUAL_SAME_DAY_EXACT_METADATA",
        )
        security = record["rows"][0]
        require(
            security.get("code") == vendor
            and security.get("type") == "1"
            and security.get("ipoDate") == securities[vendor].get("ipoDate")
            and (not security.get("outDate") or security["outDate"] > base["sessions"][-1]),
            "METADATA_IDENTITY_OR_HISTORICAL_LIFECYCLE_REVISION",
        )
        name = f"metadata/{vendor}.json"
        daily.copy_exact(source, root / name, daily.pin(source))
        metadata[code] = {"path": name, **daily.pin(root / name), "original_path": str(source)}
    plan = {
        **AUTHORITY,
        "schema_version": SCHEMA,
        "source_kind": SOURCE_KIND,
        "scope": list(scope),
        "instruments": vendors,
        "signal_session": str(day),
        "sessions": base["sessions"] + new_days,
        "recent_sessions": fresh_days,
        "new_sessions": new_days,
        "started_at": now.isoformat(),
        "training_data": _training_pins(base_root),
        "original_base_root": str(base_root),
        "base_end": base["sessions"][-1],
        "base_files": base_files,
        "metadata": metadata,
        "calendar_sha256": digest(calendar.document),
        "calendar": calendar.document,
        "source_revision": source_revision,
        "sources": source_pins(),
        "logical_history_query_limit": 10,
        "automatic_retry": False,
        "label_columns_materialized": False,
        "price_policy": "FULL_ORIGINAL_HISTORY_ANCHOR_EXACT_OVERLAP_APPEND_ONLY",
        "volume_units": "RAW_SHARES",
        "amount_units": "CNY",
        "formal_experiments_allowed": False,
        "execution_admitted": False,
        "limitations": LIMITATIONS,
    }
    write_once(root / "request.json", plan)
    return plan


def _replay(
    root: Path, plan: dict[str, Any], now: datetime, *, write_daily: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate every source and reconstruct daily masks without a label read."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    contract = read_json(root / "base/contract.json")
    original_securities = {row["code"]: row for row in read_json(root / "base/master.json")["rows"]}
    require(_training_pins(root / "base") == plan["training_data"], "TRAINING_BASE_CHANGED")
    for name, pin in plan["base_files"].items():
        _checked(root / "base", name, pin)
    proof = verify_acceptance(root / "base")
    require(
        proof["state"] == "PASSED" and proof["formal_experiments_allowed"] is True,
        "ORIGINAL_TRAINING_ACCEPTANCE",
    )
    additional, cursor = [], date.fromisoformat(contract["end"]) + timedelta(days=1)
    observed_calendar = Calendar(plan["calendar"])
    while cursor <= date.fromisoformat(plan["signal_session"]):
        if observed_calendar.is_open(cursor):
            additional.append(str(cursor))
        cursor += timedelta(days=1)
    require(
        plan["sessions"] == contract["sessions"] + additional
        and plan["new_sessions"] == additional
        and plan["base_end"] == contract["end"]
        and bool(additional)
        and set(additional) <= set(plan["recent_sessions"]),
        "EXACT_ORIGINAL_AND_NEW_SESSION_GRID",
    )
    sdk, collection = read_json(root / "sdk.json"), read_json(root / "collection.json")
    require(
        sdk.get("version") == "0.9.3"
        and bool(sdk.get("files"))
        and all(file_hash(plain_path(Path(name))) == pin for name, pin in sdk["files"].items()),
        "CAPTURE_SDK_SOURCE_IDENTITY",
    )
    require(
        collection.get("history_calls_attempted") == 10
        and collection.get("metadata_calls_attempted") in {0, 5}
        and collection.get("login_session_count") == 1
        and collection.get("pagination") == collection.get("retry") == 0
        and collection.get("lease_before") == collection.get("lease_after")
        and _instant(collection["finished_at"]) <= now,
        "FINITE_CAPTURE_CLOCK_AND_LEASE",
    )
    require(
        plan["recent_sessions"] == _recent(Calendar(plan["calendar"]), plan["signal_session"]),
        "EXACT_RECENT_61_CALENDAR",
    )
    close = datetime.combine(date.fromisoformat(plan["signal_session"]), time(15), SHANGHAI)
    clocks, audit = {}, {}
    for code, vendor in zip(plan["scope"], plan["instruments"], strict=True):
        metadata_ref = plan["metadata"][code]
        metadata_path = _checked(
            root, metadata_ref["path"], {key: metadata_ref[key] for key in ("bytes", "sha256")}
        )
        metadata = read_json(metadata_path)
        daily._observed_reference(metadata)
        require(
            metadata.get("source") == "BaoStock query_stock_basic"
            and metadata.get("request") == {"code": vendor}
            and len(metadata.get("rows", [])) == 1
            and metadata["rows"][0].get("code") == vendor
            and metadata["rows"][0].get("type") == "1"
            and _instant(metadata["observed_at"]).astimezone(SHANGHAI).date().isoformat()
            == plan["signal_session"],
            "EXACT_CURRENT_METADATA_REPLAY",
        )
        clocks[metadata_ref["path"]] = {
            **_clocks(metadata, now),
            "sha256": file_hash(metadata_path),
        }
        security = metadata["rows"][0]
        require(
            security.get("ipoDate") == original_securities[vendor].get("ipoDate")
            and (not security.get("outDate") or security["outDate"] > plan["base_end"])
            and security.get("status") in {"0", "1"}
            and (security["status"] == "1" or bool(security.get("outDate"))),
            "CURRENT_METADATA_LIFECYCLE_REVISION_OR_UNKNOWN",
        )
        pairs, overlap_checks = {}, {}
        for kind, flag in (("raw", "3"), ("hfq", "1")):
            old_name, new_name = f"base/raw/{vendor}/{kind}.json", f"fresh/{vendor}/{kind}.json"
            original, fresh = read_json(root / old_name), read_json(root / new_name)
            pool.verify_fragments(root / "base", original)
            old_rows = pool._source_rows(
                original, code=vendor, start=contract["start"], end=contract["end"], adjustflag=flag
            )
            new_rows = pool._source_rows(
                fresh,
                code=vendor,
                start=plan["recent_sessions"][0],
                end=plan["signal_session"],
                adjustflag=flag,
            )
            clock = _clocks(fresh, now)
            require(
                close <= _instant(clock["query_started_at"])
                and _instant(plan["started_at"]) <= _instant(clock["query_started_at"])
                and fresh.get("fields") == pool.FIELDS.split(",")
                and fresh.get("raw_transport_bytes_captured") is False
                and type(fresh.get("sdk_terminal_page_rows")) is int
                and 0 <= fresh["sdk_terminal_page_rows"] < fresh.get("sdk_page_size", 0)
                and list(new_rows) == plan["recent_sessions"],
                "ACTUAL_COMPLETE_SOURCE_CAPTURE",
            )
            partial = fresh.get("decoded_partial_row_values", [])
            require(
                len(partial) == len(fresh["rows"]) == fresh["sdk_terminal_page_rows"]
                and all(
                    isinstance(row, list) and len(row) == len(fresh["fields"]) for row in partial
                )
                and [dict(zip(fresh["fields"], row, strict=True)) for row in partial]
                == fresh["rows"],
                "ACTUAL_COMPLETE_SOURCE_CAPTURE_ROW_VALUES",
            )
            if kind == "raw":
                for day, row in new_rows.items():
                    if day > plan["base_end"] and pool.valid_bar(row):
                        average = float(row["amount"]) / float(row["volume"])
                        require(
                            float(row["low"]) - 0.02 <= average <= float(row["high"]) + 0.02,
                            "RAW_AMOUNT_VOLUME_UNITS_UNCERTAIN",
                        )
            clocks[new_name] = {**clock, "sha256": file_hash(root / new_name)}
            before = [row for day, row in old_rows.items() if day >= plan["recent_sessions"][0]]
            after = [row for day, row in new_rows.items() if day <= plan["base_end"]]
            require(before == after, "RAW_OR_HFQ_OVERLAP_REVISED_OR_MISSING")
            overlap_checks[kind] = {"rows": len(before), "sha256": digest(before), "exact": True}
            # Adapter for the reused pure builder, NOT a claimed full-history
            # network response. Both actual requests remain separate pinned files.
            pairs[kind] = {
                **fresh,
                "source": "PURE_REPLAY_ADAPTER_NOT_VENDOR_RESPONSE",
                "request": {**fresh["request"], "start_date": contract["start"]},
                "rows": list(old_rows.values())
                + [row for day, row in new_rows.items() if day > plan["base_end"]],
            }
        builder = {**contract, "end": plan["signal_session"], "sessions": plan["sessions"]}
        derived = pool.build_daily(builder, security, pairs["raw"], pairs["hfq"])
        previous = pd.read_parquet(
            root / f"base/daily/{vendor}.parquet", columns=list(FORWARD_COLUMNS)
        )
        require(previous["date"].tolist() == contract["sessions"], "ORIGINAL_HISTORY_GRID")
        added = pd.DataFrame(
            [row for row in derived if row["date"] > plan["base_end"]],
            columns=list(FORWARD_COLUMNS),
        )
        frame = pd.concat([previous, added], ignore_index=True)
        require(frame["date"].tolist() == plan["sessions"], "APPENDED_OBSERVED_SESSION_GRID")
        old_quotes = combinatorial_data.normalize_quotes(previous, contract["sessions"])
        new_quotes = combinatorial_data.normalize_quotes(frame, plan["sessions"])
        require(
            np.array_equal(
                old_quotes.to_numpy(), new_quotes.iloc[: len(previous)].to_numpy(), equal_nan=True
            ),
            "ORIGINAL_NORMALIZED_HISTORY_OR_ANCHOR_CHANGED",
        )
        valid = previous["adjustment_valid"] & previous["hfq_close"].gt(0)
        anchor = previous.loc[valid, ["date", "hfq_close"]].iloc[0]
        destination = root / f"daily/{vendor}.parquet"
        table = pa.Table.from_pandas(
            frame,
            schema=pa.schema([pool.parquet_schema().field(name) for name in FORWARD_COLUMNS]),
            preserve_index=False,
        ).replace_schema_metadata(None)
        if write_daily:
            destination.parent.mkdir(exist_ok=True)
            require(not destination.exists(), "CREATE_ONLY_DAILY")
            pq.write_table(table, destination, compression="zstd")
        else:
            require(
                pq.read_table(destination).equals(table, check_metadata=False),
                "DAILY_SCHEMA_OR_EXACT_REPLAY_VALUES_CHANGED",
            )
        today = frame.iloc[-1]
        audit[code] = {
            "overlap": overlap_checks,
            "anchor_session": anchor["date"],
            "anchor_hfq_close": float(anchor["hfq_close"]),
            "old_normalized_history_exact": True,
            "score_eligible": bool(today["score_eligible"]),
            "exclusion_reasons": list(today["exclusion_reasons"]),
            "history_rows": len(frame),
            "label_columns_read_or_written": False,
        }
    return clocks, audit


def seal_source(root: Path, *, now: datetime) -> dict[str, Any]:
    root = plain_path(root)
    plan = read_json(root / "request.json")
    _scope(plan["scope"])
    require(plan["sources"] == source_pins(), "IMPLEMENTATION_CHANGED")
    clocks, audit = _replay(root, plan, now, write_daily=True)
    collection = read_json(root / "collection.json")
    require(
        collection["history_calls_attempted"] == 10
        and collection["metadata_calls_attempted"] in {0, 5}
        and collection["login_session_count"] == 1
        and collection["pagination"] == collection["retry"] == 0,
        "FINITE_SINGLE_SESSION_QUERY_RECEIPT",
    )
    body = {**plan, "schema_version": SCHEMA}
    contract = {**body, "dataset_id": digest(body)}
    write_once(root / "contract.json", contract)
    manifest = {
        "schema_version": SCHEMA,
        "dataset_id": contract["dataset_id"],
        "contract_sha256": file_hash(root / "contract.json"),
        "files": inventory(root),
    }
    write_once(root / "manifest.json", manifest)
    admitted = _clock()
    require(now <= admitted, "AUDIT_COMPLETION_CLOCK")
    receipt = {
        **AUTHORITY,
        "schema_version": SCHEMA,
        "state": "PASSED",
        "observed_at": admitted.isoformat(),
        "dataset_id": contract["dataset_id"],
        "contract_sha256": file_hash(root / "contract.json"),
        "manifest_sha256": file_hash(root / "manifest.json"),
        "scope_signal_only_allowed": True,
        "formal_experiments_allowed": False,
        "scope": plan["scope"],
        "source_pairs_audited": 5,
        "history_queries": 10,
        "qualification": audit,
        "dependency_clocks": clocks,
        "account_action": False,
        "limitations": LIMITATIONS,
    }
    receipt = {**receipt, "receipt_id": digest(receipt)}
    write_once(root / "quality-acceptance.json", receipt)
    return receipt


def load_source(
    root: Path,
    expected_scope: list[str],
    expected_training_data: dict[str, Any],
    calendar: Calendar,
    now: datetime,
) -> dict[str, Any]:
    """Reverify a frozen scope snapshot, including during a later real session.

    Freshness/open-window admission belongs to the bridge, not this immutable
    reader. No source is rejected merely because now is the following EOD.
    """
    root = plain_path(root)
    require(not (root / "failure.json").exists(), "FAILED_SOURCE_NOT_ADMITTED")
    contract, manifest, receipt = (
        read_json(root / name)
        for name in ("contract.json", "manifest.json", "quality-acceptance.json")
    )
    _scope(expected_scope)
    require(
        contract.get("schema_version") == SCHEMA
        and contract.get("source_kind") == SOURCE_KIND
        and contract.get("scope") == expected_scope
        and contract.get("instruments")
        == [code[:2].lower() + "." + code[2:] for code in expected_scope]
        and contract.get("training_data") == {key: expected_training_data[key] for key in PIN_KEYS}
        and contract["dataset_id"]
        == digest({key: value for key, value in contract.items() if key != "dataset_id"}),
        "SCOPE_TRAINING_AND_CONTRACT_BINDING",
    )
    require(
        all(
            type(contract.get(key)) is type(value) and contract.get(key) == value
            for key, value in AUTHORITY.items()
        )
        and contract.get("formal_experiments_allowed") is False
        and contract.get("execution_admitted") is False
        and contract.get("label_columns_materialized") is False
        and re.fullmatch(r"[a-f0-9]{40}", contract.get("source_revision", "")) is not None,
        "SCOPE_ONLY_AUTHORITY",
    )
    require(
        contract["sources"] == source_pins() and contract["limitations"] == LIMITATIONS,
        "IMPLEMENTATION_CHANGED",
    )
    require(contract["calendar_sha256"] == digest(calendar.document), "CALENDAR_CHANGED")
    require(
        manifest.get("schema_version") == SCHEMA
        and manifest.get("dataset_id") == contract["dataset_id"]
        and manifest.get("contract_sha256") == file_hash(root / "contract.json")
        and manifest["files"]
        == inventory(root, excluded=("manifest.json", "quality-acceptance.json")),
        "MANIFEST_PHYSICAL_BYTES_CHANGED",
    )
    admitted = _instant(receipt["observed_at"])
    require(admitted <= now and admitted >= _instant(contract["started_at"]), "ADMISSION_CLOCK")
    require(
        receipt.get("schema_version") == SCHEMA
        and receipt.get("state") == "PASSED"
        and receipt.get("scope_signal_only_allowed") is True
        and receipt.get("formal_experiments_allowed") is False
        and receipt.get("account_action") is False
        and receipt.get("receipt_id")
        == digest({key: value for key, value in receipt.items() if key != "receipt_id"})
        and receipt["contract_sha256"] == file_hash(root / "contract.json")
        and receipt["manifest_sha256"] == file_hash(root / "manifest.json")
        and receipt["dataset_id"] == contract["dataset_id"]
        and all(
            type(receipt.get(key)) is type(value) and receipt.get(key) == value
            for key, value in AUTHORITY.items()
        ),
        "SCOPE_ONLY_ACCEPTANCE_IDENTITY",
    )
    require(
        read_json(root / "request.json")
        == {key: value for key, value in contract.items() if key != "dataset_id"},
        "REQUEST_CONTRACT_DRIFT",
    )
    clocks, audit = _replay(root, contract, admitted, write_daily=False)
    require(
        clocks == receipt["dependency_clocks"] and audit == receipt["qualification"],
        "INDEPENDENT_SCOPE_REPLAY_CHANGED",
    )
    return {
        "root": str(root),
        "source_kind": SOURCE_KIND,
        "dataset_id": contract["dataset_id"],
        "sessions": contract["sessions"],
        "instruments": contract["instruments"],
        "acceptance": receipt,
        "pins": _training_pins(root),
        "dependency_clocks": clocks,
        "scope": expected_scope,
        "training_data": contract["training_data"],
        "qualification": audit,
    }
