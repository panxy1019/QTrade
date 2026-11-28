"""Read-only personal coverage diagnostics; no research or account admission.

Reuse the sealed dataset acceptance and fixed-file reader, without following
CURRENT or rerunning materialization. Only metadata and all mainboard daily
files in the fixed parent universe are read; raw transport is not re-certified.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from bisect import bisect_left
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path, PurePosixPath
import re
from typing import Any

from qtrade.research import dynamic_pool
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import plain_path, read_json, write_once
from qtrade.research.research_dataset_acceptance import verify_acceptance
from qtrade.research.unified_research_data import _pinned

from .contract import digest, mainboard_code
from .fees import FeeBand, FeeSchedule, affordable_raw_shares, number, require

SCHEMA = "qtrade.personal-data-audit.v1"
THEMES = ("半导体", "通信", "元器件", "有色", "黄金", "新能源", "锂电", "光伏", "军工", "传媒")
SOURCE_FILES = (
    "src/qtrade/research/personal/data_audit.py",
    "src/qtrade/research/personal/contract.py",
    "src/qtrade/research/personal/fees.py",
    "src/qtrade/research/dynamic_pool.py",
    "src/qtrade/research/unified_research_data.py",
    "src/qtrade/research/research_dataset_acceptance.py",
    "src/qtrade/research/qlib_core/contract.py",
    "src/qtrade/research/data_versions.py",
    "scripts/audit_personal_research_data.py",
)
COUNT_KEYS = ("mainboard_members", "listed_candidates", "lifecycle_unknown", "candidate_unknown",
              "raw_observed_valid", "raw_hfq_consistent", "trade_status_unknown", "st_status_unknown",
              "suspended", "risk_warning_excluded", "listed_missing_valuation", "delisted_without_observed_price",
              "qualified_score", "qualified_train_legacy_label", "qualified_buy_proxy", "sell_proxy_including_st",
              "initial_listing_excluded", "adjacent_factor_change")


def canonical_day(value: Any) -> str:
    require(type(value) is str and date.fromisoformat(value).isoformat() == value,
            "AUDIT_DATE")
    return value


def clock(value: Any) -> datetime:
    require(type(value) is str, "AUDIT_CLOCK")
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None and result <= datetime.now(timezone.utc), "AUDIT_CLOCK")
    return result


def source_pins() -> dict[str, str]:
    root = Path(__file__).resolve().parents[4]
    return {name: file_hash(root / name) for name in SOURCE_FILES}


def _relative(name: str) -> None:
    require(type(name) is str and "\\" not in name and ":" not in name and
            not PurePosixPath(name).is_absolute() and
            str(PurePosixPath(name)) == name and ".." not in PurePosixPath(name).parts,
            "AUDIT_RELATIVE_FILE")


class ThemeEvidence:
    """Explicit full-label records: absent membership is UNKNOWN, not a negative.

    Latest available revision of an event supersedes its earlier effective range.
    A retraction removes knowledge; an empty REPLACE is an explicit negative.
    Clock validation does not independently certify a vendor's historical claim.
    """

    def __init__(self, root: Path):
        self.root = plain_path(root)
        self.path = self.root / "theme-evidence.json"
        self.pin = file_hash(self.path)
        doc = read_json(self.path)
        require(set(doc) == {"schema_version", "taxonomy", "taxonomy_version", "themes",
                             "files", "records"} and
                doc["schema_version"] == "qtrade.personal-theme-evidence.v1" and
                all(type(doc[k]) is str and doc[k] for k in ("taxonomy", "taxonomy_version")) and
                doc["themes"] == list(THEMES), "AUDIT_THEME_SCHEMA")
        require(type(doc["files"]) is dict and type(doc["records"]) is list, "AUDIT_THEME_SCHEMA")
        self.files = doc["files"]
        for name in self.files:
            _relative(name)
            plain_path(_pinned(self.root, name, self.files))
        self.events: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        used = set()
        keys = {"instrument", "event_id", "revision", "action", "labels", "valid_from",
                "valid_until", "first_public_at", "vendor_published_at", "system_observed_at", "source"}
        for record in doc["records"]:
            require(type(record) is dict and set(record) == keys, "AUDIT_THEME_RECORD")
            require(mainboard_code(record["instrument"]) and type(record["event_id"]) is str and
                    bool(record["event_id"]) and type(record["revision"]) is int and
                    record["revision"] >= 1 and record["action"] in {"REPLACE", "RETRACT"},
                    "AUDIT_THEME_RECORD")
            require(type(record["labels"]) is list and
                    all(type(v) is str and v in THEMES for v in record["labels"]) and
                    len(record["labels"]) == len(set(record["labels"])) and
                    (record["action"] != "RETRACT" or not record["labels"]), "AUDIT_THEME_LABELS")
            start = canonical_day(record["valid_from"])
            end = canonical_day(record["valid_until"]) if record["valid_until"] else None
            require(end is None or start < end, "AUDIT_THEME_INTERVAL")
            published, vendor, observed = [clock(record[k]) for k in (
                "first_public_at", "vendor_published_at", "system_observed_at")]
            require(published <= vendor <= observed, "AUDIT_THEME_CLOCK_ORDER")
            require(type(record["source"]) is str and record["source"] in self.files,
                    "AUDIT_THEME_SOURCE")
            used.add(record["source"])
            self.events[record["instrument"]][record["event_id"]].append(
                {**record, "available_at": observed})
        require(used == set(self.files), "AUDIT_THEME_UNREFERENCED_SOURCE")
        for events in self.events.values():
            for records in events.values():
                records.sort(key=lambda r: r["revision"])
                require([r["revision"] for r in records] == list(range(1, len(records) + 1)) and
                        all(a["available_at"] < b["available_at"] for a, b in zip(records, records[1:])),
                        "AUDIT_THEME_REVISION")

    def labels_at(self, instrument: str, day: str, decision_at: str) -> list[str] | None:
        canonical_day(day)
        decision = clock(decision_at)
        require(decision.date().isoformat() == day, "AUDIT_DECISION_SESSION")
        active = []
        for versions in self.events.get(instrument, {}).values():
            available = [r for r in versions if r["available_at"] <= decision]
            if not available:
                continue
            latest = available[-1]
            if latest["valid_from"] <= day and (not latest["valid_until"] or day < latest["valid_until"]):
                active.append(latest)
        if len(active) != 1 or active[0]["action"] != "REPLACE":
            return None
        return sorted(active[0]["labels"])

    def verify_unchanged(self) -> None:
        require(file_hash(self.path) == self.pin, "AUDIT_THEME_CHANGED_DURING_READ")
        for name in self.files:
            _pinned(self.root, name, self.files)


def _fees(value: Any) -> FeeSchedule | None:
    if value is None:
        return None
    require(type(value) is dict and set(value) == {"status", "aggregation", "rounding",
            "historical_basis", "bands"} and value["status"] == "RESEARCH_SCENARIO" and
            type(value["bands"]) is list, "AUDIT_EXPLICIT_FEE_SCENARIO")
    return FeeSchedule(**{**value, "bands": tuple(FeeBand(**v) for v in value["bands"])})


def _valid_basis(row: dict[str, Any]) -> bool:
    if row.get("raw_valid") is not True or row.get("adjustment_valid") is not True:
        return False
    factor = dynamic_pool._number(row.get("factor"))
    if factor is None or factor <= 0 or not dynamic_pool.valid_bar(row):
        return False
    for field in dynamic_pool.PRICE_FIELDS:
        adjusted = dynamic_pool._number(row.get("hfq_" + field))
        if adjusted is None or abs(adjusted - float(row[field]) * factor) > max(0.001, abs(adjusted) * 0.0002):
            return False
    return True


def audit_snapshot(request: dict[str, Any]) -> dict[str, Any]:
    require(set(request) == {"schema_version", "dataset_root", "pins", "start", "end",
                            "buy_budget_cny", "max_buy_gap_fraction", "fee_scenario",
                            "theme_evidence_root", "theme_evidence_sha256", "decision_at"} and
            request["schema_version"] == "qtrade.personal-data-audit-request.v1", "AUDIT_REQUEST")
    start, end = canonical_day(request["start"]), canonical_day(request["end"])
    require(start <= end, "AUDIT_RANGE")
    root = plain_path(Path(request["dataset_root"]))
    pins = request["pins"]
    require(type(pins) is dict and set(pins) == {"contract.json", "manifest.json", "quality-acceptance.json"},
            "AUDIT_SNAPSHOT_PINS_REQUIRED")
    for name, pin in pins.items():
        require(type(pin) is str and len(pin) == 64 and
                file_hash(plain_path(root / name)) == pin, "AUDIT_SNAPSHOT_PIN")
    accepted = verify_acceptance(root, pins["quality-acceptance.json"], pins["contract.json"])
    contract, manifest = read_json(root / "contract.json"), read_json(root / "manifest.json")
    require(accepted.get("state") == "PASSED" and accepted.get("formal_experiments_allowed") is True and
            contract.get("schema_version") == "qtrade.dynamic-pool.v1" and
            contract.get("dataset_id") == digest({k:v for k,v in contract.items() if k != "dataset_id"}) and
            manifest.get("schema_version") == "qtrade.dynamic-pool-manifest.v1" and
            manifest.get("dataset_id") == contract["dataset_id"] and
            manifest.get("contract_sha256") == pins["contract.json"] and
            contract.get("historical_pit_certified") is False and
            contract.get("live_trading_enabled") is False and contract.get("execution_admitted") is False,
            "AUDIT_PARENT_IDENTITY")
    members, all_sessions = contract["instruments"], contract["sessions"]
    require(type(members) is list and members and len(members) == len(set(members)) and
            all(type(c) is str and re.fullmatch(r'(?:sh|sz)\.\d{6}', c) for c in members),
            "AUDIT_MEMBERS")
    require(type(all_sessions) is list and all_sessions and all_sessions == sorted(set(all_sessions)) and
            all(canonical_day(day) == day for day in all_sessions), "AUDIT_SESSIONS")
    require(start in all_sessions and end in all_sessions, "AUDIT_RANGE_OUTSIDE_CALENDAR")
    sessions = [s for s in all_sessions if start <= s <= end]
    require(accepted.get("instrument_count") == accepted.get("actual_covered_instruments") == len(members) and
            accepted.get("rows_checked") == len(members) * len(all_sessions), "AUDIT_PARENT_COVERAGE")
    files = manifest["files"]
    used_files = {}
    for name, field in (("master.json", "master_sha256"), ("calendar.json", "calendar_sha256")):
        p = plain_path(_pinned(root, name, files))
        require(file_hash(p) == contract.get(field), "AUDIT_REFERENCE_PIN")
        used_files[name] = files[name]
    master_doc = read_json(root / "master.json")
    master = {r["code"]: r for r in master_doc["rows"]}
    require(len(master) == len(master_doc["rows"]) and set(members) <= set(master), "AUDIT_MASTER")
    eligible = [c for c in members if mainboard_code(c.replace('.', '').upper()) and master[c].get("type") == "1"]
    unknown_type = [c for c in members if mainboard_code(c.replace('.', '').upper()) and master[c].get("type") not in {"1", "2", "3", "4", "5"}]
    fees = _fees(request["fee_scenario"])
    budget, gap = request["buy_budget_cny"], request["max_buy_gap_fraction"]
    require((fees is None) == (budget is None) == (gap is None), "AUDIT_AFFORDABILITY_TERMS_TOGETHER")
    if fees:
        require(0 < number(budget, "AUDIT_BUDGET") <= 30000 and number(gap, "AUDIT_GAP") <= 1,
                "AUDIT_AFFORDABILITY_RANGE")
        for session in sessions:
            fees.calculate("0", 1, session)
    theme_root = request["theme_evidence_root"]
    require((theme_root is None) == (request["theme_evidence_sha256"] is None), "AUDIT_THEME_PIN_REQUIRED")
    themes = ThemeEvidence(Path(theme_root)) if theme_root is not None else None
    if themes:
        require(themes.pin == request["theme_evidence_sha256"] and
                type(request["decision_at"]) is dict and set(request["decision_at"]) == set(sessions),
                "AUDIT_THEME_PIN_OR_DECISIONS")
        for day, value in request["decision_at"].items():
            require(clock(value).date().isoformat() == day, "AUDIT_DECISION_SESSION")
    else:
        require(request["decision_at"] is None, "AUDIT_DECISIONS_WITHOUT_THEMES")
    counts = {day: Counter({key: 0 for key in COUNT_KEYS}) for day in sessions}
    reason_counts: Counter[str] = Counter()
    affected: dict[str, set[str]] = defaultdict(set)
    import pyarrow.parquet as pq
    for code in eligible:
        name = f"daily/{code}.parquet"
        path = plain_path(_pinned(root, name, files))
        used_files[name] = files[name]
        rows = pq.read_table(path).to_pylist()
        require([r.get("date") for r in rows] == all_sessions and
                all(r.get("instrument") == code for r in rows), "AUDIT_DAILY_IDENTITY")
        ipo = master[code].get("ipoDate")
        if ipo:
            canonical_day(ipo)
        ipo_offset = bisect_left(all_sessions, ipo) if ipo else None
        previous = None
        for offset, row in enumerate(rows):
            day = row["date"]
            if day not in counts:
                previous = row
                continue
            out = counts[day]
            for field in ("candidate", "raw_valid", "adjustment_valid", "feature_valid", "score_eligible",
                          "train_eligible", "buy_eligible", "sell_eligible", "valuation_eligible"):
                require(row.get(field) is None or type(row[field]) is bool, "AUDIT_BOOLEAN")
            require(row.get("tradestatus") in {None, "0", "1"} and row.get("is_st") in {None, "0", "1"},
                    "AUDIT_STATUS")
            out["mainboard_members"] += 1
            candidate = row.get("candidate") is True and row.get("list_state") == "LISTED"
            out["listed_candidates"] += candidate
            out["lifecycle_unknown"] += row.get("list_state") not in {"LISTED", "PRE_IPO", "DELISTED"}
            out["candidate_unknown"] += row.get("candidate") is None
            raw = row.get("raw_valid") is True and dynamic_pool.valid_bar(row)
            basis = _valid_basis(row)
            initial = bool(ipo and ipo >= all_sessions[0] and
                           offset - ipo_offset < 5)
            out["initial_listing_excluded"] += candidate and initial
            clean = candidate and not initial and row.get("is_st") == "0" and row.get("tradestatus") == "1" and basis
            for key, value in {
                "raw_observed_valid": raw, "raw_hfq_consistent": basis,
                "trade_status_unknown": candidate and row.get("tradestatus") is None,
                "st_status_unknown": candidate and row.get("is_st") is None,
                "suspended": candidate and row.get("tradestatus") == "0",
                "risk_warning_excluded": candidate and row.get("is_st") == "1",
                "listed_missing_valuation": candidate and not raw,
                "delisted_without_observed_price": row.get("list_state") == "DELISTED" and not raw,
                "qualified_score": clean and row.get("score_eligible") is True,
                "qualified_train_legacy_label": clean and row.get("train_eligible") is True,
                "qualified_buy_proxy": clean and row.get("buy_eligible") is True,
                "sell_proxy_including_st": candidate and raw and row.get("sell_eligible") is True,
            }.items():
                out[key] += value
                if value and key in {"listed_missing_valuation", "delisted_without_observed_price", "st_status_unknown"}:
                    affected[key].add(code)
            require(type(row.get("exclusion_reasons")) is list and
                    all(type(v) is str for v in row["exclusion_reasons"]), "AUDIT_EXCLUSIONS")
            for reason in set(row["exclusion_reasons"]):
                reason_counts[reason] += 1
            changed = bool(previous and basis and _valid_basis(previous) and
                           abs(float(row["factor"]) - float(previous["factor"])) > 1e-8)
            out["adjacent_factor_change"] += changed
            if changed:
                affected["factor_change"].add(code)
            if fees:
                # Ex-post open affordability is descriptive, never a selection rule.
                if raw:
                    out["observed_open_affordability_known"] += 1
                    out["observed_open_100_shares_affordable"] += affordable_raw_shares(
                        raw_limit=100, factor=1.0, normalized_price=float(row["open"]),
                        cash_limit=float(budget), fees=fees, session=day) == 100
                if previous and previous.get("date") < day and previous.get("raw_valid") is True:
                    close = dynamic_pool._number(previous.get("close"))
                    if close is not None and close > 0:
                        out["prior_close_budget_proxy_known"] += 1
                        out["prior_close_gap_100_shares_affordable"] += affordable_raw_shares(
                            raw_limit=100, factor=1.0,
                            normalized_price=close * float(1 + Decimal(gap)), cash_limit=float(budget),
                            fees=fees, session=day) == 100
            labels = themes.labels_at(code.replace('.', '').upper(), day, request["decision_at"][day]) if themes else None
            if labels is not None:
                out["theme_records_clock_valid"] += 1
                out["theme_union_members"] += bool(labels)
                out["theme_qualified_score"] += bool(labels) and clean and row.get("score_eligible") is True
                for label in labels:
                    out["theme:" + label] += 1
            previous = row
        _pinned(root, name, files)  # Detect changes during this instrument read.
    for name in used_files:
        _pinned(root, name, files)
    for name, pin in pins.items():
        require(file_hash(root / name) == pin, "AUDIT_SNAPSHOT_CHANGED_DURING_READ")
    if themes:
        themes.verify_unchanged()
    daily = []
    for day, values in counts.items():
        item: dict[str, Any] = {"date": day, **dict(values)}
        for key in ("observed_open_affordability_known", "observed_open_100_shares_affordable",
                    "prior_close_budget_proxy_known", "prior_close_gap_100_shares_affordable"):
            item[key] = values[key] if fees else None
        for key in ("theme_records_clock_valid", "theme_union_members", "theme_qualified_score"):
            item[key] = values[key] if themes else None
        item["theme_unknown"] = len(eligible) - values["theme_records_clock_valid"] if themes else None
        item["theme_label_counts"] = {label: values["theme:" + label] for label in THEMES} if themes else None
        for key in list(item):
            if key.startswith("theme:"):
                del item[key]
        daily.append(item)
    blockers = ["HISTORICAL_MASTER_AND_STATUS_AVAILABILITY_NOT_CERTIFIED",
                "HELD_CORPORATE_ACTION_LEDGER_NOT_CERTIFIED", "DELISTING_VALUATION_POLICY_NOT_CERTIFIED",
                "PERSONAL_H5_LABEL_AND_SEGMENT_COVERAGE_NOT_AUDITED", "PERSONAL_ECONOMIC_ADMISSION_NOT_IMPLEMENTED"]
    if fees is None:
        blockers.append("FEE_SCENARIO_AND_BUDGET_UNSPECIFIED")
    if themes is None:
        blockers.append("HISTORICAL_THEME_EVIDENCE_UNAVAILABLE")
    body = {
        "schema_version": SCHEMA, "status": "RETROSPECTIVE_COVERAGE_MEASURED_NOT_ADMITTED",
        "scope": "ALL_MAINBOARD_MEMBERS_WITHIN_FIXED_PARENT_UNIVERSE_NOT_ALL_EXCHANGE_LISTINGS",
        "dataset_root": str(root), "dataset_id": contract["dataset_id"], "snapshot_pins": pins,
        "request": request, "source_sha256": source_pins(),
        "physical_files_checked": used_files,
        "verification": "SEALED_ACCEPTANCE_PLUS_USED_METADATA_AND_MAINBOARD_DAILY_BYTES_NOT_RAW_REAUDIT",
        "parent_instruments": len(members), "mainboard_stock_instruments": len(eligible),
        "board_prefix_security_type_unknown": unknown_type,
        "excluded_other_board_or_type": len(members) - len(eligible) - len(unknown_type),
        "audited_sessions": len(sessions), "daily_counts": daily,
        "exclusion_reason_counts": dict(sorted(reason_counts.items())),
        "affected_instruments": {k: sorted(v) for k, v in sorted(affected.items())},
        "theme_evidence_sha256": themes.pin if themes else None,
        "theme_status": "CLOCKS_AND_SOURCE_PINS_VALIDATED_NOT_INDEPENDENTLY_CERTIFIED" if themes else "UNAVAILABLE",
        "fee_scenario": fees.descriptor() if fees else None,
        "affordability_semantics": "INDIVIDUAL_100_RAW_SHARE_BUDGET_PROXY_NOT_JOINT_PORTFOLIO_OR_ORDER",
        "historical_pit_certified": False, "personal_economic_admission": False,
        "research_submission_allowed": False, "paper_admission": False, "live_trading_enabled": False,
        "gate_blockers": blockers,
    }
    return {**body, "audit_id": digest(body)}


def write_report(path: Path, report: dict[str, Any], *, request_path: Path) -> None:
    path = plain_path(path, exists=False)
    source = Path(__file__).resolve().parents[4]
    roots = [source, plain_path(request_path)]
    for key in ("dataset_root", "theme_evidence_root"):
        if report.get("request", {}).get(key):
            roots.append(plain_path(Path(report["request"][key])))
    require(all(path != r and not path.is_relative_to(r) and not r.is_relative_to(path) for r in roots),
            "AUDIT_OUTPUT_OVERLAPS_INPUT")
    write_once(path, report)
