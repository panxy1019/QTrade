"""Synthetic counterexamples for frozen-source diagnostics, never market evidence."""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.data_audit import THEMES, ThemeEvidence, audit_snapshot, write_report


def put(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def fee_scenario():
    return dict(status="RESEARCH_SCENARIO", aggregation="PER_EXECUTION_FILL",
                rounding="EACH_COMPONENT_HALF_UP_FEN", historical_basis="CURRENT_SCENARIO_REPLAY",
                bands=[dict(effective_from="2020-01-01", effective_until="2030-12-31",
                            commission_rate="0.0005", minimum_commission_cny="5.00",
                            commission_includes_regulatory_fees=True, additional_regulatory_rate="0",
                            transfer_rate="0.00001", sell_stamp_rate="0.0005")])


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "fixed-synthetic-snapshot"
    (root / "daily").mkdir(parents=True)
    days = ["2026-10-30", "2026-11-02", "2026-11-03"]
    codes = ["sh.600000", "sh.600001", "sz.300001", "sh.688001", "sz.000001", "sz.000002"]
    master = [{"code": c, "type": "1", "ipoDate": "2000-01-01", "outDate": ""} for c in codes]
    master[-1]["type"] = None
    put(root / "master.json", {"rows": master})
    put(root / "calendar.json", {"rows": days})
    body = dict(schema_version="qtrade.dynamic-pool.v1", instruments=codes, sessions=days,
                target_instruments=len(codes), master_sha256=file_hash(root/"master.json"),
                calendar_sha256=file_hash(root/"calendar.json"), historical_pit_certified=False,
                live_trading_enabled=False, execution_admitted=False)
    contract = {**body, "dataset_id": digest(body)}
    put(root/"contract.json", contract)
    for code in codes:
        rows = []
        for offset, day in enumerate(days):
            row = dict(instrument=code, date=day, candidate=True, list_state="LISTED", tradestatus="1",
                       is_st="0", raw_valid=True, adjustment_valid=True, feature_valid=True,
                       score_eligible=True, train_eligible=True, buy_eligible=True, sell_eligible=True,
                       valuation_eligible=True, exclusion_reasons=[], factor=2.0, open=60.0, high=60.0,
                       low=60.0, close=60.0, hfq_open=120.0, hfq_high=120.0, hfq_low=120.0,
                       hfq_close=120.0, amount=60000.0, volume=1000.0)
            if code == codes[1] and offset == 1:
                row.update(tradestatus=None, is_st=None, raw_valid=False, adjustment_valid=False,
                           raw=None, exclusion_reasons=["TRADE_STATUS_UNKNOWN", "ST_STATUS_UNKNOWN"])
            if code == codes[1] and offset == 2:
                row.update(candidate=False, list_state="DELISTED", raw_valid=False,
                           adjustment_valid=False, exclusion_reasons=["DELISTED"])
            if code == "sz.000001" and offset > 0:
                row.update(factor=3.0, hfq_open=180.0, hfq_high=180.0, hfq_low=180.0, hfq_close=180.0)
            rows.append(row)
        pq.write_table(pa.Table.from_pylist(rows), root/"daily"/f"{code}.parquet")
    files = {p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": file_hash(p)}
             for p in root.rglob("*") if p.is_file()}
    manifest = dict(schema_version="qtrade.dynamic-pool-manifest.v1", dataset_id=contract["dataset_id"],
                    contract_sha256=file_hash(root/"contract.json"), files=files)
    put(root/"manifest.json", manifest)
    proof = dict(schema_version="qtrade.dynamic-pool-acceptance.v1", state="PASSED",
                 formal_experiments_allowed=True, dataset_id=contract["dataset_id"],
                 contract_sha256=file_hash(root/"contract.json"), manifest_sha256=file_hash(root/"manifest.json"),
                 historical_pit_certified=False, live_trading_enabled=False, account_action=False,
                 instrument_count=len(codes), actual_covered_instruments=len(codes), rows_checked=len(codes)*len(days))
    put(root/"quality-acceptance.json", {**proof, "evidence_sha256": digest(proof)})
    return dict(schema_version="qtrade.personal-data-audit-request.v1", dataset_root=str(root),
                pins={name:file_hash(root/name) for name in ("contract.json", "manifest.json", "quality-acceptance.json")},
                start=days[0], end=days[-1], buy_budget_cny="6000", max_buy_gap_fraction="0.10",
                fee_scenario=fee_scenario(), theme_evidence_root=None, theme_evidence_sha256=None,
                decision_at=None)


def test_complete_fixed_parent_scope_unknowns_and_raw_lot_cost(snapshot):
    root = Path(snapshot["dataset_root"])
    before = {p: file_hash(p) for p in root.rglob("*") if p.is_file()}
    report = audit_snapshot(snapshot)
    assert report["parent_instruments"] == 6 and report["mainboard_stock_instruments"] == 3
    assert report["board_prefix_security_type_unknown"] == ["sz.000002"]
    first, second, last = report["daily_counts"]
    assert first["observed_open_100_shares_affordable"] == 0  # 100x60 plus fees exceeds6000.
    assert first["raw_hfq_consistent"] == 3
    assert second["trade_status_unknown"] == second["st_status_unknown"] == 1
    assert second["qualified_score"] == 2 and second["adjacent_factor_change"] == 1
    assert last["delisted_without_observed_price"] == 1
    assert first["theme_union_members"] is None and first["theme_unknown"] is None
    assert report["personal_economic_admission"] is report["historical_pit_certified"] is False
    assert report["audit_id"] == digest({k:v for k,v in report.items() if k != "audit_id"})
    assert before == {p:file_hash(p) for p in root.rglob("*") if p.is_file()}


def test_unconfirmed_fees_leave_affordability_unknown(snapshot):
    snapshot.update(fee_scenario=None, buy_budget_cny=None, max_buy_gap_fraction=None)
    report = audit_snapshot(snapshot)
    assert all(r["observed_open_100_shares_affordable"] is None for r in report["daily_counts"])
    assert "FEE_SCENARIO_AND_BUDGET_UNSPECIFIED" in report["gate_blockers"]


@pytest.mark.parametrize("document", ["contract.json", "manifest.json", "quality-acceptance.json", "master.json", "calendar.json", "daily/sh.600000.parquet"])
def test_tampered_metadata_or_daily_never_counts_as_coverage(snapshot, document):
    path = Path(snapshot["dataset_root"])/document
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError):
        audit_snapshot(snapshot)


@pytest.mark.parametrize("changes", [dict(start="20261102"), dict(start="2026-10-29"),
    dict(pins={}), dict(buy_budget_cny=None), dict(decision_at={}), dict(extra="ignored?")])
def test_closed_request_rejects_bad_dates_missing_pins_and_partial_terms(snapshot, changes):
    with pytest.raises(ValueError):
        audit_snapshot({**snapshot, **changes})


def theme_record(**changes):
    return dict(instrument="SH600000", event_id="classification-1", revision=1, action="REPLACE",
                labels=["半导体", "通信"], valid_from="2026-10-01", valid_until=None,
                first_public_at="2026-10-01T10:00:00+08:00", vendor_published_at="2026-10-01T10:01:00+08:00",
                system_observed_at="2026-10-01T10:02:00+08:00", source="evidence.txt") | changes


def theme_bundle(tmp_path, records):
    root = tmp_path/"themes"
    root.mkdir()
    (root/"evidence.txt").write_text("SYNTHETIC_SOURCE_NOT_HISTORICAL_EVIDENCE", encoding="utf-8")
    put(root/"theme-evidence.json", dict(schema_version="qtrade.personal-theme-evidence.v1", taxonomy="SYNTHETIC",
        taxonomy_version="1", themes=list(THEMES), files={"evidence.txt":{"bytes":(root/"evidence.txt").stat().st_size,
        "sha256":file_hash(root/"evidence.txt")}}, records=records))
    return root


def test_asof_revision_retraction_explicit_negative_and_unknown(tmp_path):
    original = theme_record()
    negative = theme_record(revision=2, labels=[], first_public_at="2026-11-02T16:00:00+08:00",
        vendor_published_at="2026-11-02T16:01:00+08:00", system_observed_at="2026-11-02T16:02:00+08:00")
    retraction = theme_record(revision=3, action="RETRACT", labels=[], first_public_at="2026-11-03T09:00:00+08:00",
        vendor_published_at="2026-11-03T09:01:00+08:00", system_observed_at="2026-11-03T09:02:00+08:00")
    themes = ThemeEvidence(theme_bundle(tmp_path, [original, negative, retraction]))
    assert themes.labels_at("SH600000", "2026-11-02", "2026-11-02T15:00:00+08:00") == ["半导体", "通信"]
    assert themes.labels_at("SH600000", "2026-11-02", "2026-11-02T17:00:00+08:00") == []
    assert themes.labels_at("SH600000", "2026-11-03", "2026-11-03T15:00:00+08:00") is None
    assert themes.labels_at("SH600001", "2026-11-02", "2026-11-02T15:00:00+08:00") is None


def test_todays_observation_cannot_backfill_old_decision(tmp_path):
    today = datetime.now(timezone.utc).isoformat()
    themes = ThemeEvidence(theme_bundle(tmp_path, [theme_record(system_observed_at=today)]))
    assert themes.labels_at("SH600000", "2024-01-02", "2024-01-02T15:00:00+08:00") is None


@pytest.mark.parametrize("change", [dict(revision=2), dict(labels=["半导体", "半导体"]),
    dict(system_observed_at="2026-09-01T10:00:00+08:00"), dict(valid_until="2026-09-01"),
    dict(system_observed_at="2026-10-01T10:02:00"), dict(source="../outside.txt")])
def test_bad_theme_provenance_rejected(tmp_path, change):
    with pytest.raises(ValueError):
        ThemeEvidence(theme_bundle(tmp_path, [theme_record(**change)]))


def test_ambiguous_overlaps_stay_unknown(tmp_path):
    themes = ThemeEvidence(theme_bundle(tmp_path, [theme_record(), theme_record(event_id="other-event")]))
    assert themes.labels_at("SH600000", "2026-11-02", "2026-11-02T15:00:00+08:00") is None


def test_theme_union_deduplicated_and_source_pinned(snapshot, tmp_path):
    root = theme_bundle(tmp_path, [theme_record()])
    snapshot.update(theme_evidence_root=str(root), theme_evidence_sha256=file_hash(root/"theme-evidence.json"),
                    decision_at={day:day+"T15:00:00+08:00" for day in ["2026-10-30", "2026-11-02", "2026-11-03"]})
    report = audit_snapshot(snapshot)
    first = report["daily_counts"][0]
    assert first["theme_union_members"] == 1 and first["theme_unknown"] == 2
    assert first["theme_label_counts"]["半导体"] == first["theme_label_counts"]["通信"] == 1
    (root/"evidence.txt").write_text("altered")
    with pytest.raises(ValueError):
        audit_snapshot(snapshot)


def test_report_is_create_only_and_cannot_write_into_snapshot(snapshot, tmp_path):
    report = audit_snapshot(snapshot)
    request_path = tmp_path/"request.json"
    put(request_path, snapshot)
    output = tmp_path/"report.json"
    write_report(output, report, request_path=request_path)
    with pytest.raises(FileExistsError):
        write_report(output, report, request_path=request_path)
    with pytest.raises(ValueError, match="OUTPUT_OVERLAPS"):
        write_report(Path(snapshot["dataset_root"])/"report.json", report, request_path=request_path)


def test_no_input_or_source_mutation_after_failed_audit(snapshot):
    bad = deepcopy(snapshot)
    bad["fee_scenario"]["aggregation"] = "PER_ORDER"
    with pytest.raises(ValueError, match="UNSUPPORTED_FEE_AGGREGATION"):
        audit_snapshot(bad)
    assert audit_snapshot(snapshot)["mainboard_stock_instruments"] == 3
