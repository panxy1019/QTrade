"""Fixed original bytes, segment-scoped source gaps, no synthetic promotion."""

from dataclasses import asdict
import json
from pathlib import Path

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal import economic_readiness
from qtrade.research.personal.contract import digest
from qtrade.research.personal.label_audit import audit_h5
from test_personal_contract import software_contract
from test_personal_data_audit import snapshot as synthetic_snapshot  # noqa: F401 - pytest registers this fixture alias.
from test_personal_label_audit import base as base


@pytest.fixture(params=["string_calendar","structured_calendar"])
def snapshot(synthetic_snapshot,request):  # noqa: F811 - pytest injects the registered fixture.
    if request.param == "structured_calendar":
        root = Path(synthetic_snapshot["dataset_root"])
        calendar = {"source":"SYNTHETIC_VENDOR_CALENDAR","rows":[
            {"calendar_date":day,"is_trading_day":flag} for day,flag in
            [("2026-10-30","1"),("2026-10-31","0"),("2026-11-01","0"),("2026-11-02","1"),("2026-11-03","1")]]}
        (root/"calendar.json").write_text(json.dumps(calendar))
        contract = json.loads((root/"contract.json").read_text())
        contract["calendar_sha256"] = file_hash(root/"calendar.json")
        (root/"contract.json").write_text(json.dumps(contract))
        manifest = json.loads((root/"manifest.json").read_text())
        manifest["files"]["calendar.json"] = dict(bytes=(root/"calendar.json").stat().st_size,sha256=file_hash(root/"calendar.json"))
        (root/"manifest.json").write_text(json.dumps(manifest))
    return synthetic_snapshot


@pytest.fixture
def proposal(base,tmp_path):
    coverage,pin = base
    labels = audit_h5(coverage,pin)
    path = tmp_path/"h5.json"
    path.write_text(json.dumps(labels))
    return dict(schema_version="qtrade.personal-study-proposal.v1",
        purpose="PREDECLARED_OBSERVED_HISTORY_RESEARCH_SCENARIO",namespace="personal-30k-five-stock",
        comparison_id="C0",model_id="ridge",feature_set_id="native9",
        processor_recipe_id="zscore_train_cs_rank_label_v1",economics=asdict(software_contract()),
        segments=labels["segments"],data_root=labels["request"]["dataset_root"],
        coverage_audit={"path":str(coverage),"sha256":pin},
        h5_audit={"path":str(path),"sha256":file_hash(path)},theme_evidence=None,
        theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED")


def test_original_bytes_produce_dated_requests_without_promoting_synthetic_coverage(proposal):
    report = economic_readiness.audit_readiness(proposal)
    assert report["source_verification"]["files_checked"] == 8  # 3 controls + master/calendar + 3 mainboard files.
    assert report["execution_segments"] == ["valid","test"]
    assert report["factor_transition_requests"] == [dict(instrument="SZ000001",session="2026-11-02",
        previous_session="2026-10-30",previous_factor=2.0,factor=3.0)]
    assert report["valuation_requests"] == [
        dict(instrument="SH600001",kind="DELISTED_WITHOUT_OBSERVED_PRICE",sessions=["2026-11-03"]),
        dict(instrument="SH600001",kind="LISTED_MISSING_VALUATION",sessions=["2026-11-02"])]
    assert report["segment_coverage"]["valid"]["adjacent_factor_change"] == 1
    assert report["segment_coverage"]["test"]["delisted_without_observed_price"] == 1
    assert report["gates"]["fixed_source_bytes"]["state"] == "VERIFIED"
    assert report["gates"]["h5_learning_rows"]["state"] == "BLOCKED"
    assert report["gates"]["theme_membership"]["state"] == "C0_SHARED_UNKNOWN_BUCKET_ONLY"
    assert report["research_submission_allowed"] is report["personal_economic_admission"] is False
    assert report["market_task_emitted"] is report["live_trading_enabled"] is False
    assert "PERSONAL_H5_LABEL_AND_SEGMENT_COVERAGE_NOT_AUDITED" not in report["blockers"]
    assert report["readiness_id"] == digest({k:v for k,v in report.items() if k != "readiness_id"})


@pytest.mark.parametrize("name",["daily/sh.600000.parquet","master.json","calendar.json","contract.json"])
def test_prior_coverage_receipt_cannot_hide_changed_original_bytes(proposal,name):
    path = Path(proposal["data_root"])/name
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError,match="READINESS_SNAPSHOT_BYTES"):
        economic_readiness.audit_readiness(proposal)


def test_resealed_gap_counts_must_reconcile_to_original_rows(proposal):
    path = Path(proposal["coverage_audit"]["path"])
    coverage = json.loads(path.read_text())
    coverage["daily_counts"][1]["adjacent_factor_change"] = 0
    coverage["audit_id"] = digest({k:v for k,v in coverage.items() if k != "audit_id"})
    path.write_text(json.dumps(coverage))
    labels_path = Path(proposal["h5_audit"]["path"])
    labels = json.loads(labels_path.read_text())
    labels.update(base_audit_id=coverage["audit_id"],base_audit_sha256=file_hash(path))
    labels["audit_id"] = digest({k:v for k,v in labels.items() if k != "audit_id"})
    labels_path.write_text(json.dumps(labels))
    proposal["coverage_audit"]["sha256"] = file_hash(path)
    proposal["h5_audit"]["sha256"] = file_hash(labels_path)
    with pytest.raises(ValueError,match="READINESS_GAP_RECONCILIATION"):
        economic_readiness.audit_readiness(proposal)


def test_original_change_during_read_is_rejected(proposal,monkeypatch):
    import pyarrow.parquet as pq

    original = pq.read_table
    changed = False
    def read_then_change(path,*args,**kwargs):
        nonlocal changed
        table = original(path,*args,**kwargs)
        if not changed:
            changed = True
            path = Path(path)
            path.write_bytes(path.read_bytes()+b" ")
        return table
    monkeypatch.setattr(pq,"read_table",read_then_change)
    with pytest.raises(ValueError,match="READINESS_SNAPSHOT_BYTES"):
        economic_readiness.audit_readiness(proposal)
