"""Independent purge/coverage counterexamples with explicit source-calendar gaps."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.data_audit import audit_snapshot
from qtrade.research.personal.label_audit import audit_h5,count_symbol
from test_personal_data_audit import snapshot as snapshot


def test_h5_counts_partition_purge_without_using_future_to_select_decisions():
    calendar=pd.bdate_range("2024-01-02",periods=18).strftime("%Y-%m-%d").tolist()
    rows=pd.DataFrame(dict(date=calendar,hfq_open=np.arange(18,dtype=float)+100,candidate=True,
        adjustment_valid=True,score_eligible=True,raw_valid=True,is_st="0",tradestatus="1"))
    segments={"train":[calendar[0],calendar[6]],"valid":[calendar[7],calendar[12]],"test":[calendar[13],calendar[-1]]}
    before=rows.copy(deep=True)
    flags,counts=count_symbol(rows,calendar,segments,ipo_date="2000-01-01")
    assert counts["train"]["qualified_decision_rows"]==7
    assert counts["train"]["learning_rows_after_endpoint_purge"]==1
    assert counts["train"]["finite_labels_crossing_segment_end"]==6
    assert counts["valid"]["learning_rows_after_endpoint_purge"]==0
    assert counts["test"]["endpoint_outside_source_calendar"]==5
    assert flags["qualified_decision"].sum()==18
    pd.testing.assert_frame_equal(rows,before)
    rows.loc[6,"hfq_open"]=np.nan
    missing,_=count_symbol(rows,calendar,segments,ipo_date="2000-01-01")
    assert missing["qualified_decision"].sum()==18
    assert missing.iloc[0]["missing_endpoint_prices"]


def test_initial_five_and_no_calendar_compression():
    calendar=pd.bdate_range("2024-01-02",periods=18).strftime("%Y-%m-%d").tolist()
    rows=pd.DataFrame(dict(date=calendar,hfq_open=10.0,candidate=True,adjustment_valid=True,
        score_eligible=True,raw_valid=True,is_st="0",tradestatus="1"))
    flags,_=count_symbol(rows,calendar,{"train":[calendar[0],calendar[-1]]},ipo_date=calendar[0])
    assert flags["qualified_decision"].sum()==13
    with pytest.raises(ValueError,match="EXPLICIT_SOURCE_CALENDAR"):
        count_symbol(rows.drop(index=3),calendar,{},ipo_date=None)


@pytest.fixture
def base(snapshot,tmp_path):
    root=Path(snapshot["dataset_root"])
    contract=json.loads((root/"contract.json").read_text())
    days=contract["sessions"]
    contract["segments"]=[dict(name=n,start=d,end=d) for n,d in zip(("train","valid","test"),days)]
    contract["dataset_id"]=digest({k:v for k,v in contract.items() if k!="dataset_id"})
    (root/"contract.json").write_text(json.dumps(contract))
    manifest=json.loads((root/"manifest.json").read_text())
    manifest.update(dataset_id=contract["dataset_id"],contract_sha256=file_hash(root/"contract.json"))
    manifest["files"]["contract.json"]={"bytes":(root/"contract.json").stat().st_size,"sha256":file_hash(root/"contract.json")}
    (root/"manifest.json").write_text(json.dumps(manifest))
    proof=json.loads((root/"quality-acceptance.json").read_text())
    proof.update(dataset_id=contract["dataset_id"],contract_sha256=file_hash(root/"contract.json"),
                 manifest_sha256=file_hash(root/"manifest.json"))
    proof["evidence_sha256"]=digest({k:v for k,v in proof.items() if k!="evidence_sha256"})
    (root/"quality-acceptance.json").write_text(json.dumps(proof))
    request=deepcopy(snapshot)
    request["pins"]={n:file_hash(root/n) for n in request["pins"]}
    result=audit_snapshot(request)
    p=tmp_path/"base.json"
    p.write_text(json.dumps(result,ensure_ascii=False))
    return p,file_hash(p)


def test_pinned_complete_parent_integration_and_immutable_score_masks(base):
    path,pin=base
    result=audit_h5(path,pin)
    assert result["mainboard_stock_instruments"]==3 and result["audited_sessions"]==3
    assert all(v["learning_rows_after_endpoint_purge"]==0 for v in result["segment_counts"].values())
    assert result["personal_economic_admission"] is result["trained_or_predicted"] is False
    assert result["audit_id"]==digest({k:v for k,v in result.items() if k!="audit_id"})
    assert file_hash(path)==pin


def test_tampered_base_or_source_rejected(base):
    path,pin=base
    with pytest.raises(ValueError,match="BASE_PIN"):
        audit_h5(path,"0"*64)
    value=json.loads(path.read_text())
    value["source_sha256"]["src/qtrade/research/personal/data_audit.py"]="0"*64
    value["audit_id"]=digest({k:v for k,v in value.items() if k!="audit_id"})
    path.write_text(json.dumps(value,ensure_ascii=False))
    with pytest.raises(ValueError,match="REUSED_SOURCE_CHANGED"):
        audit_h5(path,file_hash(path))
