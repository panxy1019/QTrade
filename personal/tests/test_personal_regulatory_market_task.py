"""New task/queue/Recorder identities use labelled synthetic market originals."""
from copy import deepcopy
import json

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.market_task import (
    REGULATORY_NAMESPACE, REGULATORY_SCHEMA, economic_path, run_market_task, validate_market_task,
)
from qtrade.research.personal_market_jobs import PersonalMarketQueue
from test_personal_market_jobs import queue_for
from test_personal_market_task import task_case
from test_personal_native_execution import market as market, native as native
from test_personal_regulatory_risk import regulatory_bundle
from test_personal_observed_sources import write_json


def regulatory_task(market, tmp_path):
    case, source, scope, old = task_case(market, tmp_path)
    path, _, _, _ = regulatory_bundle(scope.runtime_root, day=source.calendar[0])
    task = dict(deepcopy(old), schema_version=REGULATORY_SCHEMA, namespace=REGULATORY_NAMESPACE,
                regulatory_risk=dict(root=str(path.parent), sha256=file_hash(path)))
    return case, source, scope, task, old


def test_native_v2_task_records_new_rule_sources_and_recomputes_without_full_study_admission(tmp_path, market):
    _, source, scope, task, old = regulatory_task(market, tmp_path)
    assert digest(task) != digest(old)
    admitted = validate_market_task(task, scope)
    output = scope.runtime_root / "regulatory-task"
    result = run_market_task(task, output, scope)
    assert result["schema_version"].endswith(".v2") and result["namespace"] == REGULATORY_NAMESPACE
    assert result["model_fit_count"] == 1 and result["safe_model_restore_predictions_match"] is True
    assert result["component_path_economic_validation_passed"] is True
    assert result["personal_economic_admission"] is result["historical_pit_certified"] is result["paper_admission"] is False
    assert result["regulatory_material_kind"] == "LABELLED_SYNTHETIC_FIXTURE"
    for segment in task["execution_segments"]:
        paths = result["recorder"]["artifact_sha256"]
        assert segment + "/regulatory-risk-audit.json" in paths
        assert segment + "/regulatory-risk-reconciliation.json" in paths
        root = output / segment
        component = json.loads((root / "summary.json").read_text())
        a, z = source.proposal["segments"][segment]
        sessions = [day for day in source.calendar if a <= day <= z]
        with pytest.raises(ValueError, match="REGULATORY_EVIDENCE_REQUIRED"):
            economic_path(root, component, sessions, admitted["contract"], source_controls=source)
        checked = economic_path(root, component, sessions, admitted["contract"], source_controls=source,
            regulatory_evidence=admitted["regulatory_evidence"])
        assert checked == result["segments"][segment]
        orders = json.loads((root / "execution-orders.json").read_text())["orders"]
        assert not any(o["direction"] == 1 and o["instrument"] == "SH600000" and o["raw_shares"] for o in orders)
        receipt = json.loads((root / "regulatory-risk-reconciliation.json").read_text())
        receipt["candidate_checks"] += 1
        write_json(root / "regulatory-risk-reconciliation.json", receipt)
        with pytest.raises(ValueError, match="REGULATORY_REPLAY"):
            economic_path(root, component, sessions, admitted["contract"], source_controls=source,
                regulatory_evidence=admitted["regulatory_evidence"])


@pytest.mark.parametrize("change", ["v1_with_new_field", "missing", "none", "wrong_hash", "extra_reference", "old_namespace", "fake_pass"])
def test_new_control_cannot_be_smuggled_into_legacy_or_bad_v2_tasks_before_output(tmp_path, market, change):
    _, _, scope, task, old = regulatory_task(market, tmp_path)
    if change == "v1_with_new_field": task = dict(old, regulatory_risk=task["regulatory_risk"])
    elif change == "missing": task.pop("regulatory_risk")
    elif change == "none": task["regulatory_risk"] = None
    elif change == "wrong_hash": task["regulatory_risk"]["sha256"] = "0" * 64
    elif change == "extra_reference": task["regulatory_risk"]["admitted"] = True
    elif change == "old_namespace": task["namespace"] = old["namespace"]
    else: task["personal_economic_admission"] = True
    output = scope.runtime_root / "must-not-exist"
    with pytest.raises(ValueError): run_market_task(task, output, scope)
    assert not output.exists()


def test_v2_queue_recorder(tmp_path, market):
    _, _, scope, task, _ = regulatory_task(market, tmp_path)
    queue = queue_for(scope, name="rq", runs="rr")
    job = queue.submit(task)
    assert queue.worker_once()["state"] == "COMPLETED"
    result = queue.result(job["job_id"])
    assert result["component_path_economic_validation_passed"] is True
    assert result["personal_economic_admission"] is False
    report = result["market_result"]
    assert report["regulatory_risk"] == task["regulatory_risk"]
    raw = queue.artifact_bytes(job["job_id"], "valid/regulatory-risk-reconciliation.json")
    assert json.loads(raw)["independent_source_clocks_and_buy_constraints_reconciled"] is True
    altered = deepcopy(report)
    altered["regulatory_risk"]["sha256"] = "0" * 64
    altered["result_id"] = digest({k: v for k, v in altered.items() if k != "result_id"})
    with pytest.raises(ValueError, match="REGULATORY_RESULT_BINDING"):
        PersonalMarketQueue._check_report(altered, task)
