"""Closed synthetic H5 -> native Ridge -> actual 30k Account -> Recorder."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("qlib")

from qtrade.research import library_factors
from qtrade.research.qlib_core.contract import inventory, write_once
from qtrade.research.personal.contract import digest
from qtrade.research.personal.exchange import native_source_fingerprint
from qtrade.research.personal.preparation import prepare_personal_views
from qtrade.research.personal.prepared_storage import write_preparation
from qtrade.research.personal.tasks import SCHEMA, model_runtime, run_task, source_pins, validate_task
from test_personal_contract import software_contract, risk_scenario
from test_personal_native_execution import market as market, native as native
from test_personal_prepared_storage import storage as storage


@pytest.fixture
def task_case(market,storage):
    codes = [f"SH60000{i}" for i in range(7)]
    case = market({(code,offset,"factor"):1.0 for code in codes for offset in range(25)})
    index = pd.MultiIndex.from_product([case.days,codes],names=["datetime","instrument"]).sort_values()
    factors = pd.DataFrame({name:np.sin(np.arange(len(index),dtype=float)/(i+2)) for i,name in enumerate(library_factors.ALIASES)},index=index)
    daily = pd.DataFrame([dict(date=day,instrument=code,hfq_open=float(case.quotes.loc[(code,pd.Timestamp(day)),"$open"]),
        candidate=True,adjustment_valid=True,raw_valid=True,score_eligible=True,is_st="0",tradestatus="1",initial_listing=False)
        for code in codes for day in case.sessions])
    prepared = prepare_personal_views(factors=factors,daily=daily,calendar=case.sessions,
        segments={"train":[case.sessions[0],case.sessions[12]],"valid":[case.sessions[13],case.sessions[18]],
                  "test":[case.sessions[19],case.sessions[-1]]},
        factor_ids=list(library_factors.ALIASES),processor_recipe_id="zscore_train_cs_rank_label_v1")
    prep_root = storage.runtime_root/"prep"
    preparation = write_preparation(prepared,prep_root,storage)
    execution_root = storage.read_only_roots[0]/"synthetic-execution"
    execution_root.mkdir()
    shutil.copytree(case.provider,execution_root/"provider")
    # Native get_step_time needs the next calendar boundary, never a future quote.
    future_boundary = str((case.days[-1]+pd.offsets.BDay()).date())
    (execution_root/"provider/calendars/day_future.txt").write_text("\n".join([*case.sessions,future_boundary])+"\n")
    case.quotes.to_parquet(execution_root/"quotes.parquet")
    write_once(execution_root/"calendar.json",dict(calendar=case.sessions,instruments=codes))
    write_once(execution_root/"eligibility.json",{"rows":[{"session":day,"instrument":code,"record":record}
        for (day,code),record in case.eligibility.items()]})
    manifest = dict(schema_version="qtrade.personal-execution-input-software.v1",
        purpose="SYNTHETIC_SOFTWARE_FIXTURE_NOT_MARKET_DATA",files=inventory(execution_root),corporate_actions=None,settlements=None)
    manifest["execution_id"] = digest(manifest)
    write_once(execution_root/"execution-manifest.json",manifest)
    contract = software_contract(native_source_sha256=native_source_fingerprint(),risk=risk_scenario(
        gross_equity_cap="0.50",single_stock_cap="0.20",correlated_theme_cap="0.30"))
    task = dict(schema_version=SCHEMA,purpose="SOFTWARE_VALIDATION_ONLY",namespace="personal-30k-five-stock",
        comparison_id="C0",model_id="ridge",feature_set_id="native9",processor_recipe_id="zscore_train_cs_rank_label_v1",
        preparation_root=str(prep_root),preparation_id=preparation["preparation_id"],execution_root=str(execution_root),
        execution_id=manifest["execution_id"],economics=asdict(contract),theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED",
        execution_segments=["valid","test"],source_sha256=source_pins(),model_runtime=model_runtime())
    return task,storage


def test_native_h5_task_fits_only_purged_train_restores_safe_model_executes_personal_contract_and_records(task_case):
    import mlflow

    task,scope = task_case
    global_uri,active = mlflow.get_tracking_uri(),mlflow.active_run()
    result = run_task(task,scope.runtime_root/"task-output",scope)
    assert result["model_fit_count"] == 1 and result["fit_rows"] == 49 and result["prediction_rows"] == 25*7
    assert result["safe_model_restore_predictions_match"] is True
    assert result["recorder"]["native_recorder_roundtrip_verified"] is True
    assert result["capital_cny"] == "30000" and result["topk"] == 5
    for name,summary in result["segments"].items():
        assert summary["initial_cash"] == 30000 and summary["continuous_native_backtest_calls"] == 1
        assert summary["theme_budget_mode"] == "C0_UNKNOWN_ALL_NAMES_CORRELATED"
        positions = json.loads((scope.runtime_root/"task-output"/name/"positions.json").read_text())["positions"]
        assert all(len(p["holdings"]) <= 5 and p["cash"] >= 0 for p in positions)
        assert all(p["market_value"] <= p["net_asset_value"]*0.30+1e-6 for p in positions)
    assert result["market_model_fitted_or_predicted"] is result["personal_economic_admission"] is False
    assert mlflow.get_tracking_uri() == global_uri and mlflow.active_run() is active


@pytest.mark.parametrize("change",[{"model_id":"arbitrary_python"},{"purpose":"MARKET_RESEARCH"},
    {"execution_segments":["train"]},{"theme_budget_mode":"STRICT_ASOF_THEME_EVIDENCE"},{"capital":1000000}])
def test_task_cannot_become_legacy_unapproved_model_or_market_execution(task_case,change):
    task,scope = task_case
    task = {**task,**change}
    with pytest.raises(ValueError,match="TASK_CLOSED_CONTRACT"):
        validate_task(task,scope)


def test_execution_pin_source_change_or_input_overwrite_cannot_run_task(task_case):
    task,scope = task_case
    changed = deepcopy(task)
    changed["source_sha256"]["src/qtrade/research/personal/tasks.py"] = "0"*64
    with pytest.raises(ValueError,match="TASK_SOURCE_CHANGED"):
        run_task(changed,scope.runtime_root/"unstarted",scope)
    assert not (scope.runtime_root/"unstarted").exists()
    with pytest.raises(ValueError,match="TASK_OUTPUT_INPUT_OVERLAP"):
        run_task(task,scope.runtime_root/"prep/nested",scope)


def test_software_task_cannot_silently_consume_observed_history_actions(task_case,tmp_path):
    from test_personal_observed_sources import historical_actions,write_json
    from qtrade.research.data_versions import file_hash
    task,scope=task_case
    root=Path(task['execution_root']);calendar=json.loads((root/'calendar.json').read_text())['calendar']
    path,value=historical_actions(tmp_path,date='2023-12-29')
    value['events'][0].update(record_session=calendar[2],ex_session=calendar[3],credit_session=calendar[4])
    write_json(path,value);shutil.copytree(path.parent,root/'actions')
    manifest_path=root/'execution-manifest.json';manifest=json.loads(manifest_path.read_text())
    manifest['corporate_actions']={'sha256':file_hash(root/'actions/corporate-actions.json')}
    manifest['files']=inventory(root,excluded=('execution-manifest.json',))
    manifest['execution_id']=digest({k:v for k,v in manifest.items() if k!='execution_id'})
    write_json(manifest_path,manifest);task['execution_id']=manifest['execution_id']
    with pytest.raises(ValueError,match='TASK_OBSERVED_HISTORY_REQUIRES_MARKET_CONTRACT'):
        run_task(task,scope.runtime_root/'unstarted-history',scope)
    assert not (scope.runtime_root/'unstarted-history').exists()


def test_legacy_capital_inside_economic_contract_is_rejected(task_case):
    task,scope = task_case
    task["economics"]["initial_cash_cny"] = "1000000"
    with pytest.raises(ValueError,match="INITIAL_CASH_MUST_BE_30000"):
        validate_task(task,scope)


@pytest.mark.parametrize("topk",[1,2,3,4])
def test_closed_initial_top5_task_rejects_other_topk_instead_of_misreporting(task_case,topk):
    task,scope = task_case
    task["economics"]["topk"] = topk
    with pytest.raises(ValueError,match="TASK_INITIAL_TOP5_H5"):
        run_task(task,scope.runtime_root/"unstarted",scope)
    assert not (scope.runtime_root/"unstarted").exists()


def test_missing_future_calendar_boundary_cannot_train_even_with_resealed_file_manifest(task_case):
    task,scope = task_case
    root = Path(task["execution_root"])
    calendar = json.loads((root/"calendar.json").read_text())["calendar"]
    (root/"provider/calendars/day_future.txt").write_text("\n".join(calendar)+"\n")
    manifest = json.loads((root/"execution-manifest.json").read_text())
    manifest["files"] = inventory(root,excluded=("execution-manifest.json",))
    manifest["execution_id"] = digest({k:v for k,v in manifest.items() if k != "execution_id"})
    (root/"execution-manifest.json").write_text(json.dumps(manifest))
    task["execution_id"] = manifest["execution_id"]
    with pytest.raises(ValueError,match="NATIVE_CALENDAR_RIGHT_BOUNDARY"):
        run_task(task,scope.runtime_root/"unstarted",scope)
    assert not (scope.runtime_root/"unstarted").exists()


@pytest.mark.parametrize("when",["before_run","after_fit"])
def test_changed_native_ridge_cannot_complete_or_publish(task_case,tmp_path,monkeypatch,when):
    import importlib.util
    import inspect
    import sys
    from importlib import import_module

    task,scope = task_case
    name = "qlib.contrib.model.linear"
    original = Path(inspect.getfile(import_module(name))).read_text()
    changed = tmp_path/"changed_native_linear.py"
    assert "self.alpha = alpha" in original
    changed.write_text(original.replace("self.alpha = alpha","self.alpha = 999.0"))
    spec = importlib.util.spec_from_file_location(name,changed)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if when == "before_run":
        monkeypatch.setitem(sys.modules,name,module)
    else:
        from qtrade.research.qlib_core import components
        adapter = components.model("ridge").adapter
        original_fit = adapter.fit
        def change_after_fit(self,model,training,history):
            original_fit(model,training,history)
            monkeypatch.setitem(sys.modules,name,module)
        monkeypatch.setattr(type(adapter),"fit",change_after_fit)
    with pytest.raises(ValueError,match="TASK_NATIVE_RUNTIME_CHANGED"):
        run_task(task,scope.runtime_root/"unstarted",scope)
    assert not (scope.runtime_root/"unstarted/acceptance.json").exists()
    if when == "before_run":
        assert not (scope.runtime_root/"unstarted").exists()


@pytest.mark.parametrize("source_explicit",[False,True])
def test_h5_independent_accounts_scope_compound_record_rights_without_carrying_valid_claims_into_test(task_case,source_explicit):
    from qtrade.research.data_versions import file_hash
    from test_personal_corporate_actions import BASIS,bonus_event,cash_event

    task,scope = task_case
    root = Path(task["execution_root"])
    control = json.loads((root/"calendar.json").read_text())
    calendar,codes = control["calendar"],control["instruments"]
    action_root = root/"actions";action_root.mkdir()
    notice = action_root/"synthetic-combined-notice.txt"
    notice.write_text("SYNTHETIC COMBINED DISTRIBUTIONS, NOT MARKET EVIDENCE",encoding="utf-8")
    events,groups = [],[]
    for code in codes:
        shared = dict(instrument=code,record_session=calendar[15],ex_session=calendar[16],source=notice.name,
            first_public_at="2024-01-02T10:00:00+08:00",vendor_published_at="2024-01-02T10:01:00+08:00",
            system_observed_at="2024-01-02T10:02:00+08:00")
        events.extend([cash_event(event_id="cash-"+code,credit_session=calendar[20],
                                 gross_cash_per_raw_share="0.10",tax_per_raw_share_scenario="0.02",**shared),
                       bonus_event(event_id="bonus-"+code,credit_session=calendar[17],tradable_session=calendar[18],
                                   share_multiplier_numerator=11,share_multiplier_denominator=10,**shared)])
        groups.append(dict(distribution_id="distribution-"+code,event_ids=["cash-"+code,"bonus-"+code],
            quantity_basis="RECORD_CLOSE_RAW_SHARES_BEFORE_ALL_DISTRIBUTION_LEGS",
            reference_mark_policy="SUBTRACT_GROSS_CASH_THEN_DIVIDE_SHARE_MULTIPLIER"))
    document = dict(schema_version="qtrade.personal-corporate-actions.v2",purpose="SOFTWARE_VALIDATION_ONLY",
        price_basis=BASIS,tax_policy="EXPLICIT_PER_EVENT_RESEARCH_SCENARIO_NOT_PERSONAL_TAX_VERIFICATION",
        files={notice.name:{"bytes":notice.stat().st_size,"sha256":file_hash(notice)}},events=events,distributions=groups)
    if source_explicit:
        document["schema_version"]="qtrade.personal-corporate-actions.v3"
        document["references"]=[]
        for group in groups:
            group["reference_mark_policy"]="SOURCE_EXPLICIT_REFERENCE_INPUTS_BY_EVENT_SET"
            document["references"].append({"reference_id":"reference-"+group["distribution_id"],
                "event_ids":group["event_ids"],"basis":"SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE",
                "participating_raw_shares":99,"total_issued_raw_shares":100,
                "cash_per_total_issued_share":"0.099000","share_multiplier":"1.099000",
                "coefficient_rounding":"HALF_UP_DECIMAL_PLACES","coefficient_decimal_places":6,
                "reference_price_rounding":"HALF_UP_FEN","source":notice.name})
    action_path = action_root/"corporate-actions.json"
    action_path.write_text(json.dumps(document),encoding="utf-8")
    quotes = pd.read_parquet(root/"quotes.parquet")
    for code in codes:
        for field in ("open","high","low","close","vwap","amount"):
            values = np.full(len(calendar),2e8 if field=="amount" else 20,dtype="float32")
            after=18.11 if source_explicit else (20-0.1)/1.1
            values[16:] = after*(1e7 if field=="amount" else 1)
            np.array([0,*values],dtype="<f4").tofile(root/"provider/features"/code.lower()/(field+".day.bin"))
            for index in range(16,len(calendar)):
                quotes.loc[(code,pd.Timestamp(calendar[index])),"$"+field] = float(values[index])
    quotes.to_parquet(root/"quotes.parquet")
    manifest_path = root/"execution-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["corporate_actions"] = {"sha256":file_hash(action_path)}
    manifest["files"] = inventory(root,excluded=("execution-manifest.json",))
    manifest["execution_id"] = digest({key:value for key,value in manifest.items() if key != "execution_id"})
    manifest_path.write_text(json.dumps(manifest))
    task["execution_id"] = manifest["execution_id"]
    input_before = inventory(root)
    output = scope.runtime_root/"compound-task-output"
    result = run_task(task,output,scope)
    valid_accounting = json.loads((output/"valid/accounting.json").read_text())
    test_accounting = json.loads((output/"test/accounting.json").read_text())
    assert valid_accounting["daily"][-1]["dividend_receivable_cny"] > 0
    assert valid_accounting["compound_reference_mark_groups_checked"] > 0
    assert (valid_accounting["source_reference_mark_groups_checked"] > 0) is source_explicit
    assert test_accounting["source_reference_mark_groups_checked"]==0
    assert test_accounting["total_cash_dividend_credits"] == "0.00"
    assert all(row["dividend_receivable_cny"] == 0 for row in test_accounting["daily"])
    valid_scope = result["segments"]["valid"]["corporate_action_scope"]
    test_scope = result["segments"]["test"]["corporate_action_scope"]
    assert len(valid_scope["included_event_ids"]) == len(events)
    assert test_scope["included_event_ids"] == []
    assert set(test_scope["excluded_prior_event_ids"]) == {event["event_id"] for event in events}
    assert result["model_fit_count"] == 1 and result["recorder"]["native_recorder_roundtrip_verified"] is True
    assert result["market_model_fitted_or_predicted"] is result["personal_economic_admission"] is False
    assert inventory(root) == input_before
