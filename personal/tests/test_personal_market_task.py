"""Observed-market contract exercised on explicitly synthetic original fixtures."""
from copy import deepcopy
import json
from dataclasses import asdict
import pandas as pd
import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import PersonalContract
from qtrade.research.personal.exchange import native_source_fingerprint
from qtrade.research.personal.market_preparation import PURPOSE,build_market_preparation
from qtrade.research.personal.market_task import (
    SCHEMA,economic_path,run_market_task,source_pins,validate_market_task,
)
from qtrade.research.personal.source_controls import FixedSourceControls
from qtrade.research.personal.tasks import model_runtime
from test_personal_market_preparation import fixture,REVISION
from test_personal_native_execution import market as market,native as native
from test_personal_source_controls import put


def task_case(market,tmp_path,*,native_pins=True,**kwargs):
    case,source,scope,boundary=fixture(market,tmp_path,**kwargs)
    proposal=deepcopy(source.proposal)
    if native_pins:proposal['economics']['native_source_sha256']=native_source_fingerprint()
    source=FixedSourceControls(proposal,scope);output=scope.runtime_root/'market-prep'
    receipt=build_market_preparation(source,output,scope,boundary_calendar=boundary,
        boundary_sha256=file_hash(boundary),source_revision=REVISION)
    task=dict(schema_version=SCHEMA,purpose=PURPOSE,namespace='personal-30k-five-stock',comparison_id='C0',
        model_id='ridge',feature_set_id='native9',processor_recipe_id='zscore_train_cs_rank_label_v1',
        preparation_root=str(output),preparation_id=receipt['market_preparation_id'],execution_segments=['valid','test'],
        corporate_actions=None,holding_policy=None,source_sha256=source_pins(),model_runtime=model_runtime())
    return case,source,scope,task


def test_original_bound_market_task_fits_once_restores_same_predictions_runs_independent_flat_paths_and_records(tmp_path,market):
    _,source,scope,task=task_case(market,tmp_path);output=scope.runtime_root/'market-task-output'
    result=run_market_task(task,output,scope)
    assert result['model_fit_count']==1 and result['safe_model_restore_predictions_match'] is True
    assert result['conditional_diagnostic_task_admitted'] is result['personal_economic_admission'] is True
    assert result['market_model_fitted_or_predicted'] is result['market_portfolio_run'] is True
    assert result['historical_pit_certified'] is result['profit_or_alpha_certified'] is result['paper_admission'] is False
    assert result['recorder']['native_recorder_roundtrip_verified'] is True
    for segment,path in result['segments'].items():
        assert path['state']=='PATH_ECONOMIC_VALIDATION_PASSED' and path['scenario_only'] is True
        checked=json.loads((output/segment/'source-control-audit.json').read_text())
        assert checked['sessions'][0]['positive_names_before_changes']==[]
        contract=json.loads((output/segment/'contract.json').read_text())
        assert contract['schema_version']=='qtrade.personal-observed-market-economic-contract.v1'
        assert contract['purpose']==PURPOSE and contract['initial_cash_cny']=='30000'
    predictions=pd.read_parquet(output/'predictions.parquet')
    assert len(predictions)==result['prediction_rows'] and len(source.instruments)==7


@pytest.mark.parametrize('change',['software_schema','source','preparation','risk_forgery'])
def test_old_task_changed_sources_preparation_identity_or_editable_admission_flag_reject_before_model(tmp_path,market,change):
    _,_,scope,task=task_case(market,tmp_path)
    if change=='software_schema':task['schema_version']='qtrade.personal-h5-task-software.v2'
    elif change=='source':task['source_sha256']['src/qtrade/research/personal/market_task.py']='0'*64
    elif change=='preparation':task['preparation_id']='0'*64
    else:task['personal_economic_admission']=True
    with pytest.raises(ValueError):run_market_task(task,scope.runtime_root/'market-task-output',scope)
    assert not (scope.runtime_root/'market-task-output').exists()


def test_market_contract_does_not_open_old_software_contract_purpose(tmp_path,market):
    _,_,scope,task=task_case(market,tmp_path)
    admitted=validate_market_task(task,scope);contract=admitted['contract']
    assert contract.purpose==PURPOSE
    with pytest.raises(ValueError,match='NO_RESEARCH_OR_ACCOUNT_ADMISSION'):PersonalContract(**asdict(contract))


def test_changed_nav_cannot_be_laundered_by_matching_risk_and_report_or_complete_boolean(tmp_path,market):
    _,source,scope,task=task_case(market,tmp_path);task['execution_segments']=['valid']
    output=scope.runtime_root/'market-task-output';run_market_task(task,output,scope)
    admitted=validate_market_task(task,scope);root=output/'valid';component=json.loads((root/'summary.json').read_text())
    positions=json.loads((root/'positions.json').read_text());risk=json.loads((root/'risk.json').read_text())
    frame=pd.read_parquet(root/'report.parquet')
    for snapshot,observation in zip(positions['positions'],risk['observations'],strict=True):
        snapshot['net_asset_value']=26000;observation['nav']='26000'
    frame['account']=26000;frame.to_parquet(root/'report.parquet');put(root/'positions.json',positions);put(root/'risk.json',risk)
    a,z=source.proposal['segments']['valid'];sessions=[d for d in source.calendar if a<=d<=z]
    with pytest.raises(ValueError,match='ACCOUNTING_'):
        economic_path(root,component,sessions,admitted['contract'],source_controls=source)


@pytest.mark.parametrize('change',['quote_hash','quote_days','policy'])
def test_resealed_price_precision_receipt_must_match_bound_originals(tmp_path,market,change):
    from qtrade.research.personal.contract import digest
    _,source,scope,task=task_case(market,tmp_path);task['execution_segments']=['valid']
    output=scope.runtime_root/'market-task-output';run_market_task(task,output,scope)
    admitted=validate_market_task(task,scope);root=output/'valid';component=json.loads((root/'summary.json').read_text())
    precision=json.loads((root/'raw-price-precision.json').read_text())
    if change=='quote_hash':precision['execution_quote_values_sha256']='0'*64
    elif change=='quote_days':precision['quote_days']=precision['quote_days'][1:]
    else:precision['off_tick_or_unknown_original_not_rounded']=False
    precision['price_precision_id']=digest({k:v for k,v in precision.items() if k not in {'price_precision_id','source_sha256'}})
    component['source_raw_price_precision_id']=precision['price_precision_id'];put(root/'raw-price-precision.json',precision)
    shares=json.loads((root/'raw-share-mapping.json').read_text());shares['price_precision_id']=precision['price_precision_id']
    shares['raw_share_mapping_id']=digest({k:v for k,v in shares.items() if k!='raw_share_mapping_id'})
    component['source_raw_share_mapping_id']=shares['raw_share_mapping_id'];put(root/'raw-share-mapping.json',shares)
    a,z=source.proposal['segments']['valid'];sessions=[d for d in source.calendar if a<=d<=z]
    with pytest.raises(ValueError,match='MARKET_PATH_REBUILT_RAW_PRICE_PRECISION'):
        economic_path(root,component,sessions,admitted['contract'],source_controls=source)


@pytest.mark.parametrize('change',['raw_quantity','fifo_quantity','native_fraction','schema'])
def test_resealed_raw_share_mapping_cannot_change_registered_quantities(tmp_path,market,change):
    from qtrade.research.personal.contract import digest
    _,source,scope,task=task_case(market,tmp_path);task['execution_segments']=['valid']
    output=scope.runtime_root/'market-task-output';run_market_task(task,output,scope)
    admitted=validate_market_task(task,scope);root=output/'valid';component=json.loads((root/'summary.json').read_text())
    shares=json.loads((root/'raw-share-mapping.json').read_text())
    row=next(r for r in shares['sessions'] if r['raw_holdings']);code=next(iter(row['raw_holdings']))
    if change=='raw_quantity':row['raw_holdings'][code]+=1
    elif change=='fifo_quantity':row['fifo_raw_holdings'][code]+=1
    elif change=='native_fraction':row['native_holdings'][code]+=.25
    else:shares['schema_version']='qtrade.personal-unknown-mapping.v99'
    shares['raw_share_mapping_id']=digest({k:v for k,v in shares.items() if k!='raw_share_mapping_id'})
    component['source_raw_share_mapping_id']=shares['raw_share_mapping_id'];put(root/'raw-share-mapping.json',shares)
    a,z=source.proposal['segments']['valid'];sessions=[d for d in source.calendar if a<=d<=z]
    with pytest.raises(ValueError,match='NATIVE_RAW_SHARE_MAPPING|REGISTERED_RAW_SHARE_REPLAY|NONINTEGER_RAW_HOLDING'):
        economic_path(root,component,sessions,admitted['contract'],source_controls=source)


def test_actual_gap_loss_above_ten_percent_rejects_economic_candidate_despite_complete_native_account(tmp_path,market):
    _,_,scope,task=task_case(market,tmp_path,shock=True);task['execution_segments']=['valid']
    output=scope.runtime_root/'market-task-output';accepted=run_market_task(task,output,scope)
    result=accepted['segments']['valid']
    assert result['state']=='REJECTED_DRAWDOWN_BUDGET' and result['personal_economic_admission'] is False
    assert result['accepted_nav'] is None and result['metrics']['maximum_drawdown']>=.10
    assert accepted['personal_economic_admission'] is False
    assert (output/'valid/accounting.json').exists() and accepted['recorder']['native_recorder_roundtrip_verified'] is True


def test_actual_held_jump_without_bound_notice_retains_rejected_path_predictions_and_native_recorder(tmp_path,market):
    case,_,scope,task=task_case(market,tmp_path,factor_jump=True);task['execution_segments']=['valid']
    output=scope.runtime_root/'market-task-output';result=run_market_task(task,output,scope)
    path=result['segments']['valid']
    assert path['state']=='REJECTED_ACTUAL_PATH' and path['reason']=='HELD_ACTION_SOURCE_UNKNOWN'
    assert path['metrics'] is path['accepted_nav'] is None and result['personal_economic_admission'] is False
    orders=json.loads((output/'valid/execution-orders.json').read_text())['orders']
    assert orders and all(o['session']<case.sessions[83] for o in orders)
    assert (output/'predictions.parquet').exists() and result['safe_model_restore_predictions_match'] is True
    assert result['recorder']['native_recorder_roundtrip_verified'] is True


def test_market_task_dedicated_cli_checks_task_pin_and_uses_fresh_isolated_output(tmp_path,market):
    import subprocess,sys
    from pathlib import Path
    _,_,scope,task=task_case(market,tmp_path);task['execution_segments']=['valid']
    path=scope.read_only_roots[1]/'task.json';put(path,task)
    descriptor=scope.read_only_roots[1]/'task-scope.json';output=scope.runtime_root/'cli-market-task'
    put(descriptor,dict(schema_version='qtrade.personal-market-task-scope.v1',runtime_root=str(scope.runtime_root),
        read_only_roots=[str(p) for p in scope.read_only_roots],protected_roots=[str(p) for p in scope.protected_roots]))
    source=Path(__file__).resolve().parents[1]
    command=[sys.executable,'-B',str(source/'scripts/run_personal_market_task.py'),
        '--scope',str(descriptor),'--scope-sha256',file_hash(descriptor),'--task',str(path),
        '--task-sha256',file_hash(path),'--output',str(output)]
    completed=subprocess.run(command,cwd=source,capture_output=True,text=True,timeout=60)
    assert completed.returncode==0,completed.stderr
    accepted=json.loads((output/'acceptance.json').read_text())
    assert accepted['model_fit_count']==1 and accepted['recorder']['native_recorder_roundtrip_verified'] is True
    assert accepted['live_trading_enabled'] is False and not (output/'broker').exists()


def test_native_execution_source_mismatch_rejects_before_model_fit_or_output(tmp_path,market):
    _,_,scope,task=task_case(market,tmp_path,native_pins=False)
    with pytest.raises(ValueError,match='MARKET_TASK_NATIVE_EXECUTION_PINS'):
        run_market_task(task,scope.runtime_root/'market-task-output',scope)
    assert not (scope.runtime_root/'market-task-output').exists()


def test_synchronously_forged_empty_holdings_and_cash_cannot_invent_profit_without_trade_replay(tmp_path,market):
    from qtrade.research.personal.contract import digest
    _,source,scope,task=task_case(market,tmp_path);task['execution_segments']=['valid']
    output=scope.runtime_root/'market-task-output';run_market_task(task,output,scope)
    admitted=validate_market_task(task,scope);root=output/'valid';component=json.loads((root/'summary.json').read_text())
    positions=json.loads((root/'positions.json').read_text());risk=json.loads((root/'risk.json').read_text())
    audit=json.loads((root/'source-control-audit.json').read_text());ledger=json.loads((root/'accounting.json').read_text())
    shares=json.loads((root/'raw-share-mapping.json').read_text())
    report=pd.read_parquet(root/'report.parquet');report['account']=35000
    for snapshot,observation,checked,daily in zip(positions['positions'],risk['observations'],audit['sessions'],ledger['daily'],strict=True):
        snapshot.update(holdings={},close_prices={},market_value=0,cash=35000,net_asset_value=35000)
        observation.update(nav='35000',high_water='35000',drawdown='0')
        checked.update(positive_names_at_close=[],close_checks=[])
        daily.update(closing_nav=35000,closing_cash=35000)
    for row in shares['sessions']:row.update(native_holdings={},raw_holdings={},fifo_raw_holdings={})
    shares['raw_share_mapping_id']=digest({k:v for k,v in shares.items() if k!='raw_share_mapping_id'})
    component['source_raw_share_mapping_id']=shares['raw_share_mapping_id'];put(root/'raw-share-mapping.json',shares)
    audit['source_control_audit_id']=digest({k:v for k,v in audit.items() if k!='source_control_audit_id'})
    component['source_control_audit_id']=audit['source_control_audit_id']
    for name,value in [('positions.json',positions),('risk.json',risk),('accounting.json',ledger),('source-control-audit.json',audit)]:put(root/name,value)
    report.to_parquet(root/'report.parquet')
    a,z=source.proposal['segments']['valid'];sessions=[d for d in source.calendar if a<=d<=z]
    with pytest.raises(ValueError,match='ACCOUNTING_'):
        economic_path(root,component,sessions,admitted['contract'],source_controls=source)


def test_observed_cash_rights_replay_uses_bound_terms_records_and_native_transitions(tmp_path,market):
    from dataclasses import fields
    from test_personal_source_controls import fixed_source,inputs
    from test_personal_observed_sources import historical_actions,write_json
    from test_personal_contract import software_contract
    from qtrade.research.personal.account_scope import flat_account_view
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from qtrade.research.personal.market_task import MarketContract
    from qtrade.research.personal.portfolio import run_personal_portfolio
    case=market();proposal,scope,target=fixed_source(case,tmp_path)
    source,quotes,eligibility=inputs(case,proposal,scope)
    path,value=historical_actions(tmp_path,date='2023-12-29')
    value['events'][0].update(instrument=target,record_session=case.sessions[10],ex_session=case.sessions[11],credit_session=case.sessions[13])
    write_json(path,value);evidence=ActionEvidence(path.parent,file_hash(path),case.sessions)
    sessions=case.sessions[8:16];actions=flat_account_view(evidence,case.sessions,sessions)
    base=software_contract(native_source_sha256=native_source_fingerprint())
    contract=MarketContract(**{**{f.name:getattr(base,f.name) for f in fields(PersonalContract)},'purpose':PURPOSE})
    output=scope.runtime_root/'cash-path'
    result=run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,execution_sessions=sessions,
        instruments=case.codes,quotes=quotes,scores=case.scores,eligibility=eligibility,themes=case.themes,
        contract=contract,output=output,source_controls=source,action_evidence=actions)
    accepted=economic_path(output,result,sessions,contract,source_controls=source,actions=actions)
    assert accepted['personal_economic_admission'] is True
    accounting=json.loads((output/'accounting.json').read_text())
    assert float(accounting['total_cash_dividend_credits'])>0


def test_resealed_source_factor_receipt_is_checked_against_originals_instead_of_trusted_by_hash(tmp_path,market):
    from qtrade.research.personal.contract import digest
    _,source,scope,task=task_case(market,tmp_path);task['execution_segments']=['valid']
    output=scope.runtime_root/'market-task-output';run_market_task(task,output,scope)
    admitted=validate_market_task(task,scope);root=output/'valid'
    component=json.loads((root/'summary.json').read_text());audit=json.loads((root/'source-control-audit.json').read_text())
    next(r for d in audit['sessions'] for r in d['new_risk_checks'])['original_factor']=999.0
    audit['source_control_audit_id']=digest({k:v for k,v in audit.items() if k!='source_control_audit_id'})
    component['source_control_audit_id']=audit['source_control_audit_id'];put(root/'source-control-audit.json',audit)
    a,z=source.proposal['segments']['valid'];sessions=[d for d in source.calendar if a<=d<=z]
    with pytest.raises(ValueError,match='MARKET_PATH_ORIGINAL_SOURCE_REPLAY'):
        economic_path(root,component,sessions,admitted['contract'],source_controls=source)
