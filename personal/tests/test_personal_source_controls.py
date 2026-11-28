"""Original source controls cannot disappear behind a RAW execution factor1."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.data_audit import audit_snapshot
from qtrade.research.personal.label_audit import audit_h5
from qtrade.research.personal.prepared_storage import StorageScope
from qtrade.research.personal.portfolio import run_personal_portfolio
from qtrade.research.personal.exchange import native_source_fingerprint
from test_personal_contract import software_contract
from test_personal_data_audit import fee_scenario
from test_personal_native_execution import market as market,native as native

def put(path,value):path.write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')
def pin(path):return {'sha256':file_hash(path),'bytes':path.stat().st_size}

def fixed_source(case,tmp_path,*,change=True,held=True,lifecycle=None,factor_targets=None,segments=None,change_at=11,lifecycle_at=11):
    root=tmp_path/'fixed-source';(root/'daily').mkdir(parents=True)
    codes=[c[:2].lower()+'.'+c[2:] for c in case.codes];days=case.sessions
    target=case.codes[5] if held else case.codes[6]
    factor_targets=[target] if factor_targets is None else factor_targets
    master=[dict(code=c,type='1',ipoDate='2000-01-01',outDate='') for c in codes]
    put(root/'master.json',{'rows':master});put(root/'calendar.json',{'rows':days})
    segments=segments or {'train':[days[0],days[7]],'valid':[days[8],days[15]],'test':[days[16],days[-1]]}
    contract=dict(schema_version='qtrade.dynamic-pool.v1',instruments=codes,sessions=days,target_instruments=len(codes),
        segments=[dict(name=n,start=a,end=z) for n,(a,z) in segments.items()],master_sha256=file_hash(root/'master.json'),
        calendar_sha256=file_hash(root/'calendar.json'),historical_pit_certified=False,live_trading_enabled=False,execution_admitted=False)
    contract['dataset_id']=digest(contract);put(root/'contract.json',contract)
    for vendor,code in zip(codes,case.codes,strict=True):
        rows=[]
        for i,day in enumerate(days):
            q=case.quotes.loc[(code,pd.Timestamp(day))]
            close=19.0 if change and code in factor_targets and i>=change_at else float(q['$close'])
            factor=2.0 if change and code in factor_targets and i>=change_at else 1.0
            previous=rows[-1]['close'] if rows else close
            row=dict(date=day,instrument=vendor,candidate=True,list_state='LISTED',tradestatus='1',is_st='0',
                raw_valid=True,adjustment_valid=True,feature_valid=True,score_eligible=True,train_eligible=True,
                buy_eligible=True,sell_eligible=True,valuation_eligible=True,exclusion_reasons=[],
                factor=factor,preclose=19.0 if change and code in factor_targets and i==change_at else previous,
                volume=float(q['$volume']),amount=close*float(q['$volume']))
            for field in ['open','high','low','close']:row[field]=close;row['hfq_'+field]=close*factor
            if lifecycle and code==target and i==lifecycle_at:
                row.update(lifecycle)
            rows.append(row)
        pq.write_table(pa.Table.from_pylist(rows),root/'daily'/f'{vendor}.parquet')
    files={p.relative_to(root).as_posix():pin(p) for p in root.rglob('*') if p.is_file()}
    put(root/'manifest.json',dict(schema_version='qtrade.dynamic-pool-manifest.v1',dataset_id=contract['dataset_id'],
        contract_sha256=file_hash(root/'contract.json'),files=files))
    proof=dict(schema_version='qtrade.dynamic-pool-acceptance.v1',state='PASSED',formal_experiments_allowed=True,
        dataset_id=contract['dataset_id'],contract_sha256=file_hash(root/'contract.json'),manifest_sha256=file_hash(root/'manifest.json'),
        historical_pit_certified=False,live_trading_enabled=False,account_action=False,instrument_count=len(codes),
        actual_covered_instruments=len(codes),rows_checked=len(codes)*len(days))
    proof['evidence_sha256']=digest(proof);put(root/'quality-acceptance.json',proof)
    request=dict(schema_version='qtrade.personal-data-audit-request.v1',dataset_root=str(root),
        pins={n:file_hash(root/n) for n in ['contract.json','manifest.json','quality-acceptance.json']},
        start=days[0],end=days[-1],buy_budget_cny='6000',max_buy_gap_fraction='0.10',fee_scenario=fee_scenario(),
        theme_evidence_root=None,theme_evidence_sha256=None,decision_at=None)
    audits=tmp_path/'audits';audits.mkdir();coverage=audit_snapshot(request);put(audits/'coverage.json',coverage)
    labels=audit_h5(audits/'coverage.json',file_hash(audits/'coverage.json'));put(audits/'h5.json',labels)
    proposal=dict(schema_version='qtrade.personal-study-proposal.v1',purpose='PREDECLARED_OBSERVED_HISTORY_RESEARCH_SCENARIO',
        namespace='personal-30k-five-stock',comparison_id='C0',model_id='ridge',feature_set_id='native9',
        processor_recipe_id='zscore_train_cs_rank_label_v1',economics=asdict(software_contract()),segments=segments,
        data_root=str(root),coverage_audit={'path':str(audits/'coverage.json'),'sha256':file_hash(audits/'coverage.json')},
        h5_audit={'path':str(audits/'h5.json'),'sha256':file_hash(audits/'h5.json')},theme_evidence=None,
        theme_budget_mode='C0_UNKNOWN_ALL_NAMES_CORRELATED')
    runtime=tmp_path/'runtime';runtime.mkdir();old=tmp_path/'original-account';old.mkdir()
    scope=StorageScope(runtime,(root,audits),(old,))
    return proposal,scope,target

def inputs(case,proposal,scope):
    from qtrade.research.personal.source_controls import FixedSourceControls,raw_quote_shard
    controls=FixedSourceControls(proposal,scope)
    parts=[];eligibility={}
    for code in case.codes:
        rows=controls.read_symbol(code)
        quotes=raw_quote_shard(rows,case.sessions)
        folder=case.provider/'features'/code.lower()
        for field in quotes:
            np.r_[np.float32(0),quotes[field].to_numpy(dtype='float32')].astype('<f4').tofile(folder/(field[1:]+'.day.bin'))
        quotes['instrument']=code;parts.append(quotes.reset_index().set_index(['instrument','datetime']))
        for day in case.sessions:eligibility[(day,code)]=controls.eligibility_at(rows,code,day)
    return controls,pd.concat(parts).sort_index(),eligibility

def run(case,controls,quotes,eligibility,*,actions=None,output='native-output'):
    return run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,execution_sessions=case.sessions[8:16],
        instruments=case.codes,quotes=quotes,scores=case.scores,eligibility=eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),output=case.root/output,
        action_evidence=actions,source_controls=controls)

def test_hidden_original_factor_change_rejects_before_same_day_orders_or_rights(tmp_path,market):
    case=market();proposal,scope,target=fixed_source(case,tmp_path)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    assert (quotes['$factor'].dropna()==1).all()
    result=run(case,controls,quotes,eligibility)
    assert result['state']=='REJECTED' and result['reason']=='HELD_ACTION_SOURCE_UNKNOWN'
    assert result['accepted_nav'] is result['metrics'] is None
    orders=json.loads((case.root/'native-output/execution-orders.json').read_text())['orders']
    assert not any(o['session']>=case.sessions[11] for o in orders)
    audit=json.loads((case.root/'native-output/source-control-audit.json').read_text())
    assert audit['rejections'][-1]['instrument']==target and audit['rejections'][-1]['original_factor_changed'] is True

def test_unheld_source_gap_is_retained_without_future_filtering_or_rejecting_healthy_path(tmp_path,market):
    case=market();proposal,scope,target=fixed_source(case,tmp_path,held=False)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    result=run(case,controls,quotes,eligibility)
    assert result['state']=='COMPLETE_SOFTWARE_VALIDATION_ONLY'
    assert result['held_source_checks_reconciled'] is True
    audit=json.loads((case.root/'native-output/source-control-audit.json').read_text())
    assert len(audit['instruments'])==7 and audit['potential_factor_transition_count']==1 and audit['rejections']==[]
    assert target in audit['instruments']

@pytest.mark.parametrize('change',['quote','eligibility','subset'])
def test_recomputed_source_binding_rejects_fake_quotes_permissions_and_shrunken_parent(tmp_path,market,change):
    case=market();proposal,scope,_=fixed_source(case,tmp_path,change=False)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    if change=='quote':quotes.loc[(case.codes[0],case.days[9]),'$open']=1.0
    elif change=='eligibility':eligibility[(case.sessions[9],case.codes[0])]['initial_listing']=True
    else:case.codes=case.codes[:5]
    with pytest.raises(ValueError,match='SOURCE_CONTROL_'):
        run(case,controls,quotes,eligibility)
    assert not (case.root/'native-output').exists()

@pytest.mark.parametrize('lifecycle',[
    {'candidate':False,'list_state':'DELISTED'},
    {'tradestatus':None},
    {'raw_valid':False},
    {'adjustment_valid':False,'factor':None},
])
def test_held_unknown_lifecycle_status_mark_or_adjustment_rejects_even_with_finite_execution_quote(tmp_path,market,lifecycle):
    case=market();proposal,scope,_=fixed_source(case,tmp_path,change=False,lifecycle=lifecycle)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    result=run(case,controls,quotes,eligibility)
    assert result['state']=='REJECTED' and result['accepted_nav'] is None
    assert result['reason'].startswith('HELD_SOURCE_')

def test_supported_observed_action_passes_source_reference_and_independent_native_accounting(tmp_path,market):
    from test_personal_observed_sources import historical_actions,write_json
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from qtrade.research.personal.account_scope import flat_account_view
    case=market();proposal,scope,target=fixed_source(case,tmp_path)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    path,value=historical_actions(tmp_path,date='2023-12-29')
    value['events'][0].update(instrument=target,record_session=case.sessions[10],ex_session=case.sessions[11],credit_session=case.sessions[13])
    write_json(path,value);evidence=ActionEvidence(path.parent,file_hash(path),case.sessions)
    result=run(case,controls,quotes,eligibility,actions=flat_account_view(evidence,case.sessions,case.sessions[8:16]))
    assert result['state']=='COMPLETE_SOFTWARE_VALIDATION_ONLY' and result['held_source_checks_reconciled'] is True
    accounting=json.loads((case.root/'native-output/accounting.json').read_text())
    assert accounting['cash_shares_nav_cost_turnover_reconciled'] is True and float(accounting['total_cash_dividend_credits'])>0
    audit=json.loads((case.root/'native-output/source-control-audit.json').read_text())
    reference=[r for d in audit['sessions'] for r in d['checks'] if r.get('reference_mark_checked')]
    assert len(reference)==1 and reference[0]['derived_reference_cny']=='19.00'

def test_original_changed_after_reader_construction_cannot_pass_from_cached_rows(tmp_path,market):
    case=market();proposal,scope,_=fixed_source(case,tmp_path,change=False)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    p=Path(proposal['data_root'])/'daily/sh.600000.parquet';p.write_bytes(p.read_bytes()+b' changed')
    with pytest.raises(ValueError,match='SOURCE_CONTROL_'):
        run(case,controls,quotes,eligibility)
    assert not (case.root/'native-output').exists()


def test_other_unexplained_stock_blocks_whole_session_before_valid_cash_dividend_credit(tmp_path,market):
    from test_personal_observed_sources import historical_actions,write_json
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from qtrade.research.personal.account_scope import flat_account_view
    case=market();proposal,scope,_=fixed_source(case,tmp_path,factor_targets=['SH600001','SH600005'])
    controls,quotes,eligibility=inputs(case,proposal,scope)
    path,value=historical_actions(tmp_path,date='2023-12-29')
    value['events'][0].update(instrument='SH600001',record_session=case.sessions[10],ex_session=case.sessions[11],credit_session=case.sessions[11])
    write_json(path,value);evidence=ActionEvidence(path.parent,file_hash(path),case.sessions)
    result=run(case,controls,quotes,eligibility,actions=flat_account_view(evidence,case.sessions,case.sessions[8:16]))
    assert result['state']=='REJECTED' and result['context']['instrument']=='SH600005'
    transitions=json.loads((case.root/'native-output/action-transitions.json').read_text())['transitions']
    assert transitions and all(r['session']<case.sessions[11] for r in transitions)
    assert not any(float(r.get('cash_credit_cny',0)) for r in transitions)


def test_unreceived_bonus_right_still_needs_source_when_stock_position_is_empty(tmp_path,market):
    from qtrade.research.personal.native_actions import NativeRawPosition
    from qtrade.research.personal.source_controls import SourceControlRejected
    case=market();proposal,scope,target=fixed_source(case,tmp_path)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    audit=controls.bind(case.sessions,case.codes,quotes,eligibility,[case.sessions[11]])
    position=NativeRawPosition(cash=30000);position.bonus_receivable_shares[target]=50
    position.bonus_receivable_prices[target]=20
    with pytest.raises(SourceControlRejected) as error:
        audit.before_session(case.sessions[11],position,None,None,None)
    assert error.value.context['reason']=='HELD_ACTION_SOURCE_UNKNOWN'
    assert position.bonus_receivable_shares[target]==50 and position.get_cash()==30000


def test_cached_reader_permission_or_pin_mutation_cannot_change_derived_source_identity(tmp_path,market):
    case=market();proposal,scope,_=fixed_source(case,tmp_path,change=False)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    controls.master[case.codes[0]]['ipoDate']=case.sessions[0]
    with pytest.raises(ValueError,match='SOURCE_CONTROL_READER_CHANGED'):
        run(case,controls,quotes,eligibility)


def test_native_reference_rounding_must_match_original_reference_before_credit_mutation(tmp_path,market):
    from test_personal_observed_sources import historical_actions,write_json
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from qtrade.research.personal.native_actions import NativeRawPosition
    from qtrade.research.personal.source_controls import SourceControlRejected
    case=market();proposal,scope,target=fixed_source(case,tmp_path)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    path,value=historical_actions(tmp_path,date='2023-12-29')
    value['events'][0].update(instrument=target,record_session=case.sessions[10],ex_session=case.sessions[11],credit_session=case.sessions[11])
    write_json(path,value);evidence=ActionEvidence(path.parent,file_hash(path),case.sessions)
    audit=controls.bind(case.sessions,case.codes,quotes,eligibility,[case.sessions[11]])
    position=NativeRawPosition(cash=28000,position_dict={target:{'amount':100,'price':20.005}})
    with pytest.raises(SourceControlRejected) as error:
        audit.before_session(case.sessions[11],position,evidence,None,None)
    assert error.value.context['reason']=='HELD_SOURCE_NATIVE_REFERENCE_CONFLICT'
    assert position.get_cash()==28000 and position.get_stock_price(target)==20.005


@pytest.mark.parametrize('finite',[True,False])
def test_confirmed_halt_requires_original_mark_provenance_and_bounded_native_policy(tmp_path,market,finite):
    from qtrade.research.personal.holdings import HoldingPolicy,valuation_source_pin
    case=market()
    lifecycle=dict(tradestatus='0',raw_valid=False,adjustment_valid=False,factor=None,buy_eligible=False,sell_eligible=False)
    if not finite:lifecycle.update({f:None for f in ['open','high','low','close','volume','amount','preclose']})
    proposal,scope,_=fixed_source(case,tmp_path,change=False,lifecycle=lifecycle)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    policy=HoldingPolicy(purpose='SOFTWARE_VALIDATION_ONLY',valuation_policy='CONFIRMED_SUSPENSION_LAST_MARK',
        maximum_stale_sessions=3,maximum_stale_nav_fraction='1',stale_new_risk='BLOCK_UNTIL_HUMAN_RECONCILIATION',
        delisting_policy='REJECT_WITHOUT_VERIFIED_SETTLEMENT',corporate_action_policy='REJECT_UNCERTIFIED_HELD_FACTOR_CHANGE',
        native_valuation_source_sha256=valuation_source_pin())
    result=run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,execution_sessions=case.sessions[8:16],
        instruments=case.codes,quotes=quotes,scores=case.scores,eligibility=eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),output=case.root/'native-output',
        source_controls=controls,holding_policy=policy)
    if finite:assert result['state']=='REJECTED' and result['reason']=='HELD_SOURCE_HALTED_QUOTES_UNVERIFIED'
    else:
        assert result['held_source_checks_reconciled'] is True
        assert result['valuation_diagnostics']['stale_sessions']>0


def test_original_confirmed_halt_blocks_new_risk_before_same_session_decisions(tmp_path,market):
    from test_personal_holdings import policy
    case=market()
    lifecycle=dict(tradestatus='0',raw_valid=False,adjustment_valid=False,factor=None,buy_eligible=False,sell_eligible=False)
    lifecycle.update({f:None for f in ['open','high','low','close','volume','amount','preclose']})
    proposal,scope,_=fixed_source(case,tmp_path,change=False,lifecycle=lifecycle,lifecycle_at=13)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    result=run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,execution_sessions=case.sessions[8:16],
        instruments=case.codes,quotes=quotes,scores=case.scores,eligibility=eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),output=case.root/'native-output',
        source_controls=controls,holding_policy=policy())
    assert result['state']=='COMPLETE_SOFTWARE_VALIDATION_ONLY'
    decisions=json.loads((case.root/'native-output/decisions.json').read_text())['decisions']
    halted=next(r for r in decisions if r['session']==case.sessions[13])
    assert halted['rebalance'] is True and halted['risk_accepts_new'] is False
    assert all(r['risk_accepts_new'] is False for r in decisions if r['session']>=case.sessions[13])


def test_dedicated_readonly_cli_recomputes_full_grid_without_creating_model_or_account(tmp_path,market):
    import subprocess,sys
    case=market();proposal,scope,_=fixed_source(case,tmp_path)
    reference=scope.read_only_roots[1]/'proposal.json';put(reference,proposal)
    value=dict(schema_version='qtrade.personal-source-control-scope.v1',runtime_root=str(scope.runtime_root),
        read_only_roots=[str(p) for p in scope.read_only_roots],protected_roots=[str(p) for p in scope.protected_roots])
    descriptor=tmp_path/'scope.json';put(descriptor,value);output=scope.runtime_root/'raw-grid.json'
    source=Path(__file__).resolve().parents[1]
    command=[sys.executable,'-B',str(source/'scripts/audit_personal_source_controls.py'),'--scope',str(descriptor),
        '--scope-sha256',file_hash(descriptor),'--proposal',str(reference),'--proposal-sha256',file_hash(reference),'--output',str(output)]
    completed=subprocess.run(command,cwd=source,capture_output=True,text=True,timeout=50)
    assert completed.returncode==0,completed.stderr
    report=json.loads(output.read_text())
    assert report['mainboard_instruments']==report['parent_instruments']==7
    assert report['total_instrument_sessions']==175 and len(report['grid'])==7
    assert report['physical_market_preparation_created'] is report['market_model_fitted_or_predicted'] is False
    assert report['source_grid_audit_id']==digest({k:v for k,v in report.items() if k!='source_grid_audit_id'})
    assert not (scope.runtime_root/'model').exists() and not (scope.runtime_root/'orders').exists()


def test_new_risk_requires_current_original_basis_before_native_fill_without_reranking(tmp_path,market):
    case=market();proposal,scope,target=fixed_source(case,tmp_path,change=False,
        lifecycle={'adjustment_valid':False,'factor':None})
    controls,quotes,eligibility=inputs(case,proposal,scope)
    result=run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,execution_sessions=case.sessions[11:16],
        instruments=case.codes,quotes=quotes,scores=case.scores,eligibility=eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),output=case.root/'native-output',
        source_controls=controls)
    assert result['state']=='REJECTED' and result['reason']=='HELD_SOURCE_ADJUSTMENT_UNKNOWN'
    assert result['context']['phase']=='BEFORE_NEW_RISK_FILL' and result['accepted_nav'] is None
    orders=json.loads((case.root/'native-output/execution-orders.json').read_text())['orders']
    assert not any(o['instrument']==target and o['raw_shares']>0 for o in orders)
    decisions=json.loads((case.root/'native-output/decisions.json').read_text())['decisions']
    assert target in decisions[0]['score_selected_before_affordability']


@pytest.mark.parametrize('preclose',[123.0,20.0])
def test_halt_does_not_skip_ex_action_requirements_even_when_tiny_cash_rounds_to_same_mark(tmp_path,market,preclose):
    from test_personal_observed_sources import historical_actions,write_json
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from qtrade.research.personal.account_scope import flat_account_view
    from qtrade.research.personal.holdings import HoldingPolicy,valuation_source_pin
    case=market();lifecycle=dict(tradestatus='0',raw_valid=False,adjustment_valid=False,factor=None,
        buy_eligible=False,sell_eligible=False,preclose=preclose,
        **{f:None for f in ['open','high','low','close','volume','amount']})
    proposal,scope,target=fixed_source(case,tmp_path,change=False,lifecycle=lifecycle)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    path,value=historical_actions(tmp_path,date='2023-12-29')
    value['events'][0].update(instrument=target,record_session=case.sessions[10],ex_session=case.sessions[11],
        credit_session=case.sessions[11],gross_cash_per_raw_share='0.001',tax_per_raw_share_scenario='0')
    value['references'][0].update(cash_per_total_issued_share='0.001',coefficient_decimal_places=3)
    write_json(path,value);evidence=ActionEvidence(path.parent,file_hash(path),case.sessions)
    policy=HoldingPolicy(purpose='SOFTWARE_VALIDATION_ONLY',valuation_policy='CONFIRMED_SUSPENSION_LAST_MARK',
        maximum_stale_sessions=3,maximum_stale_nav_fraction='1',stale_new_risk='BLOCK_UNTIL_HUMAN_RECONCILIATION',
        delisting_policy='REJECT_WITHOUT_VERIFIED_SETTLEMENT',corporate_action_policy='REJECT_UNCERTIFIED_HELD_FACTOR_CHANGE',
        native_valuation_source_sha256=valuation_source_pin())
    result=run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,execution_sessions=case.sessions[8:16],
        instruments=case.codes,quotes=quotes,scores=case.scores,eligibility=eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),output=case.root/'native-output',
        source_controls=controls,holding_policy=policy,action_evidence=flat_account_view(evidence,case.sessions,case.sessions[8:16]))
    assert result['state']=='REJECTED' and result['reason']=='HELD_SOURCE_HALTED_ACTION_UNSUPPORTED'
    assert result['accepted_nav'] is None
    transitions=json.loads((case.root/'native-output/action-transitions.json').read_text())['transitions']
    assert all(r['session']<case.sessions[11] for r in transitions)


def test_every_actual_new_fill_and_daily_closing_name_has_independent_source_coverage(tmp_path,market):
    case=market();proposal,scope,_=fixed_source(case,tmp_path,change=False)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    result=run(case,controls,quotes,eligibility)
    assert result['held_source_checks_reconciled'] is True
    audit=json.loads((case.root/'native-output/source-control-audit.json').read_text())
    orders=json.loads((case.root/'native-output/execution-orders.json').read_text())['orders']
    positions=json.loads((case.root/'native-output/positions.json').read_text())['positions']
    for day,snapshot in zip(audit['sessions'],positions,strict=True):
        bought=[o for o in orders if o['session']==day['session'] and o['direction']==1 and o['raw_shares']>0]
        assert {(o['order_id'],o['instrument'],o['raw_shares']) for o in bought}=={
            (r['order_id'],r['instrument'],r['raw_shares']) for r in day['new_risk_checks']}
        assert day['positive_names_at_close']==sorted(c for c,q in snapshot['holdings'].items() if q>0)
        assert set(day['positive_names_at_close'])<=set(r['instrument'] for r in day['close_checks'])


def test_missing_new_risk_callback_cannot_be_laundered_by_end_of_day_or_next_valid_basis(tmp_path,market,monkeypatch):
    from qtrade.research.personal.source_controls import SourceControlAudit
    case=market();proposal,scope,_=fixed_source(case,tmp_path,change=False)
    controls,quotes,eligibility=inputs(case,proposal,scope)
    monkeypatch.setattr(SourceControlAudit,'before_buy',lambda *args,**kwargs:None,raising=False)
    result=run(case,controls,quotes,eligibility)
    assert result['state']=='REJECTED' and result['reason']=='HELD_SOURCE_NEW_RISK_NOT_CHECKED'
    assert result['accepted_nav'] is None
