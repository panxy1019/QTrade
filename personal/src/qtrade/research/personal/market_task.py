"""Conditional C0 observed-history task, with separately measured path admission.

The market wrapper consumes original-bound preparations, never software input
manifests. Model, execution and accounting algorithms remain existing native
components. A complete historical path is not a profitable-strategy, PIT, PAPER
or broker authorization; all supplied personal economics remain scenarios.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict,fields
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

from qtrade.research import library_factors
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import components
from qtrade.research.qlib_core.contract import inventory,read_json,write_once

from .account_scope import flat_account_view
from .contract import PersonalContract,digest
from .corporate_actions import ActionEvidence
from .fees import require
from .exchange import FifoLedger,integer_raw_shares,native_source_fingerprint
from .holdings import HoldingPolicy
from .identity import disjoint
from .market_preparation import PURPOSE,load_market_preparation
from .observed_sources import MODE
from .portfolio import run_personal_portfolio
from .prepared_storage import StorageScope
from .source_controls import FixedSourceControls,SourceControlAudit,raw_quote_shard
from .raw_price_precision import SCHEMA as PRICE_SCHEMA,OriginalRawPriceView
from .study import economic_contract
from .tasks import model_runtime

SCHEMA='qtrade.personal-observed-market-h5-task.v1'
REGULATORY_SCHEMA='qtrade.personal-observed-market-h5-task.v2'
REGULATORY_NAMESPACE='personal-30k-five-stock-regulatory-risk-v1'
FIELDS={'schema_version','purpose','namespace','comparison_id','model_id','feature_set_id','processor_recipe_id',
        'preparation_root','preparation_id','execution_segments','corporate_actions','holding_policy',
        'source_sha256','model_runtime'}


class MarketContract(PersonalContract):
    def __post_init__(self) -> None:
        require(self.purpose==PURPOSE,'MARKET_CONTRACT_INFORMATION_MODE')
        # Closed, unchanged economic/fee/risk algorithms; the component's old
        # software purpose stays closed when it is used through the old entry.
        values={f.name:getattr(self,f.name) for f in fields(PersonalContract)}
        PersonalContract(**{**values,'purpose':'SOFTWARE_VALIDATION_ONLY'})
        require(self.fees.status==self.risk.status=='RESEARCH_SCENARIO','MARKET_CONTRACT_EXPLICIT_SCENARIOS')

    def descriptor(self) -> dict[str,Any]:
        values={f.name:getattr(self,f.name) for f in fields(PersonalContract)}
        component=PersonalContract(**{**values,'purpose':'SOFTWARE_VALIDATION_ONLY'})
        return {**component.descriptor(),'schema_version':'qtrade.personal-observed-market-economic-contract.v1',
                **asdict(self),'original_source_controls_required':True,'historical_pit_certified':False,
                'raw_price_precision':'BOUND_ORIGINAL_RAW_CENT_PRICES_AND_NOTIONAL_V1',
                'complete_corporate_action_coverage_certified':False,'conditional_path_economic_check_required':True}


def source_pins() -> dict[str,str]:
    from .tasks import source_pins as component_sources
    root=Path(__file__).resolve().parents[4]
    names=['src/qtrade/research/personal/market_task.py','src/qtrade/research/personal/market_preparation.py',
           'scripts/prepare_personal_market.py','scripts/run_personal_market_task.py']
    return {**component_sources(),**{n:file_hash(root/n) for n in names}}


def validate_market_task(value: dict[str,Any],scope: StorageScope) -> dict[str,Any]:
    require(type(value) is dict, 'MARKET_TASK_CLOSED_FIELDS')
    regulatory = value.get('schema_version') == REGULATORY_SCHEMA
    require(set(value)==(FIELDS|{'regulatory_risk'} if regulatory else FIELDS) and
            value['schema_version']==(REGULATORY_SCHEMA if regulatory else SCHEMA) and
            value['purpose']==PURPOSE and value['namespace']==(REGULATORY_NAMESPACE if regulatory else 'personal-30k-five-stock') and
            value['comparison_id']=='C0' and value['model_id']=='ridge' and value['feature_set_id']=='native9' and
            value['processor_recipe_id']=='zscore_train_cs_rank_label_v1' and
            value['execution_segments'] in (['valid'],['test'],['valid','test']), 'MARKET_TASK_CLOSED_FIELDS')
    require(value['source_sha256']==source_pins() and value['model_runtime']==model_runtime(),'MARKET_TASK_CODE_OR_RUNTIME_CHANGED')
    regulatory_evidence = None
    if regulatory:
        from .regulatory_risk import RegulatoryEvidence
        reference = value['regulatory_risk']
        require(type(reference) is dict and set(reference)=={'root','sha256'},'MARKET_TASK_REGULATORY_REFERENCE')
        regulatory_evidence = RegulatoryEvidence(scope.input_path(Path(reference['root'])), reference['sha256'])
    root=scope.input_path(Path(value['preparation_root']));manifest=read_json(root/'market-preparation.json')
    controls=FixedSourceControls(manifest['proposal'],scope)
    loaded=load_market_preparation(root,value['preparation_id'],controls,scope)
    require(controls.proposal['comparison_id']=='C0' and
            controls.proposal['theme_budget_mode']=='C0_UNKNOWN_ALL_NAMES_CORRELATED','MARKET_TASK_C0_UNKNOWN_CORRELATION')
    component_contract=economic_contract(controls.proposal['economics'])
    economics={f.name:getattr(component_contract,f.name) for f in fields(PersonalContract)}
    contract=MarketContract(**{**economics,'purpose':PURPOSE})
    require(contract.topk==5,'MARKET_TASK_TOP5')
    require(contract.native_source_sha256==native_source_fingerprint(),'MARKET_TASK_NATIVE_EXECUTION_PINS')
    for segment in value['execution_segments']:
        a,z=controls.proposal['segments'][segment];days=[d for d in controls.calendar if a<=d<=z]
        require(days and days[0]>controls.calendar[0],'MARKET_TASK_EXECUTION_RANGE')
        for day in days:contract.fees.calculate('0',1,day)
    reference=value['corporate_actions'];actions=None
    if reference is not None:
        require(type(reference) is dict and set(reference)=={'root','sha256'},'MARKET_TASK_ACTION_REFERENCE')
        actions=ActionEvidence(scope.input_path(Path(reference['root'])),reference['sha256'],controls.calendar)
        require(actions.information_mode==MODE,'MARKET_TASK_OBSERVED_ACTIONS_REQUIRED')
    policy=value['holding_policy']
    if policy is not None:
        require(type(policy) is dict and set(policy)=={f.name for f in fields(HoldingPolicy)},'MARKET_TASK_HOLDING_FIELDS')
        policy=HoldingPolicy(**policy)
    return dict(task_id=digest(value),loaded=loaded,source=controls,contract=contract,actions=actions,holding_policy=policy,
                regulatory_evidence=regulatory_evidence)


def economic_path(root: Path,result: dict[str,Any],sessions: list[str],contract: MarketContract,*,
                  source_controls: FixedSourceControls,actions: ActionEvidence | None = None,
                  holding_policy: HoldingPolicy | None = None, regulatory_evidence: Any = None) -> dict[str,Any]:
    """Recompute admission from completed native files, not an editable boolean."""
    import math
    import pandas as pd
    if result.get('state')!='COMPLETE_SOFTWARE_VALIDATION_ONLY':
        return dict(state='REJECTED_ACTUAL_PATH',reason=result.get('reason','NATIVE_PATH_NOT_COMPLETE'),
                    context=result.get('context'),metrics=None,accepted_nav=None,personal_economic_admission=False)
    if regulatory_evidence is None:
        require('regulatory_guard_id' not in result and not (root/'regulatory-risk-audit.json').exists(),
                'MARKET_PATH_REGULATORY_EVIDENCE_REQUIRED')
    else:
        from .regulatory_risk import RegulatoryGuard, SPEC_SHA256, reconcile_regulatory_risk
        guard = RegulatoryGuard(regulatory_evidence,source_controls.calendar,sessions)
        require(result.get('regulatory_guard_id')==guard.identity and
                result.get('regulatory_evidence_id')==regulatory_evidence.identity and
                result.get('regulatory_evidence_sha256')==regulatory_evidence.expected_sha256 and
                result.get('regulatory_research_spec_sha256')==SPEC_SHA256 and
                result.get('regulatory_checks_reconciled') is True and
                result.get('personal_source_sha256',{}).get('regulatory_risk.py')==file_hash(Path(__file__).with_name('regulatory_risk.py')),
                'MARKET_PATH_REGULATORY_IDENTITY')
        replay = reconcile_regulatory_risk(root,regulatory_evidence,source_controls.calendar,sessions)
        require(read_json(root/'regulatory-risk-reconciliation.json')==replay,'MARKET_PATH_REGULATORY_REPLAY')
    source=read_json(root/'source-control-audit.json');accounting=read_json(root/'accounting.json')
    precision=read_json(root/'raw-price-precision.json')
    precision_body={k:v for k,v in precision.items() if k not in {'price_precision_id','source_sha256'}}
    require(precision['schema_version']==PRICE_SCHEMA and precision['price_precision_id']==digest(precision_body) and
            precision['source_controls_id']==source_controls.identity and
            precision['source_pins_id']==digest(source_controls.pins) and
            result.get('source_raw_price_precision_id')==precision['price_precision_id'] and
            result.get('source_raw_cent_prices_and_notional_verified') is True,
            'MARKET_PATH_ORIGINAL_RAW_CENT_PRICE_PRECISION')
    source_root=Path(__file__).resolve().parents[4]
    price_source='src/qtrade/research/personal/raw_price_precision.py'
    require(precision['source_sha256']=={price_source:file_hash(source_root/price_source)},
            'MARKET_PATH_RAW_PRICE_PRECISION_SOURCE')
    raw_shares=read_json(root/'raw-share-mapping.json')
    require(raw_shares['schema_version']=='qtrade.personal-source-raw-share-mapping.v1' and raw_shares['live_trading_enabled'] is False and
            raw_shares['raw_share_mapping_id']==digest({k:v for k,v in raw_shares.items() if k!='raw_share_mapping_id'}) and
            raw_shares['price_precision_id']==precision['price_precision_id'] and
            raw_shares['source_controls_id']==source_controls.identity and
            raw_shares['source_sha256']==precision['source_sha256'] and
            raw_shares['mapping_function']=='qtrade.research.personal.exchange.integer_raw_shares' and
            raw_shares['native_position_amounts_modified'] is False and raw_shares['native_completed_closes_only'] is True and
            result.get('source_raw_share_mapping_verified') is True and
            result.get('source_raw_share_mapping_id')==raw_shares['raw_share_mapping_id'] and
            [row['session'] for row in raw_shares['sessions']]==sessions,
            'MARKET_PATH_NATIVE_RAW_SHARE_MAPPING')
    source_controls.verify_unchanged()
    require(source['source_controls_id']==result['source_controls_id']==source_controls.identity and
            source['dataset_id']==source_controls.readiness['dataset_id'] and
            result['contract_id']==contract.identity and
            digest(read_json(root/'contract.json'))==digest({**contract.descriptor(),'contract_id':contract.identity}),
            'MARKET_PATH_CONTRACT_OR_SOURCE_IDENTITY')
    require(result.get('held_source_checks_reconciled') is True and
            source['source_control_audit_id']==digest({k:v for k,v in source.items() if k!='source_control_audit_id'}) and
            source['source_control_audit_id']==result['source_control_audit_id'] and not source['rejections'] and
            [r['session'] for r in source['sessions']]==sessions,'MARKET_PATH_SOURCE_COVERAGE')
    require(accounting['cash_shares_nav_cost_turnover_reconciled'] is True,'MARKET_PATH_INDEPENDENT_LEDGER')
    positions=read_json(root/'positions.json')['positions'];orders=read_json(root/'execution-orders.json')['orders']
    for mapped,snapshot in zip(raw_shares['sessions'],positions,strict=True):
        require(mapped['raw_holdings']==mapped['fifo_raw_holdings']==snapshot['holdings'] and
                set(mapped['native_holdings'])==set(snapshot['holdings']) and
                all(type(q) is int and q>0 and integer_raw_shares(mapped['native_holdings'][c],1.0)==q
                    for c,q in snapshot['holdings'].items()),'MARKET_PATH_REGISTERED_RAW_SHARE_REPLAY')
    risk=read_json(root/'risk.json')['observations'];report=pd.read_parquet(root/'report.parquet')
    if actions is None:
        from qtrade.research.factor_long_backtest import audit_accounting
        replay=audit_accounting(report,positions,orders,float(Decimal(contract.initial_cash_cny)))
    else:
        from types import SimpleNamespace
        from .corporate_actions import EntitlementBook
        from .native_actions import audit_cash_action_accounting
        actions.verify_unchanged()
        transitions=read_json(root/'action-transitions.json')
        require(transitions['action_evidence_sha256']==actions.expected_sha256 and
                result['cash_action_evidence_sha256']==actions.expected_sha256,'MARKET_PATH_ACTION_IDENTITY')
        book=EntitlementBook(actions,source_controls.calendar,price_basis='RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES')
        for day,snapshot in zip(sessions,positions,strict=True):
            book.begin_session(day)
            book.record_close(day,{c:int(q) for c,q in snapshot['holdings'].items() if q>0})
        replay_context=SimpleNamespace(book=book,ledger=FifoLedger(source_controls.calendar),
            receipts=transitions['transitions'],bonus_mark_receipts=transitions['bonus_mark_receipts'])
        replay=audit_cash_action_accounting(report,positions,orders,replay_context,float(Decimal(contract.initial_cash_cny)))
    require(digest(replay)==digest(accounting),'MARKET_PATH_ACCOUNTING_REPLAY')
    # A resealed source receipt is not its own authority either. Re-read the
    # actual opening/fill/closing conditions using the same fixed originals.
    from types import SimpleNamespace
    from .corporate_actions import EntitlementBook
    source_replay=SourceControlAudit(source_controls,sessions)
    source_book=None if actions is None else EntitlementBook(actions,source_controls.calendar,
        price_basis='RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES')
    source_bridge=None if source_book is None else SimpleNamespace(book=source_book)
    def position_view(snapshot):
        return SimpleNamespace(get_stock_list=lambda:list(snapshot['holdings']),
            get_stock_amount=lambda c:snapshot['holdings'].get(c,0),
            get_stock_price=lambda c:snapshot['close_prices'][c],
            bonus_receivable_shares=snapshot.get('bonus_receivable_shares',{}))
    previous=dict(holdings={},close_prices={})
    for day,snapshot in zip(sessions,positions,strict=True):
        source_replay.before_session(day,position_view(previous),actions,source_bridge,holding_policy)
        if source_book is not None:source_book.begin_session(day)
        for order in (o for o in orders if o['session']==day and o['direction']==1 and o['raw_shares']>0):
            source_replay.before_buy(day,order['instrument'],order['order_id'],order['raw_shares'])
        source_replay.before_close(day,position_view(snapshot),source_bridge,orders)
        if source_book is not None:source_book.record_close(day,{c:int(q) for c,q in snapshot['holdings'].items() if q>0})
        previous=snapshot
    source_replay.reconcile(positions,orders)
    require(digest(source_replay.report())==digest(source),'MARKET_PATH_ORIGINAL_SOURCE_REPLAY')
    require([str(d.date()) for d in report.index]==sessions and len(positions)==len(sessions)==len(risk),
            'MARKET_PATH_DAILY_GRID')
    require([r['session'] for r in accounting['daily']]==sessions and
            math.isclose(float(accounting['total_fees']),math.fsum(o['fee'] for o in orders),rel_tol=1e-10,abs_tol=1e-6),
            'MARKET_PATH_ACCOUNTING_RECEIPT')
    initial=Decimal(contract.initial_cash_cny);peak=initial;worst=Decimal(0);navs=[]
    codes={c for snapshot in positions for c in snapshot['holdings']}|{o['instrument'] for o in orders if o['raw_shares']>0}
    codes|={c for snapshot in positions for c in snapshot.get('bonus_receivable_shares',{})}
    quote_days=source_controls.calendar[source_controls.offsets[sessions[0]]-1:source_controls.offsets[sessions[-1]]+1]
    provider_quotes=pd.concat({c:raw_quote_shard(source_controls.read_symbol(c),source_controls.calendar).loc[pd.to_datetime(quote_days)].rename_axis('datetime')
        for c in source_controls.instruments},names=['instrument'])
    rebound=OriginalRawPriceView(source_controls,provider_quotes,quote_days)
    require(precision_body==rebound.descriptor(),'MARKET_PATH_REBUILT_RAW_PRICE_PRECISION')
    restored_quotes=rebound.quotes()
    original_quotes={c:restored_quotes.xs(c,level='instrument') for c in codes}
    previous_marks={}
    for checked,snapshot,observation,ledger,(day,row) in zip(source['sessions'],positions,risk,accounting['daily'],report.iterrows(),strict=True):
        nav=Decimal(str(snapshot['net_asset_value']))
        require(nav.is_finite() and nav>=0 and math.isclose(float(nav),float(row['account']),rel_tol=1e-10,abs_tol=1e-6) and
                math.isclose(float(nav),float(observation['nav']),rel_tol=1e-10,abs_tol=1e-6),'MARKET_PATH_NAV_BINDING')
        market=math.fsum(snapshot['holdings'][c]*p for c,p in snapshot['close_prices'].items())
        receivables=math.fsum(float(snapshot.get(k,0)) for k in
            ['dividend_receivable_cny','bonus_receivable_value_cny','settlement_receivable_cny'])
        daily_fees=math.fsum(o['fee'] for o in orders if o['session']==str(day.date()))
        require(all(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-6) for a,b in [
            (float(nav),float(ledger.get('closing_nav',ledger.get('nav')))),
            (snapshot['cash'],float(ledger.get('closing_cash',ledger.get('cash')))),
            (market,snapshot['market_value']),(float(nav),snapshot['cash']+market+receivables),
            (daily_fees,ledger['fees'])]),'MARKET_PATH_ACCOUNTING_VALUES')
        for order in (o for o in orders if o['session']==str(day.date())):
            expected=contract.fees.calculate(str(order['trade_value']),order['direction'],order['session'])
            require(math.isclose(order['fee'],float(expected['total']),rel_tol=1e-10,abs_tol=1e-6),
                    'MARKET_PATH_EXACT_EXECUTION_FEES')
        names={c for c,q in snapshot['holdings'].items() if q>0}
        pending={c for c,q in snapshot.get('bonus_receivable_shares',{}).items() if q>0}
        require(len(names|pending)<=5 and snapshot['cash']>=0 and set(checked['positive_names_at_close'])==names and
                names|pending<={r['instrument'] for r in checked['close_checks']},'MARKET_PATH_CASH_NAMES_AND_SOURCE')
        actual=sorted((o['order_id'],o['instrument'],o['raw_shares']) for o in orders
            if o['session']==str(day.date()) and o['direction']==1 and o['raw_shares']>0)
        require(actual==sorted((r['order_id'],r['instrument'],r['raw_shares']) for r in checked['new_risk_checks']),
                'MARKET_PATH_ACTUAL_BUY_SOURCE')
        for code,price in snapshot['close_prices'].items():
            observed=float(original_quotes[code].loc[day,'$close'])
            if not math.isfinite(observed):observed=previous_marks.get(code,float('nan'))
            require(math.isfinite(observed) and price==observed,'MARKET_PATH_ORIGINAL_CLOSE_MARK')
        for order in (o for o in orders if o['session']==str(day.date()) and o['raw_shares']>0):
            require(order['price']==float(original_quotes[order['instrument']].loc[day,'$open']),
                    'MARKET_PATH_ORIGINAL_FILL_PRICE')
            exact_value=Decimal(str(original_quotes[order['instrument']].loc[day,'$open']))*order['raw_shares']
            require(order['factor']==1.0 and Decimal(str(order['trade_value']))==exact_value,
                    'MARKET_PATH_ORIGINAL_RAW_FEN_NOTIONAL')
        for code,price in snapshot.get('bonus_receivable_prices',{}).items():
            require(price==float(original_quotes[code].loc[day,'$close']),'MARKET_PATH_ORIGINAL_BONUS_MARK')
        previous_marks=dict(snapshot['close_prices'])
        peak=max(peak,nav);worst=max(worst,1-nav/peak);navs.append(nav)
    metrics=dict(total_return=float(navs[-1]/initial-1),maximum_drawdown=float(worst),
                 final_nav_cny=str(navs[-1]),total_fees_cny=str(accounting['total_fees']))
    admitted=worst<Decimal(contract.risk.drawdown_budget)
    return dict(state='PATH_ECONOMIC_VALIDATION_PASSED' if admitted else 'REJECTED_DRAWDOWN_BUDGET',
        reason=None if admitted else 'OBSERVED_DRAWDOWN_REACHED_10_PERCENT_BUDGET',metrics=metrics,
        accepted_nav=str(navs[-1]) if admitted else None,personal_economic_admission=admitted,
        profit_or_alpha_certified=False,scenario_only=True,historical_pit_certified=False,
        complete_corporate_action_coverage_certified=False,paper_admission=False,live_trading_enabled=False)


def _record(output: Path,files: list[Path],namespace: str = 'personal-30k-five-stock') -> dict[str,Any]:
    uri=(output/'mlruns').as_uri();client=import_module('mlflow.tracking').MlflowClient(tracking_uri=uri,registry_uri=uri)
    experiment=client.create_experiment('personal-observed-history-c0',artifact_location=(output/'artifacts').as_uri())
    run=client.create_run(experiment,tags={'mlflow.runName':'observed-history-personal-h5-ridge','qtrade.purpose':PURPOSE,
                                        'qtrade.namespace':namespace})
    recorder=import_module('qlib.workflow.recorder').MLflowRecorder(experiment,uri,mlflow_run=run)
    readback=output/'readback';readback.mkdir();pins={}
    try:
        for path in files:
            name=path.relative_to(output).as_posix();parent=Path(name).parent.as_posix()
            recorder.save_objects(local_path=str(path),artifact_path=None if parent=='.' else parent)
            copied=Path(recorder.download_artifact(name,str(readback)))
            require(copied.resolve().is_relative_to(output) and file_hash(copied)==file_hash(path),'MARKET_TASK_RECORDER_BYTES')
            pins[name]=file_hash(path)
    except BaseException:
        client.set_terminated(run.info.run_id,status='FAILED');raise
    client.set_terminated(run.info.run_id,status='FINISHED')
    return dict(recorder_id=run.info.run_id,experiment_id=experiment,artifact_sha256=pins,native_recorder_roundtrip_verified=True)


def run_market_task(value: dict[str,Any],output: Path,scope: StorageScope) -> dict[str,Any]:
    import numpy as np
    import pandas as pd
    value=deepcopy(value);admitted=validate_market_task(value,scope)
    loaded=admitted['loaded'];source=admitted['source'];contract=admitted['contract'];component=loaded['component']
    output=scope.destination(output,fresh=True);require(disjoint(output,loaded['root']),'MARKET_TASK_OUTPUT_OVERLAP')
    output.mkdir();write_once(output/'task.json',value)
    recipe=components.model('ridge').adapter;model=recipe.create();history={}
    recipe.fit(model,component['training'],history)
    scores=pd.concat([recipe.predict(model,component['inference'],s).rename('score') for s in ['train','valid','test']]).sort_index()
    require(scores.index.equals(component['prepared']['views']['score_index']) and np.isfinite(scores.to_numpy()).all(),
            'MARKET_TASK_PREDICTION_GRID')
    scores.to_frame().to_parquet(output/'predictions.parquet');model_root=output/'model';model_root.mkdir()
    recipe.export(model,component['normalizer'],model_root);restored=recipe.load(model_root,len(library_factors.ALIASES))
    restored_scores=pd.concat([recipe.predict(restored,component['inference'],s).rename('score') for s in ['train','valid','test']]).sort_index()
    require(np.array_equal(scores.to_numpy(),restored_scores.to_numpy()),'MARKET_TASK_SAFE_MODEL_RESTORE')
    # All original names and sessions, without future action/valuation filters.
    quotes=pd.concat({code:pd.read_parquet(loaded['root']/'raw-quotes'/f'{code}.parquet') for code in source.instruments},
                     names=['instrument']).sort_index()
    eligibility={}
    for code in source.instruments:
        rows=source.read_symbol(code)
        eligibility.update({(day,code):source.eligibility_at(rows,code,day) for day in source.calendar})
    results={}
    for segment in value['execution_segments']:
        a,z=source.proposal['segments'][segment];sessions=[d for d in source.calendar if a<=d<=z]
        result=run_personal_portfolio(provider_root=loaded['root']/'raw-provider',calendar=source.calendar,
            execution_sessions=sessions,instruments=source.instruments,quotes=quotes,scores=scores,eligibility=eligibility,
            themes={},contract=contract,output=output/segment,theme_budget_mode='C0_UNKNOWN_ALL_NAMES_CORRELATED',
            action_evidence=flat_account_view(admitted['actions'],source.calendar,sessions),
            holding_policy=admitted['holding_policy'],source_controls=source,regulatory_evidence=admitted['regulatory_evidence'])
        checked=economic_path(output/segment,result,sessions,contract,source_controls=source,
                              actions=flat_account_view(admitted['actions'],source.calendar,sessions),
                              holding_policy=admitted['holding_policy'],regulatory_evidence=admitted['regulatory_evidence'])
        write_once(output/segment/'market-path.json',checked);results[segment]=checked
    source.verify_unchanged()
    if admitted['actions'] is not None:admitted['actions'].verify_unchanged()
    if admitted['regulatory_evidence'] is not None:admitted['regulatory_evidence'].verify_unchanged()
    require(value['source_sha256']==source_pins() and value['model_runtime']==model_runtime() and
            loaded['manifest']['files']==inventory(loaded['root'],excluded=('market-preparation.json',)),
            'MARKET_TASK_INPUT_CHANGED_DURING_EXECUTION')
    report=dict(schema_version='qtrade.personal-observed-market-h5-result.v1',purpose=PURPOSE,task_id=admitted['task_id'],
        dataset_id=source.readiness['dataset_id'],source_controls_id=source.identity,preparation_id=value['preparation_id'],
        conditional_diagnostic_task_admitted=True,personal_economic_admission=all(r['personal_economic_admission'] for r in results.values()),
        segments=results,capital_cny='30000',max_positive_positions=5,model_id='ridge',feature_set_id='native9',
        model_fit_count=1,fit_rows=len(component['prepared']['views']['fit_frame']),prediction_rows=len(scores),
        safe_model_restore_predictions_match=True,source_sha256=value['source_sha256'],model_runtime=value['model_runtime'],
        corporate_action_information_mode=None if admitted['actions'] is None else admitted['actions'].information_mode,
        fee_status='RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL',risk_status='RESEARCH_SCENARIO_NOT_USER_APPROVED',
        historical_pit_certified=False,complete_corporate_action_coverage_certified=False,profit_or_alpha_certified=False,
        market_model_fitted_or_predicted=True,market_portfolio_run=True,paper_admission=False,live_trading_enabled=False,
        limitations=['ALL_2026_IS_PREVIOUSLY_OBSERVED_HISTORY','C0_UNKNOWN_NAMES_SHARE_ONE_RISK_BUCKET',
                    'DAILY_OPEN_CAPACITY_PROXY_NOT_QUEUE_OR_INTRADAY_STOP_GUARANTEE',
                    'INNER_SOFTWARE_COMPONENT_RESULT_IS_NOT_MARKET_ADMISSION_AUTHORITY'])
    if admitted['regulatory_evidence'] is not None:
        evidence = admitted['regulatory_evidence']
        report.update(schema_version='qtrade.personal-observed-market-h5-result.v2',namespace=REGULATORY_NAMESPACE,
            regulatory_evidence_id=evidence.identity,regulatory_risk=value['regulatory_risk'],
            regulatory_research_spec_sha256=evidence.descriptor()['research_spec_sha256'],
            regulatory_material_kind=evidence.material_kind,
            component_path_economic_validation_passed=report['personal_economic_admission'],
            personal_economic_admission=False,
            research_status='DEVELOPED_AFTER_INSPECTING_FAILED_C0_NOT_UNSEEN_VALIDATION')
        report['limitations'].append('KNOWN_NOTICE_SCOPE_INCOMPLETE_NO_PIT_THEME_OR_FULL_STUDY_ADMISSION')
    write_once(output/'result.json',report)
    recording=_record(output,[p for p in sorted(output.rglob('*')) if p.is_file()],namespace=value['namespace'])
    acceptance={**report,'recorder':recording};acceptance['result_id']=digest(acceptance)
    write_once(output/'acceptance.json',acceptance);return acceptance
