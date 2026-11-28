"""Replay a sealed C0 parent prediction without loading a model or preparation.

The parent remains an immutable input, with its original source identity. New
source controls have a separate identity; a new action/valuation scenario never
repins the old preparation or turns its rejected path into an accepted result.
Reuse the personal native portfolio, original-source gate and economic auditor.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import os
from pathlib import Path
import shutil
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import inventory,read_json,write_once
from .account_scope import flat_account_view
from .contract import PersonalContract,digest
from .corporate_actions import ActionEvidence
from .data_audit import _relative
from .exchange import native_source_fingerprint
from .fees import require
from .holdings import HoldingPolicy,valuation_source_pin
from .identity import disjoint
from .market_preparation import PURPOSE
from .market_task import MarketContract,_record,economic_path
from .observed_sources import MODE
from .portfolio import run_personal_portfolio
from .prepared_storage import StorageScope
from .source_controls import FixedSourceControls
from .study import economic_contract
from .tasks import model_runtime

SCHEMA='qtrade.personal-frozen-prediction-replay.v1'
PARTIAL_SCHEMA='qtrade.personal-frozen-prediction-replay.v2'
FIELDS={'schema_version','purpose','namespace','comparison_id','parent','corporate_actions','holding_policy',
        'source_sha256','model_runtime'}
PARENT_FIELDS={'root','completion_sha256','acceptance_sha256','predictions_sha256','preparation_sha256'}


def source_pins() -> dict[str,str]:
    from .market_task import source_pins as execution_sources
    root=Path(__file__).resolve().parents[4]
    return {**execution_sources(),'scripts/replay_personal_predictions.py':file_hash(root/'scripts/replay_personal_predictions.py')}


def _unchanged(parent: dict[str,Any],scope: StorageScope) -> None:
    require(file_hash(scope.input_path(parent['root']/'completion.json'))==parent['completion_sha256'] and
            inventory(parent['root'],excluded=('completion.json',))==parent['completion']['file_pins'],
            'REPLAY_PARENT_FILES_CHANGED')
    prep=parent['preparation_root']
    require(file_hash(scope.input_path(prep/'market-preparation.json'))==parent['preparation_sha256'] and
            inventory(prep,excluded=('market-preparation.json',))==parent['manifest']['files'],
            'REPLAY_PARENT_PREPARATION_CHANGED')
    snapshot=parent['snapshot']
    for name,pin in parent['completion']['original_source_sha256'].items():
        _relative(name)
        require(file_hash(scope.input_path(snapshot/name))==pin,'REPLAY_PARENT_SOURCE_CHANGED')


def validate_prediction_replay(value: dict[str,Any],scope: StorageScope) -> dict[str,Any]:
    import numpy as np
    import pandas as pd
    require(os.environ.get('LIVE_TRADING_ENABLED','false').lower()=='false','REPLAY_LIVE_ENV_MUST_REMAIN_FALSE')
    version=value.get('schema_version') if type(value) is dict else None
    expected=FIELDS|{'execution_segments'} if version==PARTIAL_SCHEMA else FIELDS
    require(type(value) is dict and set(value)==expected and type(version) is str and version in {SCHEMA,PARTIAL_SCHEMA} and
            value['purpose']==PURPOSE and value['namespace']=='personal-30k-five-stock' and value['comparison_id']=='C0',
            'REPLAY_CLOSED_REQUEST')
    require(value['source_sha256']==source_pins() and value['model_runtime']==model_runtime(),'REPLAY_CODE_OR_RUNTIME_CHANGED')
    reference=value['parent']
    require(type(reference) is dict and set(reference)==PARENT_FIELDS,'REPLAY_PARENT_REFERENCE')
    root=scope.input_path(Path(reference['root']))
    require(file_hash(root/'completion.json')==reference['completion_sha256'],'REPLAY_PARENT_COMPLETION_PIN')
    completion=read_json(root/'completion.json')
    require(completion.get('exit_code')==0 and type(completion['exit_code']) is int and
            completion.get('deadline_exceeded') is completion.get('services_started') is completion.get('live_trading_enabled') is False and
            type(completion.get('file_pins')) is dict and bool(completion['file_pins']) and
            type(completion.get('original_source_sha256')) is dict and bool(completion['original_source_sha256']),
            'REPLAY_PARENT_COMPLETION')
    output=scope.input_path(root/'runtime/task-output')
    require(file_hash(output/'acceptance.json')==reference['acceptance_sha256'] and
            file_hash(output/'predictions.parquet')==reference['predictions_sha256'],'REPLAY_PARENT_PREDICTION_OR_ACCEPTANCE_PIN')
    accepted=read_json(output/'acceptance.json');task=read_json(output/'task.json')
    require(accepted.get('result_id')==digest({k:v for k,v in accepted.items() if k!='result_id'}) and
            read_json(output/'result.json')=={k:v for k,v in accepted.items() if k not in {'result_id','recorder'}} and
            accepted.get('task_id')==digest(task) and accepted.get('model_fit_count')==1 and
            accepted.get('safe_model_restore_predictions_match') is True and
            accepted.get('capital_cny')=='30000' and accepted.get('max_positive_positions')==5 and
            accepted.get('paper_admission') is accepted.get('live_trading_enabled') is False and
            task.get('schema_version')=='qtrade.personal-observed-market-h5-task.v1' and
            task.get('purpose')==PURPOSE and task.get('namespace')==value['namespace'] and
            task.get('comparison_id')=='C0' and task.get('model_id')=='ridge' and task.get('feature_set_id')=='native9' and
            task.get('processor_recipe_id')=='zscore_train_cs_rank_label_v1' and
            task.get('execution_segments') in (['valid'],['test'],['valid','test']) and
            task.get('corporate_actions') is task.get('holding_policy') is None and
            accepted.get('source_sha256')==task.get('source_sha256') and
            accepted.get('model_runtime')==task.get('model_runtime')==value['model_runtime'],
            'REPLAY_PARENT_C0_BINDING')
    execution_segments=list(task['execution_segments'])
    if version==PARTIAL_SCHEMA:
        selected=value['execution_segments']
        require(type(selected) is list and bool(selected) and all(type(name) is str for name in selected) and
                selected==[name for name in execution_segments if name in selected] and
                len(selected)<len(execution_segments),'REPLAY_NONEMPTY_PROPER_PARENT_SUBSET')
        execution_segments=list(selected)
    prep=scope.input_path(Path(task['preparation_root']))
    require(file_hash(prep/'market-preparation.json')==reference['preparation_sha256'],'REPLAY_PARENT_PREPARATION_PIN')
    manifest=read_json(prep/'market-preparation.json')
    require(manifest.get('schema_version')=='qtrade.personal-market-preparation.v1' and manifest.get('purpose')==PURPOSE and
            manifest.get('market_preparation_id')==task['preparation_id']==accepted['preparation_id']==
                digest({k:v for k,v in manifest.items() if k!='market_preparation_id'}) and
            manifest.get('source_controls_id')==accepted.get('source_controls_id'), 'REPLAY_PARENT_PREPARATION_BINDING')
    snapshot=scope.input_path(Path(completion['source_root']))
    for pins in [task['source_sha256'],manifest['source_sha256']]:
        require(all(completion['original_source_sha256'].get(name)==pin for name,pin in pins.items()),
                'REPLAY_PARENT_SOURCE_CLOSURE')
    parent=dict(root=root,completion=completion,completion_sha256=reference['completion_sha256'],snapshot=snapshot,
        preparation_root=prep,preparation_sha256=reference['preparation_sha256'],manifest=manifest,accepted=accepted,task=task,output=output)
    _unchanged(parent,scope)
    recorder=accepted['recorder']
    require(recorder.get('native_recorder_roundtrip_verified') is True and bool(recorder.get('artifact_sha256')),
            'REPLAY_PARENT_NATIVE_RECORDER')
    for name,pin in recorder['artifact_sha256'].items():
        _relative(name)
        for path in [output/name,output/'readback'/name,output/'artifacts'/recorder['recorder_id']/'artifacts'/name]:
            require(file_hash(scope.input_path(path))==pin,'REPLAY_PARENT_RECORDER_BYTES')
    source=FixedSourceControls(manifest['proposal'],scope)
    require(source.pins==manifest['source_original_pins'] and source.calendar==manifest['calendar'] and
            source.instruments==manifest['mainboard_instruments'] and source.parent_instruments==manifest['parent_instruments'] and
            str(source.root)==manifest['source_root'] and source.readiness['dataset_id']==accepted['dataset_id'] and
            source.proposal['comparison_id']=='C0' and source.proposal['theme_budget_mode']=='C0_UNKNOWN_ALL_NAMES_CORRELATED',
            'REPLAY_ORIGINAL_SOURCE_LINEAGE')
    base=economic_contract(source.proposal['economics'])
    contract=MarketContract(**{**{f.name:getattr(base,f.name) for f in fields(PersonalContract)},'purpose':PURPOSE})
    require(contract.topk==5 and contract.native_source_sha256==native_source_fingerprint(),'REPLAY_NATIVE_EXECUTION_PINS')
    for segment in task['execution_segments']:
        a,z=source.proposal['segments'][segment];days=[d for d in source.calendar if a<=d<=z]
        require(days and days[0]>source.calendar[0],'REPLAY_EXECUTION_RANGE')
        for day in days:contract.fees.calculate('0',1,day)
    scores=pd.read_parquet(output/'predictions.parquet')
    score_index=pd.read_parquet(prep/'component-preparation/frame.parquet',columns=[]).index
    require(list(scores.columns)==['score'] and scores.index.names==['datetime','instrument'] and
            not scores.index.has_duplicates and scores.index.is_monotonic_increasing and scores.index.equals(score_index) and
            np.isfinite(scores.to_numpy()).all() and len(scores)==accepted['prediction_rows'],'REPLAY_FIXED_PREDICTION_GRID')
    actions=None;reference=value['corporate_actions']
    if reference is not None:
        require(type(reference) is dict and set(reference)=={'root','sha256'},'REPLAY_ACTION_REFERENCE')
        actions=ActionEvidence(scope.input_path(Path(reference['root'])),reference['sha256'],source.calendar)
        require(actions.information_mode==MODE,'REPLAY_OBSERVED_ACTIONS_REQUIRED')
    policy=value['holding_policy']
    if policy is not None:
        require(type(policy) is dict and set(policy)=={f.name for f in fields(HoldingPolicy)},'REPLAY_HOLDING_FIELDS')
        policy=HoldingPolicy(**policy)
        require(policy.native_valuation_source_sha256==valuation_source_pin(),'REPLAY_NATIVE_VALUATION_PIN')
    return dict(replay_id=digest(value),parent=parent,source=source,contract=contract,scores=scores['score'],
                actions=actions,holding_policy=policy,execution_segments=execution_segments,partial=version==PARTIAL_SCHEMA)


def run_prediction_replay(value: dict[str,Any],output: Path,scope: StorageScope) -> dict[str,Any]:
    import pandas as pd
    value=deepcopy(value);checked=validate_prediction_replay(value,scope)
    parent=checked['parent'];source=checked['source'];contract=checked['contract']
    output=scope.destination(output,fresh=True)
    retained=[parent['root'],parent['preparation_root'],parent['snapshot'],source.root]
    if checked['actions'] is not None:retained.append(checked['actions'].root)
    require(all(disjoint(output,p) for p in retained),'REPLAY_OUTPUT_OVERLAP')
    output.mkdir();write_once(output/'replay.json',value)
    shutil.copyfile(parent['output']/'predictions.parquet',output/'predictions.parquet')
    require(file_hash(output/'predictions.parquet')==value['parent']['predictions_sha256'],'REPLAY_COPIED_PREDICTIONS_CHANGED')
    prep=parent['preparation_root']
    quotes=pd.concat({code:pd.read_parquet(prep/'raw-quotes'/f'{code}.parquet') for code in source.instruments},
                     names=['instrument']).sort_index()
    eligibility={}
    for code in source.instruments:
        rows=source.read_symbol(code)
        eligibility.update({(day,code):source.eligibility_at(rows,code,day) for day in source.calendar})
    results={}
    for segment in checked['execution_segments']:
        a,z=source.proposal['segments'][segment];sessions=[d for d in source.calendar if a<=d<=z]
        actions=flat_account_view(checked['actions'],source.calendar,sessions)
        result=run_personal_portfolio(provider_root=prep/'raw-provider',calendar=source.calendar,execution_sessions=sessions,
            instruments=source.instruments,quotes=quotes,scores=checked['scores'],eligibility=eligibility,themes={},
            contract=contract,output=output/segment,theme_budget_mode='C0_UNKNOWN_ALL_NAMES_CORRELATED',
            action_evidence=actions,holding_policy=checked['holding_policy'],source_controls=source)
        results[segment]=economic_path(output/segment,result,sessions,contract,source_controls=source,actions=actions,
                                       holding_policy=checked['holding_policy'])
        write_once(output/segment/'market-path.json',results[segment])
    source.verify_unchanged();_unchanged(parent,scope)
    if checked['actions'] is not None:checked['actions'].verify_unchanged()
    require(value['source_sha256']==source_pins() and value['model_runtime']==model_runtime(), 'REPLAY_INPUT_CHANGED_DURING_EXECUTION')
    report=dict(schema_version='qtrade.personal-frozen-prediction-replay-result.v1',purpose=PURPOSE,replay_id=checked['replay_id'],
        parent_result_id=parent['accepted']['result_id'],parent_task_id=parent['accepted']['task_id'],
        parent_preparation_id=parent['manifest']['market_preparation_id'],parent_source_controls_id=parent['manifest']['source_controls_id'],
        source_controls_id=source.identity,dataset_id=source.readiness['dataset_id'],original_source_pins_unchanged=True,
        parent_references=value['parent'],source_sha256=value['source_sha256'],model_runtime=value['model_runtime'],
        model_fit_count=0,parent_model_fit_count=1,model_refitted_or_restored=False,market_model_fitted_or_predicted=False,
        prediction_rows=len(checked['scores']),prediction_sha256=value['parent']['predictions_sha256'],
        segments=results,personal_economic_admission=not checked['partial'] and all(r['personal_economic_admission'] for r in results.values()),
        market_portfolio_run=True,capital_cny='30000',max_positive_positions=5,scenario_only=True,
        fee_status='RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL',risk_status='RESEARCH_SCENARIO_NOT_USER_APPROVED',
        historical_pit_certified=False,complete_corporate_action_coverage_certified=False,profit_or_alpha_certified=False,
        paper_admission=False,live_trading_enabled=False,
        limitations=['PARENT_PREDICTIONS_USED_AS_BYTES_NOT_RECOMPUTED','ALL_2026_IS_PREVIOUSLY_OBSERVED_HISTORY',
                     'ADDED_ACTION_AND_HALT_POLICY_ARE_EXPLICIT_RETROSPECTIVE_SCENARIOS',
                     'NO_UNKNOWN_HELD_EVENT_OR_DELISTING_ZERO_WRITE_OFF'])
    if checked['partial']:
        report.update(schema_version='qtrade.personal-frozen-prediction-replay-result.v2',partial_diagnostic_only=True,
            parent_execution_segments=parent['task']['execution_segments'],execution_segments=checked['execution_segments'],
            omitted_execution_segments=[name for name in parent['task']['execution_segments'] if name not in checked['execution_segments']],
            selected_path_economic_validation_passed=all(r['personal_economic_admission'] for r in results.values()))
        report['limitations'].extend(['PARTIAL_DIAGNOSTIC_CANNOT_GRANT_OVERALL_ECONOMIC_ADMISSION',
                                     'OMITTED_SEGMENTS_NOT_REVALIDATED_OR_INHERITED_AS_PASSED'])
    write_once(output/'result.json',report)
    recording=_record(output,[p for p in sorted(output.rglob('*')) if p.is_file()])
    accepted={**report,'recorder':recording};accepted['result_id']=digest(accepted)
    write_once(output/'acceptance.json',accepted);return accepted
