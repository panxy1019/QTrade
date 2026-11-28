"""Fixed parent predictions are inputs, never a reason to refit or repin."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.qlib_core.contract import inventory
from qtrade.research.personal.market_task import run_market_task
from test_personal_market_task import task_case
from test_personal_source_controls import put
from test_personal_native_execution import market as market,native as native


def parent_case(market,tmp_path,*,parent_segments=None,**kwargs):
    case,source,scope,task=task_case(market,tmp_path,**kwargs)
    if parent_segments is not None:task['execution_segments']=parent_segments
    parent=scope.runtime_root/'parent';(parent/'runtime').mkdir(parents=True)
    output=parent/'runtime/task-output';accepted=run_market_task(task,output,scope)
    snapshot=scope.read_only_roots[1]/'parent-source';snapshot.mkdir()
    closure=task['source_sha256']
    repo=Path(__file__).resolve().parents[1]
    for name in closure:
        path=snapshot/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(repo/name,path)
    completion=dict(exit_code=0,deadline_exceeded=False,services_started=False,live_trading_enabled=False,
        source_root=str(snapshot),original_source_sha256=closure,file_pins=inventory(parent))
    put(parent/'completion.json',completion)
    # The request is created before any attempted parent mutation.
    request=dict(schema_version='qtrade.personal-frozen-prediction-replay.v1',purpose=task['purpose'],
        namespace=task['namespace'],comparison_id='C0',parent=dict(root=str(parent),
            completion_sha256=file_hash(parent/'completion.json'),acceptance_sha256=file_hash(output/'acceptance.json'),
            predictions_sha256=file_hash(output/'predictions.parquet'),preparation_sha256=file_hash(Path(task['preparation_root'])/'market-preparation.json')),
        corporate_actions=None,holding_policy=None)
    return case,source,scope,request,accepted,task


def declared(request):
    from qtrade.research.personal.prediction_replay import source_pins
    from qtrade.research.personal.tasks import model_runtime
    return {**deepcopy(request),'source_sha256':source_pins(),'model_runtime':model_runtime()}


def test_replay_uses_exact_parent_bytes_without_any_model_or_preparation_loading(tmp_path,market,monkeypatch):
    from qtrade.research.personal.prediction_replay import run_prediction_replay
    case,source,scope,request,parent,task=parent_case(market,tmp_path)
    request=declared(request)
    from qtrade.research.qlib_core import components
    recipe=components.model('ridge').adapter
    def forbidden(*args,**kwargs):raise AssertionError('NO_MODEL_OR_PREPARATION_REBUILD_ALLOWED')
    for name in ['create','fit','predict','load','export']:monkeypatch.setattr(type(recipe),name,forbidden)
    from qtrade.research.personal import market_preparation
    monkeypatch.setattr(market_preparation,'load_market_preparation',forbidden)
    monkeypatch.setattr(market_preparation,'build_market_preparation',forbidden)
    output=scope.runtime_root/'replay'
    result=run_prediction_replay(request,output,scope)
    assert result['model_fit_count']==0 and result['parent_model_fit_count']==1
    assert result['model_refitted_or_restored'] is result['market_model_fitted_or_predicted'] is False
    assert result['prediction_rows']==parent['prediction_rows']
    assert result['parent_result_id']==parent['result_id'] and result['parent_task_id']==digest(task)
    assert result['recorder']['native_recorder_roundtrip_verified'] is True
    assert file_hash(output/'predictions.parquet')==request['parent']['predictions_sha256']
    assert result['segments']==parent['segments']
    assert result['source_controls_id']==source.identity
    assert result['paper_admission'] is result['live_trading_enabled'] is False
    for segment in result['segments']:
        prefix=json.loads((output/segment/'completed-close-prefix.json').read_text())
        positions=json.loads((output/segment/'positions.json').read_text())['positions']
        assert prefix['positions']==positions


@pytest.mark.parametrize('change',['completion_pin','acceptance_pin','prediction_pin','preparation_pin',
    'prediction_bytes','preparation_bytes','parent_result','parent_source','extra_field','source_pin','refit_flag','live_env'])
def test_changed_parent_code_predictions_or_closed_request_rejects_before_output(tmp_path,market,change,monkeypatch):
    from qtrade.research.personal.prediction_replay import run_prediction_replay
    _,_,scope,request,_,task=parent_case(market,tmp_path);request=declared(request)
    parent=Path(request['parent']['root']);output=parent/'runtime/task-output'
    fields={'completion_pin':'completion_sha256','acceptance_pin':'acceptance_sha256',
        'prediction_pin':'predictions_sha256','preparation_pin':'preparation_sha256'}
    if change in fields:request['parent'][fields[change]]='0'*64
    elif change=='prediction_bytes':
        path=output/'predictions.parquet';path.write_bytes(path.read_bytes()+b'changed')
    elif change=='preparation_bytes':
        path=Path(task['preparation_root'])/'raw-quotes/SH600000.parquet';path.write_bytes(path.read_bytes()+b'changed')
    elif change=='parent_result':
        path=output/'acceptance.json';body=json.loads(path.read_text());body['fit_rows']=1;put(path,body)
    elif change=='parent_source':
        body=json.loads((parent/'completion.json').read_text());path=Path(body['source_root'])/next(iter(body['original_source_sha256']))
        path.write_bytes(path.read_bytes()+b'changed')
    elif change=='source_pin':request['source_sha256']['src/qtrade/research/personal/prediction_replay.py']='0'*64
    elif change=='refit_flag':request['model_fit_count']=1
    elif change=='live_env':monkeypatch.setenv('LIVE_TRADING_ENABLED','true')
    else:request['execution_segments']=['test']
    destination=scope.runtime_root/'replay'
    with pytest.raises(ValueError):run_prediction_replay(request,destination,scope)
    assert not destination.exists()


def test_rejected_parent_stays_available_and_replay_preserves_unknown_event_rejection(tmp_path,market):
    from qtrade.research.personal.prediction_replay import run_prediction_replay
    case,_,scope,request,parent,_=parent_case(market,tmp_path,factor_jump=True);request=declared(request)
    output=scope.runtime_root/'replay';result=run_prediction_replay(request,output,scope)
    assert parent['segments']['valid']['reason']==result['segments']['valid']['reason']=='HELD_ACTION_SOURCE_UNKNOWN'
    path=result['segments']['valid']
    assert path['metrics'] is path['accepted_nav'] is None
    assert result['personal_economic_admission'] is False
    prefix=json.loads((output/'valid/completed-close-prefix.json').read_text())
    risk=json.loads((output/'valid/risk.json').read_text())['observations']
    assert [r['session'] for r in prefix['positions']]==[r['session'] for r in risk]
    assert prefix['positions'][-1]['session']<case.sessions[83]
    assert prefix['full_period_nav'] is prefix['full_period_metrics'] is None
    assert prefix['native_completed_closes_only'] is True


def test_dedicated_cli_pins_request_and_isolates_environment_without_model_fit(tmp_path,market):
    import subprocess,sys
    _,_,scope,request,_,_=parent_case(market,tmp_path);request=declared(request)
    path=scope.read_only_roots[1]/'replay.json';put(path,request)
    descriptor=scope.read_only_roots[1]/'replay-scope.json'
    put(descriptor,dict(schema_version='qtrade.personal-prediction-replay-scope.v1',runtime_root=str(scope.runtime_root),
        read_only_roots=[str(p) for p in scope.read_only_roots],protected_roots=[str(p) for p in scope.protected_roots]))
    output=scope.runtime_root/'cli-replay';repo=Path(__file__).resolve().parents[1]
    command=[sys.executable,'-B',str(repo/'scripts/replay_personal_predictions.py'),'--scope',str(descriptor),
        '--scope-sha256',file_hash(descriptor),'--replay',str(path),'--replay-sha256',file_hash(path),'--output',str(output)]
    completed=subprocess.run(command,cwd=repo,capture_output=True,text=True,timeout=60)
    assert completed.returncode==0,completed.stderr
    result=json.loads((output/'acceptance.json').read_text())
    assert result['model_fit_count']==0 and result['model_refitted_or_restored'] is False
    assert result['recorder']['native_recorder_roundtrip_verified'] is True
    assert result['live_trading_enabled'] is False


@pytest.mark.parametrize('selected',['valid','test'])
def test_v2_partial_native_path_cannot_mint_overall_admission_or_rerun_omitted_valid(tmp_path,market,monkeypatch,selected):
    from qtrade.research.personal.prediction_replay import run_prediction_replay
    _,_,scope,request,parent,_=parent_case(market,tmp_path)
    assert parent['personal_economic_admission'] is True
    request.update(schema_version='qtrade.personal-frozen-prediction-replay.v2',execution_segments=[selected])
    request=declared(request)
    from qtrade.research.qlib_core import components
    recipe=components.model('ridge').adapter
    def forbidden(*args,**kwargs):raise AssertionError('NO_MODEL_OR_PREPARATION_REBUILD_ALLOWED')
    for name in ['create','fit','predict','load','export']:monkeypatch.setattr(type(recipe),name,forbidden)
    from qtrade.research.personal import market_preparation
    monkeypatch.setattr(market_preparation,'load_market_preparation',forbidden)
    monkeypatch.setattr(market_preparation,'build_market_preparation',forbidden)
    output=scope.runtime_root/'partial-replay';result=run_prediction_replay(request,output,scope)
    omitted='valid' if selected=='test' else 'test'
    assert result['schema_version']=='qtrade.personal-frozen-prediction-replay-result.v2'
    assert result['parent_execution_segments']==['valid','test'] and result['execution_segments']==[selected]
    assert result['omitted_execution_segments']==[omitted] and result['partial_diagnostic_only'] is True
    assert result['selected_path_economic_validation_passed'] is True
    assert result['segments']=={selected:parent['segments'][selected]}
    assert result['personal_economic_admission'] is False
    assert result['model_fit_count']==0 and result['model_refitted_or_restored'] is False
    assert file_hash(output/'predictions.parquet')==request['parent']['predictions_sha256']
    assert not (output/omitted).exists() and result['recorder']['native_recorder_roundtrip_verified'] is True
    assert not any(name.startswith(omitted+'/') for name in result['recorder']['artifact_sha256'])


@pytest.mark.parametrize('change',['empty','train','unknown','duplicate','reversed','full','string',
    'missing','window','admission','risk','single_parent'])
def test_v2_partial_scope_is_closed_and_cannot_relabel_parent_or_economics(tmp_path,market,change):
    from qtrade.research.personal.prediction_replay import run_prediction_replay
    kwargs={'parent_segments':['test']} if change=='single_parent' else {}
    _,_,scope,request,_,_=parent_case(market,tmp_path,**kwargs)
    request.update(schema_version='qtrade.personal-frozen-prediction-replay.v2',execution_segments=['test'])
    selections={'empty':[],'train':['train'],'unknown':['future'],'duplicate':['test','test'],
        'reversed':['test','valid'],'full':['valid','test'],'string':'test'}
    if change in selections:request['execution_segments']=selections[change]
    elif change=='missing':request.pop('execution_segments')
    elif change=='window':request['segments']={'test':['2026-01-01','2026-01-02']}
    elif change=='admission':request['personal_economic_admission']=True
    elif change=='risk':request['risk']={'drawdown_budget':'0.50'}
    request=declared(request);output=scope.runtime_root/'partial-replay'
    with pytest.raises(ValueError):run_prediction_replay(request,output,scope)
    assert not output.exists()


def test_v2_dedicated_cli_exposes_omitted_scope_and_keeps_overall_admission_false(tmp_path,market):
    import subprocess,sys
    _,_,scope,request,_,_=parent_case(market,tmp_path)
    request.update(schema_version='qtrade.personal-frozen-prediction-replay.v2',execution_segments=['test']);request=declared(request)
    path=scope.read_only_roots[1]/'partial-replay.json';put(path,request)
    descriptor=scope.read_only_roots[1]/'partial-scope.json'
    put(descriptor,dict(schema_version='qtrade.personal-prediction-replay-scope.v1',runtime_root=str(scope.runtime_root),
        read_only_roots=[str(p) for p in scope.read_only_roots],protected_roots=[str(p) for p in scope.protected_roots]))
    output=scope.runtime_root/'cli-partial-replay';repo=Path(__file__).resolve().parents[1]
    command=[sys.executable,'-B',str(repo/'scripts/replay_personal_predictions.py'),'--scope',str(descriptor),
        '--scope-sha256',file_hash(descriptor),'--replay',str(path),'--replay-sha256',file_hash(path),'--output',str(output)]
    completed=subprocess.run(command,cwd=repo,capture_output=True,text=True,timeout=60)
    assert completed.returncode==0,completed.stderr
    echoed=json.loads(completed.stdout.splitlines()[-1])
    assert echoed['partial_diagnostic_only'] is True and echoed['execution_segments']==['test']
    assert echoed['omitted_execution_segments']==['valid'] and echoed['personal_economic_admission'] is False
    assert not (output/'valid').exists()
