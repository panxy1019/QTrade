"""Market queue integration uses synthetic originals and the existing native engine."""
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading

import pytest

pytest.importorskip('qlib')

from qtrade.research.personal.jobs import PersonalQueue
from qtrade.research.data_versions import file_hash
from test_personal_market_task import task_case
from test_personal_native_execution import market as market,native as native


def queue_for(scope,*,secret=None,name='market-spool',runs='market-runs'):
    from qtrade.research.personal_market_jobs import PersonalMarketQueue
    return PersonalMarketQueue(scope.runtime_root/name,scope.runtime_root/runs,scope,secret or secrets.token_urlsafe(48))


def test_market_task_enters_new_queue_without_widening_software_queue(tmp_path,market):
    _,_,scope,task = task_case(market,tmp_path)
    old = PersonalQueue(scope.runtime_root/'software-spool',scope.runtime_root/'software-runs',scope,secrets.token_urlsafe(48))
    with pytest.raises(ValueError,match='TASK_CLOSED_CONTRACT'):
        old.submit(task)
    queue = queue_for(scope)
    job = queue.submit(task)
    assert job['state'] == 'QUEUED' and job['queue_kind'] == 'OBSERVED_HISTORY_C0_DIAGNOSTIC'
    assert job['personal_economic_admission'] is False
    assert queue.submit(task)['job_id'] == job['job_id']
    assert not (queue.runs/job['job_id']).exists()


def test_native_market_job_preserves_component_result_and_keeps_outer_admission_closed(tmp_path,market):
    _,_,scope,task = task_case(market,tmp_path)
    queue = queue_for(scope)
    job = queue.submit(task)
    assert queue.worker_once()['state'] == 'COMPLETED'
    result = queue.result(job['job_id'])
    assert result['personal_economic_admission'] is result['paper_admission'] is result['live_trading_enabled'] is False
    assert result['component_path_economic_validation_passed'] is True
    original = json.loads((queue.runs/job['job_id']/'acceptance.json').read_bytes())
    assert result['market_result'] == original and original['personal_economic_admission'] is True
    assert original['model_fit_count'] == 1 and original['recorder']['native_recorder_roundtrip_verified'] is True
    assert set(original['segments']) == {'valid','test'}
    assert all(p['state'] == 'PATH_ECONOMIC_VALIDATION_PASSED' for p in original['segments'].values())
    assert queue.worker_once() is None
    prediction = queue.runs/job['job_id']/'predictions.parquet'
    assert queue.artifact_bytes(job['job_id'],'predictions.parquet') == prediction.read_bytes()
    with pytest.raises(ValueError,match='ARTIFACT'):
        queue.artifact_bytes(job['job_id'],'../identity.json')
    prediction.write_bytes(b'changed owned synthetic result')
    with pytest.raises(ValueError,match='RESULT_BYTES_CHANGED'):
        queue.result(job['job_id'])


def test_queue_type_and_audience_are_separate_from_existing_software_queue(tmp_path,market):
    _,_,scope,task = task_case(market,tmp_path)
    secret = secrets.token_urlsafe(48)
    PersonalQueue(scope.runtime_root/'old-spool',scope.runtime_root/'old-runs',scope,secret)
    with pytest.raises(ValueError,match='KIND'):
        queue_for(scope,secret=secret,name='old-spool',runs='old-runs')
    queue = queue_for(scope,secret=secret)
    invalid = dict(task,schema_version='qtrade.personal-h5-task-software.v2')
    with pytest.raises(ValueError,match='MARKET_TASK_CLOSED_FIELDS'):
        queue.submit(invalid)
    job = queue.submit(task)
    opened_as_old = PersonalQueue(queue.spool,queue.runs,scope,secret)
    with pytest.raises(ValueError,match='REQUEST_BINDING'):
        opened_as_old.worker_once()
    assert queue.status(job['job_id'])['state'] == 'QUEUED'
    foreign = queue_for(scope,secret=secret,name='other-spool',runs='other-runs')
    target = foreign.spool/job['job_id']
    target.mkdir()
    shutil.copyfile(queue.spool/job['job_id']/'request.json',target/'request.json')
    with pytest.raises(ValueError,match='FOREIGN_AUDIENCE'):
        foreign.request(job['job_id'])
    with pytest.raises(ValueError,match='SIGNATURE_MISMATCH'):
        queue_for(scope,secret=secrets.token_urlsafe(48))


def test_input_mutation_fails_before_model_and_failed_claim_is_not_replayed(tmp_path,market,monkeypatch):
    from qtrade.research.qlib_core import components
    _,_,scope,task = task_case(market,tmp_path)
    queue = queue_for(scope)
    job = queue.submit(task)
    preparation = Path(task['preparation_root'])/'market-preparation.json'
    before = preparation.read_bytes()
    preparation.write_bytes(before+b' altered owned synthetic input')
    def forbidden(*args,**kwargs):
        raise AssertionError('INPUT_CHANGE_MUST_REJECT_BEFORE_MODEL_FIT')
    monkeypatch.setattr(type(components.model('ridge').adapter),'fit',forbidden)
    assert queue.worker_once()['state'] == 'FAILED'
    assert not (queue.runs/job['job_id']).exists()
    preparation.write_bytes(before)
    assert queue.worker_once() is None
    with pytest.raises(ValueError,match='RESULT_NOT_COMPLETE'):
        queue.result(job['job_id'])


def test_cancel_before_claim_does_not_run_or_publish_market_task(tmp_path,market):
    _,_,scope,task = task_case(market,tmp_path)
    queue = queue_for(scope)
    job = queue.submit(task)
    queue.cancel(job['job_id'])
    assert queue.worker_once()['state'] == 'CANCELLED'
    assert not (queue.runs/job['job_id']).exists() and queue.worker_once() is None
    with pytest.raises(ValueError,match='RESULT_NOT_COMPLETE'):
        queue.result(job['job_id'])


def test_exclusive_claim_survives_worker_failure_without_automatic_replay(tmp_path,market,monkeypatch):
    from qtrade.research import personal_market_jobs as jobs
    _,_,scope,task = task_case(market,tmp_path)
    queue = queue_for(scope)
    job = queue.submit(task)
    entered,release = threading.Event(),threading.Event()
    calls = []
    def fail_after_claim(*args,**kwargs):
        calls.append(1)
        entered.set()
        assert release.wait(20)
        raise RuntimeError('CONTROLLED_OWNED_WORKER_FAILURE')
    monkeypatch.setattr(jobs,'run_market_task',fail_after_claim)
    output = []
    thread = threading.Thread(target=lambda:output.append(queue.worker_once()))
    thread.start()
    try:
        assert entered.wait(20)
        assert queue.worker_once() is None
    finally:
        release.set()
        thread.join(20)
    assert not thread.is_alive() and calls == [1] and output[0]['state'] == 'FAILED'
    assert queue.worker_once() is None and queue.status(job['job_id'])['state'] == 'FAILED'


def test_rejected_market_path_is_a_completed_diagnostic_with_null_accepted_nav(tmp_path,market):
    _,_,scope,task = task_case(market,tmp_path,factor_jump=True)
    queue = queue_for(scope)
    job = queue.submit(task)
    assert queue.worker_once()['state'] == 'COMPLETED'
    result = queue.result(job['job_id'])
    assert result['component_path_economic_validation_passed'] is result['personal_economic_admission'] is False
    path = result['market_result']['segments']['valid']
    assert path['state'] == 'REJECTED_ACTUAL_PATH' and path['accepted_nav'] is path['metrics'] is None
    assert path['reason'] == 'HELD_ACTION_SOURCE_UNKNOWN'


def test_cancel_after_native_execution_keeps_result_unpublished(tmp_path,market,monkeypatch):
    from qtrade.research import personal_market_jobs as jobs
    _,_,scope,task = task_case(market,tmp_path)
    queue = queue_for(scope)
    job = queue.submit(task)
    original = jobs.run_market_task
    def cancel_after_computation(*args,**kwargs):
        result = original(*args,**kwargs)
        queue.cancel(job['job_id'])
        return result
    monkeypatch.setattr(jobs,'run_market_task',cancel_after_computation)
    assert queue.worker_once()['state'] == 'CANCELLED'
    assert (queue.runs/job['job_id']/'acceptance.json').exists()
    assert queue.worker_once() is None
    with pytest.raises(ValueError,match='RESULT_NOT_COMPLETE'):
        queue.result(job['job_id'])


def test_queue_scope_cannot_be_changed_after_identity_creation(tmp_path,market):
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal_market_jobs import PersonalMarketQueue
    _,_,scope,_ = task_case(market,tmp_path)
    secret = secrets.token_urlsafe(48)
    queue = queue_for(scope,secret=secret)
    changed = StorageScope(scope.runtime_root,scope.read_only_roots,
        (*scope.protected_roots,tmp_path/'different-protected-root'))
    with pytest.raises(ValueError,match='KIND_SCOPE_OR_SOURCE_CHANGED'):
        PersonalMarketQueue(queue.spool,queue.runs,changed,secret)


def test_one_shot_cli_isolates_environment_and_uses_stdin_key(tmp_path,market):
    from qtrade.research.qlib_core.contract import inventory
    _,_,scope,task = task_case(market,tmp_path)
    source = Path(__file__).resolve().parents[1]
    scope_file = scope.runtime_root/'market-worker-scope.json'
    scope_file.write_text(json.dumps(dict(schema_version='qtrade.personal-market-diagnostic-worker-scope.v1',
        runtime_root=str(scope.runtime_root),read_only_roots=[str(p) for p in scope.read_only_roots],
        protected_roots=[str(p) for p in scope.protected_roots])),encoding='utf-8')
    task_file = scope.runtime_root/'market-task.json'
    task_file.write_text(json.dumps(task),encoding='utf-8')
    protected = scope.protected_roots[0]
    protected.mkdir(exist_ok=True)
    (protected/'do-not-touch.txt').write_text('SYNTHETIC PROTECTED INVENTORY')
    before = inventory(protected)
    key = secrets.token_urlsafe(48)
    env = dict(os.environ,LIVE_TRADING_ENABLED='true',QTRADE_QUEUE_SECRET='POISON_MUST_BE_REMOVED',
        MLFLOW_TRACKING_URI=protected.as_uri(),MLFLOW_REGISTRY_URI=protected.as_uri())
    base = [sys.executable,'-X','utf8','-B',str(source/'scripts/run_personal_market_worker.py'),
        '--scope',str(scope_file),'--scope-sha256',file_hash(scope_file),
        '--spool',str(scope.runtime_root/'cli-spool'),'--runs',str(scope.runtime_root/'cli-runs')]
    def call(*args):
        run = subprocess.run([*base,*args],input=key+'\n',text=True,encoding='utf-8',capture_output=True,
            env=env,cwd=protected,timeout=120)
        assert run.returncode == 0,run.stderr[-3000:]
        assert key not in run.stdout+run.stderr and 'POISON_MUST_BE_REMOVED' not in run.stdout+run.stderr
        return json.loads(run.stdout.splitlines()[-1])
    job = call('--operation','submit','--task',str(task_file),'--task-sha256',file_hash(task_file))['result']
    assert call('--operation','work-once')['result']['state'] == 'COMPLETED'
    assert call('--operation','work-once')['result'] is None
    result = call('--operation','result','--job-id',job['job_id'])['result']
    assert result['component_path_economic_validation_passed'] is True and result['personal_economic_admission'] is False
    assert inventory(protected) == before
