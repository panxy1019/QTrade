"""Control-plane tests are labelled spies; one separate test runs real native replay."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import secrets
import threading

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import inventory
from qtrade.research.personal.contract import digest
from qtrade.research.personal.prepared_storage import StorageScope
from qtrade.research.personal_regulatory_replay import (
    NAMESPACE, PURPOSE, REFERENCE_SCHEMA, RESULT_SCHEMA, SCHEMA, TEMPLATE_ID, source_pins,
)
from qtrade.research.personal_regulatory_replay_jobs import PersonalRegulatoryReplayQueue
from test_personal_native_execution import market as market, native as native
from test_personal_regulatory_replay import parent_case, prohibit_model_and_preparation
from test_personal_source_controls import put


def control_queue(tmp_path):
    """Deliberately non-executable fake parent for HMAC/state/concurrency tests."""
    runtime, inputs, protected = [tmp_path / name for name in ['runtime', 'inputs', 'protected']]
    for path in [runtime, inputs, protected]: path.mkdir()
    scope = StorageScope(runtime, (inputs,), (protected,))
    parent = inputs / 'LABELLED_CONTROL_FIXTURE_NOT_A_MARKET_RUN'; parent.mkdir()
    accepted = dict(result_id='1' * 64, task_id='2' * 64, preparation_id='3' * 64,
        regulatory_evidence_id='4' * 64, regulatory_risk={'root': str(inputs), 'sha256': '5' * 64},
        regulatory_research_spec_sha256='6' * 64, segments={name: {'personal_economic_admission': True} for name in ['valid', 'test']})
    put(parent / 'acceptance.json', accepted)
    (parent / 'predictions.parquet').write_bytes(b'LABELLED_CONTROL_FIXTURE_NOT_PARQUET')
    body = dict(schema_version=REFERENCE_SCHEMA, purpose=PURPOSE, namespace=NAMESPACE, template_id=TEMPLATE_ID,
                output_root=str(parent), file_pins=inventory(parent), preparation_sha256='7' * 64,
                source_root=str(inputs), source_sha256={})
    reference = {**body, 'reference_id': digest(body)}
    template = dict(schema_version=SCHEMA, purpose=PURPOSE, namespace=NAMESPACE, template_id=TEMPLATE_ID,
                    parent_reference_id=reference['reference_id'], source_sha256=source_pins(),
                    model_runtime={'purpose': 'LABELLED_CONTROL_FIXTURE_NOT_NATIVE_RUNTIME'})
    return PersonalRegulatoryReplayQueue(runtime / 'spool', runtime / 'runs', scope, secrets.token_urlsafe(48), reference, template)


def body(key='a'):
    return dict(template_id=TEMPLATE_ID, idempotency_key=key * 24)


def spy_report(queue, output):
    """Only test queue publishing; never claim this spy is native integration."""
    report = dict(schema_version=RESULT_SCHEMA, namespace=NAMESPACE, purpose=PURPOSE, template_id=TEMPLATE_ID,
        replay_id=digest(queue.template), parent_reference_id=queue.reference['reference_id'],
        parent_result_id=queue.parent['result_id'], parent_task_id=queue.parent['task_id'],
        parent_preparation_id=queue.parent['preparation_id'], regulatory_evidence_id=queue.parent['regulatory_evidence_id'],
        regulatory_risk=queue.parent['regulatory_risk'], regulatory_research_spec_sha256=queue.parent['regulatory_research_spec_sha256'],
        source_sha256=queue.template['source_sha256'], model_runtime=queue.template['model_runtime'],
        prediction_sha256=queue.reference['file_pins']['predictions.parquet']['sha256'], model_fit_count=0, parent_model_fit_count=1,
        model_refitted_or_restored=False, market_model_fitted_or_predicted=False, market_portfolio_run=True,
        capital_cny='30000', max_positive_positions=5, execution_segments=['valid', 'test'], segments=queue.parent['segments'],
        exact_parent_economic_file_sha256={'valid': {}, 'test': {}}, component_path_economic_validation_passed=True,
        recorder={'native_recorder_roundtrip_verified': True}, diagnostic_only=True, scenario_only=True,
        fee_status='RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL', risk_status='RESEARCH_SCENARIO_NOT_USER_APPROVED',
        personal_economic_admission=False, historical_pit_certified=False, complete_corporate_action_coverage_certified=False,
        profit_or_alpha_certified=False, paper_admission=False, live_trading_enabled=False,
        test_purpose='LABELLED_CONTROL_SPY_NOT_NATIVE_INTEGRATION')
    report['result_id'] = digest(report)
    output.mkdir()
    put(output / 'acceptance.json', report)
    return report


def test_http_admission_is_bounded_and_concurrent_submissions_are_idempotent(tmp_path, monkeypatch):
    queue = control_queue(tmp_path)
    import qtrade.research.personal_regulatory_replay as replay
    def forbidden(*args, **kwargs): raise AssertionError('NO_FULL_VALIDATION_OR_RUNTIME_PROBE_IN_HTTP_ADMISSION')
    monkeypatch.setattr(replay, 'validate_regulatory_replay', forbidden)
    monkeypatch.setattr(replay, 'model_runtime', forbidden)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda _: queue.submit(body(), actor='personal-test'), range(4)))
    assert len({row['job_id'] for row in rows}) == 1
    assert all(row['state'] == 'PENDING_VALIDATION' for row in rows)
    assert len(queue.jobs(actor='personal-test')) == 1 and not queue.jobs(actor='other')
    for bad in [{**body(), 'parent_root': '/untrusted'}, {**body(), 'admitted': True}, {**body(), 'template_id': 'C1'}]:
        with pytest.raises(ValueError): queue.submit(bad, actor='personal-test')


def test_cancel_before_validation_never_calls_runner_or_publishes(tmp_path, monkeypatch):
    queue = control_queue(tmp_path); job = queue.submit(body(), actor='test')
    def forbidden(*args, **kwargs): raise AssertionError('CANCELLED_JOB_MUST_NOT_EXECUTE')
    monkeypatch.setattr('qtrade.research.personal_regulatory_replay.run_regulatory_replay', forbidden)
    assert queue.cancel(job['job_id'])['state'] == 'CANCEL_REQUESTED'
    assert queue.worker_once()['state'] == 'CANCELLED'
    assert not (queue.runs / job['job_id']).exists() and queue.worker_once() is None
    with pytest.raises(ValueError): queue.result(job['job_id'])


def test_cancel_after_expensive_validation_prevents_portfolio_start(tmp_path, monkeypatch):
    queue = control_queue(tmp_path); job = queue.submit(body(), actor='test')
    def runner(value, reference, output, scope, *, on_validated):
        assert queue.status(job['job_id'])['state'] == 'VALIDATING'
        queue.cancel(job['job_id'])
        on_validated()
        raise AssertionError('CANCEL_CALLBACK_MUST_STOP_BEFORE_OUTPUT')
    monkeypatch.setattr('qtrade.research.personal_regulatory_replay.run_regulatory_replay', runner)
    assert queue.worker_once()['state'] == 'CANCELLED'
    assert not (queue.runs / job['job_id']).exists()


def test_cancel_during_run_wins_exclusive_publication_gate(tmp_path, monkeypatch):
    queue = control_queue(tmp_path); job = queue.submit(body(), actor='test')
    def runner(value, reference, output, scope, *, on_validated):
        on_validated()
        assert queue.status(job['job_id'])['state'] == 'RUNNING'
        queue.cancel(job['job_id'])
        return spy_report(queue, output)
    monkeypatch.setattr('qtrade.research.personal_regulatory_replay.run_regulatory_replay', runner)
    assert queue.worker_once()['state'] == 'CANCELLED'
    assert queue._read(queue.spool / job['job_id'] / 'completion.json')['result_not_published'] is True
    with pytest.raises(ValueError): queue.result(job['job_id'])


def test_two_workers_cannot_run_different_jobs_at_once(tmp_path, monkeypatch):
    queue = control_queue(tmp_path)
    jobs = [queue.submit(body(key), actor='test') for key in ['a', 'b']]
    entered, release = threading.Event(), threading.Event()
    calls = []
    def runner(value, reference, output, scope, *, on_validated):
        on_validated(); calls.append(output.name); entered.set()
        assert release.wait(10)
        return spy_report(queue, output)
    monkeypatch.setattr('qtrade.research.personal_regulatory_replay.run_regulatory_replay', runner)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(queue.worker_once)
        assert entered.wait(10)
        assert queue.worker_once() is None
        assert sorted(queue.status(job['job_id'])['state'] for job in jobs) == ['PENDING_VALIDATION', 'RUNNING']
        release.set()
        assert first.result(timeout=15)['state'] == 'COMPLETED'
    assert len(calls) == 1 and not (queue.spool / 'worker-lease').exists()


def test_stale_worker_lease_is_never_automatically_recovered(tmp_path):
    queue = control_queue(tmp_path); job = queue.submit(body(), actor='test')
    lease = queue.spool / 'worker-lease'; lease.mkdir()
    assert queue.worker_once() is None
    assert queue.status(job['job_id'])['state'] == 'PENDING_VALIDATION' and lease.exists()


def test_validation_rejection_is_terminal_without_output_or_automatic_replay(tmp_path):
    queue = control_queue(tmp_path); job = queue.submit(body(), actor='test')
    assert queue.worker_once()['state'] == 'REJECTED'
    assert not (queue.runs / job['job_id']).exists()
    assert queue.worker_once() is None
    assert queue.submit(body(), actor='test')['state'] == 'REJECTED'
    with pytest.raises(ValueError): queue.cancel(job['job_id'])


def test_execution_failure_halts_further_admission_until_human_reconciliation(tmp_path, monkeypatch):
    queue = control_queue(tmp_path); job = queue.submit(body(), actor='test')
    def runner(value, reference, output, scope, *, on_validated):
        on_validated(); output.mkdir()
        raise RuntimeError('LABELLED_SYNTHETIC_WORKER_FAILURE')
    monkeypatch.setattr('qtrade.research.personal_regulatory_replay.run_regulatory_replay', runner)
    assert queue.worker_once()['state'] == 'FAILED'
    assert (queue.spool / 'halt.json').exists()
    with pytest.raises(ValueError, match='HALTED'): queue.submit(body('b'), actor='test')
    with pytest.raises(ValueError, match='HALTED'): queue.worker_once()


@pytest.mark.parametrize('change', ['parent_id', 'fit_count', 'admission', 'fee_status', 'path', 'prediction'])
def test_resealed_result_cannot_relabel_parent_or_authority(tmp_path, change):
    queue = control_queue(tmp_path)
    result = spy_report(queue, queue.scope.runtime_root / 'spy-only')
    if change == 'parent_id': result['parent_result_id'] = '0' * 64
    elif change == 'fit_count': result['model_fit_count'] = 1
    elif change == 'admission': result['personal_economic_admission'] = True
    elif change == 'fee_status': result['fee_status'] = 'USER_VERIFIED'
    elif change == 'path': result = deepcopy(result); result['segments']['valid']['personal_economic_admission'] = False
    else: result['prediction_sha256'] = '0' * 64
    result['result_id'] = digest({k: v for k, v in result.items() if k != 'result_id'})
    with pytest.raises(ValueError, match='RESULT_BINDING'): queue._check_report(result)


def test_signature_foreign_reference_and_result_byte_changes_reject(tmp_path, monkeypatch):
    queue = control_queue(tmp_path); job = queue.submit(body(), actor='test')
    with pytest.raises(ValueError):
        PersonalRegulatoryReplayQueue(queue.spool, queue.runs, queue.scope, secrets.token_urlsafe(48), queue.reference, queue.template)
    other = deepcopy(queue.reference); other['source_root'] += '-changed'
    other['reference_id'] = digest({k: v for k, v in other.items() if k != 'reference_id'})
    template = deepcopy(queue.template); template['parent_reference_id'] = other['reference_id']
    with pytest.raises(ValueError, match='KIND_OR_SOURCE_CHANGED'):
        PersonalRegulatoryReplayQueue(queue.spool, queue.runs, queue.scope, queue.secret, other, template)
    def runner(value, reference, output, scope, *, on_validated):
        on_validated(); return spy_report(queue, output)
    monkeypatch.setattr('qtrade.research.personal_regulatory_replay.run_regulatory_replay', runner)
    assert queue.worker_once()['state'] == 'COMPLETED'
    assert queue.result(job['job_id'])['test_purpose'] == 'LABELLED_CONTROL_SPY_NOT_NATIVE_INTEGRATION'
    with pytest.raises(ValueError): queue.artifact_bytes(job['job_id'], '../private')
    path = queue.runs / job['job_id'] / 'acceptance.json'; path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='BYTES_CHANGED'): queue.result(job['job_id'])


def test_real_native_queue_replays_once_without_model_calls_and_downloads_pinned_artifact(tmp_path, market, monkeypatch):
    scope, ref, template, parent, _ = parent_case(market, tmp_path)
    prohibit_model_and_preparation(monkeypatch)
    queue = PersonalRegulatoryReplayQueue(scope.runtime_root / 'spool', scope.runtime_root / 'runs', scope,
                                         secrets.token_urlsafe(48), ref, template)
    job = queue.submit(body(), actor='synthetic-native-test')
    assert queue.worker_once()['state'] == 'COMPLETED'
    result = queue.result(job['job_id'])
    assert result['segments'] == parent['segments'] and result['model_fit_count'] == 0
    assert result['personal_economic_admission'] is result['paper_admission'] is False
    assert queue.artifact_bytes(job['job_id'], 'predictions.parquet') == (Path(ref['output_root']) / 'predictions.parquet').read_bytes()
    assert queue.worker_once() is None


def test_dedicated_worker_cli_uses_stdin_key_and_pinned_reference_in_fresh_environment(tmp_path, market):
    import subprocess
    import sys
    scope, ref, template, parent, _ = parent_case(market, tmp_path)
    secret = secrets.token_urlsafe(48)
    queue = PersonalRegulatoryReplayQueue(scope.runtime_root / 'spool', scope.runtime_root / 'runs', scope, secret, ref, template)
    job = queue.submit(body(), actor='synthetic-native-cli')
    root = scope.read_only_roots[1]
    descriptor, reference, request = root / 'worker-scope.json', root / 'worker-reference.json', root / 'worker-template.json'
    put(descriptor, dict(schema_version='qtrade.personal-regulatory-replay-scope.v1', runtime_root=str(scope.runtime_root),
        read_only_roots=[str(p) for p in scope.read_only_roots], protected_roots=[str(p) for p in scope.protected_roots]))
    put(reference, ref); put(request, template)
    repo = Path(__file__).resolve().parents[1]
    command = [sys.executable, '-B', '-X', 'utf8', str(repo / 'scripts/run_personal_regulatory_replay_worker.py'),
        '--scope', str(descriptor), '--scope-sha256', file_hash(descriptor),
        '--reference', str(reference), '--reference-sha256', file_hash(reference),
        '--template', str(request), '--template-sha256', file_hash(request),
        '--spool', str(queue.spool), '--runs', str(queue.runs), '--operation', 'work-once']
    completed = subprocess.run(command, cwd=repo, text=True, encoding='utf-8', input=secret + '\n',
                               capture_output=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert secret not in completed.stdout + completed.stderr
    assert json.loads(completed.stdout.splitlines()[-1])['result']['state'] == 'COMPLETED'
    result = queue.result(job['job_id'])
    assert result['model_fit_count'] == 0 and result['segments'] == parent['segments']
    assert result['personal_economic_admission'] is result['live_trading_enabled'] is False
