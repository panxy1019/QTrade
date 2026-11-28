"""Regulatory exact-parent replay uses native economics and zero model calls."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.market_task import REGULATORY_NAMESPACE, REGULATORY_SCHEMA, run_market_task
from qtrade.research.personal_regulatory_replay import (
    freeze_parent_reference, request_for, run_regulatory_replay,
)
from test_personal_market_task import task_case
from test_personal_native_execution import market as market, native as native
from test_personal_regulatory_risk import regulatory_bundle
from test_personal_source_controls import put


def parent_case(market, tmp_path, **kwargs):
    _, source, scope, task = task_case(market, tmp_path, **kwargs)
    risk, _, _, _ = regulatory_bundle(scope.runtime_root, day=source.calendar[0])
    task.update(schema_version=REGULATORY_SCHEMA, namespace=REGULATORY_NAMESPACE,
                regulatory_risk=dict(root=str(risk.parent), sha256=file_hash(risk)))
    output = scope.runtime_root / 'parent-output'
    accepted = run_market_task(task, output, scope)
    snapshot = scope.read_only_roots[1] / 'parent-source'
    snapshot.mkdir()
    repo = Path(__file__).resolve().parents[1]
    for name in task['source_sha256']:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / name, path)
    reference = freeze_parent_reference(output, snapshot, scope)
    return scope, reference, request_for(reference), accepted, task


def prohibit_model_and_preparation(monkeypatch):
    from qtrade.research.qlib_core import components
    from qtrade.research.personal import market_preparation
    def forbidden(*args, **kwargs):
        raise AssertionError('NO_MODEL_OR_PREPARATION_CALL_ALLOWED')
    adapter = type(components.model('ridge').adapter)
    for name in ['create', 'fit', 'predict', 'load', 'export']:
        monkeypatch.setattr(adapter, name, forbidden)
    for name in ['build_market_preparation', 'load_market_preparation']:
        monkeypatch.setattr(market_preparation, name, forbidden)


def test_exact_native_regulatory_replay_has_zero_model_calls_and_independent_recorder(tmp_path, market, monkeypatch):
    scope, ref, request, parent, _ = parent_case(market, tmp_path)
    prohibit_model_and_preparation(monkeypatch)
    output = scope.runtime_root / 'replay'
    phases = []
    result = run_regulatory_replay(request, ref, output, scope, on_validated=lambda: phases.append('VALIDATED'))
    assert phases == ['VALIDATED']
    assert result['model_fit_count'] == 0 and result['parent_model_fit_count'] == 1
    assert result['market_model_fitted_or_predicted'] is result['model_refitted_or_restored'] is False
    assert result['segments'] == parent['segments']
    assert result['parent_result_id'] == parent['result_id']
    assert result['component_path_economic_validation_passed'] is True
    assert result['personal_economic_admission'] is result['historical_pit_certified'] is result['paper_admission'] is False
    assert result['regulatory_material_kind'] == 'LABELLED_SYNTHETIC_FIXTURE'
    assert result['prediction_sha256'] == file_hash(Path(ref['output_root']) / 'predictions.parquet') == file_hash(output / 'predictions.parquet')
    assert set(result['exact_parent_economic_file_sha256']) == {'valid', 'test'}
    assert result['recorder']['recorder_id'] != parent['recorder']['recorder_id']
    for name, pin in result['recorder']['artifact_sha256'].items():
        for path in [output / name, output / 'readback' / name,
                     output / 'artifacts' / result['recorder']['recorder_id'] / 'artifacts' / name]:
            assert file_hash(path) == pin


def test_rejected_parent_retains_null_full_metrics_and_completed_prefix(tmp_path, market, monkeypatch):
    scope, ref, request, parent, _ = parent_case(market, tmp_path, factor_jump=True)
    prohibit_model_and_preparation(monkeypatch)
    result = run_regulatory_replay(request, ref, scope.runtime_root / 'replay', scope)
    assert result['segments'] == parent['segments']
    path = result['segments']['valid']
    assert path['state'] == 'REJECTED_ACTUAL_PATH'
    assert path['metrics'] is path['accepted_nav'] is None
    assert result['component_path_economic_validation_passed'] is result['personal_economic_admission'] is False
    prefix = json.loads((scope.runtime_root / 'replay/valid/completed-close-prefix.json').read_bytes())
    assert prefix['full_period_metrics'] is prefix['full_period_nav'] is None


@pytest.mark.parametrize('change', ['request_schema', 'namespace', 'template', 'extra_window', 'refit',
    'source', 'runtime', 'reference_id', 'reference_extra', 'reference_path', 'live_env'])
def test_closed_template_and_reference_reject_before_output(tmp_path, market, monkeypatch, change):
    scope, ref, request, _, _ = parent_case(market, tmp_path)
    if change == 'request_schema': request['schema_version'] = 'qtrade.personal-frozen-prediction-replay.v1'
    elif change == 'namespace': request['namespace'] = 'personal-30k-five-stock'
    elif change == 'template': request['template_id'] = 'C1'
    elif change == 'extra_window': request['execution_segments'] = ['test']
    elif change == 'refit': request['model_fit_count'] = 1
    elif change == 'source': request['source_sha256']['src/qtrade/research/personal_regulatory_replay.py'] = '0' * 64
    elif change == 'runtime': request['model_runtime']['packages']['pyqlib'] = 'wrong'
    elif change == 'reference_id': request['parent_reference_id'] = '0' * 64
    elif change == 'reference_extra': ref['admitted'] = True
    elif change == 'reference_path':
        outside = tmp_path / 'outside'; outside.mkdir()
        ref['output_root'] = str(outside)
        ref['reference_id'] = digest({k: v for k, v in ref.items() if k != 'reference_id'})
        request['parent_reference_id'] = ref['reference_id']
    else: monkeypatch.setenv('LIVE_TRADING_ENABLED', 'true')
    destination = scope.runtime_root / 'forbidden-output'
    with pytest.raises(ValueError):
        run_regulatory_replay(request, ref, destination, scope)
    assert not destination.exists()


@pytest.mark.parametrize('change', ['prediction', 'preparation', 'source', 'parent_result', 'old_task_schema',
                                   'regulatory_original', 'recorder_copy'])
def test_changed_frozen_parent_inputs_reject_before_output(tmp_path, market, change):
    scope, ref, request, _, task = parent_case(market, tmp_path)
    root = Path(ref['output_root'])
    if change == 'prediction': path = root / 'predictions.parquet'
    elif change == 'preparation': path = Path(task['preparation_root']) / 'raw-quotes/SH600000.parquet'
    elif change == 'source': path = Path(ref['source_root']) / next(iter(ref['source_sha256']))
    elif change == 'parent_result': path = root / 'result.json'
    elif change == 'old_task_schema':
        body = json.loads((root / 'task.json').read_bytes()); body['schema_version'] = 'qtrade.personal-observed-market-h5-task.v1'
        put(root / 'task.json', body)
        path = None
    elif change == 'regulatory_original': path = Path(task['regulatory_risk']['root']) / 'regulatory-risk-evidence.json'
    else: path = root / 'readback/result.json'
    if path is not None:
        assert path.is_file(), path
        path.write_bytes(path.read_bytes() + b' ')
    output = scope.runtime_root / 'forbidden-output'
    with pytest.raises(ValueError): run_regulatory_replay(request, ref, output, scope)
    assert not output.exists()


def test_overlap_and_validation_cancellation_do_not_create_portfolio_output(tmp_path, market):
    scope, ref, request, _, _ = parent_case(market, tmp_path)
    overlap = Path(ref['output_root']) / 'nested'
    with pytest.raises(ValueError, match='OUTPUT_OVERLAP'):
        run_regulatory_replay(request, ref, overlap, scope)
    assert not overlap.exists()
    def cancelled(): raise InterruptedError('CANCELLED_AFTER_VALIDATION_BEFORE_PORTFOLIO')
    output = scope.runtime_root / 'cancelled-output'
    with pytest.raises(InterruptedError):
        run_regulatory_replay(request, ref, output, scope, on_validated=cancelled)
    assert not output.exists()


def test_pinned_cli_uses_isolated_environment_and_rejects_live_true(tmp_path, market):
    scope, ref, request, parent, _ = parent_case(market, tmp_path)
    root = scope.read_only_roots[1]
    descriptor, reference, path = root / 'replay-scope.json', root / 'reference.json', root / 'request.json'
    put(descriptor, dict(schema_version='qtrade.personal-regulatory-replay-scope.v1', runtime_root=str(scope.runtime_root),
        read_only_roots=[str(p) for p in scope.read_only_roots], protected_roots=[str(p) for p in scope.protected_roots]))
    put(reference, ref); put(path, request)
    repo = Path(__file__).resolve().parents[1]
    command = [sys.executable, '-B', '-X', 'utf8', str(repo / 'scripts/replay_personal_regulatory_predictions.py'),
        '--scope', str(descriptor), '--scope-sha256', file_hash(descriptor),
        '--reference', str(reference), '--reference-sha256', file_hash(reference),
        '--request', str(path), '--request-sha256', file_hash(path), '--output', str(scope.runtime_root / 'cli-output')]
    completed = subprocess.run(command, cwd=repo, text=True, encoding='utf-8', capture_output=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.splitlines()[-1])
    assert result['model_fit_count'] == 0 and result['parent_result_id'] == parent['result_id']
    assert result['personal_economic_admission'] is result['live_trading_enabled'] is False
    import os
    failed = subprocess.run(command, cwd=repo, text=True, encoding='utf-8', capture_output=True,
                            env={**os.environ, 'LIVE_TRADING_ENABLED': 'true'}, timeout=30)
    assert failed.returncode != 0 and 'LIVE_ENV_FALSE' in failed.stderr
