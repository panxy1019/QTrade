"""Small authenticated projections remain pinned and cannot promote null paths."""
from hashlib import sha256
import secrets

import pytest

from qtrade.research.personal_regulatory_replay_jobs import PersonalRegulatoryReplayQueue
from qtrade.research.personal_regulatory_views import PersonalRegulatoryView
from test_personal_native_execution import market as market, native as native
from test_personal_regulatory_replay import parent_case, prohibit_model_and_preparation
from test_personal_regulatory_replay_jobs import body


def completed_case(market, tmp_path, monkeypatch, **kwargs):
    scope, reference, template, parent, _ = parent_case(market, tmp_path, **kwargs)
    prohibit_model_and_preparation(monkeypatch)
    queue = PersonalRegulatoryReplayQueue(scope.runtime_root / 'spool', scope.runtime_root / 'runs', scope,
        secrets.token_urlsafe(48), reference, template)
    job = queue.submit(body(), actor='synthetic-native-view-test')
    assert queue.worker_once()['state'] == 'COMPLETED'
    def forbidden(*args, **kwargs): raise AssertionError('HTTP_PROJECTION_MUST_NOT_RESCAN_FULL_RESULT')
    monkeypatch.setattr(queue, 'result', forbidden)
    return queue, job['job_id'], parent


def test_native_view_and_exact_comparison_read_only_pinned_selected_files(tmp_path, market, monkeypatch):
    queue, job, parent = completed_case(market, tmp_path, monkeypatch)
    view = PersonalRegulatoryView(queue)
    detail = view.detail(job)
    assert detail['capital_cny'] == '30000' and detail['model_fit_count'] == 0
    assert detail['personal_economic_admission'] is detail['profit_or_alpha_certified'] is False
    for segment, data in detail['segments'].items():
        assert data['completed_prefix_only'] is False and data['completed_closes'] == len(data['points'])
        assert float(data['full_period_metrics']['final_nav_cny']) == float(parent['segments'][segment]['metrics']['final_nav_cny'])
        assert all(point['holdings_count'] <= 5 for point in data['points'])
    compared = view.comparison(job)
    assert compared['parent_prediction_bytes_equal'] is compared['execution_windows_and_economics_equal'] is True
    assert compared['state'] == 'EXACT_PARENT_REPLAY_DESCRIPTIVE_NOT_ALPHA'
    raw, pin = view.artifact(job, 'predictions.parquet')
    assert sha256(raw).hexdigest() == pin == detail['prediction_sha256']
    for name in ['../private', 'parent-reference.json', 'model/model.npz', '/acceptance.json']:
        with pytest.raises(ValueError, match='ALLOWLIST'): view.artifact(job, name)


def test_rejected_native_prefix_view_keeps_full_nav_and_metrics_unavailable(tmp_path, market, monkeypatch):
    queue, job, _ = completed_case(market, tmp_path, monkeypatch, factor_jump=True)
    view = PersonalRegulatoryView(queue)
    detail = view.detail(job)['segments']['valid']
    assert detail['state'] == 'REJECTED_ACTUAL_PATH' and detail['completed_prefix_only'] is True
    assert detail['full_period_metrics'] is None and detail['fees_may_include_incomplete_session'] is True
    assert detail['completed_closes'] == len(detail['points'])
    assert view.comparison(job)['segments']['valid']['full_metric_comparison_available'] is False
    assert view.artifact(job, 'valid/completed-close-prefix.json')[0]


@pytest.mark.parametrize('target', ['position', 'acceptance', 'parent_acceptance'])
def test_modified_displayed_or_parent_data_is_rejected(tmp_path, market, monkeypatch, target):
    queue, job, _ = completed_case(market, tmp_path, monkeypatch)
    if target == 'position': path = queue.runs / job / 'valid/positions.json'
    elif target == 'acceptance': path = queue.runs / job / 'acceptance.json'
    else:
        from pathlib import Path
        path = Path(queue.reference['output_root']) / 'acceptance.json'
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError): PersonalRegulatoryView(queue).detail(job)
    with pytest.raises(ValueError): PersonalRegulatoryView(queue).comparison(job)
