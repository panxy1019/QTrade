"""Standalone API control tests and one labelled native queue/detail/download loop."""
from hashlib import pbkdf2_hmac, sha256
import json
import os
from pathlib import Path
import secrets
import time

import pytest
from fastapi.testclient import TestClient

from qtrade.api import personal_research as api
from qtrade.api import research_workflow as auth
from qtrade.research.data_versions import file_hash
from qtrade.research.personal_regulatory_service import api_environment, load_service_profile
from test_personal_native_execution import market as market, native as native
from test_personal_regulatory_replay import parent_case, prohibit_model_and_preparation
from test_personal_regulatory_replay_jobs import body
from test_personal_regulatory_service import config_case
from test_personal_source_controls import put

PREFIX = api.PREFIX


def app_case(tmp_path, monkeypatch, *, native_parent=None):
    path, value, _ = config_case(tmp_path)
    for name in ['src/qtrade/api/personal_research.py', 'src/qtrade/research/personal_regulatory_views.py']:
        value['source_sha256'][name] = file_hash(Path(value['source_root']) / name)
    if native_parent is not None:
        scope, reference, template = native_parent
        scope_path = Path(value['scope_path']); descriptor = json.loads(scope_path.read_bytes())
        descriptor['read_only_roots'] += [str(scope.runtime_root), *[str(p) for p in scope.read_only_roots]]
        put(scope_path, descriptor); value['scope_sha256'] = file_hash(scope_path)
        put(Path(value['reference_path']), reference); value['reference_sha256'] = file_hash(Path(value['reference_path']))
        put(Path(value['template_path']), template); value['template_sha256'] = file_hash(Path(value['template_path']))
        preflight = Path(value['preflight_path']); report = json.loads(preflight.read_bytes())
        report.update(parent_reference_id=reference['reference_id'], reference_document_sha256=value['reference_sha256'],
                      template_document_sha256=value['template_sha256'])
        put(preflight, report); value['preflight_sha256'] = file_hash(preflight)
    # Fresh identity/spool for every API case; no existing queue key is reused.
    value['spool_root'] = str(Path(value['runtime_root']) / 'api-spool')
    value['runs_root'] = str(Path(value['runtime_root']) / 'api-runs')
    put(path, value); profile = load_service_profile(path, file_hash(path))
    password, salt = secrets.token_urlsafe(24), secrets.token_bytes(16)
    identity = dict(user='personal_api_unit', session_key=secrets.token_urlsafe(48), queue_key=secrets.token_urlsafe(48),
        password_hash='pbkdf2_sha256$100000$' + salt.hex() + '$' + pbkdf2_hmac('sha256', password.encode(), salt, 100000).hex())
    private = Path(value['runtime_root']) / 'private/api-identity.json'
    with os.fdopen(os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w', encoding='utf-8') as stream: json.dump(identity, stream)
    for name in tuple(os.environ):
        if name.startswith(('QTRADE_', 'BROKER_', 'MLFLOW_', 'QLIB_', 'VNPY_')): monkeypatch.delenv(name)
    for name, val in api_environment(profile, identity).items(): monkeypatch.setenv(name, val)
    checks = []
    # In-memory HTTP tests may use the native3.11 test runner. The real launcher
    # MUST still invoke the mandatory exact API-interpreter check; spy proves it.
    monkeypatch.setattr(api, 'require_api_interpreter', lambda p: checks.append(p.sha256))
    app = api.create_app(profile, private)
    assert checks == [profile.sha256]
    client = TestClient(app, base_url=value['browser_origin'])
    queue = profile.queue(identity['queue_key'])
    headers = {'Origin': value['browser_origin']}
    def login():
        response = client.post(PREFIX + '/login', json={'user': identity['user'], 'password': password}, headers=headers)
        assert response.status_code == 200
        return response
    return client, queue, profile, headers, login


def test_independent_login_cookie_queue_idempotency_cancel_and_logout(tmp_path, monkeypatch):
    client, queue, profile, headers, login = app_case(tmp_path, monkeypatch)
    assert client.get(PREFIX + '/session').json()['authenticated'] is False
    assert client.get(PREFIX + '/jobs').status_code == 401
    catalog = client.get(PREFIX + '/catalog').json()
    assert catalog['capital_cny'] == '30000' and catalog['frozen_models'] == catalog['archive_contexts'] == []
    assert catalog['personal_economic_admission'] is catalog['external_order_transmission'] is False
    client.cookies.set('qtrade_research_session', 'LABELLED_OLD_COOKIE_MUST_SURVIVE')
    response = login()
    assert 'HttpOnly' in response.headers['set-cookie'] and 'SameSite=strict' in response.headers['set-cookie']
    first = client.post(PREFIX + '/jobs', json=body(), headers=headers)
    assert first.status_code == 202 and first.json()['state'] == 'PENDING_VALIDATION'
    assert first.json()['external_order_transmission'] is False
    job = first.json()['job_id']
    assert client.post(PREFIX + '/jobs', json=body(), headers=headers).json()['job_id'] == job
    assert len(client.get(PREFIX + '/jobs').json()['jobs']) == 1
    assert not any(queue.runs.iterdir())
    assert client.post(PREFIX + '/jobs/' + job + '/cancel', json={}, headers=headers).json()['state'] == 'CANCEL_REQUESTED'
    assert queue.worker_once()['state'] == 'CANCELLED'
    assert client.post(PREFIX + '/logout', json={}, headers=headers).json()['authenticated'] is False
    assert client.cookies.get('qtrade_research_session') == 'LABELLED_OLD_COOKIE_MUST_SURVIVE'
    assert client.get(PREFIX + '/jobs').status_code == 401


@pytest.mark.parametrize('change', ['foreign_key', 'foreign_audience', 'expired', 'old_cookie_name'])
def test_old_cross_signed_and_expired_tokens_do_not_authenticate(tmp_path, monkeypatch, change):
    client, _, profile, _, _ = app_case(tmp_path, monkeypatch)
    user = os.environ['QTRADE_RESEARCH_USER']
    with monkeypatch.context() as patch:
        if change == 'foreign_key': patch.setenv('QTRADE_RESEARCH_SESSION_KEY', secrets.token_urlsafe(48))
        if change == 'foreign_audience': patch.setenv('QTRADE_RESEARCH_SESSION_AUDIENCE', 'old-mainline-research')
        token = auth._session(user, int(time.time()) + (-5 if change == 'expired' else 3600))
    name = 'qtrade_research_session' if change == 'old_cookie_name' else profile.body['cookie_name']
    client.cookies.set(name, token)
    assert client.get(PREFIX + '/jobs').status_code == 401
    assert client.get(PREFIX + '/session').json()['authenticated'] is False


@pytest.mark.parametrize('change', ['origin', 'extra_path', 'admission', 'capital', 'duplicate', 'large', 'list', 'content_type'])
def test_http_submission_cannot_override_parent_contract_or_exceed_body_bound(tmp_path, monkeypatch, change):
    client, queue, _, headers, login = app_case(tmp_path, monkeypatch); login()
    value = body(); options = dict(json=value, headers=headers)
    expected = 409
    if change == 'origin': options['headers'] = {'Origin': 'http://localhost:8114'}; expected = 403
    elif change == 'extra_path': value['parent_root'] = 'LABELLED_FORBIDDEN_PATH'
    elif change == 'admission': value['personal_economic_admission'] = True
    elif change == 'capital': value['capital_cny'] = '1000000'
    elif change == 'duplicate':
        options = dict(content='{"template_id":"a","template_id":"b"}', headers={**headers, 'Content-Type': 'application/json'}); expected = 422
    elif change == 'large': value['padding'] = 'x' * 2000; expected = 413
    elif change == 'list': options['json'] = []; expected = 422
    else: options = dict(content='{}', headers={**headers, 'Content-Type': 'text/plain'}); expected = 415
    assert client.post(PREFIX + '/jobs', **options).status_code == expected
    assert queue.jobs(actor=os.environ['QTRADE_RESEARCH_USER']) == [] and not any(queue.runs.iterdir())


def test_actor_ownership_and_legacy_account_routes_are_closed(tmp_path, monkeypatch):
    client, queue, _, headers, login = app_case(tmp_path, monkeypatch); login()
    job = queue.submit(body(), actor='different_synthetic_owner')['job_id']
    assert client.get(PREFIX + '/jobs').json()['jobs'] == []
    for suffix in ['', '/comparison', '/artifacts/acceptance.json']:
        assert client.get(PREFIX + '/jobs/' + job + suffix).status_code == 404
    assert client.post(PREFIX + '/jobs/' + job + '/cancel', json={}, headers=headers).status_code == 404
    for path in ['/api/accounts', '/api/broker', '/api/research/general/jobs', '/research/jobs']:
        assert client.get(path).status_code == 404


@pytest.mark.parametrize('change', ['halt', 'old_environment', 'profile_changed', 'static_changed'])
def test_halted_or_identity_mismatched_service_does_not_admit_new_work(tmp_path, monkeypatch, change):
    client, queue, profile, headers, login = app_case(tmp_path, monkeypatch); login()
    if change == 'halt':
        put(queue.spool / 'halt.json', queue._signed({'reason': 'LABELLED_STOP_REQUIRES_HUMAN', 'new_risk_allowed': False}))
        assert client.post(PREFIX + '/jobs', json=body(), headers=headers).status_code == 409
    elif change == 'old_environment':
        monkeypatch.setenv('QTRADE_GENERAL_RESEARCH_SECRET', 'LABELLED_FORBIDDEN_AMBIENT_SETTING')
        assert client.post(PREFIX + '/jobs', json=body(), headers=headers).status_code == 503
    elif change == 'profile_changed':
        profile.path.write_bytes(profile.path.read_bytes() + b' ')
        assert client.post(PREFIX + '/jobs', json=body(), headers=headers).status_code == 503
    else:
        (Path(profile.body['static_root']) / 'index.html').write_text('changed')
        assert client.get('/').status_code == 503
    assert not any(queue.runs.iterdir())


def test_http_real_native_replay_details_comparison_and_pinned_download(tmp_path, market, monkeypatch):
    native_root = tmp_path / 'native'; native_root.mkdir()
    scope, ref, template, parent, _ = parent_case(market, native_root)
    api_root = tmp_path / 'api'; api_root.mkdir()
    client, queue, _, headers, login = app_case(api_root, monkeypatch, native_parent=(scope, ref, template))
    prohibit_model_and_preparation(monkeypatch); login()
    created = client.post(PREFIX + '/jobs', json=body(), headers=headers)
    assert created.status_code == 202
    job = created.json()['job_id']
    assert queue.worker_once()['state'] == 'COMPLETED'
    response = client.get(PREFIX + '/jobs/' + job)
    assert response.status_code == 200
    detail = response.json()['detail']
    assert detail['model_fit_count'] == 0 and detail['personal_economic_admission'] is False
    assert detail['parent_result_id'] == parent['result_id']
    compared = client.get(PREFIX + '/jobs/' + job + '/comparison')
    assert compared.status_code == 200 and compared.json()['parent_prediction_bytes_equal'] is True
    download = client.get(PREFIX + '/jobs/' + job + '/artifacts/predictions.parquet')
    assert download.status_code == 200 and sha256(download.content).hexdigest() == download.headers['x-artifact-sha256'] == detail['prediction_sha256']
    assert client.get(PREFIX + '/jobs/' + job + '/artifacts/parent-reference.json').status_code == 409
