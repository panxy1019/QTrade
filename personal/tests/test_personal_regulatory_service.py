"""Closed service configuration is dry, isolated and never account authority."""
from copy import deepcopy
from hashlib import pbkdf2_hmac
import json
import os
from pathlib import Path
import secrets

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import inventory
from qtrade.research.personal_regulatory_replay import NAMESPACE, PURPOSE
from qtrade.research.personal_regulatory_service import (
    SCHEMA, api_environment, load_private_identity, load_service_profile, require_api_interpreter,
)
from test_personal_regulatory_replay_jobs import control_queue
from test_personal_source_controls import put


def config_case(tmp_path):
    # This parent is explicitly a non-executable control fixture. Native source
    # validation remains the worker's duty; no HTTP service is started here.
    queue = control_queue(tmp_path)
    runtime = queue.scope.runtime_root
    private = runtime / 'private'; private.mkdir()
    source = Path(__file__).resolve().parents[1]
    scope, reference, template, preflight = [private / name for name in ['scope.json', 'reference.json', 'template.json', 'preflight.json']]
    put(scope, dict(schema_version='qtrade.personal-regulatory-replay-scope.v1', runtime_root=str(runtime),
        read_only_roots=[str(p) for p in queue.scope.read_only_roots], protected_roots=[str(p) for p in queue.scope.protected_roots]))
    put(reference, queue.reference); put(template, queue.template)
    report = dict(state='ACTUAL_PARENT_AND_BOTH_ECONOMIC_PATHS_REVALIDATED_NO_NEW_RUN',
        parent_reference_id=queue.reference['reference_id'], reference_document_sha256=file_hash(reference),
        template_document_sha256=file_hash(template), model_fitted_or_restored=False, portfolio_executed=False,
        queue_submitted=False, personal_economic_admission=False, historical_pit_certified=False,
        profit_or_alpha_certified=False, paper_admission=False, live_trading_enabled=False,
        purpose='LABELLED_NON_EXECUTABLE_PROFILE_CONTROL_FIXTURE')
    put(preflight, report)
    static = runtime / 'static'; static.mkdir(); (static / 'index.html').write_text('<p>Labelled static-build control fixture</p>')
    api, qlib = [queue.scope.read_only_roots[0] / name for name in ['api-python', 'qlib-python']]
    api.write_bytes(b'LABELLED_NON_EXECUTABLE_API_INTERPRETER_FIXTURE')
    qlib.write_bytes(b'LABELLED_NON_EXECUTABLE_QLIB_INTERPRETER_FIXTURE')
    module = 'src/qtrade/research/personal_regulatory_service.py'
    body = dict(schema_version=SCHEMA, namespace=NAMESPACE, purpose=PURPOSE, execution_mode='OBSERVED_HISTORY_DIAGNOSTIC_ONLY',
        source_root=str(source), source_sha256={module: file_hash(source / module)}, runtime_root=str(runtime),
        scope_path=str(scope), scope_sha256=file_hash(scope), reference_path=str(reference), reference_sha256=file_hash(reference),
        template_path=str(template), template_sha256=file_hash(template), preflight_path=str(preflight), preflight_sha256=file_hash(preflight),
        static_root=str(static), static_inventory=inventory(static), spool_root=str(queue.spool), runs_root=str(queue.runs),
        api_python=str(api), qlib_python=str(qlib), interpreter_sha256={'api': file_hash(api), 'qlib': file_hash(qlib)},
        api_python_version='3.14.6', qlib_python_version='3.11.17', browser_origin='http://localhost:18134',
        listen_host='127.0.0.1', listen_port=18136, cookie_name='qtrade_personal30k_diag_session',
        session_audience='personal-30k-diag-control-fixture', frozen_models=[], archive_contexts=[],
        paper_enabled=False, broker_enabled=False, live_trading_enabled=False, rolling_enabled=False)
    path = private / 'service-profile.json'; put(path, body)
    return path, body, queue


def private_case(profile):
    password, salt = secrets.token_urlsafe(24), secrets.token_bytes(16)
    body = dict(user='personal30k_unit', session_key=secrets.token_urlsafe(48), queue_key=secrets.token_urlsafe(48),
        password_hash='pbkdf2_sha256$100000$' + salt.hex() + '$' + pbkdf2_hmac('sha256', password.encode(), salt, 100000).hex())
    path = profile.runtime_root / 'private/identity.json'
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w', encoding='utf-8') as stream: json.dump(body, stream)
    return path, body


def test_profile_load_is_dry_and_api_env_excludes_old_credentials_roots_and_tracking(tmp_path, monkeypatch):
    path, body, queue = config_case(tmp_path)
    before = {str(p.relative_to(queue.scope.runtime_root)) for p in queue.scope.runtime_root.rglob('*')}
    profile = load_service_profile(path, file_hash(path))
    assert before == {str(p.relative_to(queue.scope.runtime_root)) for p in queue.scope.runtime_root.rglob('*')}
    private, _ = private_case(profile)
    identity = load_private_identity(profile, private)
    for name in ['QTRADE_GENERAL_RESEARCH_PROFILE', 'QTRADE_GENERAL_RESEARCH_SECRET', 'BROKER_PASSWORD', 'MLFLOW_TRACKING_URI']:
        monkeypatch.setenv(name, 'LABELLED_OLD_SETTING_MUST_NOT_SURVIVE')
    environment = api_environment(profile, identity)
    assert all(name not in environment for name in ['QTRADE_GENERAL_RESEARCH_PROFILE', 'QTRADE_GENERAL_RESEARCH_SECRET',
        'BROKER_PASSWORD', 'MLFLOW_TRACKING_URI', 'QTRADE_RESEARCH_QUEUE_SECRET', 'QTRADE_RESEARCH_QUEUE_KEY'])
    assert environment['QTRADE_RESEARCH_COOKIE_NAME'] == body['cookie_name']
    assert environment['QTRADE_RESEARCH_SESSION_AUDIENCE'] == body['session_audience']
    assert environment['LIVE_TRADING_ENABLED'] == 'false'
    assert Path(environment['HOME']).is_relative_to(profile.runtime_root)
    with pytest.raises(ValueError, match='WRONG_API_INTERPRETER'): require_api_interpreter(profile)


@pytest.mark.parametrize('change', ['old_schema', 'extra', 'live', 'paper', 'broker', 'rolling', 'frozen_models', 'archives',
    'cookie', 'audience', 'origin', 'port', 'listen_public', 'source_escape', 'scope_pin', 'template_pin',
    'preflight_admission', 'static_changed', 'interpreter_changed', 'scope_overlap', 'live_environment'])
def test_bad_profile_or_unverified_parent_rejects_without_creating_runtime_dirs(tmp_path, monkeypatch, change):
    path, body, queue = config_case(tmp_path)
    if change == 'old_schema': body['schema_version'] = 'qtrade.general-research-profile.v2'
    elif change == 'extra': body['account_index'] = 'LABELLED_FORBIDDEN_FIELD'
    elif change in {'live', 'paper', 'broker', 'rolling'}:
        body[{'live': 'live_trading_enabled', 'paper': 'paper_enabled', 'broker': 'broker_enabled', 'rolling': 'rolling_enabled'}[change]] = True
    elif change == 'frozen_models': body['frozen_models'] = ['old-model']
    elif change == 'archives': body['archive_contexts'] = ['old-context']
    elif change == 'cookie': body['cookie_name'] = 'qtrade_research_session'
    elif change == 'audience': body['session_audience'] = 'old-general-research'
    elif change == 'origin': body['browser_origin'] = 'https://example.invalid'
    elif change == 'port': body['listen_port'] = 18134
    elif change == 'listen_public': body['listen_host'] = '0.0.0.0'
    elif change == 'source_escape': body['source_sha256']['../private.py'] = '0' * 64
    elif change == 'scope_pin': body['scope_sha256'] = '0' * 64
    elif change == 'template_pin': body['template_sha256'] = '0' * 64
    elif change == 'preflight_admission':
        p = Path(body['preflight_path']); v = json.loads(p.read_bytes()); v['personal_economic_admission'] = True; put(p, v)
        body['preflight_sha256'] = file_hash(p)
    elif change == 'static_changed': (Path(body['static_root']) / 'index.html').write_text('changed')
    elif change == 'interpreter_changed': Path(body['qlib_python']).write_bytes(b'changed')
    elif change == 'scope_overlap': body['runs_root'] = body['spool_root']
    else: monkeypatch.setenv('LIVE_TRADING_ENABLED', 'true')
    put(path, body)
    before = {str(p.relative_to(queue.scope.runtime_root)) for p in queue.scope.runtime_root.rglob('*')}
    with pytest.raises(ValueError): load_service_profile(path, file_hash(path))
    assert before == {str(p.relative_to(queue.scope.runtime_root)) for p in queue.scope.runtime_root.rglob('*')}


@pytest.mark.parametrize('change', ['same_keys', 'extra_secret', 'weak_password_hash', 'wrong_private_path'])
def test_private_identity_is_separate_and_has_no_default_credentials(tmp_path, change):
    path, _, _ = config_case(tmp_path)
    profile = load_service_profile(path, file_hash(path)); private, value = private_case(profile)
    if change == 'same_keys': value['queue_key'] = value['session_key']
    elif change == 'extra_secret': value['old_queue_secret'] = 'LABELLED_FORBIDDEN_FIELD'
    elif change == 'weak_password_hash': value['password_hash'] = 'plaintext'
    else:
        private = profile.runtime_root / 'outside-private.json'
    put(private, value)
    with pytest.raises(ValueError): load_private_identity(profile, private)
