"""Closed standalone personal diagnostic profile and independent API identity.

Adapt S1's environment/path/cookie/audience isolation to this explicit replay
backend. Never load a GeneralResearch profile, account index, old queue secret,
archive context or mutable data CURRENT. Loading/configuring starts no service.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import sys
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import inventory, plain_path, read_json
from qtrade.research.personal.fees import require
from qtrade.research.personal.identity import disjoint
from qtrade.research.personal.prepared_storage import StorageScope
from qtrade.research.personal_regulatory_replay import NAMESPACE, PURPOSE, TEMPLATE_ID
from qtrade.research.personal_regulatory_replay_jobs import PersonalRegulatoryReplayQueue

SCHEMA = 'qtrade.personal-regulatory-diagnostic-service.v1'
FIELDS = {'schema_version', 'namespace', 'purpose', 'execution_mode', 'source_root', 'source_sha256',
    'runtime_root', 'scope_path', 'scope_sha256', 'reference_path', 'reference_sha256', 'template_path', 'template_sha256',
    'preflight_path', 'preflight_sha256', 'static_root', 'static_inventory', 'spool_root', 'runs_root',
    'api_python', 'qlib_python', 'interpreter_sha256', 'api_python_version', 'qlib_python_version',
    'browser_origin', 'listen_host', 'listen_port', 'cookie_name', 'session_audience',
    'frozen_models', 'archive_contexts', 'paper_enabled', 'broker_enabled', 'live_trading_enabled', 'rolling_enabled'}
SECRET_FIELDS = {'user', 'password_hash', 'session_key', 'queue_key'}
API_ENVIRONMENT = {'SYSTEMROOT', 'WINDIR', 'COMSPEC', 'PATHEXT', 'LANG', 'LC_ALL', 'LC_CTYPE', 'TZ'}


@dataclass(frozen=True)
class PersonalServiceProfile:
    path: Path
    sha256: str
    body: dict[str, Any]
    source_root: Path
    runtime_root: Path
    scope: StorageScope
    reference: dict[str, Any]
    template: dict[str, Any]

    def queue(self, secret: str) -> PersonalRegulatoryReplayQueue:
        return PersonalRegulatoryReplayQueue(Path(self.body['spool_root']), Path(self.body['runs_root']),
                                             self.scope, secret, self.reference, self.template)


def _document(path: str, expected: str, scope: StorageScope) -> dict[str, Any]:
    require(type(expected) is str and re.fullmatch(r'[a-f0-9]{64}', expected) is not None, 'PERSONAL_SERVICE_DOCUMENT_PIN')
    value = scope.input_path(Path(path))
    require(file_hash(value) == expected, 'PERSONAL_SERVICE_DOCUMENT_CHANGED')
    return read_json(value)


def load_service_profile(path: Path, expected_sha256: str) -> PersonalServiceProfile:
    require(os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() == 'false', 'PERSONAL_SERVICE_LIVE_ENV_FALSE')
    path = plain_path(path)
    require(file_hash(path) == expected_sha256, 'PERSONAL_SERVICE_PROFILE_PIN')
    value = read_json(path)
    require(set(value) == FIELDS and value['schema_version'] == SCHEMA and value['namespace'] == NAMESPACE and
            value['purpose'] == PURPOSE and value['execution_mode'] == 'OBSERVED_HISTORY_DIAGNOSTIC_ONLY',
            'PERSONAL_SERVICE_CLOSED_PROFILE')
    require(all(value[key] is False for key in ['paper_enabled', 'broker_enabled', 'live_trading_enabled', 'rolling_enabled']) and
            value['frozen_models'] == value['archive_contexts'] == [], 'PERSONAL_SERVICE_NO_ACCOUNT_OR_ARCHIVE_AUTHORITY')
    source = plain_path(Path(value['source_root']))
    runtime = plain_path(Path(value['runtime_root']))
    require(source == Path(__file__).resolve().parents[3] and disjoint(source, runtime) and
            path.is_relative_to(runtime / 'private'), 'PERSONAL_SERVICE_SOURCE_AND_PRIVATE_ROOT')
    require(type(value['source_sha256']) is dict and bool(value['source_sha256']) and
            'src/qtrade/research/personal_regulatory_service.py' in value['source_sha256'], 'PERSONAL_SERVICE_SOURCE_INVENTORY')
    for name, expected in value['source_sha256'].items():
        require(type(name) is str and not Path(name).is_absolute() and not PureWindowsPath(name).drive and '..' not in Path(name).parts,
                'PERSONAL_SERVICE_SOURCE_RELATIVE_PATH')
        require(re.fullmatch(r'[a-f0-9]{64}', expected) is not None and
                file_hash(plain_path(source / name)) == expected, 'PERSONAL_SERVICE_SOURCE_CHANGED')
    descriptor = plain_path(Path(value['scope_path']))
    require(descriptor.is_relative_to(runtime / 'private') and file_hash(descriptor) == value['scope_sha256'],
            'PERSONAL_SERVICE_SCOPE_PIN')
    scoped = read_json(descriptor)
    require(set(scoped) == {'schema_version', 'runtime_root', 'read_only_roots', 'protected_roots'} and
            scoped['schema_version'] == 'qtrade.personal-regulatory-replay-scope.v1' and
            scoped['runtime_root'] == str(runtime), 'PERSONAL_SERVICE_SCOPE_FIELDS')
    scope = StorageScope(runtime, tuple(Path(p) for p in scoped['read_only_roots']), tuple(Path(p) for p in scoped['protected_roots']))
    scope.validate()
    require(all('CURRENT' not in p.parts for p in scope.read_only_roots), 'PERSONAL_SERVICE_NO_MUTABLE_CURRENT')
    reference = _document(value['reference_path'], value['reference_sha256'], scope)
    template = _document(value['template_path'], value['template_sha256'], scope)
    preflight = _document(value['preflight_path'], value['preflight_sha256'], scope)
    require(template.get('template_id') == TEMPLATE_ID and template.get('parent_reference_id') == reference.get('reference_id') and
            preflight.get('state') == 'ACTUAL_PARENT_AND_BOTH_ECONOMIC_PATHS_REVALIDATED_NO_NEW_RUN' and
            preflight.get('parent_reference_id') == reference.get('reference_id') and
            preflight.get('reference_document_sha256') == value['reference_sha256'] and
            preflight.get('template_document_sha256') == value['template_sha256'] and
            all(preflight.get(key) is False for key in ['model_fitted_or_restored', 'portfolio_executed', 'queue_submitted',
                'personal_economic_admission', 'historical_pit_certified', 'profit_or_alpha_certified', 'paper_admission', 'live_trading_enabled']),
            'PERSONAL_SERVICE_OWN_PARENT_PREFLIGHT_REQUIRED')
    static = plain_path(Path(value['static_root']))
    require(static.is_relative_to(runtime) and not static.is_relative_to(runtime / 'private') and
            type(value['static_inventory']) is dict and 'index.html' in value['static_inventory'] and
            inventory(static) == value['static_inventory'], 'PERSONAL_SERVICE_STATIC_BUILD_PIN')
    roots = [static, runtime / 'private', runtime / 'api-home', runtime / 'api-cache', runtime / 'api-temp',
             scope.destination(Path(value['spool_root']), fresh=False), scope.destination(Path(value['runs_root']), fresh=False)]
    require(all(root.parent == runtime for root in roots) and
            all(disjoint(a, b) for i, a in enumerate(roots) for b in roots[i + 1:]), 'PERSONAL_SERVICE_RUNTIME_ROOT_OVERLAP')
    browser_origin = value['browser_origin']
    origin = (re.fullmatch(r'http://localhost:([0-9]{1,5})', browser_origin)
              if isinstance(browser_origin, str) else None)
    listen_port = value['listen_port']
    require(value['listen_host'] == '127.0.0.1' and type(listen_port) is int and
            1024 <= listen_port <= 65535 and origin is not None and
            1024 <= int(origin[1]) <= 65535 and int(origin[1]) != listen_port,
            'PERSONAL_SERVICE_LOOPBACK_ORIGIN_PORT')
    require(type(value['cookie_name']) is str and value['cookie_name'] != 'qtrade_research_session' and
            re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', value['cookie_name']) is not None and
            type(value['session_audience']) is str and
            re.fullmatch(r'personal-30k-[A-Za-z0-9_.:-]{1,100}', value['session_audience']) is not None,
            'PERSONAL_SERVICE_INDEPENDENT_COOKIE_AND_AUDIENCE')
    require(set(value['interpreter_sha256']) == {'api', 'qlib'} and
            re.fullmatch(r'3\.14\.\d+', value['api_python_version']) is not None and
            re.fullmatch(r'3\.11\.\d+', value['qlib_python_version']) is not None, 'PERSONAL_SERVICE_SEPARATE_PYTHONS')
    for name in ['api', 'qlib']:
        executable = Path(value[name + '_python'])
        # Venv executables may be final-component symlinks; their containing
        # directory must have no aliases and the resolved binary bytes are pinned.
        require(executable.is_absolute() and executable.is_file(), 'PERSONAL_SERVICE_INTERPRETER_PATH')
        plain_path(executable.parent)
        require(file_hash(executable) == value['interpreter_sha256'][name], 'PERSONAL_SERVICE_INTERPRETER_CHANGED')
    require(value['api_python'] != value['qlib_python'], 'PERSONAL_SERVICE_PYTHONS_MUST_DIFFER')
    return PersonalServiceProfile(path, expected_sha256, value, source, runtime, scope, reference, template)


def load_private_identity(profile: PersonalServiceProfile, path: Path) -> dict[str, str]:
    path = plain_path(path)
    require(path.is_relative_to(profile.runtime_root / 'private') and path != profile.path and
            path.stat().st_size <= 5000 and path.stat().st_nlink == 1,
            'PERSONAL_SERVICE_PRIVATE_IDENTITY_PATH')
    if os.name == 'posix':
        require(stat.S_IMODE(path.stat().st_mode) == 0o600 and path.stat().st_uid == os.geteuid(), 'PERSONAL_SERVICE_PRIVATE_MODE')
    value = read_json(path)
    require(set(value) == SECRET_FIELDS and all(type(v) is str for v in value.values()), 'PERSONAL_SERVICE_SECRET_FIELDS')
    require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]{0,63}', value['user']) is not None and
            len(value['session_key']) >= 32 and len(value['queue_key']) >= 32 and value['session_key'] != value['queue_key'],
            'PERSONAL_SERVICE_INDEPENDENT_NEW_IDENTITY')
    parts = value['password_hash'].split('$')
    require(len(parts) == 4 and parts[0] == 'pbkdf2_sha256' and parts[1].isdigit() and 100000 <= int(parts[1]) <= 500000 and
            re.fullmatch(r'[a-f0-9]{32,128}', parts[2]) is not None and len(parts[2]) % 2 == 0 and
            re.fullmatch(r'[a-f0-9]{64}', parts[3]) is not None, 'PERSONAL_SERVICE_PASSWORD_HASH_FORMAT')
    return value


def api_environment(profile: PersonalServiceProfile, identity: dict[str, str]) -> dict[str, str]:
    require(os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() == 'false', 'PERSONAL_SERVICE_LIVE_ENV_FALSE')
    value, runtime = profile.body, profile.runtime_root
    environment = {key: val for key, val in os.environ.items() if key.upper() in API_ENVIRONMENT}
    search = [str(Path(value['api_python']).parent), os.defpath]
    if os.name == 'nt': search.insert(1, str(Path(os.environ['SYSTEMROOT']) / 'System32'))
    environment.update(PATH=os.pathsep.join(search), LIVE_TRADING_ENABLED='false', PYTHONDONTWRITEBYTECODE='1',
        PYTHONNOUSERSITE='1', PYTHONPATH=str(profile.source_root / 'src') + os.pathsep + str(profile.source_root),
        HOME=str(runtime / 'api-home'), USERPROFILE=str(runtime / 'api-home'),
        APPDATA=str(runtime / 'api-cache'), LOCALAPPDATA=str(runtime / 'api-cache'),
        XDG_CACHE_HOME=str(runtime / 'api-cache'), XDG_CONFIG_HOME=str(runtime / 'api-cache'),
        XDG_DATA_HOME=str(runtime / 'api-cache'), MPLCONFIGDIR=str(runtime / 'api-cache' / 'matplotlib'),
        TMP=str(runtime / 'api-temp'), TEMP=str(runtime / 'api-temp'), TMPDIR=str(runtime / 'api-temp'),
        QTRADE_RESEARCH_USER=identity['user'], QTRADE_RESEARCH_PASSWORD_HASH=identity['password_hash'],
        QTRADE_RESEARCH_SESSION_KEY=identity['session_key'], QTRADE_RESEARCH_COOKIE_NAME=value['cookie_name'],
        QTRADE_RESEARCH_SESSION_AUDIENCE=value['session_audience'], QTRADE_RESEARCH_ORIGIN=value['browser_origin'])
    return environment


def require_api_interpreter(profile: PersonalServiceProfile) -> None:
    require(Path(sys.executable).absolute() == Path(profile.body['api_python']).absolute() and
            sys.version.split()[0] == profile.body['api_python_version'], 'PERSONAL_SERVICE_WRONG_API_INTERPRETER')
