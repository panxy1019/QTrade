"""Pinned freshness observations preserve dates, gaps and old result identities."""
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from qtrade.api import personal_research as api
from qtrade.research import personal_data_status as status
from qtrade.research.data_versions import file_hash
from qtrade.research.personal_regulatory_service import load_service_profile
from test_personal_research_api import PREFIX, app_case
from test_personal_source_controls import put

NOW = datetime.fromisoformat('2026-11-13T19:00:00+08:00')
SOURCE = Path(__file__).resolve().parents[1]


def receipt():
    return dict(schema_version=status.RECEIPT_SCHEMA, requested_target_session='2026-11-13',
        observed_at='2026-11-13T18:45:00+08:00', sources=[dict(source_id='baostock', data_kind='RAW_DAILY',
            scope='personal-mainboard-accepted-universe', latest_available_session='2026-11-13',
            latest_complete_session='2026-11-13', coverage=dict(unit='INSTRUMENTS', expected=10, covered=10, missing=0, failed=0),
            reason_codes=[])])


def publish(runtime, value):
    raw = json.dumps(value, sort_keys=True).encode()
    checksum = sha256(raw).hexdigest()
    public = runtime / 'public'; (public / 'data-status').mkdir(parents=True, exist_ok=True)
    (public / 'data-status' / (checksum + '.json')).write_bytes(raw)
    pin = dict(schema_version=status.PIN_SCHEMA, receipt_sha256=checksum, receipt_bytes=len(raw))
    (public / 'data-status.json').write_text(json.dumps(pin))
    return checksum


@pytest.fixture
def reader(tmp_path):
    pins = {name: file_hash(SOURCE / name) for name in [status.MODULE_SOURCE, status.CALENDAR_SOURCE]}

    def read(now=NOW, **options):
        return status.read_personal_data_status(tmp_path, source_root=SOURCE,
                                                source_sha256=options.get('pins', pins), now=now)

    return read


def test_receipt_is_verified_against_exact_bytes_and_calendar_without_new_directories(tmp_path, reader, monkeypatch):
    missing = reader()
    assert missing['receipt_state'] == 'MISSING' and missing['expected_target_session'] == '2026-11-13'
    assert missing['freshness'] == missing['coverage_state'] == 'UNKNOWN'
    assert not list(tmp_path.iterdir())
    checksum = publish(tmp_path, receipt())
    monkeypatch.setattr(Path, 'rglob', lambda *args, **kwargs: pytest.fail('UNBOUNDED_INVENTORY_FORBIDDEN'))
    result = reader()
    assert result['receipt_state'] == 'VERIFIED' and result['receipt_sha256'] == checksum
    assert result['requested_target_session'] == result['sources'][0]['latest_complete_session'] == '2026-11-13'
    assert result['freshness'] == 'FRESH' and result['coverage_state'] == 'COMPLETE'
    assert result['observation_age_seconds'] == 900 and result['reason_codes'] == []


def test_later_session_expires_an_old_requested_target_while_weekends_retain_last_close(tmp_path, reader):
    publish(tmp_path, receipt())
    weekend = reader(datetime.fromisoformat('2026-11-15T19:00:00+08:00'))
    assert weekend['expected_target_session'] == '2026-11-13' and weekend['freshness'] == 'FRESH'
    before_close = reader(datetime.fromisoformat('2026-11-16T16:29:59+08:00'))
    assert before_close['expected_target_session'] == '2026-11-13' and before_close['freshness'] == 'FRESH'
    after_close = reader(datetime.fromisoformat('2026-11-16T16:30:00+08:00'))
    assert after_close['requested_target_session'] == '2026-11-13'
    assert after_close['expected_target_session'] == '2026-11-16' and after_close['freshness'] == 'STALE'
    assert after_close['coverage_state'] == 'COMPLETE'
    assert after_close['sources'][0]['reason_codes'] == ['SOURCE_STALE']


def test_partial_and_failed_coverage_stays_partial_with_source_reasons(tmp_path, reader):
    value = receipt(); source = value['sources'][0]
    source['coverage'].update(covered=8, missing=1, failed=1)
    source['latest_complete_session'] = '2026-11-09'
    source['reason_codes'] = ['SOURCE_QUERY_FAILED', 'HISTORICAL_PANEL_PENDING']
    publish(tmp_path, value)
    result = reader()
    assert result['coverage_state'] == 'PARTIAL' and result['freshness'] == 'STALE'
    assert result['sources'][0]['latest_available_session'] == '2026-11-13'
    assert result['sources'][0]['latest_complete_session'] == '2026-11-09'
    assert result['sources'][0]['coverage'] == source['coverage']
    assert {'SOURCE_QUERY_FAILED', 'HISTORICAL_PANEL_PENDING', 'SOURCE_COVERAGE_INCOMPLETE', 'SOURCE_STALE'} == set(result['reason_codes'])


def test_current_snapshot_does_not_fill_historical_daily_coverage(tmp_path, reader):
    value = receipt(); snapshot = value['sources'][0]
    snapshot.update(data_kind='QUOTE_SNAPSHOT', scope='personal-mainboard-current-snapshot')
    historical = deepcopy(snapshot)
    historical.update(source_id='baostock-history', data_kind='HFQ_DAILY', scope='personal-mainboard-accepted-universe',
        latest_available_session='2026-11-09', latest_complete_session='2026-11-09', reason_codes=['HISTORICAL_PANEL_PENDING'])
    historical['coverage'].update(covered=0, missing=10)
    value['sources'].append(historical); publish(tmp_path, value)
    result = reader()
    assert result['coverage_state'] == 'PARTIAL' and result['freshness'] == 'STALE'
    assert [source['coverage_state'] for source in result['sources']] == ['COMPLETE', 'UNAVAILABLE']
    assert [source['latest_complete_session'] for source in result['sources']] == ['2026-11-13', '2026-11-09']


def test_missing_price_sessions_cannot_claim_full_target_coverage(tmp_path, reader):
    value = receipt(); value['sources'][0]['latest_complete_session'] = '2026-11-12'
    publish(tmp_path, value)
    assert reader()['coverage_state'] == 'PARTIAL'
    assert reader()['freshness'] == 'STALE'


@pytest.mark.parametrize('kind', ['RAW_DAILY', 'HFQ_DAILY', 'ADJUSTMENT_FACTOR', 'STOCK_STATUS'])
def test_pre_close_daily_date_cannot_impersonate_a_completed_session(tmp_path, reader, kind):
    value = receipt(); value['observed_at'] = '2026-11-13T16:29:00+08:00'; value['sources'][0]['data_kind'] = kind
    publish(tmp_path, value)
    assert reader()['receipt_state'] == 'INVALID'


def test_intraday_snapshot_can_be_observed_without_a_completed_close(tmp_path, reader):
    value = receipt(); value['observed_at'] = '2026-11-13T16:00:00+08:00'
    value['sources'][0].update(data_kind='QUOTE_SNAPSHOT', latest_complete_session='2026-11-12')
    publish(tmp_path, value)
    result = reader()
    assert result['receipt_state'] == 'VERIFIED' and result['sources'][0]['latest_available_session'] == '2026-11-13'
    assert result['coverage_state'] == 'PARTIAL' and result['freshness'] == 'STALE'


@pytest.mark.parametrize('kind', ['RAW_DAILY', 'HFQ_DAILY', 'QUOTE_SNAPSHOT'])
def test_clock_tolerance_cannot_advance_the_current_daily_completion_boundary(tmp_path, reader, kind):
    value = receipt(); value['observed_at'] = '2026-11-13T16:30:00+08:00'; value['sources'][0]['data_kind'] = kind
    publish(tmp_path, value)
    result = reader(datetime.fromisoformat('2026-11-13T16:29:30+08:00'))
    assert result['expected_target_session'] == '2026-11-12'
    assert result['receipt_state'] == 'INVALID' and result['freshness'] == 'UNKNOWN'


@pytest.mark.parametrize('change', ['extra', 'unsafe_source', 'unsafe_reason', 'unsafe_scope', 'unsafe_kind', 'duplicate_source',
    'too_many_sources', 'future_clock', 'naive_clock', 'future_session', 'weekend_session', 'bad_date', 'complete_after_available',
    'bad_count', 'bool_count', 'missing_coverage', 'zero_expected', 'oversize_count', 'zero_covered_with_full_status'])
def test_malformed_or_untruthful_receipts_remain_unknown_without_private_values(tmp_path, reader, change):
    value = receipt(); source = value['sources'][0]; coverage = source['coverage']
    if change == 'extra': value['private_path'] = 'LABELLED_PRIVATE_PATH_MUST_NOT_APPEAR'
    if change == 'unsafe_source': source['source_id'] = '/private/LABELLED_PRIVATE_PATH_MUST_NOT_APPEAR'
    if change == 'unsafe_reason': source['reason_codes'] = ['LABELLED_PRIVATE_PATH_MUST_NOT_APPEAR']
    if change == 'unsafe_scope': source['scope'] = 'all-market-claimed-without-support'
    if change == 'unsafe_kind': source['data_kind'] = 'LIVE_PRICES'
    if change == 'duplicate_source': value['sources'] *= 2
    if change == 'too_many_sources': value['sources'] *= 9
    if change == 'future_clock': value['observed_at'] = '2026-11-13T20:00:00+08:00'
    if change == 'naive_clock': value['observed_at'] = '2026-11-13T18:45:00'
    if change == 'future_session': source['latest_available_session'] = '2026-11-16'
    if change == 'weekend_session': source['latest_complete_session'] = '2026-11-08'
    if change == 'bad_date': source['latest_available_session'] = '2026-11-31'
    if change == 'complete_after_available': source['latest_available_session'] = '2026-11-12'
    if change == 'bad_count': coverage['covered'] = 11
    if change == 'bool_count': coverage['covered'] = True
    if change == 'missing_coverage': coverage.pop('missing')
    if change == 'zero_expected': coverage.update(expected=0, covered=0)
    if change == 'oversize_count': coverage.update(expected=10**10, covered=10**10)
    if change == 'zero_covered_with_full_status': coverage.update(covered=0, missing=10); source['latest_available_session'] = None
    publish(tmp_path, value)
    result = reader()
    assert result['receipt_state'] == 'INVALID' and result['freshness'] == 'UNKNOWN'
    assert result['receipt_sha256'] is result['observed_at'] is result['requested_target_session'] is None
    assert result['sources'] == [] and 'LABELLED_PRIVATE_PATH_MUST_NOT_APPEAR' not in json.dumps(result)


@pytest.mark.parametrize('change', ['hash', 'bytes', 'path', 'extra', 'duplicate', 'too_large', 'receipt_removed', 'receipt_changed'])
def test_changed_missing_or_unsafe_pin_cannot_fall_back_to_another_receipt(tmp_path, reader, change):
    checksum = publish(tmp_path, receipt())
    path = tmp_path / 'public/data-status.json'; pin = json.loads(path.read_bytes())
    artifact = tmp_path / 'public/data-status' / (checksum + '.json')
    if change == 'hash': pin['receipt_sha256'] = 'f' * 64
    if change == 'bytes': pin['receipt_bytes'] += 1
    if change == 'path': pin['receipt_sha256'] = '../LABELLED_PRIVATE_PATH_MUST_NOT_APPEAR'
    if change == 'extra': pin['receipt_path'] = '/private/LABELLED_PRIVATE_PATH_MUST_NOT_APPEAR'
    if change == 'too_large': pin['receipt_bytes'] = status.MAX_RECEIPT_BYTES + 1
    if change == 'receipt_removed': artifact.unlink()
    if change == 'receipt_changed': artifact.write_bytes(artifact.read_bytes() + b' ')
    path.write_text(json.dumps(pin))
    if change == 'duplicate': path.write_text('{"schema_version":"duplicate","schema_version":"duplicate"}')
    result = reader()
    assert result['receipt_state'] == 'INVALID' and result['freshness'] == 'UNKNOWN'
    assert result['sources'] == [] and 'LABELLED_PRIVATE_PATH_MUST_NOT_APPEAR' not in json.dumps(result)


def test_unpinned_reader_or_calendar_and_expired_calendar_do_not_report_current(tmp_path, reader):
    publish(tmp_path, receipt())
    assert reader(pins={})['receipt_state'] == 'INVALID'
    module_only = {status.MODULE_SOURCE: file_hash(SOURCE / status.MODULE_SOURCE)}
    unverified_calendar = reader(pins=module_only)
    assert unverified_calendar['receipt_state'] == 'VERIFIED' and unverified_calendar['expected_status'] == 'UNKNOWN'
    assert unverified_calendar['freshness'] == 'UNKNOWN' and unverified_calendar['expected_target_session'] is None
    outside = reader(datetime.fromisoformat('2027-01-04T19:00:00+08:00'))
    assert outside['expected_status'] == outside['freshness'] == 'UNKNOWN'


def test_excessively_nested_json_is_an_invalid_receipt(tmp_path, reader):
    publish(tmp_path, receipt())
    raw = b'{"sources":' + b'[' * 2000 + b'0' + b']' * 2000 + b'}'
    checksum = sha256(raw).hexdigest()
    (tmp_path / 'public/data-status' / (checksum + '.json')).write_bytes(raw)
    put(tmp_path / 'public/data-status.json', dict(schema_version=status.PIN_SCHEMA, receipt_sha256=checksum, receipt_bytes=len(raw)))
    assert reader()['receipt_state'] == 'INVALID'


def test_data_status_api_is_read_only_and_old_catalog_still_works(tmp_path, monkeypatch):
    client, queue, profile, _, _ = app_case(tmp_path, monkeypatch)
    before = client.get(PREFIX + '/catalog').json()
    for _ in range(3):
        response = client.get(PREFIX + '/data-status')
        assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
        result = response.json()
        assert result['receipt_state'] == 'MISSING' and result['freshness'] == 'UNKNOWN'
        assert result['live_trading_enabled'] is result['paper_admission'] is result['external_order_transmission'] is False
        assert str(profile.runtime_root) not in response.text
    assert client.post(PREFIX + '/data-status', json={}).status_code == 405
    assert queue.jobs(actor='personal_api_unit') == [] and not any(queue.runs.iterdir())
    after = client.get(PREFIX + '/catalog').json()
    assert after['parent_result_id'] == before['parent_result_id']
    assert after['template_id'] == before['template_id']


def test_data_status_api_consumes_a_new_pinned_profile_and_keeps_queue_empty(tmp_path, monkeypatch):
    _, queue, old_profile, _, _ = app_case(tmp_path, monkeypatch)
    value = deepcopy(old_profile.body)
    value['source_sha256'].update({name: file_hash(SOURCE / name) for name in [status.MODULE_SOURCE, status.CALENDAR_SOURCE]})
    profile_path = old_profile.runtime_root / 'private/data-status-profile.json'
    put(profile_path, value)
    profile = load_service_profile(profile_path, file_hash(profile_path))
    monkeypatch.setattr(api, 'read_personal_data_status', lambda *args, **kwargs: status.read_personal_data_status(*args, **kwargs, now=NOW))
    client = TestClient(api.create_app(profile, profile.runtime_root / 'private/api-identity.json'), base_url=value['browser_origin'])
    checksum = publish(profile.runtime_root, receipt())
    result = client.get(PREFIX + '/data-status').json()
    assert result['receipt_state'] == 'VERIFIED' and result['receipt_sha256'] == checksum
    assert result['freshness'] == 'FRESH' and result['expected_target_session'] == result['requested_target_session'] == '2026-11-13'
    assert str(profile.runtime_root) not in json.dumps(result)
    assert queue.jobs(actor='personal_api_unit') == [] and not any(queue.runs.iterdir())
