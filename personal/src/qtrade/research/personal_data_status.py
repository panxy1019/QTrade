"""Bounded, pinned data observations for the independent personal research UI.

Reuse audit: Calendar supplies the existing exchange-day/16:30 daily boundary.
The research contract's plain_path supplies physical-path checks. vn.py's
gateway and account components have no immutable research-freshness receipt.
This reader opens only the runtime pin and its content-addressed JSON receipt.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from typing import Any

from qtrade.market_data.akshare import SHANGHAI
from qtrade.monitoring.data_freshness import Calendar
from qtrade.research.qlib_core.contract import plain_path

PIN_SCHEMA = 'qtrade.personal-data-status-pin.v1'
RECEIPT_SCHEMA = 'qtrade.personal-data-status.v1'
RESPONSE_SCHEMA = 'qtrade.personal-data-status-response.v1'
MODULE_SOURCE = 'src/qtrade/research/personal_data_status.py'
CALENDAR_SOURCE = 'configs/observer_calendar_2026.json'
MAX_RECEIPT_BYTES = 262144
DATA_KINDS = {'QUOTE_SNAPSHOT', 'RAW_DAILY', 'HFQ_DAILY', 'ADJUSTMENT_FACTOR', 'STOCK_STATUS', 'CALENDAR'}
SCOPES = {'personal-mainboard-accepted-universe', 'personal-mainboard-current-snapshot'}
REASONS = {'SOURCE_QUERY_FAILED', 'SOURCE_STALE', 'UPSTREAM_SERVICE_STOPPED', 'NOT_YET_COLLECTED',
           'HISTORICAL_PANEL_PENDING', 'SOURCE_COVERAGE_INCOMPLETE', 'SOURCE_VALIDATION_FAILED'}
SOURCE_FIELDS = {'source_id', 'data_kind', 'scope', 'latest_available_session', 'latest_complete_session',
                 'coverage', 'reason_codes'}


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError('PERSONAL_DATA_STATUS_INVALID')


def _read_bytes(path: Path, maximum: int) -> bytes:
    path = plain_path(path)
    with path.open('rb') as stream:
        info = os.fstat(stream.fileno())
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= maximum)
        raw = stream.read(maximum + 1)
    _require(0 < len(raw) <= maximum)
    return raw


def _json(raw: bytes) -> dict[str, Any]:
    def pairs(items):
        _require(len(items) == len(dict(items)))
        return dict(items)

    def constant(_):
        raise ValueError('PERSONAL_DATA_STATUS_INVALID')

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    _require(type(value) is dict)
    return value


def _session(value: Any) -> str:
    _require(type(value) is str and re.fullmatch(r'\d{4}-\d{2}-\d{2}', value) is not None)
    _require(date.fromisoformat(value).isoformat() == value)
    return value


def _clock(value: Any) -> datetime:
    _require(type(value) is str and len(value) <= 40 and 'T' in value)
    clock = datetime.fromisoformat(value)
    _require(clock.tzinfo is not None and clock.utcoffset() is not None)
    return clock


def _source_pinned(source_root: Path, pins: dict[str, str], name: str, maximum: int) -> bytes:
    expected = pins.get(name)
    _require(type(expected) is str and re.fullmatch(r'[a-f0-9]{64}', expected) is not None)
    raw = _read_bytes(source_root / name, maximum)
    _require(sha256(raw).hexdigest() == expected)
    return raw


def _expected(source_root: Path, pins: dict[str, str], now: datetime) -> tuple[dict[str, Any], Calendar | None]:
    try:
        raw = _source_pinned(source_root, pins, CALENDAR_SOURCE, 65536)
        document = _json(raw)
        _require(document['timezone'] == 'Asia/Shanghai')
        calendar = Calendar(document)
        expected = calendar.expected(now, 'daily').date().isoformat()
        return dict(expected_target_session=expected, expected_status='VERIFIED', calendar_sha256=sha256(raw).hexdigest()), calendar
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return dict(expected_target_session=None, expected_status='UNKNOWN', calendar_sha256=None), None


def _checked_source(value: Any, target: str, observed: datetime, expected: str | None,
                    calendar: Calendar | None) -> dict[str, Any]:
    _require(type(value) is dict and set(value) == SOURCE_FIELDS)
    _require(type(value['source_id']) is str and re.fullmatch(r'[a-z][a-z0-9-]{0,63}', value['source_id']) is not None)
    _require(type(value['data_kind']) is str and value['data_kind'] in DATA_KINDS and
             type(value['scope']) is str and value['scope'] in SCOPES)
    available, complete = value['latest_available_session'], value['latest_complete_session']
    observed_day = observed.astimezone(SHANGHAI).date().isoformat()
    for session in [available, complete]:
        _require(session is None or _session(session) <= min(target, observed_day))
        if session is not None and calendar is not None and calendar.start <= date.fromisoformat(session) <= calendar.end:
            _require(calendar.is_open(date.fromisoformat(session)))
    _require(complete is None or available is not None and complete <= available)
    _require(complete is None or expected is None or complete <= expected)
    if value['data_kind'] in {'RAW_DAILY', 'HFQ_DAILY', 'ADJUSTMENT_FACTOR', 'STOCK_STATUS'}:
        _require(available is None or expected is None or available <= expected)
    if calendar is not None and calendar.start <= observed.astimezone(SHANGHAI).date() <= calendar.end:
        observed_expected = calendar.expected(observed, 'daily').date().isoformat()
        _require(complete is None or complete <= observed_expected)
        if value['data_kind'] in {'RAW_DAILY', 'HFQ_DAILY', 'ADJUSTMENT_FACTOR', 'STOCK_STATUS'}:
            _require(available is None or available <= observed_expected)
    coverage = value['coverage']
    _require(type(coverage) is dict and set(coverage) == {'unit', 'expected', 'covered', 'missing', 'failed'})
    _require(type(coverage['unit']) is str and coverage['unit'] in {'INSTRUMENTS', 'INSTRUMENT_SESSIONS', 'SESSIONS'})
    _require(all(type(coverage[key]) is int and 0 <= coverage[key] <= 10**9
                 for key in ['expected', 'covered', 'missing', 'failed']))
    _require(coverage['expected'] > 0 and coverage['covered'] + coverage['missing'] + coverage['failed'] == coverage['expected'])
    _require(coverage['covered'] == 0 or available is not None)
    reasons = value['reason_codes']
    _require(type(reasons) is list and len(reasons) <= len(REASONS) and
             all(type(reason) is str and reason in REASONS for reason in reasons) and len(set(reasons)) == len(reasons))
    state = 'UNAVAILABLE'
    if coverage['covered'] > 0:
        state = 'COMPLETE' if coverage['covered'] == coverage['expected'] and complete == target else 'PARTIAL'
    freshness = 'UNKNOWN' if expected is None else 'FRESH' if state == 'COMPLETE' and complete >= expected and not reasons else 'STALE'
    reasons = list(reasons)
    if state != 'COMPLETE' and 'SOURCE_COVERAGE_INCOMPLETE' not in reasons:
        reasons.append('SOURCE_COVERAGE_INCOMPLETE')
    if freshness == 'STALE' and 'SOURCE_STALE' not in reasons:
        reasons.append('SOURCE_STALE')
    return {**value, 'coverage_state': state, 'freshness': freshness, 'reason_codes': reasons}


def read_personal_data_status(runtime_root: Path, *, source_root: Path, source_sha256: dict[str, str],
                              now: datetime | None = None) -> dict[str, Any]:
    """Read one immutable public receipt, retaining unknown/missing states.

    The publisher writes ``public/data-status/<sha256>.json`` first, then
    atomically replaces ``public/data-status.json`` with its byte-count/hash pin.
    The receipt describes coverage through its requested_target_session.
    No source paths, raw provider exceptions, data panels or queue state are read.
    """
    now = datetime.now(timezone.utc) if now is None else now
    _require(now.tzinfo is not None and now.utcoffset() is not None)
    expected, calendar = _expected(source_root, source_sha256, now)
    result = dict(schema_version=RESPONSE_SCHEMA, receipt_state='MISSING', receipt_sha256=None,
                  requested_target_session=None, observed_at=None, checked_at=now.isoformat(),
                  observation_age_seconds=None, coverage_state='UNKNOWN', freshness='UNKNOWN',
                  sources=[], reason_codes=['NOT_YET_COLLECTED'], **expected)
    pin_path = runtime_root / 'public/data-status.json'
    try:
        if not pin_path.exists():
            return result
        _source_pinned(source_root, source_sha256, MODULE_SOURCE, 65536)
        pin = _json(_read_bytes(pin_path, 1024))
        _require(set(pin) == {'schema_version', 'receipt_sha256', 'receipt_bytes'} and pin['schema_version'] == PIN_SCHEMA)
        checksum, size = pin['receipt_sha256'], pin['receipt_bytes']
        _require(type(checksum) is str and re.fullmatch(r'[a-f0-9]{64}', checksum) is not None and
                 type(size) is int and 0 < size <= MAX_RECEIPT_BYTES)
        raw = _read_bytes(runtime_root / 'public/data-status' / (checksum + '.json'), MAX_RECEIPT_BYTES)
        _require(len(raw) == size and sha256(raw).hexdigest() == checksum)
        receipt = _json(raw)
        _require(set(receipt) == {'schema_version', 'requested_target_session', 'observed_at', 'sources'} and
                 receipt['schema_version'] == RECEIPT_SCHEMA)
        target, observed = _session(receipt['requested_target_session']), _clock(receipt['observed_at'])
        age = (now - observed).total_seconds()
        _require(age >= -60 and type(receipt['sources']) is list and 1 <= len(receipt['sources']) <= 8)
        sources = [_checked_source(source, target, observed, result['expected_target_session'], calendar) for source in receipt['sources']]
        _require(len({source['source_id'] for source in sources}) == len(sources))
        coverage_state = 'COMPLETE' if all(source['coverage_state'] == 'COMPLETE' for source in sources) else (
            'PARTIAL' if any(source['coverage']['covered'] > 0 for source in sources) else 'UNAVAILABLE')
        freshness = 'UNKNOWN' if result['expected_status'] == 'UNKNOWN' else (
            'FRESH' if all(source['freshness'] == 'FRESH' for source in sources) else 'STALE')
        result.update(receipt_state='VERIFIED', receipt_sha256=checksum, requested_target_session=target,
                      observed_at=observed.isoformat(), observation_age_seconds=max(0, int(age)),
                      coverage_state=coverage_state, freshness=freshness, sources=sources,
                      reason_codes=sorted({reason for source in sources for reason in source['reason_codes']}))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        result.update(receipt_state='INVALID', reason_codes=['SOURCE_VALIDATION_FAILED'])
    return result
