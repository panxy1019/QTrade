"""Continue a sealed wire-budget snapshot under a separately frozen DATA plan.

Caller admission binds predecessor closure, sole writer, source and declared
limits before creating the snapshot and budget files in the new case directory.
"""
from __future__ import annotations

from datetime import UTC, date, datetime
import hashlib
import json
from pathlib import Path
import re

from qtrade.research import vendor_wire_budget_20261110 as previous

SCHEMA = 'qtrade.data-continuation-wire-budget.v1'
DAILY_LIMIT = 48000
REQUIRED = frozenset(('schema', 'plan_sha256', 'case_root', 'daily_limit', 'total_limit',
    'lineage', 'days', 'wire_calls_total', 'rpc_upper_bound_total', 'last_observed_at',
    'stopped', 'live_trading_enabled'))
OPTIONAL = frozenset(('last_operation', 'stop_code'))


def require(condition, code):
    if not condition:
        raise ValueError('WIRE_CONTINUATION_' + code)


def is_pin(value):
    return type(value) is str and re.fullmatch('[a-f0-9]{64}', value) is not None


def checked_path(path):
    path = Path(path)
    require(path.is_absolute() and not any(item.is_symlink() for item in (path, *path.parents)),
            'SNAPSHOT_PATH')
    return path.resolve(strict=True)


def continued_shape(value):
    require(type(value) is dict and REQUIRED <= set(value) <= REQUIRED | OPTIONAL, 'FIELDS')
    require(value['schema'] == SCHEMA and is_pin(value['plan_sha256'])
        and value['daily_limit'] == DAILY_LIMIT and previous.integer(value['total_limit'])
        and type(value['stopped']) is bool and value['live_trading_enabled'] is False, 'IDENTITY')
    require(type(value['case_root']) is str and Path(value['case_root']).is_absolute(), 'CASE_ROOT')
    lineage = value['lineage']
    require(type(lineage) is dict
        and set(lineage) == {'prior_plan_sha256', 'prior_sha256', 'prior_path'}
        and is_pin(lineage['prior_plan_sha256']) and is_pin(lineage['prior_sha256'])
        and type(lineage['prior_path']) is str, 'LINEAGE')
    snapshot = checked_path(lineage['prior_path'])
    require(snapshot.is_file() and snapshot.parent == checked_path(value['case_root']),
            'SNAPSHOT_CASE_SCOPE')
    require(type(value['days']) is dict, 'DAYS')
    observed = value['last_observed_at']
    require(observed is None or type(observed) is str, 'CLOCK_TYPE')
    if observed:
        previous.aware(observed)


def validate_balance(value, prior):
    continued_shape(value)
    require(prior['stopped'] is False, 'PRIOR_STOPPED')
    require(value['lineage']['prior_plan_sha256'] == prior['plan_sha256']
        and value['plan_sha256'] != prior['plan_sha256'], 'PLAN_LINEAGE')
    require(set(prior['days']) <= set(value['days']), 'CARRIED_DAY_REMOVED')
    units = wires = 0
    for day, item in value['days'].items():
        require(type(day) is str and date.fromisoformat(day).isoformat() == day, 'DAY')
        require(type(item) is dict and set(item) == {'carried_units', 'wire_calls', 'rpc_upper_bound'},
                'DAY_FIELDS')
        carried = prior['days'].get(day, {}).get('rpc_upper_bound', 0)
        require(previous.integer(item['carried_units']) and item['carried_units'] == carried
            and previous.integer(item['wire_calls'])
            and previous.integer(item['rpc_upper_bound'])
            and item['rpc_upper_bound'] == carried + item['wire_calls'] <= DAILY_LIMIT,
            'CARRIED_BALANCE')
        units += item['rpc_upper_bound']
        wires += item['wire_calls']
    require(previous.integer(value['rpc_upper_bound_total']) and previous.integer(value['wire_calls_total'])
        and units == value['rpc_upper_bound_total'] <= value['total_limit']
        and wires == value['wire_calls_total'], 'TOTAL_BALANCE')
    if wires:
        require(bool(value['last_observed_at']), 'WIRE_CLOCK_REQUIRED')
    if prior.get('last_observed_at'):
        require(bool(value['last_observed_at'])
            and previous.aware(value['last_observed_at']) >= previous.aware(prior['last_observed_at']),
            'CLOCK_REGRESSION')


def read_snapshot(path, expected_sha256):
    """Validate predecessor files from the original wire schema through this schema."""
    require(is_pin(expected_sha256), 'SNAPSHOT_PIN')
    pending = []
    seen = set()
    while True:
        path = checked_path(path)
        require(path not in seen, 'SNAPSHOT_CYCLE')
        seen.add(path)
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected_sha256, 'SNAPSHOT_PIN')
        value = json.loads(raw)
        require(type(value) is dict, 'SNAPSHOT_OBJECT')
        if value.get('schema') == previous.SCHEMA:
            require(is_pin(value.get('plan_sha256')), 'PRIOR_PLAN')
            meter = previous.WireBudget(path, value['plan_sha256'], value['lineage']['prior_sha256'],
                lambda: False, lambda: False)
            prior = meter._load()
            require(hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha256, 'SNAPSHOT_CHANGED')
            require(all(previous.integer(item['carried_units'])
                and previous.integer(item['rpc_upper_bound']) for item in prior['days'].values()),
                'PRIOR_DAY_TYPES')
            require(not prior['wire_calls_total'] or bool(prior.get('last_observed_at')),
                    'PRIOR_WIRE_CLOCK_REQUIRED')
            if prior.get('last_observed_at'):
                previous.aware(prior['last_observed_at'])
            break
        continued_shape(value)
        pending.append(value)
        path = Path(value['lineage']['prior_path'])
        expected_sha256 = value['lineage']['prior_sha256']
    for value in reversed(pending):
        validate_balance(value, prior)
        prior = value
    return prior


def continued_budget(prior_snapshot, expected_prior_sha256, new_plan_sha256, *,
                     expected_prior_plan_sha256, total_limit):
    """Build the create-only caller input from a frozen predecessor snapshot file."""
    snapshot = checked_path(prior_snapshot)
    prior = read_snapshot(snapshot, expected_prior_sha256)
    require(prior['stopped'] is False, 'PRIOR_STOPPED')
    require(prior['plan_sha256'] == expected_prior_plan_sha256 and is_pin(new_plan_sha256)
        and new_plan_sha256 != expected_prior_plan_sha256, 'NEW_PLAN_IDENTITY')
    require(previous.integer(total_limit) and total_limit >= prior['rpc_upper_bound_total'], 'DECLARED_LIMIT')
    return {'schema': SCHEMA, 'plan_sha256': new_plan_sha256, 'case_root': str(snapshot.parent),
        'daily_limit': DAILY_LIMIT, 'total_limit': total_limit,
        'lineage': {'prior_plan_sha256': expected_prior_plan_sha256,
            'prior_sha256': expected_prior_sha256, 'prior_path': str(snapshot)},
        'days': {day: {'carried_units': item['rpc_upper_bound'], 'wire_calls': 0,
            'rpc_upper_bound': item['rpc_upper_bound']} for day, item in prior['days'].items()},
        'wire_calls_total': 0, 'rpc_upper_bound_total': prior['rpc_upper_bound_total'],
        'last_observed_at': prior.get('last_observed_at'), 'stopped': False,
        'live_trading_enabled': False}


class ContinuationWireBudget(previous.WireBudget):
    """Reuse the reviewed SDK transport scope with declared continuation accounting."""

    def __init__(self, path, plan_sha, prior_sha, verify_lease_and_window, verify_sdk_source, *,
                 total_limit, clock=lambda: datetime.now(UTC)):
        super().__init__(path, plan_sha, prior_sha, verify_lease_and_window, verify_sdk_source, clock=clock)
        require(is_pin(plan_sha) and is_pin(prior_sha) and previous.integer(total_limit), 'METER_IDENTITY')
        self.total_limit = total_limit

    def _load(self):
        path = checked_path(self.path)
        value = previous.native.read_json(path)
        continued_shape(value)
        require(value['plan_sha256'] == self.plan_sha and value['total_limit'] == self.total_limit
            and checked_path(value['case_root']) == path.parent
            and value['lineage']['prior_sha256'] == self.prior_sha, 'METER_BINDING')
        prior = read_snapshot(value['lineage']['prior_path'], self.prior_sha)
        validate_balance(value, prior)
        return value

    def _debit(self, operation):
        self._guards()
        value = self._load()
        self._guards()
        previous.require(not value['stopped'], 'STICKY_STOP')
        observed = self.clock()
        previous.require(observed.tzinfo is not None, 'AWARE_CLOCK_REQUIRED')
        if value.get('last_observed_at'):
            previous.require(observed >= previous.aware(value['last_observed_at']), 'CLOCK_REGRESSION')
        day = observed.astimezone(previous.ZONE).date().isoformat()
        item = value['days'].get(day, {'carried_units': 0, 'wire_calls': 0, 'rpc_upper_bound': 0})
        if item['rpc_upper_bound'] + 1 > DAILY_LIMIT or value['rpc_upper_bound_total'] + 1 > self.total_limit:
            value.update(stopped=True, stop_code='WIRE_BUDGET_EXHAUSTED', last_observed_at=observed.isoformat())
            previous.native.write_json(self.path, value)
            raise ValueError('WIRE_BUDGET_EXHAUSTED')
        value['days'][day] = {**item, 'wire_calls': item['wire_calls'] + 1,
                            'rpc_upper_bound': item['rpc_upper_bound'] + 1}
        value.update(wire_calls_total=value['wire_calls_total'] + 1,
            rpc_upper_bound_total=value['rpc_upper_bound_total'] + 1,
            last_observed_at=observed.isoformat(), last_operation=operation)
        previous.native.write_json(self.path, value)
