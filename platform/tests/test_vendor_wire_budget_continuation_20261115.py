"""Synthetic snapshot and transport coverage for DATA budget continuation."""
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest

from qtrade.research import vendor_wire_budget_20261110 as previous
from qtrade.research import vendor_wire_budget_continuation_20261115 as continuation

LEGACY_PLAN, PRIOR_PLAN, PLAN, NEXT_PLAN = ('a'*64, 'b'*64, 'c'*64, 'd'*64)
NOW = datetime(2026, 11, 18, 2, tzinfo=UTC)
FIELDS = 'date,code,open,high,low,close,preclose,volume,amount,adjustflag,tradestatus,isST'
QUERY = {'code': 'sh.600000', 'fields': FIELDS, 'start_date': '2026-01-01',
         'end_date': '2026-11-18', 'frequency': 'd', 'adjustflag': '3'}


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    monkeypatch.setenv('LIVE_TRADING_ENABLED', 'false')

    def deny(*args, **kwargs):
        raise AssertionError('SYNTHETIC_TEST_NETWORK_FORBIDDEN')

    monkeypatch.setattr(socket.socket, 'connect', deny)
    monkeypatch.setattr(socket.socket, 'connect_ex', deny)
    monkeypatch.setattr(socket, 'create_connection', deny)


def write(path, value):
    previous.native.write_json(path, value)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prior_wire(days=None):
    days = days or {'2026-11-17': {'calls': 10000, 'rpc_upper_bound': 25000}}
    legacy = {'schema': previous.PRIOR_SCHEMA, 'plan_sha256': LEGACY_PLAN,
        'days': days, 'calls_total': sum(row['calls'] for row in days.values()),
        'rpc_upper_bound_total': sum(row['rpc_upper_bound'] for row in days.values()),
        'daily_limit': 48000, 'total_limit': 144000, 'stopped': True,
        'live_trading_enabled': False, 'last_observed_at': '2026-11-17T00:00:00+00:00'}
    raw = json.dumps(legacy).encode()
    return previous.carried_budget(raw, hashlib.sha256(raw).hexdigest(), PRIOR_PLAN,
                                   expected_prior_plan_sha=LEGACY_PLAN)


def setup_case(tmp_path, *, days=None, prior=None, prior_plan=PRIOR_PLAN,
               plan=PLAN, limit=192000, now=NOW):
    folder = tmp_path/'case'
    folder.mkdir(parents=True)
    snapshot = folder/'predecessor-budget.json'
    write(snapshot, prior if prior is not None else prior_wire(days))
    snapshot_pin = sha(snapshot)
    path = folder/'vendor-budget.json'
    write(path, continuation.continued_budget(snapshot, snapshot_pin, plan,
        expected_prior_plan_sha256=prior_plan, total_limit=limit))
    guards = {'lease': True, 'source': True}
    clock = {'now': now}
    sent = []
    provider = {'code': '0'}
    transport = SimpleNamespace()

    def send(*args, **kwargs):
        saved = previous.native.read_json(path)
        sent.append((saved['wire_calls_total'], saved['rpc_upper_bound_total']))

    transport.send_msg = send

    def login():
        transport.send_msg('SYNTHETIC_LOGIN')
        return SimpleNamespace(error_code=provider['code'])

    def query(**kwargs):
        transport.send_msg('SYNTHETIC_QUERY')
        result = SimpleNamespace(error_code=provider['code'], per_page_count=2000)

        def next_page():
            transport.send_msg('SYNTHETIC_PAGE')
            return False

        result.next = next_page
        return result

    vendor = SimpleNamespace(login=login, logout=login, query_stock_basic=query,
        query_trade_dates=query, query_history_k_data_plus=query, query_unapproved=query)
    meter = continuation.ContinuationWireBudget(path, plan, snapshot_pin,
        lambda: guards['lease'], lambda: guards['source'], total_limit=limit,
        clock=lambda: clock['now'])
    return SimpleNamespace(path=path, snapshot=snapshot, snapshot_pin=snapshot_pin,
        meter=meter, guards=guards, clock=clock, transport=transport, vendor=vendor,
        provider=provider, sent=sent)


def test_source_modules_are_the_workspace_versions():
    repo = Path(__file__).resolve().parents[1]
    assert Path(continuation.__file__).resolve().is_relative_to(repo)
    assert Path(previous.__file__).resolve().is_relative_to(repo)


def test_prior_wire_and_legacy_bytes_remain_exact(tmp_path):
    case = setup_case(tmp_path)
    before = case.snapshot.read_bytes()
    value = case.meter._load()
    assert value['lineage']['prior_path'] == str(case.snapshot.resolve())
    assert value['rpc_upper_bound_total'] == 25000 and value['wire_calls_total'] == 0
    with case.meter.vendor_context(case.vendor, case.transport):
        case.vendor.login()
    assert case.sent == [(1, 25001)]
    assert case.snapshot.read_bytes() == before and sha(case.snapshot) == case.snapshot_pin


def test_repeated_continuation_retains_snapshot_files_and_all_day_balances(tmp_path):
    first = setup_case(tmp_path/'first')
    with first.meter.vendor_context(first.vendor, first.transport):
        first.vendor.login()
    old_raw = first.path.read_bytes()
    second = setup_case(tmp_path/'second', prior=json.loads(old_raw), prior_plan=PLAN,
                        plan=NEXT_PLAN, limit=240000, now=datetime(2026, 11, 19, 2, tzinfo=UTC))
    with second.meter.vendor_context(second.vendor, second.transport):
        second.vendor.login()
    saved = second.meter._load()
    assert saved['rpc_upper_bound_total'] == 25002 and saved['wire_calls_total'] == 1
    assert saved['days']['2026-11-17']['carried_units'] == 25000
    assert saved['days']['2026-11-18']['carried_units'] == 1
    assert saved['days']['2026-11-19']['wire_calls'] == 1
    assert second.snapshot.read_bytes() == old_raw
    assert first.path.read_bytes() == old_raw


def test_query_and_each_page_are_prepaid(tmp_path):
    case = setup_case(tmp_path)
    with case.meter.vendor_context(case.vendor, case.transport):
        result = case.vendor.query_history_k_data_plus(**QUERY)
        result.next()
        result.next()
    assert case.sent == [(1, 25001), (2, 25002), (3, 25003)]


def test_failed_send_keeps_charge_and_restores_bindings(tmp_path):
    case = setup_case(tmp_path)
    original_login = case.vendor.login

    def failed(*args, **kwargs):
        assert previous.native.read_json(case.path)['rpc_upper_bound_total'] == 25001
        raise OSError('SYNTHETIC_RECEIVE_FAILURE')

    case.transport.send_msg = failed
    with pytest.raises(OSError):
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()
    assert case.transport.send_msg is failed and case.vendor.login is original_login
    assert case.meter._load()['rpc_upper_bound_total'] == 25001


def test_same_day_debt_reaches_daily_limit_then_stops_before_send(tmp_path):
    case = setup_case(tmp_path, days={'2026-11-18': {'calls': 10000, 'rpc_upper_bound': 47999}})
    with pytest.raises(ValueError, match='WIRE_BUDGET_EXHAUSTED'):
        with case.meter.vendor_context(case.vendor, case.transport):
            result = case.vendor.query_history_k_data_plus(**QUERY)
            result.next()
    assert case.sent == [(1, 48000)]
    assert case.meter._load()['stopped'] is True
    with pytest.raises(ValueError, match='STICKY_STOP'):
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()


def test_explicit_cumulative_limit_192000_is_enforced(tmp_path):
    days = {day: {'calls': 10000, 'rpc_upper_bound': 48000}
            for day in ('2026-11-14', '2026-11-15', '2026-11-16')}
    case = setup_case(tmp_path, days=days)
    value = case.meter._load()
    value['days']['2026-11-18'] = {'carried_units': 0, 'wire_calls': 47999, 'rpc_upper_bound': 47999}
    value.update(wire_calls_total=47999, rpc_upper_bound_total=191999, last_observed_at=NOW.isoformat())
    write(case.path, value)
    with pytest.raises(ValueError, match='WIRE_BUDGET_EXHAUSTED'):
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()
            case.vendor.logout()
    assert case.sent == [(48000, 192000)]
    assert case.meter._load()['rpc_upper_bound_total'] == 192000


def test_declared_ceiling_can_be_lower_than_prior_ceiling_without_refunding_debt(tmp_path):
    case = setup_case(tmp_path, limit=25001)
    with pytest.raises(ValueError, match='WIRE_BUDGET_EXHAUSTED'):
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()
            case.vendor.logout()
    assert case.sent == [(1, 25001)]


@pytest.mark.parametrize('limit', [False, -1, 24999])
def test_invalid_declared_limit_is_rejected(tmp_path, limit):
    with pytest.raises(ValueError, match='DECLARED_LIMIT'):
        setup_case(tmp_path, limit=limit)


def test_stopped_predecessor_is_rejected_by_normal_continuation(tmp_path):
    prior = prior_wire()
    prior['stopped'] = True
    with pytest.raises(ValueError, match='PRIOR_STOPPED'):
        setup_case(tmp_path, prior=prior)


def test_actual_prior_pin_and_plan_are_required(tmp_path):
    case = setup_case(tmp_path)
    with pytest.raises(ValueError, match='SNAPSHOT_PIN'):
        continuation.continued_budget(case.snapshot, '0'*64, NEXT_PLAN,
            expected_prior_plan_sha256=PRIOR_PLAN, total_limit=192000)
    with pytest.raises(ValueError, match='NEW_PLAN_IDENTITY'):
        continuation.continued_budget(case.snapshot, case.snapshot_pin, NEXT_PLAN,
            expected_prior_plan_sha256='f'*64, total_limit=192000)


@pytest.mark.parametrize('change', ['erase_day', 'refund', 'boolean_carried', 'wire_total', 'ceiling', 'clock'])
def test_changed_balances_identity_and_clock_block_transport(tmp_path, change):
    case = setup_case(tmp_path)
    value = case.meter._load()
    if change == 'erase_day':
        value['days'] = {}
    elif change == 'refund':
        value['days']['2026-11-17']['carried_units'] = 0
    elif change == 'boolean_carried':
        value['days']['2026-11-18'] = {'carried_units': False, 'wire_calls': 0, 'rpc_upper_bound': 0}
    elif change == 'wire_total':
        value['wire_calls_total'] = False
    elif change == 'ceiling':
        value['total_limit'] += 1
    else:
        value['last_observed_at'] = '2026-11-16T00:00:00+00:00'
    write(case.path, value)
    with pytest.raises(ValueError):
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()
    assert case.sent == []


def test_ancestor_change_is_detected_after_repeated_continuation(tmp_path):
    first = setup_case(tmp_path/'first')
    second = setup_case(tmp_path/'second', prior=first.meter._load(), prior_plan=PLAN, plan=NEXT_PLAN)
    first.snapshot.write_bytes(b'{}')
    with pytest.raises(ValueError, match='SNAPSHOT_PIN'):
        with second.meter.vendor_context(second.vendor, second.transport):
            second.vendor.login()
    assert second.sent == []


def test_provider_denial_stays_stopped(tmp_path):
    case = setup_case(tmp_path)
    case.provider['code'] = '10001011'
    with pytest.raises(ValueError, match='PROVIDER_DENIAL'):
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()
    assert case.meter._load()['stopped'] is True and case.sent == [(1, 25001)]


@pytest.mark.parametrize('guard', ['lease', 'source'])
def test_caller_guards_are_enforced_before_each_send(tmp_path, guard):
    case = setup_case(tmp_path)
    with pytest.raises(ValueError):
        with case.meter.vendor_context(case.vendor, case.transport):
            case.guards[guard] = False
            case.vendor.login()
    assert case.sent == []


def test_captured_method_expires_with_context(tmp_path):
    case = setup_case(tmp_path)
    with case.meter.vendor_context(case.vendor, case.transport):
        captured = case.vendor.login
    with pytest.raises(ValueError, match='CONTEXT_EXPIRED_OR_FOREIGN_ACTOR'):
        captured()
    assert case.sent == []


def test_clock_regression_does_not_charge(tmp_path):
    case = setup_case(tmp_path)
    case.clock['now'] = datetime(2026, 11, 16, 2, tzinfo=UTC)
    with pytest.raises(ValueError, match='CLOCK_REGRESSION'):
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()
    assert case.sent == []


def test_shanghai_midnight_preserves_both_days_and_cumulative_debt(tmp_path):
    case = setup_case(tmp_path, now=datetime(2026, 11, 18, 15, 59, 59, tzinfo=UTC))
    with case.meter.vendor_context(case.vendor, case.transport):
        case.vendor.login()
        case.clock['now'] = datetime(2026, 11, 18, 16, 0, 1, tzinfo=UTC)
        case.vendor.logout()
    value = case.meter._load()
    assert value['days']['2026-11-17']['carried_units'] == 25000
    assert value['days']['2026-11-18']['wire_calls'] == 1
    assert value['days']['2026-11-19']['wire_calls'] == 1
    assert case.sent == [(1, 25001), (2, 25002)]


def test_current_budget_cannot_be_moved_to_another_case(tmp_path):
    case = setup_case(tmp_path)
    other = tmp_path/'other'
    other.mkdir()
    moved = other/'vendor-budget.json'
    moved.write_bytes(case.path.read_bytes())
    case.meter.path = moved
    with pytest.raises(ValueError, match='METER_BINDING'):
        with case.meter.vendor_context(case.vendor, case.transport):
            case.vendor.login()
    assert case.sent == []


@pytest.mark.parametrize('directory', [False, True])
def test_symlink_aliases_are_rejected(tmp_path, directory):
    case = setup_case(tmp_path)
    alias = tmp_path/'alias'
    target = case.snapshot.parent if directory else case.snapshot
    try:
        alias.symlink_to(target, target_is_directory=directory)
    except OSError:
        pytest.skip('The local account cannot create symlinks')
    path = alias/case.snapshot.name if directory else alias
    with pytest.raises(ValueError, match='SNAPSHOT_PATH'):
        continuation.read_snapshot(path, case.snapshot_pin)


def test_relative_snapshot_path_is_rejected(tmp_path, monkeypatch):
    case = setup_case(tmp_path)
    monkeypatch.chdir(case.snapshot.parent)
    with pytest.raises(ValueError, match='SNAPSHOT_PATH'):
        continuation.read_snapshot(Path(case.snapshot.name), case.snapshot_pin)


def test_snapshot_cycle_is_rejected_before_traversal_repeats(tmp_path, monkeypatch):
    case = setup_case(tmp_path)
    value = case.meter._load()
    value['lineage']['prior_path'] = str(case.path.resolve())
    value['lineage']['prior_sha256'] = '0'*64
    write(case.path, value)
    # Only this graph test replaces the hash function to construct a cyclic graph.
    monkeypatch.setattr(continuation, 'hashlib', SimpleNamespace(
        sha256=lambda raw: SimpleNamespace(hexdigest=lambda: '0'*64)))
    with pytest.raises(ValueError, match='SNAPSHOT_CYCLE'):
        continuation.read_snapshot(case.path, '0'*64)


def test_prior_wire_calls_require_an_aware_clock(tmp_path):
    prior = prior_wire()
    prior['days']['2026-11-18'] = {'carried_units': 0, 'wire_calls': 1, 'rpc_upper_bound': 1}
    prior.update(wire_calls_total=1, rpc_upper_bound_total=25001, last_observed_at=None)
    with pytest.raises(ValueError, match='PRIOR_WIRE_CLOCK_REQUIRED'):
        setup_case(tmp_path, prior=prior)


def test_live_guard_is_inherited(tmp_path, monkeypatch):
    case = setup_case(tmp_path)
    with pytest.raises(ValueError, match='LIVE_DISABLED_REQUIRED'):
        with case.meter.vendor_context(case.vendor, case.transport):
            monkeypatch.setenv('LIVE_TRADING_ENABLED', 'true')
            case.vendor.login()
    assert case.sent == []
