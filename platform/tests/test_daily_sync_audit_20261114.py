import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from scripts import audit_daily_sync_20261114_v2 as audit


def window_case():
    plan = {'maximum_runtime_seconds': 345600, 'absolute_deadline': '2026-11-18T08:00:00+08:00',
            'start_not_after': '2026-11-15T00:00:00+08:00',
            'future_days': ['2026-11-16', '2026-11-17']}
    window = {'opened_at': '2026-11-14T11:55:00+08:00',
              'deadline_at': plan['absolute_deadline'], 'maximum_runtime_seconds': 345600,
              'plan_sha256': 'a'*64}
    return plan, window


def test_exact_window_and_real_future_days():
    plan, window = window_case()
    opened, deadline = audit.check_window(plan, 'a'*64, window)
    assert opened < deadline


@pytest.mark.parametrize('change', ['past', 'deadline', 'duration', 'identity', 'expired'])
def test_false_window_is_rejected(change):
    plan, window = window_case()
    if change == 'past':
        plan['future_days'][0] = '2026-11-14'
    elif change == 'deadline':
        window['deadline_at'] = '2026-11-19T08:00:00+08:00'
    elif change == 'duration':
        window['maximum_runtime_seconds'] = 345601
    elif change == 'identity':
        window['plan_sha256'] = 'b'*64
    elif change == 'expired':
        window['opened_at'] = '2026-11-15T00:00:00+08:00'
    with pytest.raises(ValueError, match='AUDIT_WINDOW_SCOPE'):
        audit.check_window(plan, 'a'*64, window)


def test_base_chain_requires_immediate_previous_published_day(tmp_path):
    plan = {'service_root': str(tmp_path), 'initial_data_end': '2026-11-09',
            'target_days': ['2026-11-10', '2026-11-11']}
    path = tmp_path/'versions/2026-11-11/extension-plan.json'
    audit.entry.physical.create(path, {'base_root': str(tmp_path/'versions/2026-11-09'),
                                       'base_end': '2026-11-09'})
    with pytest.raises(ValueError, match='AUDIT_BASE_CHAIN'):
        audit.check_base(plan, '2026-11-11', {})


def test_all_recorded_child_groups_are_inspected(tmp_path, monkeypatch):
    audit.entry.physical.create(tmp_path/'children/leader.json',
                                {'leader_pid': 1234, 'new_process_group': True})
    monkeypatch.setattr(audit.entry.physical, 'live_process_group',
                        lambda pid: [{'pid': 1235, 'start': 'x'}] if pid == 1234 else [])
    assert audit.child_groups({'case': str(tmp_path)}) == {'1234': [{'pid': 1235, 'start': 'x'}]}
