"""Read-only worker health cannot become an account or recovery endpoint."""
import os

from qtrade.research.qlib_core.contract import write_once
from qtrade.research import personal_regulatory_worker as worker
from test_personal_research_api import app_case, PREFIX
from test_personal_regulatory_replay_jobs import body


def test_worker_offline_ready_and_halted_states_are_visible_without_recovery(tmp_path, monkeypatch):
    client, queue, profile, headers, login = app_case(tmp_path, monkeypatch)
    assert client.get(PREFIX + '/health').json()['state'] == 'OFFLINE'
    assert client.get(PREFIX + '/catalog').json()['worker']['ready'] is False
    lease = queue.spool / 'supervisor-lease'; lease.mkdir()
    write_once(lease / 'owner.json', queue._signed(dict(pid=os.getpid(), startticks='CONTROL_HEALTH_TEST', token='public-owner-token')))
    monkeypatch.setattr(worker, 'process_identity', lambda pid: dict(pid=pid, startticks='CONTROL_HEALTH_TEST', state='R'))
    assert client.get(PREFIX + '/health').json()['state'] == 'READY'
    login()
    job = client.post(PREFIX + '/jobs', json=body(), headers=headers).json()['job_id']
    assert client.get(PREFIX + '/jobs/' + job).json()['worker']['ready'] is True
    write_once(queue.spool / 'halt.json', queue._signed(dict(reason='CONTROL_HALT', new_risk_allowed=False)))
    assert client.get(PREFIX + '/health').json()['state'] == 'HALTED'
    assert client.post(PREFIX + '/jobs', json=body('b'), headers=headers).status_code == 409
    assert client.post(PREFIX + '/recover', json={}, headers=headers).status_code in {404, 405}
    assert (queue.spool / 'halt.json').exists()


def test_stale_owner_requires_reconciliation_and_never_claims_ready(tmp_path, monkeypatch):
    client, queue, _, _, _ = app_case(tmp_path, monkeypatch)
    lease = queue.spool / 'supervisor-lease'; lease.mkdir()
    write_once(lease / 'owner.json', queue._signed(dict(pid=1234, startticks='OLD_CONTROL_TEST', token='public-owner-token')))
    monkeypatch.setattr(worker, 'process_identity', lambda pid: dict(pid=pid, startticks='REUSED_CONTROL_PID', state='R'))
    assert client.get(PREFIX + '/health').json()['state'] == 'RECONCILIATION_REQUIRED'
    assert client.get(PREFIX + '/health').json()['ready'] is False
    assert lease.exists()
