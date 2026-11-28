"""Supervisor ownership/timeout tests use labelled process spies, never OS kills."""
from pathlib import Path
import json
import os
import subprocess

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal_regulatory_replay_jobs import KIND
from qtrade.research.personal_regulatory_service import load_service_profile
from qtrade.research import personal_regulatory_worker as worker
from test_personal_regulatory_replay_jobs import body
from test_personal_regulatory_service import config_case, private_case
from test_personal_source_controls import put


def supervisor_case(tmp_path, monkeypatch):
    path, value, _ = config_case(tmp_path)
    value['spool_root'] = str(Path(value['runtime_root']) / 'supervised-spool')
    value['runs_root'] = str(Path(value['runtime_root']) / 'supervised-runs')
    put(path, value)
    profile = load_service_profile(path, file_hash(path)); private, _ = private_case(profile)
    monkeypatch.setattr(worker, 'process_identity', lambda pid: dict(pid=pid, startticks='CONTROL_TEST_START', state='R'))
    return worker.ReplaySupervisor(profile, private)


def fake_process(monkeypatch, supervisor, *, state='COMPLETED', exit_code=0, timeout=False):
    calls = []
    class Process:
        pid = 98765
        returncode = None
        def __init__(self, command, **kwargs): self.output = kwargs['stdout']; calls.append((command, kwargs))
        def communicate(self, input, timeout):
            assert input.endswith('\n') and len(input) > 32
            if timeout and globals_timeout[0]:
                globals_timeout[0] = False
                raise subprocess.TimeoutExpired('LABELLED_PROCESS_SPY', timeout)
            self.returncode = exit_code
            if exit_code: return None, None
            queue = supervisor.queue
            jobs = supervisor._pending(); job_id = jobs[0]
            request = queue.request(job_id)
            put(queue.spool / job_id / 'completion.json', queue._signed(dict(schema_version='qtrade.personal-regulatory-replay-completion.v1',
                queue_kind=KIND, job_id=job_id, task_id=request['task_id'], state=state,
                purpose='LABELLED_PROCESS_CONTROL_SPY_NOT_NATIVE_EXECUTION')))
            self.output.write(json.dumps({'operation': 'work-once', 'result': queue.status(job_id)})); self.output.flush()
            return None, None
        def wait(self, timeout): self.returncode = -15; return self.returncode
    globals_timeout = [timeout]
    monkeypatch.setattr(worker.subprocess, 'Popen', Process)
    return calls


def test_idle_supervisor_never_launches_computation_and_has_exclusive_signed_lease(tmp_path, monkeypatch):
    supervisor = supervisor_case(tmp_path, monkeypatch)
    def forbidden(*args, **kwargs): raise AssertionError('NO_PROCESS_WHEN_NO_SIGNED_REQUEST')
    monkeypatch.setattr(worker.subprocess, 'Popen', forbidden)
    supervisor.acquire()
    assert worker.worker_health(supervisor.profile, supervisor.queue)['ready'] is True
    assert supervisor.step() is None
    other = worker.ReplaySupervisor(supervisor.profile, supervisor.profile.runtime_root / 'private/identity.json')
    with pytest.raises(ValueError, match='EXISTING_LEASE'): other.acquire()
    assert not (supervisor.queue.spool / 'halt.json').exists()
    supervisor.release()
    assert worker.worker_health(supervisor.profile, supervisor.queue)['state'] == 'OFFLINE'


@pytest.mark.parametrize('state', ['COMPLETED', 'CANCELLED', 'REJECTED', 'FAILED'])
def test_one_signed_request_one_child_and_failure_or_rejection_halts_admission(tmp_path, monkeypatch, state):
    supervisor = supervisor_case(tmp_path, monkeypatch)
    job = supervisor.queue.submit(body(), actor='control-test')
    calls = fake_process(monkeypatch, supervisor, state=state)
    supervisor.acquire()
    assert supervisor.step()['state'] == state
    assert len(calls) == 1 and supervisor.queue.secret not in ' '.join(calls[0][0])
    assert calls[0][1]['start_new_session'] is True and calls[0][1]['stdin'] == subprocess.PIPE
    assert calls[0][1]['env']['LIVE_TRADING_ENABLED'] == 'false'
    assert not any(key.startswith(('QTRADE_', 'BROKER_', 'MLFLOW_')) for key in calls[0][1]['env'])
    if state in {'REJECTED', 'FAILED'}:
        assert (supervisor.queue.spool / 'halt.json').exists()
        with pytest.raises(ValueError, match='HALTED'): supervisor.queue.submit(body('b'), actor='control-test')
        with pytest.raises(ValueError, match='HALTED'): supervisor.step()
    else: assert supervisor.step() is None
    supervisor.release()


def test_nonzero_child_exit_stops_without_automatic_replay(tmp_path, monkeypatch):
    supervisor = supervisor_case(tmp_path, monkeypatch); supervisor.queue.submit(body(), actor='test')
    calls = fake_process(monkeypatch, supervisor, exit_code=3)
    supervisor.acquire(); result = supervisor.step()
    assert result['state'] == 'HALTED' and len(calls) == 1
    with pytest.raises(ValueError, match='HALTED'): supervisor.step()
    supervisor.release()


def test_timeout_terminates_only_matching_owned_process_group(tmp_path, monkeypatch):
    supervisor = supervisor_case(tmp_path, monkeypatch); supervisor.queue.submit(body(), actor='test')
    fake_process(monkeypatch, supervisor, timeout=True)
    kills = []
    monkeypatch.setattr(worker.os, 'getpgid', lambda pid: pid, raising=False)
    monkeypatch.setattr(worker.os, 'killpg', lambda pid, sig: kills.append((pid, sig)), raising=False)
    supervisor.acquire(); result = supervisor.step()
    assert result == {'state': 'HALTED', 'deadline_exceeded': True, 'native_result_published': False}
    assert kills == [(98765, worker.signal.SIGTERM)]
    supervisor.release()


def test_pid_reuse_mismatch_refuses_signal_and_requires_human_reconciliation(tmp_path, monkeypatch):
    supervisor = supervisor_case(tmp_path, monkeypatch); supervisor.queue.submit(body(), actor='test')
    fake_process(monkeypatch, supervisor, timeout=True)
    count, kills = [0], []
    def identity(pid):
        if pid == 98765: count[0] += 1
        return dict(pid=pid, startticks='INITIAL' if pid != 98765 or count[0] == 1 else 'REUSED_PID', state='R')
    monkeypatch.setattr(worker, 'process_identity', identity)
    monkeypatch.setattr(worker.os, 'getpgid', lambda pid: pid, raising=False)
    monkeypatch.setattr(worker.os, 'killpg', lambda pid, sig: kills.append((pid, sig)), raising=False)
    supervisor.acquire()
    with pytest.raises(ValueError, match='FOREIGN_PROCESS_KILL'): supervisor.step()
    assert kills == [] and (supervisor.queue.spool / 'halt.json').exists()
    supervisor.release()


@pytest.mark.parametrize('kind', ['supervisor', 'worker', 'claim'])
def test_stale_or_unowned_state_is_not_deleted_or_recovered(tmp_path, monkeypatch, kind):
    supervisor = supervisor_case(tmp_path, monkeypatch)
    if kind == 'supervisor':
        supervisor.lease.mkdir()
        put(supervisor.lease / 'owner.json', supervisor.queue._signed(dict(pid=1234, startticks='OLD', token='control')))
        monkeypatch.setattr(worker, 'process_identity', lambda pid: None if pid == 1234 else dict(pid=pid, startticks='NEW', state='R'))
        with pytest.raises(ValueError): supervisor.acquire()
        assert supervisor.lease.exists()
    elif kind == 'worker':
        lease = supervisor.queue.spool / 'worker-lease'; lease.mkdir()
        with pytest.raises(ValueError): supervisor.acquire()
        assert lease.exists()
    else:
        job = supervisor.queue.submit(body(), actor='test')
        put(supervisor.queue.spool / job['job_id'] / 'claim.json', supervisor.queue._signed(dict(job_id=job['job_id'], task_id=job['task_id'])))
        supervisor.acquire()
        with pytest.raises(ValueError, match='UNRECONCILED_CLAIM'): supervisor.step()
        supervisor.release()
    assert (supervisor.queue.spool / 'halt.json').exists()


def test_explicit_stop_does_not_dispatch_another_job(tmp_path, monkeypatch):
    supervisor = supervisor_case(tmp_path, monkeypatch); supervisor.queue.submit(body(), actor='test')
    def forbidden(*args, **kwargs): raise AssertionError('STOPPED_SUPERVISOR_MUST_NOT_LAUNCH')
    monkeypatch.setattr(worker.subprocess, 'Popen', forbidden)
    supervisor.acquire(); supervisor.stop_requested = True
    assert supervisor.step() is None
    supervisor.release()


@pytest.mark.parametrize('reused_after_term', [False, True])
def test_escalation_rechecks_identity_before_any_hard_kill(tmp_path, monkeypatch, reused_after_term):
    supervisor = supervisor_case(tmp_path, monkeypatch)
    reads, kills = [0], []
    def identity(pid):
        reads[0] += 1
        return dict(pid=pid, startticks='REUSED' if reused_after_term and reads[0] > 1 else 'OWNED', state='R')
    monkeypatch.setattr(worker, 'process_identity', identity)
    monkeypatch.setattr(worker.os, 'getpgid', lambda pid: pid, raising=False)
    monkeypatch.setattr(worker.os, 'killpg', lambda pid, sig: kills.append((pid, sig)), raising=False)
    monkeypatch.setattr(worker.signal, 'SIGKILL', 9, raising=False)
    class Child:
        pid = 98765
        calls = 0
        def wait(self, timeout):
            self.calls += 1
            if self.calls == 1: raise subprocess.TimeoutExpired('LABELLED_PROCESS_SPY', timeout)
            return -9
    child = Child()
    if reused_after_term:
        with pytest.raises(ValueError, match='FOREIGN_PROCESS_KILL'):
            supervisor._terminate_owned(child, dict(startticks='OWNED'))
        assert kills == [(98765, worker.signal.SIGTERM)]
    else:
        supervisor._terminate_owned(child, dict(startticks='OWNED'))
        assert kills == [(98765, worker.signal.SIGTERM), (98765, 9)]
