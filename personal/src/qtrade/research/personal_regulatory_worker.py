"""One owned Qlib child at a time, processing only explicitly signed replay jobs.

This supervisor is an API-Python control process, not a strategy, account or
rolling trainer. It never retries a claimed/failed job or recovers a stale lease.
Timeout/failure stops new admission and requires explicit human reconciliation.
"""
from __future__ import annotations

from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import time
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import write_once
from qtrade.research.personal.fees import require
from qtrade.research.personal_regulatory_service import PersonalServiceProfile, load_private_identity


def process_identity(pid: int) -> dict[str, Any] | None:
    path = Path('/proc') / str(pid) / 'stat'
    try:
        fields = path.read_text().split(') ', 1)[1].split()
        return dict(pid=pid, startticks=fields[19], state=fields[0])
    except (OSError, ValueError, IndexError):
        return None


def worker_health(profile: PersonalServiceProfile, queue) -> dict[str, Any]:
    halted = (queue.spool / 'halt.json').exists()
    if halted:
        queue._read(queue.spool / 'halt.json')
    lease = queue.spool / 'supervisor-lease'
    if not lease.exists(): return dict(state='HALTED' if halted else 'OFFLINE', ready=False, queue_halted=halted)
    owner = queue._read(lease / 'owner.json')
    current = process_identity(owner['pid'])
    ready = current is not None and current['startticks'] == owner['startticks'] and current['state'] not in {'Z', 'T', 't', 'X'}
    return dict(state='HALTED' if halted else 'READY' if ready else 'RECONCILIATION_REQUIRED',
                ready=ready and not halted, queue_halted=halted)


class ReplaySupervisor:
    def __init__(self, profile: PersonalServiceProfile, private_path: Path):
        self.profile = profile
        identity = load_private_identity(profile, private_path)
        self.queue = profile.queue(identity['queue_key'])
        self.events = profile.runtime_root / 'worker-events'
        require(not self.events.is_symlink(), 'PERSONAL_SUPERVISOR_EVENT_ROOT_ALIAS')
        self.events.mkdir(exist_ok=True)
        self.stop_requested = False
        self.lease = self.queue.spool / 'supervisor-lease'
        self.token = None

    def _halt(self, reason: str) -> None:
        path = self.queue.spool / 'halt.json'
        if path.exists():
            value = self.queue._read(path)
            require(value.get('new_risk_allowed') is False, 'PERSONAL_SUPERVISOR_HALT_BINDING')
            return
        try:
            write_once(path, self.queue._signed(dict(reason=reason, halted_at=datetime.now(timezone.utc).isoformat(),
                                                    new_risk_allowed=False, automatic_recovery_allowed=False)))
        except FileExistsError:
            require(self.queue._read(path).get('new_risk_allowed') is False, 'PERSONAL_SUPERVISOR_HALT_BINDING')

    def acquire(self) -> None:
        require(not (self.queue.spool / 'halt.json').exists(), 'PERSONAL_SUPERVISOR_HALTED_RECONCILE_REQUIRED')
        current = process_identity(os.getpid())
        require(current is not None, 'PERSONAL_SUPERVISOR_LINUX_PROCESS_IDENTITY_REQUIRED')
        if self.lease.exists():
            if not worker_health(self.profile, self.queue)['ready']:
                self._halt('STALE_SUPERVISOR_LEASE_REQUIRES_HUMAN_RECONCILIATION')
            raise ValueError('PERSONAL_SUPERVISOR_EXISTING_LEASE_RECONCILE_REQUIRED')
        if (self.queue.spool / 'worker-lease').exists():
            self._halt('UNOWNED_WORKER_LEASE_REQUIRES_HUMAN_RECONCILIATION')
            raise ValueError('PERSONAL_SUPERVISOR_UNOWNED_WORKER_RECONCILE_REQUIRED')
        token = secrets.token_hex(16)
        pending = self.queue.spool / ('.supervisor-pending-' + token); pending.mkdir()
        try:
            write_once(pending / 'owner.json', self.queue._signed(dict(**current, token=token,
                started_at=datetime.now(timezone.utc).isoformat(), explicit_signed_jobs_only=True, rolling_enabled=False)))
            try: pending.rename(self.lease)
            except OSError as error:
                if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}: raise
                raise ValueError('PERSONAL_SUPERVISOR_EXISTING_LEASE_RECONCILE_REQUIRED') from None
            self.token = token
        finally:
            if pending.exists():
                (pending / 'owner.json').unlink(missing_ok=True); pending.rmdir()

    def release(self) -> None:
        if self.token is None: return
        owner = self.queue._read(self.lease / 'owner.json')
        require(owner.get('token') == self.token and owner.get('pid') == os.getpid(), 'PERSONAL_SUPERVISOR_LEASE_OWNER')
        (self.lease / 'owner.json').unlink(); self.lease.rmdir(); self.token = None

    def _pending(self) -> list[str]:
        # Completed jobs are skipped without rehashing numerical source files
        # each idle poll. Every candidate is fully authenticated before dispatch.
        candidates = []
        for path in sorted(self.queue.spool.iterdir()):
            if not path.is_dir() or re.fullmatch(r'[a-f0-9]{32}', path.name) is None: continue
            if (path / 'completion.json').exists(): continue
            if (path / 'claim.json').exists():
                self._halt('CLAIM_WITHOUT_TERMINAL_RECEIPT_REQUIRES_HUMAN_RECONCILIATION')
                raise ValueError('PERSONAL_SUPERVISOR_UNRECONCILED_CLAIM')
            if self.queue.status(path.name)['state'] in {'PENDING_VALIDATION', 'CANCEL_REQUESTED'}: candidates.append(path.name)
        return candidates

    def _terminate_owned(self, child, expected: dict[str, Any]) -> None:
        current = process_identity(child.pid)
        require(current is not None and current['startticks'] == expected['startticks'] and
                os.getpgid(child.pid) == child.pid, 'PERSONAL_SUPERVISOR_REFUSE_FOREIGN_PROCESS_KILL')
        os.killpg(child.pid, signal.SIGTERM)
        try: child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            current = process_identity(child.pid)
            require(current is not None and current['startticks'] == expected['startticks'] and
                    os.getpgid(child.pid) == child.pid, 'PERSONAL_SUPERVISOR_REFUSE_FOREIGN_PROCESS_KILL')
            os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=10)

    def step(self) -> dict[str, Any] | None:
        require(self.token is not None, 'PERSONAL_SUPERVISOR_LEASE_REQUIRED')
        require(not (self.queue.spool / 'halt.json').exists(), 'PERSONAL_SUPERVISOR_HALTED_RECONCILE_REQUIRED')
        if self.stop_requested: return None
        pending = self._pending()
        if not pending: return None
        require(not (self.queue.spool / 'worker-lease').exists(), 'PERSONAL_SUPERVISOR_UNOWNED_WORKER_RECONCILE_REQUIRED')
        body = self.profile.body
        require(file_hash(Path(body['qlib_python'])) == body['interpreter_sha256']['qlib'], 'PERSONAL_SUPERVISOR_QPY_BINARY_CHANGED')
        event = self.events / secrets.token_hex(16); event.mkdir()
        command = [body['qlib_python'], '-u', '-B', '-X', 'utf8', str(self.profile.source_root / 'scripts/run_personal_regulatory_replay_worker.py'),
            '--scope', body['scope_path'], '--scope-sha256', body['scope_sha256'],
            '--reference', body['reference_path'], '--reference-sha256', body['reference_sha256'],
            '--template', body['template_path'], '--template-sha256', body['template_sha256'],
            '--spool', body['spool_root'], '--runs', body['runs_root'], '--operation', 'work-once']
        child_environment = {key: value for key, value in os.environ.items() if key.upper() in
                             {'SYSTEMROOT', 'WINDIR', 'COMSPEC', 'PATHEXT', 'PATH', 'LANG', 'LC_ALL', 'LC_CTYPE', 'TZ'}}
        child_environment.update(LIVE_TRADING_ENABLED='false', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
        child, owner = None, None
        try:
            with (event / 'stdout.log').open('x', encoding='utf-8') as out, (event / 'stderr.log').open('x', encoding='utf-8') as err:
                child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out, stderr=err,
                                         start_new_session=True, text=True, encoding='utf-8', env=child_environment)
                owner = process_identity(child.pid)
                require(owner is not None, 'PERSONAL_SUPERVISOR_CHILD_IDENTITY_REQUIRED')
                start = dict(**owner, command=command, pending_job_ids=pending, deadline_seconds=5400,
                             started_at=datetime.now(timezone.utc).isoformat())
                write_once(event / 'start.json', self.queue._signed(start))
                timed_out = False
                try: child.communicate(input=self.queue.secret + '\n', timeout=5400)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self._terminate_owned(child, owner)
                receipt = dict(exit_code=child.returncode, deadline_exceeded=timed_out,
                               finished_at=datetime.now(timezone.utc).isoformat(), automatic_replay_allowed=False)
                write_once(event / 'process-done.json', self.queue._signed(receipt))
            if timed_out or child.returncode != 0:
                self._halt('WORKER_PROCESS_FAILURE_REQUIRES_HUMAN_RECONCILIATION')
                return dict(state='HALTED', deadline_exceeded=timed_out, native_result_published=False)
            lines = (event / 'stdout.log').read_text('utf-8').splitlines()
            result = json.loads(lines[-1])['result']
            require(type(result) is dict and result.get('job_id') in pending, 'PERSONAL_SUPERVISOR_CHILD_TERMINAL_BINDING')
            current = self.queue.status(result['job_id'])
            require(current['state'] == result['state'] and current['state'] in {'COMPLETED', 'CANCELLED', 'REJECTED', 'FAILED'},
                    'PERSONAL_SUPERVISOR_CHILD_TERMINAL_STATE')
            if current['state'] in {'FAILED', 'REJECTED'}:
                self._halt('WORKER_REJECTION_OR_FAILURE_REQUIRES_HUMAN_RECONCILIATION')
            write_once(event / 'terminal.json', self.queue._signed(dict(job_id=result['job_id'], state=current['state'],
                                                                     automatic_replay_allowed=False)))
            return current
        except Exception:
            self._halt('SUPERVISOR_FAILURE_REQUIRES_HUMAN_RECONCILIATION')
            if child is not None and owner is not None and child.returncode is None:
                self._terminate_owned(child, owner)
            raise

    def run(self, *, once: bool = False) -> None:
        require(os.name == 'posix' and Path('/proc/self/stat').is_file(), 'PERSONAL_SUPERVISOR_LINUX_ONLY')
        self.acquire()
        try:
            while not self.stop_requested:
                result = self.step()
                if once or (self.queue.spool / 'halt.json').exists(): break
                if result is None: time.sleep(1)
        except Exception:
            self._halt('SUPERVISOR_FAILURE_REQUIRES_HUMAN_RECONCILIATION')
            raise
        finally:
            self.release()

