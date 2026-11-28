"""Bounded fixed-template admission; strict validation runs in a Qlib worker.

Reuse PersonalQueue's signed identity, exclusive publication decision and cancel
helpers. Requests have a new queue kind and bind the sole operator-pinned parent.
No model-runtime inspection or full preparation scan occurs in HTTP admission.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import errno
from hashlib import sha256
import os
from pathlib import Path
import re
import secrets
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import inventory, read_json, write_once
from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import require
from qtrade.research.personal.jobs import NAMESPACE as QUEUE_NAMESPACE, PersonalQueue
from qtrade.research.personal.prepared_storage import StorageScope
from qtrade.research.personal_regulatory_replay import (
    FIELDS, NAMESPACE, PURPOSE, REFERENCE_FIELDS, REFERENCE_SCHEMA, RESULT_SCHEMA,
    SCHEMA, TEMPLATE_ID, source_pins as replay_source_pins,
)

KIND = 'REGULATORY_FROZEN_PARENT_EXACT_REPLAY'
TERMINAL = {'COMPLETED', 'CANCELLED', 'REJECTED', 'FAILED'}


def queue_source_pins() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    names = ['src/qtrade/research/personal_regulatory_replay_jobs.py',
             'scripts/run_personal_regulatory_replay_worker.py']
    return {**replay_source_pins(), **{name: file_hash(root / name) for name in names}}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _CancelledAfterValidation(Exception):
    pass


class PersonalRegulatoryReplayQueue(PersonalQueue):
    def __init__(self, spool: Path, runs: Path, scope: StorageScope, secret: str,
                 reference: dict[str, Any], template: dict[str, Any]):
        self.reference, self.template = deepcopy(reference), deepcopy(template)
        require(type(reference) is dict and set(reference) == REFERENCE_FIELDS and
                reference['schema_version'] == REFERENCE_SCHEMA and reference['purpose'] == PURPOSE and
                reference['namespace'] == NAMESPACE and reference['template_id'] == TEMPLATE_ID and
                reference['reference_id'] == digest({k: v for k, v in reference.items() if k != 'reference_id'}),
                'REGULATORY_QUEUE_REFERENCE')
        require(type(template) is dict and set(template) == FIELDS and template['schema_version'] == SCHEMA and
                template['purpose'] == PURPOSE and template['namespace'] == NAMESPACE and template['template_id'] == TEMPLATE_ID and
                template['parent_reference_id'] == reference['reference_id'] and template['source_sha256'] == replay_source_pins(),
                'REGULATORY_QUEUE_FIXED_TEMPLATE')
        parent = scope.input_path(Path(reference['output_root']) / 'acceptance.json')
        require(file_hash(parent) == reference['file_pins']['acceptance.json']['sha256'], 'REGULATORY_QUEUE_PARENT_ACCEPTANCE_PIN')
        self.parent = read_json(parent)
        candidate = scope.destination(spool, fresh=False)
        if (candidate / 'identity.json').exists():
            require((candidate / 'regulatory-replay-kind.json').is_file(), 'REGULATORY_QUEUE_KIND_REQUIRED')
        super().__init__(spool, runs, scope, secret)
        marker = self.spool / 'regulatory-replay-kind.json'
        if not marker.exists():
            try: write_once(marker, self._signed(self._kind_body()))
            except FileExistsError: pass
        self._check_kind()

    def _kind_body(self) -> dict[str, Any]:
        return dict(schema_version='qtrade.personal-regulatory-replay-queue-kind.v1', queue_kind=KIND,
            scope_id=digest(dict(runtime_root=str(self.scope.validate()),
                read_only_roots=[str(p.resolve()) for p in self.scope.read_only_roots],
                protected_roots=[str(p.resolve()) for p in self.scope.protected_roots])),
            parent_reference_id=self.reference['reference_id'], template_id=TEMPLATE_ID,
            template_sha256=digest(self.template), queue_source_sha256=queue_source_pins())

    def _check_kind(self) -> None:
        require(self._read(self.spool / 'regulatory-replay-kind.json') ==
                dict(namespace=QUEUE_NAMESPACE, queue_id=self.queue_id, **self._kind_body()),
                'REGULATORY_QUEUE_KIND_OR_SOURCE_CHANGED')

    def submit(self, body: dict[str, Any], *, actor: str) -> dict[str, Any]:
        self._check_kind()
        require(not (self.spool / 'halt.json').exists(), 'REGULATORY_QUEUE_HALTED_REQUIRES_HUMAN_RECONCILIATION')
        require(type(body) is dict and set(body) == {'template_id', 'idempotency_key'} and body['template_id'] == TEMPLATE_ID and
                type(body['idempotency_key']) is str and re.fullmatch(r'[A-Za-z0-9_-]{16,80}', body['idempotency_key']) is not None and
                type(actor) is str and 1 <= len(actor) <= 100, 'REGULATORY_QUEUE_CLOSED_SUBMISSION')
        stable = dict(template_id=TEMPLATE_ID, idempotency_key=body['idempotency_key'], actor=actor,
                      parent_reference_id=self.reference['reference_id'])
        job_id = digest(stable)[:32]
        request = dict(schema_version='qtrade.personal-regulatory-replay-request.v1', queue_kind=KIND,
            job_id=job_id, task_id=digest(self.template), submission=stable,
            template_sha256=digest(self.template), queue_source_sha256=queue_source_pins(), submitted_at=_now())
        root = self.spool / job_id
        if not root.exists():
            pending = self.spool / ('.submission-' + secrets.token_hex(16))
            pending.mkdir()
            try:
                write_once(pending / 'request.json', self._signed(request))
                try: pending.rename(root)
                except OSError as error:
                    if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}: raise
            finally:
                if pending.exists():
                    (pending / 'request.json').unlink(missing_ok=True)
                    pending.rmdir()
        require(self.request(job_id)['submission'] == stable, 'REGULATORY_QUEUE_IMMUTABLE_REQUEST_CONFLICT')
        return self.status(job_id)

    def request(self, job_id: str) -> dict[str, Any]:
        self._check_kind()
        value = self._read(self._root(job_id) / 'request.json')
        require(set(value) == {'namespace', 'queue_id', 'schema_version', 'queue_kind', 'job_id', 'task_id', 'submission',
                               'template_sha256', 'queue_source_sha256', 'submitted_at'} and
                value['schema_version'] == 'qtrade.personal-regulatory-replay-request.v1' and value['queue_kind'] == KIND and
                value['job_id'] == job_id == digest(value['submission'])[:32] and
                value['task_id'] == value['template_sha256'] == digest(self.template) and
                value['queue_source_sha256'] == queue_source_pins() and
                value['submission'].get('parent_reference_id') == self.reference['reference_id'] and
                value['submission'].get('template_id') == TEMPLATE_ID, 'REGULATORY_QUEUE_REQUEST_BINDING')
        return value

    def status(self, job_id: str) -> dict[str, Any]:
        request = self.request(job_id)
        root = self._root(job_id)
        state = 'PENDING_VALIDATION'
        for name, default in [('claim.json', 'VALIDATING'), ('validated.json', 'RUNNING'),
                              ('cancel.json', 'CANCEL_REQUESTED'), ('completion.json', None)]:
            if (root / name).exists():
                value = self._read(root / name)
                require(value.get('job_id') == job_id and value.get('task_id') == request['task_id'],
                        'REGULATORY_QUEUE_STATE_BINDING')
                if default is None:
                    require(value.get('schema_version') == 'qtrade.personal-regulatory-replay-completion.v1' and
                            value.get('queue_kind') == KIND and value.get('state') in TERMINAL,
                            'REGULATORY_QUEUE_COMPLETION_KIND')
                state = default or value['state']
        return dict(job_id=job_id, task_id=request['task_id'], state=state, queue_kind=KIND, diagnostic_only=True,
                    parent_reference_id=self.reference['reference_id'], template_id=TEMPLATE_ID,
                    personal_economic_admission=False, paper_admission=False, live_trading_enabled=False)

    def jobs(self, *, actor: str) -> list[dict[str, Any]]:
        return [self.status(path.name) for path in sorted(self.spool.iterdir())
                if path.is_dir() and re.fullmatch(r'[a-f0-9]{32}', path.name) and
                self.request(path.name)['submission']['actor'] == actor]

    def cancel(self, job_id: str) -> dict[str, Any]:
        require(self.status(job_id)['state'] not in TERMINAL, 'REGULATORY_QUEUE_TERMINAL_CANCEL_FORBIDDEN')
        return super().cancel(job_id)

    def _check_report(self, result: dict[str, Any]) -> None:
        require(result.get('schema_version') == RESULT_SCHEMA and result.get('namespace') == NAMESPACE and
                result.get('purpose') == PURPOSE and result.get('template_id') == TEMPLATE_ID and
                result.get('replay_id') == digest(self.template) and result.get('parent_reference_id') == self.reference['reference_id'] and
                result.get('parent_result_id') == self.parent['result_id'] and result.get('parent_task_id') == self.parent['task_id'] and
                result.get('parent_preparation_id') == self.parent['preparation_id'] and
                result.get('regulatory_evidence_id') == self.parent['regulatory_evidence_id'] and
                result.get('regulatory_risk') == self.parent['regulatory_risk'] and
                result.get('regulatory_research_spec_sha256') == self.parent['regulatory_research_spec_sha256'] and
                result.get('source_sha256') == self.template['source_sha256'] and result.get('model_runtime') == self.template['model_runtime'] and
                result.get('result_id') == digest({k: v for k, v in result.items() if k != 'result_id'}) and
                result.get('prediction_sha256') == self.reference['file_pins']['predictions.parquet']['sha256'] and
                result.get('model_fit_count') == 0 and type(result.get('model_fit_count')) is int and
                result.get('parent_model_fit_count') == 1 and result.get('market_portfolio_run') is True and
                result.get('capital_cny') == '30000' and result.get('max_positive_positions') == 5 and
                result.get('execution_segments') == ['valid', 'test'] and set(result.get('segments', {})) == {'valid', 'test'} and
                result['segments'] == self.parent['segments'] and
                result.get('exact_parent_economic_file_sha256') == {
                    segment: {name.split('/', 1)[1]: pin['sha256'] for name, pin in self.reference['file_pins'].items()
                        if name.startswith(segment + '/') and name.split('/', 1)[1] in {
                            'positions.json', 'execution-orders.json', 'fifo.json', 'risk.json', 'accounting.json',
                            'contract.json', 'completed-close-prefix.json', 'regulatory-risk-reconciliation.json', 'market-path.json'}}
                    for segment in ['valid', 'test']} and
                result.get('component_path_economic_validation_passed') is
                    all(path['personal_economic_admission'] for path in result['segments'].values()) and
                result.get('recorder', {}).get('native_recorder_roundtrip_verified') is True and
                result.get('diagnostic_only') is result.get('scenario_only') is True and
                result.get('fee_status') == 'RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL' and
                result.get('risk_status') == 'RESEARCH_SCENARIO_NOT_USER_APPROVED' and
                all(result.get(key) is False for key in ['model_refitted_or_restored', 'market_model_fitted_or_predicted',
                    'personal_economic_admission', 'historical_pit_certified', 'complete_corporate_action_coverage_certified',
                    'profit_or_alpha_certified', 'paper_admission', 'live_trading_enabled']), 'REGULATORY_QUEUE_RESULT_BINDING')

    def worker_once(self) -> dict[str, Any] | None:
        """One global worker lease. A crashed lease requires explicit reconciliation."""
        self._check_kind()
        require(not (self.spool / 'halt.json').exists(), 'REGULATORY_QUEUE_HALTED_REQUIRES_HUMAN_RECONCILIATION')
        lease = self.spool / 'worker-lease'
        try: lease.mkdir()
        except FileExistsError: return None
        token = secrets.token_hex(16)
        owner = dict(token=token, pid=os.getpid(), started_at=_now())
        write_once(lease / 'owner.json', self._signed(owner))
        try:
            for root in sorted(self.spool.iterdir()):
                if not root.is_dir() or re.fullmatch(r'[a-f0-9]{32}', root.name) is None:
                    continue
                state = self.status(root.name)
                if state['state'] not in {'PENDING_VALIDATION', 'CANCEL_REQUESTED'} or (root / 'claim.json').exists():
                    continue
                request = self.request(root.name)
                binding = dict(job_id=root.name, task_id=request['task_id'])
                try: write_once(root / 'claim.json', self._signed({**binding, 'claimed_at': _now()}))
                except FileExistsError: continue
                completion = dict(**binding, schema_version='qtrade.personal-regulatory-replay-completion.v1', queue_kind=KIND)
                validated = False
                def after_validation():
                    nonlocal validated
                    if (root / 'cancel.json').exists():
                        self._read(root / 'cancel.json')
                        raise _CancelledAfterValidation()
                    write_once(root / 'validated.json', self._signed({**binding, 'validated_at': _now()}))
                    validated = True
                try:
                    if (root / 'cancel.json').exists():
                        self._read(root / 'cancel.json')
                        raise _CancelledAfterValidation()
                    from qtrade.research.personal_regulatory_replay import run_regulatory_replay
                    output = self.runs / root.name
                    result = run_regulatory_replay(self.template, self.reference, output, self.scope, on_validated=after_validation)
                    self._check_report(result)
                    require(read_json(output / 'acceptance.json') == result, 'REGULATORY_QUEUE_RESULT_FILE')
                    if not self._publish_gate(root, binding):
                        completion.update(state='CANCELLED', portfolio_started=True, result_not_published=True)
                    else:
                        completion.update(state='COMPLETED', portfolio_started=True, result_id=result['result_id'],
                            acceptance_sha256=file_hash(output / 'acceptance.json'), artifacts=inventory(output))
                except _CancelledAfterValidation:
                    completion.update(state='CANCELLED', portfolio_started=False)
                except Exception as error:
                    completion.update(state='FAILED' if validated else 'REJECTED', portfolio_started=validated,
                        error_type=type(error).__name__, reason='REPLAY_EXECUTION_FAILED' if validated else 'FROZEN_INPUT_VALIDATION_REJECTED',
                        automatic_replay_allowed=False)
                    if validated:
                        write_once(self.spool / 'halt.json', self._signed(dict(reason='WORKER_FAILED_REQUIRES_HUMAN_RECONCILIATION',
                            job_id=root.name, halted_at=_now(), new_risk_allowed=False)))
                completion['completed_at'] = _now()
                write_once(root / 'completion.json', self._signed(completion))
                return self.status(root.name)
            return None
        finally:
            require(self._read(lease / 'owner.json').get('token') == token, 'REGULATORY_QUEUE_WORKER_LEASE_OWNER')
            (lease / 'owner.json').unlink()
            lease.rmdir()

    def result(self, job_id: str) -> dict[str, Any]:
        require(self.status(job_id)['state'] == 'COMPLETED', 'REGULATORY_QUEUE_RESULT_NOT_COMPLETE')
        completed = self._read(self._root(job_id) / 'completion.json')
        output = self.scope.input_path(self.runs / job_id)
        require(inventory(output) == completed['artifacts'] and file_hash(output / 'acceptance.json') == completed['acceptance_sha256'],
                'REGULATORY_QUEUE_RESULT_BYTES_CHANGED')
        value = read_json(output / 'acceptance.json')
        self._check_report(value)
        require(value['result_id'] == completed['result_id'], 'REGULATORY_QUEUE_RESULT_ID')
        return value

    def artifact_bytes(self, job_id: str, name: str) -> bytes:
        self.result(job_id)
        completion = self._read(self._root(job_id) / 'completion.json')
        require(type(name) is str and name in completion['artifacts'], 'REGULATORY_QUEUE_ARTIFACT_NAME')
        raw = self.scope.input_path(self.runs / job_id / name).read_bytes()
        require(dict(bytes=len(raw), sha256=sha256(raw).hexdigest()) == completion['artifacts'][name],
                'REGULATORY_QUEUE_ARTIFACT_BYTES')
        return raw
