"""Signed observed-history diagnostic queue, separate from software-task queues.

Reuse PersonalQueue's identity/HMAC, claim and cancellation publication helpers.
Reuse the unchanged market validator, native runner and Recorder. This adapter
does not admit new prices, alter an economic path, or grant account execution.
It lives outside personal/ so the frozen engine's source closure stays intact;
its own queue identity and requests bind both new adapter files explicitly.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import inventory, read_json, write_once
from qtrade.research.personal.contract import digest
from qtrade.research.personal.fees import require
from qtrade.research.personal.jobs import NAMESPACE, PersonalQueue
from qtrade.research.personal.market_preparation import PURPOSE
from qtrade.research.personal.market_task import (
    REGULATORY_SCHEMA, REGULATORY_NAMESPACE, run_market_task, source_pins as engine_sources, validate_market_task,
)
from qtrade.research.personal.prepared_storage import StorageScope

KIND = 'OBSERVED_HISTORY_C0_DIAGNOSTIC'
REQUEST_SCHEMA = 'qtrade.personal-market-diagnostic-request.v1'
COMPLETION_SCHEMA = 'qtrade.personal-market-diagnostic-completion.v1'


def queue_source_pins() -> dict[str,str]:
    root = Path(__file__).resolve().parents[3]
    names = ['src/qtrade/research/personal_market_jobs.py','scripts/run_personal_market_worker.py']
    return {**engine_sources(),**{name:file_hash(root/name) for name in names}}


class PersonalMarketQueue(PersonalQueue):
    def __init__(self,spool: Path,runs: Path,scope: StorageScope,secret: str):
        candidate = scope.destination(spool,fresh=False)
        if (candidate/'identity.json').exists():
            require((candidate/'market-queue-kind.json').is_file(),'MARKET_QUEUE_KIND_REQUIRED')
        super().__init__(spool,runs,scope,secret)
        marker = self.spool/'market-queue-kind.json'
        if not marker.exists():
            try:
                write_once(marker,self._signed(self._kind_body()))
            except FileExistsError:
                pass
        self._check_kind()

    def _kind_body(self) -> dict[str,Any]:
        root = self.scope.validate()
        return dict(schema_version='qtrade.personal-market-diagnostic-queue-kind.v1',queue_kind=KIND,
            scope_id=digest(dict(runtime_root=str(root),read_only_roots=[str(p.resolve()) for p in self.scope.read_only_roots],
                                 protected_roots=[str(p.resolve()) for p in self.scope.protected_roots])),
            queue_source_sha256=queue_source_pins())

    def _check_kind(self) -> None:
        expected = dict(namespace=NAMESPACE,queue_id=self.queue_id,**self._kind_body())
        require(self._read(self.spool/'market-queue-kind.json') == expected,'MARKET_QUEUE_KIND_SCOPE_OR_SOURCE_CHANGED')

    def submit(self,task: dict[str,Any]) -> dict[str,Any]:
        self._check_kind()
        task = deepcopy(task)
        admitted = validate_market_task(task,self.scope)
        job_id = admitted['task_id'][:32]
        root = self.spool/job_id
        if root.exists():
            old = self.request(job_id)
            require(old['task_id'] == admitted['task_id'] and digest(old['task']) == digest(task),
                    'MARKET_QUEUE_IMMUTABLE_REQUEST_CONFLICT')
            return self.status(job_id)
        root.mkdir()
        write_once(root/'request.json',self._signed(dict(schema_version=REQUEST_SCHEMA,queue_kind=KIND,
            job_id=job_id,task_id=admitted['task_id'],task=task,queue_source_sha256=queue_source_pins(),
            submitted_at=datetime.now(timezone.utc).isoformat())))
        return self.status(job_id)

    def request(self,job_id: str) -> dict[str,Any]:
        self._check_kind()
        request = self._read(self._root(job_id)/'request.json')
        require(set(request) == {'namespace','queue_id','schema_version','queue_kind','job_id','task_id','task',
                                 'queue_source_sha256','submitted_at'} and
            request['schema_version'] == REQUEST_SCHEMA and request['queue_kind'] == KIND and
            request['job_id'] == job_id and request['task_id'] == digest(request['task']) and
            request['task_id'][:32] == job_id and request['queue_source_sha256'] == queue_source_pins(),
            'MARKET_QUEUE_REQUEST_BINDING')
        return request

    def status(self,job_id: str) -> dict[str,Any]:
        current = super().status(job_id)
        completion = self._root(job_id)/'completion.json'
        if completion.exists():
            value = self._read(completion)
            require(value.get('schema_version') == COMPLETION_SCHEMA and value.get('queue_kind') == KIND and
                    value.get('diagnostic_only') is True,'MARKET_QUEUE_COMPLETION_KIND')
        return {**current,'queue_kind':KIND,'diagnostic_only':True,'paper_admission':False}

    @staticmethod
    def _check_report(result: dict[str,Any],task: dict[str,Any]) -> None:
        regulatory = task['schema_version'] == REGULATORY_SCHEMA
        paths_passed = all(p['personal_economic_admission'] for p in result.get('segments',{}).values())
        require(result.get('schema_version') == ('qtrade.personal-observed-market-h5-result.v2' if regulatory else 'qtrade.personal-observed-market-h5-result.v1') and
            result.get('purpose') == PURPOSE and result.get('task_id') == digest(task) and
            result.get('result_id') == digest({k:v for k,v in result.items() if k != 'result_id'}) and
            result.get('conditional_diagnostic_task_admitted') is True and result.get('capital_cny') == '30000' and
            result.get('max_positive_positions') == 5 and result.get('model_id') == 'ridge' and
            result.get('feature_set_id') == 'native9' and result.get('model_fit_count') == 1 and
            result.get('source_sha256') == task['source_sha256'] and result.get('model_runtime') == task['model_runtime'] and
            result.get('preparation_id') == task['preparation_id'] and
            set(result.get('segments',{})) == set(task['execution_segments']) and
            type(result.get('personal_economic_admission')) is bool and
            result['personal_economic_admission'] == (False if regulatory else paths_passed) and
            result.get('recorder',{}).get('native_recorder_roundtrip_verified') is True and
            result.get('fee_status') == 'RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL' and
            result.get('risk_status') == 'RESEARCH_SCENARIO_NOT_USER_APPROVED',
            'MARKET_QUEUE_RESULT_BINDING')
        if regulatory:
            from qtrade.research.personal.regulatory_risk import SPEC_SHA256
            require(result.get('namespace')==REGULATORY_NAMESPACE and result.get('regulatory_risk')==task['regulatory_risk'] and
                result.get('regulatory_research_spec_sha256')==SPEC_SHA256 and bool(result.get('regulatory_evidence_id')) and
                result.get('component_path_economic_validation_passed') is paths_passed and
                result.get('research_status')=='DEVELOPED_AFTER_INSPECTING_FAILED_C0_NOT_UNSEEN_VALIDATION',
                'MARKET_QUEUE_REGULATORY_RESULT_BINDING')
        require(all(result.get(key) is False for key in ['historical_pit_certified','profit_or_alpha_certified',
                    'complete_corporate_action_coverage_certified','paper_admission','live_trading_enabled']),
                'MARKET_QUEUE_RESULT_AUTHORITY')

    def worker_once(self) -> dict[str,Any] | None:
        """Execute at most one job; callers use a dedicated one-shot process."""
        self._check_kind()
        for root in sorted(self.spool.iterdir()):
            if not root.is_dir() or len(root.name) != 32 or any(c not in '0123456789abcdef' for c in root.name):
                continue
            job_id = root.name
            state = self.status(job_id)
            if state['state'] not in {'QUEUED','CANCEL_REQUESTED'} or (root/'claim.json').exists():
                continue
            request = self.request(job_id)
            binding = dict(job_id=job_id,task_id=request['task_id'])
            try:
                write_once(root/'claim.json',self._signed({**binding,'claimed_at':datetime.now(timezone.utc).isoformat()}))
            except FileExistsError:
                continue
            completion = {**binding,'schema_version':COMPLETION_SCHEMA,'queue_kind':KIND,'diagnostic_only':True}
            if (root/'cancel.json').exists():
                self._read(root/'cancel.json')
                completion.update(state='CANCELLED',task_executed=False)
            else:
                try:
                    output = self.runs/job_id
                    result = run_market_task(request['task'],output,self.scope)
                    self._check_report(result,request['task'])
                    require(read_json(output/'acceptance.json') == result,'MARKET_QUEUE_RESULT_FILE')
                    if not self._publish_gate(root,binding):
                        completion.update(state='CANCELLED',task_executed=True,result_not_published=True)
                    else:
                        completion.update(state='COMPLETED',task_executed=True,result_id=result['result_id'],
                            acceptance_sha256=file_hash(output/'acceptance.json'),artifacts=inventory(output))
                except Exception as error:
                    completion.update(state='FAILED',error_type=type(error).__name__,error=str(error),automatic_replay_allowed=False)
            completion['completed_at'] = datetime.now(timezone.utc).isoformat()
            write_once(root/'completion.json',self._signed(completion))
            return self.status(job_id)
        return None

    def result(self,job_id: str) -> dict[str,Any]:
        require(self.status(job_id)['state'] == 'COMPLETED','MARKET_QUEUE_RESULT_NOT_COMPLETE')
        request = self.request(job_id)
        completed = self._read(self._root(job_id)/'completion.json')
        output = self.scope.input_path(self.runs/job_id)
        require(inventory(output) == completed['artifacts'] and
                file_hash(output/'acceptance.json') == completed['acceptance_sha256'],'MARKET_QUEUE_RESULT_BYTES_CHANGED')
        original = read_json(output/'acceptance.json')
        self._check_report(original,request['task'])
        require(original['result_id'] == completed['result_id'],'MARKET_QUEUE_RESULT_ID')
        body = dict(schema_version='qtrade.personal-market-diagnostic-job-result.v1',namespace=NAMESPACE,
            queue_id=self.queue_id,queue_kind=KIND,job_id=job_id,task_id=request['task_id'],
            source_result_id=original['result_id'],component_path_economic_validation_passed=original.get('component_path_economic_validation_passed',original['personal_economic_admission']),
            market_result=original,diagnostic_only=True,personal_economic_admission=False,historical_pit_certified=False,
            profit_or_alpha_certified=False,paper_admission=False,live_trading_enabled=False)
        return {**body,'result_id':digest(body)}

    def artifact_bytes(self,job_id: str,name: str) -> bytes:
        self.result(job_id)
        completed = self._read(self._root(job_id)/'completion.json')
        require(type(name) is str and name in completed['artifacts'],'MARKET_QUEUE_ARTIFACT_NAME')
        path = self.scope.input_path(self.runs/job_id/name)
        raw = path.read_bytes()
        require(dict(bytes=len(raw),sha256=sha256(raw).hexdigest()) == completed['artifacts'][name],
                'MARKET_QUEUE_ARTIFACT_BYTES_CHANGED')
        return raw
