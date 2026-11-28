"""Isolated signed append-only personal software-task spool and worker.

Reuse the existing canonical HMAC seal/unseal and create-only artifact writes.
Do not instantiate the mainline GitQueue or read old keys/accounts/contexts.
Claims are exclusive and never automatically replayed after a worker failure.
"""

from __future__ import annotations

from datetime import datetime, timezone
import errno
from pathlib import Path
import re
import secrets
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import inventory, read_json, write_once
from qtrade.research.workflow_queue import seal, unseal

from .contract import digest
from .fees import require
from .identity import disjoint
from .prepared_storage import StorageScope
from .tasks import run_task, validate_task

NAMESPACE = "personal-30k-five-stock"


class PersonalQueue:
    def __init__(self,spool: Path,runs: Path,scope: StorageScope,secret: str):
        require(type(secret) is str and len(secret) >= 32,"PERSONAL_QUEUE_INDEPENDENT_SIGNING_KEY_REQUIRED")
        self.scope,self.secret = scope,secret
        self.spool = scope.destination(spool,fresh=False)
        self.runs = scope.destination(runs,fresh=False)
        runtime = scope.validate()
        require(self.spool.parent == self.runs.parent == runtime and disjoint(self.spool,self.runs),
                "PERSONAL_QUEUE_ROOT_OVERLAP_OR_NOT_DIRECT_RUNTIME_CHILD")
        require(not self.runs.exists() or all(path.is_dir() and re.fullmatch(r"[a-f0-9]{32}",path.name) is not None
                    for path in self.runs.iterdir()),"PERSONAL_QUEUE_RUNS_DIRECTORY_CONTENTS")
        for path in (self.spool,self.runs):
            path.mkdir(exist_ok=True)
        path = self.spool/"identity.json"
        if not path.exists():
            require(not any(self.spool.iterdir()),"PERSONAL_QUEUE_EXISTING_NON_QUEUE_DIRECTORY")
            identity = {"schema_version":"qtrade.personal-local-queue-identity.v1","namespace":NAMESPACE,
                        "queue_id":secrets.token_hex(16),"spool_root":str(self.spool),"runs_root":str(self.runs)}
            try:
                write_once(path,seal(identity,secret))
            except FileExistsError:
                pass
        identity = unseal(read_json(path),secret)
        require(set(identity) == {"schema_version","namespace","queue_id","spool_root","runs_root"} and
                identity["schema_version"] == "qtrade.personal-local-queue-identity.v1" and
                identity["namespace"] == NAMESPACE and identity["spool_root"] == str(self.spool) and
                identity["runs_root"] == str(self.runs) and re.fullmatch(r"[0-9a-f]{32}",identity["queue_id"]) is not None,
                "PERSONAL_QUEUE_IDENTITY")
        self.queue_id = identity["queue_id"]

    def _root(self,job_id: str) -> Path:
        require(type(job_id) is str and re.fullmatch(r"[0-9a-f]{32}",job_id) is not None,"PERSONAL_QUEUE_JOB_ID")
        path = self.scope.input_path(self.spool/job_id)
        require(path.is_dir(),"PERSONAL_QUEUE_JOB_DIRECTORY")
        return path

    def _signed(self,value: dict[str,Any]) -> dict[str,Any]:
        return seal({"namespace":NAMESPACE,"queue_id":self.queue_id,**value},self.secret)

    def _read(self,path: Path) -> dict[str,Any]:
        value = unseal(read_json(path),self.secret)
        require(value.get("namespace") == NAMESPACE and value.get("queue_id") == self.queue_id,
                "PERSONAL_QUEUE_FOREIGN_AUDIENCE")
        return value

    def submit(self,task: dict[str,Any]) -> dict[str,Any]:
        admitted = validate_task(task,self.scope)
        job_id = admitted["task_id"][:32]
        path = self.spool/job_id
        if path.exists():
            old = self._read(self._root(job_id)/"request.json")
            require(old["task_id"] == admitted["task_id"] and digest(old["task"]) == digest(task),
                    "PERSONAL_QUEUE_IMMUTABLE_REQUEST_CONFLICT")
            return self.status(job_id)
        path.mkdir()
        write_once(path/"request.json",self._signed({"schema_version":"qtrade.personal-h5-request.v1",
            "job_id":job_id,"task_id":admitted["task_id"],"task":task,
            "submitted_at":datetime.now(timezone.utc).isoformat()}))
        return self.status(job_id)

    def request(self,job_id: str) -> dict[str,Any]:
        request = self._read(self._root(job_id)/"request.json")
        require(request.get("schema_version") == "qtrade.personal-h5-request.v1" and request.get("job_id") == job_id and
                request["task_id"] == digest(request["task"]) and request["task_id"][:32] == job_id,
                "PERSONAL_QUEUE_REQUEST_BINDING")
        return request

    def status(self,job_id: str) -> dict[str,Any]:
        request = self.request(job_id)
        root = self._root(job_id)
        state = "QUEUED"
        for name,default in (("claim.json","CLAIMED"),("cancel.json","CANCEL_REQUESTED"),("completion.json",None)):
            if (root/name).exists():
                value = self._read(root/name)
                require(value.get("job_id") == job_id and value.get("task_id") == request["task_id"],"PERSONAL_QUEUE_STATE_BINDING")
                state = default or value["state"]
        return {"job_id":job_id,"task_id":request["task_id"],"state":state,"namespace":NAMESPACE,
                "personal_economic_admission":False,"live_trading_enabled":False}

    def cancel(self,job_id: str) -> dict[str,Any]:
        current = self.status(job_id)
        require(current["state"] not in {"COMPLETED","FAILED","CANCELLED"},"PERSONAL_QUEUE_TERMINAL_CANCEL_FORBIDDEN")
        root = self._root(job_id)
        binding = {"job_id":job_id,"task_id":current["task_id"]}
        require(self._publication_decision(root,binding,"CANCEL") == "CANCEL",
                "PERSONAL_QUEUE_PUBLICATION_ALREADY_COMMITTED")
        path = root/"cancel.json"
        try:
            write_once(path,self._signed({"job_id":job_id,"task_id":current["task_id"],"reason":"EXPLICIT_CANCEL_REQUEST",
                                         "cancelled_at":datetime.now(timezone.utc).isoformat()}))
        except FileExistsError:
            self._read(path)
        return self.status(job_id)

    def _publication_decision(self,root: Path,binding: dict[str,Any],decision: str) -> str:
        # Commit a fully written nonempty directory. Rename cannot replace an
        # existing nonempty directory on either supported OS. Readers never see
        # an exclusive-created but still empty JSON file; no hardlinks or spins.
        path = root/"publication-gate"
        pending = root/(".publication-pending-"+secrets.token_hex(16))
        pending.mkdir()
        try:
            write_once(pending/"decision.json",self._signed({**binding,"decision":decision}))
            try:
                pending.rename(path)
            except OSError as error:
                if error.errno not in {errno.EEXIST,errno.ENOTEMPTY}:
                    raise
        finally:
            if pending.exists():
                (pending/"decision.json").unlink(missing_ok=True)
                pending.rmdir()
        value = self._read(path/"decision.json")
        require(all(value.get(k) == v for k,v in binding.items()) and value.get("decision") in {"PUBLISH","CANCEL"},
                "PERSONAL_QUEUE_PUBLICATION_BINDING")
        return value["decision"]

    def _publish_gate(self,root: Path,binding: dict[str,Any]) -> bool:
        return self._publication_decision(root,binding,"PUBLISH") == "PUBLISH"

    def result(self,job_id: str) -> dict[str,Any]:
        require(self.status(job_id)["state"] == "COMPLETED","PERSONAL_QUEUE_RESULT_NOT_COMPLETE")
        completed = self._read(self._root(job_id)/"completion.json")
        output = self.scope.input_path(self.runs/job_id)
        require(inventory(output) == completed["artifacts"] and
                file_hash(output/"acceptance.json") == completed["acceptance_sha256"],"PERSONAL_QUEUE_RESULT_BYTES_CHANGED")
        result = read_json(output/"acceptance.json")
        require(result.get("task_id") == completed["task_id"] and
                result.get("result_id") == digest({k:v for k,v in result.items() if k != "result_id"}) and
                result.get("personal_economic_admission") is False,"PERSONAL_QUEUE_RESULT_BINDING")
        return result

    def worker_once(self) -> dict[str,Any] | None:
        """Run in a dedicated worker process; no server or daemon is started here."""
        for root in sorted(self.spool.iterdir()):
            if not root.is_dir() or re.fullmatch(r"[0-9a-f]{32}",root.name) is None:
                continue
            job_id = root.name
            state = self.status(job_id)
            if state["state"] not in {"QUEUED","CANCEL_REQUESTED"} or (root/"claim.json").exists():
                continue
            request = self.request(job_id)
            binding = {"job_id":job_id,"task_id":request["task_id"]}
            try:
                write_once(root/"claim.json",self._signed({**binding,"claimed_at":datetime.now(timezone.utc).isoformat()}))
            except FileExistsError:
                continue
            completed: dict[str,Any] = {**binding}
            if (root/"cancel.json").exists():
                self._read(root/"cancel.json")
                completed.update(state="CANCELLED",task_executed=False)
            else:
                try:
                    output = self.runs/job_id
                    result = run_task(request["task"],output,self.scope)
                    if not self._publish_gate(root,binding):
                        completed.update(state="CANCELLED",task_executed=True,result_not_published=True)
                    else:
                        completed.update(state="COMPLETED",task_executed=True,result_id=result["result_id"],
                            acceptance_sha256=file_hash(output/"acceptance.json"),artifacts=inventory(output))
                except Exception as error:
                    completed.update(state="FAILED",error_type=type(error).__name__,error=str(error),automatic_replay_allowed=False)
            completed["completed_at"] = datetime.now(timezone.utc).isoformat()
            write_once(root/"completion.json",self._signed(completed))
            return self.status(job_id)
        return None
