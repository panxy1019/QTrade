"""Archive reads must preserve original profile and authentication boundaries."""
# ruff: noqa: F811 -- imported pytest fixture is injected by parameter name.
from __future__ import annotations

import json
import os
import site
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_general_research_jobs import general_case  # noqa: F401

from qtrade.api import general_research as api
from qtrade.api import general_research_archive as archive
from qtrade.api import research_workflow as auth
from qtrade.research import general_research_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal

SECRET = "test-only-secret-" * 4


def test_original_profile_and_hmac_are_checked_in_separate_source_process(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setenv("QTRADE_GENERAL_RESEARCH_SECRET", SECRET)
    dataset = tmp_path / "old-dataset"
    dataset.mkdir()
    model_root = tmp_path / "old-model"
    model_root.mkdir()
    model_file = model_root / "state.bin"
    model_file.write_bytes(b"test model")
    body = {"schema_version": "qtrade.combinatorial-model.v1", "identity": {
        "model_id": "ridge", "dataset_id": "e" * 64,
        "segments": {"train": ["2020-01-01", "2024-12-31"]}},
        "files": {"state.bin": {"bytes": model_file.stat().st_size,
                                 "sha256": file_hash(model_file)}}}
    model_id = digest(body)
    frozen_file = model_root / "frozen.json"
    frozen_file.write_text(json.dumps({**body, "model_id": model_id}))
    profile = {"schema_version": jobs.PROFILE_SCHEMA, "source_revision": "a" * 40,
               "runtime_source_sha256": jobs.runtime_source_sha256(),
               "spool_root": str(tmp_path / "old-queue"),
               "output_root": str(tmp_path / "old-output"), "python": sys.executable,
               "datasets": [{"id": "old", "label": "old", "root": str(dataset),
                             "manifest_sha256": "a" * 64, "dataset_contract_sha256": "b" * 64,
                             "acceptance_sha256": "c" * 64, "wiring_only": False}],
               "frozen_models": [{"id": model_id, "root": str(model_root),
                                  "frozen_sha256": file_hash(frozen_file)}]}
    profile_path = tmp_path / "old-profile.json"
    profile_path.write_text(json.dumps(profile))
    identity = "1" * 32
    task = tmp_path / "old-queue" / identity
    task.mkdir(parents=True)
    request = {"schema_version": jobs.JOB_SCHEMA, "job_id": identity, "run_id": "old-run",
               "submitted_at": "2026-01-01T00:00:00+00:00", "spec": {},
               "profile_sha256": digest(profile), "catalog_sha256": "d" * 64}
    path = task / "request.json"
    path.write_text(json.dumps(seal(request, SECRET)))
    monkeypatch.setenv("QTRADE_GENERAL_ARCHIVE_SOURCE", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("QTRADE_GENERAL_ARCHIVE_PROFILE", str(profile_path))
    monkeypatch.setenv("QTRADE_GENERAL_ARCHIVE_PROFILE_SHA256", file_hash(profile_path))
    monkeypatch.delenv("QTRADE_GENERAL_ARCHIVE_ANALYSIS_ROOT", raising=False)
    # Local Windows test dependencies are installed in the user site. Production
    # uses its isolated API venv and never inherits that location.
    run = subprocess.run

    def with_test_dependencies(*args, **kwargs):
        kwargs["env"]["PYTHONPATH"] += os.pathsep + site.getusersitepackages()
        return run(*args, **kwargs)

    monkeypatch.setattr(archive.subprocess, "run", with_test_dependencies)
    assert archive.read("jobs")[0]["profile_sha256"] == digest(profile)
    models = archive.read("models")
    assert models["read_only"] and not models["submission_allowed"]
    assert models["models"][0]["model_id"] == "ridge"
    assert models["models"][0]["train_end"] == "2024-12-31"
    assert models["models"][0]["dataset_id"] == "e" * 64
    model_file.write_bytes(b"tampered")
    with pytest.raises(subprocess.CalledProcessError):
        archive.read("models")
    changed = json.loads(path.read_text())
    changed["run_id"] = "tampered"
    path.write_text(json.dumps(changed))
    with pytest.raises(subprocess.CalledProcessError):
        archive.read("jobs")
    path.write_text(json.dumps(seal({**request, "profile_sha256": "0" * 64}, SECRET)))
    with pytest.raises(subprocess.CalledProcessError):
        archive.read("jobs")
    profile_path.write_text(profile_path.read_text() + " ")
    with pytest.raises(ValueError, match="ARCHIVE_PROFILE_PIN"):
        archive.read("jobs")


def test_archive_failure_and_duplicate_identity_never_look_like_empty_history(monkeypatch):
    monkeypatch.setattr(auth, "actor", lambda request: "test")
    row = {"job_id": "1" * 32, "submitted_at": "2026-01-01"}

    class Current:
        def jobs(self, *, secret):
            return [row]

    monkeypatch.setattr(api, "service", lambda: (Current(), SECRET))
    monkeypatch.setattr(archive, "configured", lambda: True)
    monkeypatch.setattr(archive, "read", lambda *args: [row])
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    client = TestClient(app)
    assert client.get("/api/research/general/jobs").status_code == 503
    assert client.get("/api/research/general/jobs/" + row["job_id"]).status_code == 503
    monkeypatch.setattr(archive, "read", lambda *args: (_ for _ in ()).throw(OSError()))
    assert client.get("/api/research/general/jobs").status_code == 503


def test_comparison_preserves_contract_groups_and_null_rejections(monkeypatch, tmp_path):
    monkeypatch.setattr(auth, "actor", lambda request: "test")
    contract = {"dataset_id": "current"}

    class Current:
        def jobs(self, *, secret):
            return [{"job_id": "1" * 32}]

        def comparison(self, *, secret):
            return {"groups": [{"group_id": digest(contract), "contract": contract,
                                "rows": [{"job_id": "1" * 32}]}], "excluded": []}

    old_contract = {"dataset_id": "old"}
    old = {"groups": [{"group_id": digest(old_contract), "contract": old_contract,
                       "rows": [{"job_id": "2" * 32}]}],
           "excluded": [{"job_id": "2" * 32, "metrics": None, "rank": None}]}
    profile = tmp_path / "archive-profile.json"
    profile.write_text('{"software_fixture_only":true}')
    profile_id = digest(json.loads(profile.read_bytes()))
    monkeypatch.setattr(api, "service", lambda: (Current(), SECRET))
    monkeypatch.setattr(archive, "configured", lambda: True)
    monkeypatch.setattr(archive, "contexts", lambda: [{"profile_path": str(profile),
                                                      "profile_sha256": file_hash(profile)}])
    monkeypatch.setattr(archive, "read", lambda operation: ([{"job_id": "2" * 32,
                                                             "profile_sha256": profile_id}]
                                                            if operation == "jobs" else old))
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    response = TestClient(app).get("/api/research/general/comparison")
    assert response.status_code == 200
    assert len(response.json()["groups"]) == 2
    assert response.json()["excluded"][0]["metrics"] is None


def test_archived_queue_projection_keeps_original_states_and_verifies_source(tmp_path, monkeypatch):
    import copy

    monkeypatch.setattr(auth, "actor", lambda request: "test")
    profile = tmp_path / "retired-profile.json"
    profile.write_text(json.dumps({"software_fixture_only": True}, indent=2))
    profile_id = digest(json.loads(profile.read_bytes()))
    # The queue's canonical identity is distinct from its physical profile pin.
    assert profile_id != file_hash(profile)
    request = tmp_path / "retained-signed-request.json"
    request.write_text(json.dumps(seal({"original": "request-only"}, SECRET)))
    states = ["QUEUED", "CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED", "FAILED", "COMPLETE"]
    original = [{"job_id": str(index) * 32, "run_id": "general-" + str(index) * 32,
                 "submitted_at": "2026-01-01", "state": state, "profile_sha256": profile_id,
                 "status": None if state == "QUEUED" else {"state": state}}
                for index, state in enumerate(states, 1)]
    prior = copy.deepcopy(original)
    before = {path: path.read_bytes() for path in (profile, request)}
    current = {"job_id": "0" * 32, "submitted_at": "2026-01-01", "state": "QUEUED"}

    class Current:
        def jobs(self, *, secret):
            return [current]

        def comparison(self, *, secret):
            return {"groups": [], "excluded": []}

    def read(operation, identity=None):
        if operation == "jobs":
            return original
        if operation == "job":
            return next(row for row in original if row["job_id"] == identity)
        return {"groups": [], "excluded": [
            {key: row[key] for key in ("job_id", "run_id", "state", "status")}
            | {"metrics": None, "rank": None} for row in original]}

    monkeypatch.setattr(api, "service", lambda: (Current(), SECRET))
    monkeypatch.setattr(archive, "configured", lambda: True)
    monkeypatch.setattr(archive, "contexts", lambda: [{"profile_path": str(profile),
                                                      "profile_sha256": file_hash(profile)}])
    monkeypatch.setattr(archive, "read", read)
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    client = TestClient(app)
    rows = client.get("/api/research/general/jobs").json()["jobs"]
    assert "archive_context" not in next(row for row in rows if row["job_id"] == current["job_id"])
    for row in rows:
        if row["job_id"] == current["job_id"]:
            continue
        retained = next(item for item in prior if item["job_id"] == row["job_id"])
        assert row["state"] == retained["state"] and row["status"] == retained["status"]
        context = {"read_only": True, "eligible_for_current_worker": False,
                   "source_profile_sha256": profile_id}
        assert row["archive_context"] == context
        detail = client.get("/api/research/general/jobs/" + row["job_id"])
        assert detail.status_code == 200 and detail.json()["archive_context"] == context
    excluded = client.get("/api/research/general/comparison").json()["excluded"]
    assert [row["state"] for row in excluded] == states
    assert all(row["archive_context"]["source_profile_sha256"] == profile_id
               and row["metrics"] is row["rank"] is None for row in excluded)
    assert original == prior and all(path.read_bytes() == value for path, value in before.items())
    original[0]["profile_sha256"] = "0" * 64
    assert client.get("/api/research/general/jobs").status_code == 503
    assert client.get("/api/research/general/jobs/" + original[0]["job_id"]).status_code == 503
    assert client.get("/api/research/general/comparison").status_code == 503
    original[0]["profile_sha256"] = profile_id
    monkeypatch.setattr(archive, "read", lambda operation, identity=None:
                        {**original[0], "profile_sha256": "0" * 64}
                        if operation == "job" else read(operation, identity))
    assert client.get("/api/research/general/jobs/" + original[0]["job_id"]).status_code == 503


def test_archive_models_route_is_authenticated_read_only_and_unavailable_on_failure(monkeypatch):
    from fastapi import HTTPException

    def unauthenticated(request):
        raise HTTPException(401, "test")

    monkeypatch.setattr(auth, "actor", unauthenticated)
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    client = TestClient(app)
    path = "/api/research/general/archive/models"
    assert client.get(path).status_code == 401
    assert client.post(path).status_code == 405
    monkeypatch.setattr(auth, "actor", lambda request: "test")
    monkeypatch.setattr(archive, "configured", lambda: True)
    monkeypatch.setattr(archive, "read", lambda operation: {
        "schema_version": "qtrade.general-research-archive-models.v1", "models": [],
        "profile_sha256": "a" * 64, "read_only": True, "submission_allowed": False})
    response = client.get(path)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.json()["read_only"] and not response.json()["submission_allowed"]
    monkeypatch.setattr(archive, "read", lambda operation: (_ for _ in ()).throw(OSError()))
    assert client.get(path).status_code == 503


def test_local_app_mounts_only_read_routes_and_missing_account_is_unknown(
    general_case, tmp_path, monkeypatch,
):
    from qtrade.api import general_research_local as local

    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(general_case[1]))
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("test")
    monkeypatch.setenv("QTRADE_RESEARCH_ORIGIN", "http://localhost:8113")
    monkeypatch.delenv("QTRADE_PAPER_ACCOUNT_INDEX", raising=False)
    monkeypatch.delenv("QTRADE_PAPER_ACCOUNT_INDEX_SHA256", raising=False)
    monkeypatch.delenv("QTRADE_UNIFIED_DAILY_ROOT", raising=False)
    monkeypatch.delenv("QTRADE_UNIFIED_DAILY_PUBLIC_ROOT", raising=False)
    monkeypatch.setattr(auth, "actor", lambda request: "test")
    client = TestClient(local.create_app(static_root=static, profile_path=profile,
                                         worker_log=tmp_path / "worker.log"),
                        base_url="http://localhost")
    assert client.get("/api/research/paper-accounts").status_code == 503
    assert client.post("/api/research/paper-accounts").status_code == 405
    assert client.post("/api/research/paper-feedback").status_code == 405
    data = client.get("/api/data-service")
    assert data.status_code == 200 and data.json()["heartbeat"]["state"] == "UNKNOWN"


def test_archive_storage_cannot_be_reused_by_new_worker(general_case, tmp_path, monkeypatch):
    from qtrade.api import general_research_local as local

    current = tmp_path / "current.json"
    current.write_text(json.dumps(general_case[1]))
    old = tmp_path / "old.json"
    old.write_text(json.dumps({**general_case[1], "output_root": str(tmp_path / "old-output")}))
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("test")
    monkeypatch.setenv("QTRADE_RESEARCH_ORIGIN", "http://localhost:8113")
    monkeypatch.setenv("QTRADE_GENERAL_ARCHIVE_SOURCE", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("QTRADE_GENERAL_ARCHIVE_PROFILE", str(old))
    monkeypatch.setenv("QTRADE_GENERAL_ARCHIVE_PROFILE_SHA256", file_hash(old))
    with pytest.raises(ValueError, match="DISTINCT_ARCHIVE_STORAGE"):
        local.create_app(static_root=static, profile_path=current,
                         worker_log=tmp_path / "worker.log")
    assert not (tmp_path / "worker.log").exists()


def test_frozen_model_metadata_requires_pinned_content_identity(general_case, tmp_path):
    service = general_case[0]
    body = {"identity": {"model_id": "ridge", "segments": {
        "train": ["2020-01-01", "2024-12-31"]}}, "files": {}}
    identity = digest(body)
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps({**body, "model_id": identity}))
    row = {"id": identity, "root": str(tmp_path), "frozen_sha256": file_hash(path)}
    service.frozen_models = {identity: row}
    catalog = service.catalog()
    assert catalog["frozen_models"][0]["model_id"] == "ridge"
    assert catalog["frozen_models"][0]["train_start"] == "2020-01-01"
    assert catalog["catalog_sha256"] == digest({k: v for k, v in catalog.items()
                                                if k != "catalog_sha256"})
    path.write_text(path.read_text() + " ")
    assert "model_id" not in service.model_catalog_row(row)


def test_two_original_contexts_route_through_independent_profile_and_hmac_gates(
        tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setenv("QTRADE_GENERAL_RESEARCH_SECRET", SECRET)
    for name in ("QTRADE_GENERAL_ARCHIVE_SOURCE", "QTRADE_GENERAL_ARCHIVE_PROFILE",
                 "QTRADE_GENERAL_ARCHIVE_PROFILE_SHA256", "QTRADE_GENERAL_ARCHIVE_ANALYSIS_ROOT"):
        monkeypatch.delenv(name, raising=False)
    source = Path(__file__).resolve().parents[1]
    contexts = []
    requests = []
    for index in (1, 2):
        retained = tmp_path / f"original-{index}"
        retained.mkdir()
        dataset = retained / "dataset"
        dataset.mkdir()
        profile = {"schema_version": jobs.PROFILE_SCHEMA, "source_revision": "a" * 40,
            "runtime_source_sha256": jobs.runtime_source_sha256(),
            "spool_root": str(retained / "queue"), "output_root": str(retained / "output"),
            "python": sys.executable, "frozen_models": [],
            "datasets": [{"id": f"original-{index}", "label": "software archive",
                "root": str(dataset), "manifest_sha256": "a" * 64,
                "dataset_contract_sha256": "b" * 64, "acceptance_sha256": "c" * 64,
                "wiring_only": False}]}
        profile_path = retained / "profile.json"
        profile_path.write_text(json.dumps(profile))
        identity = str(index) * 32
        task = retained / "queue" / identity
        task.mkdir(parents=True)
        request = {"schema_version": jobs.JOB_SCHEMA, "job_id": identity,
            "run_id": "general-" + identity, "submitted_at": f"2026-01-0{index}T00:00:00Z",
            "spec": {}, "profile_sha256": digest(profile), "catalog_sha256": "d" * 64}
        request_path = task / "request.json"
        request_path.write_text(json.dumps(seal(request, SECRET)))
        requests.append(request_path)
        contexts.append({"source_root": str(source), "profile_path": str(profile_path),
                         "profile_sha256": file_hash(profile_path), "analysis_root": None})
    manifest = tmp_path / "archive-contexts.json"
    manifest.write_text(json.dumps({"schema_version": "qtrade.general-research-archive-contexts.v1",
                                    "contexts": contexts}))
    monkeypatch.setenv(archive.CONTEXTS_ENV, str(manifest))
    monkeypatch.setenv(archive.CONTEXTS_PIN_ENV, file_hash(manifest))
    run = subprocess.run

    def with_test_dependencies(*args, **kwargs):
        kwargs["env"]["PYTHONPATH"] += os.pathsep + site.getusersitepackages()
        return run(*args, **kwargs)

    monkeypatch.setattr(archive.subprocess, "run", with_test_dependencies)
    before = {path: path.read_bytes() for path in requests}
    rows = archive.read("jobs")
    assert [row["job_id"] for row in rows] == ["2" * 32, "1" * 32]
    assert len({row["profile_sha256"] for row in rows}) == 2
    assert archive.read("job", "1" * 32)["profile_sha256"] == rows[1]["profile_sha256"]
    models = archive.read("models")
    assert models["schema_version"] == "qtrade.general-research-archive-models.v2"
    assert len(models["profiles"]) == 2 and models["models"] == []
    assert models["read_only"] is True and models["submission_allowed"] is False
    assert all(path.read_bytes() == value for path, value in before.items())
    # An unreadable second source also blocks the first source's detail response.
    changed = json.loads(requests[1].read_bytes())
    changed["run_id"] = "tampered-without-hmac"
    requests[1].write_text(json.dumps(changed))
    with pytest.raises(subprocess.CalledProcessError):
        archive.read("job", "1" * 32)
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(ValueError, match="ARCHIVE_CONTEXTS_PIN"):
        archive.read("jobs")


def test_archive_context_merge_rejects_duplicate_jobs_and_preserves_contract_groups(monkeypatch):
    contexts = [{"profile_path": "one"}, {"profile_path": "two"}]
    monkeypatch.setattr(archive, "contexts", lambda: contexts)
    contract = {"dataset_id": "one-compatible-contract"}

    def read(context, operation, *args):
        identity = "1" if context is contexts[0] else "2"
        if operation == "jobs":
            return [{"job_id": identity * 32, "submitted_at": "2026-01-01"}]
        return {"groups": [{"group_id": digest(contract), "contract": contract,
                            "rows": [{"job_id": identity * 32}]}],
                "excluded": [{"job_id": identity * 32, "metrics": None, "rank": None}]}

    monkeypatch.setattr(archive, "_read_context", read)
    result = archive.read("comparison")
    assert len(result["groups"]) == 1 and len(result["groups"][0]["rows"]) == 2
    assert len(result["excluded"]) == 2
    monkeypatch.setattr(archive, "_read_context", lambda *args: [
        {"job_id": "1" * 32, "submitted_at": "2026-01-01"}])
    with pytest.raises(ValueError, match="ARCHIVE_JOB_COLLISION"):
        archive.read("jobs")
