"""Software orchestration proofs only; these fixtures do not certify native runs."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtrade.research import general_research_jobs as jobs
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest
from qtrade.research.workflow_queue import seal

SECRET = "unit-test-only-general-queue-key" * 2


@pytest.fixture
def general_case(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.delenv(jobs.ANALYSIS_ROOT_ENV, raising=False)
    monkeypatch.setattr(jobs, "runtime_source_sha256", lambda *args: "a" * 64)
    monkeypatch.setattr(jobs, "archive_contracts", lambda *args: {})
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "contract.json").write_text('{"unit_test_only":true}')
    days = ["2024-01-02", "2024-01-03", "2025-01-02", "2025-01-03",
            "2026-01-05", "2026-01-06"]
    segments = [{"name": name, "start": days[index * 2], "end": days[index * 2 + 1]}
                for index, name in enumerate(("train", "valid", "test"))]
    evidence = {
        "dataset_id": "d" * 64, "contract": {"segments": segments}, "sessions": days,
        "instruments": ["sh.600000"], "quality": {
            "state": "PHYSICAL_COMPLETE_PENDING_INDEPENDENT_ACCEPTANCE",
            "large_run_allowed": True, "reasons": ["INDEPENDENT_ACCEPTANCE_REQUIRED"],
        }, "acceptance": {"state": "PASSED", "formal_experiments_allowed": True},
    }
    monkeypatch.setattr(jobs.GeneralResearch, "dataset",
                        lambda self, identity, *, verify_files=True: evidence)
    algorithms = {"factor_ids": ["f" + str(i) for i in range(9)],
                  "model_ids": ["ridge", "lightgbm", "elasticnet", "xgboost", "catboost"],
                  "policy_ids": ["p" + str(i) for i in range(7)],
                  "engine": "NATIVE_QLIB", "qlib_version": "0.9.7"}

    def execute_job(**kwargs):
        output = kwargs["output_root"]
        output.mkdir()
        value = {"run_id": "unit-test-native-result", "state": "COMPLETE",
                 "portfolio_runs": [], "diagnostics": {"unit_test_only": True}}
        (output / "native.json").write_text(json.dumps(value))
        return value

    def verify_result(root):
        assert {path.name for path in root.iterdir()} == {"native.json"}
        return json.loads((root / "native.json").read_text())

    adapter = SimpleNamespace(catalog=lambda: algorithms, validate_selection=lambda spec: spec,
                              execute_job=execute_job, verify_result=verify_result)
    monkeypatch.setattr(jobs, "algorithm", lambda *args: adapter)
    profile = {
        "schema_version": jobs.PROFILE_SCHEMA, "source_revision": "1" * 40,
        "runtime_source_sha256": "a" * 64, "spool_root": str(tmp_path / "queue"),
        "output_root": str(tmp_path / "output"), "python": str(Path(sys.executable).resolve()),
        "datasets": [{"id": "pool", "label": "unit test only", "root": str(dataset),
                      "manifest_sha256": "b" * 64,
                      "dataset_contract_sha256": file_hash(dataset / "contract.json"),
                      "acceptance_sha256": "c" * 64, "wiring_only": False}],
        "frozen_models": [],
    }
    profile.update(schema_version=jobs.NATIVE_PROFILE_SCHEMA, execution_backend=jobs.NATIVE_BACKEND)
    profile["datasets"][0].update(preparation_root=str(dataset), preparation_sha256="e" * 64)
    monkeypatch.setattr(jobs.GeneralResearch, "preparation",
                        lambda self, identity, *, verify_files: {
        "segments": {row["name"]: [row["start"], row["end"]] for row in segments},
        "feature_sets": {"legacy9": {}},
        "scope": {"instruments": evidence["instruments"], "decision_sessions": days},
    })
    service = jobs.GeneralResearch(profile)
    spec = {
        "dataset_id": "pool", "factor_ids": ["f0", "f1"], "model_id": "ridge",
        "policy_ids": ["p0"], "segments": segments, "portfolio_segments": ["valid", "test"],
        "costs": {"buy_cost_bps": "8", "sell_cost_bps": "13", "min_cost": "5"},
        "model_mode": "FIT_NEW", "frozen_model_id": None,
    }
    body = {"job_id": "0" * 32, "catalog_sha256": service.catalog()["catalog_sha256"], "spec": spec}
    return service, profile, body, evidence, adapter


def submit(case):
    return case[0].submit(case[2], actor="unit-test", secret=SECRET)


def test_new_valuation_contract_is_explicit_and_old_spec_keeps_its_identity(general_case):
    service, _, body, _, _ = general_case
    old, _ = service.selection(body["spec"])
    assert "valuation_policy" not in old
    amended = {**body["spec"], "valuation_policy": "CONFIRMED_SUSPENSION_LAST_MARK"}
    selected, _ = service.selection(amended)
    assert selected["valuation_policy"] == "CONFIRMED_SUSPENSION_LAST_MARK"
    with pytest.raises(ValueError, match="VALUATION_POLICY"):
        service.selection({**amended, "valuation_policy": "SILENT_FILL_OR_DROP_HOLDING"})


def test_catalog_has_no_private_paths_or_trading_authority(general_case):
    service, _, _, _, _ = general_case
    catalog = service.catalog()
    assert str(service.spool) not in json.dumps(catalog)
    assert "private_root" not in json.dumps(catalog)
    assert catalog["datasets"][0]["submittable"] is True
    assert catalog["model_activation"] is False
    assert catalog["paper_admission"] is False
    assert catalog["live_trading_enabled"] is False


def test_catalog_is_metadata_only_but_submit_and_worker_still_verify_all_files(
    general_case, monkeypatch,
):
    service, _, _, evidence, _ = general_case
    calls = []

    def dataset(self, identity, *, verify_files=True):
        calls.append((identity, verify_files))
        return evidence

    monkeypatch.setattr(jobs.GeneralResearch, "dataset", dataset)
    service.catalog()
    assert calls == [("pool", False)]
    calls.clear()
    submit(general_case)
    assert calls == [("pool", False), ("pool", True)]
    calls.clear()
    assert jobs.worker_once(service, secret=SECRET)["state"] == "COMPLETE"
    assert calls == [("pool", True)]


def test_duplicate_submission_keeps_id_and_conflict_cannot_rebind(general_case):
    first = submit(general_case)
    assert submit(general_case) == first
    changed = copy.deepcopy(general_case[2])
    changed["spec"]["factor_ids"].reverse()
    with pytest.raises(ValueError, match="IDEMPOTENCY_CONFLICT"):
        general_case[0].submit(changed, actor="unit-test", secret=SECRET)
    assert general_case[0].job(first["job_id"], secret=SECRET)["spec"] == first["spec"]


def test_unaccepted_or_physically_incomplete_formal_data_cannot_submit(general_case):
    service, _, body, evidence, _ = general_case
    evidence["acceptance"]["formal_experiments_allowed"] = False
    body["catalog_sha256"] = service.catalog()["catalog_sha256"]
    assert service.catalog()["datasets"][0]["submittable"] is False
    with pytest.raises(ValueError, match="DATA_QUALITY_BLOCKS_LARGE_RUN"):
        submit(general_case)
    evidence["acceptance"]["formal_experiments_allowed"] = True
    evidence["quality"]["large_run_allowed"] = False
    body["catalog_sha256"] = service.catalog()["catalog_sha256"]
    with pytest.raises(ValueError, match="DATA_QUALITY_BLOCKS_LARGE_RUN"):
        submit(general_case)
    assert not service.spool.exists()


@pytest.mark.parametrize("mutation", [
    lambda spec: spec.update(command="arbitrary"),
    lambda spec: spec.update(dataset_id="../private"),
    lambda spec: spec["segments"][1].update(start="2024-01-03"),
    lambda spec: spec["segments"][0].update(start="2024-01-01"),
    lambda spec: spec.update(model_mode="REUSE_FROZEN", frozen_model_id="unknown"),
])
def test_paths_commands_invalid_sessions_and_unknown_models_fail_closed(general_case, mutation):
    mutation(general_case[2]["spec"])
    with pytest.raises(ValueError):
        submit(general_case)
    assert not general_case[0].spool.exists()


def test_source_or_request_tampering_is_rejected(general_case, monkeypatch):
    submit(general_case)
    service = general_case[0]
    request = service.spool / general_case[2]["job_id"] / "request.json"
    value = json.loads(request.read_text())
    value["actor"] = "forged"
    request.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="QUEUE_SIGNATURE_MISMATCH"):
        service.job(general_case[2]["job_id"], secret=SECRET)
    monkeypatch.setattr(jobs, "runtime_source_sha256", lambda *args: "f" * 64)
    with pytest.raises(ValueError, match="SOURCE_CHANGED"):
        service.catalog()


def test_worker_software_projection_preserves_native_inventory_and_binds_result(general_case):
    submit(general_case)
    service = general_case[0]
    terminal = jobs.worker_once(service, secret=SECRET)
    assert terminal["state"] == "COMPLETE"
    assert jobs.worker_once(service, secret=SECRET) is None
    value = service.result(terminal["job_id"], secret=SECRET)
    assert value["result"]["diagnostics"]["unit_test_only"] is True
    projection = service.spool / terminal["job_id"] / "queue-result.json"
    altered = json.loads(projection.read_text())
    altered["run_id"] = "forged"
    projection.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="RESULT_CHANGED"):
        service.result(terminal["job_id"], secret=SECRET)


def test_failed_execution_never_replays_and_does_not_disclose_exception_text(general_case):
    submit(general_case)

    def fail(**kwargs):
        raise RuntimeError("credential-containing diagnostics must stay private")

    general_case[4].execute_job = fail
    value = jobs.worker_once(general_case[0], secret=SECRET)
    assert value["state"] == "FAILED"
    assert value["status"]["error_code"] == "EXECUTION_FAILED"
    assert "credential" not in json.dumps(value)
    assert jobs.worker_once(general_case[0], secret=SECRET) is None
    with pytest.raises(ValueError, match="RESULT_NOT_COMPLETE"):
        general_case[0].result(value["job_id"], secret=SECRET)


def test_interrupted_claim_is_reported_uncertain_and_never_reclaimed(general_case):
    submit(general_case)
    service, _, body, _, _ = general_case
    request = service.request(body["job_id"], SECRET)
    jobs.write_once(service.spool / body["job_id"] / "claim.json", seal({
        "job_id": body["job_id"], "request_sha256": digest(request),
        "state": "CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED",
        "claimed_at": "2026-10-30T00:00:00+00:00",
    }, SECRET))
    assert jobs.worker_once(service, secret=SECRET) is None
    assert service.job(body["job_id"], secret=SECRET)["state"].startswith("CLAIMED_")


def test_real_data_and_independent_acceptance_loaders_keep_wiring_separate(tmp_path):
    """Actual source/data/acceptance integration; no native fit or market claim."""
    from test_research_dataset_acceptance import _fixture

    from qtrade.research import research_dataset_acceptance as quality

    dataset = tmp_path / "dataset"
    _fixture(dataset)
    acceptance = quality.audit_dataset(dataset, wiring_only=True)
    profile = {
        "schema_version": jobs.PROFILE_SCHEMA, "source_revision": "1" * 40,
        "runtime_source_sha256": jobs.runtime_source_sha256(),
        "spool_root": str(tmp_path / "queue"), "output_root": str(tmp_path / "output"),
        "python": str(Path(sys.executable).resolve()), "frozen_models": [],
        "datasets": [{"id": "engineering-sample", "label": "explicit wiring only",
                      "root": str(dataset), "wiring_only": True,
                      "dataset_contract_sha256": acceptance["contract_sha256"],
                      "manifest_sha256": acceptance["manifest_sha256"],
                      "acceptance_sha256": acceptance["acceptance_sha256"]}],
    }
    service = jobs.GeneralResearch(profile)
    catalog = service.catalog()
    assert catalog["datasets"][0]["submittable"] is False
    assert catalog["read_only"] is True and catalog["submission_allowed"] is False
    assert catalog["datasets"][0]["quality"]["acceptance_state"] == "WIRING_ONLY"
    assert catalog["datasets"][0]["quality"]["formal_experiments_allowed"] is False
    profile["datasets"][0]["wiring_only"] = False
    formal = jobs.GeneralResearch(profile).catalog()["datasets"][0]
    assert formal["submittable"] is False
    with (dataset / "contract.json").open("ab") as handle:
        handle.write(b"\n")
    corrupted = service.catalog()["datasets"][0]
    assert corrupted["submittable"] is False and corrupted["quality"]["state"] == "UNVERIFIED"


def test_real_catalog_reads_only_pinned_metadata_and_submission_checks_changed_payload(
    tmp_path, monkeypatch,
):
    from test_research_dataset_acceptance import _fixture

    from qtrade.research import dynamic_pool as pool
    from qtrade.research import research_dataset_acceptance as quality

    dataset = tmp_path / "dataset"
    _fixture(dataset)
    acceptance = quality.audit_dataset(dataset, wiring_only=True)
    profile = {
        "schema_version": jobs.PROFILE_SCHEMA, "source_revision": "1" * 40,
        "runtime_source_sha256": jobs.runtime_source_sha256(),
        "spool_root": str(tmp_path / "queue"), "output_root": str(tmp_path / "output"),
        "python": str(Path(sys.executable).resolve()), "frozen_models": [],
        "datasets": [{"id": "engineering-sample", "label": "explicit wiring only",
                      "root": str(dataset), "wiring_only": True,
                      "dataset_contract_sha256": acceptance["contract_sha256"],
                      "manifest_sha256": acceptance["manifest_sha256"],
                      "acceptance_sha256": acceptance["acceptance_sha256"]}],
    }
    profile.update(schema_version=jobs.NATIVE_PROFILE_SCHEMA, execution_backend=jobs.NATIVE_BACKEND)
    profile["runtime_source_sha256"] = jobs.runtime_source_sha256(jobs.NATIVE_BACKEND)
    profile["datasets"][0].update(preparation_root=str(dataset), preparation_sha256="e" * 64)
    def preparation(self, identity, *, verify_files):
        sessions = self.dataset(identity, verify_files=False)["sessions"]
        return {"segments": {name: [sessions[start], sessions[end]]
                             for name, start, end in (("train", 0, 59), ("valid", 60, 64),
                                                      ("test", 65, 69))},
                "feature_sets": {"legacy9": {}},
                "scope": {"instruments": self.dataset(identity, verify_files=False)["instruments"],
                          "decision_sessions": sessions}}
    monkeypatch.setattr(jobs.GeneralResearch, "preparation", preparation)
    service = jobs.GeneralResearch(profile)
    original_hash = pool.file_hash
    checked_metadata = []

    def metadata_hash(path):
        assert path.parent == dataset
        assert path.name in {"contract.json", "manifest.json", "quality-acceptance.json"}
        checked_metadata.append(path.name)
        return original_hash(path)

    with monkeypatch.context() as context:
        context.setattr(pool, "file_hash", metadata_hash)
        context.setattr(quality, "file_hash", metadata_hash)
        catalog = service.catalog()
    assert checked_metadata
    assert catalog["datasets"][0]["submittable"] is True
    sessions = catalog["datasets"][0]["sessions"]
    spec = {
        "dataset_id": "engineering-sample", "factor_ids": ["momentum20"], "model_id": "ridge",
        "policy_ids": ["topk_dropout"],
        "segments": [{"name": name, "start": sessions[start], "end": sessions[end]}
                     for name, start, end in (("train", 0, 59), ("valid", 60, 64),
                                              ("test", 65, 69))],
        "portfolio_segments": ["valid", "test"],
        "costs": {"buy_cost_bps": "8", "sell_cost_bps": "13", "min_cost": "5"},
        "model_mode": "FIT_NEW", "frozen_model_id": None,
    }
    body = {"job_id": "0" * 32, "catalog_sha256": catalog["catalog_sha256"], "spec": spec}
    assert service.submit(body, actor="unit-test", secret=SECRET)["state"] == "QUEUED"
    # Metadata polling continues to show the original pinned acceptance. It
    # deliberately makes no new claim that the underlying file bytes were read.
    with (dataset / "daily/sh.600000.parquet").open("ab") as handle:
        handle.write(b"changed after independent acceptance")
    assert service.catalog()["catalog_sha256"] == catalog["catalog_sha256"]
    with pytest.raises(ValueError, match="DYNAMIC_POOL_PHYSICAL_FILE_MISMATCH"):
        service.submit({**body, "job_id": "1" * 32}, actor="unit-test", secret=SECRET)
    assert not (service.spool / ("1" * 32)).exists()
    terminal = jobs.worker_once(service, secret=SECRET)
    assert terminal["state"] == "FAILED"
    assert terminal["status"]["error_code"] == "DYNAMIC_POOL_PHYSICAL_FILE_MISMATCH"
    assert not service.output.exists()


def native_analysis_case(case):
    """Artifact-only native adapter fixture, never a model or market-data proof."""
    service, _, _, _, adapter = case

    def execute(**kwargs):
        root = kwargs["output_root"]
        root.mkdir()
        value = {"run_id": "combinatorial-" + "2" * 32, "state": "COMPLETE_RESEARCH_ONLY",
                 "model_ref": "d" * 64, "model_mode": "FIT_NEW", "train_rows": 2,
                 "prediction_rows": 3, "wiring_only": True, "portfolio_runs": [],
                 "diagnostics": {"unit_test_only": True}}
        jobs.write_once(root / "result.json", value)
        jobs.write_once(root / "spec.json", kwargs["spec"])
        jobs.write_once(root / "attempt.json", {"source_revision": kwargs["source_revision"],
                                                "run_id": value["run_id"]})
        (root / "model").mkdir()
        jobs.write_once(root / "model/frozen.json", {"unit_test_only": True})
        return value

    adapter.execute_job = execute
    adapter.verify_result = lambda root: jobs.read_json(root / "result.json")
    return service


def test_native_shared_provider_reaches_sealed_queue_projection_without_legacy_paths(
    general_case, monkeypatch,
):
    """Exercise the real delivery adapter over native-layout software artifacts."""
    import pandas as pd

    from qtrade.research import general_research_comparison as comparison
    from qtrade.research.qlib_core import data as native_data

    service, _, body, _, adapter = general_case
    body["spec"]["feature_set_id"] = "legacy9"
    prepared = Path(service.datasets["pool"]["preparation_root"])
    calendar = prepared / "inputs/provider/calendars/day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("2025-01-02\n2025-01-03\n2025-01-06\n")
    receipt = {"dataset": {"dataset_id": "d" * 64,
                          "contract_sha256": service.datasets["pool"]["dataset_contract_sha256"],
                          "manifest_sha256": "b" * 64, "acceptance_sha256": "c" * 64},
               "provider_path": "inputs/provider", "calendar": calendar.read_text().splitlines(),
               "label_basis": "SOFTWARE_FIXTURE_ONLY",
               "files": {"inputs/provider/calendars/day.txt": {"sha256": file_hash(calendar)}}}
    monkeypatch.setattr(native_data, "verify_preparation", lambda *args, **kwargs: receipt)
    monkeypatch.setattr(jobs, "archive_contracts", comparison.archive_contracts)

    def execute(**kwargs):
        root, spec = kwargs["output_root"], kwargs["spec"]
        (root / "inputs").mkdir(parents=True)
        jobs.write_once(root / "inputs/materialization.json", {
            "schema_version": "qtrade.qlib-core-inputs.v1", "dataset_id": spec["dataset_id"],
            "contract_sha256": spec["dataset_contract_sha256"],
            "preparation_sha256": spec["preparation_sha256"], "feature_set_id": "legacy9",
            "label_basis": "SOFTWARE_FIXTURE_ONLY",
        })
        jobs.write_once(root / "attempt.json", {
            "execution_backend": "qlib_core", "spec_sha256": digest(spec), "sources": {
                "src/qtrade/research/combinatorial_native.py": "f" * 64,
                **dict.fromkeys(comparison.NATIVE_EXECUTION_SOURCES, "a" * 64),
            },
        })
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(["2025-01-02", "2025-01-03"]), ["SH600000"]],
            names=["datetime", "instrument"],
        )
        pd.DataFrame({"score": [1., 2.]}, index=index).to_parquet(root / "scores.parquet")
        value = {"run_id": "qlib-core-software-fixture", "state": "COMPLETE_WITH_REJECTIONS",
                 "execution_backend": "qlib_core", "execution_engine": "QLIB_TRAINER_R",
                 "feature_set_id": "legacy9", "preparation_sha256": spec["preparation_sha256"],
                 "spec_sha256": digest(spec), "model_ref": None,
                 "diagnostics": {"valid": {}}, "portfolio_runs": [{
                     "segment": "valid", "policy_id": "p0", "sessions": 2,
                     "state": "COMPLETE_RESEARCH_ONLY", "initial_cash": 1_000_000.,
                     "native_sources": {}, "quote_price_units": "SOFTWARE_ONLY",
                     "position_amount_units": "SOFTWARE_ONLY", "metrics": {"return_net": -.1},
                 }, {"segment": "test", "policy_id": "p0", "state": "REJECTED",
                     "metrics": None, "accepted_nav": None, "reason": "SOFTWARE_REJECTION",
                     "rejection_session": "2026-01-05"}],
                 "market_benchmarks": {"valid": {"state": "UNAVAILABLE"}}}
        jobs.write_once(root / "result.json", value)
        assert not (root / "inputs/provider").exists()
        return value

    adapter.execute_job = execute
    adapter.verify_result = lambda root: jobs.read_json(root / "result.json")
    submit(general_case)
    terminal = jobs.worker_once(service, secret=SECRET)
    assert terminal["state"] == "COMPLETE_WITH_REJECTIONS"
    checked = service.result(body["job_id"], secret=SECRET)
    assert checked["result"]["portfolio_runs"][0]["metrics"]["return_net"] == -.1
    assert checked["result"]["portfolio_runs"][1]["metrics"] is None
    assert set(checked["result"]["comparison_contracts"]) == {"valid/p0"}
    assert len(service.comparison(secret=SECRET)["groups"]) == 1
    assert jobs.worker_once(service, secret=SECRET) is None


def test_configured_analysis_finishes_before_terminal_after_model_registration(
    general_case, monkeypatch, tmp_path,
):
    from qtrade.research import general_research_analysis as analysis
    from qtrade.research.workflow_queue import unseal

    service = native_analysis_case(general_case)
    submit(general_case)
    identity = general_case[2]["job_id"]
    target = tmp_path / "analysis"
    monkeypatch.setenv(jobs.ANALYSIS_ROOT_ENV, str(target))
    calls = []

    def hook(instance, actual_id, public, root, *, secret):
        calls.append(actual_id)
        assert instance is service and actual_id == identity and root == target and secret == SECRET
        queue = service.spool / identity
        assert (queue / "queue-result.json").exists() and not (queue / "terminal.json").exists()
        assert service.job(identity, secret=SECRET)["state"].startswith("CLAIMED_")
        model = unseal(jobs.read_json(service.spool / "frozen-models" / ("d" * 64 + ".json")),
                       SECRET)
        assert model["job_id"] == identity
        with pytest.raises(ValueError, match="RESULT_NOT_COMPLETE"):
            service.result(identity, secret=SECRET)
        return {"state": "COMPLETE_RESEARCH_ANALYSIS", "job_id": identity,
                "source_run_id": public["run_id"], "profile_sha256": service.profile_sha256,
                "analysis_id": "e" * 64, "analysis_file_sha256": "f" * 64,
                "receipt_sha256": "b" * 64}

    monkeypatch.setattr(analysis, "analyze_claimed_job", hook)
    value = jobs.worker_once(service, secret=SECRET)
    assert calls == [identity]
    assert value["state"] == "COMPLETE"
    assert value["status"]["analysis_state"] == "COMPLETE_RESEARCH_ANALYSIS"
    assert value["status"]["analysis_receipt_sha256"] == "b" * 64
    assert service.result(identity, secret=SECRET)["result"]["model_ref"] == "d" * 64
    assert jobs.worker_once(service, secret=SECRET) is None and len(calls) == 1


def test_analysis_store_failure_is_sealed_null_without_changing_native_success(
    general_case, monkeypatch, tmp_path,
):
    from qtrade.research import general_research_analysis as analysis
    from qtrade.research.workflow_queue import unseal

    service = native_analysis_case(general_case)
    submit(general_case)
    identity = general_case[2]["job_id"]
    target = tmp_path / "analysis"
    monkeypatch.setenv(jobs.ANALYSIS_ROOT_ENV, str(target))

    def unavailable(*args, **kwargs):
        assert not (service.spool / identity / "terminal.json").exists()
        raise OSError("private credential-containing storage diagnostics")

    monkeypatch.setattr(analysis, "analyze_claimed_job", unavailable)
    value = jobs.worker_once(service, secret=SECRET)
    assert value["state"] == "COMPLETE" and value["status"]["analysis_state"] == "FAILED"
    assert value["status"]["analysis_error_code"] == "EXECUTION_FAILED"
    checked = service.result(identity, secret=SECRET)
    assert checked["result"]["state"] == "COMPLETE_RESEARCH_ONLY"
    path = service.spool / identity / "analysis-failure.json"
    sealed = jobs.read_json(path)
    failure = unseal(sealed, SECRET)
    assert failure["metrics"] is failure["rank"] is None
    assert failure["native_queue_result_sha256"] == digest(checked["result"])
    assert failure["native_result_file_sha256"] == file_hash(
        service.output / identity / "result.json")
    assert failure["model_fit_performed"] is failure["prediction_performed"] is False
    assert failure["portfolio_replay_performed"] is False
    assert "credential" not in json.dumps(failure)
    view = analysis.read_job_analysis(service, checked, target, secret=SECRET)
    assert view["state"] == "FAILED" and view["metrics"] is None
    sealed["metrics"] = 0
    path.write_text(json.dumps(sealed))
    tampered = analysis.read_job_analysis(service, checked, target, secret=SECRET)
    assert tampered["state"] == "INCOMPLETE_REQUIRES_RECONCILIATION"
    assert tampered["metrics"] is None
    assert service.result(identity, secret=SECRET)["result"] == checked["result"]


def test_no_analysis_configuration_keeps_original_worker_terminal(general_case, monkeypatch):
    from qtrade.research import general_research_analysis as analysis

    def forbidden(*args, **kwargs):
        pytest.fail("unconfigured worker must not enter analysis")

    monkeypatch.setattr(analysis, "analyze_claimed_job", forbidden)
    submit(general_case)
    value = jobs.worker_once(general_case[0], secret=SECRET)
    assert value["state"] == "COMPLETE"
    assert not any(key.startswith("analysis_") for key in value["status"])
    assert not (general_case[0].spool / value["job_id"] / "analysis-failure.json").exists()


@pytest.mark.parametrize("where", ["source", "data", "queue", "output", "model", "static"])
def test_analysis_root_cannot_overlap_protected_storage_before_claim(
    general_case, monkeypatch, tmp_path, where,
):
    service = general_case[0]
    model, static = tmp_path / "external-model", tmp_path / "static"
    model.mkdir()
    service.frozen_models["external"] = {"root": str(model)}
    roots = {"source": Path(jobs.__file__).resolve().parents[3],
             "data": Path(service.datasets["pool"]["root"]), "queue": service.spool,
             "output": service.output, "model": model, "static": static}
    target = roots[where] / "analysis"
    monkeypatch.setenv(jobs.ANALYSIS_ROOT_ENV, str(target))
    with pytest.raises(ValueError, match="DISJOINT|RETAINED"):
        jobs.configured_analysis_root(service, protected_roots=(static,))
    assert not target.exists()
    if where != "static":
        with pytest.raises(ValueError, match="DISJOINT|RETAINED"):
            jobs.worker_once(service, secret=SECRET)
    assert not service.spool.exists()


def test_relative_analysis_root_rejected_before_claim(general_case, monkeypatch):
    monkeypatch.setenv(jobs.ANALYSIS_ROOT_ENV, "relative-analysis")
    with pytest.raises(ValueError, match="ABSOLUTE_PRIVATE_PATH"):
        jobs.worker_once(general_case[0], secret=SECRET)
    assert not general_case[0].spool.exists()


def test_source_change_during_analysis_is_not_a_successful_analysis(
    general_case, monkeypatch, tmp_path,
):
    from qtrade.research import general_research_analysis as analysis

    service = native_analysis_case(general_case)
    submit(general_case)
    monkeypatch.setenv(jobs.ANALYSIS_ROOT_ENV, str(tmp_path / "analysis"))

    def changed(instance, identity, public, root, *, secret):
        monkeypatch.setattr(jobs, "runtime_source_sha256", lambda *args: "0" * 64)
        return {"state": "COMPLETE_RESEARCH_ANALYSIS", "job_id": identity,
                "source_run_id": public["run_id"], "profile_sha256": service.profile_sha256}

    monkeypatch.setattr(analysis, "analyze_claimed_job", changed)
    terminal = jobs.worker_once(service, secret=SECRET)
    assert terminal["state"] == "COMPLETE" and terminal["status"]["analysis_state"] == "FAILED"
    assert terminal["status"]["analysis_error_code"] == "GENERAL_RESEARCH_SOURCE_CHANGED"
    with pytest.raises(ValueError, match="SOURCE_CHANGED"):
        service.source()


def test_analysis_dependency_closure_is_pinned_to_queue_runtime(monkeypatch):
    from qtrade.research import combinatorial_factor_analysis as factors

    root = Path(jobs.__file__).resolve().parents[3]
    sources = set(jobs.SOURCE_FILES) | set(jobs.algorithm().SOURCE_FILES)
    assert set(factors.SOURCE_FILES) <= sources
    for name in ("src/qtrade/research/general_research_analysis.py",
                 "src/qtrade/research/research_analysis.py",
                 "src/qtrade/research/combinatorial_diagnostics.py",
                 "src/qtrade/research/workflow_queue.py"):
        assert name in sources and (root / name).is_file()
    baseline = jobs.runtime_source_sha256()
    changed = root / "src/qtrade/research/general_research_analysis.py"
    monkeypatch.setattr(jobs, "file_hash", lambda path: "0" * 64 if path == changed
                        else file_hash(path))
    assert jobs.runtime_source_sha256() != baseline


def test_legacy_profiles_remain_read_only_and_can_never_claim_or_submit(general_case):
    _, profile, body, _, _ = general_case
    legacy = copy.deepcopy(profile)
    legacy["schema_version"] = jobs.PROFILE_SCHEMA
    legacy.pop("execution_backend")
    legacy["datasets"][0].pop("preparation_root")
    legacy["datasets"][0].pop("preparation_sha256")
    service = jobs.GeneralResearch(legacy)
    assert service.catalog()["submission_allowed"] is False
    assert service.catalog()["read_only"] is True
    assert service.jobs(secret=SECRET) == []
    for action in (lambda: service.submit(body, actor="unit-test", secret=SECRET),
                   lambda: jobs.worker_once(service, secret=SECRET)):
        with pytest.raises(ValueError, match="LEGACY_WRITE_PATH_RETIRED"):
            action()
    assert not service.spool.exists() and not service.output.exists()


def test_backend_registry_rejects_arbitrary_module_paths(general_case):
    _, profile, _, _, _ = general_case
    changed = copy.deepcopy(profile)
    changed["execution_backend"] = "os.system"
    with pytest.raises(ValueError, match="EXECUTION_BACKEND"):
        jobs.GeneralResearch(changed)


def test_native_requests_cannot_supply_preparation_paths_or_unavailable_feature_sets(
        general_case, monkeypatch):
    service, _, body, _, _ = general_case
    with pytest.raises(ValueError, match="SELECTION_FIELDS"):
        service.selection({**body["spec"], "preparation_root": "/arbitrary"})
    with pytest.raises(ValueError, match="FEATURE_SET_NOT_PREPARED"):
        service.selection({**body["spec"], "feature_set_id": "alpha158"})
    submit(general_case)
    request = service.request(body["job_id"], SECRET)
    assert request["execution_backend"] == jobs.NATIVE_BACKEND
    assert "preparation_root" not in request["spec"]
    assert request["selection"]["preparation_root"] == service.datasets["pool"]["preparation_root"]


def test_native_prepared_calendar_bounds_reject_unmaterialized_decisions(
        general_case, monkeypatch):
    service, _, body, _, _ = general_case
    monkeypatch.setattr(jobs.GeneralResearch, "preparation", lambda *args, **kwargs: {
        "feature_sets": {"legacy9": {}}, "scope": {"decision_sessions": ["2024-01-02"]}})
    with pytest.raises(ValueError, match="PREPARATION_SEGMENTS"):
        service.selection(body["spec"])


def test_native_queue_projection_keeps_recorder_and_feature_authority(general_case):
    service, _, _, _, adapter = general_case
    actual_execute = adapter.execute_job
    authority = {"execution_engine": "QLIB_TRAINER_R", "execution_backend": "qlib_core",
        "feature_set_id": "native9", "preparation_sha256": "3" * 64,
        "recorder_id": "4" * 32, "experiment_name": "qtrade-qlib-core",
        "task_sha256": "5" * 64, "research_authority": "NATIVE_RECORDER_ARTIFACTS",
        "native_records": ["task", "pred.pkl"]}

    def execute(**kwargs):
        value = {**actual_execute(**kwargs), **authority}
        (kwargs["output_root"] / "native.json").write_text(json.dumps(value))
        return value

    adapter.execute_job = execute
    submit(general_case)
    completed = jobs.worker_once(service, secret=SECRET)
    public = service.result(completed["job_id"], secret=SECRET)["result"]
    assert {key: public[key] for key in authority} == authority


def test_catalog_separates_actual_data_end_from_prepared_decision_end(general_case, monkeypatch):
    service, _, _, evidence, _ = general_case
    prepared = service.preparation("pool", verify_files=False)
    prepared["scope"]["decision_sessions"] = list(prepared["scope"]["decision_sessions"])
    evidence["sessions"].append("2026-11-02")
    monkeypatch.setattr(jobs.GeneralResearch, "preparation", lambda *args, **kwargs: prepared)
    data = service.catalog()["datasets"][0]
    assert data["data_end"] == "2026-11-02"
    assert data["prepared_decision_end"] == "2026-01-06"
    assert data["sessions"][-1] == "2026-01-06"
