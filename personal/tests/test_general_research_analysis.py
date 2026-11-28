"""Queue/store software proofs; these fixtures do not certify native model execution."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtrade.research import general_research_analysis as store
from qtrade.research import general_research_jobs as jobs
from qtrade.research import research_analysis as analysis
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical, digest
from qtrade.research.workflow_queue import seal, unseal

SECRET = "unit-test-analysis-key-with-no-production-authority" * 2
JOB = "1" * 32
RUN = "combinatorial-" + "2" * 32


def inventory(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setattr(jobs, "runtime_source_sha256", lambda *args: "a" * 64)
    monkeypatch.setattr(jobs, "archive_contracts", lambda *args: {})
    data = tmp_path / "dataset"
    data.mkdir()
    profile = {"schema_version": jobs.PROFILE_SCHEMA, "source_revision": "a" * 40,
               "runtime_source_sha256": "a" * 64, "spool_root": str(tmp_path / "queue"),
               "output_root": str(tmp_path / "native"),
               "python": str(Path(sys.executable).resolve()),
               "datasets": [{"id": "pool", "label": "software fixture", "root": str(data),
                             "manifest_sha256": "b" * 64, "dataset_contract_sha256": "c" * 64,
                             "acceptance_sha256": "d" * 64, "wiring_only": True}],
               "frozen_models": []}
    service = jobs.GeneralResearch(profile)
    selected = {"dataset_id": "fixture-physical-dataset", "factor_ids": ["lowvol20"]}
    spec = {"dataset_id": "pool", "factor_ids": ["lowvol20"]}
    request = {"schema_version": jobs.JOB_SCHEMA, "job_id": JOB, "run_id": "general-" + JOB,
               "profile_sha256": service.profile_sha256, "catalog_sha256": "e" * 64,
               "submitted_at": "2026-10-30T00:00:00Z", "spec": spec, "selection": selected}
    queue = service.spool / JOB
    queue.mkdir(parents=True)
    jobs.write_once(queue / "request.json", seal(request, SECRET))
    jobs.write_once(queue / "claim.json", seal({"job_id": JOB,
        "request_sha256": digest(request), "state": store.CLAIMED,
        "claimed_at": "2026-10-30T00:01:00Z"}, SECRET))
    native = service.output / JOB
    native.mkdir(parents=True)
    verified = {"run_id": RUN, "state": "COMPLETE_RESEARCH_ONLY", "train_rows": 2,
                "prediction_rows": 3, "portfolio_runs": [], "wiring_only": True}
    jobs.write_once(native / "result.json", verified)
    jobs.write_once(native / "spec.json", selected)
    jobs.write_once(native / "attempt.json", {"source_revision": profile["source_revision"],
                                               "run_id": RUN})
    expected_native = inventory(native)
    calls = []

    def verify_result(root):
        calls.append(root)
        if inventory(root) != expected_native:
            raise ValueError("UNIT_NATIVE_PHYSICAL_BYTES_CHANGED")
        return copy.deepcopy(verified)

    def forbidden(*args, **kwargs):
        raise AssertionError("FIT_PREDICT_REPLAY_FORBIDDEN")

    monkeypatch.setattr(jobs, "algorithm", lambda *args: SimpleNamespace(
        verify_result=verify_result, execute_job=forbidden))
    public = {**verified, "comparison_contracts": {}}
    jobs.write_once(queue / "queue-result.json", public)
    analyzed = []

    def eligibility(root, output, *, dataset_root, require_source_reasons):
        assert root == native and dataset_root == data and require_source_reasons
        analyzed.append("eligibility")
        output.mkdir()
        value = {"run_id": RUN, "fit_rows": 2, "prediction_rows": 3,
                 "segments": {"train": {"fit_rows": 2, "actual_scored_rows": 3}},
                 "totals": {"fit_rows": 2, "actual_scored_rows": 3},
                 "daily": [{"session": "2024-01-02", "candidate": {"rows": None},
                            "fit_rows": 2, "actual_scored_rows": 3}]}
        jobs.write_once(output / "diagnostics.json", value)
        return value

    def factors(*, run_root, expected_result_sha256, expected_run_id, output_root):
        assert run_root == native and expected_run_id == RUN
        assert expected_result_sha256 == file_hash(native / "result.json")
        analyzed.append("factors")
        output_root.mkdir()
        value = {"source_run_id": RUN, "ordered_factor_ids": ["lowvol20"],
                 "factors": [{"alias": "lowvol20", "segments": {"train": {
                     "coverage": {"valid_pairs": 2}, "metrics": {"ic": {"mean": None}},
                     "groups": [], "annual_stability": []}}, "daily_metrics": []}],
                 "train_correlations": [{"left": "a", "right": "b", "pearson": None,
                                          "daily": [{"session": "2024-01-02"}]}],
                 "limitations": ["FIXTURE_NOT_REAL_FACTOR_EVIDENCE"]}
        jobs.write_once(output_root / "factor-analysis.json", value)
        return value

    monkeypatch.setattr(analysis, "_analyzers", lambda: (eligibility, factors))
    return SimpleNamespace(service=service, queue=queue, native=native,
                           root=tmp_path / "external-analysis", public=public,
                           calls=calls, analyzed=analyzed, request=request,
                           eligibility=eligibility, factors=factors, tmp_path=tmp_path)


def complete(case):
    jobs.write_once(case.queue / "terminal.json", seal({"job_id": JOB,
        "request_sha256": digest(case.request), "state": "COMPLETE",
        "result_sha256": digest(case.public), "algorithm_run_id": RUN,
        "completed_at": "2026-10-30T00:02:00Z"}, SECRET))
    return case.service.result(JOB, secret=SECRET)


def claim_analysis(case):
    return store.analyze_claimed_job(case.service, JOB, case.public, case.root, secret=SECRET)


def test_claimed_analysis_verifies_native_without_opening_public_terminal_gate(case):
    native, queue = inventory(case.native), inventory(case.queue)
    with pytest.raises(ValueError, match="RESULT_NOT_COMPLETE"):
        analysis.analyze_job(case.service, JOB, case.root / JOB, secret=SECRET)
    assert not case.root.exists()
    value = claim_analysis(case)
    assert value["state"] == store.COMPLETE and len(case.calls) == 2
    assert native == inventory(case.native) and queue == inventory(case.queue)
    assert case.analyzed == ["eligibility", "factors"]
    receipt = unseal(jobs.read_json(case.root / JOB / "receipt.json"), SECRET)
    assert receipt["native_queue_result_sha256"] == digest(case.public)
    assert receipt["profile_sha256"] == case.service.profile_sha256
    assert receipt["native_result_file_sha256"] == file_hash(case.native / "result.json")
    checked = complete(case)
    view = store.read_job_analysis(case.service, checked, case.root, secret=SECRET)
    assert view == value
    assert "daily_metrics" not in view["factor_summary"][0]
    assert "daily" not in view["train_correlations"][0]
    assert view["factor_summary"][0]["segments"]["train"]["metrics"]["ic"]["mean"] is None
    assert view["daily_eligibility"][0]["candidate"]["rows"] is None
    assert view["model_fit_performed"] is view["prediction_performed"] is False
    assert view["portfolio_replay_performed"] is False
    assert view["metrics"] is view["rank"] is None


def test_completed_entry_reuses_strict_gate_and_never_changes_native_or_queue(case):
    complete(case)
    native, queue = inventory(case.native), inventory(case.queue)
    value = store.analyze_completed_job(case.service, JOB, case.root, secret=SECRET)
    assert value["state"] == store.COMPLETE
    assert native == inventory(case.native) and queue == inventory(case.queue)
    assert len(case.calls) == 4  # initial checked result plus three strict completed checks


@pytest.mark.parametrize("mutation", ["request_hmac", "claim_hmac", "claim_request", "profile",
                                     "public", "queue_projection", "native", "terminal"])
def test_invalid_claim_native_or_queue_fails_before_any_analysis_write(case, mutation):
    if mutation in {"request_hmac", "claim_hmac"}:
        path = case.queue / ("request.json" if mutation == "request_hmac" else "claim.json")
        value = json.loads(path.read_bytes())
        value["queue_signature"] = "0" * 64
        path.write_bytes(canonical(value))
    elif mutation == "claim_request":
        path = case.queue / "claim.json"
        value = unseal(jobs.read_json(path), SECRET)
        path.write_bytes(canonical(seal({**value, "request_sha256": "0" * 64}, SECRET)))
    elif mutation == "profile":
        case.service.profile_sha256 = "0" * 64
    elif mutation == "public":
        case.public = {**case.public, "train_rows": 999}
    elif mutation == "queue_projection":
        case.public = {**case.public, "train_rows": 999}
        (case.queue / "queue-result.json").write_bytes(canonical(case.public))
    elif mutation == "native":
        (case.native / "unsealed-extra").touch()
    else:
        complete(case)
    with pytest.raises(ValueError):
        claim_analysis(case)
    assert not case.root.exists() and not case.analyzed


@pytest.mark.parametrize("where", ["native", "spool", "dataset", "source_marker",
                                   "data_marker", "native_marker", "model_marker", "static"])
def test_all_fixed_storage_guards_run_before_first_write(case, where):
    if where in {"native", "spool", "dataset"}:
        parent = {"native": case.service.output, "spool": case.service.spool,
                  "dataset": Path(case.service.datasets["pool"]["root"])}[where]
        target = parent / "no-write"
    else:
        parent = case.tmp_path / "retained"
        parent.mkdir()
        if where == "source_marker":
            (parent / "pyproject.toml").touch()
            (parent / "src/qtrade").mkdir(parents=True)
        elif where == "data_marker":
            (parent / "contract.json").touch()
            (parent / "daily").mkdir()
        elif where == "native_marker":
            (parent / "spec.json").touch()
            (parent / "attempt.json").touch()
        elif where == "model_marker":
            (parent / "frozen.json").touch()
        target = parent / "no-write"
    if where == "static":
        with pytest.raises(ValueError, match="DISJOINT_OUTPUT"):
            store.validate_analysis_root(case.service, target, protected_roots=(parent,))
    else:
        with pytest.raises(ValueError, match="DISJOINT_OUTPUT|RETAINED_INPUT_ROOT"):
            store.analyze_claimed_job(case.service, JOB, case.public, target, secret=SECRET)
    assert not target.exists() and not case.analyzed


def test_ordinary_failure_is_sealed_null_and_does_not_fail_native(case, monkeypatch):
    def fail(**kwargs):
        raise ValueError("UNIT_FACTOR_FAILED")

    monkeypatch.setattr(analysis, "_analyzers", lambda: (case.eligibility, fail))
    value = claim_analysis(case)
    assert value["state"] == "FAILED" and value["error_code"] == "UNIT_FACTOR_FAILED"
    assert value["metrics"] is value["eligibility_summary"] is value["analysis_id"] is None
    assert value["factor_summary"] == value["daily_eligibility"] == []
    assert (case.root / JOB / "eligibility/diagnostics.json").exists()
    receipt_path = case.root / JOB / "receipt.json"
    original_receipt = receipt_path.read_bytes()
    assert unseal(jobs.read_json(receipt_path), SECRET)["state"] == "FAILED"
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        claim_analysis(case)
    assert receipt_path.read_bytes() == original_receipt
    checked = complete(case)
    assert store.read_job_analysis(case.service, checked, case.root, secret=SECRET) == value


def test_whole_archive_change_during_analysis_is_rejected(case, monkeypatch):
    def mutate(**kwargs):
        value = case.factors(**kwargs)
        (case.native / "sqlite-wal-forbidden").write_bytes(b"test mutation")
        return value

    monkeypatch.setattr(analysis, "_analyzers", lambda: (case.eligibility, mutate))
    value = claim_analysis(case)
    assert value["state"] == "FAILED"
    assert value["error_code"] == "UNIT_NATIVE_PHYSICAL_BYTES_CHANGED"
    assert value["metrics"] is None


def test_missing_states_are_explicit_and_do_not_create_paths(case):
    checked = complete(case)
    view = store.read_job_analysis(case.service, checked, None, secret=SECRET)
    assert view["state"] == "NOT_CONFIGURED"
    view = store.read_job_analysis(case.service, checked, case.root, secret=SECRET)
    assert view["state"] == "NOT_AVAILABLE"
    assert not case.root.exists()
    (case.root / JOB).mkdir(parents=True)
    view = store.read_job_analysis(case.service, checked, case.root, secret=SECRET)
    assert view["state"] == "INCOMPLETE_REQUIRES_RECONCILIATION"
    assert view["factor_summary"] == [] and view["eligibility_summary"] is None
    with pytest.raises(ValueError, match="INCOMPLETE_EXISTING_ATTEMPT"):
        store.verified_analysis_reference(case.service, checked, case.root, secret=SECRET)


@pytest.mark.parametrize("mutation", ["hmac", "eligibility", "extra_file", "empty_directory",
                                     "native_binding", "profile", "queue"])
def test_read_rejects_hmac_physical_or_native_binding_changes(case, mutation):
    claim_analysis(case)
    checked = complete(case)
    output = case.root / JOB
    if mutation == "hmac":
        path = output / "receipt.json"
        value = jobs.read_json(path)
        path.write_bytes(canonical({**value, "queue_signature": "0" * 64}))
    elif mutation == "eligibility":
        with (output / "eligibility/diagnostics.json").open("ab") as handle:
            handle.write(b" ")
    elif mutation == "extra_file":
        (output / "unexpected").touch()
    elif mutation == "empty_directory":
        (output / "unexpected").mkdir()
    elif mutation == "native_binding":
        (case.native / "result.json").write_bytes(b"changed native result")
    elif mutation == "profile":
        checked["profile_sha256"] = "f" * 64
    else:
        (case.queue / "queue-result.json").write_bytes(canonical({**case.public, "train_rows": 99}))
    view = store.read_job_analysis(case.service, checked, case.root, secret=SECRET)
    assert view["state"] == "INCOMPLETE_REQUIRES_RECONCILIATION"
    assert view["factor_summary"] == [] and view["metrics"] is None


def test_verified_reference_reuses_exact_seal_and_report_without_reanalysis(case):
    value = claim_analysis(case)
    checked = complete(case)
    reference = store.verified_analysis_reference(case.service, checked, case.root, secret=SECRET)
    assert reference["state"] == store.COMPLETE and reference["analysis_id"] == value["analysis_id"]
    assert file_hash(Path(reference["receipt_path"])) == reference["receipt_sha256"]
    assert file_hash(Path(reference["analysis_path"])) == reference["analysis_file_sha256"]
    assert "factors/factor-analysis.json" in reference["reports"]
    assert case.analyzed == ["eligibility", "factors"]


@pytest.mark.parametrize("valid", [True, False])
def test_worker_io_fallback_is_hmac_and_native_bound(case, valid):
    checked = complete(case)
    binding = store._binding(case.service, JOB, case.public, secret=SECRET)
    fallback = {**binding, "state": "FAILED", "metrics": None, "error_code": "UNIT_STORE_IO",
                "rank": None, "model_fit_performed": False, "prediction_performed": False,
                "portfolio_replay_performed": False}
    value = seal(fallback, SECRET)
    if not valid:
        value["queue_signature"] = "0" * 64
    jobs.write_once(case.queue / "analysis-failure.json", value)
    view = store.read_job_analysis(case.service, checked, case.root, secret=SECRET)
    assert view["state"] == ("FAILED" if valid else "INCOMPLETE_REQUIRES_RECONCILIATION")
    assert view["metrics"] is None and view["factor_summary"] == []


def test_native_empty_directory_added_by_analyzer_is_detected(case, monkeypatch):
    def mutate(**kwargs):
        value = case.factors(**kwargs)
        (case.native / "new-empty-directory").mkdir()
        return value

    monkeypatch.setattr(analysis, "_analyzers", lambda: (case.eligibility, mutate))
    value = claim_analysis(case)
    assert value["state"] == "FAILED" and value["error_code"] == "RESEARCH_ANALYSIS_INPUT_CHANGED"


def test_signed_request_still_must_match_actual_archive_selection(case):
    request = {**case.request, "selection": {"dataset_id": "another-physical-dataset"}}
    (case.queue / "request.json").write_bytes(canonical(seal(request, SECRET)))
    claim = unseal(jobs.read_json(case.queue / "claim.json"), SECRET)
    (case.queue / "claim.json").write_bytes(canonical(seal(
        {**claim, "request_sha256": digest(request)}, SECRET)))
    with pytest.raises(ValueError, match="NATIVE_SELECTION_CHANGED"):
        claim_analysis(case)
    assert not case.root.exists() and not case.analyzed


def test_seal_io_failure_retains_partial_output_without_native_mutation(case, monkeypatch):
    original = jobs.write_once
    before_native, before_queue = inventory(case.native), inventory(case.queue)

    def fail_receipt(path, value):
        if path.name == "receipt.json":
            raise OSError("unit test io failure")
        return original(path, value)

    monkeypatch.setattr(jobs, "write_once", fail_receipt)
    with pytest.raises(OSError, match="unit test io failure"):
        claim_analysis(case)
    assert inventory(case.native) == before_native and inventory(case.queue) == before_queue
    checked = complete(case)
    view = store.read_job_analysis(case.service, checked, case.root, secret=SECRET)
    assert view["state"] == "INCOMPLETE_REQUIRES_RECONCILIATION"
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW|ALREADY_TERMINAL"):
        store.analyze_completed_job(case.service, JOB, case.root, secret=SECRET)


def test_terminal_analysis_io_failure_without_store_is_incomplete(case):
    checked = complete(case)
    checked["status"]["analysis_state"] = "INCOMPLETE_REQUIRES_RECONCILIATION"
    view = store.read_job_analysis(case.service, checked, case.root, secret=SECRET)
    assert view["state"] == "INCOMPLETE_REQUIRES_RECONCILIATION"
    assert view["metrics"] is None and view["factor_summary"] == []
    assert not case.root.exists()


def test_post_hook_sealed_failure_takes_priority_over_complete_store(case):
    claim_analysis(case)
    checked = complete(case)
    binding = store._binding(case.service, JOB, case.public, secret=SECRET)
    failure = {**binding, "state": "FAILED", "metrics": None, "rank": None,
               "error_code": "GENERAL_RESEARCH_SOURCE_CHANGED", "model_fit_performed": False,
               "prediction_performed": False, "portfolio_replay_performed": False}
    path = case.queue / "analysis-failure.json"
    jobs.write_once(path, seal(failure, SECRET))
    checked["status"].update(analysis_state="FAILED", analysis_failure_sha256=file_hash(path))
    view = store.read_job_analysis(case.service, checked, case.root, secret=SECRET)
    assert view["state"] == "FAILED" and view["error_code"] == "GENERAL_RESEARCH_SOURCE_CHANGED"
    assert view["factor_summary"] == [] and view["analysis_id"] is None


def test_native_claimed_analysis_dispatch_never_enters_legacy_archive_analyzer(case, monkeypatch):
    from qtrade.research.qlib_core import analysis as native

    case.service.execution_backend = jobs.NATIVE_BACKEND
    calls = []

    def analyzer(service, identity, checked, output, *, recheck):
        calls.append(identity)
        assert service is case.service and checked["result"] == case.public
        assert recheck()["result"] == case.public
        # The software fixture's report path is produced by the existing pure
        # test analyzers; production dispatch itself only enters native code.
        return analysis._analyze_verified_job(service, identity, checked, output, recheck=recheck)

    monkeypatch.setattr(native, "analyze_verified_job", analyzer)
    value = store.analyze_claimed_job(case.service, JOB, case.public, case.root, secret=SECRET)
    assert calls == [JOB] and value["state"] == store.COMPLETE
