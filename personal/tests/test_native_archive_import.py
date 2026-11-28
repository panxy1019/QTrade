"""Import orchestration counterexamples; fixtures are not model/backtest evidence."""

# ruff: noqa: F811
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from test_general_research_jobs import SECRET, general_case  # noqa: F401

from qtrade.research import general_research_jobs as jobs
from qtrade.research import native_archive_import as imports
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow_queue import unseal

JOB = "8" * 32


@pytest.fixture
def case(general_case, tmp_path, monkeypatch):
    service, profile, body, _, adapter = general_case
    source = tmp_path / "offline-native"
    source.mkdir()
    spec, _ = service.selection(body["spec"])
    result = {
        "run_id": "qlib-core-" + "1" * 32,
        "state": "COMPLETE_WITH_REJECTIONS",
        "model_ref": "2" * 64,
        "elapsed_seconds": 321.25,
        "portfolio_runs": [],
        "prediction_rows": 3,
        "diagnostics": {},
    }
    model = source / "model"
    model.mkdir()
    jobs.write_once(model / "frozen.json", {"model_id": result["model_ref"], "identity": {}})
    jobs.write_once(source / "spec.json", spec)
    jobs.write_once(source / "result.json", result)
    jobs.write_once(
        source / "attempt.json",
        {
            "run_id": result["run_id"],
            "source_revision": profile["source_revision"],
            "sources": {"unit.py": "a" * 64},
            "started_at": "2026-01-01T00:00:00+00:00",
        },
    )
    original = {
        p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }

    def verify(root):
        assert {
            p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
        } == original
        return copy.deepcopy(result)

    adapter.verify_result = verify
    monkeypatch.setattr(
        imports.native,
        "verify_frozen",
        lambda root, identity, model_id: identity == {} and model_id == "2" * 64,
    )
    monkeypatch.setattr(imports.native, "source_hashes", lambda: {"unit.py": "a" * 64})
    adapter.execute_job = lambda **kw: pytest.fail("IMPORT_MUST_NOT_TRAIN_PREDICT_OR_REPLAY")
    return service, source, file_hash(source / "result.json"), original, adapter


def run(case, **changes):
    service, source, pin, _, _ = case
    args = dict(
        source=source, expected_result_sha256=pin, dataset_alias="pool", job_id=JOB, secret=SECRET
    )
    return imports.import_verified(service, **(args | changes))


def test_import_preserves_bytes_labels_actual_origin_and_cannot_be_claimed_again(case):
    service, source, _, original, _ = case
    result = run(case)
    assert result["state"] == "COMPLETE_WITH_REJECTIONS"
    origin = result["origin"]
    assert origin["kind"] == imports.ORIGIN
    assert origin["native_started_at"] == "2026-01-01T00:00:00+00:00"
    assert float(origin["native_elapsed_seconds"]) == 321.25
    assert result["submitted_at"] == origin["imported_at"]
    assert result["model_activation"] is result["paper_admission"] is False
    assert {
        p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob("*") if p.is_file()
    } == original
    assert jobs.worker_once(service, secret=SECRET) is None
    entry = unseal(
        json.loads((service.spool / "frozen-models" / ("2" * 64 + ".json")).read_text()), SECRET
    )
    assert Path(entry["root"]).is_relative_to(service.output)
    before = (service.spool / JOB / "request.json").read_bytes()
    with pytest.raises(ValueError, match="IMPORT_CREATE_ONLY"):
        run(case)
    assert before == (service.spool / JOB / "request.json").read_bytes()


@pytest.mark.parametrize("change", ["pin", "selection", "source", "native_failure"])
def test_failed_admission_does_not_publish_or_copy(case, monkeypatch, change):
    service, _, _, _, adapter = case
    kw = {}
    if change == "pin":
        kw["expected_result_sha256"] = "0" * 64
    elif change == "selection":
        selected = service.selection
        monkeypatch.setattr(
            service, "selection", lambda body: ({**selected(body)[0], "extra": 1}, None)
        )
    elif change == "source":
        monkeypatch.setattr(imports.native, "source_hashes", lambda: {"unit.py": "b" * 64})
    else:
        adapter.verify_result = lambda root: (_ for _ in ()).throw(ValueError("REJECTED_ARCHIVE"))
    with pytest.raises(ValueError):
        run(case, **kw)
    assert not service.spool.exists()
    assert not service.output.exists()


def test_bad_copy_is_retained_without_a_publishable_queue_request(case):
    service, source, _, _, adapter = case
    verify = adapter.verify_result

    def checked(root):
        if root != source:
            raise ValueError("COPY_BYTES_CHANGED")
        return verify(root)

    adapter.verify_result = checked
    with pytest.raises(ValueError, match="COPY_BYTES_CHANGED"):
        run(case)
    assert (service.output / JOB).is_dir()
    assert not (service.spool / JOB).exists()
    assert service.jobs(secret=SECRET) == []
