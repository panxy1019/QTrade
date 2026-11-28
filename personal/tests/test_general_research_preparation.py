"""Profile-gate software fixtures; these do not certify actual4000 stock data."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from qtrade.research import general_research_jobs as jobs
from qtrade.research import general_research_preparation as preparation
from qtrade.research import research_dataset_acceptance as acceptance
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical, digest


def document(path: Path, value: dict[str, Any]) -> None:
    path.write_bytes(canonical(value))


def update_acceptance(case: dict[str, Any], **changes: Any) -> None:
    path = case["dataset_root"] / "quality-acceptance.json"
    value = {key: item for key, item in json.loads(path.read_bytes()).items()
             if key != "evidence_sha256"}
    value.update(changes)
    document(path, {**value, "evidence_sha256": digest(value)})
    case["acceptance_sha256"] = file_hash(path)


@pytest.fixture
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    root = tmp_path / "fixture-data-not-real4000"
    root.mkdir()
    sessions = ["2024-01-02", "2024-01-03", "2025-01-02", "2026-01-05"]
    body = {"schema_version": "qtrade.dynamic-pool.v1", "unit_test_only": True,
            "instruments": [f"sh.{600000 + i:06d}" for i in range(4000)],
            "sessions": sessions}
    contract = {**body, "dataset_id": digest(body)}
    document(root / "contract.json", contract)
    for name in ("master.json", "calendar.json", "universe.json", "payload.json"):
        document(root / name, {"software_fixture_only": True})
    pins = {path.name: {"bytes": path.stat().st_size, "sha256": file_hash(path)}
            for path in root.iterdir()}
    manifest = {"schema_version": "qtrade.dynamic-pool-manifest.v1",
                "dataset_id": contract["dataset_id"],
                "contract_sha256": file_hash(root / "contract.json"), "files": pins,
                "coverage": {"expected_instruments": 4000},
                "state": "PHYSICAL_COMPLETE_PENDING_INDEPENDENT_ACCEPTANCE"}
    document(root / "manifest.json", manifest)
    proof = {"schema_version": acceptance.SCHEMA, "software_fixture_only": True,
             "dataset_id": contract["dataset_id"], "contract_sha256": manifest["contract_sha256"],
             "manifest_sha256": file_hash(root / "manifest.json"), "state": "PASSED",
             "formal_experiments_allowed": True, "instrument_count": 4000,
             "actual_covered_instruments": 4000, "first_session": sessions[0],
             "last_session": sessions[-1], "rows_checked": 4000 * len(sessions),
             "bytes_verified": sum(pin["bytes"] for pin in pins.values()),
             "daily_counts": [{"date": day} for day in sessions],
             "verifier_source_sha256": file_hash(Path(acceptance.__file__)),
             "historical_pit_certified": False, "live_trading_enabled": False,
             "account_action": False}
    document(root / "quality-acceptance.json", {**proof, "evidence_sha256": digest(proof)})
    prepared = tmp_path / "software-preparation"
    prepared.mkdir()
    from qtrade.research.qlib_core.contract import SCHEMA, source_pins

    # Artifact-only preparation contract; no numerical inputs or native claims.
    prepared_body = {"schema_version": SCHEMA, "state": "PREPARED_RESEARCH_ONLY",
        "software_fixture_only": True, "dataset_root": str(root.resolve()),
        "dataset": {"dataset_id": contract["dataset_id"],
                    "contract_sha256": file_hash(root / "contract.json"),
                    "manifest_sha256": file_hash(root / "manifest.json"),
                    "acceptance_sha256": file_hash(root / "quality-acceptance.json")},
        "scope": {"id": "full", "instruments": body["instruments"]},
        "sources": source_pins(), "files": {}, "live_trading_enabled": False,
        "paper_admission": False}
    document(prepared / "preparation.json", {**prepared_body,
             "preparation_id": digest(prepared_body)})
    return {"preparation_root": prepared,
            "preparation_sha256": file_hash(prepared / "preparation.json"),
            "dataset_root": root, "dataset_alias": "accepted-pool", "dataset_label": "fixture only",
            "manifest_sha256": file_hash(root / "manifest.json"),
            "dataset_contract_sha256": file_hash(root / "contract.json"),
            "acceptance_sha256": file_hash(root / "quality-acceptance.json"),
            "source_revision": "a" * 40, "worker_python": Path(sys.executable).resolve(),
            "spool_root": tmp_path / "new-spool", "output_root": tmp_path / "new-output",
            "profile_path": tmp_path / "new-profile.json",
            "receipt_path": tmp_path / "receipt.json"}


def tree(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): file_hash(path) for path in root.rglob("*")
            if path.is_file()}


def no_documents(case: dict[str, Any]) -> None:
    assert not case["profile_path"].exists() and not case["receipt_path"].exists()
    assert not case["spool_root"].exists() and not case["output_root"].exists()


def test_accepted_profile_uses_real_readers_and_never_starts_or_mutates(
        case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    before = tree(case["dataset_root"])

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("submission/execution is outside profile preparation")

    monkeypatch.setattr(jobs.GeneralResearch, "submit", forbidden)
    monkeypatch.setattr(jobs, "worker_once", forbidden)
    monkeypatch.setattr(jobs.algorithm(jobs.NATIVE_BACKEND), "execute_job", forbidden)
    report = preparation.prepare_general_research(**case)
    profile = json.loads(case["profile_path"].read_bytes())
    receipt = json.loads(case["receipt_path"].read_bytes())
    service = jobs.load_profile(case["profile_path"])
    assert report["state"] == "PREPARED_ACCEPTED4000_PROFILE"
    assert receipt == report
    assert profile["datasets"][0]["wiring_only"] is False and profile["frozen_models"] == []
    assert receipt["profile_sha256"] == service.profile_sha256 == digest(profile)
    assert receipt["profile_file_sha256"] == file_hash(case["profile_path"])
    assert receipt["runtime_source_sha256"] == jobs.runtime_source_sha256(jobs.NATIVE_BACKEND)
    assert receipt["coverage"]["actual_covered_instruments"] == 4000
    assert receipt["coverage"]["rows_independently_checked"] == 16000
    assert receipt["coverage"]["verification_mode"] == "FULL_FILE_BYTES"
    assert receipt["service_started"] is receipt["worker_started"] is False
    assert receipt["tasks_submitted"] is receipt["credentials_read"] is False
    assert tree(case["dataset_root"]) == before
    assert not case["spool_root"].exists() and not case["output_root"].exists()


@pytest.mark.parametrize("field", ["manifest_sha256", "dataset_contract_sha256",
                                   "acceptance_sha256"])
def test_each_physical_pin_is_required_before_any_write(case: dict[str, Any], field: str) -> None:
    case[field] = "0" * 64
    with pytest.raises(ValueError):
        preparation.prepare_general_research(**case)
    no_documents(case)


@pytest.mark.parametrize("changes", [
    {"state": "WIRING_ONLY", "formal_experiments_allowed": False},
    {"state": "BLOCKED", "formal_experiments_allowed": False},
    {"formal_experiments_allowed": False},
    {"actual_covered_instruments": 3999}, {"instrument_count": 3999},
    {"rows_checked": 15999}, {"last_session": "2026-01-06"}, {"daily_counts": []},
])
def test_unaccepted_or_incomplete_data_never_gets_placeholder_profile(
        case: dict[str, Any], changes: dict[str, Any]) -> None:
    update_acceptance(case, **changes)
    with pytest.raises(ValueError):
        preparation.prepare_general_research(**case)
    no_documents(case)


def test_ten_instruments_cannot_be_presented_as_accepted4000(case: dict[str, Any]) -> None:
    root = case["dataset_root"]
    contract = json.loads((root / "contract.json").read_bytes())
    body = {key: value for key, value in contract.items() if key != "dataset_id"}
    body["instruments"] = body["instruments"][:10]
    document(root / "contract.json", {**body, "dataset_id": digest(body)})
    manifest = json.loads((root / "manifest.json").read_bytes())
    manifest.update(dataset_id=digest(body), contract_sha256=file_hash(root / "contract.json"))
    manifest["files"]["contract.json"] = {"bytes": (root / "contract.json").stat().st_size,
                                           "sha256": file_hash(root / "contract.json")}
    document(root / "manifest.json", manifest)
    case.update(manifest_sha256=file_hash(root / "manifest.json"),
                dataset_contract_sha256=file_hash(root / "contract.json"))
    update_acceptance(case, dataset_id=digest(body),
                      contract_sha256=case["dataset_contract_sha256"],
                      manifest_sha256=case["manifest_sha256"], instrument_count=10,
                      actual_covered_instruments=10, rows_checked=40)
    with pytest.raises(ValueError, match="MINIMUM_4000"):
        preparation.prepare_general_research(**case)
    no_documents(case)


def test_full_file_read_rejects_corrupt_payload(case: dict[str, Any]) -> None:
    (case["dataset_root"] / "payload.json").write_text("changed fixture bytes")
    with pytest.raises(ValueError, match="PHYSICAL_FILE_MISMATCH"):
        preparation.prepare_general_research(**case)
    no_documents(case)


@pytest.mark.parametrize("where", ["source", "data", "archive", "model"])
def test_retained_roots_refused_before_creation(case: dict[str, Any], tmp_path: Path,
                                               where: str) -> None:
    old = tmp_path / "retained"
    old.mkdir()
    if where == "source":
        (old / "pyproject.toml").touch()
        (old / "src/qtrade").mkdir(parents=True)
    elif where == "data":
        (old / "contract.json").touch()
        (old / "daily").mkdir()
    elif where == "archive":
        (old / "attempt.json").touch()
        (old / "spec.json").touch()
    else:
        (old / "frozen.json").touch()
    before = tree(old)
    case["profile_path"] = old / "must-not-create.json"
    with pytest.raises(ValueError, match="RETAINED_INPUT_ROOT"):
        preparation.prepare_general_research(**case)
    assert tree(old) == before
    no_documents(case)


def test_existing_profile_and_overlapping_destinations_are_not_reused(
        case: dict[str, Any]) -> None:
    old = b"existing fixture profile must survive"
    case["profile_path"].write_bytes(old)
    with pytest.raises(ValueError, match="NEW_PATHS_REQUIRED"):
        preparation.prepare_general_research(**case)
    assert case["profile_path"].read_bytes() == old and not case["receipt_path"].exists()
    case["profile_path"] = case["profile_path"].with_name("different-profile.json")
    case["output_root"] = case["spool_root"] / "nested-output"
    with pytest.raises(ValueError, match="DISJOINT_NEW_PATHS"):
        preparation.prepare_general_research(**case)
    no_documents(case)


@pytest.mark.parametrize("field,value", [
    ("source_revision", "a" * 39), ("manifest_sha256", "unpinned"),
    ("dataset_alias", "../unsafe"), ("dataset_label", ""), ("spool_root", Path("relative")),
])
def test_invalid_identity_and_path_boundaries(case: dict[str, Any], field: str, value: Any) -> None:
    case[field] = value
    with pytest.raises(ValueError):
        preparation.prepare_general_research(**case)
    no_documents(case)


def test_source_drift_refused_before_first_write(
        case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    original = preparation._sources
    calls = 0

    def changed(names: list[str]) -> dict[str, str]:
        nonlocal calls
        calls += 1
        result = original(names)
        if calls > 1:
            result[preparation.PREPARATION_SOURCES[0]] = "0" * 64
        return result

    monkeypatch.setattr(preparation, "_sources", changed)
    with pytest.raises(ValueError, match="SOURCE_CHANGED"):
        preparation.prepare_general_research(**case)
    no_documents(case)


def test_worker_file_drift_refused_before_first_write(
        case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    original = preparation.file_hash
    calls = 0

    def changed(path: Path) -> str:
        nonlocal calls
        if path == case["worker_python"]:
            calls += 1
            if calls > 1:
                return "0" * 64
        return original(path)

    monkeypatch.setattr(preparation, "file_hash", changed)
    with pytest.raises(ValueError, match="SOURCE_CHANGED"):
        preparation.prepare_general_research(**case)
    no_documents(case)


def test_quality_still_required_even_if_receipt_passes(
        case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    original = jobs.GeneralResearch.dataset

    def blocked(self: jobs.GeneralResearch, identity: str, *, verify_files: bool = True
                ) -> dict[str, Any]:
        data = original(self, identity, verify_files=verify_files)
        data["quality"]["large_run_allowed"] = False
        return data

    monkeypatch.setattr(jobs.GeneralResearch, "dataset", blocked)
    with pytest.raises(ValueError, match="FORMAL_ACCEPTANCE_REQUIRED"):
        preparation.prepare_general_research(**case)
    no_documents(case)


def test_metadata_drift_after_verification_refused_before_first_write(
        case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    original = jobs.GeneralResearch.dataset

    def changed(self: jobs.GeneralResearch, identity: str, *, verify_files: bool = True
                ) -> dict[str, Any]:
        data = original(self, identity, verify_files=verify_files)
        path = case["dataset_root"] / "quality-acceptance.json"
        path.write_bytes(path.read_bytes() + b"\n")
        return data

    monkeypatch.setattr(jobs.GeneralResearch, "dataset", changed)
    with pytest.raises(ValueError, match="DATA_METADATA_CHANGED|PREPARATION_DATA_BINDING"):
        preparation.prepare_general_research(**case)
    no_documents(case)


def test_live_flag_still_blocks_all_preparation(case: dict[str, Any],
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_DISABLED"):
        preparation.prepare_general_research(**case)
    no_documents(case)


def test_cli_needs_no_queue_secret_and_only_writes_two_documents(case: dict[str, Any]) -> None:
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "LIVE_TRADING_ENABLED": "false", "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root)))}
    environment.pop("QTRADE_GENERAL_RESEARCH_SECRET", None)
    command = [sys.executable, "-B", "-m", "scripts.prepare_general_research"]
    for key, value in case.items():
        command.extend(("--" + key.replace("_", "-"), str(value)))
    process = subprocess.run(command, cwd=root, env=environment, capture_output=True,
                             text=True, encoding="utf-8", check=True)
    result = json.loads(process.stdout)
    assert result["state"] == "PREPARED_ACCEPTED4000_PROFILE"
    assert result["profile_file_sha256"] == file_hash(case["profile_path"])
    assert result["coverage"]["instrument_count"] == 4000 and not result["worker_started"]
    assert not case["spool_root"].exists() and not case["output_root"].exists()


def test_subset200_preparation_cannot_be_advertised_as_full_formal_profile(case):
    path = case["preparation_root"] / "preparation.json"
    document_body = json.loads(path.read_bytes())
    document_body.pop("preparation_id")
    document_body["scope"]["id"] = "subset200"
    document_body["scope"]["instruments"] = document_body["scope"]["instruments"][:200]
    document(path, {**document_body, "preparation_id": digest(document_body)})
    case["preparation_sha256"] = file_hash(path)
    with pytest.raises(ValueError, match="FULL_PREPARATION_SCOPE_REQUIRED"):
        preparation.prepare_general_research(**case)
    no_documents(case)
