"""Read-path source compatibility and physical copies; no real preparation claim."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import contract, data
from qtrade.research.qlib_core import prepared_reuse as reuse
from qtrade.research.workflow import digest


@pytest.fixture
def frozen_source(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    # Read an immutable repository object, never change the working tree. This
    # controlled fixture is source-audit evidence, not remote preparation proof.
    child = subprocess.run(
        ["git", "show", "c430ed9:" + reuse.DATA_SOURCE],
        cwd=repository,
        capture_output=True,
        check=False,
    )
    if child.returncode:
        pytest.skip("The immutable c430ed9 source object is required for this source-audit fixture")
    root = tmp_path / "frozen-source"
    for name in contract.source_pins():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name == reuse.DATA_SOURCE:
            target.write_bytes(child.stdout)
        else:
            shutil.copyfile(repository / name, target)
    pins = {name: file_hash(root / name) for name in contract.source_pins()}
    return root, pins


def test_release_audit_permits_only_the_exact_reviewed_load_function(frozen_source):
    root, pins = frozen_source
    result = reuse.audit_release(root, pins)
    assert result["changed_source_files"] == [reuse.DATA_SOURCE]
    assert result["data_transition"]["preparation_helpers_segments_verifier_unchanged"] is True
    name = next(name for name in pins if name != reuse.DATA_SOURCE)
    (root / name).write_bytes((root / name).read_bytes() + b"\n# changed frozen source\n")
    with pytest.raises(ValueError, match="OLD_FROZEN_SOURCE_CHANGED"):
        reuse.audit_release(root, pins)


def test_ast_audit_rejects_preparation_and_new_load_logic_changes(frozen_source):
    root, _ = frozen_source
    old = (root / reuse.DATA_SOURCE).read_bytes()
    new = Path(data.__file__).read_bytes()
    with pytest.raises(ValueError, match="PREPARATION_CODE_CHANGED"):
        reuse.audit_data_transition(
            old, new.replace(b'"subset200", "full"', b'"subset201", "full"')
        )
    with pytest.raises(ValueError, match="UNREVIEWED_LOAD_TRANSITION"):
        reuse.audit_data_transition(
            old, new.replace(b"feature_values_path = None", b"feature_values_path = 'fake'")
        )
    oldtree = ast.parse("def helper(): pass")
    newtree = ast.parse("def helper(): pass")
    if hasattr(newtree.body[0], "type_params"):
        del newtree.body[0].type_params
    assert reuse._ast_hash(oldtree) == reuse._ast_hash(newtree)


def test_source_closure_changes_are_not_silently_rebased(frozen_source, monkeypatch):
    root, pins = frozen_source
    current = contract.source_pins()
    monkeypatch.setattr(contract, "source_pins", lambda: {**current, "unexpected.py": "a" * 64})
    with pytest.raises(ValueError, match="SOURCE_CLOSURE_CHANGED"):
        reuse.audit_release(root, pins)
    changed = {**current, "src/qtrade/research/qlib_core/features.py": "a" * 64}
    monkeypatch.setattr(contract, "source_pins", lambda: changed)
    with pytest.raises(ValueError, match="NON_READ_PATH_SOURCE_CHANGED"):
        reuse.audit_release(root, pins)


@pytest.fixture
def preparation(tmp_path, frozen_source, monkeypatch):
    source_root, sources = frozen_source
    accepted = tmp_path / "accepted"
    accepted.mkdir()
    for name in ("contract.json", "manifest.json", "quality-acceptance.json"):
        contract.write_once(accepted / name, {"dataset_id": "software-fixture"})
    root = tmp_path / "original-preparation"
    root.mkdir()
    for name in (
        "quotes.parquet",
        "features/native9.parquet",
        "features/alpha158.parquet",
        "inputs/provider/calendars/day.txt",
        "inputs/eligibility-labels.parquet",
        "inputs/execution-status.parquet",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("ORIGINAL_NON_MARKET_FIXTURE_" + name).encode())
    body = {
        "schema_version": contract.SCHEMA,
        "state": "PREPARED_RESEARCH_ONLY",
        "prepared_at": "2026-11-03T12:00:00+00:00",
        "dataset": data._data_pins(accepted),
        "dataset_root": str(accepted),
        "scope": {"id": "full"},
        "segments": {"train": ["2024-01-02", "2024-12-31"]},
        "source_revision": "0" * 40,
        "sources": sources,
        "runtime": {"python": "3.11-fixture", "qlib": "0.9.7"},
        "feature_sets": {"native9": {"fixture": True}, "alpha158": {"fixture": True}},
        "live_trading_enabled": False,
        "paper_admission": False,
        "files": contract.inventory(root),
    }
    receipt = {**body, "preparation_id": digest(body)}
    contract.write_once(root / "preparation.json", receipt)
    calls = []

    def verifier(folder, pin, code):
        # Isolated old-process behavior is covered separately. This fixture uses
        # an explicit stub to avoid pretending it ran the real frozen process.
        assert folder == root and code == source_root
        assert file_hash(root / "preparation.json") == pin
        assert contract.inventory(root, excluded=("preparation.json",)) == receipt["files"]
        calls.append((folder, pin, code))
        return {
            "state": "SOFTWARE_STUB_NOT_REAL_REMOTE_VERIFICATION",
            "preparation_id": receipt["preparation_id"],
            "file_count": len(receipt["files"]),
        }

    monkeypatch.setattr(reuse, "verify_old_preparation", verifier)
    args = {
        "source_preparation": root,
        "source_preparation_sha256": file_hash(root / "preparation.json"),
        "old_source_root": source_root,
        "output": tmp_path / "new-preparation",
        "source_revision": "1" * 40,
    }
    return args, receipt, calls


def test_copy_reuses_all_bytes_independently_and_original_verifier_accepts_new_receipt(preparation):
    args, old, calls = preparation
    before = contract.inventory(args["source_preparation"])
    result = reuse.reuse_preparation(**args)
    assert len(calls) == 1
    assert result["preparation_id"] != old["preparation_id"]
    assert contract.inventory(args["source_preparation"]) == before
    for name in old["files"]:
        original, copied = args["source_preparation"] / name, args["output"] / name
        assert copied.read_bytes() == original.read_bytes()
        assert not os.path.samefile(original, copied)
        assert copied.stat().st_nlink == original.stat().st_nlink == 1
    assert (args["output"] / reuse.PROVENANCE / "original-preparation.json").read_bytes() == (
        args["source_preparation"] / "preparation.json"
    ).read_bytes()
    for name in ("dataset", "dataset_root", "segments", "feature_sets", "runtime"):
        assert result[name] == old[name]
    assert result["preparation_reuse"]["action"] == "PHYSICAL_BYTES_REUSED_NO_FEATURE_ENGINE_NO_FIT"
    assert data.verify_preparation(args["output"]) == result
    with pytest.raises(ValueError, match="CREATE_ONLY_OUTPUT"):
        reuse.reuse_preparation(**args)


@pytest.mark.parametrize(
    "change,code",
    [
        ("pin", "ORIGINAL_RECEIPT_PIN"),
        ("file", "ARTIFACT_HARDLINK"),
        ("missing", "ORIGINAL_PHYSICAL_FILES"),
    ],
)
def test_original_pin_link_and_missing_files_fail_closed(preparation, tmp_path, change, code):
    args, _, _ = preparation
    if change == "pin":
        args["source_preparation_sha256"] = "a" * 64
    elif change == "file":
        os.link(args["source_preparation"] / "quotes.parquet", tmp_path / "outside-hardlink")
    else:
        (args["source_preparation"] / "quotes.parquet").unlink()
    with pytest.raises((ValueError, AssertionError), match=code if change != "missing" else None):
        reuse.reuse_preparation(**args)
    assert not args["output"].exists()


def test_verifier_is_separate_old_source_process_and_preserves_dependency_overlay(
    tmp_path, monkeypatch
):
    old = tmp_path / "old"
    current = Path(data.__file__).resolve().parents[4]
    overlay = tmp_path / "dependency-overlay"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(current / "src"), str(overlay)]))
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {"state": "ORIGINAL_VERIFIER_PHYSICAL_PASSED", "preparation_id": "test"}
            ),
        )

    monkeypatch.setattr(subprocess, "run", run)
    assert (
        reuse.verify_old_preparation(tmp_path / "prep", "a" * 64, old)["preparation_id"] == "test"
    )
    command, kwargs = calls[0]
    assert command[1:4] == ["-B", "-P", "-c"]
    assert "verify_preparation" in command[4] and "verify_files=True" in command[4]
    assert "data.__file__" in command[4]
    assert kwargs["env"]["PYTHONPATH"].split(os.pathsep) == [
        str(old / "src"),
        str(old),
        str(overlay),
    ]
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout="", stderr="frozen verifier rejected"
        ),
    )
    with pytest.raises(ValueError, match="ORIGINAL_VERIFIER_FAILED"):
        reuse.verify_old_preparation(tmp_path / "prep", "a" * 64, old)
