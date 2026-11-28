"""Explicit preparation byte reuse across one audited read-path-only release.

The original verifier and receipt remain unchanged. This tool first invokes the
original verifier under its explicitly supplied frozen source, proves the exact
reviewed load_bundle AST transition and unchanged preparation source closure,
then copies every original artifact into a NEW directory. No feature engine,
normalizer, fit, prediction, strategy, queue or account operation is invoked.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

from . import contract, data

SCHEMA = "qtrade.qlib-core-preparation-byte-reuse.v1"
SOURCE_FILES = ("src/qtrade/research/qlib_core/prepared_reuse.py",)
DATA_SOURCE = "src/qtrade/research/qlib_core/data.py"
OLD_LOAD_AST = "f002140667628fe700501f2ebfb58fce12d1d299ba964cdb967bd203b04d9dfb"
NEW_LOAD_AST = "5687106517ddad83a30b02042c35289ffe8188159c17bf4d7a0a26a9c8785dc3"
UNCHANGED_MODULE_AST = "1ddef19065490e931255a0b6205353e0250c1bbf9e9c40578714004da8747a24"
PROVENANCE = "reuse-provenance"


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("QLIB_CORE_PREPARED_REUSE_" + code)


def _ast_hash(node: ast.AST) -> str:
    def portable(value: Any) -> Any:
        if isinstance(value, ast.AST):
            # Py3.12+ adds empty type_params even when parsing feature_version
            # 3.11. Exclude only that empty additive field; no string rewriting.
            return {
                "node": type(value).__name__,
                "fields": {
                    key: portable(item)
                    for key, item in ast.iter_fields(value)
                    if not (key == "type_params" and item == [])
                },
            }
        if isinstance(value, list):
            return [portable(item) for item in value]
        if value is Ellipsis:
            return {"constant": "Ellipsis"}
        if isinstance(value, bytes):
            return {"bytes_constant_hex": value.hex()}
        return value

    return digest(portable(node))


def audit_data_transition(old: bytes, new: bytes) -> dict[str, Any]:
    hashes = {}
    for label, payload, expected in (("old", old, OLD_LOAD_AST), ("new", new, NEW_LOAD_AST)):
        tree = ast.parse(payload, feature_version=(3, 11))
        loads = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "load_bundle"
        ]
        require(len(loads) == 1, "SINGLE_LOAD_FUNCTION")
        load = loads[0]
        remaining = ast.Module(
            body=[node for node in tree.body if node is not load], type_ignores=[]
        )
        hashes[label] = {
            "load_bundle_ast_sha256": _ast_hash(load),
            "remaining_module_ast_sha256": _ast_hash(remaining),
        }
        require(hashes[label]["load_bundle_ast_sha256"] == expected, "UNREVIEWED_LOAD_TRANSITION")
        require(
            hashes[label]["remaining_module_ast_sha256"] == UNCHANGED_MODULE_AST,
            "PREPARATION_CODE_CHANGED",
        )
    return {
        "state": "EXACT_REVIEWED_READ_PATH_TRANSITION",
        "hashes": hashes,
        "only_changed_function": "load_bundle",
        "preparation_helpers_segments_verifier_unchanged": True,
    }


def audit_release(old_source: Path, expected: dict[str, str]) -> dict[str, Any]:
    """Verify the entire recorded preparation closure, not the model runtime map."""
    old_source = contract.plain_path(old_source)
    current_root = Path(__file__).resolve().parents[4]
    current = contract.source_pins()
    require(set(current) == set(expected) and DATA_SOURCE in current, "SOURCE_CLOSURE_CHANGED")
    actual_old = {}
    for name in expected:
        path = Path(name)
        require(
            not path.is_absolute() and ".." not in path.parts and path.suffix in {".py", ".json"},
            "SOURCE_PATH",
        )
        actual_old[name] = file_hash(contract.plain_path(old_source / name))
    require(actual_old == expected, "OLD_FROZEN_SOURCE_CHANGED")
    differences = sorted(name for name in current if current[name] != expected[name])
    require(differences == [DATA_SOURCE], "NON_READ_PATH_SOURCE_CHANGED")
    transition = audit_data_transition(
        (old_source / DATA_SOURCE).read_bytes(), (current_root / DATA_SOURCE).read_bytes()
    )
    return {
        "schema_version": SCHEMA,
        "old_sources": actual_old,
        "new_sources": current,
        "changed_source_files": differences,
        "data_transition": transition,
        "unchanged_source_count": len(current) - 1,
    }


def verify_old_preparation(root: Path, pin: str, old_source: Path) -> dict[str, Any]:
    """Isolate source imports; do not monkeypatch the old or current verifier."""
    current_root = Path(__file__).resolve().parents[4]
    excluded = {str(current_root).casefold(), str(current_root / "src").casefold()}
    overlay = [
        part
        for part in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if part and str(Path(part).resolve()).casefold() not in excluded
    ]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(old_source / "src"), str(old_source), *overlay]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    code = """
import json, sys
from pathlib import Path
from qtrade.research.qlib_core import data
assert Path(data.__file__).resolve() == Path(sys.argv[3]) / 'src/qtrade/research/qlib_core/data.py'
value=data.verify_preparation(Path(sys.argv[1]), sys.argv[2], verify_files=True)
print(json.dumps({'state':'ORIGINAL_VERIFIER_PHYSICAL_PASSED',
    'preparation_id':value['preparation_id'], 'file_count':len(value['files']),
    'verifier_file':str(Path(data.__file__).resolve())}))
"""
    child = subprocess.run(
        [sys.executable, "-B", "-P", "-c", code, str(root), pin, str(old_source)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
    )
    require(child.returncode == 0, "ORIGINAL_VERIFIER_FAILED")
    require(len(child.stdout) <= 64 * 1024, "ORIGINAL_VERIFIER_OUTPUT")
    value = json.loads(child.stdout)
    require(value.get("state") == "ORIGINAL_VERIFIER_PHYSICAL_PASSED", "ORIGINAL_VERIFIER_RESULT")
    return value


def reuse_preparation(
    *,
    source_preparation: Path,
    source_preparation_sha256: str,
    old_source_root: Path,
    output: Path,
    source_revision: str,
) -> dict[str, Any]:
    data._disabled()
    require(re.fullmatch(r"[0-9a-f]{64}", source_preparation_sha256) is not None, "RECEIPT_PIN")
    require(re.fullmatch(r"[0-9a-f]{40}", source_revision) is not None, "SOURCE_REVISION")
    original = contract.plain_path(source_preparation)
    old_source_root = contract.plain_path(old_source_root)
    output = contract.plain_path(output, exists=False)
    require(not output.exists() and output.parent.is_dir(), "CREATE_ONLY_OUTPUT")
    receipt_path = original / "preparation.json"
    require(file_hash(receipt_path) == source_preparation_sha256, "ORIGINAL_RECEIPT_PIN")
    receipt_bytes = receipt_path.read_bytes()
    original_receipt = contract.read_json(receipt_path)
    require(
        original_receipt["scope"]["id"] == "full" and "preparation_reuse" not in original_receipt,
        "ORIGINAL_FULL_PREPARATION_ONLY",
    )
    require(
        not any(name.startswith(PROVENANCE + "/") for name in original_receipt["files"]),
        "RESERVED_PROVENANCE_PATH",
    )
    current_root = Path(__file__).resolve().parents[4]
    for other in (
        original,
        old_source_root,
        current_root,
        contract.plain_path(Path(original_receipt["dataset_root"])),
    ):
        require(
            not output.is_relative_to(other) and not other.is_relative_to(output), "DISJOINT_COPY"
        )
    audit = audit_release(old_source_root, original_receipt["sources"])
    verified = verify_old_preparation(original, source_preparation_sha256, old_source_root)
    require(
        verified["preparation_id"] == original_receipt["preparation_id"]
        and verified["file_count"] == len(original_receipt["files"]),
        "ORIGINAL_IDENTITY",
    )
    require(
        contract.inventory(original, excluded=("preparation.json",)) == original_receipt["files"],
        "ORIGINAL_PHYSICAL_FILES",
    )
    helper_pins = {name: file_hash(current_root / name) for name in SOURCE_FILES}
    output.mkdir()
    for name, pin in original_receipt["files"].items():
        # inventory above rejects source hardlinks and symlinks. New artifacts
        # are independent files even when copied on the same filesystem.
        source = contract.plain_path(original / name)
        target = output / name
        require(target.resolve().is_relative_to(output), "ARTIFACT_PATH")
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
        require(
            target.stat().st_nlink == 1
            and target.stat().st_size == pin["bytes"]
            and file_hash(target) == pin["sha256"],
            "COPY_BYTES_CHANGED",
        )
    provenance = output / PROVENANCE
    provenance.mkdir()
    with (provenance / "original-preparation.json").open("xb") as stream:
        stream.write(receipt_bytes)
    audit.update(
        audited_at=datetime.now(UTC).isoformat(),
        original_verifier=verified,
        original_preparation_sha256=source_preparation_sha256,
        original_preparation_id=original_receipt["preparation_id"],
        helper_sources=helper_pins,
        action="PHYSICAL_BYTES_REUSED_NO_FEATURE_ENGINE_NO_FIT",
        original_file_count=len(original_receipt["files"]),
        original_total_bytes=sum(value["bytes"] for value in original_receipt["files"].values()),
        original_dataset_segments_and_all_tables_unchanged=True,
        feature_engine_rerun=False,
        model_fit=False,
        old_artifacts_modified=False,
    )
    contract.write_once(provenance / "compatibility-audit.json", audit)
    require(
        file_hash(receipt_path) == source_preparation_sha256
        and contract.inventory(original, excluded=("preparation.json",))
        == original_receipt["files"]
        and audit_release(old_source_root, original_receipt["sources"])["new_sources"]
        == audit["new_sources"]
        and data._data_pins(Path(original_receipt["dataset_root"])) == original_receipt["dataset"]
        and helper_pins == {name: file_hash(current_root / name) for name in SOURCE_FILES},
        "INPUT_CHANGED_DURING_COPY",
    )
    files = contract.inventory(output)
    require(
        {name: files[name] for name in original_receipt["files"]} == original_receipt["files"],
        "ORIGINAL_FILES_NOT_IDENTICAL",
    )
    body = {key: value for key, value in original_receipt.items() if key != "preparation_id"}
    body.update(
        prepared_at=datetime.now(UTC).isoformat(),
        source_revision=source_revision,
        sources=audit["new_sources"],
        files=files,
        preparation_reuse={
            "schema_version": SCHEMA,
            "action": audit["action"],
            "original_preparation_sha256": source_preparation_sha256,
            "original_preparation_id": original_receipt["preparation_id"],
            "original_prepared_at": original_receipt["prepared_at"],
            "compatibility_audit_sha256": file_hash(provenance / "compatibility-audit.json"),
            "helper_sources": helper_pins,
            "original_runtime_metadata_preserved": True,
        },
    )
    result = {**body, "preparation_id": digest(body)}
    contract.write_once(output / "preparation.json", result)
    require(
        data.verify_preparation(output, file_hash(output / "preparation.json")) == result,
        "NEW_ORIGINAL_VERIFIER",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-preparation", required=True, type=Path)
    parser.add_argument("--source-preparation-sha256", required=True)
    parser.add_argument("--old-source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-revision", required=True)
    result = reuse_preparation(**vars(parser.parse_args()))
    print(
        json.dumps(
            {
                "state": result["state"],
                "preparation_id": result["preparation_id"],
                "preparation_reuse": result["preparation_reuse"],
                "files": len(result["files"]),
                "live_trading_enabled": False,
            }
        )
    )


if __name__ == "__main__":
    main()
