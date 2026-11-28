"""Immutable software preparations and isolated native Recorder round trips.

Reuse audit: existing prepare_views supplies purged frames, processor_registry
supplies native fit/restore and safe NPZ receipts, and Qlib MLflowRecorder owns
artifact transport. This module adds disk identity and path isolation. It does
not serialize Python objects, fit a model, or grant economic/task admission.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import inspect
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import processor_registry
from qtrade.research.qlib_core.contract import inventory, plain_path, read_json, write_once

from .contract import digest
from .fees import require
from .identity import disjoint
from .preparation import native_datasets, validate_views

FILES = {"frame.parquet", "fit-frame.parquet", "raw-labels.parquet", "label-endpoints.parquet",
         "processor-state.npz", "processor-recipe.json", "prepared-views.json"}
SOURCES = ("src/qtrade/research/personal/prepared_storage.py", "src/qtrade/research/personal/preparation.py",
           "src/qtrade/research/personal/identity.py", "src/qtrade/research/personal/contract.py",
           "src/qtrade/research/personal/fees.py", "src/qtrade/research/combinatorial_execution.py",
           "src/qtrade/research/library_models.py", "src/qtrade/research/qlib_core/processor_registry.py",
           "src/qtrade/research/qlib_core/execution_alignment.py", "src/qtrade/research/qlib_core/contract.py")


def source_pins() -> dict[str, str]:
    from qtrade.research.combinatorial_execution import SOURCE_FILES

    root = Path(__file__).resolve().parents[4]
    return {name: file_hash(root/name) for name in sorted(set(SOURCES) | set(SOURCE_FILES))}


def native_pins() -> dict[str, str]:
    require(import_module("qlib").__version__ == "0.9.7", "STORAGE_QLIB097")
    modules = ("qlib.data.dataset.processor", "qlib.data.dataset.handler", "qlib.data.dataset.loader",
               "qlib.data.dataset", "qlib.workflow.recorder")
    return {name: file_hash(Path(inspect.getfile(import_module(name)))) for name in modules}


@dataclass(frozen=True)
class StorageScope:
    runtime_root: Path
    read_only_roots: tuple[Path, ...]
    protected_roots: tuple[Path, ...]

    def validate(self) -> Path:
        root = plain_path(self.runtime_root)
        source = Path(__file__).resolve().parents[4]
        require(root.is_dir() and disjoint(root, source), "STORAGE_RUNTIME_SOURCE_OVERLAP")
        require(bool(self.read_only_roots) and bool(self.protected_roots), "STORAGE_PROTECTED_INVENTORY_REQUIRED")
        for value in (*self.read_only_roots, *self.protected_roots):
            require(disjoint(root, plain_path(value, exists=False)), "STORAGE_PROTECTED_OVERLAP")
        return root

    def destination(self, value: Path, *, fresh: bool) -> Path:
        root = self.validate()
        path = plain_path(value, exists=False)
        require(path != root and path.is_relative_to(root), "STORAGE_DESTINATION_OUTSIDE_RUNTIME")
        require(path.parent.is_dir() and (not fresh or not path.exists()), "STORAGE_FRESH_DESTINATION_REQUIRED")
        return path

    def input_path(self, value: Path) -> Path:
        root = self.validate()
        path = plain_path(value)
        require(path.is_relative_to(root) or any(path.is_relative_to(plain_path(p)) for p in self.read_only_roots),
                "STORAGE_INPUT_OUTSIDE_DECLARED_ROOTS")
        require(all(disjoint(path,plain_path(p,exists=False)) for p in self.protected_roots),
                "STORAGE_INPUT_PROTECTED_OVERLAP")
        return path


def write_preparation(prepared: dict[str, Any], output: Path, scope: StorageScope) -> dict[str, Any]:
    """Fit only native train processors; persist data/state once, never a model."""
    import numpy as np

    output = scope.destination(output, fresh=True)
    _, _, norm = native_datasets(prepared)  # Checks sealed frames before any write.
    views, spec = prepared["views"], prepared["spec"]
    output.mkdir()
    views["frame"].to_parquet(output/"frame.parquet")
    views["fit_frame"].to_parquet(output/"fit-frame.parquet")
    views["raw_labels"].to_frame("raw_label").to_parquet(output/"raw-labels.parquet")
    views["label_endpoints"].to_frame("label_endpoint").to_parquet(output/"label-endpoints.parquet")
    np.savez(output/"processor-state.npz", mean=norm.mean_train, scale=norm.std_train, ignore=norm.ignore)
    processor_registry.write_state_receipt(norm, output, spec, views["fit_index_sha256"])
    write_once(output/"prepared-views.json", {"receipt": prepared["receipt"], "spec": spec})
    body = {"schema_version": "qtrade.personal-physical-preparation-software.v1",
            "purpose": "SOFTWARE_VALIDATION_ONLY", "source_sha256": source_pins(),
            "native_source_sha256": native_pins(), "files": inventory(output),
            "prepared_views_id": prepared["receipt"]["prepared_views_id"],
            "personal_economic_admission": False, "task_submission_allowed": False,
            "model_fitted_or_predicted": False, "live_trading_enabled": False}
    receipt = {**body, "preparation_id": digest(body)}
    write_once(output/"manifest.json", receipt)
    load_preparation(output, receipt["preparation_id"], scope)
    return receipt


def load_preparation(root: Path, expected_id: str, scope: StorageScope) -> dict[str, Any]:
    """Read pinned Parquet/NPZ/JSON only, then restore existing native processors."""
    import pandas as pd

    root = scope.input_path(root)
    manifest = read_json(root/"manifest.json")
    require(manifest.get("schema_version") == "qtrade.personal-physical-preparation-software.v1" and
            manifest.get("purpose") == "SOFTWARE_VALIDATION_ONLY" and
            manifest.get("preparation_id") == expected_id == digest({k:v for k,v in manifest.items()
                                                                      if k != "preparation_id"}) and
            all(manifest.get(k) is False for k in ("personal_economic_admission", "task_submission_allowed",
                                                  "model_fitted_or_predicted", "live_trading_enabled")),
            "STORAGE_MANIFEST_SEAL")
    require(manifest["source_sha256"] == source_pins() and manifest["native_source_sha256"] == native_pins(),
            "STORAGE_SOURCE_CHANGED")
    require(set(manifest["files"]) == FILES and inventory(root, excluded=("manifest.json",)) == manifest["files"],
            "STORAGE_FILE_INVENTORY")
    sealed = read_json(root/"prepared-views.json")
    require(set(sealed) == {"receipt", "spec"} and
            sealed["receipt"]["prepared_views_id"] == manifest["prepared_views_id"], "STORAGE_VIEW_BINDING")
    frame, fit = pd.read_parquet(root/"frame.parquet"), pd.read_parquet(root/"fit-frame.parquet")
    labels = pd.read_parquet(root/"raw-labels.parquet")["raw_label"]
    endpoints = pd.read_parquet(root/"label-endpoints.parquet")["label_endpoint"]
    require(labels.index.equals(frame.index) and endpoints.index.equals(frame.index), "STORAGE_LABEL_GRID")
    views = dict(frame=frame, fit_frame=fit, raw_labels=labels, label_endpoints=endpoints,
                 score_index=frame.index, fit_index_sha256=sealed["receipt"]["fit_index_sha256"])
    prepared = dict(views=views, spec=sealed["spec"], receipt=sealed["receipt"])
    # Validate the original seal before restore; native_datasets would fit if used
    # directly. Restoration below uses processor_registry's safe-array path.
    validate_views(prepared)
    inference, training, norm = processor_registry.native_datasets(views, prepared["spec"], restored=root)
    return {"prepared": prepared, "manifest": manifest, "inference": inference, "training": training, "normalizer": norm}


def record_preparation(root: Path, expected_id: str, output: Path, scope: StorageScope) -> dict[str, Any]:
    """Use native Recorder artifact APIs with an explicit fresh local MLflow store.

    An explicit MlflowClient run avoids the global R/active-run manager and its
    automatic whole-worktree diff/environment logging. No default tracking URI,
    model serialization, legacy experiment, or service queue is consulted.
    """
    loaded = load_preparation(root, expected_id, scope)
    output = scope.destination(output, fresh=True)
    root = plain_path(root)
    require(disjoint(root, output), "STORAGE_RECORDER_PREPARATION_OVERLAP")
    output.mkdir()
    tracking = output/"mlruns"
    uri = tracking.as_uri()
    client = import_module("mlflow.tracking").MlflowClient(tracking_uri=uri, registry_uri=uri)
    exp_id = client.create_experiment("personal-software-preparation", artifact_location=(output/"artifacts").as_uri())
    run = client.create_run(exp_id, tags={"mlflow.runName": "software-only-no-model",
                                        "qtrade.namespace": "personal-30k-five-stock",
                                        "qtrade.purpose": "SOFTWARE_VALIDATION_ONLY"})
    recorder = import_module("qlib.workflow.recorder").MLflowRecorder(exp_id, uri, mlflow_run=run)
    readback = output/"readback"
    readback.mkdir()
    copied = {}
    try:
        for name in sorted(FILES | {"manifest.json"}):
            recorder.save_objects(local_path=str(root/name), artifact_path="preparation")
            path = plain_path(Path(recorder.download_artifact("preparation/"+name, str(readback))))
            require(path.is_relative_to(output) and file_hash(path) == file_hash(root/name), "STORAGE_RECORDER_ROUNDTRIP")
            copied[name] = file_hash(path)
        # Exercise the native readback listing as well as download bytes.
        require(set(recorder.list_artifacts("preparation")) == {"preparation/"+n for n in copied},
                "STORAGE_RECORDER_ARTIFACT_LIST")
    except BaseException:
        client.set_terminated(run.info.run_id, status="FAILED")
        raise
    client.set_terminated(run.info.run_id, status="FINISHED")
    body = {"schema_version": "qtrade.personal-preparation-recorder-software.v1", "purpose": "SOFTWARE_VALIDATION_ONLY",
            "preparation_id": expected_id, "recorder_id": run.info.run_id, "experiment_id": exp_id,
            "tracking_uri": uri, "artifact_sha256": copied, "source_sha256": source_pins(),
            "native_source_sha256": loaded["manifest"]["native_source_sha256"],
            "native_recorder_roundtrip_verified": True, "personal_economic_admission": False,
            "task_submission_allowed": False, "model_fitted_or_predicted": False, "live_trading_enabled": False}
    result = {**body, "recorder_check_id": digest(body)}
    write_once(output/"acceptance.json", result)
    return result
