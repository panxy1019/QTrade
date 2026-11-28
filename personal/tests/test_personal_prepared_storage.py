"""Actual native processor/Recorder disk round trips on synthetic views."""

from copy import deepcopy
import json
import shutil

import numpy as np
import pytest

from test_personal_preparation import source as source
from qtrade.research.personal.preparation import native_datasets, prepare_personal_views
from qtrade.research.personal.prepared_storage import (
    FILES, StorageScope, load_preparation, record_preparation, write_preparation,
)


@pytest.fixture
def storage(tmp_path):
    for name in ("runtime", "input", "protected"):
        (tmp_path/name).mkdir()
    return StorageScope(tmp_path/"runtime", (tmp_path/"input",), (tmp_path/"protected",))


def test_physical_native_state_restores_without_fitting_again(source,storage,monkeypatch):
    pytest.importorskip("qlib")
    source["processor_recipe_id"] = "zscore_train_cs_rank_label_v1"
    prepared = prepare_personal_views(**source)
    _, training, norm = native_datasets(prepared)
    expected = training.prepare("train", col_set=["feature", "label"], data_key="learn")
    root = storage.runtime_root/"prep"
    receipt = write_preparation(prepared, root, storage)
    from qlib.data.dataset.processor import ZScoreNorm
    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Restore may not refit train processors")
    monkeypatch.setattr(ZScoreNorm, "fit", forbidden_fit)
    loaded = load_preparation(root, receipt["preparation_id"], storage)
    assert loaded["training"].prepare("train", col_set=["feature", "label"], data_key="learn").equals(expected)
    np.testing.assert_array_equal(loaded["normalizer"].mean_train, norm.mean_train)
    assert len(receipt["files"]) == len(FILES) and receipt["personal_economic_admission"] is False
    assert set(loaded["prepared"]["views"]["frame"].index.get_level_values("instrument")) == {
        f"SH60000{i}" for i in range(7)}


@pytest.mark.parametrize("change", ["frame", "processor", "extra", "seal", "admission"])
def test_disk_or_seal_mutation_never_restores(source,storage,change):
    pytest.importorskip("qlib")
    root = storage.runtime_root/"prep"
    receipt = write_preparation(prepare_personal_views(**source), root, storage)
    if change == "frame":
        with (root/"frame.parquet").open("ab") as stream:
            stream.write(b"changed")
    if change == "processor":
        (root/"processor-state.npz").write_bytes(b"bad state")
    if change == "extra":
        (root/"model.pkl").write_bytes(b"untrusted objects are never loaded")
    if change in {"seal", "admission"}:
        manifest = deepcopy(receipt)
        manifest["preparation_id" if change == "seal" else "personal_economic_admission"] = True
        (root/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="STORAGE_"):
        load_preparation(root,receipt["preparation_id"],storage)


def test_scope_isolated_and_existing_preparation_never_overwritten(source,storage):
    pytest.importorskip("qlib")
    prepared = prepare_personal_views(**source)
    for output in [storage.runtime_root, storage.read_only_roots[0]/"prep", storage.protected_roots[0]/"prep"]:
        with pytest.raises(ValueError,match="DESTINATION_OUTSIDE"):
            write_preparation(prepared,output,storage)
    root = storage.runtime_root/"prep"
    write_preparation(prepared,root,storage)
    before = (root/"manifest.json").read_bytes()
    with pytest.raises(ValueError,match="FRESH_DESTINATION"):
        write_preparation(prepared,root,storage)
    assert (root/"manifest.json").read_bytes() == before


def test_frozen_preparation_in_declared_readonly_root_restores_without_runtime_copy(source,storage):
    pytest.importorskip("qlib")
    root = storage.runtime_root/"prep"
    receipt = write_preparation(prepare_personal_views(**source),root,storage)
    destination = storage.read_only_roots[0]/"frozen-preparation"
    shutil.copytree(root,destination)
    loaded = load_preparation(destination,receipt["preparation_id"],storage)
    assert loaded["manifest"]["preparation_id"] == receipt["preparation_id"]
    with pytest.raises(ValueError,match="DESTINATION_OUTSIDE_RUNTIME"):
        write_preparation(loaded["prepared"],destination/"new",storage)


def test_real_native_recorder_uses_local_files_without_global_active_run_or_git_logging(source,storage,monkeypatch):
    pytest.importorskip("qlib")
    import mlflow
    from qlib.workflow.recorder import MLflowRecorder
    root = storage.runtime_root/"prep"
    receipt = write_preparation(prepare_personal_views(**source),root,storage)
    tracking_before, active_before = mlflow.get_tracking_uri(), mlflow.active_run()
    def forbidden(*args,**kwargs):
        raise AssertionError("Global recorder manager/code logging must not start")
    monkeypatch.setattr(MLflowRecorder,"start_run",forbidden)
    monkeypatch.setattr(MLflowRecorder,"_log_uncommitted_code",forbidden)
    monkeypatch.setattr(mlflow,"start_run",forbidden)
    result = record_preparation(root,receipt["preparation_id"],storage.runtime_root/"recorder",storage)
    assert result["native_recorder_roundtrip_verified"] is True
    assert len(result["artifact_sha256"]) == len(FILES)+1
    assert result["personal_economic_admission"] is result["task_submission_allowed"] is False
    assert mlflow.get_tracking_uri() == tracking_before and mlflow.active_run() is active_before
