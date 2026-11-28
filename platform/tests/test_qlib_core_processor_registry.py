"""Processor admission checks; real native tests skip only when Qlib is absent."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_execution as old
from qtrade.research import library_models
from qtrade.research.qlib_core import components
from qtrade.research.qlib_core import processor_registry as registry
from qtrade.research.qlib_core.contract import read_json, write_once
from qtrade.research.workflow import digest


@pytest.fixture
def panel():
    index = pd.MultiIndex.from_product(
        [
            pd.to_datetime(
                ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2025-01-02", "2026-01-05"]
            ),
            ["SH600000"],
        ],
        names=["datetime", "instrument"],
    )
    bundle = {
        "factors": pd.DataFrame(
            {"signal": [0.0, 1.0, 2.0, 999.0, 1e7, -1e7], "constant": [7.0] * 6}, index=index
        ),
        "labels": pd.Series([0.1, 0.2, 0.3, 0.4, 0.5, np.nan], index=index),
        "label_endpoints": pd.Series(
            pd.to_datetime(
                ["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2025-01-03", None]
            ),
            index=index,
        ),
        "score_eligible": pd.Series(True, index=index),
        "train_eligible": pd.Series(True, index=index),
        "learning_eligible": pd.Series(True, index=index),
    }
    spec = {
        "factor_ids": ["signal", "constant"],
        "segments": {
            "train": ["2024-01-02", "2024-01-05"],
            "valid": ["2025-01-02", "2025-01-02"],
            "test": ["2026-01-05", "2026-01-05"],
        },
        "processor_recipe_id": registry.ROBUST,
    }
    return old.prepare_views(bundle, spec), spec


def test_recipe_metadata_is_closed_and_default_identity_is_explicitly_distinct():
    assert registry.recipe_id({}) == registry.DEFAULT
    standard, robust = (registry.descriptor(name) for name in (registry.DEFAULT, registry.ROBUST))
    assert standard["recipe_version"] != robust["recipe_version"]
    assert robust["normalizer"] == "RobustZScoreNorm"
    assert robust["normalizer_kwargs"] == {"fields_group": "feature", "clip_outlier": True}
    assert standard["label_normalization"] is robust["label_normalization"] is None
    for value in (None, True, "external.Processor", {"module_path": "user"}):
        with pytest.raises(ValueError, match="UNKNOWN_RECIPE"):
            registry.recipe_id({"processor_recipe_id": value})


def test_default_native_pipeline_delegates_the_exact_existing_helper(panel, monkeypatch):
    views, spec = panel
    expected = (object(), object(), object())
    received = []

    def native(*args):
        received.append(args)
        return expected

    monkeypatch.setattr(old, "native_datasets", native)
    default = {key: value for key, value in spec.items() if key != "processor_recipe_id"}
    assert registry.native_datasets(views, default) is expected
    assert received == [(views, default, None)]


def test_purged_fit_views_reject_validation_endpoint_leakage_and_refilter_drift(panel):
    views, spec = panel
    assert len(views["fit_frame"]) == 3
    assert registry._validate_views(views, spec) == ["signal", "constant"]
    corrupted = deepcopy(views)
    corrupted["fit_frame"] = views["frame"].iloc[[0, 1, 4]].copy()
    corrupted["fit_index_sha256"] = library_models._index_hash(corrupted["fit_frame"].index)
    with pytest.raises(ValueError, match="TRAIN_ONLY_FIT"):
        registry._validate_views(corrupted, spec)
    corrupted = deepcopy(views)
    corrupted["label_endpoints"].iloc[1] = pd.Timestamp("2025-01-02")
    with pytest.raises(ValueError, match="PURGED_LABEL_ENDPOINTS"):
        registry._validate_views(corrupted, spec)
    corrupted = deepcopy(views)
    corrupted["fit_frame"].iloc[0, 0] += 1
    with pytest.raises(ValueError, match="FIT_VALUES_CHANGED"):
        registry._validate_views(corrupted, spec)


@pytest.fixture
def safe_state(tmp_path, panel):
    views, spec = panel
    norm = type("RobustZScoreNorm", (), {})()
    norm.mean_train, norm.std_train, norm.ignore = (
        np.array([1.0, 7.0]),
        np.array([1.4826, 1e-12]),
        np.zeros(2, bool),
    )
    np.savez(
        tmp_path / "processor-state.npz",
        mean=norm.mean_train,
        scale=norm.std_train,
        ignore=norm.ignore,
    )
    registry.write_state_receipt(norm, tmp_path, spec, views["fit_index_sha256"])
    return tmp_path, views, spec


def test_safe_state_cannot_change_processor_order_fit_scope_or_arrays(safe_state):
    root, views, spec = safe_state
    assert (
        registry.state_receipt(root, spec, views["fit_index_sha256"])["recipe"]["id"]
        == registry.ROBUST
    )
    for changed in (
        {**spec, "processor_recipe_id": registry.DEFAULT},
        {**spec, "factor_ids": spec["factor_ids"][::-1]},
    ):
        with pytest.raises(ValueError, match="STATE_RECIPE_BINDING"):
            registry.state_receipt(root, changed, views["fit_index_sha256"])
    with pytest.raises(ValueError, match="STATE_RECIPE_BINDING"):
        registry.state_receipt(root, spec, "f" * 64)
    np.savez(root / "processor-state.npz", mean=[8.0, 7.0], scale=[1.0, 1.0], ignore=[False, False])
    with pytest.raises(ValueError, match="STATE_RECIPE_BINDING"):
        registry.state_receipt(root, spec, views["fit_index_sha256"])


def test_state_receipt_is_create_only_and_legacy_state_cannot_be_declared_robust(safe_state):
    root, views, spec = safe_state
    with pytest.raises(FileExistsError):
        write_once(root / registry.STATE_RECEIPT, {})
    (root / registry.STATE_RECEIPT).unlink()
    with pytest.raises(ValueError, match="PATH_MISSING"):
        registry.state_receipt(root, spec, views["fit_index_sha256"])


def test_registry_rejects_robust_state_as_default_before_native_processors(safe_state):
    root, views, spec = safe_state
    with pytest.raises(ValueError, match="STATE_RECIPE_BINDING"):
        registry.native_datasets(views, {**spec, "processor_recipe_id": registry.DEFAULT}, root)


def test_identity_binds_robust_without_changing_omitted_or_explicit_standard_identity(monkeypatch):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "2")
    spec = {
        "dataset_id": "fixture",
        "dataset_contract_sha256": "a" * 64,
        "factor_ids": ["momentum20"],
        "model_id": "ridge",
        "segments": {"train": ["a", "b"]},
    }
    bundle = {
        name: name
        for name in (
            "factor_refs",
            "feature_values_sha256",
            "eligibility_labels_sha256",
            "execution_status_sha256",
        )
    }
    arguments = (bundle, spec, {"fit_index_sha256": "purged"}, {}, {}, old._numeric_environment())
    baseline = components.model_identity(*arguments)
    explicit = components.model_identity(
        bundle, {**spec, "processor_recipe_id": registry.DEFAULT}, *arguments[2:]
    )
    assert baseline == explicit == old._reuse_identity(*arguments[:-1])
    robust = components.model_identity(
        bundle, {**spec, "processor_recipe_id": registry.ROBUST}, *arguments[2:]
    )
    assert robust["processor"] == registry.descriptor(registry.ROBUST)
    assert digest(baseline) != digest(robust)


def test_public_recipe_metadata_only_adds_explicit_new_selections():
    assert components.recipe_result_metadata({}, {}) == {}
    assert components.recipe_result_metadata({}, {"processor_recipe_id": registry.DEFAULT}) == {}
    bundle = {
        "feature_definition": {
            "feature_recipe": [{"set": "alpha158", "name": "ROC20"}],
            "feature_version": "pinned-composition",
        },
        "feature_binding": {"source_tables": {"alpha158": {"sha256": "physical"}}},
    }
    value = components.recipe_result_metadata(bundle, {"processor_recipe_id": registry.ROBUST})
    assert value["feature_recipe"] == bundle["feature_definition"]["feature_recipe"]
    assert value["feature_recipe_version"] == "pinned-composition"
    assert value["feature_binding"] == bundle["feature_binding"]
    assert value["processor_recipe_id"] == registry.ROBUST
    assert value["processor_recipe"] == registry.identity({"processor_recipe_id": registry.ROBUST})


def test_native_robust_fit_uses_only_purged_rows_and_restores_without_fit(
    panel, tmp_path, monkeypatch
):
    qlib = pytest.importorskip("qlib")
    assert qlib.__version__ == "0.9.7"
    from qlib.data.dataset import processor

    views, spec = panel
    qlib.init(
        provider_uri=str(tmp_path / "unused-provider"),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    before = views["frame"].copy(deep=True)
    inference, training, norm = registry.native_datasets(views, spec)
    assert norm.mean_train.tolist() == [1.0, 7.0]
    assert norm.std_train[0] == pytest.approx((1.0 + 1e-12) * 1.4826)
    assert norm.ignore.tolist() == [False, False]
    assert len(training.prepare("train", data_key="learn")) == 3
    prediction_frame = inference.prepare("test", col_set="feature", data_key="infer")
    assert prediction_frame.iloc[0].tolist() == [-3.0, 0.0]
    pd.testing.assert_frame_equal(views["frame"], before)
    np.savez(
        tmp_path / "processor-state.npz",
        mean=norm.mean_train,
        scale=norm.std_train,
        ignore=norm.ignore,
    )
    registry.write_state_receipt(norm, tmp_path, spec, views["fit_index_sha256"])

    def forbidden(*args, **kwargs):
        pytest.fail("A restore attempted to refit a processor")

    monkeypatch.setattr(processor.RobustZScoreNorm, "fit", forbidden)
    restored, _, _ = registry.native_datasets(views, spec, tmp_path)
    pd.testing.assert_frame_equal(
        restored.prepare("test", col_set="feature", data_key="infer"), prediction_frame
    )
    receipt = read_json(tmp_path / registry.STATE_RECEIPT)
    assert receipt["recipe"]["normalizer"] == "RobustZScoreNorm"


def test_native_robust_rejects_all_missing_train_feature(panel):
    pytest.importorskip("qlib")
    views, spec = panel
    views["frame"].loc[:, ("feature", "constant")] = np.nan
    views["fit_frame"].loc[:, ("feature", "constant")] = np.nan
    with pytest.raises(ValueError, match="ALL_MISSING_OR_INVALID_TRAIN_FACTOR"):
        registry.native_datasets(views, spec)
