"""Train isolation and real native Ridge protocol; synthetic fixtures are explicit."""

# ruff: noqa: F811 -- pytest fixture imports intentionally match fixture parameters.
from __future__ import annotations

import json
import pickle
import sys
from copy import deepcopy
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_daily_factor_evaluation import setup  # noqa: F401

from qtrade.research import factor_feature_model as model
from qtrade.research import factor_long_evaluation as parent
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.workflow import digest
from scripts.run_factor_feature_model import run


class PrepareProtocolDouble:
    """An explicitly nonnative test double; native coverage is a separate test."""

    def fit(self, dataset):
        frame = dataset.prepare("train", col_set=["feature", "label"], data_key="learn")
        x, y = frame["feature"].to_numpy(), frame["label"].to_numpy().ravel()
        self.coef_ = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
        self.intercept_ = 0.0
        return self

    def predict(self, dataset, segment="test"):
        frame = dataset.prepare(segment, col_set="feature", data_key="infer")
        return pd.Series(frame.to_numpy() @ self.coef_ + self.intercept_, index=frame.index)


def _budgets(**changes):
    return {
        "feature_rows": 1000,
        "score_rows": 10000,
        "input_bytes": 100 * 1024**2,
        "max_peak_rss_bytes": 16 * 1024**3,
        "total_seconds": 300,
        "output_bytes": 64 * 1024**2,
        "minimum_free_bytes": 1,
        **changes,
    }


def _make_archive(setup, tmp_path, transform):
    build, _, request, database, registry, _ = setup
    root, _ = build(transform=transform)
    output = tmp_path / "factor-parent"
    manifest = parent.evaluate_long(
        version_root=root,
        data_database=database,
        registry=FactorRegistry(registry.database, read_only=True),
        request=request,
        segments=[
            {
                "name": "diagnostic",
                "start": request["decisions"][0]["session"],
                "end": request["decisions"][-1]["session"],
            }
        ],
        budgets={
            "dependency_cells": 1_000_000,
            "chunk_sessions": 2,
            "chunk_seconds": 300,
            "total_seconds": 300,
            "output_bytes": 64 * 1024**2,
            "minimum_free_bytes": 1,
        },
        output_root=output,
        source_revision="b" * 40,
        now=datetime.now(UTC),
    )
    sessions = [item["session"] for item in request["decisions"]]
    segments = [
        {"name": name, "start": sessions[index * 2], "end": sessions[index * 2 + 1]}
        for index, name in enumerate(("train", "valid", "test"))
    ]
    return root, database, registry, output, manifest, request, segments


@pytest.fixture
def archive(setup, tmp_path):
    # Missing only the final label endpoint; decision-time features remain valid.
    return _make_archive(
        setup,
        tmp_path,
        lambda symbol, index, row: None if symbol == "600001" and index == 26 else row,
    )


def _fit(archive, output, *, refs=None, budgets=None, segments=None):
    root, database, registry, parent_root, manifest, request, original_segments = archive
    return model.fit_factor_model(
        parent_root=parent_root,
        parent_specification_sha256=manifest["specification_sha256"],
        version_root=root,
        data_database=database,
        registry=FactorRegistry(registry.database, read_only=True),
        ordered_factor_refs=refs if refs is not None else request["ordered_factor_refs"][:3],
        segments=segments if segments is not None else original_segments,
        budgets=budgets or _budgets(),
        output_root=output,
        source_revision="c" * 40,
    )


@pytest.fixture
def protocol_double(monkeypatch):
    monkeypatch.setattr(
        model,
        "_native_model",
        lambda: (PrepareProtocolDouble(), {"test_double": "NOT_NATIVE_QLIB_EVIDENCE"}),
    )


def _small_frames():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=6), ["SH600001", "SH600002"]],
        names=["datetime", "instrument"],
    )
    features = pd.DataFrame({"F000": np.arange(12.0), "F001": np.arange(12.0) ** 2}, index=index)
    labels = pd.DataFrame(
        {
            "segment": np.repeat(["train", "valid", "test"], 4),
            "raw_label": np.arange(12.0) / 100,
            "diagnostic_eligible": [True, True, False, False] * 3,
        },
        index=index,
    )
    return features, labels


def test_future_features_and_labels_cannot_change_train_processor_or_fit():
    features, labels = _small_frames()
    scaled, processor = model.fit_processor(features, labels)
    fitted = PrepareProtocolDouble().fit(model.FeatureDataset(scaled, labels))
    changed_features, changed_labels = features.copy(), labels.copy()
    future = changed_labels["segment"] != "train"
    changed_features.loc[future] *= 1e8
    changed_labels.loc[future, "raw_label"] = -1e12
    changed_labels.loc[future, "diagnostic_eligible"] = False
    changed_scaled, changed_processor = model.fit_processor(changed_features, changed_labels)
    changed_model = PrepareProtocolDouble().fit(
        model.FeatureDataset(changed_scaled, changed_labels)
    )
    assert processor == changed_processor
    assert np.array_equal(fitted.coef_, changed_model.coef_)
    assert not np.array_equal(scaled.loc[future], changed_scaled.loc[future])


def test_prepare_protocol_filters_learning_only_and_returns_independent_copies():
    features, labels = _small_frames()
    dataset = model.FeatureDataset(features, labels)
    assert len(dataset.prepare("train", col_set=["feature", "label"], data_key="learn")) == 2
    labels.loc[labels["segment"] == "test", "raw_label"] = np.nan
    assert len(dataset.prepare("test", col_set="feature", data_key="infer")) == 4
    extracted = dataset.prepare("test")
    extracted.iloc[0, 0] = -999
    assert features.iloc[8, 0] == 8
    with pytest.raises(ValueError, match="DATASET_COLUMN_SET_INVALID"):
        dataset.prepare("train", col_set="label")


def test_archive_purge_missing_labels_order_and_binary_restore(archive, tmp_path, protocol_double):
    output = tmp_path / "model"
    refs = archive[5]["ordered_factor_refs"][:3][::-1]
    manifest = _fit(archive, output, refs=refs)
    spec = json.loads((output / "specification.json").read_bytes())
    assert spec["ordered_factor_refs"] == refs
    assert spec["runtime"] == {"test_double": "NOT_NATIVE_QLIB_EVIDENCE"}
    assert spec["model"] == model.MODEL
    assert spec["sample_counts"]["train"]["label_admitted_rows"] == 6
    assert spec["sample_counts"]["train"]["endpoint_purged_rows"] == 6
    labels = pq.read_table(output / "labels.parquet").to_pandas()
    predictions = pq.read_table(output / "predictions.parquet").to_pandas()
    assert len(labels) == len(predictions) == 36
    assert labels["raw_label"].isna().sum() == 1
    assert (
        len(labels.loc[labels["purge_reason"] == "LABEL_ENDPOINT_OUTSIDE_DECLARED_SEGMENT"]) == 18
    )
    missing = labels.loc[labels["raw_label"].isna(), ["session", "instrument"]]
    assert len(predictions.merge(missing, on=["session", "instrument"])) == 1
    processor = json.loads((output / "processor.json").read_bytes())
    assert processor["fit_rows"] == 6
    assert processor["fit_end"] == archive[6][0]["start"]
    assert (
        model.verify_model_archive(output, specification_sha256=manifest["specification_sha256"])
        == manifest
    )
    # This fixture pickle was created above in this process; it is trusted here.
    restored = pickle.loads((output / "model.pkl").read_bytes())
    assert isinstance(restored, PrepareProtocolDouble)
    native_record = json.loads((output / "model.json").read_bytes())
    assert native_record["restore_same_process_exact"] is True
    assert native_record["restore_rows"] == 36


def test_selected_feature_order_is_actual_column_order(archive):
    _, _, _, root, manifest, request, segments = archive
    spec = parent._read_json(root / "specification.json")
    refs = request["ordered_factor_refs"][:3]
    left, labels, _ = model.load_features(
        root=root,
        manifest=manifest,
        specification=spec,
        ordered_factor_refs=refs,
        segments=segments,
        guard=lambda: None,
    )
    right, _, _ = model.load_features(
        root=root,
        manifest=manifest,
        specification=spec,
        ordered_factor_refs=refs[::-1],
        segments=segments,
        guard=lambda: None,
    )
    assert np.array_equal(left.to_numpy()[:, ::-1], right.to_numpy())
    assert len(labels) == len(left)


def test_incomplete_feature_rows_are_dropped_without_price_or_score_imputation(
    setup, tmp_path, protocol_double
):
    archive = _make_archive(
        setup,
        tmp_path,
        lambda symbol, index, row: None if symbol == "600001" and index == 22 else row,
    )
    output = tmp_path / "missing-features"
    _fit(archive, output)
    features = pq.read_table(output / "features.parquet").to_pandas()
    missing_day = archive[6][1]["start"]
    assert (
        len(
            features.loc[
                (features["session"] == missing_day) & (features["instrument"] == "SH600001")
            ]
        )
        == 0
    )
    assert len(features.loc[features["session"] == missing_day]) == 5
    assert not features.isna().any().any()


@pytest.mark.parametrize("kind", ["duplicate", "unknown", "empty", "segment_order"])
def test_invalid_refs_and_segments_retain_failure(archive, tmp_path, protocol_double, kind):
    refs = deepcopy(archive[5]["ordered_factor_refs"][:2])
    segments = deepcopy(archive[6])
    if kind == "duplicate":
        refs[1] = refs[0]
    elif kind == "unknown":
        refs[0]["factor_version"] = "0" * 64
    elif kind == "empty":
        refs = []
    else:
        segments.reverse()
    output = tmp_path / kind
    with pytest.raises((ValueError, KeyError)):
        _fit(archive, output, refs=refs, segments=segments)
    assert (output / "failure.json").exists()
    assert not (output / "manifest.json").exists()


@pytest.mark.parametrize(
    "field", ["feature_rows", "score_rows", "input_bytes", "max_peak_rss_bytes", "output_bytes"]
)
def test_explicit_caps_reject_and_leave_no_success(archive, tmp_path, protocol_double, field):
    output = tmp_path / field
    with pytest.raises(ValueError, match="BUDGET_EXCEEDED"):
        _fit(archive, output, budgets=_budgets(**{field: 1}))
    assert (output / "failure.json").exists()
    assert not (output / "manifest.json").exists()


def test_parent_tamper_is_rejected_before_fit(archive, tmp_path, protocol_double):
    parent_root = archive[3]
    chunk = archive[4]["chunks"][0]
    path = parent_root / chunk["scores"]["path"]
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="SCORE_PHYSICAL_MISMATCH"):
        _fit(archive, tmp_path / "changed-parent")
    assert (tmp_path / "changed-parent/failure.json").exists()


def test_existing_output_and_parent_overlap_are_never_overwritten(archive, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    (output / "marker").write_bytes(b"keep")
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        _fit(archive, output)
    assert (output / "marker").read_bytes() == b"keep"
    with pytest.raises(ValueError, match="OUTPUT_OVERLAPS_PROTECTED_INPUT"):
        _fit(archive, archive[3] / "nested")


@pytest.mark.parametrize("file", ["model.pkl", "predictions.parquet", "processor.json"])
def test_model_archive_physical_tamper_rejected(archive, tmp_path, protocol_double, file):
    output = tmp_path / "model"
    manifest = _fit(archive, output)
    path = output / file
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="ARCHIVE_PHYSICAL_MISMATCH"):
        model.verify_model_archive(output, specification_sha256=manifest["specification_sha256"])


def _reseal_archive(output, manifest, specification=None):
    """Deliberately reseal test mutations so semantic guards, not hashes, decide."""
    if specification is not None:
        (output / "specification.json").write_text(json.dumps(specification))
        manifest["specification_sha256"] = digest(specification)
    manifest["files"] = [
        parent._file_entry(output / entry["path"], output) for entry in manifest["files"]
    ]
    (output / "manifest.json").write_text(json.dumps(manifest))
    return manifest["specification_sha256"]


@pytest.mark.parametrize("document", ["specification", "manifest"])
@pytest.mark.parametrize(
    "key,value",
    [
        ("live_trading_enabled", True),
        ("live_trading_enabled", 0),
        ("classification", "RESEARCH_WITH_TRADING_AUTHORITY"),
    ],
)
def test_authority_values_and_types_are_checked_in_both_documents(
    archive, tmp_path, protocol_double, document, key, value
):
    output = tmp_path / "authority"
    manifest = _fit(archive, output)
    spec = json.loads((output / "specification.json").read_bytes())
    (spec if document == "specification" else manifest)[key] = value
    expected = _reseal_archive(output, manifest, spec)
    with pytest.raises(ValueError, match="ARCHIVE_IDENTITY_OR_POLICY_MISMATCH"):
        model.verify_model_archive(output, specification_sha256=expected)


@pytest.mark.parametrize("kind", ["feature_rows", "uncompressed_bytes", "file_rows"])
def test_parquet_budget_prechecks_reject_before_table_decoding(
    archive, tmp_path, protocol_double, monkeypatch, kind
):
    output = tmp_path / "predecode-budget"
    manifest = _fit(archive, output)
    spec = json.loads((output / "specification.json").read_bytes())
    if kind == "feature_rows":
        spec["budgets"]["feature_rows"] = manifest["prediction_rows"] - 1
    elif kind == "uncompressed_bytes":
        decoded = 0
        for name in ("features.parquet", "labels.parquet", "predictions.parquet"):
            metadata = pq.ParquetFile(output / name).metadata
            decoded += sum(
                metadata.row_group(group).column(column).total_uncompressed_size
                for group in range(metadata.num_row_groups)
                for column in range(metadata.num_columns)
            )
        spec["budgets"]["input_bytes"] = decoded - 1
    else:
        path = output / "features.parquet"
        table = pq.read_table(path)
        pq.write_table(pa.concat_tables([table, table.slice(0, 1)]), path)
    expected = _reseal_archive(output, manifest, spec)

    def forbidden(*args, **kwargs):
        raise AssertionError("Table decoding must follow all metadata admission checks")

    monkeypatch.setattr(pq, "read_table", forbidden)
    with pytest.raises(ValueError, match="PARQUET_.*BUDGET_EXCEEDED"):
        model.verify_model_archive(output, specification_sha256=expected)


@pytest.mark.parametrize(
    "kind", ["extra", "missing", "order", "feature_type", "label_type", "prediction_type"]
)
def test_all_parquet_columns_and_types_are_checked_before_any_decode(
    archive, tmp_path, protocol_double, monkeypatch, kind
):
    output = tmp_path / "predecode-schema"
    manifest = _fit(archive, output)
    name = (
        "labels.parquet"
        if kind == "label_type"
        else "predictions.parquet"
        if kind == "prediction_type"
        else "features.parquet"
    )
    path = output / name
    table = pq.read_table(path)
    if kind == "extra":
        table = table.append_column("UNDECLARED", pa.array([1] * len(table)))
    elif kind == "missing":
        table = table.drop(["F000"])
    elif kind == "order":
        table = table.select(table.column_names[:2] + table.column_names[2:][::-1])
    else:
        field = (
            "raw_label"
            if kind == "label_type"
            else ("prediction" if kind == "prediction_type" else "F000")
        )
        offset = table.column_names.index(field)
        target = pa.string() if kind == "label_type" else pa.float32()
        table = table.set_column(offset, field, table.column(offset).cast(target))
    pq.write_table(table, path)
    expected = _reseal_archive(output, manifest)

    def forbidden(*args, **kwargs):
        raise AssertionError("No table may decode before all file schemas pass")

    monkeypatch.setattr(pq, "read_table", forbidden)
    with pytest.raises(ValueError, match="PARQUET_FULL_COLUMN_SCHEMA_MISMATCH"):
        model.verify_model_archive(output, specification_sha256=expected)


def test_cli_opens_read_only_references(archive, tmp_path, protocol_double):
    root, database, registry, parent_root, manifest, request, segments = archive
    before = {path: path.read_bytes() for path in (database, registry.database)}
    result = run(
        parent_root=parent_root,
        parent_specification_sha256=manifest["specification_sha256"],
        version_root=root,
        data_database=database,
        factor_database=registry.database,
        specification={
            "ordered_factor_refs": request["ordered_factor_refs"][:2],
            "segments": segments,
            "budgets": _budgets(),
        },
        output_root=tmp_path / "cli",
        source_revision="c" * 40,
    )
    assert result["state"] == "FITTED_RESEARCH_ONLY"
    assert {path: path.read_bytes() for path in before} == before


def test_actual_native_qlib_097_ridge_archive_and_restore(archive, tmp_path):
    if not sys.platform.startswith("linux"):
        pytest.skip("Actual native Linux Qlib 0.9.7 integration; Windows doubles are separate")
    qlib = pytest.importorskip("qlib")
    if qlib.__version__ != "0.9.7":
        pytest.skip("Requires pinned Qlib 0.9.7")
    output = tmp_path / "actual-native"
    manifest = _fit(archive, output)
    specification = json.loads((output / "specification.json").read_bytes())
    assert specification["runtime"]["qlib"] == "0.9.7"
    assert "test_double" not in specification["runtime"]
    assert (
        model.verify_model_archive(output, specification_sha256=manifest["specification_sha256"])
        == manifest
    )
    # Exercise future perturbation with the actual estimator independently too.
    features, labels = _small_frames()
    transformed, processor = model.fit_processor(features, labels)
    first, _ = model._native_model()
    first.fit(model.FeatureDataset(transformed, labels))
    future = labels["segment"] != "train"
    features.loc[future] *= 1e8
    labels.loc[future, "raw_label"] = np.nan
    labels.loc[future, "diagnostic_eligible"] = False
    transformed, next_processor = model.fit_processor(features, labels)
    second, _ = model._native_model()
    second.fit(model.FeatureDataset(transformed, labels))
    assert next_processor == processor
    assert np.array_equal(first.coef_, second.coef_)
    assert len(second.predict(model.FeatureDataset(transformed, labels), segment="test")) == 4
