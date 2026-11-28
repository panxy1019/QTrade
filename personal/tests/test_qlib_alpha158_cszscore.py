"""New recipe replay/negative checks; only native-named tests fit actual Qlib."""

# ruff: noqa: F811 -- imported pytest fixtures intentionally match parameters.
from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from test_qlib_feature_model import (
    budgets,
    native_ready,
    reseal_manifest,
    verifier_archive,  # noqa: F401
    write,
)

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import qlib_alpha158_cszscore as model
from qtrade.research import qlib_alpha158_cszscore_portfolio as portfolio
from qtrade.research import qlib_feature_model as old_model
from qtrade.research import signal_portfolio as old_portfolio
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest


@pytest.fixture
def cszscore_archive(verifier_archive, monkeypatch):
    """Build a semantic verifier fixture; its fake binaries are never executed."""
    root, manifest = verifier_archive
    spec = json.loads((root / "specification.json").read_bytes())
    spec.update(schema_version=model.SCHEMA, recipe_id=model.RECIPE_ID,
                predeclaration=model.PREDECLARATION, recipe_overrides=model.OVERRIDES,
                baseline_ref={"experiment_id": model.BASELINE_ID,
                              "specification_sha256": model.BASELINE_SHA256},
                prediction_semantics="CSZSCORE_LABEL_RANKING_SCORE_NOT_RAW_RETURN",
                created_at=datetime.now(UTC).isoformat(),
                instruments=["SH600000", "SH600001"],
                 qualified_intervals={"SH600000": [["2020-01-02", "2020-01-15"]],
                                      "SH600001": [["2020-01-02", "2020-01-15"]]},
                 source_revision="e" * 40,
                runtime={"sources": {**old_model.NATIVE_SOURCES,
                                      "qlib.utils.data": model.ZSCORE_SOURCE_SHA256},
                          "packages": dict.fromkeys(("pyqlib", "lightgbm", "numpy", "pandas",
                                                     "mlflow"), "fixture-only")},
                source_sha256=model._sources())
    spec["data_binding"]["source_snapshot_sha256"] = "c" * 64
    spec["experiment_id"] = "fixture-not-native-" + model.RECIPE_ID
    manifest["experiment_id"] = spec["experiment_id"]
    for segment in spec["segments"]:
        path = root / ("samples-" + segment["name"] + ".parquet")
        frame = pd.read_parquet(path)
        frame.loc[frame["instrument"] == "SH600001", "label"] *= 3
        learned = pd.Series(np.nan, index=frame.index)
        if segment["name"] == "train":
            learned = frame.groupby("session")["label"].transform(
                lambda values: (values - values.mean()) / values.std())
        frame.insert(frame.columns.get_loc("label") + 1, "learned_label", learned)
        frame.to_parquet(path, index=False)
    for path in (root / "fitted-state").iterdir():
        if path.is_file():
            target = root / "fitted-state-valid" / path.name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(path.read_bytes())
    for suffix in ("", "-valid"):
        name = "valid" if suffix else "test"
        segment = next(row for row in spec["segments"] if row["name"] == name)
        frame = pd.read_parquet(root / ("samples-" + name + ".parquet"))
        index = pd.MultiIndex.from_arrays([pd.to_datetime(frame["session"]), frame["instrument"]],
                                         names=["datetime", "instrument"])
        pd.DataFrame({"score": frame["prediction"].to_numpy()}, index=index).to_parquet(
            root / ("fitted-state" + suffix) / "reference-scores.parquet")
        path = root / ("fitted-state" + suffix + "/manifest.json")
        bundle = json.loads(path.read_bytes())
        bundle.pop("evidence_sha256")
        bundle.update(**AUTHORITY, schema_version="qtrade.qlib-restore-bundle.v1",
                      state="AWAITING_INDEPENDENT_RESTORE", model_activated=False,
                      historical_pit_certified=False,
                      source_snapshot_sha256=spec["data_binding"]["source_snapshot_sha256"],
                      code_revision=spec["source_revision"], packages=spec["runtime"]["packages"],
                      reference_start=segment["start"], reference_end=segment["end"],
                      handler_start=spec["segments"][0]["start"], reference_rows=len(frame))
        bundle["files"] = {name: file_hash(path.parent / name) for name in (
            "params.pkl", "dataset", "reference-features.parquet", "reference-scores.parquet")}
        bundle = signed(bundle)
        write(path, bundle)
        write(root / ("independent-restore" + suffix + ".json"), signed({
            **AUTHORITY,
            "bundle_sha256": bundle["evidence_sha256"], "model_activated": False,
            "fitted_processors_unchanged": True, "fit_methods_forbidden": True,
            "schema_version": "qtrade.qlib-independent-restore.v1",
            "state": "PARITY_VERIFIED_NOT_ACTIVATED", "feature_count": 158,
            "official_loader": "qlib.workflow.online.update.RMDLoader",
            "handler_init_type": "DataHandlerLP.IT_LS", "max_absolute_score_difference": 0,
            **{key: bundle[key] for key in ("reference_start", "reference_end", "handler_start",
                                            "reference_rows")},
            "fixture_not_native_evidence": True}))
    write(root / "diagnostics.json", model.build_diagnostics(root, spec["segments"],
                                                            spec["purged_train"]))
    write(root / "specification.json", spec)
    # Explicit synthetic fixture only; production retains the fixed 100x64 scope pin.
    monkeypatch.setattr(model, "BASELINE_SCOPE_SHA256", digest(
        {key: spec[key] for key in model.BASELINE_SCOPE_FIELDS}))
    manifest.update(schema_version=model.SCHEMA, specification_sha256=digest(spec))
    write(root / "manifest.json", manifest)
    return root, reseal_manifest(root)


def test_fixed_recipe_changes_only_learning_labels_and_keeps_old_schema_strict(cszscore_archive):
    root, manifest = cszscore_archive
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    model.verify_model_archive(root, specification_sha256=manifest["specification_sha256"])
    assert before == {path: path.read_bytes() for path in before}
    assert model.MODEL == old_model.MODEL and model.FIT == old_model.FIT
    assert model.OVERRIDES["learn_processors"] != old_model.OVERRIDES["learn_processors"]
    assert old_model.OVERRIDES["learn_processors"] == ["DropnaLabel"]
    with pytest.raises(ValueError, match="SPEC_IDENTITY"):
        old_model.verify_model_archive(root, specification_sha256=manifest["specification_sha256"])


@pytest.mark.parametrize("change", ["train_label", "holdout_label", "label_endpoint",
                                    "diagnostic", "valid_restore", "recipe", "hyperparameter"])
def test_resealed_changes_cannot_hide_learning_or_restore_drift(cszscore_archive, change):
    root, manifest = cszscore_archive
    if change in {"train_label", "holdout_label", "label_endpoint"}:
        path = root / ("samples-valid.parquet" if change == "holdout_label"
                       else "samples-train.parquet")
        frame = pd.read_parquet(path)
        if change == "label_endpoint":
            frame.loc[0, "label_exit_session"] = "2099-01-01"
        else:
            frame.loc[0, "learned_label"] = 5
        frame.to_parquet(path, index=False)
    elif change == "diagnostic":
        path = root / "diagnostics.json"
        value = json.loads(path.read_bytes())
        value["test_used_for_selection"] = True
        write(path, value)
    elif change == "valid_restore":
        path = root / "independent-restore-valid.json"
        value = json.loads(path.read_bytes())
        value.pop("evidence_sha256")
        value["fit_methods_forbidden"] = False
        write(path, signed(value))
    else:
        path = root / "specification.json"
        spec = json.loads(path.read_bytes())
        if change == "recipe":
            spec["recipe_id"] += "-tuned"
        else:
            spec["model"]["lambda_l1"] = 0
        write(path, spec)
        manifest["specification_sha256"] = digest(spec)
        write(root / "manifest.json", manifest)
    reseal_manifest(root)
    with pytest.raises(ValueError):
        model.verify_model_archive(root, specification_sha256=manifest["specification_sha256"])


def test_holdout_values_do_not_enter_training_transform_or_valid_report(cszscore_archive):
    root, manifest = cszscore_archive
    original = json.loads((root / "diagnostics.json").read_bytes())
    path = root / "samples-test.parquet"
    frame = pd.read_parquet(path)
    frame["label"] *= 100
    frame["prediction"] *= -100
    frame.to_parquet(path, index=False)
    reseal_manifest(root)
    spec = json.loads((root / "specification.json").read_bytes())
    assert model.build_diagnostics(root, spec["segments"], spec["purged_train"]) == original
    with pytest.raises(ValueError, match="RESTORED_SAMPLE_PREDICTION_MISMATCH"):
        model.verify_model_archive(root, specification_sha256=manifest["specification_sha256"])


@pytest.mark.parametrize("segment", ["valid", "test"])
def test_resealed_holdout_predictions_must_match_independently_restored_scores(
    cszscore_archive, segment,
):
    root, manifest = cszscore_archive
    path = root / ("samples-" + segment + ".parquet")
    frame = pd.read_parquet(path)
    frame.loc[0, "prediction"] += 1
    frame.to_parquet(path, index=False)
    if segment == "valid":
        spec = json.loads((root / "specification.json").read_bytes())
        write(root / "diagnostics.json", model.build_diagnostics(
            root, spec["segments"], spec["purged_train"]))
    reseal_manifest(root)
    with pytest.raises(ValueError, match="RESTORED_SAMPLE_PREDICTION_MISMATCH"):
        model.verify_model_archive(root, specification_sha256=manifest["specification_sha256"])


@pytest.mark.parametrize("fault", ["bundle_file", "proof_range", "proof_state", "proof_parity",
                                  "scope", "id"])
def test_resealed_restore_evidence_and_predeclared_scope_remain_bound(cszscore_archive, fault):
    root, manifest = cszscore_archive
    if fault == "bundle_file":
        (root / "fitted-state-valid/params.pkl").write_bytes(b"CHANGED_NONEXECUTABLE_FIXTURE")
    elif fault in {"scope", "id"}:
        path = root / "specification.json"
        spec = json.loads(path.read_bytes())
        if fault == "scope":
            spec["instruments"][0] = "SH600002"
        else:
            spec["experiment_id"] = "different-experiment"
        write(path, spec)
        manifest["specification_sha256"] = digest(spec)
        write(root / "manifest.json", manifest)
    else:
        path = root / "independent-restore-valid.json"
        proof = json.loads(path.read_bytes())
        proof.pop("evidence_sha256")
        if fault == "proof_range":
            proof["reference_start"] = "2019-01-01"
        elif fault == "proof_parity":
            proof["max_absolute_score_difference"] = 1
        else:
            proof["state"] = "FAILED"
        write(path, signed(proof))
    reseal_manifest(root)
    with pytest.raises(ValueError):
        model.verify_model_archive(root, specification_sha256=manifest["specification_sha256"])


def test_valid_report_preserves_constant_ic_reason_and_raw_endpoint_purge(cszscore_archive):
    root, _ = cszscore_archive
    report = json.loads((root / "diagnostics.json").read_bytes())
    assert report["training"]["constant_prediction"]
    assert report["training"]["learned_label"]["std_ddof0"] > 0
    assert report["valid"]["days"][0]["correlation_reason"] == "INSUFFICIENT_PAIRS"
    assert report["valid"]["days"][-1]["label_reason"] == "SEGMENT_ENDPOINT_PURGED"
    assert report["valid"]["summary"]["ic"]["mean"] is None
    assert report["test_used_for_selection"] is False


def test_engine_adapter_is_private_and_binds_new_verifier_sources():
    original_sources = deepcopy(old_portfolio._source_names(old_model.KIND))
    first, second = portfolio._engine(), portfolio._engine()
    assert first is not second and first.qlib_model is model
    assert old_portfolio.qlib_model is old_model
    assert old_portfolio._source_names(old_model.KIND) == original_sources
    assert "src/qtrade/research/qlib_alpha158_cszscore.py" in first._source_names(model.KIND)
    assert "src/qtrade/research/qlib_alpha158_cszscore.py" not in original_sources


def test_new_portfolio_inputs_preserve_raw_labels_and_versioned_model_origin(cszscore_archive):
    root, manifest = cszscore_archive
    spec = json.loads((root / "specification.json").read_bytes())
    span = [spec["segments"][1]["start"], spec["segments"][1]["end"]]
    engine = portfolio._engine()
    inputs = engine._qlib_inputs(parent_root=root, parent_sha=manifest["specification_sha256"],
                                 factor_ref=None, common_refs=[], span=span,
                                 budgets={"score_rows": 100, "score_bytes": 1000000},
                                 model_root=root, model_sha=manifest["specification_sha256"],
                                 guard=lambda: None)
    _, _, _, scores, labels, metadata = inputs
    assert scores.index.equals(labels.index)
    assert set(labels.dropna()) == {0.01, 0.03}
    assert metadata["model_ref"]["recipe_overrides"] == model.OVERRIDES
    assert metadata["range_role"] == "VALID_SELECTION_WINDOW"
    with pytest.raises(ValueError, match="SPEC_IDENTITY"):
        old_portfolio._qlib_inputs(parent_root=root,
                                   parent_sha=manifest["specification_sha256"], factor_ref=None,
                                   common_refs=[], span=span,
                                   budgets={"score_rows": 100, "score_bytes": 1000000},
                                   model_root=root, model_sha=manifest["specification_sha256"],
                                   guard=lambda: None)


def test_engine_rejects_uncontrolled_or_other_family_before_execution():
    with pytest.raises(ValueError, match="CONTROLLED_MODEL_PORTFOLIO"):
        portfolio.run_signal_portfolio(signal_kind=model.KIND, execution_context_mode="legacy")


def test_fixed_production_baseline_rejects_unrelated_old_archive(verifier_archive):
    root, _ = verifier_archive
    with pytest.raises(ValueError, match="SPEC_IDENTITY"):
        model.load_baseline(root)


def test_real_native_cszscore_train_scope_preserves_holdouts_and_features():
    pytest.importorskip("qlib", reason="actual native label processor requires Qlib 0.9.7")
    from qtrade.research.qlib_alpha158_label_processors import TrainOnlyCSZScoreNorm

    index = pd.MultiIndex.from_product([pd.date_range("2020-01-01", periods=3),
                                       ["SH600000", "SH600001", "SH600002"]],
                                      names=["datetime", "instrument"])
    frame = pd.DataFrame({("feature", "F"): np.arange(9.0),
                          ("label", "L"): [0.01, 0.03, -0.02, 0.05, 0.06, -0.04, 1, 2, 3]},
                         index=index)
    processor = TrainOnlyCSZScoreNorm("2020-01-01", "2020-01-02")
    before = frame.copy(deep=True)
    result = processor(frame)
    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_frame_equal(result["feature"], before["feature"])
    pd.testing.assert_frame_equal(result.loc["2020-01-03"], before.loc["2020-01-03"])
    altered = before.copy(deep=True)
    altered.loc["2020-01-03", "label"] *= 1000
    pd.testing.assert_frame_equal(processor(altered).loc[:"2020-01-02"],
                                  result.loc[:"2020-01-02"])
    assert not processor.is_for_infer()


def test_real_native_new_recipe_fits_train_and_restores_both_holdouts(tmp_path, monkeypatch):
    pytest.importorskip("qlib", reason="actual Alpha158/LGBModel/RMDLoader require Qlib 0.9.7")
    pytest.importorskip("lightgbm")
    root, db, symbols, chosen = native_ready(tmp_path / "input")
    baseline_root = tmp_path / "original-native-baseline"
    original = old_model.fit_qlib_model(version_root=root, data_database=db, instruments=symbols,
                                      segments=chosen, budgets=budgets(total_seconds=300),
                                      output_root=baseline_root, source_revision="a" * 40)
    baseline_spec = json.loads((baseline_root / "specification.json").read_bytes())
    # Explicit synthetic engineering fixture only. Production entry has no
    # baseline override and accepts only the predeclared original 100x64 archive.
    monkeypatch.setattr(model, "BASELINE_ID", original["experiment_id"])
    monkeypatch.setattr(model, "BASELINE_SHA256", original["specification_sha256"])
    monkeypatch.setattr(model, "BASELINE_SCOPE_SHA256", digest(
        {key: baseline_spec[key] for key in model.BASELINE_SCOPE_FIELDS}))
    monkeypatch.setattr(model, "load_baseline", lambda selected: (
        baseline_spec, old_model.verify_model_archive(
            selected, specification_sha256=original["specification_sha256"])))
    output = tmp_path / "new-native-recipe"
    result = model.fit_qlib_model(version_root=root, data_database=db, baseline_root=baseline_root,
                                 budgets=budgets(total_seconds=300), output_root=output,
                                 source_revision="b" * 40)
    model.verify_model_archive(output, specification_sha256=result["specification_sha256"])
    for suffix in ("", "-valid"):
        proof = json.loads((output / ("independent-restore" + suffix + ".json")).read_bytes())
        assert proof["fit_methods_forbidden"] and proof["fitted_processors_unchanged"]
        assert proof["max_absolute_score_difference"] == 0
    old_state = json.loads((baseline_root / "processor.json").read_bytes())
    new_state = json.loads((output / "processor.json").read_bytes())
    for key in ("mean", "scale", "fit_index_sha256", "fit_rows"):
        assert new_state[key] == old_state[key]
    report = json.loads((output / "diagnostics.json").read_bytes())
    assert report["training"]["learned_label"]["std_ddof0"] > 0
    assert report["test_used_for_selection"] is False
