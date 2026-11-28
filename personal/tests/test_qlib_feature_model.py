"""Bounded archive invariants plus actual native fit/predict/no-refit integration.

The manual verifier fixture is explicitly not a fitted model. Only tests with
the native marker in their name execute actual Alpha158/LightGBM and RMDLoader.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import qlib_feature_model as model
from qtrade.research.data_versions import SCHEMA, DataVersionCatalog, content_id, file_hash
from qtrade.research.workflow import digest


def budgets(**changes):
    return {"feature_cells": 64 * 100 * 158, "feature_bytes": 64 * 1024**2,
            "max_peak_rss_bytes": 4 * 1024**3, "total_seconds": 180,
            "output_bytes": 64 * 1024**2, "minimum_free_bytes": 1, **changes}


def segments(days):
    return [{"name": "train", "start": days[0], "end": days[3]},
            {"name": "valid", "start": days[4], "end": days[5]},
            {"name": "test", "start": days[6], "end": days[7]}]


@pytest.mark.parametrize("change", [{"feature_cells": 64 * 100 * 158 + 1},
                                    {"total_seconds": 0}, {"feature_bytes": True}])
def test_explicit_bounded_pilot_budgets(change):
    with pytest.raises(ValueError):
        model._budgets(budgets(**change))


def test_train_label_endpoint_is_purged_before_validation_not_a_shifted_signal():
    days = pd.bdate_range("2020-01-02", periods=10).strftime("%Y-%m-%d").tolist()
    _, train = model._plan(segments(days), days)
    assert train == {"start": days[0], "end": days[2], "label_endpoint_max": days[3]}
    with pytest.raises(ValueError, match="PARTITION"):
        model._plan([{**row, "start": days[0]} for row in segments(days)], days)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


def reseal_manifest(root):
    value = json.loads((root / "manifest.json").read_bytes())
    value["files"] = [model.archive._file_entry(path, root) for path in sorted(root.rglob("*"))
                      if path.is_file() and path != root / "manifest.json"]
    write(root / "manifest.json", value)
    return value


@pytest.fixture
def verifier_archive(tmp_path):
    """Physical schema/stat replay fixture; binaries deliberately are not pickle."""
    root = tmp_path / "verifier-only-not-native"
    root.mkdir()
    days = pd.bdate_range("2020-01-02", periods=10).strftime("%Y-%m-%d").tolist()
    selected = segments(days)
    _, train = model._plan(selected, days)
    feature_order = [f"F{i}" for i in range(158)]
    counts, hashes, frames = {}, {}, []
    for row in selected:
        records = []
        for day in days[days.index(row["start"]):days.index(row["end"]) + 1]:
            for j, symbol in enumerate(["SH600000", "SH600001"]):
                pos = days.index(day)
                records.append({"session": day, "instrument": symbol,
                                **{f"feature_{i:03d}": np.float32(pos + j / 2 + i / 100)
                                   for i in range(158)},
                                "label": 0.01 if day < row["end"] else np.nan,
                                "label_exit_session": days[pos + 1], "signal_close": 10.0,
                                "signal_eligible": True, "prediction": 0.001})
        frame = pd.DataFrame(records)
        frame.to_parquet(root / ("samples-" + row["name"] + ".parquet"), index=False)
        index = pd.MultiIndex.from_arrays([pd.to_datetime(frame["session"]), frame["instrument"]])
        counts[row["name"]], hashes[row["name"]] = len(frame), model._index_hash(index)
        frames.append(frame)
    all_rows = pd.concat(frames, ignore_index=True)
    fitting = all_rows[all_rows["session"].between(train["start"], train["end"])]
    x = fitting[[f"feature_{i:03d}" for i in range(158)]].to_numpy()
    index = pd.MultiIndex.from_arrays([pd.to_datetime(fitting["session"]), fitting["instrument"]])
    processor = {"processor_sha256": "a" * 64, "mean": model._finite_values(np.nanmean(x, axis=0)),
                 "scale": model._finite_values(np.nanstd(x, axis=0)), "ignore": [False] * 158,
                 "fit_rows": len(x), "fit_index_sha256": model._index_hash(index)}
    write(root / "processor.json", processor)
    spec = {**AUTHORITY, "schema_version": model.SCHEMA, "kind": model.KIND,
            "model_activation": False, "paper_admission": False,
            "portfolio_execution_performed": False,
            "official_recipe": model.OFFICIAL_RECIPE, "recipe_overrides": model.OVERRIDES,
            "model": model.MODEL, "fit": model.FIT, "label": model.LABEL,
            "data_binding": {"manifest_sha256": "b" * 64}, "feature_order": feature_order,
            "calendar": days, "calendar_sha256": digest(days), "segments": selected,
            "purged_train": train, "budgets": budgets(), "sample_counts": counts,
            "sample_index_sha256": hashes, "train_fit_index_sha256": model._index_hash(index)}
    write(root / "specification.json", spec)
    for name in ("params.pkl", "dataset", "reference-features.parquet", "reference-scores.parquet"):
        path = root / "fitted-state" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"VERIFIER_FIXTURE_NOT_A_FITTED_MODEL_OR_EXECUTABLE_PICKLE")
    bundle = signed({"processor_sha256": "a" * 64, "feature_order": feature_order,
                     "data_sha256": "b" * 64})
    write(root / "fitted-state/manifest.json", bundle)
    write(root / "independent-restore.json", signed({"bundle_sha256": bundle["evidence_sha256"],
          "model_activated": False, "fitted_processors_unchanged": True,
          "fit_methods_forbidden": True, "fixture_not_native_evidence": True}))
    manifest = {**AUTHORITY, "schema_version": model.SCHEMA, "kind": model.KIND,
                "state": "FITTED_RESEARCH_ONLY", "specification_sha256": digest(spec),
                "prediction_rows": len(all_rows), "model_activation": False,
                "paper_admission": False, "portfolio_execution_performed": False, "files": []}
    write(root / "manifest.json", manifest)
    return root, reseal_manifest(root)


def test_read_only_verifier_never_executes_binaries(verifier_archive):
    root, manifest = verifier_archive
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert model.verify_model_archive(root, specification_sha256=manifest["specification_sha256"])
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize("change", ["columns", "index", "train", "processor", "endpoint"])
def test_resealed_physical_files_cannot_hide_semantic_drift(verifier_archive, change):
    root, manifest = verifier_archive
    path = root / "samples-train.parquet"
    frame = pq.read_table(path).to_pandas()
    if change == "columns":
        cols = frame.columns.tolist()
        cols[2], cols[3] = cols[3], cols[2]
        frame = frame[cols]
    elif change == "index":
        frame.loc[0, "instrument"] = "SH600002"
    elif change == "train":
        frame.loc[0, "feature_000"] += 10
    elif change == "endpoint":
        frame.loc[0, "label_exit_session"] = "2099-01-01"
    else:
        value = json.loads((root / "processor.json").read_bytes())
        value["mean"][0] += 1
        write(root / "processor.json", value)
    frame.to_parquet(path, index=False)
    reseal_manifest(root)
    with pytest.raises(ValueError):
        model.verify_model_archive(root, specification_sha256=manifest["specification_sha256"])


def test_future_feature_changes_do_not_change_replayed_training_statistics(verifier_archive):
    root, manifest = verifier_archive
    path = root / "samples-test.parquet"
    frame = pq.read_table(path).to_pandas()
    frame.loc[:, [f"feature_{i:03d}" for i in range(158)]] *= 100
    frame.to_parquet(path, index=False)
    reseal_manifest(root)
    model.verify_model_archive(root, specification_sha256=manifest["specification_sha256"])


def native_ready(tmp_path, *, future_scale=1):
    """Genuine finite synthetic READY provider, independently sealed/admitted."""
    days = pd.bdate_range("2019-01-02", periods=110).strftime("%Y-%m-%d").tolist()
    symbols = ["SH600000", "SH600001", "SH600002"]
    stage = tmp_path / "stage"
    (stage / "provider/calendars").mkdir(parents=True)
    (stage / "provider/instruments").mkdir()
    for name in ("day.txt", "day_future.txt"):
        (stage / "provider/calendars" / name).write_text("\n".join(days) + "\n")
    for name in ("all.txt", "workflow_supported.txt"):
        (stage / "provider/instruments" / name).write_text(
            "".join(f"{s}\t{days[0]}\t{days[-2]}\n" for s in symbols))
    for number, symbol in enumerate(symbols):
        k = np.arange(len(days), dtype=float)
        close = 20 + number + k * 0.04 + np.sin(k * (0.2 + number * 0.07))
        close[84:] *= future_scale
        volume = 100000 + k * 31 + np.cos(k * 0.3 + number) * 1000
        fields = {"open": close * 0.99, "high": close * 1.03, "low": close * 0.97,
                  "close": close, "vwap": close * 1.01, "volume": volume,
                  "factor": np.ones_like(close)}
        directory = stage / "provider/features" / symbol.lower()
        directory.mkdir(parents=True)
        for field, data in fields.items():
            data[-1] = np.nan
            np.array([0.0, *data], dtype="<f4").tofile(directory / (field + ".day.bin"))
    codes = [s[2:] for s in symbols]
    write(stage / "dataset.json", signed({**AUTHORITY, "end": days[-2],
          "accepted_symbols": len(codes), "stocks": [{"symbol": s, "end": days[-2]} for s in codes],
          "incremental": {"current_symbols": codes}}))
    write(stage / "preparation-request.json", signed({"synthetic": True}))
    files = {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob("*") if p.is_file()}
    write(stage / "provider-reload.json", signed({**AUTHORITY,
          "schema_version": "qtrade.qlib-provider-reload.v1",
          "dataset_sha256": files["dataset.json"], "checked_current_symbols": len(codes),
          "provider_sha256": content_id({k: v for k, v in files.items()
                                          if k.startswith("provider/")}, {}),
          "actual_end": days[-2], "checks_passed": True,
          "placeholder_all_missing": True, "unknown_current_prices_missing": True}))
    files["provider-reload.json"] = file_hash(stage / "provider-reload.json")
    binding = {"source_snapshot_sha256": digest({"synthetic": future_scale})}
    identity = content_id(files, binding)
    write(stage / "version.json", signed({**AUTHORITY, "schema_version": SCHEMA,
          "version_id": identity, "state": "RESEARCH_READY_QUALIFIED_SUBSET", "frequency": "day",
          "historical_pit_certified": False, "external_execution_ready": False,
          "created_at": datetime.now(UTC).isoformat(), "actual_end": days[-2],
          "current_symbols": codes, "historical_symbols": codes, "blocked_symbols": [],
          "calendar_boundaries": [days[-1]], "files": files, "bindings": binding}))
    archive_root = tmp_path / "data"
    root = archive_root / "versions" / identity
    root.parent.mkdir(parents=True)
    stage.rename(root)
    database = tmp_path / "data.sqlite"
    DataVersionCatalog(database, archive_root).admit(identity, now=datetime.now(UTC))
    chosen = [{"name": "train", "start": days[70], "end": days[83]},
              {"name": "valid", "start": days[84], "end": days[91]},
              {"name": "test", "start": days[92], "end": days[99]}]
    return root, database, symbols, chosen


def test_synthetic_native_provider_has_a_real_full_ready_admission(tmp_path):
    root, db, symbols, chosen = native_ready(tmp_path)
    binding = model.ready_dataset(root, db)
    assert binding["supported_symbols"] == len(symbols)
    assert chosen[-1]["end"] <= binding["actual_end"]


def test_real_native_alpha158_lgbm_fit_predict_restore_and_train_only_state(tmp_path):
    pytest.importorskip("qlib", reason="genuine native fit/predict requires Qlib 0.9.7")
    pytest.importorskip("lightgbm")
    states = []
    for number, scale in enumerate([1, 2]):
        root, db, symbols, chosen = native_ready(tmp_path / str(number), future_scale=scale)
        output = tmp_path / ("native-output-" + str(number))
        result = model.fit_qlib_model(version_root=root, data_database=db, instruments=symbols,
                                     segments=chosen, budgets=budgets(), output_root=output,
                                     source_revision="a" * 40)
        assert result["prediction_rows"] == 90 and result["state"] == "FITTED_RESEARCH_ONLY"
        model.verify_model_archive(output, specification_sha256=result["specification_sha256"])
        spec = json.loads((output / "specification.json").read_bytes())
        assert spec["purged_train"]["label_endpoint_max"] < chosen[1]["start"]
        proof = json.loads((output / "independent-restore.json").read_bytes())
        assert proof["fit_methods_forbidden"] and proof["fitted_processors_unchanged"]
        states.append(json.loads((output / "processor.json").read_bytes()))
        assert spec["model_activation"] is False and spec["fit"]["early_stopping_rounds"] == 0
    assert states[0] == states[1]  # Real holdout perturbation never enters processor fit.
