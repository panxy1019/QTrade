from __future__ import annotations

import inspect
import shutil
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research import personal_p3_training as p3
from qtrade.research.combinatorial_data import (
    _write_provider_calendars,
    _write_provider_symbol,
    normalize_quotes,
)
from qtrade.research.qlib_core.contract import read_json, write_once


@pytest.fixture
def prepared(tmp_path: Path) -> tuple[Path, pd.DataFrame, pd.DataFrame, list[str]]:
    calendar = pd.bdate_range("2024-01-02", periods=70).strftime("%Y-%m-%d").tolist()
    codes = [f"SH600{number:03d}" for number in range(25)]
    index = pd.MultiIndex.from_product([pd.to_datetime(calendar), codes],
                                      names=["datetime", "instrument"])
    random = np.random.default_rng(42)
    factors = pd.DataFrame(random.normal(size=(len(index), 9)), index=index,
                           columns=[f"f{i}" for i in range(9)])
    factors.iloc[4, 2] = np.nan
    values = factors["f0"].to_numpy() * 0.02 + random.normal(size=len(index)) * 0.001
    endpoints = pd.Series(pd.NaT, index=index, dtype="datetime64[ns]")
    for number, day in enumerate(calendar[:-6]):
        endpoints.loc[pd.Timestamp(day)] = pd.Timestamp(calendar[number + 6])
    values[endpoints.isna().to_numpy()] = np.nan
    labels = pd.DataFrame({"raw_label": values, "label_endpoint": endpoints}, index=index)
    segments = {"train": [calendar[0], calendar[29]], "valid": [calendar[30], calendar[49]],
                "test": [calendar[50], calendar[-1]]}
    root = tmp_path / "parent"
    component = root / "component-preparation"
    component.mkdir(parents=True)
    frame = pd.concat({"feature": factors, "label": labels[["raw_label"]]}, axis=1)
    frame.to_parquet(component / "frame.parquet")
    labels[["raw_label"]].to_parquet(component / "raw-labels.parquet")
    labels[["label_endpoint"]].to_parquet(component / "label-endpoints.parquet")
    write_once(component / "prepared-views.json", {"spec": {"segments": segments}})
    write_once(root / "market-preparation.json", {
        "market_preparation_id": "synthetic-parent", "calendar": calendar,
        "source_root": str(tmp_path / "daily"), "source_original_pins": {}})
    return root, factors, labels, calendar


def test_four_fixed_configurations_and_create_only(prepared, tmp_path: Path) -> None:
    root, _, _, _ = prepared
    path = tmp_path / "config.json"
    config = p3.freeze_config(root, path)
    assert p3.load_config(path) == config
    assert list(config["matrix"]) == ["M1", "M2", "M3", "M4"]
    assert config["label"]["expression"] == "HFQ_OPEN(t+6)/HFQ_OPEN(t+1)-1"
    assert config["processor_recipe_id"] == "zscore_train_cs_rank_label_v1"
    assert config["live_trading_enabled"] is config["online_auto_retraining"] is False
    with pytest.raises(FileExistsError):
        p3.freeze_config(root, path)


def test_folds_reject_overlap_and_duplicate_ids(prepared) -> None:
    root, _, _, _ = prepared
    segments = read_json(root / "component-preparation/prepared-views.json")["spec"]["segments"]
    fold = {"id": "test", "segments": segments}
    with pytest.raises(ValueError, match="DUPLICATE_FOLD"):
        p3.validate_folds([fold, fold])
    segments["valid"][0] = segments["train"][1]
    with pytest.raises(ValueError, match="SEGMENT_OVERLAP"):
        p3.validate_folds([fold])


def test_quarterly_fold_clocks_and_no_overlap() -> None:
    calendar = pd.bdate_range("2024-01-01", "2026-10-29").strftime("%Y-%m-%d").tolist()
    folds = p3.quarterly_folds(calendar, "2024-01-02", "2025-01-02", "2026-10-29")
    assert len(folds) == 8
    assert folds[0]["segments"]["train"][1] == "2024-09-30"
    assert folds[0]["segments"]["valid"] == ["2024-10-01", "2024-12-31"]
    assert folds[-1]["segments"]["test"][1] == "2026-10-29"
    assert all(a["segments"]["test"][1] < b["segments"]["test"][0]
               for a, b in zip(folds, folds[1:], strict=False))
    with pytest.raises(ValueError, match="INSUFFICIENT"):
        p3.quarterly_folds(calendar, "2024-01-02", "2024-04-01", "2024-06-30")


def test_train_endpoint_purge_does_not_remove_unmatured_inference(prepared) -> None:
    root, factors, labels, calendar = prepared
    fold = {"id": "test", "segments": read_json(
        root / "component-preparation/prepared-views.json")["spec"]["segments"]}
    views, spec = p3.fold_views(factors, labels, fold)
    assert len(views["score_index"]) == len(factors)
    assert len(views["fit_frame"]) == 24 * 25
    assert views["label_endpoints"].reindex(views["fit_frame"].index).max() <= pd.Timestamp(
        spec["segments"]["train"][1])
    assert pd.Timestamp(calendar[-1]) in views["score_index"].get_level_values("datetime")
    assert views["frame"]["label"].dropna().index.equals(views["fit_frame"].index)


def test_head_selection_precedes_missing_labels_and_segment_clock(prepared) -> None:
    root, factors, labels, calendar = prepared
    scores = factors["f0"].copy()
    first = pd.Timestamp(calendar[30])
    top = scores.xs(first).sort_values(ascending=False).head(5).index
    labels.loc[(first, top), "raw_label"] = np.nan
    segments = read_json(root / "component-preparation/prepared-views.json")["spec"]["segments"]
    daily, stability = p3.signal_diagnostics(scores, labels, segments, calendar)
    selected = daily.loc[(daily["date"] == calendar[30]) & (daily["topn"] == 5)].iloc[0]
    assert selected["head_missing_labels"] == 5
    assert selected["head_mature_labels"] == 0
    last_valid = daily.loc[(daily["date"] == calendar[49]) & (daily["topn"] == 5)].iloc[0]
    assert last_valid["head_mature_labels"] == 0
    assert len(stability) == (70 - 3) * 3


def test_config_tamper_rejected(prepared, tmp_path: Path) -> None:
    root, _, _, _ = prepared
    path = tmp_path / "config.json"
    p3.freeze_config(root, path)
    path.write_text(path.read_text().replace('"live_trading_enabled":false',
                                             '"live_trading_enabled":true'))
    with pytest.raises(ValueError, match="CONFIG_ID"):
        p3.load_config(path)


@pytest.fixture
def feature_files(prepared, tmp_path: Path, monkeypatch):
    root, factors, _, _ = prepared
    config = tmp_path / "config.json"
    p3.freeze_config(root, config)
    random = np.random.default_rng(199)
    alpha = pd.DataFrame(random.normal(size=(len(factors), 158)), index=factors.index,
                         columns=[f"a{i}" for i in range(158)])
    monkeypatch.setattr(p3, "alpha158_on_existing_provider",
                        lambda *args: (alpha, {"synthetic_unit_feature_fixture": True}))
    features_root = tmp_path / "features"
    p3.prepare_features(config, features_root)
    return config, features_root


@pytest.mark.parametrize("identity", ["M1", "M2", "M3", "M4"])
def test_actual_qlib_fit_safe_restore_and_common_diagnostics(feature_files,
                                                          tmp_path: Path, identity: str) -> None:
    config, features_root = feature_files
    run = tmp_path / identity
    result = p3.train_model(config, features_root, identity, "first_round", run)
    assert result["model_fit_count"] == 1
    assert result["safe_restore_predictions_match"] is True
    assert result["fit_rows"] == 600
    assert result["last_fit_label_endpoint"] <= result["fold"]["segments"]["train"][1]
    assert (run / "model/processor-state.npz").is_file()
    diagnostic = p3.diagnose(config, features_root, [run], tmp_path / "diagnostic")
    assert diagnostic["common_score_rows"] == 1750
    assert len(pd.read_csv(tmp_path / "diagnostic/summary.csv")) == 9


def test_quarterly_config_reuses_same_feature_preparation(feature_files,
                                                       prepared, tmp_path: Path) -> None:
    _, features_root = feature_files
    root, _, _, calendar = prepared
    fold = {"id": "alternate", "segments": {
        "train": [calendar[0], calendar[24]], "valid": [calendar[25], calendar[39]],
        "test": [calendar[40], calendar[-1]]}}
    config = tmp_path / "alternate.json"
    p3.freeze_config(root, config, [fold])
    result = p3.train_model(config, features_root, "M1", "alternate", tmp_path / "alternate")
    assert result["fit_rows"] == 19 * 25


def test_parent_mutation_rejected_before_prepare(prepared, tmp_path: Path) -> None:
    root, _, _, _ = prepared
    config = tmp_path / "config.json"
    p3.freeze_config(root, config)
    with (root / "component-preparation/frame.parquet").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="PARENT_INPUT_CHANGED"):
        p3.prepare_features(config, tmp_path / "features")


@pytest.mark.parametrize("workers", [0, -1])
def test_invalid_worker_count_creates_no_preparation(prepared, tmp_path: Path,
                                                    workers: int) -> None:
    root, _, _, _ = prepared
    config = tmp_path / "config.json"
    p3.freeze_config(root, config)
    output = tmp_path / "invalid-preparation"
    with pytest.raises(ValueError, match="FEATURE_WORKERS"):
        p3.prepare_features(config, output, workers=workers)
    assert not output.exists()


def test_actual_alpha158_adapter_equals_separate_masked_vwap_provider(tmp_path: Path,
                                                                   monkeypatch) -> None:
    from qtrade.research import library_factors

    calendar = pd.bdate_range("2024-01-02", periods=75).strftime("%Y-%m-%d").tolist()
    codes = ["SH600001", "SH600002"]
    provider = tmp_path / "provider"
    future = pd.bdate_range(pd.Timestamp(calendar[-1]) + pd.Timedelta(days=1), periods=2)
    _write_provider_calendars(provider, calendar, future.strftime("%Y-%m-%d").tolist())
    (provider / "instruments").mkdir()
    (provider / "instruments/all.txt").write_text("".join(
        f"{code}\t{calendar[0]}\t{calendar[-1]}\n" for code in codes))
    source = tmp_path / "source"
    (source / "daily").mkdir(parents=True)
    parent = {"calendar": calendar, "source_original_pins": {}}
    originals = {}
    for number, code in enumerate(codes):
        price = np.linspace(10 + number, 14 + number, len(calendar))
        rows = pd.DataFrame({"date": calendar, "instrument": code, "close": price,
                             "open": price - 0.1, "high": price + 0.5, "low": price - 0.5,
                             "hfq_close": price * 2, "hfq_open": (price - 0.1) * 2,
                             "hfq_high": (price + 0.5) * 2, "hfq_low": (price - 0.5) * 2,
                             "volume": np.linspace(100000, 200000, len(calendar)),
                             "adjustment_valid": True, "buy_eligible": True,
                             "sell_eligible": True, "preclose": price - 0.05})
        rows["amount"] = rows["close"] * rows["volume"]
        rows.loc[rows.index[65], "amount"] *= 3  # Real source contradiction stays missing.
        _write_provider_symbol(provider, code, normalize_quotes(rows, calendar))
        name = "daily/" + code[:2].lower() + "." + code[2:] + ".parquet"
        rows.to_parquet(source / name)
        parent["source_original_pins"][name] = {"sha256": p3.file_hash(source / name)}
        originals[code] = rows
    native_loader = import_module("qlib.contrib.data.loader")
    monkeypatch.setitem(library_factors.NATIVE_SOURCES, "qlib.contrib.data.loader",
                        p3.file_hash(Path(inspect.getfile(native_loader))))
    index = pd.MultiIndex.from_product([pd.to_datetime(calendar[60:]), codes],
                                      names=["datetime", "instrument"])
    adapted, _ = p3.alpha158_on_existing_provider(provider, source, parent, index)
    parent_path = tmp_path / "parent.json"
    write_once(parent_path, parent)
    index_path = tmp_path / "native-index.parquet"
    pd.DataFrame({"synthetic_index_only": 0.0}, index=index).to_parquet(index_path)
    parallel_output = tmp_path / "parallel"
    parallel_output.mkdir()
    parallel, parallel_details = p3.parallel_alpha158(
        provider, source, parent_path, index_path, index, parallel_output, workers=2)
    pd.testing.assert_frame_equal(parallel, adapted, check_exact=True)
    assert parallel_details["worker_count"] == 2
    assert [part["rows"] for part in parallel_details["parts"]] == [15, 15]
    assert parallel.columns.tolist() == adapted.columns.tolist()
    assert parallel.isna().equals(adapted.isna())
    reference = tmp_path / "reference-provider"
    shutil.copytree(provider, reference)
    for code, rows in originals.items():
        p3.features.write_alpha_vwap(reference, code, rows, calendar)
    import_module("qlib").init(provider_uri=str(reference), region="cn", kernels=1,
                               expression_cache=None, dataset_cache=None,
                               joblib_backend="sequential")
    expected = p3.features.evaluate(reference, codes, index, p3.features.descriptor("alpha158"))
    pd.testing.assert_frame_equal(adapted, expected)
    assert pd.isna(adapted.loc[(pd.Timestamp(calendar[65]), codes[0]), "VWAP0"])
