"""P4 causal-feature parity, fixed-model restore, ranking and clock regressions."""

from __future__ import annotations

import copy
import csv
import hashlib
import os
from datetime import datetime
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research import personal_forward_signals as original
from qtrade.research import personal_p4_forward as p4
from qtrade.research.personal_source_observations import canonical

NOW = datetime.fromisoformat("2026-11-14T08:00:00+00:00")


def write(path, value):
    path.write_bytes(canonical(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def bundle(tmp_path, monkeypatch, request):
    from qtrade.research.combinatorial_data import (
        _write_provider_calendars,
        _write_provider_symbol,
        normalize_quotes,
    )

    monkeypatch.setattr(p4, "clock_now", lambda: NOW)
    monkeypatch.setattr(original, "clock_now", lambda: NOW)
    options = getattr(request, "param", {})
    day = options.get("day", "2026-11-13")
    days = pd.bdate_range(end=day, periods=85).strftime("%Y-%m-%d").tolist()
    provider = tmp_path / "source-provider"
    future = pd.bdate_range(start=pd.Timestamp(day) + pd.offsets.BDay(), periods=3)
    _write_provider_calendars(provider, days, future.strftime("%Y-%m-%d").tolist())
    (provider / "instruments").mkdir()
    codes = [f"SH60000{number}" for number in range(7)]
    (provider / "instruments/all.txt").write_text(
        "".join(f"{code}\t{days[0]}\t{days[-1]}\n" for code in codes), encoding="ascii"
    )
    history = tmp_path / "data/daily"
    history.mkdir(parents=True)
    files, last = {}, {}
    for number, code in enumerate(codes):
        vendor = "sh." + code[2:]
        position = np.arange(len(days))
        close = 10 + number + position / (30 + number) + np.sin(position + number) / 10
        volume = 100000 + position * (1000 + number * 100) + np.cos(position) * 10000
        change_at = len(days) - 1 if options.get("action_on_signal_day") else 50
        factor = np.where(position >= change_at, 2.1 + number / 10, 2 + number / 10)
        daily = pd.DataFrame({
            "date": days, "instrument": vendor,
            "open": close - 0.05, "high": close + 0.2, "low": close - 0.2,
            "close": close, "volume": volume, "amount": close * volume,
            **{"hfq_" + name: value * factor for name, value in (
                ("open", close - 0.05), ("high", close + 0.2),
                ("low", close - 0.2), ("close", close),
            )},
            "raw_valid": True, "adjustment_valid": True,
            "buy_eligible": True, "sell_eligible": True,
            "candidate": True, "score_eligible": True,
            "label": 999999.0, "label_endpoint": "2099-01-01",
        })
        if number == 2:
            daily.loc[daily.index[-1], "amount"] *= 5  # Missing only VWAP0.
        if number == 6:
            daily.loc[daily.index[-1], "candidate"] = False
        path = history / (vendor + ".parquet")
        daily.to_parquet(path, index=False)
        files[vendor], last[vendor] = str(path), daily.iloc[-1].to_dict()
        _write_provider_symbol(provider, code, normalize_quotes(daily, days))
    return {
        "root": str(tmp_path), "feature_provider": str(provider),
        "history_files": files, "history_sessions": days,
        "last_rows": last, "manifest_pin": "a" * 64,
        "observed_at": day + "T08:00:00+00:00",
    }


@pytest.fixture
def frozen_model():
    model_root = os.environ.get("QTRADE_P4_MODEL_ROOT")
    feature_path = os.environ.get("QTRADE_P4_FEATURE_DEFINITION")
    if not model_root or not feature_path:
        pytest.skip("Set QTRADE_P4_MODEL_ROOT and QTRADE_P4_FEATURE_DEFINITION for saved-model QA")
    return p4.model_contract(Path(model_root) / "result.json", Path(feature_path))


def request_for(tmp_path, preparation, frozen_model):
    days = ["2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18",
            "2026-11-19", "2026-11-20", "2026-11-23"]
    calendar_pin = write(tmp_path / "calendar.json", days)
    source_pin = write(tmp_path / "manifest.json", {"source": "frozen-daily"})
    return {
        "schema_version": original.SCHEMA, "policy_id": p4.POLICY_ID,
        "model": frozen_model, "decision_session": "2026-11-16",
        "source": {
            "data_pin": "a" * 64, "last_expected_close": "2026-11-13",
            "state": "READY/FRESH", "ready_at": "2026-11-13T08:00:00+00:00",
            "used_inputs": {str(tmp_path / "manifest.json"): source_pin,
                            **preparation["used_inputs"]},
        },
        "calendar": {"path": str(tmp_path / "calendar.json"), "sha256": calendar_pin},
        "features": {"path": str(tmp_path / "prepared/features.parquet"),
                     "sha256": preparation["files"]["features.parquet"],
                     "source_data_pin": "a" * 64},
        "candidates": {"path": str(tmp_path / "prepared/candidates.json"),
                       "sha256": preparation["files"]["candidates.json"]},
    }


@pytest.mark.parametrize("bundle", [
    {"day": "2026-11-13"},
    {"day": "2026-10-08"},
    {"day": "2026-11-12", "action_on_signal_day": True},
], indirect=True, ids=["normal", "quarter-boundary", "corporate-action"])
def test_alpha158_matches_original_training_provider(bundle, tmp_path, monkeypatch):
    from qtrade.research.personal_p3_training import alpha158_on_existing_provider

    accessed_columns = []
    read = pd.read_parquet

    def tracked_read(path, *args, **kwargs):
        if str(path) in bundle["history_files"].values():
            accessed_columns.append(kwargs.get("columns"))
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", tracked_read)
    day = bundle["history_sessions"][-1]
    preparation = p4.prepare_bundle_features(bundle, day, tmp_path / "prepared")
    actual = read(tmp_path / "prepared/features.parquet")
    assert accessed_columns and all(columns == list(p4.FEATURE_COLUMNS)
                                    for columns in accessed_columns)
    assert preparation["future_label_rows_read"] == 0
    pins = {"daily/" + vendor + ".parquet": {"sha256": p4._pin(Path(path))}
            for vendor, path in bundle["history_files"].items()}
    expected, _ = alpha158_on_existing_provider(
        Path(bundle["feature_provider"]), tmp_path / "data",
        {"source_original_pins": pins, "calendar": bundle["history_sessions"]}, actual.index,
    )
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.shape == (7, 158)
    assert np.isnan(actual.loc[(pd.Timestamp(day), "SH600002"), "VWAP0"])
    assert not (Path(bundle["feature_provider"]) / "features/sh600000/alpha_vwap.day.bin").exists()


@pytest.mark.parametrize("mutation,reason", [
    (lambda bundle: bundle.update(observed_at="2026-11-15T00:00:00+00:00"), "AVAILABILITY_CLOCK"),
    (lambda bundle: bundle["history_sessions"].append("2026-11-16"), "CAUSAL_HISTORY_CALENDAR"),
    (lambda bundle: bundle["last_rows"]["sh.600000"].update(close=1), "LAST_ROW_BINDING"),
])
def test_bundle_clock_grid_and_row_binding(bundle, tmp_path, mutation, reason):
    mutation(bundle)
    with pytest.raises(ValueError, match=reason):
        p4.prepare_bundle_features(bundle, "2026-11-13", tmp_path / "prepared")


def test_changed_provider_rejected(bundle, tmp_path):
    path = Path(bundle["feature_provider"]) / "features/sh600000/close.day.bin"
    path.write_bytes(path.read_bytes()[:-4] + np.float32(123).tobytes())
    with pytest.raises(ValueError, match="PROVIDER_HISTORY_PARITY"):
        p4.prepare_bundle_features(bundle, "2026-11-13", tmp_path / "prepared")


def test_alpha158_source_allows_only_exact_newline_change(tmp_path, monkeypatch):
    import inspect

    from qtrade.research.qlib_core import features

    original_source = Path(inspect.getfile(import_module("qlib.contrib.data.loader")))
    normalized = original_source.read_bytes().replace(b"\r\n", b"\n")
    path = tmp_path / "loader.py"
    monkeypatch.setattr(features.inspect, "getfile", lambda module: str(path))
    path.write_bytes(normalized)
    lf = features.descriptor("alpha158")
    path.write_bytes(normalized.replace(b"\n", b"\r\n"))
    assert features.descriptor("alpha158") == lf
    assert lf["feature_version"] == p4.FEATURE_VERSION
    path.write_bytes(normalized + b"\n# Changed source\n")
    with pytest.raises(ValueError, match="ALPHA158_SOURCE"):
        features.descriptor("alpha158")


def test_independent_prepare_retains_source_lifecycle_qualification(bundle, tmp_path):
    source = tmp_path / "data"
    days = bundle["history_sessions"]
    contract_pin = write(source / "contract.json", {
        "sessions": days, "end": days[-1], "dataset_id": "synthetic-fixed-pool",
    })
    manifest_pin = write(source / "manifest.json", {
        "contract_sha256": contract_pin, "dataset_id": "synthetic-fixed-pool",
        "files": {"daily/" + code + ".parquet": {
            "bytes": Path(path).stat().st_size, "sha256": p4._pin(Path(path)),
        } for code, path in bundle["history_files"].items()},
    })
    rows = [{
        "instrument": code, "session": days[-1], "raw_source_present": "True",
        "raw_tradestatus_lexeme": "1", "raw_isST_lexeme": "0",
        "panel_buy_eligible": "True", "ipo_date": "1999-11-10",
        **{"raw_" + name + "_lexeme": str(row[name])
           for name in ("open", "high", "low", "close")},
    } for code, row in bundle["last_rows"].items()]
    latest = tmp_path / "latest.csv"
    with latest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lifecycle_pin = write(tmp_path / "lifecycle.json", {
        "fixed_mainboard_members": len(rows), "excluded_candidate_rows": [],
    })
    calendar_pin = write(tmp_path / "boundary.json", [
        "2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18",
    ])
    request = {
        "data_root": str(source), "session": days[-1],
        "contract_sha256": contract_pin, "manifest_sha256": manifest_pin,
        "latest_csv": str(latest), "latest_csv_sha256": p4._pin(latest),
        "lifecycle": str(tmp_path / "lifecycle.json"), "lifecycle_sha256": lifecycle_pin,
        "boundary_calendar": {"path": str(tmp_path / "boundary.json"),
                              "sha256": calendar_pin},
        "source_revision": "c430ed9bf51cd23fb8f23ae73e8a1e4f6a4c1df4",
    }
    result = p4.prepare_forward_features(request, tmp_path / "independent")
    frame = pd.read_parquet(result["feature_path"])
    candidates, _ = original.read_pinned(Path(result["candidate_path"]))
    assert frame.shape == (7, 158)
    assert result["source_data_pin"] == contract_pin
    assert next(row for row in candidates if row["instrument"] == "SH600006")[
        "state"] == "INELIGIBLE"
    assert result["model_fit_count"] == result["processor_fit_count"] == 0


def test_saved_native_model_scores_and_top3_top5_match(bundle, frozen_model, tmp_path, monkeypatch):
    from qtrade.research import library_models
    from qtrade.research.qlib_core.models import TrainOnlyModel

    def no_fit(*args, **kwargs):
        raise AssertionError("forward fitting is forbidden")

    monkeypatch.setattr(library_models, "_fit", no_fit)
    monkeypatch.setattr(TrainOnlyModel, "fit", no_fit)
    processors = import_module("qlib.data.dataset.processor")
    monkeypatch.setattr(processors.ZScoreNorm, "fit", no_fit)
    monkeypatch.setattr(import_module("lightgbm"), "train", no_fit)
    prepared = p4.prepare_bundle_features(bundle, "2026-11-13", tmp_path / "prepared")
    request = request_for(tmp_path, prepared, frozen_model)
    actual = p4.archive_forward(request, tmp_path / "signals")
    assert actual["state"] == "READY", actual
    frame = pd.read_parquet(request["features"]["path"])
    state = library_models._arrays(Path(frozen_model["root"]) / "processor-state.npz",
                                    {"mean", "scale", "ignore"})
    # The original native handler initializes saved processors with IT_LS, which
    # applies their state without fitting. This exercises a separate normal entry.
    norm = processors.ZScoreNorm(fields_group="feature", fit_start_time="2024-01-02",
                                fit_end_time="2026-06-30")
    norm.cols = pd.MultiIndex.from_product([["feature"], frame.columns])
    norm.mean_train, norm.std_train, norm.ignore = state["mean"], state["scale"], state["ignore"]
    handler_type = import_module("qlib.data.dataset.handler").DataHandlerLP
    handler = handler_type(
        data_loader=import_module("qlib.data.dataset.loader").StaticDataLoader(
            pd.concat({"feature": frame}, axis=1)),
        init_data=False, infer_processors=[norm, processors.Fillna(fields_group="feature")],
        learn_processors=[],
    )
    with import_module("joblib").parallel_backend("sequential", n_jobs=1):
        handler.setup_data(init_type=handler.IT_LS)
    dataset = import_module("qlib.data.dataset").DatasetH(
        handler=handler, segments={"forward": ["2026-11-13", "2026-11-13"]})
    native = import_module("qlib.contrib.model.gbdt").LGBModel()
    native.model = import_module("lightgbm").Booster(
        model_file=str(Path(frozen_model["root"]) / "model.txt")
    )
    expected = native.predict(dataset, segment="forward")
    actual_scores = pd.Series({row["instrument"]: row["score"] for row in actual["predictions"]})
    np.testing.assert_array_equal(actual_scores.to_numpy(), expected.to_numpy())
    eligible = [row for row in actual["predictions"] if row["state"] == "ELIGIBLE"]
    expected_order = sorted(eligible, key=lambda row: (
        -float(expected.loc[(pd.Timestamp("2026-11-13"), row["instrument"])]), row["instrument"]
    ))
    ranked = sorted(eligible, key=lambda row: row["rank"])
    for size in (3, 5):
        assert [row["instrument"] for row in ranked[:size]] == [
            row["instrument"] for row in expected_order[:size]
        ]
    assert actual["feature_set_id"] == "alpha158"
    assert actual["model"]["inference_runtime"] == p4._runtime()
    assert actual["model_fit_count"] == actual["processor_fit_count"] == 0
    assert actual["label"]["endpoint_session"] == "2026-11-23"
    assert p4.archive_forward(copy.deepcopy(request), tmp_path / "signals") == actual


@pytest.mark.parametrize("mutation,reason", [
    (lambda request: request.update(decision_session="2026-11-17"), "STALE_OR_GAPPED"),
    (lambda request: request["model"].update(training_id="0" * 64), "FROZEN_MODEL_IDENTITY"),
    (lambda request: request["features"].update(source_data_pin="0" * 64), "FEATURE_SOURCE"),
])
def test_publication_model_and_clock_guards(bundle, frozen_model, tmp_path, mutation, reason):
    preparation = p4.prepare_bundle_features(bundle, "2026-11-13", tmp_path / "prepared")
    request = request_for(tmp_path, preparation, frozen_model)
    mutation(request)
    result = p4.archive_forward(request, tmp_path / "signals")
    assert result["state"] == "NOT_READY"
    assert any(reason in code for code in result["reasons"])
    assert not (tmp_path / "signals/signals").exists()


def test_finish_after_open_cannot_publish(bundle, frozen_model, tmp_path, monkeypatch):
    preparation = p4.prepare_bundle_features(bundle, "2026-11-13", tmp_path / "prepared")
    request = request_for(tmp_path, preparation, frozen_model)
    real_predict = p4.predict_frozen

    def late_predict(*args):
        scores = real_predict(*args)
        monkeypatch.setattr(original, "clock_now", lambda: datetime.fromisoformat(
            "2026-11-16T01:30:00+00:00"))
        return scores

    monkeypatch.setattr(p4, "predict_frozen", late_predict)
    result = p4.archive_forward(request, tmp_path / "signals")
    assert result["reasons"] == ["INFERENCE_FINISHED_AFTER_DECISION_OPEN"]


def test_tied_scores_have_instrument_order(bundle, frozen_model, tmp_path, monkeypatch):
    preparation = p4.prepare_bundle_features(bundle, "2026-11-13", tmp_path / "prepared")
    request = request_for(tmp_path, preparation, frozen_model)
    monkeypatch.setattr(p4, "predict_frozen", lambda request, rows: [
        {**row, "score": 0.1} for row in reversed(rows)])
    result = p4.archive_forward(request, tmp_path / "signals")
    rows = sorted((row for row in result["predictions"] if row["rank"]),
                  key=lambda row: row["rank"])
    assert [row["instrument"] for row in rows] == sorted(row["instrument"] for row in rows)
