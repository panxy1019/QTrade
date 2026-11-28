"""Isolated registry, label-independent scores and native expression acceptance."""

from __future__ import annotations

import importlib.util
import json
from copy import deepcopy
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.research import factor_evaluation as original_metrics
from qtrade.research import factor_library_evaluation as evaluation
from qtrade.research import library_factors as library
from qtrade.research.factor_registry import FactorRegistry, _seal, validate_definition
from qtrade.research.workflow import canonical

REVISION = "a" * 40


def test_reuses_original_database_transaction_and_persists_nine_immutable_refs(tmp_path):
    assert library.LibraryFactorRegistry.connect is FactorRegistry.connect
    registry = library.LibraryFactorRegistry(tmp_path / "library.db")
    refs = registry.register_library(source_revision=REVISION, now=datetime.now(UTC))
    assert len(refs) == 9
    assert registry.register_library(source_revision=REVISION, now=datetime.now(UTC)) == refs
    with registry.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM factor_definitions").fetchone()[0] == 9
    reader = library.LibraryFactorRegistry(registry.database, read_only=True)
    assert tuple(reader.get(ref)["alias"] for ref in refs) == library.ALIASES
    assert reader.get(refs[2])["numeric_policy"]["volatility"].startswith(
        "EXISTING_FLOAT_POPULATION")
    assert "DDOF1" in reader.get(refs[5])["numeric_policy"]
    for ref in refs[:3]:
        validate_definition(reader.get(ref))
    with pytest.raises(ValueError, match="REGISTRY_READ_ONLY"):
        reader.register_library(source_revision=REVISION, now=datetime.now(UTC))
    with pytest.raises(ValueError):
        reader.get({**refs[-1], "factor_version": "f" * 64})


@pytest.mark.parametrize("fault", ["expression", "future", "native", "window", "direction"])
def test_rehashed_unreviewed_definitions_never_register(tmp_path, fault):
    definition = deepcopy(library.library_definitions(source_revision=REVISION)[3])
    definition.pop("factor_version")
    definition.pop("definition_sha256")
    if fault == "expression":
        definition["expression"] = "__import__('os').getcwd()"
    if fault == "future":
        definition["expression"] = "$close/Ref($close,-1)-1"
    if fault == "native":
        definition["native_sources"] = {}
    if fault == "window":
        definition["required_sessions"] = 1
    if fault == "direction":
        definition["direction"] = "PICK_BEST_TEST_SIGN"
    registry = library.LibraryFactorRegistry(tmp_path / "library.db")
    with pytest.raises(ValueError):
        registry.register(_seal(definition), now=datetime.now(UTC))
    with registry.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM factor_definitions").fetchone()[0] == 0


def test_live_env_invalid_clock_and_source_drift_fail_closed(tmp_path, monkeypatch):
    registry = library.LibraryFactorRegistry(tmp_path / "library.db")
    with pytest.raises(ValueError):
        registry.register_library(source_revision=REVISION, now=datetime.now())
    definition = library.library_definitions(source_revision=REVISION)[3]
    monkeypatch.setattr(library, "_sources", lambda: {library.SOURCE: "f" * 64})
    with pytest.raises(ValueError, match="SOURCE_BYTES_CHANGED"):
        library.validate_library_definition(definition)
    assert library.validate_library_definition(definition,
                                                verify_runtime_source=False) == definition
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(RuntimeError, match="LIVE_TRADING"):
        library.LibraryFactorRegistry(tmp_path / "never-created.db")
    assert not (tmp_path / "never-created.db").exists()


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    symbols = [f"SH{600000 + index}" for index in range(100)]
    calendar = pd.date_range("2023-10-01", periods=73).strftime("%Y-%m-%d").tolist()
    sessions = calendar[60:72]
    contract = {"benchmark_id": "b" * 64, "provider": "provider", "instruments": symbols,
                "sessions": sessions, "calendar": calendar, "segments": [
                    {"name": name, "start": sessions[index * 4], "end": sessions[index * 4 + 3]}
                    for index, name in enumerate(("train", "valid", "test"))]}
    grid = evaluation._grid(contract)
    quality = pd.Series(True, index=grid)
    quality.iloc[0] = False
    labels = pd.Series([float(index % 100) / 10000 - 0.005 for index in range(len(grid))],
                       index=grid)
    raw_grid = pd.MultiIndex.from_product([pd.to_datetime(calendar), symbols],
                                         names=["datetime", "instrument"])
    closes = pd.DataFrame({"close": [100 + index // 100 * (1 + index % 100 / 1000)
                                     for index in range(len(raw_grid))],
                           "available_at": None, "observed_at": None}, index=raw_grid)
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    identity = "c" * 64

    def read_contract(root, expected_sha256=None):
        assert root == benchmark and expected_sha256 in {None, identity}
        return contract

    verification_calls = []

    def verify_bundle(root, expected_sha256=None, *, verify_provider=True):
        assert root == benchmark and expected_sha256 == identity and verify_provider is True
        verification_calls.append(expected_sha256)
        return {"fixture": "bound-provider-double"}

    api = SimpleNamespace(read_contract=read_contract, load_labels=lambda _: labels,
                          load_eligibility=lambda _: quality, load_raw_closes=lambda _: closes,
                          verify_bundle=verify_bundle)
    monkeypatch.setattr(evaluation, "_benchmark", lambda: api)
    monkeypatch.setattr(evaluation, "_sources", lambda: {"unit-double": "d" * 64})
    calls = []

    def features(instruments, expressions, *, start_time, end_time):
        calls.append((start_time, end_time))
        days = [day for day in sessions if start_time <= day <= end_time]
        index = pd.MultiIndex.from_product([instruments, pd.to_datetime(days)],
                                          names=["instrument", "datetime"])
        values = np.array([float(instruments.index(symbol)) / 100 for symbol, _ in index])
        frame = pd.DataFrame({expression: values + number for number, expression
                              in enumerate(expressions)}, index=index)
        if sessions[2] in days:
            frame.loc[(instruments[0], pd.Timestamp(sessions[2])), expressions[3]] = np.nan
        return frame

    monkeypatch.setattr(evaluation, "_native", lambda *args: SimpleNamespace(features=features))
    registry = library.LibraryFactorRegistry(tmp_path / "registry.db")
    refs = list(registry.register_library(source_revision=REVISION, now=datetime.now(UTC)))
    reader = library.LibraryFactorRegistry(registry.database, read_only=True)
    return SimpleNamespace(root=benchmark, contract=contract, grid=grid, quality=quality,
                           labels=labels, closes=closes, refs=refs, registry=reader,
                           identity=identity, calls=calls, api=api, output=tmp_path / "result",
                           verification_calls=verification_calls)


def run(p):
    return evaluation.evaluate_library(
        benchmark_root=p.root, benchmark_sha256=p.identity, registry=p.registry,
        ordered_factor_refs=p.refs, output_root=p.output, source_revision=REVISION)


def test_real_decimal_controls_mask_coverage_purge_groups_and_all_pair_diagnostics(prepared):
    p = prepared
    run(p)
    assert p.verification_calls == [p.identity, p.identity]
    assert p.calls == [(p.contract["sessions"][0], p.contract["sessions"][-1])]
    report = json.loads((p.output / "diagnostics.json").read_bytes())
    assert len(report["factors"]) == 9 and len(report["correlations"]) == 36
    first = report["factors"][0]
    assert first["coverage"]["raw_feature_valid"] == 1200
    assert first["coverage"]["feature_valid"] == 1199
    assert first["coverage"]["pairs"] == 899  # 3 label-purged split endpoints.
    assert len(first["segments"]) == 3 and len(first["segments"][0]["groups"]) == 5
    assert first["stability"][-1]["requested_days"] == 2
    scores = evaluation.read_library_scores(p.output, factor_ref=p.refs[0])
    assert len(scores) == 1199
    for segment in p.contract["segments"]:
        assert len(scores.loc[pd.Timestamp(segment["end"])]) == 100
    undefined = report["factors"][6]["coverage"]
    assert undefined["feature_valid"] == 1198
    assert all(row["redundancy_action"] == "KEEP_ALL_PREDECLARED_RESULTS"
               for row in report["correlations"])
    assert evaluation.verify_library_archive(p.output, benchmark_root=p.root,
                                              benchmark_sha256=p.identity)["state"].startswith(
                                                  "COMPLETE_NONPRODUCTION")


def test_train_only_redundancy_and_test_labels_cannot_change_scores(prepared):
    p = prepared
    run(p)
    before = (p.output / "scores.parquet").read_bytes()
    first = json.loads((p.output / "diagnostics.json").read_bytes())
    training = [row["train_redundant"] for row in first["correlations"]]
    mask = (p.labels.index.get_level_values("datetime")
            >= pd.Timestamp(p.contract["segments"][2]["start"]))
    p.labels.loc[mask] *= -1000
    p.output = p.output.with_name("new-result")
    run(p)
    assert (p.output / "scores.parquet").read_bytes() == before
    changed = json.loads((p.output / "diagnostics.json").read_bytes())
    assert [row["train_redundant"] for row in changed["correlations"]] == training
    assert first["factors"][3]["segments"][2] != changed["factors"][3]["segments"][2]


def test_forced_chunk_boundaries_preserve_original_scores_and_all_diagnostics(
    prepared, monkeypatch,
):
    p = prepared
    run(p)
    score_bytes = (p.output / "scores.parquet").read_bytes()
    diagnostic_bytes = (p.output / "diagnostics.json").read_bytes()
    p.output = p.output.with_name("chunked-result")
    monkeypatch.setattr(evaluation, "CHUNK_SESSIONS", 3)
    run(p)
    assert (p.output / "scores.parquet").read_bytes() == score_bytes
    assert (p.output / "diagnostics.json").read_bytes() == diagnostic_bytes
    assert len(p.calls) == 5


def test_rehashed_score_tamper_still_fails_independent_native_replay(prepared):
    from qtrade.monitoring.data_freshness import signed
    from qtrade.research.data_versions import file_hash

    p = prepared
    run(p)
    manifest = json.loads((p.output / "manifest.json").read_bytes())
    frame = pd.read_parquet(p.output / "scores.parquet")
    frame.loc[20, "value"] = "12345"
    (p.output / "scores.parquet").unlink()
    evaluation._write_scores(p.output / "scores.parquet", frame)
    manifest["files"]["scores.parquet"] = file_hash(p.output / "scores.parquet")
    manifest.pop("evidence_sha256")
    (p.output / "manifest.json").write_bytes(canonical(signed(manifest)))
    with pytest.raises(ValueError, match="SCORE_REPLAY"):
        evaluation.verify_library_archive(p.output, benchmark_root=p.root,
                                           benchmark_sha256=p.identity)


def test_changed_grid_failed_archive_and_budget_do_not_fallback(prepared, monkeypatch):
    p = prepared
    p.api.load_eligibility = lambda _: p.quality.iloc[:-1]
    with pytest.raises(ValueError, match="EXACT_SHARED"):
        run(p)
    assert not p.output.exists()
    p.api.load_eligibility = lambda _: p.quality
    monkeypatch.setattr(evaluation, "MAX_SECONDS", -1)
    with pytest.raises(ValueError, match="TIME_BUDGET"):
        run(p)
    assert (p.output / "failure.json").exists()
    assert not (p.output / "manifest.json").exists()
    with pytest.raises(ValueError, match="FAILED_ARCHIVE"):
        evaluation.read_library_scores(p.output, factor_ref=p.refs[0])


def test_provider_drift_is_rejected_before_any_native_feature_request(prepared):
    p = prepared

    def changed(*args, **kwargs):
        raise ValueError("LIBRARY_BENCHMARK_BOUND_PROVIDER_CHANGED")

    p.api.verify_bundle = changed
    with pytest.raises(ValueError, match="BOUND_PROVIDER_CHANGED"):
        run(p)
    assert not p.calls and not p.output.exists()


def test_late_observation_clocks_are_disclosed_without_deleting_history(prepared):
    p = prepared
    p.closes.loc[:, "available_at"] = "2026-10-29T12:00:00+00:00"
    p.closes.loc[:, "observed_at"] = "2026-10-29T12:01:00+00:00"
    summary = evaluation._clock_summary(p.closes)
    assert summary["rows_collected_after_historical_session_decision"] == len(p.closes)
    assert summary["rows_with_unknown_clock"] == 0
    assert summary["late_collection_clocks_used_to_delete_historical_rows"] is False
    p.closes.iloc[0, p.closes.columns.get_loc("observed_at")] = "2099-01-01T00:00:00+00:00"
    with pytest.raises(ValueError, match="CLOCK_AFTER_ACTUAL"):
        evaluation._clock_summary(p.closes)


def test_label_day_close_cannot_enter_original_control_histories(prepared):
    p = prepared
    definitions = [p.registry.get(ref) for ref in p.refs[:3]]
    before = evaluation._legacy_values(p.contract, p.grid, p.closes, definitions)
    last = p.closes.index.get_level_values("datetime").max()
    p.closes.loc[(last, slice(None)), "close"] = 99999999
    assert evaluation._legacy_values(p.contract, p.grid, p.closes, definitions) == before


@pytest.mark.skipif(importlib.util.find_spec("qlib") is None, reason="native Qlib 0.9.7 required")
def test_actual_native_expressions_have_full_warmup_and_ddof1(tmp_path):
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    calendar = pd.bdate_range("2024-01-01", periods=70)
    (provider / "calendars/day.txt").write_text("\n".join(calendar.strftime("%Y-%m-%d")))
    symbol = "SH600000"
    folder = provider / "features" / symbol.lower()
    folder.mkdir(parents=True)
    x = np.arange(70)
    fields = {"close": 10 + x / 10 + np.sin(x), "volume": 1000 + x * x,
              "high": 12 + x / 10 + np.sin(x), "low": 8 + x / 10 + np.sin(x),
              "amount": 10000 + x * 100}
    for name, values in fields.items():
        np.concatenate([[0], values]).astype("<f4").tofile(folder / (name + ".day.bin"))
    definitions = list(library.library_definitions(source_revision=REVISION))[3:]
    native = evaluation._native(provider, tmp_path / "tracking", definitions)
    expressions = [row["expression"] for row in definitions]
    frame = native.features([symbol], expressions, start_time=calendar[60], end_time=calendar[69])
    closes = pd.Series(fields["close"].astype("float32"), index=calendar)
    expected = -(closes / closes.shift(1) - 1).rolling(10).std(ddof=1)
    assert np.isfinite(frame.to_numpy()).all()
    assert np.allclose(frame[expressions[2]].to_numpy(), expected.iloc[60:].to_numpy(), atol=1e-6)
    assert np.allclose(frame[expressions[0]].to_numpy(),
                       (closes / closes.shift(60) - 1).iloc[60:].to_numpy(), atol=1e-6)
    assert original_metrics._correlation([Decimal(1)] * 30,
                                          [Decimal(2)] * 30, 30)["pearson"] is None
