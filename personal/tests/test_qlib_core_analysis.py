"""Native sidecar software checks; actual research acceptance runs separately."""

from __future__ import annotations

import copy
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qtrade.research import factor_evaluation as scalar
from qtrade.research.library_models import _index_hash
from qtrade.research.qlib_core import analysis
from qtrade.research.qlib_core.contract import inventory
from qtrade.research.workflow import digest


def frames(columns: int = 4) -> tuple[dict[str, Any], Any, Any, list[dict[str, Any]]]:
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2025-01-02", "2026-01-05"]
    symbols = [f"SH{600000 + value}" for value in range(40)]
    index = pd.MultiIndex.from_product([pd.to_datetime(days), symbols],
                                      names=["datetime", "instrument"])
    rng = np.random.default_rng(73)
    names = [f"F{position}" for position in range(columns)]
    features = pd.DataFrame(rng.normal(size=(len(index), columns)), index=index, columns=names)
    ascending = np.tile(np.arange(40, dtype=float), len(days))
    features[names[0]] = ascending
    if columns >= 2:
        features[names[1]] = -ascending
    if columns >= 3:
        features[names[2]] = 1.
    if columns >= 4:
        features.loc[index[30:40], names[3]] = np.nan
    endpoints = pd.to_datetime([days[1], days[2], "2024-01-05", "2025-01-03", None])
    fields = pd.DataFrame({"label": ascending / 1000,
                           "label_endpoint": np.repeat(endpoints, len(symbols)),
                           "score_eligible": True, "learning_eligible": True,
                           "train_eligible": True}, index=index)
    fields.loc[index[-40:], "label"] = np.nan
    fields.loc[index[-40:], ["learning_eligible", "train_eligible"]] = False
    spec = {"factor_ids": names, "feature_set_id": "alpha158" if columns == 158 else "native9",
            "segments": {"train": [days[0], days[2]], "valid": [days[3], days[3]],
                         "test": [days[4], days[4]]}}
    refs = [{"factor_id": name, "factor_version": digest([name]),
             "definition_sha256": digest(["definition", name])} for name in names]
    return spec, features, fields, refs


def test_vectorized_daily_ic_groups_match_scalar_ties_and_pair_masks() -> None:
    spec, features, fields, _ = frames()
    day = features.index[0][0]
    one = features.xs(day, level="datetime", drop_level=False)
    labels = fields.reindex(one.index)
    actual = analysis._factor_day(day, "train", one, labels, spec["segments"]["train"][1])
    for column, row in enumerate(actual):
        valid = one.iloc[:, column].notna()
        values = {symbol: Decimal(str(value)) for (_, symbol), value in
                  one.loc[valid].iloc[:, column].items()}
        targets = {symbol: Decimal(str(value)) for (_, symbol), value in
                   labels.loc[valid, "label"].items()}
        expected = scalar._daily_metrics(values, targets, minimum=30, quantiles=5,
                                          previous_top=None)
        assert row["pairs"] == expected["pairs"]
        assert row["correlation_reason"] == expected["correlation_reason"]
        if row["ic"] is not None:
            assert float(row["ic"]) == pytest.approx(float(expected["ic"]), abs=1e-12)
            assert float(row["rank_ic"]) == pytest.approx(float(expected["rank_ic"]), abs=1e-12)
        if row["groups"]:
            for group, reference in zip(row["groups"], expected["groups"], strict=True):
                assert group["count"] == reference["count"]
                assert float(group["mean_label"]) == pytest.approx(float(reference["mean_label"]))


def test_factor_summary_purges_endpoint_and_train_pairs_ignore_test() -> None:
    spec, features, fields, refs = frames()
    report = analysis.factor_frames(spec, features, fields, refs)
    positive = report["factors"][0]["segments"]["train"]
    assert positive["coverage"]["valid_pairs"] == 80
    assert positive["coverage"]["purged_label_rows"] == 40
    assert float(positive["metrics"]["ic"]["mean"]) == pytest.approx(1.)
    assert report["factors"][2]["segments"]["train"]["ic_reason_days"]["CONSTANT_LEFT"] == 2
    assert report["factors"][0]["segments"]["test"]["coverage"]["score_eligible_rows"] == 40
    assert report["factors"][0]["segments"]["test"]["coverage"]["valid_pairs"] == 0
    changed = features.copy()
    changed.loc[changed.index.get_level_values("datetime").year == 2026] *= -100
    assert analysis.factor_frames(spec, changed, fields, refs)["train_correlations"] \
        == report["train_correlations"]
    assert report["factor_refs"] == refs


def test_complete_158_uses_matrix_pairs_without_scalar_stock_loops(
        monkeypatch: pytest.MonkeyPatch) -> None:
    spec, features, fields, refs = frames(158)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Scalar per-pair/per-stock diagnostic called")

    monkeypatch.setattr(scalar, "_correlation", forbidden)
    monkeypatch.setattr(scalar, "_daily_metrics", forbidden)
    report = analysis.factor_frames(spec, features, fields, refs)
    assert len(report["factors"]) == len(report["factor_refs"]) == 158
    assert len(report["train_correlations"]) == 158 * 157 // 2
    assert report["daily_pair_objects_materialized"] is False
    assert all("daily" not in pair for pair in report["train_correlations"])
    assert report["ordered_factor_ids"] == list(features.columns)


def native_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, ...]:
    spec, factors, fields, refs = frames(2)
    parent, prep, archive_parent = (tmp_path / name for name in ("dataset", "prep", "archives"))
    parent.mkdir()
    prep.mkdir()
    identity = "a" * 32
    archive = archive_parent / identity
    (archive / "inputs").mkdir(parents=True)
    (archive / "model").mkdir()
    (archive / "tracking/0/recorder").mkdir(parents=True)
    (archive / "tracking/0/recorder/meta.yaml").write_text("status: FINISHED\n")
    factors.to_parquet(archive / "inputs/factors.parquet")
    fields.to_parquet(archive / "inputs/eligibility-labels.parquet")
    status = pd.DataFrame({"candidate": True, "list_state": "LISTED", "tradestatus": "1",
                           "is_st": "0"}, index=factors.index)
    status.to_parquet(archive / "inputs/execution-status.parquet")
    scores = factors.iloc[:, 0].rename("score")
    scores.to_frame().to_parquet(archive / "scores.parquet")
    days = list(dict.fromkeys(factors.index.get_level_values("datetime").strftime("%Y-%m-%d")))
    for symbol in factors.index.get_level_values("instrument").unique():
        target = prep / "inputs/provider/features" / symbol.lower()
        target.mkdir(parents=True)
        for name in analysis.eligibility.QUOTE_FIELDS:
            value = (0. if name.endswith("block") else 1000.
                     if name in {"volume", "capacity"} else 1.)
            np.r_[np.float32(0), np.repeat(value, len(days))].astype("<f4").tofile(
                target / f"{name}.day.bin")
    spec = {**spec, "preparation_root": str(prep), "preparation_sha256": "b" * 64,
            "dataset_id": "source", "dataset_contract_sha256": "c" * 64}
    frozen = {"identity": {"factor_ids": spec["factor_ids"], "factor_refs": refs,
                           "fit_index_sha256": _index_hash(factors.index[:80])}}
    analysis.write_once(archive / "model/frozen.json", frozen)
    analysis.write_once(archive / "spec.json", spec)
    native = {"run_id": "qlib-core-" + identity, "state": "COMPLETE_RESEARCH_ONLY",
              "train_rows": 80, "prediction_rows": len(scores)}
    analysis.write_once(archive / "result.json", native)
    receipt = {"calendar": days, "files": inventory(prep), "dataset": {"fixture": True},
               "preparation_id": "d" * 64,
               "feature_sets": {spec["feature_set_id"]: {"factor_ids": spec["factor_ids"],
                                                         "factor_refs": refs}}}
    monkeypatch.setattr(analysis.runner, "verify_result", lambda path: native)
    monkeypatch.setattr(analysis.data, "verify_preparation", lambda *args, **kwargs: receipt)
    reasons = pd.Series([[] for _ in range(len(status))], index=status.index)
    monkeypatch.setattr(analysis.eligibility, "_source_reasons",
                        lambda *args: (reasons, {"state": "BOUND"}))
    service = SimpleNamespace(output=archive_parent, spool=tmp_path / "spool",
                              datasets={"source-alias": {"root": str(parent)}}, frozen_models={},
                              profile_sha256="e" * 64)
    checked = {"result": native, "state": "COMPLETE", "spec": {"dataset_id": "source-alias"}}
    return service, identity, checked, archive, prep


def test_native_sidecar_uses_native_admission_and_does_not_rewrite_tracking(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service, identity, checked, archive, _ = native_case(tmp_path, monkeypatch)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Historical archive analyzer called")

    monkeypatch.setattr(analysis.eligibility, "audit_archive", forbidden)
    monkeypatch.setattr(analysis.factor_analysis, "audit_factors", forbidden)
    before = analysis.controller._archive_snapshot(archive)
    output = tmp_path / "analysis" / identity
    report = analysis.analyze_verified_job(service, identity, checked, output,
                                           recheck=lambda: copy.deepcopy(checked))
    assert report["state"] == "COMPLETE_RESEARCH_ANALYSIS"
    assert report["whole_native_archive_unchanged"] is True
    assert report["analysis_id"] == digest({key: value for key, value in report.items()
                                            if key != "analysis_id"})
    assert analysis.controller._archive_snapshot(archive) == before
    assert (output / "eligibility/diagnostics.json").is_file()
    assert (output / "factors/factor-analysis.json").is_file()
    assert report["model_fit_performed"] is report["portfolio_replay_performed"] is False


def test_analysis_cannot_write_inside_shared_preparation(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service, identity, checked, _, prep = native_case(tmp_path, monkeypatch)
    output = prep / "forbidden-analysis"
    with pytest.raises(ValueError, match="ANALYSIS_PREPARATION_DISJOINT"):
        analysis.analyze_verified_job(service, identity, checked, output,
                                      recheck=lambda: checked)
    assert not output.exists()
