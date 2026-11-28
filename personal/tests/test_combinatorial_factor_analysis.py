"""Factor sidecars consume sealed rows, never a fit or an execution engine."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_factor_analysis as analysis
from qtrade.research.data_versions import file_hash
from qtrade.research.library_factors import ALIASES, LibraryFactorRegistry
from qtrade.research.workflow import canonical, digest

RUN_ID = "combinatorial-" + "a" * 32
DAYS = ["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03",
        "2025-01-02", "2025-01-03", "2025-01-06",
        "2026-01-05", "2026-01-06", "2026-01-07"]
ORDER = ["momentum60", "reversal5", "momentum20", "liquidity_amount20"]


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(canonical(value) + b"\n")


def seal(run: Path) -> str:
    inventory = analysis._snapshot(run)
    inventory.pop("result.json", None)
    body = {"schema_version": "qtrade.combinatorial-result.v1", "run_id": RUN_ID,
            "state": "COMPLETE_RESEARCH_ONLY", "live_trading_enabled": False,
            "spec_sha256": digest(json.loads((run / "spec.json").read_bytes())),
            "files": inventory}
    write_json(run / "result.json", {**body, "result_sha256": digest(body)})
    return file_hash(run / "result.json")


def archive(tmp_path: Path, *, names: int = 40, all_nine: bool = False) -> tuple[Path, str]:
    run = tmp_path / "run"
    inputs = run / "inputs"
    (inputs / "provider/calendars").mkdir(parents=True)
    order = list(ALIASES) if all_nine else ORDER
    registry = LibraryFactorRegistry(inputs / "factors.sqlite")
    refs = registry.register_library(source_revision="f" * 40, now=datetime.now(UTC))
    by_alias = dict(zip(ALIASES, refs, strict=True))
    spec = {"factor_ids": order, "segments": {
        "train": [DAYS[0], DAYS[3]], "valid": [DAYS[4], DAYS[6]],
        "test": [DAYS[7], DAYS[9]]}, "dataset_id": "b" * 64,
        "dataset_contract_sha256": "c" * 64, "wiring_only": names == 10}
    write_json(run / "spec.json", spec)
    write_json(run / "attempt.json", {"run_id": RUN_ID, "source_revision": "f" * 40,
                                     "spec_sha256": digest(spec)})
    index = pd.MultiIndex.from_product([pd.to_datetime(DAYS), [f"SZ{i:06d}" for i in
        range(names)]], names=["datetime", "instrument"])
    ascending = np.tile(np.arange(names, dtype=float), len(DAYS))
    features = pd.DataFrame({alias: ascending + position / 10
        for position, alias in enumerate(order)}, index=index)
    features["reversal5"] = -ascending
    features["momentum60"] = ascending * 2
    features["liquidity_amount20"] = 1.0
    features.to_parquet(inputs / "factors.parquet", row_group_size=13)
    endpoints = [*pd.to_datetime(DAYS[1:]), pd.Timestamp("2026-01-08")]
    fields = pd.DataFrame({"label": ascending / 1000, "label_endpoint":
        np.repeat(endpoints, names), "score_eligible": True, "learning_eligible": True,
        "train_eligible": True, "reference_train_eligible": True}, index=index)
    fields.to_parquet(inputs / "eligibility-labels.parquet", row_group_size=17)
    write_json(inputs / "materialization.json", {"factor_ids": order,
        "factor_refs": [by_alias[alias] for alias in order], "candidate_rows": len(index),
        "score_eligible_rows": len(index), "dataset_id": spec["dataset_id"],
        "contract_sha256": spec["dataset_contract_sha256"],
        "label_basis": "ORIGINAL_FLOAT64_HFQ_CLOSE_RETURN_NOT_PROVIDER_ROUNDING"})
    (inputs / "provider/calendars/day.txt").write_text("\n".join(DAYS) + "\n")
    return run, seal(run)


def audit(run: Path, pin: str, output: Path, batch_rows: int = 65536) -> dict[str, Any]:
    return analysis.audit_factors(run_root=run, expected_result_sha256=pin,
        expected_run_id=RUN_ID, output_root=output, batch_rows=batch_rows)


def test_direction_purge_years_groups_and_immutable_archive(tmp_path: Path) -> None:
    run, pin = archive(tmp_path)
    before = analysis._snapshot(run)
    report = audit(run, pin, tmp_path / "report", 7)
    assert analysis._snapshot(run) == before
    assert not list(run.rglob("*-wal")) and not list(run.rglob("*-shm"))
    assert report["ordered_factor_ids"] == ORDER
    assert [d["alias"] for d in report["factor_definitions"]] == ORDER
    assert report["archive_inventory"] == before
    assert report["archive_result_sha256"] == pin
    assert report["analysis_source_sha256"] == digest(report["analysis_sources"])
    factors = {row["alias"]: row for row in report["factors"]}
    positive = factors["momentum20"]["segments"]["train"]
    negative = factors["reversal5"]["segments"]["train"]
    assert Decimal(positive["metrics"]["ic"]["mean"]) == 1
    assert Decimal(negative["metrics"]["ic"]["mean"]) == -1
    assert positive["coverage"]["valid_pairs"] == 120
    assert positive["coverage"]["purged_label_rows"] == 40
    assert [row["year"] for row in positive["annual_stability"]] == [2023, 2024]
    assert Decimal(positive["groups"][4]["mean_daily_label"]) > Decimal(
        positive["groups"][0]["mean_daily_label"])
    assert not any("instruments" in group for row in factors["momentum20"]["daily_metrics"]
                   for group in row["groups"])
    test = factors["momentum20"]["segments"]["test"]
    assert test["history_classification"] == "OBSERVED_TEST_NOT_UNSEEN"
    assert report["policies"]["direction"].endswith("NO_SIGN_SELECTION")
    assert report["input_protection"]["model_fit_performed"] is False
    assert json.loads((tmp_path / "report/factor-analysis.json").read_bytes()) == report


def test_ten_stocks_never_manufacture_ic_but_coverage_and_train_corr_exist(
        tmp_path: Path) -> None:
    run, pin = archive(tmp_path, names=10, all_nine=True)
    report = audit(run, pin, tmp_path / "report", 1)
    assert len(report["factors"]) == 9 and len(report["train_correlations"]) == 36
    for factor in report["factors"]:
        for segment in factor["segments"].values():
            assert segment["coverage"]["score_eligible_feature_rows"] > 0
            assert segment["metrics"]["ic"]["mean"] is None
            assert segment["metrics"]["rank_ic"]["valid_days"] == 0
            assert all(group["mean_daily_label"] is None for group in segment["groups"])
    assert any(row["spearman"]["mean"] is not None for row in report["train_correlations"])
    assert all(row["redundancy_action"] == "KEEP_ALL_PREDECLARED_FACTORS"
               for row in report["train_correlations"])


def test_streaming_result_independent_of_batch_and_row_group_boundaries(tmp_path: Path) -> None:
    run, pin = archive(tmp_path)
    small = audit(run, pin, tmp_path / "one", 1)
    large = audit(run, pin, tmp_path / "many", 65536)
    assert small["factors"] == large["factors"]
    assert small["train_correlations"] == large["train_correlations"]
    assert small["candidate_rows"] == large["candidate_rows"] == 400


def test_corr_is_train_only_and_label_independent(tmp_path: Path) -> None:
    run, pin = archive(tmp_path)
    original = audit(run, pin, tmp_path / "original")
    path = run / "inputs/factors.parquet"
    features = pd.read_parquet(path)
    mask = features.index.get_level_values("datetime") >= pd.Timestamp(DAYS[4])
    features.loc[mask, "momentum20"] *= -7
    features.to_parquet(path)
    path = run / "inputs/eligibility-labels.parquet"
    fields = pd.read_parquet(path)
    fields["label"] *= -3
    fields["learning_eligible"] = False
    fields.to_parquet(path)
    changed = audit(run, seal(run), tmp_path / "changed")
    assert original["train_correlations"] == changed["train_correlations"]
    for left, right in zip(original["factors"], changed["factors"], strict=True):
        assert left["alias"] == right["alias"]
        assert left["segments"]["train"]["coverage"]["score_eligible_feature_rows"] == right[
            "segments"]["train"]["coverage"]["score_eligible_feature_rows"]
    assert original["ordered_factor_ids"] == changed["ordered_factor_ids"]


def test_constant_factor_has_no_instrument_tie_group_alpha(tmp_path: Path) -> None:
    run, pin = archive(tmp_path)
    report = audit(run, pin, tmp_path / "report")
    factor = next(row for row in report["factors"] if row["alias"] == "liquidity_amount20")
    assert factor["segments"]["train"]["metrics"]["mean_group_spread"] is None
    assert factor["segments"]["train"]["ic_reason_days"]["CONSTANT_LEFT"] == 3
    assert all(not row["groups"] for row in factor["daily_metrics"])


def test_coverage_masks_missingness_and_future_endpoint_are_distinct(tmp_path: Path) -> None:
    run, _ = archive(tmp_path)
    path = run / "inputs/factors.parquet"
    features = pd.read_parquet(path)
    features.loc[(pd.Timestamp(DAYS[0]), "SZ000000"), "momentum20"] = np.nan
    features.to_parquet(path)
    path = run / "inputs/eligibility-labels.parquet"
    fields = pd.read_parquet(path)
    fields.loc[(pd.Timestamp(DAYS[0]), "SZ000001"), [
        "score_eligible", "learning_eligible"]] = False
    fields.loc[(pd.Timestamp(DAYS[0]), "SZ000002"), "label_endpoint"] = pd.Timestamp(DAYS[4])
    fields.to_parquet(path)
    path = run / "inputs/materialization.json"
    materialization = json.loads(path.read_bytes())
    materialization["score_eligible_rows"] -= 1
    write_json(path, materialization)
    report = audit(run, seal(run), tmp_path / "report")
    factor = next(row for row in report["factors"] if row["alias"] == "momentum20")
    first = factor["daily_metrics"][0]
    assert (first["candidate_rows"], first["score_eligible_rows"], first["finite_feature_rows"],
            first["score_eligible_feature_rows"], first["valid_pairs"],
            first["purged_label_rows"]) == (40, 39, 39, 38, 37, 1)
    assert Decimal(first["ic"]) == 1


@pytest.mark.parametrize("fault", ["physical", "extra", "grid", "eligibility", "wal"])
def test_bad_archive_or_input_fails_before_new_output(tmp_path: Path, fault: str) -> None:
    run, pin = archive(tmp_path)
    if fault == "physical":
        (run / "spec.json").write_bytes((run / "spec.json").read_bytes() + b" ")
    elif fault == "extra":
        (run / "unsealed.txt").write_text("unsealed")
    elif fault == "wal":
        (run / "inputs/factors.sqlite-wal").write_bytes(b"uncheckpointed")
        pin = seal(run)
    else:
        path = run / "inputs/eligibility-labels.parquet"
        fields = pd.read_parquet(path)
        if fault == "grid":
            fields = fields.iloc[1:]
        else:
            fields["score_eligible"] = 1
        fields.to_parquet(path)
        pin = seal(run)
    with pytest.raises(ValueError, match="FACTOR_ANALYSIS_"):
        audit(run, pin, tmp_path / "report", 3)
    assert not (tmp_path / "report").exists()


def test_output_must_be_new_disjoint_and_runid_must_match(tmp_path: Path) -> None:
    run, pin = archive(tmp_path)
    for output in (run / "sidecar", run):
        with pytest.raises(ValueError, match="NEW_DISJOINT_OUTPUT_REQUIRED"):
            audit(run, pin, output)
    with pytest.raises(ValueError, match="COMPLETED_ARCHIVE_IDENTITY"):
        analysis.audit_factors(run_root=run, expected_result_sha256=pin,
            expected_run_id="combinatorial-" + "b" * 32, output_root=tmp_path / "wrong")


def test_cli_creates_only_external_report(tmp_path: Path) -> None:
    run, pin = archive(tmp_path, names=10)
    before = analysis._snapshot(run)
    repo = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "LIVE_TRADING_ENABLED": "false", "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONPATH": os.pathsep.join((str(repo / "src"), str(repo)))}
    script = repo / "scripts/audit_combinatorial_factors.py"
    process = subprocess.run([sys.executable, "-B", str(script),
        "--run-root", str(run), "--result-sha256", pin, "--run-id", RUN_ID,
        "--output-root", str(tmp_path / "report"), "--batch-rows", "13"],
        env=environment, capture_output=True, text=True, encoding="utf-8", check=True)
    summary = json.loads(process.stdout)
    assert summary["whole_archive_unchanged"] and summary["factor_count"] == len(ORDER)
    assert summary["model_fit_performed"] is False
    assert analysis._snapshot(run) == before
