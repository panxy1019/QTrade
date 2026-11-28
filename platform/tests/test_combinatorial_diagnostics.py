"""Synthetic read-only archive regression; real archive evidence is separate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_diagnostics as diagnostics
from qtrade.research import combinatorial_execution as execution
from qtrade.research.data_versions import file_hash
from qtrade.research.library_models import _index_hash
from qtrade.research.workflow import canonical, digest


@pytest.fixture
def sample():
    days = [
        "2020-01-02",
        "2020-01-03",
        "2021-01-04",
        "2024-12-30",
        "2024-12-31",
        "2025-01-02",
        "2025-01-03",
        "2026-10-28",
        "2026-10-29",
    ]
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(days), ["SH600000", "SH600001"]], names=["datetime", "instrument"]
    )
    features = pd.DataFrame(
        np.arange(len(index) * 2).reshape(-1, 2) / 100,
        index=index,
        columns=["momentum20", "lowvol20"],
    )
    endpoint = pd.Series(np.repeat(pd.to_datetime(days[1:] + [None]), 2), index=index)
    fields = pd.DataFrame(
        {
            "label": np.linspace(-0.02, 0.03, len(index)),
            "label_endpoint": endpoint,
            "score_eligible": True,
        },
        index=index,
    )
    fields.loc[endpoint.isna(), "label"] = np.nan
    fields["learning_eligible"] = fields["label"].notna() & endpoint.notna()
    fields["reference_train_eligible"] = (
        fields["learning_eligible"]
        & (index.get_level_values("datetime").year == 2024)
        & endpoint.le(pd.Timestamp("2024-12-31"))
    )
    fields["train_eligible"] = fields["reference_train_eligible"]
    status = pd.DataFrame(
        {"candidate": True, "list_state": "LISTED", "tradestatus": "1", "is_st": "0"}, index=index
    )
    quotes = pd.DataFrame(index=index)
    for name in diagnostics.QUOTE_FIELDS:
        quotes[name] = (
            0.0
            if name.endswith("block")
            else 1000.0
            if name in {"capacity", "volume"}
            else 1.0
            if name == "factor"
            else 10.0
        )
        quotes["known_" + name] = True
    quotes["history_complete61"] = pd.Series(True, index=index, dtype="boolean")
    scores = pd.Series(np.linspace(-1, 1, len(index)), index=index, name="score")
    spec = execution.validate_selection(
        {
            "dataset_id": "a" * 64,
            "dataset_contract_sha256": "b" * 64,
            "factor_ids": list(features.columns),
            "model_id": "ridge",
            "model_mode": "FIT_NEW",
            "frozen_model_id": None,
            "policy_ids": ["topk_dropout"],
            "segments": {
                "train": [days[0], "2024-12-31"],
                "valid": [days[5], days[6]],
                "test": [days[7], days[8]],
            },
            "portfolio_segments": ["valid", "test"],
            "costs": {"buy_cost_bps": 8, "sell_cost_bps": 13, "min_cost": 5},
            "wiring_only": True,
        }
    )
    return spec, features, fields, status, scores, days, quotes


def report(sample, reasons=None):
    spec, factors, fields, status, scores, calendar, quotes = sample
    return diagnostics.diagnose_frames(
        spec, factors, fields, status, scores, calendar, quotes, reasons
    )


def test_actual_2020_24_training_replays_current_split_not_2024_reference(sample):
    value = report(sample)
    assert value["fit_rows"] == 8
    assert sum(row["reference_train_eligible_rows"] for row in value["daily"]) == 2
    assert value["fit_index_sha256"] == _index_hash(sample[1].index[:8])
    assert value["totals"]["fit_rows"] == sum(row["fit_rows"] for row in value["daily"])
    assert value["prediction_rows"] == value["totals"]["actual_scored_rows"] == 18
    assert sum(row["actual_scored_rows"] for row in value["daily"]) == 18
    last_train = next(row for row in value["daily"] if row["session"] == "2024-12-31")
    assert last_train["fit_rows"] == 0
    assert (
        last_train["fit_primary_exclusion_counts"]["LABEL_ENDPOINT_AFTER_SELECTED_TRAIN_END"] == 2
    )
    assert last_train["execution_quote_gates"]["session"] == "2025-01-02"
    assert value["segments"]["test"]["unexecuted_tail_decision_sessions"] == 1


def test_future_labels_and_execution_prices_do_not_select_forecast_or_train_rows(sample):
    before = report(sample)
    fields, quotes = sample[2], sample[6]
    future = fields.index.get_level_values("datetime") >= pd.Timestamp("2025-01-01")
    fields.loc[future, "label"] = np.nan
    fields.loc[future, "label_endpoint"] = pd.NaT
    fields.loc[future, "learning_eligible"] = False
    quotes.loc[future, "open"] = np.nan
    after = report(sample)
    assert after["fit_index_sha256"] == before["fit_index_sha256"]
    assert after["prediction_rows"] == before["prediction_rows"]
    assert after["score_index_sha256"] == before["score_index_sha256"]
    assert after["segments"]["test"]["actual_scored_rows"] == 4


def test_halts_listing_and_missing_quotes_are_observations_not_invented_trades(sample):
    _, _, fields, status, scores, _, quotes = sample
    day = pd.Timestamp("2025-01-02")
    halt, preipo = (day, "SH600000"), (day, "SH600001")
    status.loc[halt, "tradestatus"] = "0"
    status.loc[preipo, ["candidate", "list_state"]] = [False, "PRE_IPO"]
    fields.loc[[halt, preipo], ["score_eligible", "learning_eligible"]] = False
    quotes.loc[halt, "close"] = np.nan
    scores = scores.drop(index=[halt, preipo])
    changed = (*sample[:4], scores, *sample[5:])
    reasons = pd.Series([[] for _ in status.index], index=status.index, dtype=object)
    reasons.loc[halt] = ["SUSPENDED", "ADJUSTMENT_MISSING_OR_INVALID"]
    reasons.loc[preipo] = ["PRE_IPO"]
    value = report(changed, reasons)
    row = next(row for row in value["daily"] if row["session"] == "2025-01-02")
    assert row["candidate"]["rows"] == 1 and row["actual_scored_rows"] == 0
    assert row["archived_status_observations"]["CONFIRMED_SUSPENSION"] == 1
    assert row["archived_status_observations"]["LISTING_EXCLUDED"] == 1
    assert row["archived_close_missing_or_invalid"]["rows"] == 1
    assert row["original_source_reasons"]["counts"]["SUSPENDED"] == 1
    prior = next(row for row in value["daily"] if row["session"] == "2024-12-31")
    assert prior["execution_quote_gates"]["buy"]["rows"] == 0
    assert prior["execution_quote_gates"]["sell"]["rows"] == 0


def test_unknown_candidate_and_unarchived_quote_fields_remain_null(sample):
    status, quotes = sample[3], sample[6]
    key = (pd.Timestamp("2025-01-02"), "SH600000")
    status["candidate"] = status["candidate"].astype(object)
    status.loc[key, "candidate"] = None
    quotes.loc[key, "known_open"] = False
    value = report(sample)
    row = next(row for row in value["daily"] if row["session"] == "2025-01-02")
    assert row["candidate"]["rows"] is None and row["candidate"]["unknown_rows"] == 1
    assert value["segments"]["valid"]["candidate"]["rows"] is None
    prior = next(row for row in value["daily"] if row["session"] == "2024-12-31")
    assert prior["execution_quote_gates"]["buy"]["rows"] is None


def test_nan_features_are_not_dropped_and_missing_predictions_are_not_zeroed(sample):
    sample[1].iloc[0, 0] = np.nan
    mask = sample[4].index.get_level_values("datetime") >= pd.Timestamp("2026-01-01")
    sample[4].loc[mask] = np.nan
    value = report(sample)
    assert value["fit_rows"] == 8 and value["prediction_rows"] == 18
    assert value["daily"][0]["feature_nan_rows"] == 1
    distribution = value["segments"]["test"]["prediction_distribution"]
    assert distribution["rows"] == 4 and distribution["finite_rows"] == 0
    assert distribution["mean"] is distribution["minimum"] is distribution["maximum"] is None


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(value) + b"\n")


@pytest.fixture
def archive(sample, tmp_path):
    spec, factors, fields, status, scores, calendar, quotes = sample
    run, dataset = tmp_path / "old-run", tmp_path / "old-dataset"
    run.mkdir()
    dataset.mkdir()
    contract = {
        "sessions": calendar,
        "segments": [{"name": "train", "start": "2024-01-02", "end": "2024-12-31"}],
    }
    contract["dataset_id"] = digest(contract)
    _write(dataset / "contract.json", contract)
    source_files = {}
    for code in status.index.get_level_values("instrument").unique():
        vendor = code[:2].lower() + "." + code[2:]
        frame = (
            status.xs(code, level="instrument").reset_index().rename(columns={"datetime": "date"})
        )
        frame["date"], frame["instrument"] = frame["date"].dt.strftime("%Y-%m-%d"), vendor
        frame["score_eligible"] = True
        frame["exclusion_reasons"] = [["SOURCE_ORIGINAL_REASON"] for _ in range(len(frame))]
        name = f"daily/{vendor}.parquet"
        (dataset / name).parent.mkdir(exist_ok=True)
        frame.to_parquet(dataset / name)
        source_files[name] = {
            "bytes": (dataset / name).stat().st_size,
            "sha256": file_hash(dataset / name),
        }
    _write(
        dataset / "manifest.json",
        {
            "dataset_id": contract["dataset_id"],
            "files": source_files,
            "contract_sha256": file_hash(dataset / "contract.json"),
        },
    )
    spec.update(
        dataset_id=contract["dataset_id"],
        dataset_contract_sha256=file_hash(dataset / "contract.json"),
    )
    _write(run / "spec.json", spec)
    _write(run / "attempt.json", {"source_revision": "a" * 40, "sources": {}})
    (run / "inputs").mkdir()
    factors.to_parquet(run / "inputs/factors.parquet")
    fields.to_parquet(run / "inputs/eligibility-labels.parquet")
    status.to_parquet(run / "inputs/execution-status.parquet")
    scores.to_frame().to_parquet(run / "scores.parquet")
    _write(
        run / "inputs/materialization.json",
        {
            "dataset_id": spec["dataset_id"],
            "contract_sha256": spec["dataset_contract_sha256"],
            "manifest_sha256": file_hash(dataset / "manifest.json"),
        },
    )
    provider = run / "inputs/provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("\n".join(calendar) + "\n")
    for code in status.index.get_level_values("instrument").unique():
        folder = provider / "features" / code.lower()
        folder.mkdir(parents=True)
        for field in diagnostics.QUOTE_FIELDS:
            values = quotes.xs(code, level="instrument")[field].to_numpy(dtype="float32")
            np.r_[np.float32(0), values].astype("<f4").tofile(folder / (field + ".day.bin"))
    identity = {
        "dataset_id": spec["dataset_id"],
        "segments": spec["segments"],
        "factor_ids": spec["factor_ids"],
        "fit_index_sha256": _index_hash(factors.index[:8]),
    }
    for name, key in (
        ("factors", "feature_values_sha256"),
        ("eligibility-labels", "eligibility_labels_sha256"),
        ("execution-status", "execution_status_sha256"),
    ):
        identity[key] = file_hash(run / f"inputs/{name}.parquet")
    frozen = {"identity": identity, "files": {}, "schema_version": "fixture"}
    frozen["model_id"] = digest(frozen)
    _write(run / "model/frozen.json", frozen)
    pins = {
        path.relative_to(run).as_posix(): {"sha256": file_hash(path), "bytes": path.stat().st_size}
        for path in run.rglob("*")
        if path.is_file()
    }
    result = {
        "run_id": "synthetic-diagnostics-fixture",
        "state": "COMPLETE_RESEARCH_ONLY",
        "train_rows": 8,
        "prediction_rows": 18,
        "files": pins,
    }
    result["result_sha256"] = digest(result)
    _write(run / "result.json", result)
    return run, dataset, tmp_path


def _inventory(root):
    return {
        str(path.relative_to(root)): file_hash(path) for path in root.rglob("*") if path.is_file()
    }


def test_bound_source_reasons_and_archive_report_are_read_only(archive, monkeypatch):
    run, dataset, tmp_path = archive
    before_run, before_dataset = _inventory(run), _inventory(dataset)

    def forbidden(*args, **kwargs):
        raise AssertionError("MODEL_WORK_FORBIDDEN")

    monkeypatch.setattr(execution.library_models, "_fit", forbidden)
    monkeypatch.setattr(execution.library_models, "_predict", forbidden)
    value = diagnostics.audit_archive(
        run, tmp_path / "new-report", dataset_root=dataset, require_source_reasons=True
    )
    assert value["fit_rows"] == 8 and value["prediction_rows"] == 18
    assert value["source_reason_binding"]["state"] == "BOUND"
    assert value["daily"][0]["original_source_reasons"]["counts"] == {"SOURCE_ORIGINAL_REASON": 2}
    assert value["fit_called"] is value["predict_called"] is value["backtest_called"] is False
    assert before_run == _inventory(run) and before_dataset == _inventory(dataset)
    assert (tmp_path / "new-report/diagnostics.json").is_file()
    with pytest.raises(ValueError, match="OUTPUT_CREATE_ONLY"):
        diagnostics.audit_archive(run, tmp_path / "new-report")


def test_unprovided_or_mismatched_source_never_invents_original_reasons(archive):
    run, dataset, tmp_path = archive
    no_source = diagnostics.audit_archive(run, tmp_path / "without-source")
    assert no_source["source_reason_binding"]["state"] == "NOT_PROVIDED"
    assert no_source["daily"][0]["original_source_reasons"] is None
    with (dataset / "manifest.json").open("ab") as handle:
        handle.write(b" ")
    mismatch = diagnostics.audit_archive(run, tmp_path / "mismatch", dataset_root=dataset)
    assert mismatch["source_reason_binding"]["state"] == "PIN_MISMATCH"
    with pytest.raises(ValueError, match="BOUND_SOURCE_REASONS_REQUIRED"):
        diagnostics.audit_archive(
            run, tmp_path / "required", dataset_root=dataset, require_source_reasons=True
        )
    assert not (tmp_path / "required").exists()


@pytest.mark.parametrize("target", ["run", "dataset", "source"])
def test_reports_cannot_be_written_into_archives_datasets_or_source(archive, target):
    run, dataset, _ = archive
    parent = {"run": run, "dataset": dataset, "source": Path(__file__).resolve().parents[1]}[target]
    with pytest.raises(ValueError, match="OUTPUT_(PROTECTED_ROOT|DATASET_ROOT|SOURCE_ROOT)"):
        diagnostics.audit_archive(run, parent / "must-not-create-diagnostics", dataset_root=dataset)
    assert not (parent / "must-not-create-diagnostics").exists()


def test_physical_input_changes_reject_before_report_creation(archive):
    run, _, tmp_path = archive
    with (run / "inputs/factors.parquet").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="INPUT_BYTES"):
        diagnostics.audit_archive(run, tmp_path / "not-created")
    assert not (tmp_path / "not-created").exists()


def test_unarchived_provider_field_is_unknown_not_zero_potential(archive):
    run, _, tmp_path = archive
    path = run / "result.json"
    result = json.loads(path.read_bytes())
    del result["files"]["inputs/provider/features/sh600000/capacity.day.bin"]
    result.pop("result_sha256")
    result["result_sha256"] = digest(result)
    path.write_bytes(canonical(result) + b"\n")
    value = diagnostics.audit_archive(run, tmp_path / "missing-provider")
    assert value["missing_provider_fields"] == [
        {
            "instrument": "SH600000",
            "field": "capacity",
            "reason": "UNARCHIVED_FIELD",
        }
    ]
    assert value["daily"][0]["execution_quote_gates"]["buy"]["rows"] is None
