"""Synthetic verification of parity rules; these fixtures are not M1 market evidence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_execution as legacy
from qtrade.research import library_models
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import parity, runner
from qtrade.research.workflow import digest


def _panel(symbols):
    days = pd.bdate_range("2024-01-02", periods=10)
    index = pd.MultiIndex.from_product([days[:-1], symbols], names=["datetime", "instrument"])
    values = np.arange(len(index), dtype=float)
    factors = pd.DataFrame({"momentum20": values / 1000, "reversal5": -values / 2000}, index=index)
    fields = pd.DataFrame(
        {
            "label": values / 10000,
            "label_endpoint": np.repeat(days[1:], len(symbols)),
            "score_eligible": True,
            "train_eligible": True,
            "learning_eligible": True,
        },
        index=index,
    )
    return factors, fields, days


def _archive(
    root,
    *,
    native,
    symbols,
    score_delta=0.0,
    cash_delta=0.0,
    contract_pin="a" * 64,
    prep=None,
    extra_policy=False,
):
    root.mkdir()
    factors, fields, days = _panel(symbols)
    spec = {
        "dataset_id": "synthetic-test-only",
        "dataset_contract_sha256": contract_pin,
        "factor_ids": list(factors),
        "model_id": "ridge",
        "policy_ids": ["topk_dropout"],
        "portfolio_segments": ["valid", "test"],
        "segments": {
            name: [str(days[start].date()), str(days[start + 2].date())]
            for name, start in (("train", 0), ("valid", 3), ("test", 6))
        },
        "costs": {"buy_cost_bps": 8, "sell_cost_bps": 13, "min_cost": 5},
        "model_mode": "FIT_NEW",
        "frozen_model_id": None,
        "wiring_only": True,
    }
    if extra_policy:
        spec["policy_ids"].append(
            next(item for item in legacy.catalog()["policy_ids"] if item != "topk_dropout")
        )
    if native:
        spec.update(
            feature_set_id="legacy9",
            preparation_root=str(prep or root.parent / "prep"),
            preparation_sha256=file_hash(prep / "preparation.json") if prep else "b" * 64,
        )
        spec = runner.validate_selection(spec)
    else:
        spec = legacy.validate_selection(spec)
    legacy._write(root / "spec.json", spec)
    (root / "inputs").mkdir()
    factors.to_parquet(root / "inputs/factors.parquet")
    fields.to_parquet(root / "inputs/eligibility-labels.parquet")
    control_index = pd.MultiIndex.from_product([days, symbols], names=["datetime", "instrument"])
    pd.DataFrame({"candidate": True, "tradestatus": "1"}, index=control_index).to_parquet(
        root / "inputs/execution-status.parquet"
    )
    (root / "model").mkdir()
    fit_index = parity._fit_index(factors, fields, spec)
    legacy._write(
        root / "model/frozen.json",
        {
            "identity": {
                "fit_index_sha256": library_models._index_hash(fit_index),
                "configuration": {"estimator": "ridge", "alpha": 1.0},
                "factor_refs": [],
                "processor": "SYNTHETIC_TRAIN_ONLY_TEST",
                "numeric_startup_environment": {},
            }
        },
    )
    np.savez(
        root / "model/processor-state.npz",
        mean=np.zeros(2),
        scale=np.ones(2),
        ignore=np.zeros(2, dtype=bool),
    )
    factors.iloc[:, 0].add(score_delta).to_frame("score").to_parquet(root / "scores.parquet")
    portfolios = []
    for segment in spec["portfolio_segments"]:
        for policy in spec["policy_ids"]:
            rejected = segment == "valid"
            row = {
                "segment": segment,
                "policy_id": policy,
                "state": "REJECTED" if rejected else "COMPLETE_RESEARCH_ONLY",
                "reason": "HELD_MARK_UNAVAILABLE" if rejected else None,
                "rejection_session": str(days[4].date()) if rejected else None,
                "metrics": None if rejected else {"total_return_net": 0.01},
                "accepted_nav": None,
            }
            portfolios.append(row)
            if policy != "topk_dropout":
                continue
            portfolio = root / "portfolios" / f"{segment}-{policy}"
            portfolio.mkdir(parents=True)
            order = {
                "session": str(days[6].date()),
                "instrument": symbols[0],
                "direction": 1,
                "requested_amount": 100.0,
                "deal_amount": 100.0,
                "trade_value": 1000.0,
                "fee": 5.0,
                "price": 10.0,
                "factor": 1.0,
            }
            prefix = "failed-" if rejected else ""
            legacy._write(portfolio / (prefix + "execution-orders.json"), {"orders": [order]})
            legacy._write(
                portfolio / (prefix + "decisions.json"),
                {
                    "decisions": [
                        {"session": str(days[6].date()), "signal_session": str(days[5].date())}
                    ]
                },
            )
            if rejected:
                legacy._write(
                    portfolio / "failed-valuation.json",
                    {
                        "session": str(days[4].date()),
                        "cash": 900000.0 + cash_delta,
                        "holdings": {symbols[0]: 100.0},
                        "accepted_nav": None,
                    },
                )
                legacy._write(portfolio / "failed-valuation-audit.json", {"days": []})
            else:
                legacy._write(
                    portfolio / "positions.json",
                    {
                        "positions": [
                            {
                                "session": str(days[7].date()),
                                "cash": 900000.0 + cash_delta,
                                "holdings": {symbols[0]: 100.0},
                                "close_prices": {symbols[0]: 10.0},
                                "market_value": 1000.0,
                                "net_asset_value": 901000.0 + cash_delta,
                            }
                        ]
                    },
                )
                legacy._write(
                    portfolio / "holding-steps.json",
                    {"ages": [{"session": str(days[7].date()), "holding_steps": {symbols[0]: 2}}]},
                )
                legacy._write(portfolio / "valuation-audit.json", {"days": []})
                pd.DataFrame(
                    {"account": [901000.0 + cash_delta], "return": [0.01]},
                    index=pd.DatetimeIndex([days[7]], name="datetime"),
                ).to_parquet(portfolio / "report.parquet")
    body = {
        "schema_version": legacy.RESULT_SCHEMA,
        "run_id": "synthetic-native" if native else "synthetic-old",
        "state": "COMPLETE_WITH_REJECTIONS",
        "live_trading_enabled": False,
        "spec_sha256": digest(spec),
        "portfolio_runs": portfolios,
    }
    if native:
        body.update(execution_backend="qlib_core", recorder_id="synthetic-recorder")
        artifacts = root / "tracking/1/synthetic-recorder/artifacts"
        (artifacts / "research").mkdir(parents=True)
        legacy._write(artifacts / "research/record-result.json", body)
        legacy._write(
            root / "recorder.json",
            {
                "artifact_directory": artifacts.relative_to(root).as_posix(),
                "recorder_id": "synthetic-recorder",
                "status_at_seal": "FINISHED",
                "artifacts": runner.inventory(artifacts),
            },
        )
        body["recorder_seal_sha256"] = file_hash(root / "recorder.json")
        body["files"] = runner.inventory(root, {"result.json"}, skip_tracking=True)
    else:
        body["files"] = legacy._inventory(root, {"result.json"})
    legacy._write(root / "result.json", {**body, "result_sha256": digest(body)})
    return spec


def test_frame_compares_all_cells_and_preserves_missing_locations(tmp_path):
    index = pd.Index(["one", "two", "three"], name="row")
    a = pd.DataFrame({"score": [1.0, np.nan, 2.0]}, index=index)
    b = pd.DataFrame({"score": [1.0 + 5e-13, np.nan, 2.0 + 2e-12]}, index=index)
    result = parity.compare_frame(a, b, tmp_path, "scores", column_tolerances={"score": 1e-12})
    assert result["state"] == "DIFFERENT"
    assert result["changed_cells"] == 2
    assert result["cells_exceeding_tolerance"] == 1
    all_changes = pd.read_parquet(tmp_path / "scores-cell-differences.parquet")
    assert len(all_changes) == 2
    assert all_changes["exceeds_tolerance"].tolist() == [False, True]


def test_frame_rejects_missing_rows_order_and_nullable_mask_changes(tmp_path):
    a = pd.DataFrame({"mask": pd.Series([True, pd.NA, False], dtype="boolean")})
    b = a.copy()
    b.loc[1, "mask"] = True
    actual = parity.compare_frame(a, b, tmp_path, "masks")
    assert actual["state"] == "DIFFERENT"
    assert actual["changed_cells"] == 1
    reverse = parity.compare_frame(a, a.iloc[::-1], tmp_path, "row-order")
    assert reverse["state"] == "DIFFERENT"
    assert reverse["ordered_indices_equal"] is False
    missing = parity.compare_frame(a, a.iloc[1:], tmp_path, "missing-row")
    assert missing["legacy_only_rows"] == 1


def test_event_tolerances_only_allow_cash_nav_and_keep_all_unmatched_events(tmp_path):
    a = [{"cash": 100.0, "net_asset_value": 200.0, "deal_amount": 10.0, "fee": 5.0}]
    b = [
        {
            "cash": 100.0 + 5e-7,
            "net_asset_value": 200.0 + 5e-7,
            "deal_amount": 10.0 + 1e-12,
            "fee": 5.0,
        },
        {"cash": 0},
    ]
    result = parity.compare_events(a, b, tmp_path, "events")
    assert result["state"] == "DIFFERENT"
    reasons = pd.read_parquet(tmp_path / "events-differences.parquet")
    assert len(reasons.query("exceeds_tolerance")) == 3
    assert "UNMATCHED_EVENT" in reasons["reason"].tolist()
    assert result["maximum_absolute_difference_by_field"]["deal_amount"] > 0


def test_verified_archive_comparison_includes_rejections_and_ledger_intersection(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    symbols = ["SH600000", "SH600001"]
    _archive(old, native=False, symbols=symbols, extra_policy=True)
    _archive(new, native=True, symbols=symbols, score_delta=5e-13, cash_delta=5e-7)
    before = legacy._inventory(old, set()), legacy._inventory(new, set())
    report = parity.compare_archives(old, new, tmp_path / "report")
    assert report["state"] == "WITHIN_DECLARED_TOLERANCES"
    assert report["comparisons"]["scores"]["state"] == "WITHIN_TOLERANCE"
    assert len(report["legacy_only_portfolios"]) == 2
    assert report["portfolios"]["valid-topk_dropout"]["legacy_state"] == "REJECTED"
    assert report["portfolios"]["test-topk_dropout"]["checks"]["holding_ages"]["state"] == "EXACT"
    assert (
        "ACCEPTED_NAV_POSITIONS_AND_AGES_UNAVAILABLE_AFTER_REJECTION"
        in report["portfolios"]["valid-topk_dropout"]["not_compared"]
    )
    assert (legacy._inventory(old, set()), legacy._inventory(new, set())) == before


def test_out_of_tolerance_result_is_retained_without_changing_thresholds(tmp_path):
    symbols = ["SH600000", "SH600001"]
    _archive(tmp_path / "old", native=False, symbols=symbols)
    _archive(tmp_path / "new", native=True, symbols=symbols, score_delta=1e-9, cash_delta=1e-4)
    report = parity.compare_archives(tmp_path / "old", tmp_path / "new", tmp_path / "report")
    assert report["state"] == "DIFFERENCES_FOUND"
    assert report["comparisons"]["scores"]["cells_exceeding_tolerance"] > 0
    assert report["portfolios"]["test-topk_dropout"]["state"] == "DIFFERENT"
    assert report["thresholds"]["ridge_score_absolute_tolerance"] == 1e-12
    assert (tmp_path / "report/parity.json").is_file()


def test_first200_projects_inputs_and_never_compares_fullfit_scores(tmp_path, monkeypatch):
    original = [f"sh.{600000 + number:06d}" for number in range(201)]
    source = tmp_path / "source"
    source.mkdir()
    legacy._write(
        source / "contract.json",
        {
            "instruments": original,
            "sessions": _panel(["SH600000"])[2].strftime("%Y-%m-%d").tolist(),
        },
    )
    pin = file_hash(source / "contract.json")
    prep = tmp_path / "prep"
    prep.mkdir()
    legacy._write(
        prep / "preparation.json",
        {
            "dataset_root": str(source),
            "scope": {
                "id": "subset200",
                "instruments": original[:200],
                "selection_rule": (
                    "FIRST200_IMMUTABLE_SOURCE_MEMBERSHIP_ORDER_BEFORE_PRICE_FILTERING"
                ),
            },
        },
    )
    symbols = [item.replace(".", "").upper() for item in original]
    _archive(tmp_path / "old", native=False, symbols=symbols, contract_pin=pin)
    _archive(
        tmp_path / "new",
        native=True,
        symbols=symbols[:200],
        contract_pin=pin,
        prep=prep,
        score_delta=1000,
    )
    # Values for each instrument depend on the original grid width in this fixture.
    # Copy the actual full-panel projection so the input comparison is meaningful.
    for filename in ("factors.parquet", "eligibility-labels.parquet", "execution-status.parquet"):
        frame = pd.read_parquet(tmp_path / "old/inputs" / filename)
        selected = frame.index.get_level_values("instrument").isin(symbols[:200])
        frame.loc[selected].to_parquet(tmp_path / "new/inputs" / filename)
    frozen = legacy._read(tmp_path / "new/model/frozen.json")
    new_spec = legacy._read(tmp_path / "new/spec.json")
    fit = parity._fit_index(
        pd.read_parquet(tmp_path / "new/inputs/factors.parquet"),
        pd.read_parquet(tmp_path / "new/inputs/eligibility-labels.parquet"),
        new_spec,
    )
    frozen["identity"]["fit_index_sha256"] = library_models._index_hash(fit)
    (tmp_path / "new/model/frozen.json").write_bytes(__import__("json").dumps(frozen).encode())
    result = legacy._read(tmp_path / "new/result.json")
    body = {key: value for key, value in result.items() if key != "result_sha256"}
    body["files"] = runner.inventory(tmp_path / "new", {"result.json"}, skip_tracking=True)
    (tmp_path / "new/result.json").write_bytes(
        __import__("json").dumps({**body, "result_sha256": digest(body)}).encode()
    )
    read_parquet = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert Path(path).name != "scores.parquet", (
            "fullfit scores must not be compared to subset fit"
        )
        return read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    report = parity.compare_archives(
        tmp_path / "old", tmp_path / "new", tmp_path / "report", mode="subset200-inputs"
    )
    assert report["state"] == "INPUTS_MATCH_ONLY"
    assert report["fit_index_binding"]["legacy_observed_matches_recorded"] is None
    assert report["comparisons"]["features"]["state"] == "EXACT"
    assert "scores" not in report["comparisons"] and report["portfolios"] == {}
    assert report["subset_membership"]["compared_instrument_count"] == 200


def test_fixed_membership_rejects_after_price_filter_or_reordering(tmp_path):
    parent = [f"SH{600000 + number:06d}" for number in range(201)]
    source = tmp_path / "contract.json"
    legacy._write(source, {"instruments": parent})
    prep = tmp_path / "prep"
    prep.mkdir()
    legacy._write(
        prep / "preparation.json",
        {
            "scope": {
                "id": "subset200",
                "instruments": parent[1:],
                "selection_rule": (
                    "FIRST200_IMMUTABLE_SOURCE_MEMBERSHIP_ORDER_BEFORE_PRICE_FILTERING"
                ),
            }
        },
    )
    spec = {
        "dataset_contract_sha256": file_hash(source),
        "preparation_sha256": file_hash(prep / "preparation.json"),
    }
    with pytest.raises(ValueError, match="FIXED_FIRST200_MEMBERSHIP"):
        parity._subset_membership(spec, prep, source)


def test_subset_execution_status_preserves_61_warmup_sessions_and_next_tail():
    days = pd.bdate_range("2023-01-02", periods=100)
    calendar = days.strftime("%Y-%m-%d").tolist()
    symbols = ["SH600000", "SH600001", "SH600002"]
    index = pd.MultiIndex.from_product([days, symbols], names=["datetime", "instrument"])
    controls = pd.DataFrame({"candidate": True, "tradestatus": "1"}, index=index)
    segments = {
        name: [calendar[start], calendar[start + 2]]
        for name, start in (("train", 65), ("valid", 70), ("test", 75))
    }
    actual, expected = parity._project_execution_status(controls, symbols[:2], segments, calendar)
    assert actual.index.equals(expected)
    assert len(actual) == (77 + 2 - (65 - 61)) * 2
    assert actual.index.get_level_values("datetime").min() == days[4]
    assert actual.index.get_level_values("datetime").max() == days[78]
    # A pinned-calendar expectation cannot hide an original missing warmup row.
    missing, required = parity._project_execution_status(
        controls.drop(index=(days[4], symbols[0])), symbols[:2], segments, calendar
    )
    assert not missing.index.equals(required)
    assert len(required) == len(expected)
