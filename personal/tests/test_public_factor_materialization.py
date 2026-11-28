"""Bounded vector/reference and create-only gates; synthetic data is not acceptance."""

from __future__ import annotations

import copy
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from qtrade.research.qlib_core import public_factor_materialization as module
from qtrade.research.qlib_core.contract import inventory, read_json, write_once
from qtrade.research.workflow import digest

CLOCK = datetime(2026, 11, 4, 10, tzinfo=UTC)


def sample(count=300, code="sh.600000", seed=23):
    random = np.random.default_rng(seed)
    sessions = pd.bdate_range("2023-01-02", periods=count).strftime("%Y-%m-%d").tolist()
    close = 10 * np.exp(np.cumsum(random.normal(0.0001, 0.01, count)))
    opening = close * (1 + random.uniform(-0.01, 0.01, count))
    frame = pd.DataFrame(
        {
            "date": sessions,
            "instrument": code,
            "hfq_open": opening,
            "hfq_close": close,
            "hfq_high": np.maximum(opening, close) * 1.03,
            "hfq_low": np.minimum(opening, close) * 0.97,
            "volume": random.uniform(10000, 100000, count),
            "amount": random.uniform(1e5, 1e6, count),
            "adjustment_valid": True,
        }
    )
    return sessions, frame


def test_bridge_uses_original_hfq_raw_shares_and_amount_without_factors_or_fills():
    sessions, frame = sample()
    frame["close"], frame["factor"] = 999.0, 888.0
    original = frame.copy(deep=True)
    rows = module.bridge_rows(frame, sessions, "sh.600000")
    assert rows[0]["close"] == frame.iloc[0]["hfq_close"]
    assert rows[0]["volume"] == frame.iloc[0]["volume"]
    assert rows[0]["amount"] == frame.iloc[0]["amount"]
    assert rows[0]["adjustment_valid"] is True and rows[0]["turnover_rate"] is None
    pd.testing.assert_frame_equal(frame, original)
    with pytest.raises(ValueError, match="SOURCE_ROW_ORDER"):
        module.bridge_rows(frame.iloc[::-1], sessions, "sh.600000")


@pytest.mark.parametrize("gap", [None, 30, 110])
def test_batched_windows_match_scalar_values_and_reasons_without_mask_compression(gap):
    sessions, frame = sample()
    _, benchmark = sample(code="sh.510300", seed=91)
    rows = module.bridge_rows(frame, sessions, "sh.600000")
    bench = module.bridge_rows(benchmark, sessions, "sh.510300")
    if gap is not None:
        rows = rows[:gap] + rows[gap + 1 :]
        bench[gap + 7]["close"] = None
        rows[-4]["high"] = rows[-4]["low"] = rows[-4]["close"]
    original = copy.deepcopy(rows)
    values, reasons = module.batch_values(rows, sessions, bench)
    checks = module._reference_checks(
        rows, sessions, values, reasons, bench, CLOCK, CLOCK, CLOCK, "sh.600000"
    )
    assert checks and all(row["passed"] for row in checks), [r for r in checks if not r["passed"]]
    assert rows == original
    if gap is None:
        assert len({r["factor_id"] for r in checks if r["reference_value"] is not None}) == 11
    else:
        assert reasons["natr14_low"].iloc[-1] == "MISSING_SESSION"
        assert math.isnan(values["natr14_low"].iloc[-1])


def test_missing_flat_benchmark_stays_unavailable_and_never_manufactures_beta_zero():
    sessions, frame = sample()
    rows = module.bridge_rows(frame, sessions, "sh.600000")
    _, reasons = module.batch_values(rows, sessions, None)
    assert reasons["residual_momentum20_skip5"].iloc[-1] == "REAL_SH510300_BENCHMARK_REQUIRED"
    bench = copy.deepcopy(rows)
    for row in bench:
        row["close"] = 10.0
    values, reasons = module.batch_values(rows, sessions, bench)
    assert reasons["idiosyncratic_vol60_low"].iloc[-1] == "BENCHMARK_VARIANCE_UNIDENTIFIABLE"
    assert pd.isna(values["idiosyncratic_vol60_low"].iloc[-1])


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    root = tmp_path / "accepted-synthetic-parent"
    root.mkdir()
    sessions, frame = sample()
    members = [f"sh.{600000 + i:06d}" for i in range(4000)]
    selected = members[:200]
    # Fixtures deliberately change member completeness, never the first200 rule.
    for i, code in enumerate([*selected, "sh.510300"]):
        target = root / (
            "benchmark/sh.510300.parquet" if code == "sh.510300" else "daily/" + code + ".parquet"
        )
        target.parent.mkdir(exist_ok=True)
        copied = frame.copy()
        copied["instrument"] = code
        if i == 0:
            copied.loc[50, "adjustment_valid"] = False
        if code == "sh.510300":
            _, copied = sample(code=code, seed=55)
        copied.to_parquet(target)
        (root / "raw" / code).mkdir(parents=True)
        for basis in ("raw", "hfq"):
            write_once(
                root / "raw" / code / (basis + ".json"),
                {"observed_at": CLOCK.isoformat(), "fixture_not_real_market_data": True},
            )
    write_once(
        root / "contract.json",
        {"dataset_id": "synthetic", "instruments": members, "sessions": sessions},
    )
    pins = inventory(root)
    manifest = {"files": pins}
    write_once(root / "manifest.json", manifest)
    write_once(root / "quality-acceptance.json", {"fixture": "ADMISSION_IS_EXPLICITLY_MOCKED"})
    data = {
        "dataset_id": "synthetic",
        "instruments": members,
        "sessions": sessions,
        "physical_files_verified_in_this_read": True,
        "quality": {"large_run_allowed": True},
        "contract_sha256": module.file_hash(root / "contract.json"),
        "manifest_sha256": module.file_hash(root / "manifest.json"),
    }
    proof = {
        "state": "PASSED",
        "formal_experiments_allowed": True,
        "instrument_count": 4000,
        "actual_covered_instruments": 4000,
        "rows_checked": 4000 * len(sessions),
        "observed_at": CLOCK.isoformat(),
        "market_benchmark": {
            "state": "SOURCE_RECONSTRUCTION_PASSED",
            "instrument": "sh.510300",
            "rows_checked": len(sessions),
        },
    }
    monkeypatch.setattr(module, "verify_acceptance", lambda *a, **k: proof)
    monkeypatch.setattr(module.dynamic_pool, "load_general_dataset", lambda *a, **k: data)
    return root, data, proof, selected


def materialize(dataset, output):
    root, data, _, _ = dataset
    return module.materialize(
        dataset_root=root,
        output=output,
        contract_sha256=data["contract_sha256"],
        manifest_sha256=data["manifest_sha256"],
        acceptance_sha256=module.file_hash(root / "quality-acceptance.json"),
        source_revision="a" * 40,
        audit_asof=CLOCK,
    )


def test_materialization_preserves_first200_full_grid_pins_and_create_only_output(
    dataset, tmp_path
):
    root, data, _, selected = dataset
    original = inventory(root)
    target = tmp_path / "new-materialization"
    receipt = materialize(dataset, target)
    assert receipt["state"] == "MATERIALIZED_REFERENCE_CHECKED"
    assert receipt["selected_original_codes"] == selected
    assert receipt["numeric_validation"]["finite_verified_factor_count"] == 11
    assert receipt["column_order"] == list(module.COLUMNS) and len(module.COLUMNS) == 11
    assert len(receipt["coverage"]) == 12
    turnover = receipt["coverage"][-1]
    assert not turnover["selectable_column"] and turnover["finite_rows"] == 0
    values = pd.read_parquet(target / "public-features.parquet")
    assert len(values) == 200 * len(data["sessions"])
    assert values.index.get_level_values("instrument")[:200].tolist() == [
        code[:2].upper() + code[3:] for code in selected
    ]
    assert receipt["historical_pit_certified"] is receipt["model_fit"] is False
    assert inventory(root) == original
    assert (
        digest({k: v for k, v in receipt.items() if k != "materialization_id"})
        == receipt["materialization_id"]
    )
    assert inventory(target, excluded=("materialization.json",)) == receipt["files"]
    assert (
        read_json(target / "materialization.json")["materialization_id"]
        == receipt["materialization_id"]
    )
    with pytest.raises(ValueError, match="CREATE_ONLY_OUTPUT"):
        materialize(dataset, target)


def test_failed_acceptance_and_output_inside_source_reject_before_first_write(dataset, tmp_path):
    root, _, proof, _ = dataset
    proof["state"] = "WIRING_ONLY"
    target = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="FORMAL_PARENT_NOT_ACCEPTED"):
        materialize(dataset, target)
    assert not target.exists()
    with pytest.raises(ValueError, match="DISJOINT_OUTPUT"):
        materialize(dataset, root / "must-not-write-source")


def test_actual_input_pin_drift_refuses_output_before_first_write(dataset, tmp_path):
    root, _, _, selected = dataset
    target = tmp_path / "must-not-exist"
    (root / "raw" / selected[0] / "raw.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="INPUT_PHYSICAL_PIN"):
        materialize(dataset, target)
    assert not target.exists()


def test_failed_parity_or_fewer_than_ten_finite_factors_cannot_be_passed(
    dataset, tmp_path, monkeypatch
):
    # The gate must not count matched nulls or a positive coverage count as numeric acceptance.
    check = {"factor_id": "amihud20", "reference_value": 0.1, "passed": False}
    monkeypatch.setattr(module, "_reference_checks", lambda *a, **k: [check.copy()])
    failed = materialize(dataset, tmp_path / "failed-parity-preserved")
    assert failed["state"] == "FAILED_REFERENCE_PARITY"
    assert (tmp_path / "failed-parity-preserved/materialization.json").is_file()
    check["passed"] = True
    incomplete = materialize(dataset, tmp_path / "incomplete-finite-count-preserved")
    assert incomplete["state"] == "INCOMPLETE_NUMERICAL_COVERAGE"
    assert incomplete["numeric_validation"]["finite_verified_factor_count"] == 1
    assert incomplete["numeric_validation"]["minimum_required"] == 10


def test_wrong_benchmark_identity_rejects_before_first_output_write(dataset, tmp_path):
    _, _, proof, _ = dataset
    proof["market_benchmark"]["instrument"] = "SYNTHETIC_INDEX"
    target = tmp_path / "not-created"
    with pytest.raises(ValueError, match="BENCHMARK_INDEPENDENT_ACCEPTANCE"):
        materialize(dataset, target)
    assert not target.exists()
