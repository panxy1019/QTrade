"""Actual native execution over labelled synthetic benchmark/market files.

Only the common benchmark reader is a small scope double. Native Qlib strategy,
Exchange, SimulatorExecutor, Account, matching and original audits are real.
Windows without Qlib is explicitly skipped, never substituted with fixture PnL.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import qlib_benchmark_portfolio as portfolio
from qtrade.research import qlib_benchmark_strategies as strategies
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical


@pytest.fixture
def case(tmp_path, monkeypatch):
    root = tmp_path / "synthetic-benchmark"
    provider = root / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir()
    days = pd.bdate_range("2024-01-02", periods=55)
    names = [f"SH600{i:03d}" for i in range(25)]
    string_days = [str(day.date()) for day in days]
    for name in ("day.txt", "day_future.txt"):
        (provider / "calendars" / name).write_text("\n".join(string_days) + "\n")
    for name in ("all.txt", "workflow_supported.txt"):
        (provider / "instruments" / name).write_text(
            "".join(f"{code}\t{string_days[0]}\t{string_days[-1]}\n" for code in names)
        )
    columns = {}
    raw_rows = []
    for i, code in enumerate(names):
        closes = np.array([10 + i * 0.1 + day * 0.01 + (day % 3) * 0.03 for day in range(55)])
        fields = {field: closes.copy() for field in ("open", "high", "low", "close", "vwap")}
        fields.update(
            {
                field: np.full(55, value)
                for field, value in (
                    ("volume", 1e7),
                    ("amount", 1e8),
                    ("factor", 1.0),
                    ("capacity", 500.0),
                    ("buy_block", 0.0),
                    ("sell_block", 0.0),
                    ("change", 0.0),
                )
            }
        )
        folder = provider / "features" / code.lower()
        folder.mkdir(parents=True)
        for field, values in fields.items():
            np.array([0.0, *values], dtype="<f4").tofile(folder / (field + ".day.bin"))
            columns[(code, "$" + field)] = values.astype("float32")
        raw_rows.extend((day, code, float(value)) for day, value in zip(days, closes, strict=True))
    quotes = pd.DataFrame(
        [
            {field: columns[(code, field)][offset] for field in portfolio.original.QUOTE_FIELDS}
            for code in names
            for offset in range(55)
        ],
        index=pd.MultiIndex.from_product([names, days], names=["instrument", "datetime"]),
    )
    raw = (
        pd.DataFrame(raw_rows, columns=["datetime", "instrument", "close"])
        .set_index(["datetime", "instrument"])
        .sort_index()
    )
    index = pd.MultiIndex.from_product([days[25:50], names], names=["datetime", "instrument"])
    scores = pd.Series(
        [float((i + day) % 25) for day in range(25) for i in range(25)],
        index=index,
        name="score",
        dtype="float64",
    )
    score_path = tmp_path / "synthetic-scores.parquet"
    scores.to_frame().to_parquet(score_path)
    labels = pd.Series(0.001, index=index, name="label", dtype="float64")
    eligibility = pd.Series(True, index=index, name="eligible")
    contract = {
        **AUTHORITY,
        "benchmark_id": "synthetic-only-common-benchmark",
        "instruments": names,
        "calendar": string_days,
        "sessions": string_days[25:50],
        "segments": [{"name": "valid", "start": string_days[25], "end": string_days[49]}],
        "portfolio": {
            "topk": 20,
            "n_drop": 2,
            "hold_thresh": 2,
            "risk_degree": "0.8",
            "initial_cash": "1000000",
        },
        "execution": {
            "buy_cost_bps": "8",
            "sell_cost_bps": "13",
            "min_cost": "5",
            "trade_unit": 100,
            "deal_price": "open",
        },
    }
    (root / "contract.json").write_bytes(canonical(signed(contract)))
    pins = {
        p.relative_to(root).as_posix(): file_hash(p) for p in provider.rglob("*") if p.is_file()
    }
    (root / "preparation.json").write_bytes(canonical({"provider_files": pins}))
    (root / "manifest.json").write_bytes(
        canonical(
            signed(
                {
                    **AUTHORITY,
                    "files": {
                        "preparation.json": {
                            "sha256": file_hash(root / "preparation.json"),
                            "bytes": (root / "preparation.json").stat().st_size,
                        }
                    },
                }
            )
        )
    )

    def read_contract(path, expected_sha256=None):
        assert path == root
        if expected_sha256 is not None:
            assert expected_sha256 == file_hash(root / "contract.json")
        return contract

    def schedule(value, segment):
        assert segment == "valid" and value == contract
        return [
            {
                "session": string_days[i],
                "decision_at": string_days[i] + "T15:05:00+08:00",
                "execution_session": string_days[i + 1],
                "execution_at": string_days[i + 1] + "T09:30:00+08:00",
            }
            for i in range(25, 50)
        ]

    library = SimpleNamespace(
        read_contract=read_contract,
        schedule=schedule,
        load_eligibility=lambda _: eligibility,
        load_labels=lambda _: labels.copy(),
        load_raw_closes=lambda _: raw.copy(),
        load_quotes=lambda _: quotes.copy(),
    )
    monkeypatch.setattr(portfolio, "_library", lambda: library)
    # Keep this synthetic scope test independent of the parent's unfinished bundle source.
    monkeypatch.setattr(
        portfolio,
        "SOURCES",
        (
            "src/qtrade/research/qlib_benchmark_portfolio.py",
            "src/qtrade/research/qlib_benchmark_strategies.py",
            "scripts/run_qlib_benchmark_portfolio.py",
        ),
    )
    return SimpleNamespace(
        root=root,
        scores=score_path,
        raw=raw,
        quotes=quotes,
        contract=contract,
        library=library,
        days=days,
        names=names,
    )


def run(case, output, strategy):
    return portfolio.run_portfolio(
        benchmark_root=case.root,
        benchmark_sha256=file_hash(case.root / "contract.json"),
        score_path=case.scores,
        algorithm_id="synthetic-fixed-signal",
        strategy_id=strategy,
        segment="valid",
        output_root=output,
        source_revision="a" * 40,
    )


def rebind_provider(case):
    pins = {
        p.relative_to(case.root).as_posix(): file_hash(p)
        for p in (case.root / "provider").rglob("*")
        if p.is_file()
    }
    (case.root / "preparation.json").write_bytes(canonical({"provider_files": pins}))
    (case.root / "manifest.json").write_bytes(
        canonical(
            signed(
                {
                    **AUTHORITY,
                    "files": {
                        "preparation.json": {
                            "sha256": file_hash(case.root / "preparation.json"),
                            "bytes": (case.root / "preparation.json").stat().st_size,
                        }
                    },
                }
            )
        )
    )


def rebind_archive(output):
    manifest = json.loads((output / "manifest.json").read_bytes())
    manifest.pop("evidence_sha256")
    manifest["files"] = {
        p.relative_to(output).as_posix(): file_hash(p)
        for p in output.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    (output / "manifest.json").write_bytes(canonical(signed(manifest)))


def test_loading_purges_label_endpoint_without_dropping_execution_or_shifting_signal(case):
    _, schedule, prediction, labels, _ = portfolio._load(case.root, None, case.scores, "valid")
    assert len(schedule) == 25 and len(prediction) == 625
    assert prediction.index.get_level_values("datetime").min() == case.days[25]
    assert schedule[0]["execution_session"] == str(case.days[26].date())
    assert labels.xs(case.days[49]).isna().all()
    assert labels.xs(case.days[48]).notna().all()


@pytest.mark.parametrize("strategy", strategies.STRATEGIES)
def test_actual_native_all_seven_strategies_single_continuous_account_and_archive(
    case, tmp_path, strategy
):
    pytest.importorskip("qlib", reason="actual Qlib is required, no fixture execution fallback")
    output = tmp_path / strategy
    result = run(case, output, strategy)
    assert result["executed_sessions"] == 25
    assert result["packages"]["continuous_native_backtest_calls"] == 1
    assert result["packages"]["engine_account_initializations"] == 1
    assert result["metrics"]["ic"] is result["metrics"]["rank_ic"] is None
    diagnostic = json.loads((output / "diagnostics.json").read_bytes())
    assert diagnostic["minimum_pairs"] == 30 and diagnostic["ic_valid_days"] == 0
    assert diagnostic["days"][0]["reason"] == "INSUFFICIENT_PAIRS"
    assert diagnostic["days"][-1]["reason"] == "SEGMENT_ENDPOINT_PURGED"
    assert portfolio.verify_portfolio(output, benchmark_root=case.root) == result
    orders = json.loads((output / "execution-orders.json").read_bytes())
    positions = json.loads((output / "positions.json").read_bytes())
    ages = json.loads((output / "holding-steps.json").read_bytes())
    assert positions[0]["holdings"] and any(row["deal_amount"] > 0 for row in orders)
    # Synthetic capacity really clips matching; requested prior-close quantities are not fake fills.
    assert any(row["requested_amount"] > row["deal_amount"] for row in orders)
    if strategy in {"equal_5session", "equal_20session"}:
        period = 5 if strategy == "equal_5session" else 20
        sessions = {str(case.days[26 + step].date()) for step in range(25) if step % period == 0}
        assert all(row["session"] in sessions for row in orders)
        assert max(ages[4]["holding_steps"].values()) >= 5
    for name in (
        "predictions.parquet",
        "ordinal-selection-signal.parquet",
        "accounting.json",
        "provider-inventory.json",
        "decisions.json",
        "source",
    ):
        assert (output / name).exists()


def test_invalid_score_grid_and_live_setting_fail_without_accepted_result(
    case, tmp_path, monkeypatch
):
    monkeypatch.setattr(portfolio.execution_context, "capture", lambda: {"unit_boundary": True})
    scores = pd.read_parquet(case.scores).iloc[1:]
    scores.to_parquet(case.scores)
    output = tmp_path / "missing-score"
    with pytest.raises(ValueError, match="COMPLETE_COMMON"):
        run(case, output, "equal_daily")
    failure = json.loads((output / "failure.json").read_bytes())
    assert failure["accepted_nav"] is None and failure["performance_rank"] is None
    assert not (output / "result.json").exists()
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_DISABLED"):
        run(case, tmp_path / "live", "equal_daily")
    assert not (tmp_path / "live").exists()


def test_failed_native_execution_retains_partial_evidence_and_never_retries(
    case, tmp_path, monkeypatch
):
    monkeypatch.setattr(portfolio.execution_context, "capture", lambda: {"unit_boundary": True})
    calls = []

    def fail(*args):
        calls.append(1)
        error = ValueError("NATIVE_FIXTURE_FAILURE")
        error.qtrade_benchmark_context = {
            "decisions": [{"session": "synthetic"}],
            "accepted_nav": None,
        }
        raise error

    monkeypatch.setattr(portfolio, "_execute", fail)
    output = tmp_path / "partial"
    with pytest.raises(ValueError, match="NATIVE_FIXTURE_FAILURE"):
        run(case, output, "equal_daily")
    assert len(calls) == 1 and (output / "partial-execution.json").exists()
    with pytest.raises(ValueError, match="FAILED_OUTPUT"):
        portfolio.verify_portfolio(output, benchmark_root=case.root)


def test_actual_native_directional_limit_does_not_apply_opposite_side_mask(case, tmp_path):
    pytest.importorskip("qlib", reason="actual native directional matching required")
    code, day = case.names[-1], case.days[26]
    path = case.root / "provider/features" / code.lower() / "sell_block.day.bin"
    values = np.fromfile(path, dtype="<f4")
    values[27] = 1  # header + execution offset26; sell limit must not block BUY
    values.tofile(path)
    case.quotes.loc[(code, day), "$sell_block"] = np.float32(1)
    rebind_provider(case)
    output = tmp_path / "directional"
    run(case, output, "equal_daily")
    orders = json.loads((output / "execution-orders.json").read_bytes())
    assert any(
        row["session"] == str(day.date())
        and row["instrument"] == code
        and row["direction"] == 1
        and row["deal_amount"] > 0
        for row in orders
    )


def test_actual_native_missing_held_close_rejects_before_account_update(case, tmp_path):
    pytest.importorskip("qlib", reason="actual held-mark rejection required")
    code, gap = case.names[-1], 27
    provider = case.root / "provider"
    for path in (provider / "features" / code.lower()).glob("*.day.bin"):
        values = np.fromfile(path, dtype="<f4")
        values[gap + 1] = np.nan
        values.tofile(path)
    case.quotes.loc[(code, case.days[gap]), :] = np.nan
    intervals = "".join(
        (
            f"{name}\t{case.days[0].date()}\t{case.days[gap - 1].date()}\n"
            f"{name}\t{case.days[gap + 1].date()}\t{case.days[-1].date()}\n"
        )
        if name == code
        else f"{name}\t{case.days[0].date()}\t{case.days[-1].date()}\n"
        for name in case.names
    )
    (provider / "instruments/workflow_supported.txt").write_text(intervals)
    rebind_provider(case)
    output = tmp_path / "unpriced"
    with pytest.raises(portfolio.original.HeldMarkUnavailable):
        run(case, output, "equal_5session")
    rejection = json.loads((output / "rejected-unpriced-holdings.json").read_bytes())
    assert rejection["context"]["accepted_nav"] is None
    assert rejection["context"]["price_filled_or_carried"] is False
    assert not (output / "result.json").exists()


@pytest.mark.parametrize("fault", ["fee", "decision", "source"])
def test_native_archive_rejects_resigned_accounting_decision_or_source_tampering(
    case, tmp_path, fault
):
    pytest.importorskip("qlib", reason="actual native archive is required")
    output = tmp_path / fault
    run(case, output, "equal_5session")
    if fault == "fee":
        path = output / "execution-orders.json"
        rows = json.loads(path.read_bytes())
        rows[0]["fee"] += 1
        path.write_bytes(canonical(rows))
    elif fault == "decision":
        path = output / "decisions.json"
        rows = json.loads(path.read_bytes())
        rows[0]["prior_nav"] = 10
        path.write_bytes(canonical(rows))
    else:
        path = output / "source/src/qtrade/research/qlib_benchmark_strategies.py"
        path.write_bytes(path.read_bytes() + b"\n# altered\n")
    rebind_archive(output)
    with pytest.raises(ValueError):
        portfolio.verify_portfolio(output, benchmark_root=case.root)
