"""Continuous-account long execution; native tests are explicitly dependency gated."""

# ruff: noqa: F811 -- pytest fixture imports intentionally match fixture parameters.
from __future__ import annotations

import json
import math
import shutil
from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401

from qtrade.monitoring.data_freshness import signed
from qtrade.research import factor_long_backtest as long
from qtrade.research import factor_long_evaluation as evaluation
from qtrade.research import factor_strategy_backtest as native
from qtrade.research.data_versions import DataVersionCatalog, content_id, file_hash
from qtrade.research.factor_registry import FactorRegistry


def budgets(**changes):
    return {
        "score_rows": 10000,
        "score_bytes": 16 * 1024**2,
        "quote_cells": 100000,
        "quote_bytes": 16 * 1024**2,
        "max_peak_rss_bytes": 4 * 1024**3,
        "total_seconds": 300,
        "output_bytes": 64 * 1024**2,
        "minimum_free_bytes": 1,
        **changes,
    }


def _native_provider(provider, root, days, instruments, *, missing=None):
    """Real Qlib binary format, synthetic and version-bound in the sealed fixture."""
    for code in instruments:
        rows = pq.read_table(root / "stocks" / code[2:] / "daily.parquet").to_pylist()
        lookup = {str(row["date"]): float(row["close"]) for row in rows}
        closes = [lookup.get(day, np.nan) for day in days]
        folder = provider / "features" / code.lower()
        folder.mkdir(parents=True)
        fields = {name.removeprefix("$"): list(closes) for name in native.QUOTE_FIELDS}
        for field, value in (
            ("volume", 1e7),
            ("amount", 1e9),
            ("capacity", 1e5),
            ("factor", 1),
            ("buy_block", 0),
            ("sell_block", 0),
            ("change", 0),
        ):
            fields[field] = [value if math.isfinite(close) else np.nan for close in closes]
        if missing is not None and missing[0] == code:
            for values in fields.values():
                values[days.index(missing[1])] = np.nan
        for field, values in fields.items():
            np.array([0.0, *values], dtype="<f4").tofile(folder / (field + ".day.bin"))


@pytest.fixture
def long_case(strategy_data, tmp_path):
    """Expose a reusable sealed long/provider/settings fixture to comparison tests."""
    setup = strategy_data
    original = setup.root
    stage = original.parents[1] / "stage-native"
    shutil.copytree(original, stage)
    _native_provider(stage / "provider", original, setup.data.days, setup.data.instruments)
    (stage / "version.json").unlink()
    old = json.loads((original / "version.json").read_bytes())
    reload = json.loads((stage / "provider-reload.json").read_bytes())
    provider_files = {
        path.relative_to(stage).as_posix(): file_hash(path)
        for path in (stage / "provider").rglob("*")
        if path.is_file()
    }
    reload["provider_sha256"] = content_id(provider_files, {})
    reload.pop("evidence_sha256")
    (stage / "provider-reload.json").write_text(json.dumps(signed(reload)))
    files = {
        path.relative_to(stage).as_posix(): file_hash(path)
        for path in stage.rglob("*")
        if path.is_file()
    }
    old.pop("evidence_sha256")
    identity = content_id(files, old["bindings"])
    (stage / "version.json").write_text(
        json.dumps(signed({**old, "version_id": identity, "files": files}))
    )
    root = original.parent / identity
    # Windows scanners can transiently retain a directory handle after hundreds
    # of binary writes. Admission happens only after this independent copy is
    # complete; the fixture need not exercise a directory-rename primitive.
    shutil.copytree(stage, root)
    DataVersionCatalog(setup.data.database, original.parents[1]).admit(
        identity, now=datetime.now(UTC)
    )
    report = setup.data.evaluate(root)
    request = deepcopy(setup.request)
    request["evaluation_ref"] = {
        name: report[name]
        for name in ("evaluation_id", "specification_sha256", "report_manifest_sha256")
    }
    reference = setup.freeze(request, evidence=report)
    archive = tmp_path / "long-evaluation"
    manifest = evaluation.evaluate_long(
        version_root=root,
        data_database=setup.data.database,
        registry=FactorRegistry(setup.data.registry.database, read_only=True),
        request=setup.data.request,
        segments=[
            {
                "name": "diagnostic",
                "start": setup.data.request["decisions"][0]["session"],
                "end": setup.data.request["decisions"][-1]["session"],
            }
        ],
        budgets={
            "dependency_cells": 1_000_000,
            "chunk_sessions": 2,
            "chunk_seconds": 300,
            "total_seconds": 300,
            "output_bytes": 64 * 1024**2,
            "minimum_free_bytes": 1,
        },
        output_root=archive,
        source_revision="c" * 40,
        now=datetime.now(UTC),
    )
    return SimpleNamespace(
        setup=setup,
        root=root,
        reference=reference,
        archive=archive,
        manifest=manifest,
        spec=json.loads((archive / "specification.json").read_bytes()),
        output=tmp_path / "long-backtest",
        report=report,
    )


def run_case(case, *, limits=None, output=None, reference=None, root=None):
    return long.run_long_backtest(
        version_root=root or case.root,
        data_database=case.setup.data.database,
        registry=FactorRegistry(case.setup.data.registry.database, read_only=True),
        long_archive=case.archive,
        long_specification_sha256=case.manifest["specification_sha256"],
        reference_definition=reference or case.reference,
        budgets=limits or budgets(),
        output_root=output or case.output,
        source_revision="d" * 40,
    )


def _new_parent(case, tmp_path, request, now):
    archive = tmp_path / "different-parent"
    manifest = evaluation.evaluate_long(
        version_root=case.root,
        data_database=case.setup.data.database,
        registry=FactorRegistry(case.setup.data.registry.database, read_only=True),
        request=request,
        segments=[
            {
                "name": "diagnostic",
                "start": request["decisions"][0]["session"],
                "end": request["decisions"][-1]["session"],
            }
        ],
        budgets={
            "dependency_cells": 1_000_000,
            "chunk_sessions": 2,
            "chunk_seconds": 300,
            "total_seconds": 300,
            "output_bytes": 64 * 1024**2,
            "minimum_free_bytes": 1,
        },
        output_root=archive,
        source_revision="c" * 40,
        now=now,
    )
    return SimpleNamespace(
        **(
            vars(case)
            | {
                "archive": archive,
                "manifest": manifest,
                "spec": json.loads((archive / "specification.json").read_bytes()),
                "output": tmp_path / "different-execution",
            }
        )
    )


def backend_double(provider, instruments, schedule, prediction, config):
    """An accounting boundary double; its explicit marker never claims native acceptance."""
    first = prediction.index.get_level_values("datetime").min()
    code = prediction.xs(first, level="datetime").idxmax()
    calendar = (provider / "calendars/day.txt").read_text().splitlines()
    amount = 100.0
    opening = long._provider_price(
        provider, calendar, code, schedule[0]["execution_session"], "open"
    )
    fee = max(config["exchange"]["min_cost"], amount * opening * config["exchange"]["open_cost"])
    cash = config["account"] - amount * opening - fee
    previous = config["account"]
    positions, records, steps = [], [], []
    for index, item in enumerate(schedule):
        day = item["execution_session"]
        close = long._provider_price(provider, calendar, code, day, "close")
        nav = cash + amount * close
        cost, value = (fee, amount * opening) if index == 0 else (0.0, 0.0)
        records.append(
            {
                "return": (nav - previous + cost) / previous,
                "cost": cost / previous,
                "turnover": value / previous,
                "bench": 0.0,
                "account": nav,
                "total_cost": fee,
            }
        )
        positions.append(
            {
                "session": day,
                "cash": cash,
                "holdings": {code: amount},
                "close_prices": {code: close},
                "market_value": amount * close,
                "net_asset_value": nav,
            }
        )
        steps.append({"session": day, "holding_steps": {code: index + 1}})
        previous = nav
    report = pd.DataFrame(records, index=pd.to_datetime([x["execution_session"] for x in schedule]))
    orders = [
        {
            "session": schedule[0]["execution_session"],
            "instrument": code,
            "direction": 1,
            "requested_amount": amount,
            "deal_amount": amount,
            "trade_value": amount * opening,
            "fee": fee,
            "price": opening,
        }
    ]
    return (
        report,
        positions,
        {
            "pyqlib": "0.9.7",
            "fixture_only": "ACCOUNTING_BOUNDARY_DOUBLE_NOT_NATIVE_ACCEPTANCE",
            "execution_orders": orders,
            "holding_steps_by_session": steps,
            "held_marks_checked_before_account_update": True,
            "continuous_native_backtest_calls": 1,
        },
    )


def test_compact_scores_match_v1_without_label_filter_or_date_shift(long_case):
    case = long_case
    expected = native.prepare_scores(
        case.reference,
        case.report,
        factors=case.setup.data.registry,
        version_root=case.root,
        data_database=case.setup.data.database,
    )
    prediction, labels = long.assemble_scores(
        long_archive=case.archive,
        manifest=case.manifest,
        spec=case.spec,
        factor_ref=case.reference["spec"]["factor_ref"],
        budgets=budgets(),
    )
    old_prediction, old_labels = native.score_series(expected)
    pd.testing.assert_series_equal(prediction, old_prediction)
    pd.testing.assert_series_equal(labels, old_labels)
    assert long._schedule(case.spec) == expected["schedule"]
    assert len(case.manifest["chunks"]) == 3


def test_one_engine_call_archives_real_account_identities_with_boundary_double(
    long_case, monkeypatch
):
    case = long_case
    calls = []

    def execute(*args):
        calls.append(args[2])
        return backend_double(*args)

    monkeypatch.setattr(native, "execute_native", execute)
    original_files = {
        path: path.read_bytes()
        for path in (case.setup.data.database, case.setup.data.registry.database)
    }
    result = run_case(case)
    assert len(calls) == 1 and len(calls[0]) == len(case.setup.data.request["decisions"])
    assert result == long.verify_long_backtest(
        case.output,
        long_archive=case.archive,
        long_specification_sha256=case.manifest["specification_sha256"],
    )
    assert (
        result["total_fees"] > 0
        and result["native_accounting"]["cash_shares_nav_cost_turnover_reconciled"]
    )
    contract = json.loads((case.output / "contract.json").read_bytes())
    assert (
        contract["reference_settings"]["scope"] == "SETTINGS_ONLY_DOES_NOT_EXTEND_OLD_REGISTRATION"
    )
    assert contract["parent_experiment_id"] == case.manifest["experiment_id"]
    assert not result["original_registration_modified"] and not result["paper_admission"]
    assert {path: path.read_bytes() for path in original_files} == original_files
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        run_case(case)


@pytest.mark.parametrize(
    "field",
    [
        "score_rows",
        "score_bytes",
        "quote_cells",
        "quote_bytes",
        "max_peak_rss_bytes",
        "output_bytes",
        "minimum_free_bytes",
    ],
)
def test_explicit_resource_budgets_fail_without_retry(long_case, monkeypatch, field):
    case = long_case
    monkeypatch.setattr(native, "execute_native", backend_double)
    limits = budgets(**{field: 10**30 if field == "minimum_free_bytes" else 1})
    # quote_bytes is enforced inside the real core; preserve the same guard in
    # this accounting-only double without importing an unavailable Qlib package.
    if field == "quote_bytes":

        def reject(*args):
            raise ValueError("FACTOR_BACKTEST_QUOTE_BYTE_BUDGET_EXCEEDED")

        monkeypatch.setattr(native, "execute_native", reject)
    with pytest.raises(ValueError):
        run_case(case, limits=limits)
    assert (case.output / "failure.json").exists()
    assert not (case.output / "manifest.json").exists()
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        run_case(case)


@pytest.mark.parametrize("kind", ["parent_hash", "ready", "reference_source"])
def test_input_or_source_mismatch_fails_before_account_execution(long_case, monkeypatch, kind):
    case = long_case

    def forbidden(*_):
        raise AssertionError("engine must not run")

    monkeypatch.setattr(native, "execute_native", forbidden)
    if kind == "parent_hash":
        case.manifest["specification_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="EXPECTED_SPECIFICATION_MISMATCH"):
            run_case(case)
    elif kind == "ready":
        with pytest.raises(ValueError, match="NEW_LONG_READY_BINDING_MISMATCH"):
            run_case(case, root=case.setup.root)
    else:
        reference = deepcopy(case.reference)
        name = next(iter(reference["source"]["files"]))
        reference["source"]["files"][name] = "0" * 64
        with pytest.raises(ValueError):
            run_case(case, reference=reference)
    assert (case.output / "failure.json").exists()


@pytest.mark.parametrize(
    "name",
    [
        "predictions.parquet",
        "labels.parquet",
        "positions.json",
        "execution-orders.json",
        "source/scripts/run_qlib_worker.py",
    ],
)
def test_output_tamper_rejected(long_case, monkeypatch, name):
    case = long_case
    monkeypatch.setattr(native, "execute_native", backend_double)
    run_case(case)
    path = case.output / name
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="ARCHIVE_PHYSICAL_HASH"):
        long.verify_long_backtest(
            case.output,
            long_archive=case.archive,
            long_specification_sha256=case.manifest["specification_sha256"],
        )


def test_rejected_held_mark_retains_exact_exposure_without_nav(long_case, monkeypatch):
    case = long_case

    def rejected(provider, instruments, schedule, prediction, config):
        context = {
            "session": schedule[2]["execution_session"],
            "cash": 123.0,
            "holdings": {instruments[0]: 100.0},
            "accepted_nav": None,
            "unpriced_holdings": [{"instrument": instruments[0], "amount": 100.0}],
            "price_filled_or_carried": False,
            "execution_orders": [],
        }
        raise native.HeldMarkUnavailable(context)

    monkeypatch.setattr(native, "execute_native", rejected)
    with pytest.raises(native.HeldMarkUnavailable):
        run_case(case)
    rejection = json.loads((case.output / "rejected-execution-context.json").read_bytes())
    failure = json.loads((case.output / "failure.json").read_bytes())
    assert rejection["context"]["cash"] == 123
    assert rejection["context"]["accepted_nav"] is None
    assert failure["rejected_context_sha256"] == rejection["evidence_sha256"]
    assert failure["automatic_retry"] is False and not (case.output / "manifest.json").exists()


@pytest.mark.parametrize("fault", ["cash", "shares", "fee", "nav", "steps"])
def test_independent_account_reconciliation_rejects_faults(long_case, fault):
    case = long_case
    prediction, _ = long.assemble_scores(
        long_archive=case.archive,
        manifest=case.manifest,
        spec=case.spec,
        factor_ref=case.reference["spec"]["factor_ref"],
        budgets=budgets(),
    )
    report, positions, packages = backend_double(
        case.root / "provider",
        case.setup.data.instruments,
        long._schedule(case.spec),
        prediction,
        native.native_config(case.reference),
    )
    orders = packages["execution_orders"]
    if fault == "cash":
        positions[2]["cash"] += 10
    elif fault == "shares":
        code = next(iter(positions[2]["holdings"]))
        positions[2]["holdings"][code] += 100
    elif fault == "fee":
        orders[0]["fee"] += 10
    elif fault == "nav":
        report.iloc[2, report.columns.get_loc("account")] += 10
    else:
        steps = packages["holding_steps_by_session"]
        code = next(iter(steps[2]["holding_steps"]))
        steps[2]["holding_steps"][code] = 1
        with pytest.raises(ValueError, match="HOLDING_STEPS_NOT_CONTINUOUS"):
            long._audit_holding_steps(positions, orders, steps)
        return
    with pytest.raises(ValueError, match="ACCOUNTING_"):
        long.audit_accounting(report, positions, orders, 1_000_000)


def test_all_null_diagnostic_labels_do_not_invent_ic_or_affect_native_net_metrics(long_case):
    case = long_case
    prediction, labels = long.assemble_scores(
        long_archive=case.archive,
        manifest=case.manifest,
        spec=case.spec,
        factor_ref=case.reference["spec"]["factor_ref"],
        budgets=budgets(),
    )
    report, _, _ = backend_double(
        case.root / "provider",
        case.setup.data.instruments,
        long._schedule(case.spec),
        prediction,
        native.native_config(case.reference),
    )
    expected, _ = long._metrics(report, prediction, labels)
    metrics, diagnostics = long._metrics(report, prediction, labels * np.nan)
    assert metrics["ic"] is metrics["rank_ic"] is None and diagnostics == []
    assert metrics["total_return_net"] == expected["total_return_net"]


def test_real_parent_null_labels_do_not_remove_signals(long_case, tmp_path, monkeypatch):
    case = long_case
    request = deepcopy(case.setup.data.request)
    request["label_horizon_sessions"] = 20
    barrier = datetime.fromisoformat(request["decisions"][-1]["decision_at"])
    immature = _new_parent(case, tmp_path, request, barrier)
    prediction, labels = long.assemble_scores(
        long_archive=immature.archive,
        manifest=immature.manifest,
        spec=immature.spec,
        factor_ref=case.reference["spec"]["factor_ref"],
        budgets=budgets(),
    )
    old_prediction, _ = long.assemble_scores(
        long_archive=case.archive,
        manifest=case.manifest,
        spec=case.spec,
        factor_ref=case.reference["spec"]["factor_ref"],
        budgets=budgets(),
    )
    pd.testing.assert_series_equal(prediction, old_prediction)
    assert labels.isna().all()
    monkeypatch.setattr(native, "execute_native", backend_double)
    result = run_case(immature)
    assert result["metrics"]["ic"] is result["metrics"]["rank_ic"] is None
    assert result["executed_sessions"] == len(request["decisions"])


def test_no_signal_day_remains_in_continuous_execution_calendar(long_case, tmp_path, monkeypatch):
    case = long_case
    request = deepcopy(case.setup.data.request)
    missing_day = request["decisions"][2]["session"]
    request["decisions"][2]["decision_at"] = missing_day + "T07:00:00+00:00"
    no_signal = _new_parent(case, tmp_path, request, datetime.now(UTC))
    monkeypatch.setattr(native, "execute_native", backend_double)
    result = run_case(no_signal)
    contract = json.loads((no_signal.output / "contract.json").read_bytes())
    assert contract["no_signal_sessions"] == [missing_day]
    assert result["executed_sessions"] == len(request["decisions"])
    steps = json.loads((no_signal.output / "holding-steps.json").read_bytes())
    assert list(steps[2]["holding_steps"].values()) == [3]


def test_real_native_forced_chunks_equal_v1_single_continuous_account(long_case):
    pytest.importorskip("qlib", reason="Native Qlib absent; no native acceptance claim")
    case = long_case
    scores = native.prepare_scores(
        case.reference,
        case.report,
        factors=case.setup.data.registry,
        version_root=case.root,
        data_database=case.setup.data.database,
    )
    old, old_positions, old_packages = native.native_backtest(
        case.root / "provider", case.reference, scores
    )
    result = run_case(case)
    actual = pd.read_parquet(case.output / "portfolio-report.parquet")
    pd.testing.assert_frame_equal(actual, old)
    assert json.loads((case.output / "positions.json").read_bytes()) == old_positions
    assert (
        json.loads((case.output / "execution-orders.json").read_bytes())
        == old_packages["execution_orders"]
    )
    assert result["total_fees"] == pytest.approx(
        sum(row["fee"] for row in old_packages["execution_orders"])
    )
    steps = json.loads((case.output / "holding-steps.json").read_bytes())
    boundary = 2
    common = set(steps[boundary - 1]["holding_steps"]) & set(steps[boundary]["holding_steps"])
    assert any(
        steps[boundary]["holding_steps"][code] == steps[boundary - 1]["holding_steps"][code] + 1
        for code in common
    )
    assert (
        long.verify_long_backtest(
            case.output,
            long_archive=case.archive,
            long_specification_sha256=case.manifest["specification_sha256"],
        )
        == result
    )
