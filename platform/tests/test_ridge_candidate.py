"""Synthetic sealed model/portfolio and real Book; native Topk is a separate test.

The model fixture fits an explicit nonnative linear protocol double. Daily
feature collection, frozen linear prediction, READY verification, SQLite and the
Paper risk/OMS/accounting path are real. Virtual clocks stay inside test fixtures.
"""

# ruff: noqa: F811 -- pytest fixture imports intentionally match injected parameters.
from __future__ import annotations

import inspect
import json
import sys
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal as D
from types import SimpleNamespace

import pytest
from test_candidate_forward import daily_version, market, reseal, stamp
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_signal_portfolio import portfolio_double, run, signal_case  # noqa: F401
from test_step2_factor_contract_independent import contract as base_factor_data  # noqa: F401

from qtrade.execution import FeeSchedule
from qtrade.monitoring.data_freshness import Calendar
from qtrade.research import candidate_forward as documents
from qtrade.research import daily_ridge_signal as daily
from qtrade.research import data_versions, factor_evaluation, strategy_contract, topk_forward
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import ridge_candidate as ridge
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_paper import ForwardMarkOnlyTarget, ForwardTopkTarget
from qtrade.research.workflow import canonical
from scripts.freeze_ridge_candidate import freeze_artifact


@pytest.fixture
def factor_data(base_factor_data):
    # Shrink before building or fitting, never relabel a fitted larger model.
    del base_factor_data.instruments[5:]
    return base_factor_data


@pytest.fixture
def case(signal_case, tmp_path, monkeypatch):
    monkeypatch.setattr(native, "execute_native", portfolio_double)
    portfolio = tmp_path / "accepted-ridge"
    run(signal_case, portfolio, kind="FACTOR_RIDGE")
    monkeypatch.setattr(ridge, "native_runtime", lambda: {"test_double": "NOT_NATIVE_TOPK"})
    clock = [stamp(2, 8, 16)]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock[0] if tz is None else clock[0].astimezone(tz)

    for module in (daily, daily.forecast, data_versions, factor_evaluation, strategy_contract):
        monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(ridge, "_clock", lambda: clock[0])
    inputs = dict(
        model_root=signal_case.model_root,
        model_specification_sha256=signal_case.model_manifest["specification_sha256"],
        model_manifest_sha256=file_hash(signal_case.model_root / "manifest.json"),
        portfolio_root=portfolio,
        portfolio_manifest_sha256=file_hash(portfolio / "manifest.json"),
        opening_cash=D("100000"),
        fees=FeeSchedule("synthetic-fees", D("0.0003"), D("0.0005"), D("5")),
        source_revision="a" * 40,
        knowledge_policy=daily.READY_OBSERVED,
    )
    candidate = ridge.candidate_from_archive(**inputs)
    clock[0] = stamp(2, 8, 17)
    book = ridge.RidgeCandidatePaper.create(tmp_path / "ridge-paper", candidate, actor="test human")
    result = SimpleNamespace(
        inputs=inputs,
        clock=clock,
        frozen=candidate,
        book=book,
        setup=signal_case.setup,
        tmp_path=tmp_path,
        calendar=Calendar(
            {"valid_from": "2020-01-01", "valid_through": "2027-12-31", "weekday_closures": []}
        ),
    )
    yield result
    result.book.book.db.close()


def freeze(case, day=2, *, unknown=True):
    root = daily_version(case.setup, stamp(day).date(), "ridge-" + str(day), unknown=unknown)
    case.clock[0] = stamp(day)
    return root, case.book.freeze_daily(
        version_root=root, data_database=case.setup.data.database, calendar=case.calendar
    )


def session(case, day):
    return market(
        SimpleNamespace(
            frozen={"instruments": case.book.candidate["model"]["instruments"]},
            calendar=case.calendar,
        ),
        day,
    )


def test_artifact_cli_binds_actual_ridge_and_never_constructs_book(case, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("artifact freeze cannot create or start accounts")

    monkeypatch.setattr(ridge, "ForwardPaperBook", forbidden)
    fee_path = case.tmp_path / "fees.json"
    fee_path.write_bytes(canonical(documents._fee_document(case.inputs["fees"])))
    inputs = {k: v for k, v in case.inputs.items() if k != "fees"}
    output = case.tmp_path / "artifact-only"
    receipt = freeze_artifact(
        **inputs, fees_path=fee_path, fees_sha256=file_hash(fee_path), output_root=output
    )
    frozen = documents._read(output / "candidate.json")
    assert frozen["research_contract"]["signal_kind"] == "FACTOR_RIDGE"
    assert frozen["model"]["instruments"] == case.setup.data.instruments
    assert len(frozen["model"]["instruments"]) == 5
    assert len(frozen["model"]["ordered_factor_refs"]) == 3
    assert "base_candidate" not in frozen and "factor_ref" not in frozen
    assert not receipt["actual_account_created"] and not receipt["actual_account_started"]
    assert set(p.name for p in output.iterdir()) == {"receipt.json", "candidate.json"}


def test_daily_receipt_is_original_signed_complete_model_input_and_native_target(case):
    root, packet = freeze(case)
    receipt = packet["signal"]["ridge_receipt"]
    saved = list((case.book.root / "signals").glob("*/receipt.json"))
    assert len(saved) == 1 and documents._read(saved[0]) == receipt
    assert receipt["state"] == "SCORED" and len(receipt["rows"]) == 5
    assert len(receipt["factor_admission"]) == 3
    assert all(
        row["observed_at"] is None for rows in receipt["dependency_clocks"].values() for row in rows
    )
    assert not receipt["paper_admission"] and not receipt["portfolio_or_target_created"]
    assert not receipt["forecast_lineage"]["pickle_loaded"]
    assert isinstance(documents._target(packet["forward_target"]), ForwardTopkTarget)
    assert case.book.load_target("2026-11-03") == packet
    assert (
        case.book.freeze_daily(
            version_root=root, data_database=case.setup.data.database, calendar=case.calendar
        )
        == packet
    )
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 1
    for method in (
        ridge.candidate_from_archive,
        ridge.RidgeCandidatePaper.freeze_daily,
        ridge.RidgeCandidatePaper.observe,
    ):
        assert not {"now", "day", "clock"} & set(inspect.signature(method).parameters)


@pytest.mark.parametrize("change", ["scope", "features", "model_file", "parent_file"])
def test_changed_original_scope_feature_order_and_physical_dependencies_refuse(case, change):
    candidate = deepcopy(case.frozen)
    if change == "scope":
        candidate["model"]["instruments"].pop()
    elif change == "features":
        candidate["model"]["ordered_factor_refs"].reverse()
    else:
        path = case.inputs["model_root"] / "model.json"
        if change == "parent_file":
            spec = json.loads((case.inputs["model_root"] / "specification.json").read_bytes())
            from pathlib import Path

            path = Path(spec["parent"]["root"]) / "specification.json"
        path.write_bytes(path.read_bytes() + b" ")
    candidate["candidate_id"] = documents.candidate_identity(candidate)
    with pytest.raises(ValueError):
        ridge.validate_candidate(reseal(candidate))
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0


def test_target_packet_and_model_mutation_roll_back_together(case, monkeypatch):
    original = case.book.book.freeze

    def mutate_after_insert(*args, **kwargs):
        original(*args, **kwargs)
        path = case.inputs["model_root"] / "model.json"
        path.write_bytes(path.read_bytes() + b" ")

    monkeypatch.setattr(case.book.book, "freeze", mutate_after_insert)
    with pytest.raises(ValueError):
        freeze(case)
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0
    assert case.book.book.db.execute("SELECT COUNT(*) FROM ridge_target_packets").fetchone()[0] == 0


@pytest.mark.parametrize("boundary", ["before_commit", "completion"])
def test_actual_commit_clock_crossing_open_rolls_back_or_halts(case, monkeypatch, boundary):
    root = daily_version(case.setup, stamp(2).date(), "deadline", unknown=True)
    case.clock[0] = stamp(2)
    # freeze_daily's own actual-clock reads: start, generated, frozen, checked,
    # before COMMIT, after COMMIT. Daily and forecast clocks remain unchanged.
    values = [stamp(2)] * 6
    values[4 if boundary == "before_commit" else 5] = stamp(3, 1, 30)
    stream = iter(values)
    monkeypatch.setattr(ridge, "_clock", lambda: next(stream))
    with pytest.raises(ValueError, match="COMMIT"):
        case.book.freeze_daily(
            version_root=root, data_database=case.setup.data.database, calendar=case.calendar
        )
    count = 0 if boundary == "before_commit" else 1
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == count
    assert (
        case.book.book.db.execute("SELECT COUNT(*) FROM ridge_target_packets").fetchone()[0]
        == count
    )
    if count:
        assert (case.book.root / "freeze-failed.json").exists()
        assert case.book.book.bundle.risk.state.value == "HALTED"
        with pytest.raises(ValueError, match="FAILED_FREEZE"):
            case.book.start_new(actor="cannot resume")


def test_resealed_receipt_and_rebuilt_target_cannot_replace_original_book_target(case):
    _, packet = freeze(case)
    changed = deepcopy(packet)
    receipt = changed["signal"]["ridge_receipt"]
    receipt["rows"][0]["score"] = "123"
    changed["signal"]["ridge_receipt"] = reseal(receipt)
    target = case.book._target(changed["signal"])
    changed["target_id"] = target.identity
    changed["forward_target"] = documents._primitive(asdict(target))
    case.book.book.db.execute(
        "UPDATE ridge_target_packets SET target_id=?,payload=?",
        (target.identity, canonical(reseal(changed)).decode()),
    )
    with pytest.raises(ValueError, match="BOOK_TARGET_CHANGED"):
        case.book.load_target("2026-11-03")


def test_strict_unknown_clocks_no_signal_uses_real_book_without_orders_and_cannot_restart(case):
    case.inputs["knowledge_policy"] = daily.ROW_CLOCKS
    candidate = ridge.candidate_from_archive(**case.inputs)
    book = ridge.RidgeCandidatePaper.create(
        case.tmp_path / "strict-paper", candidate, actor="test human"
    )
    case.book.book.db.close()
    case.book = book
    book.start_new(actor="test explicit start")
    _, packet = freeze(case)
    assert isinstance(documents._target(packet["forward_target"]), ForwardMarkOnlyTarget)
    case.clock[0] = stamp(3, 8, 0)
    result = book.observe(session(case, 3))["observation"]
    assert result["status"] == "PAPER_MARK_ONLY" and result["orders"] == []
    assert result["fills"] == [] and result["holdings"] == {}
    reopened = ridge.RidgeCandidatePaper(book.root, candidate["candidate_id"])
    try:
        assert not reopened.status()["running"]
        with pytest.raises(ValueError, match="FRESH_START_ONLY"):
            reopened.start_new(actor="old start is not authority")
    finally:
        reopened.book.db.close()


def test_stale_ready_never_creates_target(case):
    root = daily_version(case.setup, stamp(2).date(), "stale", unknown=True)
    case.clock[0] = stamp(3)
    with pytest.raises(ValueError, match="PROSPECTIVE_LATEST_SESSION"):
        case.book.freeze_daily(
            version_root=root, data_database=case.setup.data.database, calendar=case.calendar
        )
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0


def test_halted_book_cannot_accept_new_targets_and_live_setting_is_rejected(case, monkeypatch):
    case.book.start_new(actor="test explicit start")
    case.book.book.bundle.runtime.kill(actor="test human", reason="deliberate halt")
    with pytest.raises(ValueError, match="RUNNING_NORMAL_BOOK_REQUIRED"):
        case.book.freeze_daily(
            version_root=case.setup.root,
            data_database=case.setup.data.database,
            calendar=case.calendar,
        )
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_DISABLED_REQUIRED"):
        ridge.validate_candidate(case.frozen)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="actual native Qlib Topk requires Linux"
)
def test_actual_native_topk_two_days_reuses_book_holdings_fees_and_ages(case, monkeypatch):
    pytest.importorskip("qlib")
    monkeypatch.setattr(ridge, "native_runtime", topk_forward.native_runtime)
    candidate = ridge.candidate_from_archive(**case.inputs)
    book = ridge.RidgeCandidatePaper.create(
        case.tmp_path / "native-paper", candidate, actor="test human"
    )
    case.book.book.db.close()
    case.book = book
    book.start_new(actor="test explicit native start")
    _, packet = freeze(case)
    case.clock[0] = stamp(3, 8, 0)
    first = book.observe(session(case, 3))["observation"]
    assert first["status"] == "PAPER_OBSERVED" and first["fills"] and first["holdings"]
    assert sum(D(fill["fee"]) for fill in first["fills"]) > 0
    assert book.load_target("2026-11-03") == packet
    _, _ = freeze(case, 3)
    case.clock[0] = stamp(4, 8, 0)
    second = book.observe(session(case, 4))["observation"]
    assert second["status"] == "PAPER_OBSERVED" and second["holdings"]
    assert book.status()["sessions"] == 2
    assert second["topk_decision"]["holding_counts"] == {s: 1 for s in first["holdings"]}
    assert second["holdings"] == first["holdings"] and second["fills"] == []
    assert book.book.holding_counts() == {s: 2 for s in second["holdings"]}
