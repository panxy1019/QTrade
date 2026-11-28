"""Synthetic READY/virtual-clock integration with the real durable Paper engine.

Only the optional native test calls Qlib; its skip is not Linux/native evidence.
All accounts and data live exclusively in pytest temporary directories. Run with
PYTHONHASHSEED=0 at interpreter startup; changing it inside Python is insufficient.
"""

# ruff: noqa: F811 -- imported pytest fixtures intentionally match injected parameters.
from __future__ import annotations

import inspect
import json
import shutil
from dataclasses import asdict, replace
from datetime import date, timedelta
from decimal import Decimal as D
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_candidate_forward import case as legacy_case  # noqa: F401
from test_candidate_forward import daily_version, market, reseal, stamp
from test_experiment_comparison import accepted_archives  # noqa: F401
from test_factor_research_worker import archive  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401

from qtrade.research import candidate_forward as legacy
from qtrade.research import execution_context
from qtrade.research import observed_candidate as observed
from qtrade.research.data_versions import DataVersionCatalog, content_id, file_hash
from qtrade.research.experiment_comparison import ArchiveInput
from qtrade.research.forward_paper import ForwardMarkOnlyTarget, ForwardTopkTarget
from qtrade.research.topk_forward import ALLOCATION
from qtrade.research.workflow import canonical


@pytest.fixture
def case(legacy_case, monkeypatch):
    clock = [stamp(2, 8, 16)]
    monkeypatch.setattr(observed, "_clock", lambda: clock[0])
    before = canonical(legacy_case.frozen)
    frozen = observed.freeze_candidate(
        legacy_case.frozen, source_revision="a" * 40, knowledge_policy=observed.READY_OBSERVED
    )
    assert canonical(legacy_case.frozen) == before
    clock[0] = stamp(2, 8, 17)
    book = observed.ObservedCandidatePaper.create(
        legacy_case.tmp_path / "observed-paper", frozen, actor="synthetic human init"
    )
    return SimpleNamespace(
        legacy=legacy_case,
        clock=clock,
        frozen=frozen,
        book=book,
        setup=legacy_case.setup,
        calendar=legacy_case.calendar,
        tmp_path=legacy_case.tmp_path,
    )


def version(case, *, day=2, unknown=True, change=None, nonce="observed"):
    root = daily_version(case.setup, date(2026, 11, day), nonce, unknown=unknown)
    if change is None:
        return root
    stage = case.tmp_path / ("changed-stage-" + nonce)
    shutil.copytree(root, stage)
    for symbol in case.legacy.frozen["instruments"]:
        path = stage / "stocks" / symbol[2:] / "daily.parquet"
        rows = pq.read_table(path).to_pylist()
        change(rows, symbol)
        pq.write_table(pa.Table.from_pylist(rows), path)
    manifest = json.loads((stage / "version.json").read_bytes())
    files = {
        p.relative_to(stage).as_posix(): file_hash(p)
        for p in stage.rglob("*")
        if p.is_file() and p.name != "version.json"
    }
    identity = content_id(files, manifest["bindings"])
    (stage / "version.json").write_bytes(
        canonical(reseal({**manifest, "files": files, "version_id": identity}))
    )
    changed = root.parent / identity
    shutil.copytree(stage, changed)
    DataVersionCatalog(case.setup.data.database, case.setup.root.parents[1]).admit(
        identity, now=stamp(day, 8, 1)
    )
    return changed


def freeze(case, root=None):
    case.clock[0] = stamp(2)
    return case.book.freeze_daily(
        version_root=root or version(case),
        data_database=case.setup.data.database,
        calendar=case.calendar,
    )


def start(case):
    case.clock[0] = stamp(2, 8, 20)
    case.book.start_new(actor="synthetic explicit human")


def test_new_identity_embeds_unchanged_strict_contract_and_pins_actual_startup(case):
    assert case.frozen["schema_version"] == observed.SCHEMA
    assert case.frozen["base_candidate"] == legacy.validate_candidate(case.legacy.frozen)
    assert case.frozen["execution_context"] == execution_context.capture()
    assert case.frozen["implementation_sources"] == observed._sources()
    assert all(
        case.frozen["implementation_sources"][name] == checksum
        for name, checksum in legacy._sources().items()
    )
    strict = observed.freeze_candidate(case.legacy.frozen, source_revision="a" * 40)
    assert strict["knowledge_policy"] == observed.ROW_CLOCKS
    assert strict["candidate_id"] != case.frozen["candidate_id"]
    with pytest.raises(ValueError, match="SOURCE_REVISION"):
        observed.freeze_candidate(case.legacy.frozen, source_revision="not-a-release")
    with pytest.raises(ValueError, match="CANDIDATE_IDENTITY"):
        observed.validate_candidate(
            reseal({**case.frozen, "knowledge_policy": observed.ROW_CLOCKS})
        )
    assert not hasattr(case.book, "recover")
    for method in (
        observed.freeze_candidate,
        observed.ObservedCandidatePaper.create,
        case.book.start_new,
        case.book.freeze_daily,
        case.book.observe,
    ):
        assert not {"now", "day", "date", "clock"} & set(inspect.signature(method).parameters)


def test_artifact_cli_defaults_to_strict_and_never_creates_or_reuses_an_account(case):
    from scripts.freeze_observed_candidate import freeze_artifact

    source = case.tmp_path / "freeze-input"
    source.mkdir()
    path = source / "candidate.json"
    legacy._write(path, case.legacy.frozen)
    original = path.read_bytes()
    output = case.tmp_path / "freeze-export"
    receipt = freeze_artifact(
        base_candidate=path,
        base_file_sha256=file_hash(path),
        output_root=output,
        source_revision="b" * 40,
    )
    assert receipt["knowledge_policy"] == observed.ROW_CLOCKS
    assert receipt["candidate_file_sha256"] == file_hash(output / "candidate.json")
    assert path.read_bytes() == original
    assert set(p.name for p in output.iterdir()) == {"candidate.json", "receipt.json"}
    assert all(
        receipt[field] is False
        for field in [
            "actual_account_created",
            "actual_account_started",
            "daily_target_frozen",
            "future_data_admitted",
        ]
    )
    first = (output / "candidate.json").read_bytes()
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        freeze_artifact(
            base_candidate=path,
            base_file_sha256=file_hash(path),
            output_root=output,
            source_revision="b" * 40,
        )
    assert (output / "candidate.json").read_bytes() == first
    refused = case.tmp_path / "wrong-input-export"
    with pytest.raises(ValueError, match="BASE_PHYSICAL_HASH"):
        freeze_artifact(
            base_candidate=path,
            base_file_sha256="0" * 64,
            output_root=refused,
            source_revision="b" * 40,
        )
    assert not refused.exists()


def test_ready_observation_keeps_null_clocks_and_real_account_risk_oms_fills(case):
    start(case)
    root = version(case)
    packet = freeze(case, root)
    signal = packet["signal"]
    assert signal["scores"] and signal["label_horizon_sessions"] == 0
    assert signal["source_row_publication_clocks_certified"] is False
    assert all(
        row["available_at"] is None and row["observed_at"] is None
        for rows in signal["dependency_clocks"].values()
        for row in rows
    )
    assert (
        signal["ready_admission"]["event"]["event_id"] == signal["data_binding"]["ready_event_id"]
    )
    assert all(
        file_hash(root / name) == checksum
        for name, checksum in signal["input_physical_sha256"].items()
    )
    assert case.book.load_target("2026-11-03") == packet
    assert packet["forward_target"]["source_revision"] == case.frozen["source_revision"]
    assert packet["forward_target"]["source_revision"] != case.legacy.frozen["source_revision"]
    assert freeze(case, root) == packet
    case.clock[0] = stamp(3, 8, 0)
    result = case.book.observe(market(case.legacy, 3))
    assert result["observation"]["cash"] == "4995.00"
    assert result["observation"]["net_asset_value"] == "10495.00"
    assert len(result["observation"]["orders"]) == len(result["observation"]["fills"]) == 1
    assert case.book.book.holding_counts() == {s: 1 for s in result["observation"]["holdings"]}
    assert case.book.observe(market(case.legacy, 3)) == result
    assert len(case.book.book.bundle.journal.applied_trade_payloads()) == 1


def test_strict_null_rows_remain_mark_only_and_legacy_candidate_is_unchanged(case):
    strict = observed.freeze_candidate(case.legacy.frozen, source_revision="a" * 40)
    book = observed.ObservedCandidatePaper.create(
        case.tmp_path / "strict-paper", strict, actor="synthetic init"
    )
    case.clock[0] = stamp(2)
    packet = book.freeze_daily(
        version_root=version(case), data_database=case.setup.data.database, calendar=case.calendar
    )
    assert packet["signal"]["scores"] == {}
    assert isinstance(legacy._target(packet["forward_target"]), ForwardMarkOnlyTarget)
    assert {row["reason"] for row in packet["signal"]["factor_admission"][0]["excluded"]} == {
        "DEPENDENCY_AVAILABILITY_UNKNOWN"
    }
    assert legacy.validate_candidate(case.legacy.frozen) == case.frozen["base_candidate"]


@pytest.mark.parametrize("field", ["available_at", "observed_at"])
def test_unknown_rows_never_hide_any_declared_future_clock(case, field):
    def late(rows, symbol):
        rows[-2][field] = "2100-01-01T00:00:00+00:00"

    packet = freeze(case, version(case, change=late))
    assert packet["signal"]["scores"] == {}
    assert {r["reason"] for r in packet["signal"]["factor_admission"][0]["excluded"]} == {
        "DEPENDENCY_NOT_KNOWN_AT_DECISION"
    }


@pytest.mark.parametrize("problem", ["gap", "nonpositive"])
def test_ready_policy_does_not_fill_missing_or_nonpositive_closes(case, problem):
    def change(rows, symbol):
        if problem == "gap":
            rows.pop()
        else:
            rows[-1]["close"] = "0"

    packet = freeze(case, version(case, change=change))
    assert packet["signal"]["scores"] == {}
    assert {r["reason"] for r in packet["signal"]["factor_admission"][0]["excluded"]} == {
        "INCOMPLETE_POSITIVE_CLOSE_GRID"
    }


@pytest.mark.parametrize("point", ["computed", "generated", "frozen", "after_insert", "commit"])
def test_each_actual_clock_boundary_rejects_crossing_the_next_open_atomically(
    case, monkeypatch, point
):
    root = version(case)
    before, opened = stamp(3, 1, 29), stamp(3, 1, 30)
    times = [before] * 7
    index = {"computed": 1, "generated": 2, "frozen": 3, "after_insert": 4, "commit": 5}[point]
    times[index:] = [opened] * (7 - index)
    stream = iter(times)
    monkeypatch.setattr(observed, "_clock", lambda: next(stream))
    with pytest.raises(ValueError, match="CLOCK"):
        case.book.freeze_daily(
            version_root=root, data_database=case.setup.data.database, calendar=case.calendar
        )
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0
    assert (
        case.book.book.db.execute("SELECT COUNT(*) FROM observed_target_packets").fetchone()[0] == 0
    )


def test_post_commit_deadline_failure_retains_evidence_and_cannot_start_or_reopen_for_execution(
    case, monkeypatch
):
    root = version(case)
    stream = iter([stamp(3, 1, 29)] * 6 + [stamp(3, 1, 30)])
    monkeypatch.setattr(observed, "_clock", lambda: next(stream))
    with pytest.raises(ValueError, match="COMMIT_COMPLETION_CLOCK"):
        case.book.freeze_daily(
            version_root=root, data_database=case.setup.data.database, calendar=case.calendar
        )
    assert (case.book.root / "freeze-failed.json").is_file()
    assert (
        case.book.book.db.execute("SELECT COUNT(*) FROM observed_target_packets").fetchone()[0] == 1
    )
    assert case.book.book.bundle.risk.state.value == "HALTED"
    with pytest.raises(ValueError, match="FAILED_FREEZE_REQUIRES_REVIEW"):
        case.book.start_new(actor="cannot reuse a late freeze")


@pytest.mark.parametrize("change", ["file", "admission", "candidate", "sources"])
def test_input_event_candidate_and_source_changes_during_computation_cannot_freeze(
    case, monkeypatch, change
):
    root = version(case)
    collect = observed.daily.collect_features
    original_admission = observed._admission

    def changed(*args, **kwargs):
        result = collect(*args, **kwargs)
        if change == "file":
            path = root / "provider/calendars/day.txt"
            path.write_bytes(path.read_bytes() + b"\n")
        elif change == "admission":

            def other(*args):
                value = original_admission(*args)
                value["version"]["admitted_at"] = stamp(2, 8, 2).isoformat()
                return value

            monkeypatch.setattr(observed, "_admission", other)
        elif change == "candidate":
            path = case.book.root / "candidate.json"
            path.write_bytes(
                canonical(reseal({**case.frozen, "created_at": stamp(2, 8, 18).isoformat()}))
            )
        else:
            monkeypatch.setattr(observed, "_sources", lambda: {})
        return result

    monkeypatch.setattr(observed.daily, "collect_features", changed)
    with pytest.raises(ValueError):
        freeze(case, root)
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0


def test_target_and_new_packet_rollback_together_after_native_insert_failure(case, monkeypatch):
    root = version(case)
    original = case.book.book.freeze

    def broken(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("synthetic interrupt after native insert")

    monkeypatch.setattr(case.book.book, "freeze", broken)
    with pytest.raises(RuntimeError, match="synthetic interrupt"):
        freeze(case, root)
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0
    assert (
        case.book.book.db.execute("SELECT COUNT(*) FROM observed_target_packets").fetchone()[0] == 0
    )
    monkeypatch.setattr(case.book.book, "freeze", original)
    assert freeze(case, root) == case.book.load_target("2026-11-03")


def test_physical_change_after_native_target_insert_rolls_back_the_whole_transaction(
    case,
    monkeypatch,
):
    root = version(case)
    original = case.book.book.freeze

    def changed(*args, **kwargs):
        identity = original(*args, **kwargs)
        path = root / "provider/instruments/workflow_supported.txt"
        path.write_bytes(path.read_bytes() + b"\n")
        return identity

    monkeypatch.setattr(case.book.book, "freeze", changed)
    with pytest.raises(ValueError):
        freeze(case, root)
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0
    assert not case.book.book.db.execute("SELECT 1 FROM observed_target_packets").fetchone()


def test_future_admission_and_stale_input_never_become_prospective_targets(case, monkeypatch):
    root = version(case)
    read = observed._admission

    def future(*args):
        value = read(*args)
        value["version"]["admitted_at"] = stamp(2, 8, 35).isoformat()
        return value

    monkeypatch.setattr(observed, "_admission", future)
    with pytest.raises(ValueError, match="READY_NOT_YET_KNOWN"):
        freeze(case, root)
    monkeypatch.setattr(observed, "_admission", read)
    case.clock[0] = stamp(4)
    with pytest.raises(ValueError, match="LATEST_COMPLETE_DAILY_VERSION_REQUIRED"):
        case.book.freeze_daily(
            version_root=root, data_database=case.setup.data.database, calendar=case.calendar
        )
    assert not case.book.book.db.execute("SELECT 1 FROM targets").fetchone()


def test_real_two_day_holding_age_and_mark_only_cash_holdings_fees(case):
    start(case)
    freeze(case)
    case.clock[0] = stamp(3, 8, 0)
    first = case.book.observe(market(case.legacy, 3))["observation"]

    def unavailable(rows, symbol):
        rows[-1]["close"] = None

    root = version(case, day=3, change=unavailable, nonce="second-day")
    case.clock[0] = stamp(3)
    packet = case.book.freeze_daily(
        version_root=root, data_database=case.setup.data.database, calendar=case.calendar
    )
    assert isinstance(legacy._target(packet["forward_target"]), ForwardMarkOnlyTarget)
    case.clock[0] = stamp(4, 8, 0)
    result = case.book.observe(market(case.legacy, 4, raw_close=D("12")))["observation"]
    assert result["orders"] == result["fills"] == []
    assert result["cash"] == first["cash"] and result["holdings"] == first["holdings"]
    assert result["net_asset_value"] == "10995.00"
    assert case.book.book.holding_counts() == {s: 2 for s in result["holdings"]}


def test_new_store_start_and_reopening_never_adopt_or_replay_authority(case):
    with pytest.raises(ValueError, match="NEW_STORE_REQUIRED"):
        observed.ObservedCandidatePaper.create(case.book.root, case.frozen, actor="human")
    with pytest.raises(ValueError, match="OVERLAPS"):
        observed.ObservedCandidatePaper.create(
            case.legacy.book.root / "nested", case.frozen, actor="human"
        )
    reopened = observed.ObservedCandidatePaper(case.book.root, case.frozen["candidate_id"])
    assert reopened.status()["running"] is False
    with pytest.raises(ValueError, match="FRESH_ACCOUNT_START_ONLY"):
        reopened.start_new(actor="old unopened store is not a new start")
    # Opening the second runtime also fences the first journal; no old grant
    # is reactivated. The remaining checks use another genuinely fresh store.
    with pytest.raises(RuntimeError, match="fenced"):
        start(case)
    assert case.book.book.bundle.risk.state.value == "HALTED"
    case.book = observed.ObservedCandidatePaper.create(
        case.tmp_path / "another-fresh-store", case.frozen, actor="new synthetic init"
    )
    start(case)
    with pytest.raises(ValueError, match="FRESH_ACCOUNT_START_ONLY"):
        case.book.start_new(actor="replay")
    freeze(case)
    reopened = observed.ObservedCandidatePaper(case.book.root, case.frozen["candidate_id"])
    assert reopened.status()["running"] is False
    case.clock[0] = stamp(3, 8, 0)
    with pytest.raises(Exception, match="halted|HALTED|running|Running|started"):
        reopened.observe(market(case.legacy, 3))
    assert reopened.book.bundle.oms.orders == ()


def test_initial_start_failure_consumes_its_grant(case, monkeypatch):
    def failed(*args, **kwargs):
        raise RuntimeError("synthetic reconciliation failed")

    monkeypatch.setattr(case.book.book, "recover", failed)
    with pytest.raises(RuntimeError, match="reconciliation"):
        start(case)
    assert (case.book.root / "started.json").is_file()
    with pytest.raises(ValueError, match="FRESH_ACCOUNT_START_ONLY"):
        start(case)


def test_stale_historical_execution_unknown_constraints_and_held_missing_price_fail_closed(case):
    start(case)
    freeze(case)
    case.clock[0] = stamp(4, 8, 0)
    with pytest.raises(ValueError, match="ACTUAL_EXECUTION_DAY_REQUIRED"):
        case.book.observe(market(case.legacy, 3))
    case.clock[0] = stamp(3, 8, 0)
    bad_calendar = replace(market(case.legacy, 3), calendar_evidence="changed")
    with pytest.raises(ValueError, match="OBSERVED_SESSION_LINEAGE"):
        case.book.observe(bad_calendar)
    first = case.book.observe(market(case.legacy, 3))["observation"]
    assert first["holdings"]
    root = version(case, day=3, nonce="held-day")
    case.clock[0] = stamp(3)
    case.book.freeze_daily(
        version_root=root, data_database=case.setup.data.database, calendar=case.calendar
    )
    case.clock[0] = stamp(4, 8, 0)
    result = case.book.observe(replace(market(case.legacy, 4), securities={}))["observation"]
    assert result["status"] == "HALTED_UNVALUED"
    assert result["net_asset_value"] is None and result["orders"] == []
    assert case.book.status()["risk_state"] == "HALTED"


def test_unknown_execution_constraints_block_orders_using_original_book(case):
    start(case)
    freeze(case)
    case.clock[0] = stamp(3, 8, 0)
    result = case.book.observe(market(case.legacy, 3, st=None))["observation"]
    assert result["orders"] == result["fills"] == []
    assert set(result["blocked"].values()) == {"UNKNOWN_TRADING_CONSTRAINTS"}


def test_changed_packet_and_changed_version_cannot_rewrite_a_frozen_day(case):
    root = version(case)
    packet = freeze(case, root)
    other = version(case, nonce="different-version")
    with pytest.raises(ValueError, match="DAILY_VERSION_ALREADY_FROZEN"):
        freeze(case, other)
    packet["signal"]["knowledge_policy"] = observed.ROW_CLOCKS
    case.book.book.db.execute(
        "UPDATE observed_target_packets SET payload=?", (canonical(reseal(packet)).decode(),)
    )
    with pytest.raises(ValueError, match="TARGET_IDENTITY"):
        case.book.load_target("2026-11-03")


@pytest.mark.parametrize("field", ["scores", "clocks", "exclusions", "physical_hashes"])
def test_rehashed_signal_proofs_and_even_rebuilt_targets_cannot_replace_original_book_bytes(
    case,
    field,
):
    packet = freeze(case)
    signal = packet["signal"]
    symbol = next(iter(signal["scores"]))
    if field == "scores":
        signal["scores"][symbol] = str(D(signal["scores"][symbol]) + 1)
    elif field == "clocks":
        signal["dependency_clocks"][symbol][-1]["observed_at"] = stamp(2, 8, 0).isoformat()
    elif field == "exclusions":
        signal["factor_admission"][0]["excluded"].append(
            {"instrument": symbol, "reason": "forged exclusion"}
        )
    else:
        signal["input_physical_sha256"]["version.json"] = "0" * 64
    case.book.book.db.execute(
        "UPDATE observed_target_packets SET payload=?", (canonical(reseal(packet)).decode(),)
    )
    with pytest.raises(ValueError, match="TARGET_IDENTITY"):
        case.book.load_target("2026-11-03")
    # Re-signing the entire new packet, target and ID still cannot manufacture
    # the separately persisted original native target/frozen_at row.
    target = case.book._target(signal)
    packet.update(forward_target=legacy._primitive(asdict(target)), target_id=target.identity)
    case.book.book.db.execute(
        "UPDATE observed_target_packets SET payload=?", (canonical(reseal(packet)).decode(),)
    )
    with pytest.raises(ValueError, match="NATIVE_TARGET_CHANGED"):
        case.book.load_target("2026-11-03")


def test_aware_monotonic_clocks_source_context_and_live_guards(case, monkeypatch):
    root = version(case)
    stream = iter([stamp(2), stamp(2) - timedelta(seconds=1), stamp(2)])
    monkeypatch.setattr(observed, "_clock", lambda: next(stream))
    with pytest.raises(ValueError, match="COMPUTATION_CLOCK"):
        case.book.freeze_daily(
            version_root=root, data_database=case.setup.data.database, calendar=case.calendar
        )
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_DISABLED_REQUIRED"):
        case.book.status()
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setenv("PYTHONHASHSEED", "1")
    with pytest.raises(ValueError, match="REQUIRES_CPYTHON_STARTED"):
        case.book.status()


def test_actual_optional_native_topk_reuses_original_policy_and_paper_pipeline(
    case,
    accepted_archives,
):
    pytest.importorskip("qlib", reason="requires actual native Qlib; no native unit substitute")
    original = case.legacy.frozen["research_definition"]["spec"]["portfolio"]
    base = legacy.candidate_from_archive(
        ArchiveInput(accepted_archives[0]),
        name="observed-native",
        opening_cash=D("10000"),
        fees=legacy._fees(case.legacy.frozen["fees"]),
        topk=original["topk"],
        risk_degree=D(original["risk_degree"]),
        source_revision="f" * 40,
        allocation_method=ALLOCATION,
        now=stamp(2, 8, 15),
    )
    frozen = observed.freeze_candidate(
        base, source_revision="a" * 40, knowledge_policy=observed.READY_OBSERVED
    )
    case.book = observed.ObservedCandidatePaper.create(
        case.tmp_path / "native-observed", frozen, actor="synthetic native init"
    )
    start(case)
    packet = freeze(case)
    assert isinstance(legacy._target(packet["forward_target"]), ForwardTopkTarget)
    case.clock[0] = stamp(3, 8, 0)
    result = case.book.observe(market(case.legacy, 3))["observation"]
    assert result["topk_decision"]["signal_session"] == "2026-11-02"
    assert result["orders"] and result["fills"]
    assert all(row["status"] == "FILLED" for row in result["orders"])
    first_cash = D(result["cash"])
    first_quantity = sum(result["holdings"].values())
    assert case.book.book.holding_counts() == {s: 1 for s in result["holdings"]}
    first_fees = D(base["opening_cash"]) - first_cash - D("10") * first_quantity
    assert first_fees == sum((D(row["fee"]) for row in result["fills"]), D(0))
    assert D(result["net_asset_value"]) == first_cash + D("11") * first_quantity

    root = version(case, day=3, nonce="native-second-session")
    case.clock[0] = stamp(3)
    second_packet = case.book.freeze_daily(
        version_root=root, data_database=case.setup.data.database, calendar=case.calendar
    )
    second_target = legacy._target(second_packet["forward_target"])
    assert isinstance(second_target, ForwardTopkTarget)
    assert second_target.score_session == date(2026, 11, 3)
    case.clock[0] = stamp(4, 8, 0)
    second = case.book.observe(market(case.legacy, 4, raw_close=D("12")))["observation"]
    assert second["topk_decision"]["signal_session"] == "2026-11-03"
    assert second["topk_decision"]["holding_counts"] == {s: 1 for s in result["holdings"]}
    assert second["orders"] == second["fills"] == []  # hold_thresh=2, identical frozen ranks.
    assert second["cash"] == result["cash"] and second["holdings"] == result["holdings"]
    assert D(second["net_asset_value"]) == first_cash + D("12") * first_quantity
    assert case.book.book.holding_counts() == {s: 2 for s in second["holdings"]}
    assert len(case.book.book.bundle.journal.applied_trade_payloads()) == len(result["fills"])
    assert case.book.observe(market(case.legacy, 4, raw_close=D("12")))["observation"] == second
