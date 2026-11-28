"""Virtual forward clocks, synthetic READY files and the real durable PAPER engine."""

# ruff: noqa: F811 -- pytest fixture imports intentionally match fixture parameters.
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_experiment_comparison import accepted_archives  # noqa: F401
from test_factor_long_backtest import backend_double, long_case, run_case  # noqa: F401
from test_factor_research_worker import archive  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401

from qtrade.execution import FeeSchedule
from qtrade.monitoring.data_freshness import Calendar, signed
from qtrade.research import candidate_forward as candidate
from qtrade.research import data_versions, factor_evaluation, strategy_contract
from qtrade.research import factor_strategy_backtest as native
from qtrade.research.data_versions import DataVersionCatalog, content_id, file_hash
from qtrade.research.experiment_comparison import ArchiveInput
from qtrade.research.forward_paper import (
    ForwardMarkOnlyTarget,
    ForwardTarget,
    ForwardTopkTarget,
    ObservedSecurity,
    ObservedSession,
)
from qtrade.research.topk_forward import ALLOCATION


class VirtualForwardClock(datetime):
    @classmethod
    def now(cls, tz=None):
        value = datetime(2026, 11, 5, 12, tzinfo=UTC)
        return value if tz is None else value.astimezone(tz)


def stamp(day, hour=8, minute=31):
    return datetime(2026, 11, day, hour, minute, tzinfo=UTC)


def reseal(value):
    return signed({key: item for key, item in value.items() if key != "evidence_sha256"})


def daily_version(setup, end, nonce, *, unknown=False):
    """A new fully hashed synthetic immutable version; clocks use virtual forward days."""
    original = setup.root
    stage = original.parents[1] / ("candidate-stage-" + nonce)
    shutil.copytree(original, stage)
    sessions, day = [], end
    while len(sessions) < 31:
        if day.weekday() < 5:
            sessions.append(day.isoformat())
        day -= timedelta(days=1)
    sessions.reverse()
    boundary = end + timedelta(days=1)
    while boundary.weekday() >= 5:
        boundary += timedelta(days=1)
    calendar = [*sessions, boundary.isoformat()]
    for name in ("day.txt", "day_future.txt"):
        (stage / "provider/calendars" / name).write_text("\n".join(calendar) + "\n")
    for name in ("all.txt", "workflow_supported.txt"):
        (stage / "provider/instruments" / name).write_text(
            "".join(
                f"{symbol}\t{sessions[0]}\t{sessions[-1]}\n" for symbol in setup.data.instruments
            )
        )
    for symbol in setup.data.instruments:
        path = stage / "stocks" / symbol[2:] / "daily.parquet"
        rows = pq.read_table(path).to_pylist()
        for row, session in zip(rows, sessions, strict=True):
            row.update(
                date=session,
                available_at=None if unknown else session + "T07:01:00+00:00",
                observed_at=None if unknown else session + "T07:02:00+00:00",
            )
        pq.write_table(pa.Table.from_pylist(rows), path)
    dataset = json.loads((stage / "dataset.json").read_bytes())
    dataset.update(end=end.isoformat())
    for row in dataset["stocks"]:
        row["end"] = end.isoformat()
    (stage / "dataset.json").write_text(json.dumps(reseal(dataset)))
    (stage / "preparation-request.json").write_text(json.dumps(signed({"nonce": nonce})))
    reload = json.loads((stage / "provider-reload.json").read_bytes())
    reload.update(
        dataset_sha256=file_hash(stage / "dataset.json"),
        actual_end=end.isoformat(),
        provider_sha256=content_id(
            {
                path.relative_to(stage).as_posix(): file_hash(path)
                for path in (stage / "provider").rglob("*")
                if path.is_file()
            },
            {},
        ),
    )
    (stage / "provider-reload.json").write_text(json.dumps(reseal(reload)))
    version = json.loads((stage / "version.json").read_bytes())
    (stage / "version.json").unlink()
    files = {
        path.relative_to(stage).as_posix(): file_hash(path)
        for path in stage.rglob("*")
        if path.is_file()
    }
    identity = content_id(files, version["bindings"])
    version.update(
        files=files,
        version_id=identity,
        actual_end=end.isoformat(),
        calendar_boundaries=[boundary.isoformat()],
        created_at=end.isoformat() + "T08:00:00+00:00",
    )
    (stage / "version.json").write_text(json.dumps(reseal(version)))
    root = original.parent / identity
    shutil.copytree(stage, root)
    DataVersionCatalog(setup.data.database, original.parents[1]).admit(
        identity,
        now=datetime.combine(end, datetime.min.time(), UTC) + timedelta(hours=8, minutes=1),
    )
    return root


@pytest.fixture
def case(accepted_archives, strategy_data, tmp_path, monkeypatch):
    # Only admission/feature clock readers are moved to virtual forward dates.
    # ForwardPaperBook/Risk/OMS/TradingService/PaperGateway are never mocked.
    for module in (data_versions, strategy_contract, factor_evaluation):
        monkeypatch.setattr(module, "datetime", VirtualForwardClock)
    calendar = Calendar(
        {"valid_from": "2020-01-01", "valid_through": "2027-12-31", "weekday_closures": []}
    )
    frozen = candidate.candidate_from_archive(
        ArchiveInput(accepted_archives[0]),
        name="future-momentum",
        opening_cash=D("10000"),
        fees=FeeSchedule("synthetic-fees", D("0.0003"), D("0.0005"), D("5")),
        topk=1,
        risk_degree=D("0.5"),
        source_revision="d" * 40,
        now=stamp(2, 8, 15),
    )
    book = candidate.CandidatePaper.create(
        tmp_path / "new-candidate-account", frozen, actor="test human init", now=stamp(2, 8, 16)
    )
    return type(
        "Case",
        (),
        {
            "frozen": frozen,
            "book": book,
            "calendar": calendar,
            "setup": strategy_data,
            "tmp_path": tmp_path,
        },
    )()


def market(case, day, **changes):
    securities = {
        symbol: ObservedSecurity(
            symbol,
            "SSE",
            D("10"),
            D("11"),
            1_000_000,
            100,
            D("0.01"),
            False,
            False,
            D("12"),
            D("9"),
            True,
            "synthetic-real-runtime-input",
            previous_session_volume=1_000_000,
        )
        for symbol in case.frozen["instruments"]
    }
    securities = {symbol: replace(row, **changes) for symbol, row in securities.items()}
    current = date(2026, 11, day)
    return ObservedSession(
        current,
        current - timedelta(days=1),
        current + timedelta(days=1),
        stamp(day, 1, 30),
        stamp(day, 7, 0),
        stamp(day, 8, 0),
        signed(case.calendar.document)["evidence_sha256"],
        "synthetic-bound-market",
        securities,
    )


def prepare(case, *, unknown=False, end_day=2, nonce="first"):
    root = daily_version(case.setup, date(2026, 11, end_day), nonce, unknown=unknown)
    packet = case.book.freeze_daily(
        version_root=root,
        data_database=case.setup.data.database,
        calendar=case.calendar,
        now=stamp(end_day),
    )
    return root, packet


def test_new_candidate_real_paper_pipeline_and_replay_are_durable(case):
    assert case.book.status()["running"] is False
    assert case.frozen["model_ref"] is None
    case.book.start_new(actor="test human start", now=stamp(2, 8, 20))
    root, packet = prepare(case)
    result = case.book.observe(market(case, 3), now=stamp(3, 8, 0))
    observed = result["observation"]
    assert result["mode"] == "PAPER" and observed["mode"] == "PAPER"
    assert len(observed["fills"]) == len(observed["orders"]) == 1
    assert observed["cash"] == "4995.00" and observed["net_asset_value"] == "10495.00"
    assert len(case.book.book.bundle.journal.applied_trade_payloads()) == 1
    assert case.book.observe(market(case, 3), now=stamp(3, 8, 0)) == result
    assert (
        case.book.freeze_daily(
            version_root=root,
            data_database=case.setup.data.database,
            calendar=case.calendar,
            now=stamp(2, 8, 35),
        )
        == packet
    )
    restarted = candidate.CandidatePaper(case.book.root, case.frozen["candidate_id"])
    assert restarted.status()["risk_state"] == "HALTED"
    assert restarted.observe(market(case, 3), now=stamp(3, 8, 0)) == result
    assert restarted.status()["cash"] == "4995.00"
    assert len(restarted.book.bundle.journal.applied_trade_payloads()) == 1


def test_native_topk_candidate_freezes_original_policy_and_runs_existing_paper_pipeline(
    case, accepted_archives
):
    pytest.importorskip("qlib", reason="v2 candidate must execute the real native strategy")
    original = case.frozen["research_definition"]["spec"]["portfolio"]
    frozen = candidate.candidate_from_archive(
        ArchiveInput(accepted_archives[0]),
        name="native-topk-candidate", opening_cash=D("10000"),
        fees=candidate._fees(case.frozen["fees"]), topk=original["topk"],
        risk_degree=D(original["risk_degree"]), source_revision="e" * 40,
        allocation_method=ALLOCATION, now=stamp(2, 8, 15),
    )
    assert frozen["schema_version"] == candidate.TOPK_SCHEMA
    assert frozen["topk_policy"] == {key: original[key]
                                      for key in ("topk", "n_drop", "hold_thresh", "risk_degree")}
    changed = reseal({**frozen, "topk_policy": {**frozen["topk_policy"], "n_drop": 0}})
    changed = reseal({**changed, "candidate_id": candidate.candidate_identity(changed)})
    with pytest.raises(ValueError, match="TOPK_RESEARCH_POLICY_MISMATCH"):
        candidate.validate_candidate(changed)
    book = candidate.CandidatePaper.create(
        case.tmp_path / "separate-native-paper", frozen,
        actor="synthetic human", now=stamp(2, 8, 16))
    book.start_new(actor="synthetic human", now=stamp(2, 8, 20))
    root = daily_version(case.setup, date(2026, 11, 2), "native-topk")
    packet = book.freeze_daily(version_root=root, data_database=case.setup.data.database,
                               calendar=case.calendar, now=stamp(2))
    target = candidate._target(packet["forward_target"])
    assert isinstance(target, ForwardTopkTarget) and target.weights == {}
    assert target.policy.n_drop == original["n_drop"]
    assert [s for s, _ in target.scores] == sorted(packet["scores"])
    assert book.load_target("2026-11-03") == packet
    result = book.observe(market(case, 3), now=stamp(3, 8, 0))["observation"]
    assert result["topk_decision"]["signal_session"] == "2026-11-02"
    assert result["orders"] and all(row["status"] == "FILLED" for row in result["orders"])
    assert book.book.holding_counts() == {s: 1 for s in result["holdings"]}
    assert result["topk_decision"]["frozen_score_order"] == [s for s, _ in target.scores]


def test_no_signal_mark_only_preserves_real_account_then_marks_current_close(case):
    case.book.start_new(actor="human start", now=stamp(2, 8, 20))
    prepare(case)
    first = case.book.observe(market(case, 3), now=stamp(3, 8, 0))["observation"]
    _, packet = prepare(case, unknown=True, end_day=3, nonce="unknown-clocks")
    assert packet["action"] == "MARK_ONLY" and packet["forward_target"]["weights"] == {}
    assert all(row["reason"] == "DEPENDENCY_AVAILABILITY_UNKNOWN" for row in packet["excluded"])
    result = case.book.observe(market(case, 4, raw_close=D("12")), now=stamp(4, 8, 0))[
        "observation"
    ]
    assert result["status"] == "PAPER_MARK_ONLY" and result["orders"] == result["fills"] == []
    assert result["holdings"] == first["holdings"] and result["cash"] == first["cash"]
    assert result["net_asset_value"] == "10995.00"


def test_unknown_constraints_never_create_fill(case):
    case.book.start_new(actor="human", now=stamp(2, 8, 20))
    prepare(case)
    result = case.book.observe(market(case, 3, st=None), now=stamp(3, 8, 0))["observation"]
    assert result["fills"] == [] and result["orders"] == []
    assert set(result["blocked"].values()) == {"UNKNOWN_TRADING_CONSTRAINTS"}
    assert result["cash"] == result["net_asset_value"] == "10000"


def test_missing_held_mark_on_no_signal_halts_with_null_nav_and_no_auto_recovery(case):
    case.book.start_new(actor="human", now=stamp(2, 8, 20))
    prepare(case)
    case.book.observe(market(case, 3), now=stamp(3, 8, 0))
    prepare(case, unknown=True, end_day=3, nonce="missing-held-mark")
    result = case.book.observe(replace(market(case, 4), securities={}), now=stamp(4, 8, 0))[
        "observation"
    ]
    assert result["status"] == "HALTED_UNVALUED"
    assert result["net_asset_value"] is result["forward_return"] is None
    assert result["fills"] == [] and case.book.status()["risk_state"] == "HALTED"
    with pytest.raises(ValueError, match="MARK_RECONCILIATION_REQUIRED"):
        case.book.recover(actor="human explicit attempted recovery")
    assert case.book.status()["risk_state"] == "HALTED"


def test_new_store_and_new_start_cannot_adopt_production_or_reuse_old_grant(case, tmp_path):
    existing = tmp_path / "existing-production-paper"
    existing.mkdir()
    (existing / "forward.sqlite").write_bytes(b"do not touch")
    before = (existing / "forward.sqlite").read_bytes()
    with pytest.raises(ValueError, match="NEW_STORE_REQUIRED"):
        candidate.CandidatePaper.create(existing, case.frozen, actor="human", now=stamp(2))
    with pytest.raises(ValueError, match="DOCUMENT_PATH"):
        candidate.CandidatePaper(existing, case.frozen["candidate_id"])
    assert (existing / "forward.sqlite").read_bytes() == before
    with pytest.raises(ValueError, match="STORE_MUST_BE_SEPARATE"):
        candidate.CandidatePaper.create(
            existing / "nested-copy", case.frozen, actor="human", now=stamp(2)
        )
    case.book.start_new(actor="new current human action", now=stamp(2, 8, 20))
    with pytest.raises(ValueError, match="NEW_ACCOUNT_START_ONLY"):
        case.book.start_new(actor="old grant replay", now=stamp(2, 8, 21))
    restarted = candidate.CandidatePaper(case.book.root, case.frozen["candidate_id"])
    assert restarted.status()["running"] is False
    with pytest.raises(ValueError, match="HUMAN_ACTOR_REQUIRED"):
        restarted.recover(actor="")
    restarted.recover(actor="new explicit human reconciliation")
    assert restarted.status()["running"] is True
    separate = candidate.CandidatePaper.create(
        tmp_path / "different-isolated-store",
        case.frozen,
        actor="other human init",
        now=stamp(2, 8, 17),
    )
    (separate.root / "started.json").write_bytes((case.book.root / "started.json").read_bytes())
    with pytest.raises(ValueError, match="START_GRANT_STORE_MISMATCH"):
        separate.recover(actor="attempt replay of another book's old grant")


def test_no_new_historical_target_or_rewritten_daily_version(case):
    root = daily_version(case.setup, date(2026, 11, 2), "late")
    with pytest.raises(ValueError, match="PROSPECTIVE_NEW_SESSION_REQUIRED"):
        case.book.freeze_daily(
            version_root=root,
            data_database=case.setup.data.database,
            calendar=case.calendar,
            now=stamp(3, 2, 0),
        )
    case.book.freeze_daily(
        version_root=root,
        data_database=case.setup.data.database,
        calendar=case.calendar,
        now=stamp(2),
    )
    changed = daily_version(case.setup, date(2026, 11, 2), "different-version-same-day")
    with pytest.raises(ValueError, match="DAILY_VERSION_ALREADY_FROZEN"):
        case.book.freeze_daily(
            version_root=changed,
            data_database=case.setup.data.database,
            calendar=case.calendar,
            now=stamp(2, 8, 40),
        )


def test_prospectively_frozen_target_is_not_permission_for_later_historical_fill(case):
    case.book.start_new(actor="human", now=stamp(2, 8, 20))
    prepare(case)
    with pytest.raises(ValueError, match="HISTORICAL_EXECUTION_SESSION_FORBIDDEN"):
        case.book.observe(market(case, 3), now=stamp(4, 8, 0))
    assert case.book.book.bundle.oms.orders == ()
    assert case.book.status()["cash"] == "10000"


def test_frozen_candidate_references_and_runtime_are_immutable(case, monkeypatch):
    path = case.book.root / "candidate.json"
    frozen = json.loads(path.read_bytes())
    frozen["factor_ref"]["factor_version"] = "f" * 64
    path.write_text(json.dumps(reseal(frozen)))
    with pytest.raises(ValueError, match="FROZEN_STORE_CHANGED"):
        case.book.status()
    path.write_text(json.dumps(case.frozen))
    monkeypatch.setattr(candidate, "_sources", lambda: {})
    with pytest.raises(ValueError, match="FROZEN_RUNTIME_SOURCE_CHANGED"):
        case.book.status()


def test_model_forward_and_live_are_explicitly_unsupported(case, monkeypatch):
    value = dict(case.frozen, signal_kind="FACTOR_FEATURE_MODEL", model_ref={"id": "f" * 64})
    value["candidate_id"] = candidate.candidate_identity(value)
    with pytest.raises(ValueError, match="UNSUPPORTED_MODEL_FORWARD"):
        candidate.validate_candidate(reseal(value))
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_DISABLED_REQUIRED"):
        candidate.CandidatePaper(case.book.root, case.frozen["candidate_id"])


def test_mark_only_identity_differs_and_legacy_empty_weight_target_still_liquidates(case):
    fields = dict(
        strategy_id="x",
        signal_id="s",
        data_version="v",
        source_revision="r",
        generated_at=stamp(2),
        execution_at=stamp(3, 1, 30),
        weights={},
        limitations=("fixture",),
    )
    assert ForwardMarkOnlyTarget(**fields).identity != ForwardTarget(**fields).identity
    case.book.start_new(actor="human", now=stamp(2, 8, 20))
    prepare(case)
    first = case.book.observe(market(case, 3), now=stamp(3, 8, 0))["observation"]
    native_book = case.book.book
    legacy = ForwardTarget(
        native_book.strategy_id,
        "legacy-empty",
        "v",
        "r",
        stamp(3),
        stamp(4, 1, 30),
        {},
        ("legacy semantics must remain",),
    )
    native_book.freeze(legacy, now=stamp(3))
    result = native_book.observe(legacy, market(case, 4), now=stamp(4, 8, 0))
    assert first["holdings"] and result["holdings"] == {}
    assert result["fills"][0]["side"] == "SELL"


def test_freeze_target_and_candidate_packet_commit_atomically(case, monkeypatch):
    root = daily_version(case.setup, date(2026, 11, 2), "atomic-freeze")
    original = case.book.book.freeze

    def interrupted(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("synthetic crash after target insert before candidate packet")

    monkeypatch.setattr(case.book.book, "freeze", interrupted)
    with pytest.raises(RuntimeError, match="synthetic crash"):
        case.book.freeze_daily(
            version_root=root,
            data_database=case.setup.data.database,
            calendar=case.calendar,
            now=stamp(2),
        )
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0
    assert (
        case.book.book.db.execute("SELECT COUNT(*) FROM candidate_target_packets").fetchone()[0]
        == 0
    )
    monkeypatch.setattr(case.book.book, "freeze", original)
    packet = case.book.freeze_daily(
        version_root=root,
        data_database=case.setup.data.database,
        calendar=case.calendar,
        now=stamp(2, 8, 40),
    )
    assert case.book.load_target("2026-11-03") == packet


@pytest.mark.parametrize(
    "changes",
    [
        {"module_path": "arbitrary.import"},
        {"risk_degree": True},
        {"opening_cash": "NaN"},
        {"active_model_mutation": True},
        {"mode": "SHADOW"},
    ],
)
def test_candidate_closed_schema_never_adds_code_or_other_account_authority(case, changes):
    value = {**case.frozen, **changes}
    value["candidate_id"] = candidate.candidate_identity(value)
    with pytest.raises(ValueError):
        candidate.validate_candidate(reseal(value))


def test_target_calendar_must_match_ready_next_session_boundary(case):
    root = daily_version(case.setup, date(2026, 11, 2), "wrong-next-calendar")
    calendar = Calendar({**case.calendar.document, "weekday_closures": ["2026-11-03"]})
    with pytest.raises(ValueError, match="NEXT_SESSION_CALENDAR_MISMATCH"):
        case.book.freeze_daily(
            version_root=root,
            data_database=case.setup.data.database,
            calendar=calendar,
            now=stamp(2),
        )
    assert case.book.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0


def test_resigned_packet_cannot_replace_frozen_daily_reference(case):
    _, packet = prepare(case)
    packet["calendar_sha256"] = "f" * 64
    case.book.book.db.execute(
        "UPDATE candidate_target_packets SET payload=? WHERE day=?",
        (json.dumps(reseal(packet)), "2026-11-03"),
    )
    with pytest.raises(ValueError, match="TARGET_LINEAGE"):
        case.book.load_target("2026-11-03")
    assert case.book.book.bundle.oms.orders == ()


def test_candidate_freezes_verified_continuous_archive_and_its_exact_parent(long_case, monkeypatch):
    # Only the historical research calculation is a declared boundary double;
    # candidate verification and all forward PAPER tests use their real readers/runtime.
    monkeypatch.setattr(native, "execute_native", backend_double)
    result = run_case(long_case)
    frozen = candidate.candidate_from_archive(
        ArchiveInput(
            long_case.output, long_case.archive, long_case.manifest["specification_sha256"]
        ),
        name="continuous-research-candidate",
        opening_cash=D("10000"),
        fees=FeeSchedule("synthetic-fees", D("0.0003"), D("0.0005"), D("5")),
        topk=1,
        risk_degree=D("0.5"),
        source_revision="d" * 40,
        now=stamp(2),
    )
    assert frozen["research_data_binding"] == result["data_binding"]
    assert frozen["research_reference"]["long_parent_manifest_sha256"] == file_hash(
        long_case.archive / "manifest.json"
    )
    assert frozen["research_scope_end"] >= result["schedule"][-1]["execution_session"]
