"""Synthetic raw/vendor/READY receipts through the real durable Book pipeline.

Only historical research native accounting and upstream HTTP are declared
fixture doubles. Raw replay, constraint overlay, target checks, Book/risk/OMS/
PaperGateway and accounting are real. No market or actual account is claimed.
"""

# ruff: noqa: F811 -- shared pytest fixtures use injected parameter names.
from __future__ import annotations

import json
import sys
from copy import deepcopy
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D
from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_candidate_forward import VirtualForwardClock, daily_version, stamp
from test_factor_long_backtest import _new_parent, backend_double, budgets, long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401
from test_unified_store import store as storage_env  # noqa: F401

from qtrade.execution import FeeSchedule
from qtrade.market_data.akshare import SHANGHAI
from qtrade.market_data.sina_incremental import completed_klines, completed_quotes, reconcile_day
from qtrade.monitoring.data_freshness import AUTHORITY, Calendar, signed
from qtrade.research import candidate_forward as candidates
from qtrade.research import data_versions, factor_evaluation, strategy_contract
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import forward_constraints as constraints
from qtrade.research.data_versions import file_hash
from qtrade.research.experiment_comparison import ArchiveInput
from qtrade.research.factor_long_backtest import run_long_backtest
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.factor_strategy_contract import freeze_strategy
from qtrade.research.topk_forward import ALLOCATION
from scripts import run_pilot_candidate_observe as pilot
from scripts.collect_pit_evidence import FIELDS
from scripts.unified_store import UnifiedBatchStore

DAY = date(2026, 11, 3)
CLOCK = stamp(3, 9, 30)


def raw_batch(store, codes, day, calendar):
    """Actual immutable capture/Parquet + actual Sina replay, with synthetic bytes."""
    symbols = [code[2:] for code in codes]
    batch = {
        "batch_id": uuid4().hex,
        "security_types": {s: "STOCK" for s in symbols},
        "spec": {
            "frequency": "day",
            "target_end": str(day) + "T15:00:00+08:00",
            "universe_version": "a" * 64,
            "symbols": symbols,
            "code_revision": "b" * 40,
            "after_by_symbol": {s: None for s in symbols},
        },
    }

    def synthetic(source_id, params):
        if source_id == "sina_quote":
            lines = []
            for code in params["list"].split(","):
                values = [""] * 34
                for index, value in {
                    0: "Synthetic",
                    1: "10",
                    3: "10",
                    4: "11",
                    5: "9",
                    8: "1000000",
                    9: "10000000",
                    30: str(day),
                    31: "15:34:59",
                    32: "00",
                }.items():
                    values[index] = value
                lines.append("var hq_str_" + code + '="' + ",".join(values) + '";')
            body = "\n".join(lines).encode()
        else:
            body = json.dumps(
                [
                    {
                        "day": str(day),
                        "open": "10",
                        "high": "11",
                        "low": "9",
                        "close": "10",
                        "volume": "1000000",
                    }
                ]
            ).encode()
        return {
            "source_id": source_id,
            "request": params,
            "status_code": 200,
            "transport_error": None,
            "body_complete": True,
            "body": body,
            "received_at": datetime.combine(day, time(17), SHANGHAI).isoformat(),
        }

    vendor_codes = {code[2:]: code.lower() for code in codes}
    quote = synthetic("sina_quote", {"list": ",".join(vendor_codes.values())})
    klines = [
        synthetic(
            "sina_klines",
            {"symbol": vendor_codes[symbol], "scale": "240", "ma": "no", "datalen": "2"},
        )
        for symbol in symbols
    ]
    # The research fixture uses the real raw storage and parsers directly; it
    # does not import the API/queue collector or require its Git dependencies.
    raw_ref = store.capture([quote, *klines])  # Durable bytes precede parsing.
    observed = datetime.fromisoformat(quote["received_at"])
    quotes = completed_quotes(
        quote["body"],
        requested=batch["security_types"],
        requested_day=day,
        observed_at=observed,
        calendar=calendar,
    )
    bars = []
    for symbol, capture in zip(symbols, klines, strict=True):
        parsed = completed_klines(
            capture["body"],
            symbol=symbol,
            security_type="STOCK",
            frequency="day",
            requested_day=day,
            observed_at=datetime.fromisoformat(capture["received_at"]),
            calendar=calendar,
        )
        assert len(parsed) == 1
        bars.append(reconcile_day(parsed[0], quotes[symbol]))
    outcomes = {
        symbol: {
            "state": "SUCCEEDED",
            "error_code": None,
            "warnings": [],
            "decoded": True,
            "parsed": True,
            "same_vendor_matched": True,
        }
        for symbol in symbols
    }
    manifest = store.commit(
        batch["batch_id"], batch["spec"], raw_ref, bars, outcomes, completed_at=observed
    )
    assert manifest["bar_count"] == len(codes)
    return manifest["batch_id"]


def vendor_inputs(root, codes, calendar, monkeypatch):
    requests = {code: constraints._requests(code, DAY, DAY - timedelta(days=1)) for code in codes}

    def synthetic(method, url):
        code, kind = next(
            (code, kind)
            for code, values in requests.items()
            for kind, request in values.items()
            if request == (method, url)
        )
        value = (
            {
                "rc": 0,
                "data": {
                    "f57": code[2:],
                    "f59": 2,
                    "f86": int(datetime.combine(DAY, time(15), SHANGHAI).timestamp()),
                    "f43": 10,
                    "f46": 10,
                    "f60": 10,
                    "f51": 11,
                    "f52": 9,
                },
            }
            if kind == "quote"
            else {"resultcode": 200, "resultmsg": "success", "total": 0, "count": 0, "records": []}
        )
        return json.dumps(value).encode(), {
            "method": method,
            "url": url,
            "requested_at": CLOCK.isoformat(),
            "observed_at": CLOCK.isoformat(),
            "http_status": 200,
            "error_type": None,
            "account_credentials_used": False,
        }

    monkeypatch.setattr(constraints, "_fetch", synthetic)
    monkeypatch.setattr(constraints, "_now", lambda: CLOCK)
    constraints.collect_constraints(
        instruments=codes, session=DAY, calendar=calendar, output_root=root
    )
    result = {}
    for code in codes:
        observed = CLOCK - timedelta(minutes=1)
        status = signed(
            {
                **AUTHORITY,
                "schema_version": "qtrade.recent-status-observation.v1",
                "symbol": code[2:],
                "source": "BaoStock raw daily status backfill",
                "request": {"code": "sh." + code[2:], "fields": FIELDS, "adjustflag": "3"},
                "sdk_fields": FIELDS.split(","),
                "sdk_error_code": "0",
                "raw_transport_bytes_captured": False,
                "requested_days_complete": True,
                "observed_at": observed.isoformat(),
                "system_available_at": observed.isoformat(),
                "query_started_at": (observed - timedelta(minutes=1)).isoformat(),
                "historical_available_at": None,
                "certified_at_decision": False,
                "rows": [
                    {
                        "date": str(DAY),
                        "code": "sh." + code[2:],
                        "open": "10",
                        "high": "11",
                        "low": "9",
                        "close": "10",
                        "preclose": "10",
                        "volume": "1000000",
                        "amount": "10000000",
                        "tradestatus": "1",
                        "isST": "0",
                    }
                ],
            }
        )
        path = root.parent / (code + "-status.json")
        path.write_text(json.dumps(status))
        result[code] = (path, file_hash(path))
    return result


@pytest.fixture
def case(long_case, storage_env, tmp_path, monkeypatch):
    request = deepcopy(long_case.spec["request"])
    request["instruments"] = request["instruments"][:5]
    request.update(
        ordered_factor_refs=[long_case.reference["spec"]["factor_ref"]], quantiles=2, min_pairs=5
    )
    registry = FactorRegistry(long_case.setup.data.registry.database, read_only=True)
    report = factor_evaluation.evaluate_daily(
        version_root=long_case.root,
        data_database=long_case.setup.data.database,
        registry=registry,
        request=request,
        now=datetime.now(UTC),
    )
    specification = deepcopy(long_case.reference["spec"])
    specification.update(
        name="synthetic-five-pilot",
        evaluation_ref={
            key: report[key]
            for key in ("evaluation_id", "specification_sha256", "report_manifest_sha256")
        },
        portfolio={
            "method": "TopkDropout",
            "topk": 2,
            "n_drop": 1,
            "hold_thresh": 2,
            "risk_degree": "0.5",
        },
    )
    definition = freeze_strategy(
        specification, factors=registry, evaluation=report, source_revision="e" * 40
    )
    parent = _new_parent(long_case, tmp_path, request, datetime.now(UTC))
    monkeypatch.setattr(native, "execute_native", backend_double)
    research = tmp_path / "five-research"
    run_long_backtest(
        version_root=long_case.root,
        data_database=long_case.setup.data.database,
        registry=registry,
        long_archive=parent.archive,
        long_specification_sha256=parent.manifest["specification_sha256"],
        reference_definition=definition,
        budgets=budgets(),
        output_root=research,
        source_revision="e" * 40,
    )
    for module in (data_versions, strategy_contract, factor_evaluation):
        monkeypatch.setattr(module, "datetime", VirtualForwardClock)
    calendar_path = tmp_path / "calendar.json"
    calendar_path.write_text(
        json.dumps(
            {"valid_from": "2020-01-01", "valid_through": "2027-12-31", "weekday_closures": []}
        )
    )
    calendar = Calendar(calendar_path)
    archive = ArchiveInput(research, parent.archive, parent.manifest["specification_sha256"])
    frozen = candidates.candidate_from_archive(
        archive,
        name="synthetic-five-pilot",
        opening_cash=D("10000"),
        fees=FeeSchedule("synthetic", D("0.0003"), D("0.0005"), D("5")),
        topk=2,
        risk_degree=D("0.5"),
        source_revision="e" * 40,
        now=stamp(2, 8, 15),
    )
    book = candidates.CandidatePaper.create(
        tmp_path / "isolated-synthetic-paper", frozen, actor="synthetic human", now=stamp(2, 8, 16)
    )
    book.start_new(actor="synthetic human", now=stamp(2, 8, 20))
    version = daily_version(long_case.setup, DAY - timedelta(days=1), "pilot-five")
    packet = book.freeze_daily(
        version_root=version,
        data_database=long_case.setup.data.database,
        calendar=calendar,
        now=stamp(2),
    )
    store = UnifiedBatchStore(tmp_path / "pilot-raw")
    current = raw_batch(store, frozen["instruments"], DAY, calendar)
    previous = raw_batch(store, frozen["instruments"], DAY - timedelta(days=1), calendar)
    constraint_root = tmp_path / "pilot-constraints"
    statuses = vendor_inputs(constraint_root, frozen["instruments"], calendar, monkeypatch)
    monkeypatch.setattr(pilot, "_clock", lambda: CLOCK)
    return SimpleNamespace(
        book=book,
        frozen=frozen,
        archive=archive,
        version=version,
        setup=long_case.setup,
        calendar=calendar,
        calendar_path=calendar_path,
        store=store,
        current=current,
        previous=previous,
        constraint_root=constraint_root,
        statuses=statuses,
        packet=packet,
        tmp=tmp_path,
    )


def observe(case, **changes):
    return pilot.observe_pilot(
        case.book,
        **(
            {
                "day": DAY,
                "calendar_path": case.calendar_path,
                "raw_store": case.store.root,
                "batch_ids": [case.current],
                "previous_batch_ids": [case.previous],
                "constraint_root": case.constraint_root,
                "constraint_manifest_sha256": file_hash(case.constraint_root / "manifest.json"),
                "status_records": case.statuses,
                "output_root": case.tmp / "operator-report",
            }
            | changes
        ),
    )


def test_full_five_receipts_use_real_book_pipeline_and_create_only_report(case):
    before = candidates._sources()
    result = observe(case)
    assert result["state"] == "OBSERVED"
    assert result["observation_status"] == "PAPER_OBSERVED"
    assert len(result["instruments"]) == len(result["constraint_overlay"]["facts"]) == 5
    assert result["raw_evidence"]["raw_replay_verified"] is True
    assert result["raw_evidence"]["previous_session_volume_evidence"]["day"] == "2026-11-02"
    assert len(result["constraint_clocks"]["vendor_receipts"]) == 20
    assert len(result["constraint_clocks"]["status_records"]) == 5
    observed = result["observation"]["observation"]
    assert len(observed["fills"]) == len(observed["orders"]) == 2
    assert result == signed(
        {key: value for key, value in result.items() if key != "evidence_sha256"}
    )
    assert not result["account_start_action"] and not result["account_recovery_action"]
    assert candidates._sources() == before
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        observe(case)
    replay = observe(case, output_root=case.tmp / "second-operator-report")
    assert replay["observation"] == result["observation"]
    assert len(case.book.book.bundle.journal.applied_trade_payloads()) == 2


@pytest.mark.parametrize(
    "fault",
    [
        "missing_status",
        "missing_raw",
        "old_raw",
        "manifest_day",
        "wrong_manifest_sha",
        "future_status",
        "unknown_flag",
        "future_manifest",
        "old_day",
        "source",
    ],
)
def test_incomplete_stale_future_or_mismatched_inputs_halt_without_fills(case, monkeypatch, fault):
    changes = {}
    unselected = next(
        code
        for code in case.frozen["instruments"]
        if code not in case.packet["forward_target"]["weights"]
    )
    if fault == "missing_status":
        changes["status_records"] = {
            code: row for code, row in case.statuses.items() if code != unselected
        }
    elif fault == "missing_raw":
        changes["batch_ids"] = [
            raw_batch(
                case.store,
                [code for code in case.frozen["instruments"] if code != unselected],
                DAY,
                case.calendar,
            )
        ]
    elif fault == "old_raw":
        changes["batch_ids"] = [case.previous]
    elif fault == "manifest_day":
        path = case.constraint_root / "manifest.json"
        value = json.loads(path.read_bytes())
        value["session"] = "2026-11-02"
        path.write_text(json.dumps(value))
    elif fault == "wrong_manifest_sha":
        changes["constraint_manifest_sha256"] = "0" * 64
    elif fault in {"future_status", "unknown_flag"}:
        code = unselected
        path, _ = case.statuses[code]
        value = json.loads(path.read_bytes())
        if fault == "future_status":
            value["observed_at"] = value["system_available_at"] = stamp(4).isoformat()
        else:
            value["rows"][0]["isST"] = ""
        value = signed({key: item for key, item in value.items() if key != "evidence_sha256"})
        path.write_text(json.dumps(value))
        changes["status_records"] = {**case.statuses, code: (path, file_hash(path))}
    elif fault == "future_manifest":
        path = case.constraint_root / "manifest.json"
        value = json.loads(path.read_bytes())
        value["collected_at"] = stamp(4).isoformat()
        path.write_text(json.dumps(value))
    elif fault == "old_day":
        changes["day"] = DAY - timedelta(days=1)
    else:
        original = pilot._sources
        calls = []

        def drift():
            calls.append(1)
            return original() if len(calls) == 1 else {"changed": "0" * 64}

        monkeypatch.setattr(pilot, "_sources", drift)
    with pytest.raises(ValueError):
        observe(case, **changes)
    assert not case.book.book.bundle.journal.applied_trade_payloads()
    assert case.book.status()["risk_state"] == "HALTED"
    report = json.loads((case.tmp / "operator-report/operator-report.json").read_bytes())
    assert report["state"] == "BLOCKED_REQUIRES_HUMAN_RECONCILIATION"
    assert report["accounting_observation_may_have_completed"] is False
    assert not report["account_recovery_action"]


def test_reopening_unstarted_runtime_does_not_resume_old_start_grant(case):
    started = (case.book.root / "started.json").read_bytes()
    reopened = candidates.CandidatePaper(case.book.root, case.frozen["candidate_id"])
    # With no durable account snapshot yet the existing runtime reports NORMAL,
    # but it is unstarted and cannot submit. After persisted accounting it
    # restores HALTED instead; neither state resumes a prior start grant.
    assert reopened.status()["risk_state"] == "NORMAL"
    assert not reopened.status()["running"]
    with pytest.raises(RuntimeError, match="runtime is not started"):
        reopened.book.bundle.runtime.ensure_submission_allowed()
    before = reopened.status()
    case.book = reopened
    with pytest.raises(ValueError, match="RUNNING_BOOK_REQUIRED_NO_AUTOMATIC_RECOVERY"):
        observe(case)
    assert (case.book.root / "started.json").read_bytes() == started
    assert not reopened.status()["running"]
    assert not reopened.book.bundle.journal.applied_trade_payloads()
    assert reopened.status()["cash"] == before["cash"]
    assert reopened.status()["holdings"] == before["holdings"]
    assert reopened.status()["sessions"] == before["sessions"]


def test_cli_refuses_before_opening_any_book_and_has_no_clock_override(case, monkeypatch, capsys):
    mapping = case.tmp / "status-records.json"
    mapping.write_text(
        json.dumps(
            {
                code: {"path": str(path), "sha256": identity}
                for code, (path, identity) in case.statuses.items()
            }
        )
    )
    argv = [
        "pilot",
        "--root",
        str(case.book.root),
        "--candidate-id",
        case.frozen["candidate_id"],
        "--calendar",
        str(case.calendar_path),
        "--day",
        str(DAY),
        "--raw-store",
        str(case.store.root),
        "--batch-id",
        case.current,
        "--previous-batch-id",
        case.previous,
        "--constraint-root",
        str(case.constraint_root),
        "--constraint-manifest-sha256",
        file_hash(case.constraint_root / "manifest.json"),
        "--status-records",
        str(mapping),
        "--status-records-sha256",
        file_hash(mapping),
        "--output-root",
        str(case.tmp / "cli-report"),
    ]
    before = {str(p): p.read_bytes() for p in case.tmp.rglob("*") if p.is_file()}

    def forbidden(*args, **kwargs):
        pytest.fail("standalone CLI must not open a writable Book or read operator inputs")

    monkeypatch.setattr(pilot, "CandidatePaper", forbidden)
    monkeypatch.setattr(pilot, "_path", forbidden)
    monkeypatch.setattr(pilot, "_status_records", forbidden)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        pilot.main()
    assert exit_info.value.code == 1
    response = json.loads(capsys.readouterr().out)
    assert response["error_code"] == "PILOT_OBSERVE_IN_PROCESS_OWNER_REQUIRED"
    assert response["store_opened"] is False
    assert not response["account_creation_action"]
    assert not response["account_start_action"]
    assert not response["account_recovery_action"]
    assert {str(p): p.read_bytes() for p in case.tmp.rglob("*") if p.is_file()} == before
    assert not (case.tmp / "cli-report").exists()
    monkeypatch.setattr(sys, "argv", argv + ["--now", CLOCK.isoformat()])
    with pytest.raises(SystemExit) as exit_info:
        pilot.main()
    assert exit_info.value.code == 2


def test_v2_native_candidate_uses_same_observe_wrapper_without_start_or_recovery(case):
    pytest.importorskip("qlib", reason="actual v2 Topk execution requires Qlib 0.9.7")
    frozen = candidates.candidate_from_archive(
        case.archive,
        name="synthetic-native-five-pilot",
        opening_cash=D("10000"),
        fees=candidates._fees(case.frozen["fees"]),
        topk=2,
        risk_degree=D("0.5"),
        source_revision="e" * 40,
        now=stamp(2, 8, 15),
        allocation_method=ALLOCATION,
    )
    book = candidates.CandidatePaper.create(
        case.tmp / "native-synthetic-book", frozen, actor="synthetic human", now=stamp(2, 8, 16)
    )
    book.start_new(actor="synthetic human", now=stamp(2, 8, 20))
    book.freeze_daily(
        version_root=case.version,
        data_database=case.setup.data.database,
        calendar=case.calendar,
        now=stamp(2),
    )
    case.book = book
    result = observe(case)
    assert result["state"] == "OBSERVED"
    assert result["observation"]["observation"]["topk_decision"]["signal_session"] == "2026-11-02"
