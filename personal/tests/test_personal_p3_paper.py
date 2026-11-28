"""PAPER persistence and clock regressions, with a fixed native-output double.

The double exercises storage only. Native matching/fees are covered by the
shared P3 execution tests and are never substituted in the production runner.
"""

from __future__ import annotations

import copy
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest
from test_personal_contract import risk_scenario, software_contract
from test_personal_regulatory_risk import load as load_regulatory
from test_personal_regulatory_risk import regulatory_bundle

from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest
from qtrade.research.personal.regulatory_risk import RegulatoryGuard
from qtrade.research.personal_p3_strategy import P3Policy, p3_contract

DAYS = ["2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18"]


def stamp(value):
    return datetime.fromisoformat(value + "+08:00")


def signal(session="2026-11-16", source="2026-11-13", generated="2026-11-15T18:00:00"):
    value = {
        "schema_version": "qtrade.personal-forward-signal.v1",
        "state": "READY",
        "effective_session": session,
        "generated_at": stamp(generated).isoformat(),
        "signal_run_id": digest([session, source]),
        "source": {
            "last_expected_close": source,
            "ready_at": stamp(generated).isoformat(),
            "data_pin": "a" * 64,
        },
        "model": {
            "model_id": "b" * 64,
            "files": {"model-state.npz": "c" * 64},
            "root": "/private/research/path",
        },
        "predictions": [
            {"instrument": "SH600000", "score": 0.9, "state": "ELIGIBLE", "raw_close": 10},
            {"instrument": "SH600001", "score": 1.0, "state": "UNKNOWN", "raw_close": None},
        ],
    }
    return {**value, "content_hash": digest(value)}


@pytest.fixture
def account(tmp_path):
    contract = p3_contract(
        software_contract(risk=risk_scenario(single_stock_cap="0.20")),
        P3Policy("S0"),
        unknown_bucket_cap="0.50",
    )
    root = tmp_path / "paper"
    first = paper.initialize(
        root,
        calendar=DAYS,
        signal=signal(),
        execution_contract=contract,
        now=stamp("2026-11-15T20:00:00"),
    )
    return root, contract, first


def arguments(contract, days):
    index = pd.MultiIndex.from_product(
        [["SH600000", "SH600001"], pd.to_datetime(DAYS)], names=["instrument", "datetime"]
    )
    quotes = pd.DataFrame({"$open": 10.0, "$close": 10.0, "$factor": 1.0}, index=index)
    eligibility = {
        (day, code): {"eligible": True, "asof_session": day}
        for day in DAYS
        for code in ["SH600000", "SH600001"]
    }
    return {
        "calendar": DAYS,
        "execution_sessions": days,
        "contract": contract,
        "quotes": quotes,
        "eligibility": eligibility,
    }


class NativeOutputDouble:
    def __init__(self, *, halted=False, corrupt_prefix=False, fail=False):
        self.calls = 0
        self.halted = halted
        self.corrupt_prefix = corrupt_prefix
        self.fail = fail
        self.received = None

    def __call__(self, *, output, **kwargs):
        self.calls += 1
        self.received = kwargs
        if self.fail:
            raise ValueError("HELD_MARK_UNAVAILABLE")
        output.mkdir(parents=True)
        days = kwargs["execution_sessions"]
        positions = [
            {
                "session": day,
                "cash": 29000.0,
                "holdings": {"SH600000": 100},
                "market_value": 1010.0,
                "net_asset_value": 30010.0,
            }
            for day in days
        ]
        if self.corrupt_prefix:
            positions[0]["cash"] = 28000.0
        risks = [
            {
                "session": day,
                "high_water": "30010",
                "drawdown": "0",
                "halted": self.halted,
                "stop_new": self.halted,
            }
            for day in days
        ]
        values = {
            "positions.json": {"positions": positions},
            "risk.json": {"observations": risks},
            "execution-orders.json": {
                "orders": [
                    {
                        "session": days[0],
                        "instrument": "SH600000",
                        "raw_shares": 100,
                        "order_id": days[0] + ":BUY:SH600000",
                        "rejection": None,
                    }
                ]
            },
            "fifo.json": {
                "closed": [],
                "right_censored": [
                    {
                        "instrument": "SH600000",
                        "entry_session": days[0],
                        "raw_shares": 100,
                        "sessions": len(days),
                    }
                ],
            },
            "decisions.json": {"decisions": [{"session": day, "orders": []} for day in days]},
            "accounting.json": {
                "total_fees": 5,
                "daily": [{"session": day, "fees": 5 if day == days[0] else 0} for day in days],
            },
            "summary.json": {"cash_shares_nav_cost_turnover_reconciled": True},
        }
        for name, value in values.items():
            (output / name).write_text(json.dumps(value), encoding="utf-8")
        return values["summary.json"]


class RegulatedNativeOutputDouble(NativeOutputDouble):
    def __init__(self, change=None):
        super().__init__()
        self.change = change

    def __call__(self, *, output, **kwargs):
        summary = super().__call__(output=output, **kwargs)
        days = kwargs["execution_sessions"]
        guard = RegulatoryGuard(kwargs["regulatory_evidence"], kwargs["calendar"], days)
        orders = paper._read(output / "execution-orders.json")["orders"]
        decisions = paper._read(output / "decisions.json")["decisions"]
        risks = paper._read(output / "risk.json")["observations"]
        accounting = paper._read(output / "accounting.json")
        for order in orders:
            order.update(fee=5.0, regulatory_check=guard.check(
                order["instrument"], order["session"], "DIRECT_BUY"))
        for decision in decisions:
            decision.update(regulatory_guard_id=guard.identity, regulatory_checks=guard.candidates(
                ["SH600000", "SH600001"], decision["session"]))
        summary.update(regulatory_guard_id=guard.identity,
                       regulatory_evidence_id=guard.evidence.identity,
                       regulatory_evidence_sha256=guard.evidence.expected_sha256,
                       regulatory_research_spec_sha256=guard.descriptor()["research_spec_sha256"],
                       regulatory_checks_reconciled=True)
        if self.change is not None:
            self.change(orders, decisions, risks, accounting, summary)
        for name, value in (("execution-orders.json", {"orders": orders}),
                            ("decisions.json", {"decisions": decisions}),
                            ("risk.json", {"observations": risks}),
                            ("accounting.json", accounting), ("summary.json", summary)):
            (output / name).write_text(json.dumps(value), encoding="utf-8")
        return summary


def freeze_first(root):
    return paper.freeze_intent(root, signal(), now=stamp("2026-11-15T21:00:00"))


def freeze_second(root):
    return paper.freeze_intent(
        root,
        signal("2026-11-17", "2026-11-16", "2026-11-16T18:00:00"),
        now=stamp("2026-11-16T21:00:00"),
    )


def settle(root, contract, days, runner, **extra_arguments):
    observed = days[-1] + "T18:00:00+08:00"
    return paper.settle_account(
        root,
        native_arguments={**arguments(contract, days), **extra_arguments},
        market_observed_at=observed,
        native_runner=runner,
        now=stamp(days[-1] + "T20:00:00"),
    )


def test_initialize_restart_keeps_identity_and_cash(account):
    root, contract, initial = account
    restarted = paper.initialize(
        root,
        calendar=DAYS,
        signal=signal(),
        execution_contract=contract,
        now=stamp("2026-11-15T21:00:00"),
    )
    assert restarted == initial
    assert restarted["cash_cny"] == 30000 and restarted["holdings"] == {}
    assert restarted["live_trading_enabled"] is False
    assert restarted["online_auto_retraining"] is False
    assert "private/research" not in json.dumps(restarted)


def test_freeze_is_actual_prospective_and_keeps_unknown_local(account):
    root, _, _ = account
    first = freeze_first(root)
    assert first["ranked_eligible_instruments"] == ["SH600000"]
    assert first["frozen_at"] == "2026-11-15T21:00:00+08:00"
    assert first["data_ready_at"] == "2026-11-15T18:00:00+08:00"
    assert first["budget_rule"]["planned_sell_proceeds_available"] is False
    assert paper.status(root)["frozen_intent_count"] == 1


def test_concurrent_retry_returns_original_intent_even_after_open(account):
    root, _, _ = account
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: freeze_first(root), range(8)))
    assert all(row == results[0] for row in results)
    assert paper.freeze_intent(root, signal(), now=stamp("2026-11-16T11:00:00")) == results[0]
    assert paper.status(root)["frozen_intent_count"] == 1


def test_missed_open_moves_to_real_next_session(account):
    root, _, _ = account
    intent = paper.freeze_intent(root, signal(), now=stamp("2026-11-16T09:30:00"))
    assert intent["execution_session"] == "2026-11-17"
    assert intent["nominal_execution_session"] == "2026-11-16"
    assert intent["reschedule_reason"] == "DECISION_OPEN_ALREADY_PASSED"
    assert intent["signal_session"] == "2026-11-13"


@pytest.mark.parametrize("field", ["generated_at", "data_ready_at"])
def test_future_knowledge_clock_rejected(account, field):
    root, _, _ = account
    value = signal()
    if field == "generated_at":
        value[field] = stamp("2026-11-16T21:00:00").isoformat()
    else:
        value["source"]["ready_at"] = stamp("2026-11-16T21:00:00").isoformat()
    value["content_hash"] = digest({k: v for k, v in value.items() if k != "content_hash"})
    with pytest.raises(ValueError, match="FUTURE_CLOCK"):
        paper.freeze_intent(root, value, now=stamp("2026-11-15T21:00:00"))


def test_same_session_cannot_replace_frozen_signal(account):
    root, _, _ = account
    freeze_first(root)
    value = signal()
    value["predictions"][0]["score"] = 2
    value["content_hash"] = digest({k: v for k, v in value.items() if k != "content_hash"})
    with pytest.raises(ValueError, match="SESSION_ALREADY_FROZEN"):
        paper.freeze_intent(root, value, now=stamp("2026-11-15T22:00:00"))


def test_delayed_settlement_restart_retry_and_native_continuity(account):
    root, contract, _ = account
    freeze_first(root)
    runner = NativeOutputDouble()
    first = settle(root, contract, DAYS[1:2], runner)
    assert first["completed_real_sessions"] == 1 and first["simulated_fill_count"] == 1
    assert runner.received["eligibility"][(DAYS[0], "SH600001")]["eligible"] is False
    assert settle(root, contract, DAYS[1:2], runner)["cash_cny"] == 29000
    assert runner.calls == 1
    freeze_second(root)
    second = settle(root, contract, DAYS[1:3], runner)
    assert runner.calls == 2
    assert second["completed_real_sessions"] == 2 and second["simulated_fill_count"] == 1
    assert second["cash_cny"] == 29000 and second["holdings"] == {"SH600000": 100}
    assert second["fifo"]["right_censored"][0]["entry_session"] == DAYS[1]
    assert paper.status(root) == second


def test_missing_prospective_day_only_marks_and_cannot_create_orders(account):
    root, contract, _ = account
    freeze_first(root)
    runner = NativeOutputDouble()
    result = settle(root, contract, DAYS[1:3], runner)
    assert result["mark_only_session_count"] == 1
    assert runner.received["mark_only_sessions"] == frozenset([DAYS[2]])
    assert result["native_order_count"] == 1


def test_native_prefix_change_preserves_prior_cash_positions_and_uncertainty(account):
    root, contract, _ = account
    freeze_first(root)
    first = settle(root, contract, DAYS[1:2], NativeOutputDouble())
    freeze_second(root)
    failed = settle(root, contract, DAYS[1:3], NativeOutputDouble(corrupt_prefix=True))
    assert failed["cash_cny"] == first["cash_cny"]
    assert failed["holdings"] == first["holdings"]
    assert failed["completed_real_sessions"] == 1
    assert failed["valuation_uncertain"] is True and failed["nav_cny"] is None
    assert "PREFIX_CHANGED" in failed["operational_block"]["reason"]
    recovered = settle(root, contract, DAYS[1:3], NativeOutputDouble())
    assert recovered["completed_real_sessions"] == 2
    assert recovered["valuation_uncertain"] is False


@pytest.mark.parametrize("initial_count", [1, 2])
def test_regulatory_window_extension_preserves_committed_rows_and_native_evidence(
    account, tmp_path, initial_count,
):
    root, contract, _ = account
    source, *_ = regulatory_bundle(tmp_path, code="SH600001")
    evidence = load_regulatory(source)
    freeze_first(root)
    freeze_second(root)
    runner = RegulatedNativeOutputDouble()
    prior = None
    for count in range(initial_count, len(DAYS)):
        days = DAYS[1:count + 1]
        settled = settle(root, contract, days, runner, regulatory_evidence=evidence)
        assert settled["completed_real_sessions"] == count
        assert settled["operational_block"] is None
        with sqlite3.connect(root / "account.sqlite3") as connection:
            receipt = paper._document(connection, "settlement", days[-1])
            book = paper._state(connection)["checkpoint"]
        native = paper._native_documents(root / receipt["native_output_relative"])
        assert digest(book) == receipt["checkpoint_id"]
        assert digest(native) == receipt.get("native_checkpoint_id", receipt["checkpoint_id"])
        if prior is not None:
            for key in ("positions", "orders", "decisions", "risk"):
                assert book[key][:len(prior[key])] == prior[key]
            assert book["accounting"]["daily"][:count - 1] == prior["accounting"]["daily"]
            assert receipt["native_checkpoint_id"] != receipt["checkpoint_id"]
            assert native["orders"][0]["regulatory_check"]["guard_id"] != (
                book["orders"][0]["regulatory_check"]["guard_id"])
        assert book["decisions"][-1]["regulatory_guard_id"] == (
            RegulatoryGuard(evidence, DAYS, days).identity)
        assert book["decisions"][0]["regulatory_checks"][1]["blocked"] is True
        prior = book


@pytest.mark.parametrize(("change", "reason"), [
    (lambda orders, *_: orders[0].update(fee=100), "PREFIX_CHANGED_ORDERS"),
    (lambda orders, *_: orders[0]["regulatory_check"].update(guard_id="a" * 64),
     "NATIVE_REGULATORY_CHECK_GUARD"),
    (lambda _, decisions, *unused: decisions[0]["regulatory_checks"][1].update(blocked=False),
     "PREFIX_CHANGED_DECISIONS"),
    (lambda _, decisions, *unused: decisions[0]["regulatory_checks"][1].update(event_ids=[]),
     "PREFIX_CHANGED_DECISIONS"),
    (lambda _, __, risks, *unused: risks[0].update(stop_new=True), "PREFIX_CHANGED_RISK"),
    (lambda _, __, ___, accounting, ____: accounting["daily"][0].update(fees=100),
     "PREFIX_CHANGED_ACCOUNTING"),
    (lambda *values: values[-1].update(regulatory_evidence_sha256="a" * 64),
     "NATIVE_REGULATORY_GUARD_BINDING"),
    (lambda *values: values[-1].pop("regulatory_guard_id"), "NATIVE_REGULATORY_GUARD_BINDING"),
])
def test_regulatory_window_does_not_relax_orders_risk_or_evidence(
    account, tmp_path, change, reason,
):
    root, contract, _ = account
    source, *_ = regulatory_bundle(tmp_path, code="SH600001")
    evidence = load_regulatory(source)
    freeze_first(root)
    freeze_second(root)
    first = settle(root, contract, DAYS[1:2], RegulatedNativeOutputDouble(),
                   regulatory_evidence=evidence)
    failed = settle(root, contract, DAYS[1:3], RegulatedNativeOutputDouble(change),
                    regulatory_evidence=evidence)
    assert failed["operational_block"]["reason"].endswith(reason)
    assert failed["completed_real_sessions"] == 1
    assert failed["cash_cny"] == first["cash_cny"]
    assert failed["holdings"] == first["holdings"]
    with sqlite3.connect(root / "account.sqlite3") as connection:
        assert paper._document(connection, "settlement", DAYS[2]) is None


def test_input_correction_cannot_rewrite_committed_account(account):
    root, contract, _ = account
    freeze_first(root)
    settle(root, contract, DAYS[1:2], NativeOutputDouble())
    changed = arguments(contract, DAYS[1:2])
    changed["quotes"].iloc[0, 0] = 11
    with pytest.raises(ValueError, match="COMMITTED_INPUT_CHANGED"):
        paper.settle_account(
            root,
            native_arguments=changed,
            market_observed_at="2026-11-16T18:00:00+08:00",
            native_runner=NativeOutputDouble(),
            now=stamp("2026-11-16T20:00:00"),
        )


def test_native_failure_retains_uncertain_held_position(account):
    root, contract, _ = account
    freeze_first(root)
    settle(root, contract, DAYS[1:2], NativeOutputDouble())
    freeze_second(root)
    result = settle(root, contract, DAYS[1:3], NativeOutputDouble(fail=True))
    assert result["holdings"] == {"SH600000": 100} and result["cash_cny"] == 29000
    assert result["nav_cny"] is None and result["last_confirmed_nav_cny"] == 30010
    assert result["last_processed_session"] == DAYS[1]


def test_halted_native_risk_stays_persisted_after_restart_and_replay(account):
    root, contract, _ = account
    freeze_first(root)
    settle(root, contract, DAYS[1:2], NativeOutputDouble(halted=True))
    assert paper.status(root)["risk"]["halted"] is True
    freeze_second(root)
    changed = settle(root, contract, DAYS[1:3], NativeOutputDouble(halted=False))
    assert changed["risk"]["halted"] is True
    assert changed["completed_real_sessions"] == 1


def test_live_environment_rejects_every_account_operation(account, monkeypatch):
    root, _, _ = account
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_FALSE"):
        paper.status(root)


def test_public_status_rebuilt_from_committed_database(account):
    root, _, initial = account
    (root / "status.json").write_text("{}", encoding="utf-8")
    assert paper.status(root) == initial
    assert json.loads((root / "status.json").read_text(encoding="utf-8")) == initial


def test_model_version_cannot_silently_change(account):
    root, _, _ = account
    value = copy.deepcopy(signal())
    value["model"]["model_id"] = "d" * 64
    value["content_hash"] = digest({k: v for k, v in value.items() if k != "content_hash"})
    with pytest.raises(ValueError, match="FROZEN_MODEL"):
        paper.freeze_intent(root, value, now=stamp("2026-11-15T21:00:00"))


def test_portable_backup_keeps_account_and_intent_identity(account, tmp_path):
    root, _, _ = account
    original = freeze_first(root)
    destination = tmp_path / "linux-copy"
    exported = paper.export_snapshot(root, destination)
    assert exported == paper.status(root)
    assert paper.freeze_intent(destination, signal(), now=stamp("2026-11-16T11:00:00")) == original
    assert "E:/" not in (destination / "config.json").read_text(encoding="utf-8")


def raw_request(root, tmp_path):
    data = tmp_path / "new-raw"
    (data / "daily").mkdir(parents=True)
    codes = ["SH600000", "SH600001"]
    files, names = {}, {}
    for code in codes:
        rows = []
        for day in DAYS[:2]:
            row = dict(
                date=day,
                instrument=code,
                candidate=True,
                list_state="LISTED",
                tradestatus="1",
                is_st="0",
                raw_valid=True,
                adjustment_valid=True,
                score_eligible=True,
                buy_eligible=True,
                sell_eligible=True,
                factor=1.0,
                preclose=10.01,
                volume=10000000.0,
                amount=100100000.0,
            )
            row.update({field: 10.01 for field in ["open", "high", "low", "close"]})
            row.update({"hfq_" + field: 10.01 for field in ["open", "high", "low", "close"]})
            rows.append(row)
        name = "daily/" + code + ".json"
        path = data / name
        path.write_text(json.dumps(rows), encoding="utf-8")
        files[name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
        names[code] = name
    manifest = {
        "schema_version": "qtrade.personal-p3-forward-raw-inputs.v1",
        "observed_at": "2026-11-16T18:00:00+08:00",
        "sessions": DAYS[:2],
        "instruments": codes,
        "files": files,
        "daily_files": names,
        "master": {code: {"ipoDate": "2000-01-01", "type": "1"} for code in codes},
    }
    path = data / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return {
        "kind": "DAILY_FORWARD_RAW",
        "source_root": str(data),
        "source_manifest": {
            "path": "manifest.json",
            "sha256": sha256(path.read_bytes()).hexdigest(),
        },
        "provider_root": str(tmp_path / "forward-provider"),
        "execution_sessions": DAYS[1:2],
    }


def test_forward_loader_binds_new_source_and_restores_raw_cents(account, tmp_path, monkeypatch):
    from qtrade.research.personal.raw_price_precision import OriginalRawPriceView

    root, _, _ = account
    request = raw_request(root, tmp_path)
    monkeypatch.setattr(paper, "clock_now", lambda: stamp("2026-11-16T20:00:00"))
    arguments = paper._forward_native_request(root, request, "2026-11-16T18:00:00+08:00")
    source = arguments["source_controls"]
    assert source.descriptor()["old_readiness_reused"] is False
    assert source.calendar == DAYS[:2] and arguments["calendar"] == DAYS
    assert arguments["eligibility"][(DAYS[0], "SH600000")]["eligible"] is True
    raw = OriginalRawPriceView(source, arguments["quotes"], DAYS[:2])
    assert raw.quotes().loc[("SH600000", pd.Timestamp(DAYS[0])), "$open"] == 10.01
    assert arguments["quotes"].loc[("SH600000", pd.Timestamp(DAYS[0])), "$open"] != 10.01
    assert raw.notional("SH600000", pd.Timestamp(DAYS[1]), 100) == 1001
    path = tmp_path / "new-raw" / "daily" / "SH600000.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="SOURCE_CHANGED"):
        source.verify_unchanged()


def test_preopen_amendment_retains_original_intent_and_single_pending(account, monkeypatch):
    root, _, _ = account
    original = freeze_first(root)
    config = paper.account_config(root)
    new_descriptor = {**config["execution_contract"], "data_policy_test_revision": "v2"}
    monkeypatch.setattr(
        paper, "account_contract", lambda _: SimpleNamespace(descriptor=lambda: new_descriptor)
    )
    updated = paper.amend_unstarted_data_policy(root, now=stamp("2026-11-15T22:00:00"))
    assert updated["cash_cny"] == 30000 and updated["account_id"] == paper.ACCOUNT_ID
    assert updated["frozen_intent_count"] == 1 and updated["superseded_intent_count"] == 1
    assert updated["next_action"]["intent_generated_at"] == "2026-11-15T22:00:00+08:00"
    with paper._transaction(root) as connection:
        assert paper._document(connection, "intent", DAYS[1]) == original
    active = paper.freeze_intent(root, signal(), now=stamp("2026-11-16T11:00:00"))
    assert active["supersedes_intent_id"] == original["intent_id"]
    assert active["intent_id"] != original["intent_id"]
    assert paper.amend_unstarted_data_policy(root, now=stamp("2026-11-15T23:00:00")) == updated


def test_actual_native_forward_raw_fixture_saves_and_restores(tmp_path, monkeypatch):
    pytest.importorskip(
        "qlib", reason="actual Qlib0.9.7 integration runs in the research environment"
    )
    import numpy as np

    from qtrade.research.personal.exchange import native_source_fingerprint

    contract = p3_contract(
        software_contract(risk=risk_scenario(single_stock_cap="0.20")),
        P3Policy("S0"),
        unknown_bucket_cap="0.50",
    )
    contract = replace(contract, native_source_sha256=native_source_fingerprint())
    root = tmp_path / "synthetic-paper"
    paper.initialize(
        root,
        calendar=DAYS,
        signal=signal(),
        execution_contract=contract,
        now=stamp("2026-11-15T20:00:00"),
    )
    freeze_first(root)
    request = raw_request(root, tmp_path)
    monkeypatch.setattr(paper, "clock_now", lambda: stamp("2026-11-16T20:00:00"))
    arguments = paper._forward_native_request(root, request, "2026-11-16T18:00:00+08:00")
    provider = arguments["provider_root"]
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text("\n".join(DAYS) + "\n")
    (provider / "instruments").mkdir()
    (provider / "instruments" / "all.txt").write_text(
        "".join(f"{code}\t{DAYS[0]}\t{DAYS[-1]}\n" for code in arguments["instruments"])
    )
    for code in arguments["instruments"]:
        folder = provider / "features" / code.lower()
        folder.mkdir(parents=True)
        shard = arguments["quotes"].xs(code, level="instrument")
        for field in shard:
            np.asarray([0.0, *shard[field]], dtype="<f4").tofile(folder / (field[1:] + ".day.bin"))
    result = paper.settle_account(
        root, native_arguments=arguments, market_observed_at="2026-11-16T18:00:00+08:00"
    )
    assert result["operational_block"] is None
    assert result["completed_real_sessions"] == 1 and result["simulated_fill_count"] == 1
    assert result["holdings"] == {"SH600000": 200}
    assert result["cash_cny"] < 28000
    assert paper.status(root) == result
    assert (
        paper.settle_account(
            root, native_arguments=arguments, market_observed_at="2026-11-16T18:00:00+08:00"
        )
        == result
    )


def _logical_bytes(root):
    with sqlite3.connect(root / "account.sqlite3") as connection:
        return {
            "documents": connection.execute(
                "SELECT kind,key,hex(CAST(body AS BLOB)),sha256 FROM documents ORDER BY kind,key"
            ).fetchall(),
            "state": connection.execute(
                "SELECT key,hex(CAST(body AS BLOB)) FROM state ORDER BY key"
            ).fetchall(),
        }


def test_legacy_wal_migration_preserves_every_document_and_state_byte(account, tmp_path):
    root, _, _ = account
    freeze_first(root)
    # A committed writer exit leaves a real uncheckpointed WAL for the new
    # connection to recover. This runs only against this synthetic test account.
    script = """
import hashlib
import json
import os
import sqlite3
import sys
connection = sqlite3.connect(sys.argv[1])
assert connection.execute('PRAGMA journal_mode=WAL').fetchone()[0] == 'wal'
connection.execute('PRAGMA synchronous=FULL')
connection.execute('PRAGMA wal_autocheckpoint=0')
body = json.dumps({'origin': 'legacy_wal'}, sort_keys=True, separators=(',', ':'))
pin = hashlib.sha256(body.encode()).hexdigest()
connection.execute(
    'INSERT INTO documents VALUES (?,?,?,?)', ('legacy-probe', 'committed', body, pin)
)
connection.commit()
rows = {
    'documents': connection.execute(
        'SELECT kind,key,hex(CAST(body AS BLOB)),sha256 FROM documents ORDER BY kind,key'
    ).fetchall(),
    'state': connection.execute(
        'SELECT key,hex(CAST(body AS BLOB)) FROM state ORDER BY key'
    ).fetchall(),
}
print(json.dumps(rows), flush=True)
os._exit(0)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(root / "account.sqlite3")],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    before = json.loads(completed.stdout)
    assert (root / "account.sqlite3-wal").stat().st_size > 0
    result = paper.status(root)
    after = json.loads(json.dumps(_logical_bytes(root)))
    assert after == before
    assert digest(after) == digest(before)
    assert result["cash_cny"] == 30000 and result["frozen_intent_count"] == 1
    with paper._transaction(root) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert connection.execute("PRAGMA synchronous").fetchone()[0] == 3
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    backup = tmp_path / "rollback-backup"
    assert paper.export_snapshot(root, backup) == result
    assert _logical_bytes(backup) == _logical_bytes(root)
    with sqlite3.connect(backup / "account.sqlite3") as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"


def test_rollback_journal_rolls_back_documents_and_state_together(account):
    root, _, _ = account
    freeze_first(root)
    before = _logical_bytes(root)
    with (
        pytest.raises(ValueError, match="INTERRUPTED_SYNTHETIC_TRANSACTION"),
        paper._transaction(root) as connection,
    ):
        paper._put_document(connection, "rollback-probe", "uncommitted", {"value": 1})
        state = paper._state(connection)
        state["updated_at"] = "UNCOMMITTED_TEST_CLOCK"
        paper._save(connection, state)
        raise ValueError("INTERRUPTED_SYNTHETIC_TRANSACTION")
    assert _logical_bytes(root) == before
    assert paper.status(root)["cash_cny"] == 30000
