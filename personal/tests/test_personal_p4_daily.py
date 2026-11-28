"""Direct P4 daily regressions over finite shared snapshots and real PAPER storage."""

from __future__ import annotations

import copy
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from test_personal_contract import software_contract
from test_personal_p3_paper import stamp
from test_personal_p4_paper import DAYS, candidate_signal

from qtrade.research import personal_forward_signals as forward
from qtrade.research import personal_p3_paper as paper
from qtrade.research import personal_p4_daily as daily
from qtrade.research.personal.contract import digest
from qtrade.research.personal_p4_observation import account_read_only


def reference(path):
    return {"path": str(path), "sha256": daily._pin(path)["sha256"]}


def source_bytes(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


def bundle_at(source, day, *, corrected_old_bars=False):
    root = source / "snapshots" / day / ("corrected" if corrected_old_bars else "original")
    root.mkdir(parents=True)
    days = [session for session in ("2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18")
            if session <= day]
    files, names, histories, last = {}, {}, {}, {}
    for code in ("SH600000", "SH600001"):
        rows = []
        for session in days:
            close = 99.0 if corrected_old_bars and session < day else 10.01
            row = {
                "date": session, "instrument": code, "candidate": True,
                "list_state": "LISTED", "tradestatus": "1", "is_st": "0",
                "raw_valid": True, "adjustment_valid": True, "score_eligible": True,
                "buy_eligible": True, "sell_eligible": True, "factor": 1.0,
                "preclose": close, "volume": 10000000.0, "amount": close * 10000000,
                **{field: close for field in ("open", "high", "low", "close")},
                **{"hfq_" + field: close for field in ("open", "high", "low", "close")},
            }
            rows.append(row)
        name = "daily/" + code + ".parquet"
        path = root / name
        path.parent.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_parquet(path, index=False)
        files[name], names[code] = daily._pin(path), name
        vendor = code[:2].lower() + "." + code[2:]
        history_path = root / "history" / (vendor + ".parquet")
        history_path.parent.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_parquet(history_path, index=False)
        histories[vendor], last[vendor] = str(history_path), rows[-1]
    manifest = {
        "schema_version": "qtrade.personal-p3-forward-raw-inputs.v1",
        "observed_at": day + "T18:00:00+08:00", "sessions": days,
        "instruments": sorted(names), "files": files, "daily_files": names,
        "master": {code: {"ipoDate": "2000-01-01", "type": "1"} for code in names},
        "actual_observed_symbols": 2, "expected_symbols": 2,
    }
    daily._write(root / "manifest.json", manifest)
    bundle = {
        "root": str(root), "manifest_pin": daily._pin(root / "manifest.json")["sha256"],
        "observed_at": manifest["observed_at"], "history_files": histories,
        "history_sessions": [session for session in DAYS if session <= day],
        "last_rows": last, "feature_provider": str(root / "feature-provider"),
    }
    daily._write(root / "bundle.json", bundle)
    daily._write(source / "state.json", {"last_session": day, "history_files": histories})
    return bundle


@pytest.fixture
def context(tmp_path, monkeypatch):
    now = stamp("2026-11-16T21:00:00")
    for module in (daily, forward, paper):
        monkeypatch.setattr(module, "clock_now", lambda: now)
    source = tmp_path / "shared-source"
    bundle = bundle_at(source, "2026-11-16")
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    history = pd.Series(10.0, index=pd.DatetimeIndex(DAYS[:61]), name="close")
    history.to_frame().to_parquet(benchmark / "market-closes.parquet")
    daily._write(benchmark / "result.json", {
        "last_session": "2026-11-13", "completed_at": "2026-11-15T18:00:00+08:00",
        "projection_sha256": {"market-closes.parquet":
                              daily._pin(benchmark / "market-closes.parquet")["sha256"]},
    })
    for day in ("2026-11-16", "2026-11-17"):
        daily._write(source / "collection" / day / "sh.510300.json", {
            "state": "OBSERVED", "observed_at": day + "T18:20:00+08:00",
            "observations": {"raw": {"rows": [
                {"date": day, "tradestatus": "1", "close": "9.0"},
            ]}},
        })
    parent = software_contract()
    bands = (*parent.fees.bands[:-1], replace(parent.fees.bands[-1], effective_until="2026-12-31"))
    parent = replace(parent, fees=replace(parent.fees, bands=bands))
    daily._write(tmp_path / "parent-contract.json", parent.descriptor())
    daily._write(tmp_path / "calendar.json", DAYS)
    p4_root = tmp_path / "candidate-root"
    config = {
        "schema_version": daily.SCHEMA, "p4_root": str(p4_root),
        "runtime_root": str(p4_root / "daily"), "paper_root": str(p4_root / "paper"),
        "control_paper_root": str(tmp_path / "control-paper"),
        "source_daily_root": str(source), "calendar": reference(tmp_path / "calendar.json"),
        "benchmark_result": reference(benchmark / "result.json"),
        "parent_contract": reference(tmp_path / "parent-contract.json"),
        "parent_contract_value": parent.descriptor(), "sessions": DAYS,
        "model": candidate_signal()["model"],
        "live_trading_enabled": False, "broker_orders_enabled": False,
        "online_auto_retraining": False,
    }
    return config, bundle


def lightweight_forward(monkeypatch):
    calls = {"prepare": 0, "archive": 0, "freeze": 0}

    def prepare(bundle, day, output):
        calls["prepare"] += 1
        output.mkdir(parents=True)
        pd.DataFrame({"feature": [1.0]}).to_parquet(output / "features.parquet")
        daily._write(output / "candidates.json", candidate_signal()["predictions"][:2])
        result = {
            "source_data_pin": bundle["manifest_pin"],
            "files": {name: daily._pin(output / name)["sha256"]
                      for name in ("features.parquet", "candidates.json")},
            "used_inputs": {str(Path(bundle["root"]) / "manifest.json"): bundle["manifest_pin"]},
        }
        daily._write(output / "preparation.json", result)
        return result

    def archive(request, output):
        calls["archive"] += 1
        calls["request"] = copy.deepcopy(request)
        # Retain the actual publication entry point, calendar, hashes and clock
        # guards while replacing only model scoring in this finite daily test.
        return forward.archive_forward(
            request, output, policy_id="P4_M4_S1_MA60", feature_set_id="alpha158",
            predictor=lambda request, candidates: candidates,
        )

    def freeze(root, decision):
        calls["freeze"] += 1
        calls["decision"] = copy.deepcopy(decision)
        return paper.freeze_intent(root, decision)

    monkeypatch.setattr(daily, "prepare_bundle_features", prepare)
    monkeypatch.setattr(daily, "archive_forward", archive)
    monkeypatch.setattr(daily, "freeze_intent", freeze)
    return calls


def observation_list(monkeypatch):
    def publish(p4_root, control_root, candidate_root, **kwargs):
        account = account_read_only(candidate_root)
        return {"accounts": [
            {"account_id": paper.ACCOUNT_ID, "completed_real_sessions": 1},
            {"account_id": paper.CANDIDATE_ACCOUNT_ID,
             "completed_real_sessions": len(account["state"]["completed_sessions"])},
        ]}

    monkeypatch.setattr(daily, "publish_observation", publish)


def test_config_loads_pins_and_rejects_overlapping_source(context, tmp_path):
    config, _ = context
    path = tmp_path / "config.json"
    daily._write(path, config)
    loaded = daily.load_config(path)
    assert loaded["sessions"] == DAYS
    assert digest(loaded["parent_contract_value"]) == digest(config["parent_contract_value"])
    config["p4_root"] = str(Path(config["source_daily_root"]) / "nested-candidate")
    daily._write(path, config)
    with pytest.raises(ValueError, match="SOURCE_DISJOINT"):
        daily.load_config(path)


def test_shared_bundle_is_read_only_and_manifest_bound(context):
    config, bundle = context
    source = Path(config["source_daily_root"])
    before = source_bytes(source)
    assert daily.shared_bundle(source, "2026-11-16") == bundle
    assert source_bytes(source) == before
    path = Path(bundle["root"]) / "manifest.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHARED_MANIFEST_PIN"):
        daily.shared_bundle(source, "2026-11-16")


def test_market_history_preserves_real_capture_clock_and_bootstrap_pin(context):
    config, _ = context
    closes, market = daily.market_history(config, "2026-11-16")
    assert closes.loc[pd.Timestamp("2026-11-16")] == 9.0
    assert market["available_at"] == "2026-11-16T18:20:00+08:00"
    assert market["target_entry_exposure"] == "0.25" and len(market["closes"]) == 60
    assert market["closes"][-1] == {"session": "2026-11-16", "close": 9.0}
    path = Path(config["benchmark_result"]["path"]).parent / "market-closes.parquet"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="BOOTSTRAP_PIN"):
        daily.market_history(config, "2026-11-16")


def test_tick_first_close_freezes_once_with_real_clocks_and_list_observation(context, monkeypatch):
    config, _ = context
    calls = lightweight_forward(monkeypatch)
    observation_list(monkeypatch)

    def no_settlement(*args, **kwargs):
        raise AssertionError("first startup has no historical account session to settle")

    monkeypatch.setattr(daily, "settle_request", no_settlement)
    source = Path(config["source_daily_root"])
    before = source_bytes(source)
    first = daily.tick(config)
    assert first["signal"]["state"] == "FROZEN", first
    assert first["paper_completed_sessions"] == 0
    assert first["last_completed_coverage"] == {
        "session": "2026-11-16", "actual_observed_symbols": 2,
        "expected_symbols": 2, "observed_at": "2026-11-16T18:00:00+08:00",
    }
    assert calls["request"]["calendar"] == config["calendar"]
    assert calls["request"]["source"]["ready_at"] == "2026-11-16T18:20:00+08:00"
    decision = calls["decision"]
    assert decision["generated_at"] == "2026-11-16T21:00:00+08:00"
    assert decision["market_filter_observation"]["available_at"] <= decision["source"]["ready_at"]
    assert decision["content_hash"] == digest({key: value for key, value in decision.items()
                                               if key != "content_hash"})
    account = account_read_only(Path(config["paper_root"]))
    assert account["state"]["start_session"] == "2026-11-17"
    assert account["state"]["completed_sessions"] == [] and len(account["intents"]) == 1
    intent = account["intents"][0]
    assert intent["frozen_at"] == "2026-11-16T21:00:00+08:00"
    assert intent["data_ready_at"] == "2026-11-16T18:20:00+08:00"
    archived = list((Path(config["runtime_root"]) / "signals/signals").glob("*.json"))
    assert len(archived) == 1
    original_signal = daily._read(archived[0])
    assert "market_filter_observation" not in original_signal
    assert original_signal["content_hash"] == digest({
        key: value for key, value in original_signal.items() if key != "content_hash"
    })
    assert source_bytes(source) == before
    repeated = daily.tick(config)
    assert repeated["signal"]["state"] == "ALREADY_FROZEN", repeated
    assert calls["prepare"] == calls["archive"] == calls["freeze"] == 1
    assert len(account_read_only(Path(config["paper_root"]))["intents"]) == 1
    assert source_bytes(source) == before


def test_future_benchmark_capture_cannot_freeze_prospective_intent(context, monkeypatch):
    config, _ = context
    calls = lightweight_forward(monkeypatch)
    observation_list(monkeypatch)
    path = Path(config["source_daily_root"]) / "collection/2026-11-16/sh.510300.json"
    observation = daily._read(path)
    observation["observed_at"] = "2026-11-17T22:00:00+08:00"
    daily._write(path, observation)
    result = daily.tick(config)
    assert result["signal"]["state"] == "NOT_READY", result
    assert "SOURCE_NOT_YET_AVAILABLE" in result["signal"]["reasons"]
    assert calls["freeze"] == 0
    account = account_read_only(Path(config["paper_root"]))
    assert account["intents"] == [] and account["state"].get("start_session") is None


def test_first_start_after_open_only_initializes_without_backfill(context, monkeypatch):
    config, _ = context
    monkeypatch.setattr(daily, "clock_now", lambda: stamp("2026-11-17T12:00:00"))
    monkeypatch.setattr(paper, "clock_now", lambda: stamp("2026-11-17T12:00:00"))
    observation_list(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("closed intent window cannot prepare or settle retroactively")

    monkeypatch.setattr(daily, "prepare_bundle_features", forbidden)
    monkeypatch.setattr(daily, "settle_request", forbidden)
    result = daily.tick(config)
    assert result["signal"]["state"] == "WAITING_CURRENT_CLOSE", result
    account = account_read_only(Path(config["paper_root"]))
    assert account["state"]["completed_sessions"] == []
    assert account["state"].get("start_session") is None and account["intents"] == []
    assert result["paper_completed_sessions"] == 0


def test_candidate_raw_prefix_ignores_revised_shared_historical_bars(context, monkeypatch):
    config, bundle = context
    state = {}
    account = {"state": {"start_session": "2026-11-16", "completed_sessions": []}}
    first = daily.candidate_source(config, bundle, "2026-11-16", state, account)
    prior_root = Path(first["native_request"]["source_root"])
    state["native_source_root"] = str(prior_root)
    account["state"]["completed_sessions"] = ["2026-11-16"]
    source = Path(config["source_daily_root"])
    revised = bundle_at(source, "2026-11-17", corrected_old_bars=True)
    monkeypatch.setattr(daily, "clock_now", lambda: stamp("2026-11-17T21:00:00"))
    before = source_bytes(source)
    second = daily.candidate_source(config, revised, "2026-11-17", state, account)
    current_root = Path(second["native_request"]["source_root"])
    for code in ("SH600000", "SH600001"):
        prior = pd.read_parquet(prior_root / "daily" / (code + ".parquet"))
        current = pd.read_parquet(current_root / "daily" / (code + ".parquet"))
        pd.testing.assert_frame_equal(current.iloc[:2].reset_index(drop=True), prior)
        assert current["date"].tolist() == ["2026-11-13", "2026-11-16", "2026-11-17"]
        assert current["close"].tolist() == [10.01, 10.01, 10.01]
    assert second["native_request"]["execution_sessions"] == ["2026-11-16", "2026-11-17"]
    assert source_bytes(source) == before


@pytest.fixture
def action_case(context, tmp_path, monkeypatch):
    pytest.importorskip("qlib")
    from test_personal_corporate_actions import BASIS, bonus_event, cash_event

    from qtrade.research.personal import data_audit
    from qtrade.research.personal.exchange import native_source_fingerprint

    class ActionClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return stamp("2026-11-23T22:00:00").astimezone(tz)

    # Give the synthetic future record dates a fixed completed validation clock.
    # PAPER and source-observation clocks remain the explicit Nov16/17 clocks.
    monkeypatch.setattr(data_audit, "datetime", ActionClock)

    config, _ = context
    config["sessions"] = [*DAYS, "2026-11-19", "2026-11-20"]
    calendar_path = Path(config["calendar"]["path"])
    daily._write(calendar_path, config["sessions"])
    config["calendar"] = reference(calendar_path)
    config["parent_contract_value"]["native_source_sha256"] = native_source_fingerprint()
    benchmark = Path(config["benchmark_result"]["path"])
    history_path = benchmark.parent / "market-closes.parquet"
    closes = pd.read_parquet(history_path)["close"]
    historical = pd.Series(10.0, index=pd.DatetimeIndex([
        "2025-01-09", "2025-01-10", "2025-01-13", "2025-01-14"]), name="close")
    pd.concat([historical, closes]).to_frame().to_parquet(history_path)
    result = daily._read(benchmark)
    result["projection_sha256"][history_path.name] = daily._pin(history_path)["sha256"]
    daily._write(benchmark, result)
    config["benchmark_result"] = reference(benchmark)
    root = tmp_path / "full-action-evidence"
    root.mkdir()
    announcement = root / "announcement.txt"
    announcement.write_text("SYNTHETIC_ACTION_CONTEXT_NOT_REAL_MARKET_EVIDENCE", encoding="utf-8")
    historical_terms = {
        "record_session": "2025-01-09", "ex_session": "2025-01-10",
        "credit_session": "2025-01-13",
        "first_public_at": "2025-01-08T16:00:00+08:00",
        "vendor_published_at": "2025-01-08T16:01:00+08:00",
        "system_observed_at": "2025-01-08T16:02:00+08:00",
    }
    events = [
        cash_event(event_id="historical-cash", **historical_terms),
        bonus_event(event_id="historical-bonus", instrument="SH600001",
                    tradable_session="2025-01-14", **historical_terms),
        cash_event(event_id="prior-delayed-cash", instrument="SH600001",
                   record_session="2026-11-13", ex_session="2026-11-16",
                   credit_session="2026-11-18"),
        bonus_event(event_id="prior-delayed-bonus", record_session="2026-11-12",
                    ex_session="2026-11-13", credit_session="2026-11-18",
                    tradable_session="2026-11-18"),
        cash_event(event_id="included-later-credit", record_session="2026-11-17",
                   ex_session="2026-11-18", credit_session="2026-11-20"),
        cash_event(event_id="future-record", record_session="2026-11-18",
                   ex_session="2026-11-19", credit_session="2026-11-20"),
    ]
    path = root / "corporate-actions.json"
    daily._write(path, {
        "schema_version": "qtrade.personal-corporate-actions.v1",
        "purpose": "SOFTWARE_VALIDATION_ONLY", "price_basis": BASIS,
        "tax_policy": "EXPLICIT_PER_EVENT_RESEARCH_SCENARIO_NOT_PERSONAL_TAX_VERIFICATION",
        "files": {announcement.name: daily._pin(announcement)}, "events": events,
    })
    config["corporate_actions"] = {"root": str(root), "sha256": daily._pin(path)["sha256"]}
    lightweight_forward(monkeypatch)
    observation_list(monkeypatch)
    assert daily.tick(config)["signal"]["state"] == "FROZEN"
    now = stamp("2026-11-17T21:00:00")
    for module in (daily, forward, paper):
        monkeypatch.setattr(module, "clock_now", lambda: now)
    bundle = bundle_at(Path(config["source_daily_root"]), "2026-11-17")
    account = account_read_only(Path(config["paper_root"]))
    request = daily.candidate_source(config, bundle, "2026-11-17", {}, account)
    return config, request, account, path


def test_action_context_validates_full_document_and_scopes_first_actual_session(action_case):
    from qtrade.research.personal.corporate_actions import ActionEvidence

    config, request, account, path = action_case
    original = path.read_bytes()
    native = request["native_request"]
    with pytest.raises(ValueError, match="ACTION_EXPLICIT_SESSION_REQUIRED"):
        ActionEvidence(path.parent, config["corporate_actions"]["sha256"], config["sessions"])
    arguments = paper._forward_native_request(
        Path(config["paper_root"]), native, request["market_observed_at"])
    actions = arguments["action_evidence"]
    scope = actions.account_scope
    assert actions.expected_sha256 == config["corporate_actions"]["sha256"]
    assert [event.event_id for event in actions.events] == ["included-later-credit"]
    assert scope["excluded_prior_event_ids"] == [
        "historical-bonus", "historical-cash", "prior-delayed-bonus", "prior-delayed-cash"]
    assert scope["excluded_future_event_ids"] == ["future-record"]
    assert scope["calendar_id"] == digest(config["sessions"])
    assert arguments["calendar"] == config["sessions"]
    assert arguments["source_controls"].calendar == ["2026-11-16", "2026-11-17"]
    validation = scope["validation_calendar"]
    assert validation["source_pins"][config["calendar"]["path"]] == config["calendar"]["sha256"]
    pins = paper._frozen_inputs(arguments, account["intents"])
    assert set(pins) == {"2026-11-17"}
    arguments["source_controls"].action_validation_input["calendar_id"] = "0" * 64
    assert paper._frozen_inputs(arguments, account["intents"]) != pins
    assert path.read_bytes() == original


@pytest.mark.parametrize("corruption", ["missing-date", "market-pin", "observer-pin", "source-pin"])
def test_action_context_rejects_missing_history_or_wrong_pins(action_case, corruption):
    config, request, _, _ = action_case
    native = request["native_request"]
    manifest_path = Path(native["source_root"]) / "manifest.json"
    manifest = daily._read(manifest_path)
    context = manifest["action_validation_calendar"]
    if corruption == "missing-date":
        path = Path(native["market_closes"]["path"])
        frame = pd.read_parquet(path).drop(pd.Timestamp("2025-01-09"))
        frame.to_parquet(path)
        native["market_closes"] = reference(path)
        context["market_closes"] = native["market_closes"]
    elif corruption == "market-pin":
        native["market_closes"]["sha256"] = "0" * 64
    elif corruption == "observer-pin":
        context["observer_calendar"]["sha256"] = "0" * 64
    else:
        key = next(iter(context["history_source_pins"]))
        context["history_source_pins"][key] = "0" * 64
    daily._write(manifest_path, manifest)
    native["source_manifest"]["sha256"] = daily._pin(manifest_path)["sha256"]
    with pytest.raises(
        ValueError, match="ACTION_EXPLICIT_SESSION_REQUIRED|CALENDAR_PIN|MARKET_CLOSES_PIN",
    ):
        paper.settle_request(Path(config["paper_root"]), request)
    assert paper.status(Path(config["paper_root"]))["completed_real_sessions"] == 0


def test_real_forward_settle_request_preserves_first_intent_and_action_scope(action_case):
    pytest.importorskip("qlib")
    config, request, before, path = action_case
    root = Path(config["paper_root"])
    original_actions = path.read_bytes()
    result = paper.settle_request(root, request)
    assert result["operational_block"] is None, result
    assert result["completed_real_sessions"] == 1 and result["simulated_fill_count"] == 2
    assert len(result["holdings"]) <= 3
    after = account_read_only(root)
    assert after["intents"] == before["intents"]
    scope = after["state"]["checkpoint"]["summary"]["corporate_action_scope"]
    assert scope["original_document_sha256"] == config["corporate_actions"]["sha256"]
    assert "prior-delayed-cash" in scope["excluded_prior_event_ids"]
    assert "prior-delayed-bonus" in scope["excluded_prior_event_ids"]
    assert scope["included_event_ids"] == ["included-later-credit"]
    assert path.read_bytes() == original_actions
    assert paper.settle_request(root, request) == result


def test_action_validation_native_pin_stays_fixed_when_next_close_is_appended(
    action_case, monkeypatch,
):
    config, request17, account, _ = action_case
    root = Path(config["paper_root"])
    first = paper._forward_native_request(root, request17["native_request"],
                                         request17["market_observed_at"])
    source = Path(config["source_daily_root"])
    daily._write(source / "collection/2026-11-18/sh.510300.json", {
        "state": "OBSERVED", "observed_at": "2026-11-18T18:20:00+08:00",
        "observations": {"raw": {"rows": [
            {"date": "2026-11-18", "tradestatus": "1", "close": "9.0"}]}}})
    monkeypatch.setattr(paper, "clock_now", lambda: stamp("2026-11-18T21:00:00"))
    bundle = bundle_at(source, "2026-11-18", corrected_old_bars=True)
    request18 = daily.candidate_source(config, bundle, "2026-11-18", {
        "native_source_root": request17["native_request"]["source_root"]}, account)
    second = paper._forward_native_request(root, request18["native_request"],
                                          request18["market_observed_at"])
    assert [event.event_id for event in second["action_evidence"].events] == [
        "included-later-credit", "future-record"]
    assert first["source_controls"].identity != second["source_controls"].identity
    assert paper._frozen_inputs(first, account["intents"]) == paper._frozen_inputs(
        second, account["intents"])


def test_committed_source_pointer_survives_later_signal_failure(context, monkeypatch):
    config, _ = context
    root = Path(config["paper_root"])
    root.mkdir(parents=True)
    (root / "account.sqlite3").touch()
    account = {"state": {"start_session": "2026-11-16", "completed_sessions": []}, "intents": []}
    monkeypatch.setattr(daily, "account_read_only", lambda _: copy.deepcopy(account))
    captured = {}

    def settled(root, request):
        captured["source_root"] = request["native_request"]["source_root"]
        account["state"]["completed_sessions"] = ["2026-11-16"]
        return {"operational_block": None}

    def failed_signal(*args):
        raise ValueError("P4_TEST_SIGNAL_FEATURE_UNAVAILABLE")

    monkeypatch.setattr(daily, "settle_request", settled)
    monkeypatch.setattr(daily, "_prepare_signal", failed_signal)
    result = daily.tick(config)
    assert result["state"] == "RETRYING_DATA_OR_ACCOUNT"
    state = daily._read(Path(config["runtime_root"]) / "state.json")
    assert state["native_source_root"] == captured["source_root"]
    assert state["processed_sessions"] == ["2026-11-16"]


@pytest.fixture
def committed_sources(context, monkeypatch):
    config, bundle16 = context
    config["sessions"] = [*config["sessions"], "2026-11-19", "2026-11-20", "2026-11-23"]
    source = Path(config["source_daily_root"])
    daily._write(source / "collection/2026-11-18/sh.510300.json", {
        "state": "OBSERVED", "observed_at": "2026-11-18T18:20:00+08:00",
        "observations": {"raw": {"rows": [
            {"date": "2026-11-18", "tradestatus": "1", "close": "9.0"},
        ]}},
    })
    monkeypatch.setattr(daily, "clock_now", lambda: stamp("2026-11-18T21:00:00"))
    state = {}
    account = {"state": {"start_session": "2026-11-16", "completed_sessions": []}, "intents": []}
    first = daily.candidate_source(config, bundle16, "2026-11-16", state, account)
    source16 = Path(first["native_request"]["source_root"])
    state["native_source_root"] = str(source16)
    state["processed_sessions"] = ["2026-11-16"]
    account["state"]["completed_sessions"] = ["2026-11-16"]
    bundle17 = bundle_at(source, "2026-11-17")
    second = daily.candidate_source(config, bundle17, "2026-11-17", state, account)
    source17 = Path(second["native_request"]["source_root"])
    manifest17 = daily._read(source17 / "manifest.json")
    account["state"].update(
        completed_sessions=["2026-11-16", "2026-11-17"],
        checkpoint={"summary": {"source_controls_id":
                    digest(paper.forward_source_descriptor(manifest17))}},
    )
    # The DB's committed summary is newer than this deliberately retained JSON
    # pointer, matching termination between the two stores' successful writes.
    bundle18 = bundle_at(source, "2026-11-18", corrected_old_bars=True)
    return config, bundle18, state, account, source16, source17


@pytest.mark.parametrize("pointer", ["stale", "missing", "current"])
def test_committed_summary_recovers_exact_raw_prefix_before_next_close(committed_sources, pointer):
    config, bundle, state, account, source16, source17 = committed_sources
    previous = {"stale": source16, "missing": None, "current": source17}[pointer]
    restored = daily._committed_source_root(config, account, previous)
    assert restored == source17
    state["native_source_root"] = str(restored)
    request = daily.candidate_source(config, bundle, "2026-11-18", state, account)
    source18 = Path(request["native_request"]["source_root"])
    for code in ("SH600000", "SH600001"):
        shared = pd.read_parquet(Path(bundle["root"]) / "daily" / (code + ".parquet"))
        actual = pd.read_parquet(source18 / "daily" / (code + ".parquet"))
        prior = pd.read_parquet(source17 / "daily" / (code + ".parquet"))
        assert shared["close"].tolist() == [99.0, 99.0, 99.0, 10.01]
        assert actual["close"].tolist() == [10.01, 10.01, 10.01, 10.01]
        pd.testing.assert_frame_equal(actual.iloc[:3].reset_index(drop=True), prior)
    assert request["native_request"]["execution_sessions"] == [
        "2026-11-16", "2026-11-17", "2026-11-18",
    ]


def test_recovery_rejects_manifest_with_different_committed_identity(committed_sources):
    config, _, _, account, source16, source17 = committed_sources
    manifest = daily._read(source17 / "manifest.json")
    manifest["observed_at"] = "2026-11-17T18:00:01+08:00"
    daily._write(source17 / "manifest.json", manifest)
    with pytest.raises(ValueError, match="P4_DAILY_COMMITTED_SOURCE_UNAVAILABLE"):
        daily._committed_source_root(config, account, source16)


def test_recovered_root_keeps_native_raw_file_pin_validation(committed_sources):
    config, bundle, state, account, _, source17 = committed_sources
    restored = daily._committed_source_root(config, account, None)
    path = source17 / "daily/SH600000.parquet"
    rows = pd.read_parquet(path)
    rows.loc[rows.index[-1], "close"] = 77.0
    rows.to_parquet(path, index=False)
    state["native_source_root"] = str(restored)
    with pytest.raises(ValueError, match="P4_DAILY_COMMITTED_SOURCE_PIN"):
        daily.candidate_source(config, bundle, "2026-11-18", state, account)


@pytest.mark.parametrize("pointer", ["stale", "missing"])
def test_tick_repairs_json_from_committed_summary_before_building_source(
    committed_sources, monkeypatch, pointer,
):
    config, _, state, account, _, source17 = committed_sources
    if pointer == "missing":
        state.pop("native_source_root")
        state.pop("processed_sessions")
    state_path = Path(config["runtime_root"]) / "state.json"
    daily._write(state_path, state)
    paper_root = Path(config["paper_root"])
    paper_root.mkdir(parents=True)
    (paper_root / "account.sqlite3").touch()
    monkeypatch.setattr(daily, "account_read_only", lambda root: copy.deepcopy(account))
    build_source = daily.candidate_source
    calls = []

    def checked_build(config, bundle, day, recovered, snapshot):
        assert recovered["native_source_root"] == str(source17)
        assert recovered["processed_sessions"] == ["2026-11-16", "2026-11-17"]
        calls.append(day)
        return build_source(config, bundle, day, recovered, snapshot)

    def settled(root, request):
        manifest = daily._read(Path(request["native_request"]["source_root"]) / "manifest.json")
        account["state"].update(
            completed_sessions=["2026-11-16", "2026-11-17", "2026-11-18"],
            checkpoint={"summary": {"source_controls_id":
                        digest(paper.forward_source_descriptor(manifest))}},
        )
        return {"operational_block": None}

    monkeypatch.setattr(daily, "candidate_source", checked_build)
    monkeypatch.setattr(daily, "settle_request", settled)
    monkeypatch.setattr(daily, "_prepare_signal", lambda *args: {"state": "WAITING_CURRENT_CLOSE"})
    monkeypatch.setattr(daily, "publish_observation", lambda *args, **kwargs: {
        "accounts": [{"account_id": paper.CANDIDATE_ACCOUNT_ID, "completed_real_sessions": 3}],
    })
    result = daily.tick(config)
    assert result["state"] == "SESSION_COMPLETE", result
    assert calls == ["2026-11-18"] and result["paper_completed_sessions"] == 3
    recovered = daily._read(state_path)
    assert recovered["processed_sessions"] == ["2026-11-16", "2026-11-17", "2026-11-18"]
    manifest = daily._read(Path(recovered["native_source_root"]) / "manifest.json")
    assert manifest["sessions"] == ["2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18"]
