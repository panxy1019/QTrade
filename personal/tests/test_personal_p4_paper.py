"""Candidate PAPER isolation, frozen MA60 and retained native RAW/FIFO execution."""

from __future__ import annotations

import copy
from dataclasses import replace
from decimal import Decimal

import pandas as pd
import pytest
from test_personal_contract import risk_scenario, software_contract
from test_personal_native_execution import market as market
from test_personal_native_execution import native as native
from test_personal_p3_paper import NativeOutputDouble, _logical_bytes, signal, stamp

from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest
from qtrade.research.personal_p3_strategy import P3Policy, p3_contract

POLICY = P3Policy("S1", market_filter=True)
DAYS = [*pd.bdate_range(end="2026-11-13", periods=61).strftime("%Y-%m-%d"),
        "2026-11-16", "2026-11-17", "2026-11-18"]


def contract_for(policy=POLICY):
    return p3_contract(
        software_contract(risk=risk_scenario(single_stock_cap="0.20")),
        policy, unknown_bucket_cap="0.50",
    )


def close_series(calendar=DAYS, *, down=False):
    values = pd.Series(10.0, index=pd.DatetimeIndex(calendar), name="close")
    if down:
        values.loc[pd.Timestamp("2026-11-13"):] = 9.0
    return values


def candidate_signal(
    *, source="2026-11-13", session="2026-11-16", generated="2026-11-15T18:00:00",
    closes=None,
):
    value = signal(session, source, generated)
    value["model"].update({
        "model_id": "M4-2026Q4", "algorithm": "lightgbm", "feature_set_id": "alpha158",
        "training_id": "3fccd2d8d41f565e2500b93a4901f0dff1fe133d1c0c0ae6e79790adb103e1a4",
        "last_fit_label_endpoint": "2026-06-30",
    })
    value["predictions"] = [
        {"instrument": f"SH60000{number}", "score": 7 - number,
         "state": "ELIGIBLE", "raw_close": 10.0}
        for number in range(7)
    ]
    closes = close_series() if closes is None else closes
    known = closes.loc[:pd.Timestamp(source)].tail(60)
    value["market_filter_observation"] = {
        "signal_session": source, "available_at": source + "T18:00:00+08:00",
        "closes": [{"session": str(day.date()), "close": float(close)}
                   for day, close in known.items()],
    }
    return rehash(value)


def rehash(value):
    value["content_hash"] = digest({key: item for key, item in value.items()
                                    if key != "content_hash"})
    return value


@pytest.fixture
def candidate(tmp_path):
    root = tmp_path / "candidate"
    contract = contract_for()
    initial = paper.initialize(
        root, calendar=DAYS, signal=candidate_signal(), execution_contract=contract,
        now=stamp("2026-11-15T20:00:00"), account_id=paper.CANDIDATE_ACCOUNT_ID, policy=POLICY,
    )
    return root, contract, initial


def freeze(root, value=None):
    value = candidate_signal() if value is None else value
    day = "2026-11-15" if value["effective_session"] == "2026-11-16" else "2026-11-16"
    return paper.freeze_intent(root, value, now=stamp(day + "T21:00:00"))


def simple_arguments(contract, days, *, closes=None):
    codes = [f"SH60000{number}" for number in range(7)]
    quote_days = ["2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18"]
    index = pd.MultiIndex.from_product(
        [codes, pd.to_datetime(quote_days)], names=["instrument", "datetime"]
    )
    return {
        "calendar": DAYS, "execution_sessions": days, "contract": contract,
        "quotes": pd.DataFrame({"$open": 10.0, "$close": 10.0, "$factor": 1.0}, index=index),
        "eligibility": {(day, code): {"eligible": True, "asof_session": day}
                        for day in quote_days for code in codes},
        "market_closes": close_series() if closes is None else closes,
    }


def settle(root, arguments, *, runner=None):
    day = arguments["execution_sessions"][-1]
    return paper.settle_account(
        root, native_arguments=arguments, native_runner=runner,
        market_observed_at=day + "T18:00:00+08:00", now=stamp(day + "T20:00:00"),
    )


def test_two_accounts_keep_identity_cash_and_restart_isolation(candidate, tmp_path):
    root, contract, initial = candidate
    old_root = tmp_path / "old-c0"
    old_contract = contract_for(P3Policy("S0"))
    old = paper.initialize(
        old_root, calendar=DAYS, signal=signal(), execution_contract=old_contract,
        now=stamp("2026-11-15T20:00:00"),
    )
    freeze(root)
    assert initial["account_id"] == paper.CANDIDATE_ACCOUNT_ID
    assert old["account_id"] == paper.ACCOUNT_ID
    assert initial["account_config_id"] != old["account_config_id"]
    assert initial["policy"]["slots"] == 3 and old["policy"]["slots"] == 5
    assert paper.status(old_root) == old
    before = _logical_bytes(root)
    restarted = paper.initialize(
        root, calendar=DAYS, signal=candidate_signal(), execution_contract=contract,
        now=stamp("2026-11-16T08:00:00"), account_id=paper.CANDIDATE_ACCOUNT_ID, policy=POLICY,
    )
    assert restarted["frozen_intent_count"] == 1
    assert restarted["cash_cny"] == 30000 and restarted["holdings"] == {}
    assert _logical_bytes(root) == before
    assert paper.status(old_root) == old
    with pytest.raises(ValueError, match="ACCOUNT_CONFIG_CONFLICT"):
        paper.initialize(
            root, calendar=DAYS, signal=signal(), execution_contract=old_contract,
            now=stamp("2026-11-16T08:00:00"),
        )
    assert _logical_bytes(root) == before


def test_old_s0_freezes_without_ma60_and_keeps_five_slot_budget(tmp_path):
    root = tmp_path / "old-c0"
    paper.initialize(root, calendar=DAYS, signal=signal(),
                     execution_contract=contract_for(P3Policy("S0")),
                     now=stamp("2026-11-15T20:00:00"))
    intent = paper.freeze_intent(root, signal(), now=stamp("2026-11-15T21:00:00"))
    assert "market_filter_observation" not in intent
    assert intent["policy"]["policy_id"] == "S0" and intent["policy"]["market_filter"] is False
    assert intent["budget_rule"]["slot_budget"] == "PRIOR_CONFIRMED_NAV_TIMES_0.50_DIVIDED_BY_5"


@pytest.mark.parametrize("mutate,reason", [
    (lambda value: value.pop("market_filter_observation"), "FROZEN_MARKET_REQUIRED"),
    (lambda value: value["market_filter_observation"]["closes"].pop(), "FROZEN_MARKET_WINDOW"),
    (lambda value: value["market_filter_observation"].update(signal_session="2026-11-12"),
     "FROZEN_MARKET_WINDOW"),
    (lambda value: value["market_filter_observation"].update(
        available_at="2026-11-16T18:00:00+08:00"), "MARKET_AVAILABLE_BEFORE_SIGNAL"),
    (lambda value: value["market_filter_observation"].update(
        available_at="2026-11-13T14:59:00+08:00"), "MARKET_AVAILABLE_BEFORE_SIGNAL"),
    (lambda value: value["source"].update(ready_at="2026-11-13T17:59:00+08:00"),
     "MARKET_AVAILABLE_BEFORE_SIGNAL"),
    (lambda value: value["market_filter_observation"]["closes"][-1].update(close=0),
     "FROZEN_MARKET_CLOCK"),
    (lambda value: value["market_filter_observation"]["closes"][-1].update(
        session="2026-11-16"), "FROZEN_MARKET_CLOCK"),
])
def test_candidate_requires_causal_complete_ma60(candidate, mutate, reason):
    root, _, _ = candidate
    value = candidate_signal()
    mutate(value)
    with pytest.raises(ValueError, match=reason):
        freeze(root, rehash(value))
    assert paper.status(root)["frozen_intent_count"] == 0


def test_candidate_cannot_reschedule_stale_signal_after_nominal_open(candidate):
    root, _, _ = candidate
    with pytest.raises(ValueError, match="CURRENT_SOURCE_REQUIRED"):
        paper.freeze_intent(root, candidate_signal(), now=stamp("2026-11-16T09:30:00"))
    assert paper.status(root)["frozen_intent_count"] == 0


def test_frozen_ma60_cannot_change_by_replacement_or_native_input(candidate):
    root, contract, _ = candidate
    original = freeze(root)
    value = candidate_signal()
    value["market_filter_observation"]["closes"][-1]["close"] = 9.0
    with pytest.raises(ValueError, match="SESSION_ALREADY_FROZEN"):
        freeze(root, rehash(value))
    changed = close_series()
    changed.loc[pd.Timestamp("2026-11-13")] = 9.0
    runner = NativeOutputDouble()
    with pytest.raises(ValueError, match="FROZEN_MARKET_CHANGED"):
        settle(root, simple_arguments(contract, ["2026-11-16"], closes=changed), runner=runner)
    assert runner.calls == 0
    assert paper.freeze_intent(root, candidate_signal(),
                               now=stamp("2026-11-16T11:00:00")) == original


def test_native_runner_receives_frozen_s1_market_and_immutable_prefix(candidate):
    root, contract, _ = candidate
    intent = freeze(root)
    runner = NativeOutputDouble()
    arguments = simple_arguments(contract, ["2026-11-16"])
    first = settle(root, arguments, runner=runner)
    assert runner.received["policy"] == POLICY
    pd.testing.assert_series_equal(runner.received["market_closes"], arguments["market_closes"])
    assert first["completed_real_sessions"] == 1
    assert intent["budget_rule"]["slot_budget"] == (
        "PRIOR_CONFIRMED_NAV_TIMES_FROZEN_MA60_TARGET_DIVIDED_BY_3"
    )
    second_value = candidate_signal(source="2026-11-16", session="2026-11-17",
                                    generated="2026-11-16T18:00:00")
    freeze(root, second_value)
    failed = settle(root, simple_arguments(contract, ["2026-11-16", "2026-11-17"]),
                    runner=NativeOutputDouble(corrupt_prefix=True))
    assert failed["completed_real_sessions"] == 1
    assert failed["cash_cny"] == first["cash_cny"] and failed["holdings"] == first["holdings"]
    assert failed["valuation_uncertain"] is True and failed["stock_exposure"] is None
    assert "PREFIX_CHANGED" in failed["operational_block"]["reason"]
    recovered = settle(root, simple_arguments(contract, ["2026-11-16", "2026-11-17"]),
                       runner=NativeOutputDouble())
    assert recovered["completed_real_sessions"] == 2 and recovered["valuation_uncertain"] is False
    assert paper.status(root) == recovered


def test_missing_candidate_intent_stays_mark_only(candidate):
    root, contract, _ = candidate
    freeze(root)
    runner = NativeOutputDouble()
    result = settle(root, simple_arguments(contract, ["2026-11-16", "2026-11-17"]), runner=runner)
    assert runner.received["mark_only_sessions"] == frozenset(["2026-11-17"])
    assert result["mark_only_session_count"] == 1
    assert result["frozen_intent_count"] == 1 and result["native_order_count"] == 1
    with pytest.raises(ValueError, match="CURRENT_SOURCE_REQUIRED|NO_FUTURE_CALENDAR_SESSION"):
        paper.freeze_intent(
            root, candidate_signal(source="2026-11-16", session="2026-11-17",
                                   generated="2026-11-16T18:00:00"),
            now=stamp("2026-11-17T20:00:00"),
        )


def shift_native_case(case):
    """Retain the native fixture's binary bars on the prospective test calendar."""
    old_days = case.days
    days = pd.bdate_range("2026-11-13", periods=len(old_days))
    mapping = dict(zip(old_days, days, strict=True))
    sessions = days.strftime("%Y-%m-%d").tolist()
    for name in ("day.txt", "day_future.txt"):
        (case.provider / "calendars" / name).write_text("\n".join(sessions) + "\n")
    for name in ("all.txt", "workflow_supported.txt"):
        (case.provider / "instruments" / name).write_text(
            "".join(f"{code}\t{sessions[0]}\t{sessions[-1]}\n" for code in case.codes)
        )
    quotes = case.quotes.copy()
    quotes.index = pd.MultiIndex.from_tuples(
        [(code, mapping[day]) for code, day in quotes.index], names=quotes.index.names
    )
    eligibility = {(str(mapping[pd.Timestamp(day)].date()), code):
                   {**row, "asof_session": str(mapping[pd.Timestamp(day)].date())}
                   for (day, code), row in case.eligibility.items()}
    return quotes, eligibility


@pytest.mark.parametrize("down,raw_quantity,target", [(False, 400, "0.50"), (True, 200, "0.25")])
def test_real_native_s1_ma60_three_raw_lots_fees_and_restart(
    market, tmp_path, down, raw_quantity, target,
):
    from qtrade.research.personal.exchange import native_source_fingerprint

    case = market()
    quotes, eligibility = shift_native_case(case)
    closes = close_series(down=down)
    contract = replace(contract_for(), native_source_sha256=native_source_fingerprint())
    root = tmp_path / "native-candidate"
    value = candidate_signal(closes=closes)
    paper.initialize(
        root, calendar=DAYS, signal=value, execution_contract=contract, policy=POLICY,
        account_id=paper.CANDIDATE_ACCOUNT_ID, now=stamp("2026-11-15T20:00:00"),
    )
    freeze(root, value)
    arguments = {
        "provider_root": case.provider, "calendar": DAYS,
        "execution_sessions": ["2026-11-16"], "instruments": case.codes,
        "quotes": quotes, "eligibility": eligibility, "themes": {}, "contract": contract,
        "theme_budget_mode": "C0_UNKNOWN_ALL_NAMES_CORRELATED",
        "market_closes": closes.loc[:pd.Timestamp("2026-11-16")],
    }
    first = settle(root, arguments)
    assert first["operational_block"] is None, first
    assert first["holdings"] == pytest.approx({
        f"SH60000{number}": raw_quantity / 2 for number in range(3)
    })
    assert {row["instrument"]: row["raw_shares"]
            for row in first["fifo"]["right_censored"]} == {
        f"SH60000{number}": raw_quantity for number in range(3)
    }
    assert first["completed_real_sessions"] == 1 and first["simulated_fill_count"] == 3
    with paper._transaction(root) as connection:
        checkpoint = copy.deepcopy(paper._state(connection)["checkpoint"])
    fills = [row for row in checkpoint["orders"] if row["raw_shares"] > 0]
    assert len(fills) == 3 and all(row["raw_shares"] % 100 == 0 for row in fills)
    fees = Decimal("0")
    for row in fills:
        calculated = contract.fees.calculate(
            str(row["trade_value"]), row["direction"], row["session"]
        )
        assert row["fee"] == pytest.approx(float(calculated["total"]))
        assert Decimal(str(row["fee_components"]["commission"])) >= Decimal("5")
        fees += calculated["total"]
    assert first["transaction_fees_cny"] == pytest.approx(float(fees))
    assert checkpoint["decisions"][0]["target_entry_exposure"] == target
    assert first["cash_cny"] + first["stock_market_value_cny"] == pytest.approx(first["nav_cny"])
    before = _logical_bytes(root)
    restarted = paper.initialize(
        root, calendar=DAYS, signal=value, execution_contract=contract, policy=POLICY,
        account_id=paper.CANDIDATE_ACCOUNT_ID, now=stamp("2026-11-16T20:00:00"),
    )
    assert restarted == first and _logical_bytes(root) == before
    restored_root = tmp_path / "restored-candidate"
    exported = paper.export_snapshot(root, restored_root)
    assert exported == first
    assert _logical_bytes(restored_root) == before
    second_value = candidate_signal(source="2026-11-16", session="2026-11-17",
                                    generated="2026-11-16T18:00:00", closes=closes)
    freeze(restored_root, second_value)
    arguments.update(execution_sessions=["2026-11-16", "2026-11-17"], market_closes=closes)
    second = settle(restored_root, arguments)
    assert second["operational_block"] is None, second
    assert second["completed_real_sessions"] == 2 and second["simulated_fill_count"] == 3
    assert second["holdings"] == first["holdings"] and second["cash_cny"] == first["cash_cny"]
    assert second["risk"]["high_water"] == first["risk"]["high_water"]
    assert second["fifo"]["closed"] == []
    assert all(row["entry_session"] == "2026-11-16"
               for row in second["fifo"]["right_censored"])
    assert paper.status(restored_root) == second
    assert settle(restored_root, arguments) == second
    assert paper.status(root) == first
