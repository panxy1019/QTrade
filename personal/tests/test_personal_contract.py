"""Pure software counterexamples. These assertions are not financial evidence."""

from dataclasses import replace
from decimal import Decimal

import pytest

from qtrade.research.personal.contract import NATIVE_MODULES, PersonalContract
from qtrade.research.personal.exchange import FifoLedger, integer_raw_shares, personal_order
from qtrade.research.personal.fees import FeeBand, FeeSchedule, affordable_raw_shares
from qtrade.research.personal.portfolio import mainboard_eligible
from qtrade.research.personal.risk import RiskPolicy, RiskState


def fee_scenario(**changes):
    band = FeeBand(effective_from="2020-01-01", effective_until="2030-12-31", commission_rate="0.0005",
                   minimum_commission_cny="5.00", commission_includes_regulatory_fees=True,
                   additional_regulatory_rate="0", transfer_rate="0.00001", sell_stamp_rate="0.0005")
    values = dict(status="RESEARCH_SCENARIO", aggregation="PER_EXECUTION_FILL",
                  rounding="EACH_COMPONENT_HALF_UP_FEN", historical_basis="CURRENT_SCENARIO_REPLAY", bands=(band,))
    return FeeSchedule(**{**values, **changes})


def risk_scenario(**changes):
    values = dict(status="RESEARCH_SCENARIO", gross_equity_cap="1", single_stock_cap="1",
                  correlated_theme_cap="1", drawdown_budget="0.10", warning_drawdown=None,
                  stop_new_drawdown=None, halt_drawdown=None)
    return RiskPolicy(**{**values, **changes})


def software_contract(**changes):
    values = dict(purpose="SOFTWARE_VALIDATION_ONLY", initial_cash_cny="30000", max_positive_positions=5,
                  topk=5, normal_min_holding_sessions=5, normal_max_holding_sessions=20, rebalance_sessions=5,
                  label_id="hfq_next_open_5session_v1", max_buy_gap_fraction="0.10", fees=fee_scenario(),
                  risk=risk_scenario(), native_source_sha256={name: "0" * 64 for name in NATIVE_MODULES},
                  live_trading_enabled=False)
    return PersonalContract(**{**values, **changes})


def test_6000_fee_formula_and_split_execution_minimum_are_distinct():
    fees = fee_scenario()
    assert fees.calculate("6000", 1, "2026-11-06")["total"] == Decimal("5.06")
    assert fees.calculate("6000", 0, "2026-11-06")["total"] == Decimal("8.06")
    assert sum(fees.calculate("3000", 1, "2026-11-06")["total"] for _ in range(2)) == Decimal("10.06")
    assert sum(fees.calculate("3000", 0, "2026-11-06")["total"] for _ in range(2)) == Decimal("13.06")
    assert all(value == 0 for value in fees.calculate("0", 0, "2026-11-06").values())
    assert fees.status == "RESEARCH_SCENARIO"


def test_rounding_and_date_effective_boundary_are_executable_contract_fields():
    original = fee_scenario().bands[0]
    fees = fee_scenario(historical_basis="DATE_EFFECTIVE_SCENARIO", bands=(
        replace(original, effective_until="2023-08-27", sell_stamp_rate="0.001"),
        replace(original, effective_from="2023-08-28")))
    assert fees.calculate("6000", 0, "2023-08-27")["total"] == Decimal("11.06")
    assert fees.calculate("6000", 0, "2023-08-28")["total"] == Decimal("8.06")
    assert fees.calculate("500", 1, "2023-08-28")["transfer"] == Decimal("0.01")
    with pytest.raises(ValueError, match="DATE_UNCOVERED"):
        fees.calculate("0", 1, "2019-12-31")


@pytest.mark.parametrize("change", [dict(aggregation="PER_ORDER"), dict(aggregation="PER_DAY"),
                                    dict(rounding=None), dict(status=None)])
def test_unknown_or_unsupported_personal_fee_terms_are_not_filled_in(change):
    with pytest.raises(ValueError):
        fee_scenario(**change)
    with pytest.raises(ValueError):
        replace(fee_scenario().bands[0], minimum_commission_cny=None)
    with pytest.raises(ValueError, match="DOUBLE_COUNT"):
        replace(fee_scenario().bands[0], additional_regulatory_rate="0.00001")


def test_buy_solver_uses_actual_raw_lot_cost_and_prevents_native_round_up_boundary():
    fees = fee_scenario()
    solve = lambda cash, price, factor=1: affordable_raw_shares(
        raw_limit=100, factor=factor, normalized_price=price, cash_limit=cash,
        fees=fees, session="2026-11-06")
    assert solve(6000, 60) == 0
    assert solve(6005.06, 60) == 100
    assert solve(6005.06, 120, 2) == 100
    price = 995 / 99.99
    assert (99.99 + 0.1) // 100 * 100 == 100  # Original precision shortcut counterexample.
    assert solve(1000, price) == 0
    assert integer_raw_shares(50, 2) == 100
    with pytest.raises(ValueError, match="NONINTEGER"):
        integer_raw_shares(50.2, 2)


def test_fifo_distinguishes_an_old_lot_from_same_name_new_buy_and_terminal_censoring():
    ledger = FifoLedger(["2026-11-02", "2026-11-03", "2026-11-04"])
    ledger.fill("SH600000", 1, 100, "2026-11-02", 2)
    ledger.fill("SH600000", 1, 200, "2026-11-03", 2)
    assert ledger.sellable("SH600000", "2026-11-03") == 100
    ledger.fill("SH600000", 0, 100, "2026-11-03", 2)
    assert ledger.closed == [{"instrument": "SH600000", "entry_session": "2026-11-02",
                              "exit_session": "2026-11-03", "raw_shares": 100, "sessions": 1}]
    with pytest.raises(ValueError, match="T_PLUS_ONE"):
        ledger.fill("SH600000", 0, 100, "2026-11-03", 2)
    with pytest.raises(ValueError, match="CORPORATE_ACTION"):
        ledger.check_factor("SH600000", 2.01)
    assert ledger.terminal("2026-11-04")[0]["raw_shares"] == 200
    assert ledger.terminal("2026-11-04")[0]["right_censored"] is True


def test_halt_is_sticky_and_recovery_keeps_high_water_and_requires_both_authorities():
    state = RiskState(risk_scenario(), "30000")
    row = state.observe("2026-11-02", "26000")
    assert row["budget_breached"] and not state.accepts_new_risk
    state.observe("2026-11-03", "33000")
    assert not state.accepts_new_risk
    for human, recon in [(False, True), (True, False), (False, False)]:
        with pytest.raises(ValueError, match="HUMAN_AND_RECONCILIATION"):
            state.recover(human_action=human, reconciliation_succeeded=recon)
    state.recover(human_action=True, reconciliation_succeeded=True)
    assert state.accepts_new_risk and state.high_water == 33000
    assert len(state.observations) == 2


def test_risk_thresholds_are_explicit_and_no_draft_values_appear_as_defaults():
    policy = risk_scenario()
    assert policy.warning_drawdown is policy.stop_new_drawdown is policy.halt_drawdown is None
    with pytest.raises(TypeError):
        RiskPolicy(status="RESEARCH_SCENARIO")
    with pytest.raises(ValueError):
        risk_scenario(single_stock_cap="0.6", gross_equity_cap="0.5")
    state = RiskState(risk_scenario(stop_new_drawdown="0.07"), "30000")
    state.observe("2026-11-02", "27800")
    assert not state.accepts_new_risk and not state.halted


@pytest.mark.parametrize("change", [dict(initial_cash_cny="1000000"), dict(max_positive_positions=6),
                                    dict(live_trading_enabled=True), dict(topk=20), dict(rebalance_sessions=1),
                                    dict(label_id="hfq_next_open_1session_v1"), dict(native_source_sha256={})])
def test_personal_contract_is_new_closed_identity_and_does_not_admit_legacy_defaults(change):
    with pytest.raises(ValueError):
        software_contract(**change)
    contract = software_contract()
    assert contract.identity != replace(contract, topk=3).identity
    assert contract.descriptor()["personal_economic_admission"] is False


def test_mainboard_permissions_require_asof_status_evidence():
    row = dict(board="MAIN_BOARD", list_state="LISTED", risk_warning=False,
               initial_listing=False, eligible=True, asof_session="2026-11-05")
    assert mainboard_eligible("SH600000", "2026-11-06", row)
    for code in ["SZ300001", "SH688001", "BJ830001"]:
        assert not mainboard_eligible(code, "2026-11-06", row)
    for change in [dict(risk_warning=None), dict(asof_session="2026-11-09"), dict(list_state="UNKNOWN"),
                   dict(asof_session="0000-unknown")]:
        assert not mainboard_eligible("SH600000", "2026-11-06", {**row, **change})


@pytest.mark.parametrize("code", ["SH688001", "SZ300001", "BJ830001", "SH60000X"])
def test_mainboard_order_cannot_bypass_strategy_permissions(code):
    with pytest.raises(ValueError, match="MAINBOARD_ORDER_REQUIRED"):
        personal_order(order_id="software-test", code=code, raw_shares=100, prior_factor=1,
                       direction=1, start=None, end=None, cash_budget=30000, max_raw_buy_price=10)
