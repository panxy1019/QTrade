"""Holding-policy counterexamples using the existing real native software fixture."""

from dataclasses import replace
import json
import math

import pandas as pd
import pytest

from qtrade.research.personal.holdings import HoldingPolicy, valuation_source_pin
from qtrade.research.personal.exchange import native_source_fingerprint
from qtrade.research.personal.portfolio import run_personal_portfolio
from test_personal_contract import software_contract, risk_scenario
from test_personal_native_execution import market as market, native as native


def policy(**changes):
    value=HoldingPolicy(purpose="SOFTWARE_VALIDATION_ONLY",valuation_policy="CONFIRMED_SUSPENSION_LAST_MARK",
        maximum_stale_sessions=6,maximum_stale_nav_fraction="0.25",
        stale_new_risk="BLOCK_UNTIL_HUMAN_RECONCILIATION",delisting_policy="REJECT_WITHOUT_VERIFIED_SETTLEMENT",
        corporate_action_policy="REJECT_UNCERTIFIED_HELD_FACTOR_CHANGE",native_valuation_source_sha256=valuation_source_pin())
    return replace(value,**changes)


@pytest.mark.parametrize("change",[dict(maximum_stale_sessions=0),dict(maximum_stale_sessions=True),
    dict(maximum_stale_nav_fraction="1.1"),dict(stale_new_risk="AUTO_RESUME"),
    dict(delisting_policy="ZERO_EXIT"),dict(corporate_action_policy="ASSUME_FACTOR_MEANS_SPLIT"),
    dict(purpose="ECONOMICALLY_ADMITTED")])
def test_unapproved_or_unsafe_policy_not_defaulted(change):
    with pytest.raises(ValueError):policy(**change)


def halted_case(market,end=6):
    overrides={("SH600000",offset,field):math.nan for offset in range(2,end+1)
               for field in ("open","high","low","close","vwap")}
    overrides.update({("SH600000",offset,field):value for offset in range(2,end+1)
                      for field,value in (("buy_block",1),("sell_block",1),("capacity",0))})
    return market(overrides)


def run(case,holding_policy=None,end=12,control_change=None):
    days=case.sessions[:end+1]
    index=pd.MultiIndex.from_product([pd.to_datetime(days),case.codes],names=["datetime","instrument"])
    controls=pd.DataFrame(dict(candidate=True,list_state="LISTED",tradestatus="1"),index=index)
    for offset in range(2,min(7,end+1)):
        controls.loc[(case.days[offset],case.codes[0]),"tradestatus"]="0"
    if control_change:
        for key,value in control_change.items():controls.loc[(case.days[2],case.codes[0]),key]=value
    return run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
        execution_sessions=case.sessions[1:end+1],instruments=case.codes,quotes=case.quotes,scores=case.scores,
        eligibility=case.eligibility,themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint()),output=case.root/"native-output",
        holding_policy=holding_policy or policy(),valuation_controls=controls)


def test_confirmed_halt_retains_native_mark_blocks_buys_and_keeps_slot(market):
    case=halted_case(market)
    quotes_before=case.quotes.copy(deep=True)
    result=run(case)
    root=case.root/"native-output"
    assert result["state"]=="COMPLETE_SOFTWARE_VALIDATION_ONLY"
    assert result["schema_version"]=="qtrade.personal-native-holding-validation.v1"
    assert result["valuation_diagnostics"]["stale_sessions"]==5
    assert result["valuation_diagnostics"]["max_stale_age_sessions"]==5
    risk=json.loads((root/"risk.json").read_text())["observations"]
    assert all(row["stop_new"] for row in risk[1:])  # Fresh quotes alone never authorize recovery.
    positions=json.loads((root/"positions.json").read_text())["positions"]
    assert all(case.codes[0] in p["holdings"] for p in positions[:6])
    orders=json.loads((root/"execution-orders.json").read_text())["orders"]
    assert not any(o["direction"]==1 and o["session"]>case.sessions[1] for o in orders)
    assert not any(o["instrument"]==case.codes[0] and o["raw_shares"] and
                   case.sessions[2]<=o["session"]<=case.sessions[6] for o in orders)
    assert result["personal_economic_admission"] is False
    pd.testing.assert_frame_equal(case.quotes,quotes_before)


@pytest.mark.parametrize("change",[dict(tradestatus=None),dict(candidate=False,list_state="DELISTED")])
def test_unknown_status_or_delisting_never_uses_last_mark(market,change):
    case=halted_case(market)
    result=run(case,end=2,control_change=change)
    assert result["state"]=="REJECTED" and result["accepted_nav"] is None
    assert not (case.root/"native-output/summary.json").exists()


@pytest.mark.parametrize("limits",[dict(maximum_stale_sessions=2),dict(maximum_stale_nav_fraction="0.05")])
def test_stale_age_or_exposure_limit_rejects_without_accepted_nav(market,limits):
    case=halted_case(market)
    result=run(case,holding_policy=policy(**limits),end=5)
    assert result["state"]=="REJECTED" and result["accepted_nav"] is result["metrics"] is None
    audit=json.loads((case.root/"native-output/valuation-audit.json").read_text())
    assert audit["limit_breaches"][0]["accepted_nav"] is None
    assert audit["observed_price_series_filled"] is False


def test_native_valuation_pin_is_verified_before_execution(market):
    case=halted_case(market)
    with pytest.raises(ValueError,match="NATIVE_SOURCE_CHANGED"):
        run(case,holding_policy=policy(native_valuation_source_sha256="0"*64),end=2)


def test_finite_quote_does_not_override_delisting_or_confirmed_halt(market):
    case = market()
    result = run(case,end=2,control_change={"candidate":False,"list_state":"DELISTED"})
    assert result["state"] == "REJECTED" and result["accepted_nav"] is None


def test_suspended_bar_cannot_be_claimed_as_fresh_observation(market):
    case = market()  # Finite quotes at session2, but control declares a halt.
    result = run(case,end=2)
    assert result["state"] == "REJECTED" and result["accepted_nav"] is None
    assert result["context"]["reason"] == "FINITE_QUOTE_DURING_CONFIRMED_HALT"


def test_c0_unknown_members_share_one_conservative_theme_budget(market):
    case = market()
    result = run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,
        execution_sessions=case.sessions[1:2],instruments=case.codes,quotes=case.quotes,scores=case.scores,
        eligibility=case.eligibility,themes={},contract=software_contract(native_source_sha256=native_source_fingerprint(),
            risk=risk_scenario(gross_equity_cap="0.50",single_stock_cap="0.20",correlated_theme_cap="0.30")),
        output=case.root/"native-output",theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED")
    positions = json.loads((case.root/"native-output/positions.json").read_text())["positions"]
    assert positions[0]["market_value"] <= 9000 and len(positions[0]["holdings"]) <= 5
    assert result["actual_industry_membership_known"] is False and result["personal_economic_admission"] is False
