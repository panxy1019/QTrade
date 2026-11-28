"""Original-RAW currency boundaries through the real native daily pipeline."""
import json
from dataclasses import asdict
from decimal import Decimal

import pytest

from test_personal_contract import risk_scenario, software_contract
from test_personal_native_execution import market as market, native as native, start
from test_personal_source_controls import fixed_source, inputs

from qtrade.research.personal.exchange import FifoLedger, build_exchange_class, native_source_fingerprint, personal_order
from qtrade.research.personal.portfolio import run_personal_portfolio
from qtrade.research.personal.raw_price_precision import OriginalRawPriceView, source_raw_price_shard
from qtrade.research.personal.risk import RiskState


def price_inputs(market, tmp_path, price):
    case = market()
    for field in ['$open', '$high', '$low', '$close', '$vwap']:
        case.quotes.loc[case.codes[0], field] = price
    proposal, scope, _ = fixed_source(case, tmp_path, change=False)
    controls, quotes, eligibility = inputs(case, proposal, scope)
    return case, controls, quotes, eligibility


@pytest.mark.parametrize('price,budget,expected_raw,expected_value,expected_fee', [
    (0.06, 1505.01, 24900, 1494.0, 5.01),
    (0.06, 1505.02, 25000, 1500.0, 5.02),
    (0.58, 14507.39, 24900, 14442.0, 7.36),
    (0.58, 14507.40, 25000, 14500.0, 7.40),
])
def test_source_raw_actual_fee_cash_boundary_uses_original_notional(
        tmp_path, market, native, price, budget, expected_raw, expected_value, expected_fee):
    from qlib.backtest.position import Position
    from qtrade.research.factor_strategy_backtest import QUOTE_FIELDS

    case, controls, quotes, _ = price_inputs(market, tmp_path, price)
    view = OriginalRawPriceView(controls, quotes, case.sessions)
    assert view.quotes().index.names == quotes.index.names == ['instrument', 'datetime']
    native.init(provider_uri=str(case.provider), region='cn', kernels=1,
                expression_cache=None, dataset_cache=None)
    contract = software_contract(native_source_sha256=native_source_fingerprint())
    exchange = build_exchange_class(contract)(ledger=FifoLedger(case.sessions),
        risk_state=RiskState(contract.risk, contract.initial_cash_cny), raw_price_view=view,
        start_time=case.sessions[0], end_time=case.sessions[-1], codes=case.codes,
        subscribe_fields=QUOTE_FIELDS, freq='day', deal_price='open', trade_unit=100,
        limit_threshold=('$buy_block', '$sell_block'), volume_threshold=('cum', '$capacity'),
        open_cost=0.0, close_cost=0.0, min_cost=0.0, impact_cost=0.0)
    position = Position(cash=budget)
    start(exchange, case, position, 1)
    order = personal_order(order_id='source-cash-boundary', code=case.codes[0], raw_shares=25000,
        prior_factor=1.0, direction=1, start=case.days[1], end=case.days[1],
        cash_budget=budget, max_raw_buy_price=100)
    value, fee, actual_price = exchange.deal_order(order, position=position)
    assert exchange.events[-1]['raw_shares'] == expected_raw
    assert (value, fee, actual_price) == (expected_value, expected_fee, price)
    assert Decimal(str(value)) == Decimal(str(price))*expected_raw
    assert position.get_cash() == pytest.approx(budget-expected_value-expected_fee, abs=1e-9)
    assert position.get_cash() >= 0
    view.verify_unchanged(view.quotes())


def test_noncent_original_rejects_before_output_instead_of_being_rounded(tmp_path, market):
    case, controls, quotes, eligibility = price_inputs(market, tmp_path, 3.351)
    output = case.root/'off-cent-rejected'
    with pytest.raises(ValueError, match='SOURCE_RAW_PRICE_NOT_CENT'):
        run_personal_portfolio(provider_root=case.provider, calendar=case.sessions,
            execution_sessions=case.sessions[8:16], instruments=case.codes, quotes=quotes,
            scores=case.scores, eligibility=eligibility, themes=case.themes,
            contract=software_contract(native_source_sha256=native_source_fingerprint()),
            output=output, source_controls=controls)
    assert not output.exists()


def test_neighbor_float32_quote_is_not_accepted_as_same_rounded_cent(tmp_path, market):
    import numpy as np

    case, controls, quotes, _ = price_inputs(market, tmp_path, 3.35)
    neighbor = float(np.nextafter(np.float32(3.35), np.float32(np.inf)))
    assert round(neighbor, 2) == 3.35
    quotes.loc[(case.codes[0], case.days[1]), '$open'] = neighbor
    with pytest.raises(ValueError, match='SOURCE_RAW_PRICE_BOUND_PROVIDER'):
        OriginalRawPriceView(controls, quotes, case.sessions)


def test_bound_price_restore_allows_weekend_daily_bar_but_rejects_second_session_and_wrong_native(tmp_path, market):
    import numpy as np
    import pandas as pd

    case, controls, quotes, _ = price_inputs(market, tmp_path, 3.35)
    view = OriginalRawPriceView(controls, quotes, case.sessions)
    friday, monday = case.days[3:5]
    assert friday.weekday() == 4 and monday.weekday() == 0
    native_price = quotes.loc[(case.codes[0], friday), '$close']
    assert view.restore(case.codes[0], friday, monday-pd.Timedelta(nanoseconds=1), '$close', native_price) == 3.35
    with pytest.raises(ValueError, match='SOURCE_RAW_PRICE_SINGLE_SESSION_FIELD'):
        view.restore(case.codes[0], friday, monday, '$close', native_price)
    with pytest.raises(ValueError, match='SOURCE_RAW_PRICE_NATIVE_PROJECTION_CONFLICT'):
        view.restore(case.codes[0], friday, friday, '$close', np.nextafter(native_price, np.inf))


@pytest.mark.parametrize('change', ['execution_copy', 'internal_price', 'original_pin'])
def test_sealed_original_price_view_detects_changed_values_or_source_pins(tmp_path, market, change):
    case, controls, quotes, _ = price_inputs(market, tmp_path, 3.35)
    view = OriginalRawPriceView(controls, quotes, case.sessions)
    execution = view.quotes()
    key = (case.codes[0], case.days[1])
    if change == 'execution_copy':
        execution.loc[key, '$close'] = 3.36
        assert view.quotes().loc[key, '$close'] == 3.35
    elif change == 'internal_price':
        view._quotes.loc[key, '$close'] = 3.36
    else:
        original = controls.root/'daily'/'sh.600000.parquet'
        original.write_bytes(original.read_bytes()+b'changed')
    with pytest.raises(ValueError):
        view.verify_unchanged(execution)


def test_original_missing_halt_prices_stay_missing_without_filling_or_rounding(tmp_path, market):
    import math

    case, controls, _, _ = price_inputs(market, tmp_path, 3.35)
    rows = controls.read_symbol(case.codes[0])
    rows[3].update(tradestatus='0', raw_valid=False,
                   **{field: None for field in ['open', 'high', 'low', 'close']})
    restored = source_raw_price_shard(rows, case.sessions, case.sessions[2:5])
    assert restored.loc[case.days[2], '$close'] == 3.35
    assert all(math.isnan(restored.loc[case.days[3], '$'+field]) for field in ['open', 'high', 'low', 'close'])
    assert restored.loc[case.days[3], '$buy_block'] == restored.loc[case.days[3], '$sell_block'] == 1


def test_original_price_division_tail_maps_to_executed_integer_raw_on_cash_record_date(tmp_path, market):
    from dataclasses import fields
    from qtrade.research.data_versions import file_hash
    from qtrade.research.personal.account_scope import flat_account_view
    from qtrade.research.personal.contract import PersonalContract
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from qtrade.research.personal.market_preparation import PURPOSE
    from qtrade.research.personal.market_task import MarketContract
    from test_personal_observed_sources import historical_actions, write_json

    case=market();code=case.codes[5]
    for offset,day in enumerate(case.days):
        for field in ['$open','$high','$low','$close','$vwap']:
            case.quotes.loc[(code,day),field]=9.8 if offset<11 else 8.8
    proposal,scope,_=fixed_source(case,tmp_path,change=False,lifecycle={'preclose':8.8})
    risk=risk_scenario(gross_equity_cap='0.40',single_stock_cap='0.20',correlated_theme_cap='0.30')
    proposal['economics']['risk']=asdict(risk)
    source,quotes,eligibility=inputs(case,proposal,scope)
    path,value=historical_actions(tmp_path,date='2023-12-29')
    value['events'][0].update(instrument=code,record_session=case.sessions[10],
        ex_session=case.sessions[11],credit_session=case.sessions[13])
    write_json(path,value);evidence=ActionEvidence(path.parent,file_hash(path),case.sessions)
    # The real failing edge bought on the record date itself; a later session's
    # existing action bridge already maps the carried position to integer RAW.
    sessions=case.sessions[10:18];actions=flat_account_view(evidence,case.sessions,sessions)
    base=software_contract(native_source_sha256=native_source_fingerprint(),risk=risk)
    contract=MarketContract(**{**{f.name:getattr(base,f.name) for f in fields(PersonalContract)},'purpose':PURPOSE})
    output=scope.runtime_root/'raw-share-record-boundary'
    result=run_personal_portfolio(provider_root=case.provider,calendar=case.sessions,execution_sessions=sessions,
        instruments=case.codes,quotes=quotes,scores=case.scores,eligibility=eligibility,themes=case.themes,
        contract=contract,output=output,source_controls=source,action_evidence=actions)
    assert result['state']=='COMPLETE_SOFTWARE_VALIDATION_ONLY'
    assert 1960.0/9.8==199.99999999999997
    accounting=json.loads((output/'accounting.json').read_text())
    assert accounting['total_cash_dividend_credits']=='160.00'
    mappings=json.loads((output/'raw-share-mapping.json').read_text())
    record=next(row for row in mappings['sessions'] if row['session']==case.sessions[10])
    assert record['native_holdings'][code]==199.99999999999997
    assert record['raw_holdings'][code]==record['fifo_raw_holdings'][code]==200
    assert mappings['native_position_amounts_modified'] is False


@pytest.mark.parametrize('native_quantity,registered_quantity',[(200.25,200),(200.0,201)])
def test_raw_snapshot_mapping_rejects_real_fraction_or_different_execution_fifo(
        tmp_path,market,native_quantity,registered_quantity):
    case,source,quotes,_=price_inputs(market,tmp_path,9.8)
    view=OriginalRawPriceView(source,quotes,case.sessions)
    native_holdings={case.codes[0]:native_quantity}
    with pytest.raises(ValueError):
        view.canonical_holdings(case.sessions[1],native_holdings,{case.codes[0]:registered_quantity})
    assert native_holdings=={case.codes[0]:native_quantity}
    assert view.share_mapping_receipt([])['sessions']==[]


def test_source_raw_335_fen_stamp_survives_native_float32_provider(tmp_path, market):
    case = market()
    code = case.codes[0]
    # Source prices are original decimal quotes. Only the retained native
    # provider is Float32; this fixture does not declare those projections RAW.
    source_prices = [2.85]*9 + [2.90, 3.00, 3.10, 3.20] + [3.35]*12
    for offset, value in enumerate(source_prices):
        for field in ['$open', '$high', '$low', '$close', '$vwap']:
            case.quotes.loc[(code, case.days[offset]), field] = value
    for offset, day in enumerate(case.days):
        for index, symbol in enumerate(case.codes):
            case.scores.loc[(day, symbol)] = float(20-index)
        if offset >= 12:
            case.scores.loc[(day, code)] = -50.0
            case.scores.loc[(day, case.codes[5])] = 50.0
    proposal, scope, _ = fixed_source(case, tmp_path, change=False)
    risk = risk_scenario(gross_equity_cap='0.50', single_stock_cap='0.20', correlated_theme_cap='0.30',
                         warning_drawdown='0.05', stop_new_drawdown='0.07', halt_drawdown='0.08')
    proposal['economics']['risk'] = asdict(risk)
    controls, quotes, eligibility = inputs(case, proposal, scope)
    original = controls.read_symbol(code)
    assert original[13]['open'] == 3.35
    assert quotes.loc[(code, case.days[13]), '$open'] == 3.3499999046325684
    output = case.root/'source-price-boundary'
    result = run_personal_portfolio(provider_root=case.provider, calendar=case.sessions,
        execution_sessions=case.sessions[8:16], instruments=case.codes, quotes=quotes,
        scores=case.scores, eligibility=eligibility, themes=case.themes,
        contract=software_contract(native_source_sha256=native_source_fingerprint(), risk=risk),
        output=output, source_controls=controls)
    assert result['state'] == 'COMPLETE_SOFTWARE_VALIDATION_ONLY'
    orders = json.loads((output/'execution-orders.json').read_text())['orders']
    sell = next(row for row in orders if row['instrument'] == code and row['direction'] == 0 and row['raw_shares'])
    assert sell['raw_shares'] == 1000
    assert sell['fee_components']['stamp'] == '1.68'
    assert sell['trade_value'] == 3350.0 and sell['price'] == 3.35 and sell['fee'] == 6.71
    assert json.loads((output/'accounting.json').read_text())['cash_shares_nav_cost_turnover_reconciled'] is True
