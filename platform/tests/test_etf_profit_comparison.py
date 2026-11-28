from __future__ import annotations

import copy
import json
import math
from datetime import date, timedelta
from decimal import Decimal as D
from pathlib import Path

import pandas as pd
import pytest

from qtrade.research import etf_profit_comparison as etf


def fixture_rows(count=90):
    start = date(2026, 1, 1)
    rows = []
    for index in range(count):
        price = 10 + index * 0.03 + math.sin(index) * 0.02
        rows.append({'date': str(start + timedelta(days=index)), 'instrument': 'sh.510300',
            'open': price, 'close': price, 'high': price, 'low': price,
            'hfq_open': price * 2, 'hfq_close': price * 2,
            'hfq_high': price * 2, 'hfq_low': price * 2, 'raw_valid': True,
            'adjustment_valid': True, 'buy_eligible': True, 'sell_eligible': True,
            'volume': 100000000.0, 'amount': 100000000.0 * price})
    return rows


def replay(rows, policy='trend60_vol20', slippage=0, initial_cash=D('1000000')):
    calendar = [r['date'] for r in rows]
    quotes = {day: {'$buy_block': 0.0, '$sell_block': 0.0} for day in calendar}
    return etf.replay(rows, quotes, calendar, [calendar[59], calendar[-2]], policy, slippage,
                      initial_cash=initial_cash)


def test_signal_matches_full_prior_sample_and_strict_mean():
    rows = fixture_rows()
    observed = etf.signal_target(rows[:60])
    assert observed['target_weight'] == 0.8
    assert observed['signal_session'] == rows[59]['date']
    flat = [{**r, 'hfq_close': 10.0} for r in rows]
    assert etf.signal_target(flat[:60])['reason'] == 'ZERO_VOLATILITY_TO_CASH'
    falling = [{**r, 'hfq_close': 100 - i} for i, r in enumerate(rows[:60])]
    assert etf.signal_target(falling)['reason'] == 'CLOSE_AT_OR_BELOW_MEAN_TO_CASH'


def test_missing_signal_and_insufficient_warmup_mean_cash():
    rows = fixture_rows()
    assert etf.signal_target(rows[:59])['target_weight'] == 0
    rows[42]['adjustment_valid'] = False
    assert etf.signal_target(rows[:60])['reason'] == 'MISSING_SIGNAL_INPUT'


def test_volatility_uses_twenty_simple_returns_and_ddof_one():
    rows = fixture_rows()
    for i, row in enumerate(rows):
        row['hfq_close'] = 10 + i * 0.05 + (i % 2) * 1.5
    target = etf.signal_target(rows[:60])
    closes = [r['hfq_close'] for r in rows[39:60]]
    returns = pd.Series([b / a - 1 for a, b in zip(closes[:-1], closes[1:], strict=True)])
    expected = returns.std(ddof=1) * math.sqrt(252)
    assert target['annualized_vol20'] == pytest.approx(expected)
    assert target['target_weight'] == pytest.approx(min(0.8, 0.1 / expected))


def test_execution_today_close_and_future_rows_do_not_change_first_target():
    rows = fixture_rows()
    before = replay(rows)
    changed = copy.deepcopy(rows)
    changed[60]['hfq_close'] *= 2
    changed[60]['close'] *= 2
    after = replay(changed)
    assert before['decisions'][0] == after['decisions'][0]
    assert before['orders'][0] == after['orders'][0]
    assert before['first_signal_session'] == rows[59]['date']
    assert before['first_execution_session'] == rows[60]['date']
    tail_changed = copy.deepcopy(rows)
    for row in tail_changed[70:]:
        row['hfq_close'] *= 4
        row['close'] *= 4
    assert replay(tail_changed)['days'][:10] == before['days'][:10]


def test_lots_fee_cash_nav_reconstruct_and_audit_detects_tampering():
    result = replay(fixture_rows())
    assert result['accounting_audit']['state'] == 'RECONCILED'
    assert all(o['raw_equivalent_shares'] % 100 == 0 for o in result['orders'])
    assert all(D(o['stamp_tax_cny']) == 0 for o in result['orders'])
    corrupted = copy.deepcopy(result)
    corrupted['days'][0]['cash_cny'] = '0'
    with pytest.raises(ValueError, match='RECONCILIATION'):
        etf.audit_replay(corrupted)


def test_initial80_one_attempt_then_hold_and_minimum_fee():
    rows = fixture_rows()
    result = replay(rows, 'initial80_buy_hold', initial_cash=D('2000'))
    assert len(result['orders']) == 1
    assert result['orders'][0]['raw_equivalent_shares'] == 100
    assert result['orders'][0]['fee_cny'] == '5.00'
    assert len({row['synthetic_units'] for row in result['days']}) == 1
    calendar = [r['date'] for r in rows]
    quotes = {day: {'$buy_block': 0.0, '$sell_block': 0.0} for day in calendar}
    quotes[calendar[60]]['$buy_block'] = 1
    blocked = etf.replay(rows, quotes, calendar, [calendar[59], calendar[-2]],
                         'initial80_buy_hold', 0)
    assert blocked['orders'] == []
    assert blocked['decisions'][0]['order_status'] == 'DIRECTION_BLOCKED'


def test_below_one_lot_stays_actual_cash():
    result = replay(fixture_rows(), 'initial80_buy_hold', initial_cash=D('100'))
    assert result['orders'] == []
    assert result['metrics']['terminal_nav_cny'] == '100.00'


def test_slippage_is_adverse_both_sides_and_no_etf_stamp_tax():
    rows = fixture_rows()
    # Next day's signal flips to cash after one marked purchase.
    rows[60]['hfq_close'] = 1.0
    rows[60]['close'] = 0.5
    result = replay(rows, slippage=10)
    buy, sell = result['orders'][:2]
    assert buy['side'] == 'BUY' and sell['side'] == 'SELL'
    assert D(buy['raw_fill_equivalent']) == D(buy['raw_open_reference']) * D('1.001')
    assert D(sell['raw_fill_equivalent']) == D(sell['raw_open_reference']) * D('0.999')
    assert D(sell['fee_cny']) >= 5 and sell['stamp_tax_cny'] == '0.00'


def test_previous_volume_capacity_and_missing_marks_reject_whole_metrics():
    rows = fixture_rows()
    rows[59]['volume'] = 10000
    result = replay(rows)
    assert result['orders'][0]['raw_equivalent_shares'] == 100
    rows[61]['adjustment_valid'] = False
    rejected = replay(rows)
    assert rejected['state'] == 'REJECTED' and rejected['metrics'] is None
    assert rejected['rejection_session'] == rows[61]['date']
    assert len(rejected['days']) == 1


def test_hfq_actions_never_invent_cash_dividend():
    rows = fixture_rows()
    for row in rows[65:]:
        row['hfq_open'] *= 1.1
        row['hfq_close'] *= 1.1
    result = replay(rows, 'initial80_buy_hold')
    assert result['corporate_action_cash_cny'] is None
    assert result['corporate_action_complete_census'] is False
    assert result['raw_tradable_accounting_certified'] is False
    assert len({r['cash_cny'] for r in result['days']}) == 1
    assert len({r['synthetic_units'] for r in result['days']}) == 1


def test_cash_control_zero_interest_and_live_plan_guard():
    result = replay(fixture_rows(), 'cash', 10)
    assert result['metrics']['total_return_net'] == 0
    assert result['metrics']['total_fees_cny'] == '0'
    plan = json.loads((Path(__file__).parents[1] / 'plans/P08_ETF_COMPARISON_20261116.json')
                      .read_bytes())
    with pytest.raises(ValueError, match='PLAN_NOT_FROZEN'):
        etf.validate_plan(plan)


def test_full_runner_27_slots_and_create_only_output(tmp_path):
    source = tmp_path / 'data'
    source.mkdir()
    calendar = pd.bdate_range('2024-01-01', '2026-11-06').strftime('%Y-%m-%d').tolist()
    rows = fixture_rows(len(calendar))
    for row, day in zip(rows, calendar, strict=True):
        row['date'] = day
    (source / 'benchmark').mkdir()
    pd.DataFrame(rows).to_parquet(source / 'benchmark/sh.510300.parquet', index=False)
    etf.write_once(source / 'contract.json', {'sessions': calendar})
    etf.write_once(source / 'quality-acceptance.json',
                   {'state': 'PASSED', 'formal_experiments_allowed': True})
    for name in ('raw', 'hfq'):
        etf.write_once(source / f'raw/sh.510300/{name}.json', {})
    repo = Path(__file__).parents[1]
    plan = json.loads((repo / 'plans/P08_ETF_COMPARISON_20261116.json').read_bytes())
    plan.update(status='FROZEN_FOR_EXECUTION', dataset_root=str(source),
                output_root=str(tmp_path / 'results'), source_root=str(repo),
                implementation_sha256={'src/qtrade/research/etf_profit_comparison.py':
                    etf.file_hash(Path(etf.__file__))})
    plan['source_sha256'] = {name: etf.file_hash(source / name) for name in plan['source_sha256']}
    for window in plan['windows']:
        schedule = etf.execution_schedule(calendar, window['bounds'])
        window.update(expected_sessions=len(schedule),
                      first_execution_session=schedule[0]['execution_session'],
                      last_execution_session=schedule[-1]['execution_session'])
    path = tmp_path / 'plan.json'
    etf.write_once(path, plan)
    result = etf.run_comparison(path)
    assert result['total_replay_slots'] == 27 and result['FIT'] == 0
    assert len(list((tmp_path / 'results/cases').glob('*.json'))) == 27
    assert all(c['state'] == 'COMPLETE_RESEARCH_ONLY' for c in result['cases'])
    assert all(c['corporate_action_cash_cny'] is None for c in result['cases'])
    with pytest.raises(ValueError, match='NEW_DISJOINT_OUTPUT'):
        etf.run_comparison(path)
