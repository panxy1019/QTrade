"""Bounded SH510300 HFQ economic replay with explicit synthetic-unit accounting.

Reuse audit is recorded in docs/P08_ETF_COMPARISON_IMPLEMENTATION_20261116.md.
This research ledger reuses FeeSchedule, the accepted benchmark loader and the
existing quote-eligibility normalizer. Corporate-action cash is unobserved.
"""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from qtrade.domain.models import Side
from qtrade.execution import FeeSchedule
from qtrade.research.combinatorial_data import normalize_quotes
from qtrade.research.combinatorial_native import execution_schedule
from qtrade.research.data_versions import file_hash
from qtrade.research.dynamic_pool import load_benchmark

D = Decimal
CENT = D('0.01')
INITIAL_CASH = D('1000000')
POLICIES = ('trend60_vol20', 'initial80_buy_hold', 'cash')
FEES = FeeSchedule('p08-etf-8bp-min5-no-stock-tax-v1', D('0.0008'), D(0), D(5))
LIMITATIONS = [
    'VENDOR_HFQ_ECONOMIC_REPLAY_WITH_SYNTHETIC_UNITS',
    'CORPORATE_ACTION_CASH_AND_FULL_EVENT_CENSUS_UNAVAILABLE',
    'HFQ_ADJUSTMENT_METHODOLOGY_NOT_INDEPENDENTLY_CERTIFIED',
    'HISTORICAL_AVAILABLE_AT_AND_PIT_NOT_CERTIFIED',
    'DAILY_OPEN_FILL_WITH_FIXED_SLIPPAGE_AND_PREVIOUS_VOLUME_CAPACITY_PROXY',
    'RAW_EQUIVALENT_LOTS_DO_NOT_CERTIFY_RAW_CASH_DIVIDEND_ACCOUNTING',
    'DEVELOPMENT_HISTORY_ALREADY_OBSERVED_NO_INDEPENDENT_PROSPECTIVE_TEST',
]


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError('ETF_COMPARISON_' + code)


def write_once(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def positive(value: Any) -> bool:
    return value is not None and math.isfinite(float(value)) and float(value) > 0


def cash_round(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def lot_floor(shares: Decimal) -> int:
    # Ratios of original decimal source values may differ at 1e-20 precision.
    # This epsilon is below one millionth of a share, never one full lot.
    return max(0, int(((shares + D('0.0000001')) / 100).to_integral_value(
        rounding=ROUND_FLOOR)) * 100)


def signal_target(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Only the last 60 observed closes through the previous session are used."""
    window = rows[-60:]
    result: dict[str, Any] = {'target_weight': 0.0, 'reason': 'MISSING_SIGNAL_INPUT',
        'signal_session': rows[-1]['date'] if rows else None,
        'mean60': None, 'annualized_vol20': None, 'last_close': None}
    if len(window) != 60 or any(not r.get('adjustment_valid')
            or not positive(r.get('hfq_close')) for r in window):
        return result
    closes = [float(r['hfq_close']) for r in window]
    returns = [b / a - 1 for a, b in zip(closes[-21:-1], closes[-20:], strict=True)]
    volatility = stdev(returns) * math.sqrt(252)
    result.update(mean60=mean(closes), annualized_vol20=volatility, last_close=closes[-1])
    if volatility <= 1e-12:
        result['reason'] = 'ZERO_VOLATILITY_TO_CASH'
    elif closes[-1] <= result['mean60']:
        result['reason'] = 'CLOSE_AT_OR_BELOW_MEAN_TO_CASH'
    else:
        result.update(target_weight=min(0.8, 0.10 / volatility), reason='TREND_RISK_TARGET')
    return result


def _metrics(days: list[dict[str, Any]], initial_cash: Decimal) -> dict[str, Any]:
    previous, peak, drawdown = float(initial_cash), float(initial_cash), 0.0
    returns = []
    for row in days:
        nav = float(row['nav_cny'])
        returns.append(nav / previous - 1)
        peak = max(peak, nav)
        drawdown = min(drawdown, nav / peak - 1)
        previous = nav
    fees = sum(D(row['fee_cny']) for row in days)
    slippage = sum(D(row['slippage_cost_cny']) for row in days)
    terminal = D(days[-1]['nav_cny'])
    sigma = stdev(returns) if len(returns) > 1 else 0.0
    return {'total_return_net': float(terminal / initial_cash - 1),
        'max_drawdown': drawdown, 'total_fees_cny': str(fees),
        'slippage_cost_cny': str(slippage), 'terminal_nav_cny': str(terminal),
        'annualized_daily_volatility': sigma * math.sqrt(252),
        'annualized_sharpe_zero_rate': mean(returns) / sigma * math.sqrt(252) if sigma else None,
        'gross_same_fills_additive_cost_return': float((terminal + fees + slippage)
                                                     / initial_cash - 1),
        'turnover_notional_cny': str(sum(D(r['trade_value_cny']) for r in days)),
        'mean_close_exposure': mean(float(r['exposure']) for r in days)}


def replay(rows: list[dict[str, Any]], quotes: dict[str, dict[str, Any]],
           calendar: list[str], bounds: list[str], policy: str, slippage_bps: int,
           *, initial_cash: Decimal = INITIAL_CASH) -> dict[str, Any]:
    """One fresh account, previous-close target and actual next-open sizing.

    Synthetic units stay constant between fills. Source HFQ/raw ratios map each
    fill to 100-share-equivalent increments. Their drift is never booked as cash.
    """
    require(policy in POLICIES and slippage_bps in (0, 5, 10), 'POLICY_OR_SLIPPAGE')
    require(calendar == sorted(set(calendar)) and [r['date'] for r in rows] == calendar,
            'FULL_CALENDAR_GRID')
    require(initial_cash.is_finite() and initial_cash > 0, 'INITIAL_CASH')
    schedule = execution_schedule(calendar, bounds)
    require(bool(schedule), 'EMPTY_EXECUTION_WINDOW')
    anchor = next((D(str(r['hfq_close'])) for r in rows if r.get('adjustment_valid')
                   and positive(r.get('hfq_close'))), None)
    require(anchor is not None, 'HFQ_ANCHOR')
    offsets = {day: index for index, day in enumerate(calendar)}
    cash, units = initial_cash, D(0)
    days: list[dict[str, Any]] = []
    decisions, orders = [], []
    bought_hold = False
    base: dict[str, Any] = {'policy': policy, 'slippage_bps': slippage_bps,
        'signal_bounds': bounds, 'first_signal_session': schedule[0]['session'],
        'last_signal_session': schedule[-1]['session'],
        'first_execution_session': schedule[0]['execution_session'],
        'last_execution_session': schedule[-1]['execution_session'],
        'initial_cash_cny': str(initial_cash), 'price_basis': 'ANCHORED_VENDOR_HFQ',
        'position_units': 'SYNTHETIC_HFQ_UNITS', 'corporate_action_cash_cny': None,
        'corporate_action_complete_census': False, 'raw_tradable_accounting_certified': False,
        'FIT': 0, 'live_trading_enabled': False, 'limitations': LIMITATIONS}
    for step in schedule:
        day, signal_day = step['execution_session'], step['session']
        index = offsets[day]
        current, previous = rows[index], rows[index - 1]
        target = signal_target(rows[:index]) if policy == 'trend60_vol20' else {
            'target_weight': 0.8 if policy == 'initial80_buy_hold' else 0.0,
            'reason': 'INITIAL80_THEN_NO_REBALANCE' if policy == 'initial80_buy_hold'
                      else 'ZERO_INTEREST_CASH', 'signal_session': signal_day}
        decision = {'execution_session': day, **target}
        decisions.append(decision)
        quote = quotes[day]
        needed = policy != 'cash'
        if needed and (not current.get('raw_valid') or not current.get('adjustment_valid')
                       or not all(positive(current.get(k)) for k in (
                           'open', 'close', 'hfq_open', 'hfq_close'))):
            return {**base, 'state': 'REJECTED', 'reason': 'EXECUTION_OR_MARK_INPUT_MISSING',
                'rejection_session': day, 'metrics': None, 'days': days,
                'decisions': decisions, 'orders': orders}
        opening_cash, opening_units = cash, units
        fee, traded, slip_cost = D(0), D(0), D(0)
        synthetic_open = D(str(current['hfq_open'])) / anchor if needed else D(1)
        synthetic_close = D(str(current['hfq_close'])) / anchor if needed else D(1)
        raw_open = D(str(current['open'])) if needed else D(1)
        factor = synthetic_open / raw_open
        nav_open = cash + units * synthetic_open
        desired = D(str(target['target_weight'])) * nav_open / synthetic_open
        delta = desired - units
        rebalance = policy == 'trend60_vol20' or policy == 'initial80_buy_hold' and not bought_hold
        intent_lots = lot_floor(abs(delta) * factor) if rebalance else 0
        side = Side.BUY if delta > 0 else Side.SELL
        decision.update(target_raw_equivalent_shares=intent_lots,
            sizing_information='EXECUTION_OPEN_FOR_SIZING_ONLY_PREVIOUS_CLOSE_TARGET',
            order_status='NO_ORDER' if not intent_lots else 'PENDING')
        if intent_lots:
            capacity = lot_floor(D(str(previous['volume'])) * D('0.01'))
            raw_shares = min(intent_lots, capacity)
            blocked = quote['$buy_block' if side is Side.BUY else '$sell_block'] != 0
            if blocked:
                raw_shares = 0
                decision['order_status'] = 'DIRECTION_BLOCKED'
            slip = D(slippage_bps) / 10000
            raw_fill = raw_open * (1 + slip if side is Side.BUY else 1 - slip)
            if side is Side.BUY:
                # Reserve both a minimum fee and proportional fee conservatively.
                affordable = lot_floor(max(D(0), cash - FEES.minimum_commission)
                                       / (raw_fill * (1 + FEES.commission_rate)))
                raw_shares = min(raw_shares, affordable)
            if raw_shares:
                change = D(raw_shares) / factor
                if side is Side.SELL:
                    change = min(units, change)
                traded = cash_round(raw_fill * raw_shares)
                fee = FEES.calculate(side, raw_fill, raw_shares)
                slip_cost = cash_round(raw_open * raw_shares * slip)
                if side is Side.BUY:
                    cash -= traded + fee
                    units += change
                else:
                    cash += traded - fee
                    units -= change
                require(cash >= 0 and units >= 0, 'NEGATIVE_ACCOUNT_STATE')
                decision['order_status'] = 'FILLED' if raw_shares == intent_lots else 'PARTIAL'
                orders.append({'session': day, 'signal_session': signal_day, 'side': side.value,
                    'raw_equivalent_shares': raw_shares, 'synthetic_units': str(change),
                    'synthetic_units_per_raw_share': str(1 / factor),
                    'raw_open_reference': str(raw_open), 'raw_fill_equivalent': str(raw_fill),
                    'trade_value_cny': str(traded), 'fee_cny': str(fee),
                    'stamp_tax_cny': '0.00', 'slippage_cost_cny': str(slip_cost)})
            elif not blocked:
                decision['order_status'] = 'CAPACITY_OR_CASH_BELOW_ONE_LOT'
        if policy == 'initial80_buy_hold':
            bought_hold = True
        marked = units * synthetic_close
        nav = cash_round(cash + marked)
        require(nav > 0, 'NONPOSITIVE_NAV')
        days.append({'session': day, 'signal_session': signal_day,
            'opening_cash_cny': str(opening_cash), 'opening_units': str(opening_units),
            'cash_cny': str(cash), 'synthetic_units': str(units),
            'synthetic_close': str(synthetic_close), 'holding_value_cny': str(cash_round(marked)),
            'nav_cny': str(nav), 'fee_cny': str(fee), 'trade_value_cny': str(traded),
            'slippage_cost_cny': str(slip_cost), 'exposure': float(marked / nav),
            'raw_equivalent_shares_at_close': str(units * synthetic_close
                / D(str(current['close']))) if needed else '0',
            'untraded_raw_equivalent_remainder': str(abs(delta) * factor % 100)
                if rebalance else None})
    result = {**base, 'state': 'COMPLETE_RESEARCH_ONLY', 'metrics': _metrics(days, initial_cash),
        'sessions': len(days), 'days': days, 'decisions': decisions, 'orders': orders}
    result['accounting_audit'] = audit_replay(result)
    return result


def audit_replay(result: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct the journal independently from initial cash and signed fills."""
    cash, units = D(result['initial_cash_cny']), D(0)
    by_day = {r['session']: r for r in result['orders']}
    require(len(by_day) == len(result['orders']), 'AT_MOST_ONE_ORDER_PER_DAY')
    for row in result['days']:
        require(D(row['opening_cash_cny']) == cash and D(row['opening_units']) == units,
                'OPENING_ACCOUNT_RECONCILIATION')
        order = by_day.get(row['session'])
        require(D(row['fee_cny']) == (D(order['fee_cny']) if order else 0)
                and D(row['trade_value_cny']) == (D(order['trade_value_cny']) if order else 0),
                'DAILY_FILL_RECONCILIATION')
        if order:
            side = Side(order['side'])
            quantity = order['raw_equivalent_shares']
            require(type(quantity) is int and quantity > 0 and quantity % 100 == 0,
                    'RAW_EQUIVALENT_LOTS')
            fill = D(order['raw_fill_equivalent'])
            value, fee = cash_round(fill * quantity), FEES.calculate(side, fill, quantity)
            require(D(order['trade_value_cny']) == value and D(order['fee_cny']) == fee
                    and D(order['stamp_tax_cny']) == 0, 'FILL_VALUE_FEE_RECONCILIATION')
            change = D(order['synthetic_units'])
            cash += -value - fee if side is Side.BUY else value - fee
            units += change if side is Side.BUY else -change
        require(cash >= 0 and units >= 0 and D(row['cash_cny']) == cash
                and D(row['synthetic_units']) == units, 'CLOSING_ACCOUNT_RECONCILIATION')
        require(D(row['nav_cny']) == cash_round(cash + units * D(row['synthetic_close'])),
                'NAV_RECONCILIATION')
    return {'state': 'RECONCILED', 'days_checked': len(result['days']),
            'fills_checked': len(result['orders']), 'corporate_action_cash_certified': False}


def validate_plan(plan: dict[str, Any]) -> None:
    require(plan['schema_version'] == 'qtrade.p08-etf-comparison.v1', 'PLAN_SCHEMA')
    require(plan['status'] == 'FROZEN_FOR_EXECUTION', 'PLAN_NOT_FROZEN')
    require(set(plan['source_sha256']) == {'contract.json', 'quality-acceptance.json',
        'benchmark/sh.510300.parquet', 'raw/sh.510300/raw.json', 'raw/sh.510300/hfq.json'}
        and 'src/qtrade/research/etf_profit_comparison.py' in plan['implementation_sha256'],
        'REQUIRED_SOURCE_AND_IMPLEMENTATION_PINS')
    require(plan['live_trading_enabled'] is False and plan['broker_orders_enabled'] is False,
            'LIVE_DISABLED')
    require(plan['maximum_new_fit_runs'] == 0 and plan['policies'] == list(POLICIES)
            and plan['slippage_bps'] == [0, 5, 10] and plan['total_replay_slots'] == 27,
            'DECLARED_BUDGET')
    require(plan['initial_cash_cny'] == '1000000.00'
            and plan['costs'] == {'commission_bps_each_side': 8, 'minimum_commission_cny': 5,
                                  'etf_sell_stamp_tax_bps': 0}, 'CAPITAL_OR_COSTS')
    require([r['bounds'] for r in plan['windows']] == [
        ['2024-07-01', '2024-12-31'], ['2025-07-01', '2025-12-31'],
        ['2026-05-01', '2026-10-31']], 'FIXED_WINDOWS')
    require(len({r['id'] for r in plan['windows']}) == 3, 'WINDOW_IDENTITIES')


def run_comparison(plan_path: Path) -> dict[str, Any]:
    require(os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() == 'false', 'ENV_LIVE')
    plan = json.loads(plan_path.read_bytes())
    validate_plan(plan)
    source, output = Path(plan['dataset_root']), Path(plan['output_root'])
    require(not output.exists() and not output.resolve().is_relative_to(source.resolve())
            and not source.resolve().is_relative_to(output.resolve()), 'NEW_DISJOINT_OUTPUT')
    for name, expected in plan['source_sha256'].items():
        require(file_hash(source / name) == expected, 'SOURCE_PIN_' + name)
    for name, expected in plan['implementation_sha256'].items():
        require(file_hash(Path(plan['source_root']) / name) == expected, 'IMPLEMENTATION_PIN')
    contract = json.loads((source / 'contract.json').read_bytes())
    acceptance = json.loads((source / 'quality-acceptance.json').read_bytes())
    require(acceptance['state'] == 'PASSED' and acceptance['formal_experiments_allowed'] is True,
            'ACCEPTED_SOURCE')
    rows_frame = load_benchmark(source)
    calendar = contract['sessions']
    require(rows_frame['date'].tolist() == calendar
            and set(rows_frame['instrument']) == {'sh.510300'}, 'SOURCE_BENCHMARK_GRID')
    normalized = normalize_quotes(rows_frame, calendar)
    quotes = {str(day.date()): dict(row) for day, row in normalized.iterrows()}
    rows = rows_frame.to_dict('records')
    output.mkdir(parents=True)
    write_once(output / 'frozen-plan.json', plan)
    write_once(output / 'started.json', {'started_at': datetime.now(UTC).isoformat(),
        'plan_sha256': file_hash(plan_path), 'FIT': 0, 'live_trading_enabled': False})
    cases = []
    for window in plan['windows']:
        schedule = execution_schedule(calendar, window['bounds'])
        require(schedule[0]['execution_session'] == window['first_execution_session']
                and schedule[-1]['execution_session'] == window['last_execution_session'],
                'FROZEN_EXECUTION_CLOCK')
        execution_days = {r['execution_session'] for r in schedule}
        selected = [r for r in rows if r['date'] in execution_days]
        require(len(selected) == window['expected_sessions'], 'WINDOW_COVERAGE')
        require(schedule[0]['execution_session'] == window['first_execution_session']
                and schedule[-1]['execution_session'] == window['last_execution_session'],
                'WINDOW_EXECUTION_CLOCK')
        factors = [float(r['hfq_close']) / float(r['close']) for r in selected
                   if r['raw_valid'] and r['adjustment_valid']]
        coverage = {'execution_sessions': len(selected),
            'raw_hfq_ratio_min': min(factors) if factors else None,
            'raw_hfq_ratio_max': max(factors) if factors else None,
            'raw_hfq_ratio_stable_within_1e_8': bool(factors)
                and max(factors) - min(factors) <= 1e-8,
            'corporate_action_complete_census': False}
        for slippage in plan['slippage_bps']:
            paired = {}
            for policy in POLICIES:
                identity = f"{window['id']}-{policy}-slip{slippage}"
                result = replay(rows, quotes, calendar, window['bounds'], policy, slippage,
                                initial_cash=D(plan['initial_cash_cny']))
                result.update(case_id=identity, window_id=window['id'], source_coverage=coverage)
                paired[policy] = result
            benchmark = paired['initial80_buy_hold']['metrics']
            for result in paired.values():
                metrics = result['metrics']
                result['net_excess_over_initial80'] = (metrics['total_return_net']
                    - benchmark['total_return_net']) if metrics and benchmark else None
                write_once(output / 'cases' / (result['case_id'] + '.json'), result)
                cases.append({k: v for k, v in result.items()
                              if k not in {'days', 'orders', 'decisions'}})
    for name, expected in plan['source_sha256'].items():
        require(file_hash(source / name) == expected, 'SOURCE_CHANGED_DURING_REPLAY')
    cost_reviews = []
    for slippage in plan['slippage_bps']:
        strategy_cases = [c for c in cases if c['policy'] == 'trend60_vol20'
                          and c['slippage_bps'] == slippage]
        passed = sum(c['metrics'] is not None and c['metrics']['total_return_net'] > 0
                     and c['net_excess_over_initial80'] is not None
                     and c['net_excess_over_initial80'] > 0 for c in strategy_cases)
        cost_reviews.append({'slippage_bps': slippage,
            'positive_net_and_net_excess_windows': passed,
            'supports_further_research': passed >= 2})
    summary = {'schema_version': 'qtrade.p08-etf-comparison-result.v1',
        'state': 'ALL_DECLARED_CASES_TERMINAL', 'ended_at': datetime.now(UTC).isoformat(),
        'FIT': 0, 'strategy_slots': 9, 'buy_hold_control_slots': 9, 'cash_control_slots': 9,
        'total_replay_slots': len(cases), 'cases': cases, 'cost_reviews': cost_reviews,
        'candidate_review': {'primary_slippage_bps': 5,
            'supports_further_research': cost_reviews[1]['supports_further_research'],
            'paper_admission': False}, 'limitations': LIMITATIONS,
        'live_trading_enabled': False, 'broker_orders_enabled': False}
    write_once(output / 'comparison.json', summary)
    return summary
