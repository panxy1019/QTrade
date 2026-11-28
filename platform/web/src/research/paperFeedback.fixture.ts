import { paperAccountFixture, seal } from './paperAccounts.fixture'
import { feedbackDimensions } from './paperFeedback'

export async function feedbackFixture(completed = false, now = Date.now(), kind: 'FIXED_FACTOR' | 'FACTOR_RIDGE' = 'FIXED_FACTOR') {
  const view = await paperAccountFixture(kind, completed, now)
  const latest = view.latest_completed as Record<string, unknown> | null
  const { account: _a, lifecycle: _s, target: _t, latest_completed: _c, ...header } = view
  void _a; void _s; void _t; void _c
  return seal({ ...header, schema_version: 'qtrade.paper-account-feedback.v1', account_view: view,
    state: completed ? 'REPORTED' : 'NO_COMPLETED_SESSIONS', completed_sessions: completed ? 1 : 0,
    contract_comparison: { source: { kind: kind === 'FACTOR_RIDGE' ? 'EMBEDDED_SIGNED_PORTFOLIO_CONTRACT' : 'EMBEDDED_SIGNED_REFERENCE_DEFINITION',
      reference_id: 'original-frozen-run', contract_sha256: 'c'.repeat(64), physical_contract_sha256: 'd'.repeat(64) },
    rows: feedbackDimensions.map(dimension => ({ dimension, backtest: dimension === 'EXECUTION_DATES' ? null : 'original archived settings', forward: 'actual simulation contract', comparison: dimension === 'EXECUTION_DATES' ? 'UNKNOWN' : 'DIFFERENT' })),
    performance_ranking_allowed: false, arithmetic_gap_is_alpha: false },
    performance: completed ? { first_session: latest!.session, last_session: latest!.session, net_asset_value: latest!.net_asset_value,
      cumulative_return: '-0.002', max_drawdown: '-0.002', sum_daily_turnover: '0.2', total_fees: '5',
      order_count: 1, fill_count: 1, rejected_order_count: 0, blocked_count: 0, missing_price_count: 0 } : null,
    sessions: completed ? [{ session: latest!.session, observed_at: latest!.observed_at, target_id: latest!.target_id,
      data_version_id: latest!.data_version_id, report_sha256: 'e'.repeat(64), net_asset_value: latest!.net_asset_value,
      forward_return: latest!.forward_return, turnover: latest!.turnover, fees: latest!.fees,
      order_count: 1, fill_count: 1, rejected_order_count: 0, blocked_count: 0, missing_price_count: 0 }] : [],
    sessions_truncated: false })
}
export async function feedbackSnapshot(completed = false, now = Date.now()) {
  const feedback = await feedbackFixture(completed, now)
  const { account_view: _v, state: _s, contract_comparison: _c, completed_sessions: _n, performance: _p, sessions: _r, sessions_truncated: _t, ...header } = feedback
  void _v; void _s; void _c; void _n; void _p; void _r; void _t
  return seal({ ...header, schema_version: 'qtrade.paper-feedback-view.v1', accounts: [{ id: 'lowvol', label: '低波内部 Paper', feedback }] })
}
