import { seal } from './observedPaper.fixture'
import { requiredStudyPins } from './predeclaredStudies'

export async function studyReport(now = Date.now()) {
  const authority = { classification: 'PUBLIC_SOURCE_RESEARCH_OBSERVATION_ONLY', point_in_time: false,
    realtime_readiness: false, real_data_paper_readiness: false, external_order_transmission: false,
    live_trading_enabled: false, promotion: 'NOT_ELIGIBLE' }
  return seal({ ...authority, schema_version: 'qtrade.predeclared-study-report.v1', collected_at: new Date(now - 1000).toISOString(),
    source: { revision: 'a'.repeat(40), pins: Object.entries(requiredStudyPins).map(([role, sha256]) => ({ role, sha256, identity: `synthetic-${role}` })) },
    costs: [['zero', '0', '0', '0'], ['baseline', '8', '13', '5'], ['double', '16', '26', '10']].map(([case_id, buy_bps, sell_bps, min_cost], index) => ({
      case_id, fees: { buy_bps, sell_bps, min_cost }, state: 'ACCEPTED', run_id: `synthetic-cost-${case_id}`,
      manifest_sha256: 'b'.repeat(64), net_group_id: `net-${String(index).repeat(64)}`,
      metrics: { total_return_net: '-0.03', max_drawdown: '-0.08', mean_daily_turnover: '0.1', total_fees: String(index * 100) },
      executed_sessions: 193, failure_reason: null, performance_rank: null,
    })),
    alpha: { recipe_id: 'alpha158-lgbm-close1-cszscore-20261029-v1', model_id: 'synthetic-new-alpha-model',
      specification_sha256: 'c'.repeat(64), manifest_sha256: 'd'.repeat(64), train_fit_rows: 3100, train_prediction_unique: 1,
      learned_label_std: '0.999', valid_prediction_unique: 1, valid_ic: null, valid_rank_ic: null,
      valid_portfolio: { total_return_net: '-0.02', max_drawdown: '-0.05', mean_daily_turnover: '0.04', total_fees: '1000' },
      valid_sessions: 16, restore_valid_max_diff: '0', restore_test_max_diff: '0', test_used_for_selection: false, constant_prediction: true },
    limitations: ['OBSERVED_2026_NOT_UNSEEN', 'COST_CASES_SEPARATE_NET_GROUPS_NO_RANKING', 'CONSTANT_PREDICTIONS_NOT_MODEL_ALPHA', 'NO_CANDIDATE_OR_ACCOUNT_AUTHORITY'],
  })
}
export async function studyView(now = Date.now()) {
  const report = await studyReport(now)
  const { source: _s, costs: _c, alpha: _a, limitations: _l, collected_at: _d, ...authority } = report
  void _s; void _c; void _a; void _l; void _d
  return seal({ ...authority, schema_version: 'qtrade.predeclared-studies-view.v1', observed_at: new Date(now).toISOString(), state: 'REPORTED', report })
}
