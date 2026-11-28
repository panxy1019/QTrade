import { canonicalJson, sha256Hex } from './strategyIdentity'
import fixture from './nativeWorkbench.fixture.json'

export async function preparedView() {
  const authority = Object.fromEntries(['classification', 'point_in_time', 'realtime_readiness', 'real_data_paper_readiness',
    'external_order_transmission', 'live_trading_enabled', 'promotion'].map(key => [key, (fixture.catalog as Record<string, unknown>)[key]]))
  return seal({ ...authority, schema_version: 'qtrade.observed-paper-view.v1', observed_at: new Date().toISOString(),
    account: { candidate_id: 'a'.repeat(64), candidate_sha256: 'b'.repeat(64), source_revision: 'c'.repeat(40),
      knowledge_policy: 'FROZEN_READY_SYSTEM_OBSERVATION', signal_kind: 'FIXED_FACTOR', model_ref: null,
      factor_ref: { factor_id: 'qtrade.price.lowvol20', factor_version: 'd'.repeat(64), definition_sha256: 'e'.repeat(64) },
      instruments: ['SH600000', 'SH600010', 'SH600011', 'SH600015', 'SH600016'], planned_initial_cash: '1000000' },
    lifecycle: { state: 'PREPARED', last_report_state: null, last_report_at: null, process_state: 'NOT_STARTED', terminal_reason: null, reconciliation_required: false },
    target: null, latest_completed: null })
}
export async function seal(body: object): Promise<Record<string, unknown>> {
  const { evidence_sha256: _old, ...raw } = body as Record<string, unknown>
  void _old
  return { ...raw, evidence_sha256: await sha256Hex(canonicalJson(raw)) }
}
export async function completedView() {
  const prepared = await preparedView()
  return seal({ ...prepared,
    lifecycle: { state: 'REPORTED', last_report_state: 'OBSERVED', last_report_at: prepared.observed_at, process_state: 'UNKNOWN', terminal_reason: null, reconciliation_required: false },
    latest_completed: { session: '2026-10-28', observed_at: '2026-10-28T18:00:00+08:00', data_version_id: 'f'.repeat(64), target_id: '9'.repeat(64),
      cash: '99899', net_asset_value: '100899', forward_return: '0.00899', turnover: '0.01', fees: '1',
      holdings: [{ instrument: 'SH600000', quantity: 100 }], holding_count: 1, holdings_truncated: false,
      orders: [{ symbol: 'SH600000', side: 'BUY', quantity: 100, status: 'FILLED', reason: null }], order_count: 1, orders_truncated: false,
      fills: [{ symbol: 'SH600000', side: 'BUY', quantity: 100, price: '10', fee: '1', timestamp: '2026-10-28T18:00:00+08:00' }], fill_count: 1, fills_truncated: false,
      blocked: [], blocked_count: 0, blocked_truncated: false } })
}

