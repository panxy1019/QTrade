import { afterEach, describe, expect, it, vi } from 'vitest'
import complete from './fixtures/synthetic-complete.json'
import prefix from './fixtures/synthetic-prefix.json'
import comparison from './fixtures/synthetic-comparison.json'
import { checkedComparison, checkedDetail, checkedWorker, downloadArtifact, holdingsAt, jsonRequest, REQUEST_TIMEOUT_MESSAGE } from './personalResearch'

const clone = (value: unknown): any => structuredClone(value)
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); vi.useRealTimers() })

describe('native public result boundary', () => {
  it('accepts exact native holdings and both independent 30000 windows', () => {
    const detail = checkedDetail(complete)
    for (const segment of Object.values(detail.segments)) {
      expect(segment.initial_cash_cny).toBe('30000')
      expect(segment.holding_audit?.source_sha256).toMatch(/^[a-f0-9]{64}$/)
      expect(segment.points.some(row => row.holdings_count > 0)).toBe(true)
    }
  })
  it('retains rejected native prefixes and unavailable full returns', () => {
    const detail = checkedDetail(prefix)
    expect(detail.segments.valid.completed_prefix_only).toBe(true)
    expect(detail.segments.valid.full_period_metrics).toBe(null)
    expect(detail.segments.valid.holding_audit).toBe(null)
  })
  it.each(['capital', 'live', 'paper', 'external', 'fit', 'universe', 'nan', 'holdings', 'dates', 'fifo', 'nav-reference'])('rejects %s corruption', kind => {
    const value = clone(complete); const segment = value.segments.valid; const point = segment.points[0]
    if (kind === 'capital') value.capital_cny = '1000000'
    if (kind === 'live') value.live_trading_enabled = true
    if (kind === 'paper') value.paper_admission = true
    if (kind === 'external') value.external_order_transmission = true
    if (kind === 'fit') value.model_fit_count = 1
    if (kind === 'universe') { point.holdings = { SZ300001: 100 }; point.close_prices = { SZ300001: '10' }; point.holdings_count = 1 }
    if (kind === 'nan') point.nav_cny = 'NaN'
    if (kind === 'holdings') point.holdings_count = 6
    if (kind === 'dates') segment.points[1].session = point.session
    if (kind === 'fifo') segment.holding_audit.closed = [{ instrument: 'SH600001', entry_session: '2024-01-19', exit_session: '2024-01-18', raw_shares: 100, sessions: 5 }]
    if (kind === 'nav-reference') segment.full_period_metrics.total_return = Number(segment.full_period_metrics.total_return) + .01
    expect(() => checkedDetail(value)).toThrow()
  })
  it('never turns an unavailable full-window result into zero return', () => {
    const value = clone(prefix); value.segments.valid.full_period_metrics = { final_nav_cny: '30000', total_return: '0', maximum_drawdown: '0', total_fees_cny: '0' }
    expect(() => checkedDetail(value)).toThrow('不完整前缀')
  })
})

describe('FIFO age uses registered quantities and exchange sessions', () => {
  const segment = clone(complete).segments.valid
  segment.points = ['2024-01-19', '2024-01-22', '2024-01-23', '2024-01-24'].map(session => ({ session,
    holdings: { SH600001: 100 }, close_prices: { SH600001: '10' } }))
  segment.holding_audit = { source_sha256: 'a'.repeat(64), closed: [{ entry_session: '2024-01-19', exit_session: '2024-01-23', instrument: 'SH600001', raw_shares: 100, sessions: 2 }],
    right_censored: [{ entry_session: '2024-01-23', instrument: 'SH600001', raw_shares: 100, observed_sessions: 1 }] }
  it('counts sessions across a weekend and removes exited FIFO lots', () => {
    expect(holdingsAt(segment, '2024-01-22')[0].age).toBe('1—1')
    expect(holdingsAt(segment, '2024-01-23')[0].age).toBe('0—0')
    expect(holdingsAt(segment, '2024-01-24')[0].age).toBe('1—1')
  })
  it('keeps missing or unmatched lot quantities unknown', () => {
    const value = clone(segment); value.holding_audit = null
    expect(holdingsAt(value, '2024-01-22')[0].age).toBe('待核对')
    value.holding_audit = clone(segment.holding_audit); value.holding_audit.closed[0].raw_shares = 200
    expect(holdingsAt(value, '2024-01-22')[0].age).toBe('待核对')
    expect(holdingsAt(value, '2025-01-01')).toEqual([])
  })
})

it('compares only equal parent economics; null never becomes zero', () => {
  expect(checkedComparison(comparison).parent_prediction_bytes_equal).toBe(true)
  const value = clone(comparison); value.segments.valid.replay_metrics.total_fees_cny = '0'
  expect(() => checkedComparison(value)).toThrow('不一致')
  value.segments.valid = { full_metric_comparison_available: false, parent_metrics: null, replay_metrics: { total_return: 0 } }
  expect(() => checkedComparison(value)).toThrow('补零')
})
it('requires matching worker readiness and halt states', () => {
  expect(checkedWorker({ state: 'READY', ready: true, queue_halted: false }).ready).toBe(true)
  expect(() => checkedWorker({ state: 'HALTED', ready: true, queue_halted: false })).toThrow()
})
it('sends same-origin sessions without persisting credentials', async () => {
  const request = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ queued: true }) }); vi.stubGlobal('fetch', request)
  await jsonRequest('/jobs', 'POST', { template_id: 'fixed', idempotency_key: 'one' })
  expect(request).toHaveBeenCalledWith('/api/personal-research/jobs', expect.objectContaining({ credentials: 'same-origin', cache: 'no-store', method: 'POST' }))
})
it('rejects a corrupted download before creating a file', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, headers: new Headers({ 'X-Artifact-SHA256': '0'.repeat(64) }), arrayBuffer: async () => new TextEncoder().encode('tampered').buffer }))
  const create = vi.fn()
  vi.stubGlobal('URL', { createObjectURL: create })
  await expect(downloadArtifact('a'.repeat(32), 'predictions.parquet')).rejects.toThrow('哈希不一致')
  expect(create).not.toHaveBeenCalled()
})
it('bounds a stalled request and reports a readable timeout without resubmitting', async () => {
  vi.useFakeTimers()
  const request = vi.fn().mockImplementation((_url: string, init: RequestInit) => new Promise((_resolve, reject) => {
    init.signal!.addEventListener('abort', () => reject(new DOMException('signal is aborted without reason', 'AbortError')), { once: true })
  }))
  vi.stubGlobal('fetch', request)
  const pending = expect(jsonRequest('/jobs', 'POST', { template_id: 'fixed', idempotency_key: 'same-key-on-retry' })).rejects.toThrow(REQUEST_TIMEOUT_MESSAGE)
  await vi.advanceTimersByTimeAsync(15000); await pending
  expect(request).toHaveBeenCalledTimes(1)
  expect(vi.getTimerCount()).toBe(0)
})
