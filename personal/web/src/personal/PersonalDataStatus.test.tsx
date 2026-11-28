// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import PersonalResearchApp from './PersonalResearchApp'
import complete from './fixtures/synthetic-complete.json'
import * as protocol from './personalResearch'

vi.mock('./personalResearch', async original => ({ ...await original<typeof import('./personalResearch')>(), jsonRequest: vi.fn() }))
vi.mock('../charts/ChartRenderer', () => ({ default: () => null }))

Object.defineProperty(window, 'matchMedia', { writable: true, value: (media: string) => ({ matches: false, media, onchange: null,
  addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {}, dispatchEvent: () => false }) })
Object.defineProperty(window, 'ResizeObserver', { writable: true, value: class { observe() {} unobserve() {} disconnect() {} } })
const computed = window.getComputedStyle.bind(window)
Object.defineProperty(window, 'getComputedStyle', { writable: true, value: (element: Element) => computed(element) })

afterEach(() => { cleanup(); vi.clearAllMocks(); vi.restoreAllMocks(); vi.useRealTimers() })

const flags = { diagnostic_only: true, personal_economic_admission: false, paper_admission: false, live_trading_enabled: false, external_order_transmission: false }
const worker = { state: 'READY', ready: true, queue_halted: false }

function status(): any {
  return { ...flags, schema_version: 'qtrade.personal-data-status-response.v1', receipt_state: 'VERIFIED', receipt_sha256: 'a'.repeat(64),
    requested_target_session: '2026-11-13', observed_at: '2026-11-13T18:45:00+08:00', checked_at: '2026-11-13T19:00:00+08:00',
    observation_age_seconds: 900, expected_target_session: '2026-11-13', expected_status: 'VERIFIED', calendar_sha256: 'b'.repeat(64),
    coverage_state: 'COMPLETE', freshness: 'FRESH', reason_codes: [], sources: [{ source_id: 'baostock', data_kind: 'RAW_DAILY',
      scope: 'personal-mainboard-accepted-universe', latest_available_session: '2026-11-13', latest_complete_session: '2026-11-13',
      coverage: { unit: 'INSTRUMENTS', expected: 10, covered: 10, missing: 0, failed: 0 }, coverage_state: 'COMPLETE', freshness: 'FRESH', reason_codes: [] }] }
}

function partialStatus(): any {
  const value = status(); const source = value.sources[0]
  value.coverage_state = source.coverage_state = 'PARTIAL'; value.freshness = source.freshness = 'STALE'
  source.latest_complete_session = '2026-11-09'; source.coverage = { unit: 'INSTRUMENTS', expected: 10, covered: 8, missing: 1, failed: 1 }
  value.reason_codes = source.reason_codes = ['SOURCE_QUERY_FAILED', 'SOURCE_COVERAGE_INCOMPLETE', 'SOURCE_STALE']
  return value
}

function missingStatus(): any {
  return { ...status(), receipt_state: 'MISSING', receipt_sha256: null, requested_target_session: null, observed_at: null,
    observation_age_seconds: null, coverage_state: 'UNKNOWN', freshness: 'UNKNOWN', reason_codes: ['NOT_YET_COLLECTED'], sources: [] }
}

describe('bounded freshness protocol', () => {
  it('retains full and partial coverage independently from the dynamic expected close', () => {
    expect(protocol.checkedDataStatus(status()).freshness).toBe('FRESH')
    const partial = protocol.checkedDataStatus(partialStatus())
    expect(partial.sources[0].latest_available_session).toBe('2026-11-13')
    expect(partial.sources[0].latest_complete_session).toBe('2026-11-09')
    expect(partial.sources[0].coverage.failed).toBe(1)
    expect(protocol.checkedDataStatus(missingStatus()).receipt_state).toBe('MISSING')
  })
  it.each(['partial_claimed_complete', 'old_target_claimed_fresh', 'unknown_claimed_fresh', 'future_clock', 'future_market_day',
    'future_close_boundary', 'invalid_date', 'unsafe_reason', 'unsafe_scope', 'missing_hash', 'age_mismatch', 'live'])('rejects %s', kind => {
    const value = status(); const source = value.sources[0]
    if (kind === 'partial_claimed_complete') source.coverage = { unit: 'INSTRUMENTS', expected: 10, covered: 8, missing: 1, failed: 1 }
    if (kind === 'old_target_claimed_fresh') value.requested_target_session = source.latest_available_session = source.latest_complete_session = '2026-11-09'
    if (kind === 'unknown_claimed_fresh') { value.expected_status = 'UNKNOWN'; value.expected_target_session = value.calendar_sha256 = null }
    if (kind === 'future_clock') value.observed_at = '2026-11-13T20:00:00+08:00'
    if (kind === 'future_market_day') { value.observed_at = '2026-11-12T18:45:00+08:00'; value.observation_age_seconds += 86400 }
    if (kind === 'future_close_boundary') {
      value.checked_at = '2026-11-13T16:29:30+08:00'; value.observed_at = '2026-11-13T16:30:00+08:00'
      value.observation_age_seconds = 0; value.expected_target_session = '2026-11-12'
    }
    if (kind === 'invalid_date') source.latest_available_session = '2026-11-31'
    if (kind === 'unsafe_reason') source.reason_codes = ['/private/LABELLED_PRIVATE_PATH']
    if (kind === 'unsafe_scope') source.scope = 'whole-market-without-evidence'
    if (kind === 'missing_hash') value.receipt_sha256 = null
    if (kind === 'age_mismatch') value.observation_age_seconds = 0
    if (kind === 'live') value.live_trading_enabled = true
    expect(() => protocol.checkedDataStatus(value)).toThrow()
  })
  it('formats observation age while retaining unknown values', () => {
    expect(protocol.dataObservationAge(null)).toBe('待核对')
    expect(protocol.dataObservationAge(30)).toBe('1分钟内')
    expect(protocol.dataObservationAge(900)).toBe('15分钟')
    expect(protocol.dataObservationAge(7200)).toBe('2小时')
    expect(protocol.dataObservationAge(3 * 86400 + 7200)).toBe('3天2小时')
  })
})

function mockService(readStatus: () => unknown | Promise<unknown>) {
  const detail: any = structuredClone(complete)
  // Explicitly synthetic date labels exercise the old task's frozen end date.
  const sessions = ['2026-10-15', '2026-10-16', '2026-10-19', '2026-10-20', '2026-10-21', '2026-10-22',
    '2026-10-23', '2026-10-26', '2026-10-27', '2026-10-28', '2026-10-29']
  detail.segments.test.points = detail.segments.test.points.map((point: any, i: number) => ({ ...point, session: sessions[i] }))
  detail.segments.test.holding_audit = null
  const job = { ...flags, job_id: 'd'.repeat(32), task_id: 'e'.repeat(64), state: 'COMPLETED', template_id: protocol.TEMPLATE, parent_reference_id: 'f'.repeat(64) }
  vi.mocked(protocol.jsonRequest).mockImplementation(async path => {
    if (path === '/data-status') return readStatus()
    if (path === '/catalog') return { ...flags, schema_version: 'qtrade.personal-regulatory-catalog.v1', capital_cny: '30000',
      max_positive_positions: 5, universe: 'SH_SZ_MAINBOARD_ONLY', template_id: protocol.TEMPLATE, frozen_models: [], archive_contexts: [],
      theme_branches_enabled: false, all_2026_observed: true, fee_status: 'RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL', risk_status: 'RESEARCH_SCENARIO_NOT_USER_APPROVED', worker }
    if (path === '/session') return { ...flags, scope: 'PERSONAL_OBSERVED_HISTORY_DIAGNOSTIC', configured: true, authenticated: true, user: 'LABELLED_STATUS_UI_TEST_USER' }
    if (path === '/jobs') return { ...flags, jobs: [job] }
    if (path === '/jobs/' + job.job_id) return { ...flags, schema_version: 'qtrade.personal-regulatory-job.v1', job, detail, worker, terminal_reason: null }
    throw new Error('UNEXPECTED_SYNTHETIC_STATUS_UI_REQUEST')
  })
}

it('shows requested and expected dates, partial counts and reasons beside the unchanged frozen result', async () => {
  mockService(partialStatus)
  render(<PersonalResearchApp />)
  expect(await screen.findByText('封存回执已核对')).toBeInTheDocument()
  expect(screen.getByText('旧C0封存来源回执')).toBeInTheDocument()
  expect(screen.queryByText('截至应有收盘未同步')).not.toBeInTheDocument()
  expect(screen.getByText('封存请求截至')).toBeInTheDocument()
  expect(screen.getByText('旧来源按日历应有收盘')).toBeInTheDocument()
  expect(screen.getByText('2026-11-09')).toBeInTheDocument()
  expect(screen.getByText('冻结主板池当日有效成员')).toBeInTheDocument()
  expect(screen.getByText('8 / 10 只')).toBeInTheDocument()
  expect(screen.getByText('缺失 1 · 失败 1')).toBeInTheDocument()
  expect(screen.getByText('来源查询失败')).toBeInTheDocument()
  expect(screen.getByText('15分钟')).toBeInTheDocument()
  expect(screen.queryByText(/同步回执 SHA256/)).not.toBeInTheDocument()
  fireEvent.click(await screen.findByRole('button', { name: '冻结重放 · dddddd' }))
  expect(await screen.findByText(/冻结结果 2026-10-15 至 2026-10-29/)).toBeInTheDocument()
  expect(screen.getByText('冻结结果与现金暴露')).toBeInTheDocument()
  expect(vi.mocked(protocol.jsonRequest).mock.calls.every(([, method]) => !method || method === 'GET')).toBe(true)
})

it('keeps a missing receipt unknown while old research tasks remain readable', async () => {
  mockService(missingStatus)
  render(<PersonalResearchApp />)
  expect(await screen.findByText('尚未采集')).toBeInTheDocument()
  expect(screen.queryByText('已同步至应有收盘')).not.toBeInTheDocument()
  fireEvent.click(await screen.findByRole('button', { name: '冻结重放 · dddddd' }))
  expect(await screen.findByText(/冻结结果 2026-10-15 至 2026-10-29/)).toBeInTheDocument()
  expect(vi.mocked(protocol.jsonRequest).mock.calls.every(([, method]) => !method || method === 'GET')).toBe(true)
})

it('clears a previously fresh card when a later status read fails without triggering replay', async () => {
  let fail = false
  const intervals = vi.spyOn(globalThis, 'setInterval')
  mockService(() => { if (fail) throw new Error('LABELLED_READ_FAILURE'); return status() })
  render(<PersonalResearchApp />)
  expect(await screen.findByText('封存回执已核对')).toBeInTheDocument()
  fail = true
  const update = intervals.mock.calls.find(([, delay]) => delay === 15000)![0] as () => void
  await act(async () => { update() })
  expect(await screen.findByText('封存来源回执暂时无法读取')).toBeInTheDocument()
  expect(screen.queryByText('已同步至应有收盘')).not.toBeInTheDocument()
  expect(vi.mocked(protocol.jsonRequest).mock.calls.every(([, method]) => !method || method === 'GET')).toBe(true)
})
