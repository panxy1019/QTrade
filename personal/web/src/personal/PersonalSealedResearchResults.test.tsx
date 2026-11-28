import '@testing-library/jest-dom/vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import PersonalSealedResearchResults, { checkedSealedManifest, checkedSealedReport, downloadSealedArtifact, readSealedResults } from './PersonalSealedResearchResults'

const { createHash, webcrypto } = await import(/* @vite-ignore */ ['node', 'crypto'].join(':'))

function fixture() {
  const segment = (year: string) => ({
    start_session: year + '-01-05', end_session: year + '-10-29',
    results: ['c0_paid', 'native_zero', 'etf_benchmark', 'PARENT_C0', 'BUFFER_ONLY', 'COST_GATE_ONLY', 'BUFFER_PLUS_COST'].map((id, i) => ({
      id, status: 'VERIFIED', final_nav_cny: String(30000 + i * 100), net_return: i / 300,
      max_drawdown: 0.02, fees_cny: id === 'native_zero' ? '0' : '100', mean_cash_fraction: 0.9,
      filled_orders: 10, no_op: id === 'BUFFER_ONLY' ? true : null,
    })),
    stop_new_periods: [
      { kind: 'VALUATION_RECONCILIATION', state: 'TRIGGERED', first_session: year + '-03-27', blocked_new_intents: 1,
        mean_cash_fraction_before: 0.8, mean_cash_fraction_after: 0.96, reason: '合成停牌估值待核对' },
      { kind: 'DRAWDOWN_RISK', state: 'NOT_TRIGGERED', first_session: null, blocked_new_intents: 0,
        mean_cash_fraction_before: null, mean_cash_fraction_after: null, reason: null },
    ],
    attribution: { candidate_rows: 5000, new_buy_intents: 12, filled_buy_orders: 10, cash_or_lot_blocks: 2 },
  })
  return { schema_version: 'qtrade.personal-sealed-research-results.v1', generated_at: '2026-11-14T10:00:00+00:00',
    mode: 'HISTORICAL_BACKTEST', all_2026_observed: true, fee_status: 'RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL',
    risk_status: 'RESEARCH_SCENARIO_NOT_USER_APPROVED', live_trading_enabled: false, paper_admission: false,
    segments: { valid: segment('2025'), test: segment('2026') } }
}
const bytes = (value: unknown) => new TextEncoder().encode(typeof value === 'string' ? value : JSON.stringify(value))
const hash = (raw: Uint8Array) => createHash('sha256').update(raw).digest('hex')
function bundle(report = fixture()) {
  const reportRaw = bytes(report)
  const csv = bytes('segment,nav\ntest,30000\n')
  const manifest = { schema_version: 'qtrade.personal-sealed-research-manifest.v1',
    report: { path: 'report-summary.json', bytes: reportRaw.byteLength, sha256: hash(reportRaw) },
    downloads: { p1_daily_comparison: { path: 'p1-daily-comparison.csv', bytes: csv.byteLength, sha256: hash(csv) } } }
  return { reportRaw, csv, manifest }
}
function response(raw: Uint8Array, ok = true) {
  return { ok, status: ok ? 200 : 503, arrayBuffer: async () => raw.slice().buffer }
}
function serve(value = bundle()) {
  const fetcher = vi.fn<(url: string, init: RequestInit) => Promise<ReturnType<typeof response>>>(async (url: string) => {
    if (url === '/research-evidence/manifest.json') return response(bytes(value.manifest))
    if (url === '/research-evidence/report-summary.json') return response(value.reportRaw)
    if (url === '/research-evidence/p1-daily-comparison.csv') return response(value.csv)
    throw new Error('UNEXPECTED_FIXED_ARTIFACT')
  })
  vi.stubGlobal('fetch', fetcher)
  vi.stubGlobal('crypto', webcrypto)
  return fetcher
}
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); vi.useRealTimers() })

it('renders seven frozen paths, both stop causes and switches independent historical windows', async () => {
  const fetcher = serve()
  render(<PersonalSealedResearchResults />)
  expect(await screen.findByText('历史区间 2026-01-05 至 2026-10-29')).toBeInTheDocument()
  expect(screen.getByText('P1 · C0 有费')).toBeInTheDocument()
  expect(screen.getByText('P1 · 原生零费')).toBeInTheDocument()
  expect(screen.getByText('P1 · SH510300 买持')).toBeInTheDocument()
  expect(screen.getByText('P2 · 缓冲与成本准入')).toBeInTheDocument()
  expect(screen.getByText('NO_OP')).toBeInTheDocument()
  expect(screen.getByText('停牌估值待人工核对')).toBeInTheDocument()
  expect(screen.getByText('回撤风险情景')).toBeInTheDocument()
  expect(screen.getByText('费用与风险参数为冻结研究情景，2026 为已观察历史')).toBeInTheDocument()
  fireEvent.click(screen.getByText('2025 验证窗口'))
  expect(screen.getByText('历史区间 2025-01-05 至 2025-10-29')).toBeInTheDocument()
  expect(fetcher.mock.calls.every(([, init]) => init.method === 'GET' && init.cache === 'no-store')).toBe(true)
})

it('shows the read failure and retries without starting a research job', async () => {
  const fetcher = serve()
  fetcher.mockRejectedValueOnce(new Error('合成来源断链'))
  render(<PersonalSealedResearchResults />)
  expect(await screen.findByText('合成来源断链')).toBeInTheDocument()
  expect(screen.queryByText('P1 · C0 有费')).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: /重\s*试/ }))
  expect(await screen.findByText('P1 · C0 有费')).toBeInTheDocument()
  expect(fetcher.mock.calls.every(([url]) => url.startsWith('/research-evidence/'))).toBe(true)
})

it('clears stale data when a reread fails integrity checks', async () => {
  const value = bundle()
  serve(value)
  render(<PersonalSealedResearchResults />)
  expect(await screen.findByText('P1 · C0 有费')).toBeInTheDocument()
  value.reportRaw = bytes('tampered')
  fireEvent.click(screen.getByRole('button', { name: '重新读取' }))
  expect(await screen.findByText(/SHA256 或字节数不一致|固定工件大小无效/)).toBeInTheDocument()
  expect(screen.queryByText('P1 · C0 有费')).not.toBeInTheDocument()
})

describe('bounded frozen report schemas', () => {
  it.each(['live', 'paper', 'observed', 'mode', 'number', 'duplicate', 'window', 'unavailable-zero'])('rejects %s corruption', kind => {
    const value = fixture()
    if (kind === 'live') value.live_trading_enabled = true
    if (kind === 'paper') value.paper_admission = true
    if (kind === 'observed') value.all_2026_observed = false
    if (kind === 'mode') value.mode = 'PAPER'
    if (kind === 'number') value.segments.test.results[0].final_nav_cny = 'NaN'
    if (kind === 'duplicate') value.segments.test.results[1].id = 'c0_paid'
    if (kind === 'window') value.segments.test.end_session = '2025-01-01'
    if (kind === 'unavailable-zero') value.segments.test.results[0].status = 'UNAVAILABLE'
    expect(() => checkedSealedReport(value)).toThrow()
  })
  it('retains unavailable metrics as null', () => {
    const value = fixture(); const row = value.segments.test.results[0]
    Object.assign(row, { status: 'UNAVAILABLE', final_nav_cny: null, net_return: null, max_drawdown: null,
      fees_cny: null, mean_cash_fraction: null, filled_orders: null })
    expect(checkedSealedReport(value).segments.test.results[0].net_return).toBeNull()
  })
  it.each(['alias', 'traversal', 'remote', 'hash', 'size'])('rejects %s manifest input', kind => {
    const value: { schema_version: string; report: { path: string; bytes: number; sha256: string };
      downloads: Record<string, { path: string; bytes: number; sha256: string }> } = bundle().manifest
    if (kind === 'alias') value.downloads.unlisted = value.downloads.p1_daily_comparison
    if (kind === 'traversal') value.report.path = '../report-summary.json'
    if (kind === 'remote') value.downloads.p1_daily_comparison.path = 'https://example.com/data.csv'
    if (kind === 'hash') value.report.sha256 = 'not-a-pin'
    if (kind === 'size') value.report.bytes = 100 * 1024 * 1024
    expect(() => checkedSealedManifest(value)).toThrow()
  })
})

it('verifies CSV bytes before creating a download', async () => {
  const value = bundle(); serve(value)
  const create = vi.fn().mockReturnValue('blob:sealed')
  vi.stubGlobal('URL', { createObjectURL: create, revokeObjectURL: vi.fn() })
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
  const manifest = checkedSealedManifest(value.manifest)
  await downloadSealedArtifact(manifest, 'p1_daily_comparison')
  expect(create).toHaveBeenCalledTimes(1)
  value.csv = bytes('corrupt')
  await expect(downloadSealedArtifact(manifest, 'p1_daily_comparison')).rejects.toThrow(/SHA256|字节数/)
  expect(create).toHaveBeenCalledTimes(1)
})

it('bounds a disconnected fixed-artifact request', async () => {
  vi.useFakeTimers()
  vi.stubGlobal('fetch', vi.fn((_url: string, init: RequestInit) => new Promise((_resolve, reject) => {
    init.signal!.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')), { once: true })
  })))
  const pending = expect(readSealedResults()).rejects.toThrow('固定工件读取超时')
  await vi.advanceTimersByTimeAsync(15000)
  await pending
  expect(vi.getTimerCount()).toBe(0)
})
