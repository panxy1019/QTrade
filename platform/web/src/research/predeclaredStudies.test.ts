import { afterEach, expect, it, vi } from 'vitest'
import { checkedPredeclaredStudies, predeclaredStudies } from './predeclaredStudies'
import { studyView } from './predeclaredStudies.fixture'
import { seal } from './observedPaper.fixture'

type Doc = Record<string, unknown>
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); vi.useRealTimers() })
it('preserves all separately grouped cost results and negative constant-prediction findings', async () => {
  const now = Date.now(), value = await checkedPredeclaredStudies(await studyView(now), now)
  expect(value.report?.costs.map(row => row.case_id)).toEqual(['zero', 'baseline', 'double'])
  expect(new Set(value.report?.costs.map(row => row.net_group_id)).size).toBe(3)
  expect(value.report?.costs.every(row => row.performance_rank === null)).toBe(true)
  expect(value.report?.alpha?.valid_ic).toBeNull()
  expect(value.report?.alpha?.constant_prediction).toBe(true)
  expect(value.report?.alpha?.valid_portfolio.total_return_net).toBe('-0.02')
})
it.each(['NOT_CONFIGURED', 'EVIDENCE_UNAVAILABLE'])('keeps %s report unknown without zero metrics', async state => {
  const now = Date.now(), raw = await studyView(now), value = await checkedPredeclaredStudies(await seal({ ...raw, state, report: null }), now)
  expect(value.report).toBeNull()
})
it('preserves pending and failed cases with null metrics rather than hiding negative runs or filling zero', async () => {
  const now = Date.now(), value = await studyView(now), report = value.report as Doc, costs = report.costs as Doc[]
  costs[1] = { ...costs[1], state: 'PENDING', metrics: { total_return_net: null, max_drawdown: null, mean_daily_turnover: null, total_fees: null }, executed_sessions: null }
  costs[2] = { ...costs[2], state: 'FAILED', metrics: costs[1].metrics, executed_sessions: null, failure_reason: 'ARCHIVE_REJECTED' }
  report.alpha = null
  const checked = await checkedPredeclaredStudies(await seal({ ...value, report: await seal(report) }), now)
  expect(checked.report?.costs[2].failure_reason).toBe('ARCHIVE_REJECTED')
  expect(checked.report?.costs[1].metrics.total_fees).toBeNull()
  expect(checked.report?.alpha).toBeNull()
})
it.each(['seal', 'stale', 'future-report', 'source-pin', 'private-path', 'fees', 'order', 'duplicate-run', 'group', 'rank', 'failure-with-metrics', 'missing-metric', 'numeric-metric', 'constant-ic', 'constant-unique', 'fit-boolean', 'test-selection', 'extra-key', 'unconfigured-success', 'missing-limit'])('rejects %s instead of accepting stale or misleading result evidence', async fault => {
  const now = Date.now(), value = await studyView(now), report = value.report as Doc
  const costs = report.costs as Doc[], alpha = report.alpha as Doc, source = report.source as Doc
  if (fault === 'seal') value.evidence_sha256 = '0'.repeat(64)
  if (fault === 'stale') value.observed_at = new Date(now - 30_000).toISOString()
  if (fault === 'future-report') report.collected_at = new Date(now + 10_000).toISOString()
  if (fault === 'source-pin') (source.pins as Doc[])[0].sha256 = '0'.repeat(64)
  if (fault === 'private-path') (source.pins as Doc[])[0].identity = '/private/archive'
  if (fault === 'fees') (costs[0].fees as Doc).buy_bps = '8'
  if (fault === 'order') costs.reverse()
  if (fault === 'duplicate-run') costs[1].run_id = costs[0].run_id
  if (fault === 'group') costs[1].net_group_id = costs[0].net_group_id
  if (fault === 'rank') costs[0].performance_rank = 1
  if (fault === 'failure-with-metrics') costs[2].state = 'FAILED'
  if (fault === 'missing-metric') delete (costs[0].metrics as Doc).total_fees
  if (fault === 'numeric-metric') (costs[0].metrics as Doc).total_fees = 0
  if (fault === 'constant-ic') alpha.valid_ic = '0'
  if (fault === 'constant-unique') alpha.train_prediction_unique = 2
  if (fault === 'fit-boolean') alpha.train_fit_rows = true
  if (fault === 'test-selection') alpha.test_used_for_selection = true
  if (fault === 'extra-key') report.private_path = '/private/archive'
  if (fault === 'unconfigured-success') value.state = 'NOT_CONFIGURED'
  if (fault === 'missing-limit') report.limitations = []
  const reply = fault === 'seal' ? value : await seal({ ...value, report: await seal(report) })
  await expect(checkedPredeclaredStudies(reply, now)).rejects.toThrow('无法核验')
})
it('uses authenticated no-store GET with a bounded response and refuses POST-like controls', async () => {
  const body = await studyView(), fetcher = vi.fn(async () => new Response(JSON.stringify(body)))
  vi.stubGlobal('fetch', fetcher)
  expect((await predeclaredStudies(new AbortController().signal)).state).toBe('REPORTED')
  expect(fetcher).toHaveBeenCalledWith('/api/research/predeclared-studies', expect.objectContaining({ method: 'GET', cache: 'no-store', credentials: 'same-origin' }))
  fetcher.mockImplementation(async () => new Response(' '.repeat(262_145)))
  await expect(predeclaredStudies(new AbortController().signal)).rejects.toThrow('无法核验')
  fetcher.mockImplementation(async () => new Response('{}', { status: 401 }))
  await expect(predeclaredStudies(new AbortController().signal)).rejects.toThrow('登录')
})
it('times out a hung fetch rather than keeping prior success values', async () => {
  vi.useFakeTimers()
  vi.stubGlobal('fetch', vi.fn(() => new Promise(() => {})))
  const pending = expect(predeclaredStudies(new AbortController().signal)).rejects.toThrow('超时')
  await vi.advanceTimersByTimeAsync(5000)
  await pending
})
