import '@testing-library/jest-dom/vitest'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import PersonalP3Research, { checkedP3Status, type P3Status } from './PersonalP3Research'
import PersonalResearchApp from './PersonalResearchApp'
import * as protocol from './personalResearch'

vi.mock('./personalResearch', async original => ({ ...await original<typeof import('./personalResearch')>(), jsonRequest: vi.fn() }))
vi.mock('./PersonalSealedResearchResults', () => ({ default: () => null }))
vi.mock('../charts/ChartRenderer', () => ({ default: () => null }))

function fixture() {
  return { schema_version: 'qtrade.personal-p3-view.v1', observed_at: '2026-11-15T14:00:00+00:00',
    paper: { schema_version: 'qtrade.personal-p3-paper-status.v1', paper_enabled: true,
      strategy_label: 'C0信号＋P3组合 S0', live_trading_enabled: false, broker_orders_enabled: false,
      online_auto_retraining: false, cash_cny: 30000, holdings: {} as Record<string, number>, nav_cny: 30000 as number | null,
      last_confirmed_nav_cny: 30000, net_profit_cny: 0 as number | null, net_return: 0 as number | null,
      max_drawdown: 0, stock_market_value_cny: 0, completed_real_sessions: 0,
      frozen_intent_count: 1, simulated_fill_count: 0, start_session: '2026-11-16',
      last_processed_session: null, latest_valid_market_session: '2026-11-13',
      latest_signal_generated_at: '2026-11-15T13:00:00+00:00', model: { model_id: 'ridge-c0-test' },
      operational_block: null as unknown, risk: { halted: false, stop_new: false },
      next_action: { state: 'WAITING_SESSION_MARKET_DATA', session: '2026-11-16', reason: null },
      latest_execution_rejections: [] as { session: string; instrument: string; rejection: string }[] },
    research: { stage: 'TRAINING', trained_model_count: 0, fit_count: 0,
      runs: [{ model_id: 'M1', feature_set: 'native9', algorithm: 'ridge', state: 'RUNNING',
        fit_count: 0, started_at: '2026-11-15T13:58:00+00:00' }],
      metrics: [] as { model_id: string; policy_id: string; evaluation_kind: string; net_profit_cny: number;
        net_return: number; maximum_drawdown: number; mean_stock_exposure: number;
        transaction_fees_cny: number; fills: number; status: string }[], candidate_decision: '' },
    flags: { live_trading_enabled: false, broker_orders_enabled: false, online_auto_retraining: false } }
}
function dailyFixture() {
  return { schema_version: 'qtrade.personal-p3-daily-status.v1', observed_at: '2026-11-16T15:22:00+08:00',
    state: 'WAITING_REAL_CLOSE', last_source_session: '2026-11-13', target_closed_session: '2026-11-13',
    next_session: '2026-11-16', next_collection_at: '2026-11-16T16:30:00+08:00' }
}
function completedCoverage() {
  return { session: '2026-11-16', actual_observed_symbols: 94, expected_symbols: 100,
    observed_at: '2026-11-16T18:25:00+08:00' }
}
function response(value: unknown, status = 200) {
  return { ok: status === 200, status, json: async () => value,
    blob: async () => new Blob(['model,profit\nM1,0\n']) } as Response
}
function serve(value: unknown = fixture()) {
  const fetcher = vi.fn(async () => response(value))
  vi.stubGlobal('fetch', fetcher)
  return fetcher
}
afterEach(() => { cleanup(); vi.useRealTimers(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

it('shows zero actual sessions and fills while waiting for the real next session', async () => {
  const fetcher = serve()
  const onState = vi.fn()
  render(<PersonalP3Research onPaperStateChange={onState} />)
  expect(await screen.findByText('日频延迟结算模拟')).toBeInTheDocument()
  expect(screen.getByText('0 个')).toBeInTheDocument()
  expect(screen.getByText('0 笔')).toBeInTheDocument()
  expect(screen.getByText('等待真实会话行情')).toBeInTheDocument()
  expect(screen.getByText('当前模拟账户空仓')).toBeInTheDocument()
  expect(screen.getByText('已训练 0 组 · 实际拟合 0 次')).toBeInTheDocument()
  expect(screen.getByText('native9')).toBeInTheDocument()
  expect(onState).toHaveBeenCalledWith('enabled')
  expect(fetcher.mock.calls).toHaveLength(1)
})

it('retains unavailable valuation and reports the last confirmed NAV', async () => {
  const value = fixture()
  value.paper.nav_cny = value.paper.net_profit_cny = value.paper.net_return = null
  value.paper.holdings = { SH600001: 200 }
  value.paper.operational_block = { reason: 'HELD_MARK_UNKNOWN', session: '2026-11-16' }
  serve(value)
  render(<PersonalP3Research />)
  expect(await screen.findByText('当前持仓估值待核对')).toBeInTheDocument()
  expect(screen.getByText('上次确认净值 30,000.00 元')).toBeInTheDocument()
  expect(screen.getByText('SH600001')).toBeInTheDocument()
  expect(screen.getByText('200')).toBeInTheDocument()
  expect(screen.getByText('HELD_MARK_UNKNOWN · 2026-11-16')).toBeInTheDocument()
})

it('renders execution rejections, negative economic results and an explicit candidate decision', async () => {
  const value = fixture()
  value.paper.latest_execution_rejections = [{ session: '2026-11-16', instrument: 'SH600002', rejection: 'BUY_LIMIT_BLOCK' }]
  value.research.metrics = [{ model_id: 'M1', policy_id: 'S0', evaluation_kind: '2025验证',
    net_profit_cny: -100, net_return: -1 / 300, maximum_drawdown: 0.04,
    mean_stock_exposure: 0.3, transaction_fees_cny: 50, fills: 8, status: 'COMPLETED' }]
  value.research.candidate_decision = '本轮未找到更优候选'
  serve(value)
  render(<PersonalP3Research />)
  expect(await screen.findByText('M1 / S0')).toBeInTheDocument()
  expect(screen.getByText('-100.00')).toBeInTheDocument()
  expect(screen.getByText('30.00%')).toBeInTheDocument()
  expect(screen.getByText('本轮未找到更优候选')).toBeInTheDocument()
  expect(screen.getByText('2026-11-16 · SH600002 · BUY_LIMIT_BLOCK')).toBeInTheDocument()
})

it('retries read failures without submitting a task', async () => {
  const fetcher = serve()
  fetcher.mockRejectedValueOnce(new Error('合成读取中断'))
  render(<PersonalP3Research />)
  expect(await screen.findByText('合成读取中断')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '重试P3状态' }))
  expect(await screen.findByText('日频延迟结算模拟')).toBeInTheDocument()
  expect(fetcher.mock.calls.every(call => (call as unknown as [string, RequestInit])[1].method === 'GET')).toBe(true)
})

it('reports missing downloadable artifacts instead of creating a file', async () => {
  const fetcher = serve()
  const create = vi.fn()
  vi.stubGlobal('URL', { createObjectURL: create })
  render(<PersonalP3Research />)
  await screen.findByText('日频延迟结算模拟')
  fetcher.mockResolvedValueOnce(response(null, 404))
  fireEvent.click(screen.getByRole('link', { name: '下载P3指标' }))
  expect(await screen.findByText('P3指标下载失败，当前工件尚未生成')).toBeInTheDocument()
  expect(create).not.toHaveBeenCalled()
})

it('downloads an existing CSV only after a successful GET', async () => {
  const fetcher = serve()
  const create = vi.fn().mockReturnValue('blob:p3-test')
  vi.stubGlobal('URL', { createObjectURL: create, revokeObjectURL: vi.fn() })
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
  render(<PersonalP3Research />)
  await screen.findByText('日频延迟结算模拟')
  fireEvent.click(screen.getByRole('link', { name: '下载逐日账户' }))
  expect(await screen.findByText('逐日账户已下载')).toBeInTheDocument()
  expect(create).toHaveBeenCalledTimes(1)
  expect(fetcher).toHaveBeenLastCalledWith('/api/personal-p3/daily.csv', expect.objectContaining({ method: 'GET' }))
})

it('clears old data when a refresh fails and marks the footer state unknown', async () => {
  const fetcher = serve()
  const onState = vi.fn()
  render(<PersonalP3Research onPaperStateChange={onState} />)
  await screen.findByText('日频延迟结算模拟')
  fetcher.mockRejectedValueOnce(new Error('后续状态中断'))
  fireEvent.click(screen.getByRole('button', { name: '刷新P3状态' }))
  expect(await screen.findByText('后续状态中断')).toBeInTheDocument()
  expect(screen.queryByText('模拟累计净收益')).not.toBeInTheDocument()
  expect(onState).toHaveBeenLastCalledWith('unknown')
})

it('retains an uninitialized PAPER account as disabled', async () => {
  serve({ ...fixture(), paper: null })
  const onState = vi.fn()
  render(<PersonalP3Research onPaperStateChange={onState} />)
  expect(await screen.findByText('独立研究模拟账户尚未建立')).toBeInTheDocument()
  expect(onState).toHaveBeenCalledWith('disabled')
  expect(screen.queryByText('日频延迟结算模拟')).not.toBeInTheDocument()
})

it('polls for subsequent real state while mounted', async () => {
  vi.useFakeTimers()
  const fetcher = serve()
  await act(async () => { render(<PersonalP3Research />) })
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  expect(screen.getByText('日频延迟结算模拟')).toBeInTheDocument()
  expect(fetcher.mock.calls).toHaveLength(1)
  await act(async () => { await vi.advanceTimersByTimeAsync(20000) })
  expect(fetcher.mock.calls).toHaveLength(2)
})

it.each(['live', 'broker', 'retrain', 'nan', 'negative-count'])('rejects %s protocol corruption', kind => {
  const value = fixture()
  if (kind === 'live') value.flags.live_trading_enabled = true
  if (kind === 'broker') value.paper.broker_orders_enabled = true
  if (kind === 'retrain') value.flags.online_auto_retraining = true
  if (kind === 'nan') value.paper.nav_cny = Number.NaN
  if (kind === 'negative-count') value.research.fit_count = -1
  expect(() => checkedP3Status(value)).toThrow()
})

it('times out an unresponsive status request', async () => {
  vi.useFakeTimers()
  vi.stubGlobal('fetch', vi.fn((_url: string, init: RequestInit) => new Promise((_resolve, reject) => {
    init.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
  })))
  render(<PersonalP3Research />)
  await act(async () => { await vi.advanceTimersByTimeAsync(10001) })
  expect(screen.getByText('P3读取超时，请重试')).toBeInTheDocument()
  vi.useRealTimers()
  await waitFor(() => expect(screen.queryByText('日频延迟结算模拟')).not.toBeInTheDocument())
})

function authSession(initiallyAuthenticated: boolean) {
  let authenticated = initiallyAuthenticated
  const flags = { diagnostic_only: true, personal_economic_admission: false, paper_admission: false,
    live_trading_enabled: false, external_order_transmission: false }
  vi.mocked(protocol.jsonRequest).mockImplementation(async path => {
    if (path === '/catalog') return { ...flags, schema_version: 'qtrade.personal-regulatory-catalog.v1', capital_cny: '30000',
      max_positive_positions: 5, universe: 'SH_SZ_MAINBOARD_ONLY', template_id: protocol.TEMPLATE, frozen_models: [], archive_contexts: [],
      theme_branches_enabled: false, all_2026_observed: true, fee_status: 'RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL', risk_status: 'RESEARCH_SCENARIO_NOT_USER_APPROVED',
      worker: { state: 'READY', ready: true, queue_halted: false } }
    if (path === '/session') return { ...flags, scope: 'PERSONAL_OBSERVED_HISTORY_DIAGNOSTIC', configured: true,
      authenticated, user: authenticated ? 'SYNTHETIC_P3_AUTH_USER' : null }
    if (path === '/login') { authenticated = true; return {} }
    if (path === '/logout') { authenticated = false; return {} }
    if (path === '/jobs') return { ...flags, jobs: [] }
    throw new Error('SYNTHETIC_UNUSED_ENDPOINT')
  })
  return { expire: () => { authenticated = false } }
}

it('mounts P3 only after login and leaves its footer unknown before authentication', async () => {
  authSession(false)
  const fetcher = serve()
  render(<PersonalResearchApp />)
  expect(await screen.findByText('登录后查看模型与模拟账户')).toBeInTheDocument()
  await waitFor(() => expect(protocol.jsonRequest).toHaveBeenCalledWith('/session'))
  expect(fetcher).not.toHaveBeenCalled()
  expect(screen.getByText(/PAPER状态待核对/)).toBeInTheDocument()
  expect(screen.getByText('旧C0冻结重放')).toBeInTheDocument()
  expect(screen.getByText('旧C0重放训练')).toBeInTheDocument()
  expect(screen.getByText('旧C0封存来源回执')).toBeInTheDocument()
  expect(screen.getByText('此处展示旧C0冻结研究的来源回执。当前日线采集与模拟账户进度见P3日更采集。')).toBeInTheDocument()
  expect(screen.queryByText('已同步至应有收盘')).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '登录查看P3' }))
  const dialog = within(screen.getByRole('dialog'))
  fireEvent.change(dialog.getByLabelText('个人研究用户名'), { target: { value: 'SYNTHETIC_P3_AUTH_USER' } })
  fireEvent.change(dialog.getByLabelText('个人研究密码'), { target: { value: 'synthetic-test-only' } })
  fireEvent.click(dialog.getByRole('button', { name: '登录个人研究' }))
  expect(await screen.findByText('日频延迟结算模拟')).toBeInTheDocument()
  expect(screen.queryByText('登录后查看模型与模拟账户')).not.toBeInTheDocument()
  expect(screen.getByText(/PAPER研究模拟已启用/)).toBeInTheDocument()
  expect(fetcher).toHaveBeenCalledWith('/api/personal-p3/status', expect.objectContaining({ method: 'GET', credentials: 'same-origin' }))
  expect(screen.getByText('P3 · 模型研究与前向模拟').compareDocumentPosition(screen.getByText('旧C0封存来源回执'))
    & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
})

it('unmounts P3 and clears its polling timer when the session expires', async () => {
  const session = authSession(true)
  const intervals = vi.spyOn(globalThis, 'setInterval')
  const clears = vi.spyOn(globalThis, 'clearInterval')
  serve()
  render(<PersonalResearchApp />)
  await screen.findByText('日频延迟结算模拟')
  const p3Index = intervals.mock.calls.findIndex(([, delay]) => delay === 20000)
  const p3Timer = intervals.mock.results[p3Index].value
  session.expire()
  await act(async () => {
    for (const [update, delay] of intervals.mock.calls) if (delay === 15000 && typeof update === 'function') update()
  })
  expect(await screen.findByText('登录后查看模型与模拟账户')).toBeInTheDocument()
  expect(screen.queryByText('日频延迟结算模拟')).not.toBeInTheDocument()
  expect(screen.getByText(/PAPER状态待核对/)).toBeInTheDocument()
  expect(clears).toHaveBeenCalledWith(p3Timer)
})

it('treats a P3 HTTP401 as expired login and immediately unmounts its poller', async () => {
  authSession(true)
  const fetcher = serve()
  fetcher.mockResolvedValueOnce(response(null, 401))
  const intervals = vi.spyOn(globalThis, 'setInterval')
  const clears = vi.spyOn(globalThis, 'clearInterval')
  render(<PersonalResearchApp />)
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(1))
  expect(await screen.findByText('登录后查看模型与模拟账户')).toBeInTheDocument()
  expect(screen.queryByText('读取失败，HTTP 401')).not.toBeInTheDocument()
  expect(screen.queryByRole('button', { name: '刷新P3状态' })).not.toBeInTheDocument()
  const p3Index = intervals.mock.calls.findIndex(([, delay]) => delay === 20000)
  expect(clears).toHaveBeenCalledWith(intervals.mock.results[p3Index].value)
  expect(screen.getByText(/PAPER状态待核对/)).toBeInTheDocument()
})


it('shows the real daily observation and the Shanghai 16:30 collection boundary', async () => {
  serve({ ...fixture(), daily: dailyFixture() })
  render(<PersonalP3Research />)
  expect(await screen.findByText('等待真实收盘采集')).toBeInTheDocument()
  expect(screen.getByText('交易日16:30（上海）起采集已完成收盘，随后结算模拟账户并生成下一会话信号。')).toBeInTheDocument()
  const dailyObservation = screen.getByText('日更状态观察').closest('tr')!
  expect(within(dailyObservation).getByText(/2026.*11.*16.*15:22:00.*上海/)).toBeInTheDocument()
  expect(screen.getByText(/2026.*11.*16.*16:30:00.*上海/)).toBeInTheDocument()
  expect(screen.getByText('覆盖待核对')).toBeInTheDocument()
})

it.each([undefined, null])('retains unknown daily state for an older or missing projection', async daily => {
  serve({ ...fixture(), daily })
  render(<PersonalP3Research />)
  expect(await screen.findByText('日更状态待核对')).toBeInTheDocument()
  expect(screen.getByText('覆盖待核对')).toBeInTheDocument()
  expect(screen.queryByText('本轮处理已结束')).not.toBeInTheDocument()
})

it.each(['COLLECTING_ACTUAL_DAILY_DATA', 'SESSION_COMPLETE'])('keeps partial observations explicit during %s', async state => {
  serve({ ...fixture(), daily: { ...dailyFixture(), state, session: '2026-11-16',
    target_closed_session: '2026-11-16', attempted_symbols: 100, observed_symbols: 99, total_symbols: 100 } })
  render(<PersonalP3Research />)
  expect(await screen.findByText('已观测 99 / 100 只，已尝试 100 / 100 只')).toBeInTheDocument()
  expect(screen.getByText('部分标的尚未确认，未知资料继续保留。')).toBeInTheDocument()
  expect(screen.queryByText('已同步至应有收盘')).not.toBeInTheDocument()
})

it('refreshes daily counts through the existing twenty second status poll', async () => {
  vi.useFakeTimers()
  const fetcher = serve({ ...fixture(), daily: dailyFixture() })
  render(<PersonalP3Research />)
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  expect(screen.getByText('等待真实收盘采集')).toBeInTheDocument()
  fetcher.mockResolvedValueOnce(response({ ...fixture(), daily: { ...dailyFixture(), state: 'SESSION_COMPLETE',
    observed_at: '2026-11-16T16:55:00+08:00', session: '2026-11-16', target_closed_session: '2026-11-16',
    attempted_symbols: 100, observed_symbols: 100, total_symbols: 100 } }))
  await act(async () => { await vi.advanceTimersByTimeAsync(20000) })
  expect(screen.getByText('本轮处理已结束')).toBeInTheDocument()
  expect(screen.getByText('已观测 100 / 100 只，已尝试 100 / 100 只')).toBeInTheDocument()
  expect(screen.queryByText('部分标的尚未确认，未知资料继续保留。')).not.toBeInTheDocument()
  expect(fetcher).toHaveBeenCalledTimes(2)
  expect(fetcher.mock.calls.every(call => (call as unknown as [string])[0] === '/api/personal-p3/status')).toBe(true)
})

it('does not infer coverage from a completed session without its counts', async () => {
  serve({ ...fixture(), daily: { ...dailyFixture(), state: 'SESSION_COMPLETE', last_source_session: '2026-11-16' } })
  render(<PersonalP3Research />)
  expect(await screen.findByText('本轮处理已结束')).toBeInTheDocument()
  expect(screen.getByText('覆盖待核对')).toBeInTheDocument()
})

it('keeps the last completed partial coverage when the next tick waits for a real close', async () => {
  vi.useFakeTimers()
  const value = fixture()
  value.paper.completed_real_sessions = 1
  value.paper.simulated_fill_count = 5
  const fetcher = serve({ ...value, daily: { ...dailyFixture(), state: 'SESSION_COMPLETE',
    session: '2026-11-16', attempted_symbols: 100, observed_symbols: 94, total_symbols: 100 } })
  render(<PersonalP3Research />)
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  expect(screen.getByText('已观测 94 / 100 只，已尝试 100 / 100 只')).toBeInTheDocument()
  fetcher.mockResolvedValueOnce(response({ ...value, daily: { ...dailyFixture(),
    last_source_session: '2026-11-16', target_closed_session: '2026-11-16', next_session: '2026-11-17',
    next_collection_at: '2026-11-17T16:30:00+08:00', last_completed_coverage: completedCoverage() } }))
  await act(async () => { await vi.advanceTimersByTimeAsync(20000) })
  expect(screen.getByText('等待真实收盘采集')).toBeInTheDocument()
  expect(screen.getByText('最近完成会话')).toBeInTheDocument()
  expect(screen.getByText('实得 94 / 100 只，未知 6 只')).toBeInTheDocument()
  expect(screen.getByText('最近完成覆盖观察')).toBeInTheDocument()
  expect(screen.getByText(/2026.*11.*16.*18:25:00.*上海/)).toBeInTheDocument()
  expect(screen.getByText('部分标的尚未确认，未知资料继续保留。')).toBeInTheDocument()
  expect(screen.getByText('1 个')).toBeInTheDocument()
  expect(screen.getByText('5 笔')).toBeInTheDocument()
  expect(screen.queryByText('暂无本轮采集回执')).not.toBeInTheDocument()
  expect(screen.queryByText('覆盖待核对')).not.toBeInTheDocument()
})

it('prioritises current collection counts over the last completed snapshot', async () => {
  serve({ ...fixture(), daily: { ...dailyFixture(), state: 'COLLECTING_ACTUAL_DAILY_DATA',
    session: '2026-11-17', attempted_symbols: 20, observed_symbols: 18, total_symbols: 100,
    last_completed_coverage: completedCoverage() } })
  render(<PersonalP3Research />)
  expect(await screen.findByText('已观测 18 / 100 只，已尝试 20 / 100 只')).toBeInTheDocument()
  expect(screen.getByText('本轮采集会话')).toBeInTheDocument()
  expect(screen.queryByText('实得 94 / 100 只，未知 6 只')).not.toBeInTheDocument()
})

it.each([
  { session: 'bad-day' }, { observed_at: 'bad-clock' }, { actual_observed_symbols: true },
  { actual_observed_symbols: 101 }, { expected_symbols: 0 },
])('rejects malformed last completed coverage %j', delta => {
  expect(() => checkedP3Status({ ...fixture(), daily: { ...dailyFixture(),
    last_completed_coverage: { ...completedCoverage(), ...delta } } })).toThrow()
})

it.each([
  { observed_at: 'bad-clock' }, { state: 'UNKNOWN_STATE' }, { total_symbols: -1 },
  { attempted_symbols: 2, observed_symbols: 3, total_symbols: 4 },
  { attempted_symbols: 4, observed_symbols: 3, total_symbols: 2 },
])('rejects malformed daily projection %j', delta => {
  expect(() => checkedP3Status({ ...fixture(), daily: { ...dailyFixture(), ...delta } })).toThrow()
})

const controlId = 'personal-p3-c0-signal-s0'
const candidateId = 'personal-p4-m4-s1-ma60'
function dualFixture(): P3Status {
  const original = checkedP3Status(fixture())
  return { ...original, daily: dailyFixture(),
    accounts: [
      { ...original.paper!, account_id: controlId, policy: { policy_id: 'S0', slots: 5 } },
      { ...original.paper!, account_id: candidateId, strategy_label: 'M4季度固定 / S1 / MA60',
        model: { model_id: 'M4-2026Q4' }, policy: { policy_id: 'S1', slots: 3, market_filter: true },
        start_session: '2026-11-17', cash_cny: 22500, nav_cny: 29970, stock_market_value_cny: 7470,
        holdings: { SH600003: 300 }, transaction_fees_cny: 15, mean_stock_exposure: 0.249,
        risk: { halted: true, stop_new: true }, operational_block: { reason: 'HELD_MARK_UNKNOWN' } },
    ], candidate_daily: { ...dailyFixture(), state: 'ACCOUNT_RECONCILIATION_REQUIRED', next_session: '2026-11-17' },
    comparison: null, p4_research: null }
}
async function chooseCandidate() {
  fireEvent.mouseDown(screen.getByRole('combobox', { name: '研究账户' }))
  fireEvent.click(await screen.findByTitle('候选 · M4 / S1 / MA60'))
}

function waitingSourceFixture(): P3Status {
  const value = dualFixture()
  value.accounts![1] = { ...checkedP3Status(fixture()).paper!, account_id: candidateId,
    start_session: '2026-11-17' }
  value.candidate_daily = { ...dailyFixture(), observed_at: '2026-11-17T19:19:11+08:00',
    last_source_session: '2026-11-16', target_closed_session: '2026-11-17', next_session: '2026-11-17',
    next_collection_at: '2026-11-17T16:30:00+08:00', attempted_symbols: 100,
    observed_symbols: 94, total_symbols: 100, last_completed_coverage: completedCoverage() }
  value.daily = { ...dailyFixture(), state: 'COLLECTING_ACTUAL_DAILY_DATA',
    observed_at: '2026-11-17T19:18:27+08:00', session: '2026-11-17',
    last_source_session: '2026-11-16', target_closed_session: '2026-11-17',
    attempted_symbols: 70, observed_symbols: 63, total_symbols: 100,
    last_completed_coverage: completedCoverage() }
  return value
}

function syntheticCloseFixture(phase: 'collecting' | 'published' | 'blocked' | 'settled'): P3Status {
  const value = waitingSourceFixture()
  const day = '2026-11-18'
  const frozen = { state: 'WAITING_SESSION_MARKET_DATA', session: day,
    intent_generated_at: '2026-11-17T13:45:00+00:00' }
  const latestCoverage = { ...completedCoverage(), session: day, observed_at: '2026-11-18T10:50:00+00:00' }
  const priorCoverage = { ...completedCoverage(), session: '2026-11-17', observed_at: '2026-11-17T11:50:00+00:00' }
  const collected = phase !== 'collecting'
  const settled = phase === 'settled'
  value.observed_at = '2026-11-18T12:30:00+00:00'
  value.daily = { ...value.daily!, state: collected ? 'SESSION_COMPLETE' : 'COLLECTING_ACTUAL_DAILY_DATA',
    target_closed_session: day, session: day, last_source_session: '2026-11-17',
    attempted_symbols: collected ? 100 : 90, observed_symbols: collected ? 94 : 84,
    last_completed_coverage: collected ? latestCoverage : priorCoverage }
  value.candidate_daily = { ...value.candidate_daily!, target_closed_session: day,
    state: phase === 'blocked' ? 'ACCOUNT_RECONCILIATION_REQUIRED' : 'WAITING_REAL_CLOSE',
    last_source_session: settled ? day : '2026-11-17', next_session: day,
    last_completed_coverage: settled ? latestCoverage : priorCoverage }
  Object.assign(value.accounts![0], {
    completed_real_sessions: collected ? 3 : 2, last_processed_session: collected ? day : '2026-11-17',
    last_confirmed_nav_cny: collected ? 30037.126 : 30014.512,
    csv_through_session: settled ? day : '2026-11-17',
  })
  Object.assign(value.accounts![1], {
    completed_real_sessions: settled ? 2 : 1, last_processed_session: settled ? day : '2026-11-17',
    nav_cny: phase === 'blocked' ? null : settled ? 29906.48 : 29951.48,
    last_confirmed_nav_cny: settled ? 29906.48 : 29951.48,
    csv_through_session: settled ? day : '2026-11-17',
    operational_block: phase === 'blocked' ? {
      session: day, reason: 'PERSONAL_P3_PAPER_NATIVE_PREFIX_CHANGED_ORDERS',
    } : null,
    next_action: settled ? { ...frozen, session: '2026-11-19', intent_generated_at: '2026-11-18T12:20:00+00:00' }
      : frozen,
  })
  return value
}

it.each([
  ['collecting', '等待行情发布', '2026-11-17', '29,951.48 元'],
  ['published', '行情已发布，待结算', '2026-11-17', '29,951.48 元'],
  ['blocked', '对账受阻', '2026-11-17', '29,951.48 元'],
  ['settled', '已结算', '2026-11-18', '29,906.48 元'],
] as const)('shows both dated ledger prefixes during a synthetic %s stage', async (phase, state, last, nav) => {
  serve(syntheticCloseFixture(phase))
  render(<PersonalP3Research />)
  const region = within(await screen.findByLabelText('两账户收盘结算'))
  const candidate = within(region.getByText('候选 · M4 / S1 / MA60').closest('.ant-card')!)
  const control = within(region.getByText('控制 · C0 / S0').closest('.ant-card')!)
  const publication = within(screen.getByText('共享行情已发布至').closest('td')!)
  expect(publication.getByText(phase === 'collecting' ? '2026-11-17' : '2026-11-18')).toBeInTheDocument()
  expect(candidate.getByText(state)).toBeInTheDocument()
  expect(candidate.getByText(last)).toBeInTheDocument()
  expect(candidate.getByText(nav)).toBeInTheDocument()
  expect(control.getByText(phase === 'collecting' ? '等待行情发布' : '已结算')).toBeInTheDocument()
  if (phase === 'collecting') expect(screen.getByText('已观测 84 / 100 只，已尝试 90 / 100 只')).toBeInTheDocument()
  if (phase === 'published') expect(control.getByText('与最后确认交易日的对齐待核对')).toBeInTheDocument()
  if (phase === 'blocked') expect(candidate.getByText(/历史订单与已确认账本不一致，等待对账/)).toBeInTheDocument()
  if (phase === 'settled') {
    expect(candidate.getByText('已发布至 2026-11-18')).toBeInTheDocument()
    expect(candidate.getByText(/2026-11-19 执行 .*20:20:00 上海/)).toBeInTheDocument()
  }
})

it('shows a recognised vendor retry without promoting it to a published close', async () => {
  const value = syntheticCloseFixture('collecting')
  value.daily = { ...value.daily!, state: 'RETRYING_DATA_OR_ACCOUNT',
    reason: 'UNIFIED_DAILY_ANONYMOUS_VENDOR_LOGIN_FAILED' }
  serve(value)
  render(<PersonalP3Research />)
  expect(await screen.findByText('行情供应商登录失败，采集器将重试')).toBeInTheDocument()
  expect(within(screen.getByText('共享行情已发布至').closest('td')!).getByText('2026-11-17')).toBeInTheDocument()
})

it('binds shared collection to the earliest closed pending session while the candidate stays unsettled', async () => {
  const value = waitingSourceFixture()
  value.candidate_daily!.target_closed_session = '2026-11-18'
  serve(value)
  render(<PersonalP3Research />)
  await screen.findByText('P3/P4 · 模型研究与双账户模拟')
  await chooseCandidate()
  expect(screen.getByText('共享行情正在采集')).toBeInTheDocument()
  expect(screen.getByText('已观测 63 / 100 只，已尝试 70 / 100 只')).toBeInTheDocument()
  expect(within(screen.getByText('本轮采集会话').closest('td')!).getByText('2026-11-17')).toBeInTheDocument()
  expect(within(screen.getByText('候选已处理来源会话').closest('td')!).getByText('2026-11-16')).toBeInTheDocument()
  expect(screen.getByText('共享来源状态观察')).toBeInTheDocument()
  expect(screen.getByText('0 个')).toBeInTheDocument()
  expect(screen.getByText('0 笔')).toBeInTheDocument()
  expect(screen.getByText('等待首次结算')).toBeInTheDocument()
})

it('shows the date-bound shared retry without inventing current counts from completed coverage', async () => {
  const value = waitingSourceFixture()
  value.daily = { ...dailyFixture(), state: 'RETRYING_DATA_OR_ACCOUNT',
    observed_at: '2026-11-17T19:18:27+08:00', last_source_session: '2026-11-16',
    target_closed_session: '2026-11-17' }
  serve(value)
  render(<PersonalP3Research />)
  await screen.findByText('P3/P4 · 模型研究与双账户模拟')
  await chooseCandidate()
  expect(screen.getByText('共享行情正在重试')).toBeInTheDocument()
  expect(screen.getByText('实得 94 / 100 只，未知 6 只')).toBeInTheDocument()
  expect(within(screen.getByText('最近完成来源会话').closest('td')!).getByText('2026-11-16')).toBeInTheDocument()
  expect(screen.queryByText(/已观测 94/)).not.toBeInTheDocument()
  expect(screen.getByText('计划采集时间')).toBeInTheDocument()
  expect(screen.queryByText('下一采集时间')).not.toBeInTheDocument()
  expect(screen.getByText('0 个')).toBeInTheDocument()
})

it.each([
  { session: '2026-11-16' }, { session: '2026-11-18', target_closed_session: '2026-11-18' },
  { total_symbols: 4423 },
])('keeps unrelated shared dates or pools out of the waiting candidate %j', async delta => {
  const value = waitingSourceFixture()
  Object.assign(value.daily!, delta)
  serve(value)
  render(<PersonalP3Research />)
  await screen.findByText('P3/P4 · 模型研究与双账户模拟')
  await chooseCandidate()
  expect(screen.getByText('等待共享来源发布')).toBeInTheDocument()
  expect(screen.queryByText('共享行情正在采集')).not.toBeInTheDocument()
  expect(screen.queryByText(/已观测 63/)).not.toBeInTheDocument()
  expect(screen.getByText('实得 94 / 100 只，未知 6 只')).toBeInTheDocument()
  expect(within(screen.getByText('最近完成来源会话').closest('td')!).getByText('2026-11-16')).toBeInTheDocument()
})

it.each([undefined, '2026-11-18'])('recognises a published pending source across the latest target date with current session %s', async session => {
  const value = waitingSourceFixture()
  value.candidate_daily!.target_closed_session = '2026-11-18'
  value.daily = { ...value.daily!, state: session ? 'COLLECTING_ACTUAL_DAILY_DATA' : 'WAITING_REAL_CLOSE',
    observed_at: '2026-11-18T17:00:00+08:00', session,
    last_source_session: '2026-11-17', target_closed_session: '2026-11-18',
    last_completed_coverage: { ...completedCoverage(), session: '2026-11-17',
      actual_observed_symbols: 98, observed_at: '2026-11-17T19:55:00+08:00' } }
  serve(value)
  render(<PersonalP3Research />)
  await screen.findByText('P3/P4 · 模型研究与双账户模拟')
  await chooseCandidate()
  expect(screen.getByText('共享来源已发布，等待候选处理')).toBeInTheDocument()
  expect(screen.getByText('共享来源状态观察')).toBeInTheDocument()
  expect(screen.queryByText(/已观测 63/)).not.toBeInTheDocument()
  expect(screen.getByText('实得 98 / 100 只，未知 2 只')).toBeInTheDocument()
  expect(within(screen.getByText('最近完成来源会话').closest('td')!).getByText('2026-11-17')).toBeInTheDocument()
  expect(within(screen.getByText('候选已处理来源会话').closest('td')!).getByText('2026-11-16')).toBeInTheDocument()
  expect(screen.getByText('0 个')).toBeInTheDocument()
  expect(screen.getByText('等待首次结算')).toBeInTheDocument()
})

it('keeps the candidate old session counts dated when the pending shared source has no projection', async () => {
  const value = waitingSourceFixture()
  value.daily = null
  value.candidate_daily!.session = '2026-11-16'
  serve(value)
  render(<PersonalP3Research />)
  await screen.findByText('P3/P4 · 模型研究与双账户模拟')
  await chooseCandidate()
  expect(screen.getByText('等待共享来源发布')).toBeInTheDocument()
  expect(screen.queryByText(/已观测 94/)).not.toBeInTheDocument()
  expect(screen.getByText('实得 94 / 100 只，未知 6 只')).toBeInTheDocument()
  expect(within(screen.getByText('最近完成来源会话').closest('td')!).getByText('2026-11-16')).toBeInTheDocument()
  expect(screen.getByText('0 个')).toBeInTheDocument()
})

it.each([
  ['ACCOUNT_RECONCILIATION_REQUIRED', '账户等待核对'],
  ['RETRYING_DATA_OR_ACCOUNT', '正在重试资料或账户处理'],
])('preserves the candidate own %s state ahead of shared progress', async (state, label) => {
  const value = waitingSourceFixture()
  value.candidate_daily!.state = state
  serve(value)
  render(<PersonalP3Research />)
  await screen.findByText('P3/P4 · 模型研究与双账户模拟')
  await chooseCandidate()
  expect(screen.getByText(label)).toBeInTheDocument()
  expect(screen.queryByText('共享行情正在采集')).not.toBeInTheDocument()
  expect(screen.queryByText(/已观测 63/)).not.toBeInTheDocument()
})

it('retains the control account daily display while the candidate waits for its shared source', async () => {
  serve(waitingSourceFixture())
  render(<PersonalP3Research />)
  expect(await screen.findByText('正在采集真实日线')).toBeInTheDocument()
  expect(screen.getByText('P3日更采集')).toBeInTheDocument()
  expect(screen.getByText('已观测 63 / 100 只，已尝试 70 / 100 只')).toBeInTheDocument()
  expect(screen.getByText('已处理来源会话')).toBeInTheDocument()
  expect(screen.queryByText('共享行情正在采集')).not.toBeInTheDocument()
})

it('selects isolated account metrics, policy, daily status and account-scoped CSV', async () => {
  serve(dualFixture())
  render(<PersonalP3Research />)
  await screen.findByText('P3/P4 · 模型研究与双账户模拟')
  expect(screen.getByText('S0 · 最多5只')).toBeInTheDocument()
  expect(screen.getByText('共同日期结果待观察，等待两个账户完成相同真实会话')).toBeInTheDocument()
  await chooseCandidate()
  expect(screen.getByText(candidateId, { selector: 'span' })).toBeInTheDocument()
  expect(screen.getByText('M4-2026Q4')).toBeInTheDocument()
  expect(screen.getByText('S1 · 最多3只 · MA60目标50%/25%')).toBeInTheDocument()
  expect(screen.getByText('29,970.00')).toBeInTheDocument()
  expect(screen.getByText('22,500.00')).toBeInTheDocument()
  expect(screen.getByText('15.00 元')).toBeInTheDocument()
  expect(screen.getAllByText('24.92%')).toHaveLength(1)
  expect(screen.getByText('SH600003')).toBeInTheDocument()
  expect(screen.getByText('账户等待核对')).toBeInTheDocument()
  expect(screen.getByText('已停止新增风险，等待人工核对')).toBeInTheDocument()
  const link = screen.getByRole('link', { name: '下载账户信号记录' })
  expect(link).toHaveAttribute('href', '/api/personal-p3/accounts/' + candidateId + '/signals.csv')
  expect(link).toHaveAttribute('download', candidateId + '-signals.csv')
})

it('uses native links for every selected-account CSV without a JS download or success claim', async () => {
  const browserResponse = response(dualFixture())
  const blob = vi.fn(browserResponse.blob)
  browserResponse.blob = blob
  const fetcher = vi.fn(async () => browserResponse)
  const create = vi.fn()
  vi.stubGlobal('fetch', fetcher)
  vi.stubGlobal('URL', { createObjectURL: create, revokeObjectURL: vi.fn() })
  render(<PersonalP3Research />)
  await screen.findByText('P3/P4 · 模型研究与双账户模拟')
  async function checkLinks(account: string) {
    for (const [name, label] of Object.entries({ 'daily.csv': '账户逐日记录',
      'trades.csv': '账户成交记录', 'signals.csv': '账户信号记录' })) {
      const link = screen.getByRole('link', { name: '下载' + label })
      expect(link).toHaveAttribute('href', '/api/personal-p3/accounts/' + account + '/' + name)
      expect(link).toHaveAttribute('download', account + '-' + name)
      let preventedByComponent = true
      // Stop jsdom navigation after observing the component's native event path.
      document.addEventListener('click', event => {
        preventedByComponent = event.defaultPrevented
        event.preventDefault()
      }, { once: true })
      await act(async () => { fireEvent.click(link) })
      expect(preventedByComponent).toBe(false)
    }
  }
  await checkLinks(controlId)
  await chooseCandidate()
  await checkLinks(candidateId)
  expect(fetcher).toHaveBeenCalledTimes(1)
  expect(blob).not.toHaveBeenCalled()
  expect(create).not.toHaveBeenCalled()
  expect(screen.queryByText(/账户.*已下载/)).not.toBeInTheDocument()
})

it('uses the common-period opening NAV and displays initial holdings separately', async () => {
  const value = dualFixture()
  value.comparison = { schema_version: 'qtrade.personal-p4-comparison.v1', state: 'COMPLETED',
    start_session: '2026-11-17', end_session: '2026-11-18', common_sessions: 2,
    initial_holdings_note: '控制在共同起点已有五只持仓，候选从空仓起步。',
    accounts: [controlId, candidateId].map((account_id, i) => ({ account_id,
      opening_nav_cny: 30000 + i, opening_stock_market_value_cny: i ? 0 : 12500,
      closing_nav_cny: 29900, net_profit_cny: -100 - i, net_return: (-100 - i) / (30000 + i),
      common_max_drawdown: 0.0034, account_max_drawdown: 0.04,
      mean_stock_exposure: 0.25, transaction_fees_cny: 20 })) }
  serve(value)
  render(<PersonalP3Research />)
  expect(await screen.findByText('2026-11-17 至 2026-11-18 · 2 个共同会话')).toBeInTheDocument()
  expect(screen.getByText('控制在共同起点已有五只持仓，候选从空仓起步。')).toBeInTheDocument()
  expect(screen.getByText('30,001.00')).toBeInTheDocument()
  expect(screen.getByText('12,500.00')).toBeInTheDocument()
  expect(screen.getByText('-101.00')).toBeInTheDocument()
  expect(screen.getByRole('columnheader', { name: '共同区间回撤' })).toBeInTheDocument()
  expect(screen.getByRole('columnheader', { name: '账户完整回撤' })).toBeInTheDocument()
})

it('keeps an unpublished candidate empty and retains the control account downloads', async () => {
  const value = dualFixture()
  value.accounts = value.accounts!.slice(0, 1)
  serve(value)
  render(<PersonalP3Research />)
  await screen.findByText('P3/P4 · 模型研究与双账户模拟')
  expect(screen.getByRole('link', { name: '下载账户逐日记录' })).toHaveAttribute('href',
    '/api/personal-p3/accounts/' + controlId + '/daily.csv')
  await chooseCandidate()
  expect(screen.getByText('独立研究模拟账户尚未建立')).toBeInTheDocument()
  expect(screen.queryByText('模拟账户净值')).not.toBeInTheDocument()
  expect(screen.queryByRole('link', { name: '下载账户逐日记录' })).not.toBeInTheDocument()
})

it('retains both P3 history and P4 simple-factor negative results', async () => {
  const value = dualFixture()
  value.p4_research = { stage: 'COMPLETED', metrics: [{ model_id: 'momentum20', policy_id: 'S1/MA60',
    evaluation_kind: '2026已观察', net_profit_cny: -321, net_return: -321 / 30000,
    maximum_drawdown: 0.08, mean_stock_exposure: 0.2, transaction_fees_cny: 50, fills: 5, status: 'COMPLETED' }],
    candidate_decision: '动量20当前费后亏损，继续等待新增观察。' }
  serve(value)
  render(<PersonalP3Research />)
  expect(await screen.findByText('P4简单因子同规则对照')).toBeInTheDocument()
  expect(screen.getByText('候选历史评估')).toBeInTheDocument()
  expect(screen.getByText('momentum20 / S1/MA60')).toBeInTheDocument()
  expect(screen.getByText('-321.00')).toBeInTheDocument()
  expect(screen.getByText('动量20当前费后亏损，继续等待新增观察。')).toBeInTheDocument()
})

it('retains the selected candidate across polls and keeps an unconfirmed exposure unknown', async () => {
  const intervals = vi.spyOn(globalThis, 'setInterval')
  const value = dualFixture()
  const fetcher = serve(value)
  render(<PersonalP3Research />)
  await screen.findByText('P3/P4 · 模型研究与双账户模拟')
  await chooseCandidate()
  expect(screen.getByText('M4-2026Q4')).toBeInTheDocument()
  const next = structuredClone(value)
  next.accounts![1].nav_cny = null
  next.accounts![1].stock_exposure = 0.249
  fetcher.mockResolvedValueOnce(response(next))
  await act(async () => {
    for (const [update, delay] of intervals.mock.calls) if (delay === 20000 && typeof update === 'function') update()
  })
  expect(screen.getByText('M4-2026Q4')).toBeInTheDocument()
  const row = screen.getByText('当前股票暴露').closest('td')!
  expect(within(row).getByText('待核对')).toBeInTheDocument()
  expect(fetcher.mock.calls.every(call => (call as unknown as [string, RequestInit])[1].method === 'GET')).toBe(true)
})

it.each(['unknown-id', 'duplicate-id', 'candidate-live', 'candidate-nan', 'candidate-daily', 'invalid-common'])
  ('rejects malformed dual-account projection %s', kind => {
    const value = dualFixture()
    if (kind === 'unknown-id') value.accounts![1].account_id = 'unknown'
    if (kind === 'duplicate-id') value.accounts![1].account_id = controlId
    if (kind === 'candidate-live') Object.assign(value.accounts![1], { live_trading_enabled: true })
    if (kind === 'candidate-nan') value.accounts![1].transaction_fees_cny = Number.NaN
    if (kind === 'candidate-daily') value.candidate_daily!.state = 'UNKNOWN_INTERNAL_STATE'
    if (kind === 'invalid-common') value.comparison = { schema_version: 'qtrade.personal-p4-comparison.v1',
      state: 'COMPLETED', start_session: '2026-11-17', end_session: '2026-11-17', common_sessions: 0,
      initial_holdings_note: '待核对', accounts: [] }
    expect(() => checkedP3Status(value)).toThrow()
  })
