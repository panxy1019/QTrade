import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { PaperAccountsPage } from './PaperAccountsPage'
import { paperAccountsFixture, seal } from '../research/paperAccounts.fixture'
import workflow from '../test/fixtures/qlib-workflow.json'
import App from '../App'

vi.mock('../research/paperFeedback', () => ({ paperFeedback: vi.fn(async () => ({ observed_at: new Date().toISOString(), accounts: [] })) }))

afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); vi.useRealTimers(); window.location.hash = '#/' })
async function choose(label: string) {
  fireEvent.mouseDown(screen.getByRole('combobox'))
  fireEvent.click(await screen.findByText(label, { selector: '.ant-select-item-option-content' }))
}

it('switches accounts without carrying fixed-factor accounting or targets into the frozen model account', async () => {
  const body = await paperAccountsFixture(true)
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(body))))
  render(<PaperAccountsPage />)
  await screen.findByText('最后完成会话 2026-10-28（该日收据）')
  expect(screen.getByText('20日低波动；固定因子，无拟合模型')).toBeInTheDocument()
  expect(screen.getByText('1'.repeat(64))).toBeInTheDocument()
  expect(screen.getByText(/只读观察/)).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /启动|恢复|交易/ })).not.toBeInTheDocument()
  await choose('冻结 Ridge 内部 Paper')
  expect(screen.queryByText('收据净值')).not.toBeInTheDocument()
  expect(screen.queryByText('1'.repeat(64))).not.toBeInTheDocument()
  expect(screen.getByText('2'.repeat(64))).toBeInTheDocument()
  expect(screen.getByText('factor-model-' + '7'.repeat(32))).toBeInTheDocument()
  expect(screen.getByText('模型 manifest SHA256')).toBeInTheDocument()
  expect(screen.getByText('模型 specification SHA256')).toBeInTheDocument()
  expect(screen.getByText('2026-10-30T09:30:00+08:00')).toBeInTheDocument()
  expect(screen.getByText('2026-10-29T17:01:00+08:00')).toBeInTheDocument()
  expect(screen.getByText('2026-10-29T17:02:00+08:00')).toBeInTheDocument()
  expect(screen.getByText('尚无可核验的已完成实际会话；现金、持仓、净值和收益保持未知')).toBeInTheDocument()
  expect(screen.queryByText('实际模拟持仓')).not.toBeInTheDocument()
  await choose('低波内部 Paper')
  expect(screen.getByText('收据现金')).toBeInTheDocument()
  expect(screen.queryByText('模型 manifest SHA256')).not.toBeInTheDocument()
  expect(screen.queryByText('当前冻结目标的原始版本与时钟')).not.toBeInTheDocument()
})

it('isolates a corrupt account while preserving the other account and shows no invented online status', async () => {
  const body = await paperAccountsFixture(true), rows = body.accounts as Array<Record<string, unknown>>
  const corrupt = await seal({ ...body, accounts: [rows[0], { ...rows[1], view: {} }] })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(corrupt))))
  render(<PaperAccountsPage focus="holdings" />)
  await screen.findByText('收据现金')
  expect(screen.getByText('已有状态报告；当前进程状态未知')).toBeInTheDocument()
  expect(screen.queryByText('在线')).not.toBeInTheDocument()
  await choose('冻结 Ridge 内部 Paper')
  expect(screen.getByText('该账户证据无法核验，资金、持仓与状态未知')).toBeInTheDocument()
  expect(screen.queryByText('收据现金')).not.toBeInTheDocument()
  expect(screen.queryByText('冻结候选')).not.toBeInTheDocument()
  await choose('低波内部 Paper')
  expect(screen.getByText('收据现金')).toBeInTheDocument()
})

it('displays prepared initial funding as configuration while all financial results remain unknown', async () => {
  const body = await paperAccountsFixture(), rows = body.accounts as Array<Record<string, unknown>>
  const original = rows[0].view as Record<string, unknown>
  const view = await seal({ ...original, target: null, lifecycle: { ...(original.lifecycle as Record<string, unknown>),
    state: 'PREPARED', process_state: 'NOT_STARTED', last_report_state: null, last_report_at: null } })
  const reply = await seal({ ...body, accounts: [{ ...rows[0], view }, rows[1]] })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(reply))))
  render(<PaperAccountsPage />)
  await screen.findByText('配置已准备，账户尚未创建')
  expect(screen.getByText('配置初始资金（非实际余额）')).toBeInTheDocument()
  expect(screen.getByText('尚无可核验的已完成实际会话；现金、持仓、净值和收益保持未知')).toBeInTheDocument()
  expect(screen.queryByText('收据现金')).not.toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /启动|恢复|交易/ })).not.toBeInTheDocument()
})

it('revokes old financials as soon as refresh starts and keeps them absent after an unavailable response', async () => {
  const body = await paperAccountsFixture(true)
  let resolve: ((response: Response) => void) | undefined
  const fetcher = vi.fn(async () => new Response(JSON.stringify(body)))
  vi.stubGlobal('fetch', fetcher)
  render(<PaperAccountsPage focus="holdings" />)
  await screen.findByText('收据净值')
  fetcher.mockImplementation(() => new Promise<Response>(done => { resolve = done }))
  fireEvent.click(screen.getByRole('button', { name: '刷新账户观察' }))
  expect(screen.queryByText('收据净值')).not.toBeInTheDocument()
  expect(screen.getByText('正在核对账户证据…')).toBeInTheDocument()
  await act(async () => { resolve?.(new Response('{}', { status: 503 })) })
  expect(screen.getByText('账户证据暂不可用，当前状态未知')).toBeInTheDocument()
  expect(screen.queryByText('收据净值')).not.toBeInTheDocument()
})

it('does not overlap polling requests while the prior response is still pending', async () => {
  vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] })
  const body = await paperAccountsFixture(true)
  const fetcher = vi.fn(async () => new Response(JSON.stringify(body)))
  vi.stubGlobal('fetch', fetcher)
  const page = render(<PaperAccountsPage />)
  await screen.findByText('收据净值')
  fetcher.mockImplementation(() => new Promise<Response>(() => {}))
  await act(async () => { await vi.advanceTimersByTimeAsync(45_000) })
  expect(fetcher).toHaveBeenCalledTimes(2)
  expect(screen.queryByText('收据净值')).not.toBeInTheDocument()
  page.unmount()
})

it('expires financial evidence independently of the next polling request', async () => {
  const body = await paperAccountsFixture(true, Date.now() - 29_000)
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(body))))
  render(<PaperAccountsPage focus="holdings" />)
  await screen.findByText('收据净值')
  await screen.findByText('账户观察已过期，当前状态未知', {}, { timeout: 2200 })
  expect(screen.queryByText('收据净值')).not.toBeInTheDocument()
})

it('expires only the older account when the fresh signed list and another account are still current', async () => {
  const now = Date.now(), body = await paperAccountsFixture(true, now), old = await paperAccountsFixture(true, now - 29_000)
  const rows = body.accounts as Array<Record<string, unknown>>, oldRows = old.accounts as Array<Record<string, unknown>>
  const reply = await seal({ ...body, accounts: [oldRows[0], rows[1]] })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(reply))))
  render(<PaperAccountsPage focus="holdings" />)
  await screen.findByText('收据净值')
  await screen.findByText('该账户观察已过期，资金、持仓与状态未知', {}, { timeout: 2200 })
  expect(screen.queryByText('收据净值')).not.toBeInTheDocument()
  await choose('冻结 Ridge 内部 Paper')
  expect(screen.getByText('factor-model-' + '7'.repeat(32))).toBeInTheDocument()
})

it('keeps unknown NAV and returns unknown and limits focus to the requested accounting section', async () => {
  const body = await paperAccountsFixture(true), rows = body.accounts as Array<Record<string, unknown>>
  const lowvol = rows[0].view as Record<string, unknown>, c = lowvol.latest_completed as Record<string, unknown>
  const view = await seal({ ...lowvol, latest_completed: { ...c, net_asset_value: null, forward_return: null } })
  const reply = await seal({ ...body, accounts: [{ ...rows[0], view }, rows[1]] })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(reply))))
  render(<PaperAccountsPage focus="fills" />)
  await screen.findByText('收据净值')
  expect(screen.getAllByText('尚无可报告值')).toHaveLength(2)
  expect(screen.getByText('模拟成交 1 / 1 项')).toBeInTheDocument()
  expect(screen.queryByText('实际模拟持仓 1 / 1 项')).not.toBeInTheDocument()
  expect(screen.queryByText('交易阻断 0 / 0 项')).not.toBeInTheDocument()
})

it.each([
  ['/paper', '账户总览'], ['/positions', '持仓与资金'], ['/orders', '委托与成交'], ['/risk', '风险与对账'],
])('routes %s to the selected read-only multi-account tab', async (route, tab) => {
  const body = await paperAccountsFixture()
  const catalog = { ...workflow, worker: { ...workflow.worker, state: 'INDEPENDENT_LOCAL_WORKBENCH' } }
  const fetcher = vi.fn(async (input: RequestInfo | URL) => {
    const path = String(input)
    const value = path.endsWith('/research/catalog') ? catalog
      : path.endsWith('/research/session') ? { configured: true, authenticated: true, user: 'test' }
      : path.endsWith('/research/paper-accounts') ? body : null
    return new Response(JSON.stringify(value), { status: value ? 200 : 404 })
  })
  vi.stubGlobal('fetch', fetcher)
  window.location.hash = `#${route}`
  render(<App />)
  await screen.findByRole('heading', { name: '模拟交易' })
  await screen.findByRole('combobox', { name: '模拟账户' })
  expect(screen.getByRole('tab', { name: tab })).toHaveAttribute('aria-selected', 'true')
  await waitFor(() => expect(fetcher.mock.calls.some(([path]) => String(path).endsWith('/research/paper-accounts'))).toBe(true))
  expect(fetcher.mock.calls.some(([path]) => /observed-paper|paper-snapshot|\/system$/.test(String(path)))).toBe(false)
  expect(screen.queryByRole('button', { name: /启动|恢复/ })).not.toBeInTheDocument()
})

it.each(['UNKNOWN', 'UNAVAILABLE'])('keeps an uncertain %s research mode unknown without enabling account controls', async state => {
  const body = await paperAccountsFixture()
  const catalog = { ...workflow, worker: { ...workflow.worker, state } }
  const fetcher = vi.fn(async (input: RequestInfo | URL) => {
    const path = String(input)
    const value = path.endsWith('/research/catalog') ? catalog
      : path.endsWith('/research/session') ? { configured: true, authenticated: true, user: 'test' }
      : path.endsWith('/research/paper-accounts') ? body : null
    return new Response(JSON.stringify(value), { status: value ? 200 : 404 })
  })
  vi.stubGlobal('fetch', fetcher)
  window.location.hash = '#/paper'
  render(<App />)
  await screen.findByText('研究状态未知')
  await screen.findByRole('combobox', { name: '模拟账户' })
  expect(screen.queryByRole('button', { name: /启动|恢复/ })).not.toBeInTheDocument()
  expect(fetcher.mock.calls.some(([path]) => /paper-snapshot|observed-paper|\/system$/.test(String(path)))).toBe(false)
})

it('requires a research session before requesting protected account observations', async () => {
  const fetcher = vi.fn(async (input: RequestInfo | URL) => {
    const path = String(input)
    const value = path.endsWith('/research/catalog') ? workflow : path.endsWith('/research/session')
      ? { configured: true, authenticated: false, user: null } : null
    return new Response(JSON.stringify(value), { status: value ? 200 : 404 })
  })
  vi.stubGlobal('fetch', fetcher)
  window.location.hash = '#/paper'
  render(<App />)
  await screen.findByRole('heading', { name: '模拟交易' })
  expect(await screen.findByText('请使用顶栏研究登录查看冻结账户')).toBeInTheDocument()
  expect(fetcher.mock.calls.some(([path]) => /paper-snapshot|paper-accounts|observed-paper/.test(String(path)))).toBe(false)
  expect(screen.queryByRole('button', { name: /启动|恢复/ })).not.toBeInTheDocument()
})
