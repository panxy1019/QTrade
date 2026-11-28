import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { ObservedPaperPage } from './ObservedPaperPage'
import { completedView, preparedView } from '../research/observedPaper.fixture'
import { paperAccountsFixture } from '../research/paperAccounts.fixture'
import workflow from '../test/fixtures/qlib-workflow.json'
import App from '../App'

afterEach(() => { vi.unstubAllGlobals(); window.location.hash = '#/' })

it('shows prepared configuration without claiming a real balance or offering account controls', async () => {
  const body = await preparedView()
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(body))))
  render(<ObservedPaperPage />)
  await screen.findByText('配置已准备，账户尚未创建')
  expect(screen.getByText('配置初始资金（非实际余额）')).toBeInTheDocument()
  expect(screen.getByText('尚无可核验的已完成实际会话；现金、持仓、净值和收益保持未知')).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /启动|恢复|交易/ })).not.toBeInTheDocument()
})

it('clears a previous completed receipt when refresh becomes unavailable', async () => {
  const body = await completedView()
  const fetcher = vi.fn(async () => new Response(JSON.stringify(body)))
  vi.stubGlobal('fetch', fetcher)
  render(<ObservedPaperPage focus="holdings" />)
  await screen.findByText('最后完成会话 2026-10-28（该日收据）')
  expect(screen.getByText('已有状态报告；当前进程状态未知')).toBeInTheDocument()
  fetcher.mockImplementation(async () => new Response('{}', { status: 503 }))
  fireEvent.click(screen.getByRole('button', { name: '刷新账户观察' }))
  await screen.findByText('账户证据暂不可用，当前状态未知')
  expect(screen.queryByText('收据净值')).not.toBeInTheDocument()
})

it('routes isolated local paper to the reader and never loads the legacy account snapshot', async () => {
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
  window.location.hash = '#/paper'
  render(<App />)
  await screen.findByText('有历史报告，当前进程未知')
  await waitFor(() => expect(fetcher.mock.calls.some(([path]) => String(path).endsWith('/research/paper-accounts'))).toBe(true))
  expect(fetcher.mock.calls.some(([path]) => /paper-snapshot|\/system$|\/health$/.test(String(path)))).toBe(false)
  expect(screen.queryByRole('button', { name: /启动|恢复/ })).not.toBeInTheDocument()
})
