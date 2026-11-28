import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ReactNode } from 'react'
import { useLocation } from 'react-router-dom'
import App from './App'

const state = vi.hoisted(() => ({ worker: 'ISOLATED_GENERAL_RESEARCH', error: null as string | null }))
vi.mock('./components/ResearchWorkflowProvider', () => ({
  ResearchWorkflowProvider: ({ children }: { children: ReactNode }) => <>{children}</>,
  useResearchWorkflow: () => ({ catalog: state.worker ? { worker: { state: state.worker } } : null, error: state.error }),
}))
vi.mock('./components/ResearchSessionControl', () => ({ ResearchSessionControl: () => <span>研究登录</span> }))
function Page({ name }: { name: string }) {
  const location = useLocation()
  return <div data-testid="active-page">{name} {location.pathname}{location.search}</div>
}
vi.mock('./pages/PlatformOverviewPage', () => ({ PlatformOverviewPage: () => <Page name="总览" /> }))
vi.mock('./pages/PlatformDataPage', () => ({ PlatformDataPage: () => <Page name="数据中心" /> }))
vi.mock('./pages/ResearchLibraryPage', () => ({ ResearchLibraryPage: () => <Page name="研究库" /> }))
vi.mock('./pages/ResearchResultsPage', () => ({ ResearchWorkspacePage: () => <Page name="研究工作台" />, ResearchResultsPage: () => <Page name="实验与回测" /> }))
vi.mock('./pages/PlatformPaperPage', () => ({ PlatformPaperPage: () => <Page name="模拟交易" /> }))
vi.mock('./pages/PlatformMonitorPage', () => ({ PlatformMonitorPage: () => <Page name="系统状态" /> }))

beforeEach(() => { window.location.hash = '#/'; state.worker = 'ISOLATED_GENERAL_RESEARCH'; state.error = null })
afterEach(() => { cleanup(); vi.restoreAllMocks() })

describe('七入口与历史链接', () => {
  it('shows seven primary entries and each navigates to its matching page', async () => {
    render(<App />)
    const menu = screen.getByRole('menu')
    const entries = ['总览', '数据中心', '研究库', '研究工作台', '实验与回测', '模拟交易', '系统状态']
    expect(within(menu).getAllByRole('menuitem')).toHaveLength(7)
    for (const name of entries) {
      fireEvent.click(within(menu).getByRole('menuitem', { name: new RegExp(name + '$') }))
      await waitFor(() => expect(screen.getByTestId('active-page')).toHaveTextContent(name))
    }
    expect(screen.getByText('实盘关闭')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /历史档案/ })).toHaveAttribute('href', '#/archive')
  })

  it.each([
    ['/market?job=abc', '/data?job=abc'],
    ['/strategies?job=abc', '/library?job=abc&tab=policies'],
    ['/models?tab=custom&job=abc', '/library?tab=custom&job=abc'],
    ['/backtest?job=abc', '/experiments?job=abc'],
    ['/archive?job=abc', '/experiments?job=abc&scope=history'],
    ['/signals?job=abc', '/paper?job=abc&tab=signals'],
    ['/positions?job=abc', '/paper?job=abc&tab=holdings'],
    ['/orders?job=abc', '/paper?job=abc&tab=fills'],
    ['/risk?job=abc', '/paper?job=abc&tab=risk'],
  ])('redirects %s to %s and preserves job selection', async (oldPath, target) => {
    window.location.hash = '#' + oldPath
    render(<App />)
    await waitFor(() => expect(window.location.hash).toBe('#' + target))
    expect(await screen.findByTestId('active-page')).toHaveTextContent(target)
  })

  it.each(['ISOLATED_GENERAL_RESEARCH', 'INDEPENDENT_LOCAL_WORKBENCH'])('recognizes general mode %s', mode => {
    state.worker = mode
    render(<App />)
    expect(screen.getByText('Qlib 研究')).toBeInTheDocument()
    expect(screen.getByText('统一A股 · 真实任务与结果')).toBeInTheDocument()
    expect(screen.queryByText('研究状态未知')).not.toBeInTheDocument()
  })

  it('keeps unverified research mode unknown and redirects unknown paths', async () => {
    state.worker = ''; state.error = 'unavailable'; window.location.hash = '#/unrecognized'
    render(<App />)
    expect(screen.getByText('研究状态未知')).toBeInTheDocument()
    expect(screen.getByText('研究服务暂不可核验')).toBeInTheDocument()
    await waitFor(() => expect(window.location.hash).toBe('#/'))
  })
})
