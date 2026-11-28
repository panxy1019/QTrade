import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { PredeclaredStudyResults } from './PredeclaredStudyResults'
import { studyView } from '../research/predeclaredStudies.fixture'
import { seal } from '../research/observedPaper.fixture'

type Doc = Record<string, unknown>
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); vi.useRealTimers() })
it('shows all declared cases in separate groups, negative valid results, frozen pins and constant IC warning', async () => {
  const body = await studyView(), fetcher = vi.fn(async () => new Response(JSON.stringify(body)))
  vi.stubGlobal('fetch', fetcher)
  render(<PredeclaredStudyResults />)
  await screen.findByText('低波预声明成本敏感性')
  expect(screen.getAllByText('机械零成本')).toHaveLength(2)
  expect(screen.getAllByText('原成本受控基线')).toHaveLength(2)
  expect(screen.getAllByText('双倍成本压力')).toHaveLength(2)
  expect(screen.getByText('本轮预测仍为常数；没有可区分的排序信号')).toBeInTheDocument()
  expect(screen.getByText('未定义 / 未定义')).toBeInTheDocument()
  expect(screen.getByText('-2.0000%')).toBeInTheDocument()
  expect(screen.getByText('valid 净组合：16 个会话')).toBeInTheDocument()
  expect(screen.getByText('lowvol_parent_spec')).toBeInTheDocument()
  expect(screen.getByText('alpha_baseline_spec')).toBeInTheDocument()
  expect(screen.getByText('这是有日期的已观察研究快照，不是新的未见检验或前向收益')).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /运行|启动|恢复|交易/ })).not.toBeInTheDocument()
  expect(fetcher).toHaveBeenCalledTimes(1)
})
it('shows missing and failed results as unknown while preserving the failed case and its original reason', async () => {
  const body = await studyView(), report = body.report as Doc, costs = report.costs as Doc[]
  costs[2] = { ...costs[2], state: 'FAILED', metrics: { total_return_net: null, max_drawdown: null, mean_daily_turnover: null, total_fees: null }, executed_sessions: null, failure_reason: 'ARCHIVE_REJECTED' }
  report.alpha = null
  const reply = await seal({ ...body, report: await seal(report) })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(reply))))
  render(<PredeclaredStudyResults />)
  await screen.findByText('ARCHIVE_REJECTED')
  expect(screen.getByText('失败（保留原因）')).toBeInTheDocument()
  expect(screen.getByText('新配方结果尚不可核验，诊断与 valid 组合结果保持未知')).toBeInTheDocument()
  expect(screen.getAllByText('未知').length).toBeGreaterThanOrEqual(5)
})
it.each(['NOT_CONFIGURED', 'EVIDENCE_UNAVAILABLE'])('keeps %s blank of prior research numbers', async state => {
  const body = await studyView(), reply = await seal({ ...body, state, report: null })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(reply))))
  render(<PredeclaredStudyResults />)
  await screen.findByText(state === 'NOT_CONFIGURED' ? '尚未配置固定研究报告；结果未知' : '固定研究报告证据不可核验；全部结果未知，未使用旧成功报告')
  expect(screen.queryByText('低波预声明成本敏感性')).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: /导出原研究摘要/ })).toBeDisabled()
})
it('revokes previous results while refreshing, then keeps failure visible with no fallback', async () => {
  const body = await studyView()
  let resolve: ((reply: Response) => void) | undefined
  const fetcher = vi.fn(async () => new Response(JSON.stringify(body)))
  vi.stubGlobal('fetch', fetcher)
  render(<PredeclaredStudyResults />)
  await screen.findByText('低波预声明成本敏感性')
  fetcher.mockImplementation(() => new Promise<Response>(done => { resolve = done }))
  fireEvent.click(screen.getByRole('button', { name: '刷新预声明结果' }))
  expect(screen.queryByText('低波预声明成本敏感性')).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: /导出原研究摘要/ })).toBeDisabled()
  await act(async () => { resolve?.(new Response('{}', { status: 503 })) })
  expect(screen.getByText('预声明研究报告无法核验，结果未知')).toBeInTheDocument()
  expect(screen.queryByText('-2.0000%')).not.toBeInTheDocument()
})
it('retains the explicitly dated immutable snapshot until a requested reread', async () => {
  const body = await studyView()
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(body))))
  render(<PredeclaredStudyResults />)
  await screen.findByText('低波预声明成本敏感性')
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  await act(async () => { await vi.advanceTimersByTimeAsync(60_000) })
  expect(screen.getByText('低波预声明成本敏感性')).toBeInTheDocument()
})
