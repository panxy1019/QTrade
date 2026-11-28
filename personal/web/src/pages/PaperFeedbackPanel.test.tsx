import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { PaperFeedbackPanel } from './PaperFeedbackPanel'
import { feedbackSnapshot } from '../research/paperFeedback.fixture'
import { checkedPaperAccount } from '../research/paperAccounts'
import { seal } from '../research/paperAccounts.fixture'

afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); vi.useRealTimers(); localStorage.clear() })
async function setup(completed = false) {
  const body = await feedbackSnapshot(completed), row = (body.accounts as Array<Record<string, unknown>>)[0]
  const accountView = await checkedPaperAccount((row.feedback as Record<string, unknown>).account_view)
  const fetcher = vi.fn(async (_input: RequestInfo | URL) => { void _input; return new Response(JSON.stringify(body)) })
  vi.stubGlobal('fetch', fetcher)
  const page = render(<PaperFeedbackPanel accountId="lowvol" accountView={accountView} />)
  return { body, accountView, fetcher, page }
}
it('shows original contracts on the same panel while no completed-session values remain unknown', async () => {
  await setup()
  await screen.findByText('original-frozen-run')
  expect(screen.getByText('已完成实际会话 0；累计净值、收益、回撤、换手、费用、拒单与缺价保持未知')).toBeInTheDocument()
  expect(screen.getByText('未知（原证据未包含）')).toBeInTheDocument()
  expect(screen.queryByText('末次实际净值')).not.toBeInTheDocument()
  expect(screen.queryByText(/SHA256/)).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: '保存本机研究记录' })).toBeDisabled()
  expect(screen.queryByRole('button', { name: /启动|恢复/ })).not.toBeInTheDocument()
})
it('records dated keep, retirement and new-experiment notes only for the current candidate', async () => {
  const { accountView, fetcher } = await setup()
  await screen.findByText('original-frozen-run')
  fireEvent.click(screen.getByRole('radio', { name: '新实验' }))
  fireEvent.change(screen.getByRole('textbox', { name: '研究记录理由' }), { target: { value: '先完成独立费用情景；没有前向收益结论' } })
  fireEvent.click(screen.getByRole('button', { name: '保存本机研究记录' }))
  expect(screen.getByText('先完成独立费用情景；没有前向收益结论')).toBeInTheDocument()
  const stored = JSON.parse(localStorage.getItem(`qtrade.paper-research-notes.v1.${accountView.account!.candidate_id}`)!)
  expect(stored[0]).toMatchObject({ decision: 'NEW_EXPERIMENT', account_action: false, admission_action: false, model_activation: false, latest_report_sha256: null })
  expect(stored[0].recorded_at).toBeTruthy()
  expect(fetcher).toHaveBeenCalledTimes(1)
  expect(fetcher.mock.calls.every(([path]) => String(path).endsWith('/paper-feedback'))).toBe(true)
})
it('shows dated cumulative metrics and all-receipt fees, then hides them on a failed new read', async () => {
  vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] })
  const { fetcher, page } = await setup(true)
  await screen.findByText('实际累计 1 个完成会话')
  expect(screen.getByText('全部成交累计费用（元）')).toBeInTheDocument()
  expect(screen.getByText('累计拒单')).toBeInTheDocument()
  fetcher.mockImplementation(async () => new Response('{}', { status: 503 }))
  await act(async () => { await vi.advanceTimersByTimeAsync(15_000) })
  await screen.findByText('前向反馈证据无法核验，累计指标未知')
  expect(screen.queryByText('累计净收益')).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: '保存本机研究记录' })).toBeDisabled()
  page.unmount()
})
it('never shows prior totals when the signed current feedback fails or belongs to another candidate', async () => {
  const body = await feedbackSnapshot(true), row = (body.accounts as Array<Record<string, unknown>>)[0]
  const original = row.feedback as Record<string, unknown>, accountView = await checkedPaperAccount(original.account_view)
  const failed = await seal({ ...original, state: 'EVIDENCE_UNAVAILABLE', contract_comparison: null, completed_sessions: null,
    performance: null, sessions: [], sessions_truncated: false })
  const response = await seal({ ...body, accounts: [{ ...row, feedback: failed }] })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(response))))
  render(<PaperFeedbackPanel accountId="lowvol" accountView={accountView} />)
  await screen.findByText('当前账户反馈需要人工核对；全部累计指标未知')
  expect(screen.queryByText('累计净收益')).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: '保存本机研究记录' })).toBeDisabled()
})
it('expires feedback independently of polling', async () => {
  vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] })
  const body = await feedbackSnapshot(true, Date.now() - 29_000), row = (body.accounts as Array<Record<string, unknown>>)[0]
  const accountView = await checkedPaperAccount((row.feedback as Record<string, unknown>).account_view)
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(body))))
  const page = render(<PaperFeedbackPanel accountId="lowvol" accountView={accountView} />)
  await screen.findByText('实际累计 1 个完成会话')
  await screen.findByText('前向反馈已过期，累计指标未知', {}, { timeout: 2200 })
  expect(screen.queryByText('累计净收益')).not.toBeInTheDocument()
  page.unmount(); vi.useRealTimers()
})
