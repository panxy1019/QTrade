import { cleanup, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { PlatformOverviewPage } from './PlatformOverviewPage'
import { PlatformMonitorPage } from './PlatformMonitorPage'
import { PlatformPaperPage } from './PlatformPaperPage'

const context = vi.hoisted(() => ({
  platform: {} as Record<string, unknown>,
  paper: { value: null as unknown, error: null as string | null },
  authenticated: true,
}))
vi.mock('../hooks/useCurrentPlatform', () => ({ useCurrentPlatform: () => context.platform }))
vi.mock('../hooks/useReadOnlySnapshot', () => ({ useReadOnlySnapshot: () => context.paper }))
vi.mock('../components/ResearchWorkflowProvider', () => ({ useResearchWorkflow: () => ({ session: { authenticated: context.authenticated } }) }))
vi.mock('./PaperFeedbackPanel', () => ({ PaperFeedbackPanel: () => <span>历史账户反馈</span> }))
vi.mock('../components/JsonExportButton', () => ({ JsonExportButton: () => <span>下载账户记录</span> }))

const unavailable = () => ({ value: null, error: '暂不可读' })
const status = { data_state: 'CURRENT', current: { data_end: '2026-11-02', universe_count: 4422,
  daily_counts: { score_eligible: 4014 } }, heartbeat: { state: 'FRESH' },
  health: { state: 'WAITING', heartbeat_at: '2026-11-03T02:00:00Z', expected_complete_day: '2026-11-02', last_error: null } }
const account = { signal_kind: 'FACTOR_RIDGE', instruments: ['SH600000', 'SH600001', 'SH600002', 'SH600003', 'SH600004'], planned_initial_cash: '100000' }
const lifecycle = { state: 'REPORTED', process_state: 'UNKNOWN', reconciliation_required: false, last_report_state: 'OBSERVED', last_report_at: '2026-11-03T02:00:00Z', terminal_reason: null }
const view = { account, lifecycle, target: null, latest_completed: null }
const snapshot = (v: unknown) => ({ accounts: [{ id: 'original', label: '原冻结账户', view: v, error: null }] })

beforeEach(() => {
  context.authenticated = true
  context.paper = { value: null, error: null }
  context.platform = { session: { authenticated: true }, data: unavailable(), catalog: unavailable(), health: unavailable(), jobs: unavailable(), paper: unavailable() }
})
afterEach(() => { cleanup(); vi.restoreAllMocks() })
const page = (element: React.ReactNode, path = '/') => render(<MemoryRouter initialEntries={[path]}>{element}</MemoryRouter>)

it('overview shows accepted 4422 data and opens the selected general job', () => {
  context.platform = { ...context.platform, data: { value: status, error: null }, jobs: { value: [{ job_id: 'abc123456789', state: 'COMPLETE', spec: { model_id: 'ridge' }, submitted_at: '2026-11-03T02:00:00Z' }], error: null } }
  page(<PlatformOverviewPage />)
  expect(screen.getByText('4,422')).toBeInTheDocument()
  expect(screen.getByText('4,014')).toBeInTheDocument()
  expect(screen.getByText('数据截至 2026-11-02')).toBeInTheDocument()
  expect(screen.getByRole('link', { name: /研究 abc12345/ })).toHaveAttribute('href', '/experiments?job=abc123456789')
  expect(screen.getByText('数据：已验收')).toBeInTheDocument()
})

it('overview and monitor show unknown rather than default normal or zero for unavailable sources', () => {
  const rendered = page(<PlatformOverviewPage />)
  expect(screen.getByText('部分状态暂不可读')).toBeInTheDocument()
  expect(screen.getAllByText('未知').length).toBeGreaterThanOrEqual(4)
  expect(screen.getByText('研究执行器：未知')).toBeInTheDocument()
  expect(screen.queryByText('NORMAL')).not.toBeInTheDocument()
  expect(screen.queryByText(/当前进行中 0|归档未执行 0|历史失败 0/)).not.toBeInTheDocument()
  rendered.unmount()
  page(<PlatformMonitorPage />)
  expect(screen.getAllByText('未知').length).toBeGreaterThanOrEqual(4)
  expect(screen.queryByText('NORMAL')).not.toBeInTheDocument()
  expect(screen.queryByText('0 项等待，0 项失败')).not.toBeInTheDocument()
  expect(screen.queryByText(/当前已领取 0|当前等待 0|归档未执行 0/)).not.toBeInTheDocument()
  const research = screen.getByText('研究执行器').closest('tr')
  expect(research && within(research).getByText('未知')).toBeInTheDocument()
})

it('counts only current queue work and retains archived pending, completed and failed history', () => {
  const archive_context = { read_only: true, eligible_for_current_worker: false,
    source_profile_sha256: '6bc92801cb078d0a72277fe7ec2bd470b682b40f23e3bfd3a618ba30204941a9' }
  const job = { state: 'QUEUED', spec: { model_id: 'ridge' }, status: null,
    submitted_at: '2026-11-03T02:00:00Z' }
  const archivedIds = ['47b4769a4c295f15632e92c6babdbd91', 'a711463f5d7e87438b3f81eb2d7d7521',
    '315dff461675f92decadc169f4b48624', '867ccc475bb640e287d5abb28610f01e']
  const jobs = [{ ...job, job_id: 'current-queued' },
    ...archivedIds.map(job_id => ({ ...job, job_id, archive_context })),
    ...Array.from({ length: 3 }, (_, index) => ({ ...job, job_id: `failed-${index}`, state: 'FAILED', archive_context })),
    ...Array.from({ length: 39 }, (_, index) => ({ ...job, job_id: `complete-${index}`, state: 'COMPLETE', archive_context }))]
  const original = JSON.stringify(jobs)
  context.platform = { ...context.platform, jobs: { value: jobs, error: null } }
  const rendered = page(<PlatformOverviewPage />)
  expect(screen.getByText('39')).toBeInTheDocument()
  expect(screen.getByText('当前进行中 1 · 归档未执行 4 · 历史失败 3')).toBeInTheDocument()
  expect(screen.getAllByText('归档只读 · 未执行（当前执行器不领取）')).toHaveLength(4)
  expect(screen.getByText('已排队')).toBeInTheDocument()
  expect(screen.getByText('归档只读 · 执行失败，无有效完成收益')).toBeInTheDocument()
  rendered.unmount()
  page(<PlatformMonitorPage />)
  expect(screen.getByText('当前已领取 0 · 当前等待 1 · 归档未执行 4 · 历史完成 39 · 历史失败 3')).toBeInTheDocument()
  expect(JSON.stringify(jobs)).toBe(original)
})

it('paper displays original authorization and leaves missing cash and holdings unknown', () => {
  context.paper = { value: snapshot(view), error: null }
  page(<PlatformPaperPage />)
  expect(screen.getByText('原授权证券')).toBeInTheDocument()
  expect(screen.getByText(/100,000 元（非当前余额）/)).toBeInTheDocument()
  expect(screen.getByText('尚无可核验的已完成前向会话；现金、持仓和净值保持未知')).toBeInTheDocument()
  expect(screen.queryByText('0.00')).not.toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /恢复|下单|启动/ })).not.toBeInTheDocument()
})

it('links to both active dashboards before the archived account login', () => {
  context.authenticated = false
  page(<PlatformPaperPage />, '/paper')
  expect(screen.getByRole('link', { name: '打开 Top20 看板' })).toHaveAttribute('href', '/dashboards/top20/')
  expect(screen.getByRole('link', { name: '打开个人量化看板' })).toHaveAttribute('href', '/dashboards/personal/')
  expect(screen.getByRole('heading', { name: '历史冻结账户' })).toBeInTheDocument()
})

it('shows actual completed cash but does not invent a missing net asset value or return', () => {
  context.paper = { value: snapshot({ ...view, latest_completed: { session: '2026-11-02', observed_at: '2026-11-03T02:00:00Z', cash: '96000', net_asset_value: null,
    forward_return: null, turnover: null, fees: '2', holdings: [], orders: [], fills: [], blocked: [] } }), error: null }
  page(<PlatformPaperPage />)
  expect(screen.getByText('96,000')).toBeInTheDocument()
  expect(screen.getByText('2')).toBeInTheDocument()
  const navLabel = screen.getByText('净值（元）').closest('.ant-descriptions-item')
  expect(navLabel && within(navLabel as HTMLElement).getByText('未知')).toBeInTheDocument()
  const returnLabel = screen.getByText('当日净收益').closest('.ant-descriptions-item')
  expect(returnLabel && within(returnLabel as HTMLElement).getByText('未知')).toBeInTheDocument()
})

it('monitor shows latest accepted date but does not claim absent worker or account is normal', () => {
  context.platform = { ...context.platform, data: { value: status, error: null } }
  page(<PlatformMonitorPage />)
  expect(screen.getAllByText('2026-11-02')).toHaveLength(2)
  expect(screen.getByText('等待下一已完成交易日')).toBeInTheDocument()
  expect(screen.getAllByText('未知').length).toBeGreaterThanOrEqual(2)
  expect(screen.queryByText('NORMAL')).not.toBeInTheDocument()
})
