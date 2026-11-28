import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { loadCurrentBars, loadCurrentQuality, loadCurrentSecurities, loadDailyDataStatus } from '../api/currentPlatform'
import { PlatformDataPage } from './PlatformDataPage'

vi.mock('../api/currentPlatform', () => ({ loadCurrentBars: vi.fn(), loadCurrentQuality: vi.fn(), loadCurrentSecurities: vi.fn(), loadDailyDataStatus: vi.fn() }))
vi.mock('../charts/ChartRenderer', () => ({ default: ({ option }: { option: unknown }) => <div data-testid="chart">{JSON.stringify(option)}</div> }))
vi.mock('antd', async importOriginal => {
  const original = await importOriginal<typeof import('antd')>()
  return { ...original, Select: (props: { 'aria-label': string; value: string; options: {value: string; label: string}[]; onChange: (value: string) => void }) =>
    <select aria-label={props['aria-label']} value={props.value} onChange={event => props.onChange(event.target.value)}>{props.options.map(option => <option value={option.value} key={option.value}>{option.label}</option>)}</select> }
})
const status = { data_state: 'CURRENT', heartbeat: { state: 'FRESH' }, current: { version_id: 'version1', data_end: '2026-11-02', universe_count: 4422,
  qualified_at: '2026-11-03T02:00:14Z', daily_counts: { score_eligible: 4014 }, current_session_quality: { passed: true } },
  health: { state: 'WAITING', expected_complete_day: '2026-11-02' } }
const security = { instrument: 'SH600000', name: '浦发银行', date: '2026-11-02', candidate: true, list_state: 'LISTED', tradestatus: '1', is_st: '0',
  score_eligible: true, train_eligible: false, buy_eligible: true, sell_eligible: true, limit_up: 11.02, limit_down: 9.02,
  t_plus_one: true, limit_rule: 'NORMAL', ipo_date: '1999-01-01', delist_date: null, exclusion_reasons: [] }
const quality = { data_end: '2026-11-02', state: 'PASSED', historical_pit_certified: false,
  daily_counts: { candidate: 4234, score_eligible: 4014, buy_eligible: 4010, sell_eligible: 4220, exclusion_reasons: { SUSPENDED: 4, RAW_OBSERVATION_MISSING: 188 } },
  current_session_quality: { price_pair_or_confirmed_suspension_count: 4234, suspended_count: 4, missing_status_count: 0, missing_price_basis_count: 0 } }
const row = { ...security, date: '2026-10-30', open: 9.98, high: 10.04, low: 9.9, close: 10.02, volume: 100, amount: 1000 }
const missing = { ...row, date: '2026-11-02', open: null, high: null, low: null, close: null, volume: null, amount: null }
beforeEach(() => {
  vi.mocked(loadDailyDataStatus).mockResolvedValue(status as never)
  vi.mocked(loadCurrentQuality).mockResolvedValue(quality as never)
  vi.mocked(loadCurrentSecurities).mockImplementation(async (_query, offset) => ({ items: [security], total: 21, offset, limit: 20, data_end: '2026-11-02' } as never))
  vi.mocked(loadCurrentBars).mockImplementation(async (instrument, adjust) => ({ instrument, adjust, data_end: '2026-11-02', items: [row, missing] } as never))
})
afterEach(() => { cleanup(); vi.resetAllMocks() })

it('shows verified counts, queries a security and preserves gaps in the chart', async () => {
  render(<PlatformDataPage />)
  expect(await screen.findByText('4,422')).toBeInTheDocument()
  expect(screen.getByText('4,014')).toBeInTheDocument()
  fireEvent.click(await screen.findByRole('button', { name: /浦发银行/ }))
  const chart = await screen.findByTestId('chart')
  const option = JSON.parse(chart.textContent ?? '{}')
  expect(option.series[0].data).toEqual([[9.98, 10.02, 9.9, 10.04], null])
  expect(option.series[1].data).toEqual([100, null])
  expect(screen.getByText(/收盘 —/)).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('复权方式'), { target: { value: 'hfq' } })
  await waitFor(() => expect(loadCurrentBars).toHaveBeenCalledWith('SH600000', 'hfq', expect.any(AbortSignal)))
})

it('paginates, searches, and presents explicit quality exclusions', async () => {
  render(<PlatformDataPage />)
  await screen.findByRole('button', { name: /浦发银行/ })
  fireEvent.click(screen.getByRole('button', { name: '下一页' }))
  await waitFor(() => expect(loadCurrentSecurities).toHaveBeenCalledWith('', 20, expect.any(AbortSignal)))
  fireEvent.change(screen.getByLabelText('证券代码或名称'), { target: { value: '600000' } })
  fireEvent.click(screen.getByRole('button', { name: '搜索' }))
  await waitFor(() => expect(loadCurrentSecurities).toHaveBeenCalledWith('600000', 0, expect.any(AbortSignal)))
  fireEvent.click(screen.getByRole('tab', { name: '质量与缺口' }))
  const panel = await screen.findByRole('tabpanel', { name: '质量与缺口' })
  expect(within(panel).getByText(/候选 4,234 只/)).toBeInTheDocument()
  expect(within(panel).getByText('原始行情缺失')).toBeInTheDocument()
  expect(within(panel).getByText('停牌')).toBeInTheDocument()
})

it('does not show a prior chart when the requested adjustment fails', async () => {
  vi.mocked(loadCurrentBars).mockImplementation(async (instrument, adjust) => {
    if (adjust === 'hfq') throw new Error('行情暂不可用')
    return { instrument, adjust, data_end: '2026-11-02', items: [row] } as never
  })
  render(<PlatformDataPage />)
  fireEvent.click(await screen.findByRole('button', { name: /浦发银行/ }))
  await screen.findByTestId('chart')
  fireEvent.change(screen.getByLabelText('复权方式'), { target: { value: 'hfq' } })
  expect(await screen.findByText('行情暂不可用')).toBeInTheDocument()
  expect(screen.queryByTestId('chart')).not.toBeInTheDocument()
})

it('keeps a full page of securities in a bounded scroll region and lets search wrap', async () => {
  vi.mocked(loadCurrentSecurities).mockResolvedValue({
    items: Array.from({ length: 20 }, (_, index) => ({ ...security, instrument: `SH${String(600000 + index)}` })),
    total: 4422, offset: 0, limit: 20, data_end: '2026-11-02',
  } as never)
  const { container } = render(<PlatformDataPage />)
  expect(await screen.findAllByRole('button', { name: /浦发银行/ })).toHaveLength(20)
  const body = container.querySelector('.ant-table-body')
  expect(body).toHaveStyle({ maxHeight: '340px', overflowY: 'scroll', overflowX: 'auto' })
  expect(screen.getByRole('search', { name: '证券搜索' })).toHaveStyle({ flexWrap: 'wrap' })
  expect(screen.getByLabelText('证券代码或名称').closest('.ant-input-affix-wrapper')).toHaveStyle({ minWidth: '0' })
  expect(screen.getByRole('button', { name: '下一页' })).toBeEnabled()
})


it('shows the retained qualified version while behind without querying stale market data', async () => {
  vi.mocked(loadDailyDataStatus).mockResolvedValue({ ...status, data_state: 'BEHIND_TARGET',
    health: { state: 'RUNNING', target_day: '2026-11-03', expected_complete_day: '2026-11-04',
      progress_target_day: '2026-11-03',
      progress: { completed: 1175, total: 4423 } } } as never)
  render(<PlatformDataPage />)
  expect(await screen.findByText('4,422')).toBeInTheDocument()
  expect(screen.getByText('2026-11-02')).toBeInTheDocument()
  expect(screen.getByText('日更尚未追齐')).toBeInTheDocument()
  expect(screen.getByText('历史版本通过，日更未追齐')).toBeInTheDocument()
  expect(loadCurrentSecurities).not.toHaveBeenCalled()
  expect(loadCurrentQuality).not.toHaveBeenCalled()
  expect(loadCurrentBars).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('tab', { name: '更新记录' }))
  expect(await screen.findByText('最近合格版截至：2026-11-02')).toBeInTheDocument()
  expect(screen.getByText('采集进度：1,175 / 4,423')).toBeInTheDocument()
  expect(screen.getByText('采集目标日：2026-11-03')).toBeInTheDocument()
})

it('does not display an unverified retained version as qualified', async () => {
  vi.mocked(loadDailyDataStatus).mockResolvedValue({ ...status, data_state: 'UNVERIFIED' } as never)
  render(<PlatformDataPage />)
  await screen.findByText('暂无可核验的当前数据')
  expect(screen.queryByText('4,422')).not.toBeInTheDocument()
  expect(screen.queryByText('2026-11-02')).not.toBeInTheDocument()
  expect(loadCurrentSecurities).not.toHaveBeenCalled()
  expect(loadCurrentQuality).not.toHaveBeenCalled()
})

it('retains qualified data with an explicit unknown calendar boundary', async () => {
  vi.mocked(loadDailyDataStatus).mockResolvedValue({ ...status, data_state: 'CALENDAR_UNAVAILABLE',
    health: { state: 'WAITING_CALENDAR_VERSION', target_day: null,
      expected_complete_day: null } } as never)
  render(<PlatformDataPage />)
  expect(await screen.findByText('最新应完成日未知')).toBeInTheDocument()
  expect(screen.getByText('4,422')).toBeInTheDocument()
  expect(screen.getByText('2026-11-02')).toBeInTheDocument()
  expect(screen.getByText('历史版本通过，应完成日未知')).toBeInTheDocument()
  expect(loadCurrentSecurities).not.toHaveBeenCalled()
  expect(loadCurrentQuality).not.toHaveBeenCalled()
  expect(loadCurrentBars).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('tab', { name: '更新记录' }))
  expect(await screen.findByText('采集状态：等待日历版本')).toBeInTheDocument()
})

it('keeps undated prior success out of the blocked target progress', async () => {
  vi.mocked(loadDailyDataStatus).mockResolvedValue({ ...status, data_state: 'BEHIND_TARGET',
    health: { state: 'BLOCKED', target_day: '2026-11-06', expected_complete_day: '2026-11-06',
      progress: { completed: 4423, total: 4423, phase: 'QUALIFIED' } } } as never)
  render(<PlatformDataPage />)
  await screen.findByText('日更尚未追齐')
  fireEvent.click(screen.getByRole('tab', { name: '更新记录' }))
  expect(await screen.findByText('采集进度：未知')).toBeInTheDocument()
  expect(screen.getByText(/最近报告进度日期：未绑定/)).toBeInTheDocument()
  expect(screen.queryByText('采集进度：4,423 / 4,423')).not.toBeInTheDocument()
})

it('labels a stale heartbeat as a last report and keeps invalid progress unknown', async () => {
  vi.mocked(loadDailyDataStatus).mockResolvedValue({ ...status, data_state: 'BEHIND_TARGET',
    heartbeat: { state: 'STALE' }, health: { state: 'RUNNING', expected_complete_day: '2026-11-04',
      progress: { completed: 5000, total: 4423 } } } as never)
  render(<PlatformDataPage />)
  expect(await screen.findByText('采集心跳已过期，当前运行状态未核验')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('tab', { name: '更新记录' }))
  expect(await screen.findByText('采集状态：上次报告：正在采集；当前状态未核验')).toBeInTheDocument()
  expect(screen.getByText('采集进度：未知')).toBeInTheDocument()
  expect(loadCurrentSecurities).not.toHaveBeenCalled()
})
