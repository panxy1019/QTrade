import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { UnifiedDailyStatus } from './UnifiedDailyStatus'
import { checkedDailyDataStatus } from '../api/dataService'

function fixture() {
  return { schema_version: 'qtrade.unified-daily-status.v1', checked_at: '2026-11-02T10:00:00Z',
    mode: 'data_only', read_only: true, live_trading_enabled: false, historical_pit_certified: false,
    external_order_transmission: false, paper_authority: false,
    heartbeat: { state: 'FRESH', age_seconds: 10, ttl_seconds: 60 }, data_state: 'CURRENT',
    health: { state: 'WAITING', heartbeat_at: '2026-11-02T09:59:50Z', target_day: '2026-11-02',
      progress_target_day: '2026-11-02',
      expected_complete_day: '2026-11-02', last_qualified_day: '2026-11-02',
      current_version_id: 'accepted-daily', consecutive_failures: 0, last_error: null,
      progress: { completed: 4423, total: 4423, failed: 0, phase: 'QUALIFIED' } },
    current: { version_id: 'accepted-daily', data_end: '2026-11-02', universe_count: 4422,
      qualified_at: '2026-11-02T09:59:00Z', daily_counts: { candidates: 4200, score_eligible: 4100,
        buy_eligible: 4000, sell_eligible: 4199 } },
    catalog: { universe_count: 4422, directory_count: 5564 }, issues: [] }
}
function ok(value: unknown) { return { ok: true, json: async () => value } }
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks() })

describe('unified daily service status', () => {
  it.each([
    ['WAITING_VENDOR', '等待供应商会话'], ['WAITING_SOURCE', '等待目标日行情'],
    ['WAITING_DAILY_BUDGET', '等待次日请求额度'],
    ['BLOCKED_PROVIDER_OR_TRANSPORT_STOP', '供应商或传输已停止'],
  ])('renders continuous state %s', async (state, label) => {
    const value = { ...fixture(), health: { ...fixture().health, state } }
    expect(checkedDailyDataStatus(value).health?.state).toBe(state)
    vi.stubGlobal('fetch', vi.fn(async () => ok(value)))
    render(<UnifiedDailyStatus />)
    await screen.findByText(`${label} · 心跳实时 · 合格尾日已覆盖最新应完日`)
  })
  it.each([
    ['WAITING_CALENDAR_VERSION', '等待日历版本'],
    ['WAITING_RETIRED_POLICY_VERSION', '等待退休股年度政策'],
  ])('keeps the qualified version visible at %s', async (state, label) => {
    const value = { ...fixture(), data_state: 'CALENDAR_UNAVAILABLE', health: { ...fixture().health,
      state, target_day: null, expected_complete_day: null } }
    expect(checkedDailyDataStatus(value).current?.version_id).toBe('accepted-daily')
    vi.stubGlobal('fetch', vi.fn(async () => ok(value)))
    const { container } = render(<UnifiedDailyStatus />)
    await screen.findByText(`${label} · 心跳实时 · 最新应完成日未知`)
    expect(screen.getByText('accepted-daily')).toBeInTheDocument()
    expect(container.querySelector('.ant-alert-success')).toBeNull()
    expect(() => checkedDailyDataStatus({ ...value, health: { ...value.health,
      state: 'WAITING' } })).toThrow('应完成日未知状态不可核验')
  })
  it('does not turn inherited qualified progress into current blocked-day completion', async () => {
    const value = { ...fixture(), data_state: 'BEHIND_TARGET', health: { ...fixture().health,
      state: 'BLOCKED', target_day: '2026-11-06', progress_target_day: '2026-11-02' } }
    vi.stubGlobal('fetch', vi.fn(async () => ok(value)))
    render(<UnifiedDailyStatus />)
    await screen.findByText('已阻塞 · 心跳实时 · 合格尾日落后')
    expect(screen.getByText('未知 / 未知；失败 未知')).toBeInTheDocument()
    expect(screen.getByText('4423 / 4423；日期 2026-11-02')).toBeInTheDocument()
    expect(screen.queryByText('日线独立验收通过')).not.toBeInTheDocument()
  })
  it('keeps planned stocks, data pairs including benchmark and qualified rows distinct', async () => {
    const fetcher = vi.fn(async () => ok(fixture()))
    vi.stubGlobal('fetch', fetcher)
    render(<UnifiedDailyStatus />)
    await screen.findByText('等待下一会话 · 心跳实时 · 合格尾日已覆盖最新应完日')
    expect(screen.getByText('4423 / 4423；失败 0')).toBeInTheDocument()
    expect(screen.getAllByText('4422')).toHaveLength(2)
    expect(screen.getByText('候选 4200 / 可评分 4100 / 可买 4000 / 可卖 4199')).toBeInTheDocument()
    expect(screen.getByText('未知（服务未分项发布）')).toBeInTheDocument()
    expect(fetcher).toHaveBeenCalledWith('/api/data-service', expect.objectContaining({ cache: 'no-store' }))
    expect(screen.getByText(/研究任务仍以所选冻结版本为准/)).toBeInTheDocument()
  })
  it('shows absent initial versions and stale heartbeats without a green success', async () => {
    const value = { ...fixture(), heartbeat: { state: 'STALE', age_seconds: 120, ttl_seconds: 60 },
      data_state: 'NO_QUALIFIED_CURRENT', current: null, catalog: null,
      health: { ...fixture().health, state: 'RUNNING' }, issues: ['CURRENT_MISSING', 'CATALOG_MISSING'] }
    vi.stubGlobal('fetch', vi.fn(async () => ok(value)))
    const { container } = render(<UnifiedDailyStatus />)
    await screen.findByText('采集中 · 心跳陈旧 · 尚无合格版本')
    expect(container.querySelector('.ant-alert-success')).toBeNull()
    expect(screen.getByText('无合格版本')).toBeInTheDocument()
  })
  it('clears previous success on unavailable refresh instead of retaining green old data', async () => {
    const fetcher = vi.fn().mockResolvedValueOnce(ok(fixture())).mockRejectedValue(new Error('network unavailable'))
    vi.stubGlobal('fetch', fetcher)
    const { container } = render(<UnifiedDailyStatus />)
    await screen.findByText('accepted-daily')
    fireEvent.click(screen.getByRole('button', { name: '刷新数据服务' }))
    await screen.findByText('数据服务不可用：network unavailable')
    expect(screen.queryByText('accepted-daily')).not.toBeInTheDocument()
    expect(container.querySelector('.ant-alert-success')).toBeNull()
    await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(2))
  })
  it('shows initial planned counts without calling them accepted counts', async () => {
    const value = { ...fixture(), data_state: 'NO_QUALIFIED_CURRENT', current: null, catalog: null,
      health: { ...fixture().health, state: 'RUNNING', progress: { planned_stock_count: 4422,
        directory_stock_count: 5564, completed: 20, total: 4423, failed: 1 } }, issues: ['CURRENT_MISSING'] }
    vi.stubGlobal('fetch', vi.fn(async () => ok(value)))
    const { container } = render(<UnifiedDailyStatus />)
    await screen.findByText('4422')
    expect(screen.getByText('5564')).toBeInTheDocument()
    expect(screen.getByText('20 / 4423；失败 1')).toBeInTheDocument()
    expect(screen.getByText('无合格版本')).toBeInTheDocument()
    expect(container.querySelector('.ant-alert-success')).toBeNull()
  })
  it('rejects malformed status, authority, and incomplete CURRENT binding', () => {
    expect(() => checkedDailyDataStatus({ ...fixture(), heartbeat: { state: 'FRESH', age_seconds: -1, ttl_seconds: 60 } })).toThrow()
    expect(() => checkedDailyDataStatus({ ...fixture(), live_trading_enabled: true })).toThrow()
    expect(() => checkedDailyDataStatus({ ...fixture(), current: null })).toThrow()
    expect(() => checkedDailyDataStatus({ ...fixture(), health: { ...fixture().health, progress: [] } })).toThrow()
    expect(() => checkedDailyDataStatus({ ...fixture(), current: { ...fixture().current, daily_counts: { score_eligible: -1 } } })).toThrow()
  })
  it('discloses qualified day gaps without claiming every stock has a price', async () => {
    const q = { candidate_count: 4200, source_status_observed_count: 4180, suspended_count: 2,
      price_pair_or_confirmed_suspension_count: 4179, source_status_observation_fraction: 4180 / 4200,
      price_pair_or_suspension_fraction: 4179 / 4200, minimum_fraction: 0.99,
      missing_status_count: 20, missing_price_basis_count: 21, passed: true,
      classification: 'FULL_REQUEST_COVERAGE_WITH_EXPLICIT_DAY_LOCAL_EXCLUSIONS' }
    const value = { ...fixture(), current: { ...fixture().current, current_session_quality: q } }
    vi.stubGlobal('fetch', vi.fn(async () => ok(value)))
    render(<UnifiedDailyStatus />)
    await screen.findByText('尾日日质量通过预声明 99.000% 门槛，允许明确排除的日缺口')
    expect(screen.getByText(/缺源状态 20，缺价格依据 21/)).toBeInTheDocument()
    expect(screen.getByText(/全部源请求成功不等于每只股票都有价格/)).toBeInTheDocument()
    for (const change of [{ passed: 1 }, { source_status_observation_fraction: true },
      { price_pair_or_suspension_fraction: Number.NaN }]) {
      expect(() => checkedDailyDataStatus({ ...value, current: { ...value.current,
        current_session_quality: { ...q, ...change } } })).toThrow()
    }
  })
  it('labels actual SECURITY_METADATA 640 progress as security records rather than prices', async () => {
    const value = { ...fixture(), data_state: 'NO_QUALIFIED_CURRENT', current: null, catalog: null,
      health: { ...fixture().health, state: 'RUNNING', progress: { phase: 'SECURITY_METADATA',
        completed: 640, total: 4423, failed: 0 } }, issues: ['CURRENT_MISSING', 'CATALOG_MISSING'] }
    vi.stubGlobal('fetch', vi.fn(async () => ok(value)))
    const { container } = render(<UnifiedDailyStatus />)
    await screen.findByText('证券资料采集')
    expect(screen.getByText('证券资料完成（含基准）')).toBeInTheDocument()
    expect(screen.getByText('640 / 4423；失败 0')).toBeInTheDocument()
    expect(screen.queryByText('行情数据对请求完成（含基准）')).not.toBeInTheDocument()
    expect(screen.queryByText(/SECURITY_METADATA/)).not.toBeInTheDocument()
    expect(screen.getByText('无合格版本')).toBeInTheDocument()
    expect(container.querySelector('.ant-alert-success')).toBeNull()
  })
  it('does not infer market prices from an unknown phase', async () => {
    const value = { ...fixture(), health: { ...fixture().health,
      progress: { completed: 640, total: 4423, failed: 0, phase: 'FUTURE_STAGE' } } }
    vi.stubGlobal('fetch', vi.fn(async () => ok(value)))
    render(<UnifiedDailyStatus />)
    await screen.findByText('未知阶段')
    expect(screen.getByText('当前阶段完成数（口径未知）')).toBeInTheDocument()
    expect(screen.queryByText('行情数据对请求完成（含基准）')).not.toBeInTheDocument()
    expect(screen.queryByText(/FUTURE_STAGE/)).not.toBeInTheDocument()
  })
  it('recovers health after success while preserving the historical error and its actual time', async () => {
    const quality = { candidate_count: 4200, source_status_observed_count: 4180, suspended_count: 2,
      price_pair_or_confirmed_suspension_count: 4179, source_status_observation_fraction: 4180 / 4200,
      price_pair_or_suspension_fraction: 4179 / 4200, minimum_fraction: 0.99,
      missing_status_count: 20, missing_price_basis_count: 21, passed: true,
      classification: 'FULL_REQUEST_COVERAGE_WITH_EXPLICIT_DAY_LOCAL_EXCLUSIONS' }
    const value = { ...fixture(), current: { ...fixture().current, current_session_quality: quality },
      health: { ...fixture().health, consecutive_failures: 0,
        last_error: { code: 'OLD_NETWORK_FAILURE', at: '2026-11-02T08:00:00Z' } } }
    const fetcher = vi.fn().mockResolvedValueOnce(ok(value)).mockResolvedValue(ok({ ...value,
      health: { ...value.health, state: 'RETRY_WAIT', consecutive_failures: 1 } }))
    vi.stubGlobal('fetch', fetcher)
    const { container } = render(<UnifiedDailyStatus />)
    await screen.findByText('OLD_NETWORK_FAILURE · 2026-11-02T08:00:00Z')
    expect(container.querySelector('.ant-alert-success')).not.toBeNull()
    expect(screen.getByText('行情数据对请求完成（含基准）')).toBeInTheDocument()
    expect(screen.getByText(/合格版本仍含当日明确排除/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '刷新数据服务' }))
    await screen.findByText('等待重试 · 心跳实时 · 合格尾日已覆盖最新应完日')
    expect(container.querySelector('.ant-alert-success')).toBeNull()
    expect(screen.getByText('OLD_NETWORK_FAILURE · 2026-11-02T08:00:00Z')).toBeInTheDocument()
  })
})
