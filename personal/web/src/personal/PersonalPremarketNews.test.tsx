// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import PersonalPremarketNews from './PersonalPremarketNews'

const view = {
  schema_version: 'qtrade.personal-premarket-news-view.v1',
  state: 'READY',
  snapshot: {
    session: '2026-11-19',
    status: 'PARTIAL',
    freshness: 'HISTORICAL',
    window_start: '2026-11-18T15:00:00+08:00',
    cutoff_at: '2026-11-19T08:53:00+08:00',
    observed_at: '2026-11-19T08:53:00+08:00',
    decision_deadline_at: '2026-11-19T09:00:00+08:00',
    headlines_truncated: 0,
    sources: [
      { id: 'test', label: '合成来源甲', url: 'https://news.example.org/rss', status: 'OK',
        observed_at: '2026-11-19T08:52:00+08:00', fetched_count: 2, in_window_count: 2, undated_count: 0,
        out_of_scope_count: 3, error_code: null },
      { id: 'failed', label: '合成来源乙', url: 'https://other.example.org/rss', status: 'FAILED',
        observed_at: null, fetched_count: 0, in_window_count: 0, undated_count: 0,
        error_code: 'NETWORK_TIMEOUT' },
    ],
    items: [
      { id: 'a', title: '公开公告甲', source_id: 'test', url: 'https://news.example.org/item',
        published_at: '2026-11-18T23:21:00+08:00', first_observed_at: '2026-11-19T08:52:00+08:00',
        topics: ['macro'], risk_tags: ['政策事件'] },
      { id: 'b', title: '异常外链只显示标题', source_id: 'test', url: 'javascript:alert(1)',
        published_at: '2026-11-18T23:00:00+08:00', first_observed_at: '2026-11-19T08:52:00+08:00',
        topics: [], risk_tags: [] },
    ],
    topics: [{ id: 'macro', label: '宏观政策', count: 1 }],
  },
}

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

it('loads on demand and distinguishes historical partial coverage with safe official links', async () => {
  const fetchNews = vi.fn(async () => ({ ok: true, status: 200, json: async () => view }))
  vi.stubGlobal('fetch', fetchNews)
  render(<PersonalPremarketNews onAuthenticationRequired={vi.fn()} />)
  expect(fetchNews).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: '盘前消息' }))
  const headline = await screen.findByRole('link', { name: '公开公告甲' })
  expect(headline).toHaveAttribute('href', 'https://news.example.org/item')
  expect(headline).toHaveAttribute('rel', 'noopener noreferrer')
  expect(screen.queryByRole('link', { name: '异常外链只显示标题' })).not.toBeInTheDocument()
  expect(screen.getByText('异常外链只显示标题')).toBeInTheDocument()
  expect(screen.getByText('历史快照')).toBeInTheDocument()
  expect(screen.getByText('来源覆盖不完整')).toBeInTheDocument()
  expect(screen.getByText('风险标签供研究判断。', { exact: false })).toBeInTheDocument()
  expect(screen.getByText('网络超时')).toBeInTheDocument()
  expect(screen.getByText('时钟不完整 0 条')).toBeInTheDocument()
  expect(screen.getByText('超出支持范围 3 条')).toBeInTheDocument()
  expect(screen.getByText('政策事件')).toBeInTheDocument()
  expect(screen.getByText(/发布 .*23:21/)).toBeInTheDocument()
  expect(fetchNews).toHaveBeenCalledWith('/api/personal-research/premarket-news', expect.objectContaining({
    credentials: 'same-origin', cache: 'no-store',
  }))
})

it('shows a missed session and the next time beside the older headlines', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, status: 200, json: async () => ({
    ...view,
    schedule: { state: 'MISSED_WINDOW', missed_session: '2026-11-20', target_session: '2026-11-23',
      next_collection_at: '2026-11-23T08:50:00+08:00', calendar_valid_through: '2026-12-31' },
  }) })))
  render(<PersonalPremarketNews onAuthenticationRequired={vi.fn()} />)
  fireEvent.click(screen.getByRole('button', { name: '盘前消息' }))
  expect(await screen.findByText('已错过盘前采集窗口')).toBeInTheDocument()
  expect(screen.getByText('2026-11-20 未封存正式盘前快照。')).toBeInTheDocument()
  expect(screen.getByText(/下次计划采集 2026-11-23.*08:50/)).toBeInTheDocument()
  expect(screen.getByText('历史快照')).toBeInTheDocument()
  expect(screen.getByRole('link', { name: '公开公告甲' })).toBeInTheDocument()
})

it('distinguishes calendar expiry and ignores an unexpected schedule payload on refresh', async () => {
  const waiting = { ...view, state: 'WAITING', snapshot: null }
  const fetchNews = vi.fn()
    .mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({
      ...waiting, schedule: { state: 'CALENDAR_OUTSIDE_COVERAGE', calendar_valid_through: '2026-12-31',
        target_session: null, next_collection_at: null, missed_session: null },
    }) })
    .mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({
      ...waiting, schedule: { state: '__proto__', calendar_valid_through: '/private/unexpected' },
    }) })
  vi.stubGlobal('fetch', fetchNews)
  render(<PersonalPremarketNews onAuthenticationRequired={vi.fn()} />)
  fireEvent.click(screen.getByRole('button', { name: '盘前消息' }))
  expect(await screen.findByText('交易日历覆盖已结束')).toBeInTheDocument()
  expect(screen.getByText('已核验日历截至 2026-12-31。')).toBeInTheDocument()
  expect(screen.queryByText('等待首个盘前快照')).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '刷新消息' }))
  expect(await screen.findByText('等待首个盘前快照')).toBeInTheDocument()
  expect(screen.queryByText(/private\/unexpected/)).not.toBeInTheDocument()
})

it('updates the waiting view to the labelled probe and handles expiry through the existing login handler', async () => {
  const needLogin = vi.fn()
  const fetchNews = vi.fn()
    .mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({
      ...view, state: 'WAITING', snapshot: null,
    }) })
    .mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({
      ...view, snapshot: { ...view.snapshot, freshness: 'PROBE' },
    }) })
    .mockResolvedValueOnce({ ok: false, status: 401 })
  vi.stubGlobal('fetch', fetchNews)
  render(<PersonalPremarketNews onAuthenticationRequired={needLogin} />)
  fireEvent.click(screen.getByRole('button', { name: '盘前消息' }))
  expect(await screen.findByText('等待首个盘前快照')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '刷新消息' }))
  expect(await screen.findByText('试采快照')).toBeInTheDocument()
  expect(screen.queryByText('当日快照')).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '刷新消息' }))
  await waitFor(() => expect(needLogin).toHaveBeenCalledOnce())
})
