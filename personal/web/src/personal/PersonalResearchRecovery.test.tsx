// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import PersonalResearchApp from './PersonalResearchApp'
import * as protocol from './personalResearch'

vi.mock('./personalResearch', async original => ({ ...await original<typeof import('./personalResearch')>(), jsonRequest: vi.fn() }))
vi.mock('../charts/ChartRenderer', () => ({ default: () => null }))

// Reuse the existing web test environment's matchMedia/resize/computed-style pattern.
Object.defineProperty(window, 'matchMedia', { writable: true, value: (media: string) => ({ matches: false, media, onchange: null,
  addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {}, dispatchEvent: () => false }) })
Object.defineProperty(window, 'ResizeObserver', { writable: true, value: class { observe() {} unobserve() {} disconnect() {} } })
const computed = window.getComputedStyle.bind(window)
Object.defineProperty(window, 'getComputedStyle', { writable: true, value: (element: Element) => computed(element) })
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.clearAllMocks() })

it('clears a recovered background warning while preserving an explicit action failure', async () => {
  const flags = { diagnostic_only: true, personal_economic_admission: false, paper_admission: false, live_trading_enabled: false, external_order_transmission: false }
  let listCalls = 0
  vi.stubGlobal('crypto', { randomUUID: () => '12345678-1234-4321-8123-123456789abc' })
  vi.mocked(protocol.jsonRequest).mockImplementation(async (path, method) => {
    if (path === '/catalog') return { ...flags, schema_version: 'qtrade.personal-regulatory-catalog.v1', capital_cny: '30000',
      max_positive_positions: 5, universe: 'SH_SZ_MAINBOARD_ONLY', template_id: protocol.TEMPLATE, frozen_models: [], archive_contexts: [],
      theme_branches_enabled: false, all_2026_observed: true, fee_status: 'RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL', risk_status: 'RESEARCH_SCENARIO_NOT_USER_APPROVED',
      worker: { state: 'READY', ready: true, queue_halted: false } }
    if (path === '/session') return { ...flags, scope: 'PERSONAL_OBSERVED_HISTORY_DIAGNOSTIC', configured: true, authenticated: true, user: 'LABELLED_FRONTEND_TEST_USER' }
    if (path === '/jobs' && method === 'POST') throw new Error('合成操作拒绝，尚未提交任务')
    if (path === '/jobs') { if (++listCalls === 1) throw new Error(protocol.REQUEST_TIMEOUT_MESSAGE); return { ...flags, jobs: [] } }
    throw new Error('UNEXPECTED_SYNTHETIC_UI_REQUEST')
  })
  render(<PersonalResearchApp />)
  expect(await screen.findByText(protocol.REQUEST_TIMEOUT_MESSAGE)).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '运行冻结重放' }))
  expect(await screen.findByText('合成操作拒绝，尚未提交任务')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '刷新任务' }))
  await waitFor(() => expect(screen.queryByText(protocol.REQUEST_TIMEOUT_MESSAGE)).not.toBeInTheDocument())
  expect(screen.getByText('合成操作拒绝，尚未提交任务')).toBeInTheDocument()
  expect(vi.mocked(protocol.jsonRequest).mock.calls.filter(([, method]) => method === 'POST')).toHaveLength(1)
})
