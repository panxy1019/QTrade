import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, expect, it, vi } from 'vitest'
import { generalAuthority, signGeneral, syntheticGeneralCatalog, syntheticNativeGeneralCatalog } from '../research/generalResearch.fixture'
import { canonicalJson, sha256Hex } from '../research/strategyIdentity'
import { ResearchLibraryPage } from './ResearchLibraryPage'

const context = vi.hoisted(() => ({ session: { authenticated: false, user: null as string | null } }))
vi.mock('../components/ResearchWorkflowProvider', () => ({ useResearchWorkflow: () => context }))
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); context.session.authenticated = false; context.session.user = null })

it('reads actual general components and shows model artifacts without long identities', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => syntheticGeneralCatalog() })))
  render(<MemoryRouter initialEntries={['/library?tab=models']}><ResearchLibraryPage /></MemoryRouter>)
  expect(await screen.findByText('CatBoost')).toBeInTheDocument()
  expect(screen.getByText(/工件 ffffffff · 算法未知 · 训练范围：未知/)).toBeInTheDocument()
  expect(document.body.textContent).not.toContain('f'.repeat(64))
  fireEvent.click(screen.getByRole('tab', { name: '因子 (9)' }))
  expect(await screen.findByText('20日动量')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('tab', { name: '组合政策 (7)' }))
  expect(await screen.findByText('5会话等权')).toBeInTheDocument()
})

it('reports service failure instead of an empty legacy catalog', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => { throw new Error('读取失败') }))
  render(<MemoryRouter><ResearchLibraryPage /></MemoryRouter>)
  expect(await screen.findByText('读取失败')).toBeInTheDocument()
})

it('refreshes newly registered models and removes stale entries on a failed read', async () => {
  const first = await syntheticGeneralCatalog()
  const { evidence_sha256: _evidence, catalog_sha256: _catalog, ...body } = first
  void _evidence; void _catalog
  const updated = { ...body, frozen_models: [{ ...body.frozen_models[0], model_id: 'ridge', train_start: '2024-01-02', train_end: '2024-12-31' }] }
  const next = await signGeneral({ ...updated, catalog_sha256: await sha256Hex(canonicalJson(updated)) })
  const fetcher = vi.fn(async () => ({ ok: true, json: async () => first }))
  vi.stubGlobal('fetch', fetcher)
  render(<MemoryRouter initialEntries={['/library?tab=models']}><ResearchLibraryPage /></MemoryRouter>)
  await screen.findByText(/工件 ffffffff · 算法未知/)
  fetcher.mockImplementation(async () => ({ ok: true, json: async () => next }))
  fireEvent.click(screen.getByRole('button', { name: '刷新研究库' }))
  expect(await screen.findByText(/工件 ffffffff · Ridge · 训练范围：2024-01-02 至 2024-12-31/)).toBeInTheDocument()
  fetcher.mockRejectedValue(new Error('读取失败'))
  fireEvent.click(screen.getByRole('button', { name: '刷新研究库' }))
  await screen.findByText('读取失败')
  expect(screen.queryByText(/工件 ffffffff/)).not.toBeInTheDocument()
})

it('displays verified model metadata when the catalog supplies it', async () => {
  const value = await syntheticGeneralCatalog()
  const { evidence_sha256: _evidence, catalog_sha256: _catalog, ...body } = value
  void _evidence; void _catalog
  const models = [{ ...body.frozen_models[0], model_id: 'ridge', train_start: '2022-01-04', train_end: '2024-12-31' }]
  const withModels = { ...body, frozen_models: models }
  const catalog = await signGeneral({ ...withModels, catalog_sha256: await sha256Hex(canonicalJson(withModels)) })
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => catalog })))
  render(<MemoryRouter initialEntries={['/library?tab=models']}><ResearchLibraryPage /></MemoryRouter>)
  expect(await screen.findByText(/工件 ffffffff · Ridge · 训练范围：2022-01-04 至 2024-12-31/)).toBeInTheDocument()
})

it('shows authenticated historical models as read-only without making them current submissions', async () => {
  context.session.authenticated = true; context.session.user = 'researcher'
  const archive = await signGeneral({ ...generalAuthority, schema_version: 'qtrade.general-research-archive-models.v1',
    profile_sha256: 'a'.repeat(64), read_only: true, submission_allowed: false,
    models: [{ id: 'e'.repeat(64), model_id: 'ridge', train_start: '2022-01-04', train_end: '2024-12-31',
      dataset_id: 'historical-4000', submission_allowed: false, reason: 'HISTORICAL_PROFILE_ONLY' }] })
  const fetcher = vi.fn(async (url: RequestInfo | URL) => ({ ok: true,
    json: async () => String(url).endsWith('/archive/models') ? archive : syntheticGeneralCatalog() }))
  vi.stubGlobal('fetch', fetcher)
  render(<MemoryRouter initialEntries={['/library?tab=models']}><ResearchLibraryPage /></MemoryRouter>)
  expect(await screen.findByText(/工件 eeeeeeee · Ridge · 训练范围：2022-01-04 至 2024-12-31 · 历史数据，只读/)).toBeInTheDocument()
  expect(screen.getByText(/各自原数据、特征与执行合同/)).toBeInTheDocument()
  expect(document.body.textContent).not.toContain('e'.repeat(64))
  expect(screen.getByRole('button', { name: /导出 JSON/ })).toBeEnabled()
})

it('does not request protected historical models when anonymous', async () => {
  const fetcher = vi.fn(async (url: RequestInfo | URL) => { void url; return { ok: true, json: async () => syntheticGeneralCatalog() } })
  vi.stubGlobal('fetch', fetcher)
  render(<MemoryRouter initialEntries={['/library?tab=models']}><ResearchLibraryPage /></MemoryRouter>)
  expect(await screen.findByText('请在顶栏登录后查看历史模型。')).toBeInTheDocument()
  expect(fetcher.mock.calls.some(([url]) => String(url).endsWith('/archive/models'))).toBe(false)
})

it('fails closed if the historic endpoint permits submission or cannot be read', async () => {
  context.session.authenticated = true; context.session.user = 'researcher'
  const archive = await signGeneral({ ...generalAuthority, schema_version: 'qtrade.general-research-archive-models.v1',
    profile_sha256: 'a'.repeat(64), read_only: true, submission_allowed: true, models: [] })
  vi.stubGlobal('fetch', vi.fn(async (url: RequestInfo | URL) => ({ ok: true,
    json: async () => String(url).endsWith('/archive/models') ? archive : syntheticGeneralCatalog() })))
  render(<MemoryRouter initialEntries={['/library?tab=models']}><ResearchLibraryPage /></MemoryRouter>)
  expect(await screen.findByText('历史模型读取失败或档案未配置，状态未知')).toBeInTheDocument()
  expect(screen.queryByText('历史档案中没有已登记模型')).not.toBeInTheDocument()
})


it('shows declared native feature definitions and their compatible model set', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => syntheticNativeGeneralCatalog() })))
  render(<MemoryRouter><ResearchLibraryPage /></MemoryRouter>)
  expect(await screen.findByRole('tab', { name: '因子 / 特征集 (3)' })).toBeInTheDocument()
  expect(screen.getByText('原定义九因子')).toBeInTheDocument()
  expect(screen.getByText('Qlib表达式九因子')).toBeInTheDocument()
  expect(screen.getByText('Qlib Alpha158')).toBeInTheDocument()
  expect(screen.getByRole('tab', { name: '模型 (1)' })).toBeInTheDocument()
})
