import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { generalAuthority, signGeneral } from '../research/generalResearch.fixture'
import { canonicalJson, sha256Hex } from '../research/strategyIdentity'
import { GeneralResearchComparison } from './GeneralResearchComparison'

vi.mock('antd', async importOriginal => {
  const original = await importOriginal<typeof import('antd')>()
  return { ...original, Select: (props: { 'aria-label': string; value: string | null; options: {value: string; label: string}[]; onChange: (value: string) => void }) =>
    <select aria-label={props['aria-label']} value={props.value ?? ''} onChange={event => props.onChange(event.target.value)}>
      {props.options.map(row => <option key={row.value} value={row.value}>{row.label}</option>)}
    </select> }
})
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks() })

it.each([
  { name: '168-column mix', factors: [...Array.from({ length: 158 }, (_, i) => `alpha158.synthetic${i}`),
    ...Array.from({ length: 10 }, (_, i) => `public10.synthetic${i}`)], summary: '混合168列：Alpha158 158 + public10 10 / Ridge' },
  { name: 'six-column mix', factors: ['native9.momentum20', 'alpha158.ROC20', 'native9.lowvol20',
    'alpha158.RSV20', 'alpha158.CORR20', 'alpha158.VMA20'], summary: '混合6列：native9 2 + Alpha158 4 / Ridge' },
])('summarizes $name and reveals the original ordered fields on demand', async ({ factors, summary }) => {
  // Synthetic display metadata only; no factor computation or market evidence.
  const contract = { schema_version: 'qtrade.general-research-comparison-contract.v1',
    observation_class: 'OBSERVED_HISTORY_DEVELOPMENT_VALIDATION', evaluation_segment: 'test', score_rows: 10, sessions: 2 }
  const report = await signGeneral({ ...generalAuthority, schema_version: 'qtrade.general-research-comparison.v1',
    ranking: 'NONE', verification_mode: 'SEALED_COMPLETION_PROJECTION', model_activation: false, paper_admission: false,
    groups: [{ group_id: await sha256Hex(canonicalJson(contract)), contract, rows: [{ job_id: '0'.repeat(32),
      run_id: 'general-' + '0'.repeat(32), algorithm_run_id: 'native', model_ref: 'a'.repeat(64),
      feature_set_id: 'composed_v1', factor_ids: factors, model_id: 'ridge', model_mode: 'FIT_NEW', segment: 'test',
      policy_id: 'equal_daily', metrics: { total_return_net: -.1 }, rank: null }] }], excluded: [] })
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => report })))
  render(<GeneralResearchComparison />)
  fireEvent.click(screen.getByRole('button', { name: '读取已完成实验比较' }))
  const compact = await screen.findByText(summary)
  expect(screen.queryByRole('list', { name: '完整有序特征列表' })).not.toBeInTheDocument()
  expect(screen.getByText('-10.000%')).toBeInTheDocument()
  fireEvent.focus(compact)
  const list = await screen.findByRole('list', { name: '完整有序特征列表' })
  expect(within(list).getAllByRole('listitem').map(item => item.textContent)).toEqual(factors)
})

it('keeps ordinary native9 and complete Alpha158 labels unchanged', async () => {
  const contract = { schema_version: 'qtrade.general-research-comparison-contract.v1',
    observation_class: 'OBSERVED_HISTORY_DEVELOPMENT_VALIDATION', evaluation_segment: 'test', score_rows: 10, sessions: 2 }
  const rows = [{ feature_set_id: 'native9', factor_ids: ['momentum20', 'lowvol20'] },
    { feature_set_id: 'alpha158', factor_ids: ['Alpha158'] }].map((features, index) => ({ ...features,
      job_id: String(index).repeat(32), run_id: 'general-' + String(index).repeat(32), algorithm_run_id: 'native',
      model_ref: 'a'.repeat(64), model_id: 'ridge', model_mode: 'FIT_NEW', segment: 'test',
      policy_id: 'equal_daily', metrics: { total_return_net: -.1 }, rank: null }))
  const report = await signGeneral({ ...generalAuthority, schema_version: 'qtrade.general-research-comparison.v1',
    ranking: 'NONE', verification_mode: 'SEALED_COMPLETION_PROJECTION', model_activation: false, paper_admission: false,
    groups: [{ group_id: await sha256Hex(canonicalJson(contract)), contract, rows }], excluded: [] })
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => report })))
  render(<GeneralResearchComparison />)
  fireEvent.click(screen.getByRole('button', { name: '读取已完成实验比较' }))
  expect(await screen.findByText('20日动量 + 20日低波动 / Ridge')).toBeInTheDocument()
  expect(screen.getByText('Qlib Alpha158（完整158特征） / Ridge')).toBeInTheDocument()
  expect(screen.queryByText(/混合\d+列/)).not.toBeInTheDocument()
})

it('describes retired unclaimed and claimed exclusions without suggesting current execution', async () => {
  const report = await signGeneral({ ...generalAuthority, schema_version: 'qtrade.general-research-comparison.v1',
    ranking: 'NONE', verification_mode: 'SEALED_COMPLETION_PROJECTION', model_activation: false,
    paper_admission: false, groups: [], excluded: ['QUEUED', 'CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED'].map((state, index) => ({
      job_id: String(index).repeat(32), run_id: 'general-' + String(index).repeat(32), state,
      status: null, metrics: null, rank: null, archive_context: { read_only: true,
        eligible_for_current_worker: false, source_profile_sha256: 'c'.repeat(64) },
    })) })
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => report })))
  render(<GeneralResearchComparison />)
  fireEvent.click(screen.getByRole('button', { name: '读取已完成实验比较' }))
  expect(await screen.findByText('2项未进入完成结果比较')).toBeInTheDocument()
  expect(screen.queryByText(/归档只读 · 未执行（当前执行器不领取）/)).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '查看排除明细' }))
  expect(await screen.findByText(/归档只读 · 未执行（当前执行器不领取）/)).toBeInTheDocument()
  expect(screen.getByText(/归档只读 · 已领取待核对/)).toBeInTheDocument()
  expect(screen.queryByText('已排队')).not.toBeInTheDocument()
})

it('switches only compatible groups, preserves missing metrics and exports original identities', async () => {
  const groups = await Promise.all(['test', 'valid'].map(async (segment, i) => {
    const contract = { schema_version: 'qtrade.general-research-comparison-contract.v1',
      observation_class: 'OBSERVED_HISTORY_DEVELOPMENT_VALIDATION', evaluation_segment: segment,
      score_rows: 10, sessions: 2, costs: { buy_cost_bps: 8 } }
    const id = String(i).repeat(32)
    return { group_id: await sha256Hex(canonicalJson(contract)), contract, rows: [{ job_id: id,
      run_id: 'general-' + id, algorithm_run_id: 'native', model_ref: 'a'.repeat(64),
      factor_ids: ['lowvol20'], model_id: 'ridge', model_mode: 'FIT_NEW', segment, policy_id: 'equal_daily',
      metrics: { total_return_net: i ? null : -.1, max_drawdown: null, mean_daily_turnover: null }, rank: null }] }
  }))
  const excluded = Array.from({ length: 34 }, (_, index) => ({
    job_id: (index + 2).toString(16).padStart(32, '0'), run_id: 'general-' + (index + 2).toString(16).padStart(32, '0'),
    state: ['FAILED', 'QUEUED', 'REJECTED'][index % 3],
    ...(index % 3 === 2 ? { segment: 'test', policy_id: 'equal_daily' } : {}),
    status: { error_code: `ORIGINAL_REASON_${index}` }, metrics: null, rank: null,
  }))
  const report = await signGeneral({ ...generalAuthority, schema_version: 'qtrade.general-research-comparison.v1',
    ranking: 'NONE', verification_mode: 'SEALED_COMPLETION_PROJECTION', model_activation: false,
    paper_admission: false, groups, excluded })
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => report })))
  const createUrl = vi.fn((blob: Blob) => { void blob; return 'blob:test' })
  vi.stubGlobal('URL', { createObjectURL: createUrl, revokeObjectURL: vi.fn() })
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
  render(<GeneralResearchComparison />)
  fireEvent.click(screen.getByRole('button', { name: '读取已完成实验比较' }))
  expect(await screen.findByText('-10.000%')).toBeInTheDocument()
  expect(screen.getByText('20日低波动 / Ridge')).toBeInTheDocument()
  expect(screen.getByText('每日等权')).toBeInTheDocument()
  expect(screen.getByText('34项未进入完成结果比较')).toBeInTheDocument()
  expect(screen.getByText('未完成、拒绝或失败的实验不参与排名。')).toBeInTheDocument()
  expect(screen.queryByRole('list', { name: '排除明细' })).not.toBeInTheDocument()
  expect(screen.queryByText(/ORIGINAL_REASON_/)).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: '查看排除明细' })).toHaveAttribute('aria-expanded', 'false')
  fireEvent.click(screen.getByRole('button', { name: '查看排除明细' }))
  expect(screen.getByRole('list', { name: '排除明细' }).children).toHaveLength(34)
  expect(screen.getByText(/原\u56e0：ORIGINAL_REASON_33$/)).toBeInTheDocument()
  expect(screen.getAllByText(/组合被拒绝/)).toHaveLength(11)
  expect(screen.getByRole('button', { name: '收起排除明细' })).toHaveAttribute('aria-expanded', 'true')
  fireEvent.click(screen.getByRole('button', { name: '收起排除明细' }))
  expect(screen.queryByRole('list', { name: '排除明细' })).not.toBeInTheDocument()
  expect(document.body.textContent).not.toContain('a'.repeat(64))
  fireEvent.change(screen.getByLabelText('通用实验兼容组'), { target: { value: groups[1].group_id } })
  expect(screen.queryByText('-10.000%')).not.toBeInTheDocument()
  expect(screen.getAllByText('未定义').length).toBeGreaterThan(0)
  fireEvent.click(screen.getByRole('button', { name: /导出 JSON/ }))
  await waitFor(() => expect(createUrl).toHaveBeenCalledTimes(1))
  const blob = createUrl.mock.calls[0][0]
  expect(blob).toBeInstanceOf(Blob)
  const exported = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = reject
    reader.readAsText(blob)
  })
  expect(JSON.parse(exported)).toEqual(report)
  expect(JSON.parse(exported).excluded).toHaveLength(34)
  fireEvent.click(screen.getByRole('button', { name: '查看排除明细' }))
  fireEvent.click(screen.getByRole('button', { name: '读取已完成实验比较' }))
  expect(await screen.findByText('34项未进入完成结果比较')).toBeInTheDocument()
  expect(screen.queryByRole('list', { name: '排除明细' })).not.toBeInTheDocument()
})
