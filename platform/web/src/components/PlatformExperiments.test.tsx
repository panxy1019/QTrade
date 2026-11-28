import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import fixture from '../test/fixtures/platform-experiments.json'
import { canonicalJson, sha256Hex } from '../research/strategyIdentity'
import type { ExperimentRow } from '../research/platformExperiments'
import { PlatformExperiments } from './PlatformExperiments'

vi.mock('antd', async importOriginal => {
  const original = await importOriginal<typeof import('antd')>()
  return { ...original, Select: (props: { 'aria-label': string; value?: string;
    options: Array<{ value: string; label: string }>; onChange: (value: string) => void }) =>
    <select aria-label={props['aria-label']} value={props.value ?? ''} onChange={event => props.onChange(event.target.value)}>
      {props.options.map(row => <option key={row.value} value={row.value}>{row.label}</option>)}
    </select> }
})

afterEach(() => vi.unstubAllGlobals())
async function seal(value: Record<string, unknown>) {
  const body = Object.fromEntries(Object.entries(value).filter(([key]) => key !== 'evidence_sha256'))
  return { ...body, evidence_sha256: await sha256Hex(canonicalJson(body)) }
}
function mount(value: unknown = fixture) {
  const fetcher = vi.fn(async (url: RequestInfo | URL, options?: RequestInit) => {
    void url; void options
    return { ok: true, json: async () => value }
  })
  vi.stubGlobal('fetch', fetcher)
  render(<PlatformExperiments />)
  return fetcher
}
async function indexed(id: string, available = true) {
  const value = structuredClone(fixture)
  value.comparison.comparison_id = (id === 'short' ? '1' : '2').repeat(64)
  return seal({ ...value, archives: [{ id: 'short', label: '短窗口', available: true },
    { id: 'long', label: '长窗口', available }], selected_archive_id: id, index_sha256: 'a'.repeat(64),
    ...(available ? {} : { state: 'UNAVAILABLE', reason: 'INVALID_SOURCE', comparison: null }) })
}
describe('experiment comparison display', () => {
  it('keeps real contract groups, exact metrics, failures and citations in a read-only view', async () => {
    const fetcher = mount()
    expect(await screen.findByText('净组合合同组 1 · 2 项')).toBeInTheDocument()
    const net = fixture.comparison.rows.find(row => row.state === 'ACCEPTED_RESEARCH_RESULT')!
    expect(screen.getAllByText((Number(net.metrics!.total_return_net) * 100).toFixed(2) + '%')).toHaveLength(2)
    expect(screen.getByText(fixture.comparison.comparison_sha256)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('tab', { name: '拒绝 / 不排名（1）' }))
    const failure = fixture.comparison.rows.find(row => row.state === 'FAILED_NO_ACCEPTED_BACKTEST_RESULT')!
    const row = screen.getByText(failure.run_id.slice(0, 16)).closest('tr')!
    expect(within(row).getAllByText('未提供').length).toBeGreaterThan(3)
    expect(within(row).queryByText('0.00%')).not.toBeInTheDocument()
    fireEvent.click(within(row).getByRole('button', { name: 'Expand row' }))
    expect(await screen.findByText('拒绝运行：HeldMarkUnavailable')).toBeInTheDocument()
    expect(screen.getByText(/SH605258/)).toBeInTheDocument()
    expect(fetcher).toHaveBeenCalledWith('/api/research/platform/experiments', expect.objectContaining({ cache: 'no-store' }))
    expect(fetcher.mock.calls.every(call => !('method' in (call[1] ?? {})))).toBe(true)
    expect(screen.queryByRole('combobox', { name: '比较档案' })).not.toBeInTheDocument()
  })
  it('displays factor and Ridge model source references without creating submission controls', async () => {
    const value = structuredClone(fixture)
    const accepted = value.comparison.rows.filter(row => row.state === 'ACCEPTED_RESEARCH_RESULT')
    const model = accepted[0] as unknown as ExperimentRow
    model.signal_kind = 'FACTOR_RIDGE'
    model.model_ref = { fixture_only: 'MODEL_PRESENTATION_UNIT_DOUBLE' }
    model.range_role = 'POSTHOC_TEST_NOT_UNSEEN'
    const contract = value.comparison.groups.find(group => group.kind === 'NET_PORTFOLIO')!.contract as Record<string, unknown>
    contract.signal_sample_policy = {
      common_feature_policy: 'ALL_ORDERED_COMMON_FACTOR_FEATURES_FINITE_NO_LABEL_FILTER',
      common_feature_refs: [{ factor_id: 'unit-a' }, { factor_id: 'unit-b' }, { factor_id: 'unit-c' }],
      prediction_sample_grid_sha256: 'a'.repeat(64),
    }
    mount(await seal(value))
    expect(await screen.findByText('Ridge 因子模型')).toBeInTheDocument()
    expect(screen.getByText('共同特征有效面板：3 项冻结因子特征均有效；信号不按标签删行。')).toBeInTheDocument()
    const row = screen.getByText('Ridge 因子模型').closest('tr')!
    fireEvent.click(within(row).getByRole('button', { name: 'Expand row' }))
    expect(await screen.findByText('窗口角色：测试段 · 已事后观察，不能称为未知样本')).toBeInTheDocument()
    expect(screen.getByText(/MODEL_PRESENTATION_UNIT_DOUBLE/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /提交|启用|运行回测/ })).not.toBeInTheDocument()
  })
  it('shows an explicit empty source and clears accepted results after a failed refresh', async () => {
    const absent = await seal({ ...fixture, state: 'UNAVAILABLE', reason: 'NOT_CONFIGURED', comparison: null })
    const fetcher = mount(absent)
    expect(await screen.findByText('尚未配置实验比较档案；没有可展示的结果')).toBeInTheDocument()
    fetcher.mockResolvedValueOnce({ ok: true, json: async () => fixture })
    fireEvent.click(screen.getByRole('button', { name: '刷新实验结果' }))
    await screen.findByText('净组合合同组 1 · 2 项')
    fetcher.mockResolvedValueOnce({ ok: true, json: async () => ({ ...fixture, evidence_sha256: '0'.repeat(64) }) })
    fireEvent.click(screen.getByRole('button', { name: '刷新实验结果' }))
    await waitFor(() => expect(screen.queryByText('净组合合同组 1 · 2 项')).not.toBeInTheDocument())
    expect(await screen.findByText('实验比较档案不可用或校验未通过；不显示旧结果或零收益')).toBeInTheDocument()
  })
  it('marks synthetic constant Alpha158 predictions prominently in results and expanded details', async () => {
    const value = structuredClone(fixture)
    const model = value.comparison.rows.find(row => row.state === 'ACCEPTED_RESEARCH_RESULT')! as unknown as ExperimentRow
    model.signal_kind = 'QLIB_ALPHA158_LGBM'
    model.model_ref = { kind: 'QLIB_ALPHA158_LGBM', evidence_scope: 'SYNTHETIC_DISPLAY_TEST_ONLY' }
    model.limitations = [...model.limitations, 'NATIVE_TIE_RANKING_NO_CROSS_SECTIONAL_MODEL_ALPHA_CLAIM']
    model.ic = { ic: null, rank_ic: null }
    mount(await seal(value))
    const name = await screen.findByText('Alpha158 · LightGBM')
    const warning = '常数预测；无横截面区分，IC/RankIC未定义；净收益不能视为模型选股能力'
    expect(screen.getByText(warning)).toBeInTheDocument()
    expect(screen.getByText('常数预测 · 无横截面区分')).toBeInTheDocument()
    const row = name.closest('tr')!
    expect(within(row).getByText('未定义 / 未定义')).toBeInTheDocument()
    expect(within(row).queryByText('0.0000 / 0.0000')).not.toBeInTheDocument()
    fireEvent.click(within(row).getByRole('button', { name: 'Expand row' }))
    await waitFor(() => expect(screen.getAllByText(warning)).toHaveLength(2))
    expect(screen.getByText(/SYNTHETIC_DISPLAY_TEST_ONLY/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /提交|启用|运行回测/ })).not.toBeInTheDocument()
  })
  it('clears results while switching, aborts the prior request and ignores its late reply', async () => {
    const short = await indexed('short'), long = await indexed('long')
    const fetcher = mount(short)
    await screen.findByText('1'.repeat(64))
    let completeLong!: (value: { ok: boolean; json: () => Promise<unknown> }) => void
    fetcher.mockImplementationOnce(() => new Promise(resolve => { completeLong = resolve }))
    fireEvent.change(screen.getByRole('combobox', { name: '比较档案' }), { target: { value: 'long' } })
    expect(screen.queryByText('1'.repeat(64))).not.toBeInTheDocument()
    await waitFor(() => expect(fetcher).toHaveBeenCalledWith('/api/research/platform/experiments?archive_id=long',
      expect.objectContaining({ cache: 'no-store' })))
    const longSignal = fetcher.mock.calls.at(-1)![1]!.signal
    fetcher.mockResolvedValueOnce({ ok: true, json: async () => short })
    fireEvent.change(screen.getByRole('combobox', { name: '比较档案' }), { target: { value: 'short' } })
    await screen.findByText('1'.repeat(64))
    expect(longSignal?.aborted).toBe(true)
    completeLong({ ok: true, json: async () => long })
    await waitFor(() => expect(screen.queryByText('2'.repeat(64))).not.toBeInTheDocument())
    expect(screen.getByText('1'.repeat(64))).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: '比较档案' })).toHaveValue('short')
  })
  it('keeps a failed archive selectable while dropping the previous comparison', async () => {
    const fetcher = mount(await indexed('short'))
    await screen.findByText('1'.repeat(64))
    fetcher.mockResolvedValueOnce({ ok: true, json: async () => indexed('long', false) })
    fireEvent.change(screen.getByRole('combobox', { name: '比较档案' }), { target: { value: 'long' } })
    expect(await screen.findByText('实验比较档案不可用或校验未通过；不显示旧结果或零收益')).toBeInTheDocument()
    expect(screen.queryByText('1'.repeat(64))).not.toBeInTheDocument()
    expect(screen.queryByText('净组合合同组 1 · 2 项')).not.toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: '比较档案' })).toHaveValue('long')
    expect(screen.getByRole('option', { name: '长窗口（不可用）' })).toBeEnabled()
    fetcher.mockResolvedValueOnce({ ok: true, json: async () => indexed('short') })
    fireEvent.change(screen.getByRole('combobox', { name: '比较档案' }), { target: { value: 'short' } })
    expect(await screen.findByText('1'.repeat(64))).toBeInTheDocument()
  })
  it('does not display a selector for a single indexed archive', async () => {
    const value = await indexed('short')
    mount(await seal({ ...value, archives: [{ id: 'short', label: '短窗口', available: true }] }))
    await screen.findByText('1'.repeat(64))
    expect(screen.queryByRole('combobox', { name: '比较档案' })).not.toBeInTheDocument()
  })
  it('discloses controlled and legacy native execution separately in synthetic display rows', async () => {
    const value = structuredClone(fixture)
    const rows = value.comparison.rows.filter(row => row.state === 'ACCEPTED_RESEARCH_RESULT') as unknown as ExperimentRow[]
    rows[0].source.archive_kind = 'qtrade.signal-portfolio-archive.v2'
    rows[0].execution_context_policy = 'CPYTHON_STARTUP_HASHSEED_0_NATIVE_QLIB_TIE_V1'
    rows[0].execution_context = { schema_version: 'qtrade.research-execution-context.v1',
      policy: rows[0].execution_context_policy, environment: { PYTHONHASHSEED: '0' }, hash_randomization: 0,
      evidence_scope: 'SYNTHETIC_DISPLAY_TEST_ONLY' }
    rows[1].source.archive_kind = 'qtrade.signal-portfolio-archive.v1'
    mount(await seal(value))
    await screen.findByText('净组合合同组 1 · 2 项')
    for (const row of rows) {
      const tableRow = screen.getByText(row.run_id.slice(0, 16)).closest('tr')!
      fireEvent.click(within(tableRow).getByRole('button', { name: 'Expand row' }))
    }
    expect(await screen.findByText('执行环境：Python 启动哈希种子固定为 0；受控原生同分执行。')).toBeInTheDocument()
    expect(screen.getByText('执行环境：旧归档未冻结 Python 启动哈希种子；不声明跨进程同分重放。')).toBeInTheDocument()
    expect(screen.getByText(/SYNTHETIC_DISPLAY_TEST_ONLY/)).toBeInTheDocument()
  })
})
