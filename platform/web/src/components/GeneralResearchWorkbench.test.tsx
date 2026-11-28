import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { GeneralResearchWorkbench } from './GeneralResearchWorkbench'
import type { GeneralAnalysis, GeneralSubmission } from '../research/generalResearch'
import { canonicalJson, sha256Hex } from '../research/strategyIdentity'
import { generalAuthority, generalSpec, signGeneral, syntheticGeneralCatalog, syntheticGeneralHealth, syntheticGeneralJob, syntheticNativeGeneralCatalog, syntheticNativeReuseCatalog } from '../research/generalResearch.fixture'

const context = vi.hoisted(() => ({ catalog: { worker: { state: 'ISOLATED_GENERAL_RESEARCH' } }, session: { authenticated: true, user: 'test-user' } }))
vi.mock('./ResearchWorkflowProvider', () => ({ useResearchWorkflow: () => context }))
vi.mock('antd', async importOriginal => {
  const original = await importOriginal<typeof import('antd')>()
  return { ...original, Select: (props: { 'aria-label': string; value?: string | string[] | null; disabled?: boolean; mode?: string;
    options: { value: string; label: string; disabled?: boolean }[]; onChange: (value: string | string[]) => void }) =>
    <select aria-label={props['aria-label']} value={props.value ?? ''} multiple={props.mode === 'multiple'} disabled={props.disabled}
      onChange={event => props.onChange(props.mode === 'multiple' ? Array.from(event.target.selectedOptions).map(row => row.value) : event.target.value)}>
      {props.mode !== 'multiple' && props.value == null && <option value="">请选择</option>}
      {props.options.map(row => <option key={row.value} value={row.value} disabled={row.disabled}>{row.label}</option>)}
    </select> }
})
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); sessionStorage.clear(); window.history.replaceState(null, '', '/'); context.session.authenticated = true; context.catalog.worker.state = 'ISOLATED_GENERAL_RESEARCH' })
function ok(value: unknown) { return { ok: true, status: 200, json: async () => value } }
async function controlledLabelCatalog() {
  const { evidence_sha256: evidence, catalog_sha256: pin, ...body } = await syntheticNativeReuseCatalog()
  void evidence; void pin
  const value = { ...body, algorithms: { ...body.algorithms, label_options: [
    { id: 'hfq_next_close_v1', label: '下一会话收盘收益', horizon_sessions: 1, selectable: true, state: 'AVAILABLE' },
    { id: 'hfq_close_5session_v1', label: '5会话收盘收益', horizon_sessions: 5, selectable: true, state: 'AVAILABLE' },
  ], policy_parameter_schema: { schema_version: 'qtrade.qlib-core-policy-parameters.v1', policy_id: 'topk_dropout', parameters: {
    topk: { type: 'integer', default: 20, minimum: 1, maximum: 100 },
    n_drop: { type: 'integer', default: 2, minimum: 1, maximum: 'topk' },
    hold_thresh: { type: 'integer', default: 2, minimum: 1, maximum: 60 },
    risk_degree: { type: 'number', default: '0.8', exclusiveMinimum: 0, maximum: '0.8' },
  } } } }
  return signGeneral({ ...value, catalog_sha256: await sha256Hex(canonicalJson(value)) })
}
function mount(options: { catalog?: () => ReturnType<typeof syntheticGeneralCatalog>; differentDataEnd?: boolean; native?: boolean; blocked?: boolean; running?: boolean; failSubmit?: boolean; completed?: boolean
  retiredState?: string; projectedRisk?: string
  analysisState?: Exclude<GeneralAnalysis['state'], 'COMPLETE_RESEARCH_ANALYSIS'>; failAnalysisRefresh?: boolean; mode?: 'all' | 'create' | 'results'; historical?: boolean; legacyDataset?: boolean; mixedHistorical?: boolean; deferSubmit?: Promise<void>; failFirstJobs?: boolean; restored?: boolean } = {}) {
  const submissions: GeneralSubmission[] = options.historical ? [{ job_id: '0'.repeat(32), catalog_sha256: 'b'.repeat(64), spec: generalSpec }] : []
  if (options.restored) submissions.push({ job_id: '0'.repeat(32), catalog_sha256: 'b'.repeat(64), spec: { ...generalSpec, dataset_id: 'unified-a-4422' } })
  if (options.mixedHistorical) submissions.push({ job_id: '1'.repeat(32), catalog_sha256: 'b'.repeat(64), spec: { ...generalSpec, dataset_id: 'unified-a-4422' } })
  let resultReads = 0
  let jobsFailures = options.failFirstJobs ? 1 : 0
  const projectedSpec = (body: GeneralSubmission) => {
    const spec = structuredClone(body.spec)
    if (options.projectedRisk && spec.policy_parameters?.topk_dropout?.risk_degree !== undefined) {
      spec.policy_parameters.topk_dropout.risk_degree = options.projectedRisk
    }
    return spec
  }
  const displayJob = async (body: GeneralSubmission) => {
    const value = await syntheticGeneralJob(options.retiredState ?? (options.completed ? 'COMPLETE' : 'QUEUED'), projectedSpec(body), body.job_id)
    if (!options.retiredState) return value
    const { evidence_sha256: evidence, ...original } = value
    void evidence
    return signGeneral({ ...original, archive_context: { read_only: true, eligible_for_current_worker: false,
      source_profile_sha256: original.profile_sha256 } })
  }
  const fetcher = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
    const path = String(url).replace('/api/research/general', '')
    if (path === '') {
      const value = options.catalog ? await options.catalog() : options.native ? await syntheticNativeGeneralCatalog() : await syntheticGeneralCatalog(!options.blocked)
      if (options.mode !== 'create' || options.legacyDataset) return ok(value)
      const { evidence_sha256: _evidence, catalog_sha256: _catalog, ...body } = value
      void _evidence; void _catalog
      if (options.differentDataEnd) Object.assign(body.datasets[0], { data_start: '2016-10-24', data_end: '2026-11-02',
        prepared_decision_start: generalSpec.segments[0].start, prepared_decision_end: generalSpec.segments[2].end })
      body.datasets[0].id = 'unified-a-4422'; body.datasets[0].instrument_count = 4422; body.datasets[0].label = '统一A股 · 4,422只'
      return ok(await signGeneral({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) }))
    }
    if (path === '/health') return ok(await syntheticGeneralHealth(options.running !== false))
    if (path === '/jobs' && init?.method === 'POST') {
      const body = JSON.parse(String(init.body)) as GeneralSubmission
      submissions.push(body)
      if (options.deferSubmit) await options.deferSubmit
      if (options.failSubmit) throw new TypeError('network unavailable')
      return ok(await syntheticGeneralJob(options.completed ? 'COMPLETE' : 'QUEUED', projectedSpec(body), body.job_id))
    }
    if (path === '/jobs') {
      if (jobsFailures-- > 0) throw new TypeError('job read unavailable')
      return ok(await signGeneral({ ...generalAuthority,
        jobs: options.completed || options.retiredState ? await Promise.all(submissions.map(displayJob)) : [] }))
    }
    if (path.startsWith('/jobs/')) {
      const id = path.split('/')[2]
      const latest = submissions.find(row => row.job_id === id)
      if (latest && path.endsWith('/result') && options.completed) {
        resultReads++
        if (options.failAnalysisRefresh && resultReads > 1) throw new TypeError('analysis network unavailable')
        const { evidence_sha256: ignored, ...job } = await syntheticGeneralJob('COMPLETE', latest.spec, id)
        void ignored
        const analysis: GeneralAnalysis | undefined = options.analysisState ? {
          schema_version: 'qtrade.general-research-analysis-view.v1', state: options.analysisState,
          job_id: id, source_run_id: 'synthetic-native-run', profile_sha256: job.profile_sha256,
          analysis_id: null, analysis_file_sha256: null, receipt_sha256: null,
          factor_summary: [], train_correlations: [], daily_eligibility: [], eligibility_summary: null,
          limitations: [], error_code: options.analysisState === 'FAILED' ? 'FACTOR_ANALYSIS_TEST_FAILURE' : null,
          metrics: null, rank: null, model_fit_performed: false, prediction_performed: false, portfolio_replay_performed: false,
        } : undefined
        return ok(await signGeneral({ ...job, result: { run_id: 'synthetic-native-run', state: 'COMPLETE_RESEARCH_ONLY',
          model_ref: 'f'.repeat(64), prediction_rows: 100, diagnostics: {}, limitations: [],
          portfolio_runs: latest.spec.portfolio_segments.flatMap(segment => latest.spec.policy_ids.map(policy_id => ({
            segment, policy_id, state: 'COMPLETE_RESEARCH_ONLY', sessions: 2, metrics: { total_return_net: '-0.12' },
            cash_shares_nav_cost_turnover_reconciled: true,
          }))),
        }, ...(analysis ? { analysis } : {}) }))
      }
      return latest ? ok(await displayJob(latest)) : { ok: false, status: 404, json: async () => ({}) }
    }
    return { ok: false, status: 404, json: async () => ({}) }
  })
  vi.stubGlobal('fetch', fetcher)
  const view = render(<GeneralResearchWorkbench mode={options.mode} />)
  return { submissions, fetcher, ...view }
}
describe('general research task form software behavior', () => {
  it.each([
    { risk: .8, projected: '0.8' },
    { risk: 1e-5, projected: '1e-05' },
    { risk: Number.MIN_VALUE, projected: '5e-324' },
  ])('submits numeric risk $risk and discloses the signed $projected saved inputs', async ({ risk, projected }) => {
    const { submissions } = mount({ catalog: controlledLabelCatalog, projectedRisk: projected })
    fireEvent.change(await screen.findByLabelText('通用研究标签'), { target: { value: 'hfq_close_5session_v1' } })
    expect(screen.queryByLabelText('Topk topk')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('switch', { name: '启用Topk显式参数' }))
    expect(screen.getByLabelText('Topk topk')).toHaveValue(20)
    expect(screen.getByLabelText('Topk n_drop')).toHaveValue(2)
    expect(screen.getByLabelText('Topk hold_thresh')).toHaveValue(2)
    expect(screen.getByLabelText('Topk risk_degree')).toHaveValue(.8)
    if (risk !== .8) fireEvent.change(screen.getByLabelText('Topk risk_degree'), { target: { value: String(risk) } })
    fireEvent.click(screen.getByRole('button', { name: '提交原生研究任务' }))
    await waitFor(() => expect(submissions).toHaveLength(1))
    expect(submissions[0].spec).toMatchObject({ label_id: 'hfq_close_5session_v1',
      policy_parameters: { topk_dropout: { topk: 20, n_drop: 2, hold_thresh: 2, risk_degree: risk } },
      costs: generalSpec.costs })
    expect(typeof submissions[0].spec.policy_parameters?.topk_dropout?.risk_degree).toBe('number')
    expect(await screen.findByText(/训练标签：后复权收盘至第5会话收盘/)).toHaveTextContent(`topk=20，n_drop=2，hold_thresh=2，risk_degree=${projected}`)
    expect(screen.getByRole('switch', { name: '启用Topk显式参数' })).toBeDisabled()
  })
  it('blocks invalid relationships and empty numeric inputs without submitting', async () => {
    const { submissions } = mount({ catalog: controlledLabelCatalog })
    await screen.findByLabelText('通用研究标签')
    fireEvent.click(screen.getByRole('switch', { name: '启用Topk显式参数' }))
    const submit = screen.getByRole('button', { name: '提交原生研究任务' })
    for (const [key, value, restored] of [['topk', '1', '20'], ['hold_thresh', '', '2'], ['risk_degree', '.81', '.8']]) {
      fireEvent.change(screen.getByLabelText(`Topk ${key}`), { target: { value } })
      expect(submit).toBeDisabled()
      expect(screen.getByText('Topk参数不合规，禁止提交')).toBeInTheDocument()
      fireEvent.click(submit)
      expect(submissions).toHaveLength(0)
      fireEvent.change(screen.getByLabelText(`Topk ${key}`), { target: { value: restored } })
      expect(submit).toBeEnabled()
    }
  })
  it.each(['switch_off', 'deselect_policy'])('omits disabled parameters without changing costs: %s', async action => {
    const { submissions } = mount({ catalog: controlledLabelCatalog })
    const label = await screen.findByLabelText('通用研究标签')
    fireEvent.change(label, { target: { value: 'hfq_close_5session_v1' } })
    fireEvent.change(label, { target: { value: 'hfq_next_close_v1' } })
    fireEvent.click(screen.getByRole('switch', { name: '启用Topk显式参数' }))
    fireEvent.change(screen.getByLabelText('Topk risk_degree'), { target: { value: '.5' } })
    if (action === 'switch_off') fireEvent.click(screen.getByRole('switch', { name: '启用Topk显式参数' }))
    else fireEvent.change(screen.getByLabelText('通用组合政策'), { target: { value: 'equal_daily' } })
    expect(screen.queryByLabelText('Topk risk_degree')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '提交原生研究任务' }))
    await waitFor(() => expect(submissions).toHaveLength(1))
    expect(submissions[0].spec).not.toHaveProperty('policy_parameters')
    expect(submissions[0].spec).not.toHaveProperty('label_id')
    expect(submissions[0].spec.costs).toEqual(generalSpec.costs)
  })
  it('clears incompatible reuse on a label change and preserves it for parameter changes', async () => {
    mount({ catalog: controlledLabelCatalog })
    await screen.findByLabelText('通用研究标签')
    fireEvent.change(screen.getByLabelText('通用研究特征定义'), { target: { value: 'native9' } })
    fireEvent.change(screen.getByLabelText('通用模型使用方式'), { target: { value: 'REUSE_FROZEN' } })
    const frozen = screen.getByLabelText('通用冻结模型')
    fireEvent.change(frozen, { target: { value: '0'.repeat(64) } })
    fireEvent.click(screen.getByRole('switch', { name: '启用Topk显式参数' }))
    fireEvent.change(screen.getByLabelText('Topk risk_degree'), { target: { value: '.5' } })
    expect(frozen).toHaveValue('0'.repeat(64))
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled()
    fireEvent.change(screen.getByLabelText('通用研究标签'), { target: { value: 'hfq_close_5session_v1' } })
    expect(frozen).toHaveValue('')
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeDisabled()
  })
  it('offers only the selected Ridge feature binding and preserves reuse across policy/cost changes', async () => {
    const { submissions } = mount({ catalog: syntheticNativeReuseCatalog })
    const feature = await screen.findByLabelText('通用研究特征定义')
    fireEvent.change(feature, { target: { value: 'native9' } })
    fireEvent.change(screen.getByLabelText('通用模型使用方式'), { target: { value: 'REUSE_FROZEN' } })
    const frozen = screen.getByLabelText('通用冻结模型') as HTMLSelectElement
    expect(Array.from(frozen.options).map(row => row.value).filter(Boolean)).toEqual(['0'.repeat(64)])
    fireEvent.change(frozen, { target: { value: '0'.repeat(64) } })
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled()
    fireEvent.change(feature, { target: { value: 'alpha158' } })
    expect(frozen).toHaveValue('')
    expect(Array.from(frozen.options).map(row => row.value).filter(Boolean)).toEqual(['5'.repeat(64)])
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeDisabled()
    fireEvent.change(frozen, { target: { value: '5'.repeat(64) } })
    fireEvent.change(screen.getByLabelText('通用组合政策'), { target: { value: 'equal_daily' } })
    fireEvent.change(screen.getByLabelText('通用买入成本'), { target: { value: '11' } })
    expect(frozen).toHaveValue('5'.repeat(64))
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled()
    fireEvent.click(screen.getByRole('button', { name: '提交原生研究任务' }))
    await waitFor(() => expect(submissions).toHaveLength(1))
    expect(submissions[0].spec).toMatchObject({ feature_set_id: 'alpha158', factor_ids: ['Alpha158'],
      model_mode: 'REUSE_FROZEN', frozen_model_id: '5'.repeat(64), policy_ids: ['equal_daily'],
      costs: { buy_cost_bps: '11' } })
  })
  it('clears a selected artifact when the algorithm, ordered inputs, or any model window changes', async () => {
    mount({ catalog: syntheticNativeReuseCatalog })
    fireEvent.change(await screen.findByLabelText('通用研究特征定义'), { target: { value: 'native9' } })
    fireEvent.change(screen.getByLabelText('通用模型使用方式'), { target: { value: 'REUSE_FROZEN' } })
    const frozen = screen.getByLabelText('通用冻结模型') as HTMLSelectElement
    fireEvent.change(frozen, { target: { value: '0'.repeat(64) } })
    fireEvent.change(screen.getByLabelText('通用研究模型'), { target: { value: 'lightgbm' } })
    expect(frozen).toHaveValue('')
    expect(Array.from(frozen.options).map(row => row.value).filter(Boolean)).toEqual(['1'.repeat(64)])
    fireEvent.change(frozen, { target: { value: '1'.repeat(64) } })
    const factors = screen.getByLabelText('通用研究因子') as HTMLSelectElement
    const reversed = Array.from(factors.selectedOptions).map(row => row.value).reverse()
    Object.defineProperty(factors, 'selectedOptions', { configurable: true,
      get: () => reversed.map(value => ({ value })) })
    fireEvent.change(factors)
    expect(frozen).toHaveValue('')
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeDisabled()
    fireEvent.change(screen.getByLabelText('通用研究特征定义'), { target: { value: 'native9' } })
    fireEvent.change(frozen, { target: { value: '1'.repeat(64) } })
    fireEvent.change(screen.getByLabelText('通用验证开始'), { target: { value: '2025-12-31' } })
    expect(frozen).toHaveValue('')
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeDisabled()
  })
  it('explains and blocks native reuse without verified binding metadata', async () => {
    const { submissions } = mount({ native: true })
    await screen.findByLabelText('通用研究特征定义')
    fireEvent.change(screen.getByLabelText('通用模型使用方式'), { target: { value: 'REUSE_FROZEN' } })
    expect(screen.getByText('冻结模型复用绑定缺失或不可核验，禁止复用。')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: '提交原生研究任务' }))
    expect(submissions).toHaveLength(0)
  })
  it('clears stale frozen selection when the verified preparation pin changes on refresh', async () => {
    let preparation = '7'.repeat(64)
    const factory = async () => {
      const { evidence_sha256: evidence, catalog_sha256: pin, ...body } = await syntheticNativeReuseCatalog()
      void evidence; void pin
      body.datasets[0].preparation_sha256 = preparation
      return signGeneral({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) })
    }
    mount({ catalog: factory })
    expect(await screen.findByLabelText('通用研究特征定义')).toHaveValue('native9')
    fireEvent.change(screen.getByLabelText('通用模型使用方式'), { target: { value: 'REUSE_FROZEN' } })
    fireEvent.change(screen.getByLabelText('通用冻结模型'), { target: { value: '0'.repeat(64) } })
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled()
    preparation = '8'.repeat(64)
    fireEvent.click(screen.getByRole('button', { name: '重新读取任务环境' }))
    await screen.findByText(/当前选择没有兼容的冻结模型/)
    expect(screen.getByLabelText('通用冻结模型')).toHaveValue('')
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeDisabled()
  })
  it('keeps an explicitly saved legacy feature choice instead of applying the new native default', async () => {
    sessionStorage.setItem('qtrade.general-research-pending.v1', JSON.stringify({ job_id: '0'.repeat(32),
      catalog_sha256: 'b'.repeat(64), spec: { ...generalSpec, feature_set_id: 'legacy9' } }))
    mount({ native: true })
    expect(await screen.findByLabelText('通用研究特征定义')).toHaveValue('legacy9')
  })
  it.each([
    ['QUEUED', '归档只读 · 未执行（当前执行器不领取）'],
    ['CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED', '归档只读 · 已领取待核对'],
  ])('shows retired %s consistently in the task list and saved detail', async (retiredState, label) => {
    window.history.replaceState(null, '', '/#/experiments?job=' + '0'.repeat(32))
    const { fetcher } = mount({ mode: 'results', historical: true, retiredState })
    await waitFor(() => expect(screen.getAllByText(label)).toHaveLength(2))
    expect(screen.queryByText('已排队')).not.toBeInTheDocument()
    expect(fetcher.mock.calls.some(([url, init]) => String(url).endsWith('/result') || init?.method === 'POST')).toBe(false)
  })
  it('separates actual qualified data through Nov2 from the prepared scoring window through Oct29', async () => {
    mount({ mode: 'create', native: true, differentDataEnd: true })
    expect(await screen.findByText(/研究数据：.*截至 2026-11-02/)).toBeInTheDocument()
    expect(screen.getByText(/可选研究评分窗口：2024-01-02 至 2026-10-29/)).toBeInTheDocument()
  })
  it('switches declared native feature sets and freezes the complete Alpha158 vector', async () => {
    const { submissions } = mount({ native: true })
    const feature = await screen.findByLabelText('通用研究特征定义')
    fireEvent.change(feature, { target: { value: 'alpha158' } })
    expect(screen.getByLabelText('通用研究因子')).toBeDisabled()
    expect(screen.getByLabelText('通用训练开始')).toBeEnabled()
    fireEvent.click(screen.getByRole('button', { name: '提交原生研究任务' }))
    await waitFor(() => expect(submissions).toHaveLength(1))
    expect(submissions[0].spec.feature_set_id).toBe('alpha158')
    expect(submissions[0].spec.factor_ids).toEqual(['Alpha158'])
    expect(submissions[0].spec).not.toHaveProperty('preparation_root')
  })
  it('restores a submitted task status after returning to the create page without loading results or reposting', async () => {
    sessionStorage.setItem('qtrade.general-research-pending.v1', JSON.stringify({ job_id: '0'.repeat(32),
      catalog_sha256: 'b'.repeat(64), spec: { ...generalSpec, dataset_id: 'unified-a-4422' } }))
    const { fetcher } = mount({ mode: 'create', restored: true, completed: true })
    expect(await screen.findByText('已完成')).toBeInTheDocument()
    expect(screen.queryByText(/提交状态尚未确认/)).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: '任务已登记，请查看状态' })).toBeDisabled()
    expect(screen.getByRole('link', { name: '00000000' })).toHaveAttribute('href', '#/experiments?job=' + '0'.repeat(32))
    expect(fetcher.mock.calls.some(([url, init]) => String(url).endsWith('/result') || init?.method === 'POST')).toBe(false)
    fireEvent.click(screen.getByRole('button', { name: '开始新任务草稿' }))
    await waitFor(() => expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled())
    expect(screen.queryByText('已完成')).not.toBeInTheDocument()
    expect(fetcher.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false)
  })
  it('clears a recovered read failure after verifying the same saved task and result', async () => {
    window.history.replaceState(null, '', '/#/experiments?job=' + '0'.repeat(32))
    mount({ mode: 'results', historical: true, completed: true, failFirstJobs: true })
    expect(await screen.findByText('任务读取失败，当前状态未知')).toBeInTheDocument()
    expect(screen.queryByText('原生执行完成结果')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '重新读取任务环境' }))
    await screen.findByText('原生执行完成结果')
    expect(screen.queryByText('任务读取失败，当前状态未知')).not.toBeInTheDocument()
    expect(screen.queryByText('job read unavailable')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: '00000000' })).toBeInTheDocument()
  })
  it('offers one qualified current dataset in the create page and no task results', async () => {
    const { submissions } = mount({ mode: 'create' })
    await waitFor(() => expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled())
    expect(screen.getByText(/统一A股 · 4,422只 · 截至/)).toBeInTheDocument()
    expect(screen.queryByLabelText('通用研究数据版本')).not.toBeInTheDocument()
    expect(screen.queryByLabelText('通用研究任务列表')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '提交原生研究任务' }))
    await waitFor(() => expect(submissions).toHaveLength(1))
    expect(submissions[0].spec.dataset_id).toBe('unified-a-4422')
  })
  it('shows a single disabled submitting state and links the pending task without resubmitting', async () => {
    let release!: () => void
    const delayed = new Promise<void>(resolve => { release = resolve })
    const { submissions } = mount({ mode: 'create', deferSubmit: delayed })
    await waitFor(() => expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled())
    fireEvent.click(screen.getByRole('button', { name: '提交原生研究任务' }))
    expect(await screen.findByRole('button', { name: /正在校验并提交…/ })).toBeDisabled()
    expect(screen.getByText(/数据校验可能需要数分钟，请勿重复提交/)).toBeInTheDocument()
    expect(submissions).toHaveLength(1)
    expect(screen.getByRole('link', { name: submissions[0].job_id.slice(0, 8) }))
      .toHaveAttribute('href', '#/experiments?job=' + submissions[0].job_id)
    release()
    await waitFor(() => expect(screen.queryByText(/数据校验可能需要数分钟，请勿重复提交/)).not.toBeInTheDocument())
    expect(submissions).toHaveLength(1)
  })
  it('does not offer the old 4000-stock dataset for new submissions', async () => {
    mount({ mode: 'create', legacyDataset: true })
    expect(await screen.findByText(/当前合格的统一A股数据不可用/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '提交原生研究任务' })).not.toBeInTheDocument()
  })
  it('allows a preserved historical submission to be cleared without retrying it as current data', async () => {
    sessionStorage.setItem('qtrade.general-research-pending.v1', JSON.stringify({ job_id: '0'.repeat(32),
      catalog_sha256: 'b'.repeat(64), spec: generalSpec }))
    const { submissions } = mount({ mode: 'create' })
    await screen.findByText(/当前合格的统一A股数据不可用/)
    expect(screen.getByText(/保留的旧任务使用其他数据版本/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '开始新任务草稿' }))
    await waitFor(() => expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled())
    expect(submissions).toHaveLength(0)
  })
  it('filters the history view to original datasets and links to all experiments', async () => {
    window.history.replaceState(null, '', '/#/experiments?scope=history')
    mount({ mode: 'results', historical: true, mixedHistorical: true, completed: true })
    expect(await screen.findByRole('button', { name: '00000000' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '11111111' })).not.toBeInTheDocument()
    expect(screen.getByText('历史实验保留原范围与合同')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: '查看全部实验' })).toHaveAttribute('href', '#/experiments')
    expect(screen.queryByRole('button', { name: '读取已完成实验比较' })).not.toBeInTheDocument()
  })
  it('loads the requested historical result without exposing a submission form or long hashes', async () => {
    window.history.replaceState(null, '', '/#/experiments?job=' + '0'.repeat(32))
    mount({ mode: 'results', historical: true, completed: true })
    await screen.findByText('原生执行完成结果')
    expect(screen.queryByRole('button', { name: '提交原生研究任务' })).not.toBeInTheDocument()
    expect(screen.getAllByText('-12.000%')).toHaveLength(2)
    expect(screen.getAllByText('未定义').length).toBeGreaterThan(0)
    expect(document.body.textContent).not.toContain('f'.repeat(64))
    expect(document.body.textContent).not.toContain('0'.repeat(32))
    expect(await screen.findByText('净值时序读取失败')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /导出 JSON/ })).toBeEnabled()
  })

  it('keeps the old frozen-report mode free of action requests', () => {
    context.catalog.worker.state = 'FROZEN_LIBRARY_REPORTS_ONLY'
    const { fetcher } = mount()
    expect(screen.queryByText('通用研究任务')).not.toBeInTheDocument()
    expect(fetcher).not.toHaveBeenCalled()
  })
  it('blocks submission for incomplete data and for a stopped executor', async () => {
    mount({ blocked: true })
    await screen.findByText('数据验收未通过，禁止提交大实验')
    expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeDisabled()
  })
  it('freezes chosen model/costs and preserves one ID after a network failure', async () => {
    const { submissions } = mount({ failSubmit: true })
    await waitFor(() => expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled())
    fireEvent.change(screen.getByLabelText('通用研究模型'), { target: { value: 'catboost' } })
    fireEvent.change(screen.getByLabelText('通用买入成本'), { target: { value: '16' } })
    fireEvent.click(screen.getByRole('button', { name: '提交原生研究任务' }))
    await screen.findByText('network unavailable')
    expect(screen.getByText(/提交状态尚未确认.*保持同一任务编号/)).toBeInTheDocument()
    expect(screen.getByLabelText('通用研究模型')).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: '核对并重试同一任务ID' }))
    await waitFor(() => expect(submissions).toHaveLength(2))
    expect(submissions[0]).toEqual(submissions[1])
    expect(submissions[0].spec.model_id).toBe('catboost')
    expect(submissions[0].spec.costs.buy_cost_bps).toBe('16')
  })
  it('requires login and never exposes submission when anonymous', async () => {
    context.session.authenticated = false
    mount()
    await screen.findByText('请先登录研究账户后提交或读取任务')
    expect(await screen.findByRole('button', { name: '提交原生研究任务' })).toBeDisabled()
  })
  it('keeps completed evidence visible when selecting the current task again', async () => {
    const { submissions } = mount({ completed: true })
    await waitFor(() => expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled())
    fireEvent.click(screen.getByRole('button', { name: '提交原生研究任务' }))
    await screen.findByText('原生执行完成结果')
    fireEvent.click(screen.getByRole('button', { name: submissions[0].job_id.slice(0, 8) }))
    expect(screen.getByText('原生执行完成结果')).toBeInTheDocument()
  })
  it('retains native returns when analysis fails and refreshes only the same result on explicit request', async () => {
    const { submissions, fetcher } = mount({ completed: true, analysisState: 'FAILED', failAnalysisRefresh: true })
    await waitFor(() => expect(screen.getByRole('button', { name: '提交原生研究任务' })).toBeEnabled())
    fireEvent.click(screen.getByRole('button', { name: '提交原生研究任务' }))
    await screen.findByText('研究分析失败；原生执行结果独立保留')
    expect(screen.getAllByText('-12.000%')).toHaveLength(2)
    expect(screen.queryByLabelText('因子分段诊断')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '刷新分析诊断' }))
    await screen.findByText('分析诊断读取失败：analysis network unavailable')
    expect(screen.getAllByText('-12.000%')).toHaveLength(2)
    expect(submissions).toHaveLength(1)
    expect(fetcher.mock.calls.filter(([path]) => String(path).endsWith('/result'))).toHaveLength(2)
    expect(fetcher.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(1)
  })
})
