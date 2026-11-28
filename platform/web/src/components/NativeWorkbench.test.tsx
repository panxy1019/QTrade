import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import fixture from '../research/nativeWorkbench.fixture.json'
// Synthetic serialized backend contract, not real ASGI/native market evidence.
import alphaFixture from '../research/nativeWorkbenchAlpha.fixture.json'
import type { JobState, NativeFrozenRidge, NativeSpec, NativeStrategyTemplate, Submission } from '../research/nativeWorkbench'
import { pollNativeJob } from '../research/nativeWorkbench'
import { canonicalJson, sha256Hex } from '../research/strategyIdentity'
import { NativeWorkbench } from './NativeWorkbench'

const context = vi.hoisted(() => ({ catalog: null as { worker: { state: string } } | null,
  session: { authenticated: true, user: 'research-user' }, refresh: vi.fn(async () => {}) }))
vi.mock('./ResearchWorkflowProvider', () => ({ useResearchWorkflow: () => context }))
vi.mock('antd', async importOriginal => {
  const original = await importOriginal<typeof import('antd')>()
  return { ...original, Select: (props: { 'aria-label': string; value?: string; disabled?: boolean;
    placeholder?: string; options: Array<{ value: string; label: string }>; onChange: (value: string) => void }) =>
    <select aria-label={props['aria-label']} value={props.value ?? ''} disabled={props.disabled} onChange={event => props.onChange(event.target.value)}>
      <option value="">{props.placeholder ?? '选择'}</option>{props.options.map(row => <option key={row.value} value={row.value}>{row.label}</option>)}
    </select> }
})
afterEach(() => {
  vi.unstubAllGlobals(); vi.restoreAllMocks(); vi.useRealTimers()
  context.catalog = null; context.session.authenticated = true; context.refresh.mockClear(); window.sessionStorage.clear()
})
async function signed(value: object) {
  const body = { ...value } as Record<string, unknown>
  delete body.evidence_sha256
  return { ...body, evidence_sha256: await sha256Hex(canonicalJson(body)) }
}
async function alphaWithSeparateDataset() {
  const value = structuredClone(alphaFixture.catalog)
  const approved = value.datasets.find(row => row.id === alphaFixture.body.spec.data_id)!
  value.datasets.unshift({ ...approved, id: 'synthetic-factor-only-data',
    label: 'Synthetic independent factor dataset', model_ids: ['factor-only', 'factor-feature-ridge-alpha1'] })
  const body = { ...value } as Record<string, unknown>
  delete body.evidence_sha256; delete body.catalog_sha256
  return signed({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) })
}
async function withTemplates(base: Record<string, unknown> = fixture.catalog) {
  const profile = structuredClone(base.execution_profile) as typeof fixture.catalog.execution_profile
  const first: NativeStrategyTemplate = { ...profile, id: 'baseline', label: 'Synthetic baseline',
    portfolio: { ...profile.portfolio, method: 'TopkDropout' },
    strategy_id: 'factor-' + 'a'.repeat(64), strategy_version: 'a'.repeat(64) }
  const second: NativeStrategyTemplate = { ...structuredClone(first), id: 'concentrated', label: 'Synthetic concentrated',
    strategy_id: 'factor-' + 'b'.repeat(64), strategy_version: 'b'.repeat(64), evidence_sha256: 'c'.repeat(64),
    portfolio: { ...first.portfolio, topk: 2, n_drop: 1, risk_degree: '0.95' } }
  const body = { ...structuredClone(base), strategy_templates: [first, second], default_strategy_id: first.id }
  const unsigned = body as Record<string, unknown>
  delete unsigned.evidence_sha256; delete unsigned.catalog_sha256
  return { catalog: await signed({ ...unsigned, catalog_sha256: await sha256Hex(canonicalJson(unsigned)) }),
    templates: [first, second] }
}
const authority = Object.fromEntries(['classification', 'point_in_time', 'realtime_readiness',
  'real_data_paper_readiness', 'external_order_transmission', 'live_trading_enabled', 'promotion']
  .map(key => [key, (fixture.catalog as Record<string, unknown>)[key]]))
async function jobFor(state: JobState, body: Submission, strategy_template?: NativeStrategyTemplate) {
  return signed({ ...fixture.job, job_id: body.job_id, catalog_sha256: body.catalog_sha256,
    spec: body.spec, state, status: pollNativeJob(state) ? null : { ...fixture.job.status, state },
    ...(strategy_template ? { strategy_template } : {}) })
}
function ok(value: unknown) { return { ok: true, status: 200, json: async () => value } }
function mount(options: {
  catalog?: unknown; jobs?: object[]; loginStatus?: number
  submit?: (body: Submission, ordinal: number) => Promise<ReturnType<typeof ok>>
  status?: (body: Submission) => Promise<unknown>; result?: (body: Submission) => Promise<unknown>
  health?: () => Promise<Response>
} = {}) {
  const bodies: Submission[] = []
  let latest = fixture.body as Submission
  const fetcher = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
    const path = String(url).replace('/api/research/workbench', '')
    if (path === '/api/research/local-service') return options.health ? options.health() : { ok: false, status: 404, json: async () => ({}) }
    if (path === '') return ok(options.catalog ?? fixture.catalog)
    if (path === '/login') return options.loginStatus ? { ok: false, status: options.loginStatus, json: async () => ({ detail: '/private/never-show' }) }
      : ok({ authenticated: true, user: 'research-user', scope: 'RESEARCH_JOBS_ONLY' })
    if (path === '/jobs' && init?.method === 'POST') {
      latest = JSON.parse(String(init.body)); bodies.push(structuredClone(latest))
      return options.submit ? options.submit(latest, bodies.length) : ok(await jobFor('QUEUED', latest))
    }
    if (path === '/jobs') return ok(await signed({ ...authority, jobs: options.jobs ?? [] }))
    if (path.endsWith('/result')) return ok(options.result ? await options.result(latest)
      : await signed({ ...fixture.result, ...await jobFor('COMPLETE', latest) }))
    return ok(options.status ? await options.status(latest) : await jobFor('QUEUED', latest))
  })
  vi.stubGlobal('fetch', fetcher)
  const view = render(<NativeWorkbench />)
  return { ...view, fetcher, bodies }
}

describe('executable native workbench', () => {
  it('keeps isolated submission closed while health is unknown or stopped without restarting the worker', async () => {
    context.catalog = { worker: { state: 'INDEPENDENT_LOCAL_WORKBENCH' } }
    const { fetcher } = mount({ health: async () => new Response(JSON.stringify(await signed({
      ...authority, scope: 'ISOLATED_RESEARCH_JOBS_ONLY', observed_at: new Date().toISOString(),
      worker_process_running: false, no_automatic_claim_replay: true, paper_admission: false, model_activation: false,
    }))) })
    await screen.findByText('独立串行执行器已停止')
    expect(screen.getByRole('button', { name: '提交研究实验' })).toBeDisabled()
    expect(fetcher.mock.calls.every(([, init]) => init?.method !== 'POST')).toBe(true)
    expect(screen.queryByText(/pid|server_path/i)).not.toBeInTheDocument()
  })
  it('expires a verified running indication when the next health request hangs', async () => {
    context.catalog = { worker: { state: 'INDEPENDENT_LOCAL_WORKBENCH' } }
    let count = 0
    const { fetcher } = mount({ health: async () => {
      if (count++) return new Promise<Response>(() => {})
      return new Response(JSON.stringify(await signed({ ...authority, scope: 'ISOLATED_RESEARCH_JOBS_ONLY',
        observed_at: new Date().toISOString(), worker_process_running: true,
        no_automatic_claim_replay: true, paper_admission: false, model_activation: false })))
    } })
    await screen.findByText('独立串行执行器运行中')
    expect(screen.getByRole('button', { name: '提交研究实验' })).toBeEnabled()
    vi.useFakeTimers()
    fireEvent.click(screen.getByRole('button', { name: '刷新研究环境' }))
    await act(async () => { await vi.advanceTimersByTimeAsync(3000) })
    expect(screen.queryByText('独立串行执行器运行中')).not.toBeInTheDocument()
    expect(screen.getByText('执行器尚未确认在线')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '提交研究实验' })).toBeDisabled()
    expect(fetcher.mock.calls.filter(([url]) => String(url) === '/api/research/local-service')).toHaveLength(2)
  })
  it.each(['missing', 'stale', 'invalid'])('treats %s optional health as unknown in the isolated service', async kind => {
    context.catalog = { worker: { state: 'INDEPENDENT_LOCAL_WORKBENCH' } }
    mount({ health: kind === 'missing' ? undefined : async () => new Response(JSON.stringify(await signed({
      ...authority, scope: 'ISOLATED_RESEARCH_JOBS_ONLY',
      observed_at: new Date(Date.now() - (kind === 'stale' ? 31_000 : 0)).toISOString(),
      worker_process_running: true, no_automatic_claim_replay: kind !== 'invalid',
      paper_admission: false, model_activation: false,
    }))) })
    await screen.findByText('执行器尚未确认在线')
    expect(screen.getByRole('button', { name: '提交研究实验' })).toBeDisabled()
    expect(screen.queryByText('独立串行执行器运行中')).not.toBeInTheDocument()
  })
  it('periodically rechecks a running executor and disables submission when it stops', async () => {
    context.catalog = { worker: { state: 'INDEPENDENT_LOCAL_WORKBENCH' } }
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] })
    let count = 0
    mount({ health: async () => new Response(JSON.stringify(await signed({ ...authority,
      scope: 'ISOLATED_RESEARCH_JOBS_ONLY', observed_at: new Date().toISOString(),
      worker_process_running: count++ === 0, no_automatic_claim_replay: true,
      paper_admission: false, model_activation: false,
    }))) })
    await screen.findByText('独立串行执行器运行中')
    await act(async () => { await vi.advanceTimersByTimeAsync(10_000) })
    await screen.findByText('独立串行执行器已停止')
    expect(screen.getByRole('button', { name: '提交研究实验' })).toBeDisabled()
    expect(count).toBe(2)
  })
  it('selects an existing model without changing its feature order or split and preserves the job snapshot', async () => {
    const saved: NativeFrozenRidge = { id: 'saved-ridge', label: 'Synthetic saved Ridge',
      data_id: fixture.body.spec.data_id, model_id: 'factor-model-' + '3'.repeat(32),
      specification_sha256: '4'.repeat(64), manifest_sha256: '5'.repeat(64),
      ordered_factor_refs: fixture.catalog.factors.slice(0, 2).reverse().map(row => row.ref),
      segments: fixture.body.spec.segments as NativeSpec['segments'] }
    const raw: Record<string, unknown> = { ...structuredClone(fixture.catalog), frozen_ridge_models: [saved] }
    delete raw.evidence_sha256; delete raw.catalog_sha256
    const catalog = await signed({ ...raw, catalog_sha256: await sha256Hex(canonicalJson(raw)) })
    const { bodies } = mount({ catalog, submit: async body => ok(await signed({
      ...await jobFor('QUEUED', body), model_artifact: saved })) })
    fireEvent.change(await screen.findByLabelText('原生研究模型'), { target: { value: 'factor-feature-ridge-alpha1' } })
    fireEvent.change(screen.getByLabelText('原生研究冻结模型'), { target: { value: saved.id } })
    expect(screen.getByText('复用原模型与训练处理器；不重新拟合')).toBeInTheDocument()
    expect(screen.getByLabelText('原生训练开始')).toBeDisabled()
    expect(screen.getByLabelText('原生训练开始')).toHaveValue(saved.segments[0].start)
    const review = screen.getByRole('region', { name: '本次实验核对' })
    expect(within(review).getByText(saved.model_id)).toBeInTheDocument()
    expect(within(review).getByText(saved.specification_sha256)).toBeInTheDocument()
    expect(within(review).getByText(saved.manifest_sha256)).toBeInTheDocument()
    expect(within(review).getByText(fixture.catalog.datasets[0].data_binding.data_version_id)).toBeInTheDocument()
    const inputRows = within(review).getAllByRole('listitem')
    expect(inputRows).toHaveLength(2)
    expect(inputRows[0]).toHaveTextContent(saved.ordered_factor_refs[0].factor_id)
    expect(inputRows[1]).toHaveTextContent(saved.ordered_factor_refs[1].factor_id)
    fireEvent.click(screen.getByRole('button', { name: '提交研究实验' }))
    await screen.findByText(`任务冻结模型：${saved.label} · ${saved.model_id}`)
    expect(bodies[0].spec.frozen_model_id).toBe(saved.id)
    expect(bodies[0].spec.factor_ids).toEqual(saved.ordered_factor_refs.map(ref => ref.definition_sha256))
    expect(bodies[0].spec.segments).toEqual(saved.segments)
    fireEvent.change(screen.getByLabelText('原生研究冻结模型'), { target: { value: '_train' } })
    expect(screen.getByLabelText('原生训练开始')).not.toBeDisabled()
    expect(within(review).getByText('按本次训练段拟合新的固定 Ridge')).toBeInTheDocument()
    expect(within(review).queryByText(saved.manifest_sha256)).not.toBeInTheDocument()
    expect(screen.getByText(`模型清单：${saved.manifest_sha256}`)).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('原生研究模型'), { target: { value: 'factor-only' } })
    expect(screen.queryByLabelText('原生研究冻结模型')).not.toBeInTheDocument()
  })
  it('reports a result verification failure without claiming that verification is still running', async () => {
    mount({ jobs: [fixture.job], result: async () => { throw new Error('invalid result') } })
    fireEvent.change(await screen.findByLabelText('原生研究任务'), { target: { value: fixture.job.job_id } })
    await screen.findByText('任务结果核验未通过；收益未展示。')
    expect(screen.queryByText('完成状态已确认，正在核验结果；核验通过前不显示收益。')).not.toBeInTheDocument()
  })

  it('shows a completed Ridge result model reference independently of later draft changes', async () => {
    const spec = { ...fixture.body.spec, model_id: 'factor-feature-ridge-alpha1' } as NativeSpec
    const body = { ...fixture.body, spec } as Submission
    const job = await jobFor('COMPLETE', body)
    const ref = { experiment_id: 'factor-model-' + '3'.repeat(32),
      specification_sha256: '4'.repeat(64), manifest_sha256: '5'.repeat(64) }
    const rows = structuredClone(fixture.result.comparison.rows)
    Object.assign(rows[0], { signal_kind: 'FACTOR_RIDGE', factor_ref: null, model_ref: ref })
    const result = await signed({ ...fixture.result, ...job, comparison: { ...fixture.result.comparison, rows } })
    mount({ jobs: [job], result: async () => result })
    fireEvent.change(await screen.findByLabelText('原生研究任务'), { target: { value: body.job_id } })
    await screen.findByText('结果记录的 Ridge 模型：' + ref.experiment_id)
    fireEvent.change(screen.getByLabelText('原生研究模型'), { target: { value: 'factor-feature-ridge-alpha1' } })
    expect(screen.getByText('结果模型规格：' + ref.specification_sha256)).toBeInTheDocument()
    expect(screen.getByText('结果模型清单：' + ref.manifest_sha256)).toBeInTheDocument()
  })

  it('submits the approved template ID and keeps job-frozen costs separate from subsequent draft edits', async () => {
    const { catalog, templates } = await withTemplates()
    const { bodies } = mount({ catalog, submit: async body => ok(await jobFor('QUEUED', body,
      templates.find(row => row.id === body.spec.strategy_id)!)) })
    const selection = await screen.findByLabelText('原生研究策略模板')
    expect(selection).toHaveValue('baseline')
    fireEvent.change(selection, { target: { value: 'concentrated' } })
    expect(screen.getByText('2 会话 / 95%')).toBeInTheDocument()
    expect(screen.getByText(/原五股研究观察不授予其他数据范围的前向资格/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '提交研究实验' }))
    await screen.findByText('任务冻结模板：Synthetic concentrated')
    expect(bodies[0].spec.strategy_id).toBe('concentrated')
    expect(Object.keys(bodies[0].spec).sort()).toEqual(['data_id', 'factor_ids', 'model_id', 'portfolio_segment', 'segments', 'strategy_id'])
    await waitFor(() => expect(selection).toBeEnabled())
    fireEvent.change(selection, { target: { value: 'baseline' } })
    const draft = screen.getByText('本次选择的组合与成本').closest<HTMLElement>('.ant-descriptions')!
    const job = screen.getByText('任务冻结组合与成本').closest<HTMLElement>('.ant-descriptions')!
    expect(within(draft).getByText('2 会话 / 80%')).toBeInTheDocument()
    expect(within(job).getByText('2 会话 / 95%')).toBeInTheDocument()
    expect(screen.getByText('任务组合凭证：' + templates[1].evidence_sha256)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '提交研究实验' }))
    await waitFor(() => expect(bodies).toHaveLength(2))
    expect(bodies[1].spec.strategy_id).toBe('baseline')
    expect(bodies[1].job_id).not.toBe(bodies[0].job_id)
  })

  it('keeps an unknown six-field template submission locked and retries identical bytes after remount', async () => {
    const { catalog, templates } = await withTemplates()
    const first = mount({ catalog, submit: async () => { throw new TypeError('unknown') } })
    fireEvent.change(await screen.findByLabelText('原生研究策略模板'), { target: { value: 'concentrated' } })
    fireEvent.click(screen.getByRole('button', { name: '提交研究实验' }))
    await screen.findByText('提交是否生效尚未确认；请保留本次选择，使用原任务编号重试')
    expect(screen.getByLabelText('原生研究策略模板')).toBeDisabled()
    const body = first.bodies[0]
    first.unmount()
    const second = mount({ catalog, submit: async original => ok(await jobFor('QUEUED', original, templates[1])) })
    expect(await screen.findByLabelText('原生研究策略模板')).toHaveValue('concentrated')
    fireEvent.click(screen.getByRole('button', { name: '重试提交同一任务' }))
    await screen.findByText('任务冻结模板：Synthetic concentrated')
    expect(second.bodies).toEqual([body])
  })

  it('preserves the chosen template when switching between factor, Ridge and approved Alpha data', async () => {
    const { catalog } = await withTemplates(await alphaWithSeparateDataset())
    mount({ catalog })
    fireEvent.change(await screen.findByLabelText('原生研究策略模板'), { target: { value: 'concentrated' } })
    const model = screen.getByLabelText('原生研究模型')
    fireEvent.change(model, { target: { value: 'alpha158-lgbm-close1-pilot' } })
    expect(within(screen.getByRole('region', { name: '本次实验核对' })).getByText('输入：原生 Alpha158 的158项特征；不使用登记因子选择')).toBeInTheDocument()
    expect(screen.getByLabelText('原生研究策略模板')).toHaveValue('concentrated')
    expect(screen.queryByLabelText('20日动量')).not.toBeInTheDocument()
    fireEvent.change(model, { target: { value: 'factor-feature-ridge-alpha1' } })
    expect(screen.getByLabelText('原生研究策略模板')).toHaveValue('concentrated')
    expect(screen.getByLabelText('20日动量')).toBeChecked()
    expect(screen.getByText('2 会话 / 95%')).toBeInTheDocument()
  })

  it('blocks an incompatible holding count until an approved smaller template is chosen', async () => {
    const base = structuredClone(fixture.catalog)
    base.datasets[0].instrument_count = 3
    const { catalog } = await withTemplates(base)
    mount({ catalog })
    await screen.findByText('策略模板持仓数超过所选数据的证券数，请选择兼容的模板或数据')
    expect(screen.getByRole('button', { name: '提交研究实验' })).toBeDisabled()
    fireEvent.change(screen.getByLabelText('原生研究策略模板'), { target: { value: 'concentrated' } })
    expect(screen.getByRole('button', { name: '提交研究实验' })).toBeEnabled()
    expect(screen.queryByText('策略模板持仓数超过所选数据的证券数，请选择兼容的模板或数据')).not.toBeInTheDocument()
  })

  it('offers Alpha only when explicitly approved and switches to its independent dataset without factor inputs', async () => {
    const { bodies } = mount({ catalog: await alphaWithSeparateDataset() })
    const methods = await screen.findByLabelText('原生研究模型')
    expect(screen.getByLabelText('原生研究数据')).toHaveValue('synthetic-factor-only-data')
    fireEvent.change(methods, { target: { value: 'alpha158-lgbm-close1-pilot' } })
    expect(screen.getByLabelText('原生研究数据')).toHaveValue(alphaFixture.body.spec.data_id)
    expect(within(screen.getByLabelText('原生研究数据')).queryByRole('option', { name: /Synthetic independent factor dataset/ })).not.toBeInTheDocument()
    expect(screen.queryByLabelText('20日动量')).not.toBeInTheDocument()
    expect(screen.getByText('Alpha158 固定试验配方')).toBeInTheDocument()
    expect(screen.getByText(/组合仍在信号后下一交易日开盘执行，两种收益口径不同/)).toBeInTheDocument()
    expect(screen.getByText(/该配方与原模型工作流不同/)).toBeInTheDocument()
    expect(screen.getByText(/批准预算：最多/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '提交研究实验' }))
    await waitFor(() => expect(bodies).toHaveLength(1))
    expect(bodies[0].spec.model_id).toBe('alpha158-lgbm-close1-pilot')
    expect(bodies[0].spec.factor_ids).toEqual([])
    expect(bodies[0].spec.data_id).toBe(alphaFixture.body.spec.data_id)
  })

  it('restores original factor controls when switching back from Alpha without changing the old recipe', async () => {
    mount({ catalog: await alphaWithSeparateDataset() })
    const methods = await screen.findByLabelText('原生研究模型')
    fireEvent.change(methods, { target: { value: 'alpha158-lgbm-close1-pilot' } })
    fireEvent.change(methods, { target: { value: 'factor-feature-ridge-alpha1' } })
    expect(screen.getByLabelText('20日动量')).toBeChecked()
    expect(screen.getByText(/固定 α=1，处理器仅在训练段拟合/)).toBeInTheDocument()
    expect(screen.queryByText('Alpha158 固定试验配方')).not.toBeInTheDocument()
  })

  it('preserves an unknown Alpha submission with no factor inputs for exact retry', async () => {
    const { bodies } = mount({ catalog: await alphaWithSeparateDataset(), submit: async () => { throw new TypeError('unknown') } })
    fireEvent.change(await screen.findByLabelText('原生研究模型'), { target: { value: 'alpha158-lgbm-close1-pilot' } })
    fireEvent.click(screen.getByRole('button', { name: '提交研究实验' }))
    await screen.findByText('提交是否生效尚未确认；请保留本次选择，使用原任务编号重试')
    fireEvent.click(screen.getByRole('button', { name: '重试提交同一任务' }))
    await waitFor(() => expect(bodies).toHaveLength(2))
    expect(bodies[1]).toEqual(bodies[0])
    expect(bodies[1].spec.factor_ids).toEqual([])
  })

  it('displays Alpha provenance-checked results and warns when constant predictions lack cross-sectional discrimination', async () => {
    const result = structuredClone(alphaFixture.result)
    const row = result.comparison.rows.find(row => row.signal_kind === 'QLIB_ALPHA158_LGBM')! as unknown as Record<string, unknown>
    row.signal_diagnostics = { prediction_unique_values: 1, cross_sectionally_distinct_sessions: 0, constant_score_tie_ranking: true }
    row.ic = { ic: null, rank_ic: null }
    mount({ catalog: alphaFixture.catalog, jobs: [alphaFixture.job], result: async () => signed(result) })
    fireEvent.change(await screen.findByLabelText('原生研究任务'), { target: { value: alphaFixture.body.job_id } })
    await screen.findByText('常数预测；无横截面区分，IC/RankIC未定义；净收益不能视为模型选股能力')
    expect(screen.getByText('Alpha158 · LightGBM')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('tab', { name: 'IC 诊断' }))
    expect(screen.getAllByText('未定义')).toHaveLength(2)
  })

  it('shows default disabled without sample choices or a submit button', async () => {
    const disabled = await signed({ ...authority, schema_version: 'qtrade.research-workbench-catalog.v1', enabled: false, reason: 'OPERATOR_PROFILE_NOT_CONFIGURED' })
    const { fetcher } = mount({ catalog: disabled })
    await screen.findByText('尚未配置可执行研究环境')
    expect(screen.queryByLabelText('原生研究数据')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '提交研究实验' })).not.toBeInTheDocument()
    expect(fetcher.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false)
  })

  it('loads actual factor refs and fixed costs while keeping anonymous submission closed', async () => {
    context.session.authenticated = false
    mount()
    await screen.findByText('执行器尚未确认在线')
    expect(screen.getByLabelText('20日动量')).toBeChecked()
    expect(screen.getByLabelText('5日反转')).toBeChecked()
    expect(screen.getByText('8 / 13 bp')).toBeInTheDocument()
    expect(screen.getByRole('option', { name: '逐因子对照回测' })).toBeInTheDocument()
    expect(screen.queryByRole('option', { name: /Alpha158/ })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: '提交研究实验' })).toBeDisabled()
    expect(screen.queryByText(/\/private\//)).not.toBeInTheDocument()
    expect(screen.getByText(/信号后下一交易日开盘/)).toBeInTheDocument()
  })

  it('authenticates at the independent endpoint and refreshes the existing shared session', async () => {
    context.session.authenticated = false
    const { fetcher } = mount()
    fireEvent.change(await screen.findByLabelText('工作台研究账户'), { target: { value: 'research-user' } })
    fireEvent.change(screen.getByLabelText('工作台研究密码'), { target: { value: 'test-password-123456' } })
    fireEvent.click(screen.getByRole('button', { name: '登录并开放研究提交' }))
    await waitFor(() => expect(context.refresh).toHaveBeenCalledTimes(1))
    expect(screen.getByRole('button', { name: '提交研究实验' })).toBeEnabled()
    expect(fetcher.mock.calls.find(([url]) => String(url).endsWith('/login'))?.[1]).toMatchObject({
      method: 'POST', credentials: 'same-origin', body: JSON.stringify({ user: 'research-user', password: 'test-password-123456' }) })
    expect(screen.queryByLabelText('工作台研究密码')).not.toBeInTheDocument()
  })

  it('keeps failed login friendly and clears password without exposing server details', async () => {
    context.session.authenticated = false
    mount({ loginStatus: 401 })
    fireEvent.change(await screen.findByLabelText('工作台研究账户'), { target: { value: 'research-user' } })
    fireEvent.change(screen.getByLabelText('工作台研究密码'), { target: { value: 'test-password-123456' } })
    fireEvent.click(screen.getByRole('button', { name: '登录并开放研究提交' }))
    await screen.findByText('研究登录已失效或账户密码不正确，请重新登录')
    expect(screen.getByLabelText('工作台研究密码')).toHaveValue('')
    expect(screen.queryByText(/never-show/)).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: '提交研究实验' })).toBeDisabled()
  })

  it('submits the selected contract once, blocks concurrent clicks, and creates a new ID after edits', async () => {
    let release: ((value: ReturnType<typeof ok>) => void) | undefined
    const { bodies } = mount({ submit: async (body, ordinal) => ordinal === 1
      ? new Promise(resolve => { release = resolve }) : ok(await jobFor('QUEUED', body)) })
    const button = await screen.findByRole('button', { name: '提交研究实验' })
    fireEvent.click(button); fireEvent.click(button)
    await waitFor(() => expect(bodies).toHaveLength(1))
    expect(bodies[0].job_id).toMatch(/^[a-f0-9]{32}$/)
    expect(bodies[0].catalog_sha256).toBe(fixture.catalog.catalog_sha256)
    expect(bodies[0].spec.factor_ids).toEqual(fixture.catalog.factors.slice(0, 3).map(row => row.id))
    expect(screen.getByLabelText('原生研究模型')).toBeDisabled()
    await act(async () => { release?.(ok(await jobFor('QUEUED', bodies[0]))) })
    await screen.findByText('已排队，等待执行器领取')
    expect(screen.getByRole('button', { name: /本次选择已提交/ })).toBeDisabled()
    await waitFor(() => expect(screen.getByLabelText('原生研究模型')).toBeEnabled())
    fireEvent.change(screen.getByLabelText('原生研究模型'), { target: { value: 'factor-feature-ridge-alpha1' } })
    fireEvent.click(screen.getByRole('button', { name: /提交研究实验/ }))
    await waitFor(() => expect(bodies).toHaveLength(2))
    expect(bodies[1].job_id).not.toBe(bodies[0].job_id)
    expect(bodies[1].spec.model_id).toBe('factor-feature-ridge-alpha1')
  })

  it('persists a network-unknown request and retries the exact same ID and spec after remount', async () => {
    const first = mount({ submit: async () => { throw new TypeError('network failed') } })
    fireEvent.click(await screen.findByRole('button', { name: '提交研究实验' }))
    await screen.findByText('提交是否生效尚未确认；请保留本次选择，使用原任务编号重试')
    expect(screen.getByLabelText('原生研究模型')).toBeDisabled()
    const original = first.bodies[0]
    expect(window.sessionStorage.getItem('qtrade.native-research-pending.v1')).toBe(JSON.stringify(original))
    first.unmount()
    const second = mount()
    fireEvent.click(await screen.findByRole('button', { name: '重试提交同一任务' }))
    await waitFor(() => expect(second.bodies).toEqual([original]))
    await screen.findByText('已排队，等待执行器领取')
    expect(window.sessionStorage.getItem('qtrade.native-research-pending.v1')).toBeNull()
  })

  it('retains unknown submission on a signed response with a different job identity', async () => {
    mount({ submit: async body => ok(await jobFor('QUEUED', { ...body, job_id: 'b'.repeat(32) })) })
    fireEvent.click(await screen.findByRole('button', { name: '提交研究实验' }))
    await screen.findByText('提交是否生效尚未确认；请保留本次选择，使用原任务编号重试')
    expect(screen.getByRole('button', { name: '重试提交同一任务' })).toBeInTheDocument()
    expect(screen.queryByText('已排队，等待执行器领取')).not.toBeInTheDocument()
  })

  it('polls queued jobs after four seconds, shows verified results, then stops at terminal state', async () => {
    const { fetcher } = mount({ status: body => jobFor('COMPLETE', body) })
    fireEvent.click(await screen.findByRole('button', { name: '提交研究实验' }))
    await screen.findByText('已排队，等待执行器领取')
    await screen.findByText('净组合合同组 1', {}, { timeout: 6000 })
    const statusCalls = () => fetcher.mock.calls.filter(([url]) => /\/jobs\/[a-f0-9]{32}$/.test(String(url))).length
    const before = statusCalls()
    expect(before).toBe(1)
    await act(async () => { await new Promise(resolve => window.setTimeout(resolve, 4200)) })
    expect(statusCalls()).toBe(before)
    expect(screen.getByText('仅本组内可比；不同组不合并排名。')).toBeInTheDocument()
  }, 12000)

  it('shows failed jobs without fetching or inventing return results', async () => {
    const failed = await jobFor('FAILED', fixture.body as Submission)
    const { fetcher } = mount({ jobs: [failed] })
    const select = await screen.findByLabelText('原生研究任务')
    fireEvent.change(select, { target: { value: fixture.body.job_id } })
    await screen.findByText('任务失败；没有被接受的净值、收益或排名')
    expect(fetcher.mock.calls.some(([url]) => String(url).endsWith('/result'))).toBe(false)
    expect(screen.queryByText('0.00%')).not.toBeInTheDocument()
  })

  it('shows empty complete evidence without zero returns or fallback rows', async () => {
    const { evidence_sha256: _hash, ...job } = fixture.job
    void _hash
    mount({ jobs: [job], result: async () => signed({ ...fixture.result, comparison: {
      ...fixture.result.comparison, rows: [], groups: [] } }) })
    fireEvent.change(await screen.findByLabelText('原生研究任务'), { target: { value: fixture.body.job_id } })
    await screen.findByText('此任务尚无可展示的已核验结果；不显示零收益')
    expect(screen.queryByText('0.00%')).not.toBeInTheDocument()
  })

  it('shows actual backend fees and zero cash reference without calling it a market index', async () => {
    const { evidence_sha256: _hash, ...job } = fixture.job
    void _hash
    mount({ jobs: [job] })
    fireEvent.change(await screen.findByLabelText('原生研究任务'), { target: { value: fixture.body.job_id } })
    await screen.findByText('净组合合同组 1')
    const row = screen.getByRole('row', { name: /20日动量/ })
    const cells = within(row).getAllByRole('cell')
    const expected = fixture.result.comparison.rows.find(value => value.factor_ref.factor_id === 'qtrade.price.momentum20')!
    expect(cells[5]).toHaveTextContent(Number(expected.fees_cny).toFixed(2))
    expect(within(cells[5]).getByTitle(expected.fees_cny)).toBeInTheDocument()
    expect(cells[6]).toHaveTextContent('0.00%')
    expect(cells[7]).toHaveTextContent('现金零收益参考，并非市场指数')
    expect(screen.getByRole('columnheader', { name: '实际费用（元）' })).toBeInTheDocument()
  })

  it('shows missing costs and reference as unavailable for older sealed result rows', async () => {
    const { evidence_sha256: _hash, ...job } = fixture.job
    void _hash
    mount({ jobs: [job], result: async () => signed({ ...fixture.result, comparison: {
      ...fixture.result.comparison, rows: fixture.result.comparison.rows.map(value => {
        const { fees_cny, benchmark, ...row } = value
        void fees_cny; void benchmark
        return row
      }) } }) })
    fireEvent.change(await screen.findByLabelText('原生研究任务'), { target: { value: fixture.body.job_id } })
    await screen.findByText('净组合合同组 1')
    const cells = within(screen.getByRole('row', { name: /20日动量/ })).getAllByRole('cell')
    expect(cells[5]).toHaveTextContent('未提供')
    expect(cells[7]).toHaveTextContent('未提供')
    expect(screen.queryByText('现金零收益参考，并非市场指数')).not.toBeInTheDocument()
  })
})
