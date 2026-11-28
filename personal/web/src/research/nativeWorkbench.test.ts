import { describe, expect, it, vi, afterEach } from 'vitest'
import fixture from './nativeWorkbench.fixture.json'
import ridgeFixture from './nativeWorkbenchRidge.fixture.json'
// Synthetic backend contract only; model/native execution are declared doubles.
// This fixture is neither market performance nor a protected ASGI acceptance run.
import alphaFixture from './nativeWorkbenchAlpha.fixture.json'
import { alphaModelId, checkedLocalServiceHealth, checkedNativeCatalog, checkedNativeJob, checkedNativeJobs, checkedNativeResult, completedNativeJob, defaultNativeSpec, localServiceHealth, nativeConstantWarning, nativeRequest, NativeRequestError, pollNativeJob, readPending, selectedNativeTemplate, selectionIssue, submissionFor } from './nativeWorkbench'
import type { NativeCatalog, NativeFrozenRidge, NativeSpec, NativeStrategyTemplate, Submission } from './nativeWorkbench'
import { canonicalJson, sha256Hex } from './strategyIdentity'

async function signed(value: object) {
  const body = { ...value } as Record<string, unknown>
  delete body.evidence_sha256
  return { ...body, evidence_sha256: await sha256Hex(canonicalJson(body)) }
}
async function catalogWith(change: (value: typeof fixture.catalog) => void) {
  const value = structuredClone(fixture.catalog)
  change(value)
  const body = { ...value } as Record<string, unknown>
  delete body.evidence_sha256; delete body.catalog_sha256
  return signed({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) })
}
function syntheticTemplates() {
  const initial: NativeStrategyTemplate = { ...structuredClone(fixture.catalog.execution_profile),
    portfolio: { ...fixture.catalog.execution_profile.portfolio, method: 'TopkDropout' },
    id: 'baseline', label: 'Synthetic baseline', strategy_id: 'factor-' + 'a'.repeat(64), strategy_version: 'a'.repeat(64) }
  const concentrated: NativeStrategyTemplate = { ...structuredClone(initial), id: 'concentrated',
    label: 'Synthetic concentrated', strategy_id: 'factor-' + 'b'.repeat(64), strategy_version: 'b'.repeat(64),
    evidence_sha256: 'c'.repeat(64), portfolio: { ...initial.portfolio, topk: 2, n_drop: 1, risk_degree: '0.95' } }
  return [initial, concentrated]
}
async function templateCatalog(change?: (value: Record<string, unknown>) => void) {
  const value: Record<string, unknown> = { ...structuredClone(fixture.catalog),
    strategy_templates: syntheticTemplates(), default_strategy_id: 'baseline' }
  delete value.evidence_sha256; delete value.catalog_sha256
  change?.(value)
  return signed({ ...value, catalog_sha256: await sha256Hex(canonicalJson(value)) })
}
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers() })

function healthBody(observed_at = new Date().toISOString()) {
  const authority = Object.fromEntries(['classification', 'point_in_time', 'realtime_readiness',
    'real_data_paper_readiness', 'external_order_transmission', 'live_trading_enabled', 'promotion']
    .map(key => [key, (fixture.catalog as Record<string, unknown>)[key]]))
  return { ...authority, scope: 'ISOLATED_RESEARCH_JOBS_ONLY', observed_at,
    worker_process_running: true, no_automatic_claim_replay: true, paper_admission: false, model_activation: false }
}

describe('optional local executor health', () => {
  it('allows bounded host clock skew only for process health and rejects beyond five seconds', async () => {
    const now = Date.now()
    const current = await signed(healthBody(new Date(now + 1753).toISOString()))
    expect((await checkedLocalServiceHealth(current, now)).worker_process_running).toBe(true)
    expect((await checkedLocalServiceHealth(await signed(healthBody(new Date(now + 5000).toISOString())), now)).worker_process_running).toBe(true)
    await expect(checkedLocalServiceHealth(await signed(healthBody(new Date(now + 5001).toISOString())), now)).rejects.toThrow()
  })
  it('accepts the actual signed endpoint shape and projects only safe health fields', async () => {
    const value = healthBody()
    expect(await checkedLocalServiceHealth(await signed(value))).toEqual({ observed_at: value.observed_at, worker_process_running: true })
    expect((await checkedLocalServiceHealth(await signed({ ...value, worker_process_running: false }))).worker_process_running).toBe(false)
    await expect(checkedLocalServiceHealth({ ...await signed(value), worker_process_running: false })).rejects.toThrow()
  })
  it.each(['scope', 'worker_process_running', 'no_automatic_claim_replay', 'paper_admission', 'model_activation',
    'live_trading_enabled', 'external_order_transmission', 'point_in_time', 'realtime_readiness',
    'real_data_paper_readiness', 'promotion', 'classification', 'pid', 'server_path'])('rejects a rehashed health contract violation: %s', async field => {
    const value: Record<string, unknown> = healthBody()
    value[field] = field !== 'worker_process_running' && typeof value[field] === 'boolean' ? !value[field] : 'invalid'
    await expect(checkedLocalServiceHealth(await signed(value))).rejects.toThrow()
  })
  it.each(['2000-01-01T00:00:00Z', '2100-01-01T00:00:00Z', '2026-10-29T12:00:00', 'invalid'])('rejects old, future or unaware health clocks: %s', async observed_at => {
    await expect(checkedLocalServiceHealth(await signed(healthBody(observed_at)))).rejects.toThrow()
  })
  it('rejects the exact thirty second boundary and performs a bounded same-origin no-store read', async () => {
    const now = Date.now(), observed_at = new Date(now - 30_000).toISOString()
    await expect(checkedLocalServiceHealth(await signed(healthBody(observed_at)), now)).rejects.toThrow()
    const body = healthBody(), value = await signed(body)
    const fetcher = vi.fn(async () => new Response(JSON.stringify(value)))
    vi.stubGlobal('fetch', fetcher)
    expect(await localServiceHealth()).toEqual({ observed_at: body.observed_at, worker_process_running: true })
    expect(fetcher).toHaveBeenCalledWith('/api/research/local-service', expect.objectContaining({ credentials: 'same-origin', cache: 'no-store', signal: expect.any(AbortSignal) }))
    vi.stubGlobal('fetch', vi.fn(async () => new Response(' '.repeat(4097))))
    await expect(localServiceHealth()).rejects.toThrow('过大')
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{}', { status: 404 })))
    await expect(localServiceHealth()).rejects.toBeInstanceOf(NativeRequestError)
  })
  it('times out even when a fetch ignores cancellation', async () => {
    vi.useFakeTimers()
    const fetcher = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      void input; void init
      return new Promise<Response>(() => {})
    })
    vi.stubGlobal('fetch', fetcher)
    const result = expect(localServiceHealth()).rejects.toThrow('超时')
    await vi.advanceTimersByTimeAsync(3000)
    await result
    expect(fetcher.mock.calls[0][1]?.signal?.aborted).toBe(true)
  })
})

describe('native workbench contract', () => {
  it('selects a frozen model identity and preserves its scope and unknown request retry', async () => {
    const saved: NativeFrozenRidge = { id: 'saved-ridge', label: 'Synthetic saved model',
      data_id: fixture.body.spec.data_id, model_id: 'factor-model-' + '3'.repeat(32),
      specification_sha256: '4'.repeat(64), manifest_sha256: '5'.repeat(64),
      ordered_factor_refs: fixture.catalog.factors.slice(0, 2).map(row => row.ref),
      segments: fixture.body.spec.segments as NativeSpec['segments'] }
    const catalog = await checkedNativeCatalog(await catalogWith(value => Object.assign(value, { frozen_ridge_models: [saved] }))) as NativeCatalog
    const spec: NativeSpec = { ...fixture.body.spec as NativeSpec, model_id: 'factor-feature-ridge-alpha1', frozen_model_id: saved.id }
    expect(selectionIssue(spec, catalog)).toBeNull()
    expect(selectionIssue({ ...spec, factor_ids: [...spec.factor_ids].reverse() }, catalog)).toMatch(/冻结模型/)
    expect(selectionIssue({ ...spec, frozen_model_id: 'unknown' }, catalog)).toMatch(/冻结模型/)
    const body = submissionFor(catalog, spec, fixture.body.job_id)
    expect(readPending(JSON.stringify(body))).toEqual(body)
    expect(readPending(JSON.stringify({ ...body, spec: { ...spec, model_id: 'factor-only' } }))).toBeNull()
    const reply = await signed({ ...fixture.job, spec, catalog_sha256: catalog.catalog_sha256, model_artifact: saved })
    const job = await checkedNativeJob(reply, body, catalog)
    expect(job.model_artifact).toEqual(saved)
    await expect(checkedNativeJob(await signed({ ...reply, model_artifact: { ...saved, manifest_sha256: '6'.repeat(64) } }), job, catalog)).rejects.toThrow('任务回应')
    const missing: Record<string, unknown> = { ...reply }; delete missing.model_artifact
    await expect(checkedNativeJob(await signed(missing), body, catalog)).rejects.toThrow('任务回应')
    const result = await checkedNativeResult(await signed({ ...ridgeFixture.result, ...reply }), job, catalog)
    expect(result.model_artifact?.manifest_sha256).toBe(saved.manifest_sha256)
  })

  it.each(['private-path', 'unknown-data', 'unknown-ref', 'bad-model-id', 'duplicate'])(
    'rejects a rehashed invalid model-artifact catalog: %s', async kind => {
      const saved: Record<string, unknown> = { id: 'saved-ridge', label: 'Synthetic model',
        data_id: fixture.body.spec.data_id, model_id: 'factor-model-' + '3'.repeat(32),
        specification_sha256: '4'.repeat(64), manifest_sha256: '5'.repeat(64),
        ordered_factor_refs: fixture.catalog.factors.slice(0, 2).map(row => row.ref), segments: fixture.body.spec.segments }
      if (kind === 'private-path') saved.root = '/private/model'
      if (kind === 'unknown-data') saved.data_id = 'unknown'
      if (kind === 'unknown-ref') saved.ordered_factor_refs = [{ ...fixture.catalog.factors[0].ref, definition_sha256: '8'.repeat(64) }]
      if (kind === 'bad-model-id') saved.model_id = 'ACTIVE'
      await expect(checkedNativeCatalog(await catalogWith(value => Object.assign(value,
        { frozen_ridge_models: kind === 'duplicate' ? [saved, saved] : [saved] })))).rejects.toThrow('目录')
    })
  it('selects only approved frozen settings while preserving the legacy five-field request', async () => {
    const old = await checkedNativeCatalog(fixture.catalog) as NativeCatalog
    const legacy = defaultNativeSpec(old.datasets[0], old)!
    expect(legacy).not.toHaveProperty('strategy_id')
    const legacySmall = { ...old, datasets: old.datasets.map(row => ({ ...row, instrument_count: 3 })) }
    expect(legacySmall.execution_profile.portfolio.topk).toBeGreaterThan(3)
    expect(selectionIssue(legacy, legacySmall)).toBeNull()
    expect(selectionIssue({ ...legacy, strategy_id: 'baseline' }, old)).toMatch(/策略模板不在/)
    const catalog = await checkedNativeCatalog(await templateCatalog()) as NativeCatalog
    const spec = defaultNativeSpec(catalog.datasets[0], catalog)!
    expect(spec.strategy_id).toBe('baseline')
    expect(selectedNativeTemplate(catalog, { ...spec, strategy_id: 'concentrated' })?.portfolio.risk_degree).toBe('0.95')
    expect(selectionIssue({ ...spec, strategy_id: 'not-approved' }, catalog)).toMatch(/策略模板不在/)
    const small = { ...catalog, datasets: catalog.datasets.map(row => ({ ...row, instrument_count: 3 })) }
    expect(selectionIssue(spec, small)).toMatch(/持仓数超过/)
    const selected = { ...spec, strategy_id: 'concentrated' }
    expect(selectionIssue(selected, small)).toBeNull()
    const body = submissionFor(catalog, selected, 'a'.repeat(32))
    expect(readPending(JSON.stringify(body))).toEqual(body)
    expect(body.spec).not.toHaveProperty('reference_definition')
    expect(readPending(JSON.stringify({ ...body, spec: { ...body.spec, risk_degree: '0.99' } }))).toBeNull()
  })

  it.each(['duplicate-id', 'duplicate-evidence', 'unknown-default', 'default-cost', 'partial',
    'too-many', 'private-definition', 'identity', 'unsafe-execution'])(
    'rejects a rehashed invalid approved template catalog: %s', async kind => {
      const value = await templateCatalog(body => {
        const templates = body.strategy_templates as Array<NativeStrategyTemplate & Record<string, unknown>>
        if (kind === 'duplicate-id') templates[1].id = templates[0].id
        if (kind === 'duplicate-evidence') templates[1].evidence_sha256 = templates[0].evidence_sha256
        if (kind === 'unknown-default') body.default_strategy_id = 'unknown'
        if (kind === 'default-cost') templates[0].portfolio.risk_degree = '0.9'
        if (kind === 'partial') delete body.default_strategy_id
        if (kind === 'too-many') body.strategy_templates = Array.from({ length: 9 }, (_, i) => ({ ...templates[0], id: `template-${i}` }))
        if (kind === 'private-definition') templates[1].reference_definition = { path: '/private/definition.json' }
        if (kind === 'identity') templates[1].strategy_id = 'factor-' + 'd'.repeat(64)
        if (kind === 'unsafe-execution') (templates[1].execution as unknown as Record<string, unknown>).timing = 'SAME_DAY_CLOSE'
      })
      await expect(checkedNativeCatalog(value)).rejects.toThrow('目录')
    })

  it('binds the selected public snapshot to a job and its later result without guessing from current defaults', async () => {
    const catalog = await checkedNativeCatalog(await templateCatalog()) as NativeCatalog
    const spec = { ...fixture.body.spec, strategy_id: 'concentrated' } as NativeSpec
    const body = submissionFor(catalog, spec, fixture.body.job_id)
    const strategy_template = catalog.strategy_templates![1]
    const reply = await signed({ ...fixture.job, catalog_sha256: catalog.catalog_sha256, spec, strategy_template })
    const job = await checkedNativeJob(reply, body, catalog)
    expect(job.strategy_template).toEqual(strategy_template)
    await expect(checkedNativeJob(await signed({ ...reply, strategy_template: catalog.strategy_templates![0] }), body, catalog)).rejects.toThrow('任务回应')
    const changed = { ...strategy_template, execution: { ...strategy_template.execution, buy_cost_bps: '9' } }
    await expect(checkedNativeJob(await signed({ ...reply, strategy_template: changed }), job)).rejects.toThrow('任务回应')
    const result = await signed({ ...fixture.result, ...reply, strategy_template: changed })
    await expect(checkedNativeResult(result, job, catalog)).rejects.toThrow('任务回应')
    const legacySpec = { ...fixture.body.spec } as NativeSpec
    const defaultJob = await checkedNativeJob(await signed({ ...reply, spec: legacySpec,
      strategy_template: catalog.strategy_templates![0] }), undefined, catalog)
    expect(defaultJob.spec).not.toHaveProperty('strategy_id')
    await expect(checkedNativeJob(await signed({ ...reply, spec: legacySpec }), undefined, catalog)).rejects.toThrow('任务回应')
    const missing: Record<string, unknown> = { ...reply }
    delete missing.strategy_template
    await expect(checkedNativeJob(await signed(missing), body, catalog)).rejects.toThrow('任务回应')
  })

  it('keeps historical factor results bound to their original sealed job across a successor catalog', async () => {
    const successor = await checkedNativeCatalog(await catalogWith(value => { value.datasets[0].label += ' successor' })) as NativeCatalog
    const job = await checkedNativeJob(fixture.job)
    expect(successor.catalog_sha256).not.toBe(job.catalog_sha256)
    expect((await checkedNativeResult(fixture.result, job, successor)).job_id).toBe(job.job_id)
    const changed = await signed({ ...fixture.result, spec: { ...fixture.result.spec, portfolio_segment: 'valid' } })
    await expect(checkedNativeResult(changed, job, successor)).rejects.toThrow('任务回应')
    await expect(checkedNativeResult(fixture.result, job, { ...successor, catalog_sha256: job.catalog_sha256,
      profile_sha256: '0'.repeat(64) })).rejects.toThrow()
  })

  it('does not substitute a successor catalog for the original Alpha recipe', async () => {
    const successor = await checkedNativeCatalog(fixture.catalog) as NativeCatalog
    const job = await checkedNativeJob(alphaFixture.job)
    expect(successor.catalog_sha256).not.toBe(job.catalog_sha256)
    await expect(checkedNativeResult(alphaFixture.result, job, successor)).rejects.toThrow()
  })

  it('accepts the synthetic Alpha backend catalog and provenance without registered factor inputs', async () => {
    const catalog = await checkedNativeCatalog(alphaFixture.catalog) as NativeCatalog
    const model = catalog.models.find(row => row.id === alphaModelId)!
    const data = catalog.datasets.find(row => row.id === alphaFixture.body.spec.data_id)!
    const spec = defaultNativeSpec(data, catalog, alphaModelId)!
    expect(model.mode).toBe('QLIB_ALPHA158_LGBM')
    expect(spec.factor_ids).toEqual([])
    expect(selectionIssue(spec, catalog)).toBeNull()
    expect(selectionIssue({ ...spec, factor_ids: [catalog.factors[0].id] }, catalog)).toMatch(/不能选择注册因子/)
    const body = submissionFor(catalog, spec, 'a'.repeat(32))
    expect(readPending(JSON.stringify(body))).toEqual(body)
    const job = await checkedNativeJob(alphaFixture.job, alphaFixture.body as Submission)
    const result = await checkedNativeResult(alphaFixture.result, job, catalog)
    expect(result.comparison.rows.some(row => row.signal_kind === 'QLIB_ALPHA158_LGBM')).toBe(true)
  })

  it('verifies the actual comparison portable decimal projection against the original numeric recipe hash', async () => {
    const catalog = await checkedNativeCatalog(alphaFixture.catalog) as NativeCatalog
    const job = await checkedNativeJob(alphaFixture.job)
    const value = structuredClone(alphaFixture.result)
    const row = value.comparison.rows.find(row => row.signal_kind === 'QLIB_ALPHA158_LGBM')! as unknown as Record<string, unknown>
    const model = (row.model_ref as Record<string, unknown>).model as Record<string, unknown>
    const fields = ['colsample_bytree', 'learning_rate', 'subsample', 'lambda_l1', 'lambda_l2']
    // Match the real _portable projection without modifying the sealed fixture.
    for (const key of fields) model[key] = String(model[key])
    const before = JSON.stringify(value)
    const result = await checkedNativeResult(await signed(value), job, catalog)
    expect(result.comparison.rows).toHaveLength(1)
    expect(JSON.stringify(value)).toBe(before)
    expect(typeof model.learning_rate).toBe('string')
  })

  it.each(['0.20', '00.2', '0.2e0', '+0.2', ' 0.2', '0.2 ', 'NaN', 'Infinity', '-Infinity',
    '0.20000000000000001', '0.3', 0.3, null, true])('rejects altered projected model value or spelling: %s', async value => {
    const catalog = await checkedNativeCatalog(alphaFixture.catalog) as NativeCatalog
    const result = structuredClone(alphaFixture.result)
    const row = result.comparison.rows.find(row => row.signal_kind === 'QLIB_ALPHA158_LGBM')! as unknown as Record<string, unknown>
    ((row.model_ref as Record<string, unknown>).model as Record<string, unknown>).learning_rate = value
    await expect(checkedNativeResult(await signed(result), await checkedNativeJob(alphaFixture.job), catalog)).rejects.toThrow()
  })

  it('preserves the original recipe hash check for non-model fields and rejects projected non-finite numbers', async () => {
    const catalog = await checkedNativeCatalog(alphaFixture.catalog) as NativeCatalog
    const job = await checkedNativeJob(alphaFixture.job)
    for (const invalid of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      const result = structuredClone(alphaFixture.result)
      const row = result.comparison.rows.find(row => row.signal_kind === 'QLIB_ALPHA158_LGBM')! as unknown as Record<string, unknown>
      ((row.model_ref as Record<string, unknown>).model as Record<string, unknown>).learning_rate = invalid
      await expect(checkedNativeResult(await signed(result), job, catalog)).rejects.toThrow()
    }
    const result = structuredClone(alphaFixture.result)
    const row = result.comparison.rows.find(row => row.signal_kind === 'QLIB_ALPHA158_LGBM')! as unknown as Record<string, unknown>
    ((row.model_ref as Record<string, unknown>).model as Record<string, unknown>).num_leaves = '210'
    await expect(checkedNativeResult(await signed(result), job, catalog)).rejects.toThrow()
    await expect(checkedNativeResult({ ...alphaFixture.result, evidence_sha256: '0'.repeat(64) }, job, catalog)).rejects.toThrow()
  })

  it.each(['unapproved', 'scope', 'sessions', 'label', 'budget', 'mapping'])('rejects altered Alpha approval contract: %s', async kind => {
    const value = structuredClone(alphaFixture.catalog)
    const model = value.models.find(row => row.id === alphaModelId)! as unknown as Record<string, unknown>
    const data = value.datasets.find(row => row.id === alphaFixture.body.spec.data_id)!
    if (kind === 'unapproved') model.dataset_ids = ['not-approved']
    if (kind === 'scope') data.instrument_count = 101
    if (kind === 'sessions') data.sessions = Array.from({ length: 65 }, (_, index) => `2021-${String(1 + Math.floor(index / 28)).padStart(2, '0')}-${String(index % 28 + 1).padStart(2, '0')}`)
    if (kind === 'label') model.label = { kind: 'RAW_CLOSE_TO_CLOSE', horizon_sessions: 2, formula: 'Ref($close,-2)/$close-1' }
    if (kind === 'budget') (model.budgets as { model: { feature_cells: number } }).model.feature_cells = 100 * 64 * 158 + 1
    if (kind === 'mapping') data.model_ids = ['factor-only', 'factor-feature-ridge-alpha1']
    const body = { ...value } as Record<string, unknown>
    delete body.evidence_sha256; delete body.catalog_sha256
    await expect(checkedNativeCatalog(await signed({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) }))).rejects.toThrow()
  })

  it('enforces Alpha split maturity and independent feature budget without clipping the approved dataset', async () => {
    const catalog = await checkedNativeCatalog(alphaFixture.catalog) as NativeCatalog
    const data = catalog.datasets.find(row => row.id === alphaFixture.body.spec.data_id)!
    const spec = defaultNativeSpec(data, catalog, alphaModelId)!
    const changed = structuredClone(spec)
    changed.segments[0].end = data.sessions[1]
    changed.segments[1].start = data.sessions[2]
    expect(selectionIssue(changed, catalog)).toMatch(/训练至少 3 会话/)
    const limited = structuredClone(catalog)
    const model = limited.models.find(row => row.id === alphaModelId)!
    model.budgets.model.feature_cells = 1
    expect(selectionIssue(spec, limited)).toMatch(/超过已批准预算/)
    const denied = { ...data, id: 'unit-unapproved', model_ids: ['factor-only', 'factor-feature-ridge-alpha1'] as const }
    expect(selectionIssue({ ...spec, data_id: denied.id }, { ...catalog, datasets: [...catalog.datasets,
      { ...denied, model_ids: [...denied.model_ids] }] })).toMatch(/批准范围/)
  })

  it.each(['contract', 'provenance', 'recipe', 'diagnostics', 'factor'])('rejects altered Alpha accepted result: %s', async kind => {
    const catalog = await checkedNativeCatalog(alphaFixture.catalog) as NativeCatalog
    const job = await checkedNativeJob(alphaFixture.job)
    const value = structuredClone(alphaFixture.result)
    const row = value.comparison.rows.find(row => row.signal_kind === 'QLIB_ALPHA158_LGBM')! as unknown as Record<string, unknown>
    if (kind === 'contract') row.feature_contract = null
    if (kind === 'provenance') row.model_ref = null
    if (kind === 'recipe') ((row.model_ref as Record<string, unknown>).fit as { num_boost_round: number }).num_boost_round = 301
    if (kind === 'diagnostics') row.signal_diagnostics = { prediction_unique_values: 1, cross_sectionally_distinct_sessions: 0, constant_score_tie_ranking: false }
    if (kind === 'factor') row.factor_ref = catalog.factors[0].ref
    await expect(checkedNativeResult(await signed(value), job, catalog)).rejects.toThrow()
  })

  it('marks constant Alpha score ties without inventing defined IC', async () => {
    const catalog = await checkedNativeCatalog(alphaFixture.catalog) as NativeCatalog
    const value = structuredClone(alphaFixture.result)
    const row = value.comparison.rows.find(row => row.signal_kind === 'QLIB_ALPHA158_LGBM')! as unknown as Record<string, unknown>
    row.signal_diagnostics = { prediction_unique_values: 1, cross_sectionally_distinct_sessions: 0, constant_score_tie_ranking: true }
    row.ic = { ic: null, rank_ic: null }
    const job = await checkedNativeJob(alphaFixture.job)
    const result = await checkedNativeResult(await signed(value), job, catalog)
    expect(nativeConstantWarning(result.comparison.rows.find(row => row.signal_kind === 'QLIB_ALPHA158_LGBM')!)).toMatch(/净收益不能视为模型选股能力/)
    row.ic = { ic: '0', rank_ic: null }
    await expect(checkedNativeResult(await signed(value), job, catalog)).rejects.toThrow()
  })
  it('accepts actual backend READY/Registry/orchestration fixture without normalizing its hashes', async () => {
    const catalog = await checkedNativeCatalog(fixture.catalog) as NativeCatalog
    const job = await checkedNativeJob(fixture.job, fixture.body as Submission)
    const result = await checkedNativeResult(fixture.result, job)
    expect(catalog.factors).toHaveLength(4)
    expect(catalog.worker_state).toBe('UNKNOWN')
    expect(result.comparison.rows).toHaveLength(2)
    expect(result.comparison.rows[0].fees_cny).toBe(fixture.result.comparison.rows[0].fees_cny)
    expect(result.comparison.rows[0].benchmark).toBe('CASH_ZERO_REFERENCE')
    expect(result.comparison.groups.filter(row => row.kind === 'NET_PORTFOLIO')).toHaveLength(1)
  })

  it('accepts the separate fixed Ridge backend fixture and its model result contract', async () => {
    await checkedNativeCatalog(ridgeFixture.catalog)
    const result = await checkedNativeResult(ridgeFixture.result, await checkedNativeJob(ridgeFixture.job, ridgeFixture.body as Submission))
    expect(result.comparison.rows).toHaveLength(3)
    expect(result.comparison.rows.some(row => row.signal_kind === 'FACTOR_RIDGE')).toBe(true)
  })

  it('accepts a declared model subset without inventing a fixed two-model menu', async () => {
    const value = await catalogWith(row => { row.models = row.models.filter(model => model.id === 'factor-feature-ridge-alpha1') })
    const catalog = await checkedNativeCatalog(value) as NativeCatalog
    expect(catalog.models).toHaveLength(1)
    expect(defaultNativeSpec(catalog.datasets[0], catalog)?.model_id).toBe('factor-feature-ridge-alpha1')
  })

  it('accepts explicitly signed disabled state and rejects unavailable fake defaults', async () => {
    const { classification, point_in_time, realtime_readiness, real_data_paper_readiness,
      external_order_transmission, live_trading_enabled, promotion } = fixture.catalog
    const disabled = await signed({ classification, point_in_time, realtime_readiness, real_data_paper_readiness,
      external_order_transmission, live_trading_enabled, promotion,
      schema_version: 'qtrade.research-workbench-catalog.v1', enabled: false, reason: 'OPERATOR_PROFILE_NOT_CONFIGURED' })
    expect((await checkedNativeCatalog(disabled)).enabled).toBe(false)
    await expect(checkedNativeCatalog({})).rejects.toThrow()
    await expect(checkedNativeCatalog({ ...disabled, enabled: true })).rejects.toThrow()
  })

  it.each(['live_trading_enabled', 'external_order_transmission', 'point_in_time', 'model_activation', 'paper_admission', 'active_model_mutation'])('rejects rehashed authority escalation: %s', async key => {
    const value = await catalogWith(row => { (row as unknown as Record<string, unknown>)[key] = true })
    await expect(checkedNativeCatalog(value)).rejects.toThrow()
  })

  it.each(['hash', 'reference', 'calendar', 'binding', 'model', 'execution'])('rejects altered or rehashed invalid catalog: %s', async kind => {
    let value: unknown = fixture.catalog
    if (kind === 'hash') value = { ...fixture.catalog, catalog_sha256: '0'.repeat(64) }
    else value = await catalogWith(row => {
      if (kind === 'reference') row.factors[0].ref.definition_sha256 = '0'.repeat(64)
      if (kind === 'calendar') row.datasets[0].sessions.push(row.datasets[0].sessions[0])
      if (kind === 'binding') row.datasets[0].data_binding.actual_end = '2020-01-01'
      if (kind === 'model') row.models[0].id = 'unapproved'
      if (kind === 'execution') row.execution_profile.execution.timing = 'SAME_DAY_CLOSE'
    })
    await expect(checkedNativeCatalog(value)).rejects.toThrow()
  })

  it('freezes exact selections, validates exchange boundaries, and never mutates retry bodies', async () => {
    const catalog = await checkedNativeCatalog(fixture.catalog) as NativeCatalog
    const spec = defaultNativeSpec(catalog.datasets[0], catalog)!
    expect(selectionIssue(spec, catalog)).toBeNull()
    const first = submissionFor(catalog, spec, '1'.repeat(32))
    spec.factor_ids.pop()
    expect(first.spec.factor_ids).toHaveLength(3)
    expect(readPending(JSON.stringify(first))).toEqual(first)
    expect(readPending('{bad')).toBeNull()
    expect(readPending(JSON.stringify({ ...first, secret: 'not-allowed' }))).toBeNull()
    spec.segments[1].start = spec.segments[0].end
    expect(selectionIssue(spec, catalog)).toMatch(/连续且不重叠/)
    expect(() => submissionFor(catalog, spec, '2'.repeat(32))).toThrow()
    expect(defaultNativeSpec({ ...catalog.datasets[0], sessions: ['2026-10-28'] }, catalog)).toBeNull()
  })

  it('defaults multi-year data to last-year test and preceding-year validation', async () => {
    const catalog = await checkedNativeCatalog(fixture.catalog) as NativeCatalog
    const data = { ...catalog.datasets[0], sessions: ['2023-12-29', '2024-12-31', '2025-01-02', '2025-12-31', '2026-01-05', '2026-10-28'] }
    expect(defaultNativeSpec(data, catalog)?.segments).toEqual([
      { name: 'train', start: '2023-12-29', end: '2024-12-31' },
      { name: 'valid', start: '2025-01-02', end: '2025-12-31' },
      { name: 'test', start: '2026-01-05', end: '2026-10-28' },
    ])
  })

  it('checks complete job identity and a sealed list of unsigned job rows', async () => {
    const { evidence_sha256: _hash, ...job } = fixture.job
    void _hash
    const { classification, point_in_time, realtime_readiness, real_data_paper_readiness,
      external_order_transmission, live_trading_enabled, promotion } = fixture.catalog
    expect(await checkedNativeJobs(await signed({ classification, point_in_time, realtime_readiness,
      real_data_paper_readiness, external_order_transmission, live_trading_enabled, promotion, jobs: [job] }))).toHaveLength(1)
    await expect(checkedNativeJob(fixture.job, { ...fixture.body as Submission, job_id: '0'.repeat(32) })).rejects.toThrow()
    await expect(checkedNativeJob(await signed({ ...fixture.job, model_activation: true }), fixture.body as Submission)).rejects.toThrow()
    await expect(checkedNativeJob(await signed({ ...fixture.job, spec: { ...fixture.job.spec, portfolio_segment: 'valid' } }), fixture.body as Submission)).rejects.toThrow()
  })

  it.each(['rank', 'group', 'contract', 'nonfinite'])('rejects rehashed incompatible result: %s', async kind => {
    const value = structuredClone(fixture.result)
    if (kind === 'rank') value.comparison.rows[0].performance_rank = 99
    if (kind === 'group') value.comparison.groups[1].row_ids = [value.comparison.rows[1].row_id]
    if (kind === 'contract') value.comparison.groups[1].contract_sha256 = 'f'.repeat(64)
    if (kind === 'nonfinite') value.comparison.rows[0].metrics.total_return_net = 'NaN'
    await expect(checkedNativeResult(await signed(value), await checkedNativeJob(fixture.job))).rejects.toThrow()
  })

  it('accepts empty complete results and rejects fabricated zero metrics on a failed row', async () => {
    const job = await checkedNativeJob(fixture.job)
    const empty = await checkedNativeResult(await signed({ ...fixture.result, comparison: {
      ...fixture.result.comparison, rows: [], groups: [] } }), job)
    expect(empty.comparison.rows).toEqual([])
    const failed = { ...fixture.result.comparison.rows[0], state: 'FAILED_NO_ACCEPTED_BACKTEST_RESULT',
      metrics: null, ic: null, performance_rank: null, net_group_id: null, ic_group_id: null,
      fees_cny: null, benchmark: null }
    await expect(checkedNativeResult(await signed({ ...fixture.result, comparison: {
      ...fixture.result.comparison, rows: [{ ...failed, metrics: { total_return_net: '0' } }], groups: [] } }), job)).rejects.toThrow()
  })

  it.each(['-1', '1e3', 'NaN', 'Infinity', 0, true, {}])('rejects an invalid actual fee: %s', async fees => {
    const value = await signed({ ...fixture.result, comparison: { ...fixture.result.comparison,
      rows: fixture.result.comparison.rows.map((row, index) => index === 0 ? { ...row, fees_cny: fees } : row) } })
    await expect(checkedNativeResult(value, await checkedNativeJob(fixture.job))).rejects.toThrow()
  })

  it('accepts older sealed results without cost/reference fields, without filling either value', async () => {
    const rows = fixture.result.comparison.rows.map(value => {
      const { fees_cny, benchmark, ...row } = value
      void fees_cny; void benchmark
      return row
    })
    const result = await checkedNativeResult(await signed({ ...fixture.result,
      comparison: { ...fixture.result.comparison, rows } }), await checkedNativeJob(fixture.job))
    expect(result.comparison.rows[0].fees_cny).toBeUndefined()
    expect(result.comparison.rows[0].benchmark).toBeUndefined()
  })

  it('rejects non-string references and accepted fee or benchmark claims on a rejected row', async () => {
    const expected = await checkedNativeJob(fixture.job)
    await expect(checkedNativeResult(await signed({ ...fixture.result, comparison: {
      ...fixture.result.comparison, rows: fixture.result.comparison.rows.map(row => ({ ...row, benchmark: 0 })) } }), expected)).rejects.toThrow()
    const failed = { ...fixture.result.comparison.rows[0], state: 'FAILED_NO_ACCEPTED_BACKTEST_RESULT',
      metrics: null, ic: null, performance_rank: null, net_group_id: null, ic_group_id: null,
      fees_cny: null, benchmark: null }
    const failedResult = { ...fixture.result, comparison: { ...fixture.result.comparison, rows: [failed], groups: [] } }
    expect((await checkedNativeResult(await signed(failedResult), expected)).comparison.rows[0].fees_cny).toBeNull()
    for (const claim of [{ fees_cny: '0' }, { benchmark: 'CASH_ZERO_REFERENCE' }]) {
      await expect(checkedNativeResult(await signed({ ...failedResult, comparison: {
        ...failedResult.comparison, rows: [{ ...failed, ...claim }] } }), expected)).rejects.toThrow()
    }
  })

  it('rejects a positive return labeled as the cash zero reference', async () => {
    await expect(checkedNativeResult(await signed({ ...fixture.result, comparison: {
      ...fixture.result.comparison, rows: fixture.result.comparison.rows.map(row => ({ ...row,
        metrics: { ...row.metrics, benchmark_return: '0.1' } })) } }), await checkedNativeJob(fixture.job))).rejects.toThrow()
  })

  it('polls only pending states and uses same-origin cookie protected JSON without exposing error details', async () => {
    expect(pollNativeJob('QUEUED')).toBe(true)
    expect(pollNativeJob('RUNNING_REQUIRES_RECONCILIATION_IF_WORKER_EXITED')).toBe(true)
    expect(pollNativeJob('COMPLETE')).toBe(false)
    expect(pollNativeJob('FAILED')).toBe(false)
    expect(completedNativeJob('COMPLETE_WITH_REJECTIONS')).toBe(true)
    const fetcher = vi.fn(async () => ({ ok: false, status: 503, json: async () => ({ detail: '/private/secret' }) }))
    vi.stubGlobal('fetch', fetcher)
    await expect(nativeRequest('/jobs', fixture.body)).rejects.toBeInstanceOf(NativeRequestError)
    expect(fetcher).toHaveBeenCalledWith('/api/research/workbench/jobs', expect.objectContaining({
      method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(fixture.body) }))
    await expect(nativeRequest('')).rejects.not.toThrow('/private/secret')
  })
})
