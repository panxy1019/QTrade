import { canonicalJson, sha256Hex } from './strategyIdentity'

type Doc = Record<string, unknown>
export type SegmentName = 'train' | 'valid' | 'test'
export type NativeModelId = 'factor-only' | 'factor-feature-ridge-alpha1' | 'alpha158-lgbm-close1-pilot'
export const alphaModelId = 'alpha158-lgbm-close1-pilot'
export interface NativeSpec {
  data_id: string; factor_ids: string[]; model_id: NativeModelId
  segments: Array<{ name: SegmentName; start: string; end: string }>
  portfolio_segment: 'valid' | 'test'
  strategy_id?: string
  frozen_model_id?: string
}
export interface Submission { catalog_sha256: string; job_id: string; spec: NativeSpec }
export interface NativeDataset {
  id: string; label: string; instrument_count: number; instruments_sha256: string
  evaluation_request_source_revision: string
  model_ids?: NativeModelId[]
  sessions: string[]; limitations: string[]
  data_binding: { start: string; actual_end: string; data_version_id: string; supported_symbols: number }
}
export interface NativeFactor {
  id: string; alias: string; formula: string
  ref: { factor_id: string; factor_version: string; definition_sha256: string }
}
export interface NativeAlphaModel {
  id: typeof alphaModelId; mode: 'QLIB_ALPHA158_LGBM'; feature_set: 'Alpha158'; feature_count: 158
  label: { kind: 'RAW_CLOSE_TO_CLOSE'; horizon_sessions: 1; formula: 'Ref($close,-1)/$close-1' }
  recipe_sha256: string; limits: { max_instruments: 100; max_sessions: 64 }; dataset_ids: string[]
  budgets: { model: Record<string, number>; portfolio: Record<string, number> }; limitations: string[]
}
export type NativeModel = { id: 'factor-only'; mode: 'FACTOR_ONLY' }
  | { id: 'factor-feature-ridge-alpha1'; mode: 'RIDGE' } | NativeAlphaModel
export interface NativeExecutionProfile {
  evidence_sha256: string
  portfolio: { method: 'TopkDropout'; topk: number; n_drop: number; hold_thresh: number; risk_degree: string }
  execution: { buy_cost_bps: string; sell_cost_bps: string; min_cost: string; initial_cash: string; slippage_bps: string }
}
export interface NativeStrategyTemplate extends NativeExecutionProfile {
  id: string; label: string; strategy_id: string; strategy_version: string
}
export interface NativeFrozenRidge {
  id: string; label: string; data_id: string; model_id: string
  specification_sha256: string; manifest_sha256: string
  ordered_factor_refs: NativeFactor['ref'][]; segments: NativeSpec['segments']
}
export interface NativeCatalog {
  enabled: true; catalog_sha256: string; profile_sha256: string; source_revision: string
  worker_state: 'UNKNOWN'; execution_mode: 'MANUAL_ONCE'
  datasets: NativeDataset[]; factors: NativeFactor[]
  models: NativeModel[]
  execution_profile: NativeExecutionProfile
  strategy_templates?: NativeStrategyTemplate[]; default_strategy_id?: string
  frozen_ridge_models?: NativeFrozenRidge[]
  limitations: string[]
}
export type WorkbenchCatalog = NativeCatalog | { enabled: false; reason: 'OPERATOR_PROFILE_NOT_CONFIGURED' }
export interface LocalServiceHealth { observed_at: string; worker_process_running: boolean }
export const localServiceMaxAgeMs = 30_000
// Actual localhost/SSH observations show about 1.75s clock skew. This bound
// applies only to UI process health, never data admission or target freezing.
export const localServiceFutureSkewMs = 5_000
export type JobState = 'QUEUED' | 'RUNNING' | 'RUNNING_REQUIRES_RECONCILIATION_IF_WORKER_EXITED'
  | 'COMPLETE' | 'COMPLETE_WITH_REJECTIONS' | 'FAILED'
export interface NativeJob {
  job_id: string; state: JobState; spec: NativeSpec; catalog_sha256: string; profile_sha256: string
  status: null | Record<string, string>; evidence_sha256?: string
  strategy_template?: NativeStrategyTemplate
  model_artifact?: NativeFrozenRidge
}
export interface NativeResultRow {
  row_id: string; state: string; archive_kind: string; signal_kind: string | null
  factor_ref: NativeFactor['ref'] | null; metrics: Record<string, string | null> | null
  ic: { ic: string | null; rank_ic: string | null } | null; performance_rank: number | null
  net_group_id: string | null; ic_group_id: string | null; ic_sample_count: number | null
  incompatibility_reasons: string[]; failure_reason: string | null
  fees_cny?: string | null; benchmark?: string | null
  feature_contract?: Doc; model_ref?: Doc | null
  signal_diagnostics?: { prediction_unique_values: number; cross_sectionally_distinct_sessions: number; constant_score_tie_ranking: boolean }
}
export interface NativeGroup {
  group_id: string; kind: 'NET_PORTFOLIO' | 'IC_DIAGNOSTIC' | 'INCOMPATIBLE' | 'LEGACY_REFERENCE'
  row_ids: string[]; ranked: boolean; contract_sha256: string | null
}
export interface NativeResult extends NativeJob {
  comparison: { comparison_id: string; rows: NativeResultRow[]; groups: NativeGroup[] }
  limitations: string[]
}
const hash = /^[a-f0-9]{64}$/
const id = /^[a-f0-9]{32}$/
const date = /^\d{4}-\d{2}-\d{2}$/
const choiceId = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/
const metricKeys = ['annual_return_net', 'benchmark_return', 'max_drawdown', 'mean_daily_turnover', 'sharpe_net', 'total_return_net']
const states: JobState[] = ['QUEUED', 'RUNNING', 'RUNNING_REQUIRES_RECONCILIATION_IF_WORKER_EXITED', 'COMPLETE', 'COMPLETE_WITH_REJECTIONS', 'FAILED']
const authority = { classification: 'PUBLIC_SOURCE_RESEARCH_OBSERVATION_ONLY', point_in_time: false,
  realtime_readiness: false, real_data_paper_readiness: false, external_order_transmission: false,
  live_trading_enabled: false, promotion: 'NOT_ELIGIBLE' }
function record(value: unknown): value is Doc { return value !== null && typeof value === 'object' && !Array.isArray(value) }
function strings(value: unknown): value is string[] { return Array.isArray(value) && value.every(item => typeof item === 'string') }
function hashed(value: unknown): value is string { return typeof value === 'string' && hash.test(value) }
function integer(value: unknown, min = 0) { return Number.isSafeInteger(value) && Number(value) >= min }
function decimal(value: unknown): value is string { return typeof value === 'string' && /^-?\d+(\.\d+)?$/.test(value) && value.length <= 200 && Number.isFinite(Number(value)) }
function research(value: Doc) { return Object.entries(authority).every(([key, expected]) => value[key] === expected) }
function noAuthority(value: Doc) { return research(value) && ['model_activation', 'paper_admission', 'active_model_mutation'].every(key => value[key] === false) }
async function seal(value: Doc) {
  const { evidence_sha256, ...body } = value
  return hashed(evidence_sha256) && evidence_sha256 === await sha256Hex(canonicalJson(body))
}
function fail(message: string): never { throw new Error(message) }
export async function checkedLocalServiceHealth(reply: unknown, now = Date.now()): Promise<LocalServiceHealth> {
  const fields = [...Object.keys(authority), 'scope', 'observed_at', 'worker_process_running',
    'no_automatic_claim_replay', 'paper_admission', 'model_activation', 'evidence_sha256']
  if (!record(reply) || Object.keys(reply).sort().join() !== fields.sort().join()
    || !research(reply) || reply.scope !== 'ISOLATED_RESEARCH_JOBS_ONLY'
    || typeof reply.worker_process_running !== 'boolean' || reply.no_automatic_claim_replay !== true
    || reply.paper_admission !== false || reply.model_activation !== false
    || typeof reply.observed_at !== 'string'
    || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/.test(reply.observed_at)
    || !await seal(reply)) return fail('独立执行器状态无法核验')
  const age = now - Date.parse(reply.observed_at)
  if (!Number.isFinite(age) || age < -localServiceFutureSkewMs || age >= localServiceMaxAgeMs) return fail('独立执行器状态已过期')
  return { observed_at: reply.observed_at, worker_process_running: reply.worker_process_running }
}

export async function localServiceHealth(signal?: AbortSignal): Promise<LocalServiceHealth> {
  const controller = new AbortController()
  const abort = () => controller.abort()
  signal?.addEventListener('abort', abort, { once: true })
  if (signal?.aborted) controller.abort()
  let timer: ReturnType<typeof setTimeout> | undefined
  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => { controller.abort(); reject(new Error('独立执行器状态读取超时')) }, 3000)
  })
  try {
    return await Promise.race([deadline, (async () => {
      const response = await fetch('/api/research/local-service', { credentials: 'same-origin',
        cache: 'no-store', signal: controller.signal })
      if (!response.ok) throw new NativeRequestError(response.status)
      // Bound the actual response stream before parsing or hashing it.
      if (!response.body) throw new Error('独立执行器状态无法读取')
      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let body = '', bytes = 0
      try {
        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          bytes += value.byteLength
          if (bytes > 4096) { void reader.cancel(); throw new Error('独立执行器状态过大') }
          body += decoder.decode(value, { stream: true })
        }
        body += decoder.decode()
      } finally { reader.releaseLock() }
      return checkedLocalServiceHealth(JSON.parse(body))
    })()])
  } finally { clearTimeout(timer); signal?.removeEventListener('abort', abort) }
}
const originalModelIds = ['factor-only', 'factor-feature-ridge-alpha1'] as const
const modelModes = { 'factor-only': 'FACTOR_ONLY', 'factor-feature-ridge-alpha1': 'RIDGE', [alphaModelId]: 'QLIB_ALPHA158_LGBM' }
function explicitBudgets(value: unknown, keys: string[]) {
  return record(value) && Object.keys(value).sort().join() === [...keys].sort().join()
    && Object.values(value).every(item => integer(item, 1))
}
function executionProfile(value: unknown): value is NativeExecutionProfile & Doc {
  if (!record(value) || !hashed(value.evidence_sha256) || !record(value.portfolio) || !record(value.execution)) return false
  const p = value.portfolio, e = value.execution
  return p.method === 'TopkDropout' && integer(p.topk, 1) && Number(p.topk) <= 100
    && integer(p.n_drop, 1) && Number(p.n_drop) <= Number(p.topk) && Number(p.n_drop) <= 20
    && integer(p.hold_thresh, 2) && Number(p.hold_thresh) <= 20
    && decimal(p.risk_degree) && Number(p.risk_degree) >= .1 && Number(p.risk_degree) <= .95
    && e.deal_price === 'open' && e.timing === 'PREVIOUS_SIGNAL_NEXT_SESSION_OPEN'
    && e.trade_unit === 100 && e.rules_certified === false
    && ['buy_cost_bps', 'sell_cost_bps', 'min_cost', 'initial_cash', 'slippage_bps'].every(key => decimal(e[key]) && Number(e[key]) >= 0)
    && Number(e.initial_cash) >= 100000 && Number(e.initial_cash) <= 100000000
    && ['buy_cost_bps', 'sell_cost_bps'].every(key => Number(e[key]) >= 1 && Number(e[key]) <= 100)
    && Number(e.min_cost) <= 100 && Number(e.slippage_bps) === 0
}
function strategyTemplate(value: unknown): value is NativeStrategyTemplate {
  return record(value) && Object.keys(value).sort().join() === 'evidence_sha256,execution,id,label,portfolio,strategy_id,strategy_version'
    && typeof value.id === 'string' && choiceId.test(value.id)
    && typeof value.label === 'string' && value.label.trim().length > 0 && value.label.length <= 100
    && [...value.label].every(character => character.charCodeAt(0) >= 32)
    && hashed(value.strategy_version) && value.strategy_id === 'factor-' + value.strategy_version
    && executionProfile(value)
}
export function selectedNativeTemplate(catalog: NativeCatalog, spec: NativeSpec): NativeStrategyTemplate | undefined {
  return catalog.strategy_templates?.find(row => row.id === (spec.strategy_id ?? catalog.default_strategy_id))
}
function frozenRidge(value: unknown): value is NativeFrozenRidge {
  return record(value) && Object.keys(value).sort().join() === 'data_id,id,label,manifest_sha256,model_id,ordered_factor_refs,segments,specification_sha256'
    && typeof value.id === 'string' && choiceId.test(value.id) && typeof value.data_id === 'string'
    && typeof value.label === 'string' && value.label.trim().length > 0 && value.label.length <= 100
    && typeof value.model_id === 'string' && /^factor-model-[a-f0-9]{32}$/.test(value.model_id)
    && hashed(value.specification_sha256) && hashed(value.manifest_sha256)
    && Array.isArray(value.ordered_factor_refs) && value.ordered_factor_refs.length >= 1 && value.ordered_factor_refs.length <= 4
    && value.ordered_factor_refs.every(ref => record(ref) && Object.keys(ref).sort().join() === 'definition_sha256,factor_id,factor_version'
      && typeof ref.factor_id === 'string' && hashed(ref.factor_version) && hashed(ref.definition_sha256))
    && new Set(value.ordered_factor_refs.map(ref => ref.definition_sha256)).size === value.ordered_factor_refs.length
    && Array.isArray(value.segments) && value.segments.length === 3 && value.segments.every((row, index) => record(row)
      && Object.keys(row).sort().join() === 'end,name,start' && row.name === ['train', 'valid', 'test'][index]
      && typeof row.start === 'string' && typeof row.end === 'string' && date.test(row.start) && date.test(row.end) && row.start <= row.end)
}
export function selectedFrozenRidge(catalog: NativeCatalog, spec: NativeSpec): NativeFrozenRidge | undefined {
  return catalog.frozen_ridge_models?.find(row => row.id === spec.frozen_model_id)
}
function alphaContract(value: Doc, datasets: unknown[]): boolean {
  if (value.feature_set !== 'Alpha158' || value.feature_count !== 158 || !hashed(value.recipe_sha256)
    || canonicalJson(value.label) !== canonicalJson({ kind: 'RAW_CLOSE_TO_CLOSE', horizon_sessions: 1, formula: 'Ref($close,-1)/$close-1' })
    || canonicalJson(value.limits) !== canonicalJson({ max_instruments: 100, max_sessions: 64 })
    || !strings(value.dataset_ids) || value.dataset_ids.length < 1 || new Set(value.dataset_ids).size !== value.dataset_ids.length
    || !strings(value.limitations) || !record(value.budgets)
    || Object.keys(value.budgets).sort().join() !== 'model,portfolio'
    || !explicitBudgets(value.budgets.model, ['feature_cells', 'feature_bytes', 'max_peak_rss_bytes', 'total_seconds', 'output_bytes', 'minimum_free_bytes'])
    || !explicitBudgets(value.budgets.portfolio, ['score_rows', 'score_bytes', 'quote_cells', 'quote_bytes', 'max_peak_rss_bytes', 'total_seconds', 'output_bytes', 'minimum_free_bytes'])) return false
  const budget = value.budgets.model as Record<string, number>
  if (budget.feature_cells > 100 * 64 * 158 || budget.feature_bytes > 64 * 1024 ** 2 || budget.output_bytes > 512 * 1024 ** 2) return false
  return value.dataset_ids.every(name => datasets.some(row => record(row) && row.id === name
    && integer(row.instrument_count, 1) && Number(row.instrument_count) <= 100
    && strings(row.sessions) && row.sessions.length >= 7 && row.sessions.length <= 64
    && strings(row.model_ids) && row.model_ids.includes(alphaModelId)))
}

export async function checkedNativeCatalog(reply: unknown): Promise<WorkbenchCatalog> {
  const message = '可执行研究目录身份、权限或内容校验未通过'
  if (!record(reply) || reply.schema_version !== 'qtrade.research-workbench-catalog.v1'
    || !research(reply) || !await seal(reply)) return fail(message)
  if (reply.enabled === false && reply.reason === 'OPERATOR_PROFILE_NOT_CONFIGURED') return reply as unknown as WorkbenchCatalog
  const { evidence_sha256: _evidence, catalog_sha256, ...body } = reply
  void _evidence
  if (reply.enabled !== true || !noAuthority(reply) || !hashed(catalog_sha256)
    || catalog_sha256 !== await sha256Hex(canonicalJson(body)) || !hashed(reply.profile_sha256)
    || !hashed(reply.runtime_source_sha256) || !/^[a-f0-9]{40}$/.test(String(reply.source_revision))
    || reply.worker_state !== 'UNKNOWN' || reply.execution_mode !== 'MANUAL_ONCE'
    || !Array.isArray(reply.datasets) || reply.datasets.length < 1 || reply.datasets.length > 8
    || !Array.isArray(reply.factors) || reply.factors.length < 1 || reply.factors.length > 4
    || !Array.isArray(reply.models) || !strings(reply.limitations)
    || canonicalJson(reply.portfolio_segment_options) !== canonicalJson(['valid', 'test'])) return fail(message)
  for (const row of reply.datasets) {
    if (!record(row) || typeof row.id !== 'string' || typeof row.label !== 'string'
      || !integer(row.instrument_count, 1) || !hashed(row.instruments_sha256) || !strings(row.limitations)
      || !/^[a-f0-9]{40}$/.test(String(row.evaluation_request_source_revision))
      || !strings(row.sessions) || row.sessions.length < 1 || row.sessions.length > 2520
      || row.sessions.some(day => !date.test(day)) || canonicalJson(row.sessions) !== canonicalJson([...new Set(row.sessions)].sort())
      || !record(row.data_binding) || !research(row.data_binding) || !await seal(row.data_binding)
      || row.data_binding.schema_version !== 'qtrade.qlib-research-data-binding.v1'
      || !hashed(row.data_binding.data_version_id) || !hashed(row.data_binding.manifest_sha256)
      || !hashed(row.data_binding.ready_event_id) || !integer(row.data_binding.supported_symbols, 1)
      || Number(row.instrument_count) > Number(row.data_binding.supported_symbols)
      || typeof row.data_binding.start !== 'string' || typeof row.data_binding.actual_end !== 'string'
      || row.sessions[0] < row.data_binding.start || row.sessions.at(-1)! > row.data_binding.actual_end) return fail(message)
  }
  if (new Set(reply.datasets.map(row => row.id)).size !== reply.datasets.length
    || !reply.factors.every(row => record(row) && hashed(row.id) && typeof row.alias === 'string'
      && typeof row.formula === 'string' && record(row.ref) && row.ref.definition_sha256 === row.id
      && hashed(row.ref.factor_version) && typeof row.ref.factor_id === 'string')
    || new Set(reply.factors.map(row => row.id)).size !== reply.factors.length
    || reply.models.length < 1 || reply.models.length > 3 || !reply.models.every(row => record(row)
      && typeof row.id === 'string' && Object.hasOwn(modelModes, row.id) && row.mode === modelModes[row.id as NativeModelId]
      && (row.id !== alphaModelId || alphaContract(row, reply.datasets as unknown[])))
    || new Set(reply.models.map(row => row.id)).size !== reply.models.length) return fail(message)
  const alpha = reply.models.find(row => row.id === alphaModelId)
  if (!reply.datasets.every(row => !('model_ids' in row) ? !alpha : strings(row.model_ids)
    && row.model_ids.length > 0 && new Set(row.model_ids).size === row.model_ids.length
    && row.model_ids.every((name: string) => reply.models instanceof Array && reply.models.some(model => model.id === name))
    && row.model_ids.includes(alphaModelId) === !!(alpha?.dataset_ids as string[] | undefined)?.includes(row.id))) return fail(message)
  if (!executionProfile(reply.execution_profile)) return fail(message)
  if ('frozen_ridge_models' in reply) {
    if (!Array.isArray(reply.frozen_ridge_models) || reply.frozen_ridge_models.length < 1 || reply.frozen_ridge_models.length > 8
      || !reply.frozen_ridge_models.every(frozenRidge)
      || new Set(reply.frozen_ridge_models.map(row => row.id)).size !== reply.frozen_ridge_models.length
      || !reply.frozen_ridge_models.every(model => reply.datasets instanceof Array && reply.datasets.some(data => data.id === model.data_id)
        && model.ordered_factor_refs.every(ref => reply.factors instanceof Array && reply.factors.some(factor => canonicalJson(factor.ref) === canonicalJson(ref))))) return fail(message)
  }
  if ('strategy_templates' in reply || 'default_strategy_id' in reply) {
    if (!Array.isArray(reply.strategy_templates) || reply.strategy_templates.length < 1 || reply.strategy_templates.length > 8
      || !reply.strategy_templates.every(strategyTemplate)
      || new Set(reply.strategy_templates.map(row => row.id)).size !== reply.strategy_templates.length
      || new Set(reply.strategy_templates.map(row => row.evidence_sha256)).size !== reply.strategy_templates.length) return fail(message)
    const initial = reply.strategy_templates.find(row => row.id === reply.default_strategy_id)
    if (!initial || canonicalJson({ evidence_sha256: initial.evidence_sha256, portfolio: initial.portfolio,
      execution: initial.execution }) !== canonicalJson(reply.execution_profile)) return fail(message)
  }
  if (!record(reply.budgets) || Object.keys(reply.budgets).sort().join() !== 'evaluation,model,portfolio'
    || !Object.values(reply.budgets).every(value => record(value) && Object.values(value).every(item => integer(item, 1)))
    || !record(reply.hard_limits) || Object.keys(reply.hard_limits).sort().join() !== 'minimum_free_bytes,output_bytes,rss_bytes,seconds'
    || !Object.values(reply.hard_limits).every(value => integer(value, 1))) return fail(message)
  return reply as unknown as NativeCatalog
}

function specShape(value: unknown): value is NativeSpec {
  const base = ['data_id', 'factor_ids', 'model_id', 'portfolio_segment', 'segments']
  return record(value) && base.every(key => Object.hasOwn(value, key))
    && Object.keys(value).every(key => [...base, 'strategy_id', 'frozen_model_id'].includes(key))
    && (!('strategy_id' in value) || typeof value.strategy_id === 'string' && choiceId.test(value.strategy_id))
    && (!('frozen_model_id' in value) || typeof value.frozen_model_id === 'string' && choiceId.test(value.frozen_model_id)
      && value.model_id === 'factor-feature-ridge-alpha1')
    && typeof value.data_id === 'string' && strings(value.factor_ids)
    && (value.model_id === alphaModelId ? value.factor_ids.length === 0 : value.factor_ids.length >= 1)
    && value.factor_ids.length <= 4 && value.factor_ids.every(hashed) && new Set(value.factor_ids).size === value.factor_ids.length
    && typeof value.model_id === 'string' && Object.hasOwn(modelModes, value.model_id)
    && ['valid', 'test'].includes(String(value.portfolio_segment)) && Array.isArray(value.segments)
    && value.segments.length === 3 && value.segments.every((row, index) => record(row)
      && Object.keys(row).sort().join() === 'end,name,start' && row.name === ['train', 'valid', 'test'][index]
      && typeof row.start === 'string' && typeof row.end === 'string' && date.test(row.start) && date.test(row.end) && row.start <= row.end)
}
export function selectionIssue(spec: NativeSpec, catalog: NativeCatalog): string | null {
  const alpha = spec.model_id === alphaModelId
  if (!specShape(spec)) return alpha ? 'Alpha158 使用原生特征，不能选择注册因子；请检查完整切分' : '请选择一至四个因子及完整的时间切分'
  const data = catalog.datasets.find(row => row.id === spec.data_id)
  const model = catalog.models.find(row => row.id === spec.model_id)
  if (!data || !spec.factor_ids.every(value => catalog.factors.some(row => row.id === value))
    || !model || !datasetSupportsModel(data, model)) return '所选数据、因子或模型不在当前批准范围中'
  const template = selectedNativeTemplate(catalog, spec)
  if (spec.strategy_id !== undefined && !template || catalog.strategy_templates && !template) return '所选策略模板不在当前批准范围中'
  if (template && template.portfolio.topk > data.instrument_count) return '策略模板持仓数超过所选数据的证券数，请选择兼容的模板或数据'
  if (spec.frozen_model_id !== undefined) {
    const saved = selectedFrozenRidge(catalog, spec)
    if (!saved || saved.data_id !== spec.data_id
      || canonicalJson(saved.ordered_factor_refs.map(ref => ref.definition_sha256)) !== canonicalJson(spec.factor_ids)
      || canonicalJson(saved.segments) !== canonicalJson(spec.segments)) return '冻结模型的数据、因子顺序与训练切分必须保持原样'
  }
  const bounds = spec.segments.map(row => [data.sessions.indexOf(row.start), data.sessions.indexOf(row.end)])
  if (bounds.some(([start, end]) => start < 0 || end < start)
    || bounds[0][1] + 1 !== bounds[1][0] || bounds[1][1] + 1 !== bounds[2][0]) return '切分边界须为目录中的交易日，训练、验证、测试须连续且不重叠'
  if (model.id === alphaModelId) {
    const sessions = bounds[2][1] - bounds[0][0] + 1
    if (data.instrument_count > 100 || sessions > 64 || bounds[0][1] - bounds[0][0] < 2
      || bounds[1][1] - bounds[1][0] < 1 || bounds[2][1] - bounds[2][0] < 1) return 'Alpha158 试验限 100 只、64 会话；训练至少 3 会话，验证和测试各至少 2 会话'
    if (sessions * data.instrument_count * 158 > model.budgets.model.feature_cells) return '本次 Alpha158 特征数量超过已批准预算，请缩短窗口'
  }
  return null
}
export function datasetSupportsModel(data: NativeDataset, model: NativeModel): boolean {
  const declared = data.model_ids ?? [...originalModelIds]
  return declared.includes(model.id) && (model.id !== alphaModelId || model.dataset_ids.includes(data.id))
}
export function defaultNativeSpec(data: NativeDataset, catalog: NativeCatalog, modelId?: NativeModelId): NativeSpec | null {
  const model = catalog.models.find(row => row.id === modelId && datasetSupportsModel(data, row))
    ?? (modelId === undefined ? catalog.models.find(row => datasetSupportsModel(data, row)) : undefined)
  if (!model) return null
  const days = data.sessions
  if (days.length < (model.id === alphaModelId ? 7 : 3)) return null
  const years = [...new Set(days.map(day => day.slice(0, 4)))]
  const a = model.id === alphaModelId ? Math.max(3, Math.min(days.length - 4, Math.floor(days.length * .6)))
    : years.length >= 3 ? days.findIndex(day => day.startsWith(years.at(-2)!)) : Math.max(1, Math.floor(days.length * .6))
  const b = model.id === alphaModelId ? Math.max(a + 2, Math.min(days.length - 2, Math.floor(days.length * .8)))
    : years.length >= 3 ? days.findIndex(day => day.startsWith(years.at(-1)!)) : Math.min(days.length - 1, Math.max(a + 1, Math.floor(days.length * .8)))
  return { data_id: data.id, factor_ids: model.id === alphaModelId ? [] : catalog.factors.slice(0, 3).map(row => row.id), model_id: model.id, portfolio_segment: 'test',
    ...(catalog.strategy_templates ? { strategy_id: catalog.default_strategy_id } : {}),
    segments: [{ name: 'train', start: days[0], end: days[a - 1] }, { name: 'valid', start: days[a], end: days[b - 1] }, { name: 'test', start: days[b], end: days.at(-1)! }] }
}
export function submissionFor(catalog: NativeCatalog, spec: NativeSpec, jobId: string): Submission {
  const issue = selectionIssue(spec, catalog)
  if (issue || !id.test(jobId)) return fail(issue ?? '任务编号生成失败，请刷新后重试')
  return { catalog_sha256: catalog.catalog_sha256, job_id: jobId, spec: structuredClone(spec) }
}
export function readPending(value: string | null): Submission | null {
  try {
    const parsed: unknown = JSON.parse(value ?? 'null')
    return record(parsed) && Object.keys(parsed).sort().join() === 'catalog_sha256,job_id,spec'
      && hashed(parsed.catalog_sha256) && typeof parsed.job_id === 'string' && id.test(parsed.job_id)
      && specShape(parsed.spec) ? parsed as unknown as Submission : null
  } catch { return null }
}
function jobShape(reply: unknown): reply is NativeJob & Doc {
  return record(reply) && noAuthority(reply) && reply.schema_version === 'qtrade.research-workbench-job.v1'
    && typeof reply.job_id === 'string' && id.test(reply.job_id) && states.includes(reply.state as JobState)
    && specShape(reply.spec) && hashed(reply.catalog_sha256) && hashed(reply.profile_sha256)
    && (!('strategy_template' in reply) || strategyTemplate(reply.strategy_template))
    && (!('model_artifact' in reply) || frozenRidge(reply.model_artifact))
    && (reply.spec.strategy_id === undefined || record(reply.strategy_template) && reply.strategy_template.id === reply.spec.strategy_id)
    && (reply.spec.frozen_model_id === undefined ? !('model_artifact' in reply)
      : record(reply.model_artifact) && reply.model_artifact.id === reply.spec.frozen_model_id
        && reply.model_artifact.data_id === reply.spec.data_id
        && canonicalJson(reply.model_artifact.segments) === canonicalJson(reply.spec.segments)
        && Array.isArray(reply.model_artifact.ordered_factor_refs)
        && canonicalJson(reply.model_artifact.ordered_factor_refs.map(ref => ref.definition_sha256)) === canonicalJson(reply.spec.factor_ids))
    && (reply.status === null || record(reply.status) && reply.status.state === reply.state
      && Object.values(reply.status).every(value => typeof value === 'string'))
}
function matchesCatalogStrategy(job: NativeJob, catalog?: NativeCatalog): boolean {
  if (!catalog || catalog.catalog_sha256 !== job.catalog_sha256) return true
  return canonicalJson(job.strategy_template ?? null) === canonicalJson(selectedNativeTemplate(catalog, job.spec) ?? null)
    && canonicalJson(job.model_artifact ?? null) === canonicalJson(selectedFrozenRidge(catalog, job.spec) ?? null)
}
export async function checkedNativeJob(reply: unknown, expected?: Submission & { profile_sha256?: string } | NativeJob, catalog?: NativeCatalog): Promise<NativeJob> {
  if (!jobShape(reply) || !await seal(reply) || expected && (reply.job_id !== expected.job_id
    || reply.catalog_sha256 !== expected.catalog_sha256 || canonicalJson(reply.spec) !== canonicalJson(expected.spec)
    || expected.profile_sha256 !== undefined && reply.profile_sha256 !== expected.profile_sha256
    || 'strategy_template' in expected && canonicalJson(reply.strategy_template ?? null) !== canonicalJson(expected.strategy_template ?? null)
    || 'model_artifact' in expected && canonicalJson(reply.model_artifact ?? null) !== canonicalJson(expected.model_artifact ?? null))
    || !matchesCatalogStrategy(reply, catalog)) return fail('任务回应与本次选择或研究权限不一致，提交结果待核验')
  return reply
}
export async function checkedNativeJobs(reply: unknown, catalog?: NativeCatalog): Promise<NativeJob[]> {
  if (!record(reply) || !research(reply) || !await seal(reply) || !Array.isArray(reply.jobs)
    || reply.jobs.length > 1000 || !reply.jobs.every(jobShape) || !reply.jobs.every(job => matchesCatalogStrategy(job, catalog))
    || new Set(reply.jobs.map(row => row.job_id)).size !== reply.jobs.length) return fail('任务列表证据校验未通过')
  return reply.jobs
}
export function pollNativeJob(state: JobState) { return ['QUEUED', 'RUNNING', 'RUNNING_REQUIRES_RECONCILIATION_IF_WORKER_EXITED'].includes(state) }
export function completedNativeJob(state: JobState) { return ['COMPLETE', 'COMPLETE_WITH_REJECTIONS'].includes(state) }
function featureContract(value: unknown): value is Doc {
  const hashes = (item: unknown, keys: string[]) => record(item) && keys.every(key => hashed(item[key]))
  return record(value) && value.feature_set === 'Alpha158' && hashed(value.feature_order_sha256)
    && hashes(value.native_feature_sources, ['qlib.contrib.data.handler', 'qlib.contrib.data.loader'])
    && strings(value.inference_processors) && value.inference_processors.length > 0
    && hashes(value.inference_processor_sources, ['qlib.data.dataset.processor',
      'src/qtrade/research/qlib_processors.py', 'src/qtrade/research/feature_precision.py'])
    && value.signal_grid_policy === 'QUALIFIED_ALPHA158_ROWS_WITH_POSITIVE_ACTUAL_SIGNAL_CLOSE'
}
function originalRecipeModel(value: Doc): Doc | null {
  // experiment_comparison._portable projects these fixed MODEL floats to plain
  // decimal strings. Recover only their original numeric types for the recipe
  // digest; keep the signed response and every other field byte-for-byte intact.
  const model = { ...value }
  for (const key of ['colsample_bytree', 'learning_rate', 'subsample', 'lambda_l1', 'lambda_l2']) {
    const field = model[key]
    if (typeof field === 'string') {
      if (!decimal(field) || String(Number(field)) !== field) return null
      model[key] = Number(field)
    } else if (typeof field !== 'number' || !Number.isFinite(field)) return null
  }
  return model
}
async function alphaResult(row: NativeResultRow, job: NativeJob, catalog?: NativeCatalog): Promise<boolean> {
  if (row.state === 'FAILED_NO_ACCEPTED_BACKTEST_RESULT') return true
  if (row.signal_kind !== 'QLIB_ALPHA158_LGBM') return job.spec.model_id !== alphaModelId
  const reference = row.model_ref
  const diagnostics = row.signal_diagnostics
  if (job.spec.model_id !== alphaModelId || row.factor_ref !== null || !featureContract(row.feature_contract)
    || !record(reference) || reference.kind !== 'QLIB_ALPHA158_LGBM'
    || !['specification_sha256', 'manifest_sha256', 'processor_sha256', 'fitted_processor_state_sha256', 'binary_sha256'].every(key => hashed(reference[key]))
    || typeof reference.experiment_id !== 'string' || !featureContract(reference.feature_contract)
    || canonicalJson(reference.feature_contract) !== canonicalJson(row.feature_contract)
    || !record(reference.all_segment_index_sha256) || !['train', 'valid', 'test'].every(key => hashed((reference.all_segment_index_sha256 as Doc)[key]))
    || typeof reference.training_label_endpoint_max !== 'string' || !date.test(reference.training_label_endpoint_max)
    || reference.training_label_endpoint_max > job.spec.segments[0].end
    || reference.label !== 'Ref($close,-1)/$close-1'
    || !record(reference.model) || reference.model.num_threads !== 2 || reference.model.seed !== 20261029
    || !record(reference.fit) || reference.fit.num_boost_round !== 300 || reference.fit.early_stopping_rounds !== 0
    || !record(reference.official_recipe) || !hashed(reference.official_recipe.sha256)
    || !record(reference.recipe_overrides) || reference.recipe_overrides.label !== reference.label
    || reference.recipe_overrides.validation_in_fit !== false
    || !record(reference.source_sha256) || !Object.values(reference.source_sha256).every(hashed)
    || !record(reference.runtime) || !diagnostics || !integer(diagnostics.prediction_unique_values, 1)
    || !integer(diagnostics.cross_sectionally_distinct_sessions) || typeof diagnostics.constant_score_tie_ranking !== 'boolean'
    || diagnostics.constant_score_tie_ranking !== (diagnostics.cross_sectionally_distinct_sessions === 0)
    || diagnostics.constant_score_tie_ranking && (row.ic?.ic !== null || row.ic.rank_ic !== null)) return false
  const recipeModel = originalRecipeModel(reference.model)
  if (!recipeModel) return false
  const model = catalog?.models.find(model => model.id === alphaModelId)
  return !catalog || !!model && model.recipe_sha256 === await sha256Hex(canonicalJson({
    official_recipe: reference.official_recipe, recipe_overrides: reference.recipe_overrides,
    model: recipeModel, fit: reference.fit,
  }))
}
export function nativeConstantWarning(row: NativeResultRow): string | null {
  return row.signal_diagnostics?.constant_score_tie_ranking
    ? '常数预测；无横截面区分，IC/RankIC未定义；净收益不能视为模型选股能力' : null
}
export async function checkedNativeResult(reply: unknown, expected: NativeJob, catalog?: NativeCatalog): Promise<NativeResult> {
  const job = await checkedNativeJob(reply, expected, catalog)
  if (!record(reply) || !completedNativeJob(job.state) || !record(reply.comparison)
    || !hashed(reply.comparison.comparison_id) || !Array.isArray(reply.comparison.rows)
    || reply.comparison.rows.length > 200 || !Array.isArray(reply.comparison.groups)
    || reply.comparison.groups.length > 400 || !strings(reply.limitations)) return fail('任务结果与已核验的完成状态不一致')
  const value = reply.comparison as Doc & { rows: unknown[]; groups: unknown[] }
  const numeric = (object: unknown, keys: string[]) => record(object) && Object.keys(object).sort().join() === [...keys].sort().join() && keys.every(key => object[key] === null || decimal(object[key]))
  if (!value.rows.every((row: unknown) => record(row) && typeof row.row_id === 'string'
    && typeof row.archive_kind === 'string' && strings(row.incompatibility_reasons)
    && (row.signal_kind === null || typeof row.signal_kind === 'string')
    && (row.factor_ref === null || record(row.factor_ref) && hashed(row.factor_ref.definition_sha256)
      && hashed(row.factor_ref.factor_version) && typeof row.factor_ref.factor_id === 'string'
      && job.spec.factor_ids.includes(row.factor_ref.definition_sha256))
    && (row.failure_reason === null || typeof row.failure_reason === 'string')
    && (row.ic_sample_count === null || integer(row.ic_sample_count))
    && (!('fees_cny' in row) || row.fees_cny === null || decimal(row.fees_cny) && Number(row.fees_cny) >= 0)
    && (!('benchmark' in row) || row.benchmark === null || typeof row.benchmark === 'string')
    && (row.benchmark !== 'CASH_ZERO_REFERENCE' || record(row.metrics)
      && (row.metrics.benchmark_return === null || decimal(row.metrics.benchmark_return) && Number(row.metrics.benchmark_return) === 0))
    && (row.state === 'FAILED_NO_ACCEPTED_BACKTEST_RESULT'
      ? row.metrics === null && row.ic === null && row.performance_rank === null && row.net_group_id === null && row.ic_group_id === null
        && (!('fees_cny' in row) || row.fees_cny === null) && (!('benchmark' in row) || row.benchmark === null)
      : ['ACCEPTED_RESEARCH_RESULT', 'LEGACY_REFERENCE'].includes(String(row.state)) && numeric(row.metrics, metricKeys) && numeric(row.ic, ['ic', 'rank_ic'])))) return fail('结果数值或拒绝状态校验未通过；不补零收益')
  const rows = value.rows as NativeResultRow[]
  // A successor catalog cannot authenticate a historical job's Alpha recipe.
  // Factor/Ridge results remain bound to their original sealed job and result;
  // do not compare those historical identities to the current catalog.
  const originalCatalog = catalog?.catalog_sha256 === job.catalog_sha256 ? catalog : undefined
  if (originalCatalog && originalCatalog.profile_sha256 !== job.profile_sha256
    || catalog && !originalCatalog && job.spec.model_id === alphaModelId
    || !(await Promise.all(rows.map(row => alphaResult(row, job, originalCatalog)))).every(Boolean)) return fail('Alpha158 配方、特征、拟合来源或预测诊断校验未通过')
  const byId = new Map(rows.map(row => [row.row_id, row]))
  if (byId.size !== rows.length || !value.groups.every((group: unknown) => record(group)
    && typeof group.group_id === 'string' && strings(group.row_ids) && group.row_ids.length > 0
    && new Set(group.row_ids).size === group.row_ids.length && group.row_ids.every(key => byId.has(key))
    && ['NET_PORTFOLIO', 'IC_DIAGNOSTIC', 'INCOMPATIBLE', 'LEGACY_REFERENCE'].includes(String(group.kind))
    && group.ranked === (group.kind === 'NET_PORTFOLIO')
    && (!['NET_PORTFOLIO', 'IC_DIAGNOSTIC'].includes(String(group.kind)) || hashed(group.contract_sha256)
      && group.group_id === (group.kind === 'NET_PORTFOLIO' ? 'net-' : 'ic-') + group.contract_sha256))) return fail('比较组合同或成员校验未通过')
  const groups = value.groups as NativeGroup[]
  if (new Set(groups.map(group => group.group_id)).size !== groups.length) return fail('比较组重复')
  for (const row of rows) {
    if (row.net_group_id !== null && row.state === 'ACCEPTED_RESEARCH_RESULT') {
      const group = groups.find(group => group.kind === 'NET_PORTFOLIO' && group.group_id === row.net_group_id)
      if (!group || row.performance_rank !== group.row_ids.indexOf(row.row_id) + 1 || !group.row_ids.includes(row.row_id)) return fail('净组合排名不属于同一合同组')
    } else if (row.performance_rank !== null) return fail('无合同组的结果不得排名')
    if (row.ic_group_id !== null && !groups.some(group => group.kind === 'IC_DIAGNOSTIC' && group.group_id === row.ic_group_id && group.row_ids.includes(row.row_id))) return fail('IC 样本组不匹配')
  }
  return reply as unknown as NativeResult
}

export class NativeRequestError extends Error {
  readonly status: number
  constructor(status: number) {
    super(status === 401 ? '研究登录已失效或账户密码不正确，请重新登录' : status === 403 ? '请求来源或登录校验未通过，请重新登录'
      : status === 409 ? '目录已变化或任务已有绑定，请核对原任务后刷新目录' : status === 422 ? '研究选择未通过校验，请检查数据、因子及时间切分'
        : status === 503 ? '研究服务暂不可用；提交状态可能未知，请保留原任务重试' : '研究请求未完成，请核对任务后重试')
    this.status = status
  }
}
export async function nativeRequest(path: string, body?: object, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch('/api/research/workbench' + path, { credentials: 'same-origin', cache: 'no-store', signal,
    ...(body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}) })
  if (!response.ok) throw new NativeRequestError(response.status)
  return response.json()
}
export const factorLabels: Record<string, string> = { momentum20: '20日动量', reversal5: '5日反转', lowvol20: '20日低波动', multifactor_equal_rank: '三因子等权排名' }
export const jobLabels: Record<JobState, string> = { QUEUED: '已排队，等待执行器领取', RUNNING: '正在执行', RUNNING_REQUIRES_RECONCILIATION_IF_WORKER_EXITED: '任务已领取，执行进程状态待核验', COMPLETE: '已完成', COMPLETE_WITH_REJECTIONS: '已完成，部分信号被拒绝', FAILED: '执行失败，无有效完成结果' }
