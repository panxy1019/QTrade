/** The server checks pinned physical bytes and Python seals. JSON parsed in JS
 * cannot reproduce Python float spelling (0.0, exponents); never claim it can. */
export const libraryFactors = ['momentum20', 'reversal5', 'lowvol20', 'momentum60', 'reversal1', 'lowvol10', 'price_volume_corr20', 'liquidity_amount20', 'rsv20'] as const
export const libraryModels = ['ridge', 'lightgbm', 'elasticnet', 'xgboost', 'catboost'] as const
export const libraryStrategies = ['topk_dropout', 'equal_daily', 'score_daily', 'inverse_vol_daily', 'score_capped_daily', 'equal_5session', 'equal_20session'] as const
export const libraryVerificationScopes = {
  factor: 'PINNED_ORIGINAL_FACTOR_ARCHIVE_AND_EXACT_SCORE_NO_NEW_NATIVE_REPLAY',
  model: 'ORIGINAL_READ_ONLY_MODEL_ARCHIVE_AUDIT_PRIOR_NO_FIT_RESTORE_EVIDENCE',
} as const
export const libraryMetricNames = ['total_return_net', 'annual_return_net', 'max_drawdown', 'mean_daily_turnover', 'sharpe_net', 'benchmark_return', 'ic', 'rank_ic'] as const
type Doc = Record<string, unknown>
type Segment = 'valid' | 'test'
export interface LibrarySource {
  algorithm_id: string; source_algorithm_label: string; family: 'factor' | 'model'; run_id: string
  manifest_sha256: string; score_sha256: string; score_index_sha256: string; score_rows: number
  origin: Doc; verification_scope: string; operator_pinned_prior_verification: boolean; diagnostics: Doc
}
export interface LibraryGroup {
  comparison_group_id: string; benchmark_id: string; segment: Segment; benchmark_contract_sha256: string
  schedule_sha256: string; execution: { buy_cost_bps: string; sell_cost_bps: string; min_cost: string; trade_unit: number; deal_price: string }
  portfolio: { topk: number; n_drop: number; hold_thresh: number; risk_degree: string; initial_cash: string }
  execution_context: Doc; execution_sources_sha256: string; provider_inventory_sha256: string
  diagnostics_policy: { minimum_ic_pairs: number; label_endpoint: string; aggregate: string }; score_index_sha256: string
}
export interface LibraryPortfolio {
  algorithm_id: string; family: 'factor' | 'model'; strategy_id: string; segment: Segment; run_id: string
  manifest_sha256: string; contract_sha256: string; signal_id: string; source_run_id: string
  source_manifest_sha256: string; comparison_group_id: string; score_rows: number; executed_sessions: number
  metrics: Record<typeof libraryMetricNames[number], number | null>; total_fees: number
  performance_rank: null; operator_pinned_prior_verification: boolean
}
export interface LibraryFailure {
  algorithm_id: string; run_id: string; state: 'FAILED'; failure_sha256: string; error_type: string
  missing_dependency: string | null; metrics: null; score_rows: null; portfolio_performance: null; performance_rank: null
}
export interface LibraryReport {
  schema_version: 'qtrade.library-comparison-report.v1'; evidence_sha256: string; created_at: string
  state: 'PENDING' | 'COMPLETE_FROZEN_MATRIX'; source_revision: string; builder_source_sha256: string
  operator_index_sha256: string; source_verify_evidence_sha256: string | null
  benchmark: { benchmark_id: string; contract_sha256: string; data_version_id: string; instrument_count: 100 | 200; instruments_sha256: string; session_count: number; segments: Array<{ name: string; start: string; end: string }> }
  historical_test_observed: true; unseen_test_claim: false; ranking_policy: 'NO_RANKING_COMPARE_ONLY_WITHIN_COMPATIBLE_GROUP'
  comparison_dimensions: string[]; sources: LibrarySource[]; groups: LibraryGroup[]
  tables: Record<Segment, LibraryPortfolio[]>; failed_models: LibraryFailure[]
  completion: { required_sources: number; verified_sources: number; required_unique_portfolios: number; verified_unique_portfolios: number; duplicate_portfolio_references_reused: number; pending_sources: string[]; pending_portfolios: Array<{ algorithm_id: string; strategy_id: string; segment: Segment }>; pending_failed_attempts: string[] }
  limitations: string[]
}
export interface LibraryComparisonView {
  schema_version: 'qtrade.library-comparison-view.v1'; evidence_sha256: string; observed_at: string
  state: 'NOT_CONFIGURED' | 'REPORTED' | 'EVIDENCE_UNAVAILABLE'; reports: LibraryReport[]
}
const authority = { classification: 'PUBLIC_SOURCE_RESEARCH_OBSERVATION_ONLY', point_in_time: false, realtime_readiness: false,
  real_data_paper_readiness: false, external_order_transmission: false, live_trading_enabled: false, promotion: 'NOT_ELIGIBLE' }
export const libraryRiskLimitations = ['TOPK_RISK_DEGREE_IS_AVAILABLE_CASH_FRACTION_NOT_80PCT_NAV_CAP', 'WEIGHTED_80PCT_SIGNAL_NAV_TARGET_CAN_DRIFT_WITH_LOCKS_FILLS_AND_MARKS', 'CAPPED_8PCT_DESIRED_WEIGHT_IS_NOT_REALIZED_POSITION_RISK_LIMIT', 'NATIVE_TOPK_CAN_RETAIN_MORE_THAN20_POSITIONS_WITH_HOLD_AGE_RULES', 'NO_FUTURE_FORWARD_ACCOUNT_OBSERVATIONS_IN_THIS_MATRIX']
function fail(): never { throw new Error('冻结库报告无法核验，结果未知') }
function require(value: unknown): asserts value { if (!value) fail() }
function doc(value: unknown): value is Doc { return !!value && typeof value === 'object' && !Array.isArray(value) }
function keys(value: unknown, names: string[]): asserts value is Doc {
  require(doc(value) && Object.keys(value).sort().join() === [...names].sort().join())
}
function hash(value: unknown): value is string { return typeof value === 'string' && /^[a-f0-9]{64}$/.test(value) }
export function verifiedLibraryRestoreProof(source: LibrarySource): string | null {
  return source.family === 'model' && source.verification_scope === libraryVerificationScopes.model && hash(source.origin.restore_proof_file_sha256)
    ? source.origin.restore_proof_file_sha256 : null
}
function code(value: unknown): value is string { return typeof value === 'string' && /^[A-Za-z0-9][A-Za-z0-9_.-]{0,199}$/.test(value) }
function integer(value: unknown, maximum = 200_000): value is number { return Number.isSafeInteger(value) && Number(value) >= 0 && Number(value) <= maximum }
function finite(value: unknown, nullable = false): value is number | null { return nullable && value === null || typeof value === 'number' && Number.isFinite(value) }
function stamp(value: unknown): value is string {
  return typeof value === 'string' && /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/.test(value) && day(value.slice(0, 10)) && Number.isFinite(Date.parse(value))
}
function day(value: unknown): value is string { return typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value) && Number.isFinite(Date.parse(value)) && new Date(value).toISOString().slice(0, 10) === value }
function envelope(value: unknown, schema: string, fields: string[]): asserts value is Doc {
  keys(value, [...Object.keys(authority), 'schema_version', 'evidence_sha256', ...fields])
  require(value.schema_version === schema && hash(value.evidence_sha256) && Object.entries(authority).every(([key, expected]) => value[key] === expected))
}
function portable(value: unknown, depth = 0): boolean {
  if (depth > 9) return false
  if (value === null || typeof value === 'boolean') return true
  if (typeof value === 'number') return Number.isFinite(value)
  if (typeof value === 'string') return /^[A-Za-z0-9_. :+()-]{0,200}$/.test(value)
  if (Array.isArray(value)) return value.length <= 2000 && value.every(item => portable(item, depth + 1))
  return doc(value) && Object.keys(value).length <= 64 && Object.entries(value).every(([key, item]) => code(key) && portable(item, depth + 1))
}
function same(left: unknown, right: unknown) { return JSON.stringify(left) === JSON.stringify(right) }
const algorithms: readonly string[] = [...libraryFactors, ...libraryModels]
const expectedCells = (['valid', 'test'] as const).flatMap(segment => [
  ...algorithms.map(algorithm_id => ({ algorithm_id, strategy_id: 'topk_dropout', segment })),
  ...libraryStrategies.filter(strategy => strategy !== 'topk_dropout').map(strategy_id => ({ algorithm_id: 'ridge', strategy_id, segment })),
])
const cellId = (row: { algorithm_id: string; strategy_id: string; segment: string }) => `${row.algorithm_id}|${row.strategy_id}|${row.segment}`
function report(value: unknown, observedAt: number): asserts value is LibraryReport {
  envelope(value, 'qtrade.library-comparison-report.v1', ['state', 'created_at', 'source_revision', 'builder_source_sha256', 'operator_index_sha256', 'source_verify_evidence_sha256', 'benchmark', 'historical_test_observed', 'unseen_test_claim', 'ranking_policy', 'comparison_dimensions', 'sources', 'groups', 'tables', 'failed_models', 'completion', 'limitations'])
  require(['PENDING', 'COMPLETE_FROZEN_MATRIX'].includes(String(value.state)) && stamp(value.created_at) && Date.parse(value.created_at) <= observedAt
    && typeof value.source_revision === 'string' && /^[a-f0-9]{40}$/.test(value.source_revision)
    && hash(value.builder_source_sha256) && hash(value.operator_index_sha256) && (value.source_verify_evidence_sha256 === null || hash(value.source_verify_evidence_sha256))
    && value.historical_test_observed === true && value.unseen_test_claim === false
    && value.ranking_policy === 'NO_RANKING_COMPARE_ONLY_WITHIN_COMPATIBLE_GROUP' && same(value.comparison_dimensions, ['algorithm_id', 'strategy_id']))
  const b = value.benchmark
  keys(b, ['benchmark_id', 'contract_sha256', 'data_version_id', 'instrument_count', 'instruments_sha256', 'session_count', 'segments'])
  require(['benchmark_id', 'contract_sha256', 'data_version_id', 'instruments_sha256'].every(key => hash(b[key])) && integer(b.instrument_count) && [100, 200].includes(b.instrument_count) && b.session_count === 678
    && Array.isArray(b.segments) && b.segments.length === 3)
  b.segments.forEach((row, index) => { keys(row, ['name', 'start', 'end']); require(row.name === ['train', 'valid', 'test'][index] && day(row.start) && day(row.end) && row.start <= row.end) })
  require(Array.isArray(value.sources) && value.sources.length <= 14 && Array.isArray(value.groups) && value.groups.length <= 40)
  const sources = new Map<string, Doc>(), groups = new Map<string, Doc>()
  value.sources.forEach(source => {
    keys(source, ['algorithm_id', 'source_algorithm_label', 'family', 'run_id', 'manifest_sha256', 'score_sha256', 'score_index_sha256', 'score_rows', 'origin', 'verification_scope', 'operator_pinned_prior_verification', 'diagnostics'])
    require(code(source.algorithm_id) && !sources.has(source.algorithm_id) && (source.family === 'factor' ? (libraryFactors as readonly string[]).includes(source.algorithm_id) : source.family === 'model' && (libraryModels as readonly string[]).includes(source.algorithm_id))
      && [source.algorithm_id, `${source.family}.${source.algorithm_id}`].includes(String(source.source_algorithm_label)) && code(source.run_id)
      && source.verification_scope === (source.family === 'factor' ? libraryVerificationScopes.factor : libraryVerificationScopes.model)
      && ['manifest_sha256', 'score_sha256', 'score_index_sha256'].every(key => hash(source[key])) && integer(source.score_rows) && source.score_rows > 0
      && typeof source.operator_pinned_prior_verification === 'boolean' && doc(source.origin) && portable(source.origin) && doc(source.diagnostics) && portable(source.diagnostics))
    keys(source.origin, source.family === 'factor' ? ['factor_ref', 'specification_sha256'] : ['frozen_sha256', 'frozen_file_sha256', 'restore_proof_file_sha256'])
    require(Object.entries(source.origin).every(([key, item]) => key === 'factor_ref' || hash(item)))
    if (source.family === 'factor') { keys(source.origin.factor_ref, ['factor_id', 'factor_version', 'definition_sha256']); require(code(source.origin.factor_ref.factor_id) && hash(source.origin.factor_ref.factor_version) && hash(source.origin.factor_ref.definition_sha256)) }
    keys(source.diagnostics, source.family === 'factor' ? ['coverage', 'summary', 'segments', 'stability', 'redundancy'] : ['prediction_distribution', 'model_structure', 'train_rows'])
    sources.set(source.algorithm_id, source)
  })
  value.groups.forEach(group => {
    keys(group, ['comparison_group_id', 'benchmark_id', 'segment', 'benchmark_contract_sha256', 'schedule_sha256', 'execution', 'portfolio', 'execution_context', 'execution_sources_sha256', 'provider_inventory_sha256', 'diagnostics_policy', 'score_index_sha256'])
    require(hash(group.comparison_group_id) && !groups.has(group.comparison_group_id) && ['valid', 'test'].includes(String(group.segment)) && group.benchmark_id === b.benchmark_id && group.benchmark_contract_sha256 === b.contract_sha256
      && ['schedule_sha256', 'execution_sources_sha256', 'provider_inventory_sha256', 'score_index_sha256'].every(key => hash(group[key])))
    keys(group.execution, ['buy_cost_bps', 'sell_cost_bps', 'min_cost', 'trade_unit', 'deal_price'])
    require(group.execution.buy_cost_bps === '8' && group.execution.sell_cost_bps === '13' && group.execution.min_cost === '5' && group.execution.trade_unit === 100 && group.execution.deal_price === 'open')
    keys(group.portfolio, ['topk', 'n_drop', 'hold_thresh', 'risk_degree', 'initial_cash'])
    require(group.portfolio.topk === 20 && group.portfolio.n_drop === 2 && group.portfolio.hold_thresh === 2 && group.portfolio.risk_degree === '0.8' && group.portfolio.initial_cash === '1000000')
    keys(group.diagnostics_policy, ['minimum_ic_pairs', 'label_endpoint', 'aggregate'])
    require(group.diagnostics_policy.minimum_ic_pairs === 30 && group.diagnostics_policy.label_endpoint === 'WITHIN_SEGMENT' && group.diagnostics_policy.aggregate === 'MEAN_VALID_DAYS_ONLY' && portable(group.execution_context))
    keys(group.execution_context, ['environment', 'hash_probes_sha256', 'hash_randomization', 'interpreter', 'policy'])
    keys(group.execution_context.environment, ['PYTHONHASHSEED'])
    require(group.execution_context.environment.PYTHONHASHSEED === '0' && group.execution_context.hash_randomization === 0 && hash(group.execution_context.hash_probes_sha256) && group.execution_context.policy === 'CPYTHON_STARTUP_HASHSEED_0_NATIVE_QLIB_TIE_V1')
    keys(group.execution_context.interpreter, ['byteorder', 'cache_tag', 'executable_sha256', 'hash_algorithm', 'hash_bits', 'hash_width', 'implementation', 'machine', 'seed_bits', 'version'])
    require(hash(group.execution_context.interpreter.executable_sha256))
    groups.set(group.comparison_group_id, group)
  })
  keys(value.tables, ['valid', 'test'])
  const cells = new Set<string>(), runs = new Set<string>(), usedGroups = new Set<string>()
  for (const segment of ['valid', 'test'] as const) {
    const rows = value.tables[segment]
    require(Array.isArray(rows) && rows.length <= 20)
    rows.forEach(row => {
      keys(row, ['algorithm_id', 'family', 'strategy_id', 'segment', 'run_id', 'manifest_sha256', 'contract_sha256', 'signal_id', 'source_run_id', 'source_manifest_sha256', 'comparison_group_id', 'score_rows', 'executed_sessions', 'metrics', 'total_fees', 'performance_rank', 'operator_pinned_prior_verification'])
      require(code(row.algorithm_id) && code(row.strategy_id) && row.segment === segment && code(row.run_id) && !runs.has(row.run_id)
        && ['manifest_sha256', 'contract_sha256', 'signal_id', 'source_manifest_sha256', 'comparison_group_id'].every(key => hash(row[key])) && code(row.source_run_id)
        && row.performance_rank === null && typeof row.operator_pinned_prior_verification === 'boolean' && integer(row.score_rows) && row.score_rows > 0
        && row.executed_sessions === (segment === 'valid' ? 243 : 193) && row.score_rows <= Number(row.executed_sessions) * Number(b.instrument_count)
        && typeof row.total_fees === 'number' && Number.isFinite(row.total_fees) && row.total_fees >= 0)
      const source = sources.get(row.algorithm_id), group = groups.get(String(row.comparison_group_id)), id = cellId(row as unknown as LibraryPortfolio)
      require(source && source.family === row.family && source.run_id === row.source_run_id && source.manifest_sha256 === row.source_manifest_sha256 && source.score_sha256 === row.signal_id
        && group && group.segment === segment && !cells.has(id) && expectedCells.some(cell => cellId(cell) === id))
      keys(row.metrics, [...libraryMetricNames])
      const metrics = row.metrics
      require(libraryMetricNames.every(key => finite(metrics[key], ['ic', 'rank_ic', 'sharpe_net'].includes(key)))
        && Number(metrics.max_drawdown) >= -1 && Number(metrics.max_drawdown) <= 0 && Number(metrics.mean_daily_turnover) >= 0
        && ['ic', 'rank_ic'].every(key => metrics[key] === null || Math.abs(Number(metrics[key])) <= 1))
      cells.add(id); runs.add(row.run_id); usedGroups.add(String(row.comparison_group_id))
    })
  }
  require(usedGroups.size === groups.size && Array.isArray(value.failed_models) && value.failed_models.length <= 6)
  const failures = new Set<string>()
  value.failed_models.forEach(row => {
    keys(row, ['algorithm_id', 'run_id', 'state', 'failure_sha256', 'error_type', 'missing_dependency', 'metrics', 'score_rows', 'portfolio_performance', 'performance_rank'])
    require([...libraryModels, 'mlp'].includes(String(row.algorithm_id)) && code(row.run_id) && !failures.has(row.run_id) && !runs.has(row.run_id) && hash(row.failure_sha256) && code(row.error_type) && (row.missing_dependency === null || code(row.missing_dependency))
      && row.state === 'FAILED' && ['metrics', 'score_rows', 'portfolio_performance', 'performance_rank'].every(key => row[key] === null))
    failures.add(row.run_id)
  })
  const c = value.completion
  keys(c, ['required_sources', 'verified_sources', 'required_unique_portfolios', 'verified_unique_portfolios', 'duplicate_portfolio_references_reused', 'pending_sources', 'pending_portfolios', 'pending_failed_attempts'])
  const pending = expectedCells.filter(cell => !cells.has(cellId(cell))).sort((a, b) => cellId(a).localeCompare(cellId(b), 'en'))
  require(c.required_sources === 14 && c.required_unique_portfolios === 40 && c.verified_sources === sources.size && c.verified_unique_portfolios === cells.size && integer(c.duplicate_portfolio_references_reused, 64)
    && same(c.pending_sources, algorithms.filter(id => !sources.has(id)).sort()) && Array.isArray(c.pending_portfolios)
    && same(c.pending_portfolios.map(row => { keys(row, ['algorithm_id', 'strategy_id', 'segment']); return cellId(row as unknown as LibraryPortfolio) }), pending.map(cellId))
    && same(c.pending_failed_attempts, value.failed_models.some(row => row.algorithm_id === 'mlp') ? [] : ['mlp']))
  require(value.state === (pending.length || sources.size < 14 || (c.pending_failed_attempts as string[]).length ? 'PENDING' : 'COMPLETE_FROZEN_MATRIX'))
  require(Array.isArray(value.limitations) && value.limitations.length <= 32 && value.limitations.every(code) && new Set(value.limitations).size === value.limitations.length
    && libraryRiskLimitations.every(limit => (value.limitations as string[]).includes(limit)))
}
export function checkedLibraryComparisons(value: unknown, now = Date.now()): LibraryComparisonView {
  envelope(value, 'qtrade.library-comparison-view.v1', ['observed_at', 'state', 'reports'])
  require(stamp(value.observed_at) && now - Date.parse(value.observed_at) >= -5000 && now - Date.parse(value.observed_at) < 30_000 && Array.isArray(value.reports) && value.reports.length <= 2)
  if (value.state === 'REPORTED') {
    require(value.reports.length > 0)
    value.reports.forEach(item => report(item, Date.parse(String(value.observed_at))))
    require(new Set(value.reports.map(item => (item as LibraryReport).benchmark.benchmark_id)).size === value.reports.length)
  } else require(['NOT_CONFIGURED', 'EVIDENCE_UNAVAILABLE'].includes(String(value.state)) && value.reports.length === 0)
  return value as unknown as LibraryComparisonView
}
export async function libraryComparisons(signal: AbortSignal): Promise<LibraryComparisonView> {
  const controller = new AbortController(), cancel = () => controller.abort()
  signal.addEventListener('abort', cancel, { once: true }); if (signal.aborted) controller.abort()
  let timer: ReturnType<typeof setTimeout> | undefined
  const deadline = new Promise<never>((_, reject) => { timer = setTimeout(() => { controller.abort(); reject(new Error('冻结库报告读取超时，结果未知')) }, 5000) })
  try {
    return await Promise.race([deadline, (async () => {
      const response = await fetch('/api/research/library-comparisons', { method: 'GET', cache: 'no-store', credentials: 'same-origin', signal: controller.signal })
      if (response.status === 401 || response.status === 403) throw new Error('请登录后查看冻结库结果')
      if (!response.ok || !response.body) fail()
      const reader = response.body.getReader(), decoder = new TextDecoder('utf-8', { fatal: true })
      let raw = '', bytes = 0
      try {
        while (true) { const part = await reader.read(); if (part.done) break; bytes += part.value.byteLength; if (bytes > 530_000) { void reader.cancel(); fail() }; raw += decoder.decode(part.value, { stream: true }) }
        raw += decoder.decode()
      } finally { reader.releaseLock() }
      let decoded: unknown
      try { decoded = JSON.parse(raw) } catch { fail() }
      return checkedLibraryComparisons(decoded)
    })()])
  } finally { clearTimeout(timer); signal.removeEventListener('abort', cancel) }
}
