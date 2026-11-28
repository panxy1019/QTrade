import { canonicalJson, sha256Hex } from './strategyIdentity'

type Doc = Record<string, unknown>
export type GeneralLabelId = 'hfq_next_close_v1' | 'hfq_close_5session_v1' | 'hfq_next_open_1session_v1' | 'hfq_next_open_5session_v1'
export interface GeneralTopkParameters { topk: number; n_drop: number; hold_thresh: number; risk_degree: number | string }
export const defaultGeneralTopkParameters: GeneralTopkParameters = { topk: 20, n_drop: 2, hold_thresh: 2, risk_degree: .8 }
export interface GeneralSpec {
  dataset_id: string
  label_id?: GeneralLabelId
  feature_set_id?: string
  feature_recipe?: GeneralFeatureColumn[]
  processor_recipe_id?: string
  factor_ids: string[]
  model_id: string
  policy_ids: string[]
  policy_parameters?: { topk_dropout?: Partial<GeneralTopkParameters> }
  segments: { name: 'train' | 'valid' | 'test'; start: string; end: string }[]
  portfolio_segments: string[]
  costs: { buy_cost_bps: string; sell_cost_bps: string; min_cost: string }
  model_mode: 'FIT_NEW' | 'REUSE_FROZEN'
  frozen_model_id: string | null
  valuation_policy?: 'STRICT_OBSERVED' | 'CONFIRMED_SUSPENSION_LAST_MARK'
}
export interface GeneralFeatureColumn { set: 'native9' | 'alpha158' | 'public10'; name: string }
export interface GeneralFeatureRegistry {
  id: 'composed_v1'; registry_version: string; allowed_sets: Record<'native9' | 'alpha158', string[]> & { public10?: string[] }
  alpha158_fields: { set: string; name: string; qualified_id: string; theme: string; description: string; minimum_history_sessions: number }[]
  themes: { id: string; feature_recipe: GeneralFeatureColumn[] }[]
}
export interface GeneralProcessorRegistry {
  default_recipe_id: 'zscore_train_v1'
  recipes: { id: 'zscore_train_v1' | 'robust_zscore_train_clip3_v1' | 'zscore_train_cs_rank_label_v1'; recipe_version: string; normalizer: string }[]
}
export interface GeneralDataset {
  id: string; label: string; dataset_id: string | null; sessions: string[]
  instrument_count: number | null; submittable: boolean; wiring_only: boolean
  dataset_contract_sha256: string; manifest_sha256: string; acceptance_sha256: string | null
  default_segments?: GeneralSpec['segments']
  feature_set_ids?: string[]
  feature_recipe_availability?: { ready_sets: string[]; composed_table_exists: false; selected_mixed_grid_checked_at_submission: true
    dependencies: ({ set: string; state: 'PHYSICAL_PARENT_VERIFIED'; columns: string[]; column_count: number; dependency_version: string; table_sha256: string }
      | { set: string; state: 'UNAVAILABLE'; reason: string })[] }
  preparation_sha256?: string
  data_start?: string; data_end?: string; prepared_decision_start?: string; prepared_decision_end?: string
  quality: { state: string; large_run_allowed: boolean; reasons: string[]; acceptance_state?: string; formal_experiments_allowed?: boolean }
}
export interface GeneralFeatureSet {
  id: string; label: string; factor_ids: string[]; compatible_model_ids: string[]
  selection_mode: 'SUBSET' | 'COMPLETE' | 'ORDERED_COMPOSITION'
}
export type GeneralReuseBinding = {
  state: 'CHECKABLE'; engine: 'QLIB_TRAINER_R'; dataset_id: string; feature_set_id: string
  factor_ids: string[]; model_id: string; preparation_sha256: string
  feature_recipe?: GeneralFeatureColumn[]; processor_recipe_id?: string
  processor_recipe?: Record<string, unknown>
  label_id?: GeneralLabelId
  segments: Record<'train' | 'valid' | 'test', [string, string]>
} | { state: 'UNDETERMINED'; reasons: string[] }
export interface GeneralFrozenModel {
  id: string; frozen_sha256: string; model_id?: string; train_start?: string; train_end?: string
  reuse_binding?: GeneralReuseBinding
}
export interface GeneralCatalog {
  enabled: true; catalog_sha256: string; profile_sha256: string
  execution_backend?: 'legacy_combinatorial' | 'qlib_core'; submission_allowed?: boolean; read_only?: boolean
  datasets: GeneralDataset[]
  algorithms: { factor_ids: string[]; model_ids: string[]; policy_ids: string[]; engine: 'NATIVE_QLIB'; qlib_version: '0.9.7'
    schema_version?: 'qtrade.qlib-core-capabilities.v1'; execution_backend?: 'qlib_core'; feature_sets?: GeneralFeatureSet[]
    feature_registry?: GeneralFeatureRegistry; processor_registry?: GeneralProcessorRegistry
    unavailable_policies?: { id: string; state: 'QUARANTINED'; reason: string }[]
    default_valuation_policy?: GeneralSpec['valuation_policy']
    policy_parameter_schema?: { schema_version: 'qtrade.qlib-core-policy-parameters.v1'; policy_id: 'topk_dropout'; parameters: Record<string, Doc> }
    label_options?: { id: GeneralLabelId; state: string; selectable: boolean; label: string; horizon_sessions: number }[] }
  frozen_models: GeneralFrozenModel[]
}
export interface GeneralSubmission { job_id: string; catalog_sha256: string; spec: GeneralSpec }
export type GeneralState = 'QUEUED' | 'CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED' | 'COMPLETE' | 'COMPLETE_WITH_REJECTIONS' | 'FAILED'
export interface GeneralArchiveContext {
  read_only: true; eligible_for_current_worker: false; source_profile_sha256: string
}
export interface GeneralImportOrigin {
  kind: 'VERIFIED_OFFLINE_NATIVE_IMPORT'; imported_at: string; native_started_at: string
  native_elapsed_seconds: string; native_run_id: string; native_result_file_sha256: string
}
export interface GeneralJob {
  job_id: string; run_id: string; state: GeneralState; spec: GeneralSpec; submitted_at: string
  profile_sha256: string; catalog_sha256: string
  status: { error_class?: string; error_code?: string; completed_at?: string; algorithm_run_id?: string } | null
  archive_context?: GeneralArchiveContext
  origin?: GeneralImportOrigin
}
export interface GeneralResult extends GeneralJob {
  result: { run_id: string; state: 'COMPLETE_RESEARCH_ONLY' | 'COMPLETE_WITH_REJECTIONS'; model_ref: string; prediction_rows: number
    train_rows?: number; portfolio_runs: GeneralPortfolio[]; diagnostics: Record<string, unknown>; limitations: string[] }
  analysis?: GeneralAnalysis
}
export type AnalysisMetric = number | string | null
export interface AnalysisSeries {
  valid_days: number; mean: AnalysisMetric; sample_std_ddof1: AnalysisMetric; ir: AnalysisMetric
  ir_reason: string | null; positive_fraction: AnalysisMetric
}
export interface AnalysisCount { rows: number | null; known_true_rows: number; unknown_rows: number }
export interface AnalysisReasons {
  counts: Record<string, number> | null; known_reason_counts: Record<string, number>; unknown_rows: number; overlap: boolean
}
export interface FactorAggregate {
  coverage: { candidate_rows: number; score_eligible_rows: number; finite_feature_rows: number
    score_eligible_feature_rows: number; finite_label_rows: number; purged_label_rows: number
    valid_pairs: number; feature_fraction_of_score_eligible: AnalysisMetric }
  metrics: { requested_days: number; ic: AnalysisSeries; rank_ic: AnalysisSeries; mean_group_spread: AnalysisMetric
    mean_top_group_turnover: AnalysisMetric; valid_pairs: number; candidate_pairs: number }
  groups: { group: number; valid_days: number; sample_count: number; mean_daily_label: AnalysisMetric }[]
  ic_reason_days: Record<string, number>
}
export interface FactorSegment extends FactorAggregate {
  bounds: string[]; history_classification: string; annual_stability: (FactorAggregate & { year: number })[]
}
export interface AnalysisQuoteGates {
  session: string | null; buy: AnalysisCount | null; sell: AnalysisCount | null
  scored_buy: AnalysisCount | null; scored_sell: AnalysisCount | null
}
export interface AnalysisEligibilityDay {
  segment: string; session: string; universe_rows: number; candidate: AnalysisCount
  forecast_eligible_rows: number; actual_scored_rows: number; finite_scored_rows: number; fit_rows: number
  fit_primary_exclusion_counts: Record<string, number>; in_selected_train_split: boolean; feature_nan_rows: number
  reference_train_eligible_rows: number | null; archived_status_observations: Record<string, number>
  archived_close_missing_or_invalid: AnalysisCount; adapter_61_close_history_incomplete: AnalysisCount
  original_source_reasons: AnalysisReasons | null; unscorable_original_source_reasons: AnalysisReasons | null
  execution_quote_gates: AnalysisQuoteGates
}
export interface GeneralAnalysis {
  schema_version: 'qtrade.general-research-analysis-view.v1' | 'qtrade.general-research-analysis-view.v2'
  feature_set_id?: string; ordered_factor_ids?: string[]
  factor_refs?: { factor_id: string; factor_version: string; definition_sha256: string }[]
  state: 'NOT_CONFIGURED' | 'NOT_AVAILABLE' | 'COMPLETE_RESEARCH_ANALYSIS' | 'FAILED' | 'INCOMPLETE_REQUIRES_RECONCILIATION'
  job_id: string; source_run_id: string; profile_sha256: string
  analysis_id: string | null; analysis_file_sha256: string | null; receipt_sha256: string | null
  factor_summary: { alias: string; segments: Record<string, FactorSegment> }[]
  train_correlations: { left: string; right: string; pearson: AnalysisSeries; spearman: AnalysisSeries
    train_redundant: boolean | null; redundancy_action: string }[]
  eligibility_summary: { fit_rows: number; prediction_rows: number; segments: Record<string, Record<string, unknown>>
    totals: Record<string, unknown> } | null
  daily_eligibility: AnalysisEligibilityDay[]; limitations: string[]; error_code: string | null
  metrics: null; rank: null; model_fit_performed: false; prediction_performed: false; portfolio_replay_performed: false
}
export interface GeneralPortfolio {
  segment: string; policy_id: string; state: string; sessions?: number; reason?: string
  metrics: Record<string, number | string | null> | null; annual_performance?: unknown
  execution_diagnostics?: Record<string, number | string | null>
  valuation_diagnostics?: Record<string, number | string | null> | null
  market_excess_total_return_net?: number | string | null
  market_benchmark_state?: string
  cash_shares_nav_cost_turnover_reconciled?: boolean
}
export interface GeneralComparisonRow {
  job_id: string; run_id: string; algorithm_run_id: string; model_ref: string
  factor_ids: string[]; model_id: string; model_mode: string; segment: string; policy_id: string
  metrics: Record<string, number | string | null>; rank: null
  diagnostics: Record<string, unknown> | null
  execution_diagnostics: Record<string, unknown> | null
  valuation_diagnostics?: Record<string, unknown> | null
  market_excess_total_return_net: number | string | null; market_benchmark_state: string | null
}
export interface GeneralComparison {
  groups: { group_id: string; contract: Doc; rows: GeneralComparisonRow[] }[]
  excluded: { job_id: string; run_id: string; state: string; segment?: string; policy_id?: string; status: Doc | null; metrics: null; rank: null; archive_context?: GeneralArchiveContext }[]
  ranking: 'NONE'; verification_mode: 'SEALED_COMPLETION_PROJECTION'
}
export interface GeneralArchiveModels {
  schema_version: 'qtrade.general-research-archive-models.v1' | 'qtrade.general-research-archive-models.v2'; profile_sha256: string
  profiles?: string[]
  read_only: true; submission_allowed: false
  models: { id: string; model_id: string; train_start: string; train_end: string; dataset_id: string
    submission_allowed: false; reason: 'HISTORICAL_PROFILE_ONLY' }[]
}
export interface GeneralCurve {
  job_id: string; run_id: string; profile_sha256: string; segment: string; policy_id: string
  state: 'AVAILABLE' | 'REJECTED'; reason: string | null; initial_cash: string | number | null
  benchmark_reason: string | null
  points: { date: string; equity: string; drawdown: string; market_benchmark: string | null }[]
}
export interface GeneralHealth { observed_at: string; worker_process_running: boolean }
const hash = /^[a-f0-9]{64}$/
const jobId = /^[a-f0-9]{32}$/
const states: GeneralState[] = ['QUEUED', 'CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED', 'COMPLETE', 'COMPLETE_WITH_REJECTIONS', 'FAILED']
const labelHorizons = { hfq_next_close_v1: 1, hfq_close_5session_v1: 5, hfq_next_open_1session_v1: 1, hfq_next_open_5session_v1: 5 }
export const openAlignedPolicies: Partial<Record<GeneralLabelId, string>> = { hfq_next_open_1session_v1: 'open_aligned_top20_1session', hfq_next_open_5session_v1: 'open_aligned_top20_5session' }
export function generalLabelDescription(spec: Pick<GeneralSpec, 'label_id'>) {
  const descriptions: Record<GeneralLabelId, string> = {
    hfq_next_close_v1: '后复权收盘至下一会话收盘（1会话，原默认）',
    hfq_close_5session_v1: '后复权收盘至第5会话收盘（5会话）',
    hfq_next_open_1session_v1: '次日开盘至再下一会话开盘（1个完整持有会话）',
    hfq_next_open_5session_v1: '次日开盘至其后第5会话开盘（5个完整持有会话）',
  }
  return descriptions[spec.label_id ?? 'hfq_next_close_v1']
}

const authority = { classification: 'PUBLIC_SOURCE_RESEARCH_OBSERVATION_ONLY', point_in_time: false,
  realtime_readiness: false, real_data_paper_readiness: false, external_order_transmission: false,
  live_trading_enabled: false, promotion: 'NOT_ELIGIBLE' }
function record(value: unknown): value is Doc { return value !== null && typeof value === 'object' && !Array.isArray(value) }
function strings(value: unknown): value is string[] { return Array.isArray(value) && value.every(x => typeof x === 'string') }
function check(condition: unknown): asserts condition { if (!condition) throw new Error('通用研究证据或合同不可核验') }
function count(value: unknown): value is number { return Number.isSafeInteger(value) && Number(value) >= 0 }
function numeric(value: unknown): boolean {
  return value === null || typeof value === 'number' && Number.isFinite(value)
    || typeof value === 'string' && /^-?\d+(\.\d+)?(?:[eE][+-]?\d+)?$/.test(value) && Number.isFinite(Number(value))
}
function counts(value: unknown): boolean { return record(value) && Object.values(value).every(count) }
function counted(value: unknown): boolean {
  return record(value) && count(value.known_true_rows) && count(value.unknown_rows)
    && (value.rows === null ? value.unknown_rows > 0 : value.unknown_rows === 0 && value.rows === value.known_true_rows)
}
function series(value: unknown): boolean {
  return record(value) && count(value.valid_days)
    && ['mean', 'sample_std_ddof1', 'ir', 'positive_fraction'].every(key => numeric(value[key]))
    && (value.ir_reason === null || typeof value.ir_reason === 'string')
}
function factorAggregate(value: unknown): boolean {
  if (!record(value) || !record(value.coverage) || !record(value.metrics) || !Array.isArray(value.groups)
    || !counts(value.ic_reason_days)) return false
  const coverage = value.coverage, metrics = value.metrics
  return ['candidate_rows', 'score_eligible_rows', 'finite_feature_rows', 'score_eligible_feature_rows',
    'finite_label_rows', 'purged_label_rows', 'valid_pairs'].every(key => count(coverage[key]))
    && numeric(coverage.feature_fraction_of_score_eligible)
    && ['requested_days', 'valid_pairs', 'candidate_pairs'].every(key => count(metrics[key]))
    && series(metrics.ic) && series(metrics.rank_ic)
    && numeric(metrics.mean_group_spread) && numeric(metrics.mean_top_group_turnover)
    && value.groups.every(row => record(row) && count(row.group) && count(row.valid_days)
      && count(row.sample_count) && numeric(row.mean_daily_label))
}
function sourceReasons(value: unknown): boolean {
  return value === null || record(value) && (value.counts === null || counts(value.counts))
    && counts(value.known_reason_counts) && count(value.unknown_rows) && value.overlap === true
}
function checkedAnalysis(raw: unknown, job: GeneralJob, result: Doc): GeneralAnalysis {
  check(record(raw) && ['qtrade.general-research-analysis-view.v1', 'qtrade.general-research-analysis-view.v2'].includes(String(raw.schema_version))
    && ['NOT_CONFIGURED', 'NOT_AVAILABLE', 'COMPLETE_RESEARCH_ANALYSIS', 'FAILED', 'INCOMPLETE_REQUIRES_RECONCILIATION'].includes(String(raw.state))
    && raw.job_id === job.job_id && raw.source_run_id === result.run_id && raw.profile_sha256 === job.profile_sha256
    && ['analysis_id', 'analysis_file_sha256', 'receipt_sha256'].every(key => raw[key] === null
      || typeof raw[key] === 'string' && hash.test(raw[key]))
    && raw.metrics === null && raw.rank === null && raw.model_fit_performed === false
    && raw.prediction_performed === false && raw.portfolio_replay_performed === false
    && strings(raw.limitations) && (raw.error_code === null || typeof raw.error_code === 'string' && /^[A-Z0-9_]+$/.test(raw.error_code))
    && Array.isArray(raw.factor_summary) && Array.isArray(raw.train_correlations) && Array.isArray(raw.daily_eligibility))
  check((raw.schema_version === 'qtrade.general-research-analysis-view.v2') === (result.execution_engine === 'QLIB_TRAINER_R'))
  if (raw.state !== 'COMPLETE_RESEARCH_ANALYSIS') {
    check(raw.factor_summary.length === 0 && raw.train_correlations.length === 0
      && raw.daily_eligibility.length === 0 && raw.eligibility_summary === null)
    return raw as unknown as GeneralAnalysis
  }
  let factors = job.spec.factor_ids
  if (raw.schema_version === 'qtrade.general-research-analysis-view.v2') {
    check(result.execution_engine === 'QLIB_TRAINER_R' && raw.feature_set_id === (job.spec.feature_set_id ?? 'legacy9')
      && featureIdentifiers(raw.ordered_factor_ids) && Array.isArray(raw.factor_refs)
      && raw.factor_refs.length === raw.ordered_factor_ids.length)
    factors = raw.ordered_factor_ids
    check(raw.feature_set_id === 'alpha158' ? job.spec.factor_ids.length === 1 && job.spec.factor_ids[0] === 'Alpha158' && factors.length === 158
      : canonicalJson(factors) === canonicalJson(job.spec.factor_ids))
    for (const ref of raw.factor_refs) check(record(ref) && typeof ref.factor_id === 'string'
      && typeof ref.factor_version === 'string' && hash.test(ref.factor_version)
      && typeof ref.definition_sha256 === 'string' && hash.test(ref.definition_sha256))
  }
  check([raw.analysis_id, raw.analysis_file_sha256, raw.receipt_sha256].every(value => typeof value === 'string' && hash.test(value))
    && raw.error_code === null && raw.factor_summary.length === factors.length
    && record(raw.eligibility_summary) && count(raw.eligibility_summary.fit_rows)
    && raw.eligibility_summary.prediction_rows === result.prediction_rows
    && (result.train_rows === undefined || raw.eligibility_summary.fit_rows === result.train_rows)
    && record(raw.eligibility_summary.segments) && record(raw.eligibility_summary.totals))
  const bounds = new Map(job.spec.segments.map(row => [row.name as string, [row.start, row.end]]))
  const eligibility = raw.eligibility_summary
  const segments = eligibility.segments
  check(record(segments) && Object.keys(segments).length === bounds.size)
  for (const [segment, dates] of bounds) {
    const summary = segments[segment]
    check(record(summary) && strings(summary.bounds) && summary.bounds.length === 2
      && summary.bounds.every((day, i) => day === dates[i])
      && ['universe_rows', 'forecast_eligible_rows', 'actual_scored_rows', 'finite_scored_rows', 'fit_rows'].every(key => count(summary[key])))
  }
  for (const [i, row] of raw.factor_summary.entries()) {
    check(record(row) && row.alias === factors[i] && record(row.segments)
      && Object.keys(row.segments).length === bounds.size)
    for (const [segment, aggregate] of Object.entries(row.segments)) {
      const dates = bounds.get(segment)
      check(dates && record(aggregate) && strings(aggregate.bounds)
        && aggregate.bounds.length === 2 && aggregate.bounds.every((day, i) => day === dates[i])
        && aggregate.history_classification === (segment === 'test' ? 'OBSERVED_TEST_NOT_UNSEEN'
          : segment === 'train' ? 'TRAIN_HISTORY' : 'VALIDATION_HISTORY')
        && factorAggregate(aggregate) && Array.isArray(aggregate.annual_stability)
        && aggregate.annual_stability.every(row => record(row) && count(row.year) && factorAggregate(row)))
    }
  }
  const pairs = new Set<string>()
  check(raw.train_correlations.length === factors.length * (factors.length - 1) / 2)
  for (const pair of raw.train_correlations) {
    check(record(pair) && typeof pair.left === 'string' && factors.includes(pair.left)
      && typeof pair.right === 'string' && factors.includes(pair.right) && pair.left !== pair.right
      && series(pair.pearson) && series(pair.spearman)
      && (pair.train_redundant === null || typeof pair.train_redundant === 'boolean')
      && pair.redundancy_action === 'KEEP_ALL_PREDECLARED_FACTORS' && pair.daily === undefined)
    const identity = [pair.left, pair.right].sort().join('/')
    check(!pairs.has(identity)); pairs.add(identity)
  }
  const days = new Set<string>()
  for (const day of raw.daily_eligibility) {
    check(record(day) && typeof day.segment === 'string' && typeof day.session === 'string')
    const dates = bounds.get(day.segment), identity = day.segment + '/' + day.session
    const gates = day.execution_quote_gates
    check(dates && dates[0] <= day.session && day.session <= dates[1] && !days.has(identity)
      && ['universe_rows', 'forecast_eligible_rows', 'actual_scored_rows', 'finite_scored_rows', 'fit_rows', 'feature_nan_rows'].every(key => count(day[key]))
      && counted(day.candidate) && counts(day.fit_primary_exclusion_counts)
      && typeof day.in_selected_train_split === 'boolean'
      && (day.reference_train_eligible_rows === null || count(day.reference_train_eligible_rows))
      && counts(day.archived_status_observations) && counted(day.archived_close_missing_or_invalid)
      && counted(day.adapter_61_close_history_incomplete) && sourceReasons(day.original_source_reasons)
      && sourceReasons(day.unscorable_original_source_reasons) && record(gates)
      && (gates.session === null || typeof gates.session === 'string')
      && ['buy', 'sell', 'scored_buy', 'scored_sell'].every(key => gates[key] === null || counted(gates[key])))
    days.add(identity)
  }
  return raw as unknown as GeneralAnalysis
}
async function checked(value: unknown): Promise<Doc> {
  check(record(value))
  const { evidence_sha256, ...body } = value
  check(Object.entries(authority).every(([key, expected]) => value[key] === expected))
  check(typeof evidence_sha256 === 'string' && hash.test(evidence_sha256)
    && evidence_sha256 === await sha256Hex(canonicalJson(body)))
  return value
}
function validLabel(value: unknown): value is GeneralLabelId {
  return typeof value === 'string' && Object.hasOwn(labelHorizons, value)
}
function policyParameters(value: unknown, policyIds: string[], signedProjection: boolean): boolean {
  if (value === undefined) return true
  if (record(value) && Object.keys(value).length === 0) return true
  if (!record(value) || Object.keys(value).join(',') !== 'topk_dropout' || !policyIds.includes('topk_dropout')) return false
  if (!record(value.topk_dropout) || Object.keys(value.topk_dropout).some(key => !Object.hasOwn(defaultGeneralTopkParameters, key))) return false
  const parameters = { ...defaultGeneralTopkParameters, ...value.topk_dropout }
  if (typeof parameters.risk_degree === 'string') {
    const risk = Number(parameters.risk_degree)
    // Python str(float) uses scientific notation below 1e-4, with a two-digit minimum exponent.
    const projected = risk < 1e-4 ? risk.toExponential().replace(/e-(\d)$/, 'e-0$1') : String(risk)
    if (!signedProjection || parameters.risk_degree !== projected) return false
  } else if (typeof parameters.risk_degree !== 'number') return false
  if (!['topk', 'n_drop', 'hold_thresh'].every(key => typeof parameters[key as keyof GeneralTopkParameters] === 'number')
    || !Object.values(parameters).every(item => Number.isFinite(Number(item)))) return false
  return Number.isInteger(parameters.topk) && Number(parameters.topk) >= 1 && Number(parameters.topk) <= 100
    && Number.isInteger(parameters.n_drop) && Number(parameters.n_drop) >= 1 && Number(parameters.n_drop) <= Number(parameters.topk)
    && Number.isInteger(parameters.hold_thresh) && Number(parameters.hold_thresh) >= 1 && Number(parameters.hold_thresh) <= 60
    && Number(parameters.risk_degree) > 0 && Number(parameters.risk_degree) <= .8
}
export function validPolicyParameters(value: unknown, policyIds: string[]): boolean {
  return policyParameters(value, policyIds, false)
}
export function validSpec(value: unknown): value is GeneralSpec { return specValid(value, false) }
function specValid(value: unknown, signedProjection: boolean): value is GeneralSpec {
  if (!record(value) || typeof value.dataset_id !== 'string' || !strings(value.factor_ids)
    || typeof value.model_id !== 'string' || !strings(value.policy_ids) || !strings(value.portfolio_segments)
    || !['FIT_NEW', 'REUSE_FROZEN'].includes(String(value.model_mode))
    || !(value.frozen_model_id === null || typeof value.frozen_model_id === 'string')
    || !record(value.costs) || !['buy_cost_bps', 'sell_cost_bps', 'min_cost'].every(key =>
      typeof (value.costs as Doc)[key] === 'string' && /^\d+(\.\d+)?$/.test(String((value.costs as Doc)[key])))
    || value.feature_set_id !== undefined && (typeof value.feature_set_id !== 'string' || !/^[a-z0-9_]{1,64}$/.test(value.feature_set_id))
    || value.valuation_policy !== undefined && !['STRICT_OBSERVED', 'CONFIRMED_SUSPENSION_LAST_MARK'].includes(String(value.valuation_policy))
    || !Array.isArray(value.segments) || value.segments.length !== 3) return false
  if (value.processor_recipe_id !== undefined && !['zscore_train_v1', 'robust_zscore_train_clip3_v1', 'zscore_train_cs_rank_label_v1'].includes(String(value.processor_recipe_id))) return false
  if (value.label_id !== undefined && !validLabel(value.label_id)
    || !policyParameters(value.policy_parameters, value.policy_ids, signedProjection)) return false
  const alignedPolicy = validLabel(value.label_id) ? openAlignedPolicies[value.label_id] : undefined
  const hasAlignedPolicy = value.policy_ids.some(id => Object.values(openAlignedPolicies).includes(id))
  if ((alignedPolicy || hasAlignedPolicy) && (!alignedPolicy || value.policy_ids.length !== 1
    || value.policy_ids[0] !== alignedPolicy || record(value.policy_parameters) && Object.keys(value.policy_parameters).length > 0)) return false
  if (value.feature_set_id === 'composed_v1') {
    if (!validRecipe(value.feature_recipe) || canonicalJson(value.factor_ids) !== canonicalJson(value.feature_recipe.map(row => `${row.set}.${row.name}`))) return false
  } else if (value.feature_recipe !== undefined) return false
  return value.segments.every((row, index) => record(row) && row.name === ['train', 'valid', 'test'][index]
    && typeof row.start === 'string' && typeof row.end === 'string' && row.start <= row.end)
}
function identifiers(value: unknown): value is string[] {
  return strings(value) && value.length > 0 && value.length <= 4096
    && value.every(id => /^[a-zA-Z0-9_]{1,64}$/.test(id)) && new Set(value).size === value.length
}
function featureIdentifiers(value: unknown): value is string[] {
  return strings(value) && value.length > 0 && value.length <= 4096
    && value.every(id => /^(?:[a-zA-Z0-9_]{1,64}|(?:native9|alpha158|public10)\.[a-zA-Z0-9_]{1,64})$/.test(id)) && new Set(value).size === value.length
}
function validRecipe(value: unknown): value is GeneralFeatureColumn[] {
  return Array.isArray(value) && value.length > 0 && value.length <= 177
    && value.every(row => record(row) && Object.keys(row).sort().join(',') === 'name,set'
      && ['native9', 'alpha158', 'public10'].includes(String(row.set)) && typeof row.name === 'string' && /^[A-Za-z0-9_]{1,64}$/.test(row.name))
    && new Set(value.map(row => `${row.set}.${row.name}`)).size === value.length
}
export function processorRecipeId(spec: GeneralSpec) { return spec.processor_recipe_id ?? 'zscore_train_v1' }
export function defaultFeatureRecipe(catalog: GeneralCatalog, data?: GeneralDataset): GeneralFeatureColumn[] {
  const registry = catalog.algorithms.feature_registry
  const ready = data?.feature_recipe_availability?.ready_sets ?? []
  const wanted: GeneralFeatureColumn[] = [{ set: 'native9', name: 'momentum20' }, { set: 'native9', name: 'lowvol20' },
    ...['ROC20', 'RSV20', 'CORR20', 'VMA20'].map(name => ({ set: 'alpha158' as const, name }))]
  if (!registry) return []
  const allowed = wanted.filter(row => ready.includes(row.set) && registry.allowed_sets[row.set]?.includes(row.name))
  if (allowed.length) return allowed
  const parent = (['native9', 'alpha158'] as const).find(set => ready.includes(set) && registry.allowed_sets[set].length)
  return parent ? [{ set: parent, name: registry.allowed_sets[parent][0] }] : []
}
export function generalFeatureSets(catalog: GeneralCatalog, data?: GeneralDataset): GeneralFeatureSet[] {
  const declared = catalog.algorithms.feature_sets ?? [{ id: 'legacy9', label: '原定义因子',
    factor_ids: catalog.algorithms.factor_ids, compatible_model_ids: catalog.algorithms.model_ids, selection_mode: 'SUBSET' as const }]
  return declared.filter(row => !data?.feature_set_ids || data.feature_set_ids.includes(row.id)).map(row => row.id !== 'composed_v1' ? row : ({ ...row,
    selection_mode: 'SUBSET' as const, factor_ids: Object.entries(catalog.algorithms.feature_registry?.allowed_sets ?? {})
      .filter(([set]) => data?.feature_recipe_availability?.ready_sets.includes(set))
      .flatMap(([set, names]) => names.map(name => `${set}.${name}`)) }))
}
export function compatibleGeneralFrozenModels(spec: GeneralSpec, catalog: GeneralCatalog, data = catalog.datasets.find(row => row.id === spec.dataset_id)): GeneralFrozenModel[] {
  if (catalog.execution_backend !== 'qlib_core' && catalog.algorithms.execution_backend !== 'qlib_core') return catalog.frozen_models
  if (!data?.dataset_id || !data.preparation_sha256 || spec.segments.map(row => row.name).join(',') !== 'train,valid,test') return []
  return catalog.frozen_models.filter(row => {
    const binding = row.reuse_binding
    return binding?.state === 'CHECKABLE' && binding.engine === 'QLIB_TRAINER_R'
      && binding.dataset_id === data.dataset_id && binding.preparation_sha256 === data.preparation_sha256
      && binding.model_id === spec.model_id && binding.feature_set_id === (spec.feature_set_id ?? 'legacy9')
      && (binding.label_id ?? 'hfq_next_close_v1') === (spec.label_id ?? 'hfq_next_close_v1')
      && canonicalJson(binding.factor_ids) === canonicalJson(spec.factor_ids)
      && (binding.processor_recipe_id ?? 'zscore_train_v1') === processorRecipeId(spec)
      && (binding.processor_recipe_id === undefined || canonicalJson(binding.processor_recipe) === canonicalJson(catalog.algorithms.processor_registry?.recipes.find(recipe => recipe.id === binding.processor_recipe_id)))
      && canonicalJson(binding.feature_recipe ?? null) === canonicalJson(spec.feature_recipe ?? null)
      && spec.segments.every(segment => canonicalJson(binding.segments[segment.name]) === canonicalJson([segment.start, segment.end]))
  })
}
export function clearIncompatibleGeneralFrozenModel(spec: GeneralSpec, catalog: GeneralCatalog): GeneralSpec {
  return spec.model_mode === 'REUSE_FROZEN' && spec.frozen_model_id
    && !compatibleGeneralFrozenModels(spec, catalog).some(row => row.id === spec.frozen_model_id)
    ? { ...spec, frozen_model_id: null } : spec
}
export function compatibleGeneralSpec(spec: GeneralSpec, catalog: GeneralCatalog, data?: GeneralDataset): boolean {
  const feature = generalFeatureSets(catalog, data).find(row => row.id === (spec.feature_set_id ?? 'legacy9'))
  return Boolean(validSpec(spec) && feature && featureIdentifiers(spec.factor_ids) && identifiers(spec.policy_ids)
    && (spec.label_id === undefined || catalog.algorithms.label_options?.some(row => row.id === spec.label_id && row.selectable))
    && (!spec.policy_parameters?.topk_dropout || catalog.algorithms.policy_parameter_schema)
    && (!spec.processor_recipe_id || catalog.algorithms.processor_registry?.recipes.some(row => row.id === spec.processor_recipe_id))
    && spec.factor_ids.every(id => feature.factor_ids.includes(id))
    && (feature.selection_mode !== 'COMPLETE' || canonicalJson(spec.factor_ids) === canonicalJson(feature.factor_ids))
    && feature.compatible_model_ids.includes(spec.model_id)
    && spec.policy_ids.every(id => catalog.algorithms.policy_ids.includes(id))
    && (spec.model_mode !== 'REUSE_FROZEN'
      || compatibleGeneralFrozenModels(spec, catalog, data).some(row => row.id === spec.frozen_model_id)))
}
function isoDate(value: unknown): value is string {
  return typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value)
    && Number.isFinite(Date.parse(value)) && new Date(value).toISOString().slice(0, 10) === value
}
export async function checkedGeneralCatalog(reply: unknown): Promise<GeneralCatalog | null> {
  const value = await checked(reply)
  check(value.schema_version === 'qtrade.general-research-catalog.v1')
  if (value.enabled === false) return null
  check(value.enabled === true && typeof value.catalog_sha256 === 'string' && hash.test(value.catalog_sha256)
    && typeof value.profile_sha256 === 'string' && hash.test(value.profile_sha256)
    && value.model_activation === false && value.paper_admission === false)
  const body = Object.fromEntries(Object.entries(value).filter(([key]) => !['evidence_sha256', 'catalog_sha256'].includes(key)))
  check(value.catalog_sha256 === await sha256Hex(canonicalJson(body)))
  check(record(value.algorithms) && value.algorithms.engine === 'NATIVE_QLIB'
    && value.algorithms.qlib_version === '0.9.7'
    && featureIdentifiers(value.algorithms.factor_ids) && identifiers(value.algorithms.model_ids)
    && identifiers(value.algorithms.policy_ids)
    && Array.isArray(value.datasets) && Array.isArray(value.frozen_models))
  const algorithms = value.algorithms
  if (algorithms.policy_parameter_schema !== undefined) {
    const schema = algorithms.policy_parameter_schema
    check(record(schema) && schema.schema_version === 'qtrade.qlib-core-policy-parameters.v1'
      && schema.policy_id === 'topk_dropout' && record(schema.parameters)
      && Object.keys(schema.parameters).sort().join(',') === 'hold_thresh,n_drop,risk_degree,topk'
      && Object.values(schema.parameters).every(record))
  }
  if (algorithms.label_options !== undefined) {
    check(Array.isArray(algorithms.label_options)
      && algorithms.label_options.every(row => record(row) && validLabel(row.id)
        && typeof row.state === 'string' && typeof row.selectable === 'boolean'
        && typeof row.label === 'string' && row.label.trim().length > 0
        && row.horizon_sessions === labelHorizons[row.id]))
    check(new Set(algorithms.label_options.map(row => (row as Doc).id)).size === algorithms.label_options.length)
  }
  if (algorithms.unavailable_policies !== undefined) check(Array.isArray(algorithms.unavailable_policies)
    && algorithms.unavailable_policies.every(row => record(row) && typeof row.id === 'string'
      && /^[a-z0-9_]{1,64}$/.test(row.id) && !(algorithms.policy_ids as string[]).includes(row.id)
      && row.state === 'QUARANTINED' && typeof row.reason === 'string' && /^[A-Z0-9_]+$/.test(row.reason)))
  if (algorithms.default_valuation_policy !== undefined) check(['STRICT_OBSERVED', 'CONFIRMED_SUSPENSION_LAST_MARK'].includes(String(algorithms.default_valuation_policy)))
  const factorIds = algorithms.factor_ids as string[], modelIds = algorithms.model_ids as string[]
  if (value.execution_backend !== undefined) {
    check(['legacy_combinatorial', 'qlib_core'].includes(String(value.execution_backend))
      && typeof value.submission_allowed === 'boolean' && value.read_only === !value.submission_allowed
      && (value.execution_backend !== 'legacy_combinatorial' || value.submission_allowed === false))
  }
  if (value.execution_backend === 'qlib_core' || algorithms.feature_sets !== undefined) {
    check(algorithms.schema_version === 'qtrade.qlib-core-capabilities.v1'
      && algorithms.execution_backend === 'qlib_core'
      && Array.isArray(algorithms.feature_sets) && algorithms.feature_sets.length > 0)
    const ids = new Set<string>(), covered = new Set<string>()
    for (const feature of algorithms.feature_sets) {
      check(record(feature) && typeof feature.id === 'string' && /^[a-z0-9_]{1,64}$/.test(feature.id)
        && !ids.has(feature.id) && typeof feature.label === 'string' && feature.label.length > 0
        && featureIdentifiers(feature.factor_ids) && identifiers(feature.compatible_model_ids)
        && ['SUBSET', 'COMPLETE', 'ORDERED_COMPOSITION'].includes(String(feature.selection_mode))
        && feature.factor_ids.every(id => factorIds.includes(id))
        && feature.compatible_model_ids.every(id => modelIds.includes(id)))
      ids.add(feature.id); feature.factor_ids.forEach(id => covered.add(id))
    }
    check(factorIds.every(id => covered.has(id)))
  }
  if (algorithms.feature_registry !== undefined) {
    const registry = algorithms.feature_registry
    check(record(registry) && registry.id === 'composed_v1' && record(registry.allowed_sets)
      && ['alpha158,native9', 'alpha158,native9,public10'].includes(Object.keys(registry.allowed_sets).sort().join(','))
      && identifiers(registry.allowed_sets.native9) && registry.allowed_sets.native9.length === 9
      && identifiers(registry.allowed_sets.alpha158) && registry.allowed_sets.alpha158.length === 158
      && Array.isArray(registry.alpha158_fields) && registry.alpha158_fields.length === 158
      && Array.isArray(registry.themes) && registry.themes.length === 8
      && typeof registry.registry_version === 'string' && hash.test(registry.registry_version)
      && registry.arbitrary_expressions_allowed === false)
    if (registry.allowed_sets.public10 !== undefined) check(identifiers(registry.allowed_sets.public10) && registry.allowed_sets.public10.length === 10)
    const definition = Object.fromEntries(Object.entries(registry).filter(([key]) => key !== 'registry_version'))
    check(registry.registry_version === await sha256Hex(canonicalJson(definition)))
    const sets = registry.allowed_sets as Record<string, string[]>
    const fields = registry.alpha158_fields
    check(fields.every((field, index) => record(field) && field.set === 'alpha158'
      && field.name === sets.alpha158[index] && field.qualified_id === `alpha158.${sets.alpha158[index]}`
      && typeof field.description === 'string' && typeof field.theme === 'string'
      && Number.isInteger(field.minimum_history_sessions) && Number(field.minimum_history_sessions) > 0))
    check(registry.themes.every(theme => record(theme) && typeof theme.id === 'string'
      && validRecipe(theme.feature_recipe) && theme.feature_recipe.every(row => row.set === 'alpha158' && sets.alpha158.includes(row.name))))
    check(new Set(registry.themes.map(theme => (theme as Doc).id)).size === 8)
  }
  if (algorithms.processor_registry !== undefined) {
    const processors = algorithms.processor_registry
    check(record(processors) && processors.default_recipe_id === 'zscore_train_v1'
      && Array.isArray(processors.recipes) && [2, 3].includes(processors.recipes.length)
      && processors.recipes.every((recipe, index) => record(recipe)
        && recipe.id === ['zscore_train_v1', 'robust_zscore_train_clip3_v1', 'zscore_train_cs_rank_label_v1'][index]
        && recipe.normalizer === ['ZScoreNorm', 'RobustZScoreNorm', 'ZScoreNorm'][index]
        && typeof recipe.recipe_version === 'string' && hash.test(recipe.recipe_version)
        && recipe.validation_in_fit === false && recipe.test_in_fit === false && recipe.price_fill_performed === false))
  }
  for (const row of value.datasets) {
    check(record(row) && typeof row.id === 'string' && typeof row.label === 'string'
      && strings(row.sessions) && typeof row.submittable === 'boolean' && typeof row.wiring_only === 'boolean'
      && record(row.quality) && typeof row.quality.state === 'string' && strings(row.quality.reasons)
      && typeof row.quality.large_run_allowed === 'boolean'
      && [row.dataset_contract_sha256, row.manifest_sha256].every(x => typeof x === 'string' && hash.test(x)))
    const date = isoDate
    if (row.preparation_sha256 !== undefined) check(typeof row.preparation_sha256 === 'string' && hash.test(row.preparation_sha256))
    if (row.data_start !== undefined || row.data_end !== undefined) {
      const start = row.data_start, end = row.data_end
      check(date(start) && date(end) && start <= end
        && row.sessions.every(day => start <= day && day <= end))
    }
    if (row.prepared_decision_start !== undefined || row.prepared_decision_end !== undefined) {
      check(date(row.prepared_decision_start) && date(row.prepared_decision_end)
        && row.prepared_decision_start <= row.prepared_decision_end
        && row.prepared_decision_start === row.sessions[0]
        && row.prepared_decision_end === row.sessions.at(-1))
    }
    if (row.feature_set_ids !== undefined) {
      const features = algorithms.feature_sets
      check(identifiers(row.feature_set_ids) && Array.isArray(features)
        && row.feature_set_ids.every(id => features.some(feature => record(feature) && feature.id === id)))
    }
    if (row.feature_recipe_availability !== undefined) {
      const availability = row.feature_recipe_availability
      check(record(availability) && record(algorithms.feature_registry)
        && availability.composed_table_exists === false && availability.selected_mixed_grid_checked_at_submission === true
        && strings(availability.ready_sets) && Array.isArray(availability.dependencies))
      const registry = algorithms.feature_registry
      check(record(registry.allowed_sets) && availability.dependencies.every(dependency => record(dependency)
        && typeof dependency.set === 'string' && Object.hasOwn(registry.allowed_sets as object, dependency.set)
        && (dependency.state === 'UNAVAILABLE' && typeof dependency.reason === 'string'
          || dependency.state === 'PHYSICAL_PARENT_VERIFIED' && identifiers(dependency.columns)
          && canonicalJson(dependency.columns) === canonicalJson((registry.allowed_sets as Doc)[dependency.set])
          && dependency.column_count === dependency.columns.length
          && [dependency.dependency_version, dependency.table_sha256].every(pin => typeof pin === 'string' && hash.test(pin)))))
      check(new Set(availability.dependencies.map(dependency => (dependency as Doc).set)).size === availability.dependencies.length
        && canonicalJson(availability.ready_sets) === canonicalJson(availability.dependencies.filter(dependency => (dependency as Doc).state === 'PHYSICAL_PARENT_VERIFIED').map(dependency => (dependency as Doc).set)))
    }
    if (row.submittable) check(row.sessions.length > 0 && (row.wiring_only
      ? row.quality.acceptance_state === 'WIRING_ONLY'
      : row.quality.large_run_allowed === true && row.quality.acceptance_state === 'PASSED'
        && row.quality.formal_experiments_allowed === true))
  }
  check(new Set(value.datasets.map(row => (row as Doc).id)).size === value.datasets.length)
  check(new Set(value.frozen_models.map(row => record(row) ? row.id : null)).size === value.frozen_models.length)
  for (const row of value.frozen_models) {
    check(record(row) && typeof row.id === 'string' && hash.test(row.id)
      && typeof row.frozen_sha256 === 'string' && hash.test(row.frozen_sha256))
    if (row.model_id !== undefined || row.train_start !== undefined || row.train_end !== undefined) {
      check(typeof row.model_id === 'string' && /^[a-z0-9_]{1,64}$/.test(row.model_id)
        && typeof row.train_start === 'string' && typeof row.train_end === 'string'
        && /^\d{4}-\d{2}-\d{2}$/.test(row.train_start) && /^\d{4}-\d{2}-\d{2}$/.test(row.train_end)
        && Number.isFinite(Date.parse(row.train_start)) && Number.isFinite(Date.parse(row.train_end))
        && new Date(row.train_start).toISOString().slice(0, 10) === row.train_start
        && new Date(row.train_end).toISOString().slice(0, 10) === row.train_end && row.train_start <= row.train_end)
    }
    if (row.reuse_binding !== undefined) {
      const binding = row.reuse_binding
      check(record(binding))
      if (binding.state === 'UNDETERMINED') {
        check(strings(binding.reasons) && binding.reasons.length > 0 && binding.reasons.length <= 32
          && Object.keys(binding).every(key => ['state', 'reasons'].includes(key)))
      } else {
        check(binding.state === 'CHECKABLE' && binding.engine === 'QLIB_TRAINER_R'
          && typeof binding.dataset_id === 'string' && hash.test(binding.dataset_id)
          && typeof binding.preparation_sha256 === 'string' && hash.test(binding.preparation_sha256)
          && binding.model_id === row.model_id && modelIds.includes(String(binding.model_id))
          && featureIdentifiers(binding.factor_ids) && record(binding.segments)
          && Object.keys(binding.segments).sort().join(',') === 'test,train,valid')
        if (binding.label_id !== undefined) check(validLabel(binding.label_id))
        const features = algorithms.feature_sets
        const feature = Array.isArray(features) ? features.find(feature => record(feature) && feature.id === binding.feature_set_id) : undefined
        check(record(feature) && strings(feature.factor_ids) && strings(feature.compatible_model_ids)
          && feature.compatible_model_ids.includes(String(binding.model_id))
          && binding.factor_ids.every(id => (feature.factor_ids as string[]).includes(id))
          && (feature.selection_mode !== 'COMPLETE' || canonicalJson(binding.factor_ids) === canonicalJson(feature.factor_ids)))
        if (binding.feature_set_id === 'composed_v1') check(validRecipe(binding.feature_recipe)
          && canonicalJson(binding.factor_ids) === canonicalJson(binding.feature_recipe.map(row => `${row.set}.${row.name}`)))
        else check(binding.feature_recipe === undefined)
        if (binding.processor_recipe_id !== undefined) check(record(binding.processor_recipe)
          && record(algorithms.processor_registry) && Array.isArray(algorithms.processor_registry.recipes)
          && algorithms.processor_registry.recipes.some(recipe => record(recipe) && recipe.id === binding.processor_recipe_id && canonicalJson(recipe) === canonicalJson(binding.processor_recipe)))
        let previous = ''
        for (const name of ['train', 'valid', 'test']) {
          const bounds = binding.segments[name]
          check(Array.isArray(bounds) && bounds.length === 2 && isoDate(bounds[0]) && isoDate(bounds[1])
            && previous < bounds[0] && bounds[0] <= bounds[1])
          previous = bounds[1]
        }
        const train = binding.segments.train
        check(Array.isArray(train) && train[0] === row.train_start && train[1] === row.train_end)
      }
    }
  }
  return value as unknown as GeneralCatalog
}
export async function checkedGeneralArchiveModels(reply: unknown): Promise<GeneralArchiveModels> {
  const value = await checked(reply)
  check(['qtrade.general-research-archive-models.v1', 'qtrade.general-research-archive-models.v2'].includes(String(value.schema_version))
    && typeof value.profile_sha256 === 'string' && hash.test(value.profile_sha256)
    && value.read_only === true && value.submission_allowed === false && Array.isArray(value.models))
  if (value.schema_version === 'qtrade.general-research-archive-models.v2') {
    check(strings(value.profiles) && value.profiles.length > 0
      && value.profiles.every(profile => hash.test(profile))
      && new Set(value.profiles).size === value.profiles.length
      && value.profile_sha256 === await sha256Hex(canonicalJson(value.profiles)))
  }
  const ids = new Set<string>()
  for (const model of value.models) {
    check(record(model) && typeof model.id === 'string' && hash.test(model.id) && !ids.has(model.id)
      && typeof model.model_id === 'string' && /^[a-z0-9_]{1,64}$/.test(model.model_id)
      && typeof model.dataset_id === 'string' && model.dataset_id.length > 0
      && typeof model.train_start === 'string' && typeof model.train_end === 'string'
      && /^\d{4}-\d{2}-\d{2}$/.test(model.train_start) && /^\d{4}-\d{2}-\d{2}$/.test(model.train_end)
      && Number.isFinite(Date.parse(model.train_start)) && Number.isFinite(Date.parse(model.train_end))
      && new Date(model.train_start).toISOString().slice(0, 10) === model.train_start
      && new Date(model.train_end).toISOString().slice(0, 10) === model.train_end && model.train_start <= model.train_end
      && model.submission_allowed === false && model.reason === 'HISTORICAL_PROFILE_ONLY')
    if (value.schema_version === 'qtrade.general-research-archive-models.v2') check(strings(value.profiles)
      && typeof model.profile_sha256 === 'string' && value.profiles.includes(model.profile_sha256))
    ids.add(model.id)
  }
  return value as unknown as GeneralArchiveModels
}
export async function checkedGeneralCurve(reply: unknown, job: GeneralResult, segment: string, policy: string): Promise<GeneralCurve> {
  const value = await checked(reply)
  check(value.schema_version === 'qtrade.general-research-curve.v1' && value.job_id === job.job_id
    && value.run_id === job.run_id && value.profile_sha256 === job.profile_sha256
    && value.segment === segment && value.policy_id === policy
    && (value.state === 'AVAILABLE' || value.state === 'REJECTED')
    && (value.reason === null || typeof value.reason === 'string')
    && (value.benchmark_reason === null || typeof value.benchmark_reason === 'string')
    && Array.isArray(value.points) && value.points.length <= 5000)
  const portfolio = job.result.portfolio_runs.find(row => row.segment === segment && row.policy_id === policy)
  check(portfolio && (portfolio.state === 'REJECTED') === (value.state === 'REJECTED'))
  if (value.state === 'REJECTED') check(value.points.length === 0 && typeof value.reason === 'string')
  else {
    check(value.points.length > 0 && numeric(value.initial_cash) && Number(value.initial_cash) > 0)
    let last = ''
    for (const point of value.points) {
      check(record(point) && typeof point.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(point.date)
        && Number.isFinite(Date.parse(point.date)) && new Date(point.date).toISOString().slice(0, 10) === point.date && point.date > last
        && typeof point.equity === 'string' && numeric(point.equity) && Number(point.equity) >= 0
        && typeof point.drawdown === 'string' && numeric(point.drawdown) && Number(point.drawdown) >= -1 && Number(point.drawdown) <= 0
        && (point.market_benchmark === null || typeof point.market_benchmark === 'string' && numeric(point.market_benchmark) && Number(point.market_benchmark) >= 0))
      last = point.date
    }
  }
  return value as unknown as GeneralCurve
}
function validImportOrigin(value: unknown, job: Doc) {
  if (value === undefined) return true
  return record(value) && Object.keys(value).sort().join(',') === ['kind', 'imported_at', 'native_started_at', 'native_elapsed_seconds', 'native_run_id', 'native_result_file_sha256'].sort().join(',')
    && value.kind === 'VERIFIED_OFFLINE_NATIVE_IMPORT'
    && typeof value.imported_at === 'string' && value.imported_at === job.submitted_at
    && typeof value.native_started_at === 'string' && Number.isFinite(Date.parse(value.native_started_at))
    && Date.parse(value.native_started_at) <= Date.parse(value.imported_at)
    && typeof value.native_elapsed_seconds === 'string' && numeric(value.native_elapsed_seconds)
    && Number(value.native_elapsed_seconds) > 0 && Number(value.native_elapsed_seconds) < 7 * 86400
    && typeof value.native_run_id === 'string' && /^qlib-core-[a-f0-9]{32}$/.test(value.native_run_id)
    && typeof value.native_result_file_sha256 === 'string' && hash.test(value.native_result_file_sha256)
    && ['COMPLETE', 'COMPLETE_WITH_REJECTIONS'].includes(String(job.state))
    && record(job.status) && job.status.algorithm_run_id === value.native_run_id
}
export async function checkedGeneralJob(reply: unknown, expected?: string): Promise<GeneralJob> {
  const value = await checked(reply)
  check(value.schema_version === 'qtrade.general-research-job.v1'
    && typeof value.job_id === 'string' && jobId.test(value.job_id)
    && (!expected || value.job_id === expected) && value.run_id === 'general-' + value.job_id
    && states.includes(value.state as GeneralState) && specValid(value.spec, true)
    && value.model_activation === false && value.paper_admission === false
    && typeof value.submitted_at === 'string' && Number.isFinite(Date.parse(value.submitted_at))
    && typeof value.profile_sha256 === 'string' && hash.test(value.profile_sha256)
    && typeof value.catalog_sha256 === 'string' && hash.test(value.catalog_sha256)
    && (value.status === null || record(value.status))
    && validArchiveContext(value.archive_context, String(value.profile_sha256))
    && validImportOrigin(value.origin, value))
  if (value.state === 'FAILED') check(record(value.status) && typeof value.status.error_code === 'string')
  return value as unknown as GeneralJob
}
export async function checkedGeneralJobs(reply: unknown): Promise<GeneralJob[]> {
  const value = await checked(reply)
  check(Array.isArray(value.jobs))
  const result = await Promise.all(value.jobs.map(job => checkedGeneralJob(job)))
  check(new Set(result.map(row => row.job_id)).size === result.length)
  return result
}
export async function checkedGeneralResult(reply: unknown, expected: string): Promise<GeneralResult> {
  const value = await checkedGeneralJob(reply, expected)
  check(['COMPLETE', 'COMPLETE_WITH_REJECTIONS'].includes(value.state) && record(reply)
    && record(reply.result) && ['COMPLETE_RESEARCH_ONLY', 'COMPLETE_WITH_REJECTIONS'].includes(String(reply.result.state)) && typeof reply.result.run_id === 'string'
    && reply.result.run_id === value.status?.algorithm_run_id)
  const result = reply.result
  if (result.execution_engine !== undefined) check(result.execution_engine === 'QLIB_TRAINER_R'
    && result.execution_backend === 'qlib_core' && typeof result.recorder_id === 'string' && jobId.test(result.recorder_id)
    && typeof result.task_sha256 === 'string' && hash.test(result.task_sha256)
    && result.feature_set_id === (value.spec.feature_set_id ?? 'legacy9')
    && typeof result.preparation_sha256 === 'string' && hash.test(result.preparation_sha256)
    && result.research_authority === 'NATIVE_RECORDER_ARTIFACTS')
  check(typeof result.model_ref === 'string' && hash.test(result.model_ref)
    && Number.isSafeInteger(result.prediction_rows) && Number(result.prediction_rows) > 0
    && Array.isArray(result.portfolio_runs) && record(result.diagnostics) && strings(result.limitations))
  const identities = new Set<string>()
  for (const row of result.portfolio_runs) {
    check(record(row) && typeof row.segment === 'string' && value.spec.portfolio_segments.includes(row.segment)
      && typeof row.policy_id === 'string' && value.spec.policy_ids.includes(row.policy_id)
      && ['COMPLETE_RESEARCH_ONLY', 'REJECTED'].includes(String(row.state)))
    if (row.state === 'REJECTED') {
      check(row.metrics === null && row.accepted_nav === null && typeof row.reason === 'string'
        && result.state === 'COMPLETE_WITH_REJECTIONS')
    } else {
      check(Number.isSafeInteger(row.sessions) && Number(row.sessions) > 0
        && record(row.metrics) && row.cash_shares_nav_cost_turnover_reconciled === true)
      check(Object.values(row.metrics).every(metric => metric === null
        || typeof metric === 'number' && Number.isFinite(metric)
        || typeof metric === 'string' && /^-?\d+(\.\d+)?(?:[eE][+-]?\d+)?$/.test(metric) && Number.isFinite(Number(metric))))
    }
    identities.add(row.segment + '/' + row.policy_id)
  }
  check(identities.size === result.portfolio_runs.length
    && identities.size === value.spec.portfolio_segments.length * value.spec.policy_ids.length)
  if (reply.analysis !== undefined) checkedAnalysis(reply.analysis, value, result)
  return reply as unknown as GeneralResult
}
export async function checkedGeneralHealth(reply: unknown, now = Date.now()): Promise<GeneralHealth> {
  const value = await checked(reply)
  check(value.scope === 'ISOLATED_GENERAL_RESEARCH' && typeof value.worker_process_running === 'boolean'
    && typeof value.observed_at === 'string' && value.no_automatic_claim_replay === true
    && value.model_activation === false && value.paper_admission === false)
  const age = now - Date.parse(value.observed_at)
  check(Number.isFinite(age) && age >= -5000 && age < 30_000)
  return value as unknown as GeneralHealth
}
export async function checkedGeneralComparison(reply: unknown): Promise<GeneralComparison> {
  const value = await checked(reply)
  check(value.schema_version === 'qtrade.general-research-comparison.v1'
    && value.ranking === 'NONE' && value.verification_mode === 'SEALED_COMPLETION_PROJECTION'
    && value.model_activation === false && value.paper_admission === false
    && Array.isArray(value.groups) && Array.isArray(value.excluded))
  const seen = new Set<string>()
  const identities = new Set<string>()
  for (const group of value.groups) {
    check(record(group) && typeof group.group_id === 'string' && hash.test(group.group_id)
      && record(group.contract) && group.contract.schema_version === 'qtrade.general-research-comparison-contract.v1'
      && group.contract.observation_class === 'OBSERVED_HISTORY_DEVELOPMENT_VALIDATION'
      && group.group_id === await sha256Hex(canonicalJson(group.contract))
      && !seen.has(group.group_id) && Array.isArray(group.rows) && group.rows.length > 0)
    seen.add(group.group_id)
    for (const row of group.rows) {
      check(record(row) && typeof row.job_id === 'string' && jobId.test(row.job_id)
        && row.run_id === 'general-' + row.job_id && typeof row.algorithm_run_id === 'string'
        && typeof row.model_ref === 'string' && hash.test(row.model_ref)
        && strings(row.factor_ids) && typeof row.model_id === 'string' && typeof row.model_mode === 'string'
        && typeof row.policy_id === 'string' && row.segment === group.contract.evaluation_segment
        && row.rank === null && record(row.metrics)
        && Object.values(row.metrics).every(metric => metric === null || Number.isFinite(Number(metric))
          && (typeof metric === 'number' || typeof metric === 'string' && /^-?\d+(\.\d+)?(?:[eE][+-]?\d+)?$/.test(metric))))
      const key = row.job_id + '/' + row.segment + '/' + row.policy_id
      check(!identities.has(key)); identities.add(key)
    }
  }
  for (const row of value.excluded) check(record(row) && typeof row.job_id === 'string'
    && jobId.test(row.job_id) && typeof row.run_id === 'string' && typeof row.state === 'string'
    && row.metrics === null && row.rank === null && (row.status === null || record(row.status))
    && validArchiveContext(row.archive_context))
  return value as unknown as GeneralComparison
}
export class GeneralRequestError extends Error {
  constructor(readonly status: number, readonly code?: string) {
    super(status === 401 ? '研究登录已失效，请重新登录' : status === 409 ? '目录或任务绑定已变化；请核对同一任务ID'
      : status === 422 ? `选择未通过数据或算法校验${code ? '：' + code : ''}`
        : '通用研究服务不可用；提交状态可能未知，请保留任务ID')
  }
}
export async function generalRequest(path: string, body?: object, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch('/api/research/general' + path, { credentials: 'same-origin', cache: 'no-store', signal,
    ...(body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}) })
  if (!response.ok) {
    let code: string | undefined
    try { const value = await response.json(); if (typeof value.detail?.code === 'string' && /^[A-Z0-9_]+$/.test(value.detail.code)) code = value.detail.code } catch { /* HTTP status is still authoritative. */ }
    throw new GeneralRequestError(response.status, code)
  }
  return response.json()
}
export function defaultGeneralSpec(data: GeneralDataset, catalog: GeneralCatalog): GeneralSpec | null {
  const features = generalFeatureSets(catalog, data)
  const native = catalog.execution_backend === 'qlib_core' || catalog.algorithms.execution_backend === 'qlib_core'
  const feature = (native ? features.find(row => row.id === 'native9') : undefined) ?? features[0]
  if (!data.sessions.length || !feature) return null
  const sessions = data.sessions
  const index = (share: number) => sessions[Math.min(sessions.length - 1, Math.floor(sessions.length * share))]
  const segments = data.default_segments ?? [
    { name: 'train' as const, start: sessions[0], end: index(0.6) },
    { name: 'valid' as const, start: index(0.6 + 1 / sessions.length), end: index(0.8) },
    { name: 'test' as const, start: index(0.8 + 1 / sessions.length), end: sessions.at(-1)! },
  ]
  return { dataset_id: data.id, factor_ids: [...feature.factor_ids], model_id: feature.compatible_model_ids[0],
    ...(catalog.algorithms.feature_sets ? { feature_set_id: feature.id } : {}),
    policy_ids: [catalog.algorithms.policy_ids[0]], segments, portfolio_segments: ['valid', 'test'],
    costs: { buy_cost_bps: '8', sell_cost_bps: '13', min_cost: '5' }, model_mode: 'FIT_NEW', frozen_model_id: null,
    valuation_policy: catalog.algorithms.default_valuation_policy ?? 'STRICT_OBSERVED' }
}
export const generalStateLabels: Record<GeneralState, string> = {
  QUEUED: '已排队', CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED: '已领取执行；进程退出时需人工核对，不自动重跑',
  COMPLETE: '已完成', COMPLETE_WITH_REJECTIONS: '已完成，部分组合失败', FAILED: '执行失败，无有效完成收益',
}
function validArchiveContext(value: unknown, profile?: string): boolean {
  return value === undefined || record(value) && value.read_only === true
    && value.eligible_for_current_worker === false && typeof value.source_profile_sha256 === 'string'
    && hash.test(value.source_profile_sha256) && (!profile || value.source_profile_sha256 === profile)
}
export function generalStateLabel(job: { state: string; archive_context?: GeneralArchiveContext }): string {
  const label = job.state === 'REJECTED' ? '组合被拒绝' : states.includes(job.state as GeneralState) ? generalStateLabels[job.state as GeneralState] : '尚未完成'
  if (!job.archive_context) return label
  if (job.state === 'QUEUED') return '归档只读 · 未执行（当前执行器不领取）'
  if (job.state === 'CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED') return '归档只读 · 已领取待核对'
  return '归档只读 · ' + label
}
