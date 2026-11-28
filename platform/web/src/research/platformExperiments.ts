import { canonicalJson, sha256Hex } from './strategyIdentity'

type Document = Record<string, unknown>
export interface ExperimentRow {
  row_id: string; run_id: string; archive_kind: string; state: string
  strategy_name: string | null; signal_kind: string | null; factor_ref: Document | null
  model_ref: Document | null; common_feature_refs: Document[] | null; range_role: string | null
  prediction_sample_grid_sha256: string | null; performance_rank: number | null
  net_group_id: string | null; ic_group_id: string | null
  metrics: Record<string, string | null> | null; ic: { ic: string | null; rank_ic: string | null } | null
  ic_sample_count: number | null; fees_cny: string | null; executed_sessions: number | null
  failure_reason: string | null; rejected_execution_context: Document | null
  incompatibility_reasons: string[]; limitations: string[]; source: Document
  execution_context_policy?: string; execution_context?: Document
}
export interface ExperimentGroup {
  group_id: string; kind: 'NET_PORTFOLIO' | 'IC_DIAGNOSTIC' | 'INCOMPATIBLE' | 'LEGACY_REFERENCE'
  row_ids: string[]; ranked: boolean; reasons: string[]; contract?: Document; contract_sha256?: string
}
export interface ExperimentArchive { id: string; label: string; available: boolean }
export interface PlatformExperiments {
  schema_version: 'qtrade.research-platform-experiments.v1'; state: 'AVAILABLE' | 'UNAVAILABLE'
  reason: 'NOT_CONFIGURED' | 'INVALID_SOURCE' | null; evidence_sha256: string
  archives?: ExperimentArchive[]; selected_archive_id?: string; index_sha256?: string
  comparison: null | {
    comparison_id: string; comparison_sha256: string; manifest_sha256: string
    created_at: string; source_revision: string; implementation_sources: Record<string, string>
    grouping_policy: string; rows: ExperimentRow[]; groups: ExperimentGroup[]
    compatibility_pairs: Array<{ left_row_id: string; right_row_id: string; net_comparable: boolean
      net_differences: string[]; ic_comparable: boolean; ic_differences: string[] }>
    limitations: string[]
  }
}
const hash = /^[a-f0-9]{64}$/
const decimal = /^-?\d+(\.\d+)?$/
const metrics = ['total_return_net', 'annual_return_net', 'max_drawdown', 'mean_daily_turnover', 'sharpe_net', 'benchmark_return']
function record(value: unknown): value is Document { return value !== null && typeof value === 'object' && !Array.isArray(value) }
function strings(value: unknown): value is string[] { return Array.isArray(value) && value.every(item => typeof item === 'string') }
function number(value: unknown) { return value === null || typeof value === 'string' && value.length <= 200 && decimal.test(value) && Number.isFinite(Number(value)) }
function numbers(value: unknown, keys: string[]) {
  return record(value) && Object.keys(value).length === keys.length && keys.every(key => key in value && number(value[key]))
}

export async function checkedPlatformExperiments(reply: unknown, archiveId?: string): Promise<PlatformExperiments> {
  const fail = () => { throw new Error('实验比较来源、分组或摘要校验失败') }
  if (!record(reply) || reply.schema_version !== 'qtrade.research-platform-experiments.v1'
    || reply.read_only !== true || reply.live_trading_enabled !== false || reply.external_order_transmission !== false
    || reply.point_in_time !== false || reply.realtime_readiness !== false || reply.real_data_paper_readiness !== false
    || reply.promotion !== 'NOT_ELIGIBLE' || reply.model_activation !== false || reply.paper_admission !== false
    || reply.active_model_mutation !== false) return fail()
  const { evidence_sha256, ...body } = reply
  if (typeof evidence_sha256 !== 'string' || !hash.test(evidence_sha256)
    || evidence_sha256 !== await sha256Hex(canonicalJson(body))) return fail()
  const indexed = ['archives', 'selected_archive_id', 'index_sha256'].some(key => key in reply)
  if (indexed) {
    if (!Array.isArray(reply.archives) || reply.archives.length < 1 || reply.archives.length > 16
      || !reply.archives.every(entry => record(entry) && Object.keys(entry).length === 3
        && typeof entry.id === 'string' && /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(entry.id)
        && typeof entry.label === 'string' && entry.label.trim().length > 0 && entry.label.length <= 100
        && [...entry.label].every(character => character.charCodeAt(0) >= 32) && typeof entry.available === 'boolean')
      || new Set(reply.archives.map(entry => entry.id)).size !== reply.archives.length
      || typeof reply.index_sha256 !== 'string' || !hash.test(reply.index_sha256)) return fail()
    const selected = reply.archives.find(entry => entry.id === reply.selected_archive_id)
    if (!selected || selected.available !== (reply.state === 'AVAILABLE')
      || reply.state === 'UNAVAILABLE' && reply.reason !== 'INVALID_SOURCE') return fail()
  }
  if (archiveId !== undefined && (!indexed || reply.selected_archive_id !== archiveId)) return fail()
  if (reply.state === 'UNAVAILABLE') {
    if (reply.comparison !== null || !['NOT_CONFIGURED', 'INVALID_SOURCE'].includes(String(reply.reason))) return fail()
    return reply as unknown as PlatformExperiments
  }
  const value = reply.comparison
  if (reply.state !== 'AVAILABLE' || reply.reason !== null || !record(value)
    || !['comparison_id', 'comparison_sha256', 'manifest_sha256'].every(key => typeof value[key] === 'string' && hash.test(value[key]))
    || typeof value.source_revision !== 'string' || !/^[a-f0-9]{40}$/.test(value.source_revision)
    || typeof value.created_at !== 'string' || typeof value.grouping_policy !== 'string'
    || !record(value.implementation_sources) || !Object.values(value.implementation_sources).every(item => typeof item === 'string' && hash.test(item))
    || !strings(value.limitations) || !Array.isArray(value.rows) || value.rows.length < 1 || value.rows.length > 200
    || !Array.isArray(value.groups) || value.groups.length > 400
    || !Array.isArray(value.compatibility_pairs) || value.compatibility_pairs.length > 19900) return fail()
  const rows = value.rows
  if (!rows.every(row => record(row) && typeof row.row_id === 'string' && typeof row.run_id === 'string'
    && typeof row.archive_kind === 'string' && record(row.source) && row.source.run_id === row.run_id
    && strings(row.incompatibility_reasons) && strings(row.limitations)
    && (row.state === 'FAILED_NO_ACCEPTED_BACKTEST_RESULT'
      ? row.metrics === null && row.ic === null && row.fees_cny === null && row.performance_rank === null && row.net_group_id === null && row.ic_group_id === null
      : ['ACCEPTED_RESEARCH_RESULT', 'LEGACY_REFERENCE'].includes(String(row.state))
        && numbers(row.metrics, metrics) && numbers(row.ic, ['ic', 'rank_ic']) && number(row.fees_cny)))) return fail()
  if (!rows.every(row => row.source.archive_kind !== 'qtrade.signal-portfolio-archive.v2'
    || row.execution_context_policy === 'CPYTHON_STARTUP_HASHSEED_0_NATIVE_QLIB_TIE_V1'
      && record(row.execution_context) && row.execution_context.policy === row.execution_context_policy
      && row.execution_context.schema_version === 'qtrade.research-execution-context.v1'
      && record(row.execution_context.environment) && row.execution_context.environment.PYTHONHASHSEED === '0'
      && row.execution_context.hash_randomization === 0)) return fail()
  const byId = new Map(rows.map(row => [row.row_id, row]))
  if (byId.size !== rows.length) return fail()
  const groups = value.groups
  if (!groups.every(group => record(group) && typeof group.group_id === 'string'
    && ['NET_PORTFOLIO', 'IC_DIAGNOSTIC', 'INCOMPATIBLE', 'LEGACY_REFERENCE'].includes(String(group.kind))
    && strings(group.row_ids) && group.row_ids.length > 0 && new Set(group.row_ids).size === group.row_ids.length
    && group.row_ids.every(id => byId.has(id)) && strings(group.reasons)
    && group.ranked === (group.kind === 'NET_PORTFOLIO')
    && (!['NET_PORTFOLIO', 'IC_DIAGNOSTIC'].includes(String(group.kind)) || record(group.contract)
      && typeof group.contract_sha256 === 'string' && hash.test(group.contract_sha256)))) return fail()
  if (new Set(groups.map(group => group.group_id)).size !== groups.length) return fail()
  for (const row of rows) {
    if (row.state === 'ACCEPTED_RESEARCH_RESULT' && row.net_group_id !== null) {
      const group = groups.find(group => group.kind === 'NET_PORTFOLIO' && group.group_id === row.net_group_id)
      if (!group || !group.row_ids.includes(row.row_id) || row.performance_rank !== group.row_ids.indexOf(row.row_id) + 1) return fail()
    } else if (row.performance_rank !== null) return fail()
    if (row.ic_group_id !== null && !groups.some(group => group.kind === 'IC_DIAGNOSTIC'
      && group.group_id === row.ic_group_id && group.row_ids.includes(row.row_id))) return fail()
  }
  if (!value.compatibility_pairs.every(pair => record(pair) && byId.has(pair.left_row_id) && byId.has(pair.right_row_id)
    && typeof pair.net_comparable === 'boolean' && typeof pair.ic_comparable === 'boolean'
    && strings(pair.net_differences) && strings(pair.ic_differences)
    && pair.net_comparable === (pair.net_differences.length === 0)
    && pair.ic_comparable === (pair.ic_differences.length === 0))) return fail()
  return reply as unknown as PlatformExperiments
}

export function metricText(value: string | null | undefined, percent = false): string {
  if (value === null || value === undefined) return '未提供'
  return percent ? `${(Number(value) * 100).toFixed(2)}%` : Number(value).toFixed(4)
}
export function signalName(row: ExperimentRow): string {
  if (row.signal_kind === 'QLIB_ALPHA158_LGBM' || row.model_ref?.kind === 'QLIB_ALPHA158_LGBM') return 'Alpha158 · LightGBM'
  if (row.signal_kind === 'FACTOR_RIDGE') return 'Ridge 因子模型'
  return row.strategy_name ?? (typeof row.factor_ref?.factor_id === 'string' ? row.factor_ref.factor_id : row.archive_kind)
}

export function constantPredictionWarning(row: ExperimentRow): string | null {
  return row.limitations.includes('NATIVE_TIE_RANKING_NO_CROSS_SECTIONAL_MODEL_ALPHA_CLAIM')
    ? '常数预测；无横截面区分，IC/RankIC未定义；净收益不能视为模型选股能力' : null
}
