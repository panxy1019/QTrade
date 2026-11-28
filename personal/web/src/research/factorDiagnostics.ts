import { canonicalJson, sha256Hex } from './strategyIdentity'

type Doc = Record<string, unknown>
export interface DiagnosticSeries { valid_days: number; mean: string | null; sample_std_ddof1: string | null; ir: string | null; ir_reason: string | null; positive_fraction: string | null }
export interface DiagnosticSummary { requested_days: number; ic: DiagnosticSeries; rank_ic: DiagnosticSeries; mean_group_spread: string | null; mean_top_group_turnover: string | null; valid_pairs: number; candidate_pairs: number }
export interface DiagnosticGroup { segment: string; group: number; valid_days: number; sample_count: number; mean_daily_label: string | null; median_sample_label: string | null; p05_sample_label: string | null; p95_sample_label: string | null; max_abs_sample: null | { session: string; instrument: string; raw_label: string } }
export interface FactorDiagnosticsReport {
  schema_version: 'qtrade.lowvol-diagnostics-report.v1'
  source: { specification_sha256: string; manifest_file_sha256: string; aggregate_file_sha256: string; extraction_file_sha256: string; verification: 'PINNED_PRIOR_EXTRACTION' | 'OFFLINE_FULL_ARCHIVE_VERIFIED' }
  data_version_id: string; instrument_count: 795; session_count: 678; factor_alias: 'lowvol20'
  global_summary: DiagnosticSummary
  segments: Array<{ name: string; start: string; end: string; summary: DiagnosticSummary }>
  stability_blocks: Array<DiagnosticSummary & { start: string; end: string }>
  correlations: Array<{ other_factor_alias: string; pearson: DiagnosticSeries; spearman: DiagnosticSeries }>
  groups: DiagnosticGroup[] | null; limitations: string[]
}
export interface FactorDiagnosticsView { observed_at: string; state: 'NOT_CONFIGURED' | 'EVIDENCE_UNAVAILABLE' | 'REPORTED'; report: FactorDiagnosticsReport | null }
const authority = { classification: 'PUBLIC_SOURCE_RESEARCH_OBSERVATION_ONLY', point_in_time: false, realtime_readiness: false,
  real_data_paper_readiness: false, external_order_transmission: false, live_trading_enabled: false, promotion: 'NOT_ELIGIBLE' }
const limitations = ['POSTHOC_COMPLETE795_SURVIVORSHIP_AND_FUTURE_AVAILABILITY_BIAS', 'OBSERVED_HISTORICAL_TEST_NOT_UNSEEN',
  'CLOSE_LABEL_GROUP_SPREAD_IS_NOT_EXECUTABLE_NET_RETURN', 'FIXED_BLOCKS_FROM_ALL678_START_NOT_ALIGNED_TO_SPLITS_OR_MARKET_REGIMES',
  'REPORT_PIN_CHECK_IS_NOT_NEW_FULL_ARCHIVE_OR_PIT_CERTIFICATION']
const splits = [['train', '2024-01-02', '2024-12-31', 242], ['valid', '2025-01-02', '2025-12-31', 243], ['test', '2026-01-05', '2026-10-23', 193]] as const
const summaryFields = ['requested_days', 'ic', 'rank_ic', 'mean_group_spread', 'mean_top_group_turnover', 'valid_pairs', 'candidate_pairs']
function fail(): never { throw new Error('原档案诊断无法核验，指标未知') }
function doc(value: unknown): value is Doc { return !!value && typeof value === 'object' && !Array.isArray(value) }
function keys(value: Doc, fields: string[]) { return Object.keys(value).sort().join() === [...fields].sort().join() }
function hash(value: unknown): value is string { return typeof value === 'string' && /^[a-f0-9]{64}$/.test(value) }
function integer(value: unknown, maximum: number): value is number { return Number.isSafeInteger(value) && Number(value) >= 0 && Number(value) <= maximum }
function numeric(value: unknown, lower = -Infinity, upper = Infinity): value is string { return typeof value === 'string' && value.length <= 100 && /^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(value) && Number.isFinite(Number(value)) && Number(value) >= lower && Number(value) <= upper }
function optional(value: unknown, lower = -Infinity, upper = Infinity) { return value === null || numeric(value, lower, upper) }
function day(value: unknown): value is string { return typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value) && Number.isFinite(Date.parse(value + 'T00:00:00Z')) && new Date(value + 'T00:00:00Z').toISOString().slice(0, 10) === value }
function series(value: unknown, days: number): value is DiagnosticSeries {
  return doc(value) && keys(value, ['valid_days', 'mean', 'sample_std_ddof1', 'ir', 'ir_reason', 'positive_fraction'])
    && integer(value.valid_days, days) && optional(value.mean, -1, 1) && optional(value.sample_std_ddof1, 0)
    && optional(value.ir) && optional(value.positive_fraction, 0, 1)
    && [null, 'INSUFFICIENT_DAYS', 'ZERO_SAMPLE_STANDARD_DEVIATION'].includes(value.ir_reason as null)
    && (value.mean === null) === (value.valid_days === 0) && (value.ir === null) === (value.ir_reason !== null)
}
function summary(value: unknown, days: number, block = false): value is DiagnosticSummary {
  return doc(value) && keys(value, [...summaryFields, ...(block ? ['start', 'end'] : [])])
    && value.requested_days === days && integer(value.candidate_pairs, days * 795) && integer(value.valid_pairs, value.candidate_pairs)
    && series(value.ic, days) && series(value.rank_ic, days) && optional(value.mean_group_spread) && optional(value.mean_top_group_turnover, 0, 1)
}
function report(value: unknown): value is FactorDiagnosticsReport {
  if (!doc(value) || !keys(value, ['schema_version', 'source', 'data_version_id', 'instrument_count', 'session_count', 'factor_alias', 'global_summary', 'segments', 'stability_blocks', 'correlations', 'groups', 'limitations'])
    || value.schema_version !== 'qtrade.lowvol-diagnostics-report.v1' || value.factor_alias !== 'lowvol20' || value.instrument_count !== 795 || value.session_count !== 678
    || !hash(value.data_version_id) || !doc(value.source) || !keys(value.source, ['specification_sha256', 'manifest_file_sha256', 'aggregate_file_sha256', 'extraction_file_sha256', 'verification'])
    || !['specification_sha256', 'manifest_file_sha256', 'aggregate_file_sha256', 'extraction_file_sha256'].every(field => hash((value.source as Doc)[field]))
    || !['PINNED_PRIOR_EXTRACTION', 'OFFLINE_FULL_ARCHIVE_VERIFIED'].includes(String(value.source.verification))
    || JSON.stringify(value.limitations) !== JSON.stringify(limitations) || !summary(value.global_summary, 678)) return false
  if (!Array.isArray(value.segments) || value.segments.length !== 3 || !value.segments.every((row, i) => doc(row) && keys(row, ['name', 'start', 'end', 'summary'])
    && row.name === splits[i][0] && row.start === splits[i][1] && row.end === splits[i][2] && summary(row.summary, splits[i][3]))) return false
  if (!Array.isArray(value.stability_blocks) || value.stability_blocks.length !== 68 || !value.stability_blocks.every((row, i, rows) => doc(row)
    && day(row.start) && day(row.end) && row.start <= row.end && (i === 0 || rows[i - 1].end < row.start) && summary(row, i === 67 ? 8 : 10, true))
    || value.stability_blocks[0].start !== '2024-01-02' || value.stability_blocks[67].end !== '2026-10-23') return false
  if (!Array.isArray(value.correlations) || value.correlations.length !== 3 || !value.correlations.every((row, i) => doc(row) && keys(row, ['other_factor_alias', 'pearson', 'spearman'])
    && row.other_factor_alias === ['momentum20', 'reversal5', 'multifactor_equal_rank'][i] && series(row.pearson, 678) && series(row.spearman, 678))) return false
  if (value.groups === null) return value.source.verification === 'PINNED_PRIOR_EXTRACTION'
  if (!(value.source.verification === 'OFFLINE_FULL_ARCHIVE_VERIFIED' && Array.isArray(value.groups) && value.groups.length === 15 && value.groups.every((row, i) => {
    const split = splits[Math.floor(i / 5)]
    if (!doc(row) || !keys(row, ['segment', 'group', 'valid_days', 'sample_count', 'mean_daily_label', 'median_sample_label', 'p05_sample_label', 'p95_sample_label', 'max_abs_sample'])
      || row.segment !== split[0] || row.group !== i % 5 + 1 || !integer(row.valid_days, split[3]) || !integer(row.sample_count, row.valid_days * 795)
      || (row.sample_count === 0) !== (row.valid_days === 0) || !['mean_daily_label', 'median_sample_label', 'p05_sample_label', 'p95_sample_label'].every(field => optional(row[field]) && (row[field] === null) === (row.sample_count === 0))) return false
    const sample = row.max_abs_sample
    return row.sample_count === 0 ? sample === null : doc(sample) && keys(sample, ['session', 'instrument', 'raw_label']) && day(sample.session)
      && sample.session >= split[1] && sample.session <= split[2] && typeof sample.instrument === 'string' && /^(SH|SZ)\d{6}$/.test(sample.instrument) && numeric(sample.raw_label)
      && Number(row.p05_sample_label) <= Number(row.median_sample_label) && Number(row.median_sample_label) <= Number(row.p95_sample_label)
  }))) return false
  return value.segments.every((segment, i) => {
    const rows = (value.groups as Array<Record<string, unknown>>).slice(i * 5, i * 5 + 5)
    return rows.reduce((sum, row) => sum + Number(row.sample_count), 0) === segment.summary.valid_pairs && new Set(rows.map(row => row.valid_days)).size === 1
  })
}
export async function checkedFactorDiagnostics(value: unknown, now = Date.now()): Promise<FactorDiagnosticsView> {
  if (!doc(value) || !keys(value, [...Object.keys(authority), 'schema_version', 'evidence_sha256', 'observed_at', 'state', 'report', 'full_archive_reverified_in_this_read', 'portfolio_execution_turnover', 'portfolio_execution_turnover_reason'])
    || value.schema_version !== 'qtrade.factor-diagnostics-view.v1' || !Object.entries(authority).every(([key, expected]) => value[key] === expected)
    || !hash(value.evidence_sha256) || typeof value.observed_at !== 'string' || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/.test(value.observed_at)
    || !day(value.observed_at.slice(0, 10)) || !Number.isFinite(Date.parse(value.observed_at)) || now - Date.parse(value.observed_at) < -5000 || now - Date.parse(value.observed_at) >= 30_000
    || value.full_archive_reverified_in_this_read !== false || value.portfolio_execution_turnover !== null || value.portfolio_execution_turnover_reason !== 'NO_PINNED_PORTFOLIO_REPORT') return fail()
  const { evidence_sha256, ...body } = value
  if (await sha256Hex(canonicalJson(body)) !== evidence_sha256) return fail()
  if (value.state === 'REPORTED') { if (!report(value.report)) return fail() }
  else if (!['NOT_CONFIGURED', 'EVIDENCE_UNAVAILABLE'].includes(String(value.state)) || value.report !== null) return fail()
  return { observed_at: value.observed_at, state: value.state as FactorDiagnosticsView['state'], report: value.report as FactorDiagnosticsReport | null }
}
export async function factorDiagnostics(signal: AbortSignal): Promise<FactorDiagnosticsView> {
  const controller = new AbortController(), cancel = () => controller.abort()
  signal.addEventListener('abort', cancel, { once: true }); if (signal.aborted) controller.abort()
  let timer: ReturnType<typeof setTimeout> | undefined
  const deadline = new Promise<never>((_, reject) => { timer = setTimeout(() => { controller.abort(); reject(new Error('原档案诊断读取超时，指标未知')) }, 5000) })
  try {
    return await Promise.race([deadline, (async () => {
      const response = await fetch('/api/research/factor-diagnostics', { method: 'GET', cache: 'no-store', credentials: 'same-origin', signal: controller.signal })
      if (!response.ok || !response.body) return fail()
      const reader = response.body.getReader(), decoder = new TextDecoder('utf-8', { fatal: true })
      let raw = '', bytes = 0
      try { while (true) { const chunk = await reader.read(); if (chunk.done) break; bytes += chunk.value.byteLength
        if (bytes > 270_336) { void reader.cancel(); return fail() } raw += decoder.decode(chunk.value, { stream: true })
      } raw += decoder.decode() } finally { reader.releaseLock() }
      return checkedFactorDiagnostics(JSON.parse(raw))
    })()])
  } finally { clearTimeout(timer); signal.removeEventListener('abort', cancel) }
}
