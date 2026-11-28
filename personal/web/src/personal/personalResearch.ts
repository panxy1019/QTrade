export const REQUEST_TIMEOUT_MESSAGE = '研究请求暂时超时，请稍后刷新或重试'
export const API = '/api/personal-research'
export const TEMPLATE = 'C0_REGULATORY_RIDGE_H5_EXACT_PARENT'
export const states: Record<string, string> = {
  PENDING_VALIDATION: '待校验', VALIDATING: '校验来源', RUNNING: '重放中',
  CANCEL_REQUESTED: '取消中', CANCELLED: '已取消', REJECTED: '未通过校验',
  FAILED: '执行失败，需核对', COMPLETED: '已完成',
}
export type Worker = { state: 'OFFLINE' | 'READY' | 'HALTED' | 'RECONCILIATION_REQUIRED'; ready: boolean; queue_halted: boolean }
export type Job = { job_id: string; task_id: string; state: keyof typeof states; parent_reference_id: string; template_id: string }
export type Point = { session: string; nav_cny: string; cash_cny: string; cash_fraction: string; drawdown: string; holdings_count: number;
  holdings: Record<string, number>; close_prices: Record<string, string>; stop_new: boolean; halted: boolean }
export type Lot = { entry_session: string; exit_session?: string; instrument: string; raw_shares: number; sessions?: number; observed_sessions?: number }
export type Metrics = { total_return: string | number; maximum_drawdown: string | number; final_nav_cny: string | number; total_fees_cny: string | number }
export type Segment = { state: string; reason: string | null; completed_prefix_only: boolean; full_period_metrics: Metrics | null;
  initial_cash_cny: string; points: Point[]; completed_closes: number; mean_cash_fraction: string | null;
  empty_closes: number; filled_orders: number; filled_fees_cny: string; fees_may_include_incomplete_session: boolean;
  first_stop_new_session: string | null; first_stop_new_reason: string | null; last_completed_holdings: Record<string, number>;
  holding_audit: { closed: Lot[]; right_censored: Lot[]; source_sha256: string } | null }
export type Detail = { result_id: string; parent_result_id: string; prediction_sha256: string; model_fit_count: number; parent_model_fit_count: number;
  segments: { valid: Segment; test: Segment }; capital_cny: string; max_positive_positions: number }
export type Catalog = { template_id: string; template_label: string; parent_result_id: string; parent_reference_id: string; worker: Worker }
export type Session = { configured: boolean; authenticated: boolean; user: string | null }
export const dataStatusReasons: Record<string, string> = {
  SOURCE_QUERY_FAILED: '来源查询失败', SOURCE_STALE: '来源尚未同步至应有收盘', UPSTREAM_SERVICE_STOPPED: '上游服务已停止',
  NOT_YET_COLLECTED: '尚未采集', HISTORICAL_PANEL_PENDING: '历史面板等待补齐',
  SOURCE_COVERAGE_INCOMPLETE: '来源覆盖尚未完整', SOURCE_VALIDATION_FAILED: '来源或回执校验未通过',
}
export const dataKindLabels: Record<string, string> = {
  QUOTE_SNAPSHOT: '收盘快照', RAW_DAILY: '原始日线', HFQ_DAILY: '后复权日线',
  ADJUSTMENT_FACTOR: '复权因子', STOCK_STATUS: '股票状态', CALENDAR: '交易日历',
}
export const dataScopeLabels: Record<string, string> = {
  'personal-mainboard-accepted-universe': '冻结主板池当日有效成员', 'personal-mainboard-current-snapshot': '当前主板快照样本',
}
export type DataFreshness = 'FRESH' | 'STALE' | 'UNKNOWN'
export type DataCoverageState = 'COMPLETE' | 'PARTIAL' | 'UNAVAILABLE'
export type DataCoverage = { unit: 'INSTRUMENTS' | 'INSTRUMENT_SESSIONS' | 'SESSIONS'; expected: number; covered: number; missing: number; failed: number }
export type DataSourceStatus = { source_id: string; data_kind: string; scope: string; latest_available_session: string | null;
  latest_complete_session: string | null; coverage: DataCoverage; coverage_state: DataCoverageState; freshness: DataFreshness; reason_codes: string[] }
export type DataStatus = { receipt_state: 'MISSING' | 'INVALID' | 'VERIFIED'; receipt_sha256: string | null;
  requested_target_session: string | null; observed_at: string | null; checked_at: string; observation_age_seconds: number | null;
  expected_target_session: string | null; expected_status: 'VERIFIED' | 'UNKNOWN'; calendar_sha256: string | null;
  coverage_state: DataCoverageState | 'UNKNOWN'; freshness: DataFreshness; sources: DataSourceStatus[]; reason_codes: string[] }
export type JobView = { job: Job; detail: Detail | null; submitted_at: string; terminal_reason: string | null; worker: Worker }
export type Comparison = { state: string; parent_result_id: string; replay_result_id: string; prediction_sha256: string;
  parent_prediction_bytes_equal: boolean; execution_windows_and_economics_equal: boolean;
  segments: Record<'valid' | 'test', { parent_metrics: Metrics | null; replay_metrics: Metrics | null; full_metric_comparison_available: boolean }> }

function check(value: unknown, message: string): asserts value { if (!value) throw new Error(message) }
function record(value: unknown): value is Record<string, any> { return value !== null && typeof value === 'object' && !Array.isArray(value) }
function finite(value: unknown): boolean { return (typeof value === 'number' || typeof value === 'string' && value.trim().length > 0) && Number.isFinite(Number(value)) }
function authority(value: unknown): asserts value is Record<string, any> {
  check(record(value) && value.diagnostic_only === true && value.personal_economic_admission === false
    && value.paper_admission === false && value.live_trading_enabled === false && value.external_order_transmission === false,
  '研究响应的权限边界未通过校验')
}
export function checkedWorker(value: unknown): Worker {
  check(record(value) && ['OFFLINE', 'READY', 'HALTED', 'RECONCILIATION_REQUIRED'].includes(value.state)
    && typeof value.ready === 'boolean' && typeof value.queue_halted === 'boolean'
    && value.ready === (value.state === 'READY') && value.queue_halted === (value.state === 'HALTED'), '研究进程状态无效')
  return value as Worker
}
export function checkedCatalog(value: unknown): Catalog {
  authority(value)
  check(value.schema_version === 'qtrade.personal-regulatory-catalog.v1' && value.capital_cny === '30000'
    && value.max_positive_positions === 5 && value.universe === 'SH_SZ_MAINBOARD_ONLY' && value.template_id === TEMPLATE
    && Array.isArray(value.frozen_models) && value.frozen_models.length === 0
    && Array.isArray(value.archive_contexts) && value.archive_contexts.length === 0
    && value.theme_branches_enabled === false && value.all_2026_observed === true
    && value.fee_status === 'RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL' && value.risk_status === 'RESEARCH_SCENARIO_NOT_USER_APPROVED',
  '当前入口不支持此研究合同')
  checkedWorker(value.worker)
  return value as unknown as Catalog
}
export function checkedSession(value: unknown): Session {
  authority(value)
  check(typeof value.configured === 'boolean' && typeof value.authenticated === 'boolean'
    && (value.user === null || typeof value.user === 'string') && value.scope === 'PERSONAL_OBSERVED_HISTORY_DIAGNOSTIC',
  '个人会话响应无效')
  return value as unknown as Session
}
function sessionDate(value: unknown): value is string {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false
  const parsed = Date.parse(value + 'T00:00:00Z')
  return Number.isFinite(parsed) && new Date(parsed).toISOString().slice(0, 10) === value
}
function clock(value: unknown): value is string {
  return typeof value === 'string' && value.length <= 40 && /T.*(?:Z|[+-]\d{2}:\d{2})$/.test(value) && Number.isFinite(Date.parse(value))
}
function checkedReasons(value: unknown): asserts value is string[] {
  check(Array.isArray(value) && value.length <= Object.keys(dataStatusReasons).length
    && value.every(reason => typeof reason === 'string' && Object.hasOwn(dataStatusReasons, reason))
    && new Set(value).size === value.length, '数据同步原因无效')
}
export function checkedDataStatus(value: unknown): DataStatus {
  authority(value)
  check(value.schema_version === 'qtrade.personal-data-status-response.v1' && ['MISSING', 'INVALID', 'VERIFIED'].includes(value.receipt_state)
    && ['FRESH', 'STALE', 'UNKNOWN'].includes(value.freshness) && ['COMPLETE', 'PARTIAL', 'UNAVAILABLE', 'UNKNOWN'].includes(value.coverage_state)
    && clock(value.checked_at) && Array.isArray(value.sources) && value.sources.length <= 8, '数据同步响应无效')
  checkedReasons(value.reason_codes)
  check(['VERIFIED', 'UNKNOWN'].includes(value.expected_status)
    && (value.expected_status === 'VERIFIED' ? sessionDate(value.expected_target_session) && /^[a-f0-9]{64}$/.test(value.calendar_sha256)
      : value.expected_target_session === null && value.calendar_sha256 === null), '应有收盘日未通过校验')
  if (value.receipt_state !== 'VERIFIED') {
    check(value.receipt_sha256 === null && value.requested_target_session === null && value.observed_at === null
      && value.observation_age_seconds === null && value.sources.length === 0 && value.coverage_state === 'UNKNOWN'
      && value.freshness === 'UNKNOWN', '缺失同步回执不能声明已同步')
    return value as unknown as DataStatus
  }
  check(/^[a-f0-9]{64}$/.test(value.receipt_sha256) && sessionDate(value.requested_target_session) && clock(value.observed_at)
    && Number.isSafeInteger(value.observation_age_seconds) && value.observation_age_seconds >= 0
    && Date.parse(value.observed_at) <= Date.parse(value.checked_at) + 60000 && value.sources.length > 0
    && new Set(value.sources.map((source: any) => source.source_id)).size === value.sources.length, '同步回执身份或时间无效')
  const age = Math.max(0, Math.floor((Date.parse(value.checked_at) - Date.parse(value.observed_at)) / 1000))
  check(Math.abs(age - value.observation_age_seconds) <= 1, '同步回执观察时间不一致')
  const observedDay = new Date(Date.parse(value.observed_at) + 8 * 3600000).toISOString().slice(0, 10)
  for (const source of value.sources) {
    check(record(source) && /^[a-z][a-z0-9-]{0,63}$/.test(source.source_id) && Object.hasOwn(dataKindLabels, source.data_kind)
      && Object.hasOwn(dataScopeLabels, source.scope) && record(source.coverage), '数据来源无效')
    for (const session of [source.latest_available_session, source.latest_complete_session]) {
      check(session === null || sessionDate(session) && session <= value.requested_target_session && session <= observedDay,
        '来源日期超出本轮请求或观察时间')
    }
    check(source.latest_complete_session === null || source.latest_available_session !== null
      && source.latest_complete_session <= source.latest_available_session, '完整覆盖日期无效')
    if (value.expected_status === 'VERIFIED') {
      check(source.latest_complete_session === null || source.latest_complete_session <= value.expected_target_session,
        '完整覆盖日期超出当前收盘边界')
      if (['RAW_DAILY', 'HFQ_DAILY', 'ADJUSTMENT_FACTOR', 'STOCK_STATUS'].includes(source.data_kind)) {
        check(source.latest_available_session === null || source.latest_available_session <= value.expected_target_session,
          '日线日期超出当前收盘边界')
      }
    }
    const coverage = source.coverage
    check(['INSTRUMENTS', 'INSTRUMENT_SESSIONS', 'SESSIONS'].includes(coverage.unit)
      && ['expected', 'covered', 'missing', 'failed'].every(key => Number.isSafeInteger(coverage[key]) && coverage[key] >= 0 && coverage[key] <= 1e9)
      && coverage.expected > 0 && coverage.covered + coverage.missing + coverage.failed === coverage.expected
      && (coverage.covered === 0 || source.latest_available_session !== null), '数据覆盖数量无效')
    checkedReasons(source.reason_codes)
    const coverageState = coverage.covered === 0 ? 'UNAVAILABLE'
      : coverage.covered === coverage.expected && source.latest_complete_session === value.requested_target_session ? 'COMPLETE' : 'PARTIAL'
    check(source.coverage_state === coverageState && ['FRESH', 'STALE', 'UNKNOWN'].includes(source.freshness), '部分覆盖不能声明完整')
    const freshness = value.expected_status === 'UNKNOWN' ? 'UNKNOWN' : coverageState === 'COMPLETE'
      && source.latest_complete_session >= value.expected_target_session && source.reason_codes.length === 0 ? 'FRESH' : 'STALE'
    check(source.freshness === freshness, '过期来源不能声明已同步')
  }
  const sources = value.sources as DataSourceStatus[]
  const coverageState = sources.every(source => source.coverage_state === 'COMPLETE') ? 'COMPLETE'
    : sources.some(source => source.coverage.covered > 0) ? 'PARTIAL' : 'UNAVAILABLE'
  const freshness = value.expected_status === 'UNKNOWN' ? 'UNKNOWN' : sources.every(source => source.freshness === 'FRESH') ? 'FRESH' : 'STALE'
  check(value.coverage_state === coverageState && value.freshness === freshness, '数据同步汇总与来源不一致')
  return value as unknown as DataStatus
}
export function dataObservationAge(seconds: number | null): string {
  if (seconds === null) return '待核对'
  if (seconds < 60) return '1分钟内'
  if (seconds < 3600) return Math.floor(seconds / 60) + '分钟'
  if (seconds < 86400) return Math.floor(seconds / 3600) + '小时'
  return Math.floor(seconds / 86400) + '天' + Math.floor(seconds % 86400 / 3600) + '小时'
}
export function checkedJob(value: unknown): Job {
  authority(value)
  check(/^[a-f0-9]{32}$/.test(value.job_id) && /^[a-f0-9]{64}$/.test(value.task_id)
    && value.state in states && value.template_id === TEMPLATE && /^[a-f0-9]{64}$/.test(value.parent_reference_id), '研究任务身份无效')
  return value as unknown as Job
}
function checkedMetrics(value: unknown): asserts value is Metrics {
  check(record(value) && ['total_return', 'maximum_drawdown', 'final_nav_cny', 'total_fees_cny'].every(key => finite(value[key]))
    && Number(value.final_nav_cny) > 0 && Number(value.total_fees_cny) >= 0 && Number(value.maximum_drawdown) >= 0
    && Number(value.maximum_drawdown) <= 1, '完整区间指标无效')
}
export function checkedDetail(value: unknown): Detail {
  authority(value)
  check(value.schema_version === 'qtrade.personal-regulatory-diagnostic-view.v1' && value.capital_cny === '30000'
    && value.max_positive_positions === 5 && value.model_fit_count === 0 && value.parent_model_fit_count === 1
    && /^[a-f0-9]{64}$/.test(value.result_id) && /^[a-f0-9]{64}$/.test(value.prediction_sha256)
    && record(value.segments) && Object.keys(value.segments).sort().join(',') === 'test,valid', '个人结果合同无效')
  for (const segment of Object.values(value.segments) as any[]) {
    check(record(segment) && typeof segment.completed_prefix_only === 'boolean' && Array.isArray(segment.points)
      && segment.completed_closes === segment.points.length && segment.initial_cash_cny === '30000', '研究结果会话不完整')
    let previous = ''
    for (const point of segment.points as any[]) {
      check(record(point) && /^\d{4}-\d{2}-\d{2}$/.test(point.session) && point.session > previous
        && ['nav_cny', 'cash_cny', 'cash_fraction', 'drawdown'].every(key => finite(point[key]))
        && Number(point.nav_cny) > 0 && Number(point.cash_cny) >= 0 && Number(point.cash_fraction) >= 0 && Number(point.cash_fraction) <= 1.00000001
        && Number(point.drawdown) >= 0 && Number(point.drawdown) <= 1 && Number.isInteger(point.holdings_count)
        && point.holdings_count >= 0 && point.holdings_count <= 5 && typeof point.stop_new === 'boolean' && typeof point.halted === 'boolean', '净值或持仓数据未通过校验')
      check(record(point.holdings) && record(point.close_prices) && Object.keys(point.holdings).length === point.holdings_count
        && Object.keys(point.holdings).every(code => /^(?:SH60[0135]|SZ00[0123])\d{3}$/.test(code)
          && Number.isInteger(point.holdings[code]) && point.holdings[code] > 0 && finite(point.close_prices[code]) && Number(point.close_prices[code]) > 0), '持仓或估值口径无效')
      previous = point.session
    }
    if (segment.full_period_metrics === null) check(segment.completed_prefix_only, '缺失完整指标不能标为完整结果')
    else {
      check(!segment.completed_prefix_only && segment.points.length > 0, '不完整前缀不能显示完整收益')
      checkedMetrics(segment.full_period_metrics)
      const final = Number(segment.points.at(-1).nav_cny)
      check(Math.abs(final - Number(segment.full_period_metrics.final_nav_cny)) < .0001
        && Math.abs(final / 30000 - 1 - Number(segment.full_period_metrics.total_return)) < 1e-9, '净值和收益口径不一致')
    }
    const ledger = segment.holding_audit
    if (ledger !== null) {
      check(record(ledger) && /^[a-f0-9]{64}$/.test(ledger.source_sha256) && Array.isArray(ledger.closed)
        && Array.isArray(ledger.right_censored), '持仓账龄来源无效')
      for (const [lots, closed] of [[ledger.closed, true], [ledger.right_censored, false]] as const) {
        for (const lot of lots) check(record(lot) && /^(?:SH60[0135]|SZ00[0123])\d{3}$/.test(lot.instrument)
          && /^\d{4}-\d{2}-\d{2}$/.test(lot.entry_session) && Number.isInteger(lot.raw_shares) && lot.raw_shares > 0
          && (closed ? /^\d{4}-\d{2}-\d{2}$/.test(lot.exit_session) && lot.exit_session > lot.entry_session
            && Number.isInteger(lot.sessions) && lot.sessions >= 1 : !lot.exit_session
            && Number.isInteger(lot.observed_sessions) && lot.observed_sessions >= 0), '持仓账龄记录无效')
      }
    }
  }
  return value as unknown as Detail
}
export function holdingsAt(segment: Segment, session: string) {
  const point = segment.points.find(row => row.session === session)
  if (!point) return []
  const offsets = new Map(segment.points.map((row, i) => [row.session, i]))
  const lots = segment.holding_audit ? [...segment.holding_audit.closed, ...segment.holding_audit.right_censored] : []
  return Object.entries(point.holdings).map(([instrument, raw_shares]) => {
    const held = lots.filter(lot => lot.instrument === instrument && lot.entry_session <= session && (!lot.exit_session || lot.exit_session > session))
    const matched = held.reduce((sum, lot) => sum + lot.raw_shares, 0) === raw_shares
    const ages = held.map(lot => offsets.has(lot.entry_session) ? offsets.get(session)! - offsets.get(lot.entry_session)! : null)
    const known = matched && ages.length > 0 && ages.every(age => age !== null)
    return { instrument, raw_shares, valuation_price: point.close_prices[instrument],
      age: known ? `${Math.min(...ages as number[])}—${Math.max(...ages as number[])}` : '待核对' }
  })
}
export function checkedJobView(value: unknown): JobView {
  authority(value)
  check(value.schema_version === 'qtrade.personal-regulatory-job.v1', '研究详情响应无效')
  checkedJob({ ...value.job, external_order_transmission: value.external_order_transmission })
  checkedWorker(value.worker)
  if (value.detail !== null) { check(value.job.state === 'COMPLETED', '未完成任务不能发布结果'); checkedDetail(value.detail) }
  return value as unknown as JobView
}
export function checkedComparison(value: unknown): Comparison {
  authority(value)
  check(value.schema_version === 'qtrade.personal-regulatory-exact-parent-comparison.v1'
    && value.state === 'EXACT_PARENT_REPLAY_DESCRIPTIVE_NOT_ALPHA' && value.parent_prediction_bytes_equal === true
    && value.execution_windows_and_economics_equal === true && record(value.segments), '父研究合同不兼容')
  for (const name of ['valid', 'test']) {
    const segment = value.segments[name]
    check(record(segment) && typeof segment.full_metric_comparison_available === 'boolean', '比较窗口无效')
    if (segment.full_metric_comparison_available) {
      checkedMetrics(segment.parent_metrics); checkedMetrics(segment.replay_metrics)
      check(Object.keys(segment.parent_metrics).every(key => Number(segment.parent_metrics[key]) === Number(segment.replay_metrics[key])), '重放与父结果指标不一致')
    } else check(segment.parent_metrics === null && segment.replay_metrics === null, '缺失指标不能补零比较')
  }
  return value as unknown as Comparison
}
export async function jsonRequest(path: string, method = 'GET', body?: unknown): Promise<unknown> {
  const controller = new AbortController(); const timer = setTimeout(() => controller.abort(), 15000)
  try {
    const response = await fetch(API + path, { method, credentials: 'same-origin', cache: 'no-store', signal: controller.signal,
      ...(body === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) })
    const value = await response.json()
    if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : '研究请求未完成')
    return value
  } catch (error) {
    if (controller.signal.aborted) { const timeout = new Error(REQUEST_TIMEOUT_MESSAGE); timeout.name = 'TimeoutError'; throw timeout }
    throw error
  } finally { clearTimeout(timer) }
}
export async function downloadArtifact(job: string, name: string): Promise<void> {
  const response = await fetch(API + '/jobs/' + job + '/artifacts/' + name, { credentials: 'same-origin', cache: 'no-store' })
  if (!response.ok) throw new Error('下载未通过任务或证据校验')
  const expected = response.headers.get('X-Artifact-SHA256'); check(expected && /^[a-f0-9]{64}$/.test(expected), '缺少下载校验值')
  const raw = await response.arrayBuffer()
  const actual = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', raw))).map(byte => byte.toString(16).padStart(2, '0')).join('')
  check(actual === expected, '下载文件哈希不一致')
  const url = URL.createObjectURL(new Blob([raw])); const link = document.createElement('a')
  link.href = url; link.download = 'personal-30k-' + name.replaceAll('/', '-'); link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000)
}
