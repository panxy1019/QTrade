import { canonicalJson, sha256Hex } from './strategyIdentity'

type Doc = Record<string, unknown>
export const studyMetricNames = ['total_return_net', 'max_drawdown', 'mean_daily_turnover', 'total_fees'] as const
export type StudyMetrics = Record<typeof studyMetricNames[number], string | null>
export interface StudyCostCase {
  case_id: 'zero' | 'baseline' | 'double'; fees: { buy_bps: string; sell_bps: string; min_cost: string }
  state: 'ACCEPTED' | 'FAILED' | 'PENDING'; run_id: string | null; manifest_sha256: string | null
  net_group_id: string | null; metrics: StudyMetrics; executed_sessions: number | null
  failure_reason: string | null; performance_rank: null
}
export interface AlphaStudy {
  recipe_id: 'alpha158-lgbm-close1-cszscore-20261029-v1'; model_id: string
  specification_sha256: string; manifest_sha256: string; train_fit_rows: number | null
  train_prediction_unique: number | null; learned_label_std: string | null
  valid_prediction_unique: number | null; valid_ic: string | null; valid_rank_ic: string | null
  valid_portfolio: StudyMetrics; valid_sessions: number | null
  restore_valid_max_diff: string | null; restore_test_max_diff: string | null
  test_used_for_selection: false; constant_prediction: boolean
}
export interface PredeclaredStudyReport {
  schema_version: 'qtrade.predeclared-study-report.v1'; evidence_sha256: string; collected_at: string
  source: { revision: string; pins: Array<{ role: string; identity: string; sha256: string }> }
  costs: StudyCostCase[]; alpha: AlphaStudy | null; limitations: string[]
}
export interface PredeclaredStudiesView {
  schema_version: 'qtrade.predeclared-studies-view.v1'; evidence_sha256: string; observed_at: string
  state: 'NOT_CONFIGURED' | 'REPORTED' | 'EVIDENCE_UNAVAILABLE'; report: PredeclaredStudyReport | null
}
const authority = { classification: 'PUBLIC_SOURCE_RESEARCH_OBSERVATION_ONLY', point_in_time: false,
  realtime_readiness: false, real_data_paper_readiness: false, external_order_transmission: false,
  live_trading_enabled: false, promotion: 'NOT_ELIGIBLE' }
export const requiredStudyPins: Record<string, string> = {
  lowvol_data_version: 'b82baaac956745f4e02a520a35b2aa277b0037510a4d164d798db803ce77e0d5',
  lowvol_parent_spec: '00f2abc7451de34fcfa7a78b709f08d81f63b8418173e5527175b4000d7ed708',
  lowvol_parent_manifest: '8ef415d89c3ea9549041ab742a8b6179f431194c89bd0f0754957b2ed1b5b6d0',
  lowvol_parent_aggregate: 'd54d1a2f944d98bd70f23f9456d5ad1e946dfcb5d09f0f8c2cdce97815d067d5',
  alpha_baseline_spec: 'b8567b1af0cfbc267ffdaf3d23ee41b18237c104d630e12b293bf70f8496758d',
}
const requiredLimitations = ['OBSERVED_2026_NOT_UNSEEN', 'COST_CASES_SEPARATE_NET_GROUPS_NO_RANKING', 'CONSTANT_PREDICTIONS_NOT_MODEL_ALPHA', 'NO_CANDIDATE_OR_ACCOUNT_AUTHORITY']
const costs = [['zero', '0', '0', '0'], ['baseline', '8', '13', '5'], ['double', '16', '26', '10']]
function fail(): never { throw new Error('预声明研究报告无法核验，结果未知') }
function doc(value: unknown): value is Doc { return !!value && typeof value === 'object' && !Array.isArray(value) }
function keys(value: Doc, expected: string[]) { return Object.keys(value).sort().join() === [...expected].sort().join() }
function hash(value: unknown): value is string { return typeof value === 'string' && /^[a-f0-9]{64}$/.test(value) }
function code(value: unknown, lower = false): value is string { return typeof value === 'string' && (lower ? /^[a-z][a-z0-9_]{0,63}$/ : /^[A-Z][A-Z0-9_]{0,159}$/).test(value) }
function identifier(value: unknown): value is string { return typeof value === 'string' && /^[A-Za-z0-9][A-Za-z0-9_.-]{0,159}$/.test(value) }
function integer(value: unknown): value is number | null { return value === null || Number.isSafeInteger(value) && Number(value) >= 0 && Number(value) <= 10_000_000 }
function number(value: unknown, min = -Infinity, max = Infinity, nullable = true): value is string | null {
  return value === null ? nullable : typeof value === 'string' && value.length <= 200 && /^-?\d+(?:\.\d+)?$/.test(value)
    && Number.isFinite(Number(value)) && Number(value) >= min && Number(value) <= max
}
function stamp(value: unknown): value is string {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/.test(value) || !Number.isFinite(Date.parse(value))) return false
  const day = value.slice(0, 10)
  return Number.isFinite(Date.parse(day + 'T00:00:00Z')) && new Date(day + 'T00:00:00Z').toISOString().slice(0, 10) === day
}
function metrics(value: unknown, accepted: boolean): value is StudyMetrics {
  return doc(value) && keys(value, [...studyMetricNames]) && studyMetricNames.every(key => {
    if (!accepted && value[key] !== null) return false
    return number(value[key], ['total_return_net', 'max_drawdown'].includes(key) ? -1 : 0, key === 'max_drawdown' ? 0 : Infinity, !accepted)
  })
}
async function sealed(value: Doc, schema: string, fields: string[]) {
  if (!keys(value, [...Object.keys(authority), 'schema_version', 'evidence_sha256', ...fields]) || value.schema_version !== schema
    || !Object.entries(authority).every(([key, expected]) => value[key] === expected)) return fail()
  const { evidence_sha256, ...body } = value
  if (!hash(evidence_sha256) || await sha256Hex(canonicalJson(body)) !== evidence_sha256) return fail()
}
export async function checkedPredeclaredReport(reply: unknown, observedAt: number): Promise<PredeclaredStudyReport> {
  if (!doc(reply)) return fail()
  await sealed(reply, 'qtrade.predeclared-study-report.v1', ['collected_at', 'source', 'costs', 'alpha', 'limitations'])
  if (!stamp(reply.collected_at) || Date.parse(reply.collected_at) > observedAt) return fail()
  const source = reply.source
  if (!doc(source) || !keys(source, ['revision', 'pins']) || typeof source.revision !== 'string' || !/^[a-f0-9]{40}$/.test(source.revision)
    || !Array.isArray(source.pins) || source.pins.length < 1 || source.pins.length > 24
    || !source.pins.every(pin => doc(pin) && keys(pin, ['role', 'identity', 'sha256']) && code(pin.role, true) && identifier(pin.identity) && hash(pin.sha256))
    || new Set(source.pins.map(pin => pin.role)).size !== source.pins.length) return fail()
  const pins = source.pins as Array<{ role: string; identity: string; sha256: string }>
  if (!Object.entries(requiredStudyPins).every(([role, hash]) => pins.find(pin => pin.role === role)?.sha256 === hash)) return fail()
  const rows = reply.costs
  if (!Array.isArray(rows) || rows.length !== 3 || !rows.every((row, index) => {
    if (!doc(row) || !keys(row, ['case_id', 'fees', 'state', 'run_id', 'manifest_sha256', 'net_group_id', 'metrics', 'executed_sessions', 'failure_reason', 'performance_rank'])
      || row.case_id !== costs[index][0] || !doc(row.fees) || !keys(row.fees, ['buy_bps', 'sell_bps', 'min_cost'])
      || row.fees.buy_bps !== costs[index][1] || row.fees.sell_bps !== costs[index][2] || row.fees.min_cost !== costs[index][3]
      || !['ACCEPTED', 'FAILED', 'PENDING'].includes(String(row.state)) || row.performance_rank !== null
      || !(row.run_id === null || identifier(row.run_id)) || !(row.manifest_sha256 === null || hash(row.manifest_sha256))
      || !(row.net_group_id === null || identifier(row.net_group_id)) || !integer(row.executed_sessions)
      || !metrics(row.metrics, row.state === 'ACCEPTED')) return false
    return row.state === 'ACCEPTED' ? row.run_id !== null && row.manifest_sha256 !== null && row.net_group_id !== null
      && row.executed_sessions !== null && row.executed_sessions > 0 && row.failure_reason === null
      : row.executed_sessions === null && (row.state === 'FAILED' ? code(row.failure_reason) : row.failure_reason === null)
  })) return fail()
  const groups = rows.filter(row => row.state === 'ACCEPTED').map(row => row.net_group_id), runs = rows.flatMap(row => row.run_id === null ? [] : [row.run_id])
  if (new Set(groups).size !== groups.length || new Set(runs).size !== runs.length) return fail()
  const a = reply.alpha
  if (a !== null) {
    if (!doc(a) || !keys(a, ['recipe_id', 'model_id', 'specification_sha256', 'manifest_sha256', 'train_fit_rows', 'train_prediction_unique', 'learned_label_std', 'valid_prediction_unique', 'valid_ic', 'valid_rank_ic', 'valid_portfolio', 'valid_sessions', 'restore_valid_max_diff', 'restore_test_max_diff', 'test_used_for_selection', 'constant_prediction'])
      || a.recipe_id !== 'alpha158-lgbm-close1-cszscore-20261029-v1' || !identifier(a.model_id) || !hash(a.specification_sha256) || !hash(a.manifest_sha256)
      || a.test_used_for_selection !== false || typeof a.constant_prediction !== 'boolean'
      || !['train_fit_rows', 'train_prediction_unique', 'valid_prediction_unique', 'valid_sessions'].every(key => integer(a[key]))
      || !['learned_label_std', 'restore_valid_max_diff', 'restore_test_max_diff'].every(key => number(a[key], 0))
      || !['valid_ic', 'valid_rank_ic'].every(key => number(a[key], -1, 1))
      || !metrics(a.valid_portfolio, a.valid_sessions !== null && Number(a.valid_sessions) > 0)
      || a.constant_prediction && !(a.train_prediction_unique === 1 && (a.valid_prediction_unique === null || a.valid_prediction_unique === 1) && a.valid_ic === null && a.valid_rank_ic === null)) return fail()
  }
  const limits = reply.limitations
  if (!Array.isArray(limits) || limits.length < 4 || limits.length > 24 || !limits.every(value => code(value))
    || new Set(limits).size !== limits.length || !requiredLimitations.every(limit => limits.includes(limit))) return fail()
  return reply as unknown as PredeclaredStudyReport
}
export async function checkedPredeclaredStudies(reply: unknown, now = Date.now()): Promise<PredeclaredStudiesView> {
  if (!doc(reply) || !stamp(reply.observed_at) || now - Date.parse(reply.observed_at) < -5000 || now - Date.parse(reply.observed_at) >= 30_000) return fail()
  await sealed(reply, 'qtrade.predeclared-studies-view.v1', ['observed_at', 'state', 'report'])
  if (reply.state === 'REPORTED') await checkedPredeclaredReport(reply.report, Date.parse(reply.observed_at))
  else if (!['NOT_CONFIGURED', 'EVIDENCE_UNAVAILABLE'].includes(String(reply.state)) || reply.report !== null) return fail()
  return reply as unknown as PredeclaredStudiesView
}
export async function predeclaredStudies(signal: AbortSignal): Promise<PredeclaredStudiesView> {
  const controller = new AbortController(), cancel = () => controller.abort()
  signal.addEventListener('abort', cancel, { once: true })
  if (signal.aborted) controller.abort()
  let timer: ReturnType<typeof setTimeout> | undefined
  const deadline = new Promise<never>((_, reject) => { timer = setTimeout(() => { controller.abort(); reject(new Error('研究报告读取超时，结果未知')) }, 5000) })
  try {
    return await Promise.race([deadline, (async () => {
      const response = await fetch('/api/research/predeclared-studies', { method: 'GET', cache: 'no-store', credentials: 'same-origin', signal: controller.signal })
      if (response.status === 401 || response.status === 403) throw new Error('请在研究工作台登录后查看预声明结果')
      if (!response.ok || !response.body) return fail()
      const reader = response.body.getReader(), decoder = new TextDecoder('utf-8', { fatal: true })
      let raw = '', bytes = 0
      try {
        while (true) {
          const chunk = await reader.read()
          if (chunk.done) break
          bytes += chunk.value.byteLength
          if (bytes > 262_144) { void reader.cancel(); return fail() }
          raw += decoder.decode(chunk.value, { stream: true })
        }
        raw += decoder.decode()
      } finally { reader.releaseLock() }
      return checkedPredeclaredStudies(JSON.parse(raw))
    })()])
  } finally { clearTimeout(timer); signal.removeEventListener('abort', cancel) }
}
