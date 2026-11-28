import { checkedPaperAccount } from './paperAccounts'
import type { PaperAccountView } from './paperAccounts'
import { canonicalJson, sha256Hex } from './strategyIdentity'

type Doc = Record<string, unknown>
export const feedbackDimensions = ['UNIVERSE', 'RESEARCH_DATA_VERSION', 'EXECUTION_DATES', 'REFERENCE_TEST_SEGMENT', 'SIGNAL_TIMING', 'PRICE_AND_EXECUTION', 'FEES', 'PORTFOLIO', 'INITIAL_CASH', 'CONSTRAINTS'] as const
export interface ContractRow { dimension: typeof feedbackDimensions[number]; backtest: string | null; forward: string | null; comparison: 'SAME' | 'DIFFERENT' | 'UNKNOWN' }
export interface ForwardPerformance {
  first_session: string; last_session: string; net_asset_value: string; cumulative_return: string
  max_drawdown: string; sum_daily_turnover: string; total_fees: string; order_count: number
  fill_count: number; rejected_order_count: number; blocked_count: number; missing_price_count: number
}
export interface ForwardSession {
  session: string; observed_at: string; target_id: string; data_version_id: string; report_sha256: string
  net_asset_value: string; forward_return: string; turnover: string; fees: string
  order_count: number; fill_count: number; blocked_count: number; rejected_order_count: number; missing_price_count: number
}
export interface PaperFeedback {
  schema_version: 'qtrade.paper-account-feedback.v1'; evidence_sha256: string; observed_at: string
  account_view: PaperAccountView; state: 'EVIDENCE_UNAVAILABLE' | 'NO_COMPLETED_SESSIONS' | 'REPORTED'
  contract_comparison: null | { source: { kind: 'EMBEDDED_SIGNED_PORTFOLIO_CONTRACT' | 'EMBEDDED_SIGNED_REFERENCE_DEFINITION'
    reference_id: string; contract_sha256: string; physical_contract_sha256: string | null }
    rows: ContractRow[]; performance_ranking_allowed: false; arithmetic_gap_is_alpha: false }
  completed_sessions: number | null; performance: ForwardPerformance | null; sessions: ForwardSession[]; sessions_truncated: boolean
}
export interface PaperFeedbackSnapshot { observed_at: string; accounts: Array<{ id: string; label: string; feedback: PaperFeedback | null }> }
const authority = { classification: 'PUBLIC_SOURCE_RESEARCH_OBSERVATION_ONLY', point_in_time: false,
  realtime_readiness: false, real_data_paper_readiness: false, external_order_transmission: false,
  live_trading_enabled: false, promotion: 'NOT_ELIGIBLE' }
function fail(): never { throw new Error('前向反馈证据无法核验，累计指标未知') }
function doc(v: unknown): v is Doc { return !!v && typeof v === 'object' && !Array.isArray(v) }
function keys(v: Doc, expected: string[]) { return Object.keys(v).sort().join() === [...expected].sort().join() }
function hash(v: unknown): v is string { return typeof v === 'string' && /^[a-f0-9]{64}$/.test(v) }
function text(v: unknown, max = 2000): v is string { return typeof v === 'string' && v.length > 0 && v.length <= max && !/[\p{Cc}\p{Cf}]/u.test(v) }
function integer(v: unknown): v is number { return Number.isSafeInteger(v) && Number(v) >= 0 }
function decimal(v: unknown): v is string { return typeof v === 'string' && v.length <= 200 && /^-?\d+(?:\.\d+)?$/.test(v) && Number.isFinite(Number(v)) }
function day(v: unknown): v is string { return typeof v === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(v) && Number.isFinite(Date.parse(v + 'T00:00:00Z')) && new Date(v + 'T00:00:00Z').toISOString().slice(0, 10) === v }
function stamp(v: unknown): v is string { return typeof v === 'string' && /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/.test(v) && day(v.slice(0, 10)) && Number.isFinite(Date.parse(v)) }
function fresh(v: unknown, now: number): v is string { return stamp(v) && now - Date.parse(v) >= -5000 && now - Date.parse(v) < 30_000 }
async function sealed(v: Doc, schema: string, fields: string[]) {
  if (!keys(v, [...Object.keys(authority), 'schema_version', 'observed_at', 'evidence_sha256', ...fields])
    || v.schema_version !== schema || !Object.entries(authority).every(([key, value]) => v[key] === value)) return fail()
  const { evidence_sha256, ...body } = v
  if (!hash(evidence_sha256) || await sha256Hex(canonicalJson(body)) !== evidence_sha256) return fail()
}
const counts = ['order_count', 'fill_count', 'blocked_count', 'rejected_order_count', 'missing_price_count']
function session(v: unknown, now: number): v is ForwardSession {
  return doc(v) && keys(v, ['session', 'observed_at', 'target_id', 'data_version_id', 'report_sha256', 'net_asset_value', 'forward_return', 'turnover', 'fees', ...counts])
    && day(v.session) && stamp(v.observed_at) && Date.parse(v.observed_at) <= now
    && ['target_id', 'data_version_id', 'report_sha256'].every(key => hash(v[key]))
    && ['net_asset_value', 'forward_return', 'turnover', 'fees'].every(key => decimal(v[key]))
    && Number(v.net_asset_value) >= 0 && Number(v.forward_return) >= -1 && Number(v.turnover) >= 0 && Number(v.fees) >= 0
    && counts.every(key => integer(v[key])) && Number(v.rejected_order_count) <= Number(v.order_count) && Number(v.missing_price_count) <= Number(v.blocked_count)
}

export async function checkedPaperFeedback(reply: unknown, now = Date.now()): Promise<PaperFeedback> {
  if (!doc(reply) || !fresh(reply.observed_at, now)) return fail()
  await sealed(reply, 'qtrade.paper-account-feedback.v1', ['account_view', 'state', 'contract_comparison', 'completed_sessions', 'performance', 'sessions', 'sessions_truncated'])
  const view = await checkedPaperAccount(reply.account_view, now)
  if (Date.parse(view.observed_at) > Date.parse(reply.observed_at)) return fail()
  const contract = reply.contract_comparison, performance = reply.performance
  if (!Array.isArray(reply.sessions) || reply.sessions.length > 50 || !reply.sessions.every(value => session(value, Date.parse(reply.observed_at as string)))
    || typeof reply.sessions_truncated !== 'boolean') return fail()
  if (reply.state === 'EVIDENCE_UNAVAILABLE') {
    if (contract !== null || performance !== null || reply.completed_sessions !== null || reply.sessions.length || reply.sessions_truncated) return fail()
  } else {
    if (!view.account || ['EVIDENCE_UNAVAILABLE', 'NOT_CONFIGURED'].includes(view.lifecycle.state)
      || view.lifecycle.terminal_reason !== null && view.lifecycle.terminal_reason !== 'OPERATOR_STOP_OR_PROCESS_EXIT'
      || !doc(contract) || !keys(contract, ['source', 'rows', 'performance_ranking_allowed', 'arithmetic_gap_is_alpha'])
      || contract.performance_ranking_allowed !== false || contract.arithmetic_gap_is_alpha !== false) return fail()
    const source = contract.source
    if (!doc(source) || !keys(source, ['kind', 'reference_id', 'contract_sha256', 'physical_contract_sha256'])
      || source.kind !== (view.account.signal_kind === 'FACTOR_RIDGE' ? 'EMBEDDED_SIGNED_PORTFOLIO_CONTRACT' : 'EMBEDDED_SIGNED_REFERENCE_DEFINITION')
      || !text(source.reference_id, 200) || /[\\/:]/.test(source.reference_id) || !hash(source.contract_sha256)
      || !(source.physical_contract_sha256 === null || hash(source.physical_contract_sha256))
      || !Array.isArray(contract.rows) || contract.rows.length !== feedbackDimensions.length
      || !contract.rows.every((row, index) => doc(row) && keys(row, ['dimension', 'backtest', 'forward', 'comparison'])
        && row.dimension === feedbackDimensions[index] && (row.backtest === null || text(row.backtest)) && (row.forward === null || text(row.forward))
        && ['SAME', 'DIFFERENT', 'UNKNOWN'].includes(String(row.comparison))
        && (row.comparison !== 'SAME' || row.backtest !== null && row.backtest === row.forward))) return fail()
    if (!integer(reply.completed_sessions) || reply.completed_sessions > 2048
      || reply.sessions.length !== Math.min(reply.completed_sessions, 50) || reply.sessions_truncated !== (reply.completed_sessions > 50)) return fail()
    if (reply.state === 'NO_COMPLETED_SESSIONS') {
      if (reply.completed_sessions !== 0 || performance !== null || view.latest_completed !== null) return fail()
    } else if (reply.state === 'REPORTED') {
      const latest = view.latest_completed
      if (!reply.completed_sessions || !latest || !doc(performance)
        || !keys(performance, ['first_session', 'last_session', 'net_asset_value', 'cumulative_return', 'max_drawdown', 'sum_daily_turnover', 'total_fees', ...counts])
        || !day(performance.first_session) || !day(performance.last_session) || performance.first_session > performance.last_session
        || performance.last_session !== latest.session || performance.net_asset_value !== latest.net_asset_value
        || !['net_asset_value', 'cumulative_return', 'max_drawdown', 'sum_daily_turnover', 'total_fees'].every(key => decimal(performance[key]))
        || Number(performance.net_asset_value) < 0 || Number(performance.cumulative_return) < -1 || Number(performance.max_drawdown) < -1 || Number(performance.max_drawdown) > 0
        || Number(performance.sum_daily_turnover) < 0 || Number(performance.total_fees) < 0 || !counts.every(key => integer(performance[key]))
        || Number(performance.rejected_order_count) > Number(performance.order_count) || Number(performance.missing_price_count) > Number(performance.blocked_count)) return fail()
      const sessions = reply.sessions as ForwardSession[]
      if (sessions.some((row, i) => i > 0 && row.session <= sessions[i - 1].session)
        || sessions[0].session < performance.first_session || sessions.at(-1)?.session !== performance.last_session) return fail()
    } else return fail()
  }
  return reply as unknown as PaperFeedback
}

export async function checkedPaperFeedbackSnapshot(reply: unknown, now = Date.now()): Promise<PaperFeedbackSnapshot> {
  if (!doc(reply) || !fresh(reply.observed_at, now)) return fail()
  await sealed(reply, 'qtrade.paper-feedback-view.v1', ['accounts'])
  if (!Array.isArray(reply.accounts) || reply.accounts.length > 10 || !reply.accounts.every(row => doc(row) && keys(row, ['id', 'label', 'feedback'])
    && typeof row.id === 'string' && /^[a-z][a-z0-9_-]{0,39}$/.test(row.id) && text(row.label, 80) && !/[\\/:]/.test(row.label))
    || new Set(reply.accounts.map(row => row.id)).size !== reply.accounts.length) return fail()
  const accounts = await Promise.all(reply.accounts.map(async row => {
    try {
      const feedback = await checkedPaperFeedback(row.feedback, now)
      if (Date.parse(feedback.observed_at) > Date.parse(reply.observed_at as string)) return fail()
      return { id: String(row.id), label: String(row.label), feedback }
    } catch { return { id: String(row.id), label: String(row.label), feedback: null } }
  }))
  return { observed_at: reply.observed_at, accounts }
}

export async function paperFeedback(signal: AbortSignal): Promise<PaperFeedbackSnapshot> {
  const controller = new AbortController(), cancel = () => controller.abort()
  signal.addEventListener('abort', cancel, { once: true })
  if (signal.aborted) controller.abort()
  let timer: ReturnType<typeof setTimeout> | undefined
  const deadline = new Promise<never>((_, reject) => { timer = setTimeout(() => { controller.abort(); reject(new Error('前向反馈读取超时，累计指标未知')) }, 5000) })
  try {
    return await Promise.race([deadline, (async () => {
      const response = await fetch('/api/research/paper-feedback', { method: 'GET', cache: 'no-store', credentials: 'same-origin', signal: controller.signal })
      if (!response.ok || !response.body) return fail()
      const reader = response.body.getReader(), decoder = new TextDecoder('utf-8', { fatal: true })
      let raw = '', size = 0
      try {
        while (true) {
          const chunk = await reader.read()
          if (chunk.done) break
          size += chunk.value.byteLength
          if (size > 1_048_576) { void reader.cancel(); return fail() }
          raw += decoder.decode(chunk.value, { stream: true })
        }
        raw += decoder.decode()
      } finally { reader.releaseLock() }
      return checkedPaperFeedbackSnapshot(JSON.parse(raw))
    })()])
  } finally { clearTimeout(timer); signal.removeEventListener('abort', cancel) }
}
