import { canonicalJson, sha256Hex } from './strategyIdentity'

type Doc = Record<string, unknown>
type FactorRef = { factor_id: string; factor_version: string; definition_sha256: string }
export interface ObservedPaperView {
  schema_version: 'qtrade.observed-paper-view.v1'
  observed_at: string; evidence_sha256: string
  account: null | { candidate_id: string; candidate_sha256: string; source_revision: string
    knowledge_policy: 'ROW_DUAL_CLOCK' | 'FROZEN_READY_SYSTEM_OBSERVATION'
    signal_kind: 'FIXED_FACTOR'; factor_ref: FactorRef; model_ref: null
    instruments: string[]; planned_initial_cash: string }
  lifecycle: { state: 'NOT_CONFIGURED' | 'PREPARED' | 'REPORTED' | 'HALTED' | 'EVIDENCE_UNAVAILABLE'
    last_report_state: string | null; last_report_at: string | null
    process_state: 'UNKNOWN' | 'NOT_STARTED' | 'HALTED'; terminal_reason: string | null
    reconciliation_required: boolean }
  target: null | { target_id: string | null; session: string; version_binding: null }
  latest_completed: null | { session: string; observed_at: string; data_version_id: string; target_id: string
    cash: string; net_asset_value: string | null; forward_return: string | null; turnover: string | null; fees: string
    holdings: Array<{ instrument: string; quantity: number }>
    orders: Array<{ symbol: string; side: string; quantity: number; status: string; reason: string | null }>
    fills: Array<{ symbol: string; side: string; quantity: number; price: string; fee: string; timestamp: string }>
    blocked: Array<{ instrument: string; reason: string }>
    holding_count: number; order_count: number; fill_count: number; blocked_count: number
    holdings_truncated: boolean; orders_truncated: boolean; fills_truncated: boolean; blocked_truncated: boolean }
}
const authority = { classification: 'PUBLIC_SOURCE_RESEARCH_OBSERVATION_ONLY', point_in_time: false,
  realtime_readiness: false, real_data_paper_readiness: false, external_order_transmission: false,
  live_trading_enabled: false, promotion: 'NOT_ELIGIBLE' }
const hash = /^[a-f0-9]{64}$/
const instrument = /^(SH|SZ)\d{6}$/
const day = /^\d{4}-\d{2}-\d{2}$/
const instant = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/
function record(v: unknown): v is Doc { return !!v && typeof v === 'object' && !Array.isArray(v) }
function keys(v: Doc, fields: string[]) { return Object.keys(v).sort().join() === [...fields].sort().join() }
function text(v: unknown, max = 200): v is string { return typeof v === 'string' && v.length > 0 && v.length <= max && [...v].every(c => c.charCodeAt(0) >= 32) }
function nullableText(v: unknown) { return v === null || text(v) }
function hashed(v: unknown): v is string { return typeof v === 'string' && hash.test(v) }
function decimal(v: unknown): v is string { return typeof v === 'string' && /^-?\d+(?:\.\d+)?$/.test(v) && v.length <= 200 && Number.isFinite(Number(v)) }
function timestamp(v: unknown): v is string { return typeof v === 'string' && instant.test(v) && Number.isFinite(Date.parse(v)) }
function integer(v: unknown) { return Number.isSafeInteger(v) && Number(v) >= 0 }
function code(v: unknown): v is string { return typeof v === 'string' && instrument.test(v) }
function factor(v: unknown) { return record(v) && keys(v, ['factor_id', 'factor_version', 'definition_sha256']) && text(v.factor_id) && hashed(v.factor_version) && hashed(v.definition_sha256) }
function fail(): never { throw new Error('持续模拟账户证据无法核验，当前估值未知') }
export async function checkedObservedPaper(reply: unknown, now = Date.now()): Promise<ObservedPaperView> {
  if (!record(reply) || !keys(reply, [...Object.keys(authority), 'schema_version', 'observed_at',
    'account', 'lifecycle', 'target', 'latest_completed', 'evidence_sha256'])
    || !Object.entries(authority).every(([key, v]) => reply[key] === v)
    || reply.schema_version !== 'qtrade.observed-paper-view.v1' || !timestamp(reply.observed_at)
    || now - Date.parse(reply.observed_at) < -5_000 || now - Date.parse(reply.observed_at) >= 30_000) return fail()
  const { evidence_sha256, ...body } = reply
  if (!hashed(evidence_sha256) || await sha256Hex(canonicalJson(body)) !== evidence_sha256) return fail()
  const a = reply.account, s = reply.lifecycle, t = reply.target, c = reply.latest_completed
  if (a !== null && (!record(a) || !keys(a, ['candidate_id', 'candidate_sha256', 'source_revision',
    'knowledge_policy', 'signal_kind', 'factor_ref', 'model_ref', 'instruments', 'planned_initial_cash'])
    || !hashed(a.candidate_id) || !hashed(a.candidate_sha256) || typeof a.source_revision !== 'string'
    || !/^[a-f0-9]{40}$/.test(a.source_revision) || !['ROW_DUAL_CLOCK', 'FROZEN_READY_SYSTEM_OBSERVATION'].includes(String(a.knowledge_policy))
    || a.signal_kind !== 'FIXED_FACTOR' || !factor(a.factor_ref) || a.model_ref !== null
    || !Array.isArray(a.instruments) || a.instruments.length !== 5 || !a.instruments.every(code)
    || canonicalJson(a.instruments) !== canonicalJson([...new Set(a.instruments)].sort())
    || !decimal(a.planned_initial_cash) || Number(a.planned_initial_cash) <= 0)) return fail()
  if (!record(s) || !keys(s, ['state', 'last_report_state', 'last_report_at', 'process_state', 'terminal_reason', 'reconciliation_required'])
    || !['NOT_CONFIGURED', 'PREPARED', 'REPORTED', 'HALTED', 'EVIDENCE_UNAVAILABLE'].includes(String(s.state))
    || !nullableText(s.last_report_state) || !(s.last_report_at === null || timestamp(s.last_report_at))
    || !['UNKNOWN', 'NOT_STARTED', 'HALTED'].includes(String(s.process_state)) || !nullableText(s.terminal_reason)
    || typeof s.reconciliation_required !== 'boolean' || s.state === 'REPORTED' && s.process_state !== 'UNKNOWN'
    || s.state === 'PREPARED' && (a === null || s.process_state !== 'NOT_STARTED' || c !== null || t !== null)
    || s.state === 'NOT_CONFIGURED' && (a !== null || c !== null || t !== null)
    || s.state === 'HALTED' && s.process_state !== 'HALTED'
    || s.state === 'EVIDENCE_UNAVAILABLE' && c !== null) return fail()
  if (t !== null && (!record(t) || !keys(t, ['target_id', 'session', 'version_binding'])
    || !(t.target_id === null || hashed(t.target_id)) || typeof t.session !== 'string' || !day.test(t.session)
    || t.version_binding !== null || a === null)) return fail()
  if (c !== null) {
    if (!record(c) || !record(a) || !keys(c, ['session', 'observed_at', 'data_version_id', 'target_id', 'cash', 'net_asset_value',
      'forward_return', 'turnover', 'fees', 'holdings', 'orders', 'fills', 'blocked', 'holding_count', 'order_count', 'fill_count',
      'blocked_count', 'holdings_truncated', 'orders_truncated', 'fills_truncated', 'blocked_truncated'])
      || typeof c.session !== 'string' || !day.test(c.session) || !timestamp(c.observed_at)
      || Date.parse(c.observed_at) > Date.parse(reply.observed_at) || !hashed(c.data_version_id) || !hashed(c.target_id)
      || !decimal(c.cash) || Number(c.cash) < 0 || !decimal(c.fees) || Number(c.fees) < 0
      || !['net_asset_value', 'forward_return', 'turnover'].every(key => c[key] === null || decimal(c[key]))) return fail()
    const names = a.instruments as string[]
    const bounded = (plural: string, singular: string, check: (row: Doc) => boolean) => {
      const rows = c[plural], count = c[singular + '_count'], truncated = c[plural + '_truncated']
      return Array.isArray(rows) && rows.length <= 50 && integer(count) && Number(count) >= rows.length
        && truncated === (Number(count) > rows.length) && rows.every(row => record(row) && check(row))
    }
    if (!bounded('holdings', 'holding', r => keys(r, ['instrument', 'quantity']) && code(r.instrument) && names.includes(r.instrument) && integer(r.quantity) && Number(r.quantity) > 0)
      || !bounded('orders', 'order', r => keys(r, ['symbol', 'side', 'quantity', 'status', 'reason']) && code(r.symbol) && names.includes(r.symbol)
        && ['BUY', 'SELL'].includes(String(r.side)) && integer(r.quantity) && Number(r.quantity) > 0 && text(r.status) && nullableText(r.reason))
      || !bounded('fills', 'fill', r => keys(r, ['symbol', 'side', 'quantity', 'price', 'fee', 'timestamp']) && code(r.symbol) && names.includes(r.symbol)
        && ['BUY', 'SELL'].includes(String(r.side)) && integer(r.quantity) && Number(r.quantity) > 0
        && decimal(r.price) && Number(r.price) > 0 && decimal(r.fee) && Number(r.fee) >= 0 && timestamp(r.timestamp))
      || !bounded('blocked', 'blocked', r => keys(r, ['instrument', 'reason']) && code(r.instrument) && names.includes(r.instrument) && text(r.reason))) return fail()
  }
  return reply as unknown as ObservedPaperView
}

export async function observedPaper(signal: AbortSignal): Promise<ObservedPaperView> {
  const controller = new AbortController()
  const cancel = () => controller.abort()
  signal.addEventListener('abort', cancel, { once: true })
  if (signal.aborted) controller.abort()
  let timer: ReturnType<typeof setTimeout> | undefined
  const deadline = new Promise<never>((_, reject) => { timer = setTimeout(() => { controller.abort(); reject(new Error('账户证据读取超时，当前状态未知')) }, 5000) })
  try {
    return await Promise.race([deadline, (async () => {
      const reply = await fetch('/api/research/observed-paper', { cache: 'no-store', credentials: 'same-origin', signal: controller.signal })
      if (reply.status === 401 || reply.status === 403) throw new Error('请在研究工作台登录后查看账户')
      if (!reply.ok || !reply.body) throw new Error('账户证据暂不可用，当前状态未知')
      const reader = reply.body.getReader(), decoder = new TextDecoder()
      let raw = '', size = 0
      try {
        while (true) {
          const chunk = await reader.read()
          if (chunk.done) break
          size += chunk.value.byteLength
          if (size > 131072) { void reader.cancel(); return fail() }
          raw += decoder.decode(chunk.value, { stream: true })
        }
        raw += decoder.decode()
      } finally { reader.releaseLock() }
      return checkedObservedPaper(JSON.parse(raw))
    })()])
  } finally { clearTimeout(timer); signal.removeEventListener('abort', cancel) }
}
