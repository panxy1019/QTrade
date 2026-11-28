import { canonicalJson, sha256Hex } from './strategyIdentity'
import type { ObservedPaperView } from './observedPaper'

type Doc = Record<string, unknown>
export type FactorRef = { factor_id: string; factor_version: string; definition_sha256: string }
export type ModelRef = { experiment_id: string; specification_sha256: string; manifest_sha256: string; ordered_factor_refs: FactorRef[] }
export interface PaperAccountView {
  schema_version: 'qtrade.paper-account-view.v2'
  observed_at: string; evidence_sha256: string
  account: null | { candidate_id: string; candidate_sha256: string; source_revision: string
    knowledge_policy: 'ROW_DUAL_CLOCK' | 'FROZEN_READY_SYSTEM_OBSERVATION'
    signal_kind: 'FIXED_FACTOR' | 'FACTOR_RIDGE'; factor_ref: FactorRef | null; model_ref: ModelRef | null
    instruments: string[]; planned_initial_cash: string }
  lifecycle: ObservedPaperView['lifecycle']
  target: null | { target_id: string | null; session: string; version_binding: null | {
    data_version_id: string; actual_end: string; generated_at: string; execution_at: string
    frozen_at: string; commit_checked_at: string; packet_sha256: string } }
  latest_completed: ObservedPaperView['latest_completed']
}
export interface PaperAccountObservation { id: string; label: string; view: PaperAccountView | null; error: string | null }
export interface PaperAccountsSnapshot { observed_at: string; accounts: PaperAccountObservation[] }
const authority = { classification: 'PUBLIC_SOURCE_RESEARCH_OBSERVATION_ONLY', point_in_time: false,
  realtime_readiness: false, real_data_paper_readiness: false, external_order_transmission: false,
  live_trading_enabled: false, promotion: 'NOT_ELIGIBLE' }
const hash = /^[a-f0-9]{64}$/
const instant = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/
function record(v: unknown): v is Doc { return !!v && typeof v === 'object' && !Array.isArray(v) }
function keys(v: Doc, fields: string[]) { return Object.keys(v).sort().join() === [...fields].sort().join() }
function text(v: unknown, max = 200): v is string { return typeof v === 'string' && v.length > 0 && v.length <= max && !/[\p{Cc}\p{Cf}]/u.test(v) }
function nullableText(v: unknown) { return v === null || text(v) }
function hashed(v: unknown): v is string { return typeof v === 'string' && hash.test(v) }
function decimal(v: unknown): v is string { return typeof v === 'string' && /^-?\d+(?:\.\d+)?$/.test(v) && v.length <= 200 && Number.isFinite(Number(v)) }
function timestamp(v: unknown): v is string { return typeof v === 'string' && instant.test(v) && day(v.slice(0, 10)) && Number.isFinite(Date.parse(v)) }
function day(v: unknown): v is string { return typeof v === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(v)
  && Number.isFinite(Date.parse(v + 'T00:00:00Z')) && new Date(v + 'T00:00:00Z').toISOString().slice(0, 10) === v }
function integer(v: unknown) { return Number.isSafeInteger(v) && Number(v) >= 0 }
function code(v: unknown): v is string { return typeof v === 'string' && /^(SH60|SZ00)\d{4}$/.test(v) }
function factor(v: unknown) { return record(v) && keys(v, ['factor_id', 'factor_version', 'definition_sha256']) && text(v.factor_id) && hashed(v.factor_version) && hashed(v.definition_sha256) }
function model(v: unknown) {
  return record(v) && keys(v, ['experiment_id', 'specification_sha256', 'manifest_sha256', 'ordered_factor_refs'])
    && typeof v.experiment_id === 'string' && /^factor-model-[a-f0-9]{32}$/.test(v.experiment_id)
    && hashed(v.specification_sha256) && hashed(v.manifest_sha256)
    && Array.isArray(v.ordered_factor_refs) && v.ordered_factor_refs.length === 3 && v.ordered_factor_refs.every(factor)
    && new Set(v.ordered_factor_refs.map(ref => (ref as FactorRef).factor_id)).size === 3
}
function fail(): never { throw new Error('持续模拟账户证据无法核验，当前估值未知') }
function fresh(v: unknown, now: number): v is string { return timestamp(v) && now - Date.parse(v) >= -5_000 && now - Date.parse(v) < 30_000 }
async function signed(v: Doc, fields: string[], schema: string) {
  if (!keys(v, [...Object.keys(authority), ...fields, 'schema_version', 'observed_at', 'evidence_sha256'])
    || !Object.entries(authority).every(([key, value]) => v[key] === value) || v.schema_version !== schema) return fail()
  const { evidence_sha256, ...body } = v
  if (!hashed(evidence_sha256) || await sha256Hex(canonicalJson(body)) !== evidence_sha256) return fail()
}

export async function checkedPaperAccount(reply: unknown, now = Date.now()): Promise<PaperAccountView> {
  if (!record(reply) || !fresh(reply.observed_at, now)) return fail()
  await signed(reply, ['account', 'lifecycle', 'target', 'latest_completed'], 'qtrade.paper-account-view.v2')
  const a = reply.account, s = reply.lifecycle, t = reply.target, c = reply.latest_completed
  if (a !== null && (!record(a) || !keys(a, ['candidate_id', 'candidate_sha256', 'source_revision',
    'knowledge_policy', 'signal_kind', 'factor_ref', 'model_ref', 'instruments', 'planned_initial_cash'])
    || !hashed(a.candidate_id) || !hashed(a.candidate_sha256) || typeof a.source_revision !== 'string'
    || !/^[a-f0-9]{40}$/.test(a.source_revision) || !['ROW_DUAL_CLOCK', 'FROZEN_READY_SYSTEM_OBSERVATION'].includes(String(a.knowledge_policy))
    || !(a.signal_kind === 'FIXED_FACTOR' && factor(a.factor_ref) && a.model_ref === null
      || a.signal_kind === 'FACTOR_RIDGE' && a.factor_ref === null && model(a.model_ref))
    || !Array.isArray(a.instruments) || a.instruments.length !== 5 || !a.instruments.every(code)
    || canonicalJson(a.instruments) !== canonicalJson([...new Set(a.instruments)].sort())
    || !decimal(a.planned_initial_cash) || Number(a.planned_initial_cash) <= 0)) return fail()
  if (!record(s) || !keys(s, ['state', 'last_report_state', 'last_report_at', 'process_state', 'terminal_reason', 'reconciliation_required'])
    || !['NOT_CONFIGURED', 'PREPARED', 'REPORTED', 'HALTED', 'EVIDENCE_UNAVAILABLE'].includes(String(s.state))
    || !nullableText(s.last_report_state) || !(s.last_report_at === null || timestamp(s.last_report_at) && Date.parse(s.last_report_at) <= Date.parse(reply.observed_at))
    || !['UNKNOWN', 'NOT_STARTED', 'HALTED'].includes(String(s.process_state)) || !nullableText(s.terminal_reason)
    || typeof s.reconciliation_required !== 'boolean' || s.state === 'REPORTED' && s.process_state !== 'UNKNOWN'
    || s.state === 'PREPARED' && (a === null || s.process_state !== 'NOT_STARTED' || c !== null || t !== null)
    || s.state === 'NOT_CONFIGURED' && (a !== null || c !== null || t !== null || s.process_state !== 'NOT_STARTED')
    || s.state === 'HALTED' && s.process_state !== 'HALTED'
    || s.state === 'EVIDENCE_UNAVAILABLE' && (s.process_state !== 'UNKNOWN' || !s.reconciliation_required || c !== null || t !== null)) return fail()
  if (t !== null) {
    if (!record(t) || !record(a) || !keys(t, ['target_id', 'session', 'version_binding'])
      || !(t.target_id === null || hashed(t.target_id)) || !day(t.session)) return fail()
    const b = t.version_binding
    if (b !== null && (!record(b) || a.signal_kind !== 'FACTOR_RIDGE' || !hashed(t.target_id)
      || !keys(b, ['data_version_id', 'actual_end', 'generated_at', 'execution_at', 'frozen_at', 'commit_checked_at', 'packet_sha256'])
      || !hashed(b.data_version_id) || !hashed(b.packet_sha256) || !day(b.actual_end) || b.actual_end >= t.session
      || !timestamp(b.generated_at) || !timestamp(b.execution_at) || !timestamp(b.frozen_at) || !timestamp(b.commit_checked_at)
      || b.actual_end > new Date(Date.parse(b.generated_at) + 8 * 3_600_000).toISOString().slice(0, 10)
      || Date.parse(b.generated_at) > Date.parse(b.frozen_at) || Date.parse(b.frozen_at) > Date.parse(b.commit_checked_at)
      || Date.parse(b.commit_checked_at) >= Date.parse(b.execution_at) || Date.parse(b.commit_checked_at) > Date.parse(reply.observed_at)
      || new Date(Date.parse(b.execution_at) + 8 * 3_600_000).toISOString().slice(0, 10) !== t.session)) return fail()
  }
  if (c !== null) {
    if (!record(c) || !record(a) || !keys(c, ['session', 'observed_at', 'data_version_id', 'target_id', 'cash', 'net_asset_value',
      'forward_return', 'turnover', 'fees', 'holdings', 'orders', 'fills', 'blocked', 'holding_count', 'order_count', 'fill_count',
      'blocked_count', 'holdings_truncated', 'orders_truncated', 'fills_truncated', 'blocked_truncated'])
      || !day(c.session) || !timestamp(c.observed_at) || Date.parse(c.observed_at) > Date.parse(reply.observed_at)
      || c.session > new Date(Date.parse(c.observed_at) + 8 * 3_600_000).toISOString().slice(0, 10)
      || !hashed(c.data_version_id) || !hashed(c.target_id) || !decimal(c.cash) || Number(c.cash) < 0
      || !decimal(c.fees) || Number(c.fees) < 0 || !['net_asset_value', 'forward_return', 'turnover'].every(key => c[key] === null || decimal(c[key]))) return fail()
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
        && ['BUY', 'SELL'].includes(String(r.side)) && integer(r.quantity) && Number(r.quantity) > 0 && decimal(r.price) && Number(r.price) > 0
        && decimal(r.fee) && Number(r.fee) >= 0 && timestamp(r.timestamp) && Date.parse(r.timestamp) <= Date.parse(c.observed_at as string))
      || !bounded('blocked', 'blocked', r => keys(r, ['instrument', 'reason']) && code(r.instrument) && names.includes(r.instrument) && text(r.reason))
      || new Set((c.holdings as Array<{ instrument: string }>).map(r => r.instrument)).size !== (c.holdings as unknown[]).length) return fail()
  }
  return reply as unknown as PaperAccountView
}

export async function checkedPaperAccounts(reply: unknown, now = Date.now()): Promise<PaperAccountsSnapshot> {
  if (!record(reply) || !fresh(reply.observed_at, now)) return fail()
  await signed(reply, ['accounts'], 'qtrade.paper-accounts-view.v1')
  if (!Array.isArray(reply.accounts) || reply.accounts.length > 10 || !reply.accounts.every(row => record(row)
    && keys(row, ['id', 'label', 'view']) && typeof row.id === 'string' && /^[a-z][a-z0-9_-]{0,39}$/.test(row.id)
    && text(row.label, 80) && row.label === row.label.trim() && !/[\\/:]/.test(row.label)) || new Set(reply.accounts.map(row => row.id)).size !== reply.accounts.length) return fail()
  const accounts = await Promise.all(reply.accounts.map(async row => {
    try {
      const view = await checkedPaperAccount(row.view, now)
      if (Date.parse(view.observed_at) > Date.parse(reply.observed_at as string)) return fail()
      return { id: row.id as string, label: row.label as string, view, error: null }
    } catch { return { id: row.id as string, label: row.label as string, view: null, error: '该账户证据无法核验，资金、持仓与状态未知' } }
  }))
  return { observed_at: reply.observed_at, accounts }
}

export async function paperAccounts(signal: AbortSignal): Promise<PaperAccountsSnapshot> {
  const controller = new AbortController(), cancel = () => controller.abort()
  signal.addEventListener('abort', cancel, { once: true })
  if (signal.aborted) controller.abort()
  let timer: ReturnType<typeof setTimeout> | undefined
  const deadline = new Promise<never>((_, reject) => { timer = setTimeout(() => { controller.abort(); reject(new Error('账户证据读取超时，当前状态未知')) }, 5000) })
  try {
    return await Promise.race([deadline, (async () => {
      const reply = await fetch('/api/research/paper-accounts', { method: 'GET', cache: 'no-store', credentials: 'same-origin', signal: controller.signal })
      if (reply.status === 401 || reply.status === 403) throw new Error('请在研究工作台登录后查看账户')
      if (!reply.ok || !reply.body) throw new Error('账户证据暂不可用，当前状态未知')
      const reader = reply.body.getReader(), decoder = new TextDecoder('utf-8', { fatal: true })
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
      let parsed: unknown
      try { parsed = JSON.parse(raw) } catch { return fail() }
      return checkedPaperAccounts(parsed)
    })()])
  } finally { clearTimeout(timer); signal.removeEventListener('abort', cancel) }
}
