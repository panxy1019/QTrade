import { loadDailyDataStatus } from './dataService'
import { checkedGeneralCatalog, checkedGeneralHealth, checkedGeneralJobs, generalRequest } from '../research/generalResearch'
import { paperAccounts } from '../research/paperAccounts'

export { loadDailyDataStatus }
export const loadCurrentResearchCatalog = (signal: AbortSignal) => generalRequest('', undefined, signal).then(checkedGeneralCatalog)
export const loadCurrentResearchHealth = (signal: AbortSignal) => generalRequest('/health', undefined, signal).then(value => checkedGeneralHealth(value))
export const loadCurrentResearchJobs = (signal: AbortSignal) => generalRequest('/jobs', undefined, signal).then(checkedGeneralJobs)
export const loadCurrentPaper = paperAccounts

export interface DailyStatusRow {
  date: string; candidate: boolean | null; list_state: string | null; tradestatus: string | null; is_st: string | null
  score_eligible: boolean | null; train_eligible: boolean | null; buy_eligible: boolean | null; sell_eligible: boolean | null
  limit_up: number | null; limit_down: number | null; limit_rule: string | null; t_plus_one: boolean | null
  exclusion_reasons: string[]
}
export interface SecurityRow extends DailyStatusRow {
  instrument: string; name: string | null; ipo_date: string | null; delist_date: string | null
}
export interface SecuritiesReply { items: SecurityRow[]; total: number; offset: number; limit: number; data_end: string }
export interface PriceRow extends DailyStatusRow {
  open: number | string | null; high: number | string | null; low: number | string | null
  close: number | string | null; volume: number | string | null; amount: number | string | null
}
export interface BarsReply { instrument: string; adjust: 'raw' | 'hfq'; data_end: string; items: PriceRow[] }
export interface QualityReply { data_end: string; state: string; historical_pit_certified: false
  daily_counts: { date: string; candidate: number; score_eligible: number; train_eligible: number
    buy_eligible: number; sell_eligible: number; exclusion_reasons: Record<string, number> }
  current_session_quality: Record<string, number | boolean | string> }
async function dataRequest(path: string, signal: AbortSignal): Promise<unknown> {
  const response = await fetch('/api/research/data/' + path, { cache: 'no-store', credentials: 'same-origin', signal })
  if (!response.ok) throw new Error(response.status === 503 ? '当前合格数据暂时无法核验，请稍后重试。' : '数据查询未成功，请核对条件或服务状态。')
  return response.json()
}
function object(value: unknown): value is Record<string, unknown> { return value !== null && typeof value === 'object' && !Array.isArray(value) }
export async function loadCurrentSecurities(query: string, offset: number, signal: AbortSignal): Promise<SecuritiesReply> {
  const value = await dataRequest('securities?' + new URLSearchParams({ query, offset: String(offset), limit: '20' }), signal)
  if (!object(value) || !Array.isArray(value.items) || !Number.isSafeInteger(value.total)
    || !value.items.every(row => object(row) && typeof row.instrument === 'string' && Array.isArray(row.exclusion_reasons))) {
    throw new Error('证券列表格式不可核验。')
  }
  return value as unknown as SecuritiesReply
}
export async function loadCurrentBars(instrument: string, adjust: 'raw' | 'hfq', signal: AbortSignal): Promise<BarsReply> {
  const value = await dataRequest('bars?' + new URLSearchParams({ instrument, adjust, limit: '250' }), signal)
  if (!object(value) || value.instrument !== instrument || value.adjust !== adjust || !Array.isArray(value.items)
    || !value.items.every(row => object(row) && typeof row.date === 'string')) throw new Error('行情格式不可核验。')
  return value as unknown as BarsReply
}
export async function loadCurrentQuality(signal: AbortSignal): Promise<QualityReply> {
  const value = await dataRequest('quality', signal)
  if (!object(value) || typeof value.data_end !== 'string' || !object(value.daily_counts)
    || !object(value.current_session_quality) || value.historical_pit_certified !== false) throw new Error('质量摘要格式不可核验。')
  return value as unknown as QualityReply
}
