export interface CurrentSessionQuality {
  candidate_count: number; source_status_observed_count: number; suspended_count: number
  price_pair_or_confirmed_suspension_count: number; source_status_observation_fraction: number
  price_pair_or_suspension_fraction: number; minimum_fraction: number
  missing_status_count: number; missing_price_basis_count: number
  passed: true; classification: 'FULL_REQUEST_COVERAGE_WITH_EXPLICIT_DAY_LOCAL_EXCLUSIONS'
}
export interface DailyDataStatus {
  schema_version: 'qtrade.unified-daily-status.v1'
  checked_at: string
  read_only: true
  mode: 'data_only'
  live_trading_enabled: false
  historical_pit_certified: false
  external_order_transmission: false
  paper_authority: false
  heartbeat: { state: 'FRESH' | 'STALE' | 'UNKNOWN'; age_seconds: number | null; ttl_seconds: number | null }
  data_state: 'CURRENT' | 'BEHIND_TARGET' | 'NO_QUALIFIED_CURRENT' | 'UNVERIFIED' | 'CALENDAR_UNAVAILABLE'
  health: { state: string; heartbeat_at: string; target_day: string | null; expected_complete_day?: string | null
    progress_target_day?: string | null
    last_qualified_day: string | null; current_version_id: string | null; consecutive_failures: number
    progress: Record<string, unknown>; last_error: { code: string; at: string } | null } | null
  current: { version_id: string; data_end: string; universe_count: number; qualified_at: string
    daily_counts: Record<string, number>; current_session_quality?: CurrentSessionQuality | null } | null
  catalog: { universe_count: number; directory_count: number | null; sources?: unknown[] } | null
  issues: string[]
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}
function count(value: unknown) { return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 }

export function dailyProgressView(value: DailyDataStatus | null | undefined) {
  const health = value?.health
  const day = health?.progress_target_day
  const bound = Boolean(health?.target_day && day === health.target_day)
  return { current: bound ? health?.progress : undefined, lastReported: health?.progress,
    reportedDay: day, binding: bound ? 'CURRENT_TARGET' : day ? 'OTHER_DAY' : 'UNBOUND' }
}

export function checkedDailyDataStatus(value: unknown): DailyDataStatus {
  if (!record(value) || value.schema_version !== 'qtrade.unified-daily-status.v1'
    || value.read_only !== true || value.mode !== 'data_only' || value.live_trading_enabled !== false
    || value.historical_pit_certified !== false || value.external_order_transmission !== false
    || value.paper_authority !== false || typeof value.checked_at !== 'string'
    || !Number.isFinite(Date.parse(value.checked_at)) || !record(value.heartbeat)
    || !['FRESH', 'STALE', 'UNKNOWN'].includes(String(value.heartbeat.state))
    || !['CURRENT', 'BEHIND_TARGET', 'NO_QUALIFIED_CURRENT', 'UNVERIFIED', 'CALENDAR_UNAVAILABLE'].includes(String(value.data_state))
    || !Array.isArray(value.issues) || value.issues.some(item => typeof item !== 'string')) {
    throw new Error('数据服务状态格式不可核验')
  }
  const heartbeat = value.heartbeat
  if (heartbeat.state !== 'UNKNOWN' && (typeof heartbeat.age_seconds !== 'number'
    || !Number.isFinite(heartbeat.age_seconds) || heartbeat.age_seconds < 0
    || !count(heartbeat.ttl_seconds) || Number(heartbeat.ttl_seconds) < 1)) throw new Error('心跳时间不可核验')
  if (value.health !== null && (!record(value.health) || typeof value.health.state !== 'string'
    || !['INITIALIZING', 'WAITING', 'RUNNING', 'RETRY_WAIT', 'BLOCKED', 'STOPPED', 'WAITING_VENDOR',
      'WAITING_SOURCE', 'WAITING_DAILY_BUDGET', 'BLOCKED_PROVIDER_OR_TRANSPORT_STOP',
      'WAITING_CALENDAR_VERSION', 'WAITING_RETIRED_POLICY_VERSION'].includes(value.health.state)
    || !record(value.health.progress) || !count(value.health.consecutive_failures)
    || (value.health.last_error !== null && (!record(value.health.last_error)
      || typeof value.health.last_error.code !== 'string')))) throw new Error('采集状态不可核验')
  if (record(value.health) && value.health.progress_target_day != null
    && (typeof value.health.progress_target_day !== 'string'
      || !/^\d{4}-\d{2}-\d{2}$/.test(value.health.progress_target_day)
      || !Number.isFinite(Date.parse(value.health.progress_target_day))
      || new Date(value.health.progress_target_day).toISOString().slice(0, 10) !== value.health.progress_target_day)) {
    throw new Error('进度日期不可核验')
  }
  if (value.current !== null && (!record(value.current) || typeof value.current.version_id !== 'string'
    || typeof value.current.data_end !== 'string' || !count(value.current.universe_count)
    || !record(value.current.daily_counts) || Object.values(value.current.daily_counts).some(item => !count(item)))) throw new Error('合格版本不可核验')
  if (record(value.current) && value.current.current_session_quality != null) {
    const q = value.current.current_session_quality
    if (!record(q) || q.passed !== true || q.classification !== 'FULL_REQUEST_COVERAGE_WITH_EXPLICIT_DAY_LOCAL_EXCLUSIONS'
      || ['candidate_count', 'source_status_observed_count', 'suspended_count', 'price_pair_or_confirmed_suspension_count',
        'missing_status_count', 'missing_price_basis_count'].some(key => !count(q[key]))
      || ['source_status_observation_fraction', 'price_pair_or_suspension_fraction', 'minimum_fraction']
        .some(key => typeof q[key] !== 'number' || !Number.isFinite(q[key]) || q[key] < 0.99 || q[key] > 1)
      || q.minimum_fraction !== 0.99) throw new Error('尾日日质量不可核验')
  }
  if (value.catalog !== null && (!record(value.catalog) || !count(value.catalog.universe_count))) throw new Error('统一目录不可核验')
  if (value.data_state === 'CALENDAR_UNAVAILABLE' && (!record(value.health)
    || !['WAITING_CALENDAR_VERSION', 'WAITING_RETIRED_POLICY_VERSION'].includes(String(value.health.state))
    || value.health.expected_complete_day !== null || !value.current || !value.catalog)) throw new Error('应完成日未知状态不可核验')
  if (value.data_state === 'CURRENT' && (!value.current || !value.health || !value.catalog)) throw new Error('合格版本绑定不完整')
  return value as unknown as DailyDataStatus
}

export async function loadDailyDataStatus(signal: AbortSignal): Promise<DailyDataStatus> {
  const response = await fetch('/api/data-service', { cache: 'no-store', credentials: 'same-origin', signal })
  if (!response.ok) throw new Error(`数据服务读取失败：${response.status}`)
  return checkedDailyDataStatus(await response.json())
}
