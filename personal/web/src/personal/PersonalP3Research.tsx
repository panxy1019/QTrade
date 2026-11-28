import { useCallback, useEffect, useRef, useState } from 'react'
import { Alert, Button, Card, Col, Descriptions, Divider, Empty, Row, Select, Space, Spin, Table, Tag, Typography } from 'antd'
import { MetricCard } from '../components/MetricCard'

type NumberValue = number | string | null
export type PaperViewState = 'enabled' | 'disabled' | 'unknown'
type ModelRun = { model_id: string; feature_set: string; algorithm: string; state: string;
  fit_count: number; started_at?: string | null; completed_at?: string | null; failure_reason?: string | null }
type Metric = { model_id: string; policy_id: string; evaluation_kind: string;
  net_profit_cny: NumberValue; net_return: NumberValue; maximum_drawdown: NumberValue;
  mean_stock_exposure: NumberValue; transaction_fees_cny: NumberValue; fills: number | null; status: string }
type Paper = { schema_version: string; paper_enabled: boolean; strategy_label?: string; account_id?: string;
  cash_cny: NumberValue; holdings: Record<string, NumberValue>; nav_cny: NumberValue;
  last_confirmed_nav_cny: NumberValue; net_profit_cny: NumberValue; net_return: NumberValue;
  max_drawdown: NumberValue; stock_market_value_cny: NumberValue; completed_real_sessions: number;
  frozen_intent_count: number; simulated_fill_count: number; start_session?: string | null;
  last_processed_session?: string | null; latest_valid_market_session?: string | null;
  csv_through_session?: string | null;
  latest_signal_generated_at?: string | null; next_execution_session?: string | null;
  operational_block?: unknown; risk?: Record<string, unknown>; model_ids?: string[];
  model?: { model_id?: string }; policy?: { policy_id?: string; slots?: number; market_filter?: boolean };
  stock_exposure?: NumberValue; mean_stock_exposure?: NumberValue; transaction_fees_cny?: NumberValue;
  next_action?: { state?: string; session?: string | null; reason?: string | null; intent_generated_at?: string | null };
  latest_execution_rejections?: { session?: string; instrument?: string; rejection?: string }[] }
type CompletedCoverage = { session: string; observed_at: string;
  actual_observed_symbols: number; expected_symbols: number }
type DailyStatus = { schema_version: string; observed_at: string; state: string;
  last_source_session?: string | null; target_closed_session?: string | null; session?: string | null;
  next_session?: string | null; next_collection_at?: string | null;
  attempted_symbols?: number; observed_symbols?: number; total_symbols?: number;
  last_completed_coverage?: CompletedCoverage | null; reason?: string }
type ComparisonAccount = { account_id: string; opening_nav_cny: NumberValue;
  opening_stock_market_value_cny: NumberValue; closing_nav_cny: NumberValue; net_profit_cny: NumberValue;
  net_return: NumberValue; common_max_drawdown: NumberValue; account_max_drawdown: NumberValue;
  mean_stock_exposure: NumberValue; transaction_fees_cny: NumberValue }
type Comparison = { schema_version: string; state: string; start_session: string | null;
  end_session: string | null; common_sessions: number; initial_holdings_note: string; accounts: ComparisonAccount[] }
type P4Research = { stage: string; metrics: Metric[]; candidate_decision?: string | null; updated_at?: string | null }
export type P3Status = { schema_version?: string; schema?: string; observed_at: string; paper: Paper | null;
  daily?: DailyStatus | null; accounts?: Paper[]; candidate_daily?: DailyStatus | null;
  comparison?: Comparison | null; p4_research?: P4Research | null;
  research: { stage: string; trained_model_count: number; fit_count: number; runs: ModelRun[];
    metrics: Metric[]; candidate_decision?: string | null };
  flags: { live_trading_enabled: false; broker_orders_enabled: false; online_auto_retraining: false } }

const { Text, Paragraph, Title } = Typography
const ROOT = '/api/personal-p3/'
const CONTROL = 'personal-p3-c0-signal-s0'
const CANDIDATE = 'personal-p4-m4-s1-ma60'
const accountLabels: Record<string, string> = { [CONTROL]: '控制 · C0 / S0', [CANDIDATE]: '候选 · M4 / S1 / MA60' }
const accountFiles = { 'daily.csv': '账户逐日记录', 'trades.csv': '账户成交记录', 'signals.csv': '账户信号记录' } as const
const files = { 'metrics.csv': 'P3指标', 'daily.csv': '逐日账户', 'trades.csv': '订单与成交' } as const
const stateLabels: Record<string, string> = {
  PENDING: '等待运行', WAITING: '等待运行', RUNNING: '正在运行', TRAINING: '训练中',
  PREPARING_FEATURES: '准备特征', COMPLETED: '已完成', FAILED: '失败',
  WAITING_SESSION_MARKET_DATA: '等待真实会话行情',
  WAITING_PROSPECTIVE_INTENT: '等待下一份事前意图',
}
const dailyStateLabels: Record<string, string> = {
  WAITING_REAL_CLOSE: '等待真实收盘采集', COLLECTING_ACTUAL_DAILY_DATA: '正在采集真实日线',
  SESSION_COMPLETE: '本轮处理已结束', ACCOUNT_RECONCILIATION_REQUIRED: '账户等待核对',
  RETRYING_DATA_OR_ACCOUNT: '正在重试资料或账户处理', UNKNOWN: '日更状态待核对',
  WAITING_SOURCE: '等待行情验收',
}
const sourceReasonLabels: Record<string, string> = {
  DATA_FRESH_TARGET_DAY_ACCEPTANCE_PENDING: '当日行情尚待上游验收',
  P3_CURRENT_DAY_RAW_HFQ_OBSERVATIONS_PENDING: '当日原始价与后复权行情尚未齐备',
  UNIFIED_DAILY_ANONYMOUS_VENDOR_LOGIN_FAILED: '行情供应商登录失败，采集器将重试',
  BlockingIOError: '行情访问暂时受阻，采集器将重试',
}
const settlementReasonLabels: Record<string, string> = {
  PERSONAL_P3_PAPER_NATIVE_PREFIX_CHANGED_ORDERS: '历史订单与已确认账本不一致，等待对账',
  HELD_MARK_UNKNOWN: '持仓的收盘估值缺失，等待对账',
}
const cny = (value: NumberValue | undefined) => value == null ? '待核对' : Number(value).toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const percent = (value: NumberValue | undefined) => value == null ? '待核对' : (Number(value) * 100).toFixed(2) + '%'
const timestamp = (value?: string | null) => value ? new Date(value).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false }) + ' 上海' : '待核对'
class AuthenticationRequiredError extends Error {}
function record(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}
function numeric(value: unknown): boolean {
  return value === null || ((typeof value === 'number' || typeof value === 'string')
    && String(value).trim() !== '' && Number.isFinite(Number(value)))
}
function count(value: unknown): boolean {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}
function check(value: unknown, reason: string): asserts value {
  if (!value) throw new Error(reason)
}
export function checkedP3Status(value: unknown): P3Status {
  check(record(value) && (value.schema_version ?? value.schema) === 'qtrade.personal-p3-view.v1'
    && typeof value.observed_at === 'string' && Number.isFinite(Date.parse(value.observed_at))
    && record(value.flags) && ['live_trading_enabled', 'broker_orders_enabled', 'online_auto_retraining']
      .every(key => value.flags && (value.flags as Record<string, unknown>)[key] === false), 'P3状态或关闭标记无效')
  for (const daily of [value.daily, value.candidate_daily]) if (daily != null) {
    check(record(daily) && daily.schema_version === 'qtrade.personal-p3-daily-status.v1'
      && typeof daily.observed_at === 'string' && Number.isFinite(Date.parse(daily.observed_at))
      && typeof daily.state === 'string' && Object.hasOwn(dailyStateLabels, daily.state)
      && ['last_source_session', 'target_closed_session', 'session', 'next_session'].every(key => daily[key] == null
        || (typeof daily[key] === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(daily[key] as string)
          && Number.isFinite(Date.parse(daily[key] as string))))
      && (daily.next_collection_at == null || (typeof daily.next_collection_at === 'string'
        && Number.isFinite(Date.parse(daily.next_collection_at))))
      && ['attempted_symbols', 'observed_symbols', 'total_symbols'].every(key => daily[key] === undefined || count(daily[key])), 'P3日更状态无效')
    const { attempted_symbols: attempted, observed_symbols: observed, total_symbols: total } = daily as DailyStatus
    check(!(attempted != null && total != null && attempted > total)
      && !(observed != null && attempted != null && observed > attempted)
      && !(observed != null && total != null && observed > total), 'P3日更覆盖计数无效')
    const completed = daily.last_completed_coverage
    if (completed != null) {
      check(record(completed) && typeof completed.session === 'string'
        && /^\d{4}-\d{2}-\d{2}$/.test(completed.session) && Number.isFinite(Date.parse(completed.session))
        && typeof completed.observed_at === 'string' && Number.isFinite(Date.parse(completed.observed_at))
        && count(completed.actual_observed_symbols) && count(completed.expected_symbols)
        && Number(completed.expected_symbols) > 0
        && Number(completed.actual_observed_symbols) <= Number(completed.expected_symbols), 'P3最近完成覆盖无效')
    }
  }
  const research = value.research
  check(record(research) && typeof research.stage === 'string' && count(research.trained_model_count)
    && count(research.fit_count) && Array.isArray(research.runs) && Array.isArray(research.metrics), 'P3研究进度无效')
  for (const run of research.runs) {
    check(record(run) && typeof run.model_id === 'string' && typeof run.feature_set === 'string'
      && typeof run.algorithm === 'string' && typeof run.state === 'string' && count(run.fit_count)
      && (run.failure_reason == null || typeof run.failure_reason === 'string'), 'P3训练记录无效')
  }
  if (value.p4_research != null) {
    check(record(value.p4_research) && typeof value.p4_research.stage === 'string'
      && Array.isArray(value.p4_research.metrics)
      && (value.p4_research.candidate_decision == null || typeof value.p4_research.candidate_decision === 'string'), 'P4研究进度无效')
  }
  const p4Metrics = record(value.p4_research) ? value.p4_research.metrics as unknown[] : []
  for (const metric of [...research.metrics, ...p4Metrics]) {
    check(record(metric) && ['model_id', 'policy_id', 'evaluation_kind', 'status']
      .every(key => typeof metric[key] === 'string') && ['net_profit_cny', 'net_return', 'maximum_drawdown',
      'mean_stock_exposure', 'transaction_fees_cny'].every(key => numeric(metric[key]))
      && (metric.fills === null || count(metric.fills)), 'P3经济指标无效')
  }
  check(research.candidate_decision == null || typeof research.candidate_decision === 'string', 'P3候选结论无效')
  if (value.accounts !== undefined) {
    check(Array.isArray(value.accounts) && value.accounts.length <= 2
      && value.accounts.every(account => record(account) && typeof account.account_id === 'string'
        && Object.hasOwn(accountLabels, account.account_id))
      && new Set(value.accounts.map(account => account.account_id)).size === value.accounts.length, 'P4账户身份无效')
  }
  for (const paper of [value.paper, ...(value.accounts as unknown[] ?? [])]) if (paper !== null) {
    check(record(paper) && paper.schema_version === 'qtrade.personal-p3-paper-status.v1'
      && typeof paper.paper_enabled === 'boolean' && ['live_trading_enabled', 'broker_orders_enabled', 'online_auto_retraining']
        .every(key => paper[key] === false)
      && ['cash_cny', 'nav_cny', 'last_confirmed_nav_cny', 'net_profit_cny', 'net_return', 'max_drawdown', 'stock_market_value_cny']
        .every(key => numeric(paper[key]))
      && ['completed_real_sessions', 'frozen_intent_count', 'simulated_fill_count'].every(key => count(paper[key]))
      && record(paper.holdings) && Object.values(paper.holdings).every(value => numeric(value)
        && value !== null && Number(value) >= 0)
      && ['stock_exposure', 'mean_stock_exposure', 'transaction_fees_cny']
        .every(key => paper[key] === undefined || numeric(paper[key])), 'P3模拟账户无效')
  }
  if (value.comparison != null) {
    const comparison = value.comparison
    check(record(comparison) && comparison.schema_version === 'qtrade.personal-p4-comparison.v1'
      && ['WAITING_COMMON_SESSIONS', 'COMPLETED'].includes(String(comparison.state))
      && count(comparison.common_sessions) && typeof comparison.initial_holdings_note === 'string'
      && ['start_session', 'end_session'].every(key => comparison[key] === null
        || (typeof comparison[key] === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(comparison[key] as string)
          && Number.isFinite(Date.parse(comparison[key] as string))))
      && Array.isArray(comparison.accounts) && comparison.accounts.length <= 2, 'P4共同比较无效')
    const seen = new Set<string>()
    for (const row of comparison.accounts) {
      check(record(row) && typeof row.account_id === 'string' && Object.hasOwn(accountLabels, row.account_id)
        && !seen.has(row.account_id) && ['opening_nav_cny', 'opening_stock_market_value_cny', 'closing_nav_cny',
          'net_profit_cny', 'net_return', 'common_max_drawdown', 'account_max_drawdown', 'mean_stock_exposure',
          'transaction_fees_cny'].every(key => numeric(row[key])), 'P4共同比较账户无效')
      seen.add(row.account_id)
    }
    check(comparison.state !== 'COMPLETED' || (Number(comparison.common_sessions) > 0 && seen.size === 2
      && typeof comparison.start_session === 'string' && typeof comparison.end_session === 'string'
      && comparison.start_session <= comparison.end_session), 'P4共同会话尚未完成')
  }
  return value as P3Status
}

async function request<T>(path: string, read: (response: Response) => Promise<T>): Promise<T> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), 10000)
  try {
    const response = await fetch(ROOT + path, { method: 'GET', cache: 'no-store',
      credentials: 'same-origin', signal: controller.signal })
    if (response.status === 401) throw new AuthenticationRequiredError('登录后查看模型与模拟账户')
    if (!response.ok) throw new Error(response.status === 404 ? '当前工件尚未生成' : '读取失败，HTTP ' + response.status)
    return await read(response)
  } catch (error) {
    if (record(error) && error.name === 'AbortError') throw new Error('P3读取超时，请重试')
    throw error
  } finally { clearTimeout(timer) }
}

function reason(value: unknown): string {
  if (value == null) return ''
  if (typeof value === 'string') return value
  if (record(value)) return [value.reason, value.detail, value.session, value.instrument]
    .filter(item => typeof item === 'string').join(' · ') || JSON.stringify(value)
  return String(value)
}

function accountSettlement(paper: Paper | undefined, daily: DailyStatus | null | undefined,
  target: string | null | undefined, published: string | null | undefined) {
  const block = paper?.operational_block
  const last = paper?.last_processed_session
  if (!paper) return { label: '等待账户发布' }
  if (block || (daily?.state === 'ACCOUNT_RECONCILIATION_REQUIRED'
    && target != null && daily.target_closed_session === target && (!last || last < target))) {
    const code = record(block) && typeof block.reason === 'string' ? block.reason : ''
    const session = record(block) && typeof block.session === 'string' ? block.session : target
    const detail = Object.hasOwn(settlementReasonLabels, code)
      ? settlementReasonLabels[code] : '结算资料需要核对'
    return { label: '对账受阻', color: 'orange', detail: [session, detail].filter(Boolean).join(' · ') }
  }
  if (!target) return { label: '结算目标待核对' }
  if (last && last >= target) return { label: '已结算', color: 'green' }
  if (published && published >= target) return { label: '行情已发布，待结算', color: 'blue' }
  return { label: '等待行情发布' }
}

function CloseAccounts({ status, target, published, matchingPool }: {
  status: P3Status; target?: string | null; published?: string | null; matchingPool: boolean
}) {
  return <Row gutter={[12, 12]} style={{ marginTop: 12 }} aria-label="两账户收盘结算">
    {Object.entries(accountLabels).map(([accountId, label]) => {
      const paper = status.accounts?.find(account => account.account_id === accountId)
      const isControl = accountId === CONTROL
      const daily = isControl ? status.daily : status.candidate_daily
      const settlement = accountSettlement(paper, daily, target, isControl || matchingPool ? published : null)
      const last = paper?.last_processed_session
      const next = paper?.next_action?.session
      const frozen = paper?.next_action?.intent_generated_at
      const knownFreeze = typeof frozen === 'string' && Number.isFinite(Date.parse(frozen))
      return <Col key={accountId} xs={24} lg={12}>
        <Card size="small" title={label} style={{ height: '100%' }}
          extra={<Tag color={settlement.color}>{settlement.label}</Tag>}>
          <Descriptions size="small" column={1} colon={false} items={[
            { key: 'day', label: '最后确认交易日', children: last || '待首次结算' },
            { key: 'nav', label: '该日确认净值', children: last && paper?.last_confirmed_nav_cny != null
              ? cny(paper.last_confirmed_nav_cny) + ' 元' : '待核对' },
            { key: 'intent', label: '冻结意图', children: next && (!last || next > last)
              ? next + ' 执行 · ' + (knownFreeze ? timestamp(frozen) : '冻结时间待核对') : '等待下一份事前意图' },
            ...(last ? [{ key: 'csv', label: '账户 CSV',
              children: paper?.csv_through_session === last ? '已发布至 ' + last : '与最后确认交易日的对齐待核对' }]
              : []),
          ]} />
          {settlement.detail && <Text type="warning">{settlement.detail}</Text>}
        </Card>
      </Col>
    })}
  </Row>
}

function MetricResults({ metrics }: { metrics: Metric[] }) {
  return <Table<Metric> rowKey={row => [row.model_id, row.policy_id, row.evaluation_kind].join('-')} size="small" pagination={false} dataSource={metrics} scroll={{ x: 1080 }} locale={{ emptyText: '等待实际经济结果' }} columns={[
    { title: '模型 / 组合', key: 'identity', render: (_, row) => row.model_id + ' / ' + row.policy_id },
    { title: '评价窗口', dataIndex: 'evaluation_kind' }, { title: '净收益（元）', dataIndex: 'net_profit_cny', render: cny },
    { title: '净收益率', dataIndex: 'net_return', render: percent }, { title: '最大回撤', dataIndex: 'maximum_drawdown', render: percent },
    { title: '平均股票暴露', dataIndex: 'mean_stock_exposure', render: percent },
    { title: '费用（元）', dataIndex: 'transaction_fees_cny', render: cny }, { title: '成交笔数', dataIndex: 'fills', render: value => value ?? '待核对' },
    { title: '结果状态', dataIndex: 'status' },
  ]} />
}

export default function PersonalP3Research({ onPaperStateChange, onAuthenticationRequired }: {
  onPaperStateChange?: (state: PaperViewState) => void
  onAuthenticationRequired?: () => void
}) {
  const [status, setStatus] = useState<P3Status | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [downloadMessage, setDownloadMessage] = useState('')
  const [downloadBusy, setDownloadBusy] = useState(false)
  const [selectedAccount, setSelectedAccount] = useState(CONTROL)
  const mounted = useRef(false)
  const latestRequest = useRef(0)
  const refresh = useCallback(async () => {
    const requestId = ++latestRequest.current
    try {
      const next = checkedP3Status(await request('status', response => response.json()))
      if (mounted.current && requestId === latestRequest.current) {
        setStatus(next); setError('')
        onPaperStateChange?.((next.accounts ?? [next.paper]).some(account => account?.paper_enabled) ? 'enabled' : 'disabled')
      }
    } catch (error) {
      if (mounted.current && requestId === latestRequest.current) {
        setStatus(null); setError(error instanceof Error ? error.message : 'P3状态读取失败')
        onPaperStateChange?.('unknown')
        if (error instanceof AuthenticationRequiredError) onAuthenticationRequired?.()
      }
    } finally { if (mounted.current && requestId === latestRequest.current) setLoading(false) }
  }, [onPaperStateChange, onAuthenticationRequired])
  useEffect(() => {
    mounted.current = true
    const initial = setTimeout(() => { void refresh() }, 0)
    const timer = setInterval(() => { void refresh() }, 20000)
    return () => { mounted.current = false; latestRequest.current += 1; clearTimeout(initial); clearInterval(timer) }
  }, [refresh])
  async function download(name: keyof typeof files) {
    const label = files[name]
    setDownloadBusy(true); setDownloadMessage('')
    try {
      const blob = await request(name, response => response.blob())
      const url = URL.createObjectURL(blob)
      const anchor = document.createElement('a')
      anchor.href = url; anchor.download = 'p3_' + name
      anchor.click()
      setTimeout(() => URL.revokeObjectURL(url), 0)
      setDownloadMessage(label + '已下载')
    } catch (error) {
      setDownloadMessage(label + '下载失败，' + (error instanceof Error ? error.message : '请重试'))
      if (error instanceof AuthenticationRequiredError) onAuthenticationRequired?.()
    } finally { setDownloadBusy(false) }
  }
  const multiAccount = status?.accounts !== undefined
  const candidateSelected = multiAccount && selectedAccount === CANDIDATE
  const daily = candidateSelected ? status?.candidate_daily : status?.daily
  const waitingClosedSource = candidateSelected && daily?.state === 'WAITING_REAL_CLOSE'
    && daily.target_closed_session && (!daily.last_source_session || daily.target_closed_session > daily.last_source_session)
  const nextPendingSession = daily?.next_session && daily.target_closed_session
    && daily.next_session <= daily.target_closed_session
    && (!daily.last_source_session || daily.next_session > daily.last_source_session) ? daily.next_session : null
  const waitingSession = waitingClosedSource ? nextPendingSession ?? daily.target_closed_session : null
  const source = status?.daily
  const candidateStatus = status?.candidate_daily
  const publishedSource = source?.last_completed_coverage?.session ?? source?.last_source_session
  const targetClose = source?.target_closed_session ?? candidateStatus?.target_closed_session
  const candidatePool = candidateStatus?.total_symbols ?? candidateStatus?.last_completed_coverage?.expected_symbols
  const sourcePool = source?.total_symbols ?? source?.last_completed_coverage?.expected_symbols
  const sourcePoolMatches = candidatePool == null || sourcePool == null || candidatePool === sourcePool
  const sharedDaily = waitingSession && (source?.session ?? source?.target_closed_session) === waitingSession
    && sourcePoolMatches ? source : null
  const sharedPublished = waitingSession != null && sourcePoolMatches && publishedSource != null
    && publishedSource >= waitingSession
  const collectionDaily = sharedDaily ?? (sharedPublished ? source : daily)
  const collectionSession = !waitingSession || collectionDaily?.session === waitingSession ? collectionDaily?.session : null
  let collectionState = dailyStateLabels[daily?.state || 'UNKNOWN']
  if (waitingSession) {
    collectionState = '等待共享来源发布'
    if (sharedPublished) collectionState = '共享来源已发布，等待候选处理'
    else if (sharedDaily?.state === 'COLLECTING_ACTUAL_DAILY_DATA') collectionState = '共享行情正在采集'
    else if (sharedDaily?.state === 'RETRYING_DATA_OR_ACCOUNT') collectionState = '共享行情正在重试'
    else if (sharedDaily?.state === 'WAITING_SOURCE') collectionState = dailyStateLabels.WAITING_SOURCE
  }
  const sourceReason = collectionDaily?.reason
  const collectionReason = !sharedPublished && sourceReason && Object.hasOwn(sourceReasonLabels, sourceReason)
    ? sourceReasonLabels[sourceReason] : null
  const coverageKnown = collectionDaily?.attempted_symbols != null && collectionDaily.observed_symbols != null
    && collectionDaily.total_symbols != null && collectionDaily.total_symbols > 0 && collectionSession != null
  const completedCoverage = collectionDaily?.last_completed_coverage ?? daily?.last_completed_coverage
  const showCompletedCoverage = !coverageKnown && completedCoverage != null
  const showCompletedSession = collectionDaily?.state === 'WAITING_REAL_CLOSE' || showCompletedCoverage
  const completedSessionLabel = candidateSelected ? '最近完成来源会话' : '最近完成会话'
  const collectionSessionLabel = showCompletedSession ? completedSessionLabel : '本轮采集会话'
  const coverageIncomplete = coverageKnown
    ? collectionDaily!.observed_symbols! < collectionDaily!.total_symbols!
    : completedCoverage != null && completedCoverage.actual_observed_symbols < completedCoverage.expected_symbols
  const paper = multiAccount ? status?.accounts?.find(account => account.account_id === selectedAccount) : status?.paper
  const comparison = status?.comparison
  const exposure = paper?.nav_cny == null ? null : paper.stock_exposure ?? (Number(paper.nav_cny) > 0
    && paper.stock_market_value_cny != null ? Number(paper.stock_market_value_cny) / Number(paper.nav_cny) : null)
  const block = reason(paper?.operational_block)
  const nextSession = paper?.next_execution_session ?? paper?.next_action?.session
  const holdings = Object.entries(paper?.holdings ?? {}).filter(([, quantity]) => Number(quantity) > 0)
    .map(([instrument, quantity]) => ({ instrument, quantity }))
  return <Card className="personal-card" title={multiAccount ? 'P3/P4 · 模型研究与双账户模拟' : 'P3 · 模型研究与前向模拟'} extra={<Button size="small" loading={loading} onClick={() => { setLoading(true); void refresh() }}>刷新P3状态</Button>}>
    {error && <Alert type="warning" showIcon title={error} action={<Button size="small" onClick={() => { setLoading(true); void refresh() }}>重试P3状态</Button>} />}
    {!status && loading && <Spin description="读取P3状态"><div style={{ minHeight: 70 }} /></Spin>}
    {status && <>
      <Space wrap style={{ marginBottom: 16 }}><Tag color={paper?.paper_enabled ? 'blue' : 'default'}>{paper?.paper_enabled ? '研究模拟盘已启用' : '研究模拟盘未启用'}</Tag>
        <Text type="secondary">状态观察 {timestamp(status.observed_at)}</Text></Space>
      <Title level={4}>{multiAccount && selectedAccount === CANDIDATE ? 'P4候选日更采集' : 'P3日更采集'}</Title>
      <Paragraph type="secondary">交易日16:30（上海）起采集已完成收盘，随后结算模拟账户并生成下一会话信号。</Paragraph>
      <Descriptions size="small" column={{ xs: 1, md: 2, xl: 4 }} colon={false} items={[
        { key: 'daily-state', label: '采集状态', children: collectionState },
        { key: 'daily-observed', label: sharedDaily || sharedPublished ? '共享来源状态观察' : '日更状态观察', children: timestamp(collectionDaily?.observed_at) },
        { key: 'daily-target', label: '采集目标收盘', children: (multiAccount ? targetClose : daily?.target_closed_session) || '待核对' },
        ...(multiAccount ? [{ key: 'published-source', label: '共享行情已发布至', children: publishedSource || '待核对' }] : []),
        { key: 'daily-last', label: candidateSelected ? '候选已处理来源会话' : '已处理来源会话', children: daily?.last_source_session || '待核对' },
        { key: 'daily-session', label: collectionSessionLabel,
          children: showCompletedSession ? completedCoverage?.session || '待核对' : collectionSession || '暂无本轮采集回执' },
        { key: 'daily-next', label: '计划采集时间', children: timestamp(daily?.next_collection_at) },
        { key: 'daily-coverage', label: coverageKnown ? '本轮标的覆盖' : '最近完成标的覆盖', children: coverageKnown
          ? '已观测 ' + collectionDaily!.observed_symbols + ' / ' + collectionDaily!.total_symbols + ' 只，已尝试 ' + collectionDaily!.attempted_symbols + ' / ' + collectionDaily!.total_symbols + ' 只'
          : completedCoverage ? '实得 ' + completedCoverage.actual_observed_symbols + ' / ' + completedCoverage.expected_symbols + ' 只，未知 ' + (completedCoverage.expected_symbols - completedCoverage.actual_observed_symbols) + ' 只'
          : '覆盖待核对' },
        ...(showCompletedCoverage ? [{ key: 'daily-completed-observed', label: '最近完成覆盖观察',
          children: timestamp(completedCoverage.observed_at) }] : []),
      ]} />
      {collectionReason && <Text type="warning">{collectionReason}</Text>}
      {coverageIncomplete && <Paragraph type="warning">部分标的尚未确认，未知资料继续保留。</Paragraph>}
      {multiAccount && <CloseAccounts status={status} target={targetClose} published={publishedSource} matchingPool={sourcePoolMatches} />}
      <Divider />
      {multiAccount && <Space wrap style={{ marginBottom: 16 }}><Text>研究账户</Text><Select aria-label="研究账户" value={selectedAccount}
        style={{ minWidth: 235 }} disabled={downloadBusy} onChange={setSelectedAccount}
        options={Object.entries(accountLabels).map(([value, label]) => ({ value, label }))} /></Space>}
      {paper ? <>
        <Title level={4}>日频延迟结算模拟</Title>
        <Paragraph type="secondary">{paper.strategy_label || 'P3研究对照'} · 虚拟资金3万元 · 费用与滑点为研究情景</Paragraph>
        <Row gutter={[12, 12]}>
          <Col xs={12} lg={6}><MetricCard title="模拟账户净值" value={cny(paper.nav_cny)} suffix={paper.nav_cny == null ? undefined : '元'} /></Col>
          <Col xs={12} lg={6}><MetricCard title="模拟累计净收益" value={cny(paper.net_profit_cny)} suffix={paper.net_profit_cny == null ? undefined : '元'} note={percent(paper.net_return)} /></Col>
          <Col xs={12} lg={6}><MetricCard title="模拟现金" value={cny(paper.cash_cny)} suffix="元" /></Col>
          <Col xs={12} lg={6}><MetricCard title="模拟最大回撤" value={percent(paper.max_drawdown)} /></Col>
        </Row>
        {paper.nav_cny == null && <Alert type="warning" showIcon title="当前持仓估值待核对" description={'上次确认净值 ' + cny(paper.last_confirmed_nav_cny) + ' 元'} style={{ marginTop: 12 }} />}
        <Descriptions size="small" column={{ xs: 1, md: 2, xl: 4 }} colon={false} style={{ marginTop: 18 }} items={[
          ...(paper.account_id ? [{ key: 'account-id', label: '账户ID', children: paper.account_id }] : []),
          { key: 'start', label: '模拟起始会话', children: paper.start_session || '等待首个可执行会话' },
          { key: 'sessions', label: '已完成真实会话', children: paper.completed_real_sessions + ' 个' },
          { key: 'intents', label: '已冻结事前意图', children: paper.frozen_intent_count + ' 份' },
          { key: 'fills', label: '模拟成交', children: paper.simulated_fill_count + ' 笔' },
          { key: 'last', label: '最近处理会话', children: paper.last_processed_session || '等待首次结算' },
          { key: 'market', label: '最新有效行情', children: paper.latest_valid_market_session || '待核对' },
          { key: 'signal', label: '最近信号生成', children: timestamp(paper.latest_signal_generated_at) },
          { key: 'next', label: '下一执行会话', children: nextSession || '等待下一份事前意图' },
          { key: 'model', label: '模拟模型', children: paper.model_ids?.join('、') || paper.model?.model_id || '待核对' },
          { key: 'policy', label: '组合规则', children: paper.policy ? paper.policy.policy_id + ' · 最多' + paper.policy.slots + '只'
            + (paper.policy.market_filter ? ' · MA60目标50%/25%' : '') : '待核对' },
          { key: 'value', label: '股票市值', children: cny(paper.stock_market_value_cny) + ' 元' },
          { key: 'exposure', label: '当前股票暴露', children: percent(exposure) },
          { key: 'mean-exposure', label: '平均股票暴露', children: percent(paper.mean_stock_exposure) },
          { key: 'fees', label: '累计交易费用', children: paper.transaction_fees_cny == null ? '待核对' : cny(paper.transaction_fees_cny) + ' 元' },
          { key: 'risk', label: '风险状态', children: paper.risk?.halted ? '已停止新增风险，等待人工核对' : paper.risk?.stop_new ? '停止新增风险' : '持续监测' },
          { key: 'stop-reason', label: '停买原因', children: reason(paper.risk?.reason)
            || (paper.risk?.halted ? '风险HALT，恢复须人工操作和成功对账' : paper.risk?.stop_new ? '风险阈值停止新增'
              : block ? '资料或账户操作受阻，等待核对' : '未记录停买') },
        ]} />
        {paper.next_action?.state && <Paragraph>{stateLabels[paper.next_action.state] || paper.next_action.state}{paper.next_action.reason ? ' · ' + paper.next_action.reason : ''}</Paragraph>}
        {block && <Alert type="warning" showIcon title="模拟账户操作受阻" description={block} />}
        <Table rowKey="instrument" size="small" pagination={false} dataSource={holdings} locale={{ emptyText: '当前模拟账户空仓' }} columns={[
          { title: '模拟持仓', dataIndex: 'instrument' }, { title: '登记股数', dataIndex: 'quantity' },
        ]} />
        {!!paper.latest_execution_rejections?.length && <Alert type="warning" showIcon title="最近执行拒绝" description={paper.latest_execution_rejections.map((row, index) => <div key={index}>{[row.session, row.instrument, row.rejection].filter(Boolean).join(' · ')}</div>)} />}
        {multiAccount && <Space wrap style={{ marginTop: 12 }}>{Object.entries(accountFiles).map(([name, label]) => <Button key={name}
          href={ROOT + 'accounts/' + selectedAccount + '/' + name}
          download={selectedAccount + '-' + name}>下载{label}</Button>)}</Space>}
      </> : <Empty description="独立研究模拟账户尚未建立" />}
      {multiAccount && <>
        <Divider />
        <Title level={4}>共同日期比较</Title>
        <Paragraph type="secondary">{comparison?.initial_holdings_note || '候选从实际首日空仓起步，控制账户在共同比较起点可能已有持仓，起始股票市值待共同日期账本核对。'}</Paragraph>
        {comparison?.state === 'COMPLETED' ? <>
          <Paragraph>{comparison.start_session} 至 {comparison.end_session} · {comparison.common_sessions} 个共同会话</Paragraph>
          <Paragraph type="secondary">区间收益以各账户共同起点前的实际净值为分母。共同区间回撤与账户完整高水位回撤分别列示。</Paragraph>
          <Table<ComparisonAccount> rowKey="account_id" size="small" pagination={false} scroll={{ x: 1260 }} dataSource={comparison.accounts} columns={[
            { title: '账户', dataIndex: 'account_id', render: value => accountLabels[value] },
            { title: '起点净值（元）', dataIndex: 'opening_nav_cny', render: cny },
            { title: '起点股票市值（元）', dataIndex: 'opening_stock_market_value_cny', render: cny },
            { title: '期末净值（元）', dataIndex: 'closing_nav_cny', render: cny },
            { title: '区间净收益（元）', dataIndex: 'net_profit_cny', render: cny },
            { title: '区间收益率', dataIndex: 'net_return', render: percent },
            { title: '共同区间回撤', dataIndex: 'common_max_drawdown', render: percent },
            { title: '账户完整回撤', dataIndex: 'account_max_drawdown', render: percent },
            { title: '区间平均股票暴露', dataIndex: 'mean_stock_exposure', render: percent },
            { title: '区间费用（元）', dataIndex: 'transaction_fees_cny', render: cny },
          ]} />
        </> : <Empty description="共同日期结果待观察，等待两个账户完成相同真实会话" />}
      </>}
      <Divider />
      <Space wrap><Title level={4} style={{ margin: 0 }}>模型训练</Title><Tag>{stateLabels[status.research.stage] || status.research.stage}</Tag>
        <Text>已训练 {status.research.trained_model_count} 组 · 实际拟合 {status.research.fit_count} 次</Text></Space>
      <Table<ModelRun> rowKey={row => row.model_id + row.started_at} size="small" pagination={false} dataSource={status.research.runs} style={{ marginTop: 12 }} scroll={{ x: 720 }} locale={{ emptyText: '等待本批训练任务' }} columns={[
        { title: '模型', dataIndex: 'model_id' }, { title: '特征', dataIndex: 'feature_set' }, { title: '算法', dataIndex: 'algorithm' },
        { title: '阶段', dataIndex: 'state', render: value => stateLabels[value] || value }, { title: '拟合次数', dataIndex: 'fit_count' },
        { title: '开始 / 完成（上海）', key: 'clocks', render: (_, row) => <><div>{timestamp(row.started_at)}</div>{row.completed_at && <div>{timestamp(row.completed_at)}</div>}</> },
        { title: '失败原因', dataIndex: 'failure_reason', render: value => value || '—' },
      ]} />
      <Title level={4} style={{ marginTop: 20 }}>候选历史评估</Title>
      <Paragraph type="secondary">2025验证与2026已观察历史按各自窗口比较。候选结论依据共同P3组合的费后路径。</Paragraph>
      <MetricResults metrics={status.research.metrics} />
      {status.research.candidate_decision && <Paragraph strong style={{ marginTop: 16 }}>{status.research.candidate_decision}</Paragraph>}
      {status.p4_research && <>
        <Title level={4} style={{ marginTop: 20 }}>P4简单因子同规则对照</Title>
        <Paragraph type="secondary">2025与2026均为已观察历史，动量20、反转5与M4按同一S1/MA60合同评估。后续效果随新增真实会话观察。</Paragraph>
        <Tag>{stateLabels[status.p4_research.stage] || status.p4_research.stage}</Tag>
        <MetricResults metrics={status.p4_research.metrics} />
        {status.p4_research.candidate_decision && <Paragraph strong style={{ marginTop: 16 }}>{status.p4_research.candidate_decision}</Paragraph>}
      </>}
      <Space wrap style={{ marginTop: 12 }}>{Object.entries(files).map(([name, label]) => <Button key={name} href={ROOT + name} disabled={downloadBusy} onClick={event => { event.preventDefault(); void download(name as keyof typeof files) }}>下载{label}</Button>)}</Space>
      {downloadMessage && <Paragraph role="status" style={{ marginTop: 10 }}>{downloadMessage}</Paragraph>}
    </>}
  </Card>
}
