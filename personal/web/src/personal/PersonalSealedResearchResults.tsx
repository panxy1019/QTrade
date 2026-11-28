import { useCallback, useEffect, useRef, useState } from 'react'
import { Alert, Button, Card, Descriptions, Divider, Segmented, Space, Spin, Table, Tag, Typography } from 'antd'

const ROOT = '/research-evidence/'
const RESULT_LABELS = {
  c0_paid: 'P1 · C0 有费', native_zero: 'P1 · 原生零费', etf_benchmark: 'P1 · SH510300 买持',
  PARENT_C0: 'P2 · C0 基线', BUFFER_ONLY: 'P2 · 持仓缓冲', COST_GATE_ONLY: 'P2 · 成本准入',
  BUFFER_PLUS_COST: 'P2 · 缓冲与成本准入',
} as const
const DOWNLOADS = {
  p1_daily_comparison: ['p1-daily-comparison.csv', 'P1 逐会话对照'],
  p2_strategy_comparison: ['p2-strategy-comparison.csv', 'P2 策略对照'],
  p2_daily_attribution: ['p2-daily-attribution.csv', '现金与成交归因'],
  p2_stop_periods: ['p2-stop-periods.csv', '停止新增时段'],
  signal_quality_summary: ['signal-quality-summary.csv', '信号诊断'],
} as const
type NumberValue = number | string | null
type ResultId = keyof typeof RESULT_LABELS
type DownloadId = keyof typeof DOWNLOADS
type Pin = { path: string; bytes: number; sha256: string }
type Manifest = { schema_version: string; report: Pin; downloads: Partial<Record<DownloadId, Pin>> }
type ResultRow = { id: ResultId; status: 'VERIFIED' | 'UNAVAILABLE'; final_nav_cny: NumberValue;
  net_return: NumberValue; max_drawdown: NumberValue; fees_cny: NumberValue;
  mean_cash_fraction: NumberValue; filled_orders: number | null; no_op: boolean | null }
type StopPeriod = { kind: 'VALUATION_RECONCILIATION' | 'DRAWDOWN_RISK'; state: 'TRIGGERED' | 'NOT_TRIGGERED' | 'UNKNOWN';
  first_session: string | null; blocked_new_intents: number | null; mean_cash_fraction_before: NumberValue;
  mean_cash_fraction_after: NumberValue; reason: string | null }
type Segment = { start_session: string; end_session: string; results: ResultRow[]; stop_new_periods: StopPeriod[];
  attribution: { candidate_rows: number | null; new_buy_intents: number | null;
    filled_buy_orders: number | null; cash_or_lot_blocks: number | null } }
export type SealedReport = { schema_version: string; generated_at: string; mode: 'HISTORICAL_BACKTEST';
  all_2026_observed: true; fee_status: string; risk_status: string; live_trading_enabled: false;
  paper_admission: false; segments: Record<'valid' | 'test', Segment> }

function check(condition: unknown, reason: string): asserts condition {
  if (!condition) throw new Error(reason)
}
function record(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}
function number(value: unknown): value is NumberValue {
  return value === null || ((typeof value === 'number' || typeof value === 'string')
    && String(value).trim() !== '' && Number.isFinite(Number(value)))
}
function count(value: unknown): boolean {
  return value === null || (typeof value === 'number' && Number.isSafeInteger(value) && value >= 0)
}
function day(value: unknown): value is string {
  return typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value)
    && Number.isFinite(Date.parse(value + 'T00:00:00Z'))
    && new Date(value + 'T00:00:00Z').toISOString().slice(0, 10) === value
}
function checkedPin(value: unknown, path: string, maximum: number): Pin {
  check(record(value) && value.path === path && typeof value.bytes === 'number' && Number.isSafeInteger(value.bytes)
    && value.bytes > 0 && value.bytes <= maximum && typeof value.sha256 === 'string'
    && /^[a-f0-9]{64}$/.test(value.sha256), '固定工件路径或校验信息无效')
  return value as Pin
}
export function checkedSealedManifest(value: unknown): Manifest {
  check(record(value) && value.schema_version === 'qtrade.personal-sealed-research-manifest.v1'
    && record(value.downloads), '已封存结果清单无效')
  checkedPin(value.report, 'report-summary.json', 2 * 1024 * 1024)
  for (const [alias, pin] of Object.entries(value.downloads)) {
    check(Object.hasOwn(DOWNLOADS, alias), '下载别名未准入')
    checkedPin(pin, DOWNLOADS[alias as DownloadId][0], 16 * 1024 * 1024)
  }
  return value as Manifest
}
export function checkedSealedReport(value: unknown): SealedReport {
  check(record(value) && value.schema_version === 'qtrade.personal-sealed-research-results.v1'
    && value.mode === 'HISTORICAL_BACKTEST' && value.all_2026_observed === true
    && value.live_trading_enabled === false && value.paper_admission === false
    && value.fee_status === 'RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL'
    && value.risk_status === 'RESEARCH_SCENARIO_NOT_USER_APPROVED'
    && typeof value.generated_at === 'string' && Number.isFinite(Date.parse(value.generated_at))
    && record(value.segments), '已封存报告身份或研究情景无效')
  for (const name of ['valid', 'test']) {
    const segment = value.segments[name]
    check(record(segment) && day(segment.start_session) && day(segment.end_session)
      && segment.start_session <= segment.end_session && Array.isArray(segment.results)
      && segment.results.length === 7, '历史窗口或对照组无效')
    check(new Set(segment.results.map(row => record(row) ? row.id : null)).size === 7, '对照组身份重复')
    for (const row of segment.results) {
      check(record(row) && typeof row.id === 'string' && Object.hasOwn(RESULT_LABELS, row.id)
        && typeof row.status === 'string' && ['VERIFIED', 'UNAVAILABLE'].includes(row.status)
        && ['final_nav_cny', 'net_return', 'max_drawdown', 'fees_cny', 'mean_cash_fraction'].every(key => number(row[key]))
        && count(row.filled_orders) && (row.no_op === null || typeof row.no_op === 'boolean'), '对照指标无效')
      if (row.status === 'UNAVAILABLE') {
        check(['final_nav_cny', 'net_return', 'max_drawdown', 'fees_cny', 'mean_cash_fraction', 'filled_orders']
          .every(key => row[key] === null), '不可用指标应保留空值')
      }
    }
    check(Array.isArray(segment.stop_new_periods) && segment.stop_new_periods.length === 2
      && new Set(segment.stop_new_periods.map(row => record(row) ? row.kind : null)).size === 2, '停止新增时段无效')
    for (const row of segment.stop_new_periods) {
      check(record(row) && typeof row.kind === 'string' && ['VALUATION_RECONCILIATION', 'DRAWDOWN_RISK'].includes(row.kind)
        && typeof row.state === 'string' && ['TRIGGERED', 'NOT_TRIGGERED', 'UNKNOWN'].includes(row.state)
        && (row.first_session === null || day(row.first_session)) && count(row.blocked_new_intents)
        && number(row.mean_cash_fraction_before) && number(row.mean_cash_fraction_after)
        && (row.reason === null || typeof row.reason === 'string'), '停止新增指标无效')
    }
    const attribution = segment.attribution
    check(record(attribution) && ['candidate_rows', 'new_buy_intents', 'filled_buy_orders', 'cash_or_lot_blocks']
      .every(key => count(attribution[key])), '归因统计无效')
  }
  return value as SealedReport
}

async function readBytes(path: string, maximum: number): Promise<ArrayBuffer> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), 15000)
  try {
    const response = await fetch(ROOT + path, { method: 'GET', credentials: 'same-origin', cache: 'no-store', signal: controller.signal })
    check(response.ok, '固定工件读取失败（HTTP ' + response.status + '）')
    const raw = await response.arrayBuffer()
    check(raw.byteLength > 0 && raw.byteLength <= maximum, '固定工件大小无效')
    return raw
  } catch (error) {
    if (controller.signal.aborted) throw new Error('固定工件读取超时，请重试')
    throw error
  } finally { clearTimeout(timer) }
}
async function pinnedBytes(pin: Pin): Promise<ArrayBuffer> {
  const raw = await readBytes(pin.path, pin.bytes)
  const actual = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', raw)))
    .map(byte => byte.toString(16).padStart(2, '0')).join('')
  check(raw.byteLength === pin.bytes && actual === pin.sha256, '固定工件 SHA256 或字节数不一致')
  return raw
}
export async function readSealedResults(): Promise<{ manifest: Manifest; report: SealedReport }> {
  const manifest = checkedSealedManifest(JSON.parse(new TextDecoder().decode(await readBytes('manifest.json', 65536))))
  const report = checkedSealedReport(JSON.parse(new TextDecoder().decode(await pinnedBytes(manifest.report))))
  return { manifest, report }
}
export async function downloadSealedArtifact(manifest: Manifest, alias: DownloadId): Promise<void> {
  checkedSealedManifest(manifest)
  check(Object.hasOwn(DOWNLOADS, alias) && manifest.downloads[alias], '下载文件未列入封存清单')
  const pin = manifest.downloads[alias]!
  const raw = await pinnedBytes(pin)
  const url = URL.createObjectURL(new Blob([raw], { type: 'text/csv;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = pin.path
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
const cny = (value: NumberValue) => value === null ? '—' : Number(value).toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const percent = (value: NumberValue) => value === null ? '—' : (Number(value) * 100).toFixed(2) + '%'
const stopState = { TRIGGERED: '已触发', NOT_TRIGGERED: '本窗口未触发', UNKNOWN: '待核对' }

export default function PersonalSealedResearchResults() {
  const [loaded, setLoaded] = useState<{ manifest: Manifest; report: SealedReport } | null>(null)
  const [segment, setSegment] = useState<'valid' | 'test'>('test')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const mounted = useRef(false)
  const load = useCallback(async () => {
    setBusy(true); setLoaded(null); setError(''); setNotice('')
    try { const result = await readSealedResults(); if (mounted.current) setLoaded(result) }
    catch (failure) { if (mounted.current) setError(failure instanceof Error ? failure.message : '报告读取失败') }
    finally { if (mounted.current) setBusy(false) }
  }, [])
  useEffect(() => {
    mounted.current = true
    void Promise.resolve().then(() => { if (mounted.current) return load() })
    return () => { mounted.current = false }
  }, [load])
  async function download(alias: DownloadId) {
    if (!loaded) return
    setBusy(true); setError(''); setNotice('')
    try { await downloadSealedArtifact(loaded.manifest, alias); if (mounted.current) setNotice('已通过 SHA256 校验并下载' + DOWNLOADS[alias][1]) }
    catch (failure) { if (mounted.current) setError(failure instanceof Error ? failure.message : '下载失败') }
    finally { if (mounted.current) setBusy(false) }
  }
  const data = loaded?.report.segments[segment]
  return <Card className="personal-card personal-results" title="已封存研究结果" extra={<Button size="small" loading={busy} onClick={() => { void load() }}>重新读取</Button>}>
    {error && <Alert type="warning" showIcon title="已封存结果读取失败" description={error} action={<Button size="small" onClick={() => { void load() }}>重试</Button>} />}
    {notice && <Alert type="success" showIcon title={notice} />}
    {!loaded && busy && <Spin aria-label="正在读取封存报告" />}
    {loaded && data && <>
      <div className="personal-result-tools"><Segmented aria-label="封存研究窗口" value={segment} onChange={value => setSegment(value as 'valid' | 'test')}
        options={[{ label: '2025 验证窗口', value: 'valid' }, { label: '2026 已观察窗口', value: 'test' }]} /><Tag>历史回测</Tag></div>
      <Typography.Paragraph>历史区间 {data.start_session} 至 {data.end_session}</Typography.Paragraph>
      <Alert type="info" showIcon title="费用与风险参数为冻结研究情景，2026 为已观察历史" />
      <Table<ResultRow> size="small" rowKey="id" pagination={false} scroll={{ x: 1080 }} dataSource={data.results} style={{ marginTop: 16 }} columns={[
        { title: '对照', dataIndex: 'id', width: 190, render: (id: ResultId) => RESULT_LABELS[id] },
        { title: '期末净值（元）', dataIndex: 'final_nav_cny', render: cny },
        { title: '费后收益', dataIndex: 'net_return', render: percent },
        { title: '最大回撤', dataIndex: 'max_drawdown', render: percent },
        { title: '费用（元）', dataIndex: 'fees_cny', render: cny },
        { title: '平均现金', dataIndex: 'mean_cash_fraction', render: percent },
        { title: '成交笔数', dataIndex: 'filled_orders', render: (value: number | null) => value ?? '—' },
        { title: '状态', key: 'status', render: (_, row) => row.status === 'UNAVAILABLE' ? '不可用' : row.no_op === true ? 'NO_OP' : '已核对' },
      ]} />
      <Divider titlePlacement="left">C0 停止新增与现金归因</Divider>
      <Table<StopPeriod> size="small" rowKey="kind" pagination={false} scroll={{ x: 1000 }} dataSource={data.stop_new_periods} columns={[
        { title: '停买原因', dataIndex: 'kind', width: 180, render: (kind: StopPeriod['kind']) => kind === 'VALUATION_RECONCILIATION' ? '停牌估值待人工核对' : '回撤风险情景' },
        { title: '状态', dataIndex: 'state', render: (state: StopPeriod['state']) => stopState[state] },
        { title: '首次会话', dataIndex: 'first_session', render: (value: string | null) => value ?? '—' },
        { title: '阻断新增意图', dataIndex: 'blocked_new_intents', render: (value: number | null) => value ?? '—' },
        { title: '此前平均现金', dataIndex: 'mean_cash_fraction_before', render: percent },
        { title: '此后平均现金', dataIndex: 'mean_cash_fraction_after', render: percent },
        { title: '来源解释', dataIndex: 'reason', width: 220, render: (value: string | null) => value ?? '—' },
      ]} />
      <Descriptions size="small" column={{ xs: 1, sm: 2, lg: 4 }} colon={false} style={{ marginTop: 16 }} items={[
        { key: 'candidates', label: '候选记录', children: data.attribution.candidate_rows ?? '—' },
        { key: 'intents', label: '新增买入意图', children: data.attribution.new_buy_intents ?? '—' },
        { key: 'fills', label: '完成买入', children: data.attribution.filled_buy_orders ?? '—' },
        { key: 'blocks', label: '资金或整手阻断', children: data.attribution.cash_or_lot_blocks ?? '—' },
      ]} />
      <Space wrap style={{ marginTop: 16 }}>{(Object.keys(loaded.manifest.downloads) as DownloadId[]).map(alias =>
        <Button key={alias} size="small" disabled={busy} onClick={() => { void download(alias) }}>下载{DOWNLOADS[alias][1]}</Button>)}</Space>
      <Typography.Paragraph type="secondary" className="personal-note">报告封存时间 {loaded.report.generated_at} · 下载逐文件核对 SHA256</Typography.Paragraph>
    </>}
  </Card>
}
