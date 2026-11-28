import { useEffect, useState } from 'react'
import { Alert, Button, Card, Descriptions, Space, Typography } from 'antd'
import { dailyProgressView, loadDailyDataStatus } from '../api/dataService'
import type { DailyDataStatus } from '../api/dataService'

const serviceLabels: Record<string, string> = { INITIALIZING: '初始化', WAITING: '等待下一会话',
  RUNNING: '采集中', RETRY_WAIT: '等待重试', BLOCKED: '已阻塞', STOPPED: '已停止',
  WAITING_VENDOR: '等待供应商会话', WAITING_SOURCE: '等待目标日行情',
  WAITING_DAILY_BUDGET: '等待次日请求额度', BLOCKED_PROVIDER_OR_TRANSPORT_STOP: '供应商或传输已停止',
  WAITING_CALENDAR_VERSION: '等待日历版本', WAITING_RETIRED_POLICY_VERSION: '等待退休股年度政策' }
const dataLabels = { CURRENT: '合格尾日已覆盖最新应完日', BEHIND_TARGET: '合格尾日落后',
  NO_QUALIFIED_CURRENT: '尚无合格版本', UNVERIFIED: '数据身份未核验',
  CALENDAR_UNAVAILABLE: '最新应完成日未知' }
const phases: Record<string, { label: string; countLabel: string }> = {
  SECURITY_METADATA: { label: '证券资料采集', countLabel: '证券资料完成（含基准）' },
  IN_PROGRESS: { label: '原始／复权日线采集', countLabel: '行情数据对请求完成（含基准）' },
  BLOCKED: { label: '日线采集受阻', countLabel: '行情数据对请求完成（含基准）' },
  READY_FOR_SEAL: { label: '行情待封存', countLabel: '行情数据对请求完成（含基准）' },
  READY_FOR_AUDIT: { label: '行情已封存，待独立验收', countLabel: '行情数据对请求完成（含基准）' },
  QUALIFIED: { label: '日线独立验收通过', countLabel: '行情数据对请求完成（含基准）' },
}
function count(value: unknown) { return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? String(value) : '未知' }
function percent(value: number) { return (value * 100).toFixed(3) + '%' }

export function UnifiedDailyStatus() {
  const [sample, setSample] = useState<{ value: DailyDataStatus; receivedAt: number } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [clock, setClock] = useState(0)
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    let active = true
    let request: AbortController | null = null
    let timeout: ReturnType<typeof setTimeout> | undefined
    const refresh = async () => {
      setClock(Date.now())
      if (request) return
      request = new AbortController()
      timeout = setTimeout(() => request?.abort(), 10_000)
      try {
        const value = await loadDailyDataStatus(request.signal)
        if (active) { setSample({ value, receivedAt: Date.now() }); setError(null) }
      } catch (reason) {
        if (active) { setSample(null); setError(reason instanceof Error ? reason.message : '数据服务不可用') }
      } finally { clearTimeout(timeout); request = null }
    }
    const initial = setTimeout(() => void refresh(), 0)
    const interval = setInterval(() => void refresh(), 10_000)
    return () => { active = false; clearTimeout(initial); clearInterval(interval); clearTimeout(timeout); request?.abort() }
  }, [revision])
  const value = sample?.value
  const quality = value?.current?.current_session_quality
  const progressView = dailyProgressView(value)
  const progress = progressView.current
  const phase = typeof progress?.phase === 'string' ? progress.phase : null
  const age = value?.heartbeat.age_seconds === null || value?.heartbeat.age_seconds === undefined ? null
    : value.heartbeat.age_seconds + Math.max(0, clock - (sample?.receivedAt ?? clock)) / 1000
  const fresh = value?.heartbeat.state === 'FRESH' && age !== null && age <= (value.heartbeat.ttl_seconds ?? 0)
  const healthy = fresh && value?.data_state === 'CURRENT' && value.issues.length === 0
    && ['WAITING', 'RUNNING'].includes(value.health?.state ?? '')
    && value.health?.consecutive_failures === 0
    && quality?.passed === true
  const heartbeat = !value || value.heartbeat.state === 'UNKNOWN' ? '未知' : fresh ? '实时' : '陈旧'
  return <Card size="small" title="统一股票日线数据" extra={<Button size="small" onClick={() => {
    setSample(null); setRevision(previous => previous + 1)
  }}>刷新数据服务</Button>}>
    <Space orientation="vertical" style={{ width: '100%' }}>
      <Alert showIcon type={healthy ? 'success' : 'warning'} title={error ? `数据服务不可用：${error}`
        : value ? `${serviceLabels[value.health?.state ?? ''] ?? '状态未知'} · 心跳${heartbeat} · ${dataLabels[value.data_state]}` : '数据服务状态未知，等待读取'} />
      {value && <Descriptions size="small" column={{ xs: 1, sm: 2 }} items={[
        { key: 'heartbeat', label: '心跳 / TTL', children: `${heartbeat} · ${age === null ? '未知' : Math.floor(age) + ' 秒'} / ${value.heartbeat.ttl_seconds ?? '未知'} 秒` },
        { key: 'target', label: '本次采集目标日', children: value.health?.target_day ?? '无当前目标 / 未知' },
        { key: 'expected', label: '最新应完成日', children: value.health?.expected_complete_day ?? '未知' },
        { key: 'end', label: '已验收数据尾日', children: value.current?.data_end ?? '无合格版本' },
        { key: 'universe', label: '统一股票数（计划）', children: count(value.catalog?.universe_count ?? value.health?.progress.planned_stock_count) },
        { key: 'directory', label: '完整股票目录（含非计划）', children: count(value.catalog?.directory_count ?? value.health?.progress.directory_stock_count) },
        { key: 'qualified', label: '合格版本目录股票数', children: count(value.current?.universe_count) },
        { key: 'phase', label: '当前采集阶段', children: phases[phase ?? '']?.label ?? '未知阶段' },
        { key: 'pairs', label: phases[phase ?? '']?.countLabel ?? '当前阶段完成数（口径未知）', children: `${count(progress?.completed)} / ${count(progress?.total)}；失败 ${count(progress?.failed)}` },
        ...(!progress ? [{ key: 'reported', label: '最近报告进度（不代表本次目标）', children: `${count(progressView.lastReported?.completed)} / ${count(progressView.lastReported?.total)}；日期 ${progressView.reportedDay ?? '未绑定'}` }] : []),
        { key: 'raw', label: 'Raw / HFQ 分项成功与失败', children: '未知（服务未分项发布）' },
        { key: 'qualification', label: '尾日股票资格', children: `候选 ${count(value.current?.daily_counts?.candidates)} / 可评分 ${count(value.current?.daily_counts?.score_eligible)} / 可买 ${count(value.current?.daily_counts?.buy_eligible)} / 可卖 ${count(value.current?.daily_counts?.sell_eligible)}` },
        { key: 'version', label: '合格版本', children: value.current?.version_id ?? '尚未发布' },
        { key: 'failures', label: '当前连续失败', children: count(value.health?.consecutive_failures) },
        { key: 'error', label: '最近错误记录', children: value.health?.last_error ? `${value.health.last_error.code} · ${value.health.last_error.at}` : '未报告' },
        { key: 'issues', label: '读取核对', children: value.issues.join('；') || '三份公开状态及版本绑定一致' },
      ]} />}
      {value?.current && <Alert showIcon type={quality ? 'info' : 'warning'}
        title={quality ? `尾日日质量通过预声明 ${percent(quality.minimum_fraction)} 门槛，允许明确排除的日缺口` : '尾日日质量未提供，缺口未知'}
        description={quality ? `候选 ${quality.candidate_count}；已观察源状态 ${quality.source_status_observed_count}（${percent(quality.source_status_observation_fraction)}）；有效 raw/HFQ 价格或明确停牌 ${quality.price_pair_or_confirmed_suspension_count}（${percent(quality.price_pair_or_suspension_fraction)}，其中停牌 ${quality.suspended_count}）；缺源状态 ${quality.missing_status_count}，缺价格依据 ${quality.missing_price_basis_count}。全部源请求成功不等于每只股票都有价格；未知股票按当日资格明确排除，不补价。` : '当前版本未披露此项计数与比例，不推断为全股票有价。'} />}
      <Typography.Text type="secondary">日线按开市日 16:30 后准入，不代表盘中行情。合格版本仍含当日明确排除，股票可用性以上述资格与缺口为准。研究任务仍以所选冻结版本为准；旧观察来源按原身份保留。数据状态不授予 PAPER 或实盘权限。</Typography.Text>
    </Space>
  </Card>
}
