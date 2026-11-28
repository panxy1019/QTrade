import { useEffect, useState } from 'react'
import { Alert, Button, Card, Empty, Input, Select, Space, Table, Tabs, theme, Typography } from 'antd'
import ChartRenderer from '../charts/ChartRenderer'
import { loadCurrentBars, loadCurrentQuality, loadCurrentSecurities, loadDailyDataStatus } from '../api/currentPlatform'
import type { BarsReply, QualityReply, SecuritiesReply, SecurityRow } from '../api/currentPlatform'
import type { DailyDataStatus } from '../api/dataService'
import { dailyProgressView } from '../api/dataService'

type Adjustment = 'raw' | 'hfq'

const serviceLabels: Record<string, string> = {
  INITIALIZING: '初始化', WAITING: '等待下一交易日更新', RUNNING: '正在采集', RETRY_WAIT: '等待重试',
  BLOCKED: '采集受阻', STOPPED: '服务已停止', WAITING_VENDOR: '等待供应商会话',
  WAITING_SOURCE: '等待目标日行情', WAITING_DAILY_BUDGET: '等待次日请求额度',
  BLOCKED_PROVIDER_OR_TRANSPORT_STOP: '供应商或传输已停止',
  WAITING_CALENDAR_VERSION: '等待日历版本', WAITING_RETIRED_POLICY_VERSION: '等待退休股年度政策',
}

const exclusionNames: Record<string, string> = {
  PRE_IPO: '尚未上市', DELISTED: '已退市', RAW_OBSERVATION_MISSING: '原始行情缺失',
  ADJUSTMENT_MISSING_OR_INVALID: '复权数据缺失或无效', FEATURE_HISTORY_INCOMPLETE: '特征历史不足',
  SUSPENDED: '停牌', ST_EXCLUDED: 'ST 排除', ST_STATUS_UNKNOWN: 'ST 状态未知',
  OPEN_AT_LIMIT_UP_BUY_BLOCK: '开盘涨停限制买入', OPEN_AT_LIMIT_DOWN_SELL_BLOCK: '开盘跌停限制卖出',
  UNKNOWN_PRECLOSE_OR_ST: '前收盘价或 ST 状态未知', TRADE_STATUS_UNKNOWN: '交易状态未知',
  RAW_OHLCV_INVALID_OR_NONTRADED: '原始行情无效或未交易',
  HFQ_RETURNED_RAW_FLAG_UNCERTIFIED: '复权标识未确认',
}
const count = (value: unknown) => typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('zh-CN') : '—'
const number = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null
const money = (value: unknown) => number(value)?.toFixed(2) ?? '—'
const eligibility = (value: boolean | null) => value === true ? '是' : value === false ? '否' : '未知'
const errorText = (error: unknown) => error instanceof Error ? error.message : '数据暂不可用'
const shanghai = (value?: string | null) => {
  if (!value || !Number.isFinite(Date.parse(value))) return '未知'
  return new Intl.DateTimeFormat('zh-CN', { timeZone: 'Asia/Shanghai', year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }).format(new Date(value))
}

function PriceChart({ bars }: { bars: BarsReply }) {
  const { token } = theme.useToken()
  const days = bars.items.map(row => row.date)
  const prices = bars.items.map(row => {
    const values = [row.open, row.close, row.low, row.high].map(number)
    return values.every(value => value !== null) ? values : null
  })
  const volumes = bars.items.map(row => number(row.volume))
  if (!days.length) return <Empty description="该范围没有日线记录" />
  return <>
    <ChartRenderer theme={token.colorBgBase === '#000' ? 'dark' : undefined} style={{ height: 430 }} option={{
      backgroundColor: 'transparent',
      animation: false, legend: { data: ['日 K', '成交量'] }, tooltip: { trigger: 'axis', axisPointer: { type: 'cross' } },
      axisPointer: { link: [{ xAxisIndex: 'all' }] },
      grid: [{ left: 64, right: 24, top: 45, height: '60%' }, { left: 64, right: 24, top: '76%', height: '15%' }],
      xAxis: [{ type: 'category', data: days, boundaryGap: true, axisLabel: { hideOverlap: true } },
        { type: 'category', gridIndex: 1, data: days, axisLabel: { show: false } }],
      yAxis: [{ scale: true }, { gridIndex: 1, scale: true }],
      dataZoom: [{ type: 'inside', xAxisIndex: [0, 1], start: 65, end: 100 }, { xAxisIndex: [0, 1], bottom: 4, start: 65, end: 100 }],
      series: [{ name: '日 K', type: 'candlestick', data: prices, itemStyle: { color: '#ef4444', color0: '#22c55e' } },
        { name: '成交量', type: 'bar', xAxisIndex: 1, yAxisIndex: 1, data: volumes }],
    }} />
    <Typography.Text type="secondary">最近 {bars.items.length} 个交易日；缺失价格保留空档。成交量为原始成交量。</Typography.Text>
  </>
}

export function PlatformDataPage() {
  const [status, setStatus] = useState<DailyDataStatus | null>(null)
  const [statusError, setStatusError] = useState<string | null>(null)
  const [input, setInput] = useState('')
  const [query, setQuery] = useState('')
  const [offset, setOffset] = useState(0)
  const [securities, setSecurities] = useState<SecuritiesReply | null>(null)
  const [securitiesVersion, setSecuritiesVersion] = useState<string | null>(null)
  const [listError, setListError] = useState<string | null>(null)
  const [selected, setSelected] = useState<SecurityRow | null>(null)
  const [selectedVersion, setSelectedVersion] = useState<string | null>(null)
  const [adjust, setAdjust] = useState<Adjustment>('raw')
  const [bars, setBars] = useState<BarsReply | null>(null)
  const [barsVersion, setBarsVersion] = useState<string | null>(null)
  const [barsError, setBarsError] = useState<string | null>(null)
  const [quality, setQuality] = useState<QualityReply | null>(null)
  const [qualityVersion, setQualityVersion] = useState<string | null>(null)
  const [qualityError, setQualityError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    let controller: AbortController | null = null
    const refresh = async () => {
      controller?.abort()
      const request = new AbortController()
      controller = request
      try {
        const value = await loadDailyDataStatus(request.signal)
        if (active && !request.signal.aborted) { setStatus(value); setStatusError(null) }
      } catch (error) {
        if (active && !request.signal.aborted) { setStatus(null); setStatusError(errorText(error)) }
      }
    }
    void refresh()
    const timer = setInterval(() => void refresh(), 15_000)
    return () => { active = false; clearInterval(timer); controller?.abort() }
  }, [])

  const candidate = status && ['CURRENT', 'BEHIND_TARGET', 'CALENDAR_UNAVAILABLE'].includes(status.data_state) ? status.current : null
  const qualified = candidate && candidate.version_id.trim() && /^\d{4}-\d{2}-\d{2}$/.test(candidate.data_end)
    && Number.isFinite(Date.parse(candidate.data_end)) && Number.isFinite(Date.parse(candidate.qualified_at))
    && Number.isSafeInteger(candidate.universe_count) && candidate.universe_count > 0 ? candidate : null
  const behind = status?.data_state === 'BEHIND_TARGET'
  const calendarUnavailable = status?.data_state === 'CALENDAR_UNAVAILABLE'
  const retained = behind || calendarUnavailable
  const qualityLabel = calendarUnavailable ? '历史版本通过，应完成日未知' : '历史版本通过，日更未追齐'
  const current = status?.data_state === 'CURRENT' ? qualified : null
  const version = current?.version_id
  const dataEnd = current?.data_end
  useEffect(() => {
    const controller = new AbortController()
    if (version && dataEnd) {
      void loadCurrentSecurities(query, offset, controller.signal).then(value => {
        if (!controller.signal.aborted) {
          if (value.data_end !== dataEnd) throw new Error('数据版本已更新，请重新查询。')
          setSecurities(value); setSecuritiesVersion(version); setListError(null)
        }
      }).catch(error => { if (!controller.signal.aborted) { setSecurities(null); setListError(errorText(error)) } })
    }
    return () => controller.abort()
  }, [version, dataEnd, query, offset])
  useEffect(() => {
    const controller = new AbortController()
    if (version && dataEnd) {
      void loadCurrentQuality(controller.signal).then(value => {
        if (!controller.signal.aborted) {
          if (value.data_end !== dataEnd) throw new Error('数据版本已更新，请重新查询。')
          setQuality(value); setQualityVersion(version); setQualityError(null)
        }
      }).catch(error => { if (!controller.signal.aborted) { setQuality(null); setQualityError(errorText(error)) } })
    }
    return () => controller.abort()
  }, [version, dataEnd])
  useEffect(() => {
    const controller = new AbortController()
    if (version && dataEnd && selected && selectedVersion === version) {
      void loadCurrentBars(selected.instrument, adjust, controller.signal).then(value => {
        if (!controller.signal.aborted) {
          if (value.data_end !== dataEnd) throw new Error('数据版本已更新，请重新查询。')
          setBars(value); setBarsVersion(version); setBarsError(null)
        }
      }).catch(error => { if (!controller.signal.aborted) { setBars(null); setBarsError(errorText(error)) } })
    }
    return () => controller.abort()
  }, [version, dataEnd, selected, selectedVersion, adjust])

  const activeSelected = current && selectedVersion === version ? selected : null
  const displayedSecurities = current && securitiesVersion === version && securities?.data_end === dataEnd ? securities : null
  const displayedQuality = current && qualityVersion === version && quality?.data_end === dataEnd ? quality : null
  const displayedBars = current && bars && barsVersion === version && bars.data_end === dataEnd && bars.instrument === activeSelected?.instrument && bars.adjust === adjust ? bars : null
  const exclusions = displayedQuality?.daily_counts.exclusion_reasons
  const exclusionEntries = exclusions && typeof exclusions === 'object' && !Array.isArray(exclusions) ? Object.entries(exclusions) : []
  const latest = displayedBars?.items.at(-1)
  const search = () => {
    const next = input.trim()
    if (next === query && offset === 0) return
    setSecurities(null); setSelected(null); setBars(null); setOffset(0); setQuery(next)
  }
  const move = (next: number) => { setSecurities(null); setSelected(null); setBars(null); setOffset(next) }
  const select = (row: SecurityRow) => { setBars(null); setBarsError(null); setSelected(row); setSelectedVersion(version ?? null) }
  const switchAdjust = (value: Adjustment) => { setBars(null); setBarsError(null); setAdjust(value) }
  const rows = displayedSecurities?.items ?? []
  const heartbeatFresh = status?.heartbeat?.state === 'FRESH'
  const progressView = dailyProgressView(status)
  const progress = progressView.current
  const progressValid = typeof progress?.completed === 'number' && Number.isSafeInteger(progress.completed)
    && typeof progress.total === 'number' && Number.isSafeInteger(progress.total)
    && progress.completed >= 0 && progress.total > 0 && progress.completed <= progress.total
  const serviceState = status?.health?.state
  const stateText = serviceLabels[serviceState ?? ''] ?? '状态未知'

  return <Space orientation="vertical" size="large" style={{ width: '100%' }}>
    <Typography.Title level={2}>数据中心</Typography.Title>
    {statusError && <Alert type="error" showIcon title={`数据状态不可用：${statusError}`} />}
    {behind && <Alert type="warning" showIcon title="日更尚未追齐" description={`最近合格版截至 ${qualified?.data_end ?? '未知'}，最新应完成日 ${status?.health?.expected_complete_day ?? '未知'}。当前行情与资格查询暂不可用；研究任务使用各自冻结数据。`} />}
    {calendarUnavailable && <Alert type="warning" showIcon title="最新应完成日未知" description={`最近合格版截至 ${qualified?.data_end ?? '未知'}，${stateText}。`} />}
    {status && !heartbeatFresh && <Alert type="warning" showIcon title={status.heartbeat?.state === 'STALE' ? '采集心跳已过期，当前运行状态未核验' : '采集心跳不可核验，当前运行状态未知'} />}
    <Card size="small"><Space wrap size="large">
      <span>{retained ? '最近合格股票池' : '统一股票池'} <strong>{qualified ? count(qualified.universe_count) : '—'}</strong> 只</span>
      <span>{retained ? '最近合格版截至' : '数据截至'} <strong>{qualified?.data_end ?? '—'}</strong></span>
      <span>质量 <strong>{qualified?.current_session_quality?.passed ? (retained ? qualityLabel : '通过') : '未知'}</strong></span>
      <span>{retained ? '最近合格日可评分' : '当日可评分'} <strong>{count(qualified?.daily_counts.score_eligible)}</strong> 只</span>
    </Space></Card>
    <Typography.Text type="secondary">日线在收盘后更新，不代表盘中实时行情。历史数据未获时点可得性认证。</Typography.Text>
    <Tabs items={[
      { key: 'market', label: '行情与证券', children: <Space orientation="vertical" style={{ width: '100%' }} size="middle">
        <Card title="证券查询">
          <div role="search" aria-label="证券搜索" style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 16 }}>
            <Input aria-label="证券代码或名称" placeholder="输入代码或名称" value={input} onChange={event => setInput(event.target.value)} onPressEnter={search} allowClear style={{ flex: '1 1 180px', minWidth: 0, maxWidth: 320 }} />
            <Button aria-label="搜索" onClick={search}>搜索</Button>
          </div>
          {listError && <Alert type="error" showIcon title={listError} />}
          <Table<SecurityRow> rowKey="instrument" size="small" dataSource={rows} pagination={false} scroll={{ x: 700, y: 340 }} locale={{ emptyText: current ? '没有匹配证券或正在加载' : '暂无可核验的当前数据' }} columns={[
            { title: '证券', render: (_, row) => <Button type="link" onClick={() => select(row)}>{row.name ?? '名称未知'} ({row.instrument})</Button> },
            { title: '上市状态', dataIndex: 'list_state', render: value => value === 'LISTED' ? '上市' : value === 'DELISTED' ? '已退市' : value === 'PRE_IPO' ? '尚未上市' : '未知' },
            { title: '交易状态', dataIndex: 'tradestatus', render: value => value === '1' ? '交易' : value === '0' ? '停牌' : '未知' },
            { title: 'ST 状态', dataIndex: 'is_st', render: value => value === '1' ? 'ST' : value === '0' ? '非 ST' : '未知' },
            { title: '可评分', dataIndex: 'score_eligible', render: value => value === true ? '是' : value === false ? '否' : '未知' },
            { title: '可买 / 可卖', render: (_, row) => `${eligibility(row.buy_eligible)} / ${eligibility(row.sell_eligible)}` },
          ]} />
          <Space wrap style={{ marginTop: 12 }}><Button disabled={!displayedSecurities || offset === 0} onClick={() => move(Math.max(0, offset - 20))}>上一页</Button><span>第 {Math.floor(offset / 20) + 1} 页 · 共 {displayedSecurities ? count(displayedSecurities.total) : '—'} 只</span><Button disabled={!displayedSecurities || offset + 20 >= displayedSecurities.total} onClick={() => move(offset + 20)}>下一页</Button></Space>
        </Card>
        <Card title={activeSelected ? `${activeSelected.name ?? '名称未知'} (${activeSelected.instrument}) · 日线` : '日线行情'} extra={<Select aria-label="复权方式" value={adjust} onChange={switchAdjust} options={[{ value: 'raw', label: '不复权' }, { value: 'hfq', label: '后复权' }]} style={{ width: 120 }} />}>
          {barsError && <Alert type="error" showIcon title={barsError} />}
          {displayedBars ? <><Space wrap><span>最近数据日 {latest?.date ?? '—'}</span><span>收盘 {money(latest?.close)}</span><span>成交量 {count(latest?.volume)}</span><span>涨停价 {money(latest?.limit_up)} / 跌停价 {money(latest?.limit_down)}（原始价格）</span></Space><PriceChart bars={displayedBars} /></> : <Empty description={activeSelected && current ? '正在加载日线或数据暂不可用' : '选择证券查看日线'} />}
          {activeSelected && <Typography.Text type="secondary">当日排除原因：{activeSelected.exclusion_reasons.length ? activeSelected.exclusion_reasons.map(reason => exclusionNames[reason] ?? reason).join('、') : '无'}</Typography.Text>}
        </Card>
      </Space> },
      { key: 'quality', label: '质量与缺口', children: <Card title="当日数据资格与缺口">
        {qualityError && <Alert type="error" showIcon title={qualityError} />}
        {displayedQuality ? <Space orientation="vertical" size="middle" style={{ width: '100%' }}>
          <div>候选 {count(displayedQuality.daily_counts.candidate)} 只 · 可评分 {count(displayedQuality.daily_counts.score_eligible)} 只 · 可买 {count(displayedQuality.daily_counts.buy_eligible)} 只 · 可卖 {count(displayedQuality.daily_counts.sell_eligible)} 只</div>
          <div>有价格依据或确认停牌 {count(displayedQuality.current_session_quality.price_pair_or_confirmed_suspension_count)} 只 · 确认停牌 {count(displayedQuality.current_session_quality.suspended_count)} 只 · 状态缺失 {count(displayedQuality.current_session_quality.missing_status_count)} 只 · 价格依据缺失 {count(displayedQuality.current_session_quality.missing_price_basis_count)} 只</div>
          <Typography.Text type="secondary">以下原因可能重叠，数量不可相加；上市前、退市后、停牌和原始缺失均不补价。</Typography.Text>
          <Table rowKey="reason" size="small" pagination={false} dataSource={exclusionEntries.map(([reason, value]) => ({ reason, label: exclusionNames[reason] ?? reason, value }))} columns={[{ title: '排除原因', dataIndex: 'label' }, { title: '数量', dataIndex: 'value', render: value => count(value) }]} />
        </Space> : <Empty description="质量信息暂不可核验" />}
      </Card> },
      { key: 'updates', label: '更新记录', children: <Card title="最近一次合格更新"><Space orientation="vertical">
        <span>最近合格版截至：{qualified?.data_end ?? '未知'}</span><span>验收时间：{shanghai(qualified?.qualified_at)}（上海时间）</span><span>采集状态：{status ? (heartbeatFresh ? stateText : `上次报告：${stateText}；当前状态未核验`) : '未知'}</span><span>采集目标日：{status?.health?.target_day ?? '未知'}</span><span>采集进度：{progressValid ? `${count(progress?.completed)} / ${count(progress?.total)}` : '未知'}</span><span>最新应完成日：{status?.health?.expected_complete_day ?? '未知'}</span>{!progressView.current && <Typography.Text type="secondary">最近报告进度日期：{progressView.reportedDay ?? '未绑定'}；不能作为本次目标进度。</Typography.Text>}<Typography.Text type="secondary">此处显示服务提供的最近一次合格更新；未提供更早更新记录。</Typography.Text>
      </Space></Card> },
    ]} />
  </Space>
}

export default PlatformDataPage
