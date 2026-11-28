import { useEffect, useState } from 'react'
import { Alert, Button, Descriptions, Drawer, Space, Spin, Tag, Typography } from 'antd'
import './personalPremarketNews.css'

const endpoint = '/api/personal-research/premarket-news'
const schema = 'qtrade.personal-premarket-news-view.v1'
const previewLimit = 12

type Source = {
  id: string
  label: string
  url: string | null
  status: 'OK' | 'PARTIAL' | 'FAILED'
  observed_at: string | null
  fetched_count: number
  in_window_count: number
  undated_count: number
  out_of_scope_count?: number | null
  error_code: string | null
}

type Message = {
  id: string
  title: string
  source_id: string
  url: string | null
  published_at: string
  first_observed_at: string
  topics: string[]
  risk_tags: string[]
}

type Snapshot = {
  session: string
  status: 'COMPLETE' | 'PARTIAL' | 'UNAVAILABLE'
  freshness: 'CURRENT' | 'HISTORICAL' | 'PROBE'
  window_start: string
  cutoff_at: string
  observed_at: string
  decision_deadline_at: string
  headlines_truncated: number
  sources: Source[]
  items: Message[]
  topics: { id: string; label: string; count: number }[]
}

type View =
  | { state: 'NOT_CONFIGURED' | 'WAITING'; snapshot: null; schedule: Schedule | null }
  | { state: 'READY'; snapshot: Snapshot; schedule: Schedule | null }

type Schedule = {
  state: keyof typeof scheduleLabels
  target_session: string | null
  next_collection_at: string | null
  missed_session: string | null
  calendar_valid_through: string
}

const scheduleLabels = {
  WAITING_FOR_COLLECTION: '等待今日盘前采集',
  DUE: '今日盘前采集窗口已开启',
  MISSED_WINDOW: '已错过盘前采集窗口',
  SEALED: '今日盘前快照已封存',
  NO_CONFIRMED_SESSION: '今日无已确认的交易会话',
  CALENDAR_OUTSIDE_COVERAGE: '交易日历覆盖已结束',
}
const coverage = { COMPLETE: '配置来源抓取成功', PARTIAL: '来源覆盖不完整', UNAVAILABLE: '来源采集失败' }
const freshness = { CURRENT: '当日快照', HISTORICAL: '历史快照', PROBE: '试采快照' }
const sourceStatus = { OK: '已采集', PARTIAL: '部分覆盖', FAILED: '采集失败' }
const sourceReasons: Record<string, string> = {
  PUBLICATION_CLOCK_MISSING: '部分发布时间缺少时分',
  INDEX_WINDOW_INCOMPLETE: '来源列表仅覆盖部分时间窗口',
  NETWORK_TIMEOUT: '网络超时',
  NETWORK_ERROR: '来源网络不可用',
  TLS_ERROR: '来源证书连接失败',
  SOURCE_PARSE_ERROR: '来源格式暂时无法解析',
  FUTURE_PUBLICATION_CLOCK: '来源时间晚于实际观察时刻',
}
const { Text } = Typography
const shanghaiClock = new Intl.DateTimeFormat('zh-CN', {
  timeZone: 'Asia/Shanghai', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
  hourCycle: 'h23',
})

function viewFrom(value: unknown): View {
  if (typeof value !== 'object' || value === null || !('schema_version' in value) || value.schema_version !== schema
      || !('state' in value) || !('snapshot' in value)) throw new Error('NEWS_VIEW')
  const schedule = 'schedule' in value ? scheduleFrom(value.schedule) : null
  if ((value.state === 'NOT_CONFIGURED' || value.state === 'WAITING') && value.snapshot === null) {
    return { state: value.state, snapshot: null, schedule }
  }
  if (value.state !== 'READY' || typeof value.snapshot !== 'object' || value.snapshot === null) {
    throw new Error('NEWS_VIEW_STATE')
  }
  const snapshot = value.snapshot as Snapshot
  if (typeof snapshot.session !== 'string' || !Object.hasOwn(coverage, snapshot.status)
      || !Object.hasOwn(freshness, snapshot.freshness) || !Array.isArray(snapshot.sources)
      || !Array.isArray(snapshot.items) || !Array.isArray(snapshot.topics)) throw new Error('NEWS_VIEW_SNAPSHOT')
  return { state: 'READY', snapshot, schedule }
}

function scheduleFrom(value: unknown): Schedule | null {
  if (typeof value !== 'object' || value === null) return null
  const schedule = value as Partial<Schedule>
  const date = (text: unknown) => typeof text === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(text)
  if (typeof schedule.state !== 'string' || !Object.hasOwn(scheduleLabels, schedule.state)
      || !date(schedule.calendar_valid_through)
      || (schedule.target_session !== null && !date(schedule.target_session))
      || (schedule.missed_session !== null && !date(schedule.missed_session))
      || (schedule.next_collection_at !== null && (typeof schedule.next_collection_at !== 'string'
          || !Number.isFinite(Date.parse(schedule.next_collection_at))))) return null
  return schedule as Schedule
}

function clock(value: string | null): string {
  if (value == null || !Number.isFinite(Date.parse(value))) return '—'
  return shanghaiClock.format(new Date(value))
}

function ScheduleNotice({ schedule }: { schedule: Schedule }) {
  const missed = schedule.state === 'MISSED_WINDOW'
  const outside = schedule.state === 'CALENDAR_OUTSIDE_COVERAGE'
  return <Alert className="premarket-alert" type={missed || outside ? 'warning' : 'info'} showIcon
    title={scheduleLabels[schedule.state]}
    description={<>
      {missed && <div>{schedule.missed_session} 未封存正式盘前快照。</div>}
      {outside && <div>已核验日历截至 {schedule.calendar_valid_through}。</div>}
      {schedule.next_collection_at && schedule.state !== 'DUE'
        && <div>下次计划采集 {schedule.target_session} 上海时间 {clock(schedule.next_collection_at)}</div>}
    </>} />
}

function sourceLink(value: string | null | undefined, sourceUrl: string | null | undefined): string | null {
  if (!value || !sourceUrl) return null
  try {
    const article = new URL(value)
    const source = new URL(sourceUrl)
    return article.protocol === 'https:' && article.origin === source.origin && !article.username && !article.password
      ? article.href : null
  } catch {
    return null
  }
}

function SnapshotContents({ snapshot }: { snapshot: Snapshot }) {
  const [expanded, setExpanded] = useState(false)
  const bySource = new Map(snapshot.sources.map(source => [source.id, source]))
  const topicLabels = new Map(snapshot.topics.map(topic => [topic.id, topic.label]))
  const items = expanded ? snapshot.items : snapshot.items.slice(0, previewLimit)
  return <>
    <Space wrap className="premarket-status" size={[4, 8]}>
      <Text strong>{snapshot.session}</Text>
      <Tag color={snapshot.freshness === 'CURRENT' ? 'blue' : 'gold'}>{freshness[snapshot.freshness]}</Tag>
      <Tag color={snapshot.status === 'COMPLETE' ? 'blue' : 'gold'}>{coverage[snapshot.status]}</Tag>
    </Space>
    <Descriptions size="small" colon={false} column={{ xs: 1, sm: 2 }} items={[
      { key: 'window', label: '消息窗口', children: clock(snapshot.window_start) + ' 至 ' + clock(snapshot.cutoff_at) },
      { key: 'observed', label: '快照观察（上海）', children: clock(snapshot.observed_at) },
    ]} />
    {snapshot.freshness === 'HISTORICAL' &&
      <Alert className="premarket-alert" type="info" showIcon title="正在查看历史快照"
        description="交易日和采集状态对应快照所列日期。" />}
    {snapshot.freshness === 'PROBE' &&
      <Alert className="premarket-alert" type="info" showIcon title="试采记录"
        description="正式盘前快照由交易日调度封存。" />}
    {snapshot.status !== 'COMPLETE' &&
      <Alert className="premarket-alert" type="warning" showIcon title="部分消息可能尚未覆盖"
        description={snapshot.headlines_truncated
          ? `本快照达到消息上限，另有 ${snapshot.headlines_truncated} 条。采集结果详见下方来源。`
          : '采集结果和缺失原因详见下方来源。'} />}
    {snapshot.topics.length > 0 && <Space className="premarket-topics" wrap size={[4, 8]}>
      {snapshot.topics.map(topic => <Tag color="geekblue" key={topic.id}>{topic.label} · {topic.count}</Tag>)}
    </Space>}
    <section aria-labelledby="premarket-message-list">
      <h3 className="premarket-heading" id="premarket-message-list">来源消息 <span>{snapshot.items.length}</span></h3>
      {items.length === 0 && <p className="premarket-secondary">
        {snapshot.status === 'COMPLETE' ? '本次抓取未收录符合条件的消息。' : '当前覆盖下暂无可展示的消息。'}
      </p>}
      {items.length > 0 && <ul className="premarket-list">
        {items.map(item => {
          const source = bySource.get(item.source_id)
          const href = sourceLink(item.url, source?.url)
          return <li className="premarket-message" key={item.id}>
            {href ? <a className="premarket-title" href={href} target="_blank" rel="noopener noreferrer"
              referrerPolicy="no-referrer">{item.title}</a> : <div className="premarket-title">{item.title}</div>}
            <div className="premarket-secondary">
              <span>{source?.label ?? item.source_id}</span>
              <span>发布 {clock(item.published_at)}</span>
              <span>观察 {clock(item.first_observed_at)}</span>
            </div>
            {(item.topics.length || item.risk_tags.length) > 0 && <Space wrap size={[4, 8]} className="premarket-tags">
              {item.topics.map(topic => <Tag key={'topic-' + topic}>{topicLabels.get(topic) ?? topic}</Tag>)}
              {item.risk_tags.map(tag => <Tag color="orange" key={'risk-' + tag}>{tag}</Tag>)}
            </Space>}
          </li>
        })}
      </ul>}
      {!expanded && snapshot.items.length > previewLimit &&
        <Button size="small" onClick={() => setExpanded(true)}>显示其余 {snapshot.items.length - previewLimit} 条</Button>}
    </section>
    <section aria-labelledby="premarket-source-list">
      <h3 className="premarket-heading" id="premarket-source-list">来源覆盖</h3>
      <ul className="premarket-list">
        {snapshot.sources.map(source => <li className="premarket-source" key={source.id}>
          <Space wrap size={[8, 4]}>
            <Text strong>{source.label}</Text>
            <Tag color={source.status === 'OK' ? 'blue' : 'gold'}>{sourceStatus[source.status]}</Tag>
          </Space>
          <div className="premarket-secondary">
            {source.observed_at && <span>观察 {clock(source.observed_at)}</span>}
            {source.status !== 'FAILED' && <>
              <span>窗口内 {source.in_window_count} 条</span>
              <span>时钟不完整 {source.undated_count} 条</span>
              {typeof source.out_of_scope_count === 'number' && <span>超出支持范围 {source.out_of_scope_count} 条</span>}
            </>}
            {source.error_code && <span>{sourceReasons[source.error_code] ?? '状态 ' + source.error_code}</span>}
          </div>
        </li>)}
      </ul>
    </section>
    <p className="premarket-secondary">配置来源抓取成功仅描述本次抓取结果。主题与风险标签供研究判断。</p>
  </>
}

export default function PersonalPremarketNews({ onAuthenticationRequired }: { onAuthenticationRequired: () => void }) {
  const [open, setOpen] = useState(false)
  const [request, setRequest] = useState(0)
  const [view, setView] = useState<View | null>(null)
  const [loading, setLoading] = useState(false)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    let active = true
    setLoading(true)
    setFailed(false)
    const timer = setTimeout(() => controller.abort(), 10000)
    async function load() {
      try {
        const response = await fetch(endpoint, { credentials: 'same-origin', cache: 'no-store', signal: controller.signal })
        if (!active) return
        if (response.status === 401) {
          setOpen(false)
          setView(null)
          onAuthenticationRequired()
          return
        }
        if (!response.ok) throw new Error('NEWS_UNAVAILABLE')
        const next = viewFrom(await response.json())
        if (active) setView(next)
      } catch {
        if (active) { setView(null); setFailed(true) }
      } finally {
        clearTimeout(timer)
        if (active) setLoading(false)
      }
    }
    void load()
    return () => { active = false; clearTimeout(timer); controller.abort() }
  }, [open, request, onAuthenticationRequired])

  return <>
    <Button onClick={() => setOpen(true)}>盘前消息</Button>
    <Drawer title="盘前消息" size="min(100vw, 760px)" open={open} onClose={() => setOpen(false)}
      extra={<Button size="small" loading={loading} onClick={() => setRequest(value => value + 1)}>刷新消息</Button>}>
      {loading && <div className="premarket-loading" role="status"><Spin /> <span>正在读取盘前快照</span></div>}
      {!loading && failed && <Alert type="warning" showIcon title="盘前快照暂时无法读取" />}
      {!loading && view?.schedule && <ScheduleNotice schedule={view.schedule} />}
      {!loading && view?.state === 'NOT_CONFIGURED' && <Alert type="info" showIcon title="盘前采集尚未配置" />}
      {!loading && view?.state === 'WAITING' && !view.schedule && <Alert type="info" showIcon title="等待首个盘前快照" />}
      {!loading && view?.state === 'READY' && <SnapshotContents key={view.snapshot.observed_at} snapshot={view.snapshot} />}
    </Drawer>
  </>
}
