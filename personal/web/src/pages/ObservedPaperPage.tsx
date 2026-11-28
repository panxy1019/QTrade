import { useEffect, useState } from 'react'
import { Alert, Button, Card, Descriptions, Empty, Space, Table, Tag, Typography } from 'antd'
import { JsonExportButton } from '../components/JsonExportButton'
import { observedPaper } from '../research/observedPaper'
import type { ObservedPaperView } from '../research/observedPaper'

type Focus = 'overview' | 'holdings' | 'fills' | 'risk'
const titles = { overview: '持续内部模拟账户', holdings: '模拟持仓与资金', fills: '模拟委托与成交', risk: '模拟账户状态与约束' }
const states = { NOT_CONFIGURED: '尚未配置账户观察', PREPARED: '配置已准备，账户尚未创建', REPORTED: '已有状态报告；当前进程状态未知', HALTED: '已停机', EVIDENCE_UNAVAILABLE: '当前证据不可核验' }
const reportNames: Record<string, string> = { STARTED_FRESH: '新账户已初始化', WAITING_NEXT_READY: '等待合格日数据',
  TARGET_FROZEN_AWAIT_OPEN: '目标已冻结，等待下一开盘', AWAIT_ACTUAL_EOD: '等待执行日收盘',
  WAITING_EOD_INPUTS: '等待当日完整行情与约束', OBSERVED: '当日模拟会话已完成', HALTED: '已停机' }
const factorNames: Record<string, string> = { 'qtrade.price.lowvol20': '20日低波动', 'qtrade.price.momentum20': '20日动量', 'qtrade.price.reversal5': '5日反转' }
function metric(value: string | null | undefined, percent = false) {
  return value == null ? '尚无可报告值' : percent ? `${(Number(value) * 100).toFixed(3)}%` : Number(value).toLocaleString('zh-CN', { maximumFractionDigits: 2 })
}
export function ObservedPaperPage({ focus = 'overview' }: { focus?: Focus }) {
  const [value, setValue] = useState<ObservedPaperView | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    let active = true, pending: AbortController | null = null, expires: ReturnType<typeof setTimeout> | undefined
    const load = async () => {
      if (pending) return
      pending = new AbortController()
      try {
        const next = await observedPaper(pending.signal)
        if (!active) return
        setValue(next); setError(null); clearTimeout(expires)
        expires = setTimeout(() => { setValue(null); setError('账户观察已过期，当前状态未知') }, Math.max(0, Date.parse(next.observed_at) + 30_000 - Date.now()))
      } catch (reason) {
        if (active) { setValue(null); clearTimeout(expires); setError(reason instanceof Error ? reason.message : '账户证据不可核验') }
      } finally { pending = null }
    }
    void load()
    const timer = setInterval(() => void load(), 15_000)
    return () => { active = false; pending?.abort(); clearInterval(timer); clearTimeout(expires) }
  }, [revision])
  const a = value?.account, s = value?.lifecycle, c = value?.latest_completed, t = value?.target
  const overview = focus === 'overview'
  return <Space orientation="vertical" style={{ width: '100%' }}>
    <Typography.Title level={2}>{titles[focus]}</Typography.Title>
    <Typography.Paragraph>固定候选使用独立虚拟账户，组合经过风险、OMS 和内部模拟撮合。行情与约束在实际收盘后处理，不代表开盘时实际成交。</Typography.Paragraph>
    <Space><Button onClick={() => setRevision(n => n + 1)}>刷新账户观察</Button><a href="#/research">研究工作台与登录</a>{value && <JsonExportButton filename="observed-paper-view.json" value={value} />}</Space>
    {error && <Alert type="warning" showIcon title={error} />}
    {!value && !error && <Typography.Text>正在核对账户证据…</Typography.Text>}
    {s && <Alert showIcon type={s.state === 'HALTED' || s.reconciliation_required ? 'warning' : 'info'} title={states[s.state]}
      description={s.reconciliation_required ? '当前会计状态需要人工核对；本页没有启动、恢复或交易控制。' : '状态报告记录最后一次变化；它不证明进程当前存活。'} />}
    {a && <Card title="冻结候选">
      <Descriptions column={{ xs: 1, sm: 2 }} items={[
        { key: 'id', label: '候选身份', children: <Typography.Text copyable>{a.candidate_id}</Typography.Text> },
        { key: 'model', label: '信号', children: `${factorNames[a.factor_ref.factor_id] ?? '已登记因子'}；固定因子，无拟合模型` },
        { key: 'names', label: '冻结证券范围', children: a.instruments.join('、') },
        { key: 'fund', label: '配置初始资金（非实际余额）', children: `${metric(a.planned_initial_cash)} 元` },
        { key: 'policy', label: '信息可得策略', children: a.knowledge_policy === 'ROW_DUAL_CLOCK' ? '严格行级双时钟' : '冻结 READY 的系统观察；行级未知时间保留' },
        { key: 'source', label: '候选发布', children: a.source_revision.slice(0, 12) },
      ]} />
    </Card>}
    {s && <Card title="最后状态与待执行目标"><Descriptions column={{ xs: 1, sm: 2 }} items={[
      { key: 'process', label: '当前进程', children: <Tag>{s.process_state === 'NOT_STARTED' ? '尚未启动' : s.process_state === 'HALTED' ? '已停机' : '未知'}</Tag> },
      { key: 'report', label: '最后报告', children: s.last_report_state ? reportNames[s.last_report_state] ?? '报告需要核对' : '尚无报告' },
      { key: 'at', label: '报告时间', children: s.last_report_at ?? '尚无报告' },
      { key: 'day', label: '目标执行会话', children: t?.session ?? '尚无已核对目标' },
      { key: 'target', label: '目标身份', children: t?.target_id ?? '尚无已核对目标' },
      { key: 'binding', label: '待执行目标数据绑定', children: '尚无独立导出证据，未知' },
      { key: 'terminal', label: '停机原因', children: s.terminal_reason ?? '尚无停机收据' },
    ]} /></Card>}
    {!c && value && <Empty description="尚无可核验的已完成实际会话；现金、持仓、净值和收益保持未知" />}
    {c && <>
      <Card title={`最后完成会话 ${c.session}（该日收据）`}><Descriptions column={{ xs: 1, sm: 2 }} items={[
        { key: 'cash', label: '收据现金', children: metric(c.cash) }, { key: 'nav', label: '收据净值', children: metric(c.net_asset_value) },
        { key: 'return', label: '当日净收益', children: metric(c.forward_return, true) }, { key: 'turn', label: '当日换手', children: metric(c.turnover, true) },
        { key: 'fees', label: '当日全部成交费用（元）', children: metric(c.fees) }, { key: 'observed', label: '实际处理时间', children: c.observed_at },
        { key: 'version', label: '该会话信号数据版本', children: c.data_version_id },
      ]} /></Card>
      {(overview || focus === 'holdings') && <Card title={`实际模拟持仓 ${c.holdings.length} / ${c.holding_count} 项${c.holdings_truncated ? '（已截断）' : ''}`}><Table rowKey="instrument" pagination={false} dataSource={c.holdings} columns={[
        { title: '证券', dataIndex: 'instrument' }, { title: '持仓数量', dataIndex: 'quantity' },
      ]} /></Card>}
      {(overview || focus === 'fills') && <>
        <Card title={`模拟委托 ${c.orders.length} / ${c.order_count} 项${c.orders_truncated ? '（已截断）' : ''}`}><Table rowKey={(_, i) => String(i)} pagination={false} dataSource={c.orders} columns={[
          { title: '证券', dataIndex: 'symbol' }, { title: '方向', dataIndex: 'side' }, { title: '数量', dataIndex: 'quantity' }, { title: '状态', dataIndex: 'status' }, { title: '原因', dataIndex: 'reason' },
        ]} /></Card>
        <Card title={`模拟成交 ${c.fills.length} / ${c.fill_count} 项${c.fills_truncated ? '（已截断；费用合计含全部）' : ''}`}><Table rowKey={(_, i) => String(i)} pagination={false} dataSource={c.fills} columns={[
          { title: '证券', dataIndex: 'symbol' }, { title: '方向', dataIndex: 'side' }, { title: '数量', dataIndex: 'quantity' },
          { title: '价格', dataIndex: 'price' }, { title: '费用', dataIndex: 'fee' }, { title: '处理时间', dataIndex: 'timestamp' },
        ]} /></Card>
      </>}
      {(overview || focus === 'risk') && <Card title={`交易阻断 ${c.blocked.length} / ${c.blocked_count} 项${c.blocked_truncated ? '（已截断）' : ''}`}><Table rowKey="instrument" pagination={false} dataSource={c.blocked} columns={[
        { title: '证券', dataIndex: 'instrument' }, { title: '原因', dataIndex: 'reason' },
      ]} /></Card>}
    </>}
  </Space>
}
