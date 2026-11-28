import { useCallback, useState } from 'react'
import { Alert, Button, Card, Col, Descriptions, Empty, Row, Select, Space, Table, Tabs, Tag, Typography } from 'antd'
import { useSearchParams } from 'react-router-dom'
import { useResearchWorkflow } from '../components/ResearchWorkflowProvider'
import { JsonExportButton } from '../components/JsonExportButton'
import { useReadOnlySnapshot } from '../hooks/useReadOnlySnapshot'
import { loadCurrentPaper } from '../api/currentPlatform'
import { chinaTime } from '../research/unifiedMarket'
import { PaperFeedbackPanel } from './PaperFeedbackPanel'

const lifecycleNames: Record<string, string> = { NOT_CONFIGURED: '观察未配置', PREPARED: '账户尚未创建', REPORTED: '有历史报告，当前进程未知', HALTED: '已停机', EVIDENCE_UNAVAILABLE: '记录暂不可核验' }
const reportNames: Record<string, string> = { WAITING_NEXT_READY: '等待合格数据', TARGET_FROZEN_AWAIT_OPEN: '目标已冻结，等待开盘', AWAIT_ACTUAL_EOD: '等待收盘', WAITING_EOD_INPUTS: '等待完整日线与约束', OBSERVED: '会话已完成', HALTED: '已停机', STARTED_FRESH: '账户已初始化' }
const money = (value: string | number | null | undefined) => value == null ? '未知' : Number(value).toLocaleString('zh-CN', { maximumFractionDigits: 2 })
const percent = (value: string | null | undefined) => value == null ? '未知' : (Number(value) * 100).toFixed(3) + '%'

export function PlatformPaperPage() {
  const { session } = useResearchWorkflow()
  const [params, setParams] = useSearchParams()
  const [revision, setRevision] = useState(0)
  const [selection, setSelection] = useState<string>()
  const load = useCallback((signal: AbortSignal) => session.authenticated ? loadCurrentPaper(signal) : Promise.resolve(null), [session.authenticated])
  const observation = useReadOnlySnapshot(load, 15_000, revision)
  const selected = observation.value?.accounts.find(row => row.id === selection) ?? observation.value?.accounts[0]
  const view = selected?.view, account = view?.account, state = view?.lifecycle, completed = view?.latest_completed, target = view?.target
  const tab = ['overview', 'holdings', 'fills', 'risk', 'signals'].includes(params.get('tab') ?? '') ? params.get('tab')! : 'overview'
  const empty = <Empty description="尚无可核验的已完成前向会话；现金、持仓和净值保持未知" />
  const holdings = completed ? <Table rowKey="instrument" pagination={false} dataSource={completed.holdings} columns={[
    { title: '证券', dataIndex: 'instrument' }, { title: '实际持仓数量', dataIndex: 'quantity' },
  ]} locale={{ emptyText: '该已完成会话没有持仓' }} /> : empty
  const risk = <Space orientation="vertical" className="platform-page">
    {state && <Descriptions column={{ xs: 1, sm: 2 }} items={[
      { key: 'state', label: '账户状态', children: lifecycleNames[state.state] ?? '未知' },
      { key: 'process', label: '当前进程', children: state.process_state === 'HALTED' ? '已停机' : state.process_state === 'NOT_STARTED' ? '未启动' : '未知' },
      { key: 'reconcile', label: '需要对账', children: state.reconciliation_required ? '是；需人工核对' : '原报告未要求；当前状态另核' },
      { key: 'scope', label: '原冻结授权范围', children: account ? `${account.instruments.length}只股票` : '未知' },
      { key: 'reason', label: '停止或阻断原因', children: state.terminal_reason ?? '原报告未提供' },
    ]} />}
    <Alert type="info" showIcon title="原账户权限与风险约束保持" description="新4,422股研究不会扩大这两个冻结账户的授权。HALT需人工对账恢复；本页仅提供只读观察。" />
    {completed && <Table rowKey={(row, i) => row.instrument + '/' + i} dataSource={completed.blocked} pagination={false} columns={[
      { title: '被阻断证券', dataIndex: 'instrument' }, { title: '原拒绝原因', dataIndex: 'reason' },
    ]} locale={{ emptyText: '该会话没有已记录的交易阻断' }} />}
  </Space>
  return <Space orientation="vertical" size={20} className="platform-page">
    <div className="page-title-row"><Typography.Title level={2}>模拟交易</Typography.Title></div>
    <Row gutter={[16, 16]}>
      <Col xs={24} md={12}><Card title="100 万元 Top20 模拟盘">
        <Typography.Paragraph>查看组合净值、交易费用和 510300 费用后基准。</Typography.Paragraph>
        <Button type="primary" href="/dashboards/top20/">打开 Top20 看板</Button>
      </Card></Col>
      <Col xs={24} md={12}><Card title="3 万元个人量化">
        <Typography.Paragraph>查看 P3、P4 的模拟收益、持仓和对账状态。</Typography.Paragraph>
        <Button type="primary" href="/dashboards/personal/">打开个人量化看板</Button>
      </Card></Col>
    </Row>
    <div className="page-title-row"><Typography.Title level={3}>历史冻结账户</Typography.Title>
      <Space wrap><Button onClick={() => setRevision(n => n + 1)}>刷新账户</Button>{view && <JsonExportButton filename={`paper-${selected?.id}.json`} value={view} label="下载账户记录" />}</Space></div>
    {!session.authenticated && <Alert type="info" showIcon title="请使用顶栏研究登录查看冻结账户" />}
    {observation.error && <Alert type="warning" showIcon title="账户记录读取失败，当前状态未知" description={observation.error} />}
    {selected?.error && <Alert type="warning" showIcon title={selected.error} />}
    {observation.value && observation.value.accounts.length === 0 && <Alert type="warning" showIcon title="未配置账户观察；不能推断账户或持仓不存在" />}
    {observation.value && observation.value.accounts.length > 0 && <Select aria-label="模拟账户" style={{ minWidth: 270 }} value={selected?.id}
      options={observation.value.accounts.map(row => ({ value: row.id, label: row.label }))} onChange={setSelection} />}
    {state && <Tag color={state.state === 'HALTED' || state.reconciliation_required ? 'orange' : 'blue'}>{lifecycleNames[state.state] ?? '未知'}</Tag>}
    <Tabs activeKey={tab} onChange={next => setParams({ tab: next })} items={[
      { key: 'overview', label: '账户总览', children: <Space orientation="vertical" size={16} className="platform-page">
        {account && <Card title="冻结候选"><Descriptions column={{ xs: 1, sm: 2 }} items={[
          { key: 'signal', label: '信号', children: account.signal_kind === 'FACTOR_RIDGE' ? '冻结三因子 Ridge 模型' : '固定低波因子' },
          { key: 'scope', label: '原授权证券', children: account.instruments.join('、') },
          { key: 'planned', label: '配置初始资金', children: `${money(account.planned_initial_cash)} 元（非当前余额）` },
          { key: 'last', label: '最后报告', children: state?.last_report_state ? reportNames[state.last_report_state] ?? '待核对' : '尚无报告' },
          { key: 'at', label: '报告时间（上海）', children: chinaTime(state?.last_report_at) },
        ]} /></Card>}
        {completed ? <Card title={`最后完成会话 · ${completed.session}`}><Descriptions column={{ xs: 1, sm: 2 }} items={[
          { key: 'cash', label: '现金（元）', children: money(completed.cash) },
          { key: 'nav', label: '净值（元）', children: money(completed.net_asset_value) },
          { key: 'return', label: '当日净收益', children: percent(completed.forward_return) },
          { key: 'turnover', label: '换手', children: percent(completed.turnover) },
          { key: 'fees', label: '全部成交费用（元）', children: money(completed.fees) },
          { key: 'clock', label: '实际处理时间（上海）', children: chinaTime(completed.observed_at) },
        ]} /></Card> : empty}
        {account && view && selected && <PaperFeedbackPanel accountId={selected.id} accountView={view} />}
      </Space> },
      { key: 'holdings', label: '持仓与资金', children: holdings },
      { key: 'fills', label: '委托与成交', children: completed ? <Space orientation="vertical" size={16} className="platform-page">
        <Card title="模拟委托"><Table rowKey={(_, i) => String(i)} dataSource={completed.orders} pagination={false} scroll={{ x: 640 }} columns={[
          { title: '证券', dataIndex: 'symbol' }, { title: '方向', dataIndex: 'side' }, { title: '数量', dataIndex: 'quantity' },
          { title: '状态', dataIndex: 'status' }, { title: '原因', dataIndex: 'reason' },
        ]} /></Card>
        <Card title="实际模拟成交"><Table rowKey={(_, i) => String(i)} dataSource={completed.fills} pagination={false} scroll={{ x: 700 }} columns={[
          { title: '证券', dataIndex: 'symbol' }, { title: '方向', dataIndex: 'side' }, { title: '数量', dataIndex: 'quantity' },
          { title: '价格', dataIndex: 'price' }, { title: '费用', dataIndex: 'fee' }, { title: '处理时间（上海）', render: (_, row) => chinaTime(row.timestamp) },
        ]} /></Card>
      </Space> : empty },
      { key: 'risk', label: '风险与对账', children: risk },
      { key: 'signals', label: '信号与目标', children: target ? <Card title="原冻结目标"><Descriptions column={{ xs: 1, sm: 2 }} items={[
        { key: 'session', label: '目标执行会话', children: target.session },
        { key: 'end', label: '信号数据截至', children: target.version_binding?.actual_end ?? '未知' },
        { key: 'generated', label: '信号生成（上海）', children: chinaTime(target.version_binding?.generated_at) },
        { key: 'frozen', label: '冻结时间（上海）', children: chinaTime(target.version_binding?.frozen_at) },
        { key: 'execute', label: '计划执行（上海）', children: chinaTime(target.version_binding?.execution_at) },
      ]} /><Typography.Text type="secondary">冻结目标不代表委托或实际成交；后来的执行结果以完整会话账本为准。</Typography.Text></Card> : <Empty description="暂无可核验的冻结目标" /> },
    ]} />
  </Space>
}
