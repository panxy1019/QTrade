import { useCallback, useEffect, useRef, useState } from 'react'
import { Alert, Button, Card, Col, ConfigProvider, Descriptions, Divider, Empty, Form, Input, Modal, Row, Segmented, Select, Space, Spin, Table, Tag, Typography } from 'antd'
import zhCN from 'antd/locale/zh_CN'
import { MetricCard } from '../components/MetricCard'
import ChartRenderer from '../charts/ChartRenderer'
import { checkedCatalog, checkedComparison, checkedDataStatus, checkedJob, checkedJobView, checkedSession, dataKindLabels, dataObservationAge, dataScopeLabels, dataStatusReasons, downloadArtifact, holdingsAt, jsonRequest, states, TEMPLATE } from './personalResearch'
import type { Catalog, Comparison, DataSourceStatus, DataStatus, Job, JobView, Session } from './personalResearch'
import PersonalSealedResearchResults from './PersonalSealedResearchResults'
import PersonalP3Research from './PersonalP3Research'
import PersonalPremarketNews from './PersonalPremarketNews'
import type { PaperViewState } from './PersonalP3Research'
import './personal.css'

const { Title, Text, Paragraph } = Typography
const themes = ['半导体', '通信', '元器件', '有色', '黄金', '新能源', '锂电', '光伏', '军工', '传媒']
const pending = new Set(['PENDING_VALIDATION', 'VALIDATING', 'RUNNING', 'CANCEL_REQUESTED'])
const percent = (value: string | number | null | undefined) => value == null ? '—' : (Number(value) * 100).toFixed(2) + '%'
const cny = (value: string | number | null | undefined) => value == null ? '—' : Number(value).toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const workerText = { OFFLINE: '研究进程未启动，任务可排队', READY: '研究进程就绪', HALTED: '研究任务已暂停，需人工核对', RECONCILIATION_REQUIRED: '进程状态需人工核对' }
const coverageText = { COMPLETE: '请求覆盖完整', PARTIAL: '请求部分覆盖', UNAVAILABLE: '请求尚无覆盖', UNKNOWN: '覆盖待核对' }
const coverageUnits = { INSTRUMENTS: '只', INSTRUMENT_SESSIONS: '股票会话', SESSIONS: '会话' }

export default function PersonalResearchApp() {
  const [paperState, setPaperState] = useState<PaperViewState>('unknown')
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [session, setSession] = useState<Session | null>(null)
  const [dataStatus, setDataStatus] = useState<DataStatus | null>(null)
  const [dataStatusError, setDataStatusError] = useState('')
  const [jobs, setJobs] = useState<Job[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [view, setView] = useState<JobView | null>(null)
  const [segment, setSegment] = useState<'valid' | 'test'>('test')
  const [comparison, setComparison] = useState<Comparison | null>(null)
  const [holdingSession, setHoldingSession] = useState<string | undefined>()
  const [error, setError] = useState('')
  const [pollError, setPollError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [loginOpen, setLoginOpen] = useState(false)
  const [advanced, setAdvanced] = useState(false)
  const submissionKey = useRef<string | null>(null)
  const [loginForm] = Form.useForm()
  const requireLogin = useCallback(() => {
    setSession(old => old ? { ...old, authenticated: false, user: null } : null)
    setPaperState('unknown')
  }, [])
  const refresh = useCallback(async () => {
    const [rawCatalog, rawSession] = await Promise.all([jsonRequest('/catalog'), jsonRequest('/session')])
    setCatalog(checkedCatalog(rawCatalog)); setSession(checkedSession(rawSession)); setPollError('')
  }, [])
  const refreshJobs = useCallback(async () => {
    const raw = await jsonRequest('/jobs') as any
    if (!Array.isArray(raw.jobs) || raw.personal_economic_admission !== false || raw.live_trading_enabled !== false) throw new Error('任务列表响应无效')
    setJobs(raw.jobs.map((job: any) => checkedJob({ ...job, external_order_transmission: raw.external_order_transmission }))); setPollError('')
  }, [])
  const refreshDataStatus = useCallback(async () => {
    try { setDataStatus(checkedDataStatus(await jsonRequest('/data-status'))); setDataStatusError('') }
    catch { setDataStatus(null); setDataStatusError('封存来源回执暂时无法读取') }
  }, [])
  useEffect(() => {
    void refreshDataStatus()
    const timer = setInterval(() => { void refreshDataStatus() }, 15000)
    return () => clearInterval(timer)
  }, [refreshDataStatus])
  useEffect(() => {
    const update = () => { void refresh().catch(err => setPollError(String(err.message))) }
    update(); const timer = setInterval(update, 15000); return () => clearInterval(timer)
  }, [refresh])
  useEffect(() => {
    if (!session?.authenticated) { setJobs([]); return }
    const update = () => { void refreshJobs().catch(err => setPollError(err.message)) }
    update(); const timer = setInterval(update, 4000); return () => clearInterval(timer)
  }, [session?.authenticated, refreshJobs])
  useEffect(() => {
    if (!selected || !session?.authenticated) { setView(null); return }
    let active = true
    const update = async () => { try {
      const next = checkedJobView(await jsonRequest('/jobs/' + selected))
      if (active) { setView(next); setCatalog(old => old ? { ...old, worker: next.worker } : old); setPollError('') }
    } catch (err: any) { if (active) setPollError(err.message) } }
    void update(); const timer = setInterval(() => { void update() }, 7000)
    return () => { active = false; clearInterval(timer) }
  }, [selected, session?.authenticated])
  async function login(values: { user: string; password: string }) {
    setBusy(true); setError('')
    try { await jsonRequest('/login', 'POST', values); loginForm.resetFields(['password']); setLoginOpen(false); await refresh() }
    catch (err: any) { setError(err.message) } finally { setBusy(false) }
  }
  async function submit() {
    setBusy(true); setError(''); setNotice('')
    try {
      submissionKey.current ??= crypto.randomUUID().replaceAll('-', '')
      const job = checkedJob(await jsonRequest('/jobs', 'POST', { template_id: TEMPLATE, idempotency_key: submissionKey.current }))
      submissionKey.current = null
      setSelected(job.job_id); setView(null); setComparison(null); setJobs(old => [job, ...old.filter(row => row.job_id !== job.job_id)]);
      setNotice('任务已排队，后台校验通过后才会开始重放。'); await refreshJobs().catch(err => setPollError(err.message))
    } catch (err: any) { setError(err.message) } finally { setBusy(false) }
  }
  async function cancel(id: string) {
    setError(''); try { await jsonRequest('/jobs/' + id + '/cancel', 'POST', {}); await refreshJobs(); setNotice('取消请求已记录；结果发布前会核对取消状态。') }
    catch (err: any) { setError(err.message) }
  }
  async function compare() {
    if (!selected) return
    setBusy(true); setError('')
    try { setComparison(checkedComparison(await jsonRequest('/jobs/' + selected + '/comparison'))) }
    catch (err: any) { setError(err.message) } finally { setBusy(false) }
  }
  async function download(name: string) {
    if (!selected) return
    setBusy(true); setError('')
    try { await downloadArtifact(selected, name); setNotice('下载文件已通过SHA256校验：' + name) }
    catch (err: any) { setError(err.message) } finally { setBusy(false) }
  }
  const data = view?.detail?.segments[segment]
  const chosenSession = data?.points.some(point => point.session === holdingSession) ? holdingSession : data?.points.at(-1)?.session
  const metrics = data?.full_period_metrics
  const worker = view?.worker || catalog?.worker
  const activeJobs = jobs.some(job => pending.has(job.state))
  const blocked = worker?.queue_halted || worker?.state === 'RECONCILIATION_REQUIRED'
  return <ConfigProvider locale={zhCN} theme={{ token: { colorPrimary: '#245b86', borderRadius: 9, fontFamily: '"Microsoft YaHei", "PingFang SC", sans-serif' } }}>
    <div className="personal-shell">
      <header className="personal-header"><div><Text className="personal-kicker">QTRADE · PERSONAL RESEARCH</Text><Title level={2}>个人3万元研究</Title>
        <Space wrap><Tag color="blue">沪深主板</Tag><Tag>持仓最多5只</Tag><Tag>通常5—20会话</Tag><Tag color="gold">观察历史诊断</Tag></Space></div>
        <div className="personal-account"><Tag color="gold">整体准入未通过</Tag><div style={{ marginTop: 12 }}>{session?.authenticated
          ? <Space wrap><Text>{session.user}</Text><PersonalPremarketNews onAuthenticationRequired={requireLogin} />
            <Button onClick={() => { void jsonRequest('/logout', 'POST', {}).then(refresh).catch(err => setError(err.message)) }}>退出个人研究</Button></Space>
          : <Button type="primary" onClick={() => setLoginOpen(true)}>登录个人研究</Button>}</div></div></header>
      <Alert className="personal-boundary" type="info" showIcon title="冻结预测与执行合同的诊断重放" description="沿用同一预测、时间窗和费用，核对重放一致性。2026全部为已观察历史；最低佣金、计费归并和仓位/减仓阈值仍为研究情景。" />
      {session?.authenticated
        ? <PersonalP3Research onPaperStateChange={setPaperState} onAuthenticationRequired={requireLogin} />
        : <Card className="personal-card" title="P3 · 模型研究与前向模拟"><Paragraph>登录后查看模型与模拟账户</Paragraph><Button onClick={() => setLoginOpen(true)}>登录查看P3</Button></Card>}
      <Card className="personal-card personal-data-status" title="旧C0封存来源回执" extra={<Tag>
        {dataStatus?.receipt_state === 'VERIFIED' ? '封存回执已核对' : '封存回执待核对'}</Tag>}>
        <Paragraph type="secondary">此处展示旧C0冻结研究的来源回执。当前日线采集与模拟账户进度见P3日更采集。</Paragraph>
        <Descriptions column={{ xs: 1, sm: 2, lg: 4 }} size="small" colon={false} items={[
          { key: 'requested', label: '封存请求截至', children: dataStatus?.requested_target_session || '待核对' },
          { key: 'expected', label: '旧来源按日历应有收盘', children: dataStatus?.expected_target_session || '日历待核对' },
          { key: 'observed', label: '回执观察时间', children: dataStatus?.observed_at
            ? new Date(dataStatus.observed_at).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false }) + ' 上海' : '待核对' },
          { key: 'age', label: '距回执观察', children: dataObservationAge(dataStatus?.observation_age_seconds ?? null) },
        ]} />
        {dataStatus?.receipt_state === 'VERIFIED' ? <>
          <Table<DataSourceStatus> className="personal-source-table" rowKey="source_id" size="small" pagination={false} dataSource={dataStatus.sources} scroll={{ x: 780 }} columns={[
            { title: '来源与样本', key: 'source', render: (_, source) => <div><Text strong>{dataKindLabels[source.data_kind]}</Text><div><Text type="secondary">{source.source_id}</Text></div><div className="personal-source-scope">{dataScopeLabels[source.scope]}</div></div> },
            { title: '最新可用日', dataIndex: 'latest_available_session', render: (value: string | null) => value || '待核对' },
            { title: '完整覆盖日', dataIndex: 'latest_complete_session', render: (value: string | null) => value || '待核对' },
            { title: '本轮请求覆盖', key: 'coverage', render: (_, source) => <div><Tag color={source.coverage_state === 'COMPLETE' ? 'blue' : 'gold'}>{coverageText[source.coverage_state]}</Tag>
              <div>{source.coverage.covered.toLocaleString('zh-CN')} / {source.coverage.expected.toLocaleString('zh-CN')} {coverageUnits[source.coverage.unit]}</div>
              <Text type="secondary">缺失 {source.coverage.missing.toLocaleString('zh-CN')} · 失败 {source.coverage.failed.toLocaleString('zh-CN')}</Text></div> },
            { title: '待补齐原因', key: 'reason', render: (_, source) => source.reason_codes.length
              ? source.reason_codes.map(reason => <div key={reason}>{dataStatusReasons[reason]}</div>) : <Text type="secondary">本轮覆盖已核对</Text> },
          ]} />
        </> : <Alert className="personal-status-warning" type="warning" showIcon title={dataStatusError || (dataStatus ? '封存来源状态未知' : '正在核对封存来源回执…')}
          description={dataStatus ? dataStatus.reason_codes.map(reason => dataStatusReasons[reason]).join('，') : undefined} />}
        {dataStatus?.expected_status === 'UNKNOWN' && <Paragraph className="personal-note" type="warning">旧来源应有收盘日等待日历核对。</Paragraph>}
        {dataStatus?.sources.some(source => ['RAW_DAILY', 'ADJUSTMENT_FACTOR'].includes(source.data_kind)) && <Paragraph className="personal-note personal-status-note" type="secondary">覆盖按实际价格或来源确认停牌核对，停牌记录保留来源状态。</Paragraph>}
        <Paragraph className="personal-note personal-status-note" type="secondary">封存来源覆盖截至上述请求日。冻结结果沿用各任务的已完成收盘与身份。</Paragraph>
      </Card>
      <PersonalSealedResearchResults />
      {pollError && <Alert className="personal-feedback" type="warning" showIcon closable title={pollError} onClose={() => setPollError('')} />}
      {error && <Alert className="personal-feedback" type="error" showIcon closable title={error} onClose={() => setError('')} />}
      {notice && <Alert className="personal-feedback" type="success" showIcon closable title={notice} onClose={() => setNotice('')} />}
      <Row gutter={[20, 20]} className="personal-workspace"><Col xs={24} lg={8}><Card className="personal-card" title="旧C0冻结重放" extra={<Text type="secondary">C0</Text>}>
        <Descriptions column={1} size="small" items={[
          { key: 'capital', label: '独立起始资金', children: '30,000元' }, { key: 'names', label: '持仓上限', children: '5只，不强制满仓' },
          { key: 'scope', label: '股票范围', children: '沪深主板' }, { key: 'mode', label: '本次任务', children: '自有冻结预测精确重放' },
          { key: 'fit', label: '旧C0重放训练', children: '0次，共享父研究预测' }, { key: 'fee', label: '费用口径', children: '5bp已知；最低费等按冻结情景' },
        ]} /><Divider />
        <Button type="primary" block size="large" loading={busy} disabled={!session?.authenticated || !catalog || activeJobs || blocked} onClick={() => { void submit() }}>运行冻结重放</Button>
        <Paragraph type="secondary" className="personal-note">最多5只限制持仓数量；模型沿用冻结研究面板。风险可提前退出，无法卖出时旧仓继续占名额。</Paragraph>
        <Text type={worker?.queue_halted ? 'danger' : 'secondary'}>{worker ? workerText[worker.state] : '正在核对研究入口…'}</Text>
      </Card><Card className="personal-card personal-themes" title="关注主题" extra={<Tag>历史成员未准入</Tag>}>
        <Space size={[4, 8]} wrap>{themes.map(theme => <Tag key={theme}>{theme}</Tag>)}</Space><Paragraph type="secondary" className="personal-note">主题分支暂未开放。缺少历史成员与时钟时，不使用今日成分回填历史。</Paragraph>
      </Card></Col><Col xs={24} lg={16}><Card className="personal-card" title="研究任务" extra={<Button size="small" disabled={!session?.authenticated} onClick={() => { void refreshJobs().catch(err => setError(err.message)) }}>刷新任务</Button>}>
        <Table<Job> rowKey="job_id" size="small" pagination={false} dataSource={jobs} locale={{ emptyText: session?.authenticated ? '尚无个人重放任务' : '登录后查看个人任务' }} columns={[
          { title: '任务', key: 'name', render: (_, job) => <Button type="link" onClick={() => { setSelected(job.job_id); setView(null); setComparison(null) }}>冻结重放 · {job.job_id.slice(0, 6)}</Button> },
          { title: '阶段', dataIndex: 'state', render: (state: string) => <Tag color={state === 'COMPLETED' ? 'blue' : state === 'FAILED' || state === 'REJECTED' ? 'orange' : 'default'}>{states[state]}</Tag> },
          { title: '操作', key: 'action', render: (_, job) => pending.has(job.state) && job.state !== 'CANCEL_REQUESTED' ? <Button size="small" onClick={() => { void cancel(job.job_id) }}>取消</Button> : <Text type="secondary">仅诊断</Text> },
        ]} />
      </Card><Card className="personal-card personal-results" title="冻结结果与现金暴露" extra={view && <Tag>{states[view.job.state]}</Tag>}>
        {!selected ? <Empty description="选择任务查看净值、现金与停止新增原因" /> : !view ? <Spin /> : !view.detail || !data ? <div className="personal-pending"><Title level={4}>{states[view.job.state]}</Title><Paragraph>校验完成前不发布净值。完成记录和未通过原因会保留。</Paragraph>{view.worker.queue_halted && <Alert type="warning" showIcon title="后台已停止新准入，需要人工核对" />}</div> : <>
          <div className="personal-result-tools"><Segmented value={segment} onChange={value => setSegment(value as 'valid' | 'test')} options={[{ label: '验证窗口', value: 'valid' }, { label: '2026已观察窗口', value: 'test' }]} />
            <Space wrap><Button loading={busy} onClick={() => { void compare() }}>与自有父研究比较</Button><Button onClick={() => setAdvanced(true)}>审计详情</Button></Space></div>
          <Text type="secondary">冻结结果 {data.points[0]?.session || '暂无完成收盘'} 至 {data.points.at(-1)?.session || '—'} · {data.completed_closes}个完成收盘 · 两段各自空仓起步</Text>
          {data.completed_prefix_only && <Alert className="personal-feedback" type="warning" showIcon title="仅有完成前缀，完整区间净值与指标不可用" description="下方曲线仅展示已完成收盘，不补价格、会话或完整收益。" />}
          <Row gutter={[12, 12]} className="personal-metrics"><Col xs={12} xl={6}><MetricCard title="完整区间净收益" value={percent(metrics?.total_return)} /></Col>
            <Col xs={12} xl={6}><MetricCard title="最大回撤" value={percent(metrics?.maximum_drawdown)} /></Col>
            <Col xs={12} xl={6}><MetricCard title="平均现金占比" value={percent(data.mean_cash_fraction)} /></Col>
            <Col xs={12} xl={6}><MetricCard title="完整区间费用" value={cny(metrics?.total_fees_cny)} suffix="元" /></Col></Row>
          {data.points.length ? <ChartRenderer style={{ height: 330 }} option={{ animation: false, color: ['#245b86', '#9ca9b7', '#3c8a78'], tooltip: { trigger: 'axis', confine: true }, legend: { top: 4, bottom: 'auto', itemWidth: 18, itemHeight: 9, itemGap: 8, textStyle: { fontSize: 11 }, data: ['净值（元）', '现金参考（不计息）', '现金占比'] },
            grid: { left: 68, right: 58, top: 45, bottom: 45 }, xAxis: { type: 'category', data: data.points.map(point => point.session), axisLabel: { hideOverlap: true } },
            yAxis: [{ type: 'value', scale: true }, { type: 'value', min: 0, max: 100, axisLabel: { formatter: '{value}%' } }],
            series: [{ name: '净值（元）', type: 'line', showSymbol: false, data: data.points.map(point => Number(point.nav_cny)), lineStyle: { color: '#245b86', width: 2 } },
              { name: '现金参考（不计息）', type: 'line', showSymbol: false, data: data.points.map(() => 30000), lineStyle: { type: 'dashed', color: '#9ca9b7' } },
              { name: '现金占比', type: 'line', yAxisIndex: 1, showSymbol: false, data: data.points.map(point => Number(point.cash_fraction) * 100), lineStyle: { color: '#3c8a78', width: 1.5 } }],
          }} /> : <Empty description="没有已完成收盘" />}
          <div className="personal-facts"><Text>空仓收盘 {data.empty_closes} 个</Text><Text>成交 {data.filled_orders} 笔</Text><Text>最高持仓 {Math.max(0, ...data.points.map(point => point.holdings_count))} 只</Text></div>
          <Divider /><Space style={{ marginBottom: 12 }} wrap><Text strong>持仓与账龄</Text><Select aria-label="持仓会话" value={chosenSession} style={{ width: 170 }}
            onChange={setHoldingSession} options={data.points.map(point => ({ label: point.session, value: point.session }))} /></Space>
          <Table size="small" pagination={false} rowKey="instrument" dataSource={chosenSession ? holdingsAt(data, chosenSession) : []} locale={{ emptyText: '该收盘为空仓' }} columns={[
            { title: '股票代码', dataIndex: 'instrument' }, { title: '登记股数', dataIndex: 'raw_shares' },
            { title: '估值单价（元）', dataIndex: 'valuation_price', render: (value: string) => cny(value) },
            { title: '持有会话范围', dataIndex: 'age' },
          ]} /><Paragraph type="secondary" className="personal-note">价格为账本估值口径；停牌承接不是新的成交价。账龄按FIFO原生记录与本窗口会话核对，未知时保持待核对。</Paragraph>
          {data.first_stop_new_session && <Alert className="personal-feedback" type="warning" showIcon title={data.first_stop_new_session + ' 停止新增风险'}
            description={data.first_stop_new_reason === 'STALE_HELD_MARK_REQUIRES_HUMAN_RECONCILIATION' ? '停牌估值需要人工核对。本次没有补造历史恢复动作。' : '冻结风险情景触发停止新增。本次不自动恢复风险。'} />}
          {comparison && <Alert className="personal-feedback" type="info" showIcon title="与自有父研究的冻结预测与经济结果一致" description="本比较验证重放一致性，不是新的盈利或未见历史验证。" />}
          <Divider /><Space wrap><Button loading={busy} onClick={() => { void download(segment + '/' + (data.completed_prefix_only ? 'completed-close-prefix.json' : 'positions.json')) }}>下载持仓与净值</Button>
            <Button loading={busy} onClick={() => { void download(segment + '/execution-orders.json') }}>下载成交明细</Button><Button loading={busy} onClick={() => { void download('predictions.parquet') }}>下载冻结预测</Button>
            <Button loading={busy} onClick={() => { void download('acceptance.json') }}>下载审计回执</Button></Space>
        </>}
      </Card></Col></Row>
      <footer className="personal-footer"><Text type="secondary">风险预算10%，不保证跳空、跌停或停牌时的成交止损。研究环境 · LIVE关闭 · {session?.authenticated && paperState === 'enabled' ? 'PAPER研究模拟已启用' : session?.authenticated && paperState === 'disabled' ? 'PAPER未启用' : 'PAPER状态待核对'}</Text></footer>
    </div>
    <Modal title="个人研究登录" open={loginOpen} footer={null} onCancel={() => setLoginOpen(false)} destroyOnHidden>
      <Form form={loginForm} layout="vertical" onFinish={values => { void login(values) }}><Form.Item label="个人研究用户名" name="user" rules={[{ required: true }]}><Input autoComplete="username" /></Form.Item>
        <Form.Item label="个人研究密码" name="password" rules={[{ required: true }]}><Input.Password autoComplete="current-password" /></Form.Item><Button type="primary" block htmlType="submit" loading={busy}>登录个人研究</Button></Form>
    </Modal>
    <Modal title="审计详情" open={advanced} onCancel={() => setAdvanced(false)} footer={null} width={760}><Paragraph type="secondary">冻结身份及原始审计回执用于复核；完成不会提升经济、PIT、盈利或账户准入。</Paragraph><pre className="personal-audit">{JSON.stringify({ job_id: selected, parent_result_id: view?.detail?.parent_result_id,
      result_id: view?.detail?.result_id, prediction_sha256: view?.detail?.prediction_sha256, model_fit_count: view?.detail?.model_fit_count,
      terminal_reason: view?.terminal_reason, comparison }, null, 2)}</pre></Modal>
  </ConfigProvider>
}
