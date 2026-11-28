import { useEffect, useRef, useState } from 'react'
import { Alert, Button, Card, Checkbox, Descriptions, Empty, Input, Select, Space, Table, Tabs, Tag, Typography } from 'antd'
import { alphaModelId, checkedNativeCatalog, checkedNativeJob, checkedNativeJobs, checkedNativeResult, completedNativeJob, datasetSupportsModel, defaultNativeSpec, factorLabels, jobLabels, localServiceHealth, localServiceMaxAgeMs, nativeConstantWarning, nativeRequest, NativeRequestError, pollNativeJob, readPending, selectedFrozenRidge, selectedNativeTemplate, selectionIssue, submissionFor } from '../research/nativeWorkbench'
import type { LocalServiceHealth, NativeCatalog, NativeExecutionProfile, NativeJob, NativeModelId, NativeResult, NativeResultRow, NativeSpec, Submission, WorkbenchCatalog } from '../research/nativeWorkbench'
import { canonicalJson } from '../research/strategyIdentity'
import { metricText } from '../research/platformExperiments'
import { useResearchWorkflow } from './ResearchWorkflowProvider'

const pendingKey = 'qtrade.native-research-pending.v1'
const segmentNames = { train: '训练', valid: '验证', test: '测试' }
function pendingFromStorage() {
  try { return readPending(window.sessionStorage.getItem(pendingKey)) } catch { return null }
}
function friendly(reason: unknown, fallback: string) { return reason instanceof NativeRequestError ? reason.message : fallback }
function resultSignal(row: NativeResultRow, catalog: NativeCatalog) {
  if (row.signal_kind === 'QLIB_ALPHA158_LGBM') return 'Alpha158 · LightGBM'
  if (row.signal_kind === 'FACTOR_RIDGE') return 'Ridge 因子模型'
  const factor = catalog.factors.find(value => value.id === row.factor_ref?.definition_sha256)
  return factor ? factorLabels[factor.alias] ?? '已冻结因子' : '已冻结信号'
}
function ExecutionSettings({ value, title }: { value: NativeExecutionProfile; title: string }) {
  return <Descriptions title={title} column={{ xs: 1, sm: 2 }} size="small" items={[
    { key: 'topk', label: '持仓 / 每日淘汰', children: `${value.portfolio.topk} / ${value.portfolio.n_drop} 只` },
    { key: 'hold', label: '最少持有 / 仓位', children: `${value.portfolio.hold_thresh} 会话 / ${Number(value.portfolio.risk_degree) * 100}%` },
    { key: 'cost', label: '买入 / 卖出成本', children: `${value.execution.buy_cost_bps} / ${value.execution.sell_cost_bps} bp` },
    { key: 'min', label: '最低费用 / 初始资金', children: `${value.execution.min_cost} / ${value.execution.initial_cash} 元` },
    { key: 'timing', label: '执行与估值', children: '信号后下一交易日开盘；持仓使用当日有效收盘价，缺失严格拒绝' },
  ]} />
}
function ExperimentReview({ catalog, spec }: { catalog: NativeCatalog; spec: NativeSpec }) {
  const data = catalog.datasets.find(row => row.id === spec.data_id)
  const frozen = selectedFrozenRidge(catalog, spec)
  const execution = catalog.strategy_templates ? selectedNativeTemplate(catalog, spec) : catalog.execution_profile
  const factors = spec.factor_ids.map(id => catalog.factors.find(row => row.id === id))
  const segment = spec.segments.find(row => row.name === spec.portfolio_segment)
  return <Card type="inner" title="本次实验核对" role="region" aria-label="本次实验核对">
    <Typography.Paragraph>以下内容随当前选择更新；提交后以任务保存的选择为准。改变数据、因子顺序或训练切分时，不能沿用不匹配的冻结模型。</Typography.Paragraph>
    <Descriptions column={{ xs: 1, sm: 2 }} size="small" items={[
      { key: 'data', label: '数据范围', children: data ? `${data.label} · ${data.instrument_count} 只` : '当前范围不可核验' },
      { key: 'version', label: '数据版本', children: data ? <Typography.Text copyable>{data.data_binding.data_version_id}</Typography.Text> : '未知' },
      { key: 'window', label: '冻结决策窗口', children: data ? `${data.sessions[0]}—${data.sessions.at(-1)}` : '未知' },
      { key: 'evaluation', label: '本次组合评价段', children: segment ? `${segmentNames[segment.name]} · ${segment.start}—${segment.end}` : '未知' },
      { key: 'method', label: '模型使用方式', children: frozen ? '复用原模型与处理器，不重新拟合'
        : spec.model_id === 'factor-feature-ridge-alpha1' ? '按本次训练段拟合新的固定 Ridge'
          : spec.model_id === alphaModelId ? '按本次训练段拟合 Alpha158 · LightGBM' : '逐因子对照，无拟合模型' },
      { key: 'template', label: '策略模板', children: catalog.strategy_templates ? selectedNativeTemplate(catalog, spec)?.label ?? '当前模板不可核验' : '原固定组合配置' },
    ]} />
    <Typography.Paragraph strong>{spec.model_id === alphaModelId ? '输入：原生 Alpha158 的158项特征；不使用登记因子选择'
      : spec.model_id === 'factor-only' ? '逐因子对照顺序' : '模型因子输入顺序'}</Typography.Paragraph>
    {spec.model_id !== alphaModelId && <ol aria-label="本次因子输入顺序">{factors.map((factor, index) => <li key={spec.factor_ids[index]}>
      {factor ? `${factorLabels[factor.alias] ?? factor.alias} · ${factor.ref.factor_id}` : '当前因子不可核验'}
      {factor && <details><summary>因子版本与定义</summary><Typography.Paragraph copyable>版本：{factor.ref.factor_version}</Typography.Paragraph>
        <Typography.Paragraph copyable>定义：{factor.ref.definition_sha256}</Typography.Paragraph></details>}
    </li>)}</ol>}
    {frozen && <Descriptions column={1} size="small" items={[
      { key: 'model', label: '原冻结模型', children: <Typography.Text copyable>{frozen.model_id}</Typography.Text> },
      { key: 'specification', label: '模型规格 SHA256', children: <Typography.Text copyable>{frozen.specification_sha256}</Typography.Text> },
      { key: 'manifest', label: '模型清单 SHA256', children: <Typography.Text copyable>{frozen.manifest_sha256}</Typography.Text> },
    ]} />}
    <Typography.Paragraph>切分：{spec.segments.map(row => `${segmentNames[row.name]} ${row.start}—${row.end}`).join('；')}。标签终点按原合同清洗。</Typography.Paragraph>
    {execution && <ExecutionSettings value={execution} title="本次选择的组合与成本" />}
  </Card>
}
function NativeResults({ value, catalog }: { value: NativeResult; catalog: NativeCatalog }) {
  const rows = value.comparison.rows
  if (rows.length === 0) return <Empty description="此任务尚无可展示的已核验结果；不显示零收益" />
  const table = (chosen: NativeResultRow[], kind: 'net' | 'ic' | 'rejected') => <Table rowKey="row_id" dataSource={chosen} pagination={false} scroll={{ x: kind === 'net' ? 1100 : 650 }} columns={[
    { title: '信号', render: (_, row) => resultSignal(row, catalog) },
    ...(kind === 'net' ? [
      { title: '同组名次', render: (_: unknown, row: NativeResultRow) => row.performance_rank ?? '不排名' },
      { title: '净收益', render: (_: unknown, row: NativeResultRow) => metricText(row.metrics?.total_return_net, true) },
      { title: '最大回撤', render: (_: unknown, row: NativeResultRow) => metricText(row.metrics?.max_drawdown, true) },
      { title: '日均换手', render: (_: unknown, row: NativeResultRow) => metricText(row.metrics?.mean_daily_turnover, true) },
      { title: '实际费用（元）', render: (_: unknown, row: NativeResultRow) => row.fees_cny === null || row.fees_cny === undefined ? '未提供' : <Typography.Text title={row.fees_cny}>{Number(row.fees_cny).toFixed(2)}</Typography.Text> },
      { title: '基准收益', render: (_: unknown, row: NativeResultRow) => metricText(row.metrics?.benchmark_return, true) },
      { title: '参考基准', render: (_: unknown, row: NativeResultRow) => row.benchmark === 'CASH_ZERO_REFERENCE' ? '现金零收益参考，并非市场指数' : row.benchmark?.trim() || '未提供' },
    ] : kind === 'ic' ? [
      { title: 'IC', render: (_: unknown, row: NativeResultRow) => nativeConstantWarning(row) ? '未定义' : metricText(row.ic?.ic) },
      { title: 'Rank IC', render: (_: unknown, row: NativeResultRow) => nativeConstantWarning(row) ? '未定义' : metricText(row.ic?.rank_ic) },
      { title: '样本数', render: (_: unknown, row: NativeResultRow) => row.ic_sample_count ?? '未提供' },
    ] : [{ title: '结果', render: () => '未提供有效收益，不排名' }]),
  ]} />
  const groups = (kind: 'NET_PORTFOLIO' | 'IC_DIAGNOSTIC') => {
    const chosen = value.comparison.groups.filter(group => group.kind === kind)
    return chosen.length ? <Space orientation="vertical" style={{ width: '100%' }}>{chosen.map((group, index) => <Card key={group.group_id} type="inner" title={`${kind === 'NET_PORTFOLIO' ? '净组合合同组' : 'IC 同样本组'} ${index + 1}`}>
      <Typography.Paragraph>仅本组内可比；不同组不合并排名。</Typography.Paragraph>
      {table(group.row_ids.map(id => rows.find(row => row.row_id === id)!), kind === 'NET_PORTFOLIO' ? 'net' : 'ic')}
      <details><summary>本组核验凭证</summary><Typography.Text copyable>合同摘要：{group.contract_sha256}</Typography.Text></details>
    </Card>)}</Space> : <Empty description="没有符合条件的同组结果" />
  }
  const rejected = rows.filter(row => row.state === 'FAILED_NO_ACCEPTED_BACKTEST_RESULT')
  const ridgeModels = rows.flatMap(row => {
    const ref = row.model_ref
    if (row.signal_kind !== 'FACTOR_RIDGE' || row.state !== 'ACCEPTED_RESEARCH_RESULT' || !ref
      || typeof ref.experiment_id !== 'string' || !/^factor-model-[a-f0-9]{32}$/.test(ref.experiment_id)
      || typeof ref.specification_sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(ref.specification_sha256)
      || typeof ref.manifest_sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(ref.manifest_sha256)) return []
    return [{ id: row.row_id, model: ref.experiment_id, specification: ref.specification_sha256, manifest: ref.manifest_sha256 }]
  })
  return <Space orientation="vertical" style={{ width: '100%' }}>
    <Typography.Paragraph>以下为已核验的事后研究结果。净组合与 IC 分开比较；失败和空值不视为零收益。</Typography.Paragraph>
    {ridgeModels.map(ref => <div key={ref.id}>
      <Typography.Paragraph>结果记录的 Ridge 模型：{ref.model}</Typography.Paragraph>
      <Typography.Paragraph copyable>结果模型规格：{ref.specification}</Typography.Paragraph>
      <Typography.Paragraph copyable>结果模型清单：{ref.manifest}</Typography.Paragraph>
    </div>)}
    {rows.some(row => nativeConstantWarning(row)) && <Alert type="warning" showIcon title="常数预测；无横截面区分，IC/RankIC未定义；净收益不能视为模型选股能力" />}
    {rejected.length > 0 && <Alert type="warning" showIcon title={`${rejected.length} 项信号未产生可接受的回测结果`} description="严格估值或其他研究校验未通过；没有被接受的净值、收益或名次。" />}
    <Tabs items={[
      { key: 'net', label: '净组合结果', children: groups('NET_PORTFOLIO') },
      { key: 'ic', label: 'IC 诊断', children: groups('IC_DIAGNOSTIC') },
      { key: 'rejected', label: `拒绝结果（${rejected.length}）`, children: rejected.length ? table(rejected, 'rejected') : <Empty description="没有被拒绝的信号" /> },
    ]} />
  </Space>
}

export function NativeWorkbench() {
  const { catalog: workflowCatalog, session, refresh } = useResearchWorkflow()
  const isolated = workflowCatalog?.worker.state === 'INDEPENDENT_LOCAL_WORKBENCH'
  const [identity, setIdentity] = useState<{ authenticated: boolean; user: string | null } | null>(null)
  const authenticated = identity?.authenticated ?? session.authenticated
  const [catalog, setCatalog] = useState<WorkbenchCatalog | null>(null)
  const [health, setHealth] = useState<LocalServiceHealth | null>(null)
  const [draft, setDraft] = useState<NativeSpec | null>(null)
  const [pending, setPending] = useState<Submission | null>(pendingFromStorage)
  const [job, setJob] = useState<NativeJob | null>(null)
  const [jobs, setJobs] = useState<NativeJob[]>([])
  const [result, setResult] = useState<NativeResult | null>(null)
  const [failedResultJob, setFailedResultJob] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [loginBusy, setLoginBusy] = useState(false)
  const [canEditRejected, setCanEditRejected] = useState(false)
  const [revision, setRevision] = useState(0)
  const [user, setUser] = useState('')
  const [password, setPassword] = useState('')
  const submitting = useRef(false)
  const enabled = catalog?.enabled ? catalog : null
  const executorBlocked = health?.worker_process_running === false || isolated && !health

  useEffect(() => {
    let active = true
    let request: AbortController | null = null
    let expiry: number | undefined
    const poll = async () => {
      if (request) return
      request = new AbortController()
      try {
        const value = await localServiceHealth(request.signal)
        if (!active) return
        setHealth(value)
        window.clearTimeout(expiry)
        expiry = window.setTimeout(() => setHealth(null),
          Math.max(0, Math.min(localServiceMaxAgeMs,
            Date.parse(value.observed_at) + localServiceMaxAgeMs - Date.now())))
      } catch {
        if (active) { setHealth(null); window.clearTimeout(expiry) }
      } finally { request = null }
    }
    void poll()
    const timer = window.setInterval(() => void poll(), 10_000)
    return () => { active = false; request?.abort(); window.clearInterval(timer); window.clearTimeout(expiry) }
  }, [revision])

  useEffect(() => {
    const controller = new AbortController()
    void nativeRequest('', undefined, controller.signal).then(checkedNativeCatalog).then(value => {
      if (controller.signal.aborted) return
      setCatalog(value); setLoading(false); setError(null)
      if (value.enabled) {
        const saved = pendingFromStorage()
        setDraft(saved?.spec ?? defaultNativeSpec(value.datasets[0], value))
      }
    }).catch(reason => {
      if (!controller.signal.aborted) { setCatalog(null); setLoading(false); setError(friendly(reason, '可执行研究目录校验未通过，请刷新后重试')) }
    })
    return () => controller.abort()
  }, [revision])

  useEffect(() => {
    if (!authenticated || !enabled) return
    const controller = new AbortController()
    void nativeRequest('/jobs', undefined, controller.signal).then(value => checkedNativeJobs(value, enabled)).then(value => {
      if (!controller.signal.aborted) setJobs(value)
    }).catch(reason => {
      if (controller.signal.aborted) return
      if (reason instanceof NativeRequestError && [401, 403].includes(reason.status)) setIdentity({ authenticated: false, user: null })
      setError(friendly(reason, '任务列表暂不可核验，请稍后刷新'))
    })
    return () => controller.abort()
  }, [authenticated, enabled, revision])

  useEffect(() => {
    if (!job || !authenticated || !pollNativeJob(job.state)) return
    const controller = new AbortController()
    let timer: number
    const poll = async () => {
      try {
        const value = await checkedNativeJob(await nativeRequest('/jobs/' + job.job_id, undefined, controller.signal), job)
        if (controller.signal.aborted) return
        setJob(value); setJobs(rows => [value, ...rows.filter(row => row.job_id !== value.job_id)])
        setError(null)
        if (pollNativeJob(value.state)) timer = window.setTimeout(() => void poll(), 4000)
      } catch (reason) {
        if (controller.signal.aborted) return
        if (reason instanceof NativeRequestError && [401, 403].includes(reason.status)) setIdentity({ authenticated: false, user: null })
        setError(friendly(reason, '任务状态连接中断；保留上次核验状态，等待重新核对'))
        timer = window.setTimeout(() => void poll(), 4000)
      }
    }
    timer = window.setTimeout(() => void poll(), 4000)
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [job, authenticated])

  useEffect(() => {
    if (!job || !authenticated || !completedNativeJob(job.state)) return
    const controller = new AbortController()
    void nativeRequest('/jobs/' + job.job_id + '/result', undefined, controller.signal)
      .then(value => checkedNativeResult(value, job, enabled ?? undefined)).then(value => {
        if (!controller.signal.aborted) { setResult(value); setFailedResultJob(null); setError(null) }
      }).catch(reason => {
        if (controller.signal.aborted) return
        if (reason instanceof NativeRequestError && [401, 403].includes(reason.status)) setIdentity({ authenticated: false, user: null })
        setFailedResultJob(job.job_id)
        setError(friendly(reason, '任务结果校验未通过；暂不展示收益'))
      })
    return () => controller.abort()
  }, [job, authenticated, enabled])

  const login = async () => {
    if (loginBusy) return
    setLoginBusy(true); setError(null)
    try {
      const reply = await nativeRequest('/login', { user, password }) as { authenticated?: unknown; user?: unknown; scope?: unknown }
      if (reply.authenticated !== true || typeof reply.user !== 'string' || reply.scope !== 'RESEARCH_JOBS_ONLY') throw new Error('invalid login')
      setIdentity({ authenticated: true, user: reply.user })
      await refresh()
    } catch (reason) { setIdentity({ authenticated: false, user: null }); setError(friendly(reason, '研究登录未完成，请重新登录')) }
    finally { setPassword(''); setLoginBusy(false) }
  }
  const acceptJob = (value: NativeJob) => {
    setJob(value); setResult(null); setFailedResultJob(null)
    setJobs(rows => [value, ...rows.filter(row => row.job_id !== value.job_id)])
    window.sessionStorage.removeItem(pendingKey); setPending(null); setCanEditRejected(false)
  }
  const submit = async () => {
    if (submitting.current || !enabled || !draft || !authenticated || executorBlocked
      || health && Date.now() - Date.parse(health.observed_at) >= localServiceMaxAgeMs) return
    submitting.current = true; setBusy(true); setError(null); setCanEditRejected(false)
    try {
      const body = pending ?? submissionFor(enabled, draft, crypto.randomUUID().replaceAll('-', ''))
      window.sessionStorage.setItem(pendingKey, JSON.stringify(body))
      setPending(body)
      acceptJob(await checkedNativeJob(await nativeRequest('/jobs', body), {
        ...body, ...(body.catalog_sha256 === enabled.catalog_sha256 ? { profile_sha256: enabled.profile_sha256 } : {}),
      }, enabled))
    } catch (reason) {
      if (reason instanceof NativeRequestError) {
        if ([401, 403].includes(reason.status)) setIdentity({ authenticated: false, user: null })
        setCanEditRejected([409, 422].includes(reason.status))
      }
      setError(friendly(reason, '提交是否生效尚未确认；请保留本次选择，使用原任务编号重试'))
    } finally { submitting.current = false; setBusy(false) }
  }
  const checkPending = async () => {
    if (!pending || submitting.current) return
    submitting.current = true; setBusy(true)
    try { acceptJob(await checkedNativeJob(await nativeRequest('/jobs/' + pending.job_id), pending, enabled ?? undefined)); setError(null) }
    catch (reason) { setError(friendly(reason, '原任务暂不可核验；继续保留原编号和选择')) }
    finally { submitting.current = false; setBusy(false) }
  }
  const change = (value: NativeSpec) => { setDraft(value); setError(null) }
  const data = enabled?.datasets.find(row => row.id === draft?.data_id)
  const model = enabled?.models.find(row => row.id === draft?.model_id)
  const alpha = model?.id === alphaModelId ? model : null
  const strategy = enabled && draft ? selectedNativeTemplate(enabled, draft) : undefined
  const frozenModel = enabled && draft ? selectedFrozenRidge(enabled, draft) : undefined
  const execution = enabled?.strategy_templates ? strategy : enabled?.execution_profile
  const chooseModel = (modelId: NativeModelId) => {
    if (!enabled || !draft) return
    const selected = enabled.models.find(row => row.id === modelId)
    if (!selected) return
    const target = data && datasetSupportsModel(data, selected) ? data : enabled.datasets.find(row => datasetSupportsModel(row, selected))
    if (!target) return
    const next = defaultNativeSpec(target, enabled, modelId)
    if (next) change({ ...next, ...(target.id === draft.data_id ? { segments: draft.segments } : {}),
      ...(draft.strategy_id !== undefined ? { strategy_id: draft.strategy_id } : {}),
      factor_ids: modelId === alphaModelId ? [] : draft.factor_ids.length ? draft.factor_ids : enabled.factors.slice(0, 3).map(row => row.id) })
  }
  const issue = enabled && draft ? selectionIssue(draft, enabled) : '请选择可用的数据范围'
  const sameSubmitted = job && draft && job.catalog_sha256 === enabled?.catalog_sha256 && canonicalJson(job.spec) === canonicalJson(draft)
  return <Card title="可执行研究工作台" loading={loading} extra={<Button disabled={busy || loginBusy} onClick={() => { setLoading(true); setRevision(value => value + 1) }}>刷新研究环境</Button>}>
    <Space orientation="vertical" style={{ width: '100%' }} size="middle">
      {error && <Alert type="error" showIcon title={error} />}
      {!catalog && !loading && <Empty description="可执行研究环境不可用；没有可提交的实验" />}
      {catalog?.enabled === false && <Alert type="info" showIcon title="尚未配置可执行研究环境" description="完成数据、因子和执行预算配置后，才会开放真实任务提交。" />}
      {enabled && <>
        {health ? <Alert type={health.worker_process_running ? 'success' : 'warning'} showIcon
          title={health.worker_process_running ? '独立串行执行器运行中' : '独立串行执行器已停止'}
          description={health.worker_process_running ? '已核对当前服务状态；任务依次领取，异常中断不自动重跑。' : '提交入口暂停；需由操作员检查，页面不会重启执行器。'} />
          : <Alert type="warning" showIcon title="执行器尚未确认在线" description={isolated
            ? '独立执行器状态未知，提交入口暂停；等待重新核对，页面不会重启执行器。'
            : '当前按单次执行方式运行；提交后可能等待启动。排队不代表已经回测，运行中断需人工核验。'} />}
        <Typography.Paragraph>选择已批准的数据与研究方法，提交逐因子对照回测、固定 Ridge 因子特征组合，或独立批准的 Alpha158 小范围试验。结果是事后研究，受样本筛选与幸存者偏差影响；不授予连续账户或实盘权限。</Typography.Paragraph>
        {!authenticated && <Card type="inner" title="登录研究账户">
          <Space wrap>
            <Input aria-label="工作台研究账户" autoComplete="username" value={user} placeholder="研究账户" disabled={loginBusy} onChange={event => setUser(event.target.value)} />
            <Input.Password aria-label="工作台研究密码" autoComplete="current-password" value={password} placeholder="研究密码" maxLength={256} disabled={loginBusy} onChange={event => setPassword(event.target.value)} />
            <Button loading={loginBusy} disabled={!user || !password} onClick={() => void login()}>登录并开放研究提交</Button>
          </Space>
        </Card>}
        {draft && <>
          <div className="backtest-lab-grid">
            <label>冻结数据 <Select aria-label="原生研究数据" value={draft.data_id} disabled={busy || !!pending} options={enabled.datasets.filter(row => !!model && datasetSupportsModel(row, model)).map(row => ({ value: row.id, label: `${row.label} · ${row.instrument_count} 只 · ${row.sessions[0]}—${row.sessions.at(-1)}` }))} onChange={value => {
              const selected = enabled.datasets.find(row => row.id === value)
              if (selected) { const next = defaultNativeSpec(selected, enabled, draft.model_id); if (next) change({ ...next, factor_ids: draft.factor_ids,
                ...(draft.strategy_id !== undefined ? { strategy_id: draft.strategy_id } : {}) }) }
            }} /></label>
            <label>研究方法 <Select aria-label="原生研究模型" value={draft.model_id} disabled={busy || !!pending} options={enabled.models.map(row => ({ value: row.id, label: row.id === 'factor-only' ? '逐因子对照回测' : row.id === alphaModelId ? 'Alpha158 · LightGBM · close1 试验' : '固定 Ridge · 因子特征组合 · α=1' }))} onChange={chooseModel} /></label>
            {draft.model_id === 'factor-feature-ridge-alpha1' && enabled.frozen_ridge_models && <label>模型工件 <Select aria-label="原生研究冻结模型" value={draft.frozen_model_id ?? '_train'} disabled={busy || !!pending}
              options={[{ value: '_train', label: '按本次切分训练新的固定 Ridge' }, ...enabled.frozen_ridge_models.map(row => ({ value: row.id, label: `复用 · ${row.label}` }))]}
              onChange={id => {
                if (id === '_train') { const next = { ...draft }; delete next.frozen_model_id; change(next); return }
                const saved = enabled.frozen_ridge_models?.find(row => row.id === id)
                if (saved) change({ ...draft, data_id: saved.data_id, frozen_model_id: saved.id,
                  factor_ids: saved.ordered_factor_refs.map(ref => ref.definition_sha256), segments: structuredClone(saved.segments) })
              }} /></label>}
            {enabled.strategy_templates && <label>批准组合策略 <Select aria-label="原生研究策略模板" value={draft.strategy_id ?? enabled.default_strategy_id}
              disabled={busy || !!pending} options={enabled.strategy_templates.map(row => ({ value: row.id,
                label: `${row.label} · Topk${row.portfolio.topk} / ${Number(row.portfolio.risk_degree) * 100}%` }))}
              onChange={strategy_id => change({ ...draft, strategy_id })} /></label>}
            <label>组合评价区间 <Select aria-label="原生组合评价区间" value={draft.portfolio_segment} disabled={busy || !!pending} options={[{ value: 'valid', label: '验证段' }, { value: 'test', label: '测试段 · 事后研究' }]} onChange={value => change({ ...draft, portfolio_segment: value })} /></label>
          </div>
          {frozenModel && <Alert type="info" showIcon title="复用原模型与训练处理器；不重新拟合" description="因子顺序、数据绑定和原训练切分保持冻结。仍是已观察历史的组合对照，不构成模拟交易授权。" />}
          {!alpha && <fieldset disabled={busy || !!pending || !!frozenModel} style={{ border: 0, padding: 0 }}><legend>因子特征 · 选择一至四项</legend><Space wrap>{enabled.factors.map(factor => <Checkbox key={factor.id} checked={draft.factor_ids.includes(factor.id)} onChange={event => change({ ...draft, factor_ids: event.target.checked ? [...draft.factor_ids, factor.id] : draft.factor_ids.filter(id => id !== factor.id) })}>{factorLabels[factor.alias] ?? '已冻结因子'}</Checkbox>)}</Space></fieldset>}
          {draft.model_id === 'factor-feature-ridge-alpha1' && <Typography.Paragraph>固定 α=1，处理器仅在训练段拟合；切分边界按标签终点清洗。此处不调参，也不宣称未知样本表现。</Typography.Paragraph>}
          {alpha && <Card type="inner" title="Alpha158 固定试验配方">
            <Typography.Paragraph>使用原生 Alpha158 的 158 项特征，不使用注册因子输入。close1 标签为当日收盘至下一交易日收盘收益；组合仍在信号后下一交易日开盘执行，两种收益口径不同。</Typography.Paragraph>
            <Typography.Paragraph>训练段拟合标准化处理器，特征缺值以 0 处理；这不补行情或持仓价格。固定训练 300 轮、不早停、不在验证或测试段调参；该配方与原模型工作流不同。</Typography.Paragraph>
            <Typography.Paragraph>仅使用本方法明确批准的数据；最多 100 只、64 会话。当前 {data?.instrument_count} 只、{data?.sessions.length} 会话；无需注册因子选择。</Typography.Paragraph>
            <Typography.Paragraph>批准预算：最多 {alpha.budgets.model.feature_cells.toLocaleString()} 个特征单元，特征存储 {(alpha.budgets.model.feature_bytes / 1024 ** 2).toFixed(0)} MiB，模型阶段 {alpha.budgets.model.total_seconds} 秒、组合阶段 {alpha.budgets.portfolio.total_seconds} 秒。</Typography.Paragraph>
            <Typography.Text copyable>配方摘要：{alpha.recipe_sha256}</Typography.Text>
          </Card>}
          <div className="backtest-lab-grid">{draft.segments.map((segment, index) => <div key={segment.name}><Typography.Text strong>{segmentNames[segment.name]}段</Typography.Text>{(['start', 'end'] as const).map(edge => <label key={edge}>{edge === 'start' ? '开始' : '结束'}<Input type="date" aria-label={`原生${segmentNames[segment.name]}${edge === 'start' ? '开始' : '结束'}`} value={segment[edge]} min={data?.sessions[0]} max={data?.sessions.at(-1)} disabled={busy || !!pending || !!frozenModel} onChange={event => change({ ...draft, segments: draft.segments.map((row, ordinal) => ordinal === index ? { ...row, [edge]: event.target.value } : row) })} /></label>)}</div>)}</div>
          {issue && <Alert type="warning" showIcon title={issue} />}
          {enabled.strategy_templates && <Typography.Paragraph>模板仅复用冻结的 TopkDropout 组合与成本设置。原五股研究观察不授予其他数据范围的前向资格；不同设置的净结果分别分组。</Typography.Paragraph>}
          <ExperimentReview catalog={enabled} spec={draft} />
          {pending && <Alert type="warning" showIcon title={`保留待核验提交 ${pending.job_id.slice(0, 8)}`} description="重试始终使用相同编号和完全相同的选择；核验前锁定配置，避免重复创建任务。" />}
          <Space wrap>
            <Button type="primary" loading={busy} disabled={!authenticated || executorBlocked || !pending && (!!issue || !!sameSubmitted)} onClick={() => void submit()}>{pending ? '重试提交同一任务' : sameSubmitted ? '本次选择已提交' : '提交研究实验'}</Button>
            {pending && <Button disabled={busy || !authenticated} onClick={() => void checkPending()}>核对原任务</Button>}
            {pending && canEditRejected && <Button disabled={busy} onClick={() => { window.sessionStorage.removeItem(pendingKey); setPending(null); setCanEditRejected(false); setError(null); if (!data) setDraft(defaultNativeSpec(enabled.datasets[0], enabled)) }}>修改选择并使用新任务编号</Button>}
          </Space>
        </>}
        {jobs.length > 0 && <label>已提交实验 <Select aria-label="原生研究任务" value={job?.job_id} style={{ width: '100%' }} disabled={busy} placeholder="选择已提交任务" options={jobs.map(row => ({ value: row.job_id, label: `${row.job_id.slice(0, 8)} · ${jobLabels[row.state]}` }))} onChange={value => { const selected = jobs.find(row => row.job_id === value); if (selected) { setJob(selected); setResult(null); setFailedResultJob(null); setError(null) } }} /></label>}
        {job && <Card type="inner" title={`研究任务 ${job.job_id.slice(0, 8)}`}><Tag color={job.state === 'FAILED' ? 'red' : completedNativeJob(job.state) ? 'green' : 'blue'}>{jobLabels[job.state]}</Tag>
          {job.model_artifact && <>
            <Typography.Paragraph>任务冻结模型：{job.model_artifact.label} · {job.model_artifact.model_id}</Typography.Paragraph>
            <Typography.Paragraph copyable>模型清单：{job.model_artifact.manifest_sha256}</Typography.Paragraph>
            <Typography.Paragraph>复用原模型和处理器，不重新拟合；当前草稿不会改变此任务的模型身份。</Typography.Paragraph>
          </>}
          {job.strategy_template && <>
            <Typography.Paragraph>任务冻结模板：{job.strategy_template.label}</Typography.Paragraph>
            <ExecutionSettings value={job.strategy_template} title="任务冻结组合与成本" />
            <Typography.Paragraph copyable>任务组合凭证：{job.strategy_template.evidence_sha256}</Typography.Paragraph>
          </>}
          {job.state === 'QUEUED' && <Typography.Paragraph>尚无回测结果；排队提交一小时后失效，请以核验后的任务状态为准。</Typography.Paragraph>}
          {job.state === 'FAILED' && <Empty description="任务失败；没有被接受的净值、收益或排名" />}
          {result && <NativeResults value={result} catalog={enabled} />}
          {completedNativeJob(job.state) && !result && <Typography.Paragraph>{failedResultJob === job.job_id
            ? '任务结果核验未通过；收益未展示。' : '完成状态已确认，正在核验结果；核验通过前不显示收益。'}</Typography.Paragraph>}
        </Card>}
        <details><summary>冻结版本凭证与研究限制</summary><Space orientation="vertical">
          <Typography.Text copyable>研究目录摘要：{enabled.catalog_sha256}</Typography.Text>
          {execution && <Typography.Text copyable>固定组合凭证：{execution.evidence_sha256}</Typography.Text>}
          {strategy && <Typography.Text copyable>参考策略版本：{strategy.strategy_id}</Typography.Text>}
          {data && <Typography.Text copyable>数据版本：{data.data_binding.data_version_id}</Typography.Text>}
          {data && <Typography.Text copyable>原评价请求版本：{data.evaluation_request_source_revision}</Typography.Text>}
          {enabled.factors.map(factor => <Typography.Text key={factor.id} copyable>{factorLabels[factor.alias] ?? '已冻结因子'}：{factor.ref.factor_version}</Typography.Text>)}
          <Typography.Paragraph>冻结窗口合格不等于历史时点可得。完整覆盖面板使用事后可用性筛选；复权与实际执行限制尚未独立认证。</Typography.Paragraph>
        </Space></details>
      </>}
    </Space>
  </Card>
}
