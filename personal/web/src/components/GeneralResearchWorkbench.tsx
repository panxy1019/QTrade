import { useEffect, useRef, useState } from 'react'
import { Alert, Button, Card, Empty, Input, Select, Space, Switch, Table, Tag, Typography } from 'antd'
import { checkedGeneralCatalog, checkedGeneralHealth, checkedGeneralJob, checkedGeneralJobs, checkedGeneralResult, defaultGeneralSpec, compatibleGeneralSpec, compatibleGeneralFrozenModels, clearIncompatibleGeneralFrozenModel, generalFeatureSets, generalRequest, generalStateLabel, validSpec, validPolicyParameters, defaultGeneralTopkParameters } from '../research/generalResearch'
import type { GeneralCatalog, GeneralHealth, GeneralJob, GeneralResult, GeneralSpec, GeneralSubmission } from '../research/generalResearch'
import { useResearchWorkflow } from './ResearchWorkflowProvider'
import { JsonExportButton } from './JsonExportButton'
import { GeneralResearchComparison } from './GeneralResearchComparison'
import { GeneralResearchDiagnostics } from './GeneralResearchDiagnostics'
import { GeneralResearchCurve } from './GeneralResearchCurve'
import { canonicalJson } from '../research/strategyIdentity'
import { generalResearchLabels as labels } from '../research/generalResearchLabels'
import { defaultFeatureRecipe, generalLabelDescription, openAlignedPolicies } from '../research/generalResearch'
import { GeneralFeatureRecipeEditor } from './GeneralFeatureRecipeEditor'

const pendingKey = 'qtrade.general-research-pending.v1'

const labelDescription = generalLabelDescription

function stored(): GeneralSubmission | null {
  try {
    const value = JSON.parse(sessionStorage.getItem(pendingKey) ?? 'null') as GeneralSubmission | null
    return value && /^[a-f0-9]{32}$/.test(value.job_id) && /^[a-f0-9]{64}$/.test(value.catalog_sha256)
      && validSpec(value.spec) ? value : null
  } catch { return null }
}
function elapsed(job: GeneralJob) {
  if (!job.status?.completed_at) return '未结束或未提供'
  const seconds = job.origin ? Number(job.origin.native_elapsed_seconds)
    : (Date.parse(job.status.completed_at) - Date.parse(job.submitted_at)) / 1000
  if (!Number.isFinite(seconds) || seconds < 0) return '未提供'
  const duration = seconds < 60 ? `${Math.round(seconds)} 秒` : `${Math.floor(seconds / 60)} 分 ${Math.round(seconds % 60)} 秒`
  return job.origin ? '原运行 ' + duration : duration
}
function historyScope() { return new URLSearchParams(window.location.hash.split('?')[1] ?? window.location.search).get('scope') === 'history' }
function requestedJob() {
  const query = new URLSearchParams(window.location.hash.split('?')[1] ?? window.location.search)
  const id = (query.get('job') ?? query.get('experiment'))?.replace(/^general-/, '')
  return id && /^[a-f0-9]{32}$/.test(id) ? id : null
}
function text(value: unknown) { return value instanceof Error ? value.message : '通用研究读取失败' }
function metric(value: unknown, percent = false) {
  return value === null || value === undefined || !Number.isFinite(Number(value))
    ? '未定义' : (Number(value) * (percent ? 100 : 1)).toFixed(3) + (percent ? '%' : '')
}
function annualRows(result: GeneralResult): (Record<string, unknown> & { segment: string; policy: string })[] {
  return result.result.portfolio_runs.flatMap(portfolio => Array.isArray(portfolio.annual_performance)
    ? portfolio.annual_performance.filter((row): row is Record<string, unknown> => row !== null && typeof row === 'object' && Number.isInteger(row.year))
      .map(row => ({ ...row, segment: portfolio.segment, policy: portfolio.policy_id })) : [])
}

export function GeneralResearchWorkbench({ mode = 'all' }: { mode?: 'all' | 'create' | 'results' }) {
  const showCreate = mode !== 'results'
  const showResults = mode !== 'create'
  const { catalog: workflow, session } = useResearchWorkflow()
  const enabledMode = workflow?.worker.state === 'ISOLATED_GENERAL_RESEARCH'
  const [catalog, setCatalog] = useState<GeneralCatalog | null>(null)
  const [health, setHealth] = useState<GeneralHealth | null>(null)
  const [draft, setDraft] = useState<GeneralSpec | null>(() => stored()?.spec ?? null)
  const [pending, setPending] = useState<GeneralSubmission | null>(stored)
  const [selected, setSelected] = useState<string | null>(() => requestedJob() ?? (mode !== 'results' ? stored()?.job_id ?? null : null))
  const [historical, setHistorical] = useState(() => mode === 'results' && historyScope())
  const [job, setJob] = useState<GeneralJob | null>(null)
  const [jobs, setJobs] = useState<GeneralJob[]>([])
  const [jobsVerified, setJobsVerified] = useState(false)
  const [result, setResult] = useState<GeneralResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [jobsError, setJobsError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [busy, setBusy] = useState(false)
  const [analysisLoading, setAnalysisLoading] = useState(false)
  const [analysisError, setAnalysisError] = useState<string | null>(null)
  const [revision, setRevision] = useState(0)
  const submitting = useRef(false)
  const analysisRequest = useRef<AbortController | null>(null)
  const pendingRequest = useRef(pending)

  useEffect(() => () => { analysisRequest.current?.abort() }, [selected])
  useEffect(() => {
    if (!showResults) return
    const onHashChange = () => { setHistorical(mode === 'results' && historyScope()); const id = requestedJob(); if (id) setSelected(id) }
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [showResults, mode])

  useEffect(() => {
    if (!enabledMode || !showCreate) return
    let active = true
    let request: AbortController | null = null
    const refresh = async () => {
      if (request) return
      request = new AbortController()
      try {
        const [value, executor] = await Promise.all([
          generalRequest('', undefined, request.signal).then(checkedGeneralCatalog),
          generalRequest('/health', undefined, request.signal).then(value => checkedGeneralHealth(value)),
        ])
        if (!active) return
        setCatalog(value); setHealth(executor); setError(null)
        setDraft(previous => {
          if (!value) return previous
          const current = mode === 'create' ? value.datasets.find(row => row.id === 'unified-a-4422' && row.instrument_count === 4422 && row.submittable && !row.wiring_only) : value.datasets[0]
          const next = previous ?? (current ? defaultGeneralSpec(current, value) : null)
          return next && !pendingRequest.current ? clearIncompatibleGeneralFrozenModel(next, value) : next
        })
      } catch (reason) {
        if (active) { setCatalog(null); setHealth(null); setResult(null); setError(text(reason)) }
      } finally { request = null; if (active) setLoading(false) }
    }
    const initial = window.setTimeout(() => { setLoading(true); void refresh() }, 0)
    const timer = window.setInterval(() => void refresh(), 10_000)
    return () => { active = false; request?.abort(); window.clearTimeout(initial); window.clearInterval(timer) }
  }, [enabledMode, revision, mode, showCreate])

  useEffect(() => {
    if (!enabledMode || !session.authenticated || mode === 'create' && busy) return
    let active = true
    let request: AbortController | null = null
    let completedResult: string | null = null
    const refresh = async () => {
      if (request) return
      request = new AbortController()
      try {
        const list = await generalRequest('/jobs', undefined, request.signal).then(checkedGeneralJobs)
        if (!active) return
        setJobs(list); setJobsVerified(true)
        if (selected) {
          const current = await generalRequest('/jobs/' + selected, undefined, request.signal)
            .then(value => checkedGeneralJob(value, selected))
          if (!active) return
          setJob(current)
          if (showResults && ['COMPLETE', 'COMPLETE_WITH_REJECTIONS'].includes(current.state)) {
            if (completedResult !== selected) {
              setResult(null)
              const accepted = await generalRequest('/jobs/' + selected + '/result', undefined, request.signal)
                .then(value => checkedGeneralResult(value, selected))
              if (!active) return
              setResult(accepted); completedResult = selected
            }
          } else { setResult(null); completedResult = null }
        }
        if (active) setJobsError(null)
      } catch (reason) {
        if (active) { setJobs([]); setJobsVerified(false); setJob(null); setResult(null); completedResult = null; setJobsError(text(reason)) }
      } finally { request = null }
    }
    const initial = window.setTimeout(() => { setJob(null); setResult(null); setAnalysisError(null); void refresh() }, 0)
    const timer = window.setInterval(() => void refresh(), 5000)
    return () => { active = false; request?.abort(); window.clearTimeout(initial); window.clearInterval(timer) }
  }, [enabledMode, session.authenticated, selected, revision, mode, busy, showResults])

  if (!enabledMode) return mode === 'all' ? null : <Alert type="warning" showIcon title="研究服务尚未连接或模式不可核验" />
  const data = catalog?.datasets.find(row => row.id === draft?.dataset_id)
  const features = catalog ? generalFeatureSets(catalog, data) : []
  const feature = features.find(row => row.id === (draft?.feature_set_id ?? 'legacy9'))
  const frozenModels = catalog && draft ? compatibleGeneralFrozenModels(draft, catalog, data) : []
  const nativeReuse = catalog?.execution_backend === 'qlib_core' || catalog?.algorithms.execution_backend === 'qlib_core'
  const topkParameters = draft?.policy_parameters?.topk_dropout === undefined ? undefined
    : { ...defaultGeneralTopkParameters, ...draft.policy_parameters.topk_dropout }
  const locked = busy || pending !== null
  const pendingConfirmed = pending !== null && job?.job_id === pending.job_id
  const visibleJob = !historical || job?.spec.dataset_id !== 'unified-a-4422'
  const currentData = mode !== 'create' || data?.id === 'unified-a-4422' && data.instrument_count === 4422 && !data.wiring_only
  const canSubmit = session.authenticated && catalog && draft && data?.submittable && currentData
    && catalog.submission_allowed !== false && compatibleGeneralSpec(draft, catalog, data)
    && health?.worker_process_running && draft.factor_ids.length > 0 && draft.policy_ids.length > 0
    && draft.portfolio_segments.length > 0 && (draft.model_mode === 'FIT_NEW' || draft.frozen_model_id)
  const change = (update: Partial<GeneralSpec>) => { if (!locked) setDraft(value => value && catalog ? clearIncompatibleGeneralFrozenModel({ ...value, ...update }, catalog) : value) }
  const resetDraft = () => {
    pendingRequest.current = null
    setPending(null); sessionStorage.removeItem(pendingKey); setSelected(null); setJob(null); setResult(null)
    if (mode === 'create' && catalog) {
      const current = catalog.datasets.find(row => row.id === 'unified-a-4422' && row.instrument_count === 4422 && row.submittable && !row.wiring_only)
      setDraft(current ? defaultGeneralSpec(current, catalog) : null)
    }
  }
  const submit = async () => {
    if (submitting.current || !canSubmit || !catalog || !draft) return
    submitting.current = true; setBusy(true); setError(null); setResult(null); setJob(null)
    const spec = structuredClone(draft)
    if (spec.policy_parameters?.topk_dropout?.risk_degree !== undefined) {
      spec.policy_parameters.topk_dropout.risk_degree = Number(spec.policy_parameters.topk_dropout.risk_degree)
    }
    const body = pending ?? { job_id: crypto.randomUUID().replaceAll('-', ''), catalog_sha256: catalog.catalog_sha256, spec }
    pendingRequest.current = body
    setPending(body); setSelected(body.job_id)
    sessionStorage.setItem(pendingKey, JSON.stringify(body))
    try {
      const value = await generalRequest('/jobs', body).then(value => checkedGeneralJob(value, body.job_id))
      setJob(value); setRevision(value => value + 1)
    } catch (reason) { setError(text(reason)) }
    finally { submitting.current = false; setBusy(false) }
  }
  const refreshAnalysis = async () => {
    if (!result || analysisRequest.current) return
    const previous = result, request = new AbortController()
    analysisRequest.current = request
    setAnalysisLoading(true); setAnalysisError(null)
    try {
      const accepted = await generalRequest('/jobs/' + previous.job_id + '/result', undefined, request.signal)
        .then(value => checkedGeneralResult(value, previous.job_id))
      if (request.signal.aborted) return
      if (accepted.profile_sha256 !== previous.profile_sha256
        || canonicalJson(accepted.spec) !== canonicalJson(previous.spec)
        || canonicalJson(accepted.result) !== canonicalJson(previous.result)) throw new Error('原生任务绑定已变化，请核对原始凭证')
      setResult(current => current?.job_id === previous.job_id ? accepted : current)
    } catch (reason) { if (!request.signal.aborted) setAnalysisError(text(reason)) }
    finally { analysisRequest.current = null; setAnalysisLoading(false) }
  }
  return <Card title={mode === 'create' ? '新建研究' : mode === 'results' ? '实验与回测' : '通用研究任务'} loading={loading} extra={<Button disabled={busy} onClick={() => {
    setCatalog(null); setHealth(null); setJobs([]); setJob(null); setResult(null); setRevision(value => value + 1)
  }}>重新读取任务环境</Button>}>
    <Space orientation="vertical" size="middle" style={{ width: '100%' }}>
      {showCreate && <Typography.Paragraph>选择因子、模型和组合政策，设置时间窗口及成本后提交研究。交易在信号后的下一交易会话执行。</Typography.Paragraph>}
      {error && <Alert type="error" showIcon title={error} />}
      {jobsError && <Alert type="warning" showIcon title="任务读取失败，当前状态未知" description={jobsError} />}
      {!session.authenticated && <Alert type="info" showIcon title="请先登录研究账户后提交或读取任务" />}
      {showCreate && !health?.worker_process_running && <Alert type="warning" showIcon title="独立执行器不可核验或已停止，提交关闭" />}
      {showCreate && !catalog && !loading && <Empty description="通用研究目录不可用；不使用旧结果代替当前任务" />}
      {showCreate && catalog && <>
        {mode === 'create' ? <Typography.Paragraph>研究数据：{currentData && data ? `${data.label}${data.instrument_count !== null && !data.label.replaceAll(',', '').includes(String(data.instrument_count)) ? ` · ${data.instrument_count}只` : ''} · 截至 ${data.data_end ?? data.sessions.at(-1) ?? '未知'}` : '当前合格的统一A股数据不可用，提交关闭'}</Typography.Paragraph> :         <label>冻结数据版本 <Select aria-label="通用研究数据版本" style={{ width: 'min(100%, 850px)' }} disabled={locked} value={draft?.dataset_id}
          options={catalog.datasets.map(row => ({ value: row.id, label: `${row.label} · ${row.instrument_count ?? '待核验'}只 · ${row.wiring_only ? '工程接线小样本' : row.submittable ? '正式研究验收通过' : '禁止提交'}` }))}
          onChange={id => { const value = catalog.datasets.find(row => row.id === id); if (value) setDraft(defaultGeneralSpec(value, catalog)) }} /></label>}
        {data && <>
          {data.prepared_decision_start && data.prepared_decision_end && <Typography.Text type="secondary">可选研究评分窗口：{data.prepared_decision_start} 至 {data.prepared_decision_end}；评分窗口与合格数据覆盖分别披露。</Typography.Text>}
          {!data.submittable && <Alert type="error" showIcon title="数据验收未通过，禁止提交大实验" description={`${data.quality.state}：${data.quality.reasons.join('；')}`} />}
          {data.wiring_only && <Alert type="warning" showIcon title="工程接线小样本：不代表约4000股正式数据已验收，不作为研究结论" />}

        </>}
        {catalog.submission_allowed === false && <Alert type="warning" showIcon title="原研究内核已停止新任务写入，历史档案保持只读" />}
        {draft && data && <>
          {catalog.algorithms.feature_sets && <label>特征定义 <Select aria-label="通用研究特征定义" disabled={locked} value={draft.feature_set_id ?? 'legacy9'}
            options={features.map(row => ({ value: row.id, label: labels[row.id] ?? row.label }))} onChange={id => {
              const next = features.find(row => row.id === id)
              if (next) {
                const recipe = id === 'composed_v1' ? defaultFeatureRecipe(catalog, data) : undefined
                change({ feature_set_id: id, factor_ids: recipe ? recipe.map(row => `${row.set}.${row.name}`) : [...next.factor_ids],
                  feature_recipe: recipe,
                  model_id: next.compatible_model_ids.includes(draft.model_id) ? draft.model_id : next.compatible_model_ids[0] })
              }
            }} /></label>}
          {draft.feature_set_id !== 'composed_v1' && <label>因子输入及顺序 <Select mode="multiple" aria-label="通用研究因子" style={{ width: '100%' }} disabled={locked || feature?.selection_mode === 'COMPLETE'} value={draft.factor_ids}
            options={(feature?.factor_ids ?? []).map(id => ({ value: id, label: labels[id] ?? id }))} onChange={value => change({ factor_ids: value })} /></label>}
          <GeneralFeatureRecipeEditor catalog={catalog} data={data} draft={draft} locked={locked} change={change} />
          {catalog.algorithms.processor_registry && <label>特征处理 <Select aria-label="通用研究处理器" disabled={locked}
            style={{ minWidth: 300 }} value={draft.processor_recipe_id ?? catalog.algorithms.processor_registry.default_recipe_id}
            options={catalog.algorithms.processor_registry.recipes.map(row => ({ value: row.id,
              label: row.id === 'zscore_train_v1' ? '训练段 ZScore（原基线）' : row.id === 'zscore_train_cs_rank_label_v1' ? '训练段 ZScore＋截面排序标签（原始收益另行评价）' : '训练段 RobustZScore · 截断至±3' }))}
            onChange={id => change({ processor_recipe_id: id === catalog.algorithms.processor_registry?.default_recipe_id ? undefined : id })} /></label>}
          {catalog.algorithms.label_options && <>
            <label>训练标签 <Select aria-label="通用研究标签" disabled={locked} value={draft.label_id ?? 'hfq_next_close_v1'} style={{ minWidth: 300 }}
              options={catalog.algorithms.label_options.map(row => ({ value: row.id, label: `${row.label} · ${row.horizon_sessions}会话`, disabled: !row.selectable }))}
              onChange={id => {
                const policy = openAlignedPolicies[id]
                const wasAligned = draft.policy_ids.some(value => Object.values(openAlignedPolicies).includes(value))
                change({ label_id: id === 'hfq_next_close_v1' ? undefined : id,
                  ...(policy ? { policy_ids: [policy], policy_parameters: undefined } : wasAligned ? { policy_ids: ['topk_dropout'], policy_parameters: undefined } : {}) })
              }} /></label>
            <Typography.Text type="secondary">标签按共同交易日历的真实价格计算，并在各段边界清除未成熟端点。开盘标签从次日开盘开始，绑定同期限的固定 Top20 调仓政策；收盘标签保留原定义。实际持有可因连续入选或交易受阻延长；毛标签 IC 与扣费组合净收益分别披露。</Typography.Text>
          </>}
          <Space wrap>
            <label>预测模型 <Select aria-label="通用研究模型" style={{ minWidth: 150 }} disabled={locked} value={draft.model_id}
              options={(feature?.compatible_model_ids ?? []).map(id => ({ value: id, label: labels[id] ?? id }))} onChange={value => change({ model_id: value })} /></label>
            <label>模型使用方式 <Select aria-label="通用模型使用方式" style={{ minWidth: 180 }} disabled={locked} value={draft.model_mode}
              options={[{ value: 'FIT_NEW', label: '按训练段拟合新模型' }, { value: 'REUSE_FROZEN', label: '复用已冻结模型，不拟合' }]}
              onChange={value => change({ model_mode: value, frozen_model_id: null })} /></label>
            {draft.model_mode === 'REUSE_FROZEN' && <label>冻结模型 <Select aria-label="通用冻结模型" style={{ minWidth: 250 }} disabled={locked} value={draft.frozen_model_id}
              placeholder="选择兼容的冻结模型" options={frozenModels.map(row => ({ value: row.id, label: `工件 ${row.id.slice(0, 8)} · ${row.reuse_binding?.state === 'CHECKABLE' ? labels[row.reuse_binding.feature_set_id] ?? row.reuse_binding.feature_set_id : ''} · ${labels[row.model_id ?? ''] ?? row.model_id ?? '算法未知'} · ${row.train_start && row.train_end ? row.train_start + ' 至 ' + row.train_end : '训练范围未知'}` }))} onChange={value => change({ frozen_model_id: value })} /></label>}
          </Space>
          {draft.model_mode === 'REUSE_FROZEN' && <Typography.Text type="secondary">数据绑定、有序因子、标签、模型参数、处理器、训练边界及运行环境必须完全一致；不兼容时保留明确失败，不重新拟合。</Typography.Text>}
          {draft.model_mode === 'REUSE_FROZEN' && !frozenModels.length && <Alert type="warning" showIcon title={nativeReuse && (!data.preparation_sha256 || catalog.frozen_models.some(row => row.reuse_binding?.state !== 'CHECKABLE')) ? '冻结模型复用绑定缺失或不可核验，禁止复用。' : '当前选择没有兼容的冻结模型；请核对特征定义、有序因子、完整三段及数据准备版本。'} />}
          <label>组合政策 <Select mode="multiple" aria-label="通用组合政策" style={{ width: '100%' }} disabled={locked} value={draft.policy_ids}
            options={catalog.algorithms.policy_ids.map(id => ({ value: id, label: labels[id] ?? id, disabled: draft.label_id && openAlignedPolicies[draft.label_id] ? id !== openAlignedPolicies[draft.label_id] : Object.values(openAlignedPolicies).includes(id) }))}
            onChange={value => change({ policy_ids: value, policy_parameters: value.includes('topk_dropout') ? draft.policy_parameters : undefined })} /></label>
          {catalog.algorithms.policy_parameter_schema && draft.policy_ids.includes('topk_dropout') && <>
            <label>显式设置Topk参数 <Switch aria-label="启用Topk显式参数" disabled={locked} checked={topkParameters !== undefined}
              onChange={enabled => change({ policy_parameters: enabled ? { topk_dropout: { ...defaultGeneralTopkParameters } } : undefined })} /></label>
            {topkParameters && <>
              <Space wrap>{(['topk', 'n_drop', 'hold_thresh', 'risk_degree'] as const).map((key, index) => <label key={key}>
                {['目标持仓数', '每次淘汰数', '最短持有会话', '风险资金比例'][index]} <Input type="number" aria-label={`Topk ${key}`} disabled={locked}
                  style={{ width: 100 }} min={key === 'risk_degree' ? 0 : 1} max={key === 'topk' ? 100 : key === 'n_drop' ? topkParameters.topk : key === 'hold_thresh' ? 60 : .8}
                  step={key === 'risk_degree' ? .05 : 1} value={Number.isFinite(Number(topkParameters[key])) ? topkParameters[key] : ''}
                  onChange={event => change({ policy_parameters: { topk_dropout: { ...topkParameters, [key]: event.target.valueAsNumber } } })} />
              </label>)}</Space>
              {!validPolicyParameters(draft.policy_parameters, draft.policy_ids) && <Alert type="error" showIcon title="Topk参数不合规，禁止提交" />}
            </>}
            <Typography.Text type="secondary">停用时省略参数，沿用原政策语义。启用后：持仓数1–100，淘汰数1–持仓数，持有会话1–60，风险比例大于0且不超过0.8。参数改变组合，不改变冻结模型身份。</Typography.Text>
          </>}
          {draft.segments.map((segment, index) => <Space wrap key={segment.name}>
            <Typography.Text>{labels[segment.name]}段</Typography.Text>
            {(['start', 'end'] as const).map(edge => <Select key={edge} showSearch aria-label={`通用${labels[segment.name]}${edge === 'start' ? '开始' : '结束'}`} disabled={locked}
              value={segment[edge]} style={{ width: 150 }} options={data.sessions.map(day => ({ value: day, label: day }))}
              onChange={value => change({ segments: draft.segments.map((row, i) => i === index ? { ...row, [edge]: value } : row) })} />)}
          </Space>)}
          <label>组合评价段 <Select mode="multiple" aria-label="通用组合评价段" disabled={locked} value={draft.portfolio_segments} style={{ minWidth: 220 }}
            options={['valid', 'test'].map(id => ({ value: id, label: labels[id] }))} onChange={value => change({ portfolio_segments: value })} /></label>
          <label>持仓估值合同 <Select aria-label="通用持仓估值合同" disabled={locked} value={draft.valuation_policy ?? 'STRICT_OBSERVED'} style={{ minWidth: 320 }}
            options={[{ value: 'STRICT_OBSERVED', label: '严格：持仓缺少真实价格则拒绝该组合' },
              { value: 'CONFIRMED_SUSPENSION_LAST_MARK', label: '确认停牌：保留已知持仓估值并披露陈旧情况' }]}
            onChange={value => change({ valuation_policy: value })} /></label>
          <Typography.Text type="secondary">停牌买卖均不成交。保留估值仅用于确认停牌的已有持仓，行情、训练标签不补价；原因未知的缺价仍拒绝，估值合同不同的实验分组比较。</Typography.Text>
          <Space wrap>{(['buy_cost_bps', 'sell_cost_bps', 'min_cost'] as const).map((key, index) => <label key={key}>
            {['买入成本(bp)', '卖出成本(bp)', '最低费用(元)'][index]} <Input aria-label={['通用买入成本', '通用卖出成本', '通用最低费用'][index]}
              inputMode="decimal" style={{ width: 100 }} disabled={locked} value={draft.costs[key]} onChange={event => change({ costs: { ...draft.costs, [key]: event.target.value } })} />
          </label>)}</Space>
          <Typography.Paragraph type="secondary">切分与成本在提交后冻结。训练按标签终点清洗；测试历史已被观察，结果不构成未见数据收益。失败或空值不视为零收益。</Typography.Paragraph>
          <Space wrap>
            <Button type="primary" disabled={!canSubmit || busy || pendingConfirmed} loading={busy} onClick={() => void submit()}>{busy ? '正在校验并提交…' : pendingConfirmed ? '任务已登记，请查看状态' : pending ? '核对并重试同一任务ID' : '提交原生研究任务'}</Button>
            <Button disabled={busy} onClick={resetDraft}>开始新任务草稿</Button>
          </Space>
        </>}
      </>}
      {showCreate && pending && mode === 'create' && !currentData && <Alert type="warning" showIcon title="保留的旧任务使用其他数据版本，无法作为新任务重试；请到实验与回测页核对原任务，再开始新草稿。" action={<Button disabled={busy} onClick={resetDraft}>开始新任务草稿</Button>} />}
      {showCreate && pending && <Typography.Paragraph>本次任务：<a href={`#/experiments?job=${pending.job_id}`}>{pending.job_id.slice(0, 8)}</a>。{pendingConfirmed && <Tag>{generalStateLabel(job)}</Tag>}</Typography.Paragraph>}
      {showCreate && busy && <Alert type="info" showIcon title="正在校验并提交，请耐心等待；数据校验可能需要数分钟，请勿重复提交。" />}
      {showCreate && pending && !busy && !pendingConfirmed && <Alert type="warning" showIcon title="提交状态尚未确认，请先查看任务状态；如需重试，请保持同一任务编号。" />}
      {showResults && historical && <Alert type="info" showIcon title="历史实验保留原范围与合同" description={<a href="#/experiments">查看全部实验</a>} />}
      {showResults && session.authenticated && <Table aria-label="通用研究任务列表" rowKey="job_id" dataSource={historical ? jobs.filter(row => row.spec.dataset_id !== 'unified-a-4422') : jobs} pagination={{ pageSize: 6 }} scroll={{ x: 950 }} columns={[
        { title: 'RunID', render: (_, row) => <Button type="link" onClick={() => { if (selected !== row.job_id) { setSelected(row.job_id); setJob(null); setResult(null) } }}>{row.job_id.slice(0, 8)}</Button> },
        { title: '模型', width: 140, render: (_, row) => labels[row.spec.model_id] ?? row.spec.model_id },
        { title: '研究数据', width: 150, render: (_, row) => row.spec.dataset_id === 'unified-a-4422' ? '统一4,422股' : '原历史冻结数据' },
        { title: '登记时间（上海）', width: 180, render: (_, row) => new Date(row.submitted_at).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai' }) },
        { title: '耗时', width: 150, render: (_, row) => elapsed(row) },
        { title: '状态', render: (_, row) => generalStateLabel(row) },
      ]} locale={{ emptyText: jobsVerified ? '尚无已提交任务' : jobsError ? '任务状态暂不可核验' : '正在读取任务…' }} />}
      {showResults && session.authenticated && visibleJob && job && <Card type="inner" title="已保存任务状态">
        <Tag color={job.state === 'FAILED' ? 'red' : 'blue'}>{generalStateLabel(job)}</Tag>
        <Typography.Paragraph>任务编号：{job.job_id.slice(0, 8)} · 登记时间：{new Date(job.submitted_at).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai' })}（上海时间）</Typography.Paragraph>
        <Typography.Paragraph>原选择：{job.spec.factor_ids.map(id => labels[id] ?? id).join(' → ')}；{labels[job.spec.model_id] ?? job.spec.model_id}；{job.spec.model_mode === 'FIT_NEW' ? '按训练段拟合' : '复用冻结模型'}；{job.spec.policy_ids.map(id => labels[id] ?? id).join('、')}</Typography.Paragraph>
        <Typography.Paragraph>数据版本：{job.spec.dataset_id === 'unified-a-4422' ? '统一A股 · 4,422只' : job.spec.dataset_id === 'dynamic4000-20261029' ? '历史4,000股 · 截至2026-10-29' : '历史冻结版本'}；{job.spec.segments.map(row => `${labels[row.name]} ${row.start} 至 ${row.end}`).join('；')}。买入 {job.spec.costs.buy_cost_bps} bp / 卖出 {job.spec.costs.sell_cost_bps} bp，最低费用 {job.spec.costs.min_cost} 元。</Typography.Paragraph>
        <Typography.Paragraph>训练标签：{labelDescription(job.spec)}。{job.spec.policy_parameters?.topk_dropout
          ? `Topk显式参数：${Object.entries(job.spec.policy_parameters.topk_dropout).map(([key, value]) => `${key}=${value}`).join('，') || '空对象'}；其余键沿用原默认。`
          : '组合参数：沿用原政策默认（未显式设置）。'}</Typography.Paragraph>
        {job.origin && <Alert type="info" showIcon title="已核验的离线原生实验" description={`此记录导入已有真实训练与回测工件；登记时未重新训练。原运行开始于 ${new Date(job.origin.native_started_at).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai' })}（上海），${elapsed(job)}。`} />}
        {job.status?.error_code && <Alert type="error" showIcon title="任务执行失败，请下载完整记录核对原因" />}
        <JsonExportButton value={job} filename={job.run_id + '-job.json'} label="导出任务 JSON" />
        {!result && <Typography.Paragraph>此任务当前没有可展示的已核验完成收益。</Typography.Paragraph>}
      </Card>}
      {showResults && !historical && session.authenticated && <GeneralResearchComparison />}
      {showResults && session.authenticated && visibleJob && result && <Card type="inner" title="原生执行完成结果" extra={<JsonExportButton value={result} filename={result.run_id + '.json'} />}>
        <Typography.Paragraph>模型工件：{result.result.model_ref.slice(0, 8)} · {labels[result.spec.model_id] ?? result.spec.model_id}</Typography.Paragraph>
        <Typography.Paragraph>实际预测 {result.result.prediction_rows.toLocaleString()} 行。收益按本次数据、切分和成本解读；市场参考为另行执行并计费的沪深300 ETF 买入持有，超额为两者净收益差。</Typography.Paragraph>
        <GeneralResearchCurve key={'curve-' + result.job_id} result={result} />
        <Table rowKey={row => row.segment + '/' + row.policy_id} dataSource={result.result.portfolio_runs} pagination={false} scroll={{ x: 750 }} columns={[
          { title: '评价段', render: (_, row) => labels[row.segment] ?? row.segment },
          { title: '组合政策', render: (_, row) => labels[row.policy_id] ?? row.policy_id },
          { title: '执行状态', render: (_, row) => row.state === 'REJECTED' ? row.reason?.includes('MARK') ? '拒绝：持仓缺少有效估值' : '拒绝：执行或数据条件未满足' : '完成' },
          { title: '会话', dataIndex: 'sessions' },
          { title: '净收益', render: (_, row) => metric(row.metrics?.total_return_net, true) },
          { title: '最大回撤', render: (_, row) => metric(row.metrics?.max_drawdown, true) },
          { title: '日均换手', render: (_, row) => metric(row.metrics?.mean_daily_turnover, true) },
          { title: '市场基准差', render: (_, row) => metric(row.market_excess_total_return_net, true) },
          { title: '费用(元)', render: (_, row) => metric(row.execution_diagnostics?.total_fees_cny) },
          { title: '期末陈旧估值暴露', render: (_, row) => metric(row.valuation_diagnostics?.terminal_stale_exposure, true) },
          { title: '最大陈旧估值暴露', render: (_, row) => metric(row.valuation_diagnostics?.max_stale_exposure, true) },
        ]} />
        {annualRows(result).length > 0 && <details><summary>年度回测指标</summary>
          <Table aria-label="年度回测指标" rowKey={row => `${row.segment}/${row.policy}/${row.year}`} dataSource={annualRows(result)} pagination={{ pageSize: 10 }} scroll={{ x: 800 }} columns={[
            { title: '评价段', render: (_, row) => labels[row.segment] ?? row.segment },
            { title: '组合政策', render: (_, row) => labels[row.policy] ?? row.policy },
            { title: '年份', render: (_, row) => String(row.year) },
            { title: '净收益', render: (_, row) => metric(row.total_return_net, true) },
            { title: '最大回撤', render: (_, row) => metric(row.max_drawdown, true) },
            { title: '日均换手', render: (_, row) => metric(row.mean_daily_turnover, true) },
          ]} />
        </details>}
        <details><summary>因子分析与动态资格诊断</summary>
          <GeneralResearchDiagnostics key={'diagnostics-' + result.job_id} analysis={result.analysis}
            onRefresh={() => void refreshAnalysis()} loading={analysisLoading} error={analysisError} />
        </details>
      </Card>}
    </Space>
  </Card>
}
