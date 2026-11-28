import { useEffect, useState } from 'react'
import { Alert, Button, Card, Descriptions, Empty, Input, InputNumber, Select, Space, Table, Tabs, Tag, Typography } from 'antd'
import { workflowGet, workflowPost, limitationLabels } from '../research/qlibWorkflow'
import { checkedExperimentPlan, checkedPlatformCatalog, factorRegistrationFromPlan, modelWorkflowFromPlan, planSignalName, supportLabel } from '../research/platformCatalog'
import type { ComponentSupport, ExperimentPlan, ExperimentPlanSpec, PlatformCatalog } from '../research/platformCatalog'
import type { ResearchSpec } from '../research/qlibWorkflow'
import { canonicalJson } from '../research/strategyIdentity'
import { useResearchWorkflow } from './ResearchWorkflowProvider'
import { JsonExportButton } from './JsonExportButton'
import { PlatformExperiments } from './PlatformExperiments'
import { NativeWorkbench } from './NativeWorkbench'
import { GeneralResearchWorkbench } from './GeneralResearchWorkbench'

const reasonLabels: Record<string, string> = {
  EXACT_PUBLISHED_FACTOR_AND_EVALUATION_ONLY: '只支持已发布的因子和评价版本',
  FIXED_ALPHA158_WORKFLOW_ONLY: '使用已有 Alpha158 模型工作流与固定参数',
  QUALIFIED_WORKFLOW_SOURCE_REQUIRED: '尚未取得对应的合格模型工作流来源',
  EXISTING_EXECUTION_CONTRACT: '复用已有组合合同；因子入口只登记合同',
  EXISTING_COMPARISON_OUTPUT_NO_UNIFIED_PLAN_ADAPTER: '可查看既有真实对照；统一计划执行适配尚未接入',
  CUSTOM_FEATURE_AND_COMPOSITION_ADAPTER_PENDING: '自定义特征与因子模型组合尚未实现',
  EXACT_REGISTERED_REFS_REQUIRED_NO_WORKER_QUEUE_KIND: '已有本地回测适配；尚未接入网页执行队列',
  IMPORT_EXISTING_MODEL_WORKFLOW_WITHOUT_PLAN_BUDGET_ENFORCEMENT: '可载入原模型表单；统一计划的资源预算尚未由原工作流执行',
  REGISTRATION_ONLY_NATIVE_BACKTEST_REQUIRES_EXACT_SAVED_REFS: '只支持研究登记；本地回测仍需实际保存的精确引用',
  COMPOSITION_ADAPTER_NOT_IMPLEMENTED: '组合执行适配尚未实现',
  EQUAL_WEIGHT_UNIFIED_PLAN_ADAPTER_NOT_IMPLEMENTED: '等权统一计划执行适配尚未实现',
}

function Capability({ value }: { value: ComponentSupport }) {
  const color = value.status === 'SUPPORTED' ? 'blue' : value.status === 'LEGACY_OUTPUT' ? undefined : 'orange'
  return <Space orientation="vertical" size={2}><Tag color={color}>{supportLabel(value)}</Tag><Typography.Text type="secondary">{reasonLabels[value.reason] ?? value.reason}</Typography.Text></Space>
}

function Libraries({ catalog }: { catalog: PlatformCatalog }) {
  return <Tabs items={[
    { key: 'factors', label: `因子库（${catalog.factors.length}）`, children: <>
      <Typography.Paragraph>这里列出已有因子定义及其接入能力。因子标签诊断、策略登记和组合回测分别核对，不将登记完成计为回测完成。</Typography.Paragraph>
      <Table rowKey={row => row.id + row.version} dataSource={catalog.factors} pagination={{ pageSize: 6 }} scroll={{ x: 850 }} columns={[
        { title: '因子', dataIndex: 'name' }, { title: '版本', dataIndex: 'version', ellipsis: true },
        { title: '输入 / 回看', render: (_, row) => `${row.required_fields.join('、')} / ${row.lookback_sessions} 会话` },
        { title: '能力', render: (_, row) => <Capability value={row.support} /> },
      ]} expandable={{ expandedRowRender: row => <><Typography.Paragraph copyable>引用：{JSON.stringify(row.reference)}</Typography.Paragraph><Typography.Paragraph>参数：{JSON.stringify(row.parameters)}</Typography.Paragraph>{row.limitations.map(reason => <Typography.Paragraph key={reason}>{limitationLabels[reason] ?? reason}</Typography.Paragraph>)}</> }} locale={{ emptyText: '暂无经过目录校验的因子定义' }} />
    </> },
    { key: 'models', label: `模型库（${catalog.models.length}）`, children: <>
      <Typography.Paragraph>这里展示模型类别和固定训练参数；已训练的模型工件与版本在<Typography.Link href="#/models">在线模型</Typography.Link>中独立查看。</Typography.Paragraph>
      <Table rowKey="id" dataSource={catalog.models} pagination={false} scroll={{ x: 800 }} columns={[
      { title: '模型', dataIndex: 'name' }, { title: '特征', render: (_, row) => `${row.feature_set} · ${row.feature_count} 列` },
      { title: '固定参数', render: (_, row) => JSON.stringify(row.parameters) },
      { title: '能力', render: (_, row) => <Capability value={row.support} /> },
    ]} expandable={{ expandedRowRender: row => <>{row.limitations.map(reason => <Typography.Paragraph key={reason}>{limitationLabels[reason] ?? reason}</Typography.Paragraph>)}</> }} locale={{ emptyText: '暂无已接入模型' }} />
    </> },
    { key: 'templates', label: `策略模板（${catalog.strategy_templates.length}）`, children: <Table rowKey="id" dataSource={catalog.strategy_templates} pagination={false} scroll={{ x: 800 }} columns={[
      { title: '模板', dataIndex: 'name' }, { title: '组合参数', render: (_, row) => JSON.stringify(row.parameters) },
      { title: '能力', render: (_, row) => <Capability value={row.support} /> },
    ]} expandable={{ expandedRowRender: row => <>{row.limitations.map(reason => <Typography.Paragraph key={reason}>{limitationLabels[reason] ?? reason}</Typography.Paragraph>)}</> }} /> },
    { key: 'data', label: `合格数据版本（${catalog.datasets.length}）`, children: <>
      <Typography.Paragraph>仅展示已绑定 READY 证据的冻结版本。支持证券数是不同证券数量，资格区间不是矩形全历史；冻结版本合格也不代表历史 PIT 或今天的前向输入已认证。</Typography.Paragraph>
      <Table rowKey="data_version_id" dataSource={catalog.datasets} pagination={{ pageSize: 5 }} scroll={{ x: 900 }} columns={[
        { title: '冻结范围', render: (_, row) => `${row.data_binding.start}—${row.data_binding.actual_end}` },
        { title: '支持证券', render: (_, row) => row.data_binding.supported_symbols },
        { title: '数据版本', dataIndex: 'data_version_id', ellipsis: true },
        { title: '接入模式', render: (_, row) => [...row.model_modes, ...row.factor_modes].join('、') || '暂无适配模式' },
      ]} expandable={{ expandedRowRender: row => <Descriptions column={1} size="small" items={[
        { key: 'version', label: '数据版本', children: <Typography.Text copyable>{row.data_version_id}</Typography.Text> },
        { key: 'ready', label: 'READY 事件', children: <Typography.Text copyable>{row.data_binding.ready_event_id}</Typography.Text> },
        { key: 'manifest', label: '清单 SHA256', children: <Typography.Text copyable>{row.data_binding.manifest_sha256}</Typography.Text> },
        { key: 'source', label: '来源快照', children: <Typography.Text copyable>{row.data_binding.source_snapshot_sha256}</Typography.Text> },
      ]} /> }} locale={{ emptyText: '暂无经过校验的 READY 研究版本' }} />
    </> },
  ]} />
}

function sameSignal(left: ExperimentPlanSpec, right: ExperimentPlanSpec) {
  return canonicalJson(left.signal) === canonicalJson(right.signal)
}

export function ResearchPlatform({ mode = 'libraries', onModelPlan, onFactorPlan }: {
  mode?: 'libraries' | 'plan'; onModelPlan?: (spec: ResearchSpec) => void; onFactorPlan?: (plan: ExperimentPlan) => void
}) {
  const { session } = useResearchWorkflow()
  const [catalog, setCatalog] = useState<PlatformCatalog | null>(null)
  const [draft, setDraft] = useState<ExperimentPlanSpec | null>(null)
  const [choice, setChoice] = useState<string | undefined>()
  const [preview, setPreview] = useState<ExperimentPlan | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    void workflowGet<unknown>('/platform', { signal: controller.signal }).then(checkedPlatformCatalog)
      .then(value => {
        if (controller.signal.aborted) return
        setCatalog(value); setError(null); setLoading(false)
      }).catch(reason => {
        if (controller.signal.aborted) return
        setCatalog(null); setPreview(null); setError(reason instanceof Error ? reason.message : '研究平台目录读取失败'); setLoading(false)
      })
    return () => controller.abort()
  }, [revision])
  const change = (spec: ExperimentPlanSpec) => { setDraft(spec); setPreview(null); setError(null) }
  const choose = (index: string) => {
    const selected = catalog?.plan_defaults[Number(index)]
    if (!selected) return
    setChoice(index); change(structuredClone(selected))
  }
  const selectData = (id: string) => {
    if (!catalog || !draft) return
    const selected = catalog.plan_defaults.find(row => row.data_version_id === id && sameSignal(row, draft))
    if (selected) {
      setChoice(String(catalog.plan_defaults.indexOf(selected)))
      change({ ...structuredClone(draft), data_version_id: id, segments: structuredClone(selected.segments) })
    }
  }
  const freeze = async () => {
    if (!draft || !catalog || busy || !session.authenticated) return
    setBusy(true); setError(null); setPreview(null)
    try {
      const reply = await workflowPost<unknown>('/platform/plan-preview', { catalog_sha256: catalog.catalog_sha256, spec: draft })
      const plan = await checkedExperimentPlan(reply, draft, catalog)
      modelWorkflowFromPlan(plan); factorRegistrationFromPlan(plan)
      setPreview(plan)
    } catch (reason) { setError(reason instanceof Error ? reason.message : '计划校验未完成') }
    finally { setBusy(false) }
  }
  const data = catalog?.datasets.find(row => row.data_version_id === draft?.data_version_id)
  return <><GeneralResearchWorkbench /><NativeWorkbench /><Card className="research-platform" title={mode === 'libraries' ? '研究组件库' : '统一实验计划 · 校验预览'} loading={loading}
    extra={<Button disabled={busy} onClick={() => { setPreview(null); setRevision(value => value + 1) }}>刷新组件库</Button>}>
    <Space orientation="vertical" size="middle" style={{ width: '100%' }}>
      {error && <Alert type="error" showIcon title={error} />}
      {!catalog && !loading && <Empty description="研究平台目录不可用；不使用示例组件或旧成功状态代替" />}
      {mode === 'libraries' && <PlatformExperiments />}
      {catalog && mode === 'libraries' && <>
        <Typography.Paragraph>从已有 Registry、Qlib 模型和组合组件浏览能力，再到策略研究选择冻结版本并校验实验计划。</Typography.Paragraph>
        <Libraries catalog={catalog} />
        <Space wrap><Button type="primary" href="#/research">选择组件并校验实验计划</Button><Button href="#/backtest">查看真实历史策略对照</Button></Space>
      </>}
      {catalog && mode === 'plan' && <>
        <Typography.Paragraph>选择服务端已绑定数据和信号的起点，统一冻结切分、组合、成本、标签与预算。此处只生成计划；模型任务和因子策略登记使用下方各自的提交入口。</Typography.Paragraph>
        <label>研究计划起点 <Select aria-label="研究计划起点" disabled={busy} placeholder="选择已有模型或因子合同" style={{ width: 'min(100%, 850px)' }} value={choice} onChange={choose}
          options={catalog.plan_defaults.map((row, index) => ({ value: String(index), label: `${planSignalName(row, catalog)} · ${row.signal.kind === 'MODEL' ? '模型训练与回测' : '因子计划'} · 数据${catalog.datasets.find(item => item.data_version_id === row.data_version_id)?.data_binding.actual_end ?? row.data_version_id}` }))} /></label>
        {catalog.plan_defaults.length === 0 && <Empty description="尚无完整绑定的实验计划起点" />}
        {draft && <>
          <div className="backtest-lab-grid">
            <label>计划名称 <Input aria-label="统一计划名称" value={draft.name} maxLength={60} disabled={busy} onChange={event => change({ ...draft, name: event.target.value })} /></label>
            <label>合格数据版本 <Select aria-label="统一计划数据版本" disabled={busy} value={draft.data_version_id} style={{ width: '100%' }} onChange={selectData}
              options={catalog.datasets.map(row => ({ value: row.data_version_id, label: `${row.data_binding.actual_end} · ${row.data_binding.supported_symbols}只 · ${row.data_version_id.slice(0, 12)}`, disabled: !catalog.plan_defaults.some(item => item.data_version_id === row.data_version_id && sameSignal(item, draft)) }))} /></label>
          </div>
          <Typography.Text type="secondary">数据切换会载入目标版本的默认时间切分。因子评价仅能使用原评价绑定的数据版本，未适配的版本保持不可选。</Typography.Text>
          {data && <Descriptions column={1} size="small" items={[
            { key: 'version', label: '固定数据版本', children: <Typography.Text copyable>{data.data_version_id}</Typography.Text> },
            { key: 'signal', label: '信号', children: planSignalName(draft, catalog) },
            { key: 'range', label: '冻结数据范围', children: `${data.data_binding.start}—${data.data_binding.actual_end} · ${data.data_binding.supported_symbols}只支持证券` },
            { key: 'label', label: '研究标签', children: `${draft.label.kind} · ${draft.label.horizon_sessions}个会话；用于评价，不选择交易行` },
            { key: 'budget', label: '执行预算上限', children: `${draft.budget.max_runtime_seconds}秒 · ${draft.budget.max_score_rows.toLocaleString()}条分数；不得通过调高上限替代有界执行` },
          ]} />}
          <div className="backtest-lab-grid">
            {(['train', 'valid', 'test'] as const).flatMap(segment => ([0, 1] as const).map(index => <label key={segment + index}>{({ train: '训练', valid: '验证', test: '测试' })[segment]}{index === 0 ? '开始' : '结束'}
              <Input aria-label={`统一计划${segment}${index === 0 ? '开始' : '结束'}`} type="date" disabled={busy} value={draft.segments[segment][index]} onChange={event => {
                const next = structuredClone(draft); next.segments[segment][index] = event.target.value; change(next)
              }} /></label>))}
            {([['topk', '目标持仓数', draft.signal.kind === 'MODEL' ? 10 : 1, 100], ['n_drop', '每日淘汰数', 1, 20], ['hold_thresh', '最少持有会话', 2, 20]] as const).map(([key, label, min, max]) => <label key={key}>{label}<InputNumber aria-label={`统一计划${key}`} disabled={busy} min={min} max={max} value={draft.portfolio[key]} onChange={value => { if (typeof value === 'number') change({ ...draft, portfolio: { ...draft.portfolio, [key]: value } }) }} /></label>)}
            <label>风险仓位比例 <Input aria-label="统一计划风险仓位" disabled={busy} value={draft.portfolio.risk_degree} onChange={event => change({ ...draft, portfolio: { ...draft.portfolio, risk_degree: event.target.value } })} /></label>
            {([['buy_cost_bps', '买入成本 bp'], ['sell_cost_bps', '卖出成本 bp'], ['min_cost', '最低费用 元'], ['initial_cash', '初始资金 元']] as const).map(([key, label]) => <label key={key}>{label}<Input aria-label={`统一计划${key}`} disabled={busy} value={draft.execution[key]} onChange={event => change({ ...draft, execution: { ...draft.execution, [key]: event.target.value } })} /></label>)}
          </div>
          <Space wrap><Button type="primary" disabled={busy || !session.authenticated} loading={busy} onClick={() => void freeze()}>校验并冻结统一计划</Button>{!session.authenticated && <Typography.Text>登录研究账户后可冻结计划。</Typography.Text>}</Space>
        </>}
        {preview && <Card type="inner" title="已冻结研究计划">
          <Space orientation="vertical" style={{ width: '100%' }}>
            <Capability value={preview.support} />
            <Typography.Text copyable>计划 SHA256：{preview.plan_sha256}</Typography.Text>
            <Typography.Paragraph>计划校验成功不代表任务已入队、回测已完成或已获 PAPER 权限。修改配置后必须重新校验。</Typography.Paragraph>
            {preview.adapter.budget_enforced === false && <Alert type="warning" showIcon title="统一计划预算尚未由原模型工作流执行" description="载入表单后仍使用原工作流的独立限制与提交校验；不能据此声称统一计划已具备有界执行能力。" />}
            {preview.adapter.kind === 'MODEL_WORKFLOW_REQUEST' && <Button disabled={!onModelPlan} onClick={() => {
              const spec = modelWorkflowFromPlan(preview)
              if (spec) onModelPlan?.(spec)
            }}>将冻结计划载入下方模型表单</Button>}
            {preview.adapter.kind === 'FACTOR_REGISTRATION_REQUEST' && <Button disabled={!onFactorPlan} onClick={() => onFactorPlan?.(preview)}>将冻结计划载入下方因子登记表单</Button>}
            {preview.limitations.map(reason => <Typography.Text key={reason}>{limitationLabels[reason] ?? reason}</Typography.Text>)}
            <JsonExportButton filename={`experiment-plan-${preview.plan_sha256}.json`} value={preview} label="导出完整实验计划" />
            <details><summary>查看冻结合同与适配检查</summary><pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{JSON.stringify(preview, null, 2)}</pre></details>
          </Space>
        </Card>}
      </>}
      {catalog && <Typography.Text type="secondary" copyable>组件目录 SHA256：{catalog.catalog_sha256}</Typography.Text>}
    </Space>
  </Card></>
}
