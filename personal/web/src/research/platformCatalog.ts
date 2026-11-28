import type { FactorDefinition, FactorSpec } from './factorStrategy'
import { bindResearchData } from './qlibWorkflow'
import type { ResearchDataBinding, ResearchSpec } from './qlibWorkflow'
import { canonicalJson, sha256Hex } from './strategyIdentity'

export interface ComponentSupport {
  status: 'SUPPORTED' | 'LEGACY_OUTPUT' | 'PENDING' | 'LOCAL_ADAPTER_ONLY'
  modes: string[]
  reason: string
}

export interface ExperimentPlanSpec {
  schema_version: 'qtrade.experiment-plan-spec.v1'
  name: string
  data_version_id: string
  signal: { kind: 'MODEL'; model_id: 'linear' | 'lightgbm'; feature_set: string; feature_count: number }
    | { kind: 'FACTOR'; factor_ref: Record<string, string>; evaluation_ref: Record<string, string> }
  portfolio: { method: 'TopkDropout'; topk: number; n_drop: number; hold_thresh: number; risk_degree: string }
  execution: { buy_cost_bps: string; sell_cost_bps: string; min_cost: string; initial_cash: string; slippage_bps: string }
  segments: Record<'train' | 'valid' | 'test', [string, string]>
  label: { kind: string; horizon_sessions: number }
  budget: { max_runtime_seconds: number; max_score_rows: number }
  seed: number
  live_trading_enabled: false
}

export interface PlatformCatalog {
  schema_version: 'qtrade.research-platform-catalog.v1'
  catalog_sha256: string
  evidence_sha256: string
  source_revision: string | null
  datasets: Array<{ data_version_id: string; data_binding: ResearchDataBinding; calendar: string[] | null;
    calendar_sha256: string | null; model_modes: string[]; factor_modes: string[] }>
  factors: Array<{ id: string; version: string; reference: Record<string, string>; name: string;
    required_fields: string[]; lookback_sessions: number; parameters: Record<string, unknown>;
    support: ComponentSupport; limitations: string[] }>
  models: Array<{ id: string; name: string; feature_set: string; feature_count: number;
    parameters: Record<string, unknown>; support: ComponentSupport; limitations: string[] }>
  strategy_templates: Array<{ id: string; name: string; support: ComponentSupport;
    parameters: Record<string, unknown>; limitations: string[] }>
  factor_templates: FactorDefinition[]
  workflow_defaults: ResearchSpec[]
  plan_defaults: ExperimentPlanSpec[]
  limitations: string[]
  live_trading_enabled: false
  external_order_transmission: false
  [key: string]: unknown
}

export interface ExperimentPlan {
  schema_version: 'qtrade.experiment-plan.v1'
  plan_sha256: string
  evidence_sha256: string
  catalog_sha256: string
  spec: ExperimentPlanSpec
  support: ComponentSupport
  adapter: Record<string, unknown>
  checks: Record<string, unknown>
  limitations: string[]
  live_trading_enabled: false
  external_order_transmission: false
  model_activation: false
  paper_admission: false
  active_model_mutation: false
  [key: string]: unknown
}

const hashPattern = /^[a-f0-9]{64}$/
function record(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}
function researchOnly(value: Record<string, unknown>) {
  return value.live_trading_enabled === false && value.external_order_transmission === false
    && value.point_in_time === false && value.realtime_readiness === false
    && value.real_data_paper_readiness === false && value.promotion === 'NOT_ELIGIBLE'
}
function support(value: unknown): value is ComponentSupport {
  return record(value) && ['SUPPORTED', 'LEGACY_OUTPUT', 'PENDING', 'LOCAL_ADAPTER_ONLY'].includes(String(value.status))
    && Array.isArray(value.modes) && value.modes.every(mode => typeof mode === 'string')
    && typeof value.reason === 'string'
}
async function checkSeal(value: Record<string, unknown>, hashField: string) {
  const { evidence_sha256, ...signed } = value
  const body = Object.fromEntries(Object.entries(signed).filter(([key]) => key !== hashField))
  return typeof value[hashField] === 'string' && hashPattern.test(value[hashField])
    && value[hashField] === await sha256Hex(canonicalJson(body))
    && evidence_sha256 === await sha256Hex(canonicalJson(signed))
}

export async function checkedPlatformCatalog(reply: unknown): Promise<PlatformCatalog> {
  if (!record(reply) || reply.schema_version !== 'qtrade.research-platform.v1'
    || reply.live_trading_enabled !== false || reply.external_order_transmission !== false
    || !record(reply.catalog)) throw new Error('研究平台接口身份或权限边界不匹配')
  const value = reply.catalog
  const datasets = Array.isArray(value.datasets) ? value.datasets : []
  if (value.schema_version !== 'qtrade.research-platform-catalog.v1' || !researchOnly(value)
    || value.model_activation !== false || value.paper_admission !== false || value.active_model_mutation !== false
    || !Array.isArray(value.datasets) || !Array.isArray(value.factors) || !Array.isArray(value.models)
    || !Array.isArray(value.strategy_templates) || !Array.isArray(value.factor_templates)
    || !Array.isArray(value.workflow_defaults) || !Array.isArray(value.plan_defaults)
    || !Array.isArray(value.limitations) || ![...value.factors, ...value.models, ...value.strategy_templates]
      .every(row => record(row) && typeof row.id === 'string' && typeof row.name === 'string' && support(row.support))
    || !value.datasets.every(row => record(row) && record(row.data_binding)
      && hashPattern.test(String(row.data_version_id)) && row.data_version_id === row.data_binding.data_version_id
      && row.data_binding.live_trading_enabled === false && row.data_binding.external_order_transmission === false
      && (row.calendar === null || Array.isArray(row.calendar)) && Array.isArray(row.model_modes) && Array.isArray(row.factor_modes))
    || !value.plan_defaults.every(row => record(row) && row.schema_version === 'qtrade.experiment-plan-spec.v1'
      && row.live_trading_enabled === false && datasets.some(dataset => record(dataset)
        && dataset.data_version_id === row.data_version_id))
    || !await checkSeal(value, 'catalog_sha256')) throw new Error('研究组件目录内容或摘要校验失败')
  return value as unknown as PlatformCatalog
}

export async function checkedExperimentPlan(reply: unknown, expected: ExperimentPlanSpec, catalog: PlatformCatalog): Promise<ExperimentPlan> {
  if (!record(reply) || reply.schema_version !== 'qtrade.research-platform-plan-preview.v1'
    || reply.live_trading_enabled !== false || reply.external_order_transmission !== false
    || reply.catalog_sha256 !== catalog.catalog_sha256 || !record(reply.plan)) {
    throw new Error('计划预览与当前组件目录不一致，请刷新后重试')
  }
  const value = reply.plan
  if (value.schema_version !== 'qtrade.experiment-plan.v1' || !researchOnly(value)
    || value.model_activation !== false || value.paper_admission !== false || value.active_model_mutation !== false
    || value.catalog_sha256 !== catalog.catalog_sha256 || canonicalJson(value.spec) !== canonicalJson(expected)
    || !support(value.support) || !record(value.adapter) || !record(value.checks)
    || !Array.isArray(value.limitations) || !await checkSeal(value, 'plan_sha256')) {
    throw new Error('冻结计划与本次编辑或研究权限不一致，未载入')
  }
  return value as unknown as ExperimentPlan
}

export function supportLabel(value: ComponentSupport): string {
  if (value.status === 'LOCAL_ADAPTER_ONLY' && value.modes.includes('MODEL_TRAIN_BACKTEST')) return '可载入模型表单 · 预算未接入'
  if (value.status === 'LOCAL_ADAPTER_ONLY') return '仅本地适配 · 未接队列'
  if (value.status === 'PENDING') return '未实现'
  if (value.status === 'LEGACY_OUTPUT') return '已有历史归档'
  if (value.modes.includes('MODEL_TRAIN_BACKTEST')) return '已支持模型训练与回测'
  if (value.modes.includes('FACTOR_REGISTRATION')) return '仅研究登记可用'
  return '已支持 · 详见能力范围'
}

export function planSignalName(spec: ExperimentPlanSpec, catalog: PlatformCatalog): string {
  if (spec.signal.kind === 'MODEL') {
    const id = spec.signal.model_id
    return catalog.models.find(row => row.id === id)?.name ?? id
  }
  const reference = spec.signal.factor_ref
  return catalog.factors.find(row => row.id === reference.factor_id && row.version === reference.factor_version)?.name
    ?? reference.factor_id
}

export function modelWorkflowFromPlan(plan: ExperimentPlan): ResearchSpec | null {
  if (plan.spec.signal.kind !== 'MODEL' || !['SUPPORTED', 'LOCAL_ADAPTER_ONLY'].includes(plan.support.status)
    || !plan.support.modes.includes('MODEL_TRAIN_BACKTEST') || plan.adapter.kind !== 'MODEL_WORKFLOW_REQUEST'
    || !record(plan.adapter.workflow_spec)) return null
  const spec = plan.adapter.workflow_spec as unknown as ResearchSpec
  const expected = plan.spec
  if (!spec.data_binding || spec.data_binding.data_version_id !== expected.data_version_id
    || spec.model !== plan.spec.signal.model_id || spec.name !== expected.name || spec.seed !== expected.seed
    || canonicalJson(spec.segments) !== canonicalJson(expected.segments)
    || (['topk', 'n_drop', 'hold_thresh', 'risk_degree'] as const).some(key => spec[key] !== Number(expected.portfolio[key]))
    || (['buy_cost_bps', 'sell_cost_bps', 'min_cost', 'initial_cash'] as const).some(key => spec[key] !== Number(expected.execution[key]))) {
    throw new Error('模型适配合同与冻结计划不一致')
  }
  return bindResearchData(spec, spec.data_binding)
}

export function factorRegistrationFromPlan(plan: ExperimentPlan): FactorSpec | null {
  if (plan.spec.signal.kind !== 'FACTOR' || plan.support.status !== 'SUPPORTED'
    || !plan.support.modes.includes('FACTOR_REGISTRATION') || plan.adapter.kind !== 'FACTOR_REGISTRATION_REQUEST'
    || !record(plan.adapter.factor_spec)) return null
  const spec = plan.adapter.factor_spec as unknown as FactorSpec
  if (spec.name !== plan.spec.name || canonicalJson(spec.factor_ref) !== canonicalJson(plan.spec.signal.factor_ref)
    || canonicalJson(spec.evaluation_ref) !== canonicalJson(plan.spec.signal.evaluation_ref)
    || canonicalJson(spec.segments) !== canonicalJson(plan.spec.segments)
    || canonicalJson(spec.portfolio) !== canonicalJson(plan.spec.portfolio)
    || canonicalJson(spec.execution) !== canonicalJson(plan.spec.execution)) throw new Error('因子登记适配合同与冻结计划不一致')
  return structuredClone(spec)
}
