import { useEffect, useState } from 'react'
import { Alert, Button, Card, Empty, Space, Tabs, Typography } from 'antd'
import { useSearchParams } from 'react-router-dom'
import { checkedGeneralArchiveModels, generalRequest } from '../research/generalResearch'
import type { GeneralArchiveModels } from '../research/generalResearch'
import { loadCurrentResearchCatalog } from '../api/currentPlatform'
import { useReadOnlySnapshot } from '../hooks/useReadOnlySnapshot'
import { useResearchWorkflow } from '../components/ResearchWorkflowProvider'
import { JsonExportButton } from '../components/JsonExportButton'
import { Alpha158FieldReference } from '../components/GeneralFeatureRecipeEditor'
import { generalResearchLabels } from '../research/generalResearchLabels'

const names: Record<string, string> = { legacy9: '原定义九因子', native9: 'Qlib表达式九因子', alpha158: 'Qlib Alpha158',
  Alpha158: 'Qlib Alpha158（完整158特征）', momentum20: '20日动量', reversal5: '5日反转', lowvol20: '20日低波动', momentum60: '60日动量',
  reversal1: '1日反转', lowvol10: '10日低波动', price_volume_corr20: '20日价量相关',
  liquidity_amount20: '20日成交额流动性', rsv20: '20日价格位置',
  ridge: 'Ridge', lightgbm: 'LightGBM', elasticnet: 'ElasticNet', xgboost: 'XGBoost', catboost: 'CatBoost',
  topk_dropout: 'Topk 淘汰', equal_daily: '每日等权', score_daily: '每日得分权重', inverse_vol_daily: '每日逆波动',
  score_capped_daily: '每日得分权重 · 单票上限', equal_5session: '5会话等权', equal_20session: '20会话等权',
}
const descriptions: Record<string, string> = {
  Alpha158: 'Qlib原生完整特征集；使用本次冻结数据合同的标签和清洗。', momentum20: '收盘价相对20个会话前的变化率。', reversal5: '5个会话收盘收益取负。',
  lowvol20: '20个会话简单收盘收益的波动率取负。', momentum60: '收盘价相对60个会话前的变化率。',
  reversal1: '一个会话收盘收益取负。', lowvol10: '10个会话简单收盘收益的波动率取负。',
  price_volume_corr20: '20个会话收盘价与成交量对数的相关系数取负。',
  liquidity_amount20: '20个会话平均成交额加一后取对数。', rsv20: '收盘价在20个会话最高价与最低价区间中的位置。',
  ridge: '带L2正则的线性模型。', elasticnet: '同时使用L1和L2正则的线性模型。',
  lightgbm: '梯度提升树模型。', xgboost: '梯度提升树模型。', catboost: '梯度提升树模型。',
  topk_dropout: '按得分选择并按淘汰规则调整持仓。', equal_daily: '每日对入选股票等权配置。',
  score_daily: '每日按得分配置权重。', inverse_vol_daily: '每日按波动率倒数配置权重。',
  score_capped_daily: '每日按得分配置并设置单票权重上限。',
  equal_5session: '每5个会话等权调整。', equal_20session: '每20个会话等权调整。',
}
const name = (id: string) => generalResearchLabels[id] ?? names[id] ?? id
const loadCatalog = (signal: AbortSignal) => loadCurrentResearchCatalog(signal).then(value => {
  if (!value) throw new Error('通用研究目录未启用')
  return value
})

function HistoricalModels() {
  const { session } = useResearchWorkflow()
  const [archive, setArchive] = useState<GeneralArchiveModels | null>(null)
  const [error, setError] = useState(false)
  useEffect(() => {
    if (!session.authenticated) return
    const controller = new AbortController()
    generalRequest('/archive/models', undefined, controller.signal).then(checkedGeneralArchiveModels)
      .then(value => { if (!controller.signal.aborted) { setArchive(value); setError(false) } })
      .catch(() => { if (!controller.signal.aborted) { setArchive(null); setError(true) } })
    return () => controller.abort()
  }, [session.authenticated])
  return <Card title="历史模型工件 · 只读" extra={session.authenticated && archive ? <JsonExportButton value={archive} filename="historical-models.json" /> : null}>
    <Typography.Paragraph>以下工件保留各自原数据、特征与执行合同，来自旧研究配置，仅供历史查看，不能用于新内核任务。</Typography.Paragraph>
    {!session.authenticated ? <Typography.Text>请在顶栏登录后查看历史模型。</Typography.Text> : error ?
      <Alert type="warning" showIcon title="历史模型读取失败或档案未配置，状态未知" /> : !archive ?
        <Typography.Text>正在读取历史模型…</Typography.Text> : archive.models.length ? <ul>{archive.models.map(row => <li key={row.id}>
          工件 {row.id.slice(0, 8)} · {name(row.model_id)} · 训练范围：{row.train_start} 至 {row.train_end} · 历史数据，只读
        </li>)}</ul> : <Empty description="历史档案中没有已登记模型" />}
  </Card>
}

export function ResearchLibraryPage() {
  const { session } = useResearchWorkflow()
  const [params, setParams] = useSearchParams()
  const tab = ['factors', 'models', 'policies'].includes(params.get('tab') ?? '') ? params.get('tab')! : 'factors'
  const [revision, setRevision] = useState(0)
  const { value: catalog, error } = useReadOnlySnapshot(loadCatalog, 30_000, revision)
  const listing = (ids: string[]) => <ul>{ids.map(id => <li key={id}><strong>{name(id)}</strong>{descriptions[id] && `：${descriptions[id]}`}</li>)}</ul>
  return <Space orientation="vertical" size="large" style={{ width: '100%' }}>
    <div className="page-title-row"><Typography.Title level={2}>研究库</Typography.Title><Button onClick={() => setRevision(n => n + 1)}>刷新研究库</Button></div>
    <Typography.Paragraph>查看当前研究服务支持的因子、模型和组合政策；配置与提交在研究工作台完成。</Typography.Paragraph>
    {error && <Alert type="error" showIcon title={error} />}
    {!catalog && !error && <Typography.Text>正在读取研究目录…</Typography.Text>}
    {catalog && <Tabs activeKey={tab} onChange={value => { const next = new URLSearchParams(params); next.set('tab', value); setParams(next) }} items={[
      { key: 'factors', label: catalog.algorithms.feature_sets ? `因子 / 特征集 (${catalog.algorithms.feature_sets.length})` : `因子 (${catalog.algorithms.factor_ids.length})`, children: <Space orientation="vertical" style={{ width: '100%' }}>
        {catalog.algorithms.feature_sets && <Card title="特征定义与兼容模型"><ul>{catalog.algorithms.feature_sets.map(feature => <li key={feature.id}>
          <strong>{names[feature.id] ?? feature.label}</strong>
          {' · '}{feature.selection_mode === 'COMPLETE' ? '完整特征集' : '可选择因子子集'}
          {' · 兼容模型：'}{feature.compatible_model_ids.map(name).join('、')}
        </li>)}</ul><Typography.Paragraph>相同因子名称在不同特征定义下使用各自版本；可用范围以所选冻结数据准备为准。</Typography.Paragraph></Card>}
        <Card title="可选因子">{listing(catalog.algorithms.factor_ids.filter(id => !id.includes('.')))}
          {catalog.algorithms.feature_registry && <Typography.Paragraph>Alpha158 是完整基线，也可在新建研究中选主题或有序列子集；原定义九因子和 Qlib 表达式九因子保持各自版本。</Typography.Paragraph>}
        </Card>
        {catalog.algorithms.feature_registry && <Alpha158FieldReference registry={catalog.algorithms.feature_registry} />}
        {catalog.algorithms.feature_registry?.allowed_sets.public10 && <Card title="公开量价研究特征">
          <Typography.Paragraph>{catalog.datasets.some(data => data.feature_recipe_availability?.ready_sets.includes('public10')) ? '当前冻结数据已准入这十列，可与原生特征组合；数值通过不代表新增收益已成立。' : '定义已审计，当前数据的物理准入尚待完成，暂不可提交这些列。'}</Typography.Paragraph>
          {listing(catalog.algorithms.feature_registry.allowed_sets.public10.map(id => 'public10.' + id))}
          <Typography.Text type="secondary">缺少真实换手率的候选保持不可用。经济机制重合、覆盖率与增量收益需要分别评价。</Typography.Text>
        </Card>}
      </Space> },
      { key: 'models', label: `模型 (${catalog.algorithms.model_ids.length})`, children: <Space orientation="vertical" style={{ width: '100%' }}>
        <Card title="可选模型">{listing(catalog.algorithms.model_ids)}</Card>
        <Card title="已登记模型工件">
          {catalog.frozen_models.length ? <ul>{catalog.frozen_models.map(row => <li key={row.id}>
            工件 {row.id.slice(0, 8)} · {row.model_id ? name(row.model_id) : '算法未知'} · 训练范围：{row.train_start && row.train_end ? `${row.train_start} 至 ${row.train_end}` : '未知'}
          </li>)}</ul> : <Empty description="暂无已登记模型工件" />}
          <Typography.Text type="secondary">复用时仍须核对数据、因子顺序和训练边界；不兼容不会自动重新拟合。</Typography.Text>
        </Card>
        <HistoricalModels key={session.authenticated ? session.user ?? 'authenticated' : 'anonymous'} />
      </Space> },
      { key: 'policies', label: `组合政策 (${catalog.algorithms.policy_ids.length})`, children: <Card title="可选组合政策"><Typography.Paragraph>支持在研究回测中执行；提交仍须通过数据及执行器检查。</Typography.Paragraph>{listing(catalog.algorithms.policy_ids)}
        {catalog.algorithms.unavailable_policies?.map(row => <Alert key={row.id} type="warning" showIcon title={`${name(row.id)}暂不可用`} description="真实回测触发现金对账校验，失败证据已保留；修复并重新验收前不开放提交。" />)}
      </Card> },
    ]} />}
  </Space>
}
