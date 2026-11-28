import { Button, Collapse, Select, Space, Table, Tag, Typography } from 'antd'
import type { GeneralCatalog, GeneralDataset, GeneralSpec } from '../research/generalResearch'
import { generalResearchLabels } from '../research/generalResearchLabels'

const themes: Record<string, string> = { candlestick: '蜡烛形态', price_level: '当前价格位置', price_trend: '价格趋势', volatility: '波动', price_position: '区间位置', return_balance: '涨跌结构', volume: '成交量', price_volume: '量价关系' }

export function Alpha158FieldReference({ registry }: { registry: NonNullable<GeneralCatalog['algorithms']['feature_registry']> }) {
  return <Collapse items={[{ key: 'fields', label: '查看 Alpha158 的 158 列定义、主题与历史需求', children: <Table
    rowKey="qualified_id" size="small" pagination={{ pageSize: 10 }} scroll={{ x: 650 }} dataSource={registry.alpha158_fields}
    columns={[{ title: '字段', dataIndex: 'name', width: 100 }, { title: '主题', dataIndex: 'theme', render: value => themes[value] ?? value },
      { title: '含义（Qlib 原定义）', dataIndex: 'description' }, { title: '最低历史会话', dataIndex: 'minimum_history_sessions', width: 110 }]} /> }]} />
}

export function GeneralFeatureRecipeEditor({ catalog, data, draft, locked, change }: {
  catalog: GeneralCatalog; data: GeneralDataset; draft: GeneralSpec; locked: boolean
  change: (update: Partial<GeneralSpec>) => void
}) {
  const registry = catalog.algorithms.feature_registry
  if (!registry) return null
  const ready = data.feature_recipe_availability?.ready_sets ?? []
  const options = Object.entries(registry.allowed_sets).filter(([set]) => ready.includes(set))
    .flatMap(([set, names]) => names.map(name => ({ value: `${set}.${name}`, label: `${set === 'native9' ? '九因子' : set === 'public10' ? '公开量价研究' : 'Alpha158'} · ${generalResearchLabels[`${set}.${name}`] ?? name}`, set, name })))
  const available = new Map(options.map(row => [row.value, { set: row.set, name: row.name }]))
  const apply = (ids: string[]) => {
    const recipe = ids.map(id => available.get(id))
    if (recipe.some(row => !row)) return
    change({ factor_ids: ids, feature_recipe: recipe as NonNullable<GeneralSpec['feature_recipe']> })
  }
  const move = (index: number, offset: number) => {
    const ordered = [...draft.factor_ids]
    const next = index + offset
    if (next < 0 || next >= ordered.length) return
    ;[ordered[index], ordered[next]] = [ordered[next], ordered[index]]
    apply(ordered)
  }
  return <Space orientation="vertical" style={{ width: '100%' }}>
    {draft.feature_set_id === 'composed_v1' && <>
      <label>有序特征子集 <Select mode="multiple" showSearch aria-label="有序特征子集" disabled={locked} value={draft.factor_ids}
        style={{ width: '100%' }} options={options} onChange={apply} /></label>
      <label>Alpha158 主题预设 <Select aria-label="Alpha158主题预设" disabled={locked || !ready.includes('alpha158')}
        placeholder="选择主题替换当前子集" style={{ minWidth: 250 }} value={undefined}
        options={registry.themes.map(row => ({ value: row.id, label: themes[row.id] ?? row.id }))}
        onChange={id => { const selected = registry.themes.find(row => row.id === id); if (selected) apply(selected.feature_recipe.map(row => `${row.set}.${row.name}`)) }} /></label>
      <Typography.Text type="secondary">按选择顺序作为模型输入，可用箭头调整。完整 Alpha158 基线保留；子集和混合特征生成新的实验身份。</Typography.Text>
      <Space wrap>{draft.factor_ids.map((id, index) => <Space.Compact key={id}>
        <Tag>{index + 1}. {id}</Tag>
        <Button size="small" aria-label={`将${id}上移`} disabled={locked || index === 0} onClick={() => move(index, -1)}>↑</Button>
        <Button size="small" aria-label={`将${id}下移`} disabled={locked || index === draft.factor_ids.length - 1} onClick={() => move(index, 1)}>↓</Button>
      </Space.Compact>)}</Space>
    </>}
    <Alpha158FieldReference registry={registry} />
  </Space>
}
