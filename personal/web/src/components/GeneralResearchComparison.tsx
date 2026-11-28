import { useState } from 'react'
import { Alert, Button, Card, Empty, Select, Space, Table, Tooltip, Typography } from 'antd'
import { checkedGeneralComparison, generalRequest, generalStateLabel } from '../research/generalResearch'
import type { GeneralComparison, GeneralComparisonRow } from '../research/generalResearch'
import { JsonExportButton } from './JsonExportButton'
import { generalResearchLabels as labels } from '../research/generalResearchLabels'

function metric(value: unknown, percent = false) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '未定义'
  return (Number(value) * (percent ? 100 : 1)).toFixed(3) + (percent ? '%' : '')
}

function factorModel(row: GeneralComparisonRow & { feature_set_id?: string }) {
  const model = labels[row.model_id] ?? row.model_id
  if (row.feature_set_id !== 'composed_v1') return `${row.factor_ids.map(id => labels[id] ?? id).join(' + ')} / ${model}`
  const parents = new Map<string, number>()
  for (const id of row.factor_ids) {
    const parent = id.split('.')[0]
    parents.set(parent, (parents.get(parent) ?? 0) + 1)
  }
  const summary = [...parents].map(([parent, count]) => `${parent === 'alpha158' ? 'Alpha158' : parent} ${count}`).join(' + ')
  return <Tooltip trigger={['hover', 'focus']} title={<ol aria-label="完整有序特征列表"
    style={{ maxHeight: 280, overflow: 'auto', overflowWrap: 'anywhere', margin: 0, paddingInlineStart: 20 }}>
    {row.factor_ids.map(id => <li key={id}>{id}{labels[id] ? ` · ${labels[id]}` : ''}</li>)}
  </ol>}>
    <span tabIndex={0}>混合{row.factor_ids.length}列：{summary} / {model}</span>
  </Tooltip>
}

export function GeneralResearchComparison() {
  const [report, setReport] = useState<GeneralComparison | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [excludedExpanded, setExcludedExpanded] = useState(false)
  const group = report?.groups.find(row => row.group_id === selected)
  const refresh = async () => {
    setLoading(true); setError(null); setReport(null); setExcludedExpanded(false)
    try {
      const value = await generalRequest('/comparison').then(checkedGeneralComparison)
      setReport(value)
      setSelected(previous => value.groups.some(row => row.group_id === previous) ? previous : value.groups[0]?.group_id ?? null)
    } catch (reason) { setError(reason instanceof Error ? reason.message : '比较证据不可核验') }
    finally { setLoading(false) }
  }
  return <Card type="inner" title="兼容实验比较" extra={<Button loading={loading} onClick={() => void refresh()}>读取已完成实验比较</Button>}>
    <Space orientation="vertical" style={{ width: '100%' }}>
      <Typography.Paragraph>只比较数据、时间切分、实际评分覆盖、执行会话、资金与成本一致的实验。因子、模型及组合政策可不同；每组保留原 RunID，不跨组排名。</Typography.Paragraph>
      <Typography.Text type="secondary">此处核验执行器封存的完成结果投影。历史结果属于开发验证；未来 PAPER 观测独立披露。</Typography.Text>
      {error && <Alert type="error" showIcon title={error} />}
      {report && <>
        <Select aria-label="通用实验兼容组" value={selected} style={{ width: '100%' }}
          options={report.groups.map((row, index) => ({ value: row.group_id,
            label: `${labels[String(row.contract.evaluation_segment)] ?? row.contract.evaluation_segment} · ${row.contract.wiring_only ? '工程小样本' : '正式研究'} · ${row.rows.length}项 · 分组 ${index + 1}` }))}
          onChange={setSelected} />
        {!report.groups.length && <Empty description="暂无具备完整兼容证据的完成实验" />}
        {group && <>

          <Typography.Paragraph>实际评分 {String(group.contract.score_rows)} 行，执行 {String(group.contract.sessions)} 会话；费用：买入 {String((group.contract.costs as Record<string, unknown> | undefined)?.buy_cost_bps ?? '未知')} bp / 卖出 {String((group.contract.costs as Record<string, unknown> | undefined)?.sell_cost_bps ?? '未知')} bp，最低 {String((group.contract.costs as Record<string, unknown> | undefined)?.min_cost ?? '未知')} 元</Typography.Paragraph>
          <Typography.Paragraph>估值合同：{group.contract.valuation_policy === 'CONFIRMED_SUSPENSION_LAST_MARK' ? '确认停牌保留已有持仓估值' : '严格使用真实当日价格'}。确认停牌沿用的持仓估值与真实当日行情分别记录。</Typography.Paragraph>
          <Typography.Text type="secondary">日期按信号区间定义，实际成交在下一交易会话，可能跨年。期末陈旧估值暴露表示仍缺当日报价的持仓占净值比例。</Typography.Text>
          <Table aria-label="通用实验兼容比较表" rowKey={row => row.job_id + '/' + row.segment + '/' + row.policy_id} dataSource={group.rows}
            pagination={{ pageSize: 10 }} scroll={{ x: 1300 }} columns={[
              { title: '任务编号', width: 110, render: (_, row) => row.job_id.slice(0, 8) },
              { title: '因子 / 模型', width: 260, ellipsis: true, render: (_, row) => factorModel(row) },
              { title: '组合政策', render: (_, row) => labels[row.policy_id] ?? row.policy_id },
              { title: 'IC / RankIC', render: (_, row) => `${metric(row.diagnostics?.ic)} / ${metric(row.diagnostics?.rank_ic)}` },
              { title: '净收益', render: (_, row) => metric(row.metrics.total_return_net, true) },
              { title: '市场基准差', render: (_, row) => metric(row.market_excess_total_return_net, true) },
              { title: '最大回撤', render: (_, row) => metric(row.metrics.max_drawdown, true) },
              { title: '日均换手', render: (_, row) => metric(row.metrics.mean_daily_turnover, true) },
              { title: '费用(元)', render: (_, row) => metric(row.execution_diagnostics?.total_fees_cny) },
              { title: '未成交委托', render: (_, row) => row.execution_diagnostics?.unfilled_orders === undefined ? '未披露' : String(row.execution_diagnostics.unfilled_orders) },
              { title: '停牌估值会话', render: (_, row) => row.valuation_diagnostics?.stale_sessions === undefined ? '未披露' : String(row.valuation_diagnostics.stale_sessions) },
              { title: '期末陈旧估值暴露', render: (_, row) => metric(row.valuation_diagnostics?.terminal_stale_exposure, true) },
              { title: '最大陈旧估值暴露', render: (_, row) => metric(row.valuation_diagnostics?.max_stale_exposure, true) },
            ]} />
        </>}
        {!!report.excluded.length && <>
          <Alert type="warning" showIcon title={`${report.excluded.length}项未进入完成结果比较`}
            description="未完成、拒绝或失败的实验不参与排名。" />
          <Button aria-expanded={excludedExpanded} aria-controls="general-comparison-exclusions"
            onClick={() => setExcludedExpanded(value => !value)}>{excludedExpanded ? '收起排除明细' : '查看排除明细'}</Button>
          {excludedExpanded && <ul id="general-comparison-exclusions" aria-label="排除明细">
            {report.excluded.map((row, index) => <li key={`${row.job_id}/${row.segment ?? ''}/${row.policy_id ?? ''}/${index}`}>
              {row.job_id.slice(0, 8)}{row.segment ? ' / ' + (labels[row.segment] ?? row.segment) + ' / ' + (row.policy_id ? labels[row.policy_id] ?? row.policy_id : '未知政策') : ''}：{generalStateLabel(row)}
              {typeof row.status?.error_code === 'string' ? ' / 原因：' + row.status.error_code : row.status?.error_code ? ' / 原因见完整导出' : ''}
            </li>)}
          </ul>}
        </>}
        <JsonExportButton value={report} filename="general-research-comparison.json" />
      </>}
    </Space>
  </Card>
}
