import { useEffect, useState } from 'react'
import { Alert, Card, Select, Space, theme, Typography } from 'antd'
import ChartRenderer from '../charts/ChartRenderer'
import { checkedGeneralCurve, generalRequest } from '../research/generalResearch'
import type { GeneralCurve, GeneralResult } from '../research/generalResearch'
import { generalResearchLabels as labels } from '../research/generalResearchLabels'

export function GeneralResearchCurve({ result }: { result: GeneralResult }) {
  const { token } = theme.useToken()
  const chartTheme = token.colorBgBase === '#000' ? 'dark' : undefined
  const rows = result.result.portfolio_runs
  const [selected, setSelected] = useState(() => rows.find(row => row.state !== 'REJECTED') ?? rows[0])
  const [curve, setCurve] = useState<GeneralCurve | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    if (!selected) return
    const controller = new AbortController()
    const query = new URLSearchParams({ segment: selected.segment, policy: selected.policy_id })
    generalRequest(`/jobs/${result.job_id}/curve?${query}`, undefined, controller.signal)
      .then(value => checkedGeneralCurve(value, result, selected.segment, selected.policy_id))
      .then(value => { if (!controller.signal.aborted) setCurve(value) })
      .catch(reason => { if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : '净值时序不可用') })
    return () => controller.abort()
  }, [result, selected])
  if (!rows.length) return <Typography.Text>没有组合净值时序。</Typography.Text>
  return <Card type="inner" title="净值与回撤">
    <Space orientation="vertical" style={{ width: '100%' }}>
      <Select aria-label="净值组合" value={selected ? selected.segment + '/' + selected.policy_id : undefined} style={{ width: '100%' }}
        options={rows.map(row => ({ value: row.segment + '/' + row.policy_id, label: `${row.segment === 'valid' ? '验证' : '已观察测试'} · ${labels[row.policy_id] ?? row.policy_id}${row.state === 'REJECTED' ? ' · 已拒绝' : ''}` }))}
        onChange={value => { const row = rows.find(item => item.segment + '/' + item.policy_id === value); if (row) { setCurve(null); setError(null); setSelected(row) } }} />
      {error && <Alert type="warning" showIcon title="净值时序读取失败" description={error} />}
      {!curve && !error && <Typography.Text>正在读取净值时序…</Typography.Text>}
      {curve?.state === 'REJECTED' && <Alert type="warning" showIcon title="该组合被拒绝，没有有效净值曲线" />}
      {curve?.state === 'AVAILABLE' && <>
        <Typography.Text type="secondary">净值单位为人民币；策略和市场基准均包含各自成本。基准为实际执行的沪深300 ETF 买入持有，交易在信号后的下一会话。</Typography.Text>
        {curve.points.some(point => point.market_benchmark === null) && <Alert type="warning" showIcon title="部分市场基准净值不可核验，图中保留缺口" />}
        <ChartRenderer theme={chartTheme} style={{ height: 340 }} option={{ backgroundColor: 'transparent', tooltip: { trigger: 'axis' }, legend: { data: ['策略净值', '市场基准净值'] },
          grid: { left: 65, right: 25, bottom: 55, top: 45 }, xAxis: { type: 'category', data: curve.points.map(point => point.date) },
          yAxis: { type: 'value', scale: true, name: '元' }, dataZoom: [{ type: 'inside' }, { type: 'slider' }],
          series: [ { name: '策略净值', type: 'line', showSymbol: false, data: curve.points.map(point => Number(point.equity)) },
            { name: '市场基准净值', type: 'line', showSymbol: false, connectNulls: false, data: curve.points.map(point => point.market_benchmark === null ? null : Number(point.market_benchmark)) } ] }} />
        <ChartRenderer theme={chartTheme} style={{ height: 220 }} option={{ backgroundColor: 'transparent', tooltip: { trigger: 'axis' }, legend: { data: ['策略回撤'] },
          grid: { left: 65, right: 25, bottom: 35, top: 35 }, xAxis: { type: 'category', data: curve.points.map(point => point.date) },
          yAxis: { type: 'value', name: '回撤 %' }, series: [{ name: '策略回撤', type: 'line', showSymbol: false,
            data: curve.points.map(point => Number(point.drawdown) * 100) }] }} />
      </>}
    </Space>
  </Card>
}
