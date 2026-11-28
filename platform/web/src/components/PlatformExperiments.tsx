import { useEffect, useState } from 'react'
import { Alert, Button, Card, Descriptions, Empty, Select, Space, Table, Tabs, Tag, Typography } from 'antd'
import { workflowGet } from '../research/qlibWorkflow'
import { checkedPlatformExperiments, constantPredictionWarning, metricText, signalName } from '../research/platformExperiments'
import type { ExperimentArchive, ExperimentGroup, ExperimentRow, PlatformExperiments as View } from '../research/platformExperiments'
import { JsonExportButton } from './JsonExportButton'

function field(value: unknown, key: string): unknown {
  return value !== null && typeof value === 'object' ? (value as Record<string, unknown>)[key] : undefined
}
function Details({ row }: { row: ExperimentRow }) {
  return <Space orientation="vertical" style={{ width: '100%' }}>
    <Typography.Text copyable>运行：{row.run_id}</Typography.Text>
    {row.source.archive_kind === 'qtrade.signal-portfolio-archive.v2'
      ? <Typography.Text>执行环境：Python 启动哈希种子固定为 0；受控原生同分执行。</Typography.Text>
      : row.source.archive_kind === 'qtrade.signal-portfolio-archive.v1'
        && <Typography.Text>执行环境：旧归档未冻结 Python 启动哈希种子；不声明跨进程同分重放。</Typography.Text>}
    {constantPredictionWarning(row) && <Alert type="warning" showIcon title={constantPredictionWarning(row)} />}
    {row.range_role && <Typography.Text>窗口角色：{row.range_role === 'VALID_SELECTION_WINDOW' ? '验证选择段' : row.range_role === 'POSTHOC_TEST_NOT_UNSEEN' ? '测试段 · 已事后观察，不能称为未知样本' : row.range_role}</Typography.Text>}
    {row.ic_group_id && <Typography.Text copyable>IC 组：{row.ic_group_id}</Typography.Text>}
    {row.failure_reason && <Alert type="warning" title={`拒绝运行：${row.failure_reason}`} showIcon description="没有被接受的净值、收益、回撤或排名。" />}
    {row.incompatibility_reasons.length > 0 && <Typography.Paragraph>比较限制：{row.incompatibility_reasons.join('；')}</Typography.Paragraph>}
    <details><summary>信号、来源与拒绝上下文</summary><pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{JSON.stringify({
      factor_ref: row.factor_ref, model_ref: row.model_ref, common_feature_refs: row.common_feature_refs,
      prediction_sample_grid_sha256: row.prediction_sample_grid_sha256, source: row.source,
      rejected_execution_context: row.rejected_execution_context, limitations: row.limitations,
      execution_context_policy: row.execution_context_policy, execution_context: row.execution_context,
    }, null, 2)}</pre></details>
  </Space>
}
function Results({ rows, ranked }: { rows: ExperimentRow[]; ranked: boolean }) {
  const constant = rows.filter(row => constantPredictionWarning(row))
  return <Space orientation="vertical" style={{ width: '100%' }}>
    {constant.length > 0 && <Alert type="warning" showIcon title={constantPredictionWarning(constant[0])}
      description={`受影响信号：${[...new Set(constant.map(signalName))].join('、')}`} />}
    <Table rowKey="row_id" dataSource={rows} pagination={{ pageSize: 10 }} scroll={{ x: 1050 }}
    expandable={{ expandedRowRender: row => <Details row={row} /> }} columns={[
      { title: '信号 / 运行', render: (_, row) => <Space orientation="vertical" size={0}><Typography.Text>{signalName(row)}</Typography.Text><Typography.Text type="secondary">{row.run_id.slice(0, 16)}</Typography.Text>{constantPredictionWarning(row) && <Tag color="orange">常数预测 · 无横截面区分</Tag>}{row.state === 'FAILED_NO_ACCEPTED_BACKTEST_RESULT' && <Tag color="orange">拒绝 · 无有效回测结果</Tag>}</Space> },
      ...(ranked ? [{ title: '组内名次', render: (_: unknown, row: ExperimentRow) => row.performance_rank ?? '不排名' }] : []),
      { title: '净收益', render: (_, row) => metricText(row.metrics?.total_return_net, true) },
      { title: '最大回撤', render: (_, row) => metricText(row.metrics?.max_drawdown, true) },
      { title: '日均换手', render: (_, row) => metricText(row.metrics?.mean_daily_turnover, true) },
      { title: '费用（元）', render: (_, row) => row.fees_cny === null ? '未提供' : Number(row.fees_cny).toFixed(2) },
      { title: 'IC / Rank IC', render: (_, row) => constantPredictionWarning(row) ? '未定义 / 未定义' : `${metricText(row.ic?.ic)} / ${metricText(row.ic?.rank_ic)}` },
      { title: 'IC 样本', render: (_, row) => row.ic_sample_count ?? '未提供' },
    ]} />
  </Space>
}
function Group({ group, rows, index }: { group: ExperimentGroup; rows: ExperimentRow[]; index: number }) {
  const schedule = group.contract?.schedule
  const first = field(field(schedule, 'first'), 'session'), last = field(field(schedule, 'last'), 'session')
  const panel = group.contract?.signal_sample_policy
  const common = field(panel, 'common_feature_refs')
  const grid = field(panel, 'prediction_sample_grid_sha256')
  return <Card type="inner" title={`${group.kind === 'NET_PORTFOLIO' ? '净组合合同组' : 'IC 标签与样本组'} ${index + 1} · ${rows.length} 项`}>
    <Typography.Paragraph copyable>{group.group_id}</Typography.Paragraph>
    {typeof first === 'string' && typeof last === 'string' && <Typography.Paragraph>决策窗口：{first}—{last} · {String(field(schedule, 'sessions'))} 会话</Typography.Paragraph>}
    {group.kind === 'NET_PORTFOLIO' && <Typography.Paragraph>{Array.isArray(common)
      && field(panel, 'common_feature_policy') === 'ALL_ORDERED_COMMON_FACTOR_FEATURES_FINITE_NO_LABEL_FILTER'
      ? `共同特征有效面板：${common.length} 项冻结因子特征均有效；信号不按标签删行。`
      : '各信号使用自身特征有效面板；此组没有共同特征面板声明。'}</Typography.Paragraph>}
    {typeof grid === 'string' && <Typography.Paragraph copyable>预测样本网格 SHA256：{grid}</Typography.Paragraph>}
    {group.kind === 'IC_DIAGNOSTIC' && <Typography.Paragraph>此组只比较相同 close 标签、价格口径和有效样本的 IC，不据此排列净收益。</Typography.Paragraph>}
    <Results rows={rows} ranked={group.ranked} />
    <details><summary>查看本组冻结合同与摘要</summary><pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{JSON.stringify({ contract_sha256: group.contract_sha256, contract: group.contract }, null, 2)}</pre></details>
  </Card>
}
export function PlatformExperiments() {
  const [value, setValue] = useState<View | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [revision, setRevision] = useState(0)
  const [loading, setLoading] = useState(true)
  const [archiveId, setArchiveId] = useState<string | undefined>()
  const [selection, setSelection] = useState<{ archives: ExperimentArchive[]; selected: string } | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    const query = archiveId === undefined ? '' : `?archive_id=${encodeURIComponent(archiveId)}`
    void workflowGet<unknown>(`/platform/experiments${query}`, { signal: controller.signal })
      .then(reply => checkedPlatformExperiments(reply, archiveId))
      .then(reply => { if (!controller.signal.aborted) {
        setValue(reply); setError(null); setLoading(false)
        setSelection(reply.archives && reply.selected_archive_id
          ? { archives: reply.archives, selected: reply.selected_archive_id } : null)
      } })
      .catch(reason => { if (!controller.signal.aborted) { setValue(null); setError(reason instanceof Error ? reason.message : '实验比较读取失败'); setLoading(false) } })
    return () => controller.abort()
  }, [revision, archiveId])
  const comparison = value?.comparison
  const net = comparison?.groups.filter(group => group.kind === 'NET_PORTFOLIO') ?? []
  const ic = comparison?.groups.filter(group => group.kind === 'IC_DIAGNOSTIC') ?? []
  const unranked = comparison?.rows.filter(row => row.performance_rank === null) ?? []
  const groupCards = (groups: ExperimentGroup[]) => groups.length ? <Space orientation="vertical" style={{ width: '100%' }}>{groups.map((group, index) => <Group key={group.group_id} group={group} index={index} rows={group.row_ids.map(id => comparison!.rows.find(row => row.row_id === id)!)} />)}</Space> : <Empty description="此档案没有符合条件的比较组" />
  return <Card title="实验结果 · 因子与模型" loading={loading} extra={<Space wrap>
    {selection && selection.archives.length > 1 && <Select aria-label="比较档案" style={{ minWidth: 220 }}
      value={selection.selected} options={selection.archives.map(entry => ({ value: entry.id,
        label: `${entry.label}${entry.available ? '' : '（不可用）'}` }))}
      onChange={id => {
        setValue(null); setError(null); setLoading(true)
        setSelection({ ...selection, selected: id }); setArchiveId(id)
      }} />}
    <Button onClick={() => { setValue(null); setError(null); setLoading(true); setRevision(count => count + 1) }}>刷新实验结果</Button>
  </Space>}>
    <Space orientation="vertical" style={{ width: '100%' }} size="middle">
      <Typography.Paragraph>只读展示已验证的研究档案。名次仅在相同净组合合同组内有效；IC 单独按 close 标签与样本分组。历史结果不代表未知样本表现。</Typography.Paragraph>
      {error && <Alert type="error" title={error} showIcon />}
      {!comparison && !loading && <Empty description={value?.reason === 'NOT_CONFIGURED' ? '尚未配置实验比较档案；没有可展示的结果' : '实验比较档案不可用或校验未通过；不显示旧结果或零收益'} />}
      {comparison && <>
        <Descriptions column={1} size="small" items={[
          { key: 'date', label: '档案生成时间', children: comparison.created_at },
          { key: 'comparison', label: '比较 ID', children: <Typography.Text copyable>{comparison.comparison_id}</Typography.Text> },
          { key: 'source', label: '比较文件 SHA256', children: <Typography.Text copyable>{comparison.comparison_sha256}</Typography.Text> },
          { key: 'revision', label: '研究来源版本', children: <Typography.Text copyable>{comparison.source_revision}</Typography.Text> },
        ]} />
        <Tabs key={comparison.comparison_id} items={[
          { key: 'net', label: `净组合同组比较（${net.length}）`, children: groupCards(net) },
          { key: 'ic', label: `IC 同样本诊断（${ic.length}）`, children: groupCards(ic) },
          { key: 'unranked', label: `拒绝 / 不排名（${unranked.length}）`, children: unranked.length ? <Results rows={unranked} ranked={false} /> : <Empty description="此档案没有拒绝或不排名的运行" /> },
        ]} />
        <details><summary>查看组间差异、来源与研究限制</summary><pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{JSON.stringify({
          manifest_sha256: comparison.manifest_sha256, implementation_sources: comparison.implementation_sources,
          selected_archive_id: value?.selected_archive_id, index_sha256: value?.index_sha256,
          grouping_policy: comparison.grouping_policy, compatibility_pairs: comparison.compatibility_pairs,
          limitations: comparison.limitations,
        }, null, 2)}</pre></details>
        <JsonExportButton filename={`experiment-view-${comparison.comparison_id}.json`} value={value} label="导出只读比较视图" />
        <Typography.Text type="secondary">展示结果不提交任务，不启用模型、PAPER 资格或连续账户执行。</Typography.Text>
      </>}
    </Space>
  </Card>
}
