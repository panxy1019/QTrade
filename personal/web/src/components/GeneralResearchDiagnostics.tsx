import { useState } from 'react'
import { Alert, Button, Card, Select, Space, Table, Typography } from 'antd'
import type { AnalysisCount, AnalysisReasons, GeneralAnalysis } from '../research/generalResearch'
import { JsonExportButton } from './JsonExportButton'

const splits: Record<string, string> = { train: '训练', valid: '验证', test: '已观察测试' }
const states: Record<GeneralAnalysis['state'], string> = {
  NOT_CONFIGURED: '此服务未配置自动研究分析',
  NOT_AVAILABLE: '此任务尚无已封存的研究分析',
  COMPLETE_RESEARCH_ANALYSIS: '研究分析完成',
  FAILED: '研究分析失败；原生执行结果独立保留',
  INCOMPLETE_REQUIRES_RECONCILIATION: '研究分析未完整封存，需要核对原始证据',
}
function value(raw: unknown) {
  if (raw === null || raw === undefined) return '未定义'
  if (typeof raw === 'number' || typeof raw === 'string' && /^-?\d+(\.\d+)?(?:[eE][+-]?\d+)?$/.test(raw)) {
    const number = Number(raw)
    return Number.isFinite(number) ? Number.isInteger(number) ? String(number) : number.toFixed(4) : '未定义'
  }
  return String(raw)
}
function counted(raw: AnalysisCount | null) {
  return raw === null ? '未定义（无下一观察会话）' : raw.rows === null
    ? `未定义（未知 ${raw.unknown_rows} 行；已知满足 ${raw.known_true_rows} 行）` : String(raw.rows)
}
const reasonLabels: Record<string, string> = {
  FORECAST_INELIGIBLE: '无评分资格', LABEL_ENDPOINT_AFTER_SELECTED_TRAIN_END: '标签终点超出训练段',
  LABEL_ENDPOINT_MISSING: '标签终点缺失', LABEL_ENDPOINT_NOT_AFTER_DECISION: '标签终点不晚于决策',
  LABEL_NONFINITE: '标签无效', LEARNING_INELIGIBLE: '无训练资格', ADJUSTMENT_MISSING_OR_INVALID: '复权数据缺失或无效',
  FEATURE_HISTORY_INCOMPLETE: '特征历史不足', PRE_IPO: '上市前', RAW_OBSERVATION_MISSING: '原始行情缺失',
  ST_EXCLUDED: 'ST排除', ST_STATUS_UNKNOWN: 'ST状态未知', UNKNOWN_PRECLOSE_OR_ST: '前收盘或ST状态未知',
  CONFIRMED_SUSPENSION: '确认停牌', LISTING_EXCLUDED: '上市状态排除', ST_EXCLUDED_FROM_FORECAST: 'ST不予评分',
  TRADE_STATUS_UNKNOWN: '交易状态未知', INSUFFICIENT_PAIRS: '有效样本对不足',
}
function counts(raw: Record<string, number>) {
  return Object.entries(raw).map(([key, count]) => `${reasonLabels[key] ?? '其他原因（详见导出）'}：${count}`).join('；') || '无'
}
function reasons(raw: AnalysisReasons | null) {
  return raw === null ? '未提供原始原因' : `${counts(raw.known_reason_counts)}；未知 ${raw.unknown_rows} 行`
}

export function GeneralResearchDiagnostics({ analysis, onRefresh, loading, error }: {
  analysis?: GeneralAnalysis; onRefresh: () => void; loading: boolean; error: string | null
}) {
  const [detail, setDetail] = useState<string | null>(null)
  const rows = analysis?.factor_summary.flatMap(factor => ['train', 'valid', 'test']
    .map(segment => ({ ...factor.segments[segment], alias: factor.alias, segment, key: factor.alias + '/' + segment }))) ?? []
  const selected = rows.find(row => row.key === detail) ?? rows[0]
  const summary = analysis?.eligibility_summary
  const complete = analysis?.state === 'COMPLETE_RESEARCH_ANALYSIS'
  return <Card type="inner" title="研究分析诊断" extra={<Space wrap>
    <Button loading={loading} onClick={onRefresh}>刷新分析诊断</Button>
    <JsonExportButton value={analysis} filename={`research-analysis-${analysis?.job_id ?? 'unavailable'}.json`} label="导出分析 JSON" />
  </Space>}>
    <Space orientation="vertical" style={{ width: '100%' }}>
      {error && <Alert type="error" showIcon title={`分析诊断读取失败：${error}`} />}
      {!analysis && <Alert type="info" showIcon title="此完成结果未附研究分析凭证" />}
      {analysis && <>
        <Alert type={complete ? 'info' : analysis.state === 'FAILED' || analysis.state === 'INCOMPLETE_REQUIRES_RECONCILIATION' ? 'warning' : 'info'}
          showIcon title={states[analysis.state]} description={analysis.error_code ? '原因详见分析导出' : undefined} />
        <Typography.Paragraph>这是已观察历史的描述性分析，不代表未见测试。因子 IC、分组和年度稳定性使用 close 标签；分组为 gross 标签统计，不是下一会话 open 成交后的净收益。</Typography.Paragraph>
        {!complete && <Typography.Text>暂无完整分析指标；缺失值不补零，也不据此排名。刷新只读取同一任务，不重新提交或重算分析。</Typography.Text>}
      </>}
      {complete && analysis && summary && <>
        <Typography.Text type="secondary">未定义保留原始 null；表中数值按四位小数展示，完整精度可导出。样本不足、常数或无有效日的原因可在完整 JSON 中核对。</Typography.Text>
        <Table aria-label="因子分段诊断" rowKey="key" dataSource={rows} pagination={{ pageSize: 9 }} scroll={{ x: 1100 }} columns={[
          { title: '因子', dataIndex: 'alias' },
          { title: '区间', render: (_, row) => splits[row.segment] ?? row.segment },
          { title: '候选行', render: (_, row) => row.coverage.candidate_rows },
          { title: '评分资格行', render: (_, row) => row.coverage.score_eligible_rows },
          { title: '特征覆盖率', render: (_, row) => value(row.coverage.feature_fraction_of_score_eligible) },
          { title: '有效标签对', render: (_, row) => row.coverage.valid_pairs },
          { title: 'IC均值', render: (_, row) => value(row.metrics.ic.mean) },
          { title: 'RankIC均值', render: (_, row) => value(row.metrics.rank_ic.mean) },
          { title: 'IC有效日', render: (_, row) => row.metrics.ic.valid_days },
          { title: 'IC IR', render: (_, row) => value(row.metrics.ic.ir) },
        ]} />
        <Select aria-label="因子分组及年度明细" value={selected?.key} style={{ width: '100%' }} onChange={setDetail}
          options={rows.map(row => ({ value: row.key, label: `${row.alias} · ${splits[row.segment]} · ${row.bounds.join(' 至 ')}` }))} />
        {selected && <>
          <Typography.Text>原始 IC 原因日数：{counts(selected.ic_reason_days)}；IR 原因：{selected.metrics.ic.ir_reason ? '样本或波动不足，详见导出' : '无'}</Typography.Text>
          <Table aria-label="因子分组 gross 标签统计" rowKey="group" dataSource={selected.groups} pagination={false} columns={[
            { title: '分组', dataIndex: 'group' }, { title: '有效日', dataIndex: 'valid_days' },
            { title: '样本数', dataIndex: 'sample_count' },
            { title: '等日均值 gross close标签', render: (_, row) => value(row.mean_daily_label) },
          ]} />
          <Table aria-label="因子年度稳定性" rowKey="year" dataSource={selected.annual_stability} pagination={false} scroll={{ x: 850 }} columns={[
            { title: '年份', dataIndex: 'year' },
            { title: '特征覆盖率', render: (_, row) => value(row.coverage.feature_fraction_of_score_eligible) },
            { title: '有效标签对', render: (_, row) => row.coverage.valid_pairs },
            { title: 'IC均值', render: (_, row) => value(row.metrics.ic.mean) },
            { title: 'RankIC均值', render: (_, row) => value(row.metrics.rank_ic.mean) },
            { title: 'IC有效日', render: (_, row) => row.metrics.ic.valid_days },
            { title: 'gross分组差', render: (_, row) => value(row.metrics.mean_group_spread) },
          ]} />
        </>}
        <Typography.Paragraph>相关性仅用训练段。高相关是冗余提示，保留所有预先声明因子，不自动删因子。</Typography.Paragraph>
        <Table aria-label="训练段因子相关与冗余" rowKey={row => row.left + '/' + row.right} dataSource={analysis.train_correlations}
          pagination={{ pageSize: 6 }} scroll={{ x: 850 }} columns={[
            { title: '左因子', dataIndex: 'left' }, { title: '右因子', dataIndex: 'right' },
            { title: 'Pearson均值', render: (_, row) => value(row.pearson.mean) },
            { title: 'Spearman均值', render: (_, row) => value(row.spearman.mean) },
            { title: '有效日', render: (_, row) => row.spearman.valid_days },
            { title: '高相关提示', render: (_, row) => row.train_redundant === null ? '未定义' : row.train_redundant ? '是（保留）' : '否（保留）' },
          ]} locale={{ emptyText: '此因子集合无相关对' }} />
        <Typography.Paragraph>实际训练 {summary.fit_rows.toLocaleString()} 行，实际评分 {summary.prediction_rows.toLocaleString()} 行。候选、训练资格、评分资格及报价门分别记录；下一观察会话的报价买卖门不证明账户现金、持仓、T+1、委托规模或实际成交。</Typography.Paragraph>
        <Table aria-label="分段训练与评分覆盖" rowKey="segment" dataSource={['train', 'valid', 'test'].map(segment => ({ counts: summary.segments[segment], segment }))}
          pagination={false} scroll={{ x: 800 }} columns={[
            { title: '区间', render: (_, row) => splits[row.segment] ?? row.segment },
            { title: '完整股票日网格', render: (_, row) => value(row.counts.universe_rows) },
            { title: '评分资格行', render: (_, row) => value(row.counts.forecast_eligible_rows) },
            { title: '实际评分行', render: (_, row) => value(row.counts.actual_scored_rows) },
            { title: '实际训练行', render: (_, row) => value(row.counts.fit_rows) },
          ]} />
        <Table aria-label="逐日候选训练评分与报价门" rowKey={row => row.segment + '/' + row.session} dataSource={analysis.daily_eligibility}
          pagination={{ pageSize: 10 }} scroll={{ x: 1500 }} expandable={{
            expandIcon: ({ expanded, onExpand, record }) => <Button size="small" aria-label={`查看逐日排除原因 ${record.session}`}
              onClick={event => onExpand(record, event)}>{expanded ? '收起' : '原因'}</Button>,
            expandedRowRender: row => <Space orientation="vertical">
              <Typography.Text>训练主排除（互斥）：{counts(row.fit_primary_exclusion_counts)}</Typography.Text>
              <Typography.Text>原始原因（可重叠）：{reasons(row.original_source_reasons)}</Typography.Text>
              <Typography.Text>不可评分的原始原因：{reasons(row.unscorable_original_source_reasons)}</Typography.Text>
              <Typography.Text>状态观察：{counts(row.archived_status_observations)}</Typography.Text>
              <Typography.Text>特征缺值行：{row.feature_nan_rows}；原参考训练资格行：{value(row.reference_train_eligible_rows)}</Typography.Text>
              <Typography.Text>收盘缺失或无效：{counted(row.archived_close_missing_or_invalid)}；61收盘历史不足：{counted(row.adapter_61_close_history_incomplete)}</Typography.Text>
              <Typography.Text>评分样本的下一会话报价买门：{counted(row.execution_quote_gates.scored_buy)}；卖门：{counted(row.execution_quote_gates.scored_sell)}</Typography.Text>
            </Space>,
          }} columns={[
            { title: '信号日', dataIndex: 'session' },
            { title: '区间', render: (_, row) => splits[row.segment] ?? row.segment },
            { title: '网格行', dataIndex: 'universe_rows' },
            { title: '候选行', render: (_, row) => counted(row.candidate) },
            { title: '训练行', dataIndex: 'fit_rows' },
            { title: '评分资格行', dataIndex: 'forecast_eligible_rows' },
            { title: '实际评分行', dataIndex: 'actual_scored_rows' },
            { title: '有限评分行', dataIndex: 'finite_scored_rows' },
            { title: '下一报价会话', render: (_, row) => value(row.execution_quote_gates.session) },
            { title: '报价买门', render: (_, row) => counted(row.execution_quote_gates.buy) },
            { title: '报价卖门', render: (_, row) => counted(row.execution_quote_gates.sell) },
          ]} />
      </>}
      {!!analysis?.limitations.length && <Typography.Paragraph type="secondary">分析基于已观察历史，不能替代数据验收或组合风险评估；完整限制见分析导出。</Typography.Paragraph>}
    </Space>
  </Card>
}
