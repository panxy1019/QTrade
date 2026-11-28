import { useEffect, useState } from 'react'
import { Alert, Button, Card, Descriptions, Table, Typography } from 'antd'
import { JsonExportButton } from '../components/JsonExportButton'
import { factorDiagnostics } from '../research/factorDiagnostics'
import type { DiagnosticSummary, FactorDiagnosticsView } from '../research/factorDiagnostics'

function decimal(value: string | null, percent = false) { return value === null ? '未知' : percent ? `${(Number(value) * 100).toFixed(4)}%` : Number(value).toFixed(6) }
const summaryColumns = [
  { title: 'IC均值 / 有效日', key: 'ic', render: (_: unknown, row: DiagnosticSummary) => `${decimal(row.ic.mean)} / ${row.ic.valid_days}` },
  { title: 'RankIC均值 / 有效日', key: 'rank', render: (_: unknown, row: DiagnosticSummary) => `${decimal(row.rank_ic.mean)} / ${row.rank_ic.valid_days}` },
  { title: '有效对 / 候选对', key: 'pairs', render: (_: unknown, row: DiagnosticSummary) => `${row.valid_pairs.toLocaleString()} / ${row.candidate_pairs.toLocaleString()}` },
  { title: '请求日数', dataIndex: 'requested_days' },
  { title: '第5组减第1组标签均值', dataIndex: 'mean_group_spread', render: (value: string | null) => decimal(value, true) },
  { title: '最高组成员日均换手', dataIndex: 'mean_top_group_turnover', render: (value: string | null) => decimal(value, true) },
]
export function ReactFactorDiagnosticsPanel() {
  const [view, setView] = useState<FactorDiagnosticsView | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [refresh, setRefresh] = useState(0)
  useEffect(() => {
    let active = true
    const controller = new AbortController()
    void factorDiagnostics(controller.signal).then(value => { if (active) setView(value) })
      .catch(reason => { if (active) { setView(null); setError(reason instanceof Error ? reason.message : '原档案诊断无法核验，指标未知') } })
    return () => { active = false; controller.abort() }
  }, [refresh])
  const report = view?.state === 'REPORTED' ? view.report : null
  const reload = () => { setView(null); setError(null); setRefresh(value => value + 1) }
  const blocks = report?.stability_blocks ?? []
  const positiveRank = blocks.filter(row => row.rank_ic.mean !== null && Number(row.rank_ic.mean) > 0).length
  const positiveSpread = blocks.filter(row => row.mean_group_spread !== null && Number(row.mean_group_spread) > 0).length
  return <Card title="原档案低波分组与稳定性" extra={<Button onClick={reload}>重新核对诊断</Button>}>
    <Typography.Paragraph>原795只事后完整样本、678会话；存在幸存者与未来可用性偏差。2026年 test 已观察。这些是 close→next-close 标签诊断；第5组减第1组标签收益不能解释为 next-open 可执行净收益。</Typography.Paragraph>
    {error && <Alert type="warning" showIcon title={error} />}
    {!view && !error && <Typography.Text>正在核对显式冻结报告…</Typography.Text>}
    {view?.state === 'NOT_CONFIGURED' && <Alert type="info" title="尚未配置显式诊断报告；全部指标未知" />}
    {view?.state === 'EVIDENCE_UNAVAILABLE' && <Alert type="warning" title="当前冻结报告或来源pin无法核验；全部指标未知" />}
    {report && <>
      <Descriptions column={1} items={[
        { key: 'version', label: '原数据版本', children: report.data_version_id },
        { key: 'spec', label: '原specification SHA256', children: report.source.specification_sha256 },
        { key: 'manifest', label: '原manifest物理 SHA256', children: report.source.manifest_file_sha256 },
        { key: 'aggregate', label: '原aggregate物理 SHA256', children: report.source.aggregate_file_sha256 },
        { key: 'extraction', label: '离线取证范围', children: report.source.verification === 'OFFLINE_FULL_ARCHIVE_VERIFIED' ? '离线原完整档案验证与原分组读取；在线只核对小报告pin' : '仅复用已固定的原提取；未重新验证完整档案，原5组明细尚缺' },
        { key: 'read', label: '本次只读核对时间', children: view!.observed_at },
      ]} />
      <Typography.Title level={5}>按标签终点purge的原分段</Typography.Title>
      <Table rowKey="name" pagination={false} dataSource={report.segments.map(row => ({ ...row.summary, name: row.name, period: `${row.start} 至 ${row.end}` }))}
        columns={[{ title: '段', dataIndex: 'name' }, { title: '固定区间', dataIndex: 'period' }, ...summaryColumns]} scroll={{ x: true }} />
      <Typography.Paragraph>低波各段RankIC为正，valid/test高减低均值为负：秩相关与尾部均值衡量不同对象，不能据此直接推断计算错误或策略有效。原IR不年化；无有效样本时显示未知。</Typography.Paragraph>
      <Typography.Title level={5}>原5组标签收益与固定尾部诊断</Typography.Title>
      {!report.groups && <Alert type="info" title="原5组明细未提取，保持未知；须按同一显式manifest逐块读取，不能由spread反推" />}
      {report.groups && <>
        <Typography.Paragraph>按原分数升序、证券代码破同分分为5组；组收益是有效日等权均值。中位数和5%/95%分位数按该段全部原样本汇集，固定线性插值；最大绝对收益样本按绝对值选取，平手取最早日期及代码。两种权重口径分别列示。</Typography.Paragraph>
        <Table rowKey={row => `${row.segment}-${row.group}`} pagination={false} dataSource={report.groups} columns={[
          { title: '段', dataIndex: 'segment' }, { title: '原组', dataIndex: 'group' }, { title: '有效日', dataIndex: 'valid_days' }, { title: '原样本数', dataIndex: 'sample_count' },
          { title: '日等权标签均值', dataIndex: 'mean_daily_label', render: (value: string | null) => decimal(value, true) },
          { title: '汇集样本中位数', dataIndex: 'median_sample_label', render: (value: string | null) => decimal(value, true) },
          { title: '汇集样本5% / 95%', key: 'tails', render: (_, row) => `${decimal(row.p05_sample_label, true)} / ${decimal(row.p95_sample_label, true)}` },
          { title: '最大绝对原样本：日期 / 证券 / 标签', key: 'max', render: (_, row) => row.max_abs_sample ? `${row.max_abs_sample.session} / ${row.max_abs_sample.instrument} / ${decimal(row.max_abs_sample.raw_label, true)}` : '未知' },
        ]} scroll={{ x: true }} />
      </>}
      <Typography.Title level={5}>全部68个原稳定性块</Typography.Title>
      <Typography.Paragraph>从全窗口起点固定连续10会话，末块8会话；未按切分或市场状态对齐。RankIC正均值块 {positiveRank}/68，高减低正均值块 {positiveSpread}/68；比例不是显著性概率。</Typography.Paragraph>
      <Table rowKey="start" pagination={false} dataSource={blocks} columns={[
        { title: '开始', dataIndex: 'start' }, { title: '结束', dataIndex: 'end' }, ...summaryColumns,
        { title: 'IC / RankIC缺失或IR原因', key: 'reason', render: (_, row) => `${row.ic.ir_reason ?? '无'} / ${row.rank_ic.ir_reason ?? '无'}` },
      ]} scroll={{ x: true }} />
      <Typography.Title level={5}>最高组成员换手与组合成交换手</Typography.Title>
      <Typography.Paragraph>成员换手定义为今日新进入最高组数量 / 今日最高组人数，只比较相邻有效请求会话；不代表成交金额、费用或可执行组合换手。组合成交金额换手：未知（未配置独立pin的组合报告）。成本情景须各自独立呈现，不能跨成本合同排名。</Typography.Paragraph>
      <Typography.Title level={5}>原全窗口因子相关性</Typography.Title>
      <Typography.Paragraph>原795股/678会话的每日同证券横截面相关性均值，逐对完整样本；相关性不证明组合净收益改善。当前读取不构成原始价格或PIT认证。</Typography.Paragraph>
      <Table rowKey="other_factor_alias" pagination={false} dataSource={report.correlations} columns={[
        { title: 'lowvol20 对', dataIndex: 'other_factor_alias' },
        { title: 'Pearson / 有效日', key: 'pearson', render: (_, row) => `${decimal(row.pearson.mean)} / ${row.pearson.valid_days}` },
        { title: 'Spearman / 有效日', key: 'spearman', render: (_, row) => `${decimal(row.spearman.mean)} / ${row.spearman.valid_days}` },
      ]} />
      <JsonExportButton filename="lowvol-original-diagnostics.json" value={report} label="导出原低波诊断" />
    </>}
  </Card>
}
