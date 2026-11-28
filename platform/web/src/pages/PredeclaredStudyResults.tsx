import { useEffect, useState } from 'react'
import { Alert, Button, Card, Descriptions, Space, Table, Tag, Typography } from 'antd'
import { JsonExportButton } from '../components/JsonExportButton'
import { predeclaredStudies } from '../research/predeclaredStudies'
import type { PredeclaredStudiesView, StudyCostCase, StudyMetrics } from '../research/predeclaredStudies'

const caseNames = { zero: '机械零成本', baseline: '原成本受控基线', double: '双倍成本压力' }
const stateNames = { ACCEPTED: '已完成', FAILED: '失败（保留原因）', PENDING: '待完成；结果未知' }
const limitations: Record<string, string> = {
  OBSERVED_2026_NOT_UNSEEN: '2026历史已被观察，不能称为新的未见检验。',
  COST_CASES_SEPARATE_NET_GROUPS_NO_RANKING: '三个费用合同各自成组；不按净收益挑选成本或替换候选。',
  CONSTANT_PREDICTIONS_NOT_MODEL_ALPHA: '常数预测的打平排序组合不能解释为模型 alpha。',
  NO_CANDIDATE_OR_ACCOUNT_AUTHORITY: '研究记录不改变候选、ACTIVE、准入或持续模拟账户。',
}
function metric(value: string | null, percent = false) {
  return value === null ? '未知' : percent ? `${(Number(value) * 100).toFixed(4)}%` : Number(value).toLocaleString('zh-CN', { maximumFractionDigits: 6 })
}
const metricItems = (value: StudyMetrics) => [
  { key: 'return', label: '净收益', children: metric(value.total_return_net, true) },
  { key: 'dd', label: '最大回撤', children: metric(value.max_drawdown, true) },
  { key: 'turn', label: '日均实际成交换手', children: metric(value.mean_daily_turnover, true) },
  { key: 'fees', label: '累计费用（元）', children: metric(value.total_fees) },
]
export function PredeclaredStudyResults() {
  const [value, setValue] = useState<PredeclaredStudiesView | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    let active = true
    const controller = new AbortController()
    const load = async () => {
      setValue(null); setError(null)
      try { const reply = await predeclaredStudies(controller.signal); if (active) setValue(reply) }
      catch (reason) { if (active) { setValue(null); setError(reason instanceof Error ? reason.message : '研究结果未知') } }
    }
    void load()
    return () => { active = false; controller.abort() }
  }, [revision])
  const report = value?.state === 'REPORTED' ? value.report : null
  const a = report?.alpha
  return <Space orientation="vertical" style={{ width: '100%' }}>
    <Typography.Title level={2}>预声明研究结果</Typography.Title>
    <Typography.Paragraph>低波三成本情景与唯一 Alpha158 标签尺度配方使用原冻结输入，完整保留负结果。这里读取离线核对后、由物理 SHA256 固定的小报告；读取行为不会执行研究或触发账户动作。</Typography.Paragraph>
    <Space><Button onClick={() => setRevision(number => number + 1)}>刷新预声明结果</Button><a href="#/research">研究工作台与登录</a>
      <JsonExportButton filename="predeclared-study-report.json" value={report} label="导出原研究摘要" /></Space>
    {error && <Alert type="warning" showIcon title={error} />}
    {value?.state === 'NOT_CONFIGURED' && <Alert type="info" title="尚未配置固定研究报告；结果未知" />}
    {value?.state === 'EVIDENCE_UNAVAILABLE' && <Alert type="warning" showIcon title="固定研究报告证据不可核验；全部结果未知，未使用旧成功报告" />}
    {!value && !error && <Typography.Text>正在核对固定研究报告…</Typography.Text>}
    {report && <>
      <Alert type="info" showIcon title="这是有日期的已观察研究快照，不是新的未见检验或前向收益" description={`离线收集时间：${report.collected_at}；在线读取时间：${value!.observed_at}`} />
      <Card title="低波预声明成本敏感性">
        <Typography.Paragraph>沿用原795股研究输入与原193个测试组合会话边界；初始100万元、Topk50/drop5/hold2、仓位0.8。三案例按预声明顺序分别展示，不合并净收益名次；成员换手与这里的实际成交换手不同。</Typography.Paragraph>
        <Table<StudyCostCase> rowKey="case_id" pagination={false} dataSource={report.costs} columns={[
          { title: '预声明案例', dataIndex: 'case_id', render: (id: StudyCostCase['case_id']) => caseNames[id] },
          { title: '买入 / 卖出 bp；最低元', render: (_, row) => `${row.fees.buy_bps} / ${row.fees.sell_bps}；${row.fees.min_cost}` },
          { title: '状态', dataIndex: 'state', render: (state: StudyCostCase['state']) => <Tag>{stateNames[state]}</Tag> },
          { title: '完成会话', dataIndex: 'executed_sessions', render: value => value ?? '未知' },
          { title: '净收益', render: (_, row) => metric(row.metrics.total_return_net, true) },
          { title: '最大回撤', render: (_, row) => metric(row.metrics.max_drawdown, true) },
          { title: '日均实际成交换手', render: (_, row) => metric(row.metrics.mean_daily_turnover, true) },
          { title: '累计费用（元）', render: (_, row) => metric(row.metrics.total_fees) },
          { title: '失败原因', dataIndex: 'failure_reason', render: value => value ?? '—' },
        ]} scroll={{ x: true }} />
        <Typography.Paragraph>独立来源与费用分组（不跨组排名）</Typography.Paragraph>
        <Table<StudyCostCase> rowKey="case_id" pagination={false} dataSource={report.costs} columns={[
          { title: '案例', dataIndex: 'case_id', render: (id: StudyCostCase['case_id']) => caseNames[id] },
          { title: '新 run ID', dataIndex: 'run_id', render: value => value ?? '未知' },
          { title: 'Manifest 物理 SHA256', dataIndex: 'manifest_sha256', render: value => value ?? '未知' },
          { title: '独立净合同组', dataIndex: 'net_group_id', render: value => value ?? '未知' },
        ]} scroll={{ x: true }} />
        <Typography.Paragraph>摘要未包含拒单或缺价明细，明细需核对各原 run 档案；没有把缺少的计数补为零。795股事后完整性筛选的幸存者、未来可用性、PIT和复权限制仍保留。</Typography.Paragraph>
      </Card>
      <Card title="唯一 Alpha158 CSZScore 标签学习配方">
        {!a && <Alert type="info" title="新配方结果尚不可核验，诊断与 valid 组合结果保持未知" />}
        {a && <>
          <Typography.Paragraph>保留原100证券、64会话边界、158特征、LGB参数、300轮及种子政策；唯一预声明变化为 train 标签横截面 CSZScore。预测是学习尺度上的排序分数，close1标签IC与next-open净组合收益分别报告。</Typography.Paragraph>
          {a.constant_prediction && <Alert type="warning" showIcon title="本轮预测仍为常数；没有可区分的排序信号" description="常数预测的 IC / RankIC 未定义。打平排序产生的组合结果不能归因于模型 alpha；本页不会自动搜索下一参数。" />}
          <Descriptions column={{ xs: 1, sm: 2 }} items={[
            { key: 'recipe', label: '预声明配方', children: a.recipe_id }, { key: 'model', label: '独立新模型', children: a.model_id },
            { key: 'fit', label: 'purge 后仅 train 拟合行', children: a.train_fit_rows ?? '未知' },
            { key: 'unique', label: 'train / valid 不同预测数量', children: `${a.train_prediction_unique ?? '未知'} / ${a.valid_prediction_unique ?? '未知'}` },
            { key: 'std', label: '学习标签标准差', children: metric(a.learned_label_std) },
            { key: 'ic', label: 'valid 原始 close1 IC / RankIC', children: a.constant_prediction ? '未定义 / 未定义' : `${metric(a.valid_ic)} / ${metric(a.valid_rank_ic)}` },
            { key: 'restore', label: '冻结恢复最大差 valid / test', children: `${metric(a.restore_valid_max_diff)} / ${metric(a.restore_test_max_diff)}` },
            { key: 'selection', label: 'test 用于参数选择', children: '否' },
          ]} />
          <Descriptions title={`valid 净组合：${a.valid_sessions ?? '未知'} 个会话`} column={{ xs: 1, sm: 2 }} items={metricItems(a.valid_portfolio)} />
          <Descriptions column={1} items={[
            { key: 'spec', label: '新 specification SHA256', children: a.specification_sha256 },
            { key: 'manifest', label: '新 manifest SHA256', children: a.manifest_sha256 },
          ]} />
        </>}
      </Card>
      <Card title="冻结输入与来源">
        <Descriptions column={1} items={[
          { key: 'source', label: '结果收集来源版本', children: report.source.revision },
          { key: 'hash', label: '原 signed 摘要 SHA256', children: report.evidence_sha256 },
        ]} />
        <Table rowKey="role" pagination={false} dataSource={report.source.pins} columns={[
          { title: '绑定角色', dataIndex: 'role' }, { title: '原身份', dataIndex: 'identity' }, { title: '明确 SHA256', dataIndex: 'sha256' },
        ]} scroll={{ x: true }} />
        {report.limitations.map(limit => <Typography.Paragraph key={limit}>{limitations[limit] ?? limit}</Typography.Paragraph>)}
      </Card>
    </>}
  </Space>
}
