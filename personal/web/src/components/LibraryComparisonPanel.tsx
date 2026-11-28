import { useEffect, useState } from 'react'
import { Alert, Button, Card, Collapse, Descriptions, Empty, Select, Space, Statistic, Table, Tabs, Tag, Typography } from 'antd'
import { JsonExportButton } from './JsonExportButton'
import { libraryComparisons, libraryFactors, libraryModels, libraryStrategies, verifiedLibraryRestoreProof } from '../research/libraryComparison'
import type { LibraryComparisonView, LibraryGroup, LibraryPortfolio, LibraryReport, LibrarySource } from '../research/libraryComparison'

const policyNames: Record<string, string> = {
  topk_dropout: 'TopkDropout · 原生换仓', equal_daily: '等权 · 每日', score_daily: '分数权重 · 每日',
  inverse_vol_daily: '波动率倒数 · 每日', score_capped_daily: '单股目标约束 · 每日', equal_5session: '等权 · 每5会话', equal_20session: '等权 · 每20会话',
}
const limitationNames: Record<string, string> = {
  POSTHOC_COMPLETE_UNIVERSE_SORTED_FIRST100_NOT_CERTIFIED_PIT: '事后完整股票池排序取样，存在幸存者与可用性偏差，历史PIT尚未认证。',
  OBSERVED_2026_TEST_NOT_UNSEEN_NO_SIGN_OR_MODEL_SELECTION: '2026 test已被观察，不据此选方向、调参数或挑选模型。',
  CLOSE_LABEL_IC_AND_GROUPS_NOT_NEXT_OPEN_NET_RETURN: 'IC使用close标签；分组标签收益与next-open净组合收益分别解读。',
  CASH_REFERENCE_ZERO_NOT_EXTERNAL_MARKET_ALPHA: '参照为零收益现金，不是外部市场基准或已证明的超额收益。',
  TOPK_RISK_DEGREE_IS_AVAILABLE_CASH_FRACTION_NOT_80PCT_NAV_CAP: 'Topk的0.8是每批可用现金投入比例，实际总仓位可以超过80%。',
  WEIGHTED_80PCT_SIGNAL_NAV_TARGET_CAN_DRIFT_WITH_LOCKS_FILLS_AND_MARKS: '加权策略以信号日NAV的80%为目标；年龄锁、拒售、部分成交和价格变化会使实际仓位偏离。',
  CAPPED_8PCT_DESIRED_WEIGHT_IS_NOT_REALIZED_POSITION_RISK_LIMIT: '单股8%约束作用于年龄锁之前的期望权重，属于目标约束，不能当作实际持仓硬风控。',
  NATIVE_TOPK_CAN_RETAIN_MORE_THAN20_POSITIONS_WITH_HOLD_AGE_RULES: 'Top20是选股参数；年龄或可卖限制可以保留额外持仓，实际数量可能超过20。',
  NO_FUTURE_FORWARD_ACCOUNT_OBSERVATIONS_IN_THIS_MATRIX: '本矩阵没有未来前向账户观察，不提供模拟账户或实盘准入。',
  ORIGINAL_ARCHIVE_AUDITS_REUSED_NO_NEW_FIT_BACKTEST_OR_ACCOUNT_ACTION: '此页仅读取已核验的冻结报告，不重新拟合、回测或操作账户。',
}
function metric(value: number | null, percent = false) {
  return value === null ? '未定义' : percent ? `${(value * 100).toFixed(3)}%` : value.toLocaleString('zh-CN', { maximumFractionDigits: 4 })
}
function Identity({ value }: { value: string }) { return <Typography.Text className="library-identity" copyable>{value}</Typography.Text> }
type Diagnostic = Record<string, unknown>
function diagnostic(value: unknown): Diagnostic { return value && typeof value === 'object' && !Array.isArray(value) ? value as Diagnostic : {} }
function diagnosticValue(value: unknown) {
  return value === null ? '未定义' : typeof value === 'number' && Number.isFinite(value) ? String(value)
    : typeof value === 'string' ? value : '未投影'
}
function SourceDetails({ source }: { source: LibrarySource }) {
  const proof = verifiedLibraryRestoreProof(source), details = source.diagnostics
  const structure = diagnostic(details.model_structure), distribution = diagnostic(details.prediction_distribution)
  const structureLabels: Record<string, string> = { format: '原模型格式', trees: '实际树数', splits: '实际分裂数', nonzero_coefficients: '非零系数', iterations: '迭代次数', dual_gap: '优化对偶间隙' }
  return <div className="library-source-detail">
    {source.family === 'model' ? <>
      <Alert type={proof ? 'success' : 'info'} showIcon title={proof ? '原无拟合恢复凭据已核验' : '未投影恢复状态'} description="该状态依据服务端认证的原档案审计范围与恢复证明文件哈希；当前小报告未投影最大恢复误差。" />
      <Descriptions size="small" column={{ xs: 1, lg: 2 }} items={[
        { key: 'fit', label: '仅训练段拟合行数', children: diagnosticValue(details.train_rows) },
        ...Object.entries(structure).filter(([, value]) => value === null || ['number', 'string'].includes(typeof value)).map(([key, value]) => ({ key, label: structureLabels[key] ?? key, children: diagnosticValue(value) })),
        { key: 'restore', label: '原恢复证明文件 SHA256', children: proof ? <Identity value={proof} /> : '未投影恢复状态' },
        { key: 'difference', label: '最大恢复误差', children: '未投影' },
      ]} />
      <Typography.Text strong>原始预测分布</Typography.Text>
      <Table size="small" rowKey="segment" pagination={false} scroll={{ x: 760 }} dataSource={['train', 'valid', 'test'].map(segment => ({ segment, ...diagnostic(distribution[segment]) }))} columns={[
        { title: '时间段', dataIndex: 'segment', render: value => value === 'test' ? 'test（已观察）' : value },
        ...Object.entries({ rows: '预测行', finite_rows: '有限行', unique: '不同预测数', mean: '均值', std_ddof0: '总体标准差', minimum: '最小值', maximum: '最大值' }).map(([key, title]) => ({ title, dataIndex: key, render: diagnosticValue })),
      ]} />
    </> : <>
      <Typography.Text strong>原因子覆盖与标签诊断</Typography.Text>
      <Descriptions size="small" column={{ xs: 1, lg: 3 }} items={Object.entries({ requested_rows: '请求行', raw_feature_valid: '原特征有效行', shared_quality_valid: '共同质量有效行', feature_valid: '最终特征有效行', label_valid: '有效标签行', pairs: '有效配对行' }).map(([key, label]) => ({ key, label, children: diagnosticValue(diagnostic(details.coverage)[key]) }))} />
      <Table size="small" rowKey="segment" pagination={false} scroll={{ x: 760 }} dataSource={(Array.isArray(details.segments) ? details.segments : []).map(value => { const row = diagnostic(value), summary = diagnostic(row.summary); return { segment: row.name, pairs: summary.valid_pairs, ic: diagnostic(summary.ic).mean, rank_ic: diagnostic(summary.rank_ic).mean, spread: summary.mean_group_spread, turnover: summary.mean_top_group_turnover } })} columns={[
        { title: '时间段', dataIndex: 'segment', render: value => value === 'test' ? 'test（已观察）' : diagnosticValue(value) },
        ...Object.entries({ pairs: '有效配对', ic: 'close标签 IC', rank_ic: 'close标签 RankIC', spread: '标签组间差', turnover: '头组成员换手' }).map(([key, title]) => ({ title, dataIndex: key, render: diagnosticValue })),
      ]} />
    </>}
    <Descriptions size="small" column={{ xs: 1, lg: 2 }} items={[
      { key: 'manifest', label: '算法 Manifest SHA256', children: <Identity value={source.manifest_sha256} /> },
      { key: 'score', label: '原分数文件 SHA256', children: <Identity value={source.score_sha256} /> },
    ]} />
    <Collapse ghost size="small" items={[{ key: 'original', label: '完整来源与诊断 JSON（原投影）', children: <pre className="library-diagnostic-json">{JSON.stringify({ origin: source.origin, diagnostics: source.diagnostics }, null, 2)}</pre> }]} />
  </div>
}
function PortfolioTable({ rows }: { rows: LibraryPortfolio[] }) {
  return <Table<LibraryPortfolio> rowKey="run_id" size="small" pagination={false} dataSource={rows} scroll={{ x: 1320 }} columns={[
    { title: '算法', dataIndex: 'algorithm_id', width: 145, fixed: 'left', render: (value, row) => <Space orientation="vertical" size={2}><Typography.Text strong>{value}</Typography.Text><Typography.Text type="secondary">{row.family === 'factor' ? '因子' : '预测模型'}</Typography.Text></Space> },
    { title: '组合政策', dataIndex: 'strategy_id', width: 190, render: value => policyNames[value] },
    { title: 'IC', width: 80, render: (_, row) => metric(row.metrics.ic) },
    { title: 'RankIC', width: 85, render: (_, row) => metric(row.metrics.rank_ic) },
    { title: '净值收益', width: 100, render: (_, row) => metric(row.metrics.total_return_net, true) },
    { title: '最大回撤', width: 100, render: (_, row) => metric(row.metrics.max_drawdown, true) },
    { title: '日均成交换手', width: 120, render: (_, row) => metric(row.metrics.mean_daily_turnover, true) },
    { title: '累计费用（元）', width: 125, render: (_, row) => metric(row.total_fees) },
    { title: '会话', dataIndex: 'executed_sessions', width: 65 },
    { title: '原 run ID', dataIndex: 'run_id', width: 240, render: value => <Identity value={value} /> },
  ]} expandable={{ expandedRowRender: row => <Descriptions size="small" column={{ xs: 1, lg: 2 }} items={[
    { key: 'annual', label: '年化净收益', children: metric(row.metrics.annual_return_net, true) },
    { key: 'sharpe', label: '净收益 Sharpe', children: metric(row.metrics.sharpe_net) },
    { key: 'source', label: '算法原 run ID', children: <Identity value={row.source_run_id} /> },
    { key: 'manifest', label: '组合 Manifest SHA256', children: <Identity value={row.manifest_sha256} /> },
    { key: 'signal', label: '原始分数文件 SHA256', children: <Identity value={row.signal_id} /> },
    { key: 'source-manifest', label: '算法 Manifest SHA256', children: <Identity value={row.source_manifest_sha256} /> },
    { key: 'contract', label: '组合合同封印', children: <Identity value={row.contract_sha256} /> },
    { key: 'rows', label: '实际分数行数', children: row.score_rows.toLocaleString() },
  ]} /> }} />
}
function GroupResults({ group, rows, index }: { group: LibraryGroup; rows: LibraryPortfolio[]; index: number }) {
  return <Card size="small" className="library-result-group" title={`兼容组 ${index + 1} · ${rows.length} 项`} extra={<Tag>{group.segment === 'valid' ? 'valid' : '已观察 test'}</Tag>}>
    <div className="library-group-contract">
      <Typography.Text type="secondary">买 / 卖 {group.execution.buy_cost_bps} / {group.execution.sell_cost_bps} bp · 最低 {group.execution.min_cost} 元 · 初始 {Number(group.portfolio.initial_cash).toLocaleString()} 元 · IC至少 {group.diagnostics_policy.minimum_ic_pairs} 对</Typography.Text>
      <Typography.Text className="library-identity" type="secondary" title={group.comparison_group_id}>合同组 {group.comparison_group_id.slice(0, 16)}…</Typography.Text>
    </div>
    <PortfolioTable rows={rows} />
    <Collapse ghost size="small" items={[{ key: 'contract', label: '核对完整兼容组身份', children: <Descriptions size="small" column={1} items={[
      { key: 'id', label: '兼容组 SHA256', children: <Identity value={group.comparison_group_id} /> },
      { key: 'schedule', label: '会话安排 SHA256', children: <Identity value={group.schedule_sha256} /> },
      { key: 'code', label: '执行来源集合 SHA256', children: <Identity value={group.execution_sources_sha256} /> },
      { key: 'provider', label: '行情库存 SHA256', children: <Identity value={group.provider_inventory_sha256} /> },
      { key: 'grid', label: '实际分数索引 SHA256', children: <Identity value={group.score_index_sha256} /> },
    ]} /> }]} />
  </Card>
}
function ReportResults({ report }: { report: LibraryReport }) {
  const [family, setFamily] = useState('all')
  const factors = report.sources.filter(row => row.family === 'factor'), models = report.sources.filter(row => row.family === 'model')
  const policies = libraryStrategies.filter(id => Object.values(report.tables).flat().some(row => row.strategy_id === id))
  return <Space orientation="vertical" size="middle" style={{ width: '100%' }}>
    <div className="library-coverage-grid">
      {[{ title: '因子库', values: factors.map(row => row.algorithm_id), total: libraryFactors.length }, { title: '模型库', values: models.map(row => row.algorithm_id), total: libraryModels.length }, { title: '组合策略库', values: policies, total: libraryStrategies.length }].map(item => <Card size="small" key={item.title} className="library-coverage-card">
        <Statistic title={item.title} value={item.values.length} suffix={`/ ${item.total}`} />
        <div className="library-tag-list">{item.values.map(id => <Tag key={id}>{policyNames[id] ?? id}</Tag>)}</div>
      </Card>)}
    </div>
    <Typography.Paragraph type="secondary" className="library-model-context">旧常数模型的首分裂被L1阈值阻断；本轮采用预冻结新配方，旧实验保留。独立诊断来源：<Typography.Text code>docs/LIGHTGBM_CAUSAL_DIAGNOSIS_20261030.md</Typography.Text>。这段历史说明不属于当前报告的模型指标。</Typography.Paragraph>
    <Card className="library-contract-card" size="small" title={`${report.benchmark.instrument_count} 股冻结合同`} extra={<Tag color={report.state === 'COMPLETE_FROZEN_MATRIX' ? 'green' : 'orange'}>{report.state === 'COMPLETE_FROZEN_MATRIX' ? '矩阵齐全' : '待完成'}</Tag>}>
      <Descriptions size="small" column={{ xs: 1, md: 3 }} items={[
        { key: 'coverage', label: '已核验来源 / 组合', children: `${report.completion.verified_sources}/${report.completion.required_sources} · ${report.completion.verified_unique_portfolios}/${report.completion.required_unique_portfolios}` },
        { key: 'days', label: '信号会话', children: report.benchmark.session_count },
        { key: 'time', label: '冻结报告生成', children: report.created_at },
        ...report.benchmark.segments.map(row => ({ key: row.name, label: row.name === 'test' ? 'test（已观察）' : row.name, children: `${row.start} — ${row.end}` })),
      ]} />
      <Typography.Paragraph className="library-contract-id" type="secondary">合同物理 SHA256：<Identity value={report.benchmark.contract_sha256} /></Typography.Paragraph>
      {report.state === 'PENDING' && <Alert type="warning" showIcon title="矩阵尚未齐全；缺少项保持未知" description={`待核验来源：${report.completion.pending_sources.join('、') || '无'}；待完成组合 ${report.completion.pending_portfolios.length} 项；待记录可选尝试：${report.completion.pending_failed_attempts.join('、') || '无'}。`} />}
    </Card>
    <Alert type="warning" showIcon title="比较完整组合政策，不按收益排名，也不假定实际风险相等" description="Topk 0.8是可用现金投入比例；加权80%与单股8%均为信号日目标。年龄锁、拒售、成交和估值可使实际持仓超出目标。单股目标约束不代表硬风控。" />
    <div className="library-results-toolbar"><Typography.Title level={4} style={{ margin: 0 }}>可比结果</Typography.Title>
      <Select aria-label="筛选算法类别" value={family} onChange={setFamily} style={{ width: 150 }} options={[{ value: 'all', label: '全部因子与模型' }, { value: 'factor', label: '仅因子' }, { value: 'model', label: '仅模型' }]} />
    </div>
    <Tabs defaultActiveKey="valid" items={(['valid', 'test'] as const).map(segment => ({ key: segment, label: segment === 'valid' ? 'valid · 历史验证' : 'test · 已观察历史', children: <Space orientation="vertical" style={{ width: '100%' }} size="middle">
      <Typography.Text type="secondary">{segment === 'test' ? '2026历史已被观察；不是未见或未来前向检验。' : '2025验证段；与已观察test分表呈现。'} IC是close标签诊断；净值收益、回撤、换手与费用来自原生组合。空IC显示“未定义”。</Typography.Text>
      {report.groups.filter(group => group.segment === segment).map((group, index) => <GroupResults key={group.comparison_group_id} index={index} group={group} rows={report.tables[segment].filter(row => row.comparison_group_id === group.comparison_group_id && (family === 'all' || row.family === family))} />)}
      {!report.groups.some(group => group.segment === segment) && <Empty description="该段暂无已核验组合，结果未知" />}
    </Space> }))} />
    <Collapse className="library-details" items={[
      { key: 'failures', label: `失败尝试保留 · ${report.failed_models.length} 项`, children: <>
        <Typography.Paragraph type="secondary">早期失败与后来成功可同时存在。失败的收益、IC、费用及排名均未知，不补零。</Typography.Paragraph>
        <Table rowKey="run_id" size="small" pagination={false} dataSource={report.failed_models} scroll={{ x: 750 }} columns={[
          { title: '算法', dataIndex: 'algorithm_id' }, { title: '原 run ID', dataIndex: 'run_id', render: value => <Identity value={value} /> },
          { title: '失败类型', dataIndex: 'error_type' }, { title: '缺少依赖', dataIndex: 'missing_dependency', render: value => value ?? '—' },
          { title: '财务 / 排名', render: () => '未知 / 不排名' },
        ]} />
      </> },
      { key: 'sources', label: '原始来源与诊断', children: <Table<LibrarySource> rowKey="algorithm_id" size="small" pagination={false} dataSource={report.sources} scroll={{ x: 1080 }} columns={[
        { title: '算法', dataIndex: 'algorithm_id', width: 110 }, { title: '原来源标签', dataIndex: 'source_algorithm_label', width: 170 },
        { title: '原 run ID', dataIndex: 'run_id', width: 270, render: value => <Identity value={value} /> }, { title: '分数行', dataIndex: 'score_rows', width: 100 },
        { title: '原无拟合恢复证据', width: 240, render: (_, source) => source.family === 'model' ? <Tag color={verifiedLibraryRestoreProof(source) ? 'green' : undefined}>{verifiedLibraryRestoreProof(source) ? '原无拟合恢复凭据已核验' : '未投影恢复状态'}</Tag> : '因子：不适用模型恢复' },
      ]} expandable={{ expandedRowRender: source => <SourceDetails source={source} /> }} /> },
      { key: 'limits', label: '研究边界与证据身份', children: <>
        {report.limitations.map(limit => <Typography.Paragraph key={limit}>{limitationNames[limit] ?? limit}</Typography.Paragraph>)}
        <Descriptions size="small" column={1} items={[
          { key: 'benchmark', label: 'Benchmark ID', children: <Identity value={report.benchmark.benchmark_id} /> },
          { key: 'data', label: '数据版本', children: <Identity value={report.benchmark.data_version_id} /> },
          { key: 'seal', label: '服务端已验证报告封印', children: <Identity value={report.evidence_sha256} /> },
          { key: 'source', label: '报告来源版本', children: <Identity value={report.source_revision} /> },
        ]} />
      </> },
    ]} />
  </Space>
}
export function LibraryComparisonPanel({ authenticated = true }: { authenticated?: boolean }) {
  const [value, setValue] = useState<LibraryComparisonView | null>(null), [error, setError] = useState<string | null>(null)
  const [revision, setRevision] = useState(0), [selected, setSelected] = useState<string | null>(null)
  useEffect(() => {
    let active = true
    const controller = new AbortController()
    const load = async () => {
      setValue(null); setError(null)
      if (!authenticated) return
      try { const reply = await libraryComparisons(controller.signal); if (active) setValue(reply) }
      catch (reason) { if (active) { setValue(null); setError(reason instanceof Error ? reason.message : '冻结库结果未知') } }
    }
    void load()
    return () => { active = false; controller.abort() }
  }, [revision, authenticated])
  const reports = authenticated && value?.state === 'REPORTED' ? value.reports : []
  const report = reports.find(row => row.benchmark.benchmark_id === selected) ?? reports[0]
  const reread = () => { setValue(null); setError(null); setRevision(number => number + 1) }
  return <section className="library-comparison" aria-label="统一Qlib库研究结果">
    <div className="library-panel-header">
      <div><Typography.Title level={3} style={{ margin: 0 }}>统一 Qlib 基准</Typography.Title><Typography.Paragraph type="secondary">因子 → 预测模型 → 组合政策，共享冻结数据与原生执行；各股票池合同独立呈现。</Typography.Paragraph></div>
      <Space wrap><Button onClick={reread} disabled={!authenticated}>重新读取库报告</Button><JsonExportButton label="导出展示 JSON" filename="qlib-library-display.json" value={report ? { export_kind: 'DISPLAY_JSON_REENCODED_NOT_ORIGINAL_ARCHIVE_BYTES', verification: 'SERVER_CHECKED_PHYSICAL_PINS_AND_PYTHON_SEALS', report } : null} /></Space>
    </div>
    {!authenticated && <Alert type="info" showIcon title="登录后查看冻结研究结果" />}
    {authenticated && error && <Alert type="warning" showIcon title={error} />}
    {authenticated && value?.state === 'NOT_CONFIGURED' && <Alert type="info" title="尚未配置固定库报告，结果未知" />}
    {authenticated && value?.state === 'EVIDENCE_UNAVAILABLE' && <Alert type="error" showIcon title="固定库报告证据不可用；全部结果未知，未退回旧成功" />}
    {authenticated && !value && !error && <Typography.Text type="secondary">正在读取固定库报告…</Typography.Text>}
    {report && <Space orientation="vertical" size="middle" style={{ width: '100%' }}>
      <div className="library-snapshot-note"><Tag color="blue">冻结历史快照</Tag><Typography.Text type="secondary">服务端验证物理pin与原Python封印 · 读取于 {value!.observed_at} · 无未来前向结果</Typography.Text></div>
      {reports.length > 1 && <Select aria-label="选择独立股票池合同" value={report.benchmark.benchmark_id} onChange={setSelected} options={reports.map(row => ({ value: row.benchmark.benchmark_id, label: `${row.benchmark.instrument_count}股 · ${row.benchmark.contract_sha256.slice(0, 12)}` }))} style={{ width: 'min(100%, 420px)' }} />}
      {!reports.some(row => row.benchmark.instrument_count === 200) && <Typography.Text type="secondary">200股合同报告尚未提供，结果未知。</Typography.Text>}
      <ReportResults key={report.benchmark.benchmark_id} report={report} />
      <Typography.Text type="secondary">导出文件为浏览器重新编码的展示JSON，保留原身份字段；不是原归档文件字节。这里不提交任务、不选择候选，也不改变账户准入。</Typography.Text>
    </Space>}
  </section>
}
